import csv
import hashlib
import inspect
import json
import math
import re
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch
from vllm import LLM, SamplingParams
from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
from vllm.sampling_params import RequestOutputKind
from vllm_ascend.ops.fused_moe.sync_expert_offload_method import (
    SyncExpertOffloadMoEMethod,
)

# run.py reads these exports through runpy.run_path.
__all__ = [
    "LLM",
    "SamplingParams",
    "Qwen3_5MoeForConditionalGeneration",
    "RequestOutputKind",
    "SyncExpertOffloadMoEMethod",
]

CORE = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"


def save(name, value):
    Path(name).write_text(json.dumps(value, indent=2) + "\n")


def read(name):
    return json.loads(Path(name).read_text())


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def location(symbol, expected, *, checkout=None):
    source = Path(inspect.getfile(symbol)).resolve()
    head = subprocess.check_output(
        ["git", "-C", str(checkout or source.parent), "rev-parse", "HEAD"], text=True
    ).strip()
    assert head == expected, (str(source), head, expected)
    return {"path": str(source), "commit": head}


def allocator():
    return {
        "allocated_bytes": torch.npu.max_memory_allocated(),
        "reserved_bytes": torch.npu.max_memory_reserved(),
    }


def pool(engine):
    return engine.engine_core.engine_core.scheduler.kv_cache_manager.block_pool


def cache_layout(engine):
    scheduler = engine.engine_core.engine_core.scheduler
    cfg = scheduler.vllm_config
    kv = scheduler.kv_cache_config
    groups = []
    for group in kv.kv_cache_groups:
        spec = group.kv_cache_spec
        groups.append(
            {
                "layers": group.layer_names,
                "type": type(spec).__name__,
                "spec": repr(spec),
                "block_tokens": spec.block_size,
                "page_bytes": spec.page_size_bytes,
                "required_blocks_at_max_len": math.ceil(
                    spec.max_memory_usage_bytes(cfg) / spec.page_size_bytes
                ),
                "max_table_entries": spec.max_num_blocks_per_req(
                    cfg, cfg.model_config.max_model_len
                ),
                "host_resident": group.host_resident,
            }
        )
    tensors = [asdict(tensor) for tensor in kv.kv_cache_tensors]
    needed = sum(
        row["required_blocks_at_max_len"] for row in groups if not row["host_resident"]
    )
    result = {
        "num_blocks": kv.num_blocks,
        "initial_free_blocks": pool(engine).get_num_free_blocks(),
        "hash_block_size": kv.hash_block_size,
        "cache_hit_alignment_tokens": kv.cache_hit_alignment_tokens,
        "groups": groups,
        "scheduler_tensors": tensors,
        "required_blocks_at_max_len": needed,
        "descriptor_sizes_include_aliases": True,
        "effective_mamba_cache_mode": cfg.cache_config.mamba_cache_mode,
        "effective_attention_block_size": cfg.cache_config.block_size,
        "effective_mamba_block_size": cfg.cache_config.mamba_block_size,
        "effective_batch_budget": cfg.scheduler_config.max_num_batched_tokens,
        "effective_kv_budget_bytes": cfg.cache_config.kv_cache_memory_bytes,
        "effective_max_model_len": cfg.model_config.max_model_len,
    }
    save("kv-layout.json", result)
    return result


def sample_hbm(stop, phase):
    pattern = re.compile(
        r"^\|\s*0\s*\|\s*[0-9A-Fa-f:.]+\s*\|\s*\S+\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*65536\s*\|",
        re.M,
    )
    with open("card.csv", "w", buffering=1, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch_s", "phase", "used_mib"))
        while not stop.is_set():
            before = phase[0]
            try:
                output = subprocess.check_output(
                    ["npu-smi", "info"], timeout=8, text=True
                )
                match = pattern.search(output)
                if match and phase[0] == before:
                    writer.writerow((time.time(), before, int(match[1])))
            except (OSError, subprocess.SubprocessError):
                pass
            stop.wait(2)
