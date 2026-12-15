"""Reconstruct inputs from the pinned local vLLM checkout, without network access."""

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import argparse
from decimal import Decimal
from pathlib import Path

CORE = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
PROMPT = 'Solve this math word problem. Show brief reasoning. End with a line in the format "Final answer: <number>".\n\n'
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"


def score(text, reason, gold):
    line = text.strip().splitlines()[-1].strip() if text.strip() else ""
    match = re.fullmatch(r"Final answer:\s*(" + NUMBER + ")", line, re.I | re.ASCII)
    value = str(Decimal(match[1].replace(",", ""))) if match else None
    return value, bool(match and reason == "stop" and Decimal(value) == Decimal(gold))


def resolve_offload(additional):
    from vllm_ascend.ascend_config import ExpertOffloadConfig
    from vllm_ascend.distributed.expert_transfer.expert_offload_config import (
        validate_expert_offload_layer,
    )

    if not isinstance(additional, dict) or set(additional) != {"expert_offload_config"}:
        raise ValueError("Expected additional_config with expert_offload_config only")
    offload = ExpertOffloadConfig(**additional["expert_offload_config"])
    validate_expert_offload_layer(offload, 256, 8)
    if (
        not offload.enabled
        or offload.protected_positions is not None
        or offload.suffix_experts is not None
    ):
        raise ValueError(
            "This BF16 benchmark requires enabled offload and exact routing"
        )
    if offload.num_device_experts < 128:
        raise ValueError(
            "B16 can route to 16 x 8 distinct experts. At least 128 resident slots are required."
        )
    return offload.num_device_experts


def prepare(mode, additional=None):
    assert mode in ("fixed", "online")
    model = Path(os.environ["MODEL_DIR"]).resolve()
    assert model.name == "345d467b117d1fd5eda9b879a5988de9ae5f47a7" and model.is_dir()
    core = Path(importlib.util.find_spec("vllm").origin).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(core), *args])

    assert git("rev-parse", "HEAD").decode().strip() == CORE
    cfg = json.loads(Path(mode + ".json").read_bytes())
    assert cfg["dtype"] == "bfloat16" and cfg["tensor_parallel_size"] == 1
    assert (
        cfg["long_prefill_token_threshold"] == 512 and not cfg["enable_prefix_caching"]
    )
    if additional is None:
        additional = json.loads(Path("additional_config.json").read_bytes())
    slots = resolve_offload(additional)
    if mode == "fixed" and slots != 210:
        raise ValueError("The fixed B8/B16 graph requires num_device_experts=210")
    cfg["additional_config"] = additional
    cfg.update(model=str(model), tokenizer=str(model))
    Path("config.json").write_text(json.dumps(cfg, indent=2))
    plan = dict(online=mode == "online", widths=[8, 16], trials=2)
    if mode == "online":
        plan.update(capacities=[slots] * 40, lanes=[2])
    Path("plan.json").write_text(json.dumps(plan))
    if mode == "online":
        return
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompts = []
    for item in json.loads(Path("manifest.json").read_bytes()):
        text = git("show", CORE + ":" + item["file"]).decode()
        start = item["offset"]
        row = tok.encode(text, add_special_tokens=False)[start : start + 4096]
        assert len(row) == 4096
        assert (
            hashlib.sha256(json.dumps(row, separators=(",", ":")).encode()).hexdigest()
            == item["hash"]
        )
        prompts.append(row)
    raw = json.dumps(prompts).encode()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "6ddad044589a99f9302993ad9bc7ccfd677b36ff6cb48b0dba8e74dfd728b408"
    )
    Path("inputs.json").write_bytes(raw)
    if "GSM8K_TEST" in os.environ:
        rows = Path(os.environ["GSM8K_TEST"]).read_text().splitlines()
        samples = []
        for meta in json.loads(Path("samples.json").read_bytes()):
            question = json.loads(rows[meta["id"]])["question"]
            encoded = tok.apply_chat_template(
                [{"role": "user", "content": PROMPT + question}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)
            assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == meta["hash"]
            samples.append(
                dict(sample_id=meta["id"], prompt_ids=ids, gold=meta["gold"])
            )
        Path("gsm.json").write_text(json.dumps(samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("mode", choices=("fixed", "online"))
    parser.add_argument(
        "--additional-config", type=json.loads, default=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if hasattr(args, "additional_config") and args.additional_config is None:
        parser.error("--additional-config must be an object")
    prepare(args.mode, getattr(args, "additional_config", None))
