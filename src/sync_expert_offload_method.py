# SPDX-License-Identifier: Apache-2.0
"""Single-device synchronous routed expert offload for Qwen3.6-35B-A3B."""

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import regex as re
import torch
import torch.nn.functional as F
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.expert_transfer.bf16_expert_pool import BF16ExpertPool
from vllm_ascend.distributed.expert_transfer.expert_offload_config import validate_expert_offload_layer
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import (
    PreparedExpertTensor,
)
from vllm_ascend.distributed.expert_transfer.expert_weight_transfer import (
    TorchExpertTransfer,
)
from vllm_ascend.distributed.expert_transfer.lrc_policy import LRCExpertCachePolicy
from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult
from vllm_ascend.ops.fused_moe.routed_experts import (
    AscendRoutedExperts,
    AscendUnquantizedFusedMoEMethod,
)

REVISION = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"
LOGICAL_EXPERTS = 256
HOST_EXPERTS_PER_CHUNK = 32
SHAPES = {"gate_up_proj": (256, 1024, 2048), "down_proj": (256, 2048, 512)}
ROUTED_KEY = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
LAYER_NAME = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$")
TEXT_SKIP_PREFIXES = ("model.visual.", "visual.", "mtp.", "model.mtp.")


def validate_sync_expert_offload(
    config,
    num_experts,
    top_k,
    *,
    enable_eplb,
    num_redundant_experts,
    custom_container,
    factory_options,
):
    validate_expert_offload_layer(get_ascend_config().expert_offload_config, num_experts, top_k)
    model = config.model_config
    parallel = config.parallel_config
    if (
        Path(model.model).name != REVISION
        or model.hf_config.architectures != ["Qwen3_5MoeForConditionalGeneration"]
        or model.dtype != torch.bfloat16
        or model.quantization is not None
        or not model.multimodal_config.language_model_only
        or (config.cache_config.enable_prefix_caching and config.cache_config.mamba_cache_mode != "align")
        or config.speculative_config is not None
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.enable_expert_parallel
        or num_experts != LOGICAL_EXPERTS
        or top_k != 8
        or enable_eplb
        or num_redundant_experts
        or config.load_config.load_format not in ("auto", "safetensors")
        or config.load_config.safetensors_load_strategy not in (None, "lazy")
        or config.load_config.model_loader_extra_config.get("enable_multithread_load")
        or custom_container is not None
        or factory_options.get("fuse_shared_experts")
        or factory_options.get("is_sequence_parallel")
    ):
        raise ValueError(
            "Synchronous expert offload requires the pinned Qwen3.6 revision, BF16 text-only and TP/DP/PP=1"
        )


@dataclass(frozen=True)
class ExpertTensor:
    shard: Path
    file_offset: int
    shape: tuple[int, int, int]
    dtype: str

    @property
    def expert_bytes(self) -> int:
        return self.shape[1] * self.shape[2] * 2

    def read_into(self, expert: int, dst: bytearray) -> None:
        self.read_range_into(expert, 1, dst)

    def read_range_into(self, first_expert: int, count: int, dst: bytearray | memoryview) -> None:
        remaining = memoryview(dst).cast("B")
        if not 0 <= first_expert < first_expert + count <= self.shape[0]:
            raise ValueError(f"Invalid expert range {first_expert}+{count} in {self.shard}")
        if remaining.nbytes != count * self.expert_bytes:
            raise ValueError(f"Invalid destination for expert range {first_expert}+{count} in {self.shard}")
        offset = self.file_offset + first_expert * self.expert_bytes
        with self.shard.open("rb", buffering=0) as file:
            while remaining:
                copied = os.preadv(file.fileno(), [remaining], offset)
                if copied == 0:
                    raise EOFError(f"Short expert range {first_expert}+{count} in {self.shard}")
                remaining = remaining[copied:]
                offset += copied


def unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON key: {name}")
        result[name] = value
    return result


@dataclass(frozen=True)
class BF16PreparedLayer:
    prepared: dict[str, PreparedExpertTensor]

    @classmethod
    def from_checkpoint(cls, tensors):
        prepared = {}
        for name, tensor in tensors.items():
            raw = bytearray(tensor.expert_bytes)
            source = torch.frombuffer(raw, dtype=torch.bfloat16).view(tensor.shape[1:])
            chunks = []
            for first in range(0, tensor.shape[0], HOST_EXPERTS_PER_CHUNK):
                count = min(HOST_EXPERTS_PER_CHUNK, tensor.shape[0] - first)
                chunk = torch.empty((count, *source.T.shape), dtype=torch.bfloat16, pin_memory=True)
                for row in range(count):
                    tensor.read_into(first + row, raw)
                    chunk[row].copy_(source.T)
                chunks.append(chunk)
            prepared[name] = PreparedExpertTensor(chunks[0], tensor.expert_bytes, tuple(chunks[1:]))
        return cls(prepared)

    def copy(self, destination, host_loads, resident_weights=None, resident_loads=()):
        names = tuple(self.prepared)
        TorchExpertTransfer.copy_experts(
            None,
            self,
            dict(zip(names, destination, strict=True)),
            host_loads,
            destination[0].device,
            resident_weights=None if resident_weights is None else dict(zip(names, resident_weights, strict=True)),
            resident_loads=resident_loads,
        )
        return sum(layout.expert_bytes for layout in self.prepared.values()) * len(host_loads)


class CheckpointExpertStore:
    """Own the checkpoint index and the layer-local prepared Host weights."""

    def __init__(self, checkpoint):
        self.root = Path(checkpoint).resolve()
        self.index = json.loads(
            (self.root / "model.safetensors.index.json").read_text(), object_pairs_hook=unique_object
        )["weight_map"]
        self.expected_routed = {
            f"model.language_model.layers.{layer}.mlp.experts.{projection}"
            for layer in range(40)
            for projection in SHAPES
        }
        if self.expected_routed != {name for name in self.index if ROUTED_KEY.fullmatch(name)}:
            raise ValueError("Checkpoint routed keys do not match the 40-layer plan")
        self.expected_skip = {name for name in self.index if name.startswith(TEXT_SKIP_PREFIXES)}
        self.expected_resident = self.index.keys() - self.expected_routed - self.expected_skip
        self.seen_skip = set()
        self.seen_resident = set()
        self.seen_routed = set()
        self.tensors = {}
        self._headers = {}
        self.prepared_layers: dict[int, BF16PreparedLayer] = {}
        self.forwarded = set()
        self.decode_graph = None
        self.warming_up = False
        self.real_rows = 0
        self.pure_decode = False
        self.prefill_only = False
        self.selective_prefill = False
        self.expert_h2d_bytes = 0
        self.full_pool = BF16ExpertPool(LOGICAL_EXPERTS)

    def validate_headers(self, files):
        from safetensors import safe_open

        observed = {}
        for filename in files:
            path = Path(filename).resolve()
            self.header(path)
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                names = handle.keys()
                for name in names:
                    if name in observed or self.root / self.index.get(name, "") != path:
                        raise ValueError(f"Duplicate or unexpected source for {name} in {path}")
                    observed[name] = path
                    if name in self.expected_routed:
                        self.tensor_metadata(path, name)
        if observed.keys() != self.index.keys():
            raise ValueError(f"Missing checkpoint keys: {sorted(self.index.keys() - observed.keys())}")

    def header(self, path):
        if path not in self._headers:
            with path.open("rb") as file:
                (size,) = struct.unpack("<Q", file.read(8))
                if not 0 < size < 16 * 1024**2:
                    raise ValueError(f"Invalid safetensors header length in {path}")
                header = json.loads(file.read(size), object_pairs_hook=unique_object)
            self._headers[path] = (8 + size, header)
        return self._headers[path]

    def tensor_metadata(self, path: Path, name: str) -> ExpertTensor:
        start, header = self.header(path)
        match = ROUTED_KEY.fullmatch(name)
        if match is None:
            raise ValueError(f"Invalid routed key {name}")
        item = header[name]
        shape = tuple(item["shape"])
        if item["dtype"] != "BF16" or shape != SHAPES[match[2]]:
            raise ValueError(f"{name} has incompatible shape or dtype: {item}")
        lower, upper = item["data_offsets"]
        tensor = ExpertTensor(path, start + lower, shape, item["dtype"])
        if lower < 0 or upper - lower != shape[0] * tensor.expert_bytes:
            raise ValueError(f"{name} has invalid data offsets")
        return tensor

    def intercept(self, filename: str, name: str) -> bool:
        path = Path(filename).resolve()
        shard = self.index.get(name)
        if shard is None or self.root / shard != path:
            raise ValueError(f"Unexpected checkpoint key {name} in {path}")
        if name in self.expected_routed:
            if name in self.seen_routed:
                raise ValueError(f"Duplicate routed checkpoint key {name}")
            meta = self.tensor_metadata(path, name)
            if meta.file_offset + meta.shape[0] * meta.expert_bytes > path.stat().st_size:
                raise ValueError(f"Truncated routed checkpoint tensor {name}")
            match = ROUTED_KEY.fullmatch(name)
            self.tensors[int(match[1]), match[2]] = meta
            self.seen_routed.add(name)
            return True
        seen = self.seen_skip if name in self.expected_skip else self.seen_resident
        if name in seen:
            raise ValueError(f"Duplicate checkpoint key {name}")
        seen.add(name)
        return seen is self.seen_skip

    def finish(self, loaded_params) -> None:
        for label, expected, seen in (
            ("routed", self.expected_routed, self.seen_routed),
            ("text-skip", self.expected_skip, self.seen_skip),
            ("resident", self.expected_resident, self.seen_resident),
        ):
            if expected != seen:
                raise ValueError(f"Expert offload {label} checkpoint keys differ: {sorted(expected ^ seen)}")
        if self.forwarded != self.expected_resident:
            raise ValueError("Forwarded resident keys differ from checkpoint contract")
        if loaded_params is None:
            raise RuntimeError("Expert offload requires native loader parameter tracking")
        self.loaded_params = set(loaded_params)
        logger.info(
            "Expert offload checkpoint keys: resident=%d, routed=%d, text-skip=%d",
            len(self.seen_resident),
            len(self.seen_routed),
            len(self.seen_skip),
        )

    def initialize_prepared_weights(self) -> None:
        # Build one layer at a time. The checkpoint scratch is bounded by one
        # expert projection, while prepared pages remain valid for all copies.
        for index, layer in sorted(self.full_pool.bindings.items()):
            prepared = BF16PreparedLayer.from_checkpoint({name: self.tensors[index, name] for name in SHAPES})
            resident = layer.expert_offload_resident
            weights = (layer.expert_offload_w13, layer.expert_offload_w2)
            initial = [(expert, expert) for expert in range(resident.capacity)]
            self.expert_h2d_bytes += prepared.copy(weights, initial)
            resident.slot_to_expert.update({slot: expert for expert, slot in initial})
            self.prepared_layers[index] = prepared
            logger.info("Prepared BF16 expert layer %d with %d resident experts", index, resident.capacity)

    def copy_prepared(self, index, destination, host_loads, resident_weights=None, resident_loads=()):
        copied = self.prepared_layers[index].copy(destination, host_loads, resident_weights, resident_loads)
        self.expert_h2d_bytes += copied


class BF16ResidentExperts:
    """Layer-local LRC and ownership for the serialized BF16 executor."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.slot_to_expert: dict[int, int] = {}
        self.last_reader = None
        self.reader_stream = None
        self.policy = LRCExpertCachePolicy(1, LOGICAL_EXPERTS, capacity, topk=8)

    def wait_for_reader(self, stream):
        if self.last_reader is not None and self.reader_stream != stream.npu_stream:
            stream.wait_event(self.last_reader)

    def record_reader(self, stream):
        self.last_reader = stream.record_event()
        self.reader_stream = stream.npu_stream

    def prepare(self, layer, selected, route_ids, route_weights):
        self.policy.observe(0, route_ids, route_weights)
        expert_to_slot = {expert: slot for slot, expert in self.slot_to_expert.items()}
        missing = sorted(selected - expert_to_slot.keys())
        free = [slot for slot in range(self.capacity) if slot not in self.slot_to_expert]
        victims = self.policy.choose_victims(0, self.slot_to_expert, selected, max(0, len(missing) - len(free)))
        available = free + [expert_to_slot[expert] for expert in victims]
        if len(available) < len(missing):
            raise RuntimeError("Expert offload cannot reserve every selected expert")
        replacements = dict(zip(available, missing))
        if replacements:
            for slot in replacements:
                self.slot_to_expert.pop(slot, None)
            store = layer.expert_offload_store
            weights = (layer.expert_offload_w13, layer.expert_offload_w2)
            loads = [(expert, slot) for slot, expert in sorted(replacements.items())]
            store.copy_prepared(layer.expert_offload_layer, weights, loads)
        self.slot_to_expert.update(replacements)
        return {expert: slot for slot, expert in self.slot_to_expert.items()}


class SyncExpertOffloadMoEMethod(AscendUnquantizedFusedMoEMethod):
    def create_weights(self, layer, **weight_args):
        if (
            weight_args["num_experts"] != LOGICAL_EXPERTS
            or weight_args["hidden_size"] != 2048
            or weight_args["intermediate_size_per_partition"] != 512
            or weight_args["params_dtype"] != torch.bfloat16
        ):
            raise ValueError("Unexpected Expert offload logical experts, dimensions or dtype")
        slots = get_ascend_config().expert_offload_config.num_device_experts
        layer.register_buffer(
            "expert_offload_w13", torch.empty((slots, 2048, 1024), dtype=torch.bfloat16), persistent=False
        )
        layer.register_buffer(
            "expert_offload_w2", torch.empty((slots, 512, 2048), dtype=torch.bfloat16), persistent=False
        )

    def process_weights_after_loading(self, layer):
        if (
            layer.expert_offload_store is None
            or layer.expert_offload_w13.shape[0] != layer.expert_offload_resident.capacity
            or layer.expert_offload_w2.shape[0] != layer.expert_offload_resident.capacity
        ):
            raise RuntimeError("Expert offload requires a bound checkpoint store and the configured ND slots")
        layer.expert_offload_post_loaded = True

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if shared_experts is not None or shared_experts_input is not None:
            raise RuntimeError("Expert offload shared experts must execute through the original MoE runner")
        if layer.expert_offload_store is None or x.dtype != torch.bfloat16:
            raise RuntimeError("Expert offload requires BF16 and a bound checkpoint store")
        if topk_ids.ndim != 2 or topk_ids.shape != topk_weights.shape or topk_ids.shape[0] != x.shape[0]:
            raise ValueError("Expert offload routed edge shape mismatch")

        tokens, ranks = topk_ids.shape
        if not 1 <= ranks <= 8:
            raise ValueError("Expert offload supports one through eight routed ranks")
        graph = layer.expert_offload_store.decode_graph
        if graph is not None and graph.capturing:
            return graph.bindings[layer.expert_offload_layer].apply(self, x, topk_weights, topk_ids)
        route_ids = topk_ids.tolist()
        groups = {}
        for edge, expert in enumerate(expert for row in route_ids for expert in row):
            if not 0 <= expert < LOGICAL_EXPERTS:
                raise ValueError(f"Invalid Expert offload expert id {expert}")
            groups.setdefault(expert, []).append(edge)

        stream = torch.npu.current_stream()
        dispatch_evt = stream.record_event()
        store = layer.expert_offload_store
        resident = layer.expert_offload_resident
        if store.pure_decode and len(groups) <= resident.capacity:
            resident.wait_for_reader(stream)
            slots = resident.prepare(layer, set(groups), route_ids, topk_weights.float().tolist())
            w13, w2 = layer.expert_offload_w13, layer.expert_offload_w2
        elif store.selective_prefill and store.prefill_only:
            resident_slots = {expert: slot for slot, expert in resident.slot_to_expert.items()}
            if groups.keys() <= resident_slots.keys():
                resident.wait_for_reader(stream)
                slots = resident_slots
                w13, w2 = layer.expert_offload_w13, layer.expert_offload_w2
            else:
                w13, w2 = store.full_pool.load_selected(layer, groups)
                slots = None
        else:
            w13, w2 = store.full_pool.load_layer(layer, prefetch=not store.pure_decode)
            slots = None

        try:
            if slots is not None and tokens == 1 and len(groups) == ranks:
                # Distinct experts each consume the same one-row activation.
                rows = self.compute_decode_experts(groups, slots, w13, w2, x, route_ids, ranks)
            elif slots is None and store.prefill_only and not store.selective_prefill and tokens > 1:
                rows = x.new_empty((tokens * ranks, x.shape[1]))
                self.compute_prefill_experts(groups, w13, w2, x, rows, ranks)
            else:
                rows = x.new_empty((tokens * ranks, x.shape[1]))
                for expert, indices in groups.items():
                    slot = expert if slots is None else slots[expert]
                    self.compute_expert(w13[slot], w2[slot], x, rows, ranks, indices)
        finally:
            if slots is None:
                store.full_pool.release(layer, stream)
            else:
                resident.record_reader(stream)
        return self.combine(x, rows, tokens, ranks, topk_weights, dispatch_evt, stream)

    @staticmethod
    def compute_decode_experts(groups, slots, w13, w2, x, route_ids, ranks):
        rows = x.new_empty((ranks, x.shape[1]))
        physical_groups = {slots[expert]: edges for expert, edges in groups.items()}
        SyncExpertOffloadMoEMethod.compute_prefill_experts(physical_groups, w13, w2, x, rows, ranks)
        return rows

    @staticmethod
    def compute_prefill_experts(groups, w13, w2, x, rows, ranks):
        counts = [0] * w13.shape[0]
        edge_ids = []
        for expert in sorted(groups):
            indices = groups[expert]
            counts[expert] = len(indices)
            edge_ids.extend(indices)
        edges = torch.tensor(edge_ids, dtype=torch.long, device=x.device)
        group_list = torch.tensor(counts, dtype=torch.int64, device=x.device)
        gathered = x.index_select(0, edges // ranks)
        output = SyncExpertOffloadMoEMethod.compute_grouped_experts(gathered, group_list, w13, w2)
        rows.index_copy_(0, edges, output)

    @staticmethod
    def compute_grouped_experts(gathered, group_list, w13, w2):
        import torch_npu
        from torch.nn import functional as F

        (first,) = torch_npu.npu_grouped_matmul(
            [gathered], [w13], split_item=2, group_type=0, group_list_type=1, group_list=group_list
        )
        gate, up = first.chunk(2, dim=-1)
        (output,) = torch_npu.npu_grouped_matmul(
            [F.silu(gate) * up], [w2], split_item=2, group_type=0, group_list_type=1, group_list=group_list
        )
        return output

    @staticmethod
    def compute_expert(w13, w2, x, rows, ranks, indices):
        edges = torch.tensor(indices, dtype=torch.long, device=x.device)
        x_group = x.index_select(0, edges // ranks)
        output = SyncExpertOffloadMoEMethod.compute_expert_rows(w13, w2, x_group)
        rows.index_copy_(0, edges, output)

    @staticmethod
    def compute_expert_rows(w13, w2, x_group):
        gate, up = (x_group @ w13).chunk(2, dim=-1)
        return (F.silu(gate) * up) @ w2

    @staticmethod
    def combine(x, rows, tokens, ranks, topk_weights, dispatch_evt, stream):
        combine_evt = stream.record_event()
        rows = rows.view(tokens, ranks, x.shape[1])
        weights = topk_weights.float()
        if tokens == 1:
            # Batch the products only. A reduction tree would change FP32 rounding.
            products = rows.float() * weights.unsqueeze(-1)
            combined = products[:, 0]
            for rank in range(1, ranks):
                combined.add_(products[:, rank])
        else:
            combined = rows[:, 0].float() * weights[:, 0, None]
            for rank in range(1, ranks):
                combined.add_(rows[:, rank].float() * weights[:, rank, None])
        return FusedExpertsResult(
            routed_out=combined.to(x.dtype),
            before_dispatch_evt=dispatch_evt,
            before_combine_evt=combine_evt,
        )


class SyncExpertOffloadRoutedExperts(AscendRoutedExperts):
    uses_sync_expert_offload = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        match = LAYER_NAME.search(self.layer_name)
        if match is None or not 0 <= int(match[1]) < 40:
            raise ValueError(f"Unsupported Expert offload routed layer {self.layer_name}")
        from vllm.config import get_current_vllm_config

        self.expert_offload_checkpoint = get_current_vllm_config().model_config.model
        self.expert_offload_layer = int(match[1])
        self.expert_offload_store = None
        self.expert_offload_resident = BF16ResidentExperts(self.expert_offload_w13.shape[0])
        if not isinstance(self.quant_method, SyncExpertOffloadMoEMethod):
            raise RuntimeError("Expert offload method lost during construction")

    def _get_quant_method(self, prefix, quant_config, moe_config):
        return SyncExpertOffloadMoEMethod(moe_config)

    @staticmethod
    def bind_checkpoint_store(checkpoint, layers):
        if sorted(layer.expert_offload_layer for layer in layers) != list(range(40)):
            raise ValueError("Expert offload requires exactly one container for each of the 40 routed layers")
        store = CheckpointExpertStore(checkpoint)
        store.full_pool.bindings = {layer.expert_offload_layer: layer for layer in layers}
        for layer in layers:
            layer.expert_offload_store = store
        return store


def install_model_adapter():
    from functools import wraps

    from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration

    cls = Qwen3_5MoeForConditionalGeneration
    original = cls.load_weights
    if getattr(original, "_sync_expert_offload_adapter", False):
        return

    @wraps(original)
    def load_weights(model, weights):
        layers = [layer for layer in model.modules() if isinstance(layer, SyncExpertOffloadRoutedExperts)]
        if not layers:
            return original(model, weights)
        if getattr(model, "secondary_weights", ()):
            raise ValueError("Synchronous expert offload supports one checkpoint source")
        store = SyncExpertOffloadRoutedExperts.bind_checkpoint_store(layers[0].expert_offload_checkpoint, layers)
        model._sync_expert_offload_store = store
        try:

            def forwarded():
                for name, tensor in weights:
                    if name not in store.seen_resident or name in store.forwarded:
                        raise ValueError(f"Unexpected materialized Expert offload tensor: {name}")
                    store.forwarded.add(name)
                    yield name, tensor

            loaded = original(model, forwarded())
            store.finish(loaded)
            store.initialize_prepared_weights()
            model._bf16_expert_offload_store = store
            return loaded
        finally:
            del model._sync_expert_offload_store

    load_weights._sync_expert_offload_adapter = True
    cls.load_weights = load_weights
