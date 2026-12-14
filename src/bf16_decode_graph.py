# SPDX-License-Identifier: Apache-2.0
"""Serialized MRV2 graph for BF16 decode batches."""

import os
import traceback

import torch
import torch_npu
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

from .expert_offload_manager import filter_graph_descriptors, mask_graph_padding
from .expert_offload_utils import ExpertMapBuffer


class DecodeBinding:
    def __init__(self, layer, owner):
        self.layer, self.owner = layer, owner
        self.ids = torch.empty((owner.max_rows, 8), dtype=torch.int32, device="cpu", pin_memory=True)
        self.scores = torch.empty((owner.max_rows, 8), dtype=torch.float32, device="cpu", pin_memory=True)
        self.num_slots = layer.expert_offload_resident.capacity
        self.mapping = ExpertMapBuffer(256, layer.expert_offload_w13.device)
        # In-range scratch assignments only for capture warmup, never published to LRC.
        self.mapping.host_map.copy_(torch.arange(256, device="cpu") % self.num_slots)

    @torch.inference_mode()
    def update(self, count):
        try:
            if self.owner.capturing:
                return
            # run_fullgraph joins all callbacks before the next batch can update real_rows.
            real = self.owner.store.real_rows
            if not 0 < real <= count <= self.owner.max_rows:
                raise ValueError("Invalid BF16 decode batch")
            single = self.owner.max_rows == 1
            ids = self.ids.tolist() if single else self.ids[:real].tolist()
            scores = self.scores if single else self.scores[:real]
            selected = {expert for row in ids for expert in row}
            if any(len(set(row)) != 8 for row in ids) or min(selected) < 0 or max(selected) >= 256:
                raise ValueError(f"Invalid BF16 graph routes {ids}")
            torch.npu.set_device(self.owner.device)
            resident = self.layer.expert_offload_resident
            with torch.npu.stream(self.owner.load_stream):
                # prepare uses the same policy, invalidation and synchronous
                # TorchExpertTransfer completion fence as the eager executor.
                slots = resident.prepare(self.layer, selected, ids, scores.tolist())
            table = resident.slot_to_expert
            if len(table) != self.num_slots or not selected.issubset(slots):
                raise RuntimeError("Incomplete resident map")
            if single:
                # Only this row can index the map before the next serialized callback.
                self.mapping.update_selected(selected, slots)
            else:
                self.mapping.update(tuple(table[i] for i in range(self.num_slots)))
        except BaseException:
            try:
                traceback.print_exc()
                os.write(2, f"BF16_GRAPH_ABORT layer={self.layer.expert_offload_layer}\n".encode())
            finally:
                os._exit(73)

    def apply(self, method, x, weights, ids):
        tokens = x.shape[0]
        if not 0 < tokens <= self.owner.max_rows or ids.shape != (tokens, 8):
            raise RuntimeError("Invalid BF16 graph Top-8 shape")
        stream = torch.npu.current_stream()
        dispatch = stream.record_event()
        if torch.npu.is_current_stream_capturing():
            # run_fullgraph requires a positive real row count, so a one-row graph cannot pad.
            if self.owner.max_rows > 1:
                ids, weights = mask_graph_padding(ids, weights)
            self.ids[:tokens].copy_(ids.int(), non_blocking=True)
            self.scores[:tokens].copy_(weights.float(), non_blocking=True)
            torch.npu._launch_host_func(stream, self.update, tokens)
        physical = self.mapping.remap(ids.int())
        gathered, expanded, counts, _ = torch_npu.npu_moe_init_routing_v2(
            x,
            physical,
            active_num=ids.numel(),
            expert_num=self.num_slots,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, self.num_slots],
            quant_mode=-1,
        )
        w13, w2 = self.layer.expert_offload_w13, self.layer.expert_offload_w2
        output = method.compute_grouped_experts(gathered, counts.long(), w13, w2)
        rows = output.index_select(0, expanded.flatten().abs().long())
        return method.combine(x, rows, tokens, 8, weights, dispatch, stream)


class BF16DecodeGraph(ModelAclGraphManager):
    """Only instantiated for the BF16 store in the synchronous V2 runner."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_rows = max(self.capture_sizes, default=0)
        self.store = self.model_runner.model._bf16_expert_offload_store
        self.load_stream = torch.npu.Stream(device=self.device)
        self.streams = set()
        self.replay_count = 0
        self.last_padded_rows = 0
        self.enabled = True
        self.capturing = False
        self.bindings = {i: DecodeBinding(layer, self) for i, layer in self.store.full_pool.bindings.items()}
        if self.store.decode_graph is not None:
            self.store.decode_graph.close()
        self.store.decode_graph = self

    def filter_descriptors(self, store):
        capacity = min(layer.expert_offload_resident.capacity for layer in store.full_pool.bindings.values())

        def supports(desc):
            return (
                desc.cg_mode == CUDAGraphMode.FULL
                and desc.uniform_token_count == 1
                and desc.num_reqs == desc.num_tokens
                and 0 < desc.num_tokens * 8 <= capacity
            )

        filter_graph_descriptors(self, supports)

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len=None, num_ubatches=1):
        if (
            self.enabled
            and self.store.pure_decode
            and num_reqs == num_tokens == self.store.real_rows
            and uniform_token_count == 1
            and not num_active_loras
            and num_ubatches == 1
        ):
            return super().dispatch(
                num_reqs,
                num_tokens,
                uniform_token_count,
                num_active_loras,
                max_query_len=max_query_len,
                num_ubatches=num_ubatches,
            )
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            num_active_loras=num_active_loras,
            num_ubatches=num_ubatches,
        )

    def _capture_stream(self, desc):
        stream = torch.npu.current_stream(self.device)
        if stream not in self.streams:
            torch.npu._subscribe_report(stream)
            self.streams.add(stream)
        return stream

    def capture(self, *args, **kwargs):
        self.store.full_pool.drain()
        # Only this BF16 graph needs shape-stable GDN gate projections.
        gdn_layers = [m for m in self.model_runner.model.modules() if hasattr(m, "in_proj_ba")]
        prefixes = {}
        previous = 0
        for size in self.capture_sizes:
            if size == 16 and previous < 15:
                prefixes[size] = 15
            elif previous < 16 < size:
                prefixes[size] = 16
            previous = size
        self.capturing = True
        try:
            for layer in gdn_layers:
                layer._bf16_ba_prefixes = prefixes
            return super().capture(*args, **kwargs)
        finally:
            try:
                torch.npu.synchronize()
            finally:
                self.capturing = False
                for layer in gdn_layers:
                    if hasattr(layer, "_bf16_ba_prefixes"):
                        del layer._bf16_ba_prefixes

    def run_fullgraph(self, desc):
        if not self.store.pure_decode or not self.enabled or not 0 < self.store.real_rows <= desc.num_tokens:
            raise RuntimeError("Unexpected BF16 graph replay")
        self.store.full_pool.drain()
        stream = torch.npu.current_stream(self.device)
        for binding in self.bindings.values():
            binding.layer.expert_offload_resident.wait_for_reader(stream)
        result = super().run_fullgraph(desc)
        # Serialized runner. Join callbacks before the CPU can inspect ownership,
        # and publish a common last-reader event to the eager prefetch stream.
        ready = stream.record_event()
        ready.synchronize()
        self.replay_count += 1
        self.last_padded_rows = desc.num_tokens
        for binding in self.bindings.values():
            resident = binding.layer.expert_offload_resident
            resident.last_reader, resident.reader_stream = ready, stream.npu_stream
        return result

    def close(self):
        torch.npu.synchronize()
        for stream in self.streams:
            torch.npu._unsubscribe_report(stream)
        self.streams.clear()
        self.bindings.clear()
        if self.store.decode_graph is self:
            self.store.decode_graph = None
