# SPDX-License-Identifier: Apache-2.0
"""Bounded BF16 full-layer transfers in logical expert order."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch


class BF16ExpertPool:
    """Share a full layer across all BF16 bindings in a serialized worker."""

    def __init__(self, num_experts):
        self.num_experts = num_experts
        self.bindings = {}
        self.buffers = []
        self.owners = [None, None]
        self.last_readers = [None, None]
        self.host_by_layer = Counter()
        self.device_by_layer = Counter()
        self.prefetch_submissions = 0
        self.prefetch_consumptions = 0
        self.reader_waits = 0
        self.load_stream = None
        self.executor = None
        self.pending = None

    def allocate(self, layer):
        reference = (layer.expert_offload_w13, layer.expert_offload_w2)
        self.buffers = [
            tuple(tensor.new_empty((self.num_experts, *tensor.shape[1:])) for tensor in reference) for _ in range(2)
        ]
        self.load_stream = torch.npu.Stream(device=reference[0].device)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bf16-expert-prefetch")

    def load_layer(self, layer, *, prefetch):
        if not self.buffers:
            self.allocate(layer)
        index = layer.expert_offload_layer
        slot = index % len(self.buffers)
        if self.pending is not None:
            expected, _ = self.pending
            self.drain()
            if expected == index:
                self.prefetch_consumptions += 1
        self.load_buffer(layer, slot)
        following = self.bindings.get(index + 1) if prefetch else None
        if following is not None and self.owners[1 - slot] != index + 1:
            self.pending = (index + 1, self.executor.submit(self.prefetch_buffer, following, 1 - slot))
            self.prefetch_submissions += 1
        return self.buffers[slot]

    def load_selected(self, layer, selected):
        if not self.buffers:
            self.allocate(layer)
        self.drain()
        slot = layer.expert_offload_layer % len(self.buffers)
        self.load_buffer(layer, slot, selected=selected)
        return self.buffers[slot]

    def release(self, layer, stream):
        slot = layer.expert_offload_layer % len(self.buffers)
        self.last_readers[slot] = stream.record_event()

    def load_buffer(self, layer, slot, *, selected=None):
        index = layer.expert_offload_layer
        if self.owners[slot] == index:
            return
        self.owners[slot] = None
        last_reader = self.last_readers[slot]
        if last_reader is not None:
            torch.npu.current_stream(self.buffers[slot][0].device).wait_event(last_reader)
            self.reader_waits += 1
        if selected is None:
            self.copy_layer(layer, self.buffers[slot])
            self.owners[slot] = index
        else:
            # Partial weights are valid only for this call. Never publish a full owner.
            self.copy_layer(layer, self.buffers[slot], selected=selected)

    @torch.inference_mode()
    def prefetch_buffer(self, layer, slot):
        torch.npu.set_device(self.load_stream.device)
        with torch.npu.stream(self.load_stream):
            self.load_buffer(layer, slot)

    def drain(self):
        if self.pending is not None:
            _, future = self.pending
            self.pending = None
            future.result()

    def close(self):
        try:
            self.drain()
        finally:
            if self.executor is not None:
                self.executor.shutdown()
            for event in self.last_readers:
                if event is not None:
                    event.synchronize()
            for layer in self.bindings.values():
                last_reader = layer.expert_offload_resident.last_reader
                if last_reader is not None:
                    last_reader.synchronize()
            self.bindings.clear()
            self.buffers.clear()

    def copy_layer(self, layer, weights, *, selected=None):
        index = layer.expert_offload_layer
        resident = layer.expert_offload_resident
        residents = {expert: slot for slot, expert in resident.slot_to_expert.items()}
        experts = range(self.num_experts) if selected is None else sorted(selected)
        host = [(expert, expert) for expert in experts if expert not in residents]
        device = [(residents[expert], expert) for expert in experts if expert in residents]
        if device:
            resident.wait_for_reader(torch.npu.current_stream(weights[0].device))
        source = (layer.expert_offload_w13, layer.expert_offload_w2)
        layer.expert_offload_store.copy_prepared(index, weights, host, source, device)
        self.host_by_layer[index] += len(host)
        self.device_by_layer[index] += len(device)
