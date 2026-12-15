"""Fixed B8/B16 graph with one serialized transfer pool per graph owner."""

import ctypes as C
import os
import traceback
import torch
from vllm_ascend.distributed.expert_transfer.bf16_decode_graph import DecodeBinding

if not __debug__:
    raise RuntimeError("assertions required")
lib = C.CDLL("./fixed_transfer.so")
P = C.c_void_p
Int = C.c_int
lib.create_pool.argtypes = [Int, Int]
lib.create_pool.restype = P
lib.create_layer.argtypes = [Int]
lib.create_layer.restype = P
lib.begin_loads.argtypes = [P, P, Int] + [P] * 6
lib.finish_loads.argtypes = [P, P]
for key in ("cancel_loads", "destroy_layer", "destroy_pool"):
    getattr(lib, key).argtypes = [P]
previous = DecodeBinding.update


def release(graph):
    for b in graph.bindings.values():
        if hasattr(b, "layer_state"):
            assert b.pending_loads is None and not lib.destroy_layer(b.layer_state)
            del b.layer_state
    if hasattr(graph, "copy_pool"):
        assert not lib.destroy_pool(graph.copy_pool)
        del graph.copy_pool


def reset_native(graph, verify, width):
    assert width in (8, 16) and not graph.capturing
    release(graph)
    torch.npu.set_device(graph.device)
    graph.copy_pool = lib.create_pool(4, 0)
    assert graph.copy_pool
    for b in graph.bindings.values():
        layer = b.layer
        idx = layer.expert_offload_layer
        resident = layer.expert_offload_resident
        assert b.num_slots == 210 and resident.slot_to_expert == dict(
            enumerate(range(b.num_slots))
        )
        assert b.pending_loads is None and resident.policy.layer_step(0) == 0
        src = []
        dst = (layer.expert_offload_w13, layer.expert_offload_w2)
        layouts = sorted(
            graph.store.prepared_layers[idx].prepared.values(),
            key=lambda x: -x.expert_bytes,
        )
        for t, x, size in zip(layouts, dst, (4194304, 2097152), strict=True):
            assert (
                x.is_contiguous()
                and x.dtype == torch.bfloat16
                and x.device.type == "npu"
            )
            assert (
                x.shape[0] == b.num_slots
                and x.stride(0) * 2 == size == t.expert_bytes
                and len(t.extra_data) == 7
            )
            for block in (t.data, *t.extra_data):
                assert block.shape == (32, *x.shape[1:]) and block.dtype == x.dtype
                assert (
                    block.device.type == "cpu"
                    and block.is_pinned()
                    and block.is_contiguous()
                )
                src.append(block.data_ptr())
        assert len(set(src)) == 16
        for x, dtype, shape in [
            (b.ids, torch.int32, (16, 8)),
            (b.scores, torch.float32, (16, 8)),
            (b.parts, torch.int32, (384,)),
            (b.mapping.host_map, torch.int64, (256,)),
        ]:
            assert (
                x.shape == shape
                and x.device.type == "cpu"
                and x.dtype == dtype
                and x.is_contiguous()
            )
        b.host_chunks = (P * 16)(*src)
        b.device_weights = (P * 2)(*[v.data_ptr() for v in dst])
        b.layer_state = lib.create_layer(b.num_slots)
        assert b.layer_state
        b.moves = (C.c_int32 * (2 * (256 - b.num_slots)))()
        b.load_args = (
            b.layer_state,
            graph.copy_pool,
            width,
            b.ids.data_ptr(),
            b.scores.data_ptr(),
            b.parts.data_ptr(),
            b.host_chunks,
            b.device_weights,
            b.moves,
        )
        b.verify = verify
        b.callback_count = 0
        b.frequency = [0.0] * 256


def fail(b):
    traceback.print_exc()
    try:
        if hasattr(b, "layer_state"):
            lib.cancel_loads(b.layer_state)
    finally:
        os._exit(74)


def update(self, count):
    if self.owner.capturing or (count == 1 and not hasattr(self, "layer_state")):
        return previous(self, count)
    try:
        assert (
            self.pending_loads is None
            and self.owner.store.real_rows == self.load_args[2] == count
        )
        n = lib.begin_loads(*self.load_args)
        assert 0 <= n <= 256 - self.num_slots
        v = self.moves
        self.pending_loads = [(v[i * 2], v[i * 2 + 1]) for i in range(n)]
        if self.verify:
            ids = self.ids[:count].tolist()
            used = set(sum(ids, []))
            old = self.layer.expert_offload_resident.slot_to_expert
            pos = {x: d for d, x in old.items()}
            self.frequency = [
                f * 0.99 + (x in used) for x, f in enumerate(self.frequency)
            ]
            missing = sorted(used - pos.keys())
            evict = sorted(pos.keys() - used, key=lambda x: (self.frequency[x], x))
            assert self.pending_loads == [
                (x, pos[evict[i]]) for i, x in enumerate(missing)
            ]
    except BaseException:
        fail(self)


def join_overlap(self, count):
    if self.owner.capturing:
        return
    try:
        loads = self.pending_loads
        assert loads is not None and count == self.load_args[2]
        assert not lib.finish_loads(self.layer_state, self.mapping.host_map.data_ptr())
        layer = self.layer
        resident = layer.expert_offload_resident
        for expert, slot in loads:
            resident.slot_to_expert[slot] = expert
        if self.verify:
            inv = [-1] * 256
            for slot, x in resident.slot_to_expert.items():
                inv[x] = slot
            assert inv == self.mapping.host_map.tolist()
            resident.policy.observe(
                0, self.ids[:count].tolist(), self.scores[:count].tolist()
            )
        else:
            resident.policy.layer_states[0].step += count
        layer.expert_offload_store.expert_h2d_bytes += len(loads) * 6291456
        self.callback_count += 1
        self.pending_loads = None
    except BaseException:
        fail(self)


DecodeBinding.update = update
DecodeBinding.join_overlap = join_overlap
