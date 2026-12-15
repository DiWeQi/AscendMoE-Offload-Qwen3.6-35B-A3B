"""B8/B16. Validate the native shadow against Python in a separate short group."""

import ctypes as C
import json
import os
import traceback
from pathlib import Path
from time import perf_counter_ns as tick

import torch
from vllm_ascend.distributed.expert_transfer.bf16_decode_graph import DecodeBinding

lib = C.PyDLL("./policy.so")
ptr = C.c_void_p
lib.create_policy.restype = ptr
lib.release_policy.argtypes = [ptr]
lib.release_policy.restype = None
lib.rows_seen.argtypes = [ptr]
lib.plan.argtypes = [ptr] * 5 + [C.c_int]
previous = DecodeBinding.update

opt = json.loads(Path("plan.json").read_bytes())
lib.submit15.argtypes = [ptr, C.c_int, ptr, ptr, ptr, C.c_int, C.c_int, ptr]
online = opt["online"]
max_rows = 8 if online else 16
stats = []
routes = bytearray()
extra = []


def setup15(graph):
    if not extra:
        extra.extend(torch.npu.Stream(device=graph.device) for _ in range(3))
    for b in graph.bindings.values():
        layer = b.layer
        idx = layer.expert_offload_layer
        weights = (layer.expert_offload_w13, layer.expert_offload_w2)
        tensors = graph.store.prepared_layers[idx].prepared
        layouts = sorted(tensors.values(), key=lambda t: -t.expert_bytes)
        src = []
        for d, t, size in zip(weights, layouts, [4194304, 2097152], strict=True):
            assert (
                d.is_contiguous()
                and d.stride(0) * d.element_size() == t.expert_bytes == size
            )
            assert len(t.extra_data) == 7
            for block in (t.data, *t.extra_data):
                assert (
                    block.is_contiguous()
                    and block.shape[0] == 32
                    and block.shape[1:] == d.shape[1:]
                )
                assert (
                    block.numel() * block.element_size() == 32 * size
                    and block.dtype == d.dtype == torch.bfloat16
                )
                src.append(block.data_ptr())
        b.idx15 = idx
        b.src15 = (ptr * 16)(*src)
        b.dst15 = (ptr * 2)(*[t.data_ptr() for t in weights])
        b.streams15 = (ptr * 4)(*[s.npu_stream for s in [graph.load_stream, *extra]])
        b.ns15 = (C.c_int64 * 2)()
        b.bound15 = False


def copy15(b, n, loads, lanes):
    layer = b.layer
    store = layer.expert_offload_store
    torch.npu.set_device(b.owner.device)
    if lanes == 0:
        with torch.npu.stream(b.owner.load_stream):
            store.copy_prepared(
                b.idx15, (layer.expert_offload_w13, layer.expert_offload_w2), loads
            )
    else:
        err = lib.submit15(
            b.streams15, lanes, b.src15, b.dst15, b.changes13, n, b.num_slots, b.ns15
        )
        if err:
            raise RuntimeError(("ACL", err))
        store.expert_h2d_bytes += n * 6291456


def reset_native(graph, verify, width):
    setup15(graph)
    for binding in graph.bindings.values():
        resident = binding.layer.expert_offload_resident
        assert resident.slot_to_expert == dict(enumerate(range(binding.num_slots)))
        assert resident.policy.layer_step(0) == 0
        if hasattr(binding, "args13"):
            lib.release_policy(binding.args13[0])
        binding.changes13 = (C.c_int32 * 256)()
        assert binding.ids.shape == (max_rows, 8) and binding.ids.dtype == torch.int32
        assert (
            binding.scores.shape == (max_rows, 8)
            and binding.scores.dtype == torch.float32
        )
        assert (
            binding.mapping.host_map.shape == (256,)
            and binding.mapping.host_map.dtype == torch.int64
        )
        assert all(
            t.is_contiguous() and t.device.type == "cpu"
            for t in (binding.ids, binding.scores, binding.mapping.host_map)
        )
        binding.args13 = (
            lib.create_policy(binding.num_slots),
            binding.ids.data_ptr(),
            binding.scores.data_ptr(),
            binding.mapping.host_map.data_ptr(),
            binding.changes13,
        )
        binding.verify13 = verify
        binding.width14 = width
        binding.calls13 = 0
        binding.freq13 = [0.0] * 256


@torch.inference_mode()
def update(self, count):
    if (
        self.owner.capturing
        or (count == 1 and not online)
        or not hasattr(self, "args13")
    ):
        return previous(self, count)
    try:
        real = self.owner.store.real_rows
        if not (0 < real <= count <= max_rows) or (
            not online and (real != count or count != self.width14)
        ):
            raise ValueError("B8/B16")
        trace = opt.get("trace", False)
        if trace:
            t0 = tick()
        layer = self.layer
        resident = layer.expert_offload_resident
        n = lib.plan(*self.args13, real)
        if not 0 <= n <= 128:
            raise ValueError(n)
        self.calls13 += 1
        v = self.changes13
        loads = (
            sorted(((v[j], v[j + 1]) for j in range(0, 2 * n, 2)), key=lambda x: x[1])
            if n
            else ()
        )
        if self.verify13:
            ids = self.ids[:count].tolist()
            selected = set(sum(ids, []))
            policy = resident.policy
            policy.observe(0, ids, self.scores[:count].tolist())
            table = resident.slot_to_expert
            missing = sorted(selected - set(table.values()))
            self.freq13 = [
                0.99 * f + int(i in selected) for i, f in enumerate(self.freq13)
            ]
            victims = sorted(
                set(table.values()) - selected, key=lambda x: (self.freq13[x], x)
            )[: len(missing)]
            inv = {x: i for i, x in table.items()}
            expected = sorted(
                [(x, inv[y]) for x, y in zip(missing, victims, strict=True)],
                key=lambda x: x[1],
            )
            assert expected == list(loads)
        else:
            # Native history owns this entire fixed group. Expose only the row counter.
            resident.policy.layer_states[0].step = lib.rows_seen(self.args13[0])
        lanes = opt["lanes"][(self.calls13 - 1 + self.idx15) % len(opt["lanes"])]
        if trace:
            t1 = tick()
        if n:
            table = resident.slot_to_expert
            copy15(self, n, loads, lanes)
            for x, slot in loads:
                table[slot] = x
        if self.verify13:
            check = [-1] * 256
            for slot, x in table.items():
                check[x] = slot
            assert check == self.mapping.host_map.tolist()
        if trace:
            t2 = tick()
            stats.append(
                (
                    self.calls13,
                    self.idx15,
                    lanes,
                    n,
                    t1 - t0,
                    t2 - t1,
                    *((self.ns15[0], self.ns15[1]) if lanes and n else (0, 0)),
                    t0,
                    t2,
                )
            )
            routes.extend(C.string_at(self.ids.data_ptr(), count * 32))
    except BaseException:
        traceback.print_exc()
        os.abort()


DecodeBinding.update = update
