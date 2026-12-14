"""B8 only. Validate the native shadow against Python in a separate short group."""

import ctypes as C
import os
import traceback

import torch
from vllm_ascend.distributed.expert_transfer.bf16_decode_graph import DecodeBinding

lib = C.PyDLL("./policy.so")
ptr = C.c_void_p
lib.create_policy.restype = ptr
lib.release_policy.argtypes = [ptr]
lib.release_policy.restype = None
lib.rows_seen.argtypes = [ptr]
lib.plan.argtypes = [ptr] * 5
previous = DecodeBinding.update


def reset_native(graph, verify):
    for binding in graph.bindings.values():
        resident = binding.layer.expert_offload_resident
        assert resident.slot_to_expert == dict(enumerate(range(192)))
        assert resident.policy.layer_step(0) == 0
        if hasattr(binding, "policy_args"):
            lib.release_policy(binding.policy_args[0])
        binding.planned_loads = (C.c_int32 * 128)()
        assert binding.ids.shape == (8, 8) and binding.ids.dtype == torch.int32
        assert binding.scores.shape == (8, 8) and binding.scores.dtype == torch.float32
        assert (
            binding.mapping.host_map.shape == (256,)
            and binding.mapping.host_map.dtype == torch.int64
        )
        assert all(
            t.is_contiguous() and t.device.type == "cpu"
            for t in (binding.ids, binding.scores, binding.mapping.host_map)
        )
        binding.policy_args = (
            lib.create_policy(),
            binding.ids.data_ptr(),
            binding.scores.data_ptr(),
            binding.mapping.host_map.data_ptr(),
            binding.planned_loads,
        )
        binding.check_policy = verify
        binding.policy_calls = 0
        binding.reference_frequency = [0.0] * 256


@torch.inference_mode()
def update(self, count):
    if self.owner.capturing or not hasattr(self, "policy_args"):
        return previous(self, count)
    try:
        if self.owner.store.real_rows != 8 or count != 8:
            raise ValueError("B8 only")
        layer = self.layer
        resident = layer.expert_offload_resident
        n = lib.plan(*self.policy_args)
        if not 0 <= n <= 64:
            raise ValueError(n)
        self.policy_calls += 1
        v = self.planned_loads
        loads = (
            sorted(((v[j], v[j + 1]) for j in range(0, 2 * n, 2)), key=lambda x: x[1])
            if n
            else ()
        )
        if self.check_policy:
            ids = self.ids.tolist()
            selected = set(sum(ids, []))
            policy = resident.policy
            policy.observe(0, ids, self.scores.tolist())
            table = resident.slot_to_expert
            missing = sorted(selected - set(table.values()))
            self.reference_frequency = [
                0.99 * f + int(i in selected)
                for i, f in enumerate(self.reference_frequency)
            ]
            victims = sorted(
                set(table.values()) - selected,
                key=lambda x: (self.reference_frequency[x], x),
            )[: len(missing)]
            inv = {x: i for i, x in table.items()}
            expected = sorted(
                [(x, inv[y]) for x, y in zip(missing, victims, strict=True)],
                key=lambda x: x[1],
            )
            assert expected == list(loads)
        else:
            # Native history owns this entire fixed group. Expose only the row counter.
            resident.policy.layer_states[0].step = lib.rows_seen(self.policy_args[0])
        if n:
            torch.npu.set_device(self.owner.device)
            table = resident.slot_to_expert
            for _, slot in loads:
                del table[slot]
            with torch.npu.stream(self.owner.load_stream):
                layer.expert_offload_store.copy_prepared(
                    layer.expert_offload_layer,
                    (layer.expert_offload_w13, layer.expert_offload_w2),
                    loads,
                )
            for x, slot in loads:
                table[slot] = x
        if self.check_policy:
            check = [-1] * 256
            for slot, x in table.items():
                check[x] = slot
            assert check == self.mapping.host_map.tolist()
    except BaseException:
        traceback.print_exc()
        os.abort()


DecodeBinding.update = update
