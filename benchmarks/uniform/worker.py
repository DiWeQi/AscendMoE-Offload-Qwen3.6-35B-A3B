"""Install the frozen peer kernels in the service worker. Support dynamic row counts."""

from pathlib import Path

if __name__ == "__main__":
    p = Path("pr/vllm_ascend/worker/v2/model_runner.py")
    key = "        expert_offload.validate_loading(self, load_dummy_weights)"
    data = p.read_text()
    assert data.count(key) == 1
    p.write_text(
        data.replace(
            key,
            key
            + '\n        import runpy\n        runpy.run_path("worker.py",run_name="online")',
        )
    )
else:
    import json
    import runpy

    import torch
    from vllm_ascend.distributed.expert_transfer.bf16_decode_graph import (
        BF16DecodeGraph,
    )
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod as Linear
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    native = runpy.run_path("callback.py")
    runpy.run_path("prefill.py")
    plan = json.loads(Path("plan.json").read_text())
    prepare = NPUModelRunner.prepare_inputs
    linear = Linear.apply
    rows = []

    def observe(runner, sched, state, *args, **kwargs):
        result = prepare(runner, sched, state, *args, **kwargs)
        rows[:] = list(map(int, state.num_scheduled_tokens))
        return result

    def dense(self, layer, x, bias=None):
        if len(rows) <= 1 or rows[0] <= 1 or x.ndim != 2 or len(x) != sum(rows):
            return linear(self, layer, x, bias)
        return torch.cat([linear(self, layer, part, bias) for part in x.split(rows)])

    NPUModelRunner.prepare_inputs = observe
    Linear.apply = dense
    capture = BF16DecodeGraph.capture

    @torch.inference_mode()
    def initialize(self, *args, **kwargs):
        out = capture(self, *args, **kwargs)
        pool = self.store.full_pool
        pool.drain()
        torch.npu.synchronize()
        pool.owners[:] = [None, None]
        for i, layer in sorted(pool.bindings.items()):
            r = layer.expert_offload_resident
            assert r.capacity == plan["capacities"][i]
            loads = [(j, j) for j in range(r.capacity) if r.slot_to_expert[j] != j]
            if loads:
                self.store.copy_prepared(
                    i, (layer.expert_offload_w13, layer.expert_offload_w2), loads
                )
                r.slot_to_expert.update(dict(loads))
            r.policy = type(r.policy)(1, 256, r.capacity, topk=8)
        torch.npu.synchronize()
        native["reset_native"](self, False, 8)
        print("CHAT_NATIVE", plan["capacities"], self.capture_sizes, flush=True)
        return out

    BF16DecodeGraph.capture = initialize
