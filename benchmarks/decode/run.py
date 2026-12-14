"""Fixed synchronous BF16 decode benchmark for Ascend 910B2."""

import gzip
import json
import os
import runpy
import threading
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch

import torch
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

h = runpy.run_path("support.py")
save, read = h["save"], h["read"]
fixed = json.load(gzip.open("prompt-ids.json.gz"))
prompt = fixed["requests"][:5] + fixed["requests"][:3]
reference = read("reference.json")
assert [h["digest"](x) for x in fixed["requests"]] == [
    x["sha256"] for x in read("frozen.json")["requests"]
]
assert all(len(x) == 65536 and x[:59136] + [106] == fixed["warm"] for x in prompt)
config = read("config.json")
config.update(model=os.environ["MODEL_DIR"], tokenizer=os.environ["MODEL_DIR"])
imports = dict(
    ascend=h["location"](
        h["SyncExpertOffloadMoEMethod"], "636376f5eefbe14264369c2acc929db0e64b18f9"
    ),
    core=h["location"](h["Qwen3_5MoeForConditionalGeneration"], h["CORE"]),
)
assert Path(imports["ascend"]["path"]).is_relative_to(
    Path(os.environ["runtime"]).resolve()
)
save("effective.json", dict(config=config, imports=imports))
phase = ["init"]
stop = threading.Event()
monitor = threading.Thread(target=h["sample_hbm"], args=(stop, phase), daemon=True)


def params(n):
    return h["SamplingParams"](
        temperature=0,
        max_tokens=n,
        ignore_eos=True,
        seed=0,
        output_kind=h["RequestOutputKind"].DELTA,
    )


@torch.inference_mode()
def reset():
    assert not engine.has_unfinished_requests() and engine.reset_prefix_cache()
    pool.drain()
    torch.npu.synchronize()
    pool.owners[:] = [None, None]
    for i, layer in sorted(pool.bindings.items()):
        r = layer.expert_offload_resident
        assert r.capacity == 192 and len(set(r.slot_to_expert.values())) == 192
        loads = [(j, j) for j in range(192) if r.slot_to_expert[j] != j]
        if loads:
            store.copy_prepared(
                i, (layer.expert_offload_w13, layer.expert_offload_w2), loads
            )
            r.slot_to_expert.update(dict(loads))
        r.policy = type(r.policy)(1, 256, 192, topk=8)
    torch.npu.synchronize()


def counters():
    host = sum(pool.host_by_layer.values()) * 6291456
    return dict(
        pool_h2d=host,
        pool_d2d=sum(pool.device_by_layer.values()) * 6291456,
        resident_h2d=store.expert_h2d_bytes - host,
        replay=graph.replay_count,
    )


def measure(width, length):
    verify = length == 65
    label = "check" if verify else "b8"
    phase[0] = label + "-reset"
    t = clock()
    reset()
    native["reset_native"](graph, verify)
    scheduler = engine.engine_core.engine_core.scheduler
    assert scheduler.max_num_scheduled_tokens == 11264
    scheduler.max_num_scheduled_tokens = 2048
    warm = clock()
    phase[0] = label + "-warm"
    engine.add_request(label + "-warm", {"prompt_token_ids": fixed["warm"]}, params(1))
    warm_ids = []
    warm_rows = []
    prepare = NPUModelRunner.prepare_inputs

    def record_warm(self, sched, state, *args, **kwargs):
        warm_rows.extend(map(int, state.num_scheduled_tokens))
        return prepare(self, sched, state, *args, **kwargs)

    with patch.object(NPUModelRunner, "prepare_inputs", record_warm):
        while engine.has_unfinished_requests():
            for event in engine.step():
                warm_ids.extend(event.outputs[0].token_ids)
    assert warm_rows == [1408] * 42 + [1]
    assert len(warm_ids) == 1
    scheduler.max_num_scheduled_tokens = 11264
    save(
        label + "-warm.json",
        dict(
            ids=warm_ids,
            rows=warm_rows,
            reset_s=warm - t,
            warm_s=clock() - warm,
            initial=[r.policy.layer_step(0) for r in residents],
        ),
    )
    original = NPUModelRunner.prepare_inputs
    batches = []
    blocks = h["pool"](engine)

    def observe(runner, sched, state, *a, **kw):
        result = original(runner, sched, state, *a, **kw)
        batches.append(
            dict(
                rows=list(map(int, state.num_scheduled_tokens)),
                pre=list(map(bool, state.is_prefilling_np)),
                padded=int(result.num_tokens_after_padding),
                free=int(blocks.get_num_free_blocks()),
                preempt=list(sched.preempted_req_ids or []),
            )
        )
        return result

    keys = [f"{label}-{i}" for i in range(8)]
    records = {key: dict(ids=[], times=[]) for key in keys}
    options = [params(length) for _ in keys]
    before = counters()
    torch.npu.reset_peak_memory_stats()
    phase[0] = label
    split = [0]

    def dense(self, layer, x, bias=None):
        rows = batches[-1]["rows"]
        if len(rows) != 8 or rows[0] <= 1 or x.ndim != 2 or len(x) != sum(rows):
            return linear(self, layer, x, bias)
        split[0] += 1
        return torch.cat([linear(self, layer, part, bias) for part in x.split(rows)])

    prior = updated[0]
    with (
        patch.object(NPUModelRunner, "prepare_inputs", observe),
        patch.object(Linear, "apply", dense),
    ):
        start = clock()
        for first in range(0, 8, width):
            for i in range(first, first + width):
                records[keys[i]]["start"] = clock() - start
                engine.add_request(keys[i], {"prompt_token_ids": prompt[i]}, options[i])
            while engine.has_unfinished_requests():
                n, replay = len(batches), graph.replay_count
                v = clock()
                events = engine.step()
                now = clock()
                for b in batches[n:]:
                    b.update(
                        replay=graph.replay_count - replay,
                        wall=now - v,
                        end=now - start,
                    )
                for event in events:
                    r = records[event.request_id]
                    (item,) = event.outputs
                    if item.token_ids:
                        assert len(item.token_ids) == 1
                        if not r["ids"]:
                            r["cached"] = int(event.num_cached_tokens)
                        r["ids"].extend(item.token_ids)
                        r["times"].append(now - start)
                        if len(r["ids"]) in (1, 512, 1024):
                            print(
                                "STEP",
                                event.request_id,
                                len(r["ids"]),
                                r["cached"],
                                now - start,
                                flush=True,
                            )
                    if event.finished:
                        r.update(end=now - start, finish=item.finish_reason)
    elapsed = now - start
    save(label + "-calls.json", [b.policy_calls for b in graph.bindings.values()])
    save(
        "check-intervention.json" if verify else "intervention.json",
        dict(captured=captured, updates=updated[0] - prior, split=split[0]),
    )
    phase[0] = "gap"
    delta = {k: v - before[k] for k, v in counters().items()}
    for i, key in enumerate(keys):
        r = records[key]
        diff = [j for j, (x, y) in enumerate(zip(r["ids"], reference[i])) if x != y]
        r.update(diff=len(diff), first_diff=next(iter(diff), None))
    save(label + "-batches.json", batches)
    save(
        label + ".json",
        dict(
            records=records,
            wall=elapsed,
            transfers=delta,
            allocator=h["allocator"](),
            lrc=[r.policy.layer_step(0) for r in residents],
        ),
    )
    print(
        "DONE", label, elapsed, delta, [r["diff"] for r in records.values()], flush=True
    )
    assert all(
        len(r["ids"]) == length and r["finish"] == "length" for r in records.values()
    )


from dataclasses import dataclass

from vllm_ascend.attention import attention_v1 as attention
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod as Linear

register = attention.register_task
linear = Linear.apply
captured = []
updated = [0]


def one_request(params, row):
    p = dict(params)
    assert list(p["actual_seq_lengths"]) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert len(p["actual_seq_lengths_kv"]) == 8
    p.update(
        actual_seq_lengths=[1],
        actual_seq_lengths_kv=[p["actual_seq_lengths_kv"][row]],
        block_table=p["block_table"][row : row + 1],
    )
    return p


@dataclass(frozen=True)
class SingleFIA:
    parent: object
    row: int

    def resolve(self, context):
        p = one_request(self.parent.resolve(context), self.row)
        updated[0] += 1
        return p


def register_fia(operation, kwargs, provider):
    if (
        not isinstance(provider, attention.FIAParamProvider)
        or kwargs["query"].shape[0] != 8
    ):
        return register(operation, kwargs, provider)
    assert kwargs["input_layout"] == "TND" and kwargs["block_table"] is not None
    if torch.npu.is_current_stream_capturing():
        captured.append(str(provider.layer_name))
    for row in range(8):
        params = one_request(kwargs, row)
        params["query"] = kwargs["query"][row : row + 1]
        out, lse = kwargs["out"]
        params["out"] = [out[row : row + 1], lse]
        register(operation, params, SingleFIA(provider, row))


attention.register_task = register_fia
native = runpy.run_path("callback.py")
monitor.start()
engine = None
try:
    t = clock()
    llm = h["LLM"](**config)
    engine = llm.llm_engine
    runner = (
        engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    )
    graph = runner.cudagraph_manager
    store = graph.store
    pool = store.full_pool
    residents = [pool.bindings[i].expert_offload_resident for i in range(40)]
    save("init.json", dict(elapsed=clock() - t, capture=list(graph.capture_sizes)))
    assert sorted(graph.capture_sizes) == [1, 2, 4, 8] and graph.streams
    layout = h["cache_layout"](engine)
    assert layout["initial_free_blocks"] >= 42 + 8 * (
        layout["required_blocks_at_max_len"] - 42
    )
    save("capture.json", dict(layers=captured))
    assert len(captured) >= 10, captured
    for width in (8,):
        measure(width, 65)
        check = read("check.json")
        assert all(
            r["ids"] == reference[i][:65]
            for i, r in enumerate(check["records"].values())
        )
        assert read("check-calls.json") == [64] * 40
        assert all(
            not b["preempt"] and (all(b["pre"]) or b["replay"] == 1)
            for b in read("check-batches.json")
        )
        measure(width, 1024)
        assert read("b8-calls.json") == [1023] * 40
finally:
    if engine is not None:
        engine.engine_core.shutdown()
        save(
            "shutdown.json",
            dict(streams=len(graph.streams), bindings=len(pool.bindings)),
        )
    stop.set()
    monitor.join(9)
