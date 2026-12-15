"""Cold BF16 two-batch benchmark."""

import os
import runpy
import threading
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch

import torch
from vllm_ascend.attention import attention_v1 as attention
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod as Linear
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

h = runpy.run_path("support.py")
save, read = h["save"], h["read"]
plan = read("plan.json")
prompt = read("inputs.json")
assert len(prompt) == 32 and all(len(x) == 4096 for x in prompt)
assert [h["digest"](x) for x in prompt] == [x["hash"] for x in read("manifest.json")]
config = read("config.json")
imports = dict(
    ascend=h["location"](
        h["SyncExpertOffloadMoEMethod"],
        "636376f5eefbe14264369c2acc929db0e64b18f9",
        checkout=os.environ["runtime"],
    ),
    core=h["location"](h["Qwen3_5MoeForConditionalGeneration"], h["CORE"]),
)
assert Path(imports["ascend"]["path"]).is_relative_to(Path("pr").resolve())
save("effective.json", dict(config=config, imports=imports))
capacity = config["additional_config"]["expert_offload_config"]["num_device_experts"]
assert capacity == 210 and not plan["online"]
phase = ["init"]
stop = threading.Event()
monitor = threading.Thread(target=h["sample_hbm"], args=(stop, phase), daemon=True)


def params(n):
    return h["SamplingParams"](
        temperature=0,
        max_tokens=n,
        ignore_eos=True,
        seed=42 if n == 512 else 0,
        output_kind=h["RequestOutputKind"].DELTA,
    )


@torch.inference_mode()
def reset():
    assert not engine.has_unfinished_requests()
    pool.drain()
    torch.npu.synchronize()
    pool.owners[:] = [None, None]
    for i, layer in sorted(pool.bindings.items()):
        r = layer.expert_offload_resident
        assert (
            r.capacity == capacity and len(set(r.slot_to_expert.values())) == r.capacity
        )
        loads = [(j, j) for j in range(r.capacity) if r.slot_to_expert[j] != j]
        if loads:
            store.copy_prepared(
                i, (layer.expert_offload_w13, layer.expert_offload_w2), loads
            )
            r.slot_to_expert.update(dict(loads))
        r.policy = type(r.policy)(1, 256, r.capacity, topk=8)
    torch.npu.synchronize()


def counters():
    host = sum(pool.host_by_layer.values()) * 6291456
    return dict(
        pool_h2d=host,
        pool_d2d=sum(pool.device_by_layer.values()) * 6291456,
        resident_h2d=store.expert_h2d_bytes - host,
        replay=graph.replay_count,
    )


def measure(label, width, length, indexes, verify, questions=None):
    phase[0] = label + "-reset"
    reset()
    native["reset_native"](graph, verify, width)
    original = NPUModelRunner.prepare_inputs
    blocks = h["pool"](engine)
    batches = []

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

    def dense(self, layer, x, bias=None):
        rows = batches[-1]["rows"]
        if (
            width == 1
            or len(rows) != width
            or rows[0] <= 1
            or x.ndim != 2
            or len(x) != sum(rows)
        ):
            return linear(self, layer, x, bias)
        return torch.cat([linear(self, layer, part, bias) for part in x.split(rows)])

    records = {f"{label}-{i}": dict(i=i, ids=[], times=[]) for i in indexes}
    options = {k: params(length) for k in records}
    before = counters()
    prior = updated[0]
    phase[0] = label
    with (
        patch.object(NPUModelRunner, "prepare_inputs", observe),
        patch.object(Linear, "apply", dense),
    ):
        start = clock()
        for pos in range(0, len(indexes), width):
            for i in indexes[pos : pos + width]:
                key = f"{label}-{i}"
                records[key]["start"] = clock() - start
                engine.add_request(
                    key,
                    {
                        "prompt_token_ids": (
                            questions if questions is not None else prompt
                        )[i]
                    },
                    options[key],
                )
            while engine.has_unfinished_requests():
                n, replay = len(batches), graph.replay_count
                t = clock()
                events = engine.step()
                now = clock()
                for b in batches[n:]:
                    b.update(
                        wall=now - t,
                        end=now - start,
                        replay=graph.replay_count - replay,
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
                        if r["i"] == indexes[pos] and len(r["ids"]) in (1, 512, length):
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
    phase[0] = "gap"
    delta = {k: v - before[k] for k, v in counters().items()}
    save(label + "-batches.json", batches)
    save(
        label + ".json",
        dict(
            records=records,
            wall=now - start,
            transfers=delta,
            updates=updated[0] - prior,
            calls=[b.callback_count for b in graph.bindings.values()],
        ),
    )
    print("DONE", label, now - start, delta, flush=True)
    assert all(
        len(x["ids"]) == length and x["cached"] == 0 and x["finish"] == "length"
        for x in records.values()
    )
    assert all(
        not b["preempt"]
        and len(b["rows"]) == width
        and (all(b["pre"]) or (not any(b["pre"]) and b["replay"] == 1))
        for b in batches
    )
    assert delta["replay"] == len(indexes) // width * (length - 1)
    if width > 1:
        assert updated[0] - prior == 10 * len(indexes) * (length - 1)
        assert all(b.callback_count == delta["replay"] for b in graph.bindings.values())
    return [x["ids"] for x in records.values()]


def accuracy():
    from transformers import AutoTokenizer

    frozen = read("gsm.json")
    tok = AutoTokenizer.from_pretrained(config["model"], local_files_only=True)
    from prepare import score

    for width in plan["widths"]:
        label = "gsm" + str(width)
        questions = [x["prompt_ids"] for x in frozen[:width]]
        result = measure(label, width, 512, list(range(width)), True, questions)
        scores = []
        for row, ids in zip(frozen, result):
            stop = next(
                (i for i, v in enumerate(ids) if v in (248044, 248046)), len(ids)
            )
            answer = tok.decode(ids[:stop], skip_special_tokens=True)
            reason = "stop" if stop < len(ids) else "length"
            value, ok = score(answer, reason, row["gold"])
            scores.append(
                dict(
                    sample_id=row["sample_id"],
                    gold=row["gold"],
                    answer=answer,
                    stop=stop,
                    reason=reason,
                    value=value,
                    correct=ok,
                )
            )
        save(label + "-scores.json", scores)
        assert len(scores) == width and all(x["correct"] for x in scores)
        print(
            "SCORE", label, sum(x["correct"] for x in scores), len(scores), flush=True
        )


def execute():
    if Path("gsm.json").exists():
        accuracy()
    for trial in range(plan["trials"]):
        for width in plan["widths"][:: (-1 if trial % 2 else 1)]:
            if trial and width == 8:
                continue
            result = measure(
                f"b{width}-r{trial}", width, 1024, list(range(2 * width)), False
            )
            assert h["digest"](result) == read("expected.json")[str(width)]
            assert all(b.pending_loads is None for b in graph.bindings.values())


register = attention.register_task
linear = Linear.apply
captured = []
updated = [0]


@dataclass(frozen=True)
class BatchFIA:
    parent: object
    width: int

    def resolve(self, context):
        data = self.parent.resolve(context)
        assert len(data["actual_seq_lengths_kv"]) == self.width
        assert list(data["actual_seq_lengths"]) == list(range(1, self.width + 1))
        updated[0] += self.width
        return data


def register_batch(operation, kwargs, provider):
    if isinstance(provider, attention.FIAParamProvider) and kwargs["query"].shape[
        0
    ] in (8, 16):
        assert kwargs["input_layout"] == "TND" and kwargs["block_table"] is not None
        if torch.npu.is_current_stream_capturing():
            captured.append(str(provider.layer_name))
        provider = BatchFIA(provider, kwargs["query"].shape[0])
    return register(operation, kwargs, provider)


attention.register_task = register_batch
native = runpy.run_path("fixed_callback.py")
runpy.run_path("prefill.py")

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
    actual = [r.capacity for r in residents]
    save("capacities.json", actual)
    assert actual == [capacity] * 40
    save("init.json", dict(elapsed=clock() - t, capture=list(graph.capture_sizes)))

    assert sorted(graph.capture_sizes) == [1, 8, 16] and graph.streams
    layout = h["cache_layout"](engine)
    assert not engine.engine_core.engine_core.scheduler.vllm_config.cache_config.enable_prefix_caching
    save("capture.json", dict(layers=captured))
    execute()
finally:
    if engine is not None:
        torch.npu.synchronize()
        if "graph" in globals():
            native["release"](graph)
        engine.engine_core.shutdown()
        save(
            "shutdown.json",
            dict(streams=len(graph.streams), bindings=len(pool.bindings)),
        )
    stop.set()
    monitor.join(9)
