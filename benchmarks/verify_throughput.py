"""Recompute aggregate throughput and latencies from the published timing extract."""

import json
from math import isclose
from pathlib import Path
from statistics import mean, median


def check(condition, label):
    if not condition:
        raise ValueError(label)


def main():
    data = json.loads(Path(__file__).with_name("throughput.json").read_bytes())
    check(data["slots"] == [210] * 40, "slots")
    check([w["width"] for w in data["windows"]] == [8, 16, 16], "windows")
    check(data["dtype"] == "bfloat16" and data["prefill_chunk"] == 512, "BF16 / 512")
    check(data["enable_prefix_caching"] is False, "prefix caching")
    for name in ("fixed", "online"):
        config = json.loads(
            (Path(__file__).parent / "uniform" / (name + ".json")).read_bytes()
        )
        offload = json.loads(
            (Path(__file__).parent / "uniform/additional_config.json").read_bytes()
        )["expert_offload_config"]
        check(offload["enabled"] and offload["num_device_experts"] == 210, name)
        check(
            config["dtype"] == data["dtype"]
            and config["long_prefill_token_threshold"] == data["prefill_chunk"],
            name,
        )
        check(
            config["enable_prefix_caching"] is False
            and config["speculative_config"] is None,
            name,
        )
    rates = []
    summaries = []
    for window in data["windows"]:
        width = window["width"]
        rows = window["requests"]
        check(len(rows) == width * 2, "two batches")
        check(all(r["cached"] == 0 and r["output"] == 1024 for r in rows), "tokens")
        check(window["replays"] == 2046 and window["min_free"] >= 0, "decode")
        end = window["elapsed_s"]
        check(0 < window["decode_s"] + window["prefill_s"] <= end, "wall clock")
        check(max(r["end_s"] for r in rows) == end, "last response")
        check(rows[width - 1]["end_s"] <= rows[width]["start_s"], "batch order")
        check(all(0 <= r["start_s"] < r["first_s"] < r["end_s"] for r in rows), "times")
        check(
            window["prefill_steps"] == 16
            and window["preemptions"] == window["fallbacks"] == 0,
            "execution",
        )
        rate = sum(r["output"] for r in rows) / end
        decode = width * window["replays"] / window["decode_s"]
        ttft = median(r["first_s"] - r["start_s"] for r in rows)
        tpot = median(1000 * (r["end_s"] - r["first_s"]) / 1023 for r in rows)
        print(
            f"B{width} {rate:.3f} tok/s, decode {decode:.3f}, P50 {ttft:.3f} s / {tpot:.3f} ms"
        )
        summaries.append((decode, ttft, tpot))
        rates.append(rate)
    print(f"B16 mean {mean(rates[1:]):.3f} tok/s")

    decode, ttft, tpot = map(mean, zip(*summaries[1:]))
    print(f"B16 mean decode {decode:.3f}, mean P50 {ttft:.3f} s / {tpot:.3f} ms")
    chat = data["chat"]
    check(chat["completed"] == 32 and chat["failed"] == 0, "HTTP requests")
    check(
        chat["max_concurrency"] == 8 and chat["output_lens"] == [128] * 32,
        "HTTP outputs",
    )
    check(
        len(chat["input_lens"]) == 32 and sum(chat["input_lens"]) == 16721,
        "HTTP inputs",
    )
    check(len(chat["ttfts"]) == len(chat["latencies"]) == 32, "HTTP timings")
    rate = sum(chat["output_lens"]) / chat["duration"]
    ttft = 1000 * mean(chat["ttfts"])
    tpot = mean(
        1000 * (latency - t) / 127
        for latency, t in zip(chat["latencies"], chat["ttfts"])
    )
    for key, value in (
        ("output_throughput", rate),
        ("mean_ttft_ms", ttft),
        ("mean_tpot_ms", tpot),
    ):
        check(isclose(value, chat[key]), key)
    print(f"Chat {rate:.3f} tok/s, mean {ttft:.2f} ms / {tpot:.2f} ms")


if __name__ == "__main__":
    main()
