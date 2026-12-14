"""Verify the patch, frozen inputs, token IDs and measured service window."""

import hashlib
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verify_source():
    patch = (root / "patches/910b2.patch").read_bytes()
    check(
        hashlib.sha256(patch).hexdigest()
        == "19e5321826e02ff8b9adc6f21102079b6054816fd03c48b4a419b9e9265d8082",
        "patch SHA256",
    )
    files = (root / "patches/source.sha256").read_text().splitlines()
    check(len(files) == patch.count(b"diff --git ") == 17, "manifest")
    digests = {Path(name).name: sha for sha, name in map(str.split, files)}
    for folder in ("src", "tests"):
        for path in (root / folder).glob("*.py"):
            check(
                hashlib.sha256(path.read_bytes()).hexdigest() == digests[path.name],
                path.name,
            )


def read(path):
    return json.loads(path.read_bytes())


def verify(data):
    import gzip
    from statistics import quantiles

    base = root / "benchmarks" / "decode"
    prompts = json.loads(gzip.decompress((base / "prompt-ids.json.gz").read_bytes()))
    manifest = read(base / "frozen.json")["requests"]
    refs = read(base / "reference.json")
    order = [0, 1, 2, 3, 4, 0, 1, 2]
    check(
        len(prompts["requests"]) == len(manifest) == 5 and len(refs) == 8, "input count"
    )
    for ids, item in zip(prompts["requests"], manifest):
        digest = hashlib.sha256(
            json.dumps(ids, separators=(",", ":")).encode()
        ).hexdigest()
        check(
            digest == item["sha256"]
            and len(ids) == 65536
            and ids[:59136] + [106] == prompts["warm"],
            "prompt",
        )
    group = data["b8"]
    steps = data["b8-batches"]
    check(len(steps) == 1028 and len(group["records"]) == 8, "schedule")
    for i, s in enumerate(steps):
        width = 1408 if i < 4 else 768 if i == 4 else 1
        check(
            s["rows"] == [width] * 8
            and s["pre"] == [i < 5] * 8
            and not s["preempt"]
            and s["replay"] == int(i >= 5),
            f"step {i}",
        )
        check(
            0 < s["wall"] <= s["end"] and (i == 0 or steps[i - 1]["end"] < s["end"]),
            "step wall",
        )
    check(
        data["b8-warm"]["rows"] == [1408] * 42 + [1]
        and data["b8-warm"]["initial"] == [0] * 40,
        "warmup",
    )
    check(
        data["check-calls"] == [64] * 40 and data["b8-calls"] == [1023] * 40,
        "callbacks",
    )
    check(data["shutdown"] == dict(streams=0, bindings=0), "shutdown")
    check(
        data["intervention"]["updates"] == 81840
        and data["intervention"]["split"] == 1150,
        "attention and linear",
    )
    tr = group["transfers"]
    check(tr["replay"] == 1023 and tr["resident_h2d"] % (6 << 20) == 0, "transfers")
    check(group["wall"] == steps[-1]["end"], "service window")
    gaps, ttft = [], []
    for i, j in enumerate(order):
        r = group["records"][f"b8-{i}"]
        check(r["ids"] == refs[j] == refs[i] and len(r["ids"]) == 1024, f"row {i} IDs")
        check(
            r["cached"] == 59136
            and r["finish"] == "length"
            and r["end"] == group["wall"],
            f"row {i} finish",
        )
        t = r["times"]
        check(
            t == [s["end"] for s in steps[4:]] and 0 <= r["start"] < t[0],
            f"row {i} times",
        )
        ttft.append(t[0] - r["start"])
        gaps.append([(b - a) * 1000 for a, b in zip(t, t[1:])])
    q = list(
        map(mean, zip(*(quantiles(row, n=100, method="inclusive") for row in gaps)))
    )
    wall = group["wall"]
    decode = sum(s["wall"] for s in steps[5:])
    print(f"8192/8192 IDs matched | {wall:.6f} s | {8192 / wall:.3f} output tok/s")
    print(
        f"With warmup {8192 / (wall + data['b8-warm']['warm_s']):.3f} | decode only {8184 / decode:.3f} tok/s"
    )
    print(
        f"TTFT {mean(ttft):.3f} s | TPOT {mean(map(mean, gaps)):.3f} ms | ITL {q[49]:.3f}/{q[94]:.3f}/{q[98]:.3f} ms"
    )
    print(
        f"Peak {max(data['samples_mib'])} MiB | min free blocks {min(s['free'] for s in steps)} | loads {tr['resident_h2d'] // (6 << 20)}"
    )


if __name__ == "__main__":
    import csv
    import sys

    verify_source()
    if len(sys.argv) == 1:
        data = read(root / "benchmarks/measurements.json")
    elif len(sys.argv) == 2:
        folder = Path(sys.argv[1])
        data = {
            key: read(folder / (key + ".json"))
            for key in [
                "b8",
                "b8-warm",
                "b8-batches",
                "b8-calls",
                "init",
                "shutdown",
                "intervention",
                "check-calls",
            ]
        }
        with (folder / "card.csv").open() as f:
            data["samples_mib"] = [int(x["used_mib"]) for x in csv.DictReader(f)]
    else:
        sys.exit("Usage: python benchmarks/verify.py [run_directory]")
    verify(data)
