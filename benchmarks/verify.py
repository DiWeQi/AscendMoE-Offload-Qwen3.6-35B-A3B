"""Verify the archived patch and recompute the six benchmark rows with Python 3."""

import hashlib
import json
import math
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


def summarize(name, run):
    rows = run["requests"]
    check(len(rows) == run["completed"] == 5 and run["outputs"] == 5120, name)
    for i, row in enumerate(rows):
        check(row["cached"] == (0 if name == "cold192" else 59136), name)
        check(row["end"] > row["start"] >= (rows[i - 1]["end"] if i else 0), name)
        check(
            math.isclose(row["end"] - row["start"], row["elapsed_s"], abs_tol=1e-6),
            name,
        )
        check(
            math.isclose(
                (row["elapsed_s"] - row["ttft_s"]) * 1000 / 1023,
                row["tpot_ms"],
                abs_tol=1e-5,
            ),
            name,
        )
    wall = rows[-1]["end"] - rows[0]["start"]
    metrics = {
        key: mean(row[key] for row in rows)
        for key in ("ttft_s", "tpot_ms", "elapsed_s")
    }
    metrics.update(
        wall_s=wall,
        hit_rate=mean(row["cached"] for row in rows) / 65536,
        output_tok_s=5120 / wall,
    )
    for key, value in metrics.items():
        check(math.isclose(value, run[key], abs_tol=1e-6), f"{name}: {key}")
    return metrics


if __name__ == "__main__":
    verify_source()
    data = json.loads((root / "benchmarks/measurements.json").read_bytes())
    check(
        set(data)
        == {"baseline", "hot192", "sweep128", "sweep160", "sweep192", "cold192"},
        "runs",
    )
    print("run       TTFT(s) TPOT(ms) elapsed(s)   tok/s  hit(%)")
    for label, run in data.items():
        m = summarize(label, run)
        print(
            f"{label:10} {m['ttft_s']:6.3f} {m['tpot_ms']:8.3f} {m['elapsed_s']:10.3f} {m['output_tok_s']:7.3f} {100 * m['hit_rate']:7.3f}"
        )
