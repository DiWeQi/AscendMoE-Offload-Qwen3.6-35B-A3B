"""Single loopback vLLM serve + vLLM bench serve, lifecycle scoped to this process."""

import json
import os
import shlex
import signal
import socket
import subprocess as sp
import sys
import time
import urllib.request
from pathlib import Path

cfg = json.loads(Path("config.json").read_text())
plan = json.loads(Path("plan.json").read_text())
alias = "qwen36-bf16"
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = str(sock.getsockname()[1])
base = "http://127.0.0.1:" + port
server = [
    sys.executable,
    "-m",
    "vllm.entrypoints.cli.main",
    "serve",
    cfg["model"],
    "--host",
    "127.0.0.1",
    "--port",
    port,
    "--served-model-name",
    alias,
    "--dtype",
    "bfloat16",
    "--tensor-parallel-size",
    "1",
    "--max-model-len",
    "8192",
    "--max-num-seqs",
    "8",
    "--gpu-memory-utilization",
    "0.90",
    "--trust-remote-code",
    "--language-model-only",
    "--no-enable-prefix-caching",
    "--no-async-scheduling",
    "--max-num-batched-tokens",
    "8192",
    "--long-prefill-token-threshold",
    "512",
    "--kv-cache-memory-bytes",
    str(cfg["kv_cache_memory_bytes"]),
    "--block-size",
    "1280",
    "--mamba-cache-mode",
    "none",
    "--additional-config",
    json.dumps(cfg["additional_config"]),
    "--compilation-config",
    json.dumps(cfg["compilation_config"]),
    "--load-format",
    "safetensors",
]

bench = [
    sys.executable,
    "client.py",
    "bench",
    "serve",
    "--backend",
    "openai-chat",
    "--base-url",
    base,
    "--endpoint",
    "/v1/chat/completions",
    "--model",
    alias,
    "--served-model-name",
    alias,
    "--tokenizer",
    cfg["model"],
    "--trust-remote-code",
    "--dataset-name",
    "random",
    "--random-input-len",
    "512",
    "--random-output-len",
    "128",
    "--num-prompts",
    "32",
    "--max-concurrency",
    "8",
    "--ignore-eos",
    "--seed",
    "1234",
    "--metric-percentiles",
    "50,90,99",
    "--save-result",
    "--save-detailed",
    "--result-dir",
    ".",
    "--result-filename",
    "bench.json",
]
Path("commands.txt").write_text(shlex.join(server) + "\n" + shlex.join(bench) + "\n")
start = time.monotonic()
proc = sp.Popen(
    server, stdout=open("server.log", "wb"), stderr=sp.STDOUT, start_new_session=True
)
try:
    while proc.poll() is None and time.monotonic() - start < 900:
        try:
            with urllib.request.urlopen(base + "/health", timeout=3) as resp:
                if resp.status == 200:
                    break
        except OSError:
            pass
        time.sleep(2)
    else:
        raise RuntimeError("server did not become ready")
    print("READY", time.monotonic() - start, flush=True)
    for phase in ["before", "after"]:
        with urllib.request.urlopen(base + "/metrics", timeout=10) as resp:
            Path(phase + ".metrics").write_bytes(resp.read())
        if phase == "before":
            sp.run(
                bench,
                stdout=open("bench.log", "wb"),
                stderr=sp.STDOUT,
                timeout=1200,
                check=True,
            )
    result = json.loads(Path("bench.json").read_text())
    print(
        "RESULT",
        result["completed"],
        result["total_output_tokens"],
        result["output_throughput"],
        flush=True,
    )
    assert result["completed"] == 32 and result["total_output_tokens"] == 4096
finally:
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(100)
        except sp.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(60)
    print("SERVER_EXIT", proc.returncode, flush=True)
