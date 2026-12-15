# Qwen3.6-35B-A3B on one 64 GiB Ascend 910B2

The patch keeps 60 GiB of BF16 expert weights in pinned host memory. Each of the 40 MoE layers keeps a subset of its 256 routed experts on the NPU. During decode the router selects eight experts per layer. Each miss transfers 6 MiB from the host.

## Zero-prefix benchmarks

The optimized BF16 build reached **112.317 output tokens/s** at concurrency 16 (median of 112.040 and 112.594, 4,096 input and 1,024 generated tokens per request). A separate 32-request OpenAI Chat run at concurrency 8 reached **110.803 output tokens/s** with 128 generated tokens per request. Run `python benchmarks/verify_throughput.py` to check the [timing data](benchmark.md#throughput) offline. The published patch and warm-prefix runner below do not include the full optimized build.

## Fixed workload

One warm group of eight requests (five distinct prompts plus three repeats) produced **66.772 aggregate output tokens/s** including prefill. Each request reused 59,136 of 65,536 input tokens and generated 1,024 tokens. All 8,192 IDs matched the serial reference. This is a single measured window with the [benchmark extension](../benchmarks/decode/run.py). The standalone patch uses a separate policy. See the [report and reproduction steps](benchmark.md) or run `python benchmarks/verify.py` offline.

## Run a single request

Follow the [installation guide](installation.md) for the ARM64 development image, [Python dependencies](../requirements.txt), [checkpoint checksums](model.sha256) and [native build](installation.md#build). The tested configuration uses TP=PP=DP=1, Model Runner V2 and synchronous scheduling. Allow more than 60 GiB of host memory for the weights and runtime.

```bash
cd "$HOME/ascend-moe" &&
source ./env.sh &&
cd "$runtime" &&
python "$project/examples/check_env.py" &&
python "$project/examples/generate.py"
```

The example runs a short chat with a 512-token output cap. It does not benchmark the 65,536-token workload.

## Native extension check

`check_env.py` checks the source revisions, 17 patched files and registration of `_C_ascend.npu_gemma_rms_norm` before loading weights. If the native extension resolves to an older system install or reports `undefined symbol`, rebuild in the active environment. Keep the patched checkout first on `PYTHONPATH`.

## Numerical checks

In the [eight-step comparison](../benchmarks/numerics.json), grouped and per-expert matrix multiplication produced the same top token at every step. However, 1,903,713 of 1,986,560 BF16 logits differed bitwise, with a maximum absolute difference of 10.3125. This does not establish task-level accuracy equivalence. In a separate test, restoring a 1,408-token prefix reduced prefill from 2,048 to 640 tokens with bitwise-identical logits.
