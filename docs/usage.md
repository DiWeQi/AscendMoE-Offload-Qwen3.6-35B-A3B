# Qwen3.6-35B-A3B on one 64 GiB Ascend 910B2

The patch keeps 60 GiB of BF16 expert weights in pinned host memory. Each of the 40 MoE layers keeps a subset of its 256 routed experts on the NPU. During decode the router selects eight experts per layer. Each miss transfers 6 MiB from the host.

## Zero-prefix benchmarks

Each of the 40 layers keeps **210 BF16 experts** on the NPU. Prefill uses a 512-token chunk limit and two buffers of 46 experts each. Cache replacement uses live routing decisions with a fixed capacity per layer.

For 4,096 input and 1,024 generated tokens per request, aggregate throughput was **81.813 output tokens/s** at concurrency 8 and **100.774** at concurrency 16 (mean of 99.995 and 101.553). The separate 32-request OpenAI Chat run at concurrency 8 reached **105.459 output tokens/s**. Peak memory in a separate direct B16 start left only 119 MiB free.

After [installation](installation.md), source the project environment, then run one workload at a time on an idle card. The fixed workload reconstructs prompts from the pinned local vLLM Git checkout. Set `GSM8K_TEST` to a local GSM8K main test JSONL file to include the accuracy checks before timing. Set `MOE_CPUS` to a valid local CPU list to pin the process (96–119 on the test host).

```bash
source "$HOME/ascend-moe/env.sh"
bash "$project/benchmarks/uniform/run.sh" fixed
bash "$project/benchmarks/uniform/run.sh" online
```

Run `python benchmarks/verify_throughput.py` to check the [timing data](benchmark.md#throughput) offline.

## Historical 192-slot warm-prefix workload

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

This standalone example uses 192 slots and a 512-token output cap. Use the online command above for the uniform 210-slot configuration with 512-token prefill chunks.

## Native extension check

`check_env.py` checks the source revisions, 17 patched files and registration of `_C_ascend.npu_gemma_rms_norm` before loading weights. If the native extension resolves to an older system install or reports `undefined symbol`, rebuild in the active environment. Keep the patched checkout first on `PYTHONPATH`.

## Numerical checks

In the [eight-step comparison](../benchmarks/numerics.json), grouped and per-expert matrix multiplication produced the same top token at every step. However, 1,903,713 of 1,986,560 BF16 logits differed bitwise, with a maximum absolute difference of 10.3125. This does not establish task-level accuracy equivalence. In a separate test, restoring a 1,408-token prefix reduced prefill from 2,048 to 640 tokens with bitwise-identical logits.
