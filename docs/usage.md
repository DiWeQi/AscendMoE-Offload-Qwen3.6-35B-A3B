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

## Native extension check

`check_env.py` checks the source revisions, 17 patched files and registration of `_C_ascend.npu_gemma_rms_norm` before loading weights. If the native extension resolves to an older system install or reports `undefined symbol`, rebuild in the active environment. Keep the patched checkout first on `PYTHONPATH`.

## Expert offload parameters

Both modes use [one default configuration](../benchmarks/uniform/additional_config.json). To supply the same value explicitly, pass `--additional-config '{"expert_offload_config":{"enabled":true,"num_device_experts":210}}'` after the mode. The fixed runner passes this object as the vLLM Python `additional_config` argument. Online mode forwards the JSON to vLLM serve.

The benchmark requires exact routing and enabled offload. It accepts 128–255 slots per layer to cover the B16 Top-8 union. Only 210 was validated for this release. Check available device memory before changing capacity. The 512-token prefill threshold is independent of the slot count.
