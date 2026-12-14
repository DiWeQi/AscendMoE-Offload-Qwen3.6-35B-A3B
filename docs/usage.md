# Qwen3.6-35B-A3B on one 64 GiB Ascend 910B2

The patch keeps 60 GiB of BF16 expert weights in pinned host memory. Each of the 40 MoE layers keeps a subset of its 256 routed experts on the NPU. During decode the router selects eight experts per layer. Each miss transfers 6 MiB from the host.

## Throughput and HBM

The [benchmark](../benchmarks/measurements.json) uses one active request at a time, 65,536 input tokens and 1,024 output tokens per request. The runs below use the same patch, a 3 GiB KV/GDN budget and synchronous single-row graph replay. A warm request reuses 59,136 input tokens.

| Slots per layer | Prefix hit rate | Peak HBM (MiB) | TTFT (s) | TPOT (ms) | Output tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 90.23% | 46,530 | 11.240 | 57.428 | 14.627 |
| 160 | 90.23% | 54,209 | 8.669 | 49.603 | 17.231 |
| 192 | 90.23% | 61,890 | 7.078 | 47.154 | 18.506 |
| 192 | 0% | 61,890 | 65.956 | 47.283 | 8.955 |

Increasing `num_device_experts` from 128 to 192 raised throughput by 26.5% at a cost of 15 GiB of HBM. With 192 slots, clearing the prefix cache before each request added nearly 59 seconds to first-token latency but changed TPOT by less than 0.2 ms.

Each run includes five serial requests after warmup. Throughput is the total output token count divided by wall time from the first submission to the last completion, including prefill and submission gaps. It excludes initialization, warmup and HTTP overhead. A separate warm run at 192 slots reached 19.399 tokens/s. Run `python benchmarks/verify.py` from this repository to recompute the results without an NPU.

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
