# AscendMoE-Offload · Qwen3.6-35B-A3B on a single Ascend 910B2

This candidate runs the text decoder of Qwen3.6-35B-A3B on one 64 GiB Ascend 910B2. It keeps a complete, prepared BF16 copy of the routed experts in pinned host memory. Each MoE layer stores a configurable number of resident experts on the NPU. The default configuration leaves expert offload disabled.

## Requirements

For a new machine, start with the [installation guide (Chinese, with Bash commands)](installation.md). The tested ARM64 image already included CANN, ATB and the pinned vLLM core. The [requirements file](../requirements.txt) pins nine additional or replacement wheels for CPython 3.12, not a complete bare-OS installation. In the guide's virtual environment, run `python -m pip install --no-deps --require-hashes -r requirements.txt` from this repository, then build the native operators. The optional CPU workaround is only for containers exposing the wrong CPU architecture.

- Use vLLM-Ascend `636376f5eefbe14264369c2acc929db0e64b18f9` with the full candidate patch, and vLLM `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`. The patch SHA-256 is `19e5321826e02ff8b9adc6f21102079b6054816fd03c48b4a419b9e9265d8082`.
- Use the original BF16 safetensors snapshot with the matching tokenizer. The model directory must end in `345d467b117d1fd5eda9b879a5988de9ae5f47a7`. The loader checks the directory name, architecture, tensor shapes and checkpoint index. These checks alone do not authenticate the files.
- Provide 60 GiB of pinned host storage for the expert payload alone. Allow additional memory for the runtime, file cache, loading buffers and other model components. A 64 GiB container limit has shown memory pressure in earlier runs. Check host and accelerator headroom on the target system.
- Use one worker with TP, PP and DP set to one. The tested graph setup uses Model Runner V2, synchronous scheduling and a single decode row. Disable quantization, expert parallelism, speculative decoding, DSpark routing and sleep mode.

## Native extension check

A Git checkout contains source files. The Ascend worker also loads compiled operators. Follow the [source integration](installation.md#source) and [native build](installation.md#build) steps in the same Python environment you will use for inference.

- Build the pinned checkout with its [build instructions](https://github.com/vllm-project/vllm-ascend/tree/636376f5eefbe14264369c2acc929db0e64b18f9) and matching Python, PyTorch, torch_npu and CANN. Keep the patched checkout first on `PYTHONPATH`.
- If you already have a compatible build, place or symlink its matching native files into the checkout's `vllm_ascend/` package. The tested setup used `vllm_ascend_C.*.so`, `libvllm_ascend_kernels.so` and `libengram_hixl.so` from one build. Keep them together. The repository distributes no binaries.
- Run the check below in a fresh Python process. Inspect the resolved extension path. An older system installation can supply a different binary even when Python loads the patched source. An `undefined symbol` error indicates a linking problem. Check the first import error and rebuild against the active environment before retrying.

## Run a single request

With `project` pointing to this repository and `MODEL_DIR` set to the local snapshot, run the following from the patched checkout.

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python "$project/examples/check_env.py" && python "$project/examples/generate.py"
```

The check prints runtime versions, compares Git revisions where available, verifies the 17 patched files and imports the native extension to check registration of `_C_ascend::npu_gemma_rms_norm`. For a package without Git metadata, verify its revision separately. This check loads no model weights and does not execute a kernel.

The example requests a two-sentence answer with thinking disabled and a 512-token limit. It prints the finish reason and generated token count. A finish reason of `length` means the output reached the cap. The example closes the in-process engine in `finally` to release communication groups before Python finalization. Check stderr for shutdown errors even if generation completed.

## Choose a slot count

`num_device_experts` is the capacity **per MoE layer**. This model routes to eight of 256 experts, so the accepted range is 8 through 255. Configuration validation does not guarantee a fit in HBM. Each additional slot per layer costs about 240 MiB across all 40 layers. Increasing the slot count leaves the full host copy unchanged.

| Slots per layer | Peak HBM (MiB) | Remaining HBM (MiB) | Decode tokens/s | End-to-end output tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 46530 | 19006 | 17.413 | 14.627 |
| 160 | 54209 | 11327 | 20.160 | 17.231 |
| 192 | 61890 | 3646 | 21.207 | 18.506 |

These measurements used the same patch and a 3 GiB KV/GDN budget. Each run warmed the prefix once, then processed five serial requests with 65,536 input and 1,024 output tokens each. Each request reused 59,136 input tokens. End-to-end throughput includes prefill and submission gaps. Decode throughput uses the 1,023 intervals after each first token. Initialization and warmup are excluded. The example above is a smoke test and uses a different workload.

## Execution and limitations

The loader prepares transposed BF16 expert weights in 32-expert chunks. Prefill fills two alternating full-layer buffers from resident NPU slots and host weights. Decode deduplicates selected experts, uses the LRC policy to choose victims, waits for previous readers, and publishes updated slot mappings after transfers complete. The single-row graph updates only selected entries in the host map and transfers the complete map to the device. Multi-row graphs keep the padding-aware path.

The 910B2 path uses grouped matrix multiplication and combines ranked contributions in FP32. In the [eight-step checks](../benchmarks/numerics.json), the independent per-expert ND reference used the same token history as the candidate. Top-1 matched at every step, although 1,903,713 of 1,986,560 BF16 logits differed in bit pattern (maximum absolute difference 10.3125). Separately, restoring a 1,408-token prefix reduced prefill from 2,048 to 640 tokens and preserved all logits bit for bit. Matching greedy tokens on the reported requests does not establish task-level equivalence. Hardware validation covers the 910B2 only. Ascend 950 coverage is limited to software checks. The paired full-residency accuracy evaluation remains outstanding.
 
## Callback failures

If a BF16 graph callback fails, it attempts to print a traceback and a `BF16_GRAPH_ABORT` line with the layer number to standard error, then calls `os._exit(73)`. With in-process execution, this terminates the entire application. Python cleanup handlers do not run. Discard the interrupted request, check device ownership and restart with a fresh engine. A CPU subprocess test covered invalid batch and route inputs. Device recovery after a callback failure remains unverified.
