import os
from vllm import LLM, SamplingParams

model_dir = os.environ["MODEL_DIR"]
llm = LLM(
    model=model_dir,
    tokenizer=model_dir,
    dtype="bfloat16",
    load_format="safetensors",
    language_model_only=True,
    tensor_parallel_size=1,
    enforce_eager=False,
    max_model_len=66560,
    max_num_batched_tokens=2048,
    max_num_seqs=1,
    kv_cache_memory_bytes=3 * 1024**3,
    enable_prefix_caching=True,
    mamba_cache_mode="align",
    block_size=1408,
    mamba_block_size=1408,
    async_scheduling=False,
    disable_log_stats=True,
    speculative_config=None,
    compilation_config={
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1],
    },
    additional_config={
        "expert_offload_config": {
            "enabled": True,
            "num_device_experts": 192,
        },
    },
)
result = llm.generate(
    ["Explain the difference between prefill and decode."],
    SamplingParams(temperature=0, max_tokens=64, seed=0),
)
print(result[0].outputs[0].text)
