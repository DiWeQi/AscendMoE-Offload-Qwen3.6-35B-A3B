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
try:
    result = llm.chat(
        [
            {
                "role": "user",
                "content": "Explain the difference between prefill and decode in two sentences.",
            }
        ],
        sampling_params=SamplingParams(temperature=0, max_tokens=512, seed=0),
        chat_template_kwargs={"enable_thinking": False},
    )
    output = result[0].outputs[0]
    print(output.text)
    print(f"finish_reason={output.finish_reason} tokens={len(output.token_ids)}")
finally:
    llm.llm_engine.engine_core.shutdown()
