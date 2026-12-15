# AscendMoE-Offload

**Qwen3.6-35B-A3B** 单卡 BF16 推理，基于 [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend)。实测硬件为一张昇腾 910B2（64 GiB）。

60 GiB 路由专家权重常驻主机内存。卡上每层缓存 256 个专家中的 210 个，解码时按原始 Top-8 路由换入缺失的专家。

## 单卡性能

### 固定长度生成

输入为 [vLLM 源码片段](benchmarks/uniform/manifest.json)。每条请求输入 4,096 个 token，输出 1,024 个 token，前缀缓存关闭。

| 并发数 | 整卡输出吞吐量 | 仅解码吞吐量 | 首个 token 延迟（P50） | 后续每个 token 耗时（P50） |
|---:|---:|---:|---:|---:|
| 8 | 81.813 tok/s | 87.395 tok/s | 6.465 秒 | 91.555 毫秒 |
| 16 | **100.774 tok/s** | 105.087 tok/s | 6.792 秒 | 152.289 毫秒 |

## 安装与运行

[技术指南](docs/guide.md) · [安装步骤](docs/guide.md#installation) · [运行参数](docs/guide.md#run) · [专家缓存](docs/guide.md#architecture)

```bash
source "$HOME/ascend-moe/env.sh"

# 固定长度生成
bash "$project/benchmarks/uniform/run.sh" fixed

# 本地 Chat 接口
bash "$project/benchmarks/uniform/run.sh" online
```

[English](docs/guide.md#english) · [Apache-2.0](LICENSE)
