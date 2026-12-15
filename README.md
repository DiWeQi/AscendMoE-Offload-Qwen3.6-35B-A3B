# AscendMoE-Offload · Qwen3.6-35B-A3B 单卡 BF16 推理

在一张 64 GiB Ascend 910B2 上运行原始 BF16 权重。系统将 60 GiB 路由专家权重保留在锁页主存，按实际路由换入 NPU。关闭前缀缓存，16 并发代码续写（4,096 输入 + 1,024 输出）的端到端吞吐为 **112.317 output tok/s**（两轮中位数）。另一次 8 并发 OpenAI Chat 短请求测试达到 **110.803 output tok/s**。

[实验报告](docs/benchmark.md) · [系统架构](docs/architecture.md) · [安装](docs/installation.md) · [核对吞吐](docs/benchmark.md#throughput) · [English](docs/usage.md)

## 单卡实测

### 4,096 输入 + 1,024 输出 · 前缀命中率 0%

| 并发 | 端到端吞吐（tok/s） | 纯 Decode（tok/s） | TTFT P50（s） | TPOT P50（ms） |
|---|---:|---:|---:|---:|
| 8 | **91.456** | 98.739 | 6.667 | 81.038 |
| 16（第一轮） | **112.040** | 117.631 | 7.054 | 136.043 |
| 16（第二轮） | **112.594** | 118.252 | 7.065 | 135.328 |

每轮连续运行两批，按实际生成的 token 总数除以首次提交前到末条输出返回的墙钟时间计算，含 Prefill、Decode、等待和批间间隔。两轮 16 并发各生成 32,768 个 token。每轮重置专家驻留，批间保留。无抢占或图回退。

优化版按层分配平均 210 个槽位，采用紧凑补集双缓冲、C++ 双流换入和 Decode ACL Graph。整卡采样峰值 65,162 MiB，仅余 374 MiB。独立 GSM8K 小样本分别答对 8/8 和 16/16，两组共用前 8 题。

### OpenAI Chat · 8 并发，32 个请求

随机输入标称 512，套用聊天模板后平均 522.53 个 token，每条实际输出 128 个。客户端用时 36.967 秒，输出吞吐 **110.803 tok/s**，平均首字延迟 2.580 秒，平均 TPOT 52.42 毫秒。该测试使用 HTTP 持续补位，与上表的进程内固定批次单独计量。

[测试条件与历史对照](docs/benchmark.md#throughput) · [脱敏计时数据](benchmarks/throughput.json)。运行 `python benchmarks/verify_throughput.py` 可离线复算以上结果。上述成绩来自独立优化版，当前公开主补丁和下方长上下文脚本不包含该版的全部优化。

### 65,536 输入 + 1,024 输出 · 前缀命中率 90.23%

| 并发 | 端到端吞吐（tok/s） | 纯 Decode（tok/s） | TTFT P50（s） | TPOT P50（ms） |
|---|---:|---:|---:|---:|
| 8 | **66.772** | 81.792 | 22.557 | 97.830 |

每条输入实际命中 59,136 tokens。计入一次独立的前缀缓存构建后，端到端吞吐为 47.128 tok/s。采样峰值 HBM 为 64,729 MiB。逐 ID 一致性以单请求输出为参考。

## 核心设计

- [专家换入与双缓冲](docs/expert-offload.md)把长输入和逐步生成分开处理。公开主补丁的 Prefill 从驻留区和主存组装整层权重，Decode 按本层路由并集只补齐缺失专家。
- [按步衰减的缓存策略](docs/cache-policy.md)在 C++ 中维护每层热度、保护当前专家并选择换出对象。多行共用的专家在同一步仅计一次热度，所有路由位置仍各自参与计算。
- [图重放与同步](docs/graph-execution.md)通过固定地址的映射缓冲区连接动态专家选择和静态图。回调等待换入完成，再允许图读取映射。

长上下文测试结果来自 [910B2 补丁](patches/910b2.patch)和[独立 benchmark 扩展](benchmarks/decode/run.py)共同运行。扩展仅在测试进程中启用。主补丁保留通用 LRC 路径。

## 安装后运行

按[安装说明](docs/installation.md)准备模型和原生库。复现长上下文实验使用下列命令。

```bash
source "$HOME/ascend-moe/env.sh" &&
bash "$project/benchmarks/decode/run.sh"
```

无需 NPU 即可在仓库根目录核对冻结输入、逐 Token 输出、批次和耗时。

```bash
python benchmarks/verify.py
```

[短对话示例](examples/generate.py)使用主补丁。运行方法见[使用说明](docs/usage.md)。项目基于 [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/tree/636376f5eefbe14264369c2acc929db0e64b18f9)，采用 [Apache-2.0](LICENSE)。
