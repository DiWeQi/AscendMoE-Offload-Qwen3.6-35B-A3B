# AscendMoE-Offload · Qwen3.6-35B-A3B 单卡 BF16 推理

在一张 64 GiB Ascend 910B2 上运行原始 BF16 权重。系统将 60 GiB 路由专家权重保留在锁页主存，按实际路由换入 NPU。关闭前缀缓存，16 并发代码续写（4,096 输入 + 1,024 输出）的端到端吞吐为 **100.774 output tok/s**（两轮均值）。另一次 8 并发 OpenAI Chat 短请求测试达到 **105.459 output tok/s**。

[实验报告](docs/benchmark.md) · [系统架构](docs/architecture.md) · [安装](docs/installation.md) · [核对吞吐](docs/benchmark.md#throughput) · [English](docs/usage.md)

## 单卡实测

### 4,096 输入 + 1,024 输出 · 前缀命中率 0%

| 并发 | 端到端吞吐（tok/s） | 纯 Decode（tok/s） | TTFT P50（s） | TPOT P50（ms） |
|---|---:|---:|---:|---:|
| 8 | **81.813** | 87.395 | 6.465 | 91.555 |
| 16 | **100.774** | 105.087 | 6.792 | 152.289 |

16 并发各列取两轮实测的算术平均值，延迟先按轮计算 P50。每轮连续运行两批，按实际生成的 token 总数除以首次提交前到末条输出返回的墙钟时间计算，含 Prefill、Decode、等待和批间间隔。两轮 16 并发各生成 32,768 个 token。每轮重置专家驻留，批间保留。无抢占或图回退。

40 层各固定 **210 个专家槽位**，Prefill 分块为 **512 token**。每层按实时路由替换驻留专家，容量保持不变。系统采用紧凑补集双缓冲、C++ 双流换入和 Decode ACL Graph。整卡采样峰值 64,753 MiB，剩余 783 MiB。另一次直接启动 16 并发时仅剩 119 MiB。独立 GSM8K 小样本分别答对 8/8 和 16/16，两组共用前 8 题。

### 65,536 输入 + 1,024 输出 · 前缀命中率 90.23%

| 并发 | 端到端吞吐（tok/s） | 纯 Decode（tok/s） | TTFT P50（s） | TPOT P50（ms） |
|---|---:|---:|---:|---:|
| 8 | **66.772** | 81.792 | 22.557 | 97.830 |

本组使用每层 192 个槽位的版本。每条输入命中 59,136 个 token，表中吞吐不含前缀缓存构建时间。采样峰值 HBM 为 64,729 MiB。逐 ID 一致性以单请求输出为参考。

## 核心设计

- [专家换入与双缓冲](docs/expert-offload.md)把长输入和逐步生成分开处理。均匀 210 版本为 Prefill 预取每层剩余的 46 个专家，分组计算后合并。Decode 按本层路由并集只补齐缺失专家。
- [按步衰减的缓存策略](docs/cache-policy.md)在 C++ 中维护每层热度、保护当前专家并选择换出对象。多行共用的专家在同一步仅计一次热度，所有路由位置仍各自参与计算。
- [图重放与同步](docs/graph-execution.md)通过固定地址的映射缓冲区连接动态专家选择和静态图。回调等待换入完成，再允许图读取映射。

均匀 210 使用[独立运行入口](benchmarks/uniform/run.sh)。上表 65,536 输入的历史结果来自 [910B2 补丁](patches/910b2.patch)和[独立 benchmark 扩展](benchmarks/decode/run.py)共同运行。扩展仅在测试进程中启用。主补丁保留通用 LRC 路径。

## 安装后运行

按[安装说明](docs/installation.md)准备模型和原生库。复现均匀 210 时，先确认单卡空闲。以下两个命令分别运行固定批次与本机在线测试。

```bash
source "$HOME/ascend-moe/env.sh" &&
bash "$project/benchmarks/uniform/run.sh" fixed
bash "$project/benchmarks/uniform/run.sh" online
```

[复现说明](docs/benchmark.md#uniform-run)列出绑核与可选精度检查。历史 192 槽位长上下文入口保留在 [benchmarks/decode](benchmarks/decode/run.sh)。

在仓库根目录离线复算均匀 210 计时和长上下文历史结果，无需 NPU。

```bash
python benchmarks/verify_throughput.py
python benchmarks/verify.py
```

[短对话示例](examples/generate.py)沿用主补丁的 192 槽位配置。均匀 210 的在线入口见 [benchmarks/uniform](benchmarks/uniform/run.sh)。运行方法见[使用说明](docs/usage.md)。项目基于 [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/tree/636376f5eefbe14264369c2acc929db0e64b18f9)，采用 [Apache-2.0](LICENSE)。
