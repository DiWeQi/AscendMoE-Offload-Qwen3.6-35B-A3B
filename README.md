# AscendMoE-Offload · Qwen3.6-35B-A3B 单卡 BF16 推理

在一张 64 GiB Ascend 910B2 上运行原始 BF16 权重。系统将 60 GiB 路由专家权重保留在锁页主存，按实际路由换入 NPU。长上下文固定负载实测 **66.772 output tok/s**，计入 Prefill 和请求提交时间。

[实验报告](docs/benchmark.md) · [系统架构](docs/architecture.md) · [安装](docs/installation.md) · [复现实测](docs/benchmark.md#reproduce) · [English](docs/usage.md)

## 单卡实测

| 指标 | 结果 |
|---|---:|
| 每条输入 / 生成 | 65,536 / 1,024 tokens |
| 每条真实前缀命中 | 59,136 tokens（90.23%） |
| 端到端聚合吞吐 | **66.772 tok/s** |
| 含一次独立建缓存 | 47.128 tok/s |
| 纯 Decode 聚合吞吐 | 81.792 tok/s |
| 平均 TTFT / TPOT | 22.557 s / 97.830 ms |
| 采样峰值 HBM | 64,729 MiB |
| 与单请求参考逐 ID 一致 | 8,192 / 8,192 |

单个热缓存窗口，固定八行，五条不同输入加前三条重复，每行独立生成。结果适用于这组负载。未验证持续吞吐或通用任务精度等价。

## 核心设计

- [专家换入与双缓冲](docs/expert-offload.md)把长输入和逐步生成分开处理。Prefill 从驻留区和主存组装整层权重，Decode 按本层路由并集只补齐缺失专家。
- [按步衰减的缓存策略](docs/cache-policy.md)在 C++ 中维护每层热度、保护当前专家并选择换出对象。多行共用的专家在同一步仅计一次热度，所有路由位置仍各自参与计算。
- [图重放与同步](docs/graph-execution.md)通过固定地址的映射缓冲区连接动态专家选择和静态图。回调等待换入完成，再允许图读取映射。

上表来自 [910B2 补丁](patches/910b2.patch)和[独立 benchmark 扩展](benchmarks/decode/run.py)共同运行。扩展仅在测试进程中启用。主补丁保留通用 LRC 路径。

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
