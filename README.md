# AscendMoE-Offload

基于 [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) 的 **Qwen3.6-35B-A3B** 单卡 BF16 推理，实测硬件为昇腾 910B2（64 GiB）。

60 GiB 路由专家权重常驻锁页主存，NPU 每层缓存 256 个专家中的 210 个。固定批次解码保留原始 Top-8 路由，四个 CPU 线程并行换入缺失权重，NPU 同时计算命中的专家。

## 单卡性能

### 固定长度生成

每条请求输入 4,096 个 token，输出 1,024 个 token。贪心解码，忽略 EOS，关闭前缀缓存和投机解码。

| Batch Size | E2E Output (tok/s) | Decode (tok/s) | TTFT P50 (s) | TPOT P50 (ms) |
| ---------- | ------------------ | -------------- | ------------ | ------------- |
| 8          | 130.249            | 145.121        | 6.480        | 55.143        |
| 16         | **182.260**        | 196.508        | 6.567        | 81.446        |

每轮两批，E2E 包含 Prefill、Decode 和批间等待。B8 测一轮，B16 取两轮算术平均值。[输入清单](benchmarks/uniform/manifest.json) · [计时数据](benchmarks/throughput.json)

## 安装与运行

按[实现方案](docs/guide.md#installation)安装依赖、准备权重并编译 vLLM-Ascend。

```bash
source "$HOME/ascend-moe/env.sh"

# 固定长度生成
bash "$project/benchmarks/uniform/run.sh" fixed

# 本地 OpenAI Chat 接口压测
bash "$project/benchmarks/uniform/run.sh" online
```

`online` 使用双流 H2D，支持动态批次。表中数据仅对应 `fixed`。

[运行参数](docs/guide.md#run) · [专家缓存](docs/guide.md#architecture) · [四线程 H2D](docs/guide.md#fixed-h2d) · [English](docs/guide.md#english) · [Apache-2.0](LICENSE)
