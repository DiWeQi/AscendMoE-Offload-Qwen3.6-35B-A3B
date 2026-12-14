# AscendMoE-Offload：Qwen3.6-35B-A3B 单卡昇腾 910B2 推理

Qwen3.6-35B-A3B 的路由专家权重占 60 GiB，几乎用满一张 64 GiB 910B2。这个 vLLM-Ascend 补丁把完整的 BF16 专家权重放在锁页主存中，NPU 只保留每层的一部分专家，按路由结果换入缺失的权重。

单请求输入 65,536 个 token、输出 1,024 个 token，每层驻留 192 个专家时，前缀命中率 90.23% 的两轮端到端吞吐分别为 **19.399 和 18.506 tok/s**。每条请求前清空前缀缓存后，吞吐为 **8.955 tok/s**。

[安装](docs/installation.md) · [Python 依赖](requirements.txt) · [补丁](patches/910b2.patch) · [逐请求数据](benchmarks/measurements.json) · [English](docs/usage.md)

## 驻留容量与吞吐

每个 Slot 存放一个专家的权重。固定 KV/GDN 预算为 3 GiB，使用同一版补丁，只改变每层的 Slot 数。每条请求复用 59,136 个输入 token。

| 每层 Slot | 峰值 HBM (MiB) | TTFT (s) | TPOT (ms) | 端到端输出 (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 46,530 | 11.240 | 57.428 | 14.627 |
| 160 | 54,209 | 8.669 | 49.603 | 17.231 |
| 192 | 61,890 | 7.078 | 47.154 | 18.506 |

从 128 增至 192 Slot，峰值 HBM 增加 15 GiB，吞吐提高 26.5%。其中前 32 个额外 Slot 带来 2.604 tok/s，后 32 个带来 1.275 tok/s。192 Slot 下，峰值时只剩 3,646 MiB HBM。

## 前缀缓存的影响

同为 192 Slot，清空前缀缓存后，首 token 延迟从 7.078 秒增至 65.956 秒，后续每个 token 的平均耗时只增加了约 0.13 毫秒。吞吐差距主要来自 Prefill。

| 运行 | 每层 Slot | KV/GDN | 峰值 HBM (MiB) | 前缀命中率 | TTFT (s) | TPOT (ms) | 端到端输出 (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 容量对照 | 192 | 3 GiB | 61,890 | 90.23% | 7.078 | 47.154 | 18.506 |
| 逐请求清缓存 | 192 | 3 GiB | 61,890 | 0% | 65.956 | 47.283 | 8.955 |
| 首轮独立测量 | 192 | 3 GiB | 61,890 | 90.23% | 7.095 | 44.648 | 19.399 |
| 历史实现 | 128 | 8 GiB | 51,708 | 90.23% | 10.637 | 55.830 | 15.111 |

首轮和容量对照是两次独立测量。历史实现的缓存预算不同，不用于计算 Slot 扩容收益。

### 测量方法

单卡 TP=1，Model Runner V2 同步单行图，每批最多 2,048 个 token。每组预热一次，再串行处理 5 条请求。端到端吞吐用 5,120 个输出 token 除以从首条提交到末条完成的总时间，含 Prefill 和请求间隔，不含初始化、预热和 HTTP 开销。TPOT 取每条请求首 token 后 1,023 个间隔的均值，再对 5 条请求取平均。

在项目根目录运行以下命令，可用 Python 标准库从 30 条请求记录复算六组指标，并校验补丁和源码快照。HBM 峰值来自设备采样。

```bash
python benchmarks/verify.py
```

## 专家权重如何换入

- **Prefill**：长输入会用到大量专家。[双缓冲专家池](src/bf16_expert_pool.py)交替组装整层权重，已驻留部分从 NPU 复制，其余从主存传入。
- **Decode**：每层从 256 个专家中选 8 个。[驻留表](src/sync_expert_offload_method.py#L290)保留本步命中的专家，先填空槽，满后按 LRC 策略替换。若命中 7 个，本层只需传入 1 个专家，即 6 MiB。
- **图重放**：[单行图](src/bf16_decode_graph.py#L183)使用固定缓冲区。替换前等待旧权重读完，传输完成后更新映射。Grouped MatMul 的输出按路由顺序用 FP32 合并。

每层多保留一个专家，40 层共增加 240 MiB HBM。主存始终保留完整的 60 GiB 专家权重。

## 安装后运行

先按[安装说明](docs/installation.md)准备模型和编译原生扩展。以下命令使用默认工作目录，运行一个短对话，最多生成 512 个 token。它不复现上表的长上下文负载。

```bash
cd "$HOME/ascend-moe" &&
source ./env.sh &&
cd "$runtime" &&
python "$project/examples/check_env.py" &&
python "$project/examples/generate.py"
```

[功能测试](docs/installation.md#tests)覆盖专家传输、映射和 GDN。[八步数值对照](benchmarks/numerics.json)中，分组矩阵乘与逐专家参考的 Top-1 均一致，但 BF16 logits 存在差异，不能据此推断任务精度等价。

基于 [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/tree/636376f5eefbe14264369c2acc929db0e64b18f9) · [Apache-2.0](LICENSE)
