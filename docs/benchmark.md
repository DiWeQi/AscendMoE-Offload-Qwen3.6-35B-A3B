# 单卡 BF16 动态专家换入实验报告

2026-12-15 · Qwen3.6-35B-A3B · Ascend 910B2 64 GiB · TP=1

<a id="throughput"></a>
## 零前缀命中 · 每层均匀 210 槽位

单卡 910B2、原始 BF16、TP=1，无量化或投机解码。以下两种负载计量的都是聚合输出吞吐。输入 token 不计入分子。模型加载和独立精度检查在计时窗外。

### 固定批次代码续写

| 并发 | 轮次 | 请求数 | 实际输出 | 完整窗 s | 输出 tok/s | 纯 Decode tok/s | 驻留换入 GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 16 | 16,384 | 200.261 | 81.813 | 87.395 | 798.756 |
| 16 | 1 | 32 | 32,768 | 327.696 | 99.995 | 104.259 | 1,760.900 |
| 16 | 2 | 32 | 32,768 | 322.669 | 101.553 | 105.914 | 1,760.900 |

16 并发两轮均值为 **100.774 output tok/s**。两轮不能证明长期稳定性。

从锁定的 vLLM core 源码中选取 32 个不同文件，每条从偏移 256 起取 4,096 个 token。8 并发取前 16 条。贪心生成并忽略 EOS，每条实际输出 1,024 个 token。每轮两批，轮前恢复初始驻留，批间保留缓存。进程内墙钟覆盖首次提交前到第二批最后一个输出返回，含等待和批间开销。每轮 16 步 Prefill、2,046 步同宽 Decode 图重放，无抢占和图回退。纯 Decode 只计算每条首项后的 1,023 个 token，分母为 Decode 引擎步耗时之和。

优化版使用 vLLM core `62d4bc3c`、vLLM-Ascend `636376f5`、模型 `345d467b`。最大长度 5,120，KV/GDN 预算 2.875 GiB，Attention 块 1,280，Prefill 分块 512，批预算 8,192。40 层各固定 210 个槽位，共 8,400 个。所有层采用相同容量，运行时只替换专家。

紧凑双缓冲每份容纳 46 个未驻留专家，两份共 552 MiB。驻留组和补集组分别计算再合并，每窗池 H2D 172.5 GiB，组装 D2D 为零。Decode 使用按步 0.99 衰减、C++ 双流传输和批量 Attention，CPU 绑核 96–119。采样峰值 64,753 MiB，最低剩 4 个缓存块。另一次直接启动 16 并发测得 111.225 output tok/s，32 条输出与前两轮逐 Token 一致。该次峰值 65,417 MiB，仅余 119 MiB，单独报告，不计入上表均值。

GSM8K 独立小样本 8/8、16/16，共 16 个不同题目。使用非思考模板，最多生成 512 个 token，按首个停止符前的末行数值评分。未验证全量精度等价。

### OpenAI Chat 在线短请求

使用 vLLM 0.34.0 的 `bench serve`、`openai-chat` 和 random 数据集，种子 1234，32 条请求，最大并发 8，持续补位。标称输入 512，聊天模板后共 16,721 个输入 token。忽略 EOS，采用模型默认采样设置，每条输出 128 个 token。服务端最大长度 8,192，捕获 1–8 行 Decode 图。保留上述容量分配，缓存策略按真实批宽更新。

32 条均成功，零前缀命中、零抢占。客户端计时 38.839591 秒，4,096 个输出 token，**105.459 output tok/s**。平均 TTFT 2,498.24 ms，平均 TPOT 56.75 ms，P99 ITL 119.94 ms。该单轮结果与固定批次分开报告。

### 离线复算

在仓库根目录运行 `python benchmarks/verify_throughput.py`。脚本从[计时摘录](../benchmarks/throughput.json)复算吞吐、首字延迟和 TPOT。固定窗时间戳为相对秒数，在线时延以秒计。两项输入哈希分别对应冻结 token 文件和规范化的有序请求消息。摘录不含原始文本、生成内容或服务器路径。

<a id="uniform-run"></a>
### 在单卡上运行均匀 210

完成[安装](installation.md)并加载环境后，在空闲设备分别执行。每次在 `$WORK` 创建独立目录，运行时编译 [C++ 缓存与双流传输](../benchmarks/uniform/policy.cpp)。只在在线运行目录内的源码副本安装 worker 钩子，原补丁和长前缀脚本保持不变。

```bash
source "$HOME/ascend-moe/env.sh"
# 仅在 CPU 拓扑与实测主机相同时使用
export MOE_CPUS=96-119
# 如需复现实测的两组独立精度检查，指定本地 GSM8K main 测试集
# export GSM8K_TEST=/path/to/grade-school-math/grade_school_math/data/test.jsonl
bash "$project/benchmarks/uniform/run.sh" fixed
bash "$project/benchmarks/uniform/run.sh" online
```

未设置 `MOE_CPUS` 时继承进程亲和性。固定批次从本地 vLLM Git 提交重建 [32 条输入](../benchmarks/uniform/manifest.json)并校验哈希。未指定 `GSM8K_TEST` 时跳过精度检查，预热顺序随之改变。各轮文件为 `b8-r0.json`、`b16-r0.json`、`b16-r1.json` 和对应的 `*-batches.json`。在线入口用当前虚拟环境启动本机服务和客户端，结果见 `bench.json`。服务器仅监听回环地址，客户端结束后关闭。

### Expert Offload 参数

两个入口只发布[均匀 210 默认配置](../benchmarks/uniform/additional_config.json)。使用锁定版本的 [ExpertOffloadConfig](https://github.com/vllm-project/vllm-ascend/blob/636376f5eefbe14264369c2acc929db0e64b18f9/vllm_ascend/ascend_config.py) 和层级校验器。命令行通过 `--additional-config` 传 JSON，固定批次将同一对象传给 `LLM(additional_config=...)`，在线服务将其传给 vLLM CLI。

```bash
offload='{"expert_offload_config":{"enabled":true,"num_device_experts":210}}'
bash "$project/benchmarks/uniform/run.sh" fixed --additional-config "$offload"
bash "$project/benchmarks/uniform/run.sh" online --additional-config "$offload"
```

本基准只开放上述精确路由配置，关闭 offload、DSpark 近似路由和其他附加配置均不支持。为覆盖 B16 每步最多 128 个不同专家，两个入口统一校验 128 ≤ 每层槽位 < 256。参数合法不保证显存足够。所列实测均为 210，改变容量后需重新验证。
