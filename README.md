# AscendMoE-Offload｜Qwen3.6-35B-A3B 单卡昇腾异构推理与动态专家卸载优化

**单张 64 GiB 昇腾 910B2 · 原始 BF16 权重 · 65,536 输入 token + 1,024 输出 token**

这个模型的路由专家权重就占 60 GiB。为了给注意力、共享专家、KV/GDN 缓存和计算缓冲区留出空间，我在 vLLM-Ascend 中实现了按层管理的专家驻留与动态换入。单请求、65,536 输入 + 1,024 输出的热前缀测试中，192 Slot 两次实测分别为 **19.399 和 18.506 输出 token/s**。

[核心实现](src/sync_expert_offload_method.py) · [完整补丁](patches/910b2.patch) · [逐请求数据](benchmarks/measurements.json) · [English guide](docs/usage.md)

## 为什么分开处理 Prefill 和 Decode

长输入的路由覆盖许多专家，适合按整层组织权重传输。单行 Decode 每层只选 8 个专家，适合保留常用权重，只在缺失时换入。两条路径共用一份完整的 Host 权重。

```mermaid
flowchart TB
    H["Host · 60 GiB BF16 锁页权重"] -->|未驻留部分 H2D| P["Prefill · 双缓冲整层专家池"]
    H -->|缺失专家 H2D| S["NPU · 每层 K 个常驻 Slot"]
    S -->|已驻留部分 D2D| P
    R["Decode · Top-8 路由"] --> L["LRC 选择可替换专家"]
    L --> S
    S --> D["单行图重放 · 更新专家映射"]
    D --> G["Grouped MatMul · FP32 按路由顺序合并"]
    P --> G
```

| 代码入口 | 解决的问题 |
|---|---|
| [CheckpointExpertStore](src/sync_expert_offload_method.py#L155) | 检查 safetensors 索引和张量形状，按 32 个专家分块准备权重，避免所有专家常驻 HBM。 |
| [BF16ExpertPool](src/bf16_expert_pool.py) | 交替使用两块整层缓冲区，合并 Host 和设备上已有的专家权重，复用前等待读者。 |
| [BF16ResidentExperts](src/sync_expert_offload_method.py#L290) | 保留本步选中的专家，优先填空槽，再按 LRC 选择替换对象。拷贝完成后发布新映射。 |
| [DecodeBinding](src/bf16_decode_graph.py#L18) · [图重放](src/bf16_decode_graph.py#L183) | 让动态路由使用固定地址的图缓冲区，在串行执行边界同步回调和读者事件。 |

例如某层选中的 8 个专家里，7 个已经驻留，只有专家 99 缺失。若策略选中了 Slot 0，执行器等待前一读者后撤销旧映射，搬入专家 99 的两组权重，再发布新映射。此步只需换入 **6 MiB**。40 层每层多保留一个专家，常驻权重总量增加 **240 MiB**。

## 容量与性能

单卡 TP=1，MRV2 同步单行图，批预算 2,048。每组独立预热一次，再串行运行五条请求，全部完成。热档每条复用 59,136 个输入 token，命中率 90.23%。吞吐包含 Prefill 和请求间隔，不含初始化、预热和 HTTP 开销。

| 运行 | 每层 Slot | KV/GDN | TTFT 秒 | TPOT 毫秒 | 输出 tok/s | 峰值 HBM MiB |
|---|---:|---:|---:|---:|---:|---:|
| 历史实现 | 128 | 8 GiB | 10.637 | 55.830 | 15.111 | 51,708 |
| 单行图首轮 | 192 | 3 GiB | 7.095 | 44.648 | **19.399** | 61,890 |
| 容量对照 | 128 | 3 GiB | 11.240 | 57.428 | 14.627 | 46,530 |
| 容量对照 | 160 | 3 GiB | 8.669 | 49.603 | 17.231 | 54,209 |
| 容量对照 | 192 | 3 GiB | 7.078 | 47.154 | **18.506** | 61,890 |
| 每条请求前清缓存 | 192 | 3 GiB | 65.956 | 47.283 | 8.955 | 61,890 |

**如何选容量？** 同版 3 GiB 对照中，从 128 增至 192 Slot，吞吐提升 26.5%，峰值 HBM 增加 15,360 MiB。160 Slot 仍留有 11,327 MiB 余量。历史实现的缓存预算不同，不能把跨版本差值归因于单项改动。

## 无硬件复核

在本目录执行下列命令。脚本仅依赖 Python 标准库，校验补丁和源码快照的 SHA256，并从 30 条请求记录复算六组指标。

```bash
python benchmarks/verify.py
```

首轮吞吐为 5,120 ÷ 263.925 秒。TPOT 取每条请求首 token 后 1,023 个间隔的均值，再对五条取平均。[数据](benchmarks/measurements.json) 中时间以该轮首次提交为零点。HBM 为设备采样峰值，未在复算脚本中重新测量。

## 在 910B2 上运行

需要已配置 CANN、torch_npu 和匹配的 vLLM 核心的 Linux 环境。**新克隆的源码不含编译好的原生扩展。** 请使用与当前 Python、PyTorch、torch_npu 和 CANN 匹配的构建。先阅读[版本和内存要求](docs/usage.md)。从本目录执行，使用独立干净的上游检出目录。模型目录末级必须为下方 revision，模型和 tokenizer 需自行准备。

```bash
export MODEL_DIR=/path/to/345d467b117d1fd5eda9b879a5988de9ae5f47a7
export VLLM_ENABLE_V1_MULTIPROCESSING=0
project="$PWD"
git -c core.autocrlf=false clone https://github.com/vllm-project/vllm-ascend.git ../ascend-runtime
cd ../ascend-runtime
git -c core.autocrlf=false checkout --detach 636376f5eefbe14264369c2acc929db0e64b18f9
git -c core.autocrlf=false apply --check "$project/patches/910b2.patch"
git -c core.autocrlf=false apply "$project/patches/910b2.patch"
sha256sum -c "$project/patches/source.sha256"
# 在此检出目录准备匹配的原生扩展，见 docs/usage.md
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python "$project/examples/check_env.py" && \
  python "$project/examples/generate.py"
```

哈希按 LF 换行计算。Windows 上仅复核补丁时，也要关闭 Git 自动换行转换。

[环境检查](examples/check_env.py) 会显示实际加载的原生扩展路径、检查补丁源码和 RMSNorm 算子注册。遇到 `undefined symbol` 或缺少 `npu_gemma_rms_norm` 时，请先按[排查说明](docs/usage.md#native-extension-check)修复环境。

[示例](examples/generate.py) 用聊天模板关闭思考输出，最多生成 512 个 token，打印结束原因和生成长度，并在退出前显式关闭引擎。完整补丁保留实测时的 17 个文件，包含旧的 8 Slot 校验示例。该旧示例依赖历史审计文件，不适合作为当前入口。这里的 src 和 tests 是补丁中便于阅读的源码快照，依赖上游模块。

## 测试入口

在完成补丁集成且已安装上游测试依赖的 vLLM-Ascend 根目录运行以下用例。测试数对应上面的固定版本。

```bash
python -m pytest -q tests/ut/distributed/expert_transfer \
  tests/ut/ops/test_gdn.py tests/ut/ops/test_gdn_layerwise_kv.py \
  tests/ut/ops/test_gdn_graph_state.py tests/ut/ops/test_gdn_mixed_batch.py
```

## 验证范围

- 改动文件通过 Ruff 检查。专家传输与 GDN 相关测试集共 364 项通过，包含上游已有测试。[图与映射测试](tests/test_bf16_decode_graph.py)
- 128+512 短档的 512 个输出 ID 与固定参考一致。192 Slot 清缓存组与热档参考的 5,120 个输出 ID 一致。
- 循环负载完成 73 条请求，74,752 个输出 ID 匹配，74,679 次图重放。正式计时 3,587.142 秒，第 74 条中断，未验证正常关闭。重复命中数据未计入性能表。
- 硬件结果限于单卡 910B2。图回调异常会使进程以状态码 73 退出。

### 八步全词表验证

两组都使用 192 Slot，每组比较 8 × 248,320 个有限 logits。[数值摘要](benchmarks/numerics.json) 包含补丁哈希、逐步误差和缓存统计。

| 对照 | 输出 ID 一致 | 位模式不同的 logits | 最大绝对差 |
|---|---:|---:|---:|
| 分组矩阵乘与独立逐专家 ND | 8/8 | 1,903,713 | 10.3125 |
| 同一输入冷缓存与短前缀恢复 | 8/8 | 0 | 0 |

独立 ND 从 checkpoint 读取原始专家权重。128-token 输入使用 Eager 并关闭前缀缓存，参考端按候选历史逐步计算。八步 Top-1 一致，但第 1 步词表索引 0 已出现 BF16 差异。该结果不能证明任务精度等价。

短前缀验证使用同步单行图。先以空缓存运行 2,048-token 输入，重置后用前 1,408 项加独立尾项预热，再运行原输入。命中从 0 增至 1,408，实际 Prefill 从 2,048 降至 640。两次各重放 7 次，关闭后图流和绑定均为 0。

基于 [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/tree/636376f5eefbe14264369c2acc929db0e64b18f9) 的独立实验，复用了上游 LRC、传输与映射接口。上游代码及本项目代码采用 [Apache-2.0](LICENSE)。模型权重不随项目分发。
