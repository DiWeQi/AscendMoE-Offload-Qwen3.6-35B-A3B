# 系统架构

[入口](../benchmarks/decode/run.py)把动态专家管理接入同步 Model Runner V2。40 层各有 256 个路由专家，每个 token 在每层选 8 个。30 层使用 Gated DeltaNet，另外 10 层使用 Full Attention。专家驻留与注意力状态各有独立的内存预算。

```mermaid
flowchart TD
    Host["锁页主存 · 60 GiB BF16 专家"] -->|H2D| Slots["每层 192 个驻留 Slot"]
    Host -->|H2D 未驻留部分| Pool["Prefill 双缓冲整层池"]
    Slots -->|D2D 已驻留部分| Pool
    Router["本层 Top-8"] --> Plan["Host 回调 · 保护并集与换入计划"]
    Plan -->|补载缺失专家| Slots
    Plan -->|同步后发布| Map["逻辑专家到物理 Slot"]
    Map --> Decode["Decode 路由分派"]
    Slots --> Decode
    Decode --> GMM["GMM1 → SwiGLU → GMM2"]
    Pool --> GMM
    GMM --> Merge["还原路由顺序并加权合并"]
```

## 内存如何分配

| 对象 | 计算 | 容量 |
|---|---|---:|
| Host 路由专家 | 40 × 256 × 6 MiB | 60 GiB |
| NPU 驻留权重 | 40 × 192 × 6 MiB | 45 GiB |
| NPU 整层池 | 2 × 256 × 6 MiB | 3 GiB |
| KV/GDN | 固定预算 | 4 GiB |

剩余空间还需容纳非路由权重、图、激活、工作区和运行时。最终可用量以[实机采样](benchmark.md)为准。

[主补丁](../patches/910b2.patch)实现专家存储、传输、流同步及图执行。[扩展](../benchmarks/decode/callback.py)在图捕获前替换当前进程的 Decode 回调，接入固定形状策略。独立示例仍走主补丁。换入路径见[权重管理](expert-offload.md)，淘汰规则见[缓存策略](cache-policy.md)，执行顺序见[图重放](graph-execution.md)。
