# AscendMoE-Offload 实现方案

[安装](#installation) · [运行参数](#run) · [专家缓存](#architecture) · [四线程 H2D](#fixed-h2d) · [常见问题](#faq) · [容器兼容性](#cpu-compat) · [English](#english)

[Qwen3.6-35B-A3B 单卡性能](../README.md#单卡性能) · 昇腾 910B2（64 GiB）· 原始 BF16 权重

<a id="installation"></a>

## 安装

使用预装 CANN、ATB 和指定 vLLM 核心的 Linux ARM64 开发镜像。以下命令使用同一个 Bash 会话。

<a id="environment"></a>

### 1. 镜像与 Python 依赖

| 由镜像提供 | 实测环境 |
| --- | --- |
| 系统与设备 | openEuler 24.03 LTS-SP4，aarch64，单卡 910B2 64 GiB，CANN 9.3.0.P257、ATB |
| 工具 | CPython 3.12.13、pip、venv、Git、GCC/G++、CMake 4.5.1、Ninja 1.13.2 |
| Python 基础环境 | 已安装指定 vLLM 核心及依赖，Transformers 5.19.0、Triton 3.6.0、triton-ascend 3.6.0.post2、pytest、huggingface_hub |

专家权重占 60 GiB 锁页主存，建议主存大于 64 GiB。模型和构建目录建议预留 100 GiB 磁盘空间。若主目录空间不足，将 `WORK` 设在数据盘上。

```bash
export WORK="$HOME/ascend-moe"
mkdir -p "$WORK" && cd "$WORK"
df -h . && free -h && npu-smi info
uname -m && head -n 5 /proc/cpuinfo
python -V && cmake --version && ninja --version
python - <<'PY'
import importlib.util
from pathlib import Path
import platform
import subprocess
import sys

if platform.machine() != "aarch64" or sys.version_info[:2] != (3, 12):
    sys.exit("Requires Linux aarch64 and CPython 3.12")
spec = importlib.util.find_spec("vllm")
if not spec or not spec.origin:
    sys.exit("Install the pinned vLLM core first")
core = Path(spec.origin).resolve().parents[1]
revision = subprocess.check_output(["git", "-C", core, "rev-parse", "HEAD"], text=True).strip()
print(core, revision)
if revision != "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca":
    sys.exit("Wrong vLLM core")
PY
```

按 [vLLM 提交](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca) 核对核心版本。项目已在 `$WORK/project` 时跳过 clone。

```bash
git -c core.autocrlf=false clone https://github.com/DiWeQi/AscendMoE-Offload-Qwen3.6-35B-A3B.git "$WORK/project"
```

虚拟环境继承镜像依赖，额外依赖见 [requirements.txt](../requirements.txt)。按镜像实际安装位置调整 CANN 和 ATB 路径。

```bash
python -m venv --system-site-packages "$WORK/venv"
(set -C; cat > "$WORK/env.sh" <<'ENV'
export WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export project="$WORK/project"
export runtime="$WORK/ascend-runtime"
export PATH="$WORK/venv/bin:$PATH"
source /usr/local/Ascend/cann/set_env.sh || return 1
source /usr/local/Ascend/nnal/atb/set_env.sh || return 1
export OPENBLAS_CORETYPE=ARMV8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export MODEL_DIR="$WORK/models/345d467b117d1fd5eda9b879a5988de9ae5f47a7"
export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
ENV
)
source "$WORK/env.sh" &&
test "$(command -v python)" = "$WORK/venv/bin/python" &&
python -m pip install --no-deps --require-hashes -r "$project/requirements.txt"
```

检查 torch、torch-npu 和 FP16 转换。预期为 `2.13.0+cpu`、`2.13.0.post1` 和 `tensor([0.2500, 0.8750, 1.5000])`。若 ARM 容器的 `/proc/cpuinfo` 显示 GenuineIntel，先看[容器兼容说明](#cpu-compat)。

```bash
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.linspace(0.25, 1.5, 3, dtype=torch.float16).float())'
```

<a id="model"></a>

### 2. 模型和分词器

已有模型时，在 `env.sh` 中指定 `MODEL_DIR`，重新加载环境后直接校验文件。模型目录名须为 `env.sh` 中的完整 revision，权重须与[文件清单](model.sha256)一致。

```bash
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

directory = Path(os.environ["MODEL_DIR"])
manifest = Path(os.environ["project"]) / "docs/model.sha256"
snapshot_download("Qwen/Qwen3.6-35B-A3B", revision=directory.name,
                  local_dir=directory, allow_patterns=[line.split()[1] for line in manifest.read_text().splitlines()])
PY
```

也可使用 [ModelScope](https://modelscope.cn/models/Qwen/Qwen3.6-35B-A3B) 的 `1a5ae24e867f8d82388070d3f61590158a01d15c`。两站 revision 不同，按同一份[清单](model.sha256)核验 26 个分片和 11 个辅助文件。

```bash
(cd "$MODEL_DIR" && sha256sum -c "$project/docs/model.sha256")
```

<a id="source"></a>

### 3. 检出上游，应用完整补丁

在独立目录检出 vLLM-Ascend，保留系统安装。

```bash
git -c core.autocrlf=false clone https://github.com/vllm-project/vllm-ascend.git "$runtime"
```

补丁只应用一次。17 项源码都应为 OK。

```bash
cd "$runtime" &&
git -c core.autocrlf=false checkout --detach 636376f5eefbe14264369c2acc929db0e64b18f9 &&
test -z "$(git status --porcelain)" &&
echo "19e5321826e02ff8b9adc6f21102079b6054816fd03c48b4a419b9e9265d8082  $project/patches/910b2.patch" | sha256sum -c - &&
git -c core.autocrlf=false apply --check "$project/patches/910b2.patch" &&
git -c core.autocrlf=false apply "$project/patches/910b2.patch" &&
sha256sum -c "$project/patches/source.sha256"
```

初始化 CATLASS。若镜像已有同版本的 Git 检出，可将 `CATLASS_SRC` 设为其绝对路径。

```bash
sub=csrc/third_party/catlass
if [ -n "${CATLASS_SRC:-}" ]; then
    test "$(git -C "$CATLASS_SRC" rev-parse HEAD)" = "$(git rev-parse HEAD:$sub)" &&
    git -c protocol.file.allow=always -c "submodule.$sub.url=$CATLASS_SRC" submodule update --init "$sub"
else
    git submodule update --init "$sub"
fi
test "$(git -C "$sub" rev-parse HEAD)" = 41bf90da655bba3c66d0acd7e00abe33960ecfd6
```

<a id="build"></a>

### 4. 从源码编译原生库

910B2 测试使用 `SOC_VERSION=ascend910b1`。主存不足时调低 `OPS_CPU_NUMBER` 和 `MAX_JOBS`。

```bash
(
    set -eo pipefail
    cd "$runtime"
    export TMPDIR="$WORK/build-tmp"
    mkdir -p "$TMPDIR"
    export SOC_VERSION=ascend910b1 COMPILE_CUSTOM_KERNELS=1
    export OPS_CPU_NUMBER=10 MAX_JOBS=10 TORCH_DEVICE_BACKEND_AUTOLOAD=0
    python -m pip install --no-build-isolation --no-deps -e . -v 2>&1 | tee "$WORK/build.log"
    ls -l vllm_ascend/{libengram_hixl.so,libvllm_ascend_kernels.so,vllm_ascend_C.*.so}
)
```

```bash
cd "$runtime" && python "$project/examples/check_env.py"
```

确认 `Native extension` 在本次检出目录中，并看到 `Registered _C_ascend.npu_gemma_rms_norm.default`。若指向系统旧库、报 `undefined symbol` 或缺少该算子，先检查 venv 和构建日志。运行命令见 [README](../README.md#安装与运行)。

<a id="tests"></a>

### 5. 功能测试

在打过补丁的 vLLM-Ascend 根目录运行。固定版本下共 364 项，包含上游测试。

```bash
cd "$runtime" &&
python -m pytest -q tests/ut/distributed/expert_transfer \
  tests/ut/ops/test_gdn.py tests/ut/ops/test_gdn_layerwise_kv.py \
  tests/ut/ops/test_gdn_graph_state.py tests/ut/ops/test_gdn_mixed_batch.py
```

<a id="run"></a>

## 运行参数

[运行脚本](../benchmarks/uniform/run.sh)依赖上面的 vLLM-Ascend 补丁和本仓库的 Python、C++ 扩展。仅向原版 `vllm serve` 传入配置无法启用完整实现。

每次运行使用一张空闲的 910B2。默认配置的显存占用接近 64 GiB。启动脚本在独立目录中复制 vLLM-Ascend 并编译对应的 C++ 库，只有 `fixed` 副本应用[双回调图补丁](../patches/fixed-decode.patch)。

```bash
source "$HOME/ascend-moe/env.sh"
bash "$project/benchmarks/uniform/run.sh" fixed
```

| 模式 | 输入与输出 | 调度 | 结果文件 |
|---|---|---|---|
| [`fixed`](../benchmarks/uniform/run.py) | [vLLM 源码片段](../benchmarks/uniform/manifest.json)，每条 4,096 个输入 token、1,024 个输出 token | B8 一轮，B16 两轮，每轮两批 | `b8-r0.json`、`b16-r0.json`、`b16-r1.json` |
| [`online`](../benchmarks/uniform/serve.py) | 32 条随机请求，模板前 512 个输入 token，每条 128 个输出 token | 本机 Chat 接口，最多 8 条并发 | `bench.json` |

`fixed` 取每个源文件第 257 个 token 起的连续片段，使用贪心解码。每轮开始前重置专家缓存，两批之间保留缓存。`online` 使用模型默认采样参数，随机种子为 1234，服务只监听本机地址。两种模式均忽略 EOS，关闭前缀缓存和投机解码。

运行目录位于 `$WORK` 下，路径见终端输出的 `Run directory`。[启动命令](../README.md#安装与运行)默认使用 `$HOME/ascend-moe/env.sh`，自定义工作目录时请改为实际路径。

| 可选环境变量 | 用途 |
|---|---|
| `MOE_CPUS` | CPU 亲和性。实测机器为 `96-119`，默认沿用当前进程设置 |
| `GSM8K_TEST` | 本地 GSM8K 主测试集 `test.jsonl` 的路径。仅用于 `fixed`，设置后先校验 8 题和 16 题，未通过则停止。未设置时仅运行固定长度生成 |

### 固定长度生成指标

每轮按[输入清单](../benchmarks/uniform/manifest.json)重建请求并校验 SHA-256，生成结束后核对[完整输出 token ID 的 SHA-256](../benchmarks/uniform/expected.json)。实测 CPU 亲和性为 `96-119`。复现精度检查时，将 `GSM8K_TEST` 设为本地测试集路径。

| 指标 | 计算方式 |
| --- | --- |
| E2E Output | 总输出 token 数除以首个请求提交前至末个请求完成的时间 |
| Decode | 解码生成的 token 数除以所有 Decode 步的累计执行时间，每条请求不含首个 token |
| TTFT P50 | 每条请求从提交到首个 token 的耗时中位数 |
| TPOT P50 | 每条请求从首个到最后一个 token 的耗时除以 1,023，再取中位数 |

多轮结果按列取算术平均值，延迟先在每轮内取 P50。复算[表中数据](../README.md#单卡性能)只需 Python 标准库。

```bash
python "$project/benchmarks/verify_throughput.py"
```

### 专家数量

[默认配置](../benchmarks/uniform/additional_config.json)与下方显式传参等价。参数名沿用 [vLLM-Ascend 的 ExpertOffloadConfig](https://github.com/vllm-project/vllm-ascend/blob/636376f5eefbe14264369c2acc929db0e64b18f9/vllm_ascend/ascend_config.py)。

```bash
offload='{"expert_offload_config":{"enabled":true,"num_device_experts":210}}'
bash "$project/benchmarks/uniform/run.sh" fixed --additional-config "$offload"
```

`num_device_experts` 是每层驻留在卡上的专家数。`fixed` 的四线程实现要求每层 210 个槽位。`online` 使用同一默认配置，容量范围由[参数检查](../benchmarks/uniform/prepare.py)和 vLLM-Ascend 共同约束。

[固定批次配置](../benchmarks/uniform/fixed.json)和[在线配置](../benchmarks/uniform/online.json)的最大序列长度分别为 5,120 和 8,192。两者的 `long_prefill_token_threshold` 均为 512，独立于专家数量。

<a id="architecture"></a>

## 专家缓存

模型共 40 层，其中 30 层使用 Gated DeltaNet，10 层使用 Full Attention。每层有 256 个路由专家，每个 token 选 8 个。[权重加载器](../src/sync_expert_offload_method.py)在初始化时将 BF16 专家权重整理为设备所需的布局，保留一份锁页主存副本。推理期间的换入直接来自主存，无需重读模型文件。

| 位置 | 内容 | 容量 |
|---|---|---:|
| 主机 | 40 层的全部路由专家 | 60 GiB |
| NPU | 每层 210 个常驻槽位 | 49.219 GiB |
| NPU | 两个 Prefill 缓冲区，各 46 个专家 | 0.539 GiB |
| NPU | KV 缓存和 GDN 状态 | 2.875 GiB |

其余显存用于其他权重、激活、计算图和运行时工作区。

```mermaid
flowchart TD
    Host["主机内存 · 全部专家权重"] -->|"按需换入"| Cache["每层 210 个专家槽位"]
    Host -->|"预取"| Pool["Prefill 双缓冲区"]
    Router["Top-8 路由"] -->|"Decode"| Policy["缓存替换策略"]
    Policy -->|"缺失专家"| Cache
    Policy -->|"换入完成后"| Map["专家 ID 到槽位的映射"]
    Map --> Decode["Decode 专家计算"]
    Cache --> Decode
    Router -->|"Prefill"| Prefill["Prefill 分组计算"]
    Cache --> Prefill
    Pool --> Prefill
    Prefill --> Out["按原路由顺序加权合并"]
    Decode --> Out
```

### Prefill

长输入可能用到一层的全部 256 个专家。每层直接读取卡上的 210 个专家，另外 46 个由[预取逻辑](../benchmarks/uniform/prefill.py)从主机传入。两个缓冲区交替使用，一个供当前层计算，另一个预取下一层。两组专家分别计算，结果按原路由顺序合并，省去整层权重的二次复制。

### Decode

[缓存策略](../benchmarks/uniform/policy.h)按层独立维护专家热度。设 `S` 为当前层所有请求在这一步选中的专家集合。热度初值为 0，每个解码步更新一次。

```text
frequency[e] = 0.99 × frequency[e] + 1[e ∈ S]
```

同一步内，多个请求选中同一个专家只加 1 分。集合 `S` 内的专家不能换出。缺少几个专家，就从其他驻留专家中选出相同数量的最低分专家，分数相同时优先换出 ID 较小的专家。

例如，两个请求都选中专家 7，其中一个还选中了专家 99。专家 7 已在槽位 12，本步只缺专家 99。若槽位 0 的原专家被淘汰，专家 99 的权重就写入槽位 0。两个请求共享槽位 12 的权重，各自计算输出。

### 在线动态批次 · 双流 H2D

[ACL Graph](../src/bf16_decode_graph.py)使用固定的权重和映射缓冲区地址。每次解码可以改变槽位中的专家及其映射。

1. NPU 将本层的 Top-8 专家 ID 和路由分数写入主机缓冲区。
2. [主机回调](../benchmarks/uniform/callback.py)根据当前批次的路由生成换入列表。全部命中时跳过传输。
3. 旧的读取操作完成后，两条加载流交替传输缺失专家。同一专家的两组投影权重使用同一条流。
4. 传输完成后，计算图读取新映射，按槽位分派 token，执行两次分组矩阵乘法和中间的 SwiGLU，最后按原路由权重用 FP32 合并结果。

每次图执行结束时记录完成事件。后续换入必须等相关读取完成，才能覆盖原槽位。[在线服务](../benchmarks/uniform/worker.py)按当前批次的请求数选择计算图。

<a id="fixed-h2d"></a>

### 固定批次 · 四线程 H2D

解码时，[四个常驻 CPU 线程](../benchmarks/uniform/fixed_transfer.cpp)通过 `aclrtMemcpy` 从锁页主存同步复制权重。NPU 同时计算已命中的专家。所有专家的 BF16 矩阵运算均在 NPU 上完成。

[两个主机回调](../benchmarks/uniform/fixed_callback.py)分别负责发起换入和确认完成。

1. 第一次回调把专家 99 的 W13 和 W2 交给线程池。复制目标为槽位 0，NPU 此时只读已就绪的槽位，包括专家 7 所在的槽位 12。
2. 第二次回调等待所有复制完成，再更新槽位映射。NPU 随后计算专家 99 的输出，按原始 Top-8 顺序加权合并两组结果。

两组计算沿用固定图形状。命中组的填充行只指向未被写入的槽位，合并时用掩码丢弃填充结果。复制失败时不发布新映射。固定长度生成共 81,920 个输出 token ID 与双流实现逐一一致。

<a id="faq"></a>

## 常见问题

**为什么 `fixed` 和 `online` 使用不同的换入方式？**

四线程路径只支持固定的 B8 和 B16。在线请求会动态加入或结束，双流路径按当前有效行数处理路由。

**源码或图补丁校验失败怎么办？**

检查 vLLM-Ascend 的提交和换行符，在[独立检出目录](#source)应用一次 910B2 补丁。双回调图补丁由启动脚本自动应用，无需手动修改安装目录。

**图回调报错后如何恢复？**

状态码 73 或 74 表示回调异常。先查看本轮 `engine.log` 的异常堆栈，确认设备进程已退出，再重新启动引擎。失败的换入计划不能继续使用。

<a id="cpu-compat"></a>

## ARM64 容器兼容性

<details>
<summary>Failed to initialize cpuinfo</summary>


仅适用于 `uname -m` 为 `aarch64`、但 `/proc/cpuinfo` 显示 `GenuineIntel` 的容器。优先修复容器挂载。

无法修复挂载时，可从内核 HWCAP 和各 CPU 的 MIDR 生成描述文件，用 `LD_PRELOAD` 重定向子进程对 `/proc/cpuinfo` 的读取。先完成[环境准备](#environment)，使用自己独占的可信目录，确保未设置其他 `LD_PRELOAD`。

```bash
cd "$WORK" && python - <<'PY'
import ctypes
import os
import platform
from pathlib import Path

if platform.machine() != "aarch64" or "GenuineIntel" not in Path("/proc/cpuinfo").read_text():
    raise SystemExit("Not the tested container issue")
if os.environ.get("LD_PRELOAD"):
    raise SystemExit("Use a clean shell without LD_PRELOAD")
libc = ctypes.CDLL(None)
libc.getauxval.restype = ctypes.c_ulong
caps = libc.getauxval(16)
if not caps or caps >> 32 or libc.getauxval(26):
    raise SystemExit("Unsupported HWCAP/HWCAP2; use a correctly configured image")
flags = ("fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid "
         "asimdrdm jscvt fcma lrcpc dcpop sha3 sm3 sm4 asimddp sha512 sve asimdfhm "
         "dit uscat ilrcpc flagm ssbs sb paca pacg").split()
features = " ".join(flag for bit, flag in enumerate(flags) if caps & (1 << bit))
rows = []
for cpu in sorted(os.sched_getaffinity(0)):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/regs/identification/midr_el1")
    midr = int(path.read_text(), 16)
    rows.append(f"processor\t: {cpu}\nFeatures\t: {features}\n"
                f"CPU implementer\t: 0x{midr >> 24:02x}\nCPU architecture: 8\n"
                f"CPU variant\t: 0x{(midr >> 20) & 15:x}\n"
                f"CPU part\t: 0x{(midr >> 4) & 4095:03x}\nCPU revision\t: {midr & 15}\n")
with Path("cpuinfo").open("x") as output:
    output.write("\n".join(rows) + "\n")
PY
```

**编译兼容库**

```bash
gcc -shared -O2 -fPIC -x c - -ldl -o "$WORK/cpu-view.so" <<'C'
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *cpu_path(const char *path) {
    const char *view = getenv("ASCEND_MOE_CPUINFO");
    return view && path && !strcmp(path, "/proc/cpuinfo") ? view : path;
}

#define WRAP_OPEN(name) \
int name(const char *path, int flags, ...) { \
    int (*next)(const char *, int, ...) = dlsym(RTLD_NEXT, #name); \
    if ((flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE) { \
        va_list args; \
        va_start(args, flags); \
        mode_t mode = va_arg(args, mode_t); \
        va_end(args); \
        return next(cpu_path(path), flags, mode); \
    } \
    return next(cpu_path(path), flags); \
}

#define WRAP_FOPEN(name) \
FILE *name(const char *path, const char *mode) { \
    FILE *(*next)(const char *, const char *) = dlsym(RTLD_NEXT, #name); \
    return next(cpu_path(path), mode); \
}

WRAP_OPEN(open)
WRAP_OPEN(open64)
WRAP_FOPEN(fopen)
WRAP_FOPEN(fopen64)
C
```

**当前容器的环境变量**

以下命令只需执行一次。

```bash
cat >> "$WORK/env.sh" <<'ENV'
test -s "$WORK/cpuinfo" && test -r "$WORK/cpu-view.so" || return 1
export ASCEND_MOE_CPUINFO="$WORK/cpuinfo"
export LD_PRELOAD="$WORK/cpu-view.so"
ENV
source "$WORK/env.sh" &&
python -c 'import torch; print(torch.linspace(0.25, 1.5, 3, dtype=torch.float16).float())'
```

预期 `tensor([0.2500, 0.8750, 1.5000])`。请同时保留 cpuinfo 和 cpu-view.so。更换主机后需重新生成文件。挂载修复后移除追加的三行，打开新终端再继续。

</details>

<a id="english"></a>

## English

Qwen3.6-35B-A3B runs in BF16 on a single 64 GiB Ascend 910B2. The host keeps 60 GiB of expert weights in pinned memory. Each layer caches 210 of its 256 routed experts on the NPU. During decode, requests that select the same expert share a single weight transfer.

The [installation steps](#installation) cover the pinned vLLM checkout, model files, Ascend patch and native build. Use the [launcher](../README.md#安装与运行) on an idle card. The patch and the runtime extensions in this repository are both required.

- `fixed` uses 4,096 input tokens from each source file and generates 1,024 tokens per request.
- `online` starts a local OpenAI-compatible server for 32 requests at up to eight concurrent requests.

Both modes use the [same configuration](../benchmarks/uniform/additional_config.json). Only 210 experts per layer were tested. The 512-token prefill chunk size is independent of the cache capacity.

The [fixed-length results](../README.md#单卡性能) use four CPU threads for H2D transfers while the NPU computes cache hits. Online serving uses two transfer streams for dynamic batches.
