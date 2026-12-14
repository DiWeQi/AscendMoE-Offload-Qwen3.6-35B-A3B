# 910B2 新机安装

适用范围：有昇腾开发环境的 Linux ARM64 镜像，不是裸机安装。新实例已实测重新编译原生库、364 项单测和一次生成。下文将实测版本整理为可移植路径和带哈希的依赖清单。按顺序在同一个 Bash 中执行，出错先停止。

<a id="environment"></a>
## 1. 镜像与 Python 依赖

| 由镜像提供 | 实测环境 |
| --- | --- |
| 系统与设备 | openEuler 24.03 LTS-SP4，aarch64，单卡 910B2 64 GiB，CANN 9.3.0.P257、ATB |
| 工具 | CPython 3.12.13、pip、venv、Git、GCC/G++、CMake 4.5.1、Ninja 1.13.2 |
| Python 基础环境 | 已安装指定 vLLM 核心及依赖，Transformers 5.19.0、Triton 3.6.0、triton-ascend 3.6.0.post2、pytest、huggingface_hub |

[requirements.txt](../requirements.txt) 只锁定在上述镜像上新装或替换的 **9 个 wheel**，含 CPU 版 torch 和 torch-npu。不能靠 pip 安装驱动、CANN 或本文第 4 步的扩展。64 GiB 主存实测有压力，建议更多；工作目录建议有至少 100 GiB 可用空间。若 HOME 所在盘太小，把 WORK 换到数据盘，后续启动也使用相同目录。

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

如不匹配，先更换开发镜像，或按[固定版本的 vLLM 源码](https://github.com/vllm-project/vllm/tree/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca)准备可编辑安装。仅版本号 0.34.0 相同不够。已把项目放在 `$WORK/project` 时跳过 clone。超时可走[离线传输](#offline)。

```bash
git -c core.autocrlf=false clone https://github.com/DiWeQi/AscendMoE-Offload-Qwen3.6-35B-A3B.git "$WORK/project"
```

以下命令在新目录创建 venv 和 env.sh。若镜像安装位置不同，调整 CANN 和 ATB 路径。已有 env.sh 时请检查原文件，不要覆盖。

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

`--no-deps` 是为了保留开发镜像的其余依赖。若 nightly 已下架，使用已保存且哈希一致的 wheel，不要随意换版本。若 ARM 容器的 `/proc/cpuinfo` 显示 GenuineIntel，先看[容器兼容说明](cpu-compat.md)。正常 ARM 主机直接运行探针，预期为 `2.13.0+cpu`、`2.13.0.post1` 和 `tensor([0.2500, 0.8750, 1.5000])`。

```bash
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.linspace(0.25, 1.5, 3, dtype=torch.float16).float())'
```

<a id="model"></a>
## 2. 模型和分词器

已有模型时修改 env.sh 中的 MODEL_DIR 并重新 source，跳过下载，但仍需校验。目录末级必须是完整 revision，不能仅重命名其他版本或量化模型。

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

新机实测通过公开源分段下载。上面的 Hugging Face 命令是替代方式；也可从 [ModelScope](https://modelscope.cn/models/Qwen/Qwen3.6-35B-A3B) 的 `1a5ae24e867f8d82388070d3f61590158a01d15c` 获取相同文件。两站 revision 不同，按[清单](model.sha256)核验 26 个分片（71,903,776,776 字节）和 11 个辅助文件。

```bash
(cd "$MODEL_DIR" && sha256sum -c "$project/docs/model.sha256")
```

<a id="source"></a>
## 3. 检出上游，应用完整补丁

不要修改系统安装。在线 clone 和[离线传输](#offline)二选一：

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

初始化 CATLASS。若镜像已有对应 Git 检出，可先将 `CATLASS_SRC` 设为其绝对路径，避免联网；实测新机使用此方式。否则走上游子模块地址。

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
## 4. 从源码编译原生库

网络不稳定时先预置下方的两个第三方源码包。`ascend910b1` 是本次 **910B2** 实测的构建参数。资源不足时降低并行度。只在子 Shell 内设置构建专用变量。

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

确认 `Native extension` 在本次检出目录中，并看到 `Registered _C_ascend.npu_gemma_rms_norm.default`。若指向系统旧库、报 `undefined symbol` 或缺少该算子，先检查 venv 和构建日志。通过后返回 [README](../README.md#安装后运行) 运行示例和测试。

<a id="offline"></a>
## 网络超时：在本地下载，再上传

**Git 仓库**：本地能完成 Git 下载时，可用以下 bundle 方式保留检出所需的 Git 元数据。普通网页 ZIP 没有 `.git`，不能直接运行 checkout。新机实测上游使用官方归档并另行核验与恢复 Git 对象，下面给出较简单的替代方案。

```bash
git clone --bare https://github.com/DiWeQi/AscendMoE-Offload-Qwen3.6-35B-A3B.git project.git &&
git -C project.git bundle create ../project.bundle --all
git clone --bare https://github.com/vllm-project/vllm-ascend.git upstream.git &&
git -C upstream.git update-ref refs/heads/offload-base 636376f5eefbe14264369c2acc929db0e64b18f9 &&
git -C upstream.git bundle create ../upstream.bundle refs/heads/offload-base
```

只传所需 bundle 到服务器 `$WORK`，下列命令分别替换第 1、3 步的 clone，目标目录必须不存在。子模块、wheel、模型及 CMake 依赖不包含在 Git bundle 中。

```bash
git -c core.autocrlf=false clone "$WORK/project.bundle" "$WORK/project"
git -c core.autocrlf=false clone -b offload-base "$WORK/upstream.bundle" "$WORK/ascend-runtime"
```

**Python wheel**：可在联网电脑的项目根目录执行以下单行命令（下载目标为 Linux ARM64，非本机运行）。将仅含这 9 个文件的 wheels 目录传到目标机，激活上述 venv 后，改用 `python -m pip install --no-deps --no-index wheels/*.whl`。直接 URL 不会被 `--no-index` 重定向到本地目录。

```bash
python -m pip --isolated download --dest wheels --no-deps --implementation cp --python-version 3.12 --abi cp312 --platform manylinux_2_28_aarch64 --platform manylinux2014_aarch64 --platform linux_aarch64 --platform manylinux_2_34_aarch64 --require-hashes -r requirements.txt
```

**CMake**：在本地下载 [Abseil](https://gitcode.com/cann-src-third-party/abseil-cpp/releases/download/20230802.1/abseil-cpp-20230802.1.tar.gz) 和 [Protobuf](https://gitcode.com/cann-src-third-party/protobuf/releases/download/v25.1/protobuf-25.1.tar.gz)。服务器执行 `mkdir -p "$runtime/csrc/third_party/pkg"`，将两份源码包原名上传到该目录。不要覆盖仍在下载的文件。验证后执行第 4 步，不要重复打补丁。

```bash
(
    cd "$runtime/csrc/third_party/pkg" || exit 1
    sha256sum -c - <<'HASH'
987ce98f02eefbaf930d6e38ab16aa05737234d7afbab2d5c4ea7adbe50c28ed  abseil-cpp-20230802.1.tar.gz
9bd87b8280ef720d3240514f884e56a712f2218f0d693b48050c836028940a42  protobuf-25.1.tar.gz
HASH
)
```
