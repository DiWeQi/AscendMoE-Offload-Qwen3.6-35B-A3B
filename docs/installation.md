# 910B2 新机安装

使用预装 CANN、ATB 和指定 vLLM 核心的 Linux ARM64 开发镜像。在同一个 Bash 会话中执行以下命令。

<a id="environment"></a>
## 1. 镜像与 Python 依赖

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

虚拟环境继承镜像依赖，[requirements.txt](../requirements.txt) 锁定另外 9 个 wheel。按镜像实际安装位置调整 CANN 和 ATB 路径。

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

检查 torch、torch-npu 和 FP16 转换。预期为 `2.13.0+cpu`、`2.13.0.post1` 和 `tensor([0.2500, 0.8750, 1.5000])`。若 ARM 容器的 `/proc/cpuinfo` 显示 GenuineIntel，先看[容器兼容说明](cpu-compat.md)。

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

也可使用 [ModelScope](https://modelscope.cn/models/Qwen/Qwen3.6-35B-A3B) 的 `1a5ae24e867f8d82388070d3f61590158a01d15c`。两站 revision 不同，按同一份[清单](model.sha256)核验 26 个分片和 11 个辅助文件。

```bash
(cd "$MODEL_DIR" && sha256sum -c "$project/docs/model.sha256")
```

<a id="source"></a>
## 3. 检出上游，应用完整补丁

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
## 4. 从源码编译原生库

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

确认 `Native extension` 在本次检出目录中，并看到 `Registered _C_ascend.npu_gemma_rms_norm.default`。若指向系统旧库、报 `undefined symbol` 或缺少该算子，先检查 venv 和构建日志。通过后返回 [README](../README.md#安装后运行) 运行示例和测试。

<a id="tests"></a>
## 5. 功能测试

在打过补丁的 vLLM-Ascend 根目录运行。固定版本下共 364 项，包含上游测试。

```bash
cd "$runtime" &&
python -m pytest -q tests/ut/distributed/expert_transfer \
  tests/ut/ops/test_gdn.py tests/ut/ops/test_gdn_layerwise_kv.py \
  tests/ut/ops/test_gdn_graph_state.py tests/ut/ops/test_gdn_mixed_batch.py
```

若图回调报 `BF16_GRAPH_ABORT`，进程会以状态码 73 直接退出。检查设备进程后重新启动引擎。
