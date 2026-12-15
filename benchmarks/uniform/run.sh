#!/usr/bin/env bash
set -euo pipefail
: "${runtime:?source env.sh}" "${MODEL_DIR:?source env.sh}" "${WORK:?source env.sh}" "${ASCEND_HOME_PATH:?source CANN}"
mode=${1:-fixed}
if (( $# )); then shift; fi
case "$mode" in fixed|online) ;; *) echo "Usage: bash run.sh [fixed|online] [--additional-config JSON]" >&2; exit 2;; esac
test -z "${PYTHONOPTIMIZE:-}" || { echo "Python assertions must be enabled"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
test "$(git -C "$runtime" rev-parse HEAD)" = 636376f5eefbe14264369c2acc929db0e64b18f9
(cd "$runtime" && sha256sum -c "$here/../../patches/source.sha256")
out=$(mktemp -d "$WORK/uniform-$mode.XXXXXXXX")
echo "Run directory $out"
cd "$out"
cp "$here"/*.py "$here"/*.json "$here"/policy.cpp .
export VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export VLLM_CACHE_ROOT="$out/vcache" TRITON_CACHE_DIR="$out/triton" TORCHINDUCTOR_CACHE_DIR="$out/inductor"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
g++ -std=c++17 -fPIC -shared -O3 -ffp-contract=off policy.cpp -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -o policy.so
python prepare.py "$mode" "$@"
entry=run.py
if [[ "$mode" == online ]]; then
    mkdir pr
    cp -a "$runtime/vllm_ascend" pr/
    test "$(realpath pr/vllm_ascend/worker/v2/model_runner.py)" = "$out/pr/vllm_ascend/worker/v2/model_runner.py"
    export PYTHONPATH="$out/pr:$PYTHONPATH" NO_PROXY=127.0.0.1,localhost
    unset OPENAI_API_KEY VLLM_API_KEY
    python worker.py
    entry=serve.py
fi
sha256sum *.py *.json policy.cpp policy.so >inputs.sha256
bind=()
if [[ -n "${MOE_CPUS:-}" ]]; then bind=(taskset -c "$MOE_CPUS"); fi
"${bind[@]}" python -u "$entry" 2>&1 | tee engine.log
