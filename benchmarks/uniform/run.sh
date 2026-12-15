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
cp "$here"/*.py "$here"/*.json "$here"/policy.h .
export VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export VLLM_CACHE_ROOT="$out/vcache" TRITON_CACHE_DIR="$out/triton" TORCHINDUCTOR_CACHE_DIR="$out/inductor"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
python prepare.py "$mode" "$@"
mkdir pr
cp -a "$runtime/vllm_ascend" pr/
export PYTHONPATH="$out/pr:${PYTHONPATH:-}"
flags=(-std=c++17 -fPIC -shared -O3 -ffp-contract=off -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64")
if [[ "$mode" == fixed ]]; then
    graph=vllm_ascend/distributed/expert_transfer/bf16_decode_graph.py
    test "$(realpath "pr/$graph")" = "$out/pr/$graph"
    cp "$here/../../patches/fixed-decode.patch" "$here/fixed_transfer.cpp" .
    git -C pr -c core.autocrlf=false apply --no-index "$out/fixed-decode.patch"
    echo "3af411331a915621ca31837ea9cee114b1b8e96f0868e77d47ec226f82623d4e  pr/$graph" | sha256sum -c -
    g++ "${flags[@]}" -pthread -Wl,-z,defs fixed_transfer.cpp -lascendcl -o fixed_transfer.so
    sha256sum fixed-decode.patch "pr/$graph" >graph.sha256
    entry=run.py
else
    test "$(realpath pr/vllm_ascend/worker/v2/model_runner.py)" = "$out/pr/vllm_ascend/worker/v2/model_runner.py"
    cp "$here/policy.cpp" .
    g++ "${flags[@]}" policy.cpp -lascendcl -o policy.so
    export NO_PROXY=127.0.0.1,localhost
    unset OPENAI_API_KEY VLLM_API_KEY
    python worker.py
    entry=serve.py
fi
sha256sum *.py *.json *.cpp *.h *.so >inputs.sha256
bind=()
if [[ -n "${MOE_CPUS:-}" ]]; then bind=(taskset -c "$MOE_CPUS"); fi
"${bind[@]}" python -u "$entry" 2>&1 | tee engine.log
