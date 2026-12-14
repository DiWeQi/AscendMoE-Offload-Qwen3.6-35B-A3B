#!/usr/bin/env bash
set -euo pipefail
: "${runtime:?source env.sh}" "${MODEL_DIR:?source env.sh}" "${WORK:?source env.sh}"
here=$(cd "$(dirname "$0")" && pwd)
test -z "${PYTHONOPTIMIZE:-}" || { echo 'Python assertions must be enabled'; exit 1; }
(cd "$runtime" && sha256sum -c "$here/../../patches/source.sha256")
out=$(mktemp -d "$WORK/decode.XXXXXXXX")
echo "Run directory $out"
cd "$out"
cp "$here"/{support.py,callback.py,run.py,policy.cpp,config.json,prompt-ids.json.gz,reference.json,frozen.json} .
g++ -std=c++17 -fPIC -shared -O3 -ffp-contract=off policy.cpp -o policy.so
python -u run.py 2>&1 | tee engine.log
python "$here/../verify.py" "$out"
