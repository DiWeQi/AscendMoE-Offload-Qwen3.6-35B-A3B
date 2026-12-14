"""Check the source checkouts and native operator before loading weights."""

import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

ASCEND = "636376f5eefbe14264369c2acc929db0e64b18f9"
CORE = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"


def checkout(module, expected):
    root = Path(module.__file__).resolve().parent.parent
    print(module.__name__, root)
    if not (root / ".git").exists():
        print("No Git metadata. Verify this build manually against", expected)
    else:
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != expected:
            raise RuntimeError(f"Expected {expected}, found {revision} in {root}")
        print("HEAD", revision)
    return root


def main():
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise RuntimeError("Set VLLM_ENABLE_V1_MULTIPROCESSING=0 for this example")
    print("Python", sys.version.split()[0], sys.executable)
    import torch
    import torch_npu
    import vllm
    import vllm_ascend

    print("torch", torch.__version__, "torch_npu", torch_npu.__version__)
    checkout(vllm, CORE)
    root = checkout(vllm_ascend, ASCEND)
    manifest = Path(__file__).resolve().parents[1] / "patches/source.sha256"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Patched source mismatch: {path}")
    name = "vllm_ascend.vllm_ascend_C"
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.origin:
        raise RuntimeError(f"Missing {name}. Build the Ascend native extension first.")
    print("Native extension", Path(spec.origin).resolve())
    importlib.import_module(name)
    print("Registered", torch.ops._C_ascend.npu_gemma_rms_norm.default)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"Environment check failed: {exc}") from exc
