"""Verify the GPU toolchain: torch built for CUDA 13, sm_120 GPU usable, nvcc 13.x matching torch.

Usage: uv run python scripts/check_gpu.py   (exits 1 if any check fails)
"""

import os
import re
import shutil
import subprocess
import sys

failures: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        failures.append(name)


try:
    import torch
except ImportError:
    sys.exit("[FAIL] torch not installed: run `uv sync --all-groups`")

cuda = torch.version.cuda or ""
check(
    "torch",
    cuda.startswith("13."),
    f"{torch.__version__}, built for CUDA {cuda or 'none (CPU build)'}",
)

if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    check("gpu", True, f"{torch.cuda.get_device_name(0)}, sm_{cap[0]}{cap[1]}")
    check(
        "sm_120",
        "sm_120" in torch.cuda.get_arch_list(),
        f"torch arch list {torch.cuda.get_arch_list()}",
    )
    x = torch.randn(1024, 1024, device="cuda")
    y = (x @ x).cpu()
    check(
        "matmul",
        torch.allclose(y, x.cpu() @ x.cpu(), atol=1e-2),
        "1024x1024 on GPU matches CPU",
    )
else:
    check("gpu", False, "torch.cuda.is_available() is False (driver or CUDA mismatch)")

cuda_home = os.environ.get("CUDA_HOME")
nvcc = os.path.join(cuda_home, "bin", "nvcc") if cuda_home else shutil.which("nvcc")
check("CUDA_HOME", bool(cuda_home), cuda_home or "not set")
if nvcc and os.path.exists(nvcc):
    out = subprocess.run(
        [nvcc, "--version"], check=True, capture_output=True, text=True
    ).stdout
    m = re.search(r"release (\d+)\.(\d+)", out)
    ver = f"{m[1]}.{m[2]}" if m else "unknown"
    check(
        "nvcc",
        bool(m) and m[1] == cuda.split(".")[0],
        f"{nvcc} release {ver}, torch CUDA {cuda}",
    )
else:
    check("nvcc", False, "not found (set CUDA_HOME to the CUDA 13.x toolkit)")

sys.exit(1 if failures else 0)
