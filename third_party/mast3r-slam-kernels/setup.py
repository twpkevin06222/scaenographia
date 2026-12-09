"""Builds, from the MASt3R-SLAM submodule:

- mast3r_slam_backends: the SLAM back end (Gauss-Newton, matching). Two lines of upstream's CUDA use
  C++ APIs that torch 2.14 removed; they are rewritten in copies under build/, the submodule stays
  as it is: torch::linalg::linalg_norm(dx, ...) -> dx.norm() (the same 2-norm over all elements),
  AT_DISPATCH_*(t.type(), ...) -> t.scalar_type().
- curope: croco's RoPE2D kernel (MASt3R falls back to a slow PyTorch version without it).
- asmk (with asmk.hamming), the retrieval index MASt3R-SLAM uses for loop closure.
"""

import re
from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = Path(__file__).resolve().parent
SLAM = HERE.parent / "MASt3R-SLAM"
BACKEND = SLAM / "mast3r_slam" / "backend"
MAST3R = SLAM / "thirdparty" / "mast3r"
CUROPE = MAST3R / "dust3r" / "croco" / "models" / "curope"
PATCHED = HERE / "build" / "patched"

FIXES = [
    (re.compile(r"torch::linalg::linalg_norm\(dx, std::optional<c10::Scalar>\(\), \{\}, false, \{\}\)"), "dx.norm()"),
    (re.compile(r"(AT_DISPATCH_[A-Z_]+\(\w+)\.type\(\)"), r"\1.scalar_type()"),
]


def patched(src: Path) -> str:
    text = src.read_text()
    for pattern, repl in FIXES:
        text = pattern.sub(repl, text)
    PATCHED.mkdir(parents=True, exist_ok=True)
    out = PATCHED / src.name
    out.write_text(text)
    return str(out.relative_to(HERE))


if not (SLAM / "thirdparty" / "eigen" / "Eigen").is_dir():
    raise SystemExit("Eigen is missing: git submodule update --init --recursive third_party/MASt3R-SLAM")

setup(
    ext_modules=[
        CUDAExtension(
            "mast3r_slam_backends",
            sources=[patched(BACKEND / "src" / f) for f in ("gn.cpp", "gn_kernels.cu", "matching_kernels.cu")],
            include_dirs=[str(BACKEND / "include"), str(SLAM / "thirdparty" / "eigen")],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        ),
        CUDAExtension(
            "curope",
            sources=[patched(CUROPE / "curope.cpp"), patched(CUROPE / "kernels.cu")],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "--use_fast_math"]},
        ),
        # From the .pyx: the vendored hamming.c predates Python 3.12 (longintrepr.h moved).
        *cythonize([Extension("asmk.hamming", [patched(MAST3R / "asmk" / "cython" / "hamming.pyx")])]),
    ],
    cmdclass={"build_ext": BuildExtension},
)
