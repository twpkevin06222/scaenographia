#!/bin/sh
# Check out TRELLIS.2's CUDA extensions at pinned commits into src/ and build them as C++20:
# torch 2.14's headers require C++20, but these setup.py files hard-code -std=c++17 (and nvcc
# refuses a second -std, so it can't be overridden from outside). Run once before `uv sync`.
set -eu
cd "$(dirname "$0")"
mkdir -p src

fetch() {  # name url commit
  if [ ! -d "src/$1/.git" ]; then
    git clone --quiet --recursive "$2" "src/$1"
  fi
  git -C "src/$1" fetch --quiet --depth 1 origin "$3" 2>/dev/null || true
  git -C "src/$1" checkout --quiet "$3"
  git -C "src/$1" submodule update --quiet --init --recursive
}

fetch nvdiffrast https://github.com/NVlabs/nvdiffrast.git 253ac4fcea7de5f396371124af597e6cc957bfae  # v0.4.0
fetch cumesh https://github.com/JeffreyXiang/CuMesh.git 12289e1062f0603f2f0d0771b02e1395d247f26f
fetch flex_gemm https://github.com/JeffreyXiang/FlexGEMM.git 6dd94a859c26ee8246888502eada3dd8ad85532e
rm -rf src/o-voxel
cp -r ../../third_party/TRELLIS.2/o-voxel src/o-voxel  # its eigen submodule must be checked out

for d in src/nvdiffrast src/cumesh src/flex_gemm src/o-voxel; do
  grep -rl -- "c++17" "$d/setup.py" 2>/dev/null | xargs -r sed -i 's/c++17/c++20/g'
done
# o-voxel names cumesh and flex_gemm by git URL; this env provides them from src/ instead.
sed -i '/@ git+https/d' src/o-voxel/pyproject.toml
grep -l "c++20" src/*/setup.py
