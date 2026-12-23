#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build and profile the single-GPU B33 workload inside an existing CUDA container.
set -Eeuo pipefail
umask 077

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../.." && pwd)
deps="$root/.native"
mode=${1:-all}
arch=${CUDA_ARCH:-80}
jobs=${JOBS:-8}
python=${PYTHON:-python3}
fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
case "$mode" in
    all|build|profile|check) ;;
    -h|--help) echo "Usage: bash profile_native.sh [all|build|profile|check]  (CUDA_ARCH=80 JOBS=8 PYTHON=python3)"; exit 0 ;;
    *) fail "Expected all, build, profile or check" ;;
esac
[[ $arch =~ ^[0-9]+$ && $jobs =~ ^[1-9][0-9]*$ ]] || fail "Invalid CUDA_ARCH or JOBS"
cd "$root"
python=$("$python" -c 'import sys; print(sys.executable)') || fail "Python 3 is required"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
outputs="outputs/native-sm$arch"
export PYTHONPATH="$root/build/cerium/python:$deps/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$root/build/cerium/runtime:${CUDA_HOME:-/usr/local/cuda}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ "$mode" != profile ]]; then
    for tool in git cmake make c++; do command -v "$tool" >/dev/null || fail "Missing $tool"; done
    export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
    nvcc=$(command -v "${NVCC:-nvcc}") || fail "nvcc missing. Use a CUDA devel image or set NVCC."
    cuda=$(dirname "$(dirname "$(readlink -f "$nvcc")")")
    export LD_LIBRARY_PATH="$cuda/lib64:$LD_LIBRARY_PATH"
    "$nvcc" --version >&2
    "$nvcc" --list-gpu-code | grep -Fx "sm_$arch" >&2 || fail "nvcc does not support sm_$arch"
    "$python" -c 'import sysconfig,pathlib,sys
if not (pathlib.Path(sysconfig.get_path("include"))/"Python.h").exists():
    sys.exit("Install the Python development headers for this interpreter")'
fi

# Accept system NCCL, an explicit SDK, or the versioned library from the CUDA wheel.
nccl_args=()
nccl=${NCCL_ROOT_DIR:-}
if [[ -z "$nccl" && ! -f /usr/include/nccl.h && ! -f /usr/local/include/nccl.h ]]; then
    nccl=$("$python" -c 'import sys,pathlib
print(next((str(pathlib.Path(p)/"nvidia/nccl") for p in sys.path if (pathlib.Path(p)/"nvidia/nccl/include/nccl.h").is_file()), ""))')
fi
if [[ -n "$nccl" ]]; then
    nccl=$(cd "$nccl" && pwd)
    [[ -f "$nccl/include/nccl.h" ]] || fail "Missing $nccl/include/nccl.h"
    lib=
    for file in "$nccl"/{lib,lib64}/libnccl.so{,.2}; do
        if [[ -f "$file" ]]; then lib=$file; break; fi
    done
    [[ -n "$lib" ]] || fail "No libnccl.so or libnccl.so.2 under $nccl"
    nccl_args=("-DNCCL_INCLUDE_DIR=$nccl/include" "-DNCCL_LIBRARY=$lib")
    export CPATH="$nccl/include${CPATH:+:$CPATH}"
    export LD_LIBRARY_PATH="$(dirname "$lib"):$LD_LIBRARY_PATH"
fi

if [[ "$mode" != build ]]; then
    if [[ -z "${NSYS:-}" ]] && ! command -v nsys >/dev/null; then
        for file in /opt/nvidia/*/*/{bin,host/target-linux-x64,target-linux-x64}/nsys; do
            if [[ -x "$file" ]]; then export NSYS=$file; break; fi
        done
    fi
    command -v "${NSYS:-nsys}" >/dev/null || fail "Install Nsight Systems CLI or set NSYS=/path/to/nsys"
    "${NSYS:-nsys}" --version >&2
    nvtx=$("$python" -c 'import sys,pathlib
print(next((str(pathlib.Path(p)/"nvidia/nvtx/lib") for p in sys.path if (pathlib.Path(p)/"nvidia/nvtx/lib/libnvToolsExt.so.1").is_file()), ""))')
    if [[ -n "$nvtx" ]]; then export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$nvtx"; fi
    "$python" -c 'import ctypes as c; c.CDLL("libcudart.so")' || fail "Set CUDA_HOME to the CUDA toolkit directory"
    "$python" -c 'import ctypes as c; c.CDLL("libnvToolsExt.so.1")' || fail "Install NVTX for CUDA 12 (nvidia-nvtx-cu12)"
fi
if [[ "$mode" == check ]]; then
    "$python" -c 'import numpy, tqdm'
    printf 'Tool check passed. CMake checks NCCL and SEAL during build.\n'
    exit 0
fi

fetch_source() {
    local dir=$1 tag=$2 url=$3
    if [[ ! -f "$dir/CMakeLists.txt" ]]; then
        git clone --depth 1 --branch "$tag" "$url" "$dir"
    fi
}

build_native() {
    mkdir -p "$deps"
    if [[ ! -f third_party/pybind11/CMakeLists.txt ]]; then
        git submodule update --init --recursive third_party/pybind11
    fi
    if ! "$python" -c 'import numpy, tqdm' 2>/dev/null; then
        "$python" -m pip install --target "$deps/python" 'numpy>=1.24,<3' tqdm
    fi
    if [[ -z "${SEAL_DIR:-}" ]]; then
        export SEAL_DIR="$deps/install/lib/cmake/SEAL-4.1"
        if [[ ! -f "$SEAL_DIR/SEALConfig.cmake" ]]; then
            fetch_source "$deps/SEAL" v4.1.1 https://github.com/microsoft/SEAL.git
            cmake -S "$deps/SEAL" -B "$deps/seal-build" -DCMAKE_BUILD_TYPE=Release \
                -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_INSTALL_PREFIX="$deps/install" \
                -DSEAL_BUILD_DEPS=OFF -DSEAL_USE_MSGSL=OFF -DSEAL_USE_ZLIB=OFF -DSEAL_USE_ZSTD=OFF
            cmake --build "$deps/seal-build" -j "$jobs"
            cmake --install "$deps/seal-build"
        fi
    fi
    fetch_source "$deps/fmt" 9.1.0 https://github.com/fmtlib/fmt.git
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$python" \
        -DSEAL_DIR="$SEAL_DIR" -DFETCHCONTENT_SOURCE_DIR_FMTLIB="$deps/fmt" \
        -DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_CUDA_ARCHITECTURES="$arch" "${nccl_args[@]}"
    cmake --build build -j "$jobs"
    cd "$here"
    "$python" -c 'import cerium.runtime, cerium.compiler'
    if [[ ! -s resnet20_params.pkl || params.py -nt resnet20_params.pkl ]]; then
        "$python" params.py
    fi
    mkdir -p "$outputs"
    "$python" resnet.py --gpus 1 --prefix "$outputs/"
    for fn in bootstrap_32K_33_1gpus relu main_1gpus; do
        echo "Compiling $fn for sm_$arch" >&3
        make -j "$jobs" all NVCC="$nvcc" CUDA_ARCHITECTURES="$arch" FNAME="$fn" DIRNAME="$outputs"
        mkdir -p "$outputs/compiled/$fn"
        cp -a "$outputs/$fn/output/." "$outputs/compiled/$fn/"
    done
}

if [[ "$mode" != profile ]]; then
    mkdir -p "$here/logs"
    log=$(mktemp "$here/logs/native-build.XXXXXXXX")
    echo "Building Cerium and single-GPU ResNet20. Log: $log" >&2
    trap 'status=$?; if [[ $status != 0 ]]; then echo "Build failed. See $log" >&2; tail -n 25 "$log" >&2; fi' EXIT
    build_native 3>&2 >"$log" 2>&1
    trap - EXIT
    echo "Build complete (sm_$arch)." >&2
fi
if [[ "$mode" != build ]]; then
    cd "$here"
    exec "$python" profile_resnet20.py --outputs "$outputs"
fi
