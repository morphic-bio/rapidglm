#!/bin/bash
# Pass the source tree, the CUDA Newton CMake build and LAPACKE prefix.
set -euo pipefail
source_root=$1
build=$2
deps=$3
cuda=${CUDA_HOME:-/usr/local/cuda-12.3}
nvcc -std=c++17 -arch=sm_89 -O3 -c extra.cu -o extra.o
g++ -std=c++17 -O3 -DNDEBUG -DRAPIDGLM_NEWTON_TRIAL -fopenmp \
    -I"$source_root/include" -I"$source_root/benchmarks/gpu_newton" -I"$deps/include" \
    families.cpp extra.o "$build/librapidglm_cuda_newton.a" "$deps/liblapacke.a" \
    -lopenblas -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcudart -lcublas -o families
