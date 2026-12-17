#!/bin/bash
# Run after panel.py. One GPU on this host, pass its advisory lock as $1.
set -euo pipefail
exec 8>"$1"
flock -n 8
export OMP_DYNAMIC=false OMP_PROC_BIND=true OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=8
single=${SINGLE_CPU:-24}
multiple=${MULTI_CPU:-24-31}
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA GeForce RTX 4080"
sha256sum -c input.sha256
mkdir measurements
sha256sum families > measurements/exe.sha256
run() {
    local round=$1 model=$2 count=$3 method=$4 reps=$5 cores="$single"
    if [[ $method == cpu8 ]];then cores=$multiple;fi
    local base="measurements/$model-$method-$count-$round"
    echo "$(date -u +%FT%TZ) $base on $cores"
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    taskset -c "$cores" ./families "$model" "$count" "$method" "$reps" "$base.txt" > "$base.times"
}
for round in 1 2 3; do
    models=(gaussian poisson binomial nb)
    if [[ $round == 2 ]]; then models=(nb binomial poisson gaussian); fi
    if [[ $round == 3 ]]; then models=(poisson gaussian nb binomial); fi
    for model in "${models[@]}"; do
        # Keep first calls in separate processes and alternate the two workloads.
        if [[ $round == 1 ]]; then
            run "$round" "$model" 1 cpu 9
            run "$round" "$model" 96 cpu8 3
        fi
        if [[ $round == 2 ]]; then run "$round" "$model" 96 series 3; fi
        run "$round" "$model" 1 gpu 9
        run "$round" "$model" 96 gpu 3
        if [[ $model == nb ]]; then
            run "$round" "$model" 1 resident 9
            run "$round" "$model" 96 resident 3
        fi
        if [[ $round != 2 ]]; then run "$round" "$model" 96 series 3; fi
        if [[ $round == 1 ]]; then run "$round" "$model" 96 cpu 3; fi
    done
done
sha256sum -c input.sha256
sha256sum -c measurements/exe.sha256
