# Gasperini adaptive resampling benchmark

This optional executable reproduces the two-stage whole-screen workflow
in the RapidGLM preprint. It uses independent draws to screen and confirm
associations. It is specific to the high-MOI Gasperini design and its
preselected planning values. For general analyses, use the
[regular SCEPTRE interface](../../../docs/GPU_SCEPTRE_C_API.md).

## Run

Build with [CUDA enabled](../../../docs/GPU_SCEPTRE_C_API.md#build-and-install-on-linux)
and [prepare the whole-screen files](../../../docs/GPU_CRT.md#prepare-the-input).
Starting in the repository root, run in a fresh output directory with the
prepared files. The following assumes the files are in `build-gpu/gas`.

```sh
root=$PWD
bench=$root/benchmarks/gpu_newton/adaptive_projection
cmake --build build-gpu -j4 --target rapidglm_gpu_adaptive
cd "$root/build-gpu/gas"
mkdir blocks
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_DYNAMIC=false OMP_PROC_BIND=true
export RAPIDGLM_GPU=crt RAPIDGLM_GPU_FIT=compact RAPIDGLM_GPU_ASSIGNMENT=binomial
export RAPIDGLM_GPU_ALIAS_CACHE_MB=auto RAPIDGLM_GPU_CRT_TARGETS=64
export RAPIDGLM_GPU_CRT_SCORES=1048576 RAPIDGLM_GPU_CRT_PINNED=1 RAPIDGLM_GPU_CRT_COUNTS=1
export STUDY_EFFECT_BATCH=96
"$root/build-gpu/rapidglm_gpu_adaptive" sceptre "$bench/adaptive.json"
```

Use [adaptive.json](adaptive.json) with explicit pairs. Paths are relative
to the working directory. The separate [fitted.json](fitted.json) works with
the standard CUDA CLI and the same inputs. The benchmark executable requires
`confirmation_seed`. The standard CUDA CLI accepts it with
[`adaptive_empirical`](../../../docs/GPU_ADAPTIVE.md).

## Sampling and output

1. The pilot uses a planning threshold of `alpha * prior_r / prior_m`.
   The configuration uses 3,814 discoveries among 27,244,188 eligible tests
   from the earlier fitted-tail run. Screening counts both empirical tails
   at increasing depths, stopping unlikely candidates by a binomial rule.
2. The surviving pairs determine a provisional Benjamini–Hochberg threshold
   using the **full** number of eligible discovery tests. This threshold
   sets a fixed confirmation depth for each selected pair. In the whole
   screen, 3,255 pairs received 999,999 new draws and 3,246 pairs near the
   cutoff received 2,681,515. Controls use a separate cap of 199,999.
3. The second seed drives confirmation. The reported p-values use only
   confirmation draws. The final adjustment retains the full discovery
   denominator. Effect estimation follows adjustment. The GPU effect
   batches require the original 207,324 cells and six-column design.
   Unset `STUDY_EFFECT_BATCH` to fit effects on the CPU.

`adaptive.tsv` is a compact table of selected tests and controls.
`adaptive.screen.bin` records the pilot in discovery-list order.
`adaptive.rule.tsv`, `adaptive.plan.tsv`, `adaptive.route.tsv` and
`adaptive.million.tsv` record stopping thresholds, depths, routing and
counts at the 999,999-draw checkpoint. See [the comparison with R
SCEPTRE](../../../docs/GPU_CRT.md) for discoveries and timings.

## Automatic block width

`block_width: "auto"` groups targets according to available GPU memory.
The preprint timings used widths of 1,259 on the RTX 4060 and 3,776 on the
RTX 4080 and RTX 6000 Ada. To request a fixed width, set `block_width` in
the configuration. Each group repeats the pilot null fits. All groups feed
one routing decision and one final adjustment per family.

Use a new, empty `block_cache` directory for each run. To resume the identical
input and configuration, set `resume_blocks` to the number of complete leading
blocks. The cache checks seeds, budget, block width, index and row count.
It does not hash the inputs. Never reuse blocks after changing input data or
the pair order. The [memory regression check](check_memory.py) compares a
single pass, automatic sizing, capped memory and resumption on a small panel.
