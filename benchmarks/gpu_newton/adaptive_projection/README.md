# Gasperini adaptive resampling benchmark

This is the configuration of the two-stage whole-screen workflow in the
RapidGLM preprint. It runs in the ordinary CUDA CLI as
[`adaptive_empirical`](../../../docs/GPU_ADAPTIVE.md). It uses independent
draws to screen and confirm associations. The planning values are specific to
the high-MOI Gasperini screen. For general analyses, use the
[regular SCEPTRE interface](../../../docs/GPU_SCEPTRE_C_API.md).

## Run

Build with [CUDA enabled](../../../docs/GPU_SCEPTRE_C_API.md#build-and-install-on-linux)
and [prepare the whole-screen files](../../../docs/GPU_CRT.md#prepare-the-input).
Starting in the repository root, run in a fresh output directory with the
prepared files. The following assumes the files are in `build-gpu/gas`.

```sh
root=$PWD
bench=$root/benchmarks/gpu_newton/adaptive_projection
cmake --build build-gpu -j4 --target rapidglm_cli
cd "$root/build-gpu/gas"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_DYNAMIC=false OMP_PROC_BIND=true
export RAPIDGLM_GPU=crt
"$root/build-gpu/rapidglm" sceptre "$bench/adaptive.json"
```

Use [adaptive.json](adaptive.json) with explicit pairs. Paths are relative
to the working directory. The separate [fitted.json](fitted.json) runs the
fitted-tail workflow on the same inputs. The GPU fits the assignment and null
models and the effects, and no other variables are needed.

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
   denominator. Effect estimation follows adjustment and runs on the
   [GPU](../../../docs/GPU_CRT.md#model-fits-on-the-gpu).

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

Use a new or empty `block_cache` directory for each run. A screen cannot be
resumed. The [memory regression check](check_memory.py) compares a single pass,
automatic sizing and capped memory on a small panel.
