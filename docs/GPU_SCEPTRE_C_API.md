# GPU SCEPTRE from Python and R

The optional CUDA build exposes the CLI's high-MOI conditional randomization
test (CRT) through C API version 7. Call `sceptre` or `sceptre_grid` once
per screen. The library batches null models, guide assignments and draws
across pairs. A separate call per pair would repeat the setup work.

## Build and install on Linux

Use the same CMake build for the CLI and both bindings. This example targets
the RTX 4060, RTX 4080 and RTX 6000 Ada. Choose an appropriate CUDA architecture
for other cards. The build needs the standard RapidGLM dependencies plus a
CUDA 12 toolkit with nvcc, NVRTC, cuBLAS and the NVIDIA driver.

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release \
  -DRAPIDGLM_CUDA_C_API=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-gpu --target rapidglm_c rapidglm_cli -j4
export RAPIDGLM_C_LIBRARY="$PWD/build-gpu/librapidglm_c.so"
export PYTHONPATH="$PWD/bindings/python${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -c 'import rapidglm; print(rapidglm.cuda_available())'
R CMD INSTALL --preclean bindings/r
```

`RAPIDGLM_CUDA_C_API` enables the CRT and Newton CUDA kernels in the shared
library and CLI. The static library stays CPU-only.

Python loads the library at runtime. R links it at **package installation**
and records the library directory in the runpath. Keep the shared library
and its versioned symlinks there. Both processes must be able to load the
CUDA runtime libraries. Use a fresh session when changing builds. To restore
the self-contained CPU package, unset `RAPIDGLM_C_LIBRARY` and reinstall
with `--preclean`. A default CMake build and the default R installation
require no CUDA toolkit.

## Run a screen

Python takes cells by features and zero-based response indices.

```python
import rapidglm

result = rapidglm.sceptre(
    design, responses, assignments, guides, pairs,
    moi="high", device="cuda", crt_draw="alias_philox",
    threads=8, seed=20260930,
)
print(result.attrs["device_used"], result.attrs["gpu_draws"])
```

R takes features by cells and one-based response indices.

```r
result <- rapidglm::sceptre(
  responses, assignments, design, guides, pairs,
  moi = "high", device = "cuda", crt_draw = "alias_philox",
  threads = 8, seed = 20260930
)
attr(result, "run")[c("device_used", "gpu_draws")]
```

The same options work on `sceptre_grid`. The grid tally stays separate
from the results, as on CPU. See the [C API](C_API.md#sceptre-device-selection-c-api-version-7)
for the original and extended signatures.

| Device | Selection | Defaults when no tail options are supplied |
|---|---|---|
| `cpu` | Default on every installation | Skew-normal, KS check, shared target draws where supported, no confirmation |
| `cuda` | Require an eligible high-MOI screen and CUDA build | Independent empirical draws, 499 then up to 4,999,999 for pairs passing the 0.02 screen |
| `auto` | Select CUDA for eligible screens when available, otherwise CPU | Defaults follow the selected backend |

For a controlled CPU/GPU comparison, explicitly set `approximation="no_approximation"`,
the same `budgets`, sampler, seed, response IDs and thread count. The sampler
defaults to packed hazard on the empirical GPU path. `alias_philox` selects
the fused alias kernel. Both Philox samplers require the CUDA build for CPU
comparisons too. A fit check, positive confirmation budget or explicit
`skew_normal` selects fitted tails on the GPU as in the CLI. With `fit_check="ks"`
the pairs of a target [share their draws](GPU_CRT.md#shared-draws-and-the-ks-check)
on either device. To use the
[Gasperini Tier 2 preset](GPU_CRT.md), supply `gasperini_tier2=True` in
Python or `gasperini_tier2=TRUE` in R and leave the sampler and budgets
unset. Its early stopping thresholds are specific to that panel. The
separate [whole-screen experiment](../benchmarks/gpu_newton/adaptive_projection/README.md)
is outside this API.

SCEPTRE 0.99.0's procedure has two modes. `legacy=True` (`legacy=TRUE` in R,
`RAPIDGLM_FIT_CHECK_LEGACY` in C) replays the package's random numbers and
fits on the CPU, and CUDA scores the draws. `legacy_gpu=True`
(`legacy_gpu=TRUE`, `RAPIDGLM_FIT_CHECK_LEGACY_GPU`) runs the same stages,
tail rule and size estimate with the draws generated and every model fitted
on the GPU, from the seed of the call. It requires `device="cuda"` and
`alias_philox` (its default) or `hazard_philox`. It has no CPU fallback: a
setting that would send a draw or a fit to the CPU, such as
`RAPIDGLM_GPU_FIT=cpu`, is an error. The scalars `gpu_null_retries`,
`gpu_assignment_retries` and `cpu_effect_fits` are zero in this mode, and
`legacy_bounded_nulls` counts the response models whose size is at a bound
of the package's estimate. With `alias_philox` the device also draws a target
assigned in a sixteenth of the cells or more, cell by cell, and
`legacy_dense_pairs` counts the pairs of these targets. See
[the two modes](CLI.md#the-same-procedure-on-the-gpu---legacy-gpu).

## Execution and limits

- Use high MOI, CRT, complement controls and batched scoring, with at most
  seven design columns including the intercept and one million input cells.
  Select the first visible device with `CUDA_VISIBLE_DEVICES` before startup.
  The current device must be logical device 0.
- A CUDA call fits the guide assignment models, the response null models and
  the effects of the discoveries on the GPU. `RAPIDGLM_GPU_ASSIGNMENT=cpu` and
  `RAPIDGLM_GPU_FIT=cpu` move them to the CPU. See
  [model fits on the GPU](GPU_CRT.md#model-fits-on-the-gpu).
- The host handles exceptional fits, dense targets that require direct
  sampling (`legacy_gpu` draws them on the GPU), multiple testing and result
  conversion. The
  [automatic memory policy](GPU_CRT.md#memory) groups tables when necessary,
  so a [card with little memory](GPU_CRT.md#a-card-with-little-memory) needs no
  settings.
- `device_used` identifies the selected backend. Check `gpu_draws` and
  `gpu_counted_pairs` for actual GPU work. Fitted tails can use GPU scoring
  without device counting. Other per-call fields include `gpu_batches`,
  `gpu_cache_passes`, `gpu_largest_cache_bytes`, and the attempt and CPU retry
  counts for GPU null and assignment fits. `gpu_effect_fits` and
  `cpu_effect_fits` count the effects of the discoveries by device.
- Within one process, a CUDA screen has exclusive access to the application
  backend shared by SCEPTRE, QTL and bulk DE. CPU calls can run together.
  The library retains compiled kernels by
  sampler and launch settings. Each call releases its design, worker buffers,
  table cache and solver workspace. The first use of each kernel includes NVRTC
  compilation.
- The same build supports [cis-QTL, DESeq2 and edgeR workflows](GPU_APPLICATION_C_API.md)
  through C API version 8.
