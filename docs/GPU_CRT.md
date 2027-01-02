# GPU resampling for the Gasperini screen

The high-MOI SCEPTRE workflow draws new guide assignments under a conditional
randomization null. RapidGLM can fit the guide and response models in batches
on a GPU, keep sampling tables on the device, and generate, project and score
draws there. CPU workers coordinate the batches, retry exceptional fits and
adjust p-values. See [installation and API examples](GPU_SCEPTRE_C_API.md)
for other datasets.

## Fractional assignments

The CUDA CLI and C++ support high-MOI CRTs with user-supplied presence
values, complement controls and one to seven design columns including
the intercept. C, Python and R do not expose this option.

On the CUDA CLI, add `"fractional_assignments": true` and
`"reuse_draws": false` to the [input file](CLI.md)
and run `RAPIDGLM_GPU=crt rapidglm sceptre config.json`. Leave GPU fit,
assignment and CRT overrides unset. In a CUDA C++ build with
`RAPIDGLM_CUDA_TRIAL` and `src/gpu_trial.cpp`, set
`gpu_trial::mode = gpu_trial::Mode::crt` and call
`gpu_trial::configure_crt()` once before starting workers. Set the
following fields on the options passed to `sceptre()`.

```cpp
o.fractional_assignments = true;
o.crt_draw = CrtDraw::direct;
o.reuse_draws = false;
o.batch_scoring = true;
```

The host fits both models. Each CUDA batch returns its null scores to
the host for ordinary calibration or counting. Larger draw budgets span
batches. Leave sequential screening, shared screening and early stopping
off. The binary options `gpu_direct`, `adaptive_empirical` and
`gasperini_tier2` are incompatible.

The run record gives the sampler in `crt_draw_used` and the number of
completed fractional device tests in `gpu_trial.fractional_pairs`.
With no device, insufficient workspace or more than one million cells,
the CPU runs the direct sampler. See `gpu_trial.fallback` for the reason.
For a separate CPU comparison choose `crt_draw: "direct"` with the same
seed and stream keys. The default CPU hazard sampler uses different draws.
See [the method](../METHODS.md#fractional-assignments) for tie handling.

## Model fits on the GPU

With `RAPIDGLM_GPU=crt` three kinds of model are fitted on the GPU by default.

| Fit | Run on the CPU instead with | Also on the CPU |
|---|---|---|
| Guide assignment (binomial) | `RAPIDGLM_GPU_ASSIGNMENT=cpu` | Fits that separate or do not converge. |
| Response null (negative binomial) | `RAPIDGLM_GPU_FIT=cpu` | Fits that fail or end at a bound of theta. |
| Effects of discoveries (`log2fc`, `log2fc_se`) | `RAPIDGLM_GPU_FIT=cpu` | See below. |

Effects are fitted after the multiple-testing adjustment, so they cannot change
a P value or a call. The GPU fits them for negative-binomial models with ML
dispersion, up to seven design columns and one million cells, with or without
offsets. Fixed dispersion, other families, weights, ridge, robust or Cox-Reid
fits, non-targeting controls, fractional assignments, `warm_start_effects:
false` and `effect_fits: "all"` use the CPU. The GPU first fits a Poisson model
to each pair. A pair goes to the CPU if that fit shows no overdispersion, because
the CPU then fits from two starts and keeps the better, or if a GPU fit does not
converge. The GPU estimates and standard errors agree with the CPU's
to a relative 1e-9.

`effects_fitted` in `.run.json` counts the effects of the discoveries fitted on
each device. `gpu_fit` and `gpu_assignment` record the other two fits. C, Python
and R return `gpu_effect_fits` and `cpu_effect_fits`, and read the same
variables. A QTL call of the library ignores `compact` and `binomial`, which
apply only to `sceptre`.

`RAPIDGLM_GPU_FIT` also accepts `generic`, `specialized` and `compact`. They
select the kernel of the null fits. `compact` is the default.

## Whole-screen benchmark

The preprint evaluates 7,418 genes against 3,776 enhancer targets in 207,324
K562 cells from the Gasperini et al. at-scale CRISPRi screen. This gives
28,010,368 discovery pairs, plus 5,000 negative and 130 positive controls.
After pairwise quality control, 27,244,188 discovery pairs entered the
Benjamini–Hochberg adjustment at 10% FDR. The controls are adjusted separately.

| Workflow | Host cores | GPU | Seconds | Peak device MiB | Discoveries | Also called by R SCEPTRE |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| R SCEPTRE 0.99.0 | 8 P | — | 173,616.35 | — | 4,628 | 4,628 |
| Strict fitted tail | 8 P | RTX 4060 | 3,651.23 | 4,476 | 3,814 | 3,740 |
| Strict fitted tail | 8 P | RTX 4080 | 1,403.61 | 8,542 | 3,814 | 3,740 |
| Adaptive empirical | 8 P | RTX 4060 | 3,564.72 | 3,182 | 4,336 | 4,092 |
| Adaptive empirical | 8 E | RTX 4080 | 1,323.19 | 8,435 | 4,336 | 4,092 |
| Adaptive empirical | 8 TR | RTX 6000 Ada | 834.62 | 8,628 | 4,336 | 4,092 |

P and E denote performance and efficiency cores on Core i9-13900KF workstations.
TR denotes Threadripper PRO 5965WX cores. The R baseline and the RTX 4080
fitted-tail command used the same eight performance cores. Their wall times
give 173,616.35 / 1,403.61 = **123.7×**. Timing includes startup, input, fitting,
resampling, adjustment and output. Peaks are sampled GPU memory. Each
combination was measured once on development builds. Host load, output size
and the statistical procedures vary across rows. The speedups compare complete
workflows. Shared calls measure agreement with R SCEPTRE. Assessing biological accuracy requires independent evidence.

The fitted-tail and adaptive rows above used independent draws for every pair.
None of them repeats SCEPTRE's scheme. For that scheme see
[shared draws](#shared-draws-and-the-ks-check).

## Prepare the input

Place the [GSE120861](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE120861)
files listed in [prepare_benchmark_data.py](../scripts/prepare_benchmark_data.py)
under `validation/local-data/gasperini2019`. From the repository root, with
NumPy, pandas and SciPy installed, run the following commands in one shell.

```sh
root=$PWD
bench=$root/benchmarks/gpu_newton/adaptive_projection
python3 scripts/prepare_benchmark_data.py gasperini --output "$root/build-gpu/gas"
cd "$root/build-gpu/gas"
python3 "$bench/write_pairs.py"
sha256sum pairs_tier3.tsv
```

The script expands the discovery targets across responses and retains the
controls. The resulting TSV contains 28,015,498 data rows. Its SHA-256 is
`8ec2eda1641b8c7f2b9e889021e5125bca2debd4e27b8c77929a5e4e54179e3a`.

## Fitted-tail run on the RTX 4080

Use the [CUDA build](GPU_SCEPTRE_C_API.md#build-and-install-on-linux)
with the optional Newton optimizations. From the prepared data directory,
run the regular CLI with the [fitted-tail configuration](../benchmarks/gpu_newton/adaptive_projection/fitted.json).

```sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAPIDGLM_GPU=crt
"$root/build-gpu/rapidglm" sceptre "$bench/fitted.json"
```

The command writes a full table, about 4.2 GiB in the measured run. The
configuration explicitly selects the fused alias sampler, independent draw
streams, skew-normal fitting with a strict tail check and confirmation of
small p-values. The budgets were 499, 4,999 and 19,999 draws, with confirmation
to 199,999. The run made 17,893,678,320 draws. The 124× result refers to these
settings. The current GPU CLI defaults to direct empirical counting. The
[adaptive benchmark](../benchmarks/gpu_newton/adaptive_projection/README.md)
uses its own stopping rule and a compact result table. The regular CUDA CLI
offers [adaptive empirical screening and confirmation](GPU_ADAPTIVE.md)
with direct GPU draws for common targets.

## Shared draws and the KS check

From 1.9.0 the GPU can share the draws of a target among its pairs, as the CPU
does. With budgets of 499, 4,999 and 19,999 draws, `fit_check: "ks"` and no
confirmation, this follows SCEPTRE's scheme. The rule that accepts a fitted
curve approximates SCEPTRE's, and the random numbers differ. From the prepared
data directory, run the CLI with the
[shared-draw configuration](../benchmarks/gpu_newton/adaptive_projection/shared.json)
and the environment of the previous section.

```json
{"approximation": "skew_normal", "fit_check": "ks", "confirm_draws": 0,
 "reuse_draws": true, "budgets": [499, 4999, 19999], "screen": 0.02}
```

- Each draw is keyed by the seed, the target and the number of the draw. The
  device generates it again for every pair of the target, so nothing is stored
  and the target groups of the low-memory mode do not change the results.
- An explicit `fit_check: "ks"` shares draws by default, on the GPU as on the
  CPU. Python and R follow the same rule with `device="cuda"` and
  `fit_check="ks"`. In 1.8.0 the GPU drew independently for this request.
- Without a fit check the GPU keeps its default of independent empirical counts.
  The strict check also keeps independent draws.
- `reuse_draws: true` in 1.8.0 scored every pair on the CPU. It now runs on the
  device. Check `reuse_draws` and `gpu_trial.crt_draws` in the run record.
- For the same draws on both devices, name the same sampler. The fused kernel
  adds the cells of a draw in another order, so fitted p-values can differ in
  their last digits.
- The assignment model is fitted on the device by default. Its rounding can
  change a few draws of a target, and then the p-values of that target differ
  by more. In the whole Gasperini test set this affected 298 of 27,249,180
  tested pairs, from two targets, by up to 0.3%. No call changed. With
  `RAPIDGLM_GPU_ASSIGNMENT=cpu`, these pairs agreed with the CPU to a relative
  1e-12.

### SCEPTRE 0.99.0's own stages

`rapidglm sceptre config.json --legacy-gpu` keeps the draws and the fits of
this section and replaces the budgets and the KS check by the package's
procedure: a 499-draw screen at 0.02, then 4,999 fresh draws for the package's
skew-normal rule and empirical fallback. It also draws a target assigned in a
sixteenth of the cells or more on the device, so every pair of a screen with
many guides in a cell stays there. `--legacy` is the replay of the
package's random numbers and R's fits on the CPU. See
[the two modes](CLI.md#the-same-procedure-on-the-gpu---legacy-gpu).

## Memory

The regular CLI groups targets when sampling tables exceed the cache budget.
The groups reuse null fits and feed a single adjustment per family. The
RTX 4060 fitted-tail run used two groups. Automatic mode budgets up to half
of the free device memory. Set `RAPIDGLM_GPU_ALIAS_CACHE_MB` for fused alias
tables or `RAPIDGLM_GPU_HAZARD_CACHE_MB` for packed hazard tables to limit the
budget in MiB. A zero limit streams the tables. `RAPIDGLM_GPU_CRT_LOW_VRAM=0`
disables grouping. Leave `RAPIDGLM_GPU_CRT` unset with `alias_philox`.

### A card with little memory

Nothing needs to be set. Each stage sizes its work from the free memory of the
card.

- The targets are divided into groups whose sampling tables fit. In
  `adaptive_empirical` runs this is `block_width: "auto"`, the default.
- Effect fits use smaller batches, and null and assignment fits are retried in
  smaller batches if an allocation fails. With no room for one fit, the CPU
  does the rest.
- `RAPIDGLM_GPU_ALIAS_CACHE_MB` limits the sampling tables and
  `RAPIDGLM_GPU_WORKSPACE_MB` the memory of the effect fits. Both change the
  grouping or the batches. Effects do not depend on the batch size. With GPU
  null fits, a statistic can differ in its last digits between groupings. On
  1,200 Gasperini pairs in one and two groups, the draw counts and the result
  table were identical.
- A small `RAPIDGLM_GPU_WORKSPACE_MB` also enters the memory estimate made
  before `adaptive_empirical`, `gpu_direct` and fractional runs. Below about
  256 MiB the whole run uses the CPU.

## Gasperini Tier 2 preset

The optional `gasperini_tier2` flag in the regular CLI and bindings applies
to the 100-target Tier 2 panel. It requires two-sided high-MOI GPU tests with
independent fused alias draws and empirical counting. The screen starts at
499 draws. A discovery pair is assigned p = 1 for adjustment when its smaller
tail count reaches two at 499, 2,499, 12,499 or 49,999 draws, three at 199,999,
or five at 999,999. Remaining discovery pairs finish at 4,999,999 draws.
Controls passing the initial screen stop at 199,999. This preset keeps the
original family denominator. Its cutoffs are specific to that panel.
