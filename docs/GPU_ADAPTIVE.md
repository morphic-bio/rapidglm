# Adaptive empirical SCEPTRE on a GPU

The CUDA CLI can spend most of its draws on candidate associations and
estimate their p-values using an independent random stream. This is an
opt-in mode of `rapidglm sceptre`. The ordinary CPU and GPU defaults stay
the same. The C, Python and R interfaces do not expose this mode.

## Run

Build the [CUDA CLI](../README.md#cuda-in-rapidglm-197). Start with a
[high-MOI SCEPTRE configuration](CLI.md) containing a count matrix,
design, assignments, guides, an explicit pair list and a fresh output
prefix. Add these fields, replacing the example planning values with
estimates specified before looking at this screen.

```json
{
  "moi": "high",
  "adaptive_empirical": true,
  "prior_m": 100000,
  "prior_r": 100,
  "alpha": 0.1,
  "seed": 123,
  "confirmation_seed": 456
}
```

```sh
RAPIDGLM_GPU=crt build-gpu/rapidglm sceptre config.json
```

Use positive integers for the expected number of eligible discovery tests
(`prior_m`) and expected discoveries (`prior_r`), with
`prior_r <= prior_m <= 4294967295`. Use distinct seeds and
`0 < alpha <= 0.5`. The planning values influence routing and depth.
Actual eligibility determines the adjustment denominator. An overly
aggressive screen can miss associations. Compare with fixed-depth draws
on a representative panel before choosing a plan.

Two optional fields set how readily the screen stops a pair. `stop_margin`
(default 1.5) is a factor above the planning threshold. `stop_risk`
(default 0.005) is the largest probability, over all checkpoints together,
that the screen stops a pair whose two-sided p-value is `stop_margin` times the
planning threshold. A pair nearer the threshold is stopped less often. A
smaller risk or a larger margin stops fewer pairs early and makes more
draws. `stop_risk` must be above 0 and at most 0.5, and `stop_margin` at
least 1. The same two values select the candidates at the end of the screen,
there with the estimated BH cutoff in place of the planning threshold, and
`stop_margin` sets the `prior_exceeded` warning. The run record lists both
values. The defaults give the stopping counts of versions 1.8.0 to 1.9.4.

The mode requires two-sided high-MOI CRTs with complement controls,
union guide integration, identity stream keys, independent draws, device
tail counts, batch scoring, empirical p-values, significant-only effect
fits and BH over the tested family. Leave `RAPIDGLM_GPU_CRT` unset.
Omit custom budgets and screening options. The recorded base budgets
`[499, 199999]` apply to controls. Discovery depths appear in the plan
and routing files. Tier 2, grid generation, family overrides, tiled runs,
resume and skew-normal staging are incompatible. The device path supports at
most seven design columns and one million cells.

## Which draws count

1. Set the planning threshold to `alpha * prior_r / prior_m`. Screen
   pairs with the first seed. At each checkpoint, stop if the smaller
   empirical tail reaches the binomial cutoff recorded in `.rule.tsv`:
   the first count that a pair with a tail probability of `stop_margin`
   times half the planning threshold reaches with probability at most
   `stop_risk` divided by the number of checkpoints.
   The pilot cap is between 199,999 and 4,999,999 draws.
2. Use pilot survivors and the full discovery denominator to estimate
   the BH cutoff. Use the planning threshold if the pilot resolves no
   rejections. Freeze the candidate list and each candidate's budget.
3. Start a new stream with `confirmation_seed`. Each candidate gets
   4,999,999 to 9,999,999 draws by default. Set `deep_confirmation`
   to `false` for the earlier 999,999-draw minimum. Both settings use
   the same pilot, stopping rules and independent confirmation stream.
   The run record reports the setting. Only this stream contributes to the
   reported discovery p-values. Each two-sided count uses twice the
   smaller inclusive tail count plus the add-one correction, i.e.
   `min(1, 2 * (smaller_count + 1) / (draws + 1))`. Apply BH with the
   full number passing pair QC. Unselected pairs contribute no
   rejections. Controls have separate families and a 499-draw screen
   at 0.02 followed by up to 199,999 total draws.

## Dynamic confirmation

For a discovery-only pair list, add these fields to the example above.

```json
{
  "dynamic_confirmation": true,
  "estimation_seed": 789,
  "confirmation_cap": 50000000,
  "confirmation_confidence": 0.999
}
```

Use distinct pilot, estimation and confirmation seeds. The cap and
confidence shown are the defaults. The cap must be a positive integer
below 2,147,483,647 and confidence must be strictly between zero and one.
Omit `deep_confirmation` and Pareto options in this mode. The CUDA CLI's
CPU fallback applies the same stopping rule.

1. Run the usual screening pilot. Its planning threshold only routes pairs.
2. Give every survivor 999,999 draws using `estimation_seed`. Apply BH
   to these two-sided plus-one estimates with the full eligible family
   size *m*. Screened pairs count as one. Freeze the line at
   `alpha * initial_calls / m`. If there are no initial calls the line
   is zero and no confirmation can pass.
3. Start a fresh stream for every survivor using `confirmation_seed`.
   Check both inclusive tails at 249,999, 499,999, 999,999, 1,999,999 and
   4,999,999 draws, then double the total. Finish at the specified cap,
   omitting checkpoints at or above it. For *M* looks allocate
   `(1 - confirmation_confidence) / (4 * M)` to each endpoint of each
   tail at each look. Invert exact binomial tests at half the frozen line.
   Call when either upper bound is below that value. Rule out when both
   lower bounds exceed it. At the cap, decide unresolved pairs by
   `min(1, 2 * (rare + 1) / (draws + 1)) <= frozen_cutoff` and mark them
   uncertain. The flag is independent of the chosen side.

The error budget covers bound-based decisions for one pair conditional on
the estimated line and independent draws. It excludes pilot losses,
uncertainty in that line and forced decisions at the cap. A frozen-line
comparison carries no new BH guarantee. Do not rerank the stopped estimates.

- `.initial.tsv` gives the initial counts, raw and BH-adjusted values.
  In dynamic mode `.million.tsv` records the estimation stream.
- `.bounds.tsv` gives the exact integer cutoffs. `.dynamic.tsv` gives each
  decision, uncertainty flag and cumulative smaller-tail counts. A value
  of −1 denotes a checkpoint never reached.
- The main output leaves `adjusted_p` missing. Only confirmed calls receive
  effect fits. The run record reports the frozen cutoff, initial count,
  cap, confidence, uncertain pairs and uncertain calls. The plan and route
  files describe the pilot and maximum budget.

## Optional calibrated confirmation

Train a binary [control rule](CLI.md#optional-pareto-tails) in a separate
ordinary run. Use the same cells, design, sampler, response identities and
model as the screen. Use the confirmation seed for training. For example,
with the seeds above, add these fields to the control configuration.

```json
{
  "pairs": "controls.tsv",
  "pareto_controls": "folds.tsv",
  "pareto_fallback": "counted",
  "gpu_direct": true,
  "budgets": [499, 199999],
  "screen": 0.02,
  "seed": 456,
  "effect_fits": "none",
  "output": "training"
}
```

Set `"pareto_rule": "training.pareto.json"` in the adaptive screen.
Keep the adaptive seeds and omit the training budgets and screen.
The rule must specify counted fallback, binary assignments and
`learned_draws` of 199999. A missing or mixed depth is ineligible.

The pilot, routing and confirmation depths stay the same. Each candidate
uses its first 199,999 confirmation scores for the existing two-sided
fit and the full count for `p_native`. A usable tail or central empirical
estimate supplies `p_value`. A statistic beyond the end of a bounded fit gets
an estimate. A failed fit or invalid probability uses `p_native`. BH and
significant-only effects use the resulting `p_value`. The CUDA path downloads only the prefix scores.
The CPU fallback retains the same prefix.

For an independent check, also supply `"pareto_holdout": "controls.tsv"`
and `"pareto_folds": "folds.tsv"`. Use the original training files.
The CLI checks both hashes, keeps these targets separate from the adaptive
pair list, and applies the rule trained without each held-out fold.
Before screening, the CLI verifies that each fold reproduces the number
of control pairs with P values used in training. A model that cannot be
fit, for example because of batch separation, supplies no P value. The
run record gives the retained and omitted counts in `held_fitted` and
`held_excluded`. Only retained pairs enter the held-out adjustment.
Each failed tail fit gets a full confirmation count, including failures
that would have been screened out. When the two budgets differ, the
independent pilot chooses between them with the discovery cut for depth.
The CLI pools the held-out tests across folds for their own BH adjustment.

The CLI closes and renames the discovery table to `.tsv` before recounting
held-out controls. If that recount or its output fails, the table survives
for inspection. The command exits with an error and writes no success
record. Require a successful exit and a fresh `.run.json` before using
the results. Retry with a fresh prefix and an empty block directory.

Choose a generous planning estimate for `prior_r` before screening.
If the pilot cutoff exceeds `stop_margin` times the planned threshold
(1.5 times by default), the program warns and records `prior_exceeded: true`. Previously discarded pairs may
have been lost. Review the plan and rerun in a fresh directory before
interpreting such a screen. The warning does not modify the selected pairs.
For ordinary fixed-depth application, a warning flags a known training
depth that differs from the final resampling budget.

`.held.tsv` gives the fold, the original `draws`, `p_native`, `pareto_status`,
`p_value` and `fixed_q`, followed by `confirmation_draws`, `confirmation_p`,
`adaptive_p` and `adaptive_q`. Compare the two adjusted columns to check
for extra control rejections. Controls listed directly in the screen
remain separate from this leave-one-fold-out check.

## Inspect a run

- `.tsv` contains promoted discoveries and controls. It omits screened
  discoveries. Use the original pair list and `.route.tsv` to identify
  candidates. Indices count only discovery rows, starting at zero.
- `.failed.tsv` records discovery pairs excluded at QC or without a
  successful pilot fit. A fit failure after QC retains its place in BH
  and has no p-value. Check this file and the control statuses before
  interpreting a short result table.
- `.plan.tsv`, `.rule.tsv`, `.route.tsv` and `.million.tsv` give depth
  choices, pilot stopping counts, routed pairs and tail counts at
  999,999 confirmation draws. `.screen.bin` holds one native record per
  discovery, comprising two uint32 values (pilot draws and smaller
  count inferred from the capped p-value) and one double (statistic).
  A zero draw count means the pilot did not yield a test.
- `.run.json` records seeds, planning values, family sizes and GPU
  counters. The pilot and confirmation each count as a device test.
  The default working directory is `<output>.blocks`. Set `block_cache`
  to a different fresh or empty directory if necessary. The default
  `block_width` is `auto`.

## Batch size

The GPU takes up to 64 targets and 1,048,576 scores in a batch and returns
scores through pinned host memory. This needs 8 MiB of pinned host memory and
8 MiB of device memory for each thread, and nine times that at most with
`RAPIDGLM_GPU_CRT=sums`. If the device has too little free memory for it, the
run returns to the smaller limits below before it considers the CPU.

`"gpu_large_batch": false` restores the limits of earlier versions: 32
targets, 262,144 scores and ordinary host memory. The draws, the P values and
the calls are the same with either choice. The option works for every `sceptre`
run with `RAPIDGLM_GPU=crt`. The variables `RAPIDGLM_GPU_CRT_TARGETS`,
`RAPIDGLM_GPU_CRT_SCORES` and `RAPIDGLM_GPU_CRT_PINNED` set the three limits
one by one and take precedence. C, Python and R calls use the larger batches
too and read the same variables. `gpu_trial` in `.run.json` records the limits
used.

## Model fits and effects

The guide assignment models, the response null models and the effects of the
discoveries are fitted on the GPU. See
[model fits on the GPU](GPU_CRT.md#model-fits-on-the-gpu) for the switches that
select the CPU and the models that need it. Targets are grouped automatically
on a [card with little memory](GPU_CRT.md#a-card-with-little-memory).

## Direct Bernoulli draws for common targets

Adaptive mode enables `gpu_direct`. This can also be selected alone on
the CUDA CLI for independent empirical high-MOI runs with user-chosen
budgets. Both modes select `alias_philox`. A sparse target uses a compact
alias table. If the expected number of positives reaches one sixteenth
of cells, or an alias table cannot represent the distribution, the GPU
samples a Bernoulli variable for every cell using the host direct
sampler's Philox stream. Cells are summed again in order near a tie.
`gpu_trial.direct_counted_pairs` records how many device tests used this
path. Null and assignment fits can still require CPU retries.
[`--legacy-gpu`](CLI.md#the-same-procedure-on-the-gpu---legacy-gpu) draws the
same targets with this kernel, in the stream shared by the pairs of a target,
and scores the draws for its fitted tails.

Before starting either mode the CUDA CLI checks the kernel limits and
estimates the space for worker buffers, streamed tables and fitting.
When the design exceeds the kernel limits or the estimated working set
exceeds free memory, the CLI runs the same procedure on the CPU. It
retains the seeds, pilot thresholds, confirmation depths and BH family.
Check `gpu_trial.mode` for `cpu` and `gpu_trial.fallback` for
`kernel_limits`, `insufficient_workspace` or `no_device`. The `gpu_direct` field
records the request. For testing, `RAPIDGLM_GPU_WORKSPACE_MB` caps
the free memory used in the estimate. Setting it to zero selects the
CPU. The separate alias-cache limit controls table streaming. The
memory check cannot reserve the device. An allocation failure in the model
or effect fits moves them to smaller batches or the CPU. One elsewhere after
the check still stops the run.

Counted p-values use the same inclusive tails on both devices. The GPU
accumulates scores in parallel and revisits near ties in cell order.
Small rounding differences in individual scores can propagate through
a Pareto fit on either fixed or adaptive runs.

The [Gasperini benchmark](../benchmarks/gpu_newton/adaptive_projection/README.md)
is a whole-screen example of this mode.
