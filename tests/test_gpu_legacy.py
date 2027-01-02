"""SCEPTRE 0.99.0's stages on the device (legacy_gpu).

Run python3 tests/test_gpu_legacy.py build/rapidglm on a CUDA build with both
trial options.

legacy_gpu never takes the host's draws or fits: the device generates the draws
from the run's seed and fits the assignment, response and effect models. The
tests read this from the run record, so a change that sends any of them back to
the CPU fails here. The replay of the package on the host is legacy, a separate
mode.

A target assigned in a sixteenth of the cells or more has no alias table. The
device draws each of its cells, so its pairs stay on the device too.

The size of a response model is the package's estimate, not the
maximum-likelihood value: its starting value, steps, stopping rule, fallbacks
and bounds, computed on the device.

A gene without counts, or a target without cells, in one group of a 0/1 design
column has a coefficient that runs to minus infinity. The package's fits stop
on the deviance, and the device returns the first point that meets that rule:
these fits stay on the device too.

The package sums the likelihood's score in the size from numbers of about 7,
and the rounding of those sums is above its tolerance once the likelihood has
its maximum at a large size. It then finds no likelihood estimate and returns
its moment estimate. The device sums the same terms and takes the same route.

An effect model whose Poisson fit shows no overdispersion is fitted on the
device by the rule of the CPU fit: from the null's size, then from the Poisson
coefficients, with the Poisson limit where it has the higher likelihood.
"""
import json
import math
import os
import pathlib
import random
import subprocess
import unittest
from unittest.mock import patch

import test_cli
import test_gpu_effects

TARGETS = test_gpu_effects.TARGETS
GENES = len(test_gpu_effects.MEANS)
HOST_KEYS = ("legacy_pairs", "legacy_rng", "legacy_scores", "legacy_fit_worker_seconds",
             "legacy_sampler_worker_seconds", "legacy_score_worker_seconds")
SPARSE, FLAT, DISTANT = 0, 1, 2
# Shares of the cells given to the first targets in the dense screen. A
# target in a sixteenth of the cells or more has no alias table.
SHARES = (0.1, 0.4)


def poisson(rng, mean):
    if mean > 30:
        return max(0, round(rng.gauss(mean, math.sqrt(mean))))
    limit, k, q = math.exp(-mean), 0, rng.random()
    while q > limit:
        q *= rng.random()
        k += 1
    return k


def hard_counts(x):
    """Counts of three genes whose size SCEPTRE 0.99.0 does not take from the
    likelihood. Sparse: counts that follow the second design column, and a
    count of 40 in the cell where the fitted mean is smallest. The package's
    starting value is then near zero, its first step is below its tolerance
    and it returns its lower bound, 0.01; the maximum-likelihood size is about
    0.3. Flat: 0/1 counts, which vary less than Poisson counts. Neither of the
    package's two estimates converges and it returns its starting value, about
    0.014; the likelihood has no maximum below the default workflow's bound.
    Distant: counts that vary a little more than Poisson counts. The likelihood
    has its maximum at a size of about 6,400. The package sums its score from
    digamma values and logarithms of about 7, whose rounding is far above the
    terms themselves at such a size: its steps stay above its tolerance, it
    finds no likelihood estimate and returns its moment estimate, about 21.
    Sums without that rounding converge and would give the upper bound."""
    rng = random.Random(41)
    sparse = [poisson(rng, rng.gammavariate(.3, .5 * math.exp(1.5 * row[1] - 1.125) / .3))
              for row in x]
    sparse[min(range(len(x)), key=lambda i: x[i][1])] = 40
    rng = random.Random(42)
    flat = [int(rng.random() < .016 * math.exp(.1 * row[1])) for row in x]
    rng = random.Random(8)
    distant = [poisson(rng, rng.gammavariate(5000., math.exp(1.5 * row[1] - 1.125) / 5000.))
               for row in x]
    return {SPARSE: sparse, FLAT: flat, DISTANT: distant}


class LegacyGpu(unittest.TestCase):
    def setUp(self):
        inputs = test_gpu_effects.GpuEffects()
        inputs.setUp()
        self.addCleanup(inputs.doCleanups)
        self.effects = inputs
        self.data = inputs.data
        # The mode sets the sampler, the budgets, the tail rule and the shared draws.
        self.config = inputs.screen()
        for key in ("approximation", "budgets", "reuse_draws", "crt_draw"):
            self.config.pop(key)

    def run_device(self, name, **changes):
        rows, record, log = self.effects.run_screen(name, self.config, legacy_gpu=True, **changes)
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        self.assertEqual(len(rows), GENES * TARGETS)
        return rows, record, log

    def refused(self, name, message, env=(), gpu=True, **changes):
        values = dict(env)
        if gpu:
            values["RAPIDGLM_GPU"] = "crt"
        with patch.dict(os.environ, values):
            proc, _, _ = self.data.sceptre_run(name, self.config, **changes)
        self.assertNotEqual(proc.returncode, 0, (env, changes))
        self.assertIn(message, proc.stderr)

    def test_draws_and_fits_stay_on_the_device(self):
        rows, record, log = self.run_device("device")
        # The package's stages: a 499-draw screen at 0.02, then 4,999 fresh draws.
        self.assertIs(record["legacy_gpu"], True)
        self.assertNotIn("legacy", record)
        self.assertEqual(record["fit_check"], "legacy")
        self.assertEqual(record["approximation"], "skew_normal")
        self.assertEqual(record["budgets"], [499, 5498])
        self.assertEqual(record["screen"], 0.02)
        self.assertEqual(record["confirm_draws"], 0)
        self.assertIs(record["reuse_draws"], True)
        self.assertEqual({int(r["draws"]) for r in rows}, {499, 5498})
        self.assertTrue(any(r["approximation"] == "1" for r in rows))
        # Draws: generated and scored on the device, from the run's seed.
        trial = record["gpu_trial"]
        self.assertEqual(record["crt_draw_used"], "alias_philox")
        self.assertEqual(record["crt_seed_used"], self.config["seed"])
        self.assertEqual(trial["hazard_rng"], "philox4x32-10")
        self.assertEqual(trial["crt_mode"], "fused")
        self.assertGreater(trial["batches"], 0)
        self.assertEqual(trial["crt_draws"], sum(int(r["draws"]) for r in rows))
        for key in HOST_KEYS:
            self.assertNotIn(key, trial)
        # Response models: every one fitted on the device, none returned to the CPU.
        self.assertEqual(record["null_fit_method"], "sceptre_099_poisson_nb_ml_mm_pilot")
        self.assertEqual(record["null_fits"], GENES)
        self.assertIn("gpu_fit", record, "the response models were fitted on the CPU")
        self.assertEqual(record["gpu_fit"]["mode"], "compact")
        self.assertEqual(record["gpu_fit"]["attempted"], GENES)
        self.assertEqual(record["gpu_fit"]["cpu_retries"], 0)
        # Assignment models: one for every target, on the device.
        self.assertIn("gpu_assignment", record, "the assignment models were fitted on the CPU")
        self.assertEqual(record["gpu_assignment"]["model"], "binomial")
        self.assertEqual(record["gpu_assignment"]["attempted"], TARGETS)
        self.assertEqual(record["gpu_assignment"]["cpu_retries"], 0)
        # Effect models of the discoveries: on the device.
        self.effects.on_gpu(rows, record, log)
        # Every target here is in a twentieth of the cells and has an alias table.
        self.assertEqual(record["legacy_dense_pairs"], 0)

    def dense_assignments(self):
        """The assignments with the first targets spread over SHARES of the cells."""
        lines = pathlib.Path(self.config["assignments"]).read_text().splitlines()
        targets, cells, _ = map(int, lines[1].split())
        calls = {tuple(map(int, line.split()[:2])) for line in lines[2:]}
        rng = random.Random(7)
        for t, share in enumerate(SHARES):
            calls |= {(t + 1, i + 1) for i in range(cells) if rng.random() < share}
        return self.data.file("dense.mtx", "\n".join(
            [lines[0], f"{targets} {cells} {len(calls)}"] +
            [f"{t} {i} 1" for t, i in sorted(calls)]) + "\n")

    def test_targets_in_many_cells_are_drawn_on_the_device(self):
        config = dict(self.config, assignments=self.dense_assignments())
        rows, record, _ = self.effects.run_screen("dense", config, legacy_gpu=True)
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        self.assertEqual(len(rows), GENES * TARGETS)
        dense = {f"T{t}" for t in range(len(SHARES))}
        with self.subTest("no draw and no fit leaves the device"):
            self.assertEqual(record["legacy_dense_pairs"], GENES * len(SHARES))
            trial = record["gpu_trial"]
            self.assertEqual(trial["crt_mode"], "fused")
            self.assertEqual(trial["crt_draws"], sum(int(r["draws"]) for r in rows))
            self.assertEqual({int(r["draws"]) for r in rows if r["target"] in dense},
                             {499, 5498})
            for key in HOST_KEYS:
                self.assertNotIn(key, trial)
            self.assertEqual(record["gpu_fit"]["attempted"], GENES)
            self.assertEqual(record["gpu_fit"]["cpu_retries"], 0)
            self.assertEqual(record["gpu_assignment"]["attempted"], TARGETS)
            self.assertEqual(record["gpu_assignment"]["cpu_retries"], 0)
            self.assertEqual(record["effects_fitted"]["cpu"], 0)
        # The probabilities of a dense target reach the device with the tables
        # of the sweep, with each batch, or by groups of targets: one table.
        for name, env, passes in (
                ("streamed", dict(RAPIDGLM_GPU_ALIAS_CACHE_MB="0"), 1),
                ("grouped", dict(RAPIDGLM_GPU_CRT_LOW_VRAM="1",
                                 RAPIDGLM_GPU_ALIAS_CACHE_MB="1"), 2)):
            with self.subTest(tables=name):
                again, other, _ = self.effects.run_screen(name, config, legacy_gpu=True, env=env)
                self.assertEqual(other["gpu_trial"]["alias_passes"], passes)
                self.assertEqual(other["legacy_dense_pairs"], GENES * len(SHARES))
                self.assertEqual(rows, again)
        with self.subTest("the statistics are those of the replay"):
            replay, _, _ = self.effects.run_screen("dense_replay", config, gpu=False,
                                                   legacy=True, effect_fits="none")
            self.same_statistics(rows, replay)
        with self.subTest("hazard_philox has no kernel for these targets"):
            self.refused("packed", "hazard_philox has no device sampler for them",
                         legacy_gpu=True, crt_draw="hazard_philox",
                         assignments=config["assignments"])

    def grouped(self):
        """The screen with three groups of cells in two 0/1 design columns, and
        three models with a coefficient that runs to minus infinity. Gene 0 has
        no counts in the second group and gene 1 none in the first, the
        intercept's; target 0 is in no cell of the third group."""
        design = [line.split("\t")
                  for line in pathlib.Path(self.config["design"]).read_text().splitlines()]
        for i, row in enumerate(design):
            row[1:3] = [repr(float(i % 3 == 1)), repr(float(i % 3 == 2))]

        def without(lines, index, group):
            kept = [line for line in lines[2:]
                    if not (int(line.split()[0]) - 1 == index
                            and (int(line.split()[1]) - 1) % 3 == group)]
            rows, cells, _ = lines[1].split()
            return [lines[0], f"{rows} {cells} {len(kept)}"] + kept

        def lines(key):
            return pathlib.Path(self.config[key]).read_text().splitlines()

        counts = without(without(lines("responses"), 0, 1), 1, 0)
        return dict(
            self.config,
            design=self.data.file("groups_x.tsv", "".join("\t".join(r) + "\n" for r in design)),
            responses=self.data.file("groups_y.mtx", "\n".join(counts) + "\n"),
            assignments=self.data.file("groups_g.mtx",
                                       "\n".join(without(lines("assignments"), 0, 2)) + "\n"))

    def test_fits_with_an_infinite_coefficient_stay_on_the_device(self):
        config = self.grouped()
        rows, record, log = self.effects.run_screen("groups", config, legacy_gpu=True)
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        self.assertEqual(len(rows), GENES * TARGETS)
        with self.subTest("no fit leaves the device"):
            self.assertEqual(record["gpu_fit"]["attempted"], GENES)
            self.assertEqual(record["gpu_fit"]["cpu_retries"], 0)
            self.assertEqual(record["gpu_assignment"]["attempted"], TARGETS)
            self.assertEqual(record["gpu_assignment"]["cpu_retries"], 0)
            self.effects.on_gpu(rows, record, log)
            # Pairs of the two genes are among the discoveries, so their
            # effect models were fitted as well.
            for gene in (0, 1):
                self.assertTrue(any(int(r["response"]) == gene and r["log2fc"] not in ("", "NA")
                                    for r in rows), gene)
        with self.subTest("the statistics are those of the replay"):
            replay, old, _ = self.effects.run_screen("groups_replay", config, gpu=False,
                                                     legacy=True, effect_fits="none")
            self.same_statistics(rows, replay)
        with self.subTest("the effects are those of the CPU fit"):
            # The default workflow's effect fits on the CPU, for the pairs both found.
            cpu, _, _ = self.effects.run_screen("groups_cpu", config, gpu=False, legacy=True)
            shared = 0
            for a, b in zip(rows, cpu):
                if a["log2fc"] in ("", "NA") or b["log2fc"] in ("", "NA"):
                    continue
                shared += 1
                for key in test_gpu_effects.EFFECTS:
                    self.assertTrue(math.isclose(float(a[key]), float(b[key]), rel_tol=1e-4),
                                    (a["response"], a["target"], key, a[key], b[key]))
            self.assertGreaterEqual(shared, 12)
        with self.subTest("other modes keep their own rule"):
            # The default workflow sends these fits to the CPU, as before.
            default = dict(config, approximation="no_approximation", budgets=[499, 4999],
                           reuse_draws=False, crt_draw="alias_philox")
            _, other, _ = self.effects.run_screen("groups_default", default)
            self.assertGreater(other["gpu_assignment"]["cpu_retries"], 0)

    def test_effect_models_without_overdispersion_stay_on_the_device(self):
        # Counts that vary less than Poisson counts. The Poisson fit of an
        # effect model then shows no overdispersion, and the CPU fit runs from
        # two starts and keeps the better. The default workflow leaves such
        # pairs to the CPU; here the device applies the same rule.
        full = self.effects.screen(underdispersed=True)
        config = {key: value for key, value in full.items()
                  if key not in ("approximation", "budgets", "reuse_draws", "crt_draw")}
        _, default, _ = self.effects.run_screen("under_default", full)
        self.assertGreater(default["effects_fitted"]["cpu"], 0)
        for fits in ("significant", "all"):
            with self.subTest(effect_fits=fits):
                rows, record, log = self.effects.run_screen("under_" + fits, config,
                                                            legacy_gpu=True, effect_fits=fits)
                self.assertTrue(all(r["status"] == "ok" for r in rows))
                self.assertEqual(record["gpu_fit"]["cpu_retries"], 0)
                self.assertEqual(record["gpu_assignment"]["cpu_retries"], 0)
                # With `all` every tested pair has an effect, fitted on the
                # device after the tests and not in the pair's job on the host.
                self.effects.on_gpu(rows, record, log)
                if fits == "all":
                    self.assertEqual(self.effects.discoveries(rows), len(rows))
                # The effects are those of the CPU fit, from the replay's models.
                cpu, _, _ = self.effects.run_screen("under_cpu_" + fits, config, gpu=False,
                                                    legacy=True, effect_fits=fits)
                shared = 0
                for a, b in zip(rows, cpu):
                    if a["log2fc"] in ("", "NA") or b["log2fc"] in ("", "NA"):
                        continue
                    shared += 1
                    for key in test_gpu_effects.EFFECTS:
                        self.assertTrue(math.isclose(float(a[key]), float(b[key]), rel_tol=1e-5),
                                        (a["response"], a["target"], key, a[key], b[key]))
                self.assertGreaterEqual(shared, 12)

    def test_settings_that_need_the_host_are_refused(self):
        # Fits on the CPU, draws on the CPU, or no device at all: an error, not a slower run.
        self.refused("fit", "legacy_gpu fits the models on the device",
                     env={"RAPIDGLM_GPU_FIT": "cpu"}, legacy_gpu=True)
        self.refused("assignment", "legacy_gpu fits the models on the device",
                     env={"RAPIDGLM_GPU_ASSIGNMENT": "cpu"}, legacy_gpu=True)
        self.refused("host", "legacy_gpu requires RAPIDGLM_GPU=crt", gpu=False, legacy_gpu=True)
        for sampler in ("hazard", "thinned", "direct"):
            self.refused("sampler", "crt_draw must be alias_philox or hazard_philox",
                         legacy_gpu=True, crt_draw=sampler)
        self.refused("tiles", "legacy_gpu cannot use checkpoint_dir", legacy_gpu=True,
                     checkpoint_dir=str(self.data.root / "tiles"))
        self.refused("both", "legacy and legacy_gpu are two modes", legacy_gpu=True, legacy=True)
        self.refused("adaptive", "legacy cannot use adaptive", legacy_gpu=True,
                     approximation="no_approximation", gasperini_tier2=True)
        self.refused("strict", "legacy replaces the KS check", legacy_gpu=True,
                     fit_check="strict")

    def test_flag_and_the_seed_of_the_run(self):
        rows, record, _ = self.run_device("first")
        again, _, _ = self.run_device("again", threads=2)
        self.assertEqual(rows, again)
        # --legacy-gpu on the command line is the same mode.
        path = self.data.root / "flag.json"
        path.write_text(json.dumps(dict(self.config, output=str(self.data.root / "flag"))))
        with patch.dict(os.environ, RAPIDGLM_GPU="crt"):
            proc = subprocess.run([test_cli.BINARY, "sceptre", "--legacy-gpu", path],
                                  capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual((self.data.root / "flag.tsv").read_bytes(),
                         (self.data.root / "first.tsv").read_bytes())
        # Another seed gives other draws: the same statistics, other p-values.
        # The replay ignores the seed, so this also tells the two modes apart.
        other, changed, _ = self.run_device("other", seed=self.config["seed"] + 1)
        self.assertEqual(changed["crt_seed_used"], self.config["seed"] + 1)
        self.assertEqual([r["statistic"] for r in rows], [r["statistic"] for r in other])
        self.assertNotEqual([r["p_value"] for r in rows], [r["p_value"] for r in other])

    def same_statistics(self, rows, replay):
        self.assertEqual(len(rows), len(replay))
        for a, b in zip(rows, replay):
            self.assertEqual((a["response"], a["target"]), (b["response"], b["target"]))
            self.assertTrue(math.isclose(float(a["statistic"]), float(b["statistic"]),
                                         rel_tol=1e-5, abs_tol=1e-8),
                            (a["response"], a["target"], a["statistic"], b["statistic"]))

    def test_statistics_agree_with_the_replay(self):
        # The same models, fitted by the device here and as R fits them in the
        # replay: the statistics agree. The draws differ, so the p-values do too.
        rows, record, _ = self.run_device("device")
        self.assertEqual(record["legacy_bounded_nulls"], 0)
        replay, old, _ = self.effects.run_screen("replay", self.config, gpu=False, legacy=True,
                                                 effect_fits="none")
        self.assertEqual(old["crt_draw_used"], "legacy_mt19937")
        self.same_statistics(rows, replay)

    def test_size_is_the_estimate_of_the_package(self):
        # Three genes for which the package's size is not the maximum-likelihood
        # value (hard_counts). The device returns the package's value for each
        # and sends none to the CPU.
        design = [[float(v) for v in line.split("\t")]
                  for line in pathlib.Path(self.config["design"]).read_text().splitlines()]
        counts = hard_counts(design)
        lines = pathlib.Path(self.config["responses"]).read_text().splitlines()
        kept = [line for line in lines[2:] if int(line.split()[0]) - 1 not in counts]
        kept += [f"{g + 1} {i + 1} {y}" for g, values in counts.items()
                 for i, y in enumerate(values) if y]
        config = dict(self.config, effect_fits="none", min_nonzero=1,
                      responses=self.data.file("hard.mtx", "\n".join(
                          [lines[0], f"{GENES} {len(design)} {len(kept)}"] + kept) + "\n"))
        rows, record, _ = self.effects.run_screen("sizes", config, legacy_gpu=True)
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        replay, _, _ = self.effects.run_screen("sizes_replay", config, gpu=False, legacy=True)
        with self.subTest("every response model is fitted on the device"):
            self.assertEqual(record["null_fit_method"], "sceptre_099_poisson_nb_ml_mm_pilot")
            self.assertEqual(record["gpu_fit"]["attempted"], GENES)
            self.assertEqual(record["gpu_fit"]["cpu_retries"], 0)
        with self.subTest("the sizes are the package's"):
            # The sparse gene, at 0.01. The distant gene is at no bound: the
            # likelihood estimate, which is beyond the upper one, was not taken.
            self.assertEqual(record["legacy_bounded_nulls"], 1)
            self.same_statistics(rows, replay)
        # The default workflow keeps the maximum-likelihood size: other
        # statistics for these three genes, the same for the rest.
        default = dict(config, approximation="no_approximation", budgets=[499, 4999],
                       reuse_draws=False, crt_draw="alias_philox")
        ml, _, _ = self.effects.run_screen("sizes_ml", default)
        for gene in range(GENES):
            ours = [float(r["statistic"]) for r in rows if int(r["response"]) == gene]
            theirs = [float(r["statistic"]) for r in ml if int(r["response"]) == gene]
            self.assertEqual(len(ours), TARGETS)
            far = sum(abs(a - b) > .02 * abs(b) for a, b in zip(ours, theirs))
            if gene in counts:
                self.assertGreater(far, TARGETS // 2, gene)
            else:
                self.assertEqual(far, 0, gene)


if __name__ == "__main__":
    unittest.main()
