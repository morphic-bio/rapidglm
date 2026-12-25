"""Integration tests for builds with both CUDA trial options enabled."""
import csv
import json
import math
import os
import random
import subprocess
import unittest

import test_cli

# GPU fits are the default with RAPIDGLM_GPU. Tests that compare the CPU's and
# the GPU's bytes keep the fits on the host: their GPU values differ in the last
# digits, and GPU assignment fits can change a few draws.
HOST_FITS = dict(RAPIDGLM_GPU_FIT="cpu", RAPIDGLM_GPU_ASSIGNMENT="cpu")


class ApplicationFits(unittest.TestCase):
    def setUp(self):
        self.data = test_cli.CLI()
        self.data.setUp()
        self.addCleanup(self.data.tearDown)

    def invoke(self, command, cfg, mode, crt=None, assignment=False, tuning=None,
               alias_cache=None, hazard_cache=None):
        prefix = self.data.root / (mode or "cpu")
        path = self.data.file("input.json", json.dumps(dict(cfg, output=str(prefix), threads=2)))
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
        env.pop("RAPIDGLM_GPU", None)
        env.pop("RAPIDGLM_GPU_FIT", None)
        env.pop("RAPIDGLM_GPU_CRT", None)
        env.pop("RAPIDGLM_GPU_ALIAS_CACHE_MB", None)
        env.pop("RAPIDGLM_GPU_HAZARD_CACHE_MB", None)
        env.pop("RAPIDGLM_GPU_ASSIGNMENT", None)
        for key in ("TARGETS", "SCORES", "PINNED", "COUNTS", "LOW_VRAM"):
            env.pop("RAPIDGLM_GPU_CRT_" + key, None)
        if tuning:
            env.update({"RAPIDGLM_GPU_CRT_" + k: v for k, v in tuning.items()})
            env["RAPIDGLM_GPU_ALIAS_CACHE_MB"] = "auto"
        if alias_cache is not None:
            env["RAPIDGLM_GPU_ALIAS_CACHE_MB"] = alias_cache
        if hazard_cache is not None:
            env["RAPIDGLM_GPU_HAZARD_CACHE_MB"] = hazard_cache
        # GPU fits are the default with RAPIDGLM_GPU, so ask for CPU assignments.
        if mode:
            env["RAPIDGLM_GPU_ASSIGNMENT"] = "binomial" if assignment else "cpu"
        if crt:
            env["RAPIDGLM_GPU_CRT"] = crt
        if mode:
            env.update(RAPIDGLM_GPU="nb" if command == "qtl" else "crt", RAPIDGLM_GPU_FIT=mode)
        run = subprocess.run([test_cli.BINARY, command, path], env=env, capture_output=True,
                             text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        rec = json.loads(prefix.with_suffix(".run.json").read_text())
        with prefix.with_suffix(".cis.tsv" if command == "qtl" else ".tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertTrue(rows)
        if mode:
            self.assertEqual(rec["gpu_fit"]["mode"], mode)
            if cfg.get("sequential_screen"):
                # Sequential screening bypasses batched CUDA draws entirely.
                self.assertEqual(rec["gpu_trial"]["batches"], 0)
            else:
                self.assertGreater(rec["gpu_trial"]["batches"], 0)
        else:
            self.assertNotIn("gpu_fit", rec)
        return rec, rows

    def compare(self, control, rows):
        self.assertEqual(len(control), len(rows))
        continuous = {"beta_k", "beta_n", "beta_p", "statistic", "p_value", "adjusted_p",
                      "sceptre_mean_ratio", "mean_ratio_log2", "log2fc", "log2fc_se"}
        for a, b in zip(control, rows):
            self.assertEqual(a.keys(), b.keys())
            for key, val in a.items():
                if val == b[key]:
                    continue
                self.assertIn(key, continuous)
                self.assertTrue(math.isclose(float(val), float(b[key]), abs_tol=1e-9,
                                             rel_tol=1e-8), (key, val, b[key]))

    def test_fit_selection_requires_matching_screen(self):
        cases = [("", "generic", "needs RAPIDGLM_GPU"),
                 ("nb", "compact", "compact (CRT only)"),
                 ("nb", "unknown", "expects cpu, generic")]
        for screen, mode, message in cases:
            with self.subTest(screen=screen, mode=mode):
                env = dict(os.environ, RAPIDGLM_GPU=screen, RAPIDGLM_GPU_FIT=mode,
                           OPENBLAS_NUM_THREADS="1")
                proc = subprocess.run([test_cli.BINARY, "qtl", self.data.root / "unused.json"],
                                      env=env, capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(message, proc.stderr)

    def test_qtl_permutation_order_and_offsets(self):
        cfg = self.data.qtl_inputs(n=160, genes=2, per_gene=18)
        cfg.update(family="nb", window=500000, permutations=1031, seed=7)
        _, baseline = self.invoke("qtl", cfg, None)
        for mode in ("generic", "specialized"):
            rec, rows = self.invoke("qtl", cfg, mode)
            self.compare(baseline, rows)
            self.assertEqual(rec["gpu_fit"]["attempted"], 2062)
            self.assertEqual(rec["gpu_fit"]["batches"], 4)
            self.assertEqual(rec["gpu_fit"]["cpu_retries"], 0)
            self.assertEqual(rec["gpu_trial"]["nb_permutations"], 2062)

    def test_separate_qtl_fits_stay_native(self):
        cfg = self.data.qtl_inputs()
        cfg.update(family="nb", window=250000, permutations=19, permutation_fits="separate")
        rec, rows = self.invoke("qtl", cfg, "specialized")
        self.assertEqual(rec["gpu_fit"]["attempted"], 0)
        self.assertEqual(rows, self.invoke("qtl", cfg, None)[1])

    def test_conditional_theta_and_cpu_boundary_fallback(self):
        cfg = self.data.screen()["config"]
        n = 360
        rng = random.Random(741)
        # Four dispersed responses, one underdispersed and one entirely
        # absent. The latter fails QC before fitting and changes batch indices.
        values = []
        for g in range(6):
            if g == 2:
                continue
            for i in range(n):
                y = 1 if g == 4 else int(rng.expovariate(0.25))
                if y:
                    values.append(f"{g + 1} {i + 1} {y}\n")
        header = "%%MatrixMarket matrix coordinate integer general\n"
        cfg["responses"] = self.data.file("y.mtx", header + f"6 {n} {len(values)}\n" +
                                          "".join(values))
        calls = [f"{g+1} {i+1} 1\n" for g in range(6) for i in range(n)
                 if (i * 73 + g * 97) % 359 < 9]
        cfg["assignments"] = self.data.file("thin.mtx", header + f"6 {n} {len(calls)}\n" +
                                            "".join(calls))
        cfg["design"] = self.data.file("x.tsv", "".join(
            "1\t" + "\t".join(str(rng.gauss(0, 1)) for _ in range(5)) + "\n"
            for _ in range(n)))
        cfg.update(min_nonzero=1, budgets=[499], approximation="no_approximation",
                   screen=0, effect_fits="none")
        _, baseline = self.invoke("sceptre", cfg, None)
        for mode, crt in (("generic", None), ("specialized", None), ("compact", None),
                          ("compact", "resident"), ("compact", "packed")):
            rec, rows = self.invoke("sceptre", cfg, mode, crt)
            self.assertEqual(rec["null_fits"], 5)
            self.assertEqual(rec["gpu_fit"]["attempted"], 5)
            self.assertEqual(rec["gpu_fit"]["cpu_retries"], 1)
            self.assertEqual(rec["gpu_trial"]["crt_draws"], sum(int(r["draws"]) for r in rows))
            self.compare(baseline, rows)

        cfg.update(crt_draw="hazard_philox")
        _, baseline = self.invoke("sceptre", cfg, None)
        for crt in ("resident", "packed"):
            rec, rows = self.invoke("sceptre", cfg, "compact", crt)
            self.assertEqual(rec["gpu_trial"]["hazard_rng"], "philox4x32-10")
            self.assertEqual(rec["gpu_trial"]["crt_mode"], crt)
            self.compare(baseline, rows)

        cfg.update(crt_draw="alias_philox")
        _, baseline = self.invoke("sceptre", cfg, None)
        rec, rows = self.invoke("sceptre", cfg, "compact")
        self.assertEqual(rec["gpu_trial"]["crt_mode"], "fused")
        self.assertGreater(rec["gpu_trial"]["preloaded_tables"], 0)
        self.assertGreater(rec["gpu_trial"]["table_hits"], 0)
        self.assertEqual(rec["gpu_fit"]["cpu_retries"], 1)
        self.compare(baseline, rows)

        self.assertNotIn("gpu_assignment", rec)
        accelerated, actual = self.invoke("sceptre", cfg, "compact", assignment=True)
        assignment = accelerated["gpu_assignment"]
        self.assertEqual(assignment["attempted"], 5)
        self.assertEqual(assignment["cpu_retries"], 0)
        self.assertEqual(assignment["batches"], 1)
        self.assertEqual(accelerated["gpu_fit"], rec["gpu_fit"])
        self.compare(rows, actual)

    def test_assignment_separation_and_unsupported_design(self):
        cfg = self.data.screen()["config"]
        n = 360
        # The second predictor perfectly separates T0. T1 has both outcomes
        # in each group. T2 is empty and must also take the CPU path.
        calls = [f"1 {i + 1} 1\n" for i in range(18)]
        calls += [f"3 {i + 1} 1\n" for i in range(0, n, 17)]
        cfg.update(assignments=self.data.file(
            "assign.mtx", "%%MatrixMarket matrix coordinate integer general\n"
            + f"6 {n} {len(calls)}\n" + "".join(calls)),
            pairs=self.data.pairs_file("check.tsv", [(0, t, "discovery")
                                                      for t in ("T0", "T1", "T2")]),
            min_nonzero=1, budgets=[499], approximation="no_approximation",
            screen=0, effect_fits="none", crt_draw="alias_philox")
        for first in (True, False):
            with self.subTest(intercept_first=first):
                design = []
                for i in range(n):
                    row = [1, int(i < 18), (i % 7) / 7]
                    if not first:
                        row.reverse()
                    design.append("\t".join(map(str, row)) + "\n")
                cfg["design"] = self.data.file("assignment.tsv", "".join(design))
                ref, expected = self.invoke("sceptre", cfg, "compact")
                rec, actual = self.invoke("sceptre", cfg, "compact", assignment=True)
                self.assertEqual(ref["gpu_fit"], rec["gpu_fit"])
                self.assertEqual(rec["gpu_assignment"]["attempted"], 3 if first else 0)
                self.assertEqual(rec["gpu_assignment"]["cpu_retries"], 2 if first else 0)
                self.compare(expected, actual)

    def test_crt_tuning_rejects_invalid_values(self):
        for key, value in (("TARGETS", "65"), ("SCORES", "0"), ("PINNED", "yes"),
                           ("COUNTS", "2"), ("LOW_VRAM", "2")):
            name = "RAPIDGLM_GPU_CRT_" + key
            env = dict(os.environ, RAPIDGLM_GPU="crt", **{name: value})
            proc = subprocess.run([test_cli.BINARY, "sceptre", self.data.root / "unused.json"],
                                  env=env, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(name, proc.stderr)

    def sparse_crt(self, n):
        # Sparse assignments keep the hazard/alias samplers eligible for GPU draws.
        cfg = self.data.screen()["config"]
        calls = [(i, c) for i in range(n) for c in range(360) if (c * 73 + i * 19) % 359 < 9]
        cfg.update(
            guides=self.data.file("many-guides.tsv", "id\ttarget\tnon_targeting\n" +
                                  "".join(f"g{i}\tX{i}\t0\n" for i in range(n))),
            assignments=self.data.file("many.mtx",
                f"%%MatrixMarket matrix coordinate integer general\n{n} 360 {len(calls)}\n" +
                "".join(f"{i+1} {c+1} 1\n" for i, c in calls)),
            pairs=self.data.pairs_file("all.tsv", [(g, f"X{i}", "discovery")
                                                   for g in (2, 3) for i in range(n)]),
            min_nonzero=1, effect_fits="none", approximation="no_approximation",
            reuse_draws=False, batch_scoring=True, budgets=[99, 499, 17003], screen=0.5)
        return cfg

    def test_seven_column_hazard_and_assignment(self):
        cfg = self.sparse_crt(9)
        rng = random.Random(550)
        cfg.update(design=self.data.file("seven.tsv", "".join(
            "1\t" + "\t".join(str(rng.gauss(0, 1)) for _ in range(6)) + "\n"
            for _ in range(360))), budgets=[1023], screen=0)
        for sampler, modes in (("hazard", ("sums", "project", "resident", "packed")),
                               ("alias_philox", ("fused",))):
            cfg["crt_draw"] = sampler
            _, expected = self.invoke("sceptre", cfg, None)
            for mode in modes:
                with self.subTest(crt=mode):
                    rec, actual = self.invoke("sceptre", cfg, "compact", None if mode == "fused" else mode,
                                              assignment=True)
                    self.assertEqual(rec["gpu_assignment"]["attempted"], 9)
                    self.assertEqual(rec["gpu_assignment"]["cpu_retries"], 0)
                    self.assertEqual(rec["gpu_trial"]["crt_mode"], mode)
                    self.compare(expected, actual)

    def test_packed_hazard_cache_and_grouped_scoring(self):
        # At 16 bytes per cell a 1 MiB cache holds 182 of these 200 targets.
        n = 200
        cfg = self.sparse_crt(n + 1)
        pairs = [(2, f"X{i}", "discovery") for i in range(n + 1)]
        pairs += [(3, f"X{i}", "discovery") for i in reversed(range(n))]
        cfg.update(crt_draw="hazard_philox", budgets=[99, 499], effect_fits="significant",
                   pairs=self.data.pairs_file("many-packed.tsv", pairs))
        expected = None
        for cap, low, passes, loaded, largest in (
                ("0", "0", 1, 0, 0), ("1", "0", 1, 182, 182),
                ("1", "1", 2, n, 100), ("1", None, 2, n, 100),
                (None, None, 1, n, n), ("auto", "auto", 1, n, n)):
            with self.subTest(cap=cap, low=low):
                rec, rows = self.invoke("sceptre", cfg, "compact", "packed", assignment=True,
                                        tuning={"LOW_VRAM": low} if low else None, alias_cache="0",
                                        hazard_cache=cap)
                g = rec["gpu_trial"]
                self.assertEqual(g["low_vram_policy"], low or "auto")
                self.assertEqual(g["low_vram"], passes > 1)
                self.assertEqual(g["hazard_passes"], passes)
                self.assertNotIn("alias_passes", g)
                self.assertEqual(g["preloaded_tables"], loaded)
                self.assertEqual(g["preloaded_bytes"], loaded * 360 * 16)
                self.assertEqual(g["largest_cache_bytes"], largest * 360 * 16)
                self.assertEqual(g["table_hits"], 2 * loaded)
                self.assertEqual(g["streamed_tables"], 2 * (n - loaded) + 1)
                self.assertEqual(rec["null_fits"], 2)
                outputs = rows, g["crt_draws"], rec["gpu_fit"], rec["gpu_assignment"]
                if expected is None:
                    expected = outputs
                    uncached_batches = g["batches"]
                self.assertEqual(outputs, expected)
                if loaded == n:
                    self.assertLess(g["batches"], uncached_batches)

    def test_packed_hazard_cache_rejects_invalid_size(self):
        cfg = self.sparse_crt(6)
        cfg.update(crt_draw="hazard_philox", budgets=[99, 499])
        path = self.data.file("bad-cache.json", json.dumps(
            dict(cfg, output=str(self.data.root / "bad-cache"), threads=2)))
        env = dict(os.environ, RAPIDGLM_GPU="crt", RAPIDGLM_GPU_CRT="packed",
                   RAPIDGLM_GPU_HAZARD_CACHE_MB="-1", OPENBLAS_NUM_THREADS="1")
        proc = subprocess.run([test_cli.BINARY, "sceptre", path], env=env, capture_output=True,
                              text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("RAPIDGLM_GPU_HAZARD_CACHE_MB", proc.stderr)

    def test_low_vram_preserves_pair_order_streams_and_nulls(self):
        # 67 repeated 36 KiB tables require three passes at 1 MiB. Reverse
        # the order for one response and include a single-use target.
        n = 67
        cfg = self.sparse_crt(n + 1)
        pairs = [(2, f"X{i}", "discovery") for i in range(n + 1)]
        pairs += [(3, f"X{i}", "discovery") for i in reversed(range(n))]
        cfg.update(crt_draw="alias_philox", budgets=[99, 499], effect_fits="significant",
                   pairs=self.data.pairs_file("mixed.tsv", pairs))
        for key, method, counts in (("identity", "skew_normal", "0"),
                                    ("position", "no_approximation", "1")):
            with self.subTest(key=key):
                cfg.update(stream_keys=key, approximation=method)
                base, expected = self.invoke("sceptre", cfg, "compact", assignment=True,
                                             tuning=dict(COUNTS=counts))
                rec, actual = self.invoke("sceptre", cfg, "compact", assignment=True,
                                          tuning=dict(COUNTS=counts, LOW_VRAM="1"),
                                          alias_cache="1")
                self.assertEqual(expected, actual)
                self.assertEqual(rec["null_fits"], 2)
                self.assertEqual(rec["gpu_fit"], base["gpu_fit"])
                self.assertEqual(rec["gpu_assignment"], base["gpu_assignment"])
                trial = rec["gpu_trial"]
                self.assertTrue(trial["low_vram"])
                self.assertEqual(trial["alias_passes"], 3)
                self.assertLessEqual(trial["largest_cache_bytes"], 1 << 20)
                self.assertEqual(trial["preloaded_tables"], n)
                self.assertEqual(trial["streamed_tables"], 1)
                self.assertEqual(trial["table_hits"], 2 * n)
                self.assertEqual(trial["crt_draws"], base["gpu_trial"]["crt_draws"])

    def test_auto_cache_keeps_empirical_draws_and_fits(self):
        cfg = self.sparse_crt(67)
        cfg.update(crt_draw="alias_philox", stream_keys="identity", budgets=[499, 4999])
        reference = None
        for policy, passes, loaded in (("0", 1, 28), (None, 3, 67), ("auto", 3, 67)):
            with self.subTest(policy=policy):
                rec, rows = self.invoke("sceptre", cfg, "compact", alias_cache="1",
                                        tuning={"LOW_VRAM": policy} if policy else None)
                trial = rec["gpu_trial"]
                self.assertEqual(trial["low_vram_policy"], policy or "auto")
                self.assertEqual(trial["low_vram"], passes > 1)
                self.assertEqual(trial["alias_passes"], passes)
                self.assertEqual(trial["cache_budget_bytes"], 1 << 20)
                self.assertEqual(trial["largest_cache_bytes"], (28 if passes == 1 else 23) * 36 * 1024)
                self.assertEqual(trial["preloaded_tables"], loaded)
                self.assertEqual(trial["streamed_tables"], 2 * (67 - loaded))
                self.assertEqual(rec["null_fits"], 2)
                self.assertTrue(all(r["approximation"] == "0" for r in rows))
                observed = rows, trial["crt_draws"], rec["gpu_fit"]
                if reference is None:
                    reference = observed
                self.assertEqual(observed, reference)

    def test_low_vram_small_and_disabled_cache(self):
        cfg = self.sparse_crt(6)
        cfg.update(crt_draw="alias_philox", budgets=[99, 499])
        _, expected = self.invoke("sceptre", cfg, "compact")
        for cap, hits in (("0", 0), ("auto", 12)):
            rec, rows = self.invoke("sceptre", cfg, "compact", tuning=dict(LOW_VRAM="1"),
                                    alias_cache=cap)
            self.assertEqual(expected, rows)
            trial = rec["gpu_trial"]
            self.assertEqual(trial["alias_passes"], 1)
            self.assertEqual(trial["table_hits"], hits)
            self.assertEqual(trial["streamed_tables"], 12 - hits)

    def test_device_tail_counts_and_wide_launches(self):
        n = 67  # A full 64-target launch and a partial tile per response.
        cfg = self.sparse_crt(n)
        for sampler, crt, side, pinned, capacity in (
                ("alias_philox", None, "both", "1", "262144"),
                ("hazard", "packed", "left", "0", "1048576"),
                ("alias_philox", None, "right", "0", "262144")):
            with self.subTest(sampler=sampler, side=side):
                cfg.update(crt_draw=sampler, side=side)
                small = dict(TARGETS="32", SCORES="262144", PINNED="0")
                _, expected = self.invoke("sceptre", cfg, "compact", crt, tuning=small)
                options = dict(TARGETS="64", SCORES=capacity, PINNED=pinned, COUNTS="1")
                rec, actual = self.invoke("sceptre", cfg, "compact", crt, tuning=options)
                self.assertEqual(expected, actual)
                trial = rec["gpu_trial"]
                draws = [int(r["draws"]) for r in actual if r["status"] == "ok"]
                self.assertEqual(len(draws), 2 * n)
                self.assertEqual(set(draws), {99, 17003})
                self.assertEqual(trial["device_counted_pairs"], len(draws))
                self.assertEqual(trial["result_bytes"], 12 * (len(draws) + draws.count(17003)))
                self.assertEqual(trial["crt_draws"], sum(draws))
                self.assertEqual(trial["screen_stops"], draws.count(99))
                self.assertEqual(trial["target_limit"], 64)
                self.assertEqual(trial["score_limit"], int(capacity))
                if not crt:
                    self.assertEqual(trial["preloaded_tables"], n)
                    self.assertEqual(trial["streamed_tables"], 0)

    def test_counts_preserve_other_stopping_rules(self):
        cfg = self.sparse_crt(6)
        cfg.update(crt_draw="alias_philox", budgets=[99, 499])
        for changes, eligible in ((dict(approximation="skew_normal", screen=0.3), False),
                                  (dict(approximation="no_approximation", screen=0), True),
                                  (dict(approximation="no_approximation", screen=0.3,
                                        sequential_screen=True), False)):
            with self.subTest(changes=changes):
                args = dict(cfg, **changes)
                _, expected = self.invoke("sceptre", args, "compact")
                rec, actual = self.invoke("sceptre", args, "compact",
                    tuning=dict(PINNED="1", COUNTS="1", TARGETS="64", SCORES="1048576"))
                self.assertEqual(expected, actual)
                self.assertEqual(rec["gpu_trial"]["device_counted_pairs"] > 0, eligible)

    def test_assignment_option_requires_crt(self):
        for mode, value in (("", "binomial"), ("crt", "unknown"), ("nb", "binomial")):
            env = dict(os.environ, RAPIDGLM_GPU=mode, RAPIDGLM_GPU_ASSIGNMENT=value)
            env.pop("RAPIDGLM_GPU_FIT", None)
            env.pop("RAPIDGLM_GPU_CRT", None)
            command = "qtl" if mode == "nb" else "sceptre"
            proc = subprocess.run([test_cli.BINARY, command, self.data.root / "unused.json"],
                                  env=env, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("RAPIDGLM_GPU_ASSIGNMENT", proc.stderr)


if __name__ == "__main__":
    unittest.main()
