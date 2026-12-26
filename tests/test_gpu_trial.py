"""GPU-only integration checks. Run python3 tests/test_gpu_trial.py build/rapidglm."""
import csv
import json
import os
import subprocess
import unittest

import test_cli
from test_gpu_fits import HOST_FITS


class Trial(unittest.TestCase):
    def setUp(self):
        self.data = test_cli.CLI()
        self.data.setUp()
        self.addCleanup(self.data.tearDown)

    def compare(self, mode, command, cfg, suffix, *, fallback=False, pooled=False, crt=None):
        def run(threads, device):
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
            env.pop("RAPIDGLM_GPU", None)
            env.pop("RAPIDGLM_GPU_CRT", None)
            env.update(HOST_FITS)
            env.pop("RAPIDGLM_GPU_CRT_COUNTS", None)
            if device:
                env["RAPIDGLM_GPU"] = mode
                if crt:
                    env["RAPIDGLM_GPU_CRT"] = crt
                    # These byte and chunk checks exercise the score-return path.
                    # The default device counters have their own integration tests.
                    env["RAPIDGLM_GPU_CRT_COUNTS"] = "0"
            prefix = self.data.root / (f"device{threads}" if device else "native")
            config = dict(cfg, threads=threads, output=str(prefix))
            if command == "sceptre":
                # CPU defaults use shared draws and a KS check. Hold both choices
                # fixed when checking the exact stream, including CPU fallbacks.
                config.setdefault("approximation", "no_approximation")
                config.setdefault("reuse_draws", False)
            path = self.data.file("trial.json", json.dumps(config))
            p = subprocess.run([test_cli.BINARY, command, path], capture_output=True,
                               text=True, env=env)
            self.assertEqual(p.returncode, 0, p.stderr)
            record = json.loads(prefix.with_suffix(".run.json").read_text())
            table = prefix.with_suffix(suffix).read_bytes()
            if command == "sceptre":
                self.assertEqual(record["crt_draw_used"], cfg.get("crt_draw", "hazard"))
            if device:
                trial = record["gpu_trial"]
                self.assertEqual(trial["mode"], mode)
                self.assertIn(f"GPU trial: {trial['batches']} batches", p.stderr)
                rows = list(csv.DictReader(table.decode().splitlines(), delimiter="\t"))
                column = "permutations" if mode == "nb" else "draws"
                total = sum(int(r[column]) for r in rows if r["status"] == "ok")
                self.assertGreater(total, 0)
                self.assertEqual(trial["batches"] == 0, fallback)
                self.assertEqual(trial[mode + "_" + column], 0 if fallback else total)
                if mode == "crt" and not fallback:
                    philox = cfg.get("crt_draw") in ("hazard_philox", "alias_philox")
                    self.assertEqual(trial["hazard_rng"], "philox4x32-10" if philox else "ars-10")
                    if philox and not crt:
                        expected = "fused" if cfg["crt_draw"] == "alias_philox" else "resident"
                        self.assertEqual(trial["crt_mode"], expected)
                if crt:
                    self.assertEqual(trial["crt_mode"], crt)
                    self.assertGreater(trial["result_bytes"], 0)
                    if crt == "sums":
                        with open(cfg["design"]) as design:
                            columns = len(design.readline().split())
                        self.assertEqual(trial["result_bytes"], total * (columns + 2) * 8)
                    elif crt in ("resident", "packed") and cfg["screen"] > 0:
                        ok = [r for r in rows if r["status"] == "ok"]
                        first = cfg["budgets"][0]
                        stops = sum(int(r["draws"]) == first for r in ok)
                        self.assertGreater(stops, 0)
                        if len(cfg["budgets"]) > 1:
                            self.assertLess(stops, len(ok))
                        self.assertEqual(trial["empirical_pairs"], len(ok))
                        self.assertEqual(trial["screen_stops"], stops)
                        self.assertEqual(trial["result_bytes"], 8 * (len(ok) + total - stops * first))
                    else:
                        self.assertEqual(trial["result_bytes"], total * 8)
                if pooled:
                    self.assertLess(trial["batches"], sum(r["status"] == "ok" for r in rows))
                if mode == "nb" and not fallback:
                    expected = sum(int(r["variants"]) * int(r[column]) for r in rows)
                    self.assertEqual(trial["variant_scores_screened"], expected)
            else:
                self.assertNotIn("gpu_trial", record)
            qq = prefix.with_suffix(".qq.tsv").read_bytes() if command == "sceptre" else None
            return table, qq

        native = run(1, False)
        for threads in (1, 3):
            with self.subTest(threads=threads):
                self.assertEqual(run(threads, True), native)

    def test_gaussian_projected_maxima(self):
        # Exercise an odd-sized tail tile, the last 1024-sample device shuffle
        # and the host shuffler above the device limit.
        for n, draws in [(91, 2057), (1024, 31), (1025, 31)]:
            cfg = self.data.qtl_inputs(n=n, genes=3, per_gene=17)
            del cfg["library_sizes"]
            cfg.update(family="gaussian", window=250000, permutations=draws, seed=19)
            tables = []
            for mode in ("cpu", "gaussian"):
                prefix = self.data.root / mode
                config = dict(cfg, threads=3, output=str(prefix))
                path = self.data.file("gaussian.json", json.dumps(config))
                env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
                env.pop("RAPIDGLM_GPU", None)
                if mode == "gaussian":
                    env["RAPIDGLM_GPU"] = mode
                p = subprocess.run([test_cli.BINARY, "qtl", path], text=True,
                                   capture_output=True, env=env)
                self.assertEqual(p.returncode, 0, p.stderr)
                with prefix.with_suffix(".cis.tsv").open() as f:
                    tables.append(list(csv.DictReader(f, delimiter="\t")))
            record = json.loads(prefix.with_suffix(".run.json").read_text())["gpu_trial"]
            self.assertEqual(record["mode"], "gaussian")
            self.assertEqual(record["gaussian_permutations"], 3 * draws)
            self.assertEqual(record["device_shuffles"], 3 * draws if n <= 1024 else 0)
            self.assertEqual(len(tables[0]), 3)
            self.assertEqual(len(tables[1]), 3)
            for a, b in zip(*tables):
                self.assertEqual(a["status"], "ok")
                for column in ("phenotype_id", "status", "lead_variant", "statistic",
                               "permutations", "permutations_failed", "p_value", "estimate"):
                    self.assertEqual(a[column], b[column])
                self.assertLessEqual(abs(float(a["permutation_p"]) - float(b["permutation_p"])),
                                     1.01 / (draws + 1))
                self.assertAlmostEqual(float(a["beta_p"]), float(b["beta_p"]), delta=2e-5)

        for override in (dict(family="nb"), dict(permutations=0),
                         dict(permutation_precision="double")):
            config.update(cfg)
            config.update(override)
            path = self.data.file("invalid.json", json.dumps(config))
            p = subprocess.run([test_cli.BINARY, "qtl", path], text=True, capture_output=True,
                               env=env)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("GPU gaussian requires", p.stderr)

    def test_negative_binomial(self):
        cfg = self.data.qtl_inputs(n=160, genes=4, per_gene=36)
        cfg.update(family="nb", window=750000, permutations=103, seed=7)
        self.compare("nb", "qtl", cfg, ".cis.tsv")

    def test_genes_with_few_variants_after_a_larger_one(self):
        # A gene with up to three variants is always scored in full. Its worker's
        # buffer still has the size of the 17 variants of the first gene.
        cfg = self.data.qtl_inputs(n=160, genes=6, per_gene=17)
        keep = [17 * g + k for g, m in enumerate((17, 1, 2, 3, 5, 9)) for k in range(m)]
        bim = self.data.root / "geno.bim"
        lines = bim.read_text().splitlines(keepends=True)
        bim.write_text("".join(lines[v] for v in keep))
        bed = self.data.root / "geno.bed"
        data = bed.read_bytes()
        bed.write_bytes(data[:3] + b"".join(data[3 + 40 * v:43 + 40 * v] for v in keep))
        cfg.update(family="nb", window=250000, permutations=103, seed=7)
        self.compare("nb", "qtl", cfg, ".cis.tsv")

    def test_tied_variants_with_separate_refits(self):
        # Make all variants identical to the first one, including its missing
        # call. The interval screen must keep the ties for full rescoring.
        cfg = self.data.qtl_inputs(n=80, genes=3, per_gene=15)
        bed = self.data.root / "geno.bed"
        data = bed.read_bytes()
        bed.write_bytes(data[:3] + data[3:23] * 45)
        cfg.update(family="nb", window=250000, permutations=37, seed=19,
                   permutation_fits="separate")
        self.compare("nb", "qtl", cfg, ".cis.tsv")

    def test_other_qtl_models_stay_on_cpu(self):
        cfg = self.data.qtl_inputs()
        cfg.update(family="poisson", window=250000, permutations=16)
        self.compare("nb", "qtl", cfg, ".cis.tsv", fallback=True)

    def test_direct_draws_stay_on_cpu(self):
        cfg = self.data.screen()["config"]
        cfg.update(crt_draw="direct", min_nonzero=1, effect_fits="none")
        self.compare("crt", "sceptre", cfg, ".tsv", fallback=True)

    def sparse_screen(self):
        # Thin just the guide calls in the ordinary high-MOI fixture so that
        # the hazard sampler is selected.
        cfg = self.data.screen()["config"]
        calls = [(t + 1, i + 1) for t in range(6) for i in range(360)
                 if (i * 73 + t * 97) % 359 < 9]
        cfg.update(assignments=self.data.file(
            "thin.mtx", "%%MatrixMarket matrix coordinate integer general\n"
            + f"6 360 {len(calls)}\n" + "".join(f"{t} {i} 1\n" for t, i in calls)),
            min_nonzero=1, budgets=[32903], approximation="no_approximation",
            screen=0, effect_fits="none")
        return cfg

    def test_hazard(self):
        # Include a partial final chunk and transitions across response pairs.
        self.compare("crt", "sceptre", self.sparse_screen(), ".tsv")

    def test_philox_hazard(self):
        cfg = self.sparse_screen()
        cfg.update(crt_draw="hazard_philox", budgets=[127, 541], screen=0.45,
                   seed=0xFEDCBA9876543210)
        for crt in (None, "sums", "project", "resident", "packed"):
            with self.subTest(crt=crt):
                self.compare("crt", "sceptre", cfg, ".tsv", pooled=True, crt=crt)

    def test_fused_alias_screen_and_chunks(self):
        cfg = self.sparse_screen()
        cfg.update(crt_draw="alias_philox", budgets=[127, 541], screen=0.45,
                   seed=0xFEDCBA9876543210)
        self.compare("crt", "sceptre", cfg, ".tsv", pooled=True)
        cfg.update(budgets=[65539], screen=0, stream_keys="position")
        self.compare("crt", "sceptre", cfg, ".tsv")

    def test_fused_alias_reuse_across_small_response_groups(self):
        # Each response has fewer than four targets. T0 is shared, T1 used once.
        cfg = self.sparse_screen()
        pairs = [(g, "T0", "discovery") for g in (0, 1, 2)] + [(0, "T1", "discovery")]
        cfg.update(pairs=self.data.pairs_file("repeated.tsv", pairs), threads=3,
                   crt_draw="alias_philox", budgets=[499], screen=0.02)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", RAPIDGLM_GPU="crt", **HOST_FITS)
        env.pop("RAPIDGLM_GPU_CRT", None)
        reference = None
        for label, host_mb, gpu_mb in (("cached", 1, "1"), ("stream", 1, "0"),
                                       ("rebuilt", 0, "1"), ("bad", 1, "-1")):
            with self.subTest(label=label):
                prefix = self.data.root / label
                path = self.data.file(label + ".json", json.dumps(
                    dict(cfg, output=str(prefix), sampler_cache_mb=host_mb)))
                env["RAPIDGLM_GPU_ALIAS_CACHE_MB"] = gpu_mb
                proc = subprocess.run([test_cli.BINARY, "sceptre", path], env=env,
                                      capture_output=True, text=True)
                if label == "bad":
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn("RAPIDGLM_GPU_ALIAS_CACHE_MB", proc.stderr)
                    continue
                self.assertEqual(proc.returncode, 0, proc.stderr)
                rec = json.loads(prefix.with_suffix(".run.json").read_text())
                trial = rec["gpu_trial"]
                self.assertEqual(trial["empirical_pairs"], 4)
                cached = label == "cached"
                self.assertEqual(trial["preloaded_tables"], int(cached))
                self.assertEqual(trial["preloaded_bytes"], (4096 + 512) * 8 if cached else 0)
                self.assertEqual(trial["table_hits"], 3 if cached else 0)
                self.assertEqual(trial["streamed_tables"], 1 if cached else 4)
                outputs = (prefix.with_suffix(".tsv").read_bytes(),
                           prefix.with_suffix(".qq.tsv").read_bytes(), trial["crt_draws"])
                if reference is None:
                    reference = outputs
                self.assertEqual(outputs, reference)

    def test_fused_alias_rejects_other_return_modes(self):
        cfg = self.sparse_screen()
        cfg.update(crt_draw="alias_philox", output=str(self.data.root / "wrong"))
        path = self.data.file("wrong.json", json.dumps(cfg))
        env = dict(os.environ, RAPIDGLM_GPU="crt", RAPIDGLM_GPU_CRT="packed",
                   OPENBLAS_NUM_THREADS="1")
        proc = subprocess.run([test_cli.BINARY, "sceptre", path], capture_output=True,
                              text=True, env=env)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("alias_philox selects the fused kernel", proc.stderr)

    def test_philox_continues_across_chunks(self):
        cfg = self.sparse_screen()
        cfg.update(crt_draw="hazard_philox", budgets=[65539], stream_keys="position")
        for crt in ("resident", "packed"):
            with self.subTest(crt=crt):
                self.compare("crt", "sceptre", cfg, ".tsv", crt=crt)

    def test_philox_dense_targets_use_direct_sampler(self):
        cfg = self.data.screen()["config"]
        cfg.update(crt_draw="hazard_philox", min_nonzero=1, effect_fits="none")
        self.compare("crt", "sceptre", cfg, ".tsv", fallback=True)
        cfg["crt_draw"] = "alias_philox"
        self.compare("crt", "sceptre", cfg, ".tsv", fallback=True)

    def test_philox_checkpoint_cannot_resume_as_ars(self):
        cfg = self.sparse_screen()
        cfg.update(crt_draw="hazard_philox", budgets=[127], tile_targets=1, tile_responses=2,
                   checkpoint_dir=str(self.data.root / "ck"), output=str(self.data.root / "tile"))
        path = self.data.file("trial.json", json.dumps(cfg))
        proc = subprocess.run([test_cli.BINARY, "sceptre", path], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cfg.update(crt_draw="hazard", phase="merge", output=str(self.data.root / "merge"))
        path = self.data.file("trial.json", json.dumps(cfg))
        proc = subprocess.run([test_cli.BINARY, "sceptre", path], capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("holds a run with other inputs", proc.stderr)

    def test_philox_requires_crt(self):
        cfg = self.sparse_screen()
        cfg.update(crt_draw="hazard_philox", resampling_mechanism="permutations",
                   output=str(self.data.root / "invalid"))
        path = self.data.file("trial.json", json.dumps(cfg))
        proc = subprocess.run([test_cli.BINARY, "sceptre", path], capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("hazard_philox requires CRT resampling", proc.stderr)

    def test_pool_first_stage_across_targets(self):
        cfg = self.sparse_screen()
        cfg.update(budgets=[499])
        self.compare("crt", "sceptre", cfg, ".tsv", pooled=True)

    def test_crt_return_mode_validation(self):
        for mode, crt, message in (("", "resident", "needs RAPIDGLM_GPU=crt"),
                                   ("crt", "typo", "expects sums, project, resident or packed")):
            env = dict(os.environ, RAPIDGLM_GPU=mode, RAPIDGLM_GPU_CRT=crt, OPENBLAS_NUM_THREADS="1")
            proc = subprocess.run([test_cli.BINARY, "sceptre", self.data.root / "unused.json"],
                                  env=env, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(message, proc.stderr)

    def test_crt_return_formats(self):
        cfg = self.sparse_screen()
        cfg.update(budgets=[127, 541], screen=0.45)
        # Six predictors exercise the aligned two-double loads in the CUDA kernel.
        cfg["design"] = self.data.file("six.tsv", "".join(
            "1" + "".join(f"\t{(i % q) / q}" for q in (7, 11, 13, 17, 19)) + "\n"
            for i in range(360)))
        for name in ("sums", "project", "resident", "packed"):
            with self.subTest(crt=name):
                self.compare("crt", "sceptre", cfg, ".tsv", pooled=True, crt=name)

    def test_device_screen_side_and_last_budget(self):
        for side in ("left", "right"):
            cfg = self.sparse_screen()
            cfg.update(budgets=[127], screen=0.45, side=side, null_model="direct")
            with self.subTest(side=side):
                self.compare("crt", "sceptre", cfg, ".tsv", crt="resident")

    def test_device_score_chunk_boundary(self):
        # The 5+ targets for a response cross the 262,144-score buffer.
        cfg = self.sparse_screen()
        cfg.update(budgets=[65539], stream_keys="position")
        self.compare("crt", "sceptre", cfg, ".tsv", crt="resident")


if __name__ == "__main__":
    unittest.main()
