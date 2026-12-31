"""Run with python3 tests/test_gpu_adaptive.py path/to/CUDA/rapidglm."""
import csv
import math
import os
import unittest
from unittest.mock import patch

import test_gpu_fits


class AdaptiveEmpirical(unittest.TestCase):
    def setUp(self):
        inputs = test_gpu_fits.ApplicationFits()
        inputs.setUp()
        self.addCleanup(inputs.doCleanups)
        self.data = inputs.data
        self.cfg = inputs.sparse_crt(3)
        calls = [(i, 8+6*j) for i, n in enumerate([30, 16, 9]) for j in range(n)]
        self.cfg.update(
            assignments=self.data.file("mixed.mtx",
                f"%%MatrixMarket matrix coordinate integer general\n3 360 {len(calls)}\n"
                + "".join(f"{i+1} {c+1} 1\n" for i, c in calls)),
            pairs=self.data.pairs_file("mixed.tsv",
                [(g, f"X{i}", "discovery") for g in (2, 3) for i in range(3)]),
            screen=0, alpha=0.1, effect_fits="significant")
        for key in ("budgets", "screen", "approximation", "reuse_draws", "batch_scoring"):
            self.cfg.pop(key)
        self.plan = dict(adaptive_empirical=True, prior_m=6, prior_r=1, confirmation_seed=43)
        env = patch.dict(os.environ, RAPIDGLM_GPU="crt", **test_gpu_fits.HOST_FITS)
        env.start()
        self.addCleanup(env.stop)

    def execute(self, name, **kwargs):
        proc, rows, record = self.data.sceptre_run(name, self.cfg, **kwargs)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return rows, record

    def test_pilot_and_confirmation(self):
        rows, rec = self.execute("adaptive", **self.plan)
        self.assertEqual(rec["resampling_policy"], "adaptive_empirical")
        self.assertEqual(rec["family_size"]["discovery"], 6)
        self.assertEqual(rec["confirmation_seed"], 43)
        self.assertTrue(0 < len(rows) < 6)
        gpu = rec["gpu_trial"]
        self.assertEqual(gpu["device_counted_pairs"], 6 + len(rows))
        self.assertEqual(gpu["direct_counted_pairs"], 2 + sum(r["target"] == "X0" for r in rows))
        with (self.data.root / "adaptive.plan.tsv").open() as f:
            plan = next(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(gpu["crt_draws"], int(plan["first_draws"]) +
                         sum(int(r["draws"]) for r in rows))
        self.assertIs(rec["deep_confirmation"], True)
        self.assertEqual({r["draws"] for r in rows}, {"4999999"})
        short, old = self.execute("short", deep_confirmation=False, **self.plan)
        self.assertIs(old["deep_confirmation"], False)
        self.assertEqual({r["draws"] for r in short}, {"999999"})
        for suffix in (".screen.bin", ".rule.tsv", ".million.tsv"):
            self.assertEqual((self.data.root / ("adaptive" + suffix)).read_bytes(),
                             (self.data.root / ("short" + suffix)).read_bytes())
        # Compare promoted hypotheses with a fixed-depth run using only the second seed.
        keys = [(int(r["response"]), r["target"], "discovery") for r in rows]
        fixed, _ = self.execute("fixed", seed=43, screen=0, budgets=[4999999], gpu_direct=True,
                                pairs=self.data.pairs_file("routed.tsv", keys),
                                family_size_discovery=6)
        for a, b in zip(rows, fixed, strict=True):
            for key in ("response", "target", "draws", "p_value", "adjusted_p"):
                self.assertEqual(a[key], b[key])

    def test_dynamic_confirmation(self):
        def read(name, suffix):
            with (self.data.root / (name + suffix)).open() as f:
                return list(csv.DictReader(f, delimiter="\t"))
        options = dict(self.plan, dynamic_confirmation=True, estimation_seed=44)
        rows, rec = self.execute("dynamic", **options)
        self.assertEqual(rec["confirmation_cap"], 50000000)
        self.assertEqual(rec["confirmation_confidence"], .999)
        self.assertTrue(rec["dynamic_confirmation"])
        x = read("dynamic", ".initial.tsv")
        initial, _ = self.execute("initial", **dict(self.plan, confirmation_seed=44),
                                  deep_confirmation=False)
        for a, b in zip(x, initial, strict=True):
            for key in ("target", "response", "p_value", "adjusted_p"):
                self.assertEqual(a[key], b[key])
        k = sum(float(v["adjusted_p"]) <= .1 for v in x)
        self.assertGreater(k, 0)
        self.assertEqual(k, rec["initial_calls"])
        self.assertEqual(rec["frozen_cutoff"], .1*k/6)
        checks = read("dynamic", ".bounds.tsv")
        self.assertEqual(len(checks), 9)
        trace = read("dynamic", ".dynamic.tsv")
        for a, b in zip(trace, rows, strict=True):
            self.assertEqual(a["target"], b["target"])
            self.assertEqual(a["response"], b["response"])
            self.assertIn(b["adjusted_p"], ("NA", "nan"))
            self.assertEqual(int(a["call"]), float(b["p_value"]) <= rec["frozen_cutoff"])
            for line in checks:
                h = int(a["k_" + line["draws"]])
                n = int(line["draws"])
                if n > int(a["draws"]):
                    self.assertEqual(h, -1)
                else:
                    self.assertGreaterEqual(h, 0)
                    self.assertEqual(int(line["pass_max"]) < h < int(line["fail_min"]),
                                     n < int(a["draws"]) or a["uncertain"] == "1")
        self.assertEqual(sum(int(a["call"]) for a in trace), rec["discovery_rejections"])
        [plan] = read("dynamic", ".plan.tsv")
        self.assertEqual(rec["gpu_trial"]["crt_draws"], int(plan["first_draws"]) +
                         sum(999999 + int(r["draws"]) for r in rows))
        # A deliberately short cap forces a flagged decision. BH stays fixed.
        extra = dict(options, confirmation_cap=9, confirmation_confidence=.99)
        tiny, short = self.execute("tiny", **extra)
        self.assertEqual(read("tiny", ".initial.tsv"), x)
        self.assertEqual(short["frozen_cutoff"], rec["frozen_cutoff"])
        self.assertEqual(short["uncertain_pairs"], len(tiny))
        self.assertEqual(short["discovery_rejections"], 0)
        with patch.dict(os.environ, RAPIDGLM_GPU_WORKSPACE_MB="0"):
            host, cpu = self.execute("dynamicHost", **extra)
        self.assertEqual(cpu["gpu_trial"]["mode"], "cpu")
        self.assertEqual(host, tiny)
        self.assertEqual(read("dynamicHost", ".dynamic.tsv"), read("tiny", ".dynamic.tsv"))

    def test_invalid_dynamic(self):
        base = dict(self.plan, dynamic_confirmation=True, estimation_seed=44)
        for i, bad in enumerate([dict(confirmation_cap=0), dict(confirmation_cap=-1),
                dict(confirmation_confidence=1), dict(confirmation_confidence="bad"),
                dict(estimation_seed=43), dict(deep_confirmation=True),
                dict(dynamic_confirmation=False)]):
            with self.subTest(bad=bad):
                proc, _, _ = self.data.sceptre_run(f"badDynamic{i}", self.cfg, **dict(base, **bad))
                self.assertNotEqual(proc.returncode, 0)

    def test_samplers_over_the_cache_budget(self):
        rows, rec = self.execute("cached", **self.plan)
        self.assertEqual(rec["samplers"]["targets_rebuilt_per_pair"], 0)
        cfg = dict(self.plan, sampler_cache_mb=0)
        proc, again, rec = self.data.sceptre_run("rebuilt", self.cfg, **cfg)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(again, rows)
        self.assertEqual(rec["samplers"]["targets_rebuilt_per_pair"], 3)
        self.assertIn("raise sampler_cache_mb\n", proc.stderr)

    def test_large_batch(self):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("RAPIDGLM_GPU_CRT")}
        names = ("target_limit", "score_limit", "pinned_results")
        fixed = dict(gpu_direct=True, budgets=[199999], screen=0)
        shared = dict(approximation="skew_normal", fit_check="ks")
        with patch.dict(os.environ, clean, clear=True):
            for label, options in (("adaptive", self.plan), ("fixed", fixed), ("shared", shared)):
                with self.subTest(label=label):
                    a, small = self.execute(label, gpu_large_batch=False, **options)
                    b, large = self.execute(label + "Large", **options)
                    self.assertEqual(a, b)
                    self.assertEqual([small["gpu_trial"][k] for k in names], [32, 262144, False])
                    self.assertEqual([large["gpu_trial"][k] for k in names], [64, 1048576, True])
                    self.assertEqual(small["gpu_trial"]["crt_draws"],
                                     large["gpu_trial"]["crt_draws"])
                    if label == "adaptive":
                        whole = b
                        self.assertLess(large["gpu_trial"]["batches"],
                                        small["gpu_trial"]["batches"])
                        for suffix in ("screen.bin", "plan.tsv", "route.tsv", "million.tsv"):
                            x, y = ((self.data.root / f"{n}.{suffix}").read_text(
                                encoding="latin-1") for n in ("adaptive", "adaptiveLarge"))
                            if suffix == "plan.tsv":  # leave out the measured time
                                x, y = ([v for k, v in zip(*(r.split("\t") for r in s.splitlines()))
                                         if k != "first_seconds"] for s in (x, y))
                            self.assertEqual(x, y)
            # A variable that is set takes precedence.
            with patch.dict(os.environ, RAPIDGLM_GPU_CRT_TARGETS="32"):
                _, rec = self.execute("mixedLimits", **fixed)
            self.assertEqual([rec["gpu_trial"][k] for k in names], [32, 1048576, True])
            # With little device memory the limits go down before the CPU takes over.
            with patch.dict(os.environ, RAPIDGLM_GPU_WORKSPACE_MB="285"):
                rows, rec = self.execute("tight", **self.plan)
                self.assertEqual(rows, whole)
                self.assertEqual(rec["gpu_trial"]["mode"], "crt")
                self.assertEqual([rec["gpu_trial"][k] for k in names], [32, 262144, False])
                with patch.dict(os.environ, RAPIDGLM_GPU_CRT_SCORES="1048576"):
                    _, rec = self.execute("tightHost", **self.plan)
                self.assertEqual(rec["gpu_trial"]["fallback"], "insufficient_workspace")
            # The option needs the CUDA path.
            os.environ.pop("RAPIDGLM_GPU")
            proc, _, _ = self.data.sceptre_run("largeHost", self.cfg, gpu_large_batch=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("gpu_large_batch requires", proc.stderr)

    def test_cpu_workspace_fallback(self):
        for label, options in (("adaptive", self.plan),
                               ("fixed", dict(gpu_direct=True, budgets=[9999], screen=0))):
            device, _ = self.execute(label, **options)
            with patch.dict(os.environ, RAPIDGLM_GPU_WORKSPACE_MB="0"):
                host, rec = self.execute(label + "Host", **options)
            self.assertEqual(rec["gpu_trial"]["mode"], "cpu")
            self.assertEqual(rec["gpu_trial"]["fallback"], "insufficient_workspace")
            self.assertEqual(rec["gpu_trial"]["crt_draws"], 0)
            self.assertEqual(host, device)
            if label == "adaptive":
                for suffix in ("screen.bin", "million.tsv"):
                    self.assertEqual((self.data.root / ("adaptive." + suffix)).read_bytes(),
                                     (self.data.root / ("adaptiveHost." + suffix)).read_bytes())

    def test_blocks_and_controls(self):
        pairs = [(2, "X0", "discovery"), (2, "X1", "positive"), (3, "X1", "discovery")]
        self.cfg["pairs"] = self.data.pairs_file("controls.tsv", pairs)
        a, rec = self.execute("joint", **self.plan)
        b, split = self.execute("split", block_width=1, **self.plan)
        self.assertEqual(rec["family_size"]["discovery"], 2)
        self.assertEqual(rec["family_size"]["positive"], 1)
        self.assertEqual(rec["gpu_trial"]["crt_draws"], split["gpu_trial"]["crt_draws"])
        self.assertTrue(any(r["kind"] == "2" for r in a))
        self.assertEqual(a, b)
        proc, _, _ = self.data.sceptre_run("stale", self.cfg, block_cache=str(
            self.data.root / "joint.blocks"), **self.plan)
        self.assertNotEqual(proc.returncode, 0)

    def test_direct_stream(self):
        opts = dict(budgets=[9999], screen=0, pairs=self.data.pairs_file(
            "common.tsv", [(g, "X0", "discovery") for g in (2, 3)]))
        # Match the existing direct fallback with the same null and assignment fits.
        cpu, _ = self.execute("reference", crt_draw="alias_philox", **opts)
        for cap in ("0", "auto"):
            with patch.dict(os.environ, RAPIDGLM_GPU_ALIAS_CACHE_MB=cap):
                gpu, rec = self.execute("device"+cap, gpu_direct=True, **opts)
            self.assertEqual(rec["gpu_trial"]["direct_counted_pairs"], 2)
            for a, b in zip(cpu, gpu, strict=True):
                self.assertEqual(a["p_value"], b["p_value"])

    def test_mixed_and_sparse_against_host(self):
        clean = {k: v for k, v in os.environ.items() if not k.startswith("RAPIDGLM_GPU")}
        for label, targets in (("mixed", range(3)), ("sparse", (1, 2))):
            opts = dict(budgets=[4095], screen=0, approximation="no_approximation",
                        reuse_draws=False, crt_draw="alias_philox",
                        pairs=self.data.pairs_file(label+".tsv", [
                            (g, f"X{i}", "discovery") for g in (2, 3) for i in targets]))
            with patch.dict(os.environ, clean, clear=True):
                cpu, _ = self.execute(label+"Host", **opts)
                os.environ.update(RAPIDGLM_GPU="crt", **test_gpu_fits.HOST_FITS)
                gpu, rec = self.execute(label+"Device", gpu_direct=True, **opts)
            self.assertEqual(rec["gpu_trial"]["device_counted_pairs"], len(cpu))
            self.assertEqual(rec["gpu_trial"]["direct_counted_pairs"], 2 if label=="mixed" else 0)
            self.assertEqual(cpu, gpu)

    def test_seven_column_mixed_crt(self):
        import random
        rng = random.Random(402)
        # Spread each treatment across three batches to avoid separation.
        rows = [[1, int(i % 7 % 3 == 1), int(i % 7 % 3 == 2)] +
                [rng.uniform(-1, 1) for _ in range(5)] for i in range(360)]
        def design(width):
            return self.data.file(f"design{width}.tsv", "".join(
                "\t".join(map(str, row[:width])) + "\n" for row in rows))
        self.cfg["design"] = design(7)
        opts = dict(budgets=[4095], screen=0, approximation="no_approximation",
                    reuse_draws=False, crt_draw="alias_philox")
        clean = {k: v for k, v in os.environ.items() if not k.startswith("RAPIDGLM_GPU")}
        with patch.dict(os.environ, clean, clear=True):
            cpu, _ = self.execute("host7", **opts)
            os.environ.update(RAPIDGLM_GPU="crt", **test_gpu_fits.HOST_FITS)
            for width in ("32", "64"):
                os.environ["RAPIDGLM_GPU_CRT_TARGETS"] = width
                gpu, rec = self.execute("device7_" + width, gpu_direct=True, **opts)
                self.assertEqual(rec["gpu_trial"]["device_counted_pairs"], 6, (rec["gpu_trial"], gpu))
                self.assertEqual(rec["gpu_trial"]["direct_counted_pairs"], 2)
                self.assertEqual(cpu, gpu)
            self.cfg["design"] = design(8)
            proc, _, _ = self.data.sceptre_run("host8", self.cfg, gpu_direct=True, **opts)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("at most 7 design columns", proc.stderr)

    def test_separation_and_no_promotions(self):
        # The first target is perfectly separated. The second is unrelated
        # to the response. Both pass expression QC, only one receives draws.
        calls = [(0, c) for c in range(18)] + [(1, c) for c in range(0, 360, 17)]
        self.cfg.update(
            design=self.data.file("sep-design.tsv", "".join(
                f"1\t{int(i < 18)}\t{(i % 7)/7}\n" for i in range(360))),
            assignments=self.data.file("sep.mtx",
                f"%%MatrixMarket matrix coordinate integer general\n3 360 {len(calls)}\n"
                + "".join(f"{i+1} {c+1} 1\n" for i, c in calls)),
            pairs=self.data.pairs_file("sep-input.tsv", [(0, f"X{i}", "discovery") for i in range(3)]))
        rows, rec = self.execute("sep", **self.plan)
        self.assertEqual(rows, [])
        self.assertEqual(rec["family_size"]["discovery"], 2)
        self.assertEqual(rec["gpu_trial"]["device_counted_pairs"], 1)
        with (self.data.root / "sep.failed.tsv").open() as f:
            failed = {r["target"]: r["status"] for r in csv.DictReader(f, delimiter="\t")}
        self.assertEqual(failed, {"X0": "propensity_separation", "X2": "failed_pair_qc"})
        rows, empty = self.execute("none", dynamic_confirmation=True, estimation_seed=44, **self.plan)
        self.assertEqual(rows, [])
        self.assertEqual(empty["frozen_cutoff"], 0)
        self.assertEqual(empty["discovery_rejections"], 0)

    def test_reject_incompatible_settings(self):
        for changes in (dict(confirmation_seed=self.cfg["seed"]), dict(gpu_direct=False),
                        dict(crt_draw="hazard"), dict(resume_blocks=1), dict(budgets=[99]),
                        dict(family_size_discovery=2), dict(reuse_draws=True),
                        dict(deep_confirmation="invalid"), dict(stop_risk=0),
                        dict(stop_risk=0.6), dict(stop_margin=0.9)):
            with self.subTest(changes=changes):
                proc, _, _ = self.data.sceptre_run("reject", self.cfg, **(self.plan | changes))
                self.assertNotEqual(proc.returncode, 0)
        for changes in (dict(stop_risk=0.01), dict(stop_margin=2), dict(deep_confirmation=False)):
            with self.subTest(without_adaptive=changes):
                proc, _, _ = self.data.sceptre_run("lone", self.cfg, **changes)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("require adaptive_empirical", proc.stderr)

    @staticmethod
    def stop_count(n, p, risk):
        """The first count that Binomial(n, p) reaches with probability at most risk."""
        if p >= 1:
            return n + 1
        k, tail = 0, 1.0    # tail = P(X >= k)
        while tail > risk:
            tail -= math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                             + k * math.log(p) + (n - k) * math.log1p(-p))
            k += 1
        return k

    def test_stop_settings(self):
        # stop_risk and stop_margin set the stopping counts of the screen and the
        # limit for candidates. Their defaults, 0.005 and 1.5, are the constants
        # of earlier versions, and naming them changes nothing.
        def outputs(name):
            root = self.data.root
            with (root / f"{name}.rule.tsv").open() as f:
                rule = [(int(r["n"]), int(r["cut"])) for r in csv.DictReader(f, delimiter="\t")]
            with (root / f"{name}.plan.tsv").open() as f:
                plan = next(csv.DictReader(f, delimiter="\t"))
            return rule, plan, (root / f"{name}.route.tsv").read_text()

        def expected(plan, checks, risk, margin):
            share = risk / len(checks)
            cuts = [self.stop_count(n, margin * float(plan["prior"]) / 2, share) for n in checks]
            # The tail probability of the limit is capped at 1: no count is then implausible.
            return cuts, self.stop_count(checks[-1], min(1, margin * float(plan["cutoff"]) / 2),
                                         share)

        rows, rec = self.execute("default", **self.plan)
        rule, plan, route = outputs("default")
        checks = [n for n, _ in rule]
        self.assertEqual(checks, [31, 127, 499, 2499, 12499, 49999, 199999])
        self.assertEqual(float(plan["prior"]), 0.1 * 1 / 6)
        cuts, limit = expected(plan, checks, 0.005, 1.5)
        self.assertEqual([k for _, k in rule], cuts)
        self.assertEqual(int(plan["limit"]), limit)
        self.assertEqual((rec["stop_risk"], rec["stop_margin"]), (0.005, 1.5))

        named, rec = self.execute("named", stop_risk=0.005, stop_margin=1.5, **self.plan)
        self.assertEqual((rec["stop_risk"], rec["stop_margin"]), (0.005, 1.5))
        self.assertEqual(named, rows)
        named_rule, named_plan, named_route = outputs("named")
        self.assertEqual((named_rule, named_route), (rule, route))
        for key in ("m", "r", "prior", "cutoff", "budget", "limit", "easy_limit", "easy", "hard",
                    "clear", "edge", "first_draws"):
            self.assertEqual(named_plan[key], plan[key])

        for i, (risk, margin) in enumerate(((0.05, 1.5), (0.005, 3), (1e-6, 1), (0.5, 40))):
            with self.subTest(risk=risk, margin=margin):
                _, rec = self.execute(f"changed{i}", stop_risk=risk, stop_margin=margin,
                                      **self.plan)
                changed, plan, _ = outputs(f"changed{i}")
                self.assertEqual([n for n, _ in changed], checks)
                cuts, limit = expected(plan, checks, risk, margin)
                self.assertEqual([k for _, k in changed], cuts)
                self.assertNotEqual(changed, rule)
                self.assertEqual(int(plan["limit"]), limit)
                self.assertEqual((rec["stop_risk"], rec["stop_margin"]), (risk, margin))


if __name__ == "__main__":
    unittest.main(verbosity=2)
