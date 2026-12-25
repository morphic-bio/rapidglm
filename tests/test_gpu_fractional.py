"""Run with python3 tests/test_gpu_fractional.py path/to/CUDA/rapidglm."""
import json
import math
import os
import pathlib
import random
import unittest
from unittest.mock import patch

import test_cli


class FractionalCUDA(unittest.TestCase):
    def setUp(self):
        self.data = test_cli.CLI()
        self.data.setUp()
        self.addCleanup(self.data.tearDown)
        f = self.data.screen()
        self.cfg = dict(f["config"], threads=1, budgets=[499, 19999], screen=.02, alpha=.1,
                        approximation="no_approximation", confirm_draws=0, reuse_draws=False,
                        fit_check="strict", effect_fits="none", fractional_assignments=True)
        self.training = self.data.pairs_file("train.tsv",
                                            [p for p in f["pairs"] if p[1] != "NT"])
        self.folds = self.data.file("folds.tsv", "target\tfold\nT0\t1\nT1\t2\nT2\t1\nT3\t2\n")
        a = pathlib.Path(self.cfg["assignments"]).read_text().splitlines()
        self.soft = self.data.file("soft.mtx", a[0].replace("integer", "real") + "\n" +
                                   a[1] + "\n" + "".join(
            f"{line[:-1]}{[.3, .8, 1][i % 3]}\n" for i, line in enumerate(a[2:])))
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("RAPIDGLM_GPU")}

    def execute(self, label, device=True, extra=None, **options):
        env = dict(self.env)
        if device:
            env["RAPIDGLM_GPU"] = "crt"
        else:
            options.setdefault("crt_draw", "direct")
        env.update(extra or {})
        with patch.dict(os.environ, env, clear=True):
            proc, rows, rec = self.data.sceptre_run(label, self.cfg, **options)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(rec["crt_draw_used"], "direct")
        if device and not extra:
            trial = rec["gpu_trial"]
            self.assertEqual(trial["crt_mode"], "fractional")
            self.assertGreater(trial["crt_draws"], 0)
            self.assertEqual(trial["crt_draws"], sum(int(r["draws"]) for r in rows))
        return rows, rec

    def test_all_ones_and_batches(self):
        # A budget larger than the device buffer also checks the draw offset.
        pairs = self.data.pairs_file("large.tsv", [(2, "T1", "discovery"), (3, "T3", "discovery")])
        for draws, limits in ((270001, dict(gpu_large_batch=False)), (1050001, {})):
            with self.subTest(draws=draws):
                opts = dict(budgets=[draws], screen=0, pairs=pairs)
                reference, _ = self.execute("binary", False, fractional_assignments=False, **opts)
                one, rec = self.execute("unit", **limits, **opts)
                self.assertEqual(rec["gpu_trial"]["batches"], 4)
                self.assertEqual(reference, one)

    def test_projection_and_calibration(self):
        rng = random.Random(732)
        matrix = [[1] + [rng.uniform(-1, 1) for _ in range(6)] for _ in range(360)]
        for width in (1, 5, 6, 7):
            with self.subTest(columns=width):
                design = self.data.file("x.tsv", "".join(
                    "\t".join(map(str, row[:width])) + "\n" for row in matrix))
                opts = dict(assignments=self.soft, design=design,
                            presence_strata={1: 1, 5: 10, 6: 256, 7: 3}[width])
                results = []
                for label, device, threads in (("cpu", False, 1), ("gpu1", True, 1),
                                               ("gpu4", True, 4), ("gpu16", True, 16)):
                    train, _ = self.execute(label, device, pairs=self.training, threads=threads,
                                            pareto_controls=self.folds, **opts)
                    rule = self.data.root / (label + ".pareto.json")
                    apply, _ = self.execute(label + "apply", device, pareto_rule=str(rule),
                                            threads=threads, **opts)
                    self.assertTrue(any(r["pareto_status"] in ("pareto", "pareto_extended", "exponential") for r in apply))
                    results.append((train, json.loads(rule.read_text()), apply))
                self.assertEqual(results[1], results[2])
                self.assertEqual(results[1], results[3])
                cpu, gpu = results[:2]
                self.assertEqual(cpu[:2], gpu[:2])
                for a, b in zip(cpu[2], gpu[2], strict=True):
                    for key in ("p_value", "adjusted_p"):
                        x, y = a.pop(key), b.pop(key)
                        if x != y:
                            self.assertTrue(math.isclose(float(x), float(y), rel_tol=1.e-5), (x, y))
                            self.assertEqual(float(x) <= .1, float(y) <= .1)
                    self.assertEqual(a, b)

    def test_cpu_fallback_and_refusals(self):
        opts = dict(assignments=self.soft, budgets=[499, 4999], screen=.02)
        cpu, _ = self.execute("cpu", False, **opts)
        for env, reason in (({"CUDA_VISIBLE_DEVICES": ""}, "no_device"),
                            ({"RAPIDGLM_GPU_WORKSPACE_MB": "0"}, "insufficient_workspace")):
            rows, rec = self.execute(reason, extra=env, **opts)
            self.assertEqual(rows, cpu)
            self.assertEqual(rec["gpu_trial"]["fallback"], reason)
        with patch.dict(os.environ, dict(self.env, RAPIDGLM_GPU="crt"), clear=True):
            for bad in (dict(crt_draw="hazard"), dict(reuse_draws=True), dict(gpu_direct=True),
                        dict(adaptive_empirical=True, prior_r=1, prior_m=100, confirmation_seed=83)):
                proc, _, _ = self.data.sceptre_run("bad", self.cfg, **bad)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("fractional", proc.stderr)


if __name__ == "__main__":
    unittest.main()
