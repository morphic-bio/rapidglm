"""Exercise retained, counted null scores in a CUDA-enabled CLI."""
import math
import json
import os
import unittest
from unittest.mock import patch

import test_cli
from test_gpu_fits import HOST_FITS


class ParetoScores(unittest.TestCase):
    def test_counted_streams(self):
        data = test_cli.CLI()
        data.setUp()
        self.addCleanup(data.tearDown)
        screen = data.screen()
        config = dict(screen["config"], budgets=[499, 19999], screen=.02,
                      alpha=.1, confirm_draws=0, threads=2, crt_draw="alias_philox",
                      approximation="no_approximation", reuse_draws=False,
                      batch_scoring=True, effect_fits="none")
        panel = data.pairs_file("panel.tsv", [p for p in screen["pairs"] if p[1] != "NT"])
        controls = data.file("controls.tsv", "target\tfold\nT0\t1\nT1\t2\nT2\t1\nT3\t2\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("RAPIDGLM_GPU")}

        def run(label, gpu, **options):
            with patch.dict(os.environ, env, clear=True):
                if gpu:
                    os.environ.update(RAPIDGLM_GPU="crt", RAPIDGLM_GPU_CRT_COUNTS="1",
                                      **HOST_FITS)
                    options["gpu_direct"] = True
                proc, rows, log = data.sceptre_run(label, config, **options)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            if gpu:
                self.assertGreater(log["gpu_trial"]["crt_draws"], 0)
                self.assertEqual(log["gpu_trial"]["device_counted_pairs"], 0)
            else:
                self.assertNotIn("gpu_trial", log)
            return rows

        outputs = []
        for label, gpu in (("cpu", False), ("gpu", True)):
            train = run(label, gpu, pairs=panel, pareto_controls=controls)
            path = data.root / (label + ".pareto.json")
            rows = run(label + "_apply", gpu, pareto_rule=str(path))
            self.assertTrue(any(r["pareto_status"] in ("pareto", "pareto_extended", "exponential") and r["p_value"] !=
                                r["p_native"] for r in rows))
            outputs.append((train, json.loads(path.read_text()), rows))
        train = run("counted", True, pairs=panel, pareto_controls=controls,
                    pareto_fallback="counted")
        path = data.root / "counted.pareto.json"
        rows = run("counted_apply", True, pareto_rule=str(path), pareto_fallback="counted")
        self.assertEqual(outputs[1], (train, dict(json.loads(path.read_text()),
                                                  pareto_fallback="counted"), rows))
        cpu, gpu = outputs
        self.assertEqual(cpu[:2], gpu[:2])
        # The GPU sums scores in a different order. Compare fitted probabilities
        # numerically, while checking each count, route and native P exactly.
        for left, right in zip(cpu[2], gpu[2], strict=True):
            for key in ("p_value", "adjusted_p"):
                a, b = left.pop(key), right.pop(key)
                if a != b:
                    self.assertTrue(math.isclose(float(a), float(b), rel_tol=1e-5), (a, b))
                    self.assertEqual(float(a) <= .1, float(b) <= .1)
            self.assertEqual(left, right)


if __name__ == "__main__":
    unittest.main()
