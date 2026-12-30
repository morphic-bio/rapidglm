"""Run with python3 tests/test_gpu_sceptre_defaults.py path/to/CUDA/rapidglm."""
import os
import unittest
from unittest.mock import patch

import test_gpu_fits


class SceptreDefaults(unittest.TestCase):
    def setUp(self):
        inputs = test_gpu_fits.ApplicationFits()
        inputs.setUp()
        self.addCleanup(inputs.doCleanups)
        self.data = inputs.data
        self.config = inputs.sparse_crt(6)
        for key in ("approximation", "budgets", "reuse_draws", "screen"):
            self.config.pop(key)
        self.config["alpha"] = 0.1
        # Vary association strength so the same stream visits multiple checkpoints.
        calls = [(i, 8+6*j) for i in range(6) for j in range(19-3*i)]
        self.config["assignments"] = self.data.file(
            "strong.mtx", f"%%MatrixMarket matrix coordinate integer general\n6 360 {len(calls)}\n"
            + "".join(f"{i+1} {c+1} 1\n" for i,c in calls))
        self.config["pairs"] = self.data.pairs_file("strong.tsv",
            [(2, f"X{i}", "discovery") for i in range(6)] + [(2, "X0", "positive")])
        clean = {k:v for k,v in os.environ.items() if not k.startswith("RAPIDGLM_GPU")}
        env = patch.dict(os.environ, {**clean, "RAPIDGLM_GPU": "crt"}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def evaluate(self, name, **kwargs):
        proc, rows, record = self.data.sceptre_run(name, self.config, **kwargs)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # As on the CPU, only an explicit KS check shares the draws of a target.
        self.assertEqual(record["reuse_draws"], kwargs.get("fit_check") == "ks")
        self.assertEqual(record["gpu_trial"]["crt_draws"], sum(int(r["draws"]) for r in rows))
        return rows, record

    def test_legacy_scores_match_cpu(self):
        config = dict(self.config, legacy=True, crt_draw="alias_philox", fit_check="ks")
        proc, gpu, record = self.data.sceptre_run("legacy_gpu", config)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        trial = record["gpu_trial"]
        self.assertGreater(trial["legacy_pairs"], 0)
        self.assertEqual(trial["legacy_pairs"], sum(r["status"] == "ok" for r in gpu))
        self.assertEqual(trial["crt_draws"], sum(int(r["draws"]) for r in gpu))
        self.assertEqual(trial["legacy_scores"], "cuda_fp64")
        with patch.dict(os.environ, RAPIDGLM_GPU=""):
            proc, cpu, _ = self.data.sceptre_run("legacy_cpu", config)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(cpu, gpu)

    def test_gpu_short_screen_and_deep_empirical_counting(self):
        rows, record = self.evaluate("defaults")
        self.assertEqual(record["approximation"], "no_approximation")
        self.assertEqual(record["budgets"], [499, 4999999])
        self.assertEqual(record["confirm_draws"], 0)
        self.assertEqual(record["gpu_trial"]["device_counted_pairs"], len(rows))
        self.assertTrue(any(r["draws"] == "4999999" for r in rows))
        self.assertTrue(all(r["approximation"] == "0" for r in rows))
        with patch.dict(os.environ, test_gpu_fits.HOST_FITS):
            short, _ = self.evaluate("short", budgets=[499, 4999])
        with patch.dict(os.environ, RAPIDGLM_GPU=""):
            proc, cpu, _ = self.data.sceptre_run("cpu", self.config,
                approximation="no_approximation", budgets=[499, 4999])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(short, cpu)
        _, fitted = self.evaluate("fitted", approximation="skew_normal")
        self.assertEqual(fitted["confirm_draws"], 199999)
        self.assertEqual(fitted["fit_check"], "strict")
        _, ks = self.evaluate("ks", fit_check="ks")
        self.assertEqual(ks["approximation"], "skew_normal")
        self.assertEqual(ks["confirm_draws"], 0)

    def test_gasperini_schedule_keeps_full_counts_for_survivors(self):
        rows, record = self.evaluate("adaptive", gasperini_tier2=True)
        full, _ = self.evaluate("full", crt_draw="alias_philox")
        self.assertEqual(record["resampling_policy"], "gasperini_tier2")
        self.assertTrue(all(r["approximation"] == "0" for r in rows))
        self.assertEqual(rows[-1]["draws"], "199999")
        retained = discarded = 0
        for a, b in zip(rows[:-1], full[:-1]):
            self.assertEqual(a["target"], b["target"])
            if a["draws"] == b["draws"]:
                self.assertEqual(a["p_value"], b["p_value"])
                retained += a["draws"] == "4999999"
            else:
                self.assertEqual(a["p_value"], "1")
                discarded += 1
        self.assertGreater(retained, 0)
        self.assertGreater(discarded, 0)
        bad, _, _ = self.data.sceptre_run("invalid", self.config,
                                         gasperini_tier2=True, approximation="skew_normal")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("gasperini_tier2 requires", bad.stderr)


if __name__ == "__main__":
    unittest.main()
