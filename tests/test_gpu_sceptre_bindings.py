"""Set PYTHONPATH and RAPIDGLM_C_LIBRARY, then run with the CUDA CLI as argv[1]."""
from concurrent.futures import ThreadPoolExecutor
import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy.io

import rapidglm
import test_gpu_sceptre_defaults


class CudaBindings(unittest.TestCase):
    def setUp(self):
        self.assertTrue(rapidglm.cuda_available(), "expected a CUDA C API build and a visible GPU")
        # Use the same sparse, strongly associated pairs as the CLI staging tests.
        cli = test_gpu_sceptre_defaults.SceptreDefaults()
        cli.setUp()
        self.addCleanup(cli.doCleanups)
        self.cli = cli
        cfg = cli.config
        self.inputs = [np.loadtxt(cfg["design"]), scipy.io.mmread(cfg["responses"]).T.tocsc(),
                       scipy.io.mmread(cfg["assignments"]).T.tocsc(),
                       pd.read_csv(cfg["guides"], sep="\t"), pd.read_csv(cfg["pairs"], sep="\t")]
        self.options = dict(moi="high", cell_qc=False, min_nonzero=1, seed=cfg["seed"],
                            threads=2, effect_fits="none")

    def run_screen(self, device, **kwargs):
        return rapidglm.sceptre(*self.inputs, device=device, **self.options, **kwargs)

    def test_defaults_adaptive_and_grid(self):
        with patch.dict(os.environ, RAPIDGLM_GPU_FIT="compact", RAPIDGLM_GPU_ASSIGNMENT="binomial"):
            for tier2 in (False, True):
                rows, info = self.cli.evaluate("reference", gasperini_tier2=tier2)
                frame = self.run_screen("cuda", gasperini_tier2=tier2)
                self.assertEqual(frame.attrs["device_used"], "cuda")
                self.assertEqual(frame.attrs["crt_draw_used"], "alias_philox" if tier2 else "hazard")
                self.assertEqual(frame.attrs["gpu_draws"], info["gpu_trial"]["crt_draws"])
                self.assertEqual(frame.attrs["gpu_counted_pairs"], len(rows))
                for key in ("draws", "p_value", "adjusted_p", "approximation"):
                    np.testing.assert_array_equal(frame[key], [float(r[key]) for r in rows])
                grid, tally = rapidglm.sceptre_grid(*self.inputs[:4], self.inputs[3].target,
                                                    grid_responses=[2], pairs=self.inputs[4].tail(1),
                                                    device="auto", gasperini_tier2=tier2, **self.options)
                pd.testing.assert_frame_equal(grid, frame)
                self.assertEqual(grid.attrs["gpu_draws"], frame.attrs["gpu_draws"])
                self.assertEqual(tally.passing.sum(), len(rows) - 1)

    def test_alternating_projection_widths(self):
        # Reuse the same shared library and sampler across both tile layouts.
        n = len(self.inputs[0])
        x = np.column_stack((np.ones(n), np.random.default_rng(17).normal(size=(n, 6))))
        opts = dict(crt_draw="alias_philox", approximation="no_approximation", budgets=[999])
        for width in (6, 7, 5, 7, 6):
            with self.subTest(columns=width):
                self.inputs[0] = x[:, :width].copy()
                cpu = self.run_screen("cpu", **opts)
                gpu = self.run_screen("cuda", **opts)
                self.assertGreater(gpu.attrs["gpu_draws"], 0)
                pd.testing.assert_frame_equal(cpu, gpu, rtol=1e-9, atol=1e-10)

    def test_repeated_calls_and_errors(self):
        with self.assertRaisesRegex(ValueError, "gasperini_tier2"):
            self.run_screen("cuda", gasperini_tier2=True, budgets=[99])
        with patch.dict(os.environ, RAPIDGLM_GPU_CRT_TARGETS="17"):
            with self.assertRaisesRegex(ValueError, "RAPIDGLM_GPU_CRT_TARGETS"):
                self.run_screen("cuda")
        for i, method in enumerate(("alias_philox", "hazard_philox", "hazard", "alias_philox")):
            self.inputs[0][:, 1] = np.random.default_rng(i).normal(size=len(self.inputs[0]))
            opts = dict(crt_draw=method, approximation="no_approximation", budgets=[499, 4999])
            with ThreadPoolExecutor(max_workers=2) as workers:
                cpu, gpu = workers.map(lambda dev: self.run_screen(dev, **opts), ["cpu", "cuda"])
            self.assertEqual(cpu.attrs["gpu_draws"], 0)
            self.assertEqual(gpu.attrs["gpu_draws"], gpu.draws.sum())
            self.assertGreater(gpu.attrs["gpu_draws"], 0)
            pd.testing.assert_frame_equal(cpu, gpu, rtol=1e-9, atol=1e-10)
        self.assertEqual(self.run_screen("cpu", budgets=[99]).attrs["device_used"], "cpu")


if __name__ == "__main__":
    unittest.main()
