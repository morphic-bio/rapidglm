"""Set PYTHONPATH and RAPIDGLM_C_LIBRARY, then run with the CUDA CLI as argv[1]."""
from concurrent.futures import ThreadPoolExecutor
import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse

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

    def test_effects_of_discoveries(self):
        opts = dict(crt_draw="alias_philox", approximation="no_approximation",
                    budgets=[499, 4999])
        self.options["effect_fits"] = "significant"
        cpu = self.run_screen("cpu", **opts)
        found = int(cpu.log2fc.notna().sum())
        self.assertGreater(found, 0)
        self.assertEqual((cpu.attrs["gpu_effect_fits"], cpu.attrs["cpu_effect_fits"]), (0, found))
        clean = {k: v for k, v in os.environ.items() if not k.startswith("RAPIDGLM_GPU")}
        with patch.dict(os.environ, clean, clear=True):
            gpu = self.run_screen("cuda", **opts)
            self.assertEqual((gpu.attrs["gpu_effect_fits"], gpu.attrs["cpu_effect_fits"]),
                             (found, 0))
            self.assertGreater(gpu.attrs["gpu_assignment_attempts"], 0)
            self.assertGreater(gpu.attrs["gpu_null_attempts"], 0)
            pd.testing.assert_frame_equal(cpu, gpu, rtol=1e-9, atol=1e-10)
            with patch.dict(os.environ, RAPIDGLM_GPU_FIT="cpu", RAPIDGLM_GPU_ASSIGNMENT="cpu"):
                host = self.run_screen("cuda", **opts)
            self.assertEqual((host.attrs["gpu_effect_fits"], host.attrs["cpu_effect_fits"]),
                             (0, found))
            self.assertEqual(host.attrs["gpu_assignment_attempts"], 0)
            self.assertEqual(host.attrs["gpu_null_attempts"], 0)
            pd.testing.assert_frame_equal(cpu, host, rtol=1e-9, atol=1e-10)

    def test_qtl_with_sceptre_settings_in_the_environment(self):
        rng = np.random.default_rng(11)
        n = 300
        genotypes = rng.binomial(2, 0.3, size=(n, 20)).astype(float)
        counts = rng.negative_binomial(3, 0.3, size=(n, 2)).astype(float)
        genes = pd.DataFrame(dict(chrom="1", start=[1000, 2000], end=[1001, 2001], id=["a", "b"]))
        variants = pd.DataFrame(dict(chrom="1", position=np.arange(1, 21),
                                     id=[f"v{i}" for i in range(20)]))

        def run(device):
            return rapidglm.qtl(counts, genes, genotypes, variants, permutations=50, device=device)

        clean = {k: v for k, v in os.environ.items() if not k.startswith("RAPIDGLM_GPU")}
        with patch.dict(os.environ, clean, clear=True):
            expected = run("cuda")
            self.assertEqual(expected.attrs["device_used"], "cuda")
            with patch.dict(os.environ, RAPIDGLM_GPU_FIT="compact",
                            RAPIDGLM_GPU_ASSIGNMENT="binomial"):
                pd.testing.assert_frame_equal(run("cuda"), expected)
            with patch.dict(os.environ, RAPIDGLM_GPU_FIT="fast"):
                with self.assertRaisesRegex(ValueError, "RAPIDGLM_GPU_FIT"):
                    run("cuda")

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

    def test_legacy_gpu_keeps_draws_and_fits_on_the_device(self):
        # SCEPTRE 0.99.0's stages with the draws and every model on the device.
        # attrs are the record: a draw or a fit returned to the CPU fails here.
        self.options["effect_fits"] = "significant"
        config = {k: v for k, v in self.cli.config.items() if k not in ("crt_draw", "fit_check")}
        settings = dict(RAPIDGLM_GPU_FIT="compact", RAPIDGLM_GPU_ASSIGNMENT="binomial")
        with patch.dict(os.environ, settings):
            proc, rows, record = self.cli.data.sceptre_run("device", config, legacy_gpu=True,
                                                           effect_fits="significant")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            frame = self.run_screen("cuda", legacy_gpu=True)
            auto = self.run_screen("auto", legacy_gpu=True)
        attrs = frame.attrs
        self.assertEqual((attrs["device_used"], attrs["crt_draw_used"]), ("cuda", "alias_philox"))
        self.assertTrue(frame.draws.isin([499, 5498]).all())
        self.assertEqual(attrs["gpu_draws"], frame.draws.sum())
        self.assertEqual(attrs["gpu_draws"], record["gpu_trial"]["crt_draws"])
        self.assertEqual((attrs["gpu_null_attempts"], attrs["gpu_null_retries"]),
                         (record["gpu_fit"]["attempted"], 0))
        self.assertEqual((attrs["gpu_assignment_attempts"], attrs["gpu_assignment_retries"]),
                         (record["gpu_assignment"]["attempted"], 0))
        self.assertGreater(attrs["gpu_null_attempts"], 0)
        self.assertGreater(attrs["gpu_assignment_attempts"], 0)
        self.assertEqual((attrs["gpu_effect_fits"], attrs["cpu_effect_fits"]),
                         (int(frame.log2fc.notna().sum()), 0))
        self.assertEqual(attrs["legacy_bounded_nulls"], record["legacy_bounded_nulls"])
        self.assertEqual(attrs["legacy_dense_pairs"], record["legacy_dense_pairs"])
        for key in ("draws", "statistic", "p_value", "adjusted_p", "approximation"):
            np.testing.assert_array_equal(frame[key], [float(r[key]) for r in rows])
        pd.testing.assert_frame_equal(auto, frame)
        # A setting that needs the CPU is an error, not a slower run.
        for message, device, changes in (
                ("requires device=cuda", "cpu", {}),
                ("two modes", "cuda", dict(legacy=True)),
                ("crt_draw must be alias_philox or hazard_philox", "cuda", dict(crt_draw="hazard")),
                ("legacy cannot use adaptive", "cuda", dict(gasperini_tier2=True)),
                ("legacy_gpu cannot use strict checking", "cuda", dict(fit_check="strict"))):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.run_screen(device, legacy_gpu=True, **changes)
        for name in ("RAPIDGLM_GPU_FIT", "RAPIDGLM_GPU_ASSIGNMENT"):
            with self.subTest(setting=name), patch.dict(os.environ, {name: "cpu"}):
                with self.assertRaisesRegex(ValueError, "legacy_gpu fits the models on the device"):
                    self.run_screen("cuda", legacy_gpu=True)
        # The seed is the run's: other draws, the same statistics. The replay ignores it.
        self.options["seed"] += 1
        with patch.dict(os.environ, settings):
            other = self.run_screen("cuda", legacy_gpu=True)
        np.testing.assert_array_equal(other.statistic, frame.statistic)
        self.assertFalse(np.array_equal(other.p_value, frame.p_value))

    def test_legacy_gpu_draws_a_target_in_many_cells_on_the_device(self):
        # A target in a third of the cells has no alias table. The device
        # draws each of its cells: no draw and no fit goes to the CPU.
        calls = self.inputs[2].tolil()
        calls[np.random.default_rng(3).random(calls.shape[0]) < 1 / 3, 0] = 1
        self.inputs[2] = calls.tocsc()
        name = self.inputs[3].target.iloc[0]
        with patch.dict(os.environ, RAPIDGLM_GPU_FIT="compact", RAPIDGLM_GPU_ASSIGNMENT="binomial"):
            frame = self.run_screen("cuda", legacy_gpu=True)
            with self.assertRaisesRegex(ValueError, "hazard_philox has no device sampler"):
                self.run_screen("cuda", legacy_gpu=True, crt_draw="hazard_philox")
        attrs = frame.attrs
        dense = int(((frame.target == name) & (frame.draws > 0)).sum())
        self.assertGreater(dense, 0)
        self.assertEqual(attrs["legacy_dense_pairs"], dense)
        self.assertEqual((attrs["device_used"], attrs["crt_draw_used"]), ("cuda", "alias_philox"))
        self.assertTrue(frame.draws.isin([499, 5498]).all())
        self.assertEqual(attrs["gpu_draws"], frame.draws.sum())
        self.assertGreater(attrs["gpu_null_attempts"], 0)
        self.assertGreater(attrs["gpu_assignment_attempts"], 0)
        self.assertEqual((attrs["gpu_null_retries"], attrs["gpu_assignment_retries"],
                          attrs["cpu_effect_fits"]), (0, 0, 0))

    def test_ks_check_shares_the_draws_of_a_target(self):
        # Copy the tested response. Its pairs share the draws of their targets.
        self.inputs[1] = scipy.sparse.hstack((self.inputs[1], self.inputs[1][:, [2]])).tocsc()
        copied = self.inputs[1].shape[1] - 1
        pairs = self.inputs[4][self.inputs[4].kind == "discovery"]
        self.inputs[4] = pd.concat((pairs, pairs.assign(response=copied)), ignore_index=True)
        opts = dict(crt_draw="alias_philox", budgets=[99, 499, 4999], screen=0.5)
        cpu, gpu = (self.run_screen(dev, fit_check="ks", **opts) for dev in ("cpu", "cuda"))
        self.assertEqual(gpu.attrs["gpu_draws"], gpu.draws.sum())
        self.assertTrue((gpu.approximation == 1).any())
        pd.testing.assert_frame_equal(cpu, gpu, rtol=1e-8, atol=1e-9)
        own = self.run_screen("cuda", fit_check="strict", confirm_draws=0, **opts)
        for frame, same in ((gpu, True), (own, False)):
            first, second = (frame[frame.response == r] for r in (2, copied))
            self.assertEqual(np.array_equal(first.p_value, second.p_value), same)


if __name__ == "__main__":
    unittest.main()
