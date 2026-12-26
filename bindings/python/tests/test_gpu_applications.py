"""Run with the GPU C library and a matching CLI as argv[1]."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import rapidglm
from rapidglm.deseq import DeseqDataSet
import test_capi


class ApplicationGPU(unittest.TestCase):
    def setUp(self):
        self.assertTrue(rapidglm.cuda_available())
        self.inputs = test_capi.CAPI()
        self.inputs.setUp()
        self.addCleanup(self.inputs.tearDown)

    def test_bulk_and_edger(self):
        x, y = self.inputs.bulk_data()
        for f, counter in ((rapidglm.bulk_de, "gpu_map_searches"), (rapidglm.edger_ql, "gpu_tmm_samples")):
            # Only the standalone CLI reads the environment switch.
            with patch.dict(os.environ, RAPIDGLM_DE="cuda"):
                cpu = f(x, y, threads=2)
            with patch.dict(os.environ, RAPIDGLM_DE="cpu"):
                gpu = f(x, y, threads=2, device="cuda")
            self.assertEqual(cpu.attrs[counter], 0)
            self.assertGreater(gpu.attrs[counter], 0)
            self.assertEqual(gpu.attrs["device_used"], "cuda")
            pd.testing.assert_series_equal(cpu.status, gpu.status)
            if f is rapidglm.edger_ql:
                np.testing.assert_array_equal(cpu.attrs["norm_factors"], gpu.attrs["norm_factors"])
                pd.testing.assert_frame_equal(cpu, gpu)
            else:
                self.assertGreater(gpu.attrs["gpu_gene_searches"], 0)
                np.testing.assert_allclose(cpu.padj, gpu.padj, atol=1e-6)
        dds = DeseqDataSet(counts=pd.DataFrame(y), metadata=pd.DataFrame(x), design=pd.DataFrame(x),
                           quiet=True, device="cuda", n_cpus=2)
        dds.deseq2()
        self.assertEqual(dds.uns["device_used"], "cuda")
        dds.device = "cpu"
        dds.deseq2()
        self.assertEqual(dds.uns["device_used"], "cpu")

    def test_calls_after_an_error_left_on_the_thread(self):
        # The copy of the CUDA runtime that the library loaded.
        with open("/proc/self/maps") as maps:
            path = next((line.split()[-1] for line in maps if "libcudart" in line), None)
        if path is None:
            self.skipTest("the library has its own copy of the CUDA runtime")
        runtime = ctypes.CDLL(path)
        x, y = self.inputs.bulk_data()
        for f in (rapidglm.bulk_de, rapidglm.edger_ql):
            expected = f(x, y, device="cuda")
            block = ctypes.c_void_p()
            self.assertNotEqual(runtime.cudaMalloc(ctypes.byref(block), ctypes.c_size_t(1 << 50)), 0)
            self.assertNotEqual(runtime.cudaPeekAtLastError(), 0)
            pd.testing.assert_frame_equal(f(x, y, device="cuda"), expected)

    def test_qtl_switching_devices_and_families(self):
        data = self.inputs.qtl_data(n=160, per_gene=18)

        def run(family, device):
            values = data["gaussian" if family == "gaussian" else "counts"]
            sizes = data["library"] if family == "nb" else None
            return rapidglm.qtl(values, data["info"], data["calls"].T, data["variants"],
                                covariates=data["covariates"], library_sizes=sizes, family=family,
                                nominal=True, seed=7, window=250000, permutations=65,
                                device=device, threads=2)

        for family in ("gaussian", "nb", "gaussian"):
            with ThreadPoolExecutor(max_workers=2) as pool:
                (cpu, cpairs), (gpu, gpairs) = pool.map(lambda d: run(family, d), ("cpu", "auto"))
            self.assertEqual(cpu.attrs["gpu_permutations"], 0)
            self.assertEqual(gpu.attrs["device_used"], "cuda")
            self.assertGreater(gpu.attrs["gpu_permutations"], 0)
            self.assertGreater(gpu.attrs["gpu_variant_scores"], 0)
            if family == "nb":
                self.assertGreater(gpu.attrs["gpu_null_attempts"], 0)
            else:
                self.assertGreater(gpu.attrs["gpu_shuffles"], 0)
                self.assertEqual(gpu.attrs["gpu_null_attempts"], 0)
            pd.testing.assert_frame_equal(cpairs, gpairs)
            pd.testing.assert_series_equal(cpu.lead_variant, gpu.lead_variant)
            np.testing.assert_array_equal(cpu.permutation_p, gpu.permutation_p)


if __name__ == "__main__":
    unittest.main()
