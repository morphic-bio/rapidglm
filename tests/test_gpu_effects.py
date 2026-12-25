"""Effect fits on the GPU. Run with python3 tests/test_gpu_effects.py path/to/CUDA/rapidglm.

The reference is the CPU program: log2fc and log2fc_se of the discoveries must
agree with it to a relative 1e-9. Every GPU run also states how many effects
were fitted on each device, so a run that leaves them on the CPU fails.
"""
import math
import os
import random
import re
import unittest
from unittest.mock import patch

import test_cli

EFFECTS = ("log2fc", "log2fc_se")
TARGETS = 12
MEANS = (0.5, 1, 2, 4, 8, 20, 60, 250)  # counts above 64 take another path


class GpuEffects(unittest.TestCase):
    def setUp(self):
        self.data = test_cli.CLI()
        self.data.setUp()
        self.addCleanup(self.data.tearDown)
        clean = {k: v for k, v in os.environ.items() if not k.startswith("RAPIDGLM_GPU")}
        env = patch.dict(os.environ, {**clean, "OPENBLAS_NUM_THREADS": "1"}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def screen(self, n=6000, columns=6, offsets=False, zero=None, underdispersed=False):
        """A high-MOI screen with a tenth of the discoveries' size in planted
        effects. `zero`, a (response, target) pair, has no counts in the cells
        of the target. `underdispersed` counts vary less than Poisson counts."""
        rng = random.Random(1000 * columns + n)
        x = [[1.0] + [rng.gauss(0, 1) for _ in range(columns - 1)] for _ in range(n)]
        off = [rng.gauss(0, 0.3) if offsets else 0.0 for _ in range(n)]
        calls = [{i for i in range(n) if rng.random() < 0.05} for _ in range(TARGETS)]

        def poisson(mean):
            if mean > 30:
                return max(0, round(rng.gauss(mean, math.sqrt(mean))))
            limit, k, p = math.exp(-mean), 0, rng.random()
            while p > limit:
                p *= rng.random()
                k += 1
            return k

        counts = []
        for g, mean in enumerate(MEANS):
            slope = [rng.uniform(-0.15, 0.15) for _ in range(columns - 1)]
            for i in range(n):
                mu = mean * math.exp(off[i] + sum(b * v for b, v in zip(slope, x[i][1:])))
                for t in range(TARGETS):
                    if (g + t) % 4 == 0 and i in calls[t]:
                        mu *= 2.5 if g % 2 else 0.35
                if underdispersed:
                    y = int(mu) + (rng.random() < mu - int(mu))
                else:
                    y = poisson(rng.gammavariate(3, mu / 3))
                if zero and g == zero[0] and i in calls[zero[1]]:
                    y = 0
                if y:
                    counts.append(f"{g + 1} {i + 1} {y}\n")
        header = "%%MatrixMarket matrix coordinate integer general\n"
        assigned = [f"{t + 1} {i + 1} 1\n" for t in range(TARGETS) for i in sorted(calls[t])]
        config = dict(
            responses=self.data.file("y.mtx", header + f"{len(MEANS)} {n} {len(counts)}\n"
                                     + "".join(counts)),
            assignments=self.data.file("g.mtx", header + f"{TARGETS} {n} {len(assigned)}\n"
                                       + "".join(assigned)),
            design=self.data.file("x.tsv", "".join(
                "\t".join(repr(v) for v in row) + "\n" for row in x)),
            guides=self.data.file("guides.tsv", "id\ttarget\tnon_targeting\n" + "".join(
                f"g{t}\tT{t}\t0\n" for t in range(TARGETS))),
            pairs=self.data.pairs_file("pairs.tsv", [(g, f"T{t}", "discovery")
                                                     for g in range(len(MEANS))
                                                     for t in range(TARGETS)]),
            family="nb", moi="high", cell_qc=False, alpha=0.1, seed=5, threads=4,
            crt_draw="alias_philox", approximation="no_approximation", budgets=[499, 4999],
            reuse_draws=False)
        if offsets:
            config["offset"] = self.data.file("offset.txt", "".join(f"{v!r}\n" for v in off))
        return config

    def run_screen(self, name, config, gpu=True, env=(), **changes):
        values = dict(env)
        if gpu:
            values["RAPIDGLM_GPU"] = "crt"
        with patch.dict(os.environ, values):
            proc, rows, record = self.data.sceptre_run(name, config, **changes)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return rows, record, proc.stderr

    def discoveries(self, rows):
        """Rows that have an effect: the pairs rejected at alpha."""
        def number(value):
            return value not in ("", "NA") and math.isfinite(float(value))

        return sum(number(r["log2fc"]) for r in rows)

    def agree(self, reference, rows):
        self.assertEqual(len(reference), len(rows))
        for a, b in zip(reference, rows):
            self.assertEqual(a.keys(), b.keys())
            for key, value in a.items():
                if value != b[key]:
                    tolerance = 1e-9 if key in EFFECTS else 1e-8
                    self.assertTrue(math.isclose(float(value), float(b[key]), rel_tol=tolerance),
                                    (a["response"], a["target"], key, value, b[key]))

    def on_gpu(self, rows, record, log):
        """All effects of the discoveries were fitted on the GPU. Returns the
        batch width of the run."""
        fitted = self.discoveries(rows)
        self.assertGreaterEqual(fitted, 12)
        self.assertEqual(record["effects_fitted"], {"gpu": fitted, "cpu": 0}, log)
        found = re.search(r"GPU effect fits: (\d+) of (\d+) pairs, batches of (\d+)", log)
        self.assertIsNotNone(found, log)
        self.assertEqual(found.group(1, 2), (str(fitted), str(fitted)))
        return int(found.group(3))

    def compare_with_cpu(self, config):
        expected, record, _ = self.run_screen("cpu", config, gpu=False)
        self.assertEqual(record["effects_fitted"]["gpu"], 0)
        rows, record, log = self.run_screen("gpu", config)
        self.assertEqual(record["gpu_fit"]["mode"], "compact")
        self.assertEqual(record["gpu_assignment"]["attempted"], TARGETS)
        self.on_gpu(rows, record, log)
        self.agree(expected, rows)
        return rows

    def test_three_columns(self):
        self.compare_with_cpu(self.screen(columns=3))

    def test_six_columns(self):
        self.compare_with_cpu(self.screen(columns=6))

    def test_seven_columns(self):
        self.compare_with_cpu(self.screen(columns=7))

    def test_offsets(self):
        self.compare_with_cpu(self.screen(offsets=True))

    def test_cell_qc_that_drops_cells(self):
        config = dict(self.screen(), cell_qc=True)
        rows = self.compare_with_cpu(config)
        self.assertLess(max(int(r["cells"]) for r in rows), 6000)

    def test_cell_qc_with_offsets(self):
        self.compare_with_cpu(dict(self.screen(columns=3, offsets=True), cell_qc=True))

    def test_little_device_memory(self):
        config = self.screen(n=20000)
        expected, _, _ = self.run_screen("cpu", config, gpu=False)
        rows, record, log = self.run_screen("gpu", config)
        wide = self.on_gpu(rows, record, log)
        self.agree(expected, rows)
        little, record, log = self.run_screen(
            "little", config, env={"RAPIDGLM_GPU_WORKSPACE_MB": "2",
                                   "RAPIDGLM_GPU_ALIAS_CACHE_MB": "1"})
        narrow = self.on_gpu(little, record, log)
        self.assertLess(narrow, wide)
        self.assertLess(narrow, self.discoveries(little))  # several batches
        self.assertEqual(little, rows)  # a result does not depend on the batch
        none, record, log = self.run_screen("none", config,
                                            env={"RAPIDGLM_GPU_WORKSPACE_MB": "0"})
        self.assertIn("GPU effect fits using CPU (insufficient memory)", log)
        self.assertEqual(record["effects_fitted"], {"gpu": 0, "cpu": self.discoveries(none)})
        self.agree(expected, none)

    def test_adaptive_screen_and_automatic_grouping(self):
        config = self.screen(n=20000)
        for key in ("approximation", "budgets", "reuse_draws", "crt_draw"):
            config.pop(key)
        plan = dict(adaptive_empirical=True, prior_m=96, prior_r=24, confirmation_seed=6)
        expected, record, _ = self.run_screen("host", config,
                                              env={"RAPIDGLM_GPU_FIT": "cpu"}, **plan)
        self.assertEqual(record["effects_fitted"]["gpu"], 0)
        rows, record, log = self.run_screen("adaptive", config, **plan)
        self.on_gpu(rows, record, log)
        self.agree(expected, rows)
        grouped, record, log = self.run_screen(
            "grouped", config, env={"RAPIDGLM_GPU_ALIAS_CACHE_MB": "1"}, **plan)
        width = int(re.search(r"MEMORY block_width (\d+) setting auto", log).group(1))
        self.assertLess(width, TARGETS)
        self.on_gpu(grouped, record, log)
        self.agree(expected, grouped)

    def test_tiled_run(self):
        config = self.screen()
        expected, _, _ = self.run_screen("cpu", config, gpu=False)
        rows, record, log = self.run_screen("tiled", config,
                                            checkpoint_dir=str(self.data.root / "checkpoints"))
        self.assertIn("tiles", record)
        self.on_gpu(rows, record, log)
        self.agree(expected, rows)

    def test_pair_that_falls_back_to_the_cpu(self):
        # No counts in the treated cells: the estimate has no finite value.
        config = dict(self.screen(zero=(5, 0)), min_nonzero=0)
        expected, _, _ = self.run_screen("cpu", config, gpu=False)
        rows, record, _ = self.run_screen("gpu", config)
        fitted = record["effects_fitted"]
        self.assertGreater(fitted["gpu"], 0)
        self.assertGreater(fitted["cpu"], 0)
        self.agree(expected, rows)

    def test_no_overdispersion_uses_the_cpu(self):
        # The Poisson fit shows no overdispersion. The CPU then also starts from
        # the upper bound of theta and can end at another maximum.
        config = self.screen(underdispersed=True)
        expected, _, _ = self.run_screen("cpu", config, gpu=False)
        rows, record, log = self.run_screen("gpu", config)
        found = self.discoveries(rows)
        fitted = record["effects_fitted"]
        # Without the planted effects of other targets these pairs go to the CPU.
        # Those effects add overdispersion to some, which stay on the GPU.
        self.assertGreater(fitted["cpu"], 0, log)
        self.assertEqual(fitted["gpu"] + fitted["cpu"], found, log)
        self.agree(expected, rows)

    def test_maximum_that_only_the_second_cpu_start_finds(self):
        # A single joint solve converges to an interior maximum here; the CPU's
        # other start, at the upper bound of theta, has the higher likelihood.
        header = "%%MatrixMarket matrix coordinate integer general\n"
        config = dict(
            responses=self.data.file("y.mtx", header + "1 12 3\n1 1 2\n1 2 3\n1 8 2\n"),
            assignments=self.data.file("g.mtx", header + "1 12 1\n1 2 1\n"),
            design=self.data.file("x.tsv", "1\n" * 12),
            guides=self.data.file("guides.tsv", "id\ttarget\tnon_targeting\ng\tT\t0\n"),
            pairs=self.data.pairs_file("pairs.tsv", [(0, "T", "discovery")]),
            family="nb", moi="high", cell_qc=False, alpha=0.999999, seed=153, threads=4,
            min_nonzero=0, crt_draw="alias_philox", approximation="no_approximation",
            budgets=[99, 199], reuse_draws=False)
        expected, _, _ = self.run_screen("cpu", config, gpu=False)
        rows, record, log = self.run_screen("gpu", config)
        self.assertEqual(record["effects_fitted"], {"gpu": 0, "cpu": 1}, log)
        self.agree(expected, rows)

    def test_unsupported_models_use_the_cpu(self):
        config = self.screen()
        for name, changes in (("poisson", dict(family="poisson", null_model="direct")),
                              ("cold", dict(warm_start_effects=False))):
            with self.subTest(name):
                expected, _, _ = self.run_screen(name + "-cpu", config, gpu=False, **changes)
                rows, record, log = self.run_screen(name, config, **changes)
                self.assertGreater(self.discoveries(rows), 0)
                self.assertEqual(record["effects_fitted"],
                                 {"gpu": 0, "cpu": self.discoveries(rows)})
                self.assertNotIn("GPU effect fits", log)
                self.agree(expected, rows)

    def test_switches(self):
        config = self.screen()
        expected, record, _ = self.run_screen("cpu", config, gpu=False)
        self.assertNotIn("gpu_fit", record)
        self.assertNotIn("gpu_assignment", record)

        rows, record, log = self.run_screen("host-fits", config,
                                            env={"RAPIDGLM_GPU_FIT": "cpu"})
        self.assertNotIn("gpu_fit", record)
        self.assertEqual(record["gpu_assignment"]["attempted"], TARGETS)
        self.assertEqual(record["effects_fitted"], {"gpu": 0, "cpu": self.discoveries(rows)})
        self.assertNotIn("GPU effect fits", log)
        self.agree(expected, rows)

        rows, record, log = self.run_screen("host-assignments", config,
                                            env={"RAPIDGLM_GPU_ASSIGNMENT": "cpu"})
        self.assertNotIn("gpu_assignment", record)
        self.assertGreater(record["gpu_fit"]["attempted"], 0)
        self.on_gpu(rows, record, log)
        self.agree(expected, rows)

        rows, record, log = self.run_screen(
            "host-both", config,
            env={"RAPIDGLM_GPU_FIT": "cpu", "RAPIDGLM_GPU_ASSIGNMENT": "cpu"})
        self.assertNotIn("gpu_fit", record)
        self.assertNotIn("gpu_assignment", record)
        self.assertEqual(record["effects_fitted"]["gpu"], 0)
        self.agree(expected, rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
