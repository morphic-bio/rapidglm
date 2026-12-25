"""Draws shared by the pairs of a target on CUDA (reuse_draws).

Run python3 tests/test_gpu_shared_draws.py build/rapidglm on a CUDA build with
both trial options."""
import json
import unittest
from unittest.mock import patch

import test_cli
import test_gpu_fits

SCHEME = dict(approximation="skew_normal", fit_check="ks", confirm_draws=0, reuse_draws=True)


class SharedDraws(unittest.TestCase):
    def setUp(self):
        inputs = test_gpu_fits.ApplicationFits()
        inputs.setUp()
        self.addCleanup(inputs.doCleanups)
        self.gpu = inputs
        self.data = inputs.data

    def screen(self, targets, **kwargs):
        # Response 6 is a copy of response 2 under another index.
        cfg = self.gpu.sparse_crt(targets)
        with open(cfg["responses"]) as f:
            lines = f.read().splitlines()
        genes, cells, entries = map(int, lines[1].split())
        copies = [line for line in lines[2:] if line.split()[0] == "3"]
        copied = [" ".join(["7", *line.split()[1:]]) for line in copies]
        cfg["responses"] = self.data.file("copied.mtx", "\n".join(
            [lines[0], f"{genes + 1} {cells} {entries + len(copied)}", *lines[2:], *copied]) + "\n")
        cfg["pairs"] = self.data.pairs_file("copied.tsv", [
            (g, f"X{i}", "discovery") for g in (2, 3, 6) for i in range(targets)])
        cfg.update(crt_draw="alias_philox", budgets=[99, 499, 4999], screen=0.5, **SCHEME)
        cfg.update(kwargs)
        return cfg

    def columns(self, rows, response, *names):
        return [tuple(r[k] for k in names) for r in rows if r["response"] == str(response)]

    def check_device(self, rec, rows):
        # Every tested pair is scored on the device, with its own copy of the draws.
        self.assertGreater(rec["gpu_trial"]["batches"], 0)
        self.assertEqual(rec["gpu_trial"]["crt_draws"], sum(int(r["draws"]) for r in rows))

    def test_matches_cpu_with_fitted_tails(self):
        cfg = self.screen(40)
        for side in ("both", "left", "right"):
            for keys in ("identity", "position"):
                with self.subTest(side=side, keys=keys):
                    cfg.update(side=side, stream_keys=keys)
                    _, expected = self.gpu.invoke("sceptre", cfg, None)
                    rec, rows = self.gpu.invoke("sceptre", cfg, "compact", assignment=True)
                    self.assertTrue(rec["reuse_draws"])
                    self.assertEqual(rec["fit_check"], "ks")
                    self.assertEqual(rec["confirm_draws"], 0)
                    self.assertEqual(rec["gpu_assignment"]["attempted"], 40)
                    self.check_device(rec, rows)
                    self.assertGreater(len({r["draws"] for r in rows}), 1)
                    self.assertIn("1", {r["approximation"] for r in rows})
                    self.gpu.compare(expected, rows)

    def test_every_kernel_draws_the_stream_of_the_target(self):
        for sampler, kernels in (("hazard", (None, "sums", "project", "resident", "packed")),
                                 ("hazard_philox", ("resident", "packed")),
                                 ("alias_philox", (None,))):
            cfg = self.screen(9, crt_draw=sampler)
            _, expected = self.gpu.invoke("sceptre", cfg, None)
            for kernel in kernels:
                with self.subTest(sampler=sampler, kernel=kernel):
                    rec, rows = self.gpu.invoke("sceptre", cfg, "compact", kernel)
                    self.check_device(rec, rows)
                    self.gpu.compare(expected, rows)

    def test_a_copied_gene_gets_the_same_p_values(self):
        names = "target", "status", "draws", "statistic", "p_value"
        _, shared = self.gpu.invoke("sceptre", self.screen(40), "compact")
        self.assertEqual(self.columns(shared, 2, *names), self.columns(shared, 6, *names))
        _, own = self.gpu.invoke("sceptre", self.screen(40, reuse_draws=False), "compact")
        self.assertEqual(self.columns(shared, 2, "statistic"), self.columns(own, 2, "statistic"))
        self.assertNotEqual(self.columns(own, 2, "p_value"), self.columns(own, 6, "p_value"))

    def test_counted_tails_and_groups_of_targets(self):
        for method in ("skew_normal", "no_approximation"):
            cfg = self.screen(67, approximation=method)
            _, expected = self.gpu.invoke("sceptre", cfg, None)
            whole, one = self.gpu.invoke("sceptre", cfg, "compact")
            self.gpu.compare(expected, one)
            for tuning in (dict(LOW_VRAM="1"), dict(LOW_VRAM="1", TARGETS="64", PINNED="1")):
                with self.subTest(method=method, tuning=tuning):
                    rec, rows = self.gpu.invoke("sceptre", cfg, "compact", tuning=tuning,
                                                alias_cache="1")
                    self.assertEqual(rec["gpu_trial"]["alias_passes"], 3)
                    self.assertEqual(rows, one)
                    self.assertEqual(rec["gpu_trial"]["crt_draws"],
                                     whole["gpu_trial"]["crt_draws"])
            counted = rec["gpu_trial"]["device_counted_pairs"]
            self.assertEqual(counted, len(rows) if method == "no_approximation" else 0)

    def test_tiles_give_the_same_table(self):
        cfg = self.screen(12)
        _, expected = self.gpu.invoke("sceptre", cfg, "compact")
        for k, tiles in enumerate((dict(), dict(tile_targets=5, tile_responses=2))):
            with self.subTest(tiles=tiles):
                tiled = dict(cfg, checkpoint_dir=str(self.data.root / f"tiles{k}"), **tiles)
                rec, rows = self.gpu.invoke("sceptre", tiled, "compact")
                self.assertTrue(rec["reuse_draws"])
                self.gpu.compare(expected, rows)
        # The batch size changes no result, so a run with another one takes the finished tiles.
        with patch.dict(test_gpu_fits.os.environ, RAPIDGLM_GPU="crt", RAPIDGLM_GPU_FIT="compact"):
            proc, again, rec = self.data.sceptre_run("resumed", tiled, gpu_large_batch=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(rec["gpu_trial"]["batches"], 0)
        self.gpu.compare(rows, again)

    def test_dense_targets_share_draws_on_the_cpu(self):
        # Too dense for the sparse samplers: both devices take the same CPU path.
        cfg = self.data.screen()["config"]
        cfg.update(crt_draw="alias_philox", min_nonzero=1, effect_fits="none", threads=2, **SCHEME)
        tables = []
        for name, device in (("cpu", ""), ("device", "crt")):
            path = self.data.file(name + ".json", json.dumps(
                dict(cfg, output=str(self.data.root / name))))
            proc = test_cli.subprocess.run(
                [test_cli.BINARY, "sceptre", path], capture_output=True, text=True,
                env=dict(self.environment(), RAPIDGLM_GPU=device,
                         **test_gpu_fits.HOST_FITS))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            tables.append((self.data.root / f"{name}.tsv").read_bytes())
        self.assertEqual(*tables)
        trial = json.loads((self.data.root / "device.run.json").read_text())["gpu_trial"]
        self.assertEqual(trial["crt_draws"], 0)

    @staticmethod
    def environment():
        clean = {k: v for k, v in test_gpu_fits.os.environ.items()
                 if not k.startswith("RAPIDGLM_GPU")}
        return dict(clean, OPENBLAS_NUM_THREADS="1")

    def test_default_follows_the_fit_check(self):
        cfg = self.screen(6)
        for key in ("reuse_draws", "confirm_draws", "fit_check", "approximation"):
            del cfg[key]
        for changes, shared in ((dict(fit_check="ks"), True), (dict(fit_check="strict"), False),
                                (dict(approximation="skew_normal"), False), (dict(), False),
                                (dict(fit_check="ks", reuse_draws=False), False),
                                (dict(approximation="no_approximation", reuse_draws=True), True)):
            with self.subTest(changes=changes):
                rec, _ = self.gpu.invoke("sceptre", dict(cfg, **changes), "compact")
                self.assertEqual(rec["reuse_draws"], shared)


if __name__ == "__main__":
    unittest.main()
