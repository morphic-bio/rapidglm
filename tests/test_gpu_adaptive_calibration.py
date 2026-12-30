"""Run with python3 tests/test_gpu_adaptive_calibration.py path/to/CUDA/rapidglm."""
import csv
import json
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import test_gpu_adaptive


class Calibration(unittest.TestCase):
    setUp = test_gpu_adaptive.AdaptiveEmpirical.setUp
    execute = test_gpu_adaptive.AdaptiveEmpirical.execute

    def rule(self, **changes):
        rule = dict(schema="rapidglm-pareto-v2", q=.99, scale_multiplier=1,
                    shape_addition=.05, controls_sha1="0"*40, pairs_sha1="0"*40,
                    assignment_kind="binary", tested=10, pareto_fallback="counted",
                    learned_draws=199999)
        rule.update(changes)
        if rule["learned_draws"] is None:
            del rule["learned_draws"]
        return self.data.file("rule.json", json.dumps(rule))

    def test_prefix_and_native(self):
        rule = self.rule()
        counted, ref = self.execute("plain", **self.plan)
        self.assertTrue(counted)
        pairs = self.data.pairs_file("promoted.tsv", [
            (int(r["response"]), r["target"], "discovery") for r in counted])
        short, _ = self.execute("prefix", pairs=pairs, seed=43, screen=0,
                                budgets=[199999], gpu_direct=True, pareto_rule=rule)
        for label, settings in (("device", {}), ("pageable", {"RAPIDGLM_GPU_CRT_PINNED": "0"}),
                                ("host", {"RAPIDGLM_GPU_WORKSPACE_MB": "0"}),
                                ("hidden", {"CUDA_VISIBLE_DEVICES": ""})):
            with self.subTest(label=label), patch.dict(os.environ, settings):
                rows, log = self.execute(label, **self.plan, pareto_rule=rule)
                trial = log["gpu_trial"]
                if label in ("device", "pageable"):
                    self.assertEqual(trial["crt_draws"], ref["gpu_trial"]["crt_draws"])
                else:
                    self.assertEqual(trial["mode"], "cpu")
                    self.assertEqual(trial["fallback"], "no_device" if label == "hidden"
                                     else "insufficient_workspace")
                self.assertEqual(log["family_size"], ref["family_size"])
                self.assertEqual(log["pareto"]["learned_draws"], 199999)
                for suffix in ("screen.bin", "million.tsv", "route.tsv", "failed.tsv", "rule.tsv"):
                    self.assertEqual((self.data.root / ("plain." + suffix)).read_bytes(),
                                     (self.data.root / (label + "." + suffix)).read_bytes())
                for raw, prefix, row in zip(counted, short, rows, strict=True):
                    for key in ("response", "target", "draws"):
                        self.assertEqual(row[key], raw[key])
                    self.assertEqual(row["p_native"], raw["p_value"])
                    self.assertEqual(row["pareto_status"], prefix["pareto_status"])
                    if row["pareto_status"].endswith("_fallback"):
                        self.assertEqual(row["p_value"], row["p_native"])
                    else:
                        self.assertTrue(math.isclose(float(row["p_value"]),
                                                     float(prefix["p_value"]), rel_tol=1e-5))

    def test_planning_warning(self):
        settings = dict(self.plan, prior_m=600)
        proc, rows, record = self.data.sceptre_run("underplanned", self.cfg, **settings)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(record["prior_exceeded"])
        self.assertIn("planned threshold", proc.stderr)

    def test_unfittable_control(self):
        for case in ("propensity_separation", "null_converged_boundary"):
            with self.subTest(case=case):
                data = self.data.screen()
                cfg = dict(data["config"], alpha=.1, threads=2, gpu_direct=True)
                for key in ("budgets", "screen"):
                    cfg.pop(key)
                self.cfg = cfg
                cfg["design"] = self.data.file("batch.tsv", "".join(
                    f"1\t{int(c >= 180)}\n" for c in range(360)))
                # Matrix Market indices are one-based. Restrict guide g4 or
                # gene 4 to the first batch without failing marginal pair QC.
                key = "assignments" if case == "propensity_separation" else "responses"
                lines = Path(cfg[key]).read_text().splitlines()
                kept = [r for r in lines[2:] if int(r.split()[0]) != 5 or int(r.split()[1]) <= 180]
                lines[1] = " ".join(lines[1].split()[:2] + [str(len(kept))])
                cfg[key] = self.data.file("batch.mtx", "\n".join(lines[:2] + kept) + "\n")
                folds = self.data.file("folds.tsv", "target\tfold\nT0\t1\nT1\t2\nT2\t1\nT3\t2\n")
                panel = self.data.pairs_file("panel.tsv", [p for p in data["pairs"] if p[1] != "NT"])
                train, _ = self.execute("train_" + case, pairs=panel, pareto_controls=folds,
                                        seed=43, budgets=[499, 199999], screen=.02, effect_fits="none")
                self.assertIn(case, {r["status"] for r in train})
                rule = self.data.root / ("train_" + case + ".pareto.json")
                settings = dict(self.plan, pareto_rule=str(rule), effect_fits="significant",
                                pairs=self.data.pairs_file("other.tsv", [(2, "NT", "discovery")]))
                reference, _ = self.execute("reference_" + case, **settings)
                actual, record = self.execute(case, **settings, pareto_holdout=panel, pareto_folds=folds)
                self.assertEqual(actual, reference)
                with (self.data.root / (case + ".held.tsv")).open() as f:
                    rows = list(csv.DictReader(f, delimiter="\t"))
                expected = {(r["response"], r["target"]) for r in train if r["status"] == "ok"}
                self.assertEqual({(r["response"], r["target"]) for r in rows}, expected)
                self.assertEqual(record["held_fitted"], len(expected))
                self.assertEqual(record["held_excluded"], len(train) - len(expected))
                self.assertEqual(len(rows), json.loads(rule.read_text())["tested"])

    def test_holdout(self):
        fixture = self.data.screen()
        cfg = dict(fixture["config"], alpha=.1, threads=2, gpu_direct=True)
        for key in ("budgets", "screen"):
            cfg.pop(key)
        self.cfg = cfg
        # Four large counts among the cells of T1 leave a tail that cannot be fitted.
        cells, sparse = fixture["cells"], fixture["genes"]
        treated = [c for c in range(cells) if c % 6 == 2 and (c // 6) % 3 != 0]
        extra = {c: 1 for c in range(cells) if c % 3 == 0 or (c in treated and c % 4 == 0)}
        extra.update({c: 20 for c in treated[:4]})
        counts = fixture["counts"] + [(sparse, c, v) for c, v in extra.items()]
        cfg["responses"] = self.data.file(
            "sparse.mtx", "%%MatrixMarket matrix coordinate integer general\n"
            f"{sparse + 1} {cells} {len(counts)}\n" +
            "".join(f"{g + 1} {c + 1} {v}\n" for g, c, v in counts))
        folds = self.data.file("folds.tsv", "target\tfold\nT0\t1\nT1\t2\nT2\t1\nT3\t2\n")
        panel = self.data.pairs_file("panel.tsv", [p for p in fixture["pairs"] if p[1] != "NT"] +
                                     [(sparse, "T1", "discovery")])
        train, _ = self.execute("train", pairs=panel, pareto_controls=folds, seed=43,
                                budgets=[499, 199999], screen=.02, effect_fits="none")
        rule = self.data.root / "train.pareto.json"
        self.assertEqual(json.loads(rule.read_text())["learned_draws"], 199999)
        settings = dict(self.plan, pareto_rule=str(rule), pareto_holdout=panel, pareto_folds=folds,
                        pairs=self.data.pairs_file("other.tsv", [(2, "NT", "discovery")]),
                        effect_fits="significant")
        expected = {(r["response"], r["target"]): r["p_value"] for r in train if r["status"] == "ok"}
        for name, env in (("gpu", {}), ("cpu", {"RAPIDGLM_GPU_WORKSPACE_MB": "0"})):
            with patch.dict(os.environ, env):
                self.execute(name, **settings)
            with (self.data.root / (name + ".held.tsv")).open() as f:
                held = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual({(r["response"], r["target"]): r["p_native"] for r in held}, expected)
            self.assertEqual(len(held), 20)
            status = {(int(r["response"]), r["target"]): r["pareto_status"] for r in held}
            self.assertEqual({k for k, v in status.items() if v.endswith("_fallback")},
                             {(sparse, "T1"), (4, "T2")})
            # No draw reached these three, and each still has an estimate from its tail.
            beyond = {(1, "T0"), (1, "T1"), (2, "T1")}
            self.assertTrue(beyond <= {k for k, v in status.items() if v == "pareto_extended"})
            for row in held:
                if row["pareto_status"].endswith("_fallback"):
                    self.assertEqual(row["confirmation_draws"], "4999999")
                    self.assertEqual(row["p_value"], row["p_native"])
                    self.assertEqual(row["adaptive_p"], row["confirmation_p"])
                    self.assertLess(float(row["adaptive_p"]), 1e-4)
                elif (int(row["response"]), row["target"]) in beyond:
                    self.assertEqual(float(row["p_native"]), 1e-5)
                    self.assertGreater(float(row["p_value"]), 1e-5)
                    self.assertEqual(row["adaptive_p"], row["p_value"])
                else:
                    self.assertEqual(row["confirmation_draws"], row["draws"])
                    self.assertEqual(row["adaptive_p"], row["p_value"])
        # Fail the final rename after a successful discovery screen.
        root = self.data.root
        for name, env in (("gpu", {}), ("cpu", {"RAPIDGLM_GPU_WORKSPACE_MB": "0"})):
            late = "late_" + name
            (root / (late + ".held.tsv")).mkdir()
            with patch.dict(os.environ, env):
                proc, _, _ = self.data.sceptre_run(late, cfg, **settings)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(late + ".held.tsv", proc.stderr)
            self.assertEqual((root / (late + ".tsv")).read_bytes(),
                             (root / (name + ".tsv")).read_bytes())
            for suffix in (".tsv.tmp", ".run.json"):
                self.assertFalse((root / (late + suffix)).exists())
        # Invalid plans must fail before even opening a malformed fold table.
        for change, message in [(dict(seed=43), "invalid plan"),
                                (dict(block_cache=str(root / "gpu.blocks")), "empty block_cache")]:
            bad = dict(settings, pareto_folds=panel, **change)
            proc, _, _ = self.data.sceptre_run("preflight", cfg, **bad)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(message, proc.stderr)
        for change in (dict(pareto_folds=panel), dict(pareto_holdout=folds), dict(pairs=panel)):
            proc, _, _ = self.data.sceptre_run("bad", cfg, **(settings | change))
            self.assertNotEqual(proc.returncode, 0)

    def test_incompatible(self):
        for changes in (dict(learned_draws=19999), dict(learned_draws=None),
                        dict(learned_draws=-1), dict(learned_draws="199999.5"),
                        dict(pareto_fallback="native"), dict(assignment_kind="fractional")):
            with self.subTest(changes=changes):
                proc, _, _ = self.data.sceptre_run("bad", self.cfg, **self.plan,
                                                    pareto_rule=self.rule(**changes))
                self.assertNotEqual(proc.returncode, 0)
                self.assertFalse((self.data.root / "bad.blocks").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
