"""End-to-end checks for the standalone DE trial. Requires Python 3.10+ and CUDA."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "gpu_newton"))
from compare_de import compare, run

EXE = Path(sys.argv.pop(1)).resolve()


class DifferentialExpression(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.design = self.root / "x.tsv"
        self.counts = self.root / "counts.mtx"

    def panel(self, samples):
        rng = random.Random(615)
        self.design.write_text("".join(f"1\t{i % 2}\t{i // 2 % 2}\n" for i in range(samples)))
        entries = []
        for j in range(512):
            for i in range(samples):
                # Include ties, proportional counts, missing sparse entries,
                # an all-zero gene and a large count on a single replicate.
                if j == 0:
                    v = 0
                elif j < 100:
                    v = (1 + j % 6) * (10 + i % 3)
                else:
                    scale = (1 + j % 25) * (1 + (j % 4 == 1) * (i % 2))
                    v = int(rng.gammavariate(7, scale))
                    if j % 23 == 0 and i % 3 == 0:
                        v = 0
                if j == 200 and not i:
                    v = 50000
                if v:
                    entries.append(f"{j+1} {i+1} {v}\n")
        self.counts.write_text("%%MatrixMarket matrix coordinate integer general\n"
                               f"512 {samples} {len(entries)}\n" + "".join(entries))
        return dict(responses=str(self.counts), design=str(self.design), coefficient=1)

    def test_two_pass_dispersion_and_tied_tmm(self):
        for samples in (16, 259):
            cfg = self.panel(samples)
            for app in ("bulk-de", "edger-ql"):
                with self.subTest(samples=samples, app=app):
                    run(EXE, app, "cpu", self.root / "cpu", cfg, 2)
                    gpu = run(EXE, app, "cuda", self.root / "cuda", cfg, 2)
                    counters = [line for line in gpu["log"] if " retries " in line]
                    self.assertEqual(len(counters), 2 if app == "bulk-de" else 1)
                    for line in counters:
                        retries, total = map(int, line.split()[-1].split("/"))
                        self.assertLess(retries, total // 2)
                    if app == "edger-ql":
                        for suffix in gpu["hashes"]:
                            self.assertEqual((self.root / ("cpu" + suffix)).read_bytes(),
                                             (self.root / ("cuda" + suffix)).read_bytes())
                    for suffix in gpu["hashes"]:
                        diff = compare(self.root / ("cpu" + suffix), self.root / ("cuda" + suffix))
                        self.assertEqual(diff["labels_changed"] + diff["missing_changed"], 0)
                        for result in diff["calls"].values():
                            self.assertEqual(result["changed"], 0)
                        error = diff["max_abs"]
                        if suffix == ".samples.tsv":
                            self.assertLess(error["norm_factor"], 1e-12)
                        elif suffix == ".tsv":
                            for field in ("pvalue", "padj", "log2FoldChange", "dispGeneEst",
                                          "dispMAP", "PValue", "FDR", "logFC"):
                                if field in error:
                                    self.assertLess(error[field], 1e-6, field)

    def test_ineligible_design(self):
        cfg = self.panel(16)
        self.design.write_text(self.design.read_text().replace("1\t1\t", "1\t0.5\t"))
        path = self.root / "bad.json"
        path.write_text(json.dumps(dict(cfg, output=str(self.root / "bad"))))
        result = subprocess.run([EXE, "bulk-de", path], capture_output=True, text=True, timeout=15,
                                env=dict(os.environ, RAPIDGLM_DE="cuda", OPENBLAS_NUM_THREADS="1"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("binary design", result.stderr)


if __name__ == "__main__":
    unittest.main()
