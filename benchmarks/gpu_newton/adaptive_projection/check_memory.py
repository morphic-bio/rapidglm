"""Exercise the adaptive benchmark on a small, multi-target input."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def check(binary, config, cap, root):
    source = json.loads(config.read_text())
    source.pop("block_width", None)
    source.pop("resume_blocks", None)
    with open(source["pairs"]) as f:
        targets = {r["target"] for r in csv.DictReader(f, delimiter="\t")
                   if r["kind"] == "discovery"}
    if len(targets) < 2:
        raise ValueError("Use at least two discovery targets")
    env = dict(os.environ, RAPIDGLM_GPU="crt", RAPIDGLM_GPU_CRT_COUNTS="1",
               OPENBLAS_NUM_THREADS="1")
    env.pop("RAPIDGLM_GPU_ALIAS_CACHE_MB", None)
    baseline = None
    for label in ("single", "auto", "capped", "resume"):
        output = root / label
        blocks = root / ("capped.blocks" if label == "resume" else label + ".blocks")
        if label != "resume":
            blocks.mkdir()
        cfg = dict(source, output=str(output), block_cache=str(blocks))
        options = env.copy()
        if label == "single":
            cfg["block_width"] = len(targets)
        elif label == "capped":
            cfg["block_width"] = "auto"
            options["RAPIDGLM_GPU_ALIAS_CACHE_MB"] = str(cap)
        elif label == "resume":
            # Restore the saved width even though the explicit cache limit is now gone.
            cfg["resume_blocks"] = 1
        path = output.with_suffix(".json")
        path.write_text(json.dumps(cfg, indent=2))
        subprocess.run([binary, "sceptre", path], env=options, check=True)
        passes = len(list(blocks.glob("block-*.dat")))
        if (label == "single" and passes != 1) or (label == "capped" and passes < 2):
            raise ValueError("Choose a cache cap that fits at least one table but not all tables")
        with output.with_suffix(".plan.tsv").open() as f:
            plan, = csv.DictReader(f, delimiter="\t")
        for key in ("first_seconds", "first_fits"):
            plan.pop(key)
        record = json.loads(output.with_suffix(".run.json").read_text())
        comparison = {k: record[k] for k in ("family_size", "discovery_rejections",
                                             "calibration_rejections", "power_rejections")}
        comparison["plan"] = plan
        for suffix in (".screen.bin", ".rule.tsv", ".route.tsv", ".million.tsv", ".tsv", ".qq.tsv"):
            comparison[suffix] = hashlib.sha256(output.with_suffix(suffix).read_bytes()).hexdigest()
        # The device counter omits previously completed draws on a resumed run.
        with output.with_suffix(".tsv").open() as f:
            tested = [r for r in csv.DictReader(f, delimiter="\t") if r["status"] == "ok"]
        if not tested or any(r["approximation"] != "0" for r in tested):
            raise RuntimeError("Expected empirical results")
        draws = int(plan["first_draws"]) + sum(int(r["draws"]) for r in tested)
        if label != "resume" and draws != record["gpu_trial"]["crt_draws"]:
            raise RuntimeError("GPU and output draw counts disagree")
        if baseline is None:
            baseline = comparison
        if comparison != baseline:
            raise RuntimeError(f"{label} changed {[k for k in comparison if comparison[k] != baseline[k]]}")
        print(json.dumps(dict(run=label, passes=passes, draws=draws, **comparison)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--cache-mib", type=int, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(args.binary.resolve(), args.config, args.cache_mib, Path(tmp))
