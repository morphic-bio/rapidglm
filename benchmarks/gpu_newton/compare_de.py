"""Paired whole-command DE timings with output checks. Run under taskset if needed."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time

PANELS = {"airway": 4, "thyroid32": 10, "thyroid128": 11, "thyroid": 11}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compare(left, right):
    """Check every row and report per-column absolute errors and FDR call changes."""
    with left.open() as a, right.open() as b:
        rows, other = csv.reader(a, delimiter="\t"), csv.reader(b, delimiter="\t")
        names = next(rows)
        if names != next(other):
            raise ValueError("different columns")
        numeric = [i for i, key in enumerate(names)
                   if key not in {"gene", "sample", "status", "dispOutlier", "replaced"}]
        exact = sorted(set(range(len(names))) - set(numeric))
        diff = [0.] * len(names)
        missing = labels = count = 0
        fdr = next((i for i, name in enumerate(names) if name in ("padj", "FDR")), None)
        calls = {str(alpha): dict(cpu=0, cuda=0, changed=0) for alpha in (0.05, 0.1)}
        for x, y in zip(rows, other, strict=True):
            count += 1
            if len(x) != len(names) or len(y) != len(names):
                raise ValueError("incomplete row")
            labels += any(x[i] != y[i] for i in exact)
            for i in numeric:
                if x[i] == y[i]:
                    continue
                if "NA" in (x[i], y[i]) or not all(map(math.isfinite, (float(x[i]), float(y[i])))):
                    missing += 1
                else:
                    diff[i] = max(diff[i], abs(float(x[i]) - float(y[i])))
            if fdr is not None:
                for alpha, result in calls.items():
                    l = x[fdr] != "NA" and float(x[fdr]) <= float(alpha)
                    r = y[fdr] != "NA" and float(y[fdr]) <= float(alpha)
                    result["cpu"] += l
                    result["cuda"] += r
                    result["changed"] += l != r
        if not count:
            raise ValueError("empty output")
        return dict(rows=count, labels_changed=labels, missing_changed=missing,
                    max_abs={names[i]: diff[i] for i in numeric}, calls=calls if fdr else {})


def run(exe, app, mode, prefix, config, threads):
    cfg = prefix.with_suffix(".json")
    cfg.write_text(json.dumps(dict(config, threads=threads, output=str(prefix))))
    env = dict(os.environ, RAPIDGLM_DE="cuda" if mode == "cuda" else "cpu",
               OMP_NUM_THREADS=str(threads), OMP_PROC_BIND="true", OMP_DYNAMIC="false",
               OPENBLAS_NUM_THREADS="1")
    started = time.perf_counter()
    child = subprocess.run([str(exe), app, str(cfg)], env=env, capture_output=True, text=True)
    seconds = time.perf_counter() - started
    if child.returncode:
        raise RuntimeError(child.stderr)
    files = [".tsv", ".samples.tsv" if app == "edger-ql" else ".filter.tsv"]
    return dict(mode=mode, seconds=round(seconds, 6), log=child.stderr.splitlines(),
                hashes={s: sha(prefix.with_suffix(s)) for s in files})


def bench(args, root, app, panel):
    paths = {"responses": args.inputs / panel / "counts.mtx",
             "design": args.inputs / panel / "x.tsv"}
    config = dict(coefficient=PANELS[panel], **{k: str(p.resolve()) for k, p in paths.items()})
    tools = dict(cpu=args.trial, cuda=args.trial)
    if args.original:
        tools["original"] = args.original
    order, runs, previous = list(tools), [], {}
    for k in range(args.repeats):
        # Rotate three-way runs or alternate the two-way comparison.
        pair = {}
        for mode in order:
            result = run(tools[mode], app, mode, root / mode, config, args.threads)
            if previous.setdefault(mode, result["hashes"]) != result["hashes"]:
                raise ValueError(f"nonrepeatable output for {app} {panel} {mode}")
            pair[mode] = result
        if args.original and previous["original"] != previous["cpu"]:
            raise ValueError("threaded CPU output differs from original")
        runs.append(pair)
        order = order[1:] + order[:1]
    checks = {s: compare((root / "cpu").with_suffix(s), (root / "cuda").with_suffix(s))
              for s in previous["cpu"]}
    return dict(app=app, panel=panel, coefficient=config["coefficient"],
                inputs={k: sha(p) for k, p in paths.items()}, runs=runs, checks=checks,
                median_s={m: median(r[m]["seconds"] for r in runs) for m in tools},
                paired_speedup={f"{a}/{b}": median(r[a]["seconds"] / r[b]["seconds"]
                                                for r in runs)
                                for a, b in [("cpu", "cuda"), ("original", "cpu"),
                                             ("original", "cuda")] if a in tools})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("need positive repeats and threads")
    with tempfile.TemporaryDirectory() as tmp:
        for panel in PANELS:
            for app in ("bulk-de", "edger-ql"):
                print(json.dumps(bench(args, Path(tmp), app, panel)), flush=True)


if __name__ == "__main__":
    main()
