"""Validate the matched panel and write timing records for the paper."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import numpy as np
from panel import families, n, p, k

m = Path("measurements")


def hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(native, other):
    assert native.shape == other.shape and np.isfinite(other).all()
    err = np.abs(native - other)
    assert (other[:, p:2*p] > 0).all()
    result = dict(
        max_beta_delta=float(err[:, :p].max()),
        max_se_delta=float(err[:, p:2*p].max()),
        max_size_delta=float(err[:, 2*p].max()),
        max_beta_in_cpu_se=float((err[:, :p]/native[:, p:2*p]).max()),
        max_scaled_error=float((err/(1 + np.abs(native))).max()),
    )
    if native.shape[1] == 2*p+2:
        result["max_abs_loglik_delta"] = float(err[:, -1].max())
        assert result["max_scaled_error"] < 1e-8, result
    return result


def collect(names, model, count, timings, coeff, repeat_count):
    entry = {}
    for name in names:
        paths = sorted(m.glob(f"{model}-{name}-{count}-*.times"))
        assert len(paths) == (1 if name.startswith("cpu") else 3), paths
        runs = []
        for path in paths:
            lines = [line.split() for line in path.read_text().splitlines()]
            reps = 9 if count == 1 else 3
            assert len(lines) == reps+1
            for rep, row in enumerate(lines):
                assert row[:4] == [model, name, str(count), str(rep)] and float(row[4]) > 0
            data = np.loadtxt(path.with_suffix(".txt"), ndmin=2)
            ref = np.tile(coeff, (len(lines), 1))
            runs.append(dict(first_ms=float(lines[0][-1]), warm_ms=[float(r[-1]) for r in lines[1:]],
                             check=check(ref, data), sha256=hash_file(path.with_suffix(".txt"))))
        entry[name] = dict(
            first_ms=statistics.median(r["first_ms"] for r in runs),
            warm_ms=statistics.median(x for r in runs for x in r["warm_ms"]), runs=runs
        )
    if timings:
        for tool in (["glm.nb", "statsmodels"] if model == "nb" else ["glm", "glm.fit", "statsmodels"]):
            t = timings[(model, tool, count)]
            assert sorted(t) == list(range(1, repeat_count+1)), (model, tool, count, t)
            times = [t[key] for key in sorted(t)]
            path = Path(f"{model}-{tool}-{count}.txt")
            fit = np.loadtxt(path, ndmin=2)
            err = check(coeff[:, :-1], fit)
            entry[tool] = dict(warm_ms=statistics.median(times), times=times,
                               check=err, sha256=hash_file(path))
    return entry


def summarize(all_tools):
    inputs = {q: h for h, q in (r.split() for r in Path("input.sha256").read_text().splitlines())}
    assert len(inputs) == 5 and all(hash_file(q) == h for q, h in inputs.items())
    durations = defaultdict(dict)
    if all_tools:
        for prefix in ["R", "python"]:
            for line in Path(prefix + ".times").read_text().splitlines():
                model, tool, count, rep, elapsed = line.split()
                seen = durations[(model, tool, int(count))]
                assert int(rep) not in seen and float(elapsed) > 0
                seen[int(rep)] = float(elapsed)
        assert len(durations) == 22
    panel = {}
    for model in families:
        ref = np.loadtxt(m / f"{model}-cpu-{k}-1.txt")[:k]
        assert np.isfinite(ref).all() and ref.shape == (k, 2*p+2)
        panel[model] = {}
        for count in [1, k]:
            methods = ["cpu", "gpu"]
            if count > 1:
                methods += ["cpu8", "series"]
            if model == "nb":
                methods += ["resident"]
            g = collect(methods, model, count, durations, ref[:count], 9 if count == 1 else 3)
            panel[model][str(count)] = g
            print(model, count, {k:round(v["warm_ms"], 3) for k,v in g.items()},
                  "GPU first",round(g["gpu"]["first_ms"], 3))
    return dict(
        n=n, columns=p, responses=k, input_sha256=inputs, executable_sha256=hash_file("families"),
        source_sha256={f:hash_file(f) for f in ["extra.cu","extra.hpp","families.cpp","reference.R",
                       "reference.py","panel.py","run.sh","build.sh","summarize.py"]},
        results=panel,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-only", action="store_true")
    args = parser.parse_args()
    data = summarize(not args.native_only)
    Path("native.json" if args.native_only else "families.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n")
