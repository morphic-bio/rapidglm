"""Audit a saved experimental adaptive replay. No model is fitted here.

Run with a panel directory and optionally --replay matching-off for a
replay with the full response batching, or --replay matching for the
same batching with a 499-draw screen. Inputs are ordinary RapidGLM
output prefixes adaptive, million, short and fixed, the training rule
rule.json and the fold replay table control-audit.tsv. The latter has one
row per tested control with p_native, p_value, pareto_status, adaptive_p
and confirmation_draws. Its adaptive_p uses extended counts for failures.
Use --integrated PREFIX to compare an adaptive CLI run with this replay
without writing into the reference directory. Include both held-out
inputs in the run to compare the pooled control table as well.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

KEY = ["response", "target"]
FALLBACK = {"fit_fallback", "probability_fallback"}
FITTED = ["pareto", "pareto_extended", "exponential", "central_empirical"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def adjust(values, m):
    require(len(values) <= m and m > 0, "invalid adjustment family")
    return false_discovery_control(np.r_[values, np.ones(m - len(values))])[:len(values)]


def compare_integrated(folder, prefix, reference, controls, alpha, m):
    def read(suffix):
        return pd.read_table(str(prefix) + suffix, float_precision="round_trip")

    def compare(actual, expected, exact, numeric):
        for col in KEY + exact:
            require(actual[col].equals(expected[col]), "changed " + col)
        for col in numeric:
            require(np.allclose(actual[col], expected[col], rtol=1e-5, atol=0),
                    "outside GPU tolerance for " + col)
        for col in ("adjusted_p", "fixed_q", "adaptive_q"):
            if col in numeric:
                require((actual[col] <= alpha).equals(expected[col] <= alpha),
                        "changed BH decision for " + col)

    run = json.loads(Path(str(prefix) + ".run.json").read_text())
    old = json.loads((folder / "adaptive.run.json").read_text())
    for key in ("seed", "confirmation_seed", "stream_keys", "family_size", "retained_cells"):
        require(run[key] == old[key], "changed " + key)
    for key in ("prior_m", "prior_r", "alpha"):
        require(run["parameters"][key] == old["parameters"][key], "changed " + key)
    for path, checksum in old["input_sha1"].items():
        if path != old["config_path"]:
            require(run["input_sha1"].get(path) == checksum, "changed input " + path)
    dtype = [("draws", "u4"), ("rare", "u4"), ("statistic", "f8")]
    previous = np.fromfile(folder / "adaptive.screen.bin", dtype=dtype)
    current = np.fromfile(str(prefix) + ".screen.bin", dtype=dtype)
    for col in ("draws", "rare"):
        require(np.array_equal(previous[col], current[col]), "changed pilot " + col)
    for suffix in ("million.tsv", "failed.tsv", "rule.tsv"):
        require(Path(str(prefix) + "." + suffix).read_bytes() ==
                (folder / ("adaptive." + suffix)).read_bytes(), "changed " + suffix)
    routes = pd.read_table(folder / "adaptive.route.tsv", float_precision="round_trip")
    compare(read(".route.tsv"), routes, ["index", "rare", "budget"], [])
    actual = read(".tsv")
    compare(actual, reference, ["draws", "pareto_status", "p_native"], ["p_value", "adjusted_p"])
    fallback = actual.pareto_status.isin(FALLBACK)
    require(actual.loc[fallback, "p_value"].equals(actual.loc[fallback, "p_native"]),
            "uncounted candidate fallback")
    require(np.allclose(adjust(actual.p_value, m), actual.adjusted_p, rtol=1e-5, atol=0),
            "wrong discovery adjustment")
    if "pareto_holdout" in run["parameters"]:
        held = read(".held.tsv")
        compare(held, controls, ["fold", "draws", "p_native", "pareto_status",
                                 "confirmation_draws", "confirmation_p"],
                ["p_value", "fixed_q", "adaptive_p", "adaptive_q"])
        fallback = held.pareto_status.isin(FALLBACK)
        require(held.loc[fallback, "adaptive_p"].equals(held.loc[fallback, "confirmation_p"]),
                "uncounted control fallback")
    print("Verified integrated", run["gpu_trial"]["mode"], "run", prefix)


def check(folder, replay, integrated=None):
    def table(name):
        return pd.read_table(folder / (name + ".tsv"), float_precision="round_trip")

    def record(name):
        return json.loads((folder / (name + ".json")).read_text())

    plan = record("adaptive.run")
    fixed_record = record("fixed.run")
    seed, m = plan["confirmation_seed"], plan["family_size"]["discovery"]
    alpha = plan["parameters"]["alpha"]
    rule = record("rule")
    require(rule.get("learned_draws") == 199999 and rule.get("pareto_fallback") == "counted"
            and rule.get("assignment_kind") == "binary", "wrong training depth, assignment or fallback")
    training = record("train.run")
    require(training["budgets"] == [499, 199999] and training["screen"] == 0.02
            and training["seed"] == seed and training["gpu_direct"], "unexpected training protocol")
    require(plan["seed"] != seed, "pilot and confirmation seeds coincide")
    replay_depth = [499, 199999] if replay == "matching" else [199999]
    for name, depth in (("million", [999999]), (replay, replay_depth), ("fixed", [499, 199999])):
        r = record(name + ".run")
        require(r["seed"] == seed and r["budgets"] == depth and r["gpu_direct"]
                and r["crt_draw_used"] == plan["crt_draw_used"] and r["stream_keys"] == "identity"
                and r["screen"] == (0.02 if len(depth) == 2 else 0), "inconsistent streams or depth")
        for field in ("design", "assignments", "guides", "responses", "response_ids"):
            path = plan["parameters"][field]
            require(r["input_sha1"][path] == plan["input_sha1"][path], "input changed")
        if name != "million":
            require(r["input_sha1"][r["parameters"]["pareto_rule"]] ==
                    fixed_record["input_sha1"][fixed_record["parameters"]["pareto_rule"]],
                    "rule changed")

    routes = table("adaptive.route")
    million = table("million")
    baseline = table("adaptive.million")
    a = table("adaptive")
    require(table("pairs").iloc[routes["index"]][KEY].reset_index(drop=True).equals(routes[KEY]),
            "candidate indices differ from the original pair list")
    require(routes[KEY].equals(million[KEY]) and routes[KEY].equals(a[KEY])
            and routes.budget.equals(a.draws), "candidate order or budget changed")
    require(np.array_equal(baseline["index"], np.arange(len(routes)))
            and million.draws.eq(999999).all()
            and np.array_equal(million.p_value, 2 * (baseline.rare + 1) / 1000000),
            "999999-draw checkpoint failed")
    fixed = table("fixed")
    require(m == fixed_record["family_size"]["discovery"]
            == sum(fixed.status != "failed_pair_qc"), "QC denominator changed")
    failed = table("adaptive.failed")
    require(set(map(tuple, failed[KEY].values)) ==
            set(map(tuple, fixed.loc[~fixed.status.str.startswith("ok"), KEY].values)),
            "different QC or fit failures")
    x = routes[KEY].merge(table(replay), on=KEY, validate="1:1")
    f = routes[KEY].merge(fixed, on=KEY, validate="1:1")
    require(len(x) == len(f) == len(routes) and x.draws.eq(199999).all()
            and f.draws.equals(x.draws) and x.p_native.equals(f.p_native)
            and x.pareto_status.equals(f.pareto_status), "confirmation prefix disagreement")
    fail = x.pareto_status.isin(FALLBACK)
    require((fail | x.pareto_status.isin(FITTED)).all(),
            "unclassified fit")
    out = routes[KEY].assign(draws=a.draws, p_native=a.p_value, pareto_status=x.pareto_status,
                             prefix_native=x.p_native, prefix_p=x.p_value,
                             fixed_p=f.p_value, fixed_q=f.adjusted_p)
    out["p_value"] = x.p_value.where(~fail, a.p_value)
    out["adjusted_p"] = adjust(out.p_value, m)
    out["relative_gap"] = (x.p_value / f.p_value - 1).abs()
    dropped = fixed.loc[fixed.adjusted_p <= alpha, KEY].merge(routes[KEY], how="left", indicator=True)
    lost = int((dropped["_merge"] == "left_only").sum())
    controls = table("control-audit")
    cf = controls.pareto_status.isin(FALLBACK)
    budgets = table("adaptive.plan").iloc[0]
    require(controls.loc[cf, "confirmation_draws"].isin([budgets.easy, budgets.hard]).all()
            and controls.loc[cf, "adaptive_p"].equals(controls.loc[cf, "confirmation_p"]),
            "failed controls did not receive confirmation counts")
    require(len(controls) == rule["tested"] and not controls.duplicated(KEY).any()
            and (controls.loc[cf, "confirmation_draws"] >= 999999).all()
            and controls.loc[~cf, "p_value"].equals(controls.loc[~cf, "adaptive_p"]),
            "incomplete control replay")
    nfixed = int(sum(adjust(controls.p_value, len(controls)) <= alpha))
    nnew = int(sum(adjust(controls.adaptive_p, len(controls)) <= alpha))
    gap = out.loc[~fail, "relative_gap"]
    if integrated is None:
        out.to_csv(folder / (replay + "-combined.tsv"), sep="\t", index=False)
    summary = dict(replay=replay, tested=m, promoted=len(out), fallback=int(fail.sum()),
                   fixed=int(sum(fixed.adjusted_p <= alpha)), combined=int(sum(out.adjusted_p <= alpha)),
                   dropped=lost, different_fit_p=int(sum(gap != 0)), max_relative=float(gap.max()) if len(gap) else 0.0,
                   controls=len(controls), extended=int(cf.sum()), fixed_controls=nfixed,
                   adaptive_controls=nnew)
    print(json.dumps(summary))
    require(lost == 0 and nnew <= nfixed, "missed discovery or additional control")
    require((gap <= 1e-5).all(), "calibrated probabilities differ beyond GPU tolerance")
    matched = adjust(f.p_value.where(~fail, a.p_value), m)
    require(np.allclose(out.adjusted_p, matched, rtol=1e-5, atol=0)
            and np.array_equal(out.adjusted_p <= alpha, matched <= alpha),
            "response batching changes an adjusted result")
    if integrated is not None:
        compare_integrated(folder, integrated, out, controls, alpha, m)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", default="short", choices=("short", "matching", "matching-off"))
    parser.add_argument("--integrated", type=Path)
    args = parser.parse_args()
    check(args.folder, args.replay, args.integrated)
