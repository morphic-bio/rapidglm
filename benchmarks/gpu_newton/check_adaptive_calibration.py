"""Audit a saved experimental adaptive replay. No model is fitted here.

Run with a panel directory and optionally --replay matching-off for a
replay with the full response batching, or --replay matching for the
same batching with a 499-draw screen. Inputs are ordinary RapidGLM
output prefixes adaptive, million, short and fixed, the training rule
rule.json and the fold replay table control-audit.tsv. The latter has one
row per tested control with p_native, p_value, pareto_status, adaptive_p
and confirmation_draws. Its adaptive_p uses extended counts for failures.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

KEY = ["response", "target"]
FALLBACK = {"fit_fallback", "endpoint_fallback", "probability_fallback"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def adjust(values, m):
    require(len(values) <= m and m > 0, "invalid adjustment family")
    return false_discovery_control(np.r_[values, np.ones(m - len(values))])[:len(values)]


def check(folder, replay):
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
    require((fail | x.pareto_status.isin(["pareto", "central_empirical"])).all(),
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
    out.to_csv(folder / (replay + "-combined.tsv"), sep="\t", index=False)
    summary = dict(replay=replay, tested=m, promoted=len(out), fallback=int(fail.sum()),
                   fixed=int(sum(fixed.adjusted_p <= alpha)), combined=int(sum(out.adjusted_p <= alpha)),
                   dropped=lost, different_fit_p=int(sum(gap != 0)), max_relative=float(gap.max()) if len(gap) else 0.0,
                   controls=len(controls), extended=int(cf.sum()), fixed_controls=nfixed,
                   adaptive_controls=nnew)
    print(json.dumps(summary))
    require(lost == 0 and nnew <= nfixed, "missed discovery or additional control")
    require((gap == 0).all(), "calibrated probabilities differ at full precision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", default="short", choices=("short", "matching", "matching-off"))
    args = parser.parse_args()
    check(args.folder, args.replay)
