#pragma once
#include "gpu_adaptive.hpp"

namespace t3 {
// A frozen held-out family uses the same depths as discovery. Keep the
// original results for auditing and repeat only the counted fallbacks.
// Match the finite training family. A failed model has no P value, while
// a failed tail fit still has a valid counted P and must be recounted.
inline bool fitted_control(const PairResult &r) {
    if (r.status != "ok") {
        require(std::isnan(r.native_p) && std::isnan(r.p_value) && r.status != "not_run",
                "inconsistent held-out control failure");
        return false;
    }
    require(std::isfinite(r.native_p) && std::isfinite(r.p_value),
            "missing P value for fitted held-out control");
    return true;
}

struct HeldOut {
    Vector fixed_q, p, q;
    std::vector<std::size_t> draws;
};

inline HeldOut recount_controls(const Matrix &design, const CountMatrix &counts,
                                const SparseCSC &assignments, const std::vector<Guide> &guides,
                                const CellQC &qc, SceptreOptions o, const Depths &depths,
                                std::uint64_t pilot_seed, std::uint64_t confirmation_seed,
                                const std::vector<PairResult> &fixed) {
    require(pilot_seed != confirmation_seed && depths.pilot && depths.easy && depths.hard,
            "invalid adaptive recount plan");
    o.effect_fits = EffectFits::none;
    o.resampling.confirm = 0;
    Vector p;
    std::vector<std::size_t> failed, draws;
    for (const auto &r : fixed) {
        require(r.status == "ok" && std::isfinite(r.p_value) && std::isfinite(r.native_p),
                "failed held-out control test");
        if (pareto::is_fallback(r.pareto_status))
            failed.push_back(p.size());
        p.push_back(r.p_value);
        draws.push_back(r.draws);
    }
    auto fixed_q = adjust_pvalues(p);
    o.pareto_rule.reset();
    o.pareto_fallback.reset();
    o.resampling.screen = 0;
    auto recount = [&](const std::vector<std::size_t> &ids, std::uint64_t seed,
                       std::size_t budget) {
        std::vector<Pair> pairs;
        for (auto i : ids)
            pairs.push_back({fixed[i].response, fixed[i].target, fixed[i].kind});
        o.resampling.seed = seed;
        o.resampling.budgets = {budget};
        const auto run = sceptre(design, counts, assignments, guides, pairs, qc, o);
        require(run.tests.size() == ids.size(), "incomplete control recount");
        Vector result;
        for (const auto &r : run.tests) {
            const auto &pair = pairs[result.size()];
            require(r.response == pair.response && r.target == pair.target && r.kind == pair.kind &&
                        r.status == "ok" && r.draws == budget && !r.approximation &&
                        std::isfinite(r.p_value),
                    "invalid held-out control recount");
            result.push_back(r.p_value);
        }
        return result;
    };
    // No failed control is screened out. A fresh pilot may choose its
    // depth, never its eligibility. Confirmation reuses draw IDs from 0.
    std::map<std::size_t, std::vector<std::size_t>> groups;
    if (!failed.empty() && depths.easy != depths.hard) {
        const auto pilot = recount(failed, pilot_seed, depths.pilot);
        for (std::size_t j = 0; j < failed.size(); ++j) {
            const auto rare = std::size_t(std::llround(pilot[j] * (depths.pilot + 1) / 2)) - 1;
            groups[rare <= depths.easy_limit ? depths.easy : depths.hard].push_back(failed[j]);
        }
    } else if (!failed.empty())
        groups[depths.hard] = failed;
    for (const auto &[budget, ids] : groups) {
        const auto full = recount(ids, confirmation_seed, budget);
        for (std::size_t j = 0; j < ids.size(); ++j) {
            p[ids[j]] = full[j];
            draws[ids[j]] = budget;
        }
    }
    auto q = adjust_pvalues(p);
    return {std::move(fixed_q), std::move(p), std::move(q), std::move(draws)};
}
} // namespace t3
