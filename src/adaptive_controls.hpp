#pragma once
#include "gpu_adaptive.hpp"
#include "pareto_cli.hpp"

namespace rapidglm::cli {

// The discovery rule used every fold. Reuse only its leave-one-fold-out
// settings here and keep a separate BH family for the pooled held-out tests.
struct AdaptiveControls {
    struct Fold {
        ParetoRule rule;
        std::size_t held;
        std::vector<Pair> pairs;
    };
    std::map<std::string, std::size_t> targets;
    std::map<std::size_t, Fold> folds;

    AdaptiveControls(const Tree &config, const std::map<std::string, std::string> &hashes,
                     std::size_t responses) {
        const auto panel = config.get<std::string>("pareto_holdout");
        const auto mapping = config.get<std::string>("pareto_folds");
        Tree rule;
        auto stream = input(config.get<std::string>("pareto_rule"));
        boost::property_tree::read_json(stream, rule);
        require(hashes.at(panel) == rule.get<std::string>("pairs_sha1") &&
                    hashes.at(mapping) == rule.get<std::string>("controls_sha1"),
                "held-out pairs and folds must match the training inputs");
        targets = read_pareto_controls(mapping);
        const auto tested = rule.get<std::size_t>("tested");
        std::size_t total = 0;
        for (const auto &child : rule.get_child("cross_validation")) {
            const auto &row = child.second;
            const auto id = row.get<std::size_t>("fold");
            const auto held = row.get<std::size_t>("held_pairs");
            ParetoRule fit{row.get<double>("q"),
                           row.get<double>("scale_multiplier"),
                           row.get<double>("shape_addition"),
                           ParetoFallback::counted,
                           false,
                           gpu_trial::calibration_draws};
            pareto::validate(fit);
            require(child.first.empty() && held && held <= tested - total &&
                        row.get<std::size_t>("train_pairs") == tested - held &&
                        folds.emplace(id, Fold{fit, held, {}}).second,
                    "invalid held-out Pareto fold");
            total += held;
        }
        require(folds.size() >= 2 && total == tested, "incomplete held-out Pareto folds");
        const auto table = read_table(panel);
        require(!table.empty() &&
                    table.front() == std::vector<std::string>({"response", "target", "kind"}),
                "invalid held-out pair header");
        for (std::size_t i = 1; i < table.size(); ++i) {
            const auto &r = table[i];
            require(r.size() == 3 && targets.count(r[1]) &&
                        (r[2] == "discovery" || r[2] == "negative"),
                    "invalid held-out pair");
            const auto index = number(r[0]);
            require(index >= 0 && index < responses && std::floor(index) == index,
                    "invalid held-out response");
            folds.at(targets.at(r[1]))
                .pairs.push_back(
                    {static_cast<std::size_t>(index), r[1],
                     r[2] == "negative" ? PairKind::negative_control : PairKind::discovery});
        }
    }

    void check(const std::string &prefix, const Matrix &design, const CountMatrix &counts,
               const SparseCSC &assignments, const std::vector<Guide> &guides, const CellQC &qc,
               SceptreOptions o, const t3::Depths &depths, std::uint64_t confirmation_seed) const {
        const auto pilot_seed = o.resampling.seed;
        o.effect_fits = EffectFits::none;
        o.resampling.seed = confirmation_seed;
        o.resampling.confirm = 0;
        o.resampling.budgets = {499, gpu_trial::calibration_draws};
        o.resampling.screen = .02;
        std::vector<PairResult> fixed;
        Vector p;
        std::vector<std::size_t> failed, draws;
        for (const auto &entry : folds) {
            const auto &fold = entry.second;
            o.pareto_rule = fold.rule;
            const auto block = sceptre(design, counts, assignments, guides, fold.pairs, qc, o);
            const auto before = fixed.size();
            for (const auto &r : block.tests) {
                if (r.status == "failed_pair_qc")
                    continue;
                require(r.status == "ok" && std::isfinite(r.p_value) && std::isfinite(r.native_p),
                        "failed held-out control test");
                if (pareto::is_fallback(r.pareto_status))
                    failed.push_back(fixed.size());
                fixed.push_back(r);
                p.push_back(r.p_value);
                draws.push_back(r.draws);
            }
            require(fixed.size() - before == fold.held, "held-out fold differs from training QC");
        }
        const auto fixed_q = adjust_pvalues(p);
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
                require(r.response == pair.response && r.target == pair.target &&
                            r.kind == pair.kind && r.status == "ok" && r.draws == budget &&
                            !r.approximation && std::isfinite(r.p_value),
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
        const auto q = adjust_pvalues(p);
        tiles::write_atomically(prefix + ".held.tsv", [&](std::ostream &out) {
            out << "response\ttarget\tfold\tdraws\tp_native\tpareto_status\tp_value\tfixed_q"
                   "\tconfirmation_draws\tconfirmation_p\tadaptive_p\tadaptive_q\n"
                << std::setprecision(17);
            for (std::size_t i = 0; i < fixed.size(); ++i) {
                const auto &r = fixed[i];
                out << r.response << '\t' << r.target << '\t' << targets.at(r.target) << '\t'
                    << r.draws << '\t' << r.native_p << '\t' << pareto_status(r.pareto_status)
                    << '\t' << r.p_value << '\t' << fixed_q[i] << '\t' << draws[i] << '\t'
                    << (pareto::is_fallback(r.pareto_status) ? p[i] : r.native_p) << '\t' << p[i]
                    << '\t' << q[i] << '\n';
            }
        });
    }
};
} // namespace rapidglm::cli
