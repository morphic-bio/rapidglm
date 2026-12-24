#pragma once
#include "adaptive_recount.hpp"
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

    std::vector<PairResult> fixed;
    std::size_t excluded = 0;

    // Validate the entire frozen panel before allocating any discovery blocks.
    void prepare(const Matrix &design, const CountMatrix &counts, const SparseCSC &assignments,
                 const std::vector<Guide> &guides, const CellQC &qc, SceptreOptions o,
                 std::uint64_t confirmation_seed) {
        o.effect_fits = EffectFits::none;
        o.resampling.seed = confirmation_seed;
        o.resampling.confirm = 0;
        o.resampling.budgets = {499, gpu_trial::calibration_draws};
        o.resampling.screen = .02;
        for (const auto &entry : folds) {
            const auto &fold = entry.second;
            o.pareto_rule = fold.rule;
            const auto block = sceptre(design, counts, assignments, guides, fold.pairs, qc, o);
            const auto before = fixed.size();
            for (const auto &r : block.tests) {
                if (!t3::fitted_control(r)) {
                    ++excluded;
                    continue;
                }
                fixed.push_back(r);
            }
            require(fixed.size() - before == fold.held, "held-out fold differs from training QC");
        }
        if (excluded)
            std::cerr << "Excluded " << excluded << " held-out controls without P values\n";
    }

    void check(const std::string &prefix, const Matrix &design, const CountMatrix &counts,
               const SparseCSC &assignments, const std::vector<Guide> &guides, const CellQC &qc,
               SceptreOptions o, const t3::Depths &depths, std::uint64_t confirmation_seed) const {
        const auto pilot_seed = o.resampling.seed;
        const auto [fixed_q, p, q, draws] =
            t3::recount_controls(design, counts, assignments, guides, qc, o, depths, pilot_seed,
                                 confirmation_seed, fixed);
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
