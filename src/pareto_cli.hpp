#pragma once
#include "tiles.hpp"

namespace rapidglm::cli {

inline std::map<std::string, std::size_t> read_pareto_controls(const std::string &path) {
    const auto table = read_table(path);
    require(!table.empty() && table[0] == std::vector<std::string>({"target", "fold"}),
            "pareto_controls must be a target,fold TSV");
    std::map<std::string, std::size_t> targets;
    for (std::size_t i = 1; i < table.size(); ++i) {
        const auto &row = table[i];
        require(row.size() == 2 && !row[0].empty(), "invalid Pareto control row");
        std::size_t fold = 0;
        auto end = row[1].data() + row[1].size();
        const auto parsed = std::from_chars(row[1].data(), end, fold);
        require(parsed.ec == std::errc() && parsed.ptr == end, "invalid Pareto fold");
        require(targets.emplace(row[0], fold).second, "duplicate Pareto control target");
    }
    return targets;
}

inline ParetoFallback parse_fallback(const Tree &t) {
    require(t.count("pareto_fallback") == 1 && t.get_child("pareto_fallback").empty(),
            "expected a single pareto_fallback value");
    const auto value = t.get<std::string>("pareto_fallback");
    require(value == "native" || value == "counted", "pareto_fallback must be native or counted");
    return value == "counted" ? ParetoFallback::counted : ParetoFallback::native;
}

inline const char *fallback_name(const ParetoRule &rule) {
    return rule.fallback == ParetoFallback::counted ? "counted" : "native";
}

inline ParetoRule read_pareto_rule(const std::string &path) {
    Tree t;
    auto stream = input(path);
    boost::property_tree::read_json(stream, t);
    for (const char *key : {"schema", "q", "scale_multiplier", "shape_addition", "controls_sha1",
                            "pairs_sha1", "tested"})
        require(t.count(key) == 1 && t.get_child(key).empty(),
                "invalid or missing field in frozen Pareto rule");
    require(t.get<std::string>("schema") == "rapidglm-pareto-v2" && t.get<long long>("tested") > 0,
            "expected rapidglm-pareto-v2, retrain controls with this version");
    for (const char *key : {"controls_sha1", "pairs_sha1"}) {
        const auto hash = t.get<std::string>(key);
        require(hash.size() == 40 &&
                    hash.find_first_not_of("0123456789abcdef") == std::string::npos,
                "invalid Pareto input hash");
    }
    ParetoRule rule{t.get<double>("q"), t.get<double>("scale_multiplier"),
                    t.get<double>("shape_addition")};
    // A rule without these fields is binary with the native policy.
    rule.fallback = t.count("pareto_fallback") ? parse_fallback(t) : ParetoFallback::native;
    if (t.count("assignment_kind")) {
        require(t.count("assignment_kind") == 1 && t.get_child("assignment_kind").empty(),
                "invalid assignment_kind in frozen rule");
        const auto kind = t.get<std::string>("assignment_kind");
        require(kind == "binary" || kind == "fractional", "invalid assignment_kind in frozen rule");
        rule.fractional_assignments = kind == "fractional";
    }
    if (t.count("learned_draws")) {
        const auto value = t.get<std::string>("learned_draws");
        const auto end = value.data() + value.size();
        const auto parsed = std::from_chars(value.data(), end, rule.learned_draws);
        require(t.count("learned_draws") == 1 && t.get_child("learned_draws").empty() &&
                    parsed.ec == std::errc() && parsed.ptr == end,
                "invalid learned_draws in frozen rule");
    }
    pareto::validate(rule);
    return rule;
}

inline const char *assignment_kind(const ParetoRule &r) {
    return r.fractional_assignments ? "fractional" : "binary";
}

inline void rule_fields(std::ostream &out, const ParetoRule &r) {
    out << std::setprecision(17) << "\"q\":" << r.q
        << ",\"scale_multiplier\":" << r.scale_multiplier
        << ",\"shape_addition\":" << r.shape_addition;
}

inline void write_pareto_rule(const std::string &path, const ParetoCalibration &training,
                              const std::string &controls_hash, const std::string &pairs_hash) {
    const auto winner = training.rule();
    const auto grid = training.grid();
    tiles::write_atomically(path, [&](std::ostream &out) {
        out << "{\n  \"schema\":\"rapidglm-pareto-v2\",\n  ";
        rule_fields(out, winner);
        out << ",\n  \"assignment_kind\":\"" << assignment_kind(winner) << "\"";
        out << ",\n  \"pareto_fallback\":\"" << fallback_name(winner) << "\"";
        out << ",\n  \"learned_draws\":" << winner.learned_draws;
        out << ",\n  \"targets\":" << training.targets().size() << ",\"tested\":" << grid[0].pairs
            << ",\n  \"controls_sha1\":\"" << controls_hash << "\",\"pairs_sha1\":\"" << pairs_hash
            << "\",\n  \"levels\":[0.01,0.001,0.0001],\n  \"grid\":[";
        for (std::size_t i = 0; i < grid.size(); ++i) {
            out << (i ? ",\n    {" : "\n    {");
            rule_fields(out, pareto::candidate(i));
            const auto &count = grid[i];
            out << ",\"loss\":" << count.loss() << ",\"fitted\":" << count.fitted << ",\"hits\":["
                << count.hits[0] << ',' << count.hits[1] << ',' << count.hits[2] << "]}";
        }
        out << "\n  ],\n  \"cross_validation\":[";
        bool first = true;
        for (const auto &entry : training.folds()) {
            const auto train = pareto::without(grid, entry.second);
            const auto idx = pareto::best(train);
            const auto &holdout = entry.second[idx];
            out << (first ? "\n    {" : ",\n    {") << "\"fold\":" << entry.first << ',';
            first = false;
            rule_fields(out, pareto::candidate(idx));
            out << ",\"train_pairs\":" << train[idx].pairs << ",\"held_pairs\":" << holdout.pairs
                << ",\"train_fitted\":" << train[idx].fitted
                << ",\"held_fitted\":" << holdout.fitted << ",\"held_hits\":[" << holdout.hits[0]
                << ',' << holdout.hits[1] << ',' << holdout.hits[2] << ']'
                << ",\"train_loss\":" << train[idx].loss() << ",\"holdout_loss\":" << holdout.loss()
                << "}";
        }
        out << "\n  ]\n}\n";
    });
}

} // namespace rapidglm::cli
