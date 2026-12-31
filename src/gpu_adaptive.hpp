#pragma once
// Independent pilot and confirmation streams for high-MOI empirical CRTs.
#include "crt_memory.hpp"
#include "dynamic_confirmation.hpp"
#include <boost/math/distributions/binomial.hpp>
#include <charconv>
#include <cmath>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <set>
#include <unordered_map>
namespace t3 {
using namespace rapidglm;
// Check before fitting or drawing. Allow at most two thirds of free
// memory for the table cache. Stream one table per worker if necessary.
inline void plan_device(const Matrix &design, SceptreOptions &o) {
    using namespace gpu_trial;
    using Table = rapidglm::detail::AliasTable;
    // Suite callers plan the screen here before selecting a cached module.
    crt_tuning.seven_columns = design.cols == 7;
    if (design.rows > Table::max_cells || design.cols > 7)
        cpu_reason = "kernel_limits";
    else {
        const char *key = "RAPIDGLM_GPU_WORKSPACE_MB";
        const auto limit = cache_limit_bytes(key, std::getenv(key));
        std::size_t free = 0, total = 0;
        const auto rc = cudaMemGetInfo(&free, &total);
        const bool unavailable = rc == cudaErrorNoDevice || rc == cudaErrorInsufficientDriver;
        require(rc == cudaSuccess || rc == cudaErrorMemoryAllocation || unavailable,
                "cannot query free CUDA memory");
        const auto table = Table::counts + Table::slots(design.rows);
        // Leave headroom for the module, kernels and batched fitting.
        const auto reserve = std::size_t(256) << 20;
        const auto usable = std::min(free, limit);
        const auto fits = [&] {
            const auto worker =
                sizeof(double) * (crt_tuning.scores + table + (design.cols + 2) * design.rows + 64);
            return usable > reserve &&
                   (usable - reserve) / 3 / worker >= static_cast<std::size_t>(o.threads);
        };
        if (rc != cudaSuccess || !(fits() || (shrink_batches() && fits())))
            cpu_reason = unavailable ? "no_device" : "insufficient_workspace";
    }
    if (!cpu_reason)
        return;
    std::cerr << "GPU CRT using CPU (" << cpu_reason << ")\n";
    mode = Mode::cpu;
    crt_mode = CrtMode::original;
    o.crt_draw = CrtDraw::alias_philox;
#ifdef RAPIDGLM_GPU_FITS
    fit_mode = FitMode::cpu;
    binomial_assignments = false;
#endif
}
struct Row {
    std::uint32_t response, tid;
};
struct Info {
    std::uint32_t n, rare;
    double statistic;
};
static_assert(sizeof(Info) == 16);
std::size_t odd(double x, std::size_t low, std::size_t high) {
    // Clamp before converting. A small planning threshold can overflow size_t.
    if (x >= high + 1.)
        return high;
    return std::max(low, 2 * std::size_t(std::ceil(x / 2)) - 1);
}
std::size_t threshold(std::size_t n, double p, double risk) {
    // First count whose upper binomial tail is at most risk.
    boost::math::binomial_distribution<double> d(n, p);
    std::size_t lo = 1, hi = n + 1;
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (cdf(complement(d, double(mid - 1))) > risk)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}
struct Depths {
    std::size_t pilot, easy, hard, easy_limit;
    bool prior_exceeded = false;
    double frozen_cutoff = 0.;
    std::size_t initial_calls = 0, uncertain_pairs = 0, uncertain_calls = 0;
};
// The screen stops a pair at a checkpoint once its smaller tail count reaches
// the first count that a pair `margin` times above the planning threshold
// reaches with probability at most `risk`, split evenly over the checkpoints.
struct StopRule {
    double risk = 0.005, margin = 1.5;
    // The tail probability on one side for a two-sided p-value of margin * t.
    double tail(double t) const {
        return std::min(1., margin * t / 2);
    }
};
template <class Config> StopRule stop_rule(const Config &config) {
    StopRule s;
    s.risk = config.template get<double>("stop_risk", s.risk);
    s.margin = config.template get<double>("stop_margin", s.margin);
    require(s.risk > 0 && s.risk <= 0.5, "stop_risk must be above 0 and at most 0.5");
    require(s.margin >= 1 && std::isfinite(s.margin), "stop_margin must be at least 1");
    return s;
}
// Cheap preflight for callers that fit controls before screening. Recheck at
// screen entry and keep the directory creation check at the point of use.
template <class Config>
void validate_plan(const Config &config, const std::string &prefix, const SceptreOptions &o) {
    const auto planning_n = config.template get<std::size_t>("prior_m");
    const auto planning_r = config.template get<std::size_t>("prior_r");
    const auto confirm_seed = config.template get<std::uint64_t>("confirmation_seed");
    require(planning_n <= UINT32_MAX && planning_n >= planning_r && planning_r > 0 && o.alpha > 0 &&
                o.alpha <= 0.5 && o.resampling.seed != confirm_seed,
            "invalid plan");
    stop_rule(config);
    // A defaulted property-tree read would silently accept malformed values.
    if (config.count("deep_confirmation"))
        (void)config.template get<bool>("deep_confirmation");
    auto cache = config.template get<std::string>("block_cache", "");
    if (cache.empty())
        cache = prefix + ".blocks";
    require(!std::filesystem::exists(cache) ||
                (std::filesystem::is_directory(cache) && std::filesystem::is_empty(cache)),
            "adaptive_empirical requires an empty block_cache");
}
template <class Config>
SceptreResult run(const Config &config, const std::string &prefix, const Matrix &design,
                  const CountMatrix &counts, const SparseCSC &assignments,
                  const std::vector<Guide> &guides, const CellQC &qc, SceptreOptions o,
                  std::size_t &excluded, Depths *depths = nullptr,
                  const std::map<std::string, std::size_t> *held_targets = nullptr) {
    using clock = std::chrono::steady_clock;
    auto start = clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(clock::now() - start).count(); };
    require(o.high_moi && !o.reuse_by_target() && o.batch_scoring && o.crt && !o.nt_controls &&
                o.stream_keys == StreamKeys::identity && o.effect_fits == EffectFits::significant &&
                o.resampling.side == Side::both && !o.resampling.approximate &&
                o.family == AdjustmentFamily::tested && !o.bonferroni_adjustment &&
                o.integration == Integration::union_guides &&
                (gpu_trial::cpu_reason || gpu_trial::crt_mode == gpu_trial::CrtMode::fused) &&
                gpu_trial::crt_tuning.counts,
            "adaptive_empirical unsupported configuration");
    require(!o.fractional_assignments && !o.pareto_controls,
            "adaptive_empirical requires binary assignments and a separate training run");
    if (o.pareto_rule)
        require(o.counted_fallback() &&
                    o.pareto_rule->learned_draws == gpu_trial::calibration_draws,
                "adaptive_empirical requires a counted binary rule with learned_draws 199999");
    validate_plan(config, prefix, o);
    const auto planning_n = config.template get<std::size_t>("prior_m");
    const auto planning_r = config.template get<std::size_t>("prior_r");
    const auto confirm_seed = config.template get<std::uint64_t>("confirmation_seed");
    const bool dynamic = config.template get<bool>("dynamic_confirmation", false);
    DynamicOptions opts{};
    if (dynamic) {
        opts.estimate_seed = config.template get<std::uint64_t>("estimation_seed");
        opts.cap = config.count("confirmation_cap")
                       ? config.template get<std::size_t>("confirmation_cap")
                       : 50000000;
        opts.confidence = config.count("confirmation_confidence")
                              ? config.template get<double>("confirmation_confidence")
                              : .999;
        require(opts.estimate_seed != confirm_seed && opts.estimate_seed != o.resampling.seed,
                "pilot, estimation and confirmation seeds must differ");
        require(opts.cap > 0 && opts.cap < INT32_MAX && opts.confidence > 0 && opts.confidence < 1,
                "invalid confirmation cap or confidence");
    }
    const auto t0 = o.alpha * planning_r / planning_n;
    require(t0 > 0, "adaptive planning threshold underflow");
    const auto budget = odd(7 / t0, 199999, 4999999);
    auto &plan = gpu_trial::boundary;
    plan = {};
    plan.stage = gpu_trial::BoundaryPlan::select;
    for (std::size_t n : {31, 127, 499, 2499, 12499, 49999, 199999, 999999})
        if (n < budget)
            plan.checkpoints.push_back(n);
    plan.checkpoints.push_back(budget);
    const auto stop = stop_rule(config);
    const double guard = t0 * stop.margin;
    std::ofstream rules(prefix + ".rule.tsv");
    rules << "n\tcut\n";
    for (auto n : plan.checkpoints) {
        auto k = threshold(n, stop.tail(t0), stop.risk / plan.checkpoints.size());
        rules << n << '\t' << k << '\n';
        plan.min_count.push_back(k);
    }
    rules.close();
    require(bool(rules), "adaptive rule output failed");
    std::vector<std::vector<std::uint32_t>> blocks;
    std::vector<Row> rows;
    rows.reserve(std::min<std::size_t>(planning_n, 1000000));
    std::unordered_map<std::string, std::uint32_t> lookup;
    std::vector<std::string> names;
    std::vector<Pair> controls;
    std::string line;
    std::ifstream list(config.template get<std::string>("pairs"));
    auto read_line = [&] {
        if (!std::getline(list, line))
            return false;
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        return true;
    };
    require(read_line() && line == "response\ttarget\tkind", "bad adaptive_empirical pair header");
    while (read_line()) {
        auto a = line.find('\t'), b = line.find('\t', a + 1);
        require(a != std::string::npos && b != std::string::npos, "bad adaptive_empirical pair");
        std::size_t g = 0;
        const auto parsed = std::from_chars(line.data(), line.data() + a, g);
        require(parsed.ec == std::errc{} && parsed.ptr == line.data() + a && g < counts.cols &&
                    g <= UINT32_MAX && b > a + 1,
                "invalid adaptive response or target");
        auto name = line.substr(a + 1, b - a - 1);
        auto kind = line.substr(b + 1);
        require(!held_targets || !held_targets->count(name),
                "held-out control targets must be separate from adaptive pairs");
        if (kind != "discovery") {
            require(kind == "negative" || kind == "positive", "bad control");
            require(!dynamic, "dynamic confirmation supports discovery pairs only");
            controls.push_back(
                {g, name,
                 kind == "negative" ? PairKind::negative_control : PairKind::positive_control});
            continue;
        }
        auto it = lookup.emplace(name, names.size());
        if (it.second)
            names.push_back(name);
        auto id = it.first->second;
        require(rows.size() < UINT32_MAX, "adaptive_empirical input overflow");
        rows.push_back({std::uint32_t(g), id});
    }
    require(list.eof() && !rows.empty(), "adaptive_empirical incomplete pair input");
    auto checkpoint = config.template get<std::string>("block_cache", "");
    require(!config.template get<std::size_t>("resume_blocks", 0),
            "adaptive_empirical requires a fresh screen");
    if (checkpoint.empty())
        checkpoint = prefix + ".blocks";
    require(
        std::filesystem::create_directory(checkpoint) ||
            (std::filesystem::is_directory(checkpoint) && std::filesystem::is_empty(checkpoint)),
        "adaptive_empirical requires an empty block_cache");
    require(!checkpoint.empty() && std::filesystem::is_directory(checkpoint),
            "block_cache must be an existing directory");
    const auto setting = config.template get<std::string>("block_width", "auto");
    std::size_t width = 0;
    if (setting != "auto") {
        const auto end = setting.data() + setting.size();
        auto number = std::from_chars(setting.data(), end, width);
        require(number.ec == std::errc{} && number.ptr == end && width,
                "block_width expects auto or a positive integer");
    } else if (gpu_trial::cpu_reason) {
        width = names.size();
    } else {
        using Table = rapidglm::detail::AliasTable;
        const auto bytes = sizeof(Table::Word) * (Table::counts + Table::slots(design.rows));
        const char *key = "RAPIDGLM_GPU_ALIAS_CACHE_MB";
        const auto limit = gpu_trial::cache_limit_bytes(key, std::getenv(key));
        std::size_t available, total;
        require(cudaMemGetInfo(&available, &total) == cudaSuccess, "cannot query free CUDA memory");
        // Plan before initializing fit and score workers. The upload checks free space again.
        const auto reserve = std::min<std::size_t>(available / 8, 256u << 20);
        const auto budget_bytes = gpu_trial::cache_budget(available - reserve, limit);
        width = gpu_trial::balanced_width(names.size(), bytes, budget_bytes);
        if (!width)
            width = names.size(); // streaming, including a zero cache limit
        std::cerr << "MEMORY free_bytes " << available << " table_bytes " << bytes
                  << " cache_budget_bytes " << budget_bytes << std::endl;
    }
    // Index the original rows. All blocks feed the same routing and global BH computation.
    blocks.resize(1 + (names.size() - 1) / width);
    for (std::size_t i = 0; i < rows.size(); ++i)
        blocks[rows[i].tid / width].push_back(i);
    std::cerr << "MEMORY block_width " << width << " setting " << setting << std::endl;
    auto pair = [&](std::size_t i) {
        const auto &x = rows.at(i);
        return Pair{x.response, names.at(x.tid), PairKind::discovery};
    };
    std::vector<Info> meta(rows.size());
    std::vector<std::uint32_t> live;
    auto initial = o;
    // Selection and routing always use the original empirical pilot.
    initial.pareto_rule.reset();
    initial.pareto_fallback.reset();
    initial.resampling.screen = 0;
    initial.resampling.budgets = {budget};
    initial.resampling.confirm = 0;
    initial.effect_fits = EffectFits::none;
    std::size_t m = 0, fits = 0, failed = 0, cached = 0, rebuilt = 0;
    std::ofstream failures(prefix + ".failed.tsv");
    failures << "index\tresponse\ttarget\tstatus\n";
    std::uint64_t draws = 0;
    std::cerr << "INIT " << rows.size() << " targets " << names.size() << " blocks "
              << blocks.size() << " t0 " << t0 << " budget " << budget << " seconds " << elapsed()
              << std::endl;
    for (std::size_t j = 0; j < blocks.size(); ++j) {
        const auto &idx = blocks[j];
        const std::string file = checkpoint + "/block-" + std::to_string(j) + ".dat";
        std::vector<Pair> panel;
        panel.reserve(idx.size());
        for (auto i : idx)
            panel.push_back(pair(i));
        auto answer = sceptre(design, counts, assignments, guides, panel, qc, initial);
        fits += answer.null_fits;
        cached += answer.samplers_cached;
        rebuilt += answer.samplers_rebuilt;
        require(answer.tests.size() == idx.size(), "adaptive_empirical incomplete block");
        for (std::size_t l = 0; l < idx.size(); ++l) {
            auto i = idx[l];
            const auto &r = answer.tests[l];
            require(r.target == panel[l].target && r.response == panel[l].response,
                    "adaptive_empirical changed row order");
            if (r.status != "ok") {
                failures << i << '\t' << r.response << '\t' << r.target << '\t' << r.status << '\n';
                if (r.status == "failed_pair_qc")
                    continue;
                // Match ordinary SCEPTRE. Fits that failed after QC stay in
                // the BH family with no p-value and cannot be promoted.
                require(r.status != "not_run" && !std::isfinite(r.p_value),
                        "unexpected adaptive pilot status");
                ++failed;
                ++m;
                continue;
            }
            require(r.draws > 0 && r.draws <= budget && !r.approximation, "invalid pilot");
            auto c = std::lround(r.p_value * (r.draws + 1) / 2) - 1;
            require(c >= 0 && std::abs(r.p_value - 2. * (c + 1) / (r.draws + 1)) < 1e-12,
                    "non-empirical route");
            meta[i] = {std::uint32_t(r.draws), std::uint32_t(c), r.statistic};
            ++m;
            draws += r.draws;
            if (r.draws == budget)
                live.push_back(i);
        }
        std::ofstream out(file + ".partial", std::ios::binary);
        std::uint64_t header[7]{o.resampling.seed, confirm_seed,    budget, width, j,
                                idx.size(),        answer.null_fits};
        out.write(reinterpret_cast<const char *>(header), sizeof(header));
        std::vector<Info> record;
        record.reserve(idx.size());
        for (auto i : idx)
            record.push_back(meta[i]);
        out.write(reinterpret_cast<const char *>(record.data()), record.size() * sizeof(Info));
        out.close();
        require(bool(out), "block write failed");
        std::filesystem::rename(file + ".partial", file);
        std::cerr << "BLOCK " << j + 1 << "/" << blocks.size() << " n " << m << " candidates "
                  << live.size() << " draws " << draws << " elapsed " << elapsed() << std::endl;
    }
    failures.close();
    require(bool(failures), "adaptive failure output failed");
    require(m > failed, "no valid adaptive discovery tests");
    std::ofstream data(prefix + ".screen.bin", std::ios::binary);
    data.write(reinterpret_cast<const char *>(meta.data()), meta.size() * sizeof(Info));
    data.close();
    require(bool(data), "adaptive_empirical screen output failed");
    std::sort(live.begin(), live.end());
    Vector screen;
    for (auto i : live)
        screen.push_back(2. * (meta[i].rare + 1) / (budget + 1));
    const auto adj = adjust_pvalues(screen, false, m);
    std::size_t r = std::count_if(adj.begin(), adj.end(), [&](double x) { return x <= o.alpha; });
    // When the screen cannot resolve a rejection, use only the independent
    // planning estimate to set budgets. This does not assign a significant p.
    const double t = r ? o.alpha * r / m : t0;
    const bool prior_exceeded = t > guard;
    if (prior_exceeded)
        std::cerr << "Warning: adaptive pilot cutoff exceeds " << stop.margin
                  << " times the planned threshold. "
                     "Screening may have lost discoveries. Review prior_r and prior_m.\n";
    // Keep the pilot and the independent confirmation prefix unchanged.
    // A smaller estimated cutoff can still require more than the floor.
    const auto minimum = config.template get<bool>("deep_confirmation", true) ? 4999999 : 999999;
    const auto easy = dynamic ? opts.cap : odd(10 / t, minimum, 4999999);
    const auto hard = dynamic ? opts.cap : odd(40 / t, minimum, 9999999);
    const auto final_cut = threshold(budget, stop.tail(t), stop.risk / plan.checkpoints.size());
    const auto light_max = std::max(0L, long(std::floor(t * (budget + 1) / 8.)) - 1);
    if (depths)
        *depths = {budget, easy, hard, std::size_t(light_max), prior_exceeded};
    std::vector<Pair> selected;
    std::size_t strong = 0;
    std::ofstream routing(prefix + ".route.tsv");
    routing << std::setprecision(17);
    routing << "index\tresponse\ttarget\trare\tbudget\tstatistic\n";
    for (auto i : live) {
        if (meta[i].rare >= final_cut)
            continue;
        const bool clear = meta[i].rare <= std::size_t(light_max);
        selected.push_back(pair(i));
        strong += clear;
        plan.budgets.push_back(clear ? easy : hard);
        routing << i << '\t' << rows[i].response << '\t' << names[rows[i].tid] << '\t'
                << meta[i].rare << '\t' << plan.budgets.back() << '\t' << meta[i].statistic << '\n';
    }
    routing.close();
    require(bool(routing), "adaptive_empirical routing output failed");
    const auto candidates = selected.size();
    std::cerr << "ROUTE m " << m << " r " << r << " t " << t << " clear " << strong << " edge "
              << candidates - strong << " budgets " << easy << " " << hard << " elapsed "
              << elapsed() << std::endl;
    std::ofstream designfile(prefix + ".plan.tsv");
    designfile << "m\tr\tprior\tcutoff\tbudget\tlimit\teasy_limit\teasy\thard\tclear\tedge\tfirst_"
                  "draws\tfirst_seconds\tfirst_fits\n"
               << std::setprecision(17) << m << '\t' << r << '\t' << t0 << '\t' << t << '\t'
               << budget << '\t' << final_cut << '\t' << light_max << '\t' << easy << '\t' << hard
               << '\t' << strong << '\t' << candidates - strong << '\t' << draws << '\t'
               << elapsed() << '\t' << fits << '\n';
    designfile.close();
    require(bool(designfile), "adaptive plan output failed");
    for (const auto &c : controls) {
        selected.push_back(c);
        plan.budgets.push_back(199999);
    }
    std::set<std::size_t> ends{499, 199999, 999999, easy, hard};
    plan.million.assign(candidates, UINT32_MAX);
    plan.checkpoints.assign(ends.begin(), ends.end());
    plan.stage = gpu_trial::BoundaryPlan::confirm;
    if (dynamic) {
        auto estimation = initial;
        estimation.resampling.seed = opts.estimate_seed;
        estimation.resampling.budgets = {opts.initial};
        estimation.family_size[0] = m;
        plan.budgets.assign(candidates, opts.initial);
        plan.checkpoints = {499, 199999, opts.initial};
        auto first = sceptre(design, counts, assignments, guides, selected, qc, estimation);
        require(first.tests.size() == candidates && first.pairs_passing_qc[0] == candidates &&
                    first.family_size[0] == m,
                "estimation family changed");
        std::ofstream file(prefix + ".initial.tsv");
        file << "target\tresponse\tstatistic\trare\tp_value\tadjusted_p\n" << std::setprecision(17);
        for (std::size_t i = 0; i < candidates; ++i) {
            const auto &v = first.tests[i];
            require(v.target == selected[i].target && v.response == selected[i].response &&
                        v.draws == opts.initial && !v.approximation && v.status == "ok" &&
                        plan.million[i] != UINT32_MAX,
                    "invalid initial estimate");
            file << v.target << '\t' << v.response << '\t' << v.statistic << '\t' << plan.million[i]
                 << '\t' << v.p_value << '\t' << v.adjusted_p << '\n';
        }
        file.close();
        require(bool(file), "could not record initial estimates");
        fits += first.null_fits;
        plan.frozen_line = o.alpha * first.discovery_rejections / m;
        if (depths) {
            depths->initial_calls = first.discovery_rejections;
            depths->frozen_cutoff = plan.frozen_line;
        }
        std::cerr << "ESTIMATED " << first.discovery_rejections << " cutoff "
                  << std::setprecision(17) << plan.frozen_line << " elapsed " << elapsed()
                  << std::endl;
        plan.budgets.assign(candidates, hard);
        plan.checkpoints.clear();
        std::ofstream bounds(prefix + ".bounds.tsv");
        bounds << "draws\tpass_max\tfail_min\n";
        for (auto b : exact_looks(plan.frozen_line, opts)) {
            plan.checkpoints.push_back(b.draws);
            plan.pass.push_back(b.pass_max);
            plan.fail.push_back(b.fail_min);
            bounds << b.draws << '\t' << b.pass_max << '\t' << b.fail_min << '\n';
        }
        bounds.close();
        require(bool(bounds), "could not record confirmation bounds");
        plan.trace.assign(candidates, std::vector<int>(plan.checkpoints.size(), -1));
    }
    o.resampling.seed = confirm_seed;
    o.resampling.budgets = {hard};
    o.resampling.screen = 0;
    o.resampling.confirm = 0;
    o.family_size[0] = m;
    auto result = sceptre(design, counts, assignments, guides, selected, qc, o);
    require(result.pairs_passing_qc[0] == candidates && result.tests.size() == selected.size() &&
                result.family_size[0] == m,
            "adaptive_empirical unexpected confirmation QC");
    std::ofstream trace;
    if (dynamic) {
        trace.open(prefix + ".dynamic.tsv");
        trace << "target\tresponse\tstatistic\tdraws\trare\tcall\tuncertain";
        for (auto n : plan.checkpoints)
            trace << "\tk_" << n;
        trace << '\n' << std::setprecision(17);
    }
    for (std::size_t i = 0; i < candidates; ++i) {
        auto &v = result.tests[i];
        if (dynamic) {
            const auto &h = plan.trace[i];
            std::size_t j = 0;
            while (j + 1 < h.size() && h[j + 1] >= 0)
                ++j;
            require(h[j] >= 0 && v.draws == plan.checkpoints[j] && v.target == selected[i].target &&
                        v.response == selected[i].response && !std::isfinite(v.adjusted_p) &&
                        std::abs(v.p_value - std::min(1., 2. * (h[j] + 1.) / (v.draws + 1.))) <
                            1e-12,
                    "dynamic trace mismatch");
            bool uncertain = h[j] > plan.pass[j] && h[j] < plan.fail[j];
            require(!uncertain || v.draws == hard, "premature confirmation stop");
            bool call = v.p_value <= plan.frozen_line;
            if (depths && uncertain) {
                depths->uncertain_pairs++;
                depths->uncertain_calls += call;
            }
            trace << v.target << '\t' << v.response << '\t' << v.statistic << '\t' << v.draws
                  << '\t' << h[j] << '\t' << call << '\t' << uncertain;
            for (auto count : h)
                trace << '\t' << count;
            trace << '\n';
            plan.budgets[i] = v.draws;
        }
        const bool fitted = o.pareto_rule && fitted_tail(v.pareto_status);
        require(v.draws == plan.budgets[i] && v.approximation == fitted &&
                    std::isfinite(v.p_value) && (!o.pareto_rule || std::isfinite(v.native_p)) &&
                    (v.status == "ok" || v.status == "ok_effect_boundary" ||
                     v.status == "ok_effect_fit_failed"),
                "wrong confirmation depth");
    }
    if (dynamic) {
        trace.close();
        require(bool(trace), "could not record dynamic decisions");
    }
    std::ofstream baseline(prefix + ".million.tsv");
    baseline << "index\trare\n";
    for (std::size_t i = 0; i < candidates; ++i) {
        require(plan.million[i] != UINT32_MAX, "missing comparison checkpoint");
        baseline << i << '\t' << plan.million[i] << '\n';
    }
    baseline.close();
    require(bool(baseline), "adaptive_empirical baseline output failed");
    excluded = rows.size() - m + failed;
    result.pairs_listed[0] = rows.size();
    result.pairs_passing_qc[0] = m;
    result.null_fits += fits;
    result.samplers_cached += cached;
    // Both passes rebuild the sampler of a promoted target, so do not add them. The
    // count can be too low by the targets that have control pairs only.
    result.samplers_rebuilt = std::max(result.samplers_rebuilt, rebuilt);
    std::cerr << "FINISH rejections " << result.discovery_rejections << " elapsed " << elapsed()
              << std::endl;
    plan = {};
    return result;
}
} // namespace t3
