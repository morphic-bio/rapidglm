#include "calibration_data.hpp"
#include <boost/test/unit_test.hpp>
#include <rapidglm/rapidglm.hpp>
using namespace rapidglm;

BOOST_AUTO_TEST_CASE(sceptre_recipe_freezes_poisson_coefficients_and_uses_published_score) {
    auto data = rapidglm_test::NullGenerator(Family::negative_binomial, true, 7191).dataset(512);
    FitOptions options;
    options.offset.resize(512);
    options.weights.resize(512);
    for (std::size_t i = 0; i < 512; ++i) {
        options.offset[i] = 0.2 * std::cos(i);
        options.weights[i] = i % 13 == 0 ? 0 : 0.5 + i % 3;
    }
    auto poisson_options = options;
    poisson_options.family = Family::poisson;
    auto poisson = fit(data.design, data.response, poisson_options);
    auto compatibility = fit_sceptre_null(data.design, data.response, options);
    auto direct = fit(data.design, data.response, options);
    BOOST_REQUIRE(compatibility.ok());
    BOOST_REQUIRE(direct.ok());
    BOOST_CHECK(compatibility.method == FitMethod::sceptre_null);
    BOOST_CHECK(direct.method == FitMethod::direct);
    BOOST_TEST(compatibility.coefficients == poisson.coefficients,
               boost::test_tools::per_element());
    BOOST_TEST(compatibility.fitted == poisson.fitted, boost::test_tools::per_element());
    BOOST_TEST(std::abs(compatibility.coefficients[1] - direct.coefficients[1]) > 1e-4);
    BOOST_TEST(compatibility.covariance.rows == 0u);
    BOOST_TEST(std::isnan(compatibility.standard_errors[0]));
    BOOST_TEST(!wald_test(compatibility, 0).valid);
    auto alternative = fit(append_column(data.design, data.assignment), data.response, options);
    BOOST_REQUIRE(alternative.ok());
    BOOST_TEST(!likelihood_ratio(compatibility, alternative).valid);

    for (double multiplier : {0.99, 1.01}) {
        auto neighbor =
            detail::likelihood(data.response, poisson.fitted, options.weights,
                               Family::negative_binomial, compatibility.theta * multiplier);
        BOOST_TEST(compatibility.log_likelihood > neighbor);
    }
    // Independent two-column Schur complement, with the documented raw numerator.
    long double a = 0, b = 0, c = 0, c0 = 0, c1 = 0, u = 0, v = 0;
    std::vector<std::size_t> selected;
    for (std::size_t i = 0; i < 512; ++i) {
        const long double mu = poisson.fitted[i], x = data.design(i, 1), g = data.assignment[i];
        const long double factor = 1 / (1 + mu / compatibility.theta);
        const long double weight = options.weights[i] * mu * factor;
        a += weight;
        b += weight * x;
        c += weight * x * x;
        c0 += weight * g;
        c1 += weight * x * g;
        u += options.weights[i] * g * (data.response[i] - mu) * factor;
        v += weight * g;
        if (g)
            selected.push_back(i);
    }
    const long double information =
        v - (c * c0 * c0 - 2 * b * c0 * c1 + a * c1 * c1) / (a * c - b * b);
    const double expected = static_cast<double>(u / std::sqrt(information));
    ScoreWorkspace score(data.design, compatibility);
    BOOST_TEST(!score.project_nuisance);
    BOOST_TEST(!score.test(data.assignment).valid);
    BOOST_TEST(std::abs(score.statistic(data.assignment) - expected) < 1e-12);
    BinaryScoreWorkspace binary(score);
    BOOST_TEST(std::abs(binary.statistic(selected) - expected) < 1e-12);
    score.project_nuisance = true;
    BOOST_TEST(std::abs(score.statistic(data.assignment) - expected) > 1e-4);
    score.project_nuisance = false;
    ResampleOptions ro;
    ro.budgets = {99};
    ro.approximate = false;
    ro.retain_null = true;
    auto baseline = resample(score, data.assignment, permutation_sampler(data.assignment), ro);
    BOOST_REQUIRE(baseline.valid);
    ro.parallel_draws = true;
    for (int threads : {2, 8, 16}) {
        ResampleResult result;
        parallel_for(1, threads, [&](auto) {
            result = resample(score, data.assignment, permutation_sampler(data.assignment), ro);
        });
        BOOST_TEST(result.null_statistics == baseline.null_statistics,
                   boost::test_tools::per_element());
        BOOST_TEST(result.p_value == baseline.p_value);
    }
}

BOOST_AUTO_TEST_CASE(sceptre_recipe_rejects_conflicting_options_and_preserves_boundaries) {
    Matrix x(24, 1, 1);
    Vector zero(24, 0), y(24);
    for (std::size_t i = 0; i < y.size(); ++i)
        y[i] = (i % 5) * 3;
    FitOptions options;
    auto empty = fit_sceptre_null(x, zero, options);
    BOOST_CHECK(empty.status == FitStatus::boundary_response);
    BOOST_TEST(!empty.ok());
    Matrix group(24, 2, 1);
    for (std::size_t i = 0; i < y.size(); ++i) {
        group(i, 1) = i < 12;
        if (i < 12)
            y[i] = 0;
    }
    auto boundary = fit_sceptre_null(group, y, options);
    BOOST_REQUIRE(boundary.has_boundary());
    BOOST_CHECK_THROW(ScoreWorkspace(group, boundary), std::invalid_argument);
    options.retain_observations = false;
    auto compact = fit_sceptre_null(x, y, options);
    BOOST_REQUIRE(compact.ok());
    BOOST_TEST(compact.fitted.empty());
    BOOST_TEST(compact.score_residuals.empty());
    options.family = Family::poisson;
    BOOST_CHECK_THROW(fit_sceptre_null(x, y, options), std::invalid_argument);
    options.family = Family::negative_binomial;
    options.dispersion = Dispersion::fixed;
    BOOST_CHECK_THROW(fit_sceptre_null(x, y, options), std::invalid_argument);
    options.dispersion = Dispersion::ml;
    options.ridge = 0.1;
    BOOST_CHECK_THROW(fit_sceptre_null(x, y, options), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(sceptre_recipe_routes_treatment_and_nt_subsets) {
    auto data = rapidglm_test::NullGenerator(Family::negative_binomial, true, 18219).dataset(192);
    SparseCSC responses{192, 1, {0, 192}, {}, data.response};
    SparseCSC assignments{192, 3, {0}, {}, {}};
    for (std::size_t i = 0; i < 192; ++i)
        responses.row_index.push_back(i);
    for (std::size_t j = 0; j < 3; ++j) {
        for (std::size_t i = j; i < 192; i += 3) {
            assignments.row_index.push_back(i);
            assignments.values.push_back(1);
        }
        assignments.column_ptr.push_back(assignments.values.size());
    }
    std::vector<Guide> guides{{"a", "A", false}, {"b", "B", false}, {"nt", "NT", true}};
    std::vector<Pair> pairs{{0, "A"}, {0, "B"}};
    SceptreOptions options;
    options.cell_qc = false;
    options.min_nonzero = 1;
    options.null_model = FitMethod::sceptre_null;
    options.effect_fits = EffectFits::all;
    options.resampling.budgets = {99};
    options.resampling.approximate = false;
    // The cold fit of each pair's cells, as computed independently below; the
    // default refined start agrees with it to the convergence tolerance.
    options.null_start = NullStart::cold;
    auto baseline = sceptre(data.design, responses, assignments, guides, pairs, {}, options);
    options.null_start = NullStart::refine;
    const auto refined = sceptre(data.design, responses, assignments, guides, pairs, {}, options);
    options.null_start = NullStart::cold;
    BOOST_TEST(refined.null_refined == 2u);
    for (std::size_t i = 0; i < 2; ++i) {
        BOOST_TEST(refined.tests[i].status == baseline.tests[i].status);
        BOOST_TEST(std::abs(refined.tests[i].statistic - baseline.tests[i].statistic) <=
                   1e-9 * (1 + std::abs(baseline.tests[i].statistic)));
        BOOST_TEST(refined.tests[i].p_value == baseline.tests[i].p_value);
    }
    for (std::size_t target = 0; target < 2; ++target) {
        std::vector<std::size_t> cells, selected;
        for (std::size_t i = 0; i < 192; ++i)
            if (i % 3 == target || i % 3 == 2) {
                if (i % 3 == target)
                    selected.push_back(cells.size());
                cells.push_back(i);
            }
        auto x = subset_rows(data.design, cells);
        auto fit = fit_sceptre_null(x, subset(data.response, cells));
        auto score = BinaryScoreWorkspace(ScoreWorkspace(x, fit));
        BOOST_REQUIRE(baseline.tests[target].status == "ok");
        BOOST_TEST(baseline.tests[target].cells == 128u);
        BOOST_TEST(baseline.tests[target].statistic == score.statistic(selected));
    }
    options.threads = 16;
    auto parallel = sceptre(data.design, responses, assignments, guides, pairs, {}, options);
    for (std::size_t i = 0; i < 2; ++i) {
        BOOST_TEST(parallel.tests[i].statistic == baseline.tests[i].statistic);
        BOOST_TEST(parallel.tests[i].p_value == baseline.tests[i].p_value);
        BOOST_TEST(parallel.tests[i].log2fc == baseline.tests[i].log2fc);
    }
}

BOOST_AUTO_TEST_CASE(pareto_tail_fit_and_limits) {
    // Midpoints of equal-probability intervals give a deterministic sample.
    for (double shape : {-.25, 0., .25}) {
        Vector excess;
        for (int i = 0; i < 4000; ++i) {
            const double x = -std::log((i + .5) / 4000);
            excess.push_back(1.4 * (shape == 0 ? x : std::expm1(shape * x) / shape));
        }
        const auto tail = pareto::fit(excess);
        BOOST_REQUIRE(tail);
        BOOST_CHECK_SMALL(tail->shape - shape, .003);
        BOOST_CHECK_SMALL(tail->scale - 1.4, .003);
    }
    BOOST_CHECK(!pareto::fit(Vector(99, 1)));
    BOOST_CHECK(!pareto::fit(Vector(300, 1)));
    BOOST_CHECK_SMALL(pareto::log_survival(4, 0, 2) + 2, 1e-14);
    BOOST_CHECK_SMALL(pareto::log_survival(4, 1e-12, 2) + 2, 1e-11);
    const ParetoRule rule{.95, 2., .1};
    pareto::Model m{ParetoStatus::tail, {-.1, 1., 100}, 4., 0., 2000};
    auto p = m.predict(.003, rule);
    BOOST_CHECK(p.status == ParetoStatus::exponential);
    BOOST_CHECK_SMALL(p.p - .1 * std::exp(-2), 1e-14);
    m.tail.shape = .95;
    BOOST_CHECK_SMALL(m.predict(.003, rule).p - .1 / 3., 1e-14);
    m.tail.shape = -.4;
    m.excess = 20;
    BOOST_CHECK(m.predict(.003, rule).status == ParetoStatus::exponential);
    BOOST_CHECK(m.predict(.003, rule).p > 0 && m.predict(.003, rule).p < 2. / 2001);
    m.tail.shape = -.1;
    m.excess = 2000;
    BOOST_CHECK_EQUAL(m.predict(.003, rule).p, std::numeric_limits<double>::min());
    m.tail.scale = std::numeric_limits<double>::infinity();
    BOOST_CHECK(m.predict(.003, rule).status == ParetoStatus::invalid_probability);
    BOOST_CHECK_EQUAL(m.predict(.003, rule).p, .003);
    BOOST_CHECK_THROW(pareto::validate(ParetoRule{.8, 1., 0.}), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(pareto_adjust_before_predict_and_no_endpoint_reversal) {
    // Both former endpoints (10 and 40) fall in this sweep.
    pareto::Model m{ParetoStatus::tail, {-.1, 1., 100}, 0., 0., 2000};
    const ParetoRule bounded{.95, 2., .05}, unbounded{.95, 2., .2};
    const double floor = 2. / 2001;
    const double join = 40 * (1 - std::pow(floor / .1, .05));
    double previous = 1.;
    for (double x : {0., join - 1e-6, join, join + 1e-6, 9.999, 10., 10.001, 39.999, 40., 40.001,
                     100., 2000., 3000.}) {
        m.excess = x;
        const auto e = m.predict(1e-5, bounded);
        if (x < join - 1e-7)
            BOOST_REQUIRE(e.status == ParetoStatus::tail);
        if (x > join + 1e-7)
            BOOST_REQUIRE(e.status == ParetoStatus::exponential);
        BOOST_CHECK(e.p > 0 && e.p <= previous);
        const double expected = x <= join ? .1 * std::pow(1 - x / 40, 20.)
                                          : floor * std::exp(-(x - join) / (2 - .05 * join));
        BOOST_CHECK_SMALL(e.p - expected, 1e-15);
        previous = e.p;
        const auto g = m.predict(1e-5, unbounded);
        BOOST_REQUIRE(g.status == (x >= 10 ? ParetoStatus::extended : ParetoStatus::tail));
        BOOST_CHECK_CLOSE_FRACTION(g.p, .1 * std::pow(1 + x / 20, -10.), 1e-12);
    }
    // A real, bounded null fit on each side, queried beyond its support.
    Vector null;
    for (int i = 0; i < 20000; ++i) {
        const double u = (i + .5) / 20000;
        const double x = (1 - std::pow(2 * std::min(u, 1 - u), .1)) / .1;
        null.push_back(u < .5 ? -x : x);
    }
    for (double z : {-20., 20.}) {
        auto fit = pareto::model(null, z, .95);
        BOOST_REQUIRE(fit.status == ParetoStatus::tail);
        BOOST_REQUIRE(fit.tail.scale + fit.tail.shape * fit.excess < 0);
        const auto e = fit.predict(.001, bounded), g = fit.predict(.001, unbounded);
        BOOST_REQUIRE(e.status == ParetoStatus::exponential);
        BOOST_REQUIRE(g.status == ParetoStatus::extended);
        BOOST_CHECK(e.p > 0 && e.p < g.p && g.p < .001);
        pareto::Counts count;
        count.add(e);
        count.add(g);
        BOOST_CHECK_EQUAL(count.fitted, 2U);
    }
}

BOOST_AUTO_TEST_CASE(pareto_preserves_a_sequential_p_value) {
    ResampleOptions options;
    options.budgets = {24999};
    options.screen = 0;
    options.early_stop = .002;
    options.retain_null = true;
    detail::NullStages stages(options, 0.);
    // The 25th right-tail draw arrives after 20,000 draws. Both the raw
    // probability and draw count alone would select this pair for a refit.
    std::fill_n(stages.null(), stages.end(), -1.);
    std::fill_n(stages.null() + 20000, 25, 1.);
    BOOST_REQUIRE(stages.next());
    const auto &r = stages.result();
    BOOST_REQUIRE(r.valid && r.sequential_stop && r.draws >= 19999 && r.p_value < .01);
    BOOST_CHECK(!pareto::selected(r));
}

BOOST_AUTO_TEST_CASE(pareto_control_selection_and_fallback) {
    const ParetoRule base{.95, 1., 0.};
    ResampleResult r;
    r.draws = 10000;
    r.valid = true;
    r.p_value = .01;
    BOOST_CHECK(!pareto::selected(r));
    r.draws = 19999;
    BOOST_CHECK(pareto::selected(r));
    r.used_approximation = true;
    BOOST_CHECK(!pareto::selected(r));
    r.draws = 10000;
    r.p_value = .001;
    BOOST_CHECK(pareto::selected(r));
    BOOST_CHECK_THROW(pareto::scores(r), std::invalid_argument);
    r.statistic = 5;
    r.null_statistics.resize(r.draws);
    BOOST_CHECK_THROW(pareto::model(r.null_statistics, r.statistic, 1.), std::invalid_argument);
    r.null_statistics[0] = std::numeric_limits<double>::quiet_NaN();
    BOOST_CHECK(pareto::scores(r).empty());
    r.null_statistics[0] = 0.;
    ParetoCalibration flat({{"a", 0}, {"b", 1}});
    flat.observe("a", r);
    flat.observe("b", r);
    BOOST_CHECK_THROW(flat.rule(), std::invalid_argument);
    auto failed = pareto::model(r.null_statistics, r.statistic, .95).predict(r.p_value, base);
    BOOST_CHECK(failed.status == ParetoStatus::fit_failed);
    BOOST_CHECK_EQUAL(failed.p, r.p_value);
    for (std::size_t i = 0; i < r.draws; ++i) {
        const double u = (i + .5) / r.draws;
        r.null_statistics[i] = u < .5 ? std::log(2 * u) : -std::log(2 * (1 - u));
    }
    auto right = pareto::model(r.null_statistics, r.statistic, .95).predict(r.p_value, base);
    auto left = pareto::model(r.null_statistics, -r.statistic, .95).predict(r.p_value, base);
    BOOST_REQUIRE(fitted_tail(right.status));
    BOOST_CHECK_SMALL(right.p - std::exp(-5.), .0002);
    BOOST_CHECK_SMALL(left.p - right.p, 1e-7);
    auto mid = pareto::model(r.null_statistics, 0, .95).predict(r.p_value, base);
    BOOST_CHECK(mid.status == ParetoStatus::central);
    BOOST_CHECK_EQUAL(mid.p, 1.);
    ParetoCalibration controls({{"a", 0}, {"b", 1}});
    controls.observe("a", r);
    BOOST_CHECK_THROW(controls.rule(), std::invalid_argument);
    r.p_value = .4;
    r.null_statistics.clear();
    controls.observe("b", r);
    const auto g = controls.grid(), omit = pareto::without(g, controls.folds().at(0));
    BOOST_CHECK_EQUAL(g[0].pairs, 2U);
    BOOST_CHECK_EQUAL(g[0].fitted, 1U);
    BOOST_CHECK_EQUAL(g[0].hits[0], 1U);
    BOOST_CHECK_EQUAL(omit[0].pairs, 1U);
    BOOST_CHECK_EQUAL(omit[0].fitted, 0U);
    BOOST_CHECK_EQUAL(omit[0].hits[0], 0U);
    BOOST_CHECK_EQUAL(pareto::best(omit), 0U);
    BOOST_CHECK_NO_THROW(pareto::validate(controls.rule()));
    BOOST_CHECK_EQUAL(controls.rule().learned_draws, r.draws);
    // A second fitted depth makes the rule ineligible for adaptive use.
    r.p_value = .001;
    r.null_statistics.assign(++r.draws, 0.);
    controls.observe("b", r);
    BOOST_CHECK_EQUAL(controls.rule().learned_draws, 0U);
}

BOOST_AUTO_TEST_CASE(sceptre_legacy_draws_match_099) {
    // Independent fixture from sceptre 0.99.0 crt_index_sampler_fast(p, 5498L).
    auto sampler = detail::legacy_sampler({.001, .2, .7, .9, .3});
    const auto &table = *sampler.legacy_draws;
    std::vector<std::size_t> counts(5);
    std::size_t checksum = 0;
    BOOST_REQUIRE_EQUAL(table.count, 5498u);
    for (std::size_t d = 0; d < table.count; ++d) {
        for (auto i = table.offsets[d]; i < table.offsets[d + 1]; ++i) {
            BOOST_REQUIRE_LT(table.cells[i], counts.size());
            if (i > table.offsets[d])
                BOOST_REQUIRE_LT(table.cells[i - 1], table.cells[i]);
            ++counts[table.cells[i]];
            checksum += (d + 1) * (table.cells[i] + 1);
        }
    }
    std::vector<std::size_t> expected{10, 1075, 3859, 4967, 1718};
    BOOST_TEST(counts == expected, boost::test_tools::per_element());
    BOOST_TEST(checksum == 116311295u);
}

BOOST_AUTO_TEST_CASE(sceptre_legacy_screens_then_discards_pilot) {
    SceptreOptions o;
    o.use_legacy();
    auto run = [&](int extreme) {
        detail::NullStages stages(o.resampling, 4);
        std::fill_n(stages.null(), extreme, 5.);
        if (!stages.next()) {
            BOOST_REQUIRE_EQUAL(stages.begin(), 499u);
            BOOST_REQUIRE_EQUAL(stages.end(), 5498u);
            // Constant second sample forces empirical fallback.
            std::fill(stages.null() + stages.begin(), stages.null() + stages.end(), 0.);
            BOOST_REQUIRE(stages.next());
        }
        return stages.result();
    };
    auto pass = run(4), stop = run(5);
    BOOST_TEST(pass.draws == 5498u);
    BOOST_TEST(pass.p_value == 2. / 5000);
    BOOST_TEST(!pass.used_approximation);
    BOOST_TEST(stop.draws == 499u);
    BOOST_TEST(stop.p_value == 12. / 500);
    o.resampling.budgets = {199, 499};
    BOOST_CHECK_THROW(o.use_legacy(), std::invalid_argument);
}

// The device mode has the stages and the tail rule of the replay, and keeps
// the seed of the run: its draws are not the package's.
BOOST_AUTO_TEST_CASE(sceptre_legacy_gpu_keeps_stages_and_the_seed) {
    SceptreOptions replay, device;
    replay.resampling.seed = device.resampling.seed = 77;
    replay.use_legacy();
    device.use_legacy_gpu();
    BOOST_TEST(replay.legacy_replay());
    BOOST_TEST(!replay.legacy_device);
    BOOST_TEST(replay.resampling.seed == legacy::seed);
    BOOST_TEST(!device.legacy_replay());
    BOOST_TEST(device.legacy_device);
    BOOST_TEST(device.resampling.seed == 77u);
    BOOST_CHECK(device.effective_fit_check() == FitCheck::legacy);
    BOOST_TEST(device.resampling.budgets == replay.resampling.budgets,
               boost::test_tools::per_element());
    BOOST_TEST(device.resampling.screen == legacy::screen);
    BOOST_TEST(device.reuse_by_target());
    BOOST_TEST(!SceptreOptions{}.legacy_replay());
}
