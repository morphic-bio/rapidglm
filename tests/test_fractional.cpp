#include "calibration_data.hpp"
#include <boost/test/unit_test.hpp>
#include <cstring>
#include <rapidglm/rapidglm.hpp>
using namespace rapidglm;

namespace {
struct Fixture {
    static constexpr std::size_t n = 3000;
    Matrix x{n, 2};
    Vector y, probabilities, values;
    std::vector<std::size_t> positions;
    FitResult null;
    Fixture() : y(n), probabilities(n) {
        CounterRng rng(91, 0, 0);
        for (std::size_t i = 0; i < n; ++i) {
            x(i, 0) = 1;
            x(i, 1) = rng.uniform() - 0.5;
            y[i] = static_cast<double>(rng.bounded(6));
            probabilities[i] = 0.01 + 0.04 * (x(i, 1) + 0.5);
            if (rng.uniform() < probabilities[i]) {
                positions.push_back(i);
                values.push_back(i % 3 ? 0.05 + 0.9 * rng.uniform() : 1.0);
            }
        }
        FitOptions o;
        o.family = Family::poisson;
        null = fit(x, y, o);
        BOOST_REQUIRE(null.ok());
    }
    Sampler sampler(const Vector &pool, std::size_t strata) const {
        auto s = crt_sampler(probabilities);
        s.presence =
            std::make_shared<const detail::PresenceValues>(positions, pool, probabilities, strata);
        return s;
    }
};
bool same(const Vector &a, const Vector &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}
} // namespace

BOOST_AUTO_TEST_CASE(fractional_draws_keep_the_cells_and_equal_indicators_at_one) {
    const Fixture f;
    const ResamplingWorkspace w(f.x, f.null);
    const Vector ones(f.values.size(), 1);
    const std::size_t count = 300;
    const auto plain = crt_sampler(f.probabilities);
    const CachedDraws cells(plain, 5, 9, 0, count, f.n);
    Vector reference(count);
    detail::DrawScratch scratch;
    detail::draw_statistics(w.binary, plain, 5, 9, nullptr, 0, count, reference.data(), scratch);
    for (std::size_t strata : {1u, 10u}) {
        const auto unit = f.sampler(ones, strata), soft = f.sampler(f.values, strata);
        const CachedDraws stored_unit(unit, 5, 9, 0, count, f.n), stored(soft, 5, 9, 0, count, f.n);
        BOOST_TEST((stored.cells == cells.cells && stored_unit.cells == cells.cells));
        BOOST_TEST(stored.values.size() == stored.cells.size());
        Vector a(count), b(count), c(count), d(count), split(count), scored(count);
        detail::DrawScratch s;
        detail::draw_statistics(w.binary, unit, 5, 9, nullptr, 0, count, a.data(), s);
        detail::draw_statistics(w.binary, unit, 5, 9, &stored_unit, 0, count, b.data(), s);
        BOOST_TEST(same(a, reference));
        BOOST_TEST(same(b, reference));
        // Fresh, stored, split into batches and the sparse product agree.
        detail::draw_statistics(w.binary, soft, 5, 9, nullptr, 0, count, c.data(), s);
        detail::draw_statistics(w.binary, soft, 5, 9, &stored, 0, count, d.data(), s);
        detail::draw_statistics(w.binary, soft, 5, 9, nullptr, 0, 17, split.data(), s);
        detail::draw_statistics(w.binary, soft, 5, 9, nullptr, 17, count - 17, split.data() + 17,
                                s);
        std::vector<detail::ScoreDraw> list;
        for (std::size_t k = 0; k < count; ++k)
            list.push_back({stored.cells.data() + stored.offsets[k],
                            static_cast<std::uint32_t>(stored.offsets[k + 1] - stored.offsets[k]),
                            &scored[k], stored.values.data() + stored.offsets[k]});
        detail::BatchScoreScratch batch;
        detail::score_draws(w.binary, list.data(), list.size(), batch, 100);
        BOOST_TEST(same(c, d));
        BOOST_TEST(same(c, split));
        BOOST_TEST(same(c, scored));
        BOOST_TEST(!same(c, reference));
        // Against the dense score of the same covariate.
        for (std::size_t k : {std::size_t(0), std::size_t(17), count - 1}) {
            Vector g(f.n, 0);
            for (auto i = stored.offsets[k]; i < stored.offsets[k + 1]; ++i)
                g[stored.cells[i]] = stored.values[i];
            BOOST_CHECK_CLOSE(w.score.statistic(g), c[k], 1e-8);
        }
    }
    Vector g(f.n, 0);
    for (std::size_t k = 0; k < f.positions.size(); ++k)
        g[f.positions[k]] = f.values[k];
    BOOST_CHECK_CLOSE(w.score.statistic(g),
                      detail::observed_statistic_of(w.binary, f.positions, f.values.data()), 1e-8);
}

BOOST_AUTO_TEST_CASE(presence_values_come_from_their_stratum) {
    const Fixture f;
    // Values that name the decile of their own fitted probability.
    Vector sorted;
    for (auto i : f.positions)
        sorted.push_back(f.probabilities[i]);
    std::sort(sorted.begin(), sorted.end());
    const std::size_t m = sorted.size();
    const auto decile = [&](std::size_t i) {
        std::size_t q = 0;
        for (std::size_t k = 1; k < 10; ++k)
            q += f.probabilities[i] >= sorted[k * m / 10];
        return (q + 1) / 10.0;
    };
    Vector values;
    for (auto i : f.positions)
        values.push_back(decile(i));
    const detail::PresenceValues v(f.positions, values, f.probabilities, 10);
    std::vector<std::size_t> every(f.n);
    std::iota(every.begin(), every.end(), 0);
    Vector drawn(f.n);
    v.values(detail::PresenceValues::stream(1, 2), 3, every.data(), every.size(), drawn.data());
    for (std::size_t i = 0; i < f.n; ++i)
        BOOST_TEST(drawn[i] == decile(i));
}

BOOST_AUTO_TEST_CASE(fractional_sceptre_refusals_union_and_pair_qc) {
    const std::size_t n = 200;
    Matrix x(n, 1);
    SparseCSC y, a;
    y.rows = a.rows = n;
    y.cols = 1;
    y.column_ptr = {0};
    for (std::size_t i = 0; i < n; ++i) {
        x(i, 0) = 1;
        y.row_index.push_back(i);
        y.values.push_back(1 + i % 3);
    }
    y.column_ptr.push_back(y.values.size());
    // Two guides of one element in the same 14 cells, each present with 0.5:
    // together 0.75, so sum g = 10.5 passes and one guide's 7 passes exactly.
    a.cols = 2;
    a.column_ptr = {0};
    for (std::size_t j = 0; j < 2; ++j) {
        for (std::size_t i = 0; i < 14; ++i) {
            a.row_index.push_back(i * 13);
            a.values.push_back(0.5);
        }
        a.column_ptr.push_back(a.values.size());
    }
    const std::vector<Guide> guides{{"g1", "e", false}, {"g2", "e", false}};
    const std::vector<Pair> pairs{{0, "e", PairKind::discovery}};
    SceptreOptions o;
    o.high_moi = o.crt = true;
    o.nt_controls = false;
    o.cell_qc = false;
    o.fractional_assignments = true;
    o.null_model = FitMethod::direct;
    o.model.family = Family::poisson;
    o.min_nonzero = 10;
    auto run = [&] { return sceptre(x, y, a, guides, pairs, {}, o).tests[0]; };
    BOOST_TEST(run().status == "ok"); // 10.5 >= 10
    o.min_nonzero = 11;
    BOOST_TEST(run().status == "failed_pair_qc");
    o.integration = Integration::singleton;
    o.min_nonzero = 7;
    BOOST_TEST(run().status == "ok");
    o.min_nonzero = 8;
    BOOST_TEST(run().status == "failed_pair_qc");
    o.min_nonzero = 7;
    for (double bad : {0.0, -0.1, 1.5}) {
        auto saved = a.values[3];
        a.values[3] = bad;
        BOOST_CHECK_THROW(run(), std::invalid_argument);
        a.values[3] = saved;
    }
    o.high_moi = false;
    BOOST_CHECK_THROW(run(), std::invalid_argument);
    o.high_moi = true;
    o.crt = false;
    BOOST_CHECK_THROW(run(), std::invalid_argument);
    o.crt = true;
    o.fractional_assignments = false;
    BOOST_CHECK_THROW(run(), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(pareto_fallback_of_fractions_is_the_counted_p_value) {
    ResampleResult r;
    r.statistic = 40;
    r.p_value = 1e-18; // as a skew-normal tail may give far beyond the draws
    r.valid = r.used_approximation = true;
    r.null_statistics.assign(999, 0.);
    r.draws = r.null_statistics.size();
    r.null_statistics.front() = 41;
    BOOST_TEST(pareto::fallback(r, Side::both, false) == 1e-18);
    BOOST_TEST(pareto::fallback(r, Side::both, true) == 2. * 2 / 1000);
    // A counted p-value is kept as it is.
    r.used_approximation = false;
    BOOST_TEST(pareto::fallback(r, Side::both, true) == 1e-18);
    r.used_approximation = true;
    // Too few exceedances for a tail fit: training counts the replaced value.
    r.draws = 199;
    r.null_statistics.assign(199, 0.);
    for (const bool counted : {false, true}) {
        ParetoCalibration training({{"a", 0}, {"b", 1}});
        training.observe("a", r, counted);
        training.observe("b", r, counted);
        const auto grid = training.grid();
        BOOST_TEST(grid.front().pairs == 2u);
        BOOST_TEST(grid.front().hits[2] == (counted ? 0u : 2u));
    }
}

BOOST_AUTO_TEST_CASE(pareto_policy_all_fallbacks) {
    using namespace rapidglm;
    for (const bool counted : {false, true}) {
        const auto policy = counted ? ParetoFallback::counted : ParetoFallback::native;
        SceptreOptions o;
        o.pareto_fallback = policy;
        o.pareto_rule = ParetoRule{.95, 1., 0., policy};
        for (auto route :
             {ParetoStatus::fit_failed, ParetoStatus::exponential, ParetoStatus::tail}) {
            ResampleResult r;
            r.valid = r.used_approximation = true;
            r.p_value = 1e-18;
            r.draws = 9999;
            r.statistic = 1e100;
            r.null_statistics.resize(r.draws);
            // Constant draws fail the fit and fall back. A bounded tail and one
            // with a very small positive shape give an estimate at any score.
            for (std::size_t i = 0; i < r.draws; ++i) {
                const auto u = (i + .5) / r.draws;
                const auto k = route == ParetoStatus::exponential ? -.25 : .025;
                const auto x = std::expm1(-k * std::log(2 * std::min(u, 1 - u))) / k;
                if (route != ParetoStatus::fit_failed)
                    r.null_statistics[i] = u < .5 ? -x : x;
            }
            const auto model = pareto::model(pareto::scores(r), r.statistic, .95);
            const auto value = model.predict(pareto::fallback(r, Side::both, o.counted_fallback()),
                                             *o.pareto_rule);
            const bool failed = route == ParetoStatus::fit_failed;
            BOOST_REQUIRE(value.status == route);
            BOOST_REQUIRE(pareto::is_fallback(value.status) == failed);
            BOOST_CHECK_EQUAL(value.p, !failed   ? std::numeric_limits<double>::min()
                                       : counted ? 2. / (r.draws + 1)
                                                 : r.p_value);
            ParetoCalibration fit({{"a", 0}, {"b", 1}});
            fit.observe("a", r, o.counted_fallback());
            fit.observe("b", r, o.counted_fallback());
            BOOST_CHECK_EQUAL(fit.grid().front().hits[2], failed && counted ? 0u : 2u);
            BOOST_CHECK_THROW(fit.observe("b", r, !counted), std::invalid_argument);
        }
        o.pareto_rule->fallback = counted ? ParetoFallback::native : ParetoFallback::counted;
        BOOST_CHECK_THROW(o.counted_fallback(), std::invalid_argument);
    }
}
