#pragma once
#include "resampling.hpp"
#include <boost/math/tools/minima.hpp>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>

namespace rapidglm {

// A dataset's controls select three settings. Thresholds, shape, scale and tail
// masses are always estimated separately from the null scores of each pair.
enum class ParetoFallback { native, counted };
inline constexpr auto default_binary_fallback = ParetoFallback::counted;
struct ParetoRule {
    double q, scale_multiplier, shape_addition;
    ParetoFallback fallback = default_binary_fallback;
    bool fractional_assignments = false;
    std::size_t learned_draws = 0; // Zero for unknown or mixed depths.
};

// Keep the old status numbers stable. Value 4 was the obsolete endpoint fallback.
enum class ParetoStatus {
    native,
    tail,
    central,
    fit_failed,
    invalid_probability = 5,
    exponential,
    extended
};
inline bool fitted_tail(ParetoStatus status) {
    return status == ParetoStatus::tail || status == ParetoStatus::exponential ||
           status == ParetoStatus::extended;
}
inline const char *pareto_status(ParetoStatus status) {
    switch (status) {
    case ParetoStatus::native:
        return "native";
    case ParetoStatus::tail:
        return "pareto";
    case ParetoStatus::central:
        return "central_empirical";
    case ParetoStatus::fit_failed:
        return "fit_fallback";
    case ParetoStatus::extended:
        return "pareto_extended";
    case ParetoStatus::exponential:
        return "exponential";
    case ParetoStatus::invalid_probability:
        return "probability_fallback";
    }
    throw std::invalid_argument("invalid Pareto status");
}

namespace pareto {
inline constexpr std::array<double, 3> quantiles{.95, .975, .99};
inline constexpr std::array<double, 6> scales{1, 1.1, 1.25, 1.5, 2, 3};
inline constexpr std::array<double, 6> additions{0, .025, .05, .1, .2, .4};
inline constexpr std::array<double, 3> levels{.01, .001, .0001};
inline constexpr std::size_t grid_size = quantiles.size() * scales.size() * additions.size();
inline ParetoRule candidate(std::size_t i) {
    return {quantiles.at(i / (scales.size() * additions.size())),
            scales[(i / additions.size()) % scales.size()], additions[i % additions.size()]};
}
inline void validate(const ParetoRule &rule) {
    auto has = [](const auto &values, double x) {
        return std::find(values.begin(), values.end(), x) != values.end();
    };
    require(has(quantiles, rule.q) && has(scales, rule.scale_multiplier) &&
                has(additions, rule.shape_addition),
            "Pareto rule is outside the control calibration grid");
}

// Same inclusion rule during training and application. Keep all other pairs in
// the calibration denominator and in their original multiple-testing families.
inline bool selected(const ResampleResult &r) {
    // A sequential p-value depends on the stopping time. Keep it unchanged.
    return r.valid && !r.sequential_stop &&
           (r.p_value < .01 || (r.draws >= 19999 && !r.used_approximation));
}

struct Tail {
    double shape, scale;
    std::size_t n;
};

inline double log_survival(double excess, double shape, double scale) {
    const double z = excess / scale;
    return shape == 0 ? -z : -std::log1p(shape * z) / shape;
}

// Maximum likelihood on strictly positive exceedances. For each bounded shape
// k, the scale score has a unique zero: mean((1+k)*z/(s+k*z)) = 1.
// Profile out s with safeguarded Newton, then minimize over k. Normalizing
// by the mean excess makes the log-scale bounds independent of the units.
inline std::optional<Tail> fit(Vector excess) {
    if (excess.size() < 100)
        return {};
    double mean = 0;
    for (double x : excess) {
        if (!(x > 0 && std::isfinite(x)))
            return {};
        mean += x;
    }
    mean /= excess.size();
    if (!(mean > 0 && std::isfinite(mean)))
        return {};
    for (double &x : excess)
        x /= mean;
    std::sort(excess.begin(), excess.end());
    const double n = static_cast<double>(excess.size());
    auto scale_for = [&](double k) {
        double lo = std::max(std::exp(-5.), -k * excess.back()), hi = std::exp(5.);
        if (lo >= hi)
            return nan;
        double s = std::clamp(1., lo, hi);
        if (s == lo)
            s = (lo + hi) / 2;
        for (int i = 0; i < 80; ++i) {
            double score = -n, curvature = 0;
            for (double x : excess) {
                const double denom = s + k * x;
                const double term = (1 + k) * x / denom;
                score += term;
                curvature += term / denom;
            }
            if (std::abs(score) < 1e-11 * n)
                break;
            if (score > 0)
                lo = s;
            else
                hi = s;
            if (hi - lo <= 1e-12 * hi)
                return (lo + hi) / 2;
            const double next = s + score / curvature;
            s = (next > lo && next < hi) ? next : (lo + hi) / 2;
        }
        return s;
    };
    auto nll = [&](double k) {
        const double s = scale_for(k);
        if (!std::isfinite(s) || s + k * excess.back() <= 0)
            return 1e100;
        double ll = 0;
        for (double x : excess)
            ll += log_survival(x, k, s);
        return std::log(s) - (1 + k) * ll / n;
    };
    auto optimum = boost::math::tools::brent_find_minima(nll, -.49, 1., 26);
    for (double k : {-.49, 0., 1.}) {
        const double loss = nll(k);
        if (loss < optimum.second)
            optimum = {k, loss};
    }
    const double shape = optimum.first, s = scale_for(shape);
    if (!(s > 0 && std::isfinite(s * mean) && s * mean > 0 && s + shape * excess.back() > 0))
        return {};
    const double limit = std::max(.05, 2 / std::sqrt(n));
    for (std::size_t i = 0; i < excess.size(); ++i) {
        const double cdf = -std::expm1(log_survival(excess[i], shape, s));
        if (!std::isfinite(cdf) || std::max((i + 1) / n - cdf, cdf - i / n) > limit)
            return {};
    }
    return Tail{shape, s * mean, excess.size()};
}

struct Estimate {
    double p;
    ParetoStatus status;
};

// Compact sufficient information for the 36 adjustments at a quantile.
// Both tails have to pass the fit check, even if only one is queried.
struct Model {
    ParetoStatus status = ParetoStatus::fit_failed;
    Tail tail{};
    double excess = 0, central = 0;
    std::size_t n = 0;

    Estimate predict(double native, const ParetoRule &rule) const {
        if (status == ParetoStatus::central)
            return {central, status};
        if (status != ParetoStatus::tail)
            return {native, status};
        // Adjust before considering support. For a bounded fit, continue
        // log survival along its tangent at the resolution of the draws
        // used to fit this tail. The join depends only on the fitted null.
        const double k = std::min(1., tail.shape + rule.shape_addition);
        const double s = tail.scale * rule.scale_multiplier;
        if (!(s > 0 && std::isfinite(s) && std::isfinite(tail.shape) && std::isfinite(k) &&
              std::isfinite(excess) && excess >= 0 && tail.n > 0 && tail.n <= n))
            return {native, ParetoStatus::invalid_probability};
        const double log_mass = std::log(2. * tail.n / n);
        double log_p;
        auto route = k == 0 ? ParetoStatus::exponential : ParetoStatus::tail;
        if (k < 0) {
            const double log_floor = std::log(2. / (n + 1.));
            const double a = k * (log_mass - log_floor);
            const double join = s * (std::expm1(a) / k);
            if (excess >= join) {
                // s + k * join, evaluated without cancellation.
                const double local_scale = s * std::exp(a);
                log_p = log_floor - (excess - join) / local_scale;
                route = ParetoStatus::exponential;
            } else {
                log_p = log_mass + log_survival(excess, k, s);
            }
        } else {
            log_p = log_mass + log_survival(excess, k, s);
        }
        // Mark estimates that the old pre-adjustment support check rejected.
        if (route == ParetoStatus::tail && tail.shape < 0 && excess >= -tail.scale / tail.shape)
            route = ParetoStatus::extended;
        // Even a valid tail can underflow. Keep a positive, round-trippable
        // value instead of reverting to the (much larger) Monte Carlo floor.
        if (std::isnan(log_p))
            return {native, ParetoStatus::invalid_probability};
        const double p = std::max(std::numeric_limits<double>::min(), std::exp(log_p));
        return {std::min(1., p), route};
    }
};

// The p-value a selected pair keeps when its Pareto fit gives none. With
// counted_fallback a skew-normal value is replaced by the counted one of the
// draws at hand: far out, the skew-normal tail can be orders of magnitude
// below what any number of those draws can show.
inline double fallback(const ResampleResult &r, Side side, bool counted_fallback) {
    return counted_fallback && r.used_approximation
               ? empirical_tail(r.null_statistics, r.statistic, side)
               : r.p_value;
}
inline bool is_fallback(ParetoStatus status) {
    return status == ParetoStatus::fit_failed || status == ParetoStatus::invalid_probability;
}
inline Vector scores(const ResampleResult &r, std::size_t depth) {
    require(depth && depth <= r.draws && r.null_statistics.size() == depth,
            "missing Pareto null scores");
    auto a = r.null_statistics;
    if (!std::all_of(a.begin(), a.end(), [](double x) { return std::isfinite(x); }))
        return {};
    std::sort(a.begin(), a.end());
    return a;
}
inline Vector scores(const ResampleResult &r) {
    return scores(r, r.draws);
}
inline Model model(const Vector &a, double observed, double q) {
    require(q > .5 && q < 1, "invalid Pareto tail quantile");
    if (a.size() < 200 || !std::isfinite(observed))
        return {};
    auto quantile = [&](double p) {
        const double at = (a.size() - 1) * p;
        const auto i = static_cast<std::size_t>(at);
        if (i + 1 == a.size())
            return a.back();
        return a[i] + (at - i) * (a[i + 1] - a[i]);
    };
    const double lo = quantile(1 - q), hi = quantile(q);
    Vector left, right;
    for (auto i = a.begin(); i != a.end() && *i < lo; ++i)
        left.push_back(lo - *i);
    for (auto i = a.rbegin(); i != a.rend() && *i > hi; ++i)
        right.push_back(*i - hi);
    if (left.size() < 100 || right.size() < 100)
        return {};
    auto l = fit(std::move(left)), r = fit(std::move(right));
    if (!l || !r)
        return {};
    Model m;
    m.n = a.size();
    if (observed >= lo && observed <= hi) {
        auto le = std::upper_bound(a.begin(), a.end(), observed) - a.begin();
        auto ge = a.end() - std::lower_bound(a.begin(), a.end(), observed);
        m.central = std::min(1., 2. * std::min(le, ge) / m.n);
        m.status = ParetoStatus::central;
    } else {
        m.excess = observed < lo ? lo - observed : observed - hi;
        m.tail = observed < lo ? *l : *r;
        m.status = ParetoStatus::tail;
    }
    return m;
}

struct Counts {
    std::size_t pairs = 0;
    std::array<std::size_t, 3> hits{};
    std::size_t fitted = 0;
    void add(Estimate e) {
        ++pairs;
        for (std::size_t j = 0; j < levels.size(); ++j)
            hits[j] += e.p <= levels[j];
        fitted += fitted_tail(e.status);
    }
    void merge(const Counts &other) {
        pairs += other.pairs;
        fitted += other.fitted;
        for (std::size_t j = 0; j < levels.size(); ++j)
            hits[j] += other.hits[j];
    }
    double loss() const {
        require(pairs > 0, "empty Pareto control fold after QC");
        double value = 0;
        for (std::size_t j = 0; j < levels.size(); ++j) {
            const double d = std::log((hits[j] + .5) / (pairs * levels[j] + .5));
            value += d * d;
        }
        return value / levels.size();
    }
};
using Grid = std::array<Counts, grid_size>;
// Subtract whole folds from the pooled grid so leave-one-fold-out reporting
// takes time linear in the number of folds.
inline Grid without(Grid pooled, const Grid &held) {
    for (std::size_t i = 0; i < pooled.size(); ++i) {
        pooled[i].pairs -= held[i].pairs;
        pooled[i].fitted -= held[i].fitted;
        for (std::size_t j = 0; j < levels.size(); ++j)
            pooled[i].hits[j] -= held[i].hits[j];
    }
    return pooled;
}
inline std::size_t best(const Grid &g) {
    auto key = [&](std::size_t i) {
        const auto r = candidate(i);
        return std::make_tuple(g[i].loss(), r.scale_multiplier, r.shape_addition, r.q);
    };
    std::size_t winner = 0;
    for (std::size_t i = 1; i < grid_size; ++i)
        if (key(i) < key(winner))
            winner = i;
    return winner;
}
} // namespace pareto

// A new collector per training run. Each predeclared target belongs to exactly
// one fold. Only counts are shared between workers, never scores or pair fits.
class ParetoCalibration {
    struct Fold {
        pareto::Counts unchanged;
        pareto::Grid selected{};
    };
    std::map<std::string, std::size_t> targets_;
    std::map<std::size_t, Fold> folds_;
    std::mutex mutex_;
    std::optional<bool> counted_, fractional_;
    std::optional<std::size_t> learned_draws_;

  public:
    explicit ParetoCalibration(std::map<std::string, std::size_t> targets)
        : targets_(std::move(targets)) {
        for (const auto &entry : targets_)
            folds_.try_emplace(entry.second);
        require(folds_.size() >= 2, "Pareto training requires at least two whole-target folds");
    }
    const auto &targets() const {
        return targets_;
    }
    // Keep the policy with the fitted rule. Never mix control panels.
    void set_fallback(bool counted, bool fractional = false) {
        std::lock_guard<std::mutex> lock(mutex_);
        require(!counted_ || *counted_ == counted, "mixed Pareto fallback policies in training");
        require(!fractional || counted, "fractional assignments require counted fallback");
        require(!fractional_ || *fractional_ == fractional, "mixed assignment kinds in training");
        counted_ = counted;
        fractional_ = fractional;
    }
    void observe(const std::string &target, const ResampleResult &r,
                 bool counted_fallback = default_binary_fallback == ParetoFallback::counted,
                 bool fractional = false) {
        set_fallback(counted_fallback, fractional);
        const auto fold = targets_.at(target);
        if (!pareto::selected(r)) {
            std::lock_guard<std::mutex> lock(mutex_);
            folds_.at(fold).unchanged.add({r.p_value, ParetoStatus::native});
            return;
        }
        const auto sorted = pareto::scores(r);
        // Pareto training and application are two-sided.
        const double other = pareto::fallback(r, Side::both, counted_fallback);
        std::array<pareto::Estimate, pareto::grid_size> estimates;
        pareto::Model m;
        double q = 0;
        for (std::size_t i = 0; i < estimates.size(); ++i) {
            const auto rule = pareto::candidate(i);
            if (rule.q != q) {
                q = rule.q;
                m = pareto::model(sorted, r.statistic, q);
            }
            estimates[i] = m.predict(other, rule);
        }
        std::lock_guard<std::mutex> lock(mutex_);
        // Only observations used for tail fitting determine the learned depth.
        if (!learned_draws_)
            learned_draws_ = r.draws;
        else if (*learned_draws_ != r.draws)
            learned_draws_ = 0;
        auto &g = folds_.at(fold).selected;
        for (std::size_t i = 0; i < g.size(); ++i)
            g[i].add(estimates[i]);
    }
    std::map<std::size_t, pareto::Grid> folds() const {
        std::map<std::size_t, pareto::Grid> result;
        for (const auto &f : folds_) {
            auto &grid = result[f.first];
            grid = f.second.selected;
            for (auto &counts : grid)
                counts.merge(f.second.unchanged);
            require(grid.front().pairs > 0, "empty Pareto control fold after QC");
        }
        return result;
    }
    pareto::Grid grid() const {
        pareto::Grid total{};
        for (const auto &f : folds()) {
            for (std::size_t i = 0; i < total.size(); ++i)
                total[i].merge(f.second[i]);
        }
        return total;
    }
    ParetoRule rule() const {
        const auto g = grid();
        require(std::any_of(g.begin(), g.end(), [](const auto &c) { return c.fitted > 0; }),
                "no usable Pareto tails in training controls");
        auto winner = pareto::candidate(pareto::best(g));
        winner.fallback = counted_.value() ? ParetoFallback::counted : ParetoFallback::native;
        winner.fractional_assignments = fractional_.value();
        winner.learned_draws = learned_draws_.value_or(0);
        return winner;
    }
};
} // namespace rapidglm
