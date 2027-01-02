#pragma once
// Compatibility with the high-MOI conditional randomization test in SCEPTRE 0.99.0.
// The pilot selects tests. Only the independent second sample estimates the tail.
#include "model.hpp"
#include <algorithm>
#include <boost/math/distributions/skew_normal.hpp>
#include <boost/random/binomial_distribution.hpp>
#include <boost/random/mersenne_twister.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace rapidglm::legacy {
constexpr std::size_t pilot = 499, fit = 4999, total = pilot + fit;
constexpr unsigned seed = 4;
constexpr double screen = 0.02;

// Each cell appears in a binomial number of draws, uniformly placed without
// replacement. One random stream is reset for each target. A sparse partial
// Fisher-Yates shuffle uses generation tags instead of clearing 5,498 entries
// per cell. Draw membership is in ascending cell order.
template <class Emit> void assignments(const std::vector<double> &probability, Emit emit) {
    boost::random::mt19937 random(seed);
    boost::random::uniform_real_distribution<double> uniform;
    std::vector<std::size_t> stamp(total), slot(total);
    for (std::size_t cell = 0; cell < probability.size(); ++cell) {
        const auto p = probability[cell];
        if (!(p >= 0 && p <= 1))
            throw std::invalid_argument("invalid legacy CRT probability");
        const int n = boost::random::binomial_distribution<int>(int(total), p)(random);
        const auto tag = cell + 1;
        const auto lookup = [&](std::size_t j) { return stamp[j] == tag ? slot[j] : j; };
        for (std::size_t k = 0; k < static_cast<std::size_t>(n); ++k) {
            const auto span = total - k;
            const auto j = static_cast<std::size_t>(uniform(random) * span);
            emit(lookup(j), cell);
            slot[j] = lookup(span - 1);
            stamp[j] = tag;
        }
    }
}

// glm.fit's initial means and default deviance stopping criterion matter here.
// Changing one probability can alter the remaining binomial stream for a target.
inline FitResult glm(const Matrix &x, const Vector &y, Family family) {
    require(x.rows == y.size() && x.rows >= x.cols,
            "legacy GLM needs a matching, estimable design");
    const bool binary = family == Family::binomial;
    FitResult out;
    out.family = family;
    out.observations = x.rows;
    out.parameters = x.cols;
    out.used_qr = true;
    Vector eta(x.rows), weights(x.rows);
    out.fitted.resize(x.rows);
    for (std::size_t i = 0; i < x.rows; ++i) {
        if (!std::isfinite(y[i]) || y[i] < 0 || (binary && y[i] != 0 && y[i] != 1))
            throw std::invalid_argument("invalid legacy GLM response");
        out.fitted[i] = binary ? (y[i] + .5) / 2 : y[i] + .1;
        eta[i] = binary ? (y[i] ? std::log(3.) : -std::log(3.)) : std::log(out.fitted[i]);
    }
    auto deviance = [&] {
        double sum = 0;
        for (std::size_t i = 0; i < x.rows; ++i) {
            const double p = out.fitted[i];
            if (binary)
                sum -= std::log(y[i] ? p : 1 - p);
            else
                sum += y[i] ? y[i] * std::log(y[i] / p) + p - y[i] : p;
        }
        return 2 * sum;
    };
    double previous = deviance();
    const Vector offset(x.rows);
    for (int iteration = 0; iteration < 25; ++iteration) {
        Vector rhs(x.rows);
        for (std::size_t i = 0; i < x.rows; ++i) {
            const auto p = out.fitted[i];
            weights[i] = binary ? p * (1 - p) : p;
            rhs[i] = std::sqrt(weights[i]) * (eta[i] + (y[i] - p) / weights[i]);
        }
        const detail::WeightedQR qr(x, weights, 1e-11);
        if (!qr.ok || qr.rank() != x.cols) {
            out.status = FitStatus::rank_deficient;
            out.rank_deficient = true;
            return out;
        }
        out.rank = qr.rank();
        out.coefficients = qr.solve(std::move(rhs));
        eta = detail::matvec(x, out.coefficients);
        out.fitted = detail::means(x, out.coefficients, offset, family);
        const double current = deviance();
        ++out.iterations;
        if (!std::isfinite(current))
            return out;
        if (std::abs(current - previous) < 1e-8 * (.1 + current)) {
            out.status = FitStatus::converged;
            return out;
        }
        previous = current;
    }
    out.status = FitStatus::iteration_limit;
    return out;
}

// The reference's bounds of the NB size.
inline constexpr double size_min = .01, size_max = 1000.;

// Conditional NB size, with the reference's fallback order. Cache special
// functions at common integer counts, since most entries are zero or one.
inline double size_parameter(const Vector &y, const Vector &mu, std::size_t df) {
    double error = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        const double e = y[i] / mu[i] - 1;
        error += e * e;
    }
    const double initial = y.size() / error;
    const auto clip = [](double t) { return std::clamp(t, size_min, size_max); };
    if (!std::isfinite(initial))
        return 1000.;
    const double eps = std::sqrt(std::sqrt(std::numeric_limits<double>::epsilon()));
    // With the 50-iteration limit a step at iteration 49 still triggers fallback.
    for (bool moments : {false, true}) {
        double t = initial;
        for (unsigned step = 1; step < 49; ++step) {
            t = std::abs(t);
            if (!(t > 0) || !std::isfinite(t))
                break;
            double score = 0, info = 0;
            if (moments) {
                for (std::size_t i = 0; i < y.size(); ++i) {
                    const double e = y[i] - mu[i], s = t + mu[i];
                    score += e * e / (mu[i] + mu[i] * mu[i] / t);
                    info += e * e / (s * s);
                }
                score = df - score;
            } else {
                const double log_t = std::log(t);
                Vector psi(1, boost::math::digamma(t)), tri(1, boost::math::trigamma(t));
                for (std::size_t i = 0; i < y.size(); ++i) {
                    const double a = t + y[i], b = t + mu[i];
                    double digamma, trigamma;
                    if (y[i] < 128 && y[i] == std::floor(y[i])) {
                        const auto k = static_cast<std::size_t>(y[i]);
                        while (psi.size() <= k) {
                            psi.push_back(boost::math::digamma(t + psi.size()));
                            tri.push_back(boost::math::trigamma(t + tri.size()));
                        }
                        digamma = psi[k];
                        trigamma = tri[k];
                    } else {
                        digamma = boost::math::digamma(a);
                        trigamma = boost::math::trigamma(a);
                    }
                    score += digamma - psi[0] + log_t + 1 - std::log(b) - a / b;
                    info += tri[0] - trigamma - 1 / t + 2 / b - a / (b * b);
                }
            }
            if (!std::isfinite(info) || info == 0)
                break;
            const double change = score / info;
            t += change;
            if (std::abs(change) <= eps) {
                if (t >= 0 && std::isfinite(t))
                    return clip(t);
                break;
            }
        }
    }
    return clip(initial);
}

inline FitResult response_null(const Matrix &x, const Vector &y) {
    auto out = glm(x, y, Family::poisson);
    out.method = FitMethod::sceptre_null;
    out.family = Family::negative_binomial;
    if (out.ok()) {
        out.theta = size_parameter(y, out.fitted, x.rows - out.rank);
        detail::working(y, out.fitted, Vector(y.size(), 1), out.family, out.theta,
                        out.working_weights, out.score_residuals);
    }
    return out;
}

struct Tail {
    double p;
    bool fitted;
};

// Values are the fit sample only. Keep the original order for the moments.
inline Tail tail(std::vector<double> values, double z, bool left, bool right, double empirical) {
    const Tail fallback{empirical, false};
    const auto n = values.size();
    if (n != fit || !std::isfinite(z))
        throw std::invalid_argument(
            "legacy tail needs 4999 finite null scores and a finite observation");
    const double mean = std::accumulate(values.begin(), values.end(), 0.) / n;
    const double variance =
        std::inner_product(values.begin(), values.end(), values.begin(), 0.) / n - mean * mean;
    if (!(variance > 0) || !std::isfinite(variance))
        return fallback;
    const double sd = std::sqrt(variance);
    double m3 = 0;
    for (double x : values)
        m3 += std::pow(x - mean, 3);
    double skew = m3 / (n * std::pow(sd, 3));
    if (skew > .995)
        skew = .9 * .995;
    // The standardized skew normal has mean b*delta and variance 1-(b*delta)^2.
    const double pi = std::acos(-1.);
    const double ratio = std::cbrt(2 * skew / (4 - pi));
    const double location = mean - sd * ratio;
    const double scale = sd * std::hypot(1., ratio);
    const double delta = ratio * std::sqrt(pi / 2) / std::hypot(1., ratio);
    if (!(std::abs(delta) < 1) || !std::isfinite(scale))
        return fallback;
    const double shape = delta / std::sqrt(1 - delta * delta);
    std::sort(values.begin(), values.end());
    const double limit = sd * std::sqrt(2 * std::log(double(n)));
    if (!(values.front() / (mean - limit) <= 1.5 && values.back() / (mean + limit) <= 1.5))
        return fallback;
    const bool upper = z >= values[n / 2];
    using boost::math::cdf;
    using boost::math::complement;
    const boost::math::skew_normal_distribution<double> dist(location, scale, shape);
    // The reference checks the observed side at 90%, 90.5%, ..., 99%.
    for (int i = 180; i <= 198; ++i) {
        const double q = i / 200.;
        const auto offset = static_cast<std::size_t>(std::ceil(n * q));
        const double mass =
            upper ? cdf(complement(dist, values[offset])) : cdf(dist, values[n - 1 - offset]);
        if (!(2 * mass >= 1 - q))
            return fallback;
    }
    const double prob = (right || (!left && upper)) ? cdf(complement(dist, z)) : cdf(dist, z);
    return {std::clamp((left || right) ? prob : 2 * prob, 1e-250, 1.), true};
}
} // namespace rapidglm::legacy
