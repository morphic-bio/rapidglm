#pragma once
#include <boost/math/distributions/binomial.hpp>
#include <cmath>
#include <cstdint>
#include <vector>

namespace t3 {
struct DynamicOptions {
    std::uint64_t estimate_seed;
    std::size_t cap;
    double confidence;
    static constexpr std::size_t initial = 999999;
};
struct Look {
    std::size_t draws;
    int pass_max, fail_min;
};

// Invert the two exact binomial tests at the line. Both inclusive tails,
// both endpoints and every scheduled look share one per-pair risk budget.
inline std::vector<Look> exact_looks(double line, DynamicOptions opt) {
    std::vector<std::size_t> times;
    for (std::size_t n : {249999, 499999, 999999, 1999999, 4999999})
        if (n < opt.cap)
            times.push_back(n);
    if (opt.cap > 4999999)
        while (times.back() * 2 < opt.cap)
            times.push_back(times.back() * 2);
    times.push_back(opt.cap);
    const double risk = (1 - opt.confidence) / (4 * times.size());
    std::vector<Look> result;
    for (auto n : times) {
        using boost::math::binomial_distribution;
        binomial_distribution<double> d(n, line / 2);
        auto first = [&](auto meets) {
            int lo = 0, hi = int(n) + 1;
            while (lo < hi) {
                int k = lo + (hi - lo) / 2;
                if (meets(k))
                    hi = k;
                else
                    lo = k + 1;
            }
            return lo;
        };
        const int pass = first([&](int k) { return cdf(d, double(k)) >= risk; }) - 1;
        const int fail =
            first([&](int k) { return k > 0 && cdf(complement(d, double(k - 1))) < risk; });
        result.push_back({n, pass, fail});
    }
    return result;
}
} // namespace t3
