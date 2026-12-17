// Run on a CUDA host with RAPIDGLM_GPU_NEWTON enabled.
#include "solver.hpp"
#include <cmath>
#include <iostream>
#include <random>
#include <rapidglm/model.hpp>

using namespace rapidglm;
namespace {
void check_design(int p) {
    constexpr int n = 4103, count = 13;
    Matrix x(n, p);
    std::mt19937 rng(2934 + p);
    std::normal_distribution<double> normal;
    for (int i = 0; i < n; ++i) {
        x(i, 0) = 1;
        for (int j = 1; j < p; ++j)
            x(i, j) = j == 1 ? 10 + normal(rng) : normal(rng);
    }
    FitOptions o;
    o.family = Family::binomial;
    o.design = prepare_design(x);
    Vector xy(count * p);
    std::vector<FitResult> cpu;
    for (int k = 0; k < count; ++k) {
        Vector y(n);
        long double totals[gpu_newton::assignment_columns]{};
        for (int i = 0; i < n; ++i) {
            const double eta = -5.5 + k * 0.65 + (p > 1 ? 0.5 * (x(i, 1) - 10.) : 0.);
            if (std::bernoulli_distribution(1. / (1. + std::exp(-eta)))(rng)) {
                y[i] = 1.;
                for (int j = 0; j < p; ++j)
                    totals[j] += x(i, j);
            }
        }
        std::copy_n(totals, p, xy.data() + k * p);
        cpu.push_back(fit(x, y, o));
        require(cpu.back().ok(), "CPU assignment failed");
    }
    std::vector<gpu_newton::Assignment> gpu(count);
    gpu_newton::assignments(n, p, count, x.values.data(), xy.data(), gpu.data());
    for (int k = 0; k < count; ++k) {
        require(gpu[k].status == 0, "ordinary assignment fell back");
        Vector beta(gpu[k].beta, gpu[k].beta + p);
        for (int j = 0; j < p; ++j)
            require(std::abs(beta[j] - cpu[k].coefficients[j]) < 1e-8, "coefficient changed");
        auto mu = detail::means(x, beta, Vector(n), Family::binomial);
        for (int i = 0; i < n; ++i)
            require(std::abs(mu[i] - cpu[k].fitted[i]) < 1e-10, "probability changed");
    }
}

void check_retries() {
    constexpr int n = 128;
    Matrix x(n, 2, 1.);
    for (int i = 0; i < n; ++i)
        x(i, 1) = i % 2;
    // No positives, all positive, perfectly separated, and a balanced fit.
    const Vector xy = {0, 0, n, n / 2, n / 2, n / 2, n / 2, n / 4};
    gpu_newton::Assignment gpu[4];
    gpu_newton::assignments(n, 2, 4, x.values.data(), xy.data(), gpu);
    require(gpu[0].status && gpu[1].status && gpu[2].status && !gpu[3].status,
            "incorrect assignment retry decision");
    for (int i = 0; i < n; ++i)
        x(i, 1) = 1.;
    gpu_newton::assignments(n, 2, 1, x.values.data(), xy.data() + 4, gpu);
    require(gpu[0].status, "singular assignment passed");
}
} // namespace

int main() {
    for (int p = 1; p <= gpu_newton::assignment_columns; ++p)
        check_design(p);
    check_retries();
    std::cout << "Assignment coefficients, probabilities and retries passed\n";
}
