// Timing harness. Every invocation uses one family and one batch size.
// No R/Python binding is modified by this benchmark.
#include "extra.hpp"
#include "solver.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <rapidglm/model.hpp>
#include <string>
#include <vector>
namespace gn = gpu_newton;
using namespace rapidglm;
using panel::p;
using Clock = std::chrono::steady_clock;
constexpr int n = 100000;
using Output = std::vector<gn::Result>;
Vector load(const std::string &name, int size) {
    Vector v(size);
    std::ifstream f(name + ".f64", std::ios::binary);
    require(bool(f.read(reinterpret_cast<char *>(v.data()), size * sizeof(double))),
            "truncated input");
    for (auto a : v)
        require(std::isfinite(a), "invalid panel value");
    return v;
}
struct Job {
    int k;
    Matrix x;
    Vector dense;
    Family family;
    std::vector<Vector> y;
    std::unique_ptr<panel::Products> products;
    std::unique_ptr<gn::Solver> solver;
    Job(std::string name, int count) : k(count), x(n, p), dense(load(name, n * k)) {
        x.values = load("design", n * p);
        if (name == "gaussian")
            family = Family::gaussian;
        else if (name == "poisson")
            family = Family::poisson;
        else if (name == "nb")
            family = Family::negative_binomial;
        else if (name == "binomial")
            family = Family::binomial;
        else
            throw std::invalid_argument("unknown family");
        for (int i = 0; i < n; ++i)
            require(x(i, 0) == 1, "intercept required");
        for (int i = 0; i < k; ++i)
            y.emplace_back(dense.begin() + i * n, dense.begin() + (i + 1) * n);
    }
    void cpu(Output &out, int workers) const {
        FitOptions o;
        o.family = family;
        o.retain_observations = false;
        o.design = prepare_design(x);
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers) if (workers > 1)
        for (int i = 0; i < k; ++i) {
            auto m = fit(x, y[i], o);
            auto &r = out[i];
            r.status = !m.ok() || m.theta_boundary || m.has_boundary() || m.rank != p;
            if (r.status)
                continue;
            std::copy_n(m.coefficients.data(), p, r.beta);
            std::copy_n(m.standard_errors.data(), p, r.se);
            r.theta = m.theta;
            r.loglik = m.log_likelihood;
        }
    }
    void count(gn::Result *out, bool resident, int start, int size) {
        const auto family_id = family == Family::poisson ? gn::poisson : gn::joint;
        if (!solver)
            solver = std::make_unique<gn::Solver>(n, p, size);
        Matrix inv;
        if (!resident) {
            const auto design = prepare_design(x);
            require(design->check.ok && design->check.rcond >= 1e-8, "design check failed");
            inv = design->check.inverse();
        }
        Vector offset(n);
        solver->run(family_id, resident ? gn::resident : gn::tuned, x.values.data(), offset.data(),
                    dense.data() + start * n, inv.values.data(), out);
    }
    void continuous_or_binary(gn::Result *out, int start, int size) {
        if (!products)
            products = std::make_unique<panel::Products>(n, size);
        const bool binary = family == Family::binomial;
        Matrix gram(p, p);
        Vector xy(size * p), beta(size * p);
        products->upload(x.values.data(), dense.data() + start * n, xy.data(),
                         binary ? nullptr : gram.values.data());
        Matrix inverse;
        if (!binary) {
            detail::Cholesky ch(gram);
            require(ch.ok && ch.rcond >= 1e-8, "ill-conditioned Gaussian design");
            inverse = ch.inverse();
            for (int i = 0; i < size; ++i) {
                auto b = ch.solve(Vector(xy.begin() + p * i, xy.begin() + p * (i + 1)));
                std::copy_n(b.data(), p, beta.data() + p * i);
            }
        } else {
            std::vector<gn::Assignment> fits(size);
            gn::assignments(n, p, size, x.values.data(), xy.data(), fits.data());
            for (int i = 0; i < size; ++i) {
                require(!fits[i].status, "assignment would require CPU retry");
                std::copy_n(fits[i].beta, p, beta.data() + i * p);
            }
        }
        const int width = binary ? (panel::triangle + 1) : 1;
        Vector summary(size * width);
        products->evaluate(beta.data(), binary, summary.data());
        for (int i = 0; i < size; ++i) {
            auto &r = out[i];
            const double value = summary[i * width];
            if (binary) {
                for (int j = 0; j < p; ++j)
                    for (int h = 0; h <= j; ++h)
                        gram(j, h) = gram(h, j) = summary[i * width + 1 + j * (j + 1) / 2 + h];
                detail::Cholesky ch(gram);
                require(ch.ok && ch.rcond >= 1e-8, "ill-conditioned Bernoulli information");
                inverse = ch.inverse();
            }
            double scale = binary ? 1. : value / (n - p);
            r.loglik =
                binary ? value : -0.5 * n * (std::log(2 * 3.14159265358979323846 * value / n) + 1);
            for (int j = 0; j < p; ++j) {
                r.beta[j] = beta[i * p + j];
                r.se[j] = std::sqrt(scale * inverse(j, j));
            }
            r.status = 0;
        }
    }
};
int main(int argc, char **argv) try {
    require(argc == 6, "family, count, method, warm repeats, output file");
    const std::string name = argv[1], method = argv[3];
    const int k = std::stoi(argv[2]), reps = std::stoi(argv[4]);
    require(k > 0 && k <= 96 && reps >= 1, "bad count or repeats");
    const bool cpu = method == "cpu" || method == "cpu8";
    require(cpu || method == "gpu" || method == "series" || (name == "nb" && method == "resident"),
            "unsupported kernel");
    Job job(name, k);
    Output out(k);
    const bool nb = name == "nb";
    for (int rep = 0; rep <= reps; ++rep) {
        const auto start = Clock::now();
        if (cpu)
            job.cpu(out, method == "cpu" ? 1 : 8);
        else {
            const int size = method == "series" ? 1 : k;
            for (int i = 0; i < k; i += size) {
                if (nb || name == "poisson")
                    job.count(out.data() + i, method == "resident", i, size);
                else
                    job.continuous_or_binary(out.data() + i, i, size);
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        // A fresh process includes CUDA context and workspace creation in rep 0.
        // Every result, including the first, is retained for independent checks.
        std::ofstream data(argv[5], rep ? std::ios::app : std::ios::trunc);
        data << std::setprecision(17);
        for (const auto &r : out) {
            require(!r.status, "unresolved fit");
            for (int j = 0; j < p; ++j)
                data << r.beta[j] << ' ';
            for (int j = 0; j < p; ++j)
                data << r.se[j] << ' ';
            data << (nb ? r.theta : 0) << ' ' << r.loglik << '\n';
        }
        data.close();
        require(data.good(), "result write failed");
        std::cout << name << ' ' << method << ' ' << k << ' ' << rep << ' ' << std::setprecision(12)
                  << ms << std::endl;
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
