// Full-data Newton fits with a shared dense design. CSV goes to stdout.
// The CUDA solver is an experiment, outside the production CLI and bindings.
#include "qtl_cli.hpp"
#include "solver.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

namespace gpu = gpu_newton;
using namespace rapidglm;
using Clock = std::chrono::steady_clock;

struct Panel {
    Matrix x;
    std::vector<Vector> y;
    Vector offset;
};
Panel load(int argc, char **argv) {
    const std::string kind = argv[1];
    int count = std::stoi(argv[2]);
    require(count > 0 && count <= 65535, "bad response count");
    Panel a;
    a.y.resize(count);
    if (kind == "qtl" && argc == 8) {
        const auto data = cli::read_phenotype_bed(argv[5]);
        a.x = cli::covariate_design(argv[6], data.samples);
        a.offset = cli::library_offsets(argv[7], data.samples);
        require(std::size_t(count) <= data.values.size(), "too many genes");
        for (int i = 0; i < count; ++i)
            a.y[i] = data.values[i * data.values.size() / count];
    } else if (kind == "gas" && argc == 7) {
        auto counts = cli::read_market_counts(argv[5], std::stoi(argv[4]));
        a.x = cli::read_matrix(argv[6]);
        require(std::size_t(count) <= counts.cols, "too many genes");
        for (int i = 0; i < count; ++i)
            a.y[i] = counts.column(i * counts.cols / count);
    } else if (kind == "smoke" && argc == 6) {
        int p = std::stoi(argv[5]);
        require(p >= 2 && p <= gpu::max_p, "unsupported width");
        int n = p == 6 ? 4133 : 521;
        a.x = Matrix(n, p, 1);
        a.offset.resize(n);
        std::mt19937 gen(752);
        std::normal_distribution<double> normal;
        for (int i = 0; i < n; ++i) {
            for (int j = 1; j < p; ++j)
                a.x(i, j) = normal(gen);
            a.offset[i] = 0.15 * normal(gen);
        }
        for (auto &y : a.y) {
            y.resize(n);
            for (int i = 0; i < n; ++i) {
                const auto m = std::exp(1.6 + a.offset[i] + 0.25 * a.x(i, 1));
                const double v = std::gamma_distribution<double>(2.5, m / 2.5)(gen);
                y[i] = std::poisson_distribution<int>(v)(gen);
            }
        }
        // Stress the large-count likelihood without changing the design.
        for (double &v : a.y.back())
            v *= 10000;
    } else
        throw std::invalid_argument("bad mode or inputs");
    for (const auto &y : a.y) {
        require(y.size() == a.x.rows, "input dimension mismatch");
        for (double v : y)
            require(v >= 0 && v == std::floor(v) && std::isfinite(v), "integer counts required");
    }
    if (a.offset.empty())
        a.offset.resize(a.x.rows);
    return a;
}

struct Check {
    int failed = 0, different = 0;
    double beta = 0, se = 0, theta = 0, ll = 0;
    long long steps = 0, retries = 0, evals = 0;
};
double error(double ref, double val) {
    require(std::isfinite(ref) && std::isfinite(val), "non-finite fit");
    return std::abs(val - ref) / (1 + std::abs(ref));
}
Check compare(gpu::Model family, const std::vector<FitResult> &ref,
              const std::vector<gpu::Result> &fit, const char *method) {
    Check c;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const auto &a = ref[i];
        const auto &b = fit[i];
        c.steps += b.steps;
        c.retries += b.retries;
        c.evals += b.evaluations;
        if (!a.ok() || a.theta_boundary || a.has_boundary() || b.status) {
            if (c.failed < 3)
                std::cerr << "unresolved row " << i << " CPU " << status_name(a.status) << " "
                          << method << " " << b.status << "\n";
            ++c.failed;
            continue;
        }
        double delta = 0;
        for (std::size_t j = 0; j < a.coefficients.size(); ++j) {
            double d = error(a.coefficients[j], b.beta[j]);
            double s = error(a.standard_errors[j], b.se[j]);
            c.beta = std::max(c.beta, d);
            c.se = std::max(c.se, s);
            delta = std::max({delta, d, s});
        }
        if (family != gpu::poisson) {
            double t = error(a.theta, b.theta);
            c.theta = std::max(c.theta, t);
            delta = std::max(delta, t);
        }
        const double ll = error(a.log_likelihood, b.loglik);
        c.ll = std::max(c.ll, ll);
        if (delta > 1e-8 || ll > 1e-9)
            ++c.different;
    }
    return c;
}

int main(int argc, char **argv) try {
    if (argc < 6) {
        std::cerr << "usage: rapidglm_gpu_newton gas|qtl|smoke count repeats threads "
                     "responses design [libraries] (or smoke width)\n";
        return 2;
    }
    int repeats = std::stoi(argv[3]), threads = std::stoi(argv[4]);
    require(threads >= 1 && repeats >= 1, "positive threads and repeats required");
#ifndef _OPENMP
    require(threads == 1, "rebuild with OpenMP for parallel CPU comparisons");
#endif
#ifdef RAPIDGLM_BENCH_OPENBLAS
    require(openblas_get_num_threads() == 1, "set OPENBLAS_NUM_THREADS=1");
#endif
    auto a = load(argc, argv);
    const int n = a.x.rows, p = a.x.cols, k = a.y.size();
    require(p >= 1 && p <= gpu::max_p && n > p && 1LL * n * k <= 1000000000,
            "unsupported dimensions");
    FitOptions o;
    o.design = prepare_design(a.x);
    require(o.design->check.ok && o.design->check.rcond >= 1e-8, "ill-conditioned design");
    o.retain_observations = false;
    o.offset = a.offset;
    o.theta = 10;
    std::vector<gpu::Result> cold(k);
    auto t = Clock::now();
    auto inv = o.design->check.inverse();
    Vector dense;
    dense.reserve(std::size_t(n) * k);
    for (const auto &v : a.y)
        dense.insert(dense.end(), v.begin(), v.end());
    auto ms = [&]() { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); };
    const double pack = ms();
    t = Clock::now();
    gpu::Solver solver(n, p, k);
    const double setup = ms();
    // One fresh-process batch includes CUDA initialization, workspace
    // allocation, library startup and conversion to the dense host layout.
    solver.run(gpu::joint, gpu::tuned, a.x.values.data(), a.offset.data(), dense.data(),
               inv.values.data(), cold.data());
    const double cold_joint = pack + ms();
    std::vector<FitResult> ref(k);
#ifdef RAPIDGLM_BENCH_OPENBLAS
    std::vector<FitResult> blas(k);
    require(!o.design->nonzero.sparse, "OpenBLAS benchmark needs a dense design");
#endif
    std::vector<gpu::Result> out(k);
    bool bad = false;
    std::cout << std::setprecision(12)
              << "panel,n,p,genes,model,method,rep,wall_ms,upload_ms,fit_ms,download_ms,rounds,"
                 "steps,retries,evaluations,"
                 "unresolved,different,max_beta,max_se,max_theta,max_ll,reduce_ms,solve_ms,pack_ms,"
                 "setup_ms,cold_joint_ms\n";
    const char *models[] = {"poisson", "fixed", "joint"};
    const char *policies[] = {"products", "split", "fused", "long125",
                              "long150",  "tuned", "mixed", "resident"};
    for (auto m : {gpu::poisson, gpu::fixed, gpu::joint}) {
        o.family = m == gpu::poisson ? Family::poisson : Family::negative_binomial;
        o.dispersion = m == gpu::fixed ? Dispersion::fixed : Dispersion::ml;
        auto native = [&](std::vector<FitResult> &results, bool library) {
            t = Clock::now();
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
            for (int i = 0; i < k; ++i) {
#ifdef RAPIDGLM_BENCH_OPENBLAS
                openblas_trial::active = library;
#endif
                results[i] = fit(a.x, a.y[i], o);
#ifdef RAPIDGLM_BENCH_OPENBLAS
                openblas_trial::active = false;
#endif
            }
            return ms();
        };
        auto run = [&](gpu::Policy policy, bool profile) {
            t = Clock::now();
            auto times = solver.run(m, policy, a.x.values.data(), a.offset.data(), dense.data(),
                                    inv.values.data(), out.data(), profile);
            return std::make_pair(ms(), times);
        };
        native(ref, false);
        if (m == gpu::joint) {
            const auto check = compare(m, ref, cold, "cold");
            require(!check.failed && !check.different, "cold joint result mismatch");
        }
        std::vector<gpu::Policy> modes = {gpu::split, gpu::fused, gpu::longer125, gpu::longer150,
                                          gpu::tuned};
        if (p == 6)
            modes.insert(modes.begin(), gpu::products);
        if (p > 32)
            modes.insert(modes.end() - 1, gpu::mixed);
        if (m != gpu::poisson && (p == 6 || (p == gpu::max_p && n <= gpu::resident_rows)))
            modes.push_back(gpu::resident);
        auto write = [&](const char *method, int rep, double wall, gpu::Times t, Check c) {
            std::cout << argv[1] << ',' << n << ',' << p << ',' << k << ',' << models[m] << ','
                      << method << ',' << rep << ',' << wall << ',' << t.upload_ms << ','
                      << t.fit_ms << ',' << t.download_ms << ',' << t.rounds << ',' << c.steps
                      << ',' << c.retries << ',' << c.evals << ',' << c.failed << ',' << c.different
                      << ',' << c.beta << ',' << c.se << ',' << c.theta << ',' << c.ll << ','
                      << t.reduce_ms << ',' << t.solve_ms << ',' << pack << ',' << setup << ','
                      << cold_joint << std::endl;
            bad |= c.failed || c.different;
        };
        // Iteration zero is a separate instrumented warmup, never a timed repeat.
        for (int r = 0; r <= repeats; ++r) {
            auto baseline = [&]() {
                if (!r)
                    return;
                double wall = native(ref, false);
                Check c;
                for (const auto &f : ref) {
                    c.failed += !f.ok() || f.theta_boundary || f.has_boundary();
                    c.steps += f.iterations;
                }
                write("cpu", r, wall, {}, c);
            };
            if (r % 2)
                baseline();
#ifdef RAPIDGLM_BENCH_OPENBLAS
            // Conversion and validation are outside both CPU timers.
            const double wall = native(blas, true);
            for (int i = 0; i < k; ++i) {
                const auto &b = blas[i];
                auto &g = out[i];
                g = {};
                g.status = !b.ok() || b.theta_boundary || b.has_boundary();
                g.steps = b.iterations;
                if (g.status)
                    continue;
                g.theta = b.theta;
                g.loglik = b.log_likelihood;
                std::copy_n(b.coefficients.begin(), p, g.beta);
                std::copy_n(b.standard_errors.begin(), p, g.se);
            }
            write("openblas", r, wall, {}, compare(m, ref, out, "openblas"));
#endif
            if (!(r % 2))
                baseline();
            for (auto method : modes) {
                auto [wall, times] = run(method, r == 0);
                write(policies[method], r, wall, times, compare(m, ref, out, policies[method]));
            }
            std::reverse(modes.begin(), modes.end());
        }
    }
    if (std::string(argv[1]) == "smoke") {
        // Check the application-specific null fits against the corresponding
        // CPU recipes, including distinct per-permutation offsets. A joint
        // NB optimum is not the reference for the SCEPTRE conditional fit.
        for (auto task : {gpu::Task::permutation, gpu::Task::conditional}) {
            const bool conditional = task == gpu::Task::conditional;
            Vector offsets(conditional ? n : std::size_t(n) * k);
            std::vector<FitResult> expected(k);
            auto opt = o;
            for (int f = 0; f < k; ++f) {
                if (!conditional) {
                    std::rotate(opt.offset.begin(), opt.offset.begin() + 1, opt.offset.end());
                    std::copy(opt.offset.begin(), opt.offset.end(), offsets.begin() + f * n);
                } else if (!f)
                    offsets = a.offset;
                expected[f] =
                    conditional ? fit_sceptre_null(a.x, a.y[f], opt) : fit(a.x, a.y[f], opt);
            }
            for (bool specialized : {false, true}) {
                solver.nulls(task, specialized, a.x.values.data(), offsets.data(), dense.data(),
                             inv.values.data(), out.data());
                for (int f = 0; f < k; ++f) {
                    const auto &r = expected[f];
                    require(r.ok() && !r.has_boundary() && !r.theta_boundary && !out[f].status,
                            "application null did not converge");
                    for (int j = 0; j < p; ++j)
                        require(error(r.coefficients[j], out[f].beta[j]) < 1e-8,
                                "application null coefficient mismatch");
                    require(error(r.theta, out[f].theta) < 1e-8 &&
                                error(r.log_likelihood, out[f].loglik) < 1e-9,
                            "application null theta or likelihood mismatch");
                }
            }
        }
        // A failed response must be flagged and leave its neighbours alone
        // as active columns are compacted during both stages of joint NB.
        std::fill_n(dense.begin(), n, 0.);
        solver.run(gpu::joint, gpu::tuned, a.x.values.data(), a.offset.data(), dense.data(),
                   inv.values.data(), out.data());
        require(out.front().status == 1, "all-zero response was not flagged");
        out.front() = cold.front();
        const auto checked = compare(gpu::joint, ref, out, "mixed status");
        require(!checked.failed && !checked.different, "mixed-status batch mismatch");
        if (p == 6 || p == gpu::max_p) {
            solver.run(gpu::joint, gpu::resident, a.x.values.data(), a.offset.data(), dense.data(),
                       nullptr, out.data());
            require(out.front().status == 1, "resident all-zero response was not flagged");
            out.front() = cold.front();
            const auto isolated = compare(gpu::joint, ref, out, "resident mixed status");
            require(!isolated.failed && !isolated.different,
                    "resident mixed-status batch mismatch");
        }
    }
    return bad ? 1 : 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
}
