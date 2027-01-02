// Bridge between the batched CUDA solver and application scoring.
// Both modes retain the CPU's exceptional and boundary fit paths.
#include "crt_memory.hpp"
#include "solver.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <ostream>
#include <rapidglm/gpu_trial.hpp>
#include <rapidglm/legacy_sceptre.hpp>
#include <rapidglm/sparse.hpp>

namespace rapidglm::gpu_trial {
FitMode fit_mode = FitMode::cpu;
bool binomial_assignments = false;
namespace {
std::atomic<std::size_t> launches{0}, attempted{0}, rejected{0};
std::atomic<std::size_t> assignment_batches{0}, assignment_attempts{0}, assignment_retries{0},
    assignment_evaluations{0};
struct Workspace {
    std::size_t n = 0, p = 0, count = 0;
    std::unique_ptr<gpu_newton::Solver> solver;
    std::mutex mutex;
};
Workspace workspace;
} // namespace

#ifdef RAPIDGLM_CUDA_C_API
FitStats fit_stats() {
    return {attempted.load(), rejected.load(), assignment_attempts.load(),
            assignment_retries.load()};
}
void clear_fits() noexcept {
    workspace.solver.reset();
    launches = attempted = rejected = 0;
    assignment_batches = assignment_attempts = assignment_retries = assignment_evaluations = 0;
}
#endif

void release_fits() noexcept {
    std::lock_guard<std::mutex> lock(workspace.mutex);
    workspace.solver.reset();
}

void configure_fits(bool shared_environment) {
    fit_mode = mode == Mode::crt  ? FitMode::compact
               : mode == Mode::nb ? FitMode::specialized
                                  : FitMode::cpu;
    binomial_assignments = mode == Mode::crt;
    if (const char *fits = std::getenv("RAPIDGLM_GPU_FIT"); fits && *fits) {
        const std::string value = fits;
        require(value == "cpu" || mode == Mode::nb || mode == Mode::crt,
                "RAPIDGLM_GPU_FIT needs RAPIDGLM_GPU=nb or crt");
        if (value == "cpu")
            fit_mode = FitMode::cpu;
        else if (value == "specialized")
            fit_mode = FitMode::specialized;
        else if (value == "generic")
            fit_mode = FitMode::generic;
        else if (value == "compact" && mode == Mode::crt)
            fit_mode = FitMode::compact;
        else if (value != "compact" || !shared_environment)
            throw std::invalid_argument(
                "RAPIDGLM_GPU_FIT expects cpu, generic, specialized or compact (CRT only)");
    }
    if (const char *a = std::getenv("RAPIDGLM_GPU_ASSIGNMENT"); a && *a) {
        const std::string value = a;
        require(value == "cpu" ||
                    (value == "binomial" && (mode == Mode::crt || shared_environment)),
                "RAPIDGLM_GPU_ASSIGNMENT expects cpu, or binomial with RAPIDGLM_GPU=crt");
        binomial_assignments = value == "binomial" && mode == Mode::crt;
    }
}

bool effects_allowed(const Matrix &x, const FitOptions &o) {
    return fit_mode != FitMode::cpu && x.cols >= 1 && x.cols <= 7 && x.rows > x.cols + 1 &&
           x.rows <= 1000000 && o.design && o.design->check.ok && o.design->check.rcond >= 1e-8 &&
           o.family == Family::negative_binomial && o.dispersion == Dispersion::ml &&
           o.solver == Solver::automatic && o.weights.empty() && o.start.empty() && !o.robust &&
           !o.cox_reid && !o.nb_warm_start && o.ridge == 0 && o.tolerance == 1e-9 &&
           o.max_iterations == 100 && o.theta_min == 1e-6 && o.theta_max == 1e8 &&
           o.max_dispersion_iterations == 60 && (o.offset.empty() || o.offset.size() == x.rows);
}

std::vector<Effect> fit_effects(const Matrix &x, const FitOptions &o,
                                const std::vector<const FitResult *> &starts,
                                const EffectCells &cells, int threads, bool legacy_stop) {
    const auto begin = std::chrono::steady_clock::now();
    const std::size_t n = x.rows, q = x.cols;
    std::vector<Effect> result(starts.size());
    std::vector<std::size_t> jobs;
    for (std::size_t j = 0; j < starts.size(); ++j) {
        const auto *s = starts[j];
        if (s && s->ok() && !s->has_boundary() && !s->theta_boundary &&
            s->coefficients.size() == q && s->theta > o.theta_min && s->theta < o.theta_max)
            jobs.push_back(j);
    }
    if (jobs.empty())
        return result;
    std::size_t batch = 0, width = 0, fitted = 0;
    try {
        const auto shared = gpu_newton::Effects::shared_bytes(n, q),
                   each = gpu_newton::Effects::fit_bytes(n, q);
        const char *key = "RAPIDGLM_GPU_WORKSPACE_MB";
        const auto free = gpu_newton::free_memory();
        // A quarter of the free memory stays for CUDA and other programs.
        const auto budget = std::min(free - free / 4, cache_limit_bytes(key, std::getenv(key)));
        if (budget > shared)
            width = (budget - shared) / each;
        // Two staging buffers of at most 256 MiB each.
        width = std::min({width, jobs.size(), std::size_t(256),
                          std::max<std::size_t>(1, (std::size_t(64) << 20) / n)});
        const Vector offsets = o.offset.empty() ? Vector(n, 0) : o.offset;
        std::unique_ptr<gpu_newton::Effects> solver;
        for (; width && !solver; width /= 2) {
            try {
                solver = std::make_unique<gpu_newton::Effects>(n, q, width, x.values.data(),
                                                               offsets.data());
                batch = width;
            } catch (const gpu_newton::OutOfMemory &) {
            }
        }
        if (!solver) {
            std::fprintf(stderr, "GPU effect fits using CPU (insufficient memory)\n");
            return result;
        }
        gpu_newton::Staging first(n * batch), second(n * batch);
        std::uint32_t *now = first.data(), *next = second.data();
        std::vector<unsigned char> packed(batch), ready(batch);
        const auto count = [&](std::size_t at) {
            return at < jobs.size() ? std::min(batch, jobs.size() - at) : 0;
        };
        const auto pack = [&](std::size_t at, std::size_t j, std::uint32_t *out) {
            packed[j] = cells(jobs[at + j], out + j * n);
            if (!packed[j])
                std::fill_n(out + j * n, n, 0);
        };
        parallel_for(count(0), threads, [&](std::size_t j) { pack(0, j, now); });
        std::vector<gpu_newton::Result> start(batch), models(batch);
        for (std::size_t at = 0; at < jobs.size(); at += batch) {
            const auto m = count(at);
            ready = packed;
            for (std::size_t j = 0; j < m; ++j) {
                const auto &s = *starts[jobs[at + j]];
                std::copy(s.coefficients.begin(), s.coefficients.end(), start[j].beta);
                start[j].theta = s.theta;
            }
            // One thread drives the GPU while the others prepare the next batch.
            parallel_for(1 + count(at + batch), threads, [&](std::size_t j) {
                if (!j)
                    solver->fit(m, now, start.data(), models.data(), legacy_stop,
                                std::clamp(o.theta, o.theta_min, o.theta_max));
                else
                    pack(at + batch, j - 1, next);
            });
            for (std::size_t j = 0; j < m; ++j) {
                const auto &u = models[j];
                if (!ready[j] || u.status || !std::isfinite(u.beta[q]) || !std::isfinite(u.se[q]) ||
                    !(u.se[q] > 0) || !(u.theta > o.theta_min) ||
                    !(u.theta < o.theta_max || (legacy_stop && u.theta == o.theta_max)))
                    continue;
                result[jobs[at + j]] = {u.beta[q], u.se[q]};
                ++fitted;
            }
            std::swap(now, next);
        }
    } catch (const gpu_newton::OutOfMemory &) {
        // Finished batches are kept; the rest is fitted on the CPU.
        std::fprintf(stderr, "GPU effect fits using CPU (insufficient memory)\n");
    }
    std::fprintf(stderr, "GPU effect fits: %zu of %zu pairs, batches of %zu, %.3f seconds\n",
                 fitted, starts.size(), batch,
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    return result;
}

bool fit_allowed(const Matrix &x, const FitOptions &o) {
    return fit_mode != FitMode::cpu && x.cols > 0 && x.cols <= gpu_newton::max_p &&
           x.rows > x.cols && o.design && o.design->check.ok && o.design->check.rcond >= 1e-8 &&
           !o.design->groups.ok && o.family == Family::negative_binomial &&
           o.dispersion == Dispersion::ml && o.solver == Solver::automatic && o.weights.empty() &&
           o.start.empty() && !o.robust && !o.cox_reid && !o.nb_warm_start && o.ridge == 0 &&
           o.tolerance == 1e-9 && o.max_iterations == 100 && o.theta_min == 1e-6 &&
           o.theta_max == 1e8 && o.max_dispersion_iterations == 60 &&
           (o.offset.empty() || o.offset.size() == x.rows);
}

bool assignments_allowed(const Matrix &x, const FitOptions &o) {
    if (!binomial_assignments || mode != Mode::crt || !x.cols ||
        x.cols > gpu_newton::assignment_columns || x.rows <= x.cols || x.rows > 1000000 ||
        !o.design || !o.design->check.ok || !(o.design->check.rcond >= 1e-8) ||
        o.design->groups.ok || o.solver != Solver::automatic || o.robust || o.cox_reid ||
        o.nb_warm_start || o.ridge != 0 || o.tolerance != 1e-9 || o.rank_tolerance != 1e-12 ||
        o.max_iterations != 100)
        return false;
    for (std::size_t i = 0; i < x.rows; ++i)
        if (x(i, 0) != 1)
            return false;
    return true;
}

std::vector<Vector> fit_assignments(const Matrix &x, const Vector &xy, bool legacy_stop) {
    require(x.cols && xy.size() % x.cols == 0, "invalid assignment sufficient statistics");
    const auto count = xy.size() / x.cols;
    std::vector<Vector> result(count);
    std::size_t width = gpu_newton::assignment_batch;
    for (std::size_t base = 0; base < count && width;) {
        const auto k = std::min<std::size_t>(count - base, width);
        std::vector<gpu_newton::Assignment> fits(k);
        try {
            gpu_newton::assignments(x.rows, x.cols, k, x.values.data(), xy.data() + base * x.cols,
                                    fits.data(), legacy_stop);
        } catch (const gpu_newton::OutOfMemory &) {
            width = k / 2; // targets left over are fitted on the CPU
            continue;
        }
        ++assignment_batches;
        assignment_attempts += k;
        for (std::size_t i = 0; i < k; ++i) {
            const auto &f = fits[i];
            assignment_evaluations += f.evaluations;
            if (f.status)
                ++assignment_retries;
            else
                result[base + i].assign(f.beta, f.beta + x.cols);
        }
        base += k;
    }
    return result;
}

void rejected_fit() {
    ++rejected;
}

static_assert(gpu_newton::legacy_size_min == legacy::size_min &&
                  gpu_newton::legacy_size_max == legacy::size_max,
              "the device and the replay bound the size alike");
// Return compact fits. All other entries keep their failure status and are
// fitted by the original CPU code. Responses are contiguous in each column.
std::vector<FitResult> fit_nulls(const Matrix &x, const FitOptions &o, const Vector &packed,
                                 const Vector &offsets, bool conditional, bool legacy_size) {
    const auto n = x.rows, p = x.cols, k = packed.size() / n;
    require(k && packed.size() == n * k && offsets.size() == (conditional ? n : n * k),
            "invalid CUDA null batch");
    require(conditional || !legacy_size, "the legacy size is of the conditional fit");
    const auto inverse = o.design->check.inverse();
    std::vector<gpu_newton::Result> out(k);
    for (auto &fit : out)
        fit.status = -1;
    {
        // Only the solver uses the default stream. Other CPU workers can
        // rescore earlier fits or submit screens on their nonblocking streams.
        auto &w = workspace;
        std::lock_guard<std::mutex> lock(w.mutex);
        const auto task = legacy_size   ? gpu_newton::Task::legacy
                          : conditional ? gpu_newton::Task::conditional
                                        : gpu_newton::Task::permutation;
        std::size_t width = k;
        for (std::size_t base = 0; base < k && width;) {
            const auto count = std::min(width, k - base);
            try {
                if (!w.solver || w.n != n || w.p != p || w.count != count) {
                    w.solver.reset();
                    w.solver = std::make_unique<gpu_newton::Solver>(n, p, count);
                    w.n = n;
                    w.p = p;
                    w.count = count;
                }
                w.solver->nulls(task, fit_mode != FitMode::generic, x.values.data(),
                                offsets.data() + (conditional ? 0 : base * n),
                                packed.data() + base * n, inverse.values.data(), out.data() + base);
            } catch (const gpu_newton::OutOfMemory &) {
                // Smaller batches; with no room for one fit, the CPU fits the rest.
                w.solver.reset();
                width = count / 2;
                continue;
            }
            base += count;
        }
    }
    ++launches;
    attempted += k;
    std::vector<FitResult> result(k);
    for (std::size_t i = 0; i < k; ++i) {
        const auto &g = out[i];
        if (g.status || !std::isfinite(g.loglik) ||
            !(g.theta > o.theta_min && g.theta < o.theta_max) ||
            !std::all_of(g.beta, g.beta + p, [](double v) { return std::isfinite(v); })) {
            rejected_fit();
            continue;
        }
        auto &r = result[i];
        r.coefficients.assign(g.beta, g.beta + p);
        r.boundary_coefficients.assign(p, 0);
        r.method = conditional ? FitMethod::sceptre_null : FitMethod::direct;
        r.family = Family::negative_binomial;
        r.theta = g.theta;
        r.log_likelihood = g.loglik;
        r.observations = n;
        r.parameters = r.rank = p;
        r.status = FitStatus::converged;
    }
    return result;
}

// For sparse indicators the observed statistic needs just the treated
// rows. Form the same records in the same order as BinaryScoreWorkspace.
double compact_statistic(const Matrix &x, const FitResult &fit, const BinaryScoreWorkspace &w,
                         const std::vector<std::size_t> &selected) {
    double u = 0, v = 0;
    BinaryScoreScratch scratch;
    Vector cross(x.cols);
    for (auto i : selected) {
        const double weight = fit.working_weights[i];
        u += fit.score_residuals[i];
        v += weight;
        for (std::size_t j = 0; j < x.cols; ++j)
            cross[j] += x(i, j) * weight;
    }
    auto score = w.finish(u, v, cross, scratch);
    double z = w.statistic_from(score);
    return score.second > 0 && std::isfinite(z) ? z : nan;
}

void write_fit_record(std::ostream &out) {
    if (binomial_assignments)
        out << ",\n  \"gpu_assignment\": {\"model\": \"binomial\", \"batches\": "
            << assignment_batches.load() << ", \"attempted\": " << assignment_attempts.load()
            << ", \"cpu_retries\": " << assignment_retries.load()
            << ", \"evaluations\": " << assignment_evaluations.load() << "}";
    if (fit_mode == FitMode::cpu)
        return;
    out << ",\n  \"gpu_fit\": {\"mode\": \""
        << (fit_mode == FitMode::compact       ? "compact"
            : fit_mode == FitMode::specialized ? "specialized"
                                               : "generic")
        << "\", \"model\": \"" << (mode == Mode::nb ? "joint_nb" : "poisson_conditional_nb")
        << "\", \"batches\": " << launches.load() << ", \"attempted\": " << attempted.load()
        << ", \"cpu_retries\": " << rejected.load() << "}";
}
} // namespace rapidglm::gpu_trial
