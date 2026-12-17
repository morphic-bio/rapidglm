// Bridge between the batched CUDA solver and application scoring.
// Both modes retain the CPU's exceptional and boundary fit paths.
#include "solver.hpp"
#include <atomic>
#include <mutex>
#include <ostream>
#include <rapidglm/gpu_trial.hpp>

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

std::vector<Vector> fit_assignments(const Matrix &x, const Vector &xy) {
    require(x.cols && xy.size() % x.cols == 0, "invalid assignment sufficient statistics");
    const auto count = xy.size() / x.cols;
    std::vector<Vector> result(count);
    for (std::size_t base = 0; base < count; base += gpu_newton::assignment_batch) {
        const auto k = std::min<std::size_t>(count - base, gpu_newton::assignment_batch);
        std::vector<gpu_newton::Assignment> fits(k);
        gpu_newton::assignments(x.rows, x.cols, k, x.values.data(), xy.data() + base * x.cols,
                                fits.data());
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
    }
    return result;
}

void rejected_fit() {
    ++rejected;
}

// Return compact fits. All other entries keep their failure status and are
// fitted by the original CPU code. Responses are contiguous in each column.
std::vector<FitResult> fit_nulls(const Matrix &x, const FitOptions &o, const Vector &packed,
                                 const Vector &offsets, bool conditional) {
    const auto n = x.rows, p = x.cols, k = packed.size() / n;
    require(k && packed.size() == n * k && offsets.size() == (conditional ? n : n * k),
            "invalid CUDA null batch");
    const auto inverse = o.design->check.inverse();
    std::vector<gpu_newton::Result> out(k);
    {
        // Only the solver uses the default stream. Other CPU workers can
        // rescore earlier fits or submit screens on their nonblocking streams.
        auto &w = workspace;
        std::lock_guard<std::mutex> lock(w.mutex);
        if (!w.solver || w.n != n || w.p != p || w.count != k) {
            w.solver.reset();
            w.solver = std::make_unique<gpu_newton::Solver>(n, p, k);
            w.n = n;
            w.p = p;
            w.count = k;
        }
        const auto task =
            conditional ? gpu_newton::Task::conditional : gpu_newton::Task::permutation;
        w.solver->nulls(task, fit_mode != FitMode::generic, x.values.data(), offsets.data(),
                        packed.data(), inverse.values.data(), out.data());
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
