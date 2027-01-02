#pragma once
#include "resampling.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <utility>
#include <vector>

namespace rapidglm::gpu_trial {
// The optional CUDA shared library also uses the CRT backend.
enum class Mode { cpu, nb, crt, gaussian };
extern std::atomic<Mode> mode;
enum class CrtMode { original, sums, project, resident, packed, fused };
extern CrtMode crt_mode;
extern bool philox_hazard;
// Set once in the CLI before starting workers.
enum class CrtMemory { automatic, single, grouped };
struct CrtTuning {
    std::size_t targets = 64, scores = 1048576;
    bool pinned = true, counts = true;
    CrtMemory memory = CrtMemory::automatic;
    bool gasperini_tier2 = false;
    // NVRTC and the host projection tile must use the same leading dimension.
    bool seven_columns = false;
};
extern CrtTuning crt_tuning;
// Without large batches the limits are 32 targets, 262,144 scores and ordinary host memory.
void configure_crt(bool large_batch = true);
// A large score buffer can be what keeps a run off a device with little free
// memory. Return to the smaller limits, unless a variable sets the scores.
bool shrink_batches();
#ifdef RAPIDGLM_CUDA_C_API
// Drops an error that earlier work left on the calling thread, in this library or
// in another user of the same CUDA runtime.
void clear_error() noexcept;
// Called under the C API's exclusive application lock, outside worker regions.
void begin_screen();
void end_screen() noexcept;
struct QtlStats {
    std::uint64_t permutations, batches, scores, shuffles;
};
QtlStats qtl_stats();
struct CrtStats {
    std::uint64_t draws, batches, counted_pairs, cache_passes, largest_cache_bytes;
};
CrtStats crt_stats();
struct FitStats {
    std::size_t null_attempts, null_retries, assignment_attempts, assignment_retries;
};
FitStats fit_stats();
void clear_fits() noexcept;
#endif
#ifdef RAPIDGLM_GPU_FITS
enum class FitMode { cpu, generic, specialized, compact };
extern FitMode fit_mode;
extern bool binomial_assignments;
// Sets both from RAPIDGLM_GPU_FIT and RAPIDGLM_GPU_ASSIGNMENT for the current
// mode. Unset: the GPU fits (compact CRT nulls and binomial assignment fits, or
// specialized QTL nulls). The value cpu selects the CPU. A library caller's
// environment can hold the settings of both kinds of call: shared_environment
// ignores a value that applies only to the other one.
void configure_fits(bool shared_environment = false);
// Effect fits on the GPU: the model of the tested indicator added to x. They are
// on whenever GPU null fits are.
bool effects_allowed(const Matrix &x, const FitOptions &o);
struct Effect {
    // Natural-log coefficient of the indicator; NaN: fit this pair on the CPU.
    double estimate = nan, standard_error = nan;
};
// Writes a pair's cells, one word each: the count, with the indicator in the top
// bit. False if a count does not fit. Called from several threads.
using EffectCells = std::function<bool(std::size_t pair, std::uint32_t *cells)>;
// starts holds each pair's null fit. A pair without a usable one, a fit that does
// not converge and pairs left when device memory runs out come back as NaN.
// legacy_stop (legacy_gpu): a fit whose counts or assignments are all zero in a
// group of cells has a coefficient that runs to minus infinity. It returns the
// first point that met the package's deviance rule, and stays on the device.
// So does a pair whose Poisson fit shows no overdispersion: the device applies
// the rule of fit(), with its second start and the Poisson limit.
std::vector<Effect> fit_effects(const Matrix &x, const FitOptions &o,
                                const std::vector<const FitResult *> &starts,
                                const EffectCells &cells, int threads, bool legacy_stop = false);
// Frees the device memory of the null fits.
void release_fits() noexcept;
bool assignments_allowed(const Matrix &x, const FitOptions &o);
std::vector<Vector> fit_assignments(const Matrix &x, const Vector &xy, bool legacy_stop = false);
bool fit_allowed(const Matrix &x, const FitOptions &o);
// legacy_size: the conditional fit with SCEPTRE 0.99.0's estimate of the size
// (legacy::size_parameter) in place of the maximum-likelihood value.
std::vector<FitResult> fit_nulls(const Matrix &x, const FitOptions &o, const Vector &packed,
                                 const Vector &offsets, bool conditional, bool legacy_size = false);
void rejected_fit();
// Each worker keeps the design of one call on the device. A call takes a new
// number, because a later call can hold another design at the same address.
std::uint64_t next_design();
void compact_response(std::uint64_t design, const Matrix &x, const FitResult &fit);
double compact_statistic(const Matrix &x, const FitResult &fit,
                         const BinaryScoreWorkspace &workspace,
                         const std::vector<std::size_t> &selected);
void write_fit_record(std::ostream &out);
#endif
void report();
void write_record(std::ostream &out);
// Row-major projected genotypes and scaled permutation responses.
void gaussian_genotypes(const float *g, const double *inverse_info, int n, int m);
bool gaussian_permutations(const double *y, const double *q, int n, int p, int m,
                           const Stream &stream, double norm, double centre, double cutoff,
                           std::size_t total, std::vector<double> &maxima);
void gaussian_maxima(const float *residual, int n, int m, int count, double *maxima);
void genotypes(const double *g, int n, int m);
const Vector &screen(const Matrix &x, const std::vector<const FitResult *> &nulls,
                     const std::vector<const detail::Cholesky *> &factors, const Vector &g,
                     std::size_t m);
void response(const double *cells, int n, int stride);
// Concurrent worker durations, distinct from elapsed wall time.
struct LegacyTimer {
    enum Phase { fit, sample, score };
    Phase phase;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~LegacyTimer();
};
struct LegacyTable;
std::shared_ptr<const LegacyTable> legacy_table(const CachedDraws &);
ResampleResult legacy_crt(const BinaryScoreWorkspace &, const LegacyTable &,
                          const ResampleOptions &, double observed, bool upload_response);
const char *fractional_limit(std::size_t n, std::size_t columns, int threads);
ResampleResult fractional_crt(const BinaryScoreWorkspace &, const Sampler &,
                              const ResampleOptions &, double observed, bool upload_response);
struct CrtJob {
    std::shared_ptr<const detail::HazardLine> line;
    const ResampleOptions *options;
    double statistic;
    bool discovery;
#ifdef RAPIDGLM_GPU_ADAPTIVE
    std::size_t pair_index = 0;
#endif
};
// The fused kernel also draws the cells of a target one by one: gpu_direct,
// and legacy_gpu for a target assigned in a sixteenth of the cells or more.
inline bool direct_enabled = false;
#ifdef RAPIDGLM_GPU_ADAPTIVE
// The adaptive workflow configures these between screening and confirmation.
struct BoundaryPlan {
    enum Stage { off, select, confirm } stage = off;
    std::vector<std::size_t> checkpoints, min_count, budgets;
    std::vector<std::uint32_t> million;
    // A negative line leaves fixed-budget confirmation and ordinary BH unchanged.
    double frozen_line = -1.;
    std::vector<int> pass, fail;
    std::vector<std::vector<int>> trace;
};
inline BoundaryPlan boundary;
inline constexpr std::size_t calibration_draws = 199999;
inline bool retaining_prefix(const ResampleOptions &o) {
    return o.retain_null && boundary.stage == BoundaryPlan::confirm;
}

// Checkpoints partition [0, depth) even when a tile loses screened controls.
inline void retain_scores(ResampleResult &result, const double *scores, std::size_t first,
                          std::size_t length, std::size_t end) {
    auto &prefix = result.null_statistics;
    require(prefix.size() == first && first + length <= end && end <= calibration_draws,
            "invalid confirmation prefix");
    prefix.reserve(end);
    prefix.insert(prefix.end(), scores, scores + length);
}
inline const char *cpu_reason = nullptr;

// Keep both backends on identical pilot and confirmation stopping rules.
inline bool continue_at(std::size_t index, bool discovery, std::size_t stage, std::uint32_t count,
                        double p) {
    const auto end = boundary.checkpoints.at(stage);
    if (boundary.stage == BoundaryPlan::select)
        return end < boundary.checkpoints.back() && count < boundary.min_count.at(stage);
    if (boundary.frozen_line >= 0) {
        require(discovery, "dynamic confirmation requires discovery pairs");
        boundary.trace.at(index).at(stage) = int(count);
        return int(count) > boundary.pass.at(stage) && int(count) < boundary.fail.at(stage) &&
               end < boundary.checkpoints.back();
    }
    const auto budget = boundary.budgets.at(index);
    if (discovery && end == 999999)
        boundary.million.at(index) = count;
    require(budget >= end, "skipped confirmation checkpoint");
    return end < budget && (discovery || end != 499 || p <= 0.02);
}

// Stream the same draw IDs through the ordinary CPU sampler when even
// one device working set per worker cannot fit. Never restart a stage.
inline ResampleResult host_adaptive(const BinaryScoreWorkspace &model, const Sampler &sampler,
                                    const ResampleOptions &o, double observed, std::size_t index,
                                    bool discovery) {
    detail::BinaryDrawBatch draw(model, sampler);
    const Stream stream{o.seed, o.test_id};
    ResampleResult r;
    std::array<double, 256> scores;
    std::uint32_t left = 0, right = 0;
    std::size_t first = 0;
    for (std::size_t stage = 0; stage < boundary.checkpoints.size(); ++stage) {
        const auto end = boundary.checkpoints[stage];
        while (first < end) {
            const auto n = std::min(end - first, scores.size());
            draw(stream, first, n, scores.data());
            if (retaining_prefix(o) && end <= calibration_draws)
                retain_scores(r, scores.data(), first, n, end);
            for (std::size_t i = 0; i < n; ++i) {
                require(std::isfinite(scores[i]), "nonfinite null statistic");
                left += scores[i] <= observed;
                right += scores[i] >= observed;
            }
            first += n;
        }
        const auto count = std::min(left, right);
        const auto p = std::min(1., 2 * ((count + 1.) / (end + 1.)));
        if (!continue_at(index, discovery, stage, count, p)) {
            r.valid = true;
            r.statistic = observed;
            r.draws = end;
            r.p_value = p;
            return r;
        }
    }
    throw std::logic_error("missing final adaptive checkpoint");
}
#endif
struct CrtCache;
using CrtTableGroup = std::vector<const detail::HazardLine *>;
struct CrtCachePlan {
    std::vector<CrtTableGroup> groups;
    std::vector<std::size_t> pass_by_target;
};
CrtCachePlan
plan_crt_cache(std::size_t targets,
               const std::vector<std::pair<std::size_t, const detail::HazardLine *>> &ranked);
std::shared_ptr<const CrtCache> prepare_crt_cache(const CrtTableGroup &group);
std::vector<ResampleResult> crt(const BinaryScoreWorkspace &w, const std::vector<CrtJob> &jobs,
                                const CrtCache *cache);
} // namespace rapidglm::gpu_trial
