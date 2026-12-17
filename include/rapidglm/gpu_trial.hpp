#pragma once
#include "resampling.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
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
    std::size_t targets = 32, scores = 262144;
    bool pinned = false, counts = true;
    CrtMemory memory = CrtMemory::automatic;
    bool gasperini_tier2 = false;
};
extern CrtTuning crt_tuning;
void configure_crt();
#ifdef RAPIDGLM_CUDA_C_API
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
bool assignments_allowed(const Matrix &x, const FitOptions &o);
std::vector<Vector> fit_assignments(const Matrix &x, const Vector &xy);
bool fit_allowed(const Matrix &x, const FitOptions &o);
std::vector<FitResult> fit_nulls(const Matrix &x, const FitOptions &o, const Vector &packed,
                                 const Vector &offsets, bool conditional);
void rejected_fit();
void compact_response(const Matrix &x, const FitResult &fit);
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
struct CrtJob {
    std::shared_ptr<const detail::HazardLine> line;
    const ResampleOptions *options;
    double statistic;
    bool discovery;
#ifdef RAPIDGLM_ADAPTIVE_BENCHMARK
    std::size_t pair_index = 0;
#endif
};
#ifdef RAPIDGLM_ADAPTIVE_BENCHMARK
// The benchmark configures these between screening and confirmation.
struct BoundaryPlan {
    enum Stage { off, select, confirm } stage = off;
    std::vector<std::size_t> checkpoints, min_count, budgets;
    std::vector<std::uint32_t> million;
};
inline BoundaryPlan boundary;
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
