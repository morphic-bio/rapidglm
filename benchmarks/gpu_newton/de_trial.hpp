#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>

namespace gpu_newton {
struct DeStats {
    std::size_t gene_searches = 0, gene_retries = 0, map_searches = 0, map_retries = 0;
    std::size_t tmm_samples = 0, tmm_retries = 0;
};
inline bool use_cuda() {
    const char *s = std::getenv("RAPIDGLM_DE");
    if (!s || std::string(s) == "cpu")
        return false;
    if (std::string(s) == "cuda")
        return true;
    throw std::invalid_argument("RAPIDGLM_DE expects cpu or cuda");
}
void initialize();
// Shared library calls supply a per-call record. Only the CLI reads RAPIDGLM_DE.
inline bool enabled(DeStats *stats) {
#ifdef RAPIDGLM_CUDA_C_API
    return stats != nullptr;
#else
    (void)stats;
    return use_cuda();
#endif
}
// Keep the future local to the command. On input errors its destructor
// joins the worker before CUDA runtime teardown starts.
inline std::future<void> start_context() {
    if (use_cuda())
        return std::async(std::launch::async, initialize);
    return {};
}
struct Timer {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start = Clock::now();
    void mark(const char *label) {
#ifdef RAPIDGLM_CUDA_C_API
        (void)label;
#else
        fprintf(stderr, "wall %s %.6f\n", label,
                std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        start = Clock::now();
#endif
    }
};
int tmm(int n, int g, const double *counts, const double *sizes, double trim_m, double trim_a,
        unsigned char *mask);
// Shared binary design, counts and fitted means for gene and MAP passes.
class DispersionBatch {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    DispersionBatch(int n, int p, int genes, const double *x);
    ~DispersionBatch();
    void upload(const double *counts, const double *means);
    void run(const double *seed, double prior_variance, double lo, double hi, double *result);
};
} // namespace gpu_newton
