#pragma once
#include <memory>
#include <vector>

// Batched CUDA solvers for dense count models and binary assignment designs.
// Fits share X and optionally offsets. No prior weights, penalization or row sampling.
namespace gpu_newton {
constexpr int max_p = 43;
constexpr int resident_rows = 640;
enum Model { poisson, fixed, joint };
enum Policy { products, split, fused, longer125, longer150, tuned, mixed, resident };
// The two application paths return compact null fits. The scoring code
// constructs its own weighted factor. Only the direct benchmark needs SEs.
enum class Task { direct, permutation, conditional };
struct Result {
    double beta[max_p], se[max_p], theta, loglik;
    int status, steps, retries, evaluations;
};
struct Times {
    double upload_ms = 0, fit_ms = 0, download_ms = 0;
    double reduce_ms = 0, solve_ms = 0;
    int rounds = 0;
};
class Solver {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    Solver(int n, int p, int count);
    ~Solver();
    // For permutations, offsets and counts are both response-major.
    // Conditional NB has one common offset vector.
    void nulls(Task task, bool specialized, const double *x, const double *offset,
               const double *responses, const double *inverse_xtx, Result *out);
#ifdef RAPIDGLM_ADAPTIVE_BENCHMARK
    // Benchmark only. Six shared covariates plus one fit-specific indicator.
    // y and g are fit-major. The null coefficients and dispersion are per fit.
    void effects(const double *x, const double *off, const double *y, const unsigned char *g,
                 const Result *start, Result *out);
#endif
    Times run(Model model, Policy policy, const double *x, const double *offset,
              const double *responses, const double *inverse_xtx, Result *out,
              bool profile = false);
};

// Bernoulli logit assignment fits share an unweighted design with a leading
// intercept. Each row of xy contains a target's X'y in design column order.
constexpr int assignment_columns = 6, assignment_batch = 4096;
struct Assignment {
    double beta[assignment_columns];
    int status, evaluations; // zero status means converged, otherwise retry on CPU
};
void assignments(int n, int p, int count, const double *x, const double *xy, Assignment *out);
} // namespace gpu_newton
