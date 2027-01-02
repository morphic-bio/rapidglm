#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

// Batched CUDA solvers for dense count models and binary assignment designs.
// Fits share X and optionally offsets. No prior weights, penalization or row sampling.
namespace gpu_newton {
constexpr int max_p = 43;
constexpr int resident_rows = 640;
enum Model { poisson, fixed, joint };
enum Policy { products, split, fused, longer125, longer150, tuned, mixed, resident };
// The application paths return compact null fits. The scoring code
// constructs its own weighted factor. Only the direct benchmark needs SEs.
// legacy is conditional with SCEPTRE 0.99.0's estimate of the size in place
// of the maximum-likelihood value: its start, steps, tolerance and bounds.
enum class Task { direct, permutation, conditional, legacy };
// The bounds, the absolute tolerance of a step and the steps of one estimate.
constexpr double legacy_size_min = .01, legacy_size_max = 1000., legacy_size_tolerance = 0x1p-13;
constexpr int legacy_size_steps = 48;
// glm.fit's stopping rule, which the package's fits use: the deviance changes
// by less than this share of itself. A fit of the legacy task that fails after
// it met the rule returns the first point that met it (see settle()).
constexpr double legacy_deviance_tolerance = 1e-8;
constexpr int legacy_assignment_steps = 25;
struct Result {
    double beta[max_p], se[max_p], theta, loglik;
    int status, steps, retries, evaluations;
};
// Device memory could not be allocated. Callers use less, or the CPU.
struct OutOfMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// Free memory of the current device.
std::size_t free_memory();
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
    // Conditional NB, legacy included, has one common offset vector.
    void nulls(Task task, bool specialized, const double *x, const double *offset,
               const double *responses, const double *inverse_xtx, Result *out);
    Times run(Model model, Policy policy, const double *x, const double *offset,
              const double *responses, const double *inverse_xtx, Result *out,
              bool profile = false);
};

// Negative-binomial fits, with ML dispersion, of q shared columns (1 to 7) and
// an indicator of each fit's own, last. Every fit has n cells of 32-bit words:
// the count, with the indicator in the top bit.
class Effects {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    // Device bytes: the shared part, and for each fit of a batch.
    static std::size_t shared_bytes(int n, int q);
    static std::size_t fit_bytes(int n, int q);
    // x is row-major n by q.
    Effects(int n, int q, int capacity, const double *x, const double *offset);
    ~Effects();
    // Start at beta[0..q) and theta of each result, with indicator coefficient 0.
    // out gets the estimates, standard errors and a status, 0 if converged.
    // legacy_stop: a fit may stop by the package's deviance rule, as the fits
    // of the legacy task, and a pair whose Poisson fit shows no overdispersion
    // is fitted here by the rule of the CPU fit(), whose second start has the
    // Poisson coefficients and cold_theta. Such a pair may come back at the
    // Poisson limit, with theta at its upper bound and status 0.
    void fit(int m, const std::uint32_t *cells, const Result *start, Result *out,
             bool legacy_stop = false, double cold_theta = 10);
};
// Host memory for uploads: page-locked where the system allows it.
class Staging {
    std::uint32_t *pinned = nullptr;
    std::vector<std::uint32_t> pageable;

  public:
    explicit Staging(std::size_t count);
    ~Staging();
    Staging(const Staging &) = delete;
    Staging &operator=(const Staging &) = delete;
    std::uint32_t *data() {
        return pinned ? pinned : pageable.data();
    }
};

// Bernoulli logit assignment fits share an unweighted design with a leading
// intercept. Each row of xy contains a target's X'y in design column order.
constexpr int assignment_columns = 7, assignment_batch = 4096;
struct Assignment {
    double beta[assignment_columns];
    int status, evaluations; // zero status means converged, otherwise retry on CPU
};
// legacy_stop: a fit that fails after it met the package's deviance rule
// returns the first point that met it, and no fitted value is too extreme.
void assignments(int n, int p, int count, const double *x, const double *xy, Assignment *out,
                 bool legacy_stop = false);
} // namespace gpu_newton
