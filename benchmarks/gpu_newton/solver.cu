#include "nb_cuda.cuh"
#include "solver.hpp"
#include <algorithm>
#include <cmath>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace gpu_newton {
namespace {
void check(cublasStatus_t rc) {
    if (rc == CUBLAS_STATUS_ALLOC_FAILED) {
        cudaGetLastError();
        throw OutOfMemory("cuBLAS could not allocate device memory");
    }
    if (rc != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS error " + std::to_string(int(rc)));
}
struct Event {
    cudaEvent_t event;
    Event() {
        check(cudaEventCreate(&event));
    }
    ~Event() {
        cudaEventDestroy(event);
    }
    void record() {
        check(cudaEventRecord(event));
    }
    double since(const Event &earlier) {
        float ms;
        check(cudaEventSynchronize(event));
        check(cudaEventElapsedTime(&ms, earlier.event, event));
        return ms;
    }
};
struct Blas {
    cublasHandle_t h;
    Blas() {
        check(cublasCreate(&h));
        check(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));
    }
    ~Blas() {
        cublasDestroy(h);
    }
};
struct State {
    Result fit;
    double base[max_p], direction[max_p];
    double log_factorial, previous, base_theta, step, du, change;
    int age;
    bool pending, held, approximate;
    int above[64];
    // legacy_stop: the first point of a stage that met the package's deviance
    // rule, with the pilot's two moment sums there.
    double kept[max_p], kept_theta, kept_loglik, kept_moment[2];
    bool legacy_stop, saved;
};
constexpr int block = 128;
constexpr double tolerance = 1e-9;
constexpr int scalar = 5;
__host__ __device__ constexpr int tri(int p) {
    return p * (p + 1) / 2;
}
__host__ __device__ constexpr int width(int p) {
    return scalar + 2 * p + tri(p);
}
// Reduce independent registers across a block with one shared-memory barrier.
template <int threads = block, int K>
__device__ void collapse(double (&v)[K], double *out, int start, int stop) {
    __shared__ double warp[threads / 32][K];
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        double s = warp_sum(v[k]);
        if (lane == 0)
            warp[threadIdx.x / 32][k] = s;
    }
    __syncthreads();
    const int j = threadIdx.x;
    if (j >= start && j < stop) {
        double s = 0;
#pragma unroll
        for (int w = 0; w < threads / 32; ++w)
            s += warp[w][j];
        out[j] = s;
    }
}

__global__ void design(const double *x, int n, int p, double *xt, double *q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    for (int j = 0; j < p; ++j) {
        xt[j * n + i] = x[i * p + j];
        if (q)
            for (int k = 0; k <= j; ++k)
                q[i * tri(p) + tri(j) + k] = x[i * p + j] * x[i * p + k];
    }
}

// RapidGLM's smoothed log-count start, including the shared or per-fit log offset.
__global__ void initialize(const double *y, const double *offset, int n, double *z, State *state,
                           int *ids, bool histogram, bool permuted) {
    int f = blockIdx.x;
    __shared__ double sums[2];
    __shared__ int freq[65];
    if (histogram) {
        if (threadIdx.x <= 64)
            freq[threadIdx.x] = 0;
        __syncthreads();
    }
    double v[2]{};
    y += f * n;
    if (permuted)
        offset += f * n;
    for (int i = threadIdx.x; i < n; i += block) {
        v[0] += y[i];
        if (y[i] > 1 && y[i] <= (histogram ? 64 : 12))
            v[1] += lgamma(1 + y[i]);
        if (histogram && y[i] >= 1 && y[i] <= 64)
            atomicAdd(freq + int(y[i]), 1);
    }
    collapse(v, sums, 0, 2);
    __syncthreads();
    if (!threadIdx.x) {
        ids[f] = f;
        state[f].fit.theta = 10;
        state[f].log_factorial = sums[1];
        if (!(sums[0] > 0))
            state[f].fit.status = 1;
    }
    if (histogram && threadIdx.x < 64) {
        int total = 0;
        for (int i = threadIdx.x + 1; i <= 64; ++i)
            total += freq[i];
        state[f].above[threadIdx.x] = total;
    }
    const double add = 0.1 * sums[0] / n + 0.1;
    for (int i = threadIdx.x; i < n; i += block)
        z[f * n + i] = log((y[i] + add) / 1.1) - offset[i];
}
__global__ void start_beta(const double *inv, const double *rhs, int p, State *state) {
    int j = threadIdx.x, f = blockIdx.x;
    if (j >= p)
        return;
    double v = 0;
    for (int k = 0; k < p; ++k)
        v += inv[j * p + k] * rhs[f * p + k];
    state[f].fit.beta[j] = v;
}

struct Data {
    int n, p;
    bool histogram, permuted;
    const double *xt, *y, *offset;
    double *weights, *scores, *mixed, *partial;
};
enum Pass { likelihood, derivatives, both, fisher };
template <Pass pass>
__device__ __forceinline__ void observation(double eta, double y, double t, Model family,
                                            bool histogram, double *local, double &w, double &score,
                                            double &cross) {
    constexpr bool obj = pass == likelihood || pass == both;
    constexpr bool grad = pass == derivatives || pass == both;
    const double m = exp(eta);

    w = m;
    score = y - m;
    cross = 0;
    if (family == poisson) {
        if (obj)
            local[0] += y <= (histogram ? 64 : 12) ? y * eta - m
                                                   : y * (eta - log(y)) + (y - m) - 0.5 * log(y) -
                                                         log_root_two_pi - stirling(y);
        if (grad) {
            local[3] += m * m;
            local[4] += (y - m) * (y - m) - m;
        }
    } else if (pass == fisher) {
        w = m * t / (t + m);
    } else {
        double u = t / (t + m), v = m / (t + m);
        const double logterm = log1p(m / t);
        if (grad) {
            score *= u;
            w = u * v * (t + y);
            cross = score * v;
            if (family == joint) {
                local[1] += -score - t * logterm;
                local[2] += u * score + t * v;
            }
        }
        if (histogram && y <= 64) {
            if (obj)
                local[0] += y * eta - (t + y) * logterm;
        } else if (family == joint)
            nb_terms<obj, grad>(m, eta, t, y, logterm, local[0], local[1], local[2]);
        else if (obj)
            nb_terms<true, false>(m, eta, t, y, logterm, local[0], local[1], local[2]);
    }
}
// Six-column screens can accumulate the complete gradient and triangle
// in registers. Wider designs use the same row statistics followed by
// cuBLAS products with X and its pairwise column products.
template <bool small, Pass pass, int distribution = -1>
__global__ void evaluate(Data a, const State *states, const int *ids, Model runtime_family) {
    // In the application trial, instantiate separate kernels so the other
    // family's math and its registers disappear from the inner loop.
    const Model family = distribution < 0 ? runtime_family : Model(distribution);
    constexpr int K = small ? width(6) : scalar;

    constexpr bool grad = pass == derivatives || pass == both;
    const int p = small ? 6 : a.p, n = a.n;
    const int b = blockIdx.y, f = ids[b];
    const State &state = states[f];
    const auto &fit = state.fit;
    const double t = fit.theta;
    double local[K]{};
    for (int i = blockIdx.x * block + threadIdx.x; i < n; i += block * gridDim.x) {
        double eta = a.offset[(a.permuted ? f * n : 0) + i];
        double row[small ? 6 : 1];
        for (int j = 0; j < p; ++j) {
            const double x = a.xt[j * n + i];
            if (small)
                row[j] = x;
            eta += x * fit.beta[j];
        }
        double w, score, cross;
        observation<pass>(eta, pass == fisher ? 0 : a.y[f * n + i], t, family, a.histogram, local,
                          w, score, cross);
        if (pass == likelihood)
            continue;
        if (small) {
#pragma unroll
            for (int j = 0; j < 6; ++j) {
                if (grad) {
                    local[scalar + j] += row[j] * score;
                    if (family == joint)
                        local[scalar + 6 + j] += row[j] * cross;
                }
#pragma unroll
                for (int k = 0; k <= j; ++k)
                    local[scalar + 12 + tri(j) + k] += row[j] * row[k] * w;
            }
        } else {
            a.weights[b * n + i] = w;
            if (grad) {
                a.scores[b * n + i] = score;
                if (family == joint)
                    a.mixed[b * n + i] = cross;
            }
        }
    }
    collapse(local, a.partial + (b * gridDim.x + blockIdx.x) * K, pass == derivatives ? 1 : 0,
             pass == likelihood ? 1 : K);
}
template <int K> __global__ void merge(const double *partial, int segments, double *stats, int ld) {
    int j = threadIdx.x, f = blockIdx.x;
    if (j >= K)
        return;
    double v = 0;
    for (int i = 0; i < segments; ++i)
        v += partial[(f * segments + i) * K + j];
    stats[f * ld + j] = v;
}

// For integer y <= 64, sum over each distinct count increment once per
// response. above[j] is the number of small counts greater than j.
__global__ void add_histogram(const State *states, const int *ids, double *stats, int ld) {
    int f = blockIdx.x;
    const State &s = states[ids[f]];
    const double t = s.fit.theta;
    double v[3]{};
    if (threadIdx.x < 64) {
        double j = threadIdx.x;
        const int count = s.above[threadIdx.x];
        if (count) {
            double r = t / (t + j);
            v[0] = count * log1p(j / t);
            v[1] = count * r;
            v[2] = -count * r * r;
        }
    }
    __shared__ double partial[3];
    collapse(v, partial, 0, 3);
    __syncthreads();
    if (threadIdx.x < 3)
        stats[f * ld + threadIdx.x] += partial[threadIdx.x];
}

__global__ void narrow(const double *d, float *s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        s[i] = float(d[i]);
}
__global__ void widen(const float *s, double *d, int rows, int cols, int ld) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * cols)
        d[(i / rows) * ld + i % rows] = s[i];
}

// Keep an accepted point and the proposed direction on the device. A rejected
// long step always retries the unit step before ordinary step halving.
__device__ void propose(State &s, int p) {
    for (int j = 0; j < p; ++j)
        s.fit.beta[j] = s.base[j] + s.step * s.direction[j];
    if (s.du != 0)
        s.fit.theta = fmin(1e8, fmax(1e-6, exp(log(s.base_theta) + s.step * s.du)));
    s.pending = true;
}
// The package's fits stop on the deviance alone (glm.fit). Where the counts
// are all zero in a group of cells, the group's coefficient runs to minus
// infinity: the fitted means settle, the coefficients never do, and the fit
// ends here in a failure status. A fit of the legacy task then returns the
// first point that met the package's rule, as converged. True if it did.
__device__ bool settle(State &s, int p, bool pilot) {
    if (!s.legacy_stop || !s.saved)
        return false;
    for (int j = 0; j < p; ++j)
        s.fit.beta[j] = s.kept[j];
    s.fit.theta = s.kept_theta;
    s.fit.loglik = s.kept_loglik;
    s.fit.status = 0;
    s.pending = s.saved = false;
    if (pilot) {
        const double t = s.kept_moment[1] > 0 ? s.kept_moment[0] / s.kept_moment[1] : 1e8;
        if (!(t > 1e-6 && t < 1e8))
            s.fit.status = 3;
        else
            s.fit.theta = t;
        s.age = 0;
    }
    return true;
}
__device__ bool accept(State &s, const double *v, int p, bool pilot) {
    if (s.fit.status)
        return false;
    ++s.fit.evaluations;
    const double ll = v[0] - s.log_factorial;
    if (!isfinite(ll) || (s.pending && ll < s.previous - 1e-12 * (1 + fabs(s.previous)))) {
        if (!s.pending || s.step < 0x1p-38) {
            s.fit.status = 2;
            settle(s, p, pilot);
            return false;
        }
        ++s.fit.retries;
        s.step = s.step > 1 ? 1 : 0.5 * s.step;
        propose(s, p);
        return false;
    }
    s.fit.loglik = ll;
    if (s.legacy_stop && !s.saved && s.pending && !s.held && !s.approximate && s.step == 1 &&
        2 * fabs(ll - s.previous) < legacy_deviance_tolerance * (0.1 + fabs(ll))) {
        s.saved = true;
        for (int j = 0; j < p; ++j)
            s.kept[j] = s.fit.beta[j];
        s.kept_theta = s.fit.theta;
        s.kept_loglik = ll;
        s.kept_moment[0] = pilot ? v[3] : 0;
        s.kept_moment[1] = pilot ? v[4] : 0;
    }
    if (s.pending && !s.held && !s.approximate && s.step == 1 && s.change < tolerance &&
        2 * fabs(ll - s.previous) < tolerance * (0.1 + fabs(ll))) {
        s.pending = false;
        if (pilot) {
            const double t = v[4] > 0 ? v[3] / v[4] : 1e8;
            if (!(t > 1e-6 && t < 1e8))
                s.fit.status = 3;
            else
                s.fit.theta = t;
            s.age = 0;
        }
        return false;
    }
    s.pending = false;
    s.previous = ll;
    if (++s.age > 100) {
        s.fit.status = 4;
        settle(s, p, pilot);
        return false;
    }
    return true;
}
// The fits of the legacy task and of its effects may stop by the package's rule.
__global__ void legacy_stop_all(State *states, int count) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f < count)
        states[f].legacy_stop = true;
}

// In a SCEPTRE null only log(theta) varies after the Poisson pilot.
// Cache the fitted means by original response, even as the active list shrinks.
__global__ void freeze_means(const State *states, const double *xt, const double *offset, int n,
                             int p, double *mu) {
    const int f = blockIdx.y;
    for (int i = blockIdx.x * block + threadIdx.x; i < n; i += block * gridDim.x) {
        double eta = offset[i];
        for (int j = 0; j < p; ++j)
            eta += xt[j * n + i] * states[f].fit.beta[j];
        mu[f * n + i] = exp(eta);
    }
}

// Only three reductions per candidate instead of rebuilding the coefficient
// gradient, cross terms, and information matrix at the same coefficients.
__global__ void conditional_rows(const State *states, const int *ids, const double *mu,
                                 const double *counts, int n, bool histogram, double *partial) {
    const int b = blockIdx.y, f = ids[b];
    const double t = states[f].fit.theta;
    double v[3]{};
    for (int i = blockIdx.x * block + threadIdx.x; i < n; i += block * gridDim.x) {
        const double m = mu[f * n + i], y = counts[f * n + i];
        const double u = t / (t + m), score = u * (y - m), logterm = log1p(m / t);
        v[1] += -score - t * logterm;
        v[2] += u * score + t * (m / (t + m));
        if (histogram && y <= 64)
            v[0] += (y == 0 ? 0 : y * log(m)) - (t + y) * logterm;
        else
            nb_terms<true, true>(m, log(m), t, y, logterm, v[0], v[1], v[2]);
    }
    collapse(v, partial + (b * gridDim.x + blockIdx.x) * 3, 0, 3);
}

__global__ void conditional_step(State *states, const int *ids, const double *stats, int ld,
                                 int count, int *next, int *remaining) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int f = ids[i];
    State &s = states[f];
    const double *v = stats + i * ld;
    // A zero-width proposal holds the Poisson coefficients fixed, including
    // when accept() retries a shorter step.
    if (accept(s, v, 0, false)) {
        const double g = v[1], h = g + v[2];
        if (!isfinite(g) || !isfinite(h)) {
            s.fit.status = 6;
            return;
        }
        if (fabs(g) < 1e-10)
            return;
        s.base_theta = s.fit.theta;
        s.du = h < 0 ? fmin(2., fmax(-2., -g / h)) : (g > 0 ? 1. : -1.);
        s.change = fabs(s.du);
        s.step = 1;
        ++s.fit.steps;
        propose(s, 0);
    }
    if (!s.fit.status && s.pending)
        next[atomicAdd(remaining, 1)] = f;
}

// SCEPTRE 0.99.0's size of the conditional negative binomial, in the order of
// legacy::size_parameter: Newton steps in the size itself from
// n / sum((y / mu - 1)^2), first on the likelihood, then on the moment
// equation, each for at most legacy_size_steps steps and stopped by a step of
// at most legacy_size_tolerance; the value is then bounded. With neither
// estimate the bounded start is returned. The sums over cells stay here.
__global__ void legacy_size_start(State *states, const double *mu, const double *counts, int n,
                                  int *ids, int *remaining) {
    const int f = blockIdx.x;
    double v[1]{};
    for (int i = threadIdx.x; i < n; i += block) {
        const double e = counts[f * n + i] / mu[f * n + i] - 1;
        v[0] += e * e;
    }
    __shared__ double error;
    collapse(v, &error, 0, 1);
    __syncthreads();
    if (threadIdx.x)
        return;
    State &s = states[f];
    // The pilot's own moment start is not used, so its range does not apply.
    if (s.fit.status == 3)
        s.fit.status = 0;
    if (s.fit.status)
        return;
    const double start = n / error;
    s.base_theta = start;
    s.age = 0;
    s.held = s.pending = false;
    if (!isfinite(start)) {
        s.fit.theta = legacy_size_max;
        return;
    }
    s.fit.theta = start;
    s.pending = true;
    ids[atomicAdd(remaining, 1)] = f;
}

// digamma and trigamma of a positive argument to the rounding of a double: the
// recurrence up to 20, then the asymptotic series.
__device__ double legacy_digamma(double x) {
    double r = 0;
    for (; x < 20; x += 1)
        r -= 1 / x;
    const double f = 1 / (x * x);
    return r + log(x) - .5 / x -
           f * (1. / 12 - f * (1. / 120 - f * (1. / 252 - f * (1. / 240 - f * (1. / 132)))));
}
__device__ double legacy_trigamma(double x) {
    double r = 0;
    for (; x < 20; x += 1)
        r += 1 / (x * x);
    const double f = 1 / (x * x);
    return r + 1 / x + .5 * f +
           f / x * (1. / 6 - f * (1. / 30 - f * (1. / 42 - f * (1. / 30 - f * (5. / 66)))));
}

// The score and the information of the likelihood in the size, each cell's
// term as legacy::size_parameter and the package form it: from digamma and
// trigamma values, log(t) + 1 and log(t + mu). These are numbers of about 7,
// and the term left after they cancel is far smaller once the size is large,
// so the rounding of a double stays in the sums. Where the likelihood has its
// maximum at a size of about 100 or more, a step of that rounding is above the
// package's tolerance: the package finds no likelihood estimate and goes on to
// the moment equation. Sums without the cancellation (conditional_rows)
// converge there, to another size. The device keeps the package's form so that
// it takes the package's route.
__global__ void legacy_likelihood_rows(const State *states, const int *ids, const double *mu,
                                       const double *counts, int n, double *partial) {
    const int b = blockIdx.y, f = ids[b];
    const double t = states[f].fit.theta, log_t = log(t);
    __shared__ double psi[65], tri[65];
    if (threadIdx.x <= 64) {
        psi[threadIdx.x] = legacy_digamma(t + threadIdx.x);
        tri[threadIdx.x] = legacy_trigamma(t + threadIdx.x);
    }
    __syncthreads();
    double v[3]{};
    for (int i = blockIdx.x * block + threadIdx.x; i < n; i += block * gridDim.x) {
        const double y = counts[f * n + i], a = t + y, c = t + mu[f * n + i];
        const bool listed = y <= 64 && y == floor(y);
        const double digamma = listed ? psi[int(y)] : legacy_digamma(a);
        const double trigamma = listed ? tri[int(y)] : legacy_trigamma(a);
        v[1] += digamma - psi[0] + log_t + 1 - log(c) - a / c;
        v[2] += tri[0] - trigamma - 1 / t + 2 / c - a / (c * c);
    }
    collapse(v, partial + (b * gridDim.x + blockIdx.x) * 3, 0, 3);
}

// The two sums of the moment equation at the current size.
__global__ void legacy_moment_rows(const State *states, const int *ids, const double *mu,
                                   const double *counts, int n, double *partial) {
    const int b = blockIdx.y, f = ids[b];
    const double t = states[f].fit.theta;
    double v[3]{};
    for (int i = blockIdx.x * block + threadIdx.x; i < n; i += block * gridDim.x) {
        const double m = mu[f * n + i], e = counts[f * n + i] - m, s = t + m;
        v[1] += e * e / (m + m * m / t);
        v[2] += e * e / (s * s);
    }
    collapse(v, partial + (b * gridDim.x + blockIdx.x) * 3, 0, 3);
}

// One step of one estimate: the step in the size is score / info.
template <bool moments>
__global__ void legacy_size_step(State *states, const int *ids, const double *stats, int ld,
                                 int count, double df, int *next, int *remaining) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int f = ids[i];
    State &s = states[f];
    const double *v = stats + i * ld;
    double t = s.fit.theta;
    const double score = moments ? df - v[1] : v[1];
    const double info = v[2];
    ++s.fit.evaluations;
    bool failed = !isfinite(info) || info == 0;
    if (!failed) {
        const double change = score / info;
        t += change;
        ++s.fit.steps;
        if (fabs(change) <= legacy_size_tolerance) {
            if (t >= 0 && isfinite(t)) {
                s.fit.theta = fmin(legacy_size_max, fmax(legacy_size_min, t));
                s.held = s.pending = false;
                return;
            }
            failed = true;
        } else {
            t = fabs(t);
            failed = ++s.age >= legacy_size_steps || !(t > 0) || !isfinite(t);
        }
    }
    if (failed) {
        // The likelihood estimate failed: the moment estimate starts again from
        // the first value. After that only the bounded first value is left.
        s.age = 0;
        s.pending = false;
        s.held = !moments;
        s.fit.theta =
            moments ? fmin(legacy_size_max, fmax(legacy_size_min, s.base_theta)) : s.base_theta;
        return;
    }
    s.fit.theta = t;
    next[atomicAdd(remaining, 1)] = f;
}
__global__ void legacy_size_held(const State *states, int count, int *ids, int *remaining) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f < count && !states[f].fit.status && states[f].held)
        ids[atomicAdd(remaining, 1)] = f;
}
// The likelihood at the returned size, with the fits in their own order.
__global__ void legacy_size_finish(State *states, const double *stats, int ld, int count) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= count || states[f].fit.status)
        return;
    states[f].fit.loglik = stats[f * ld] - states[f].log_factorial;
    states[f].held = false;
}

// One block per fit. Factor the scaled information in shared memory, solve
// the score and mixed derivative together, and use the Schur complement
// for a joint update in beta and log theta. In the final pass solve for
// all standard errors using expected information instead of observed.
template <int capacity>
__device__ __forceinline__ void solve_one(State &s, const double *v, int p, Model family,
                                          bool pilot, double first_step, bool approximate,
                                          bool cooperative, bool final_pass, bool initial) {
    const int lane = threadIdx.x;
    auto &fit = s.fit;
    const double *gram = v + scalar + 2 * p;
    __shared__ double l[capacity][capacity], scale[capacity], rhs[2][capacity];
    __shared__ int proceed;
    __shared__ double pivot;
    if (lane == 0) {
        proceed = (initial || final_pass) ? !fit.status : accept(s, v, p, pilot);
    }
    __syncthreads();
    if (!proceed)
        return;
    if (lane < p)
        scale[lane] = sqrt(gram[tri(lane) + lane]);
    __syncthreads();
    if (lane < p)
        for (int j = 0; j <= lane; ++j)
            l[lane][j] = gram[tri(lane) + j] / scale[lane] / scale[j];
    __syncthreads();
    for (int j = 0; j < p; ++j) {
        double a = 0;
        if (lane >= j && lane < p) {
            a = l[lane][j];
            for (int k = 0; k < j; ++k)
                a -= l[lane][k] * l[j][k];
            if (lane == j) {
                if (!(a > 1e-10) || !isfinite(a)) {
                    fit.status = 5;
                    proceed = 0;
                } else {
                    // Keep the pivot separate until every thread has finished
                    // reading the previous columns of the current row.
                    pivot = sqrt(a);
                }
            }
        }
        __syncthreads();
        if (!proceed) {
            if (lane == 0 && !initial && !final_pass)
                settle(s, p, pilot);
            return;
        }
        if (lane >= j && lane < p)
            l[lane][j] = lane == j ? pivot : a / pivot;
        __syncthreads();
    }
    if (final_pass) {
        if (lane < p) {
            // Diagonal of (L L')^-1 is the column norm squared of L^-1.
            double z[capacity], norm = 0;
            for (int j = lane; j < p; ++j) {
                double a = j == lane ? 1 : 0;
                for (int k = lane; k < j; ++k)
                    a -= l[j][k] * z[k];
                z[j] = a / l[j][j];
                norm += z[j] * z[j];
            }
            fit.se[lane] = sqrt(norm) / scale[lane];
        }
        return;
    }
    const bool joint_step = family == joint && !initial;
    if (capacity > 32 && cooperative) {
        // One warp owns each right-hand side. Each lane keeps at most two
        // rows in registers, broadcasting one new solution at a time.
        static_assert(max_p <= 64);
        const int side = lane / 32;
        if (side == 0 || (side == 1 && joint_step)) {
            const int i = lane % 32, k = i + 32;
            const double *source = v + scalar + side * p;
            const double d0 = 1. / l[i][i], d1 = k < p ? 1. / l[k][k] : 0.;
            double a = source[i] / scale[i], b = k < p ? source[k] / scale[k] : 0.;
            for (int j = 0; j < p; ++j) {
                const double pivot_value =
                    __shfl_sync(0xffffffff, j < 32 ? a * d0 : b * d1, j % 32);
                if (i > j)
                    a -= l[i][j] * pivot_value;
                if (k > j && k < p)
                    b -= l[k][j] * pivot_value;
                if (i == j)
                    a = pivot_value;
                if (k == j)
                    b = pivot_value;
            }
            for (int j = p - 1; j >= 0; --j) {
                const double pivot_value =
                    __shfl_sync(0xffffffff, j < 32 ? a * d0 : b * d1, j % 32);
                if (i < j)
                    a -= l[j][i] * pivot_value;
                if (k < j)
                    b -= l[j][k] * pivot_value;
                if (i == j)
                    a = pivot_value;
                if (k == j)
                    b = pivot_value;
            }
            rhs[side][i] = a / scale[i];
            if (k < p)
                rhs[side][k] = b / scale[k];
        }
    } else if (lane == 0 || (lane == 1 && joint_step)) {
        double *r = rhs[lane];
        for (int j = 0; j < p; ++j) {
            double a = v[scalar + lane * p + j] / scale[j];
            for (int k = 0; k < j; ++k)
                a -= l[j][k] * r[k];
            r[j] = a / l[j][j];
        }
        for (int j = p - 1; j >= 0; --j) {
            double a = r[j];
            for (int k = j + 1; k < p; ++k)
                a -= l[k][j] * r[k];
            r[j] = a / l[j][j];
        }
        for (int j = 0; j < p; ++j)
            r[j] /= scale[j];
    }
    __syncthreads();
    if (initial) {
        if (lane < p)
            fit.beta[lane] = rhs[0][lane];
        return;
    }
    if (lane != 0)
        return;
    s.du = 0;
    s.held = false;
    if (joint_step) {
        double g = v[1], h = v[1] + v[2], change = 0;
        for (int j = 0; j < p; ++j) {
            g += v[scalar + p + j] * rhs[0][j];
            h += v[scalar + p + j] * rhs[1][j];
            change = fmax(change, fabs(rhs[0][j]) / (1 + fabs(fit.beta[j])));
        }
        if (!isfinite(g) || !isfinite(h)) {
            fit.status = 6;
            settle(s, p, pilot);
            return;
        }
        if (fabs(g) >= 1e-10) {
            if (h < 0)
                s.du = fmin(2., fmax(-2., -g / h));
            else if (change > sqrt(tolerance))
                s.held = true;
            else
                s.du = g > 0 ? 1 : -1;
        }
    }
    s.base_theta = fit.theta;
    s.change = fabs(s.du);
    for (int j = 0; j < p; ++j) {
        s.base[j] = fit.beta[j];
        s.direction[j] = rhs[0][j] + (joint_step ? s.du * rhs[1][j] : 0.);
        s.change = fmax(s.change, fabs(s.direction[j]) / (1 + fabs(s.base[j])));
    }
    s.step = s.age == 1 ? first_step : 1;
    s.approximate = approximate;
    ++fit.steps;
    propose(s, p);
}

// The application runs a Poisson pilot followed by either joint NB or
// conditional size updates. Fix both the family and the pilot flag for
// these stages so the Poisson solve has just one right-hand side.
template <bool final_pass, int distribution = -1>
__global__ void solve(State *states, const int *ids, int p, const double *stats, Model runtime_family,
                      bool runtime_pilot, double first_step, bool approximate, bool cooperative,
                      int *next, int *count) {
    const Model family = distribution < 0 ? runtime_family : Model(distribution);
    const bool pilot = distribution < 0 ? runtime_pilot : distribution == poisson;
    int f = ids[blockIdx.x];
    State &s = states[f];
    solve_one<max_p>(s, stats + blockIdx.x * width(p), p, family, pilot, first_step, approximate,
                     cooperative, final_pass, false);
    if (!final_pass) {
        __syncthreads();
        if (threadIdx.x == 0 && !s.fit.status && s.pending)
            next[atomicAdd(count, 1)] = f;
    }
}

__device__ Result checked_result(Result r) {
    if (r.theta <= 1.00001e-6 || r.theta >= 1e8 / 1.00001)
        r.status = 7;
    return r;
}

// A single launch for the entire NB fit. One block owns a response until
// it has standard errors or a failure status. The general solver instead
// splits a response over many blocks and compacts active columns each round.
template <int P> constexpr int nb_threads = P == 6 ? 384 : 256;
template <int P, Model NB>
__global__ void __launch_bounds__(nb_threads<P>, (P == 6 ? 1 : 2))
    nb_resident(const double *x, const double *y, const double *offset, int n, Result *out) {
    constexpr int resident_threads = nb_threads<P>;
    static_assert(NB == joint || NB == fixed);
    static_assert(P == 6 || P == max_p);
    constexpr bool small = P == 6;
    constexpr int K = small ? width(P) : scalar;
    const int tid = threadIdx.x;
    y += blockIdx.x * n;
    __shared__ State s;
    __shared__ double v[width(P)];
    __shared__ double weights[small ? 1 : resident_rows];
    __shared__ double scores[small ? 1 : resident_rows];
    __shared__ double mixed_score[small ? 1 : resident_rows];
    __shared__ int histogram[65];
    if (!tid)
        s = State{};
    if (tid <= 64)
        histogram[tid] = 0;
    __syncthreads();

    double start[2]{};
    for (int i = tid; i < n; i += resident_threads) {
        const double yi = y[i];
        start[0] += yi;
        if (yi > 1 && yi <= (small ? 64 : 12))
            start[1] += lgamma(1 + yi);
        if (small && yi >= 1 && yi <= 64)
            atomicAdd(histogram + int(yi), 1);
    }
    collapse<resident_threads>(start, v, 0, 2);
    __syncthreads();
    if (!tid) {
        s.fit.theta = 10;
        s.log_factorial = v[1];
        if (!(v[0] > 0))
            s.fit.status = 1;
    }
    if (small && tid < 64) {
        int count = 0;
        for (int i = tid + 1; i <= 64; ++i)
            count += histogram[i];
        s.above[tid] = count;
    }
    const double add = 0.1 * v[0] / n + 0.1;
    __syncthreads();

    // First solve the unweighted normal equations for the smoothed
    // log-count start. The optional pilot provides a moment start for
    // theta. All candidate checks use the complete likelihood in FP64.
    enum Stage { initial, pilot, fit_nb, covariance };
    Stage stage = initial;
    while (!s.fit.status) {
        const Model family = stage == pilot ? poisson : NB;
        const double t = s.fit.theta;
        double local[K]{};
        if (small && stage == fit_nb && tid < 64) {
            double a = t / (t + tid);
            local[0] = s.above[tid] * log1p(tid / t);
            if (NB == joint) {
                local[1] = s.above[tid] * a;
                local[2] = -s.above[tid] * a * a;
            }
        }
        for (int i = tid; i < n; i += resident_threads) {
            const double *row = x + i * P;
            double w = 1, score = 0, cross = 0;
            if (stage == initial) {
                score = log((y[i] + add) / 1.1) - offset[i];
            } else {
                double eta = offset[i];
#pragma unroll 6
                for (int j = 0; j < P; ++j)
                    eta += row[j] * s.fit.beta[j];
                if (stage == covariance) {
                    double m = exp(eta);
                    w = m * t / (t + m);
                } else
                    observation<both>(eta, y[i], t, family, small, local, w, score, cross);
            }
            if constexpr (small) {
#pragma unroll
                for (int j = 0; j < P; ++j) {
                    local[scalar + j] += row[j] * score;
                    if (NB == joint)
                        local[scalar + P + j] += row[j] * cross;
#pragma unroll
                    for (int k = 0; k <= j; ++k)
                        local[scalar + 2 * P + tri(j) + k] += row[j] * row[k] * w;
                }
            } else {
                weights[i] = w;
                scores[i] = score;
                if (NB == joint)
                    mixed_score[i] = cross;
            }
        }
        collapse<resident_threads>(local, v, 0, K);
        if constexpr (!small) {
            // collapse synchronizes all row weights before the products.
            // For the wide design the triangle is distributed over threads.
            for (int idx = tid; idx < tri(P); idx += resident_threads) {
                const int j = int((sqrt(8. * idx + 1) - 1) * 0.5), k = idx - tri(j);
                double h = 0;
                for (int i = 0; i < n; ++i)
                    h += weights[i] * (x[i * P + j] * x[i * P + k]);
                v[scalar + 2 * P + idx] = h;
            }
            if (tid < P) {
                double score = 0, cross = 0;
                for (int i = 0; i < n; ++i) {
                    score += x[i * P + tid] * scores[i];
                    if (NB == joint)
                        cross += x[i * P + tid] * mixed_score[i];
                }
                v[scalar + tid] = score;
                v[scalar + P + tid] = cross;
            }
        }
        __syncthreads();
        solve_one<P>(s, v, P, family, stage == pilot, 1., false, !small, stage == covariance,
                     stage == initial);
        __syncthreads();
        if (stage == covariance || s.fit.status)
            break;
        if (stage == initial)
            stage = NB == joint ? pilot : fit_nb;
        else if (!s.pending)
            stage = stage == pilot ? fit_nb : covariance;
        __syncthreads();
    }
    if (!tid)
        out[blockIdx.x] = checked_result(s.fit);
}

__global__ void index_all(int *ids, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        ids[i] = i;
}
__global__ void export_fits(const State *states, Result *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = checked_result(states[i].fit);
}
} // namespace

struct Solver::Impl {
    int n, p, fits, segments;
    Blas blas;
    Event begin, loaded, finished, copied, tick, tock;
    Buffer<double> x, xt, y, offsets, inverse, q, scores, weights, mixed, stats, partial;
    Buffer<float> q32, w32, gram32;
    std::unique_ptr<Buffer<double>> shuffled;
    Buffer<State> state;
    Buffer<int> first, second, remaining;
    Buffer<Result> results;

    Impl(int rows, int cols, int count)
        : n(rows), p(cols), fits(count), segments((rows + 2047) / 2048), x(n * p), xt(n * p),
          y(n * fits), offsets(n), inverse(p * p), q(n * tri(p)), scores(n * fits),
          weights(n * fits), mixed(n * fits), stats(width(p) * fits),
          partial((p == 6 ? width(6) : scalar) * segments * fits), q32(p == 6 ? 0 : n * tri(p)),
          w32(p == 6 ? 0 : n * fits), gram32(p == 6 ? 0 : tri(p) * fits), state(fits), first(fits),
          second(fits), remaining(1), results(fits) {}

    void product(const double *design, int rows, const double *b, int m, double *out, int ld) {
        const double one = 1, zero = 0;
        check(cublasDgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, rows, m, n, &one, design, rows, b, n,
                          &zero, out, ld));
    }

    template <bool small>
    void reduce(const int *ids, int count, Model model, Policy policy, bool last, bool approximate,
                bool histogram, bool permuted, bool specialized) {
        Data a{n,
               p,
               histogram,
               permuted,
               xt.ptr,
               y.ptr,
               permuted ? shuffled->ptr : offsets.ptr,
               weights.ptr,
               scores.ptr,
               mixed.ptr,
               partial.ptr};
        const dim3 grid(segments, count);
        if (last)
            evaluate<small, fisher><<<grid, block>>>(a, state.ptr, ids, model);
        else if (policy == split) {
            evaluate<small, likelihood><<<grid, block>>>(a, state.ptr, ids, model);
            evaluate<small, derivatives><<<grid, block>>>(a, state.ptr, ids, model);
        } else if (specialized && model == poisson)
            evaluate<small, both, poisson><<<grid, block>>>(a, state.ptr, ids, model);
        else if (specialized && model == joint)
            evaluate<small, both, joint><<<grid, block>>>(a, state.ptr, ids, model);
        else
            evaluate<small, both><<<grid, block>>>(a, state.ptr, ids, model);
        const int ld = width(p);
        merge<small ? width(6) : scalar><<<count, 64>>>(partial.ptr, segments, stats.ptr, ld);
        check(cudaGetLastError());
        if (a.histogram && model != poisson && !last)
            add_histogram<<<count, block>>>(state.ptr, ids, stats.ptr, ld);
        if (!small) {
            // Early steps only. The score and the line search always use
            // double precision. Require a fresh double step to converge.
            if (approximate) {
                const int rows = tri(p);
                narrow<<<(n * count + 255) / 256, 256>>>(weights.ptr, w32.ptr, n * count);
                const float one = 1, zero = 0;
                check(cublasSgemm(blas.h, CUBLAS_OP_N, CUBLAS_OP_N, rows, count, n, &one, q32.ptr,
                                  rows, w32.ptr, n, &zero, gram32.ptr, rows));
                widen<<<(rows * count + 255) / 256, 256>>>(gram32.ptr, stats.ptr + scalar + 2 * p,
                                                           rows, count, ld);
            } else
                product(q.ptr, tri(p), weights.ptr, count, stats.ptr + scalar + 2 * p, ld);
            if (!last) {
                product(x.ptr, p, scores.ptr, count, stats.ptr + scalar, ld);
                if (model == joint)
                    product(x.ptr, p, mixed.ptr, count, stats.ptr + scalar + p, ld);
            }
        }
    }

    Times run(Model model, Policy policy, const double *design_host, const double *off,
              const double *responses, const double *inv, Result *out, bool profile,
              Task task = Task::direct, bool specialized = false) {
        Times times;
        const bool permuted = task == Task::permutation;
        const bool legacy = task == Task::legacy;
        const bool conditional = task == Task::conditional || legacy;
        if (permuted && !shuffled)
            shuffled = std::make_unique<Buffer<double>>(n * fits);
        const bool small = p == 6 && policy != products;
        const double step = policy == longer125 ? 1.25 : policy == longer150 ? 1.5 : 1;
        begin.record();
        x.load(design_host, n * p);
        if (permuted)
            shuffled->load(off, n * fits);
        else
            offsets.load(off, n);
        y.load(responses, n * fits);
        if (policy != resident)
            inverse.load(inv, p * p);
        loaded.record();
        if (policy == resident) {
            if (model == poisson || !(p == 6 || (p == max_p && n <= resident_rows)))
                throw std::invalid_argument("unsupported resident NB shape or family");
            if (p == 6) {
                if (model == joint)
                    nb_resident<6, joint>
                        <<<fits, (nb_threads<6>)>>>(x.ptr, y.ptr, offsets.ptr, n, results.ptr);
                else
                    nb_resident<6, fixed>
                        <<<fits, (nb_threads<6>)>>>(x.ptr, y.ptr, offsets.ptr, n, results.ptr);
            } else {
                if (model == joint)
                    nb_resident<max_p, joint>
                        <<<fits, (nb_threads<max_p>)>>>(x.ptr, y.ptr, offsets.ptr, n, results.ptr);
                else
                    nb_resident<max_p, fixed>
                        <<<fits, (nb_threads<max_p>)>>>(x.ptr, y.ptr, offsets.ptr, n, results.ptr);
            }
            times.rounds = 1;
        } else {
            check(cudaMemset(state.ptr, 0, fits * sizeof(State)));
            design<<<(n + block - 1) / block, block>>>(x.ptr, n, p, xt.ptr,
                                                       small ? nullptr : q.ptr);
            if (!small && (policy == tuned || policy == Policy::mixed))
                narrow<<<(n * tri(p) + 255) / 256, 256>>>(q.ptr, q32.ptr, n * tri(p));
            initialize<<<fits, block>>>(y.ptr, permuted ? shuffled->ptr : offsets.ptr, n,
                                        scores.ptr, state.ptr, first.ptr,
                                        small && policy == tuned && model != poisson, permuted);
            if (legacy)
                legacy_stop_all<<<(fits + block - 1) / block, block>>>(state.ptr, fits);
            check(cudaGetLastError());
            product(x.ptr, p, scores.ptr, fits, stats.ptr, p);
            start_beta<<<fits, 64>>>(inverse.ptr, stats.ptr, p, state.ptr);
            auto pass = [&](Model family, bool pilot, bool last) {
                int *ids = first.ptr, *next = second.ptr;
                int active = fits;
                int round = 0;
                const bool histogram = small && policy == tuned && model != poisson;
                const bool theta_only = conditional && family == joint;
                if (theta_only && specialized)
                    freeze_means<<<dim3(segments, fits), block>>>(state.ptr, xt.ptr, offsets.ptr, n,
                                                                  p, scores.ptr);
                index_all<<<(fits + block - 1) / block, block>>>(ids, fits);
                while (active) {
                    ++times.rounds;
                    const bool approximate = !small &&
                                             (policy == tuned || policy == Policy::mixed) &&
                                             !last && round < 3;
                    ++round;
                    if (profile)
                        tick.record();
                    if (theta_only && specialized) {
                        conditional_rows<<<dim3(segments, active), block>>>(
                            state.ptr, ids, scores.ptr, y.ptr, n, histogram, partial.ptr);
                        merge<3><<<active, 32>>>(partial.ptr, segments, stats.ptr, width(p));
                        if (histogram)
                            add_histogram<<<active, block>>>(state.ptr, ids, stats.ptr, width(p));
                    } else if (small)
                        reduce<true>(ids, active, family, policy, last, approximate, histogram,
                                     permuted, specialized);
                    else
                        reduce<false>(ids, active, family, policy, last, approximate, histogram,
                                      permuted, specialized);
                    if (profile) {
                        tock.record();
                        times.reduce_ms += tock.since(tick);
                        tick.record();
                    }
                    if (last)
                        solve<true><<<active, 64>>>(state.ptr, ids, p, stats.ptr, family, false,
                                                    step, false, false, nullptr, nullptr);
                    else {
                        check(cudaMemset(remaining.ptr, 0, sizeof(int)));
                        if (theta_only)
                            conditional_step<<<(active + block - 1) / block, block>>>(
                                state.ptr, ids, stats.ptr, width(p), active, next, remaining.ptr);
                        else if (specialized && family == poisson)
                            solve<false, poisson><<<active, 64>>>(
                                state.ptr, ids, p, stats.ptr, family, pilot, step, approximate,
                                policy == tuned && p > 32, next, remaining.ptr);
                        else if (specialized && family == joint)
                            solve<false, joint><<<active, 64>>>(
                                state.ptr, ids, p, stats.ptr, family, pilot, step, approximate,
                                policy == tuned && p > 32, next, remaining.ptr);
                        else
                            solve<false><<<active, 64>>>(
                                state.ptr, ids, p, stats.ptr, family, pilot, step, approximate,
                                policy == tuned && p > 32, next, remaining.ptr);
                    }
                    check(cudaGetLastError());
                    if (profile) {
                        tock.record();
                        times.solve_ms += tock.since(tick);
                    }
                    if (last)
                        break;
                    // The host reads only the number of unconverged columns.
                    check(cudaMemcpy(&active, remaining.ptr, sizeof(int), cudaMemcpyDeviceToHost));
                    std::swap(ids, next);
                }
            };
            // The package's size after the Poisson pilot, with the means fixed.
            auto legacy_size = [&] {
                const bool histogram = small && policy == tuned;
                const int ld = width(p), cells = (fits + block - 1) / block;
                int *ids = first.ptr, *next = second.ptr;
                int active = 0;
                const auto count = [&] {
                    check(cudaGetLastError());
                    check(cudaMemcpy(&active, remaining.ptr, sizeof(int), cudaMemcpyDeviceToHost));
                };
                const auto likelihood_sums = [&](int live) {
                    conditional_rows<<<dim3(segments, live), block>>>(
                        state.ptr, ids, scores.ptr, y.ptr, n, histogram, partial.ptr);
                    merge<3><<<live, 32>>>(partial.ptr, segments, stats.ptr, ld);
                    if (histogram)
                        add_histogram<<<live, block>>>(state.ptr, ids, stats.ptr, ld);
                };
                freeze_means<<<dim3(segments, fits), block>>>(state.ptr, xt.ptr, offsets.ptr, n, p,
                                                              scores.ptr);
                check(cudaMemset(remaining.ptr, 0, sizeof(int)));
                legacy_size_start<<<fits, block>>>(state.ptr, scores.ptr, y.ptr, n, ids,
                                                   remaining.ptr);
                count();
                for (bool moments : {false, true}) {
                    if (moments) {
                        check(cudaMemset(remaining.ptr, 0, sizeof(int)));
                        legacy_size_held<<<cells, block>>>(state.ptr, fits, ids, remaining.ptr);
                        count();
                    }
                    while (active) {
                        ++times.rounds;
                        const int blocks = (active + block - 1) / block;
                        check(cudaMemset(remaining.ptr, 0, sizeof(int)));
                        if (moments) {
                            legacy_moment_rows<<<dim3(segments, active), block>>>(
                                state.ptr, ids, scores.ptr, y.ptr, n, partial.ptr);
                            merge<3><<<active, 32>>>(partial.ptr, segments, stats.ptr, ld);
                            legacy_size_step<true><<<blocks, block>>>(
                                state.ptr, ids, stats.ptr, ld, active, n - p, next, remaining.ptr);
                        } else {
                            legacy_likelihood_rows<<<dim3(segments, active), block>>>(
                                state.ptr, ids, scores.ptr, y.ptr, n, partial.ptr);
                            merge<3><<<active, 32>>>(partial.ptr, segments, stats.ptr, ld);
                            legacy_size_step<false><<<blocks, block>>>(
                                state.ptr, ids, stats.ptr, ld, active, n - p, next, remaining.ptr);
                        }
                        count();
                        std::swap(ids, next);
                    }
                }
                index_all<<<cells, block>>>(ids, fits);
                likelihood_sums(fits);
                legacy_size_finish<<<cells, block>>>(state.ptr, stats.ptr, ld, fits);
            };
            if (model == joint)
                pass(poisson, true, false);
            if (legacy)
                legacy_size();
            else
                pass(model, false, false);
            if (task == Task::direct)
                pass(model, false, true);
            export_fits<<<(fits + block - 1) / block, block>>>(state.ptr, results.ptr, fits);
        }
        check(cudaGetLastError());
        finished.record();
        check(cudaMemcpy(out, results.ptr, fits * sizeof(Result), cudaMemcpyDeviceToHost));
        copied.record();
        times.download_ms = copied.since(finished);
        times.fit_ms = finished.since(loaded);
        times.upload_ms = loaded.since(begin);
        return times;
    }
};
Solver::Solver(int n, int p, int count) {
    if (n <= p || p < 1 || p > max_p || count < 1 || count > 65535 ||
        1LL * n * count > 1000000000 || 1LL * n * tri(p) > 1000000000)
        throw std::invalid_argument("unsupported GPU Newton batch dimensions");
    impl = std::make_unique<Impl>(n, p, count);
}
Solver::~Solver() = default;
void Solver::nulls(Task task, bool specialized, const double *x, const double *off, const double *y,
                   const double *inv, Result *out) {
    if (task == Task::direct)
        throw std::invalid_argument("expected a null-fit task");
    impl->run(joint, tuned, x, off, y, inv, out, false, task, specialized);
}
Times Solver::run(Model m, Policy policy, const double *x, const double *off, const double *y,
                  const double *inv, Result *out, bool profile) {
    return impl->run(m, policy, x, off, y, inv, out, profile);
}

namespace {
// Binary logistic regression with a common design and leading intercept.
// The only terms involving the labels are X'y, used in both the likelihood
// and the score. Keep those sparse sufficient statistics on the device.
constexpr int ap = assignment_columns;
constexpr int aw = 1 + ap + tri(ap);
struct AssignmentState {
    Assignment fit;
    double xy[ap], previous;
    // legacy_stop: the first point that met the package's deviance rule.
    double kept[ap];
    bool legacy_stop, saved;
};

__global__ void assignment_rows(const double *xt, int n, int p, const AssignmentState *states,
                                double *partial) {
    const int f = blockIdx.y;
    const auto &fit = states[f].fit;
    if (fit.status != 2)
        return;
    double sums[aw]{};
    for (int i = blockIdx.x * block + threadIdx.x; i < n; i += block * gridDim.x) {
        double x[ap]{}, eta = 0;
#pragma unroll
        for (int j = 0; j < ap; ++j) {
            if (j < p) {
                x[j] = xt[j * n + i];
                eta += x[j] * fit.beta[j];
            }
        }
        // Defer extreme probabilities and possible separation to the CPU. With
        // the package's stopping rule they stay: the fit ends before a fitted
        // value can leave the range of exp().
        if (!(fabs(eta) < (states[f].legacy_stop ? 700. : 27.5))) {
            sums[0] = INFINITY;
            continue;
        }
        const double z = exp(-fabs(eta));
        const double mu = (eta < 0 ? z : 1.) / (1. + z);
        const double w = mu * (1. - mu);
        sums[0] += fmax(eta, 0.) + log1p(z);
#pragma unroll
        for (int j = 0; j < ap; ++j) {
            sums[1 + j] += mu * x[j];
#pragma unroll
            for (int k = 0; k <= j; ++k)
                sums[1 + ap + tri(j) + k] += w * x[j] * x[k];
        }
    }
    collapse(sums, partial + (f * gridDim.x + blockIdx.x) * aw, 0, aw);
}

// The scaled information matrix has unit diagonal and at most seven rows.
// Estimate a lower bound on its reciprocal condition number from
// ||A||_1 <= p and ||A^-1||_1 <= sqrt(p) * ||L^-1||_F^2.
// wide: the bounds of a fit with the package's stopping rule. Where a target
// has no cell in a group, the group's centered column and the intercept
// become collinear as the group's weights vanish; the package's rule is met
// when their share is near 1e-8, past the ordinary bounds.
__device__ bool assignment_direction(const double *gram, double *delta, int p, bool wide) {
    double l[ap][ap], scale[ap];
    for (int j = 0; j < p; ++j) {
        scale[j] = sqrt(gram[tri(j) + j]);
        if (!(scale[j] > 0) || !isfinite(scale[j]))
            return false;
        delta[j] /= scale[j];
        for (int k = 0; k <= j; ++k) {
            double v = gram[tri(j) + k] / scale[j] / scale[k];
            for (int m = 0; m < k; ++m)
                v -= l[j][m] * l[k][m];
            if (j == k) {
                if (!(v > (wide ? 1e-13 : 1e-10)))
                    return false;
                l[j][j] = sqrt(v);
                delta[j] /= l[j][j];
            } else {
                l[j][k] = v / l[k][k];
                delta[j] -= l[j][k] * delta[k];
            }
        }
    }
    double norm = 0;
    for (int c = 0; c < p; ++c) {
        double v[ap];
        for (int j = c; j < p; ++j) {
            double a = j == c ? 1 : 0;
            for (int k = c; k < j; ++k)
                a -= l[j][k] * v[k];
            v[j] = a / l[j][j];
            norm += v[j] * v[j];
        }
    }
    if (!(p * sqrt(double(p)) * norm < (wide ? 1e11 : 1e8)))
        return false;
    for (int j = p - 1; j >= 0; --j) {
        for (int k = j + 1; k < p; ++k)
            delta[j] -= l[k][j] * delta[k];
        delta[j] /= l[j][j];
    }
    for (int j = 0; j < p; ++j)
        delta[j] /= scale[j];
    return true;
}

__global__ void assignment_step(AssignmentState *states, const double *partial, int segments,
                                int p) {
    const int f = blockIdx.x, lane = threadIdx.x;
    auto &s = states[f];
    auto &fit = s.fit;
    if (fit.status != 2)
        return;
    __shared__ double sums[aw];
    // Seven columns need 36 sufficient statistics, more than one warp.
    for (int k = lane; k < aw; k += blockDim.x) {
        double val = 0;
        for (int i = 0; i < segments; ++i)
            val += partial[(f * segments + i) * aw + k];
        sums[k] = val;
    }
    __syncthreads();
    if (lane)
        return;
    ++fit.evaluations;
    fit.status = 1;
    double ll = -sums[0], d[ap];
    for (int j = 0; j < p; ++j) {
        ll += s.xy[j] * fit.beta[j];
        d[j] = s.xy[j] - sums[1 + j];
    }
    // Accept only improving full steps up to reduction roundoff. If a
    // search is necessary, restart with RapidGLM's safeguarded CPU fit.
    if (!isfinite(ll) || ll < s.previous - 1e-12 * (1 + fabs(ll)))
        return;
    // The package's rule, on the deviance -2 ll of this point and the last:
    // a fit that fails later returns the first point that met it.
    if (s.legacy_stop && !s.saved &&
        2 * fabs(ll - s.previous) < legacy_deviance_tolerance * (0.1 - 2 * ll)) {
        s.saved = true;
        for (int j = 0; j < p; ++j)
            s.kept[j] = fit.beta[j];
    }
    if (!assignment_direction(sums + 1 + ap, d, p, s.legacy_stop))
        return;
    double change = 0, predicted = 0;
    for (int j = 0; j < p; ++j) {
        if (!isfinite(d[j]))
            return;
        change = fmax(change, fabs(d[j]) / (1 + fabs(fit.beta[j])));
        predicted += (s.xy[j] - sums[1 + j]) * d[j];
    }
    // Keep the final small correction. Even tiny changes to a probability
    // can move a threshold in a discrete alias table.
    s.previous = ll;
    for (int j = 0; j < p; ++j)
        fit.beta[j] += d[j];
    fit.status = change < 1e-10 && fabs(predicted) < 1e-12 * (1 + fabs(ll)) ? 0 : 2;
}
} // namespace

void assignments(int n, int p, int count, const double *x, const double *xy, Assignment *out,
                 bool legacy_stop) {
    if (n <= p || n > 1000000 || p < 1 || p > ap || count < 1 || count > assignment_batch)
        throw std::invalid_argument("unsupported GPU assignment dimensions");
    const int segments = (n + 2047) / 2048;
    // Center non-intercept columns to reduce cancellation in X'y - X'mu.
    // Transpose once for coalesced reads shared by all assignment models.
    std::vector<double> centered(n * p);
    double center[ap]{};
    for (int j = 0; j < p; ++j) {
        if (j) {
            long double sum = 0;
            for (int i = 0; i < n; ++i)
                sum += x[i * p + j];
            center[j] = double(sum / n);
        }
        for (int i = 0; i < n; ++i)
            centered[j * n + i] = x[i * p + j] - center[j];
    }
    Buffer<double> xt(n * p), partial(count * segments * aw);
    Buffer<AssignmentState> states(count);
    std::vector<AssignmentState> host(count);
    for (int i = 0; i < count; ++i) {
        auto &s = host[i];
        const double k = xy[i * p];
        for (int j = 0; j < p; ++j)
            s.xy[j] = std::fma(-k, center[j], xy[i * p + j]);
        s.fit.status = 1;
        s.legacy_stop = legacy_stop;
        if (k > 0 && k < n) {
            s.fit.beta[0] = std::log(k / (n - k));
            s.previous = -INFINITY;
            s.fit.status = 2;
        }
    }
    xt.load(centered.data(), n * p);
    states.load(host.data(), count);
    for (int i = 0; i < (legacy_stop ? legacy_assignment_steps : 20); ++i) {
        assignment_rows<<<dim3(segments, count), block>>>(xt.ptr, n, p, states.ptr, partial.ptr);
        assignment_step<<<count, 32>>>(states.ptr, partial.ptr, segments, p);
    }
    check(cudaGetLastError());
    check(cudaMemcpy(host.data(), states.ptr, count * sizeof(AssignmentState),
                     cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i) {
        out[i] = host[i].fit;
        // A group of cells without the target: its coefficient runs to minus
        // infinity. The fit returns the point that met the package's rule.
        if (out[i].status && host[i].saved) {
            std::copy_n(host[i].kept, p, out[i].beta);
            out[i].status = 0;
        }
        if (!out[i].status) {
            for (int j = 1; j < p; ++j)
                out[i].beta[0] -= center[j] * out[i].beta[j];
            if (!std::isfinite(out[i].beta[0]))
                out[i].status = 1;
        }
    }
}
#include "effects.cuh"
} // namespace gpu_newton
