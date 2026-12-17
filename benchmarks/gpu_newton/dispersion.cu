#include "de_trial.hpp"
#include "nb_cuda.cuh"
#include <math_constants.h>
#include <vector>

namespace gpu_newton {
namespace {
// The trial panels use binary designs. Store the row list for each
// distinct cross-product once, independently of the number of genes.
constexpr int P = 12, threads = 256, rows = 1024;
struct Pair {
    int j, k, begin, end;
};
struct Triple {
    double v, d, h;
};
struct Iteration {
    double u, center, previous;
    int stop;
};

// One block owns a gene. All three entries of a Triple are derivatives
// of order 0,1,2 in u=log(theta). Each warp reduces one Gram entry.
__global__ void dispersion(int n, int p, const Pair *pairs, int count, const int *indices,
                           const double *y, const double *mu, const double *start, double variance,
                           double lower, double upper, double *out) {
    __shared__ double w[3][rows];
    __shared__ Triple gram[P][P], part[threads / 32];
    __shared__ double diag[P], logdet;
    __shared__ Iteration state;
    __shared__ Triple small[13], common;
    const int j = threadIdx.x, gene = blockIdx.x, lane = j % 32, warp = j / 32;
    if (!j) {
        out[gene] = CUDART_NAN; // Any uncertified fit goes to the CPU.
        state.u = state.center = -log(start[gene]);
        state.previous = -CUDART_INF;
        state.stop = !(start[gene] > 0);
    }
    __syncthreads();
    if (state.stop)
        return;
    y += gene * n;
    mu += gene * n;
    // The means are fixed throughout the dispersion search. Cache all
    // response-only terms, including the constant of the centered likelihood.
    constexpr int chunk = rows / threads;
    double constant[chunk]{};
#pragma unroll
    for (int k = 0; k < chunk; k++) {
        const int i = j + k * threads;
        if (i < n) {
            double m = mu[i], v = y[i];
            if (v > 12)
                constant[k] = v * log(m / v) - .5 * log(v) - stirling(v);
            else if (v > 0)
                constant[k] = v * log(m) - lgamma(1 + v);
        }
    }
    for (int it = 0; it < 50; it++) {
        const double t = exp(state.u);
        // Avoid cancellation in the Poisson limit.
        if (!(t > 0 && t < 1e4))
            return;
        // Tabulate short count recurrences once per block. For larger
        // counts all observations share the polygammas at theta.
        if (j <= 12) {
            double l = 0, d = 0, h = 0;
            nb_terms<true, true>(1, 0, t, j, 0, l, d, h);
            small[j] = {l, d, h};
        }
        if (j == 32) {
            psi(t, common.d, common.h);
            common.v =
                t > 12 ? .5 * log(t) - log_root_two_pi - stirling(t) : t * (log(t) - 1) - lgamma(t);
        }
        __syncthreads();
        double ll = 0, g = 0, h = 0;
#pragma unroll
        for (int k = 0; k < chunk; k++) {
            const int i = j + k * threads;
            if (i >= n)
                continue;
            const double m = mu[i], v = y[i], inv = 1 / (t + m), a = t * inv, b = m * inv;
            const double score = a * (v - m);
            g -= score;
            h += a * score + t * b;
            ll += constant[k];
            if (v <= 12) {
                const Triple z = small[int(v)];
                const double l = log1p(m / t);
                ll += z.v - (t + v) * l;
                g += z.d - t * l;
                h += z.h;
            } else {
                const double z = t + v;
                double d, e;
                psi(z, d, e);
                // Center at v, combining the two likelihood ratios into
                // v log(m/v) - (t+v) log((t+m)/(t+v)).
                ll += common.v - .5 * log(z) + stirling(z) - z * log1p((m - v) / z);
                g += t * (d - common.d - log1p(m / t));
                h += t * t * (e - common.h);
            }
            w[0][i] = a * m;
            w[1][i] = a * m * b;
            w[2][i] = a * m * b * (2 * b - 1);
        }
        ll = warp_sum(ll);
        g = warp_sum(g);
        h = warp_sum(h);
        if (!lane)
            part[warp] = {ll, g, h + g};
        __syncthreads();
        for (int q = warp; q < count; q += threads / 32) {
            const Pair r = pairs[q];
            double a = 0, b = 0, c = 0;
            for (int z = r.begin + lane; z < r.end; z += 32) {
                const int i = indices[z];
                a += w[0][i];
                b += w[1][i];
                c += w[2][i];
            }
            a = warp_sum(a);
            b = warp_sum(b);
            c = warp_sum(c);
            if (!lane) {
                gram[r.j][r.k] = gram[r.k][r.j] = {a, b, c};
                if (r.j == r.k)
                    diag[r.j] = a;
            }
        }
        if (!j)
            logdet = 0;
        __syncthreads();
        // Eliminate A against [A',A''] in lockstep. The SPD pivots
        // yield log det(A), with a relative pivot check for CPU retry.
        const int r = j / p, c = j % p;
        for (int k = 0; k < p; k++) {
            const double pivot = gram[k][k].v;
            if (!(pivot > 1e-10 * diag[k]))
                return;
            if (!j)
                logdet += log(pivot);
            Triple v{};
            if (r < p) {
                v = gram[r][c];
                const Triple row = gram[k][c];
                const double scale = (r == k ? 1. : gram[r][k].v) / pivot;
                if (r == k)
                    v = {row.v * scale, row.d * scale, row.h * scale};
                else
                    v = {v.v - row.v * scale, v.d - row.d * scale, v.h - row.h * scale};
            }
            __syncthreads();
            if (r < p)
                gram[r][c] = v;
            __syncthreads();
        }
        // d log det(A) = tr(A^-1 A'). Sum the diagonal of the
        // square of A^-1 A' as part of the second derivative.
        double value = 0, first = 0, second = 0;
        if (!warp) {
            if (j < threads / 32) {
                value = part[j].v;
                first = part[j].d;
                second = part[j].h;
            }
            if (j < p) {
                first -= .5 * gram[j][j].d;
                second -= .5 * gram[j][j].h;
                for (int b = 0; b < p; b++)
                    second += .5 * gram[j][b].d * gram[b][j].d;
            }
            value = warp_sum(value) - .5 * logdet;
            first = warp_sum(first);
            second = warp_sum(second);
        }
        if (!j) {
            if (variance > 0) {
                const double d = state.u - state.center;
                value -= d * d / (2 * variance);
                first -= d / variance;
                second -= 1 / variance;
            }
            // Leave all step halvings and weakly identified extrema to
            // the original optimizer, starting from its original seed.
            if (!isfinite(value) || !isfinite(first) || !isfinite(second) ||
                value < state.previous - 1e-12 * (1 + fabs(state.previous)))
                state.stop = 1;
            else {
                state.previous = value;
                const double step = second < 0 ? -first / second : (first > 0 ? 1. : -1.);
                const double next = fmin(upper, fmax(lower, state.u + fmin(2., fmax(-2., step))));
                if (fabs(first) < 1e-10 || fabs(next - state.u) < 1e-9) {
                    if (second < -1e-4)
                        out[gene] = exp(-(fabs(first) < 1e-10 ? state.u : next));
                    state.stop = 1;
                }
                state.u = next;
            }
        }
        __syncthreads();
        if (state.stop)
            return;
    }
}
} // namespace
struct DispersionBatch::Impl {
    int n, p, genes;
    Buffer<double> y, mu, start, out;
    Buffer<Pair> pairs;
    Buffer<int> indices;
    Impl(int n, int p, int genes, const double *x)
        : n(n), p(p), genes(genes), y(n * genes), mu(n * genes), start(genes), out(genes),
          pairs(p * (p + 1) / 2), indices(n * p * (p + 1) / 2) {
        std::vector<Pair> tasks;
        std::vector<int> list;
        for (int j = 0; j < p; j++)
            for (int k = 0; k <= j; k++) {
                int begin = int(list.size());
                for (int i = 0; i < n; i++)
                    if (x[i * p + j] && x[i * p + k])
                        list.push_back(i);
                tasks.push_back({j, k, begin, int(list.size())});
            }
        pairs.load(tasks.data(), tasks.size());
        if (!list.empty())
            indices.load(list.data(), list.size());
    }
};
DispersionBatch::DispersionBatch(int n, int p, int genes, const double *x)
    : impl(std::make_unique<Impl>(n, p, genes, x)) {}
DispersionBatch::~DispersionBatch() = default;
void DispersionBatch::upload(const double *counts, const double *means) {
    impl->y.load(counts, impl->n * impl->genes);
    impl->mu.load(means, impl->n * impl->genes);
}
void DispersionBatch::run(const double *seed, double prior_variance, double lo, double hi,
                          double *result) {
    auto &d = *impl;
    d.start.load(seed, d.genes);
    dispersion<<<d.genes, threads>>>(d.n, d.p, d.pairs.ptr, d.p * (d.p + 1) / 2, d.indices.ptr,
                                     d.y.ptr, d.mu.ptr, d.start.ptr, prior_variance, log(lo),
                                     log(hi), d.out.ptr);
    check(cudaGetLastError());
    check(cudaMemcpy(result, d.out.ptr, d.genes * sizeof(double), cudaMemcpyDeviceToHost));
}
} // namespace gpu_newton
