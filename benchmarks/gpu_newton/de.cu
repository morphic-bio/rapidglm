#include "de_trial.hpp"
#include "nb_cuda.cuh"
#include <algorithm>
#include <math_constants.h>
#include <numeric>
#include <vector>

namespace gpu_newton {
void initialize() {
    check(cudaFree(nullptr));
}
namespace {
// Input is gene-major. Select within each sample. Keep zero counts for
// reference selection, then exclude zero pairs from the ranks with +inf.
__global__ void shares(const double *y, const double *lib, int n, int g, double *key) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    if (j < n * g)
        key[(j % n) * g + j / n] = y[j] / lib[j % n];
}
__global__ void ratios(const double *y, const double *lib, int n, int g, int ref, double *m,
                       double *a) {
    const int j = blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= n * g)
        return;
    const int i = j % n, r = j / n, k = i * g + r;
    const double v = y[j] / lib[i], z = y[r * n + ref] / lib[ref];
    m[k] = v > 0 && z > 0 ? log2(v / z) : CUDART_INF;
    a[k] = v > 0 && z > 0 ? (log2(v) + log2(z)) * .5 : CUDART_INF;
}
struct Window {
    double lo, hi;
};
using Key = unsigned long long;
constexpr Key sign_bit = 1ULL << 63;
// IEEE binary64 in ascending integer order. The two zeros have one rank.
__device__ Key ordered(double x) {
    Key bits = x == 0 ? 0 : static_cast<Key>(__double_as_longlong(x));
    return bits & sign_bit ? ~bits : bits ^ sign_bit;
}
// Two blocks per sample. Each selects a single order statistic, refining
// the key one byte at a time. There is no materialized sort or permutation.
template <bool quartile>
__global__ void cuts(const double *data, int g, double trim, Window *out, bool final) {
    const int sample = blockIdx.x / 2, j = threadIdx.x;
    const bool high = blockIdx.x % 2;
    const double *x = data + sample * g;
    __shared__ int bins[256], n, rank;
    __shared__ Key prefix;
    double &cut = high ? out[sample].hi : out[sample].lo;
    int valid = 0;
    if (!j) {
        n = 0;
        prefix = 0;
    }
    __syncthreads();
    if (!quartile) {
        for (int i = j; i < g; i += 256)
            valid += isfinite(x[i]);
        atomicAdd(&n, valid);
        __syncthreads();
    }
    const int k = quartile ? int(.75 * (g - 1)) : int(floor(n * trim));
    if (!quartile && k >= n - k) {
        if (!j)
            cut = high ? -CUDART_INF : CUDART_INF;
        return;
    }
    if (!j)
        rank = quartile ? k + int(high) : (high ? n - k - 1 : k);
    Key mask = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
        bins[j] = 0;
        __syncthreads();
        const Key chosen = prefix;
        for (int i = j; i < g; i += 256) {
            const Key key = ordered(x[i]);
            if ((key & mask) == chosen)
                atomicAdd(&bins[(key >> shift) & 255], 1);
        }
        __syncthreads();
        if (!j) {
            int digit = 0;
            while (digit < 255 && rank >= bins[digit]) {
                rank -= bins[digit];
                ++digit;
            }
            prefix |= Key(digit) << shift;
            if (!shift) {
                const Key bits = (prefix & sign_bit) ? prefix ^ sign_bit : ~prefix;
                double value = __longlong_as_double(static_cast<long long>(bits));
                // rank is now the zero-based position inside a tie. Exclude
                // the entire tie if its average rank falls outside the cut.
                if (final && (high ? bins[digit] - 1 > 2 * rank : bins[digit] - 1 < 2 * rank))
                    value = nextafter(value, high ? -CUDART_INF : CUDART_INF);
                cut = value;
            }
        }
        mask |= Key(255) << shift;
        __syncthreads();
    }
}
// A few ulps of log2 rounding can change the ranks of proportional counts.
// Recompute only keys within a narrow band of a cut using host log2.
__global__ void near_cut(const double *m, const double *a, const Window *mw, const Window *aw,
                         int items, int g, int capacity, int *index, int *count) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= items || !isfinite(m[k]))
        return;
    const int i = k / g;
    if (fabs(m[k] - mw[i].lo) < 1e-11 || fabs(m[k] - mw[i].hi) < 1e-11 ||
        fabs(a[k] - aw[i].lo) < 1e-11 || fabs(a[k] - aw[i].hi) < 1e-11) {
        int at = atomicAdd(count, 1);
        if (at < capacity)
            index[at] = k;
    }
}
__global__ void repair(double *m, double *a, const int *index, const double2 *values, int count) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < count) {
        m[index[j]] = values[j].x;
        a[index[j]] = values[j].y;
    }
}
__global__ void trimmed(int items, int g, const double *m, const double *a, const Window *mw,
                        const Window *aw, unsigned char *keep) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= items)
        return;
    const int i = k / g;
    keep[k] = isfinite(m[k]) && m[k] >= mw[i].lo && m[k] <= mw[i].hi && a[k] >= aw[i].lo &&
              a[k] <= aw[i].hi;
}
} // namespace
int tmm(int n, int g, const double *counts, const double *sizes, double trim_m, double trim_a,
        unsigned char *mask) {
    const int items = n * g;
    Buffer<double> y(items), lib(n), m(items), a(items);
    Buffer<Window> mw(n), aw(n);
    y.load(counts, items);
    lib.load(sizes, n);
    const int blocks = (items + 255) / 256;
    shares<<<blocks, 256>>>(y.ptr, lib.ptr, n, g, m.ptr);
    cuts<true><<<2 * n, 256>>>(m.ptr, g, 0, mw.ptr, false);
    std::vector<Window> quartiles(n);
    check(cudaMemcpy(quartiles.data(), mw.ptr, n * sizeof(Window), cudaMemcpyDeviceToHost));
    std::vector<double> q(n);
    double h = .75 * (g - 1);
    for (int i = 0; i < n; i++)
        q[i] = quartiles[i].lo + (h - std::floor(h)) * (quartiles[i].hi - quartiles[i].lo);
    double mean = std::accumulate(q.begin(), q.end(), 0.) / n;
    int ref = 0;
    for (int j = 1; j < n; j++)
        if (std::abs(q[j] - mean) < std::abs(q[ref] - mean))
            ref = j;
    ratios<<<blocks, 256>>>(y.ptr, lib.ptr, n, g, ref, m.ptr, a.ptr);
    auto select = [&](bool final) {
        cuts<false><<<2 * n, 256>>>(m.ptr, g, trim_m, mw.ptr, final);
        cuts<false><<<2 * n, 256>>>(a.ptr, g, trim_a, aw.ptr, final);
    };
    select(false);
    const int capacity = std::min(items, 1 << 20);
    Buffer<int> index(capacity), count(1);
    check(cudaMemset(count.ptr, 0, sizeof(int)));
    near_cut<<<blocks, 256>>>(m.ptr, a.ptr, mw.ptr, aw.ptr, items, g, capacity, index.ptr,
                              count.ptr);
    int hits = 0;
    check(cudaMemcpy(&hits, count.ptr, sizeof(int), cudaMemcpyDeviceToHost));
#ifndef RAPIDGLM_CUDA_C_API
    std::fprintf(stderr, "tmm keys %d/%d\n", hits, items);
#endif
    if (hits > capacity)
        return -1;
    if (hits) {
        std::vector<int> locations(hits);
        check(cudaMemcpy(locations.data(), index.ptr, hits * sizeof(int), cudaMemcpyDeviceToHost));
        std::vector<double2> fixed(hits);
        for (int j = 0; j < hits; ++j) {
            int i = locations[j] / g, r = locations[j] % g;
            double v = counts[r * n + i] / sizes[i], z = counts[r * n + ref] / sizes[ref];
            fixed[j] = {std::log2(v / z), (std::log2(v) + std::log2(z)) * .5};
        }
        Buffer<double2> corrections(hits);
        corrections.load(fixed.data(), hits);
        repair<<<(hits + 255) / 256, 256>>>(m.ptr, a.ptr, index.ptr, corrections.ptr, hits);
        select(true);
    }
    Buffer<unsigned char> keep(items);
    trimmed<<<blocks, 256>>>(items, g, m.ptr, a.ptr, mw.ptr, aw.ptr, keep.ptr);
    check(cudaGetLastError());
    check(cudaMemcpy(mask, keep.ptr, items * sizeof(unsigned char), cudaMemcpyDeviceToHost));
    return ref;
}
} // namespace gpu_newton
