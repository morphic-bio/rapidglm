#pragma once
#include "solver.hpp"
#include <cmath>
#include <cuda_runtime.h>
#include <stdexcept>

namespace gpu_newton {
namespace {
void check(cudaError_t rc) {
    if (rc == cudaErrorMemoryAllocation) {
        // Clear the runtime's last error. A caller that goes on with less
        // memory would otherwise read it after its next launch.
        cudaGetLastError();
        throw OutOfMemory(cudaGetErrorString(rc));
    }
    if (rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
}
template <class T> struct Buffer {
    T *ptr = nullptr;
    explicit Buffer(std::size_t count) {
        if (count)
            check(cudaMalloc(&ptr, count * sizeof(T)));
    }
    ~Buffer() {
        if (ptr)
            cudaFree(ptr);
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    void load(const T *src, std::size_t count) {
        check(cudaMemcpy(ptr, src, sizeof(T) * count, cudaMemcpyHostToDevice));
    }
};
__device__ double warp_sum(double x) {
#pragma unroll
    for (int stride = 16; stride; stride /= 2)
        x += __shfl_down_sync(0xffffffff, x, stride);
    return x;
}

// For large counts evaluate digamma and trigamma at positive arguments
// via recurrence to x >= 12 and the asymptotic series through x^-12.
__device__ void psi(double x, double &d, double &t) {
    d = t = 0;
    while (x < 12) {
        d -= 1 / x;
        t += 1 / (x * x);
        x += 1;
    }
    double a = 1 / x, b = a * a;
    d += log(x) - 0.5 * a -
         b * (1. / 12 -
              b * (1. / 120 - b * (1. / 252 - b * (1. / 240 - b * (1. / 132 - b * 691. / 32760)))));
    t += a + 0.5 * b +
         a * b *
             (1. / 6 -
              b * (1. / 30 - b * (1. / 42 - b * (1. / 30 - b * (5. / 66 - b * 691. / 2730)))));
}

// Above 12 counts, subtracting separately accumulated log-factorials
// swamps the line-search tolerance. Center each likelihood at mu = y
// and simplify the gamma differences before rounding to double.
constexpr double log_root_two_pi = 0.91893853320467274178;
__device__ double stirling(double x) {
    double a = 1 / x, b = a * a;
    return a * (1. / 12 -
                b * (1. / 360 -
                     b * (1. / 1260 - b * (1. / 1680 - b * (1. / 1188 - b * 691. / 360360)))));
}
__device__ double centered_nb(double m, double y, double t) {
    const double constant =
        t > 12 ? 0.5 * log(t) - log_root_two_pi - stirling(t) : t * (log(t) - 1) - lgamma(t);
    const double sat = constant - 0.5 * (log(t + y) + log(y)) + stirling(t + y) - stirling(y);
    return sat - y * log1p(t * (y - m) / (m * (t + y))) - t * log1p((m - y) / (t + y));
}

// For small counts, the response-only log-factorials are subtracted
// once in accept(). For large counts they are in the centered expression.
template <bool objective, bool deriv>
__device__ void nb_terms(double m, double eta, double t, double y, double logterm, double &ll,
                         double &g, double &h) {
    if (y <= 12) {
        if (objective)
            ll += y * eta - (t + y) * logterm;
        for (int j = 0; j < int(y); ++j) {
            if (objective && j)
                ll += log1p(j / t);
            if (deriv) {
                double a = t / (t + j);
                g += a;
                h -= a * a;
            }
        }
    } else {
        if (objective)
            ll += centered_nb(m, y, t);
        if (deriv) {
            double a, b, c, d;
            psi(t + y, a, b);
            psi(t, c, d);
            g += t * (a - c);
            h += t * t * (b - d);
        }
    }
}

} // namespace
} // namespace gpu_newton
