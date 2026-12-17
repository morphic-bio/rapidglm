#pragma once
// Only included by the optional GPU benchmark. Retain RapidGLM's GLM
// calculations, line search, rank checks and convergence tests on the CPU.
#include <algorithm>
#include <cblas.h>
#include <cmath>
#include <cstddef>
#include <vector>

namespace openblas_trial {
inline thread_local bool active = false;

// Block sqrt(W)X to keep temporary storage bounded on tall designs. All
// benchmark families have nonnegative information weights.
template <typename Matrix> Matrix crossprod(const Matrix &x, const std::vector<double> &w) {
    const int p = int(x.cols);
    Matrix h(p, p);
    constexpr std::size_t tile = 2048;
    thread_local std::vector<double> z;
    z.resize(std::min(tile, x.rows) * p);
    for (std::size_t start = 0; start < x.rows; start += tile) {
        const int n = int(std::min(tile, x.rows - start));
        for (int i = 0; i < n; ++i) {
            double root = std::sqrt(w[start + i]);
            for (int j = 0; j < p; ++j)
                z[i * p + j] = root * x(start + i, j);
        }
        cblas_dsyrk(CblasRowMajor, CblasLower, CblasTrans, p, n, 1., z.data(), p, start ? 1. : 0.,
                    h.values.data(), p);
    }
    for (int j = 0; j < p; ++j)
        for (int k = 0; k < j; ++k)
            h(k, j) = h(j, k);
    return h;
}
template <typename Matrix>
std::vector<double> gemv(const Matrix &x, const std::vector<double> &b, bool transpose) {
    std::vector<double> out(transpose ? x.cols : x.rows);
    cblas_dgemv(CblasRowMajor, transpose ? CblasTrans : CblasNoTrans, int(x.rows), int(x.cols), 1.,
                x.values.data(), int(x.cols), b.data(), 1, 0., out.data(), 1);
    return out;
}
} // namespace openblas_trial
