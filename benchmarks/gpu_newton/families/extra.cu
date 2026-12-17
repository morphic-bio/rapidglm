#include "extra.hpp"
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace panel {
namespace {
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void check(cublasStatus_t rc) {
    if (rc != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS failure");
}
struct Storage {
    double *ptr = nullptr;
    explicit Storage(int elements) { check(cudaMalloc(&ptr, sizeof(double)*elements)); }
    ~Storage() { cudaFree(ptr); }
};
constexpr int threads = 256;
template<bool logistic>
__global__ void reduce_rows(int n, const double *x, const double *y, const double *b, double *part) {
    constexpr int width = logistic ? (triangle + 1) : 1;
    const int col = blockIdx.y, t = threadIdx.x;
    double totals[width]{};
    for (int i = blockIdx.x*threads + t; i < n; i += gridDim.x*threads) {
        const double *row = x + p*i;
        double eta = 0;
        #pragma unroll
        for (int j = 0; j < p; ++j) eta = fma(row[j], b[col*p+j], eta);
        const double v = y[col*n+i];
        if constexpr (logistic) {
            const double a = exp(-fabs(eta)), weight = a / ((1+a)*(1+a));
            totals[0] += v*eta - fmax(0.,eta) - log1p(a);
            #pragma unroll
            for (int j = 0; j < p; ++j) {
                #pragma unroll
                for (int h = 0; h <= j; ++h)
                    totals[1+j*(j+1)/2+h] += weight*row[j]*row[h];
            }
        } else {
            totals[0] += (v-eta)*(v-eta);
        }
    }
    __shared__ double buf[threads/32][width];
    #pragma unroll
    for (int j = 0; j < width; ++j) {
        double v = totals[j];
        for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
        if (!(t%32)) buf[t/32][j] = v;
    }
    __syncthreads();
    if (t < width) {
        double s = 0;
        for (int w = 0; w < threads/32; ++w) s += buf[w][t];
        part[(col*gridDim.x+blockIdx.x)*width+t] = s;
    }
}
__global__ void finish(const double *part, double *out, int seg, int width) {
    int t = threadIdx.x;
    if (t < width) {
        double sum = 0;
        for (int i = 0; i < seg; ++i) sum += part[(blockIdx.x*seg+i)*width+t];
        out[blockIdx.x*width+t] = sum;
    }
}
} // namespace
struct Products::Impl {
    int n,k,seg;
    Storage x, y, xy, gram, partial, out;
    cublasHandle_t h;
    Impl(int rows, int responses)
        : n(rows), k(responses), seg((n+1023)/1024), x(p*n), y(n*k), xy(p*k),
          gram(p*p), partial(seg*k*(triangle+1)), out(k*(triangle+1)) { check(cublasCreate(&h)); }
    ~Impl() { cublasDestroy(h); }
};
Products::Products(int n, int k) : impl(std::make_unique<Impl>(n,k)) {}
Products::~Products() = default;
void Products::upload(const double *x, const double *y, double *xy, double *gram) {
    auto &a = *impl;
    check(cudaMemcpy(a.x.ptr, x, a.n*p*sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemcpy(a.y.ptr, y, a.n*a.k*sizeof(double), cudaMemcpyHostToDevice));
    const double one = 1, zero = 0;
    check(cublasDgemm(a.h,CUBLAS_OP_N,CUBLAS_OP_N,p,a.k,a.n,&one,a.x.ptr,p,a.y.ptr,a.n,&zero,a.xy.ptr,p));
    if (gram) {
        check(cublasDgemm(a.h,CUBLAS_OP_N,CUBLAS_OP_T,p,p,a.n,&one,a.x.ptr,p,a.x.ptr,p,&zero,a.gram.ptr,p));
        check(cudaMemcpy(gram,a.gram.ptr,p*p*sizeof(double),cudaMemcpyDeviceToHost));
    }
    check(cudaMemcpy(xy,a.xy.ptr,p*a.k*sizeof(double),cudaMemcpyDeviceToHost));
}
void Products::evaluate(const double *beta, bool logit, double *out) {
    auto &a = *impl;
    const int width = logit ? triangle+1 : 1;
    check(cudaMemcpy(a.xy.ptr,beta,a.k*p*sizeof(double),cudaMemcpyHostToDevice));
    const dim3 grid(a.seg,a.k);
    if (logit) reduce_rows<true><<<grid,threads>>>(a.n,a.x.ptr,a.y.ptr,a.xy.ptr,a.partial.ptr);
    else reduce_rows<false><<<grid,threads>>>(a.n,a.x.ptr,a.y.ptr,a.xy.ptr,a.partial.ptr);
    check(cudaGetLastError());
    finish<<<a.k,32>>>(a.partial.ptr,a.out.ptr,a.seg,width);
    check(cudaGetLastError());
    check(cudaMemcpy(out,a.out.ptr,a.k*width*sizeof(double),cudaMemcpyDeviceToHost));
}
} // namespace panel
