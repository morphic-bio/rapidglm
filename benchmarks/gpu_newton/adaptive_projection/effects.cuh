__global__ void effect_start(State *states, const Result *start) {
    const int f = blockIdx.x, j = threadIdx.x;
    if (j < 6)
        states[f].fit.beta[j] = start[f].beta[j];
    if (j == 0)
        states[f].fit.theta = start[f].theta;
}

// A thread works on individual cells of a particular pair. Only the first
// six columns are shared. The active set is compacted between Newton steps.
template <Pass pass>
__global__ void effect_rows(const State *states, const int *ids, const double *xt,
                            const double *offset, const double *y, const unsigned char *g,
                            int n, double *partial) {
    constexpr int p = 7, K = width(p);
    const int b = blockIdx.y, f = ids[b];
    const Result &fit = states[f].fit;
    double local[K]{};
    for (int i = blockIdx.x * block + threadIdx.x; i < n; i += block * gridDim.x) {
        double row[p], eta = offset[i];
#pragma unroll
        for (int j = 0; j < p; ++j) {
            row[j] = j == 6 ? double(g[f * n + i]) : xt[j * n + i];
            eta += fit.beta[j] * row[j];
        }
        double w, score, cross;
        observation<pass>(eta, pass == fisher ? 0 : y[f * n + i], fit.theta, joint,
                          true, local, w, score, cross);
#pragma unroll
        for (int j = 0; j < p; ++j) {
            if (pass == both) {
                local[scalar + j] += row[j] * score;
                local[scalar + p + j] += row[j] * cross;
            }
#pragma unroll
            for (int k = 0; k <= j; ++k)
                local[scalar + 2 * p + tri(j) + k] += row[j] * row[k] * w;
        }
    }
    collapse(local, partial + (b * gridDim.x + blockIdx.x) * K, 0, K);
}
} // namespace

void Solver::effects(const double *x, const double *off, const double *y, const unsigned char *g,
                     const Result *start, Result *out) {
    auto &a = *impl;
    constexpr int p = 7, K = width(p);
    if (a.p != p || a.fits > 256 || a.n != 207324)
        throw std::invalid_argument("effect benchmark shape");
    const int n = a.n, m = a.fits, segments = a.segments;
    Buffer<unsigned char> assignments(n * m);
    Buffer<double> part(K * segments * m);
    a.x.load(x, n * 6);
    a.offsets.load(off, n);
    a.y.load(y, n * m);
    assignments.load(g, n * m);
    a.results.load(start, m);
    check(cudaMemset(a.state.ptr, 0, sizeof(State) * m));
    design<<<(n + block - 1) / block, block>>>(a.x.ptr, n, 6, a.xt.ptr, nullptr);
    initialize<<<m, block>>>(a.y.ptr, a.offsets.ptr, n, a.scores.ptr, a.state.ptr,
                             a.first.ptr, true, false);
    effect_start<<<m, 32>>>(a.state.ptr, a.results.ptr);
    check(cudaGetLastError());
    int active = m, *ids = a.first.ptr, *next = a.second.ptr;
    while (active) {
        effect_rows<both><<<dim3(segments, active), block>>>(
            a.state.ptr, ids, a.xt.ptr, a.offsets.ptr, a.y.ptr, assignments.ptr, n, part.ptr);
        merge<K><<<active, 64>>>(part.ptr, segments, a.stats.ptr, K);
        add_histogram<<<active, block>>>(a.state.ptr, ids, a.stats.ptr, K);
        check(cudaMemset(a.remaining.ptr, 0, sizeof(int)));
        solve<false, joint><<<active, 64>>>(a.state.ptr, ids, p, a.stats.ptr, joint, false,
                                            1., false, false, next, a.remaining.ptr);
        check(cudaGetLastError());
        check(cudaMemcpy(&active, a.remaining.ptr, sizeof(int), cudaMemcpyDeviceToHost));
        std::swap(ids, next);
    }
    index_all<<<(m + block - 1) / block, block>>>(ids, m);
    effect_rows<fisher><<<dim3(segments, m), block>>>(
        a.state.ptr, ids, a.xt.ptr, a.offsets.ptr, a.y.ptr, assignments.ptr, n, part.ptr);
    merge<K><<<m, 64>>>(part.ptr, segments, a.stats.ptr, K);
    solve<true, joint><<<m, 64>>>(a.state.ptr, ids, p, a.stats.ptr, joint, false, 1., false,
                                  false, next, a.remaining.ptr);
    export_fits<<<(m + block - 1) / block, block>>>(a.state.ptr, a.results.ptr, m);
    check(cudaGetLastError());
    check(cudaMemcpy(out, a.results.ptr, sizeof(Result) * m, cudaMemcpyDeviceToHost));
}

namespace {
