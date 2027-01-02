// Effect fits: negative-binomial models of q shared columns and the pair's own
// indicator, one joint Newton solve per pair, in batches. Included by solver.cu
// inside namespace gpu_newton, whose accept, solve and merge kernels it uses.
//
// Each pair first gets the CPU fit()'s diagnostic, a Poisson fit of the same
// model. Where that shows no overdispersion, the CPU runs from two starts and
// keeps the better; such pairs, and those whose Poisson fit fails, are left to it.
// The fits of the legacy task keep such pairs here, by the same rule.
//
// A pair's cells are one 32-bit word each: the count, with the indicator in the
// top bit. Each fit's rows are split into blocks by the number of cells alone,
// so a result does not depend on how many fits share a batch.
namespace {
constexpr unsigned indicator_bit = 0x80000000u;
// Rows a thread adds up before the block reduces its sums.
constexpr int effect_thread_rows = 32;

// The response's log factorials and small-count tail, as initialize() computes
// them, and the start values.
__global__ void effect_initialize(const unsigned *cells, int n, const Result *start, int q,
                                  State *states, int *ids) {
    const int f = blockIdx.x, j = threadIdx.x;
    __shared__ double sums[2];
    __shared__ int freq[65];
    if (j <= 64)
        freq[j] = 0;
    __syncthreads();
    cells += static_cast<size_t>(f) * n;
    double v[2]{};
    for (int i = j; i < n; i += block) {
        const unsigned y = cells[i] & ~indicator_bit;
        if (!y)
            continue;
        v[0] += y;
        if (y > 1 && y <= 64)
            v[1] += lgamma(1. + y);
        if (y <= 64)
            atomicAdd(freq + y, 1);
    }
    collapse(v, sums, 0, 2);
    __syncthreads();
    State &s = states[f];
    if (j < q)
        s.fit.beta[j] = start[f].beta[j];
    if (!j) {
        ids[f] = f;
        s.fit.theta = start[f].theta;
        s.log_factorial = sums[1];
        if (!(sums[0] > 0))
            s.fit.status = 1;
    }
    if (j < 64) {
        int total = 0;
        for (int i = j + 1; i <= 64; ++i)
            total += freq[i];
        s.above[j] = total;
    }
}

// How a pair whose Poisson fit shows no overdispersion is fitted here.
enum Route { ordinary, warm, cold, poisson_limit };

// After the Poisson fit: back to the start values for the pairs it leaves here.
// A pair of the legacy task whose Poisson fit shows no overdispersion stays as
// well, and its Poisson fit is kept for the comparison.
__global__ void effect_restart(const Result *start, int q, State *states, int m, int *next,
                               int *remaining, Result *diagnostic, int *route) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m)
        return;
    State &s = states[f];
    route[f] = ordinary;
    if (s.legacy_stop && s.fit.status == 3) {
        diagnostic[f] = s.fit;
        route[f] = warm;
        s.fit.status = 0;
    }
    if (s.fit.status)
        return;
    for (int j = 0; j < q; ++j)
        s.fit.beta[j] = start[f].beta[j];
    s.fit.beta[q] = 0;
    s.fit.theta = start[f].theta;
    s.fit.steps = s.fit.retries = s.fit.evaluations = 0;
    s.age = 0;
    s.pending = s.saved = false;
    next[atomicAdd(remaining, 1)] = f;
}

// The CPU fit()'s rule for a pair whose Poisson fit shows no overdispersion.
// The likelihood of such a model can have its maximum at the Poisson limit, or
// a maximum inside the bounds of theta that a start at the null's theta does
// not reach. The fit from the null's values stands if it converged inside the
// bounds with a likelihood no lower than the Poisson fit's. Otherwise the pair
// is fitted again, from the Poisson coefficients and the default theta.
__global__ void effect_second(const Result *diagnostic, int *route, int q, double theta,
                              State *states, int m, int *next, int *remaining) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m || route[f] != warm)
        return;
    State &s = states[f];
    if (!checked_result(s.fit).status && !(s.fit.loglik < diagnostic[f].loglik))
        return;
    route[f] = cold;
    for (int j = 0; j <= q; ++j)
        s.fit.beta[j] = diagnostic[f].beta[j];
    s.fit.theta = theta;
    s.fit.status = 0;
    s.age = 0;
    s.pending = s.saved = false;
    next[atomicAdd(remaining, 1)] = f;
}

// The second fit stands on the same terms. Otherwise the pair is at the Poisson
// limit: the Poisson coefficients, with theta at its upper bound. A fit that
// ends at the lower bound of theta with the higher likelihood is left as it is,
// and its status sends it to the caller.
__global__ void effect_limit(const Result *diagnostic, int *route, int q, State *states, int m) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= m || route[f] != cold)
        return;
    State &s = states[f];
    const bool lower = !s.fit.status && s.fit.theta <= 1.00001e-6;
    if (!(s.fit.loglik < diagnostic[f].loglik) && (lower || !checked_result(s.fit).status))
        return;
    route[f] = poisson_limit;
    for (int j = 0; j <= q; ++j)
        s.fit.beta[j] = diagnostic[f].beta[j];
    s.fit.theta = 1e8;
    s.fit.loglik = diagnostic[f].loglik;
    s.fit.status = 0;
    s.pending = s.saved = false;
}

// The estimates, as export_fits gives them. A pair at the Poisson limit has
// theta at its bound by the rule above, which is no failure.
__global__ void effect_export(const State *states, const int *route, Result *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        out[i] = route[i] == poisson_limit ? states[i].fit : checked_result(states[i].fit);
}

// The row kernel. Terms of the indicator's row and column are added only for
// the cells that have it.
template <int Q, Pass pass, Model family = joint>
__global__ void __launch_bounds__(block)
    effect_rows(const State *states, const int *ids, const double *xt, const double *offset,
                const unsigned *cells, int n, double *partial) {
    constexpr int p = Q + 1, K = width(p), information = scalar + 2 * p;
    const int b = blockIdx.y, f = ids[b];
    const double t = states[f].fit.theta;
    double beta[p];
#pragma unroll
    for (int j = 0; j < p; ++j)
        beta[j] = states[f].fit.beta[j];
    cells += static_cast<size_t>(f) * n;
    double local[K]{};
    for (int i = blockIdx.x * block + threadIdx.x; i < n; i += block * gridDim.x) {
        double x[Q], eta = offset[i];
#pragma unroll
        for (int j = 0; j < Q; ++j) {
            x[j] = xt[j * n + i];
            eta += beta[j] * x[j];
        }
        const unsigned v = cells[i];
        const bool treated = v & indicator_bit;
        if (treated)
            eta += beta[Q];
        double w, score, cross;
        observation<pass>(eta, pass == fisher ? 0. : double(v & ~indicator_bit), t, family, true,
                          local, w, score, cross);
#pragma unroll
        for (int j = 0; j < Q; ++j) {
            if (pass == both) {
                local[scalar + j] += x[j] * score;
                local[scalar + p + j] += x[j] * cross;
            }
            const double wx = w * x[j];
#pragma unroll
            for (int k = 0; k <= j; ++k)
                local[information + tri(j) + k] += wx * x[k];
        }
        if (treated) {
            if (pass == both) {
                local[scalar + Q] += score;
                local[scalar + p + Q] += cross;
            }
#pragma unroll
            for (int k = 0; k < Q; ++k)
                local[information + tri(Q) + k] += w * x[k];
            local[information + tri(Q) + Q] += w;
        }
    }
    collapse(local, partial + (static_cast<size_t>(b) * gridDim.x + blockIdx.x) * K, 0, K);
}

int effect_segments(int n) {
    return (n - 1) / (block * effect_thread_rows) + 1;
}
} // namespace

struct Effects::Impl {
    int n, q, capacity, segments;
    Buffer<double> xt, offsets, partial, stats;
    Buffer<unsigned> cells;
    Buffer<State> state;
    Buffer<int> first, second, remaining, route;
    Buffer<Result> results, diagnostic;

    Impl(int n, int q, int capacity)
        : n(n), q(q), capacity(capacity), segments(effect_segments(n)),
          xt(static_cast<std::size_t>(n) * q), offsets(n),
          partial(static_cast<std::size_t>(width(q + 1)) * segments * capacity),
          stats(static_cast<std::size_t>(width(q + 1)) * capacity),
          cells(static_cast<std::size_t>(n) * capacity), state(capacity), first(capacity),
          second(capacity), remaining(1), route(capacity), results(capacity), diagnostic(capacity) {
    }

    // Newton rounds until every listed fit has converged or failed. A Poisson
    // fit that converges also checks its moment estimate of theta.
    template <int Q, Model family> void iterate(int active, int *&ids, int *&next) {
        constexpr int p = Q + 1, K = width(p);
        while (active) {
            effect_rows<Q, both, family><<<dim3(segments, active), block>>>(
                state.ptr, ids, xt.ptr, offsets.ptr, cells.ptr, n, partial.ptr);
            check(cudaGetLastError());
            merge<K><<<active, 64>>>(partial.ptr, segments, stats.ptr, K);
            if constexpr (family == joint)
                add_histogram<<<active, block>>>(state.ptr, ids, stats.ptr, K);
            check(cudaMemset(remaining.ptr, 0, sizeof(int)));
            solve<false, family><<<active, 64>>>(state.ptr, ids, p, stats.ptr, family,
                                                 family == poisson, 1., false, false, next,
                                                 remaining.ptr);
            check(cudaGetLastError());
            check(cudaMemcpy(&active, remaining.ptr, sizeof(int), cudaMemcpyDeviceToHost));
            std::swap(ids, next);
        }
    }

    template <int Q>
    void fit(int m, const std::uint32_t *host, const Result *start, Result *out, bool legacy_stop,
             double cold_theta) {
        constexpr int p = Q + 1, K = width(p);
        cells.load(host, static_cast<std::size_t>(n) * m);
        results.load(start, m);
        check(cudaMemset(state.ptr, 0, sizeof(State) * m));
        if (legacy_stop)
            legacy_stop_all<<<(m + block - 1) / block, block>>>(state.ptr, m);
        effect_initialize<<<m, block>>>(cells.ptr, n, results.ptr, Q, state.ptr, first.ptr);
        check(cudaGetLastError());
        int active = m, *ids = first.ptr, *next = second.ptr;
        iterate<Q, poisson>(active, ids, next);
        check(cudaMemset(remaining.ptr, 0, sizeof(int)));
        effect_restart<<<(m + block - 1) / block, block>>>(
            results.ptr, Q, state.ptr, m, ids, remaining.ptr, diagnostic.ptr, route.ptr);
        check(cudaGetLastError());
        check(cudaMemcpy(&active, remaining.ptr, sizeof(int), cudaMemcpyDeviceToHost));
        iterate<Q, joint>(active, ids, next);
        if (legacy_stop) {
            check(cudaMemset(remaining.ptr, 0, sizeof(int)));
            effect_second<<<(m + block - 1) / block, block>>>(
                diagnostic.ptr, route.ptr, Q, cold_theta, state.ptr, m, ids, remaining.ptr);
            check(cudaGetLastError());
            check(cudaMemcpy(&active, remaining.ptr, sizeof(int), cudaMemcpyDeviceToHost));
            iterate<Q, joint>(active, ids, next);
            effect_limit<<<(m + block - 1) / block, block>>>(diagnostic.ptr, route.ptr, Q,
                                                             state.ptr, m);
            check(cudaGetLastError());
        }
        // Standard errors from the expected information at the estimates.
        index_all<<<(m + block - 1) / block, block>>>(first.ptr, m);
        effect_rows<Q, fisher><<<dim3(segments, m), block>>>(
            state.ptr, first.ptr, xt.ptr, offsets.ptr, cells.ptr, n, partial.ptr);
        check(cudaGetLastError());
        merge<K><<<m, 64>>>(partial.ptr, segments, stats.ptr, K);
        solve<true, joint><<<m, 64>>>(state.ptr, first.ptr, p, stats.ptr, joint, false, 1., false,
                                      false, nullptr, nullptr);
        effect_export<<<(m + block - 1) / block, block>>>(state.ptr, route.ptr, results.ptr, m);
        check(cudaGetLastError());
        check(cudaMemcpy(out, results.ptr, sizeof(Result) * m, cudaMemcpyDeviceToHost));
    }
};

std::size_t Effects::shared_bytes(int n, int q) {
    return sizeof(double) * static_cast<std::size_t>(n) * (q + 1);
}
std::size_t Effects::fit_bytes(int n, int q) {
    return sizeof(unsigned) * static_cast<std::size_t>(n) +
           sizeof(double) * width(q + 1) * (effect_segments(n) + 1) + sizeof(State) +
           2 * sizeof(Result) + 3 * sizeof(int);
}
Effects::Effects(int n, int q, int capacity, const double *x, const double *offset) {
    if (q < 1 || q > 7 || n <= q + 1 || capacity < 1 || capacity > 65535)
        throw std::invalid_argument("unsupported GPU effect batch dimensions");
    // An allocation that failed elsewhere in this thread is not this solver's.
    cudaGetLastError();
    impl = std::make_unique<Impl>(n, q, capacity);
    std::vector<double> columns(static_cast<std::size_t>(n) * q);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < q; ++j)
            columns[static_cast<std::size_t>(j) * n + i] = x[static_cast<std::size_t>(i) * q + j];
    impl->xt.load(columns.data(), columns.size());
    impl->offsets.load(offset, n);
}
Effects::~Effects() = default;
void Effects::fit(int m, const std::uint32_t *cells, const Result *start, Result *out,
                  bool legacy_stop, double cold_theta) {
    if (m < 1 || m > impl->capacity)
        throw std::invalid_argument("unsupported GPU effect batch size");
    switch (impl->q) {
    case 1:
        return impl->fit<1>(m, cells, start, out, legacy_stop, cold_theta);
    case 2:
        return impl->fit<2>(m, cells, start, out, legacy_stop, cold_theta);
    case 3:
        return impl->fit<3>(m, cells, start, out, legacy_stop, cold_theta);
    case 4:
        return impl->fit<4>(m, cells, start, out, legacy_stop, cold_theta);
    case 5:
        return impl->fit<5>(m, cells, start, out, legacy_stop, cold_theta);
    case 6:
        return impl->fit<6>(m, cells, start, out, legacy_stop, cold_theta);
    case 7:
        return impl->fit<7>(m, cells, start, out, legacy_stop, cold_theta);
    }
}

Staging::Staging(std::size_t count) {
    void *memory = nullptr;
    if (cudaMallocHost(&memory, count * sizeof(std::uint32_t)) == cudaSuccess)
        pinned = static_cast<std::uint32_t *>(memory);
    else {
        cudaGetLastError();
        pageable.resize(count);
    }
}
Staging::~Staging() {
    if (pinned)
        cudaFreeHost(pinned);
}

std::size_t free_memory() {
    std::size_t available = 0, total = 0;
    const auto rc = cudaMemGetInfo(&available, &total);
    if (rc == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return 0;
    }
    check(rc);
    return available;
}
