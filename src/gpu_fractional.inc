R"cuda(
#ifdef FRACTIONAL_CRT
// One warp per draw. Each lane handles two consecutive cells and the
// prefix of both ballots indexes the independent value stream in cell order.
struct ValueBin {
    u64 reciprocal;
    unsigned start, size, threshold;
};
struct Fractional {
    const double *prob, *pool, *records, *inverse, *correction;
    const unsigned char *strata;
    const ValueBin *bins;
    unsigned n, p;
    double scale;

    __device__ bool selected(unsigned i, u64 word) const {
        return i < n && double(word >> 11) * 0x1p-53 < prob[i];
    }
    __device__ void add(double *s, unsigned i, u64 word) const {
        const auto b = bins[strata ? strata[i] : 0];
        // Exact word % size using a precomputed reciprocal. A bounded
        // rejection shifts all later value indices, requiring a replay.
        u64 index = word - __umul64hi(word, b.reciprocal) * b.size;
        if (index >= b.size)
            index -= b.size;
        const double g = pool[b.start + unsigned(index)];
        const double *r = records + i * (p + 2);
        s[0] += g * r[0];
        s[1] += g * g * r[1];
#pragma unroll
        for (unsigned j = 0; j < 7; ++j)
            if (j < p) s[2+j] += g * r[2+j];
    }
    __device__ double score(const double *s) const {
        double offset = 0, projection = 0;
#pragma unroll
        for (unsigned i = 0; i < 7; ++i) {
            if (i >= p) continue;
            double solved = 0;
#pragma unroll
            for (unsigned j = 0; j < 7; ++j)
                if (j < p) solved += inverse[p*i+j] * s[2+j];
            projection += s[i+2] * solved;
            offset += s[i+2] * correction[i];
        }
        const double info = s[1] - projection;
        return info > 1.e-12 * fmax(1., s[1]) ? (s[0] - offset) / sqrt(info * scale) : 0.;
    }
};
struct FractionalStreams {
    u64 seed, value_seed;
    unsigned test, value_test;
    __device__ u64 value(unsigned draw, u64 pos) const {
        const auto pair = philox_block(value_seed, value_test, draw, pos / 2);
        return pos & 1 ? pair.y : pair.x;
    }
};

// Ordered summation preserves inclusive ties with the observed statistic.
__device__ __noinline__ double ordered_fraction(const Fractional &x, unsigned draw,
                                               const FractionalStreams &rng) {
    double s[9] = {};
    u64 pos = 0;
    for (unsigned i = 0; i < x.n; ++i) {
        const auto pair = philox_block(rng.seed, rng.test, draw, i / 2);
        if (!x.selected(i, i & 1 ? pair.y : pair.x)) continue;
        const auto threshold = x.bins[x.strata ? x.strata[i] : 0].threshold;
        u64 w;
        do w = rng.value(draw, pos++); while (w < threshold);
        x.add(s, i, w);
    }
    return x.score(s);
}
extern "C" __global__ void fractional(Fractional x, FractionalStreams rng, unsigned first,
                                       unsigned count, double observed, double *out) {
    const unsigned d = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (d >= count) return;
    const unsigned lane = threadIdx.x & 31, mask = (1u << lane) - 1, draw = first + d;
    double s[9] = {};
    unsigned total = 0;
    bool rejected = false;
    for (unsigned base = 0; base < x.n; base += 64) {
        const unsigned i = base + 2 * lane;
        const auto pair = philox_block(rng.seed, rng.test, draw, i / 2);
        const bool a = x.selected(i, pair.x), b = x.selected(i + 1, pair.y);
        const unsigned left = __ballot_sync(~0u, a), right = __ballot_sync(~0u, b);
        unsigned pos = total + __popc(left & mask) + __popc(right & mask);
        total += __popc(left) + __popc(right);
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            if (!(j ? b : a)) continue;
            const auto word = rng.value(draw, pos++);
            rejected |= word < x.bins[x.strata ? x.strata[i+j] : 0].threshold;
            x.add(s, i+j, word);
        }
    }
    const bool retry = __any_sync(~0u, rejected);
#pragma unroll
    for (int step = 16; step; step >>= 1)
#pragma unroll
        for (int j = 0; j < 9; ++j)
            s[j] += __shfl_down_sync(~0u, s[j], step);
    if (lane == 0) {
        double z = x.score(s);
        if (retry || !isfinite(z) || fabs(z - observed) <= 1.e-9 * fmax(1., fabs(observed)))
            z = ordered_fraction(x, draw, rng);
        out[d] = z;
    }
}
#endif
)cuda"
