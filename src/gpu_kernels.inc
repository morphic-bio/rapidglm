R"cuda(
// One thread per draw. The serial cell order and separate FP64 dot products
// preserve the host score convention. This kernel consumes precomputed CRT
// indices and deliberately uses no device RNG.
extern "C" __global__ void legacy_scores(const unsigned long long *offsets, const unsigned *indices,
                                         const double *cells, const double *inverse, int p,
                                         int first, int count, double *scores) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= count) return;
    double sum[9] = {};
    for (auto k = offsets[first+d]; k < offsets[first+d+1]; ++k) {
        const double *record = cells + (p+2) * indices[k];
#pragma unroll
        for (int j = 0; j < 9; ++j)
            if (j < p+2) sum[j] += record[j];
    }
    double projection = 0.;
#pragma unroll
    for (int i = 0; i < 7; ++i) {
        if (i < p) {
            double solved = 0.;
#pragma unroll
            for (int j = 0; j < 7; ++j)
                if (j < p) solved += inverse[i*p+j] * sum[j+2];
            projection += sum[i+2] * solved;
        }
    }
    const double info = sum[1] - projection;
    scores[d] = info > 1e-12 * fmax(1., sum[1]) ? sum[0] / sqrt(info) : 0.;
}

// Each block reduces one permutation. Invalid variants have NaN inverse
// information. A permutation with no finite score must still fail.
extern "C" __global__ void gaussian_max(const float *scores, const double *inverse,
                                       int m, double *out) {
    __shared__ double v[256];
    int j = threadIdx.x;
    double best = -1;
    for (long long q = j; q < m; q += 256) {
        double x = fabs((double)scores[(long long)blockIdx.x * m + q]) * inverse[q];
        if (isfinite(x) && x > best)
            best = x;
    }
    v[j] = best;
    __syncthreads();
    for (int k = 128; k; k >>= 1) {
        if (j < k && v[j+k] > v[j])
            v[j] = v[j+k];
        __syncthreads();
    }
    if (!j)
        out[blockIdx.x] = v[0] >= 0 ? v[0] : __longlong_as_double(0x7ff8000000000000LL);
}
// A mixed-precision screen only. For A = L^-1 D^-1 X'W each row has
// unit norm after division by sqrt(W). By Cauchy-Schwarz the sum of
// absolute terms in each dot against g is <= sqrt(g'Wg). For the projected
// score residual use its measured weighted norm. Inflate the dot-product
// rounding envelope for conversion to float and the two projections.
// Always retain uncertain information and recompute candidates on the CPU.
extern "C" __global__ void bounds(const float *dots, const float *v, const double *norms,
                                  double2 *ranges, int n, int m, int p) {
    int k = blockIdx.y, q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= m)
        return;
    int idx = k * m + q;
    const float *s = dots + k * (p + 1) * m + q;
    double ss = 0;
    for (int j = 0; j < p; ++j) {
        double z = s[j * m];
        ss += z * z;
    }
    double eps = (n + 16) * 0x1p-23, upper = v[idx] / (1 - eps), lower = v[idx] / (1 + eps);
    double error = eps * sqrt(p * upper);
    double a = sqrt(ss) + error, b = fmax(0., sqrt(ss) - error);
    double info_min = lower - a * a, info_max = upper - b * b;
    double u = fabs((double)s[p * m]), du = eps * norms[k] * sqrt(upper);
    double2 interval = make_double2(0., 1.e300);
    if (info_min > 1.e-12 * fmax(1., upper) && isfinite(info_max) && isfinite(u + du)) {
        interval.x = fmax(0., u - du) / sqrt(info_max);
        interval.y = (u + du) / sqrt(info_min);
    }
    ranges[idx] = interval;
}
extern "C" __global__ void choose(const double2 *ranges, unsigned char *keep, int m) {
    int base = blockIdx.x * m, t = threadIdx.x;
    __shared__ double best[256];
    double lower = 0;
    for (int q = t; q < m; q += 256)
        lower = fmax(lower, ranges[base + q].x);
    best[t] = lower;
    __syncthreads();
    for (int step = 128; step; step >>= 1) {
        if (t < step)
            best[t] = fmax(best[t], best[t + step]);
        __syncthreads();
    }
    for (int q = t; q < m; q += 256)
        keep[base + q] = ranges[base + q].y >= best[0];
}

// The same ARS counter stream and exponential ziggurat as resampling.hpp.
// Each thread owns a complete draw. Skip duplicates and sum records in
// ascending cell order. No lists of selected cells cross the PCIe bus.
using u64 = unsigned long long;
// Same counter layout, ten rounds and high-word-first packing as
// CounterRng(seed, test, draw). ARS uses block zero for its key.
__device__ ulonglong2 philox_block(u64 seed, unsigned test, unsigned draw, u64 block) {
    unsigned a = unsigned(block), b = unsigned(block >> 32), c = draw, d = test;
    unsigned lo = unsigned(seed), hi = unsigned(seed >> 32);
#pragma unroll
    for (int round = 0; round < 10; ++round) {
        const u64 x = 0xD2511F53ULL * a, y = 0xCD9E8D57ULL * c;
        a = unsigned(y >> 32) ^ b ^ lo;
        c = unsigned(x >> 32) ^ d ^ hi;
        b = unsigned(y);
        d = unsigned(x);
        lo += 0x9E3779B9U;
        hi += 0xBB67AE85U;
    }
    return make_ulonglong2((u64(a) << 32) | b, (u64(c) << 32) | d);
}

// One block per permutation. Generate swap destinations in parallel,
// then replay Fisher-Yates in order. A rejected word would shift the rest
// of the stream, so in that rare case request the host shuffler.
extern "C" __global__ void shuffle_gaussian(const double *y, int n, u64 seed, unsigned test,
                                             unsigned first, double *dest, unsigned *retry) {
    __shared__ unsigned index[1024], swaps[1024];
    const int j=threadIdx.x;
    for(int i=j;i<n;i+=256) index[i]=i;
    for(int i=j*2;i<n-1;i+=512) {
        const auto v=philox_block(seed,test,first+blockIdx.x,i/2);
        for(int h=0;h<2 && i+h<n-1;h++){
            const u64 value=h?v.y:v.x;
            const unsigned r=n-i-h;
            if(value<(0ULL-r)%r) atomicExch(retry,1U);
            swaps[r-1]=unsigned(value%r);
        }
    }
    __syncthreads();
    if(!j) for(int i=n-1;i>0;--i){
        const unsigned k=swaps[i], z=index[i];
        index[i]=index[k];
        index[k]=z;
    }
    __syncthreads();
    for(int i=j;i<n;i+=256)dest[blockIdx.x*n+i]=y[index[i]];
}
// The same centering criterion and cancellation fallback as
// qtl_projected_maxima. Q is row-major and the draws are column-major.
extern "C" __global__ void scale_gaussian(const double *draws, const double *q, const double *t,
                                           int n, int p, double norm, double centre,
                                           double cutoff, float *scaled,unsigned *retry) {
    __shared__ double inverse;
    __shared__ int residual;
    const int j=threadIdx.x;
    t+=blockIdx.x*p;
    if(!j){
        double rss=norm;
        for(int k=0;k<p;k++) rss-=t[k]*t[k];
        if(!(rss>1e-6*norm)) atomicExch(retry,1U);
        inverse=rss>0?1/sqrt(rss/(n-p)):0;
        residual=rss<cutoff;
    }
    __syncthreads();
    for(int i=j;i<n;i+=256){
        const int pos=blockIdx.x*n+i;
        double fitted=centre;
        if(residual){
            fitted=0;
            for(int k=0;k<p;k++)fitted+=q[i*p+k]*t[k];
        }
        scaled[pos]=float((draws[pos]-fitted)*inverse);
    }
}
extern "C" {
__device__ unsigned mix[4][256];
__device__ unsigned char sbox[256];
__device__ double width[256], height[256];
__device__ u64 inside[256];
}
struct Gaps {
    u64 lo, hi, word, block;
    bool second;
    const unsigned (*mix)[256];
    const unsigned char *sbox;
    __device__ u64 next() {
        if (second) {
            second = false;
            return word;
        }
        u64 low = lo, high = hi, first = low ^ block++;
        unsigned w[4] = {(unsigned)first, (unsigned)(first >> 32), (unsigned)high,
                         (unsigned)(high >> 32)};
#ifdef RESIDENT_CRT
// Partial unrolling avoids the register pressure of expanding all ten rounds.
#pragma unroll 5
#else
#pragma unroll 1
#endif
        for (int round = 1; round <= 10; ++round) {
            low += 0x9E3779B97F4A7C15ULL;
            high += 0xBB67AE8584CAA73BULL;
            unsigned updated[4] = {(unsigned)low, (unsigned)(low >> 32), (unsigned)high,
                                   (unsigned)(high >> 32)};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                unsigned i = w[c] & 255, j = (w[(c + 1) & 3] >> 8) & 255;
                unsigned k = (w[(c + 2) & 3] >> 16) & 255, l = w[(c + 3) & 3] >> 24;
                if (round < 10)
                    updated[c] ^= mix[0][i] ^ mix[1][j] ^ mix[2][k] ^ mix[3][l];
                else
                    updated[c] ^= (unsigned)sbox[i] | (unsigned)sbox[j] << 8 |
                                  (unsigned)sbox[k] << 16 | (unsigned)sbox[l] << 24;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c)
                w[c] = updated[c];
        }
        second = true;
        word = w[2] | ((u64)w[3] << 32);
        return w[0] | ((u64)w[1] << 32);
    }
};

// Identical 53-bit ziggurat positions and word consumption to ExponentialZiggurat.
template <bool squeeze, class Words>
__device__ double gap(Words &rng) {
    for (;;) {
        const u64 bits = rng.next();
        const unsigned layer = bits & 255;
        const u64 pos = bits >> 11;
        const double x = (double)pos * width[layer];
        if (pos < inside[layer])
            return x;
        const double u = (double)(rng.next() >> 11) * 0x1p-53;
        if (!layer)
            return 7.69711747013104972 - log(1. - u);
        const double y = height[layer] + u * (height[layer - 1] - height[layer]);
        if (squeeze) {
            // For d = right edge - x in [0,1], 1+d <= exp(d) <= 1+d+d*d.
            // Keep the original FP64 comparison near either bound, including
            // enough slack for roundoff in the ziggurat edges and heights.
            const double h = height[layer], d = width[layer] * 0x1p53 - x;
            const double low = h * (1. + d);
            if (y < low - 1.e-12)
                return x;
            if (d <= 1. && y > low + h * d * d + 1.e-12)
                continue;
        }
        if (y < exp(-x))
            return x;
    }
}
// All designs through six columns use the original eight sums.
#ifndef CRT_COLUMNS
#define CRT_COLUMNS 6
#endif
constexpr int crt_sums = CRT_COLUMNS + 2;
struct DeviceLine {
    const double *end;
    const unsigned *guide;
    double total, scale;
};
struct DrawKey {
    u64 lo, hi, slot;
};
extern "C" __global__ void generate(const DeviceLine *lines, int n, const double *records,
                                    const DrawKey *keys, int count, int stride, double *sums) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= count)
        return;
    const auto key = keys[d];
    const auto line = lines[key.slot];
    const auto *end = line.end;
    const auto *guide = line.guide;
    const double scale = line.scale, total = line.total;
    Gaps rng{key.lo, key.hi, 0, 0, false, mix, sbox};
    double acc[crt_sums] = {};
    unsigned last = n;
    for (double t = gap<false>(rng); t < total; t += gap<false>(rng)) {
        unsigned i = guide[min(unsigned(n - 1), unsigned(t * scale))];
        while (end[i] <= t)
            ++i;
        if (i == last)
            continue;
        last = i;
#pragma unroll
        for (int k = 0; k < crt_sums; ++k)
            if (k < stride)
                acc[k] += records[(u64)i * stride + k];
    }
#pragma unroll
    for (int k = 0; k < crt_sums; ++k)
        if (k < stride)
            sums[d * stride + k] = acc[k];
}
// Expand a compact response to the same FP64 record consumed by generate().
extern "C" __global__ void records(const double *x, const double *r, const double *w, int n,
                                    int p, double *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double *row = out + i * (p + 2);
    row[0] = r[i];
    row[1] = w[i];
    for (int j = 0; j < p; ++j)
        row[j + 2] = x[i * p + j] * w[i];
}

#ifdef RESIDENT_CRT
// One descriptor per pair. All threads in a block work on the same pair.
// The parameters fit in kernel argument space, including the matrix shared
// by all pairs for one response.
struct Pair {
    DeviceLine line;
    u64 seed;
    double observed;
    unsigned test;
    int side; // -1 left, 0 both, +1 right
};
struct Tile {
    Pair jobs[CRT_TARGETS];
    double inverse[CRT_COLUMNS * CRT_COLUMNS], correction[CRT_COLUMNS], scale;
};

struct Philox {
    u64 seed, block, word;
    unsigned test, draw;
    bool second;
    __device__ u64 next() {
        if (second) {
            second = false;
            return word;
        }
        const auto pair = philox_block(seed, test, draw, block++);
        word = pair.y;
        second = true;
        return pair.x;
    }
};

#ifdef PACKED_CRT
// One 64-bit read gives the starting cell and four local boundary bins.
// 20 bits cover the CLI limit of one million cells. The first boundary has
// 12 fractional bits, the next three have 10 each. A clamped bin can tie
// but cannot reverse the order of a boundary and a query.
extern "C" __global__ void pack_guide(const double *end, const unsigned *starts,
                                      unsigned n, double scale, uint2 *packed) {
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const unsigned i = starts[k];
    unsigned cut[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const double v = end[min(n - 1, i + j)] * scale;
        cut[j] = unsigned(fmin(4095., fmax(0., (v - k) * 4096.)));
    }
    packed[k] = make_uint2((i << 12) | cut[0],
                           (cut[1] >> 2) | ((cut[2] >> 2) << 10) | ((cut[3] >> 2) << 20));
}

__device__ unsigned packed_owner(const DeviceLine &line, unsigned n, double t) {
    const unsigned v = unsigned((t * line.scale) * 4096.);
    const unsigned k = min(n - 1, v >> 12);
    const unsigned q = min(4095u, v - (k << 12)), r = q >> 2;
    const uint2 b = __ldg(reinterpret_cast<const uint2 *>(line.guide) + k);
    const unsigned a = b.x & 4095, x = b.y & 1023, y = (b.y >> 10) & 1023, z = b.y >> 20;
    unsigned i = (b.x >> 12) + unsigned(q > a) + unsigned(r > x) + unsigned(r > y)
                 + unsigned(r > z);
    // Strict bin comparisons skip only intervals known to end before t.
    // Resolve ties, repeated endpoints and any longer runs in the original FP64 line.
    if (q == a || r == x || r == y || r >= z)
        while (line.end[i] <= t)
            ++i;
    return i;
}
#endif

#ifdef FUSED_CRT
// The low bits index a slot. Its remaining bits select the slot or its alias.
__device__ unsigned alias_pick(const u64 *table, unsigned mask, u64 word) {
    const unsigned slot = unsigned(word) & mask;
    const u64 v = __ldg(table + slot);
    const u64 high = ~u64(mask);
    return (word & high) < (v & high) ? slot : (unsigned(v) & mask);
}

#ifdef DIRECT_CRT
// Same CounterRng(seed,test,draw) words as the host's direct Bernoulli sampler.
__device__ bool direct_pick(u64 v, double p) { return double(v >> 11) * 0x1.0p-53 < p; }
__device__ void direct_sum(const Pair &job, unsigned draw, const double *records,
                           int n, int p, double *acc, double *scratch) {
    const int t = threadIdx.x, lane = t & 31, warp = t / 32;
    double a[crt_sums] = {};
    for (int i = 2*t; i < n; i += 2*256) {
        const auto words = philox_block(job.seed, job.test, draw, i/2);
        for (int h = 0; h < 2 && i+h<n; ++h) {
            if (!direct_pick(h ? words.y : words.x,job.line.end[i+h])) continue;
            const double *v=records+(i+h)*(p+2);
#pragma unroll
            for(int j=0;j<crt_sums;j++) if(j<p+2) a[j]+=v[j];
        }
    }
#pragma unroll
    for(int j=0;j<crt_sums;++j) {
        for(int h=16;h;h>>=1) a[j]+=__shfl_down_sync(0xffffffffu,a[j],h);
        if (!lane) scratch[8*j+warp] = a[j];
    }
    __syncthreads();
    if (t < crt_sums) {
        double v = 0;
        for (int j = 0; j < 8; ++j) v += scratch[8*t+j];
        acc[t] = v;
    }
    __syncthreads();
}
__device__ void direct_ordered(const Pair &job,unsigned draw,const double *records,int n,int p,double *acc) {
    for (int j=0;j<p+2;++j) acc[j]=0;
    for (int i=0;i<n;i+=2) {
        const auto words=philox_block(job.seed,job.test,draw,i/2);
        for (int h=0;h<2 && i+h<n;++h) {
            if(direct_pick(h ? words.y : words.x,job.line.end[i+h]))
                for (int j=0;j<p+2;++j) acc[j]+=records[(i+h)*(p+2)+j];
        }
    }
}
#endif

// One 256-thread block per draw. Each event has a 12-bit ordinal, so there
// are at most 4095 insertions into 4096 slots. Cell indices fit in 20 bits.
// Keep the smallest ordinal for each cell regardless of insertion order.
__device__ void fused_accumulate(const Pair &pair, unsigned draw, const double *records, int n,
                                 int p, double *acc, unsigned *seen) {
    constexpr unsigned slots = 4096, threads = 256;
    const unsigned t = threadIdx.x;
    const auto *table = reinterpret_cast<const u64 *>(pair.line.end);
    const unsigned mask = (1u << (32 - __clz(max(1, n - 1)))) - 1;
    const unsigned events = alias_pick(table, slots - 1,
                                       philox_block(pair.seed, pair.test, draw, 0).x);
    __shared__ union {
        unsigned location[slots];
        double partial[2 * threads];
    } work;
    for (unsigned j = t; j < slots; j += threads)
        seen[j] = ~0u;
    __syncthreads();
    for (unsigned j = 2 * t; j < events; j += 2 * threads) {
        const auto words = philox_block(pair.seed, pair.test, draw, 1 + j / 2);
#pragma unroll
        for (unsigned h = 0; h < 2; ++h) {
            if (j + h >= events)
                break;
            const unsigned i = alias_pick(table + slots, mask, h ? words.y : words.x);
            const unsigned key = (i << 12) | (j + h);
            unsigned s = i & (slots - 1);
            for (;;) {
                const unsigned old = atomicCAS(seen + s, ~0u, key);
                if (old == ~0u)
                    break;
                if ((old >> 12) == i) {
                    if (key < old)
                        atomicMin(seen + s, key);
                    break;
                }
                s = (s + 1) & (slots - 1);
            }
            work.location[j + h] = s;
        }
    }
    __syncthreads();

    // Four adjacent threads gather one record. The common six-column
    // design takes four adjacent double2 loads. No cell list leaves the block.
    const unsigned slice = t % 4;
    double a = 0, b = 0;
#if CRT_COLUMNS == 7
    double last = 0;
#endif
#pragma unroll 2
    for (unsigned j = t / 4; j < events; j += threads / 4) {
        const unsigned key = seen[work.location[j]];
        if ((key & (slots - 1)) != j)
            continue;
        const unsigned i = key >> 12;
        if (p == 6) {
            const auto x = __ldg(reinterpret_cast<const double2 *>(records) + 4 * i + slice);
            a += x.x;
            b += x.y;
        } else {
            const unsigned stride = p + 2;
            const double *row = records + stride * i;
            if (2 * slice < stride)
                a += row[2 * slice];
            if (2 * slice + 1 < stride)
                b += row[2 * slice + 1];
#if CRT_COLUMNS == 7
            if (p == 7 && slice == 0)
                last += row[8];
#endif
        }
    }
    __syncthreads();

    // Reuse the event index space. Each warp reduces one component in a fixed order.
    work.partial[t] = a;
    work.partial[threads + t] = b;
    __syncthreads();
    const unsigned warp = t / 32, lane = t % 32;
    const unsigned offset = (warp % 2) * threads + 4 * lane + warp / 2;
    double sum = work.partial[offset] + work.partial[offset + 128];
    for (int h = 16; h; h >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, h);
    if (!lane)
        acc[warp] = sum;
    __syncthreads();
#if CRT_COLUMNS == 7
    // Eight warps handled the first eight entries. Lane zero of each
    // four-thread gather accumulated the ninth. Reuse the same scratch.
    if (p == 7) {
        if (slice == 0)
            work.partial[t / 4] = last;
        __syncthreads();
        if (warp == 0) {
            double extra = work.partial[lane] + work.partial[lane + 32];
            for (int h = 16; h; h >>= 1)
                extra += __shfl_down_sync(0xffffffff, extra, h);
            if (!lane)
                acc[8] = extra;
        }
        __syncthreads();
    }
#endif
}

// A different summation order can break inclusive ties for discrete responses.
// On a close comparison the block leader reuses its hash table to recover the
// unique cells in CPU order. Compact in place, then Shell sort the indices.
__device__ void ordered_sum(unsigned *seen, const double *records, int p, double *acc) {
    int size = 0;
    for (int j = 0; j < 4096; ++j)
        if (seen[j] != ~0u)
            seen[size++] = seen[j] >> 12;
    for (int gap = 3280; gap; gap = (gap - 1) / 3) {
        for (int j = gap; j < size; ++j) {
            const unsigned cell = seen[j];
            int k = j;
            while (k >= gap && seen[k - gap] > cell) {
                seen[k] = seen[k - gap];
                k -= gap;
            }
            seen[k] = cell;
        }
    }
    for (int j = 0; j < p + 2; ++j)
        acc[j] = 0;
    for (int k = 0; k < size; ++k) {
        const auto *row = records + seen[k] * (p + 2);
        for (int j = 0; j < p + 2; ++j)
            acc[j] += row[j];
    }
}
#endif

// Match BinaryScoreWorkspace::finish and statistic_from in FP64. Keep the
// accumulation order and --fmad=false, including the two separate dots.
__device__ double projected_score(const Tile &tile, int p, const double *acc) {
    double correction = 0, projection = 0;
#pragma unroll
    for (int i = 0; i < CRT_COLUMNS; ++i) {
        if (i < p) {
            correction += acc[i+2] * tile.correction[i];
            double solved = 0;
#pragma unroll
            for (int j = 0; j < CRT_COLUMNS; ++j)
                if (j < p)
                    solved += tile.inverse[i*CRT_COLUMNS+j] * acc[j+2];
            projection += acc[i+2] * solved;
        }
    }
    const double info = acc[1] - projection;
    return info > 1e-12 * fmax(1., acc[1])
        ? (acc[0] - correction) / sqrt(info * tile.scale) : 0.;
}

extern "C" __global__ void projected(Tile tile, const double *records, int n, int p,
                                      unsigned first, int count, double *scores, int raw) {
#ifdef FUSED_CRT
    const unsigned d = blockIdx.x;
    __shared__ double acc[crt_sums];
    __shared__ __align__(8) unsigned seen[4096];
#ifdef DIRECT_CRT
    // The fused alias table has no scale. One marks a raw probability vector.
    // The dense sum borrows the table of seen cells for its partial sums. An
    // array of its own takes shared memory from the sparse path too, which
    // then needed 17% more time on an RTX 4060.
    const bool dense = tile.jobs[blockIdx.y].line.scale == 1.;
    if (dense)
        direct_sum(tile.jobs[blockIdx.y], first + d, records, n, p, acc,
                   reinterpret_cast<double *>(seen));
    else
#endif
        fused_accumulate(tile.jobs[blockIdx.y], first + d, records, n, p, acc, seen);
#ifdef RAPIDGLM_WARP_PROJECTION
    // Divide the small projection solve among the first warp. Each lane
    // retains the original order of products. Only lane zero stores a score.
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x;
    double solved = 0, projection = 0, correction = 0;
    if (lane < p) {
#pragma unroll
        for (int j = 0; j < CRT_COLUMNS; ++j)
            if (j < p) solved += tile.inverse[lane*CRT_COLUMNS+j] * acc[j+2];
    }
#pragma unroll
    for (int i = 0; i < CRT_COLUMNS; ++i) {
        const double s = __shfl_sync(0xffffffffu, solved, i);
        if (i < p) {
            projection += acc[i+2] * s;
            correction += acc[i+2] * tile.correction[i];
        }
    }
    if (lane) return;
    const double info = acc[1] - projection;
    double warp_score = info > 1.e-12 * fmax(1., acc[1])
                   ? (acc[0] - correction) / sqrt(info * tile.scale) : 0.;
#else
    if (threadIdx.x)
        return;
#endif
#else
#ifndef PHILOX_CRT
    __shared__ unsigned tables[4][256];
    __shared__ unsigned char last_round[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            tables[j][i] = mix[j][i];
        last_round[i] = sbox[i];
    }
    __syncthreads();
#endif
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= count)
        return;
    const auto &pair = tile.jobs[blockIdx.y];
    const auto line = pair.line;
#ifdef PHILOX_CRT
    Philox rng{pair.seed, 0, 0, pair.test, first + unsigned(d), false};
    constexpr bool squeeze = true;
#else
    const auto key = philox_block(pair.seed, pair.test, first + d, 0);
    Gaps rng{key.x, key.y, 0, 0, false, tables, last_round};
    constexpr bool squeeze = false;
#endif
    double acc[crt_sums] = {};
    unsigned last = n;
#ifdef PACKED_CRT
    // Generate the next position independently of the current cell loads.
    double t = gap<squeeze>(rng);
    while (t < line.total) {
        const double next = t + gap<squeeze>(rng);
        const unsigned i = packed_owner(line, n, t);
        t = next;
#else
    for (double t = gap<squeeze>(rng); t < line.total; t += gap<squeeze>(rng)) {
        unsigned i = line.guide[min(unsigned(n-1), unsigned(t * line.scale))];
        while (line.end[i] <= t)
            ++i;
#endif
        if (i == last)
            continue;
        last = i;
        // The six-column case has 64-byte records with 16-byte alignment.
        // Fetch adjacent doubles together, preserving the order within each sum.
        if (p == 6) {
            const auto *cell = reinterpret_cast<const double2 *>(records) + 4 * i;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const double2 x = __ldg(cell + j);
                acc[2*j] += x.x;
                acc[2*j+1] += x.y;
            }
        } else {
            const double *cell = records + i * (p + 2);
#pragma unroll
            for (int j = 0; j < crt_sums; ++j)
                if (j < p + 2)
                    acc[j] += cell[j];
        }
    }
#endif
    if (raw) {
#pragma unroll
        for (int j = 0; j < crt_sums; ++j)
            if (j < p + 2)
                scores[(blockIdx.y * count + d) * (p + 2) + j] = acc[j];
        return;
    }
#if defined(FUSED_CRT) && defined(RAPIDGLM_WARP_PROJECTION)
    double z = warp_score;
#else
    double z = projected_score(tile, p, acc);
#endif
#ifdef FUSED_CRT
    const double observed = tile.jobs[blockIdx.y].observed;
    if (!isfinite(z) || fabs(z - observed) <= 1.e-9 * fmax(1., fabs(observed))) {
#ifdef DIRECT_CRT
        if (dense)
            direct_ordered(tile.jobs[blockIdx.y], first + d, records, n, p, acc);
        else
#endif
            ordered_sum(seen, records, p, acc);
        z = projected_score(tile, p, acc);
    }
#endif
    scores[blockIdx.y * count + d] = z;
}

// The empirical-only path needs two inclusive tail counts, even when the
// scores span multiple launches. Each block reduces its own part of a pair.
extern "C" __global__ void empirical_counts(Tile tile, const double *scores, int count,
                                             unsigned *counts) {
    const unsigned job = blockIdx.y;
    const double observed = tile.jobs[job].observed;
    const unsigned lane = threadIdx.x;
    unsigned left = 0, right = 0, invalid = 0;
    for (unsigned i = blockIdx.x * blockDim.x + lane; i < (unsigned)count;
         i += gridDim.x * blockDim.x) {
        const double value = scores[job * count + i];
        left += value <= observed;
        right += value >= observed;
        invalid |= !isfinite(value);
    }
    __shared__ unsigned totals[3][128];
    totals[0][lane] = left;
    totals[1][lane] = right;
    totals[2][lane] = invalid;
    __syncthreads();
    for (int h = 64; h; h /= 2) {
        if (lane < (unsigned)h) {
            totals[0][lane] += totals[0][lane + h];
            totals[1][lane] += totals[1][lane + h];
            totals[2][lane] |= totals[2][lane + h];
        }
        __syncthreads();
    }
    if (!lane) {
        atomicAdd(counts + 3 * job, totals[0][0]);
        atomicAdd(counts + 3 * job + 1, totals[1][0]);
        if (totals[2][0])
            atomicOr(counts + 3 * job + 2, 1u);
    }
}

// Count both tails inclusively. Return just the empirical p-value. The
// scores stay available on device if the pair needs the next budget.
extern "C" __global__ void empirical(Tile tile, const double *scores, int count, double *pvalues) {
    __shared__ unsigned totals[3][128];
    const auto &pair = tile.jobs[blockIdx.x];
    unsigned left = 0, right = 0, invalid = 0;
    const int lane = threadIdx.x;
    for (int i = lane; i < count; i += blockDim.x) {
        const double z = scores[blockIdx.x * count + i];
        left += z <= pair.observed;
        right += z >= pair.observed;
        invalid += !isfinite(z);
    }
    totals[0][lane] = left;
    totals[1][lane] = right;
    totals[2][lane] = invalid;
    __syncthreads();
    for (int h = 64; h; h /= 2) {
        if (lane < h) {
#pragma unroll
            for (int j = 0; j < 3; ++j)
                totals[j][lane] += totals[j][lane + h];
        }
        __syncthreads();
    }
    if (!lane) {
        double l = double(totals[0][0] + 1) / (count + 1);
        double r = double(totals[1][0] + 1) / (count + 1);
        pvalues[blockIdx.x] = totals[2][0] ? -1. :
            pair.side < 0 ? l : pair.side > 0 ? r : fmin(1., 2. * fmin(l, r));
    }
}
#endif
)cuda"
