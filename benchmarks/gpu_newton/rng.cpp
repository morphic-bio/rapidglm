// Standalone check and CUDA-event timings for the CLI's actual device generators.
// Each thread is a draw. Only the check kernel writes individual words and gaps.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <nvrtc.h>
#include <rapidglm/gpu_alias.hpp>
#include <rapidglm/resampling.hpp>

namespace {
using U = unsigned long long;
using rapidglm::require;
#define CHECK(expr)                                                                                \
    do {                                                                                           \
        auto rc = (expr);                                                                          \
        if (rc != 0)                                                                               \
            throw std::runtime_error(#expr " failed, code " + std::to_string(int(rc)));            \
    } while (false)

constexpr const char *code =
#include "../../src/gpu_kernels.inc"
    R"cuda(
extern "C" __global__ void check_cells(const double *end, const unsigned *guide, unsigned n,
                                       double scale, const double *positions, unsigned count,
                                       unsigned *owners) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        owners[i] = packed_owner(DeviceLine{end, guide, end[n-1], scale}, n, positions[i]);
}

extern "C" __global__ void check_fused(const u64 *table, const double *records, int n, int p,
                                      u64 seed, unsigned test, double *out) {
    const Pair pair = {{reinterpret_cast<const double *>(table), nullptr, 0., 0.}, seed, 0., test, 0};
    __shared__ double sums[8];
    __shared__ unsigned seen[4096];
    fused_accumulate(pair, ~blockIdx.x, records, n, p, sums, seen);
    if (!threadIdx.x && (blockIdx.x % 16 == 0))
        ordered_sum(seen, records, p, sums);
    __syncthreads();
    if (threadIdx.x < 8)
        out[8 * blockIdx.x + threadIdx.x] = sums[threadIdx.x];
}

extern "C" __global__ void check_rng(u64 seed, unsigned test, int count, u64 *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, draw = ~i;
    const auto key = philox_block(seed, test, draw, 0);
    Gaps a{key.x, key.y, 0, 0, false, mix, sbox};
    Philox p{seed, 0, 0, test, draw, false}, fast = p, ref = p;
    Philox carry{seed, 0xffffffffULL, 0, test, draw, false};
    out += i * (4 * count + 4);
    for (int j = 0; j < 4; ++j)
        *out++ = carry.next();
    for (int j = 0; j < count; ++j) {
        *out++ = a.next();
        *out++ = p.next();
        *out++ = __double_as_longlong(gap<false>(ref));
        *out++ = __double_as_longlong(gap<true>(fast));
    }
}

template <bool gaps, bool squeeze, class Rng>
__device__ u64 consume(Rng rng, int count) {
    u64 result = 0;
    for (int j = 0; j < count; ++j)
        result ^= gaps ? (u64)__double_as_longlong(gap<squeeze>(rng)) : rng.next();
    return result;
}

// Separate entry points keep the register allocation independent.
#define ARS(name, gaps) \
extern "C" __global__ void name(u64 seed, unsigned test, int count, u64 *out) { \
    __shared__ unsigned tables[4][256]; \
    __shared__ unsigned char last[256]; \
    for (int j = threadIdx.x; j < 256; j += blockDim.x) { \
        for (int k = 0; k < 4; ++k) tables[k][j] = mix[k][j]; \
        last[j] = sbox[j]; \
    } \
    __syncthreads(); \
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; \
    const auto key = philox_block(seed, test, i, 0); \
    Gaps rng{key.x, key.y, 0, 0, false, tables, last}; \
    out[i] = consume<gaps, false>(rng, count); \
}
#define PHILOX(name, gaps, squeeze) \
extern "C" __global__ void name(u64 seed, unsigned test, int count, u64 *out) { \
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x; \
    Philox rng{seed, 0, 0, test, i, false}; \
    out[i] = consume<gaps, squeeze>(rng, count); \
}
ARS(ars_words, false)
ARS(ars_gaps, true)
PHILOX(philox_words, false, false)
PHILOX(philox_gaps, true, false)
PHILOX(philox_guarded, true, true)
)cuda";

CUmodule compile() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    const std::string arch =
        "--gpu-architecture=sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
    const char *opts[] = {arch.c_str(),  "--fmad=false",     "-DRESIDENT_CRT", "-DPACKED_CRT",
                          "-DFUSED_CRT", "-DCRT_TARGETS=32", "-DCRT_COLUMNS=6"};
    nvrtcProgram program{};
    CHECK(nvrtcCreateProgram(&program, code, "rng.cu", 0, nullptr, nullptr));
    if (nvrtcCompileProgram(program, sizeof(opts) / sizeof(*opts), opts) != NVRTC_SUCCESS) {
        std::size_t size;
        CHECK(nvrtcGetProgramLogSize(program, &size));
        std::vector<char> log(size);
        CHECK(nvrtcGetProgramLog(program, log.data()));
        nvrtcDestroyProgram(&program);
        throw std::runtime_error(log.data());
    }
    std::size_t size;
    CHECK(nvrtcGetCUBINSize(program, &size));
    std::vector<char> binary(size);
    CHECK(nvrtcGetCUBIN(program, binary.data()));
    CHECK(nvrtcDestroyProgram(&program));
    CUmodule module{};
    CHECK(cuModuleLoadData(&module, binary.data()));
    const auto &aes = rapidglm::detail::aes_tables();
    const auto &zig = rapidglm::detail::exponential_ziggurat();
    auto upload = [&](const char *name, const auto &table) {
        CUdeviceptr ptr;
        CHECK(cuModuleGetGlobal(&ptr, &size, module, name));
        require(size == sizeof(table), "table size mismatch");
        CHECK(cuMemcpyHtoD(ptr, table.data(), size));
    };
    upload("mix", aes.mix);
    upload("sbox", aes.sbox);
    upload("width", zig.width);
    upload("height", zig.height);
    upload("inside", zig.inside);
    return module;
}

// Probe both sides of cell and bucket boundaries, including duplicate ends
// (zero probabilities), very narrow intervals and the largest CLI cell index.
void check_guide(CUmodule module, unsigned n) {
    rapidglm::Vector p(n);
    for (unsigned i = 0; i < n; ++i)
        p[i] = i % 29 < 13 ? 0. : (i % 7 < 4 ? 1.e-12 : (1 + i % 19) * .0005);
    p.back() = .01;
    rapidglm::detail::HazardLine line(p);
    std::vector<double> t;
    auto around = [&](double x) {
        for (double z : {std::nextafter(x, -1.), x, std::nextafter(x, line.total)})
            if (z >= 0 && z < line.total)
                t.push_back(z);
    };
    const unsigned step = n > 10000 ? 13 : 1;
    for (unsigned i = 0; i < n; i += step) {
        around(line.end[i]);
        around(i / line.scale);
        around((i + 1. / 4096) / line.scale);
        around((i + 1023. / 1024) / line.scale);
    }
    around(0);
    around(line.total);
    unsigned count = t.size();
    double scale = line.scale;
    CUdeviceptr end, starts, guide, positions, owners;
    CHECK(cuMemAlloc(&end, n * sizeof(double)));
    CHECK(cuMemAlloc(&starts, n * sizeof(unsigned)));
    CHECK(cuMemAlloc(&guide, 2 * n * sizeof(unsigned)));
    CHECK(cuMemAlloc(&positions, count * sizeof(double)));
    CHECK(cuMemAlloc(&owners, count * sizeof(unsigned)));
    CHECK(cuMemcpyHtoD(end, line.end.data(), n * sizeof(double)));
    CHECK(cuMemcpyHtoD(starts, line.guide.data(), n * sizeof(unsigned)));
    CHECK(cuMemcpyHtoD(positions, t.data(), count * sizeof(double)));
    CUfunction pack{}, check{};
    CHECK(cuModuleGetFunction(&pack, module, "pack_guide"));
    CHECK(cuModuleGetFunction(&check, module, "check_cells"));
    void *pack_args[] = {&end, &starts, &n, &scale, &guide};
    void *check_args[] = {&end, &guide, &n, &scale, &positions, &count, &owners};
    CHECK(cuLaunchKernel(pack, (n + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, pack_args, nullptr));
    CHECK(cuLaunchKernel(check, (count + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, check_args,
                         nullptr));
    std::vector<unsigned> result(count);
    CHECK(cuMemcpyDtoH(result.data(), owners, count * sizeof(unsigned)));
    for (auto ptr : {end, starts, guide, positions, owners})
        CHECK(cuMemFree(ptr));
    for (unsigned i = 0; i < count; ++i) {
        auto expected = std::upper_bound(line.end.begin(), line.end.end(), t[i]) - line.end.begin();
        require(result[i] == expected && line.owner(t[i]) == result[i], "wrong packed owner");
    }
    std::cerr << count << " exact owner checks on " << n << " cells\n";
}

// Reconstruct both probability tables independently of the sampler.
void check_alias_law() {
    using Table = rapidglm::detail::AliasTable;
    Table t;
    require(!t.build({0.}) && !t.build({4000.}), "failed alias tail guard");
    require(t.build({0., .5, .5, .75, 2.}), "failed alias construction");
    auto probabilities = [](const Table::Word *v, unsigned n) {
        std::vector<long double> result(n);
        for (unsigned j = 0; j < n; ++j) {
            const auto alt = v[j] % n;
            const auto own = std::ldexp(static_cast<long double>(v[j] - alt), -64);
            result[j] += own / n;
            result[alt] += (1 - own) / n;
        }
        return result;
    };
    auto counts = probabilities(t.entries.data(), Table::counts);
    long double expected = std::exp(-2.L);
    for (unsigned j = 0; j < counts.size(); ++j) {
        require(std::abs(counts[j] - expected) < 1.e-14L, "incorrect alias count law");
        expected *= 2.L / (j + 1);
    }
    auto cells = probabilities(t.entries.data() + Table::counts, Table::slots(5));
    require(cells == std::vector<long double>{0., .25, 0., .125, .625, 0., 0., 0.},
            "incorrect alias cell law");
}

// Use exactly representable integers so all eight sums must match a CPU
// sort-and-unique reference, even for duplicate events and hash collisions.
void check_fused(CUmodule module, int n, int p) {
    constexpr unsigned draws = 256;
    U seed = 0xfedcba9876543210ULL;
    unsigned test = 0xfbadcafeU;
    rapidglm::Vector hazard(n), records(n * (p + 2)), output(8 * draws);
    double total = 0;
    for (int i = 0; i < n; ++i) {
        // Repeated and colliding IDs 0, 4096, ... plus random nonempty slots.
        total += i % 4096 == 0 ? 1.5 : i % 7 == 0 ? .018 : 0.;
        hazard[i] = total;
        for (int j = 0; j < p + 2; ++j)
            records[i * (p + 2) + j] = j == 0 ? 1. : (i * 137 + j * 31) % 65537;
    }
    rapidglm::detail::AliasTable aliases;
    require(aliases.build(hazard), "alias table construction failed");
    CUdeviceptr table, rows, sums;
    const auto bytes = aliases.entries.size() * sizeof(U);
    CHECK(cuMemAlloc(&table, bytes));
    CHECK(cuMemAlloc(&rows, records.size() * sizeof(double)));
    CHECK(cuMemAlloc(&sums, output.size() * sizeof(double)));
    CHECK(cuMemcpyHtoD(table, aliases.entries.data(), bytes));
    CHECK(cuMemcpyHtoD(rows, records.data(), records.size() * sizeof(double)));
    CUfunction kernel{};
    CHECK(cuModuleGetFunction(&kernel, module, "check_fused"));
    void *args[] = {&table, &rows, &n, &p, &seed, &test, &sums};
    CHECK(cuLaunchKernel(kernel, draws, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
    CHECK(cuMemcpyDtoH(output.data(), sums, output.size() * sizeof(double)));
    for (auto ptr : {table, rows, sums})
        CHECK(cuMemFree(ptr));
    std::vector<std::size_t> selected;
    for (unsigned d = 0; d < draws; ++d) {
        rapidglm::CounterRng rng(seed, test, ~d);
        aliases.draw(rng, selected);
        double ref[8]{};
        for (auto i : selected) {
            require(i < std::size_t(n), "alias padding selected");
            for (int j = 0; j < p + 2; ++j)
                ref[j] += records[i * (p + 2) + j];
        }
        for (int j = 0; j < 8; ++j)
            require(output[8 * d + j] == ref[j], "wrong fused accumulation");
    }
    std::cerr << draws << " exact fused checks on " << n << " cells, p = " << p << "\n";
}
} // namespace

int main() try {
    using rapidglm::CounterRng;
    CHECK(cudaSetDevice(0));
    CHECK(cudaFree(nullptr));
    const auto module = compile();
    for (unsigned n : {1u, 257u, 1000000u})
        check_guide(module, n);
    check_alias_law();
    check_fused(module, 1, 1);
    check_fused(module, 257, 3);
    check_fused(module, 207324, 6);
    constexpr int streams = 1024, samples = 1024, threads = 128;
    U seed = 0xfedcba9876543210ULL;
    unsigned test = 0xfbadcafeU;
    int count = samples;
    std::vector<U> values(streams * (4 * samples + 4));
    CUdeviceptr out;
    CHECK(cuMemAlloc(&out, values.size() * sizeof(U)));
    void *args[] = {&seed, &test, &count, &out};
    CUfunction kernel{};
    auto run = [&](unsigned draws) {
        CHECK(cuLaunchKernel(kernel, draws / threads, 1, 1, threads, 1, 1, 0, nullptr, args,
                             nullptr));
    };
    CHECK(cuModuleGetFunction(&kernel, module, "check_rng"));
    run(streams);
    CHECK(cuMemcpyDtoH(values.data(), out, values.size() * sizeof(U)));
    auto it = values.begin();
    double max_error = 0;
    for (unsigned i = 0; i < streams; ++i) {
        const unsigned draw = ~i;
        for (U block : {0xffffffffULL, 0x100000000ULL}) {
            auto c = CounterRng::philox({unsigned(block), unsigned(block >> 32), draw, test},
                                        {unsigned(seed), unsigned(seed >> 32)});
            for (int j : {0, 2})
                require(*it++ == ((U(c[j]) << 32) | c[j + 1]), "block carry mismatch");
        }
        CounterRng key(seed, test, draw), p = key, gaps = key;
        auto a = rapidglm::AesCounterRng::from(key);
        for (int k = 0; k < samples; ++k) {
            require(*it++ == a.next64(), "ARS word mismatch");
            require(*it++ == p.next64(), "Philox word mismatch");
            U bits = *it++;
            require(bits == *it++, "exponential shortcut changed a gap");
            double gpu;
            std::memcpy(&gpu, &bits, sizeof(gpu));
            const double delta = std::abs(gpu - rapidglm::detail::exponential_ziggurat()(gaps));
            require(delta <= 2e-14, "CPU/GPU Philox gap mismatch");
            max_error = std::max(delta, max_error);
        }
    }
    std::cerr << streams * samples << " checks per stream type, max gap error " << max_error
              << '\n';
    constexpr int draws = 131072;
    count = 600;
    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    std::cout << "kernel,draws,values_per_draw,repeat,ms\n";
    for (auto name : {"ars_words", "philox_words", "ars_gaps", "philox_gaps", "philox_guarded"}) {
        CHECK(cuModuleGetFunction(&kernel, module, name));
        run(draws);
        for (int k = 0; k < 11; ++k) {
            CHECK(cudaEventRecord(begin));
            run(draws);
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, begin, end));
            std::cout << name << ',' << draws << ',' << count << ',' << k << ',' << ms << '\n';
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
    CHECK(cuMemFree(out));
    CHECK(cuModuleUnload(module));
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
