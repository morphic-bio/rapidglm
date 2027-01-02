// Experimental single-GPU backend. One stream and one reusable
// allocation per buffer per worker. Compile the device functions once via NVRTC.
#include "crt_memory.hpp"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <limits>
#include <map>
#include <mutex>
#include <nvrtc.h>
#include <ostream>
#include <rapidglm/gpu_trial.hpp>
#include <rapidglm/resampling.hpp>
#include <tuple>
#include <unordered_map>

namespace rapidglm::gpu_trial {
std::atomic<Mode> mode{Mode::cpu};
CrtMode crt_mode = CrtMode::original;
bool philox_hazard = false;
CrtTuning crt_tuning;
void configure_crt(bool large_batch) {
    auto choice = [](const char *key, std::size_t a, std::size_t b) {
        const char *value = std::getenv(key);
        if (!value || !*value)
            return a;
        std::size_t n = 0;
        const auto end = value + std::strlen(value);
        const auto parsed = std::from_chars(value, end, n);
        if (parsed.ec != std::errc{} || parsed.ptr != end || (n != a && n != b))
            throw std::invalid_argument(std::string(key) + " expects " + std::to_string(a) +
                                        " or " + std::to_string(b));
        return n;
    };
    // A variable that is set takes precedence over the option.
    const auto batch = [&](const char *key, std::size_t large, std::size_t small) {
        return large_batch ? choice(key, large, small) : choice(key, small, large);
    };
    crt_tuning.targets = batch("RAPIDGLM_GPU_CRT_TARGETS", 64, 32);
    crt_tuning.scores = batch("RAPIDGLM_GPU_CRT_SCORES", 1048576, 262144);
    crt_tuning.pinned = batch("RAPIDGLM_GPU_CRT_PINNED", 1, 0);
    crt_tuning.counts = choice("RAPIDGLM_GPU_CRT_COUNTS", 1, 0);
    const char *memory = std::getenv("RAPIDGLM_GPU_CRT_LOW_VRAM");
    if (!memory || !*memory || std::strcmp(memory, "auto") == 0)
        crt_tuning.memory = CrtMemory::automatic;
    else if (std::strcmp(memory, "0") == 0)
        crt_tuning.memory = CrtMemory::single;
    else if (std::strcmp(memory, "1") == 0)
        crt_tuning.memory = CrtMemory::grouped;
    else
        throw std::invalid_argument("RAPIDGLM_GPU_CRT_LOW_VRAM expects auto, 0 or 1");
}
bool shrink_batches() {
    const char *value = std::getenv("RAPIDGLM_GPU_CRT_SCORES");
    if ((value && *value) || crt_tuning.scores == 262144)
        return false;
    configure_crt(false);
    return true;
}
namespace {
std::atomic<std::uint64_t> resident_draws{0}, fractional_pairs{0};
std::atomic<std::uint64_t> batches{0}, draws{0}, variants{0};
std::atomic<std::uint64_t> cached_tables{0}, cached_bytes{0}, table_hits{0}, streamed_tables{0};
std::atomic<std::uint64_t> cache_passes{0}, largest_cache_bytes{0};
std::atomic<std::uint64_t> max_cache_budget{0};
std::atomic<bool> split_cache{false};
void record_peak(std::atomic<std::uint64_t> &peak, std::uint64_t value) {
    auto previous = peak.load();
    while (previous < value && !peak.compare_exchange_weak(previous, value)) {
    }
}
std::atomic<std::uint64_t> counted_pairs{0}, direct_pairs{0};
std::array<std::atomic<std::uint64_t>, 3> legacy_ns{};
std::atomic<std::uint64_t> legacy_pairs{0}, empirical_pairs{0}, screen_stops{0}, result_bytes{0};
#define CHECK_GPU(expr)                                                                            \
    do {                                                                                           \
        const auto rc = (expr);                                                                    \
        if (rc != 0) {                                                                             \
            cudaGetLastError(); /* or the next kernel launch reports it again */                   \
            throw std::runtime_error(#expr " failed, code " + std::to_string(int(rc)));            \
        }                                                                                          \
    } while (false)

constexpr const char *source =
#include "gpu_kernels.inc"
// The fractional kernels use types and helpers from the preceding source.
#include "gpu_fractional.inc"
    ;

struct Module {
    CUmodule module{};
    CUfunction shuffle{}, scale{};
    CUfunction gaussian{}, bound{}, choose{}, generate{}, records{}, projected{}, empirical{},
        count_tails{}, pack{};
    CUfunction fractional{}, legacy_scores{};
    explicit Module(bool fractions = false) {
        cudaDeviceProp prop{};
        CHECK_GPU(cudaGetDeviceProperties(&prop, 0));
        std::string arch =
            "--gpu-architecture=sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
        std::vector<const char *> options{arch.c_str(), "--fmad=false"};
        if (fractions)
            options.push_back("-DFRACTIONAL_CRT");
        if (crt_mode != CrtMode::original)
            options.push_back("-DRESIDENT_CRT");
        options.push_back(crt_tuning.targets == 64 ? "-DCRT_TARGETS=64" : "-DCRT_TARGETS=32");
        options.push_back(crt_tuning.seven_columns ? "-DCRT_COLUMNS=7" : "-DCRT_COLUMNS=6");
        if (philox_hazard)
            options.push_back("-DPHILOX_CRT");
        if (crt_mode == CrtMode::packed)
            options.push_back("-DPACKED_CRT");
        if (crt_mode == CrtMode::fused)
            options.push_back("-DFUSED_CRT");
#ifdef RAPIDGLM_GPU_ADAPTIVE
        if (boundary.stage != BoundaryPlan::off)
            options.push_back("-DRAPIDGLM_WARP_PROJECTION");
#endif
        if (direct_enabled)
            options.push_back("-DDIRECT_CRT");
        nvrtcProgram prog{};
        CHECK_GPU(nvrtcCreateProgram(&prog, source, "trial.cu", 0, nullptr, nullptr));
        try {
            if (nvrtcCompileProgram(prog, int(options.size()), options.data()) != NVRTC_SUCCESS) {
                std::size_t size;
                CHECK_GPU(nvrtcGetProgramLogSize(prog, &size));
                std::vector<char> message(size + 1);
                CHECK_GPU(nvrtcGetProgramLog(prog, message.data()));
                throw std::runtime_error(message.data());
            }
            std::size_t bytes;
            CHECK_GPU(nvrtcGetCUBINSize(prog, &bytes));
            std::vector<char> cubin(bytes);
            CHECK_GPU(nvrtcGetCUBIN(prog, cubin.data()));
            CHECK_GPU(cuModuleLoadData(&module, cubin.data()));
        } catch (...) {
            nvrtcDestroyProgram(&prog);
            throw;
        }
        nvrtcDestroyProgram(&prog);
        if (fractions) {
            CHECK_GPU(cuModuleGetFunction(&fractional, module, "fractional"));
            return;
        }
        CHECK_GPU(cuModuleGetFunction(&legacy_scores, module, "legacy_scores"));
        CHECK_GPU(cuModuleGetFunction(&shuffle, module, "shuffle_gaussian"));
        CHECK_GPU(cuModuleGetFunction(&scale, module, "scale_gaussian"));
        CHECK_GPU(cuModuleGetFunction(&gaussian, module, "gaussian_max"));
        CHECK_GPU(cuModuleGetFunction(&bound, module, "bounds"));
        CHECK_GPU(cuModuleGetFunction(&choose, module, "choose"));
        CHECK_GPU(cuModuleGetFunction(&generate, module, "generate"));
        CHECK_GPU(cuModuleGetFunction(&records, module, "records"));
        if (crt_mode != CrtMode::original) {
            CHECK_GPU(cuModuleGetFunction(&projected, module, "projected"));
            CHECK_GPU(cuModuleGetFunction(&empirical, module, "empirical"));
            if (crt_tuning.counts)
                CHECK_GPU(cuModuleGetFunction(&count_tails, module, "empirical_counts"));
        }
        if (crt_mode == CrtMode::packed)
            CHECK_GPU(cuModuleGetFunction(&pack, module, "pack_guide"));
        const auto &tables = detail::aes_tables();
        const auto &zig = detail::exponential_ziggurat();
        auto upload = [&](const char *name, const auto &array) {
            CUdeviceptr ptr;
            std::size_t bytes;
            CHECK_GPU(cuModuleGetGlobal(&ptr, &bytes, module, name));
            require(bytes == sizeof(array), "device table size mismatch");
            CHECK_GPU(cuMemcpyHtoD(ptr, array.data(), bytes));
        };
        upload("mix", tables.mix);
        upload("sbox", tables.sbox);
        upload("width", zig.width);
        upload("height", zig.height);
        upload("inside", zig.inside);
    }
    ~Module() {
        if (module)
            cuModuleUnload(module);
    }
};

template <class T> struct Buffer {
    T *data = nullptr;
    std::size_t capacity = 0;
    ~Buffer() {
        cudaFree(data);
    }
    void resize(std::size_t n) {
        if (capacity >= n)
            return;
        CHECK_GPU(cudaFree(data));
        data = nullptr;
        capacity = 0;
        CHECK_GPU(cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(T)));
        capacity = n;
    }
    void send(const T *p, std::size_t n, cudaStream_t stream) {
        resize(n);
        CHECK_GPU(cudaMemcpyAsync(data, p, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
    void receive(T *p, std::size_t n, cudaStream_t stream) {
        CHECK_GPU(cudaMemcpyAsync(p, data, n * sizeof(T), cudaMemcpyDeviceToHost, stream));
        CHECK_GPU(cudaStreamSynchronize(stream));
    }
};

// Keep these two layouts aligned with the embedded device types.
struct DeviceLine {
    const double *end;
    const std::uint32_t *guide;
    double total, scale;
};
struct DrawKey {
    std::uint64_t lo, hi, slot;
};
static_assert(sizeof(DeviceLine) == 32 && sizeof(DrawKey) == 24);
struct Pair {
    DeviceLine line;
    std::uint64_t seed;
    double observed;
    std::uint32_t test;
    int side;
};
template <std::size_t N, std::size_t P> struct Tile {
    Pair jobs[N];
    double inverse[P * P], correction[P], scale;
};
static_assert(sizeof(Pair) == 56);
static_assert(sizeof(Tile<32, 6>) == 2136 && sizeof(Tile<64, 6>) == 3928);
static_assert(sizeof(Tile<32, 7>) == 2248 && sizeof(Tile<64, 7>) == 4040);
// projected(Tile, records, n, p, first, count, scores, raw). The two pointer
// offsets are 8-byte aligned. The last argument is one 32-bit integer.
constexpr std::size_t projected_parameter_bytes =
    sizeof(Tile<64, 7>) + 2 * sizeof(double *) + 4 * sizeof(int) + sizeof(unsigned);
static_assert(projected_parameter_bytes == 4076 && projected_parameter_bytes <= 4096,
              "projected exceeds the CUDA 12.0 kernel parameter limit");
struct ValueBin {
    std::uint64_t reciprocal;
    unsigned start, size, threshold;
};
static_assert(sizeof(ValueBin) == 24);
struct Worker {
    cudaStream_t stream{};
    cublasHandle_t handle{};
    Buffer<float> g, g2, projection, weights, dots, v;
    Buffer<double> intervals, norms, cells, end, sums, tails;
    // One optional asynchronous staging buffer per worker. Reserve room for
    // the screen p-values while promoted pairs copy their first scores.
    double *pinned = nullptr;
    double *pinned_scores() {
        if (!pinned)
            CHECK_GPU(cudaMallocHost(reinterpret_cast<void **>(&pinned),
                                     (crt_tuning.scores + 64) * sizeof(double)));
        return pinned;
    }
    Buffer<unsigned char> chosen;
    Buffer<ValueBin> bins;
    Buffer<double> pool, inverse, correction;
    Buffer<std::uint32_t> guide, starts, counts;
    int observations = 0;
#ifdef RAPIDGLM_GPU_FITS
    Buffer<double> design, residuals, working;
    std::uint64_t common = 0;
#endif
    Buffer<DrawKey> keys;
    Buffer<DeviceLine> lines;
    std::vector<float> dosage, square;
    Worker() {
        CHECK_GPU(cudaSetDevice(0));
        CHECK_GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if (mode == Mode::nb || mode == Mode::gaussian) {
            CHECK_GPU(cublasCreate(&handle));
            CHECK_GPU(cublasSetStream(handle, stream));
            CHECK_GPU(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
        }
    }
    ~Worker() {
        if (handle)
            cublasDestroy(handle);
        cudaStreamDestroy(stream);
        if (pinned)
            cudaFreeHost(pinned);
    }
    Worker(const Worker &) = delete;
    Worker &operator=(const Worker &) = delete;
};
#ifdef RAPIDGLM_CUDA_C_API
// Each invocation owns its workers, including the cached design and pinned
// buffers. Reuse compiled code only when all compile-time settings agree.
std::uint64_t generation = 0;
std::mutex worker_mutex;
std::vector<std::unique_ptr<Worker>> workers;
const Module *active_module = nullptr;
Worker &worker() {
    thread_local std::uint64_t seen = 0;
    thread_local Worker *local = nullptr;
    if (seen != generation) {
        std::lock_guard<std::mutex> lock(worker_mutex);
        workers.push_back(std::make_unique<Worker>());
        local = workers.back().get();
        seen = generation;
    }
    return *local;
}
const Module &module() {
    return *active_module;
}
#else
Worker &worker() {
    thread_local Worker w;
    return w;
}
const Module &module() {
    static const Module kernels;
    return kernels;
}
#endif
} // namespace
#ifdef RAPIDGLM_CUDA_C_API
void clear_error() noexcept {
    cudaGetLastError();
}
void begin_screen() {
    CHECK_GPU(cudaSetDevice(0));
    CHECK_GPU(cudaFree(nullptr));
    ++generation;
    variants = draws = batches = counted_pairs = direct_pairs = cache_passes = largest_cache_bytes =
        0;
    cached_tables = cached_bytes = table_hits = streamed_tables = max_cache_budget = 0;
    for (auto &ns : legacy_ns)
        ns = 0;
    legacy_pairs = fractional_pairs = 0;
    resident_draws = empirical_pairs = screen_stops = result_bytes = 0;
    split_cache = false;
    using Key = std::tuple<CrtMode, bool, std::size_t, bool, bool, bool, bool>;
    const bool direct = direct_enabled;
#ifdef RAPIDGLM_GPU_ADAPTIVE
    const bool warp = boundary.stage != BoundaryPlan::off;
#else
    const bool warp = false;
#endif
    static std::map<Key, std::unique_ptr<Module>> modules;
    auto &entry = modules[{crt_mode, philox_hazard, crt_tuning.targets, crt_tuning.counts,
                           crt_tuning.seven_columns, direct, warp}];
    if (!entry)
        entry = std::make_unique<Module>();
    active_module = entry.get();
}
void end_screen() noexcept {
    workers.clear();
    active_module = nullptr;
    clear_fits();
    mode = Mode::cpu;
    fit_mode = FitMode::cpu;
    binomial_assignments = philox_hazard = false;
    crt_mode = CrtMode::original;
    crt_tuning = {};
    direct_enabled = false;
}
CrtStats crt_stats() {
    return {draws.load(), batches.load(), counted_pairs.load(), cache_passes.load(),
            largest_cache_bytes.load()};
}
QtlStats qtl_stats() {
    return {draws.load(), batches.load(), variants.load(), resident_draws.load()};
}
#endif
void report() {
    if (mode == Mode::gaussian) {
        std::fprintf(stderr, "GPU Gaussian QTL: %llu batches, %llu permutations, %llu scores\n",
                     (unsigned long long)batches.load(), (unsigned long long)draws.load(),
                     (unsigned long long)variants.load());
        return;
    }
    std::fprintf(stderr, "GPU trial: %llu batches, %llu %s, %llu variant scores screened\n",
                 (unsigned long long)batches.load(), (unsigned long long)draws.load(),
                 mode == Mode::nb ? "NB permutations" : "CRT draws",
                 (unsigned long long)variants.load());
}

void write_record(std::ostream &out) {
    if (mode == Mode::cpu)
        return;
    if (mode == Mode::gaussian) {
        out << ",\n  \"gpu_trial\": {\"mode\": \"gaussian\", \"batches\": " << batches.load()
            << ", \"gaussian_permutations\": " << draws.load()
            << ", \"device_shuffles\": " << resident_draws.load()
            << ", \"variant_scores\": " << variants.load() << "}";
        return;
    }
#ifdef RAPIDGLM_GPU_FITS
    write_fit_record(out);
#endif
    out << ",\n  \"gpu_trial\": {\"mode\": \"" << (mode == Mode::nb ? "nb" : "crt")
        << "\", \"batches\": " << batches.load()
        << (mode == Mode::nb ? ", \"nb_permutations\": " : ", \"crt_draws\": ") << draws.load()
        << ", \"variant_scores_screened\": " << variants.load();
    if (mode == Mode::crt) {
        if (legacy_pairs.load())
            out << ", \"legacy_pairs\": " << legacy_pairs.load()
                << ", \"legacy_fit_worker_seconds\": " << legacy_ns[LegacyTimer::fit].load() * 1e-9
                << ", \"legacy_sampler_worker_seconds\": "
                << legacy_ns[LegacyTimer::sample].load() * 1e-9
                << ", \"legacy_score_worker_seconds\": "
                << legacy_ns[LegacyTimer::score].load() * 1e-9
                << ", \"legacy_rng\": \"host_mt19937\", \"legacy_scores\": \"cuda_fp64\"";
        else if (fractional_pairs.load())
            out << ", \"fractional_pairs\": " << fractional_pairs.load()
                << ", \"fractional_rng\": \"philox4x32-10\"";
        else if (draws.load())
            out << ", \"hazard_rng\": \"" << (philox_hazard ? "philox4x32-10" : "ars-10") << "\"";
        if (crt_mode == CrtMode::fused || crt_mode == CrtMode::packed)
            out << ", \"low_vram_policy\": \""
                << (crt_tuning.memory == CrtMemory::automatic ? "auto"
                    : crt_tuning.memory == CrtMemory::grouped ? "1"
                                                              : "0")
                << "\""
                << ", \"low_vram\": "
                << (crt_tuning.memory == CrtMemory::grouped || split_cache.load() ? "true"
                                                                                  : "false")
                << ", \"cache_budget_bytes\": " << max_cache_budget.load()
                << (crt_mode == CrtMode::packed ? ", \"hazard_passes\": " : ", \"alias_passes\": ")
                << cache_passes.load()
                << ", \"largest_cache_bytes\": " << largest_cache_bytes.load()
                << ", \"preloaded_tables\": " << cached_tables.load()
                << ", \"preloaded_bytes\": " << cached_bytes.load()
                << ", \"table_hits\": " << table_hits.load()
                << ", \"streamed_tables\": " << streamed_tables.load();
        out << ", \"device_counted_pairs\": " << counted_pairs.load();
#ifdef RAPIDGLM_GPU_ADAPTIVE
        if (direct_enabled)
            out << ", \"direct_counted_pairs\": " << direct_pairs.load();
#endif
        out << ", \"target_limit\": " << crt_tuning.targets
            << ", \"score_limit\": " << crt_tuning.scores
            << ", \"pinned_results\": " << (crt_tuning.pinned ? "true" : "false");
        const char *name = legacy_pairs.load()             ? "legacy"
                           : fractional_pairs.load()       ? "fractional"
                           : crt_mode == CrtMode::original ? "original"
                           : crt_mode == CrtMode::sums     ? "sums"
                           : crt_mode == CrtMode::project  ? "project"
                           : crt_mode == CrtMode::packed   ? "packed"
                           : crt_mode == CrtMode::fused    ? "fused"
                                                           : "resident";
        out << ", \"crt_mode\": \"" << name << "\", \"result_bytes\": " << result_bytes.load()
            << ", \"empirical_pairs\": " << empirical_pairs.load()
            << ", \"screen_stops\": " << screen_stops.load();
    }
    out << "}";
}

LegacyTimer::~LegacyTimer() {
    using namespace std::chrono;
    legacy_ns[phase] += duration_cast<nanoseconds>(steady_clock::now() - start).count();
}
// Upload a target once. Any response worker can then read its immutable table.
struct LegacyTable {
    Buffer<std::uint64_t> offsets;
    Buffer<std::uint32_t> indices;
};
std::shared_ptr<const LegacyTable> legacy_table(const CachedDraws &table) {
    auto &w = worker();
    auto result = std::make_shared<LegacyTable>();
    std::vector<std::uint64_t> offsets(table.offsets.begin(), table.offsets.end());
    result->offsets.send(offsets.data(), offsets.size(), w.stream);
    if (!table.cells.empty())
        result->indices.send(table.cells.data(), table.cells.size(), w.stream);
    CHECK_GPU(cudaStreamSynchronize(w.stream));
    return result;
}
ResampleResult legacy_crt(const BinaryScoreWorkspace &model, const LegacyTable &table,
                          const ResampleOptions &options, double observed, bool upload) {
    auto &w = worker();
    LegacyTimer timer{LegacyTimer::score};
    int p = model.columns;
    require(p >= 1 && p <= 7 && model.stride == model.columns + 2 && model.scale == 1 &&
                model.inverse.values.size() == model.columns * model.columns &&
                std::all_of(model.correction.begin(), model.correction.end(),
                            [](double c) { return c == 0; }),
            "legacy CUDA requires a SCEPTRE NB score workspace");
    if (upload) {
        response(model.cells.data(), model.observations(), model.stride);
        w.inverse.send(model.inverse.values.data(), p * p, w.stream);
    }
    auto offsets = table.offsets.data;
    auto indices = table.indices.data;
    detail::NullStages stages(options, observed);
    do {
        int first = stages.begin(), count = stages.end() - stages.begin();
        w.sums.resize(count);
        void *args[] = {&offsets, &indices, &w.cells.data, &w.inverse.data,
                        &p,       &first,   &count,        &w.sums.data};
        CHECK_GPU(cuLaunchKernel(module().legacy_scores, (count + 63) / 64, 1, 1, 64, 1, 1, 0,
                                 w.stream, args, nullptr));
        w.sums.receive(stages.null() + first, count, w.stream);
        draws += count;
        result_bytes += count * sizeof(double);
        ++batches;
    } while (!stages.next());
    ++legacy_pairs;
    if (stages.result().draws == legacy::pilot)
        ++screen_stops;
    return std::move(stages.result());
}

// The fractional sampler shares the worker stream but keeps its own small
// projection and stratum buffers. One response can serve many guide pairs.
const char *fractional_limit(std::size_t n, std::size_t columns, int threads) {
    if (n > detail::AliasTable::max_cells || columns < 1 || columns > 7)
        return "kernel_limits";
    const char *key = "RAPIDGLM_GPU_WORKSPACE_MB";
    const auto limit = cache_limit_bytes(key, std::getenv(key));
    int devices = 0;
    const auto available = cudaGetDeviceCount(&devices);
    if (available == cudaErrorNoDevice || available == cudaErrorInsufficientDriver ||
        (available == cudaSuccess && !devices))
        return "no_device";
    CHECK_GPU(available);
    CHECK_GPU(cudaSetDevice(0));
    std::size_t free = 0, total = 0;
    const auto capacity = cudaMemGetInfo(&free, &total);
    if (capacity == cudaErrorMemoryAllocation)
        return "insufficient_workspace";
    CHECK_GPU(capacity);
    // Records, probabilities, presence pool, strata, bins, projection and scores.
    const auto usable = std::min(free, limit);
    constexpr auto reserve = std::size_t(256) << 20;
    const auto fits = [&] {
        const auto bytes = sizeof(double) * (crt_tuning.scores + n * (columns + 4) + 56) + n +
                           sizeof(ValueBin) * detail::PresenceValues::max_strata;
        return usable > reserve && (usable - reserve) / 3 / bytes >= std::size_t(threads);
    };
    return fits() || (shrink_batches() && fits()) ? nullptr : "insufficient_workspace";
}

ResampleResult fractional_crt(const BinaryScoreWorkspace &model, const Sampler &sampler,
                              const ResampleOptions &options, double observed, bool upload) {
    auto &w = worker();
    // This module always supports 1..7 columns. Both streams are explicit.
    static const Module kernels(true);
    const auto &v = *sampler.presence;
    const unsigned n = model.observations(), p = model.columns;
    require(n && p && p <= 7 && model.stride == p + 2 && sampler.probabilities.size() == n &&
                model.inverse.values.size() == p * p && model.correction.size() == p &&
                !v.pool.empty() && v.pool.size() <= n && v.start.size() >= 2 &&
                v.start.size() <= detail::PresenceValues::max_strata + 1 &&
                v.start.back() == v.pool.size() && (v.stratum.empty() || v.stratum.size() == n),
            "invalid fractional CUDA workspace");
    if (upload) {
        response(model.cells.data(), n, model.stride);
        w.inverse.send(model.inverse.values.data(), p * p, w.stream);
        w.correction.send(model.correction.data(), p, w.stream);
    }
    std::array<ValueBin, detail::PresenceValues::max_strata> bins;
    for (std::size_t j = 0; j + 1 < v.start.size(); ++j) {
        const unsigned size = v.start[j + 1] - v.start[j];
        require(size && size <= n, "invalid fractional CUDA stratum");
        bins[j] = {UINT64_MAX / size, unsigned(v.start[j]), size,
                   unsigned((-std::uint64_t(size)) % size)};
    }
    w.bins.send(bins.data(), v.start.size() - 1, w.stream);
    w.end.send(sampler.probabilities.data(), n, w.stream);
    w.pool.send(v.pool.data(), v.pool.size(), w.stream);
    if (!v.stratum.empty())
        w.chosen.send(v.stratum.data(), n, w.stream);
    struct {
        const double *prob, *pool, *records, *inverse, *correction;
        const unsigned char *strata;
        const ValueBin *bins;
        unsigned n, p;
        double scale;
    } data{w.end.data,
           w.pool.data,
           w.cells.data,
           w.inverse.data,
           w.correction.data,
           v.stratum.empty() ? nullptr : w.chosen.data,
           w.bins.data,
           n,
           p,
           model.scale};
    static_assert(sizeof(data) == 72);
    detail::NullStages stages(options, observed);
    do {
        const Stream cells = stages.stream();
        const auto values = detail::PresenceValues::stream(cells.seed, cells.test);
        require(cells.test <= UINT32_MAX && values.test <= UINT32_MAX, "invalid CUDA draw key");
        struct {
            std::uint64_t seed, value_seed;
            unsigned test, value_test;
        } streams{cells.seed, values.seed, unsigned(cells.test), unsigned(values.test)};
        static_assert(sizeof(streams) == 24);
        for (auto pos = stages.begin(); pos < stages.end();) {
            unsigned first = pos, count = std::min(crt_tuning.scores, stages.end() - pos);
            w.sums.resize(count);
            void *args[] = {&data, &streams, &first, &count, &observed, &w.sums.data};
            CHECK_GPU(cuLaunchKernel(kernels.fractional, (count + 3) / 4, 1, 1, 128, 1, 1, 0,
                                     w.stream, args, nullptr));
            auto *out = stages.null() + pos;
            w.sums.receive(out, count, w.stream);
            require(std::all_of(out, out + count, [](double x) { return std::isfinite(x); }),
                    "nonfinite CUDA fractional score");
            draws += count;
            result_bytes += count * sizeof(double);
            ++batches;
            pos += count;
        }
    } while (!stages.next());
    ++fractional_pairs;
    return std::move(stages.result());
}

void gaussian_genotypes(const float *g, const double *inverse_info, int n, int m) {
    auto &w = worker();
    w.g.send(g, std::size_t(n) * m, w.stream);
    w.norms.send(inverse_info, m, w.stream);
}
bool gaussian_permutations(const double *y, const double *q, int n, int p, int m,
                           const Stream &stream, double norm, double centre, double cutoff,
                           std::size_t total, Vector &maxima) {
    auto &w = worker();
    const auto &kernels = module();
    // Limit the score tile to 64 MiB per worker. Keep the entire vector
    // of maxima on device until all tiles for this phenotype have run.
    const auto batch =
        std::min<std::size_t>({2048, total, std::max<std::size_t>(1, (1u << 24) / m)});
    w.cells.send(y, n, w.stream);
    w.end.send(q, std::size_t(n) * p, w.stream);
    w.intervals.resize(n * batch);
    w.tails.resize(p * batch);
    w.projection.resize(n * batch);
    w.dots.resize(batch * m);
    w.sums.resize(total);
    w.starts.resize(1);
    CHECK_GPU(cudaMemsetAsync(w.starts.data, 0, sizeof(unsigned), w.stream));
    auto seed = stream.seed;
    auto test = static_cast<unsigned>(stream.test);
    for (std::size_t first = 0; first < total; first += batch) {
        unsigned offset = static_cast<unsigned>(first);
        int count = static_cast<int>(std::min(batch, total - first));
        void *args[] = {&w.cells.data, &n, &seed, &test, &offset, &w.intervals.data,
                        &w.starts.data};
        CHECK_GPU(
            cuLaunchKernel(kernels.shuffle, count, 1, 1, 256, 1, 1, 0, w.stream, args, nullptr));
        const double one = 1, zero = 0;
        CHECK_GPU(cublasDgemm(w.handle, CUBLAS_OP_N, CUBLAS_OP_N, p, count, n, &one, w.end.data, p,
                              w.intervals.data, n, &zero, w.tails.data, p));
        void *scale[] = {
            &w.intervals.data, &w.end.data,        &w.tails.data, &n, &p, &norm, &centre,
            &cutoff,           &w.projection.data, &w.starts.data};
        CHECK_GPU(
            cuLaunchKernel(kernels.scale, count, 1, 1, 256, 1, 1, 0, w.stream, scale, nullptr));
        const float alpha = 1, beta = 0;
        CHECK_GPU(cublasSgemm(w.handle, CUBLAS_OP_N, CUBLAS_OP_N, m, count, n, &alpha, w.g.data, m,
                              w.projection.data, n, &beta, w.dots.data, m));
        auto out = w.sums.data + first;
        void *reduce[] = {&w.dots.data, &w.norms.data, &m, &out};
        CHECK_GPU(
            cuLaunchKernel(kernels.gaussian, count, 1, 1, 256, 1, 1, 0, w.stream, reduce, nullptr));
    }
    unsigned retry = 0;
    w.starts.receive(&retry, 1, w.stream);
    if (retry)
        return false;
    maxima.resize(total);
    w.sums.receive(maxima.data(), total, w.stream);
    if (!std::all_of(maxima.begin(), maxima.end(), [](double v) { return std::isfinite(v); })) {
        maxima.clear();
        return false;
    }
    batches += (total + batch - 1) / batch;
    draws += total;
    resident_draws += total;
    variants += total * m;
    return true;
}
void gaussian_maxima(const float *residual, int n, int m, int count, double *maxima) {
    auto &w = worker();
    const auto size = std::size_t(count) * m;
    w.projection.send(residual, std::size_t(n) * count, w.stream);
    w.dots.resize(size);
    w.sums.resize(count);
    const float one = 1, zero = 0;
    // m x n times (count x n)' in column-major cuBLAS. Pedantic mode
    // disables reduced precision products, including TF32.
    CHECK_GPU(cublasSgemm(w.handle, CUBLAS_OP_N, CUBLAS_OP_T, m, count, n, &one, w.g.data, m,
                          w.projection.data, count, &zero, w.dots.data, m));
    void *args[] = {&w.dots.data, &w.norms.data, &m, &w.sums.data};
    CHECK_GPU(
        cuLaunchKernel(module().gaussian, count, 1, 1, 256, 1, 1, 0, w.stream, args, nullptr));
    w.sums.receive(maxima, count, w.stream);
    ++batches;
    draws += count;
    variants += size;
}
void genotypes(const double *g, int n, int m) {
    auto &w = worker();
    const std::size_t size = std::size_t(n) * m;
    w.dosage.resize(size);
    w.square.resize(size);
    for (std::size_t i = 0; i < size; ++i) {
        w.dosage[i] = float(g[i]);
        w.square[i] = float(g[i] * g[i]);
    }
    w.g.send(w.dosage.data(), size, w.stream);
    w.g2.send(w.square.data(), size, w.stream);
}
void shortlist(const float *projection, const float *weights, const double *norms, int n, int m,
               int p, int count, unsigned char *keep) {
    auto &w = worker();
    const int rows = count * (p + 1);
    const auto size = std::size_t(count) * m;
    w.projection.send(projection, n * rows, w.stream);
    w.weights.send(weights, n * count, w.stream);
    w.norms.send(norms, count, w.stream);
    w.dots.resize(size * (p + 1));
    w.v.resize(size);
    w.intervals.resize(size * 2);
    w.chosen.resize(size);
    const float one = 1, zero = 0;
    // Column-major m x n genotypes (and squared genotypes), n x rows designs.
    CHECK_GPU(cublasSgemm(w.handle, CUBLAS_OP_N, CUBLAS_OP_N, m, rows, n, &one, w.g.data, m,
                          w.projection.data, n, &zero, w.dots.data, m));
    CHECK_GPU(cublasSgemm(w.handle, CUBLAS_OP_N, CUBLAS_OP_N, m, count, n, &one, w.g2.data, m,
                          w.weights.data, n, &zero, w.v.data, m));
    void *args[] = {&w.dots.data, &w.v.data, &w.norms.data, &w.intervals.data, &n, &m, &p};
    CHECK_GPU(cuLaunchKernel(module().bound, (m + 255) / 256, count, 1, 256, 1, 1, 0, w.stream,
                             args, nullptr));
    void *args2[] = {&w.intervals.data, &w.chosen.data, &m};
    CHECK_GPU(cuLaunchKernel(module().choose, count, 1, 1, 256, 1, 1, 0, w.stream, args2, nullptr));
    w.chosen.receive(keep, size, w.stream);
    ++batches;
    draws += count;
    variants += size;
}

namespace {
// Row j of the whitened design from the rows above it, and its part of the residuals.
// Every value takes the operations of the scalar loop in the same order, so the
// result is the same. The scan spends much of its host time here.
#ifdef RAPIDGLM_VMATH_AVX2
__attribute__((target("avx2"))) std::size_t whiten_avx2(double *a, std::size_t n, std::size_t j,
                                                        const double *l, double s, double d,
                                                        double t, double *res) {
    const auto vs = _mm256_set1_pd(s), vd = _mm256_set1_pd(d), vt = _mm256_set1_pd(t);
    double *row = a + j * n;
    std::size_t i = 0;
    // Sixteen samples at a time: four independent chains of subtractions.
    for (; i + 16 <= n; i += 16) {
        double *r = row + i, *e = res + i;
        auto v0 = _mm256_mul_pd(_mm256_loadu_pd(r), vs);
        auto v1 = _mm256_mul_pd(_mm256_loadu_pd(r + 4), vs);
        auto v2 = _mm256_mul_pd(_mm256_loadu_pd(r + 8), vs);
        auto v3 = _mm256_mul_pd(_mm256_loadu_pd(r + 12), vs);
        for (std::size_t h = 0; h < j; ++h) {
            const double *b = a + h * n + i;
            const auto q = _mm256_broadcast_sd(l + h);
            v0 = _mm256_sub_pd(v0, _mm256_mul_pd(q, _mm256_loadu_pd(b)));
            v1 = _mm256_sub_pd(v1, _mm256_mul_pd(q, _mm256_loadu_pd(b + 4)));
            v2 = _mm256_sub_pd(v2, _mm256_mul_pd(q, _mm256_loadu_pd(b + 8)));
            v3 = _mm256_sub_pd(v3, _mm256_mul_pd(q, _mm256_loadu_pd(b + 12)));
        }
        v0 = _mm256_mul_pd(v0, vd);
        v1 = _mm256_mul_pd(v1, vd);
        v2 = _mm256_mul_pd(v2, vd);
        v3 = _mm256_mul_pd(v3, vd);
        _mm256_storeu_pd(r, v0);
        _mm256_storeu_pd(r + 4, v1);
        _mm256_storeu_pd(r + 8, v2);
        _mm256_storeu_pd(r + 12, v3);
        _mm256_storeu_pd(e, _mm256_sub_pd(_mm256_loadu_pd(e), _mm256_mul_pd(v0, vt)));
        _mm256_storeu_pd(e + 4, _mm256_sub_pd(_mm256_loadu_pd(e + 4), _mm256_mul_pd(v1, vt)));
        _mm256_storeu_pd(e + 8, _mm256_sub_pd(_mm256_loadu_pd(e + 8), _mm256_mul_pd(v2, vt)));
        _mm256_storeu_pd(e + 12, _mm256_sub_pd(_mm256_loadu_pd(e + 12), _mm256_mul_pd(v3, vt)));
    }
    for (; i + 4 <= n; i += 4) {
        auto v = _mm256_mul_pd(_mm256_loadu_pd(row + i), vs);
        for (std::size_t h = 0; h < j; ++h)
            v = _mm256_sub_pd(
                v, _mm256_mul_pd(_mm256_broadcast_sd(l + h), _mm256_loadu_pd(a + h * n + i)));
        v = _mm256_mul_pd(v, vd);
        _mm256_storeu_pd(row + i, v);
        _mm256_storeu_pd(res + i, _mm256_sub_pd(_mm256_loadu_pd(res + i), _mm256_mul_pd(v, vt)));
    }
    return i;
}
#endif
void whiten(double *a, std::size_t n, std::size_t j, const double *l, double s, double d, double t,
            double *res) {
    std::size_t i = 0;
#ifdef RAPIDGLM_VMATH_AVX2
    if (vmath::avx2_active())
        i = whiten_avx2(a, n, j, l, s, d, t, res);
#endif
    double *row = a + j * n;
    for (auto k = i; k < n; ++k)
        row[k] *= s;
    for (std::size_t h = 0; h < j; ++h)
        for (auto k = i; k < n; ++k)
            row[k] -= l[h] * a[h * n + k];
    for (auto k = i; k < n; ++k) {
        row[k] *= d;
        res[k] -= row[k] * t;
    }
}
} // namespace

// Whiten the weighted design by forward substitution once per refit.
// This moves the triangular solve to the smaller samples side of X'WG.
// All observed scores, and final permutation maxima, still use the native
// CPU calculation. Return the full set if the screen would be ill-conditioned.
const Vector &screen(const Matrix &x, const std::vector<const FitResult *> &nulls,
                     const std::vector<const detail::Cholesky *> &factors, const Vector &g,
                     std::size_t m) {
    const std::size_t n = x.rows, p = x.cols, count = nulls.size();
    thread_local std::vector<float> input, weights;
    thread_local Vector a, norms, candidates;
    thread_local std::vector<unsigned char> keep;
    thread_local std::vector<std::size_t> selected;
    a.resize(n * (p + 1));
    input.resize(count * a.size());
    weights.resize(n * count);
    norms.resize(count);
    keep.resize(count * m);
    for (std::size_t k = 0; k < count; ++k) {
        const auto &fit = *nulls[k];
        const auto &w = fit.working_weights;
        const auto &r = fit.score_residuals;
        std::optional<detail::Cholesky> fresh;
        if (!factors[k])
            fresh.emplace(detail::crossprod(x, w));
        const auto &ch = factors[k] ? *factors[k] : *fresh;
        if (!ch.ok || ch.rcond < 1e-8)
            return g;
        double *res = a.data() + p * n;
        for (std::size_t i = 0; i < n; ++i) {
            if (!(w[i] > 0))
                return g;
            weights[k * n + i] = static_cast<float>(w[i]);
            res[i] = r[i];
            for (std::size_t j = 0; j < p; ++j)
                a[j * n + i] = x(i, j) * w[i];
        }
        auto t = detail::xtv(x, r);
        for (std::size_t j = 0; j < p; ++j) {
            const double s = 1 / ch.scale[j], d = 1 / ch.l(j, j);
            t[j] *= s;
            for (std::size_t h = 0; h < j; ++h)
                t[j] -= ch.l(j, h) * t[h];
            t[j] *= d;
            whiten(a.data(), n, j, &ch.l.values[j * p], s, d, t[j], res);
        }
        double norm = 0;
        for (std::size_t i = 0; i < n; ++i)
            norm += res[i] * res[i] / w[i];
        norms[k] = std::sqrt(norm);
        std::copy(a.begin(), a.end(), input.begin() + k * a.size());
    }
    shortlist(input.data(), weights.data(), norms.data(), n, m, p, count, keep.data());
    selected.clear();
    for (std::size_t q = 0; q < m; ++q)
        for (std::size_t k = 0; k < count; ++k)
            if (keep[k * m + q]) {
                selected.push_back(q);
                break;
            }
    if (selected.empty() || selected.size() >= m / 2)
        return g;
    candidates.resize(n * selected.size());
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < selected.size(); ++j)
            candidates[i * selected.size() + j] = g[i * m + selected[j]];
    return candidates;
}

#ifdef RAPIDGLM_GPU_FITS
// Each SCEPTRE call has one immutable common design. Each worker uploads
// it at most once. Only two vectors per response then cross the PCIe bus.
std::uint64_t next_design() {
    static std::atomic<std::uint64_t> last{0};
    return ++last;
}
void compact_response(std::uint64_t design, const Matrix &x, const FitResult &fit) {
    auto &w = worker();
    int n = x.rows, p = x.cols;
    if (w.common != design) {
        w.design.send(x.values.data(), x.values.size(), w.stream);
        w.common = design;
    }
    w.observations = n;
    w.residuals.send(fit.score_residuals.data(), n, w.stream);
    w.working.send(fit.working_weights.data(), n, w.stream);
    w.cells.resize(std::size_t(n) * (p + 2));
    void *args[] = {&w.design.data, &w.residuals.data, &w.working.data, &n, &p, &w.cells.data};
    CHECK_GPU(cuLaunchKernel(module().records, (n + 255) / 256, 1, 1, 256, 1, 1, 0, w.stream, args,
                             nullptr));
}
#endif
void response(const double *cells, int n, int stride) {
    auto &w = worker();
    w.observations = n;
    w.cells.send(cells, std::size_t(n) * stride, w.stream);
}
namespace {
struct Resident {
    std::shared_ptr<const detail::HazardLine> source;
    Buffer<double> end;
    Buffer<std::uint32_t> guide;
};

// Both streaming and preloading use the same device-side packing and
// boundary checks. Reuse the worker's temporary index buffer in stream order.
DeviceLine upload_packed(const detail::HazardLine &line, double *end, std::uint32_t *guide) {
    require(line.buckets > 0 && line.buckets < (1u << 20), "packed CRT index out of range");
    auto &w = worker();
    CHECK_GPU(cudaMemcpyAsync(end, line.end.data(), line.buckets * sizeof(double),
                              cudaMemcpyHostToDevice, w.stream));
    w.starts.send(line.guide.data(), line.buckets, w.stream);
    unsigned n = line.buckets;
    double scale = line.scale;
    void *args[] = {&end, &w.starts.data, &n, &scale, &guide};
    CHECK_GPU(cuLaunchKernel(module().pack, (n + 255) / 256, 1, 1, 256, 1, 1, 0, w.stream, args,
                             nullptr));
    return {end, guide, line.total, line.scale};
}

DeviceLine upload(const detail::HazardLine &line, Buffer<double> &end,
                  Buffer<std::uint32_t> &guide) {
    const auto stream = worker().stream;
    if (crt_mode == CrtMode::fused) {
        if (line.direct_probabilities) {
            end.send(line.end.data(), line.buckets, stream);
            return {end.data, nullptr, 0, 1};
        }
        // Both tables occupy one allocation. The fused kernel reads it as 64-bit words.
        const auto &table = line.alias.entries;
        static_assert(sizeof(double) == sizeof(detail::AliasTable::Word));
        require(table.size() ==
                    detail::AliasTable::counts + detail::AliasTable::slots(line.buckets),
                "missing CUDA alias table");
        end.resize(table.size());
        CHECK_GPU(cudaMemcpyAsync(end.data, table.data(), table.size() * sizeof(table[0]),
                                  cudaMemcpyHostToDevice, stream));
        return {end.data, nullptr, line.total, line.scale};
    }
    if (crt_mode == CrtMode::packed) {
        end.resize(line.buckets);
        guide.resize(2 * line.buckets);
        return upload_packed(line, end.data, guide.data);
    }
    end.send(line.end.data(), line.buckets, stream);
    guide.send(line.guide.data(), line.buckets, stream);
    return {end.data, guide.data, line.total, line.scale};
}

// Legacy kernels with unpacked guides keep a small lazy cache. The packed
// and fused kernels use the per-sweep cache, even when its budget is zero.
bool resident(const std::shared_ptr<const detail::HazardLine> &line, DeviceLine &out) {
    static std::mutex lock;
    static std::unordered_map<const detail::HazardLine *, std::unique_ptr<Resident>> cache;
    static std::size_t remaining = std::size_t(640) << 20;
    std::lock_guard<std::mutex> guard(lock);
    const auto it = cache.find(line.get());
    if (it != cache.end()) {
        auto &entry = *it->second;
        out = {entry.end.data, entry.guide.data, line->total, line->scale};
        return true;
    }
    const auto bytes = line->buckets * (sizeof(double) + sizeof(std::uint32_t));
    if (bytes > remaining)
        return false;
    auto entry = std::make_unique<Resident>();
    entry->source = line;
    out = upload(*line, entry->end, entry->guide);
    CHECK_GPU(cudaStreamSynchronize(worker().stream));
    cache.emplace(line.get(), std::move(entry));
    remaining -= bytes;
    return true;
}

void simulate(const DrawKey *keys, int count, int n, int stride, double *sums) {
    auto &w = worker();
    w.keys.send(keys, count, w.stream);
    w.sums.resize(count * stride);
    void *args[] = {&w.lines.data, &n, &w.cells.data, &w.keys.data, &count, &stride, &w.sums.data};
    CHECK_GPU(cuLaunchKernel(module().generate, (count + 127) / 128, 1, 1, 128, 1, 1, 0, w.stream,
                             args, nullptr));
    w.sums.receive(sums, count * stride, w.stream);
    result_bytes += count * stride * sizeof(double);
    ++batches;
    draws += count;
}

// With no fitted tail, sequential rules or retained scores, intermediate
// budgets after the screen cannot stop the test. Count the exact same stream
// on the device and send just two counts and an error flag per active pair.
template <std::size_t N, std::size_t P, class Draw>
bool count_empirical(Tile<N, P> &tile, const CrtJob *jobs, const DeviceLine *lines,
                     std::size_t size, ResampleResult *results, Draw draw, double *pinned) {
    const auto &base = *jobs[0].options;
    for (std::size_t j = 0; j < size; ++j) {
        const auto &o = *jobs[j].options;
        bool need_scores = o.retain_null;
#ifdef RAPIDGLM_GPU_ADAPTIVE
        if (retaining_prefix(o))
            need_scores = false;
#endif
        if (o.approximate || need_scores || o.retain_null != base.retain_null || o.prescreen ||
            o.sequential_screen || o.early_stop || o.screen != base.screen ||
            o.budgets != base.budgets || !std::isfinite(jobs[j].statistic))
            return false;
    }
    auto &w = worker();
    auto &m = module();
    w.counts.resize(3 * N);
    std::array<std::size_t, N> ids{};
    std::array<std::uint32_t, N> left{}, right{};
    std::array<std::uint32_t, 3 * N> local{};
    auto *buffer = pinned ? reinterpret_cast<std::uint32_t *>(pinned) : local.data();
    for (std::size_t j = 0; j < size; ++j)
        ids[j] = j;
    counted_pairs += size;
    const std::size_t total = base.budgets.back();
#ifdef RAPIDGLM_GPU_ADAPTIVE
    if (direct_enabled)
        direct_pairs += std::count_if(
            jobs, jobs + size, [](const CrtJob &job) { return job.line->direct_probabilities; });
    const auto &cfg = boundary;
    const bool adaptive = cfg.stage != BoundaryPlan::off;
    if (adaptive)
        require(base.side == Side::both && !base.screen && !cfg.checkpoints.empty() &&
                    cfg.checkpoints.back() == total,
                "wrong adaptive setup");
    std::size_t stage = 0;
#endif
    std::size_t begin = 0, k = size;
    while (k) {
        const bool screening = begin == 0 && base.screen > 0;
        std::size_t end = screening ? base.budgets.front() : total;
#ifdef RAPIDGLM_GPU_ADAPTIVE
        if (adaptive)
            end = cfg.checkpoints.at(stage++);
#endif
        if (crt_tuning.gasperini_tier2 && !screening)
            for (std::size_t stop : {2499, 12499, 49999, 199999, 999999})
                if (begin < stop) {
                    end = stop;
                    break;
                }
        for (std::size_t j = 0; j < k; ++j) {
            const auto i = ids[j];
            const auto &o = *jobs[i].options;
            tile.jobs[j] = {lines[i], o.seed, jobs[i].statistic, std::uint32_t(o.test_id), 0};
        }
        CHECK_GPU(cudaMemsetAsync(w.counts.data, 0, 3 * k * sizeof(std::uint32_t), w.stream));
        for (std::size_t first = begin; first < end;) {
            int length = int(std::min(end - first, crt_tuning.scores / k));
            draw(k, first, length);
            void *args[] = {&tile, &w.sums.data, &length, &w.counts.data};
            const auto blocks = std::min(128, (length + 127) / 128);
            CHECK_GPU(
                cuLaunchKernel(m.count_tails, blocks, k, 1, 128, 1, 1, 0, w.stream, args, nullptr));
#ifdef RAPIDGLM_GPU_ADAPTIVE
            // Keep counting on device through the final budget. Only the prefix
            // needs to cross to the host for the same fit as ordinary staging.
            if (retaining_prefix(base) && end <= calibration_draws) {
                thread_local Vector download;
                if (!pinned)
                    download.resize(k * length);
                auto *host = pinned ? pinned : download.data();
                w.sums.receive(host, k * length, w.stream);
                result_bytes += k * length * sizeof(double);
                for (std::size_t j = 0; j < k; ++j)
                    retain_scores(results[ids[j]], host + j * length, first, length, end);
            }
#endif
            first += length;
        }
        w.counts.receive(buffer, 3 * k, w.stream);
        result_bytes += 3 * k * sizeof(std::uint32_t);
        if (screening)
            empirical_pairs += k;
        std::size_t active = 0;
        for (std::size_t j = 0; j < k; ++j) {
            const auto i = ids[j];
            const auto side = jobs[i].options->side;
            require(!buffer[3 * j + 2], "nonfinite null statistic");
            left[i] += buffer[3 * j];
            right[i] += buffer[3 * j + 1];
            // The largest supported budget is UINT32_MAX. Add one in double.
            const double l = (left[i] + 1.) / (end + 1.);
            const double r = (right[i] + 1.) / (end + 1.);
            const double p = side == Side::left    ? l
                             : side == Side::right ? r
                                                   : std::min(1., 2 * std::min(l, r));
            bool discarded = false;
#ifdef RAPIDGLM_GPU_ADAPTIVE
            if (adaptive) {
                const auto count = std::min(left[i], right[i]);
                if (continue_at(jobs[i].pair_index, jobs[i].discovery, stage - 1, count, p)) {
                    ids[active++] = i;
                    continue;
                }
            } else
#endif
                if (screening && p > base.screen)
                ++screen_stops;
            else if (end < total) {
                // Gasperini Tier 2 only. Retain the original family denominator
                // and give discarded discoveries p = 1. Controls have their own cap.
                if (crt_tuning.gasperini_tier2 && jobs[i].discovery) {
                    const unsigned limit = end < 199999 ? 2 : end < 999999 ? 3 : 5;
                    discarded = std::min(left[i], right[i]) >= limit;
                }
                if (!discarded &&
                    (!crt_tuning.gasperini_tier2 || jobs[i].discovery || end < 199999)) {
                    ids[active++] = i;
                    continue;
                }
            }
            auto &res = results[i];
            res.statistic = jobs[i].statistic;
            res.draws = end;
            res.p_value = discarded ? 1.0 : p;
            res.valid = true;
        }
        k = active;
        begin = end;
    }
    return true;
}

// Each tile covers one contiguous range of draw IDs for a single response.
// The first stage can end with just an empirical tail. Only promoted pairs
// then need their first scores on the host for the subsequent skew fit.
template <std::size_t N, std::size_t P>
void projected_group(const BinaryScoreWorkspace &model, const CrtJob *jobs, const DeviceLine *lines,
                     std::size_t size, ResampleResult *results) {
    auto &w = worker();
    const auto &m = module();
    require(size && size <= N && model.columns <= P, "unsupported CUDA CRT tile");
    Tile<N, P> tile{};
    int p = model.columns;
    for (int i = 0; i < p; ++i) {
        tile.correction[i] = model.correction[i];
        for (int j = 0; j < p; ++j)
            tile.inverse[i * P + j] = model.inverse(i, j);
    }
    tile.scale = model.scale;
    int raw = crt_mode == CrtMode::sums;
    const int width = raw ? model.stride : 1;
    const auto capacity = crt_tuning.scores;
    double *pinned = crt_tuning.pinned && !raw ? w.pinned_scores() : nullptr;
    const auto draw = [&](std::size_t k, std::size_t first, int length) {
        const std::size_t elements = k * length * width;
        std::uint32_t start = first;
        w.sums.resize(std::max<std::size_t>(16384, elements));
        void *args[] = {&tile,  &w.cells.data, &w.observations, &p,
                        &start, &length,       &w.sums.data,    &raw};
        const bool fused = crt_mode == CrtMode::fused;
        const int blocks = fused ? length : (length + 127) / 128;
        CHECK_GPU(cuLaunchKernel(m.projected, blocks, k, 1, fused ? 256 : 128, 1, 1, 0, w.stream,
                                 args, nullptr));
        ++batches;
        draws += length * k;
    };
    if (crt_tuning.counts && !raw &&
        count_empirical(tile, jobs, lines, size, results, draw, pinned))
        return;
    std::array<std::unique_ptr<detail::NullStages>, N> stages;
    for (std::size_t i = 0; i < size; ++i)
        stages[i] = std::make_unique<detail::NullStages>(*jobs[i].options, jobs[i].statistic);
    thread_local Vector download, cross;
    thread_local BinaryScoreScratch scratch;
    std::array<std::size_t, N> ids{};
    for (;;) {
        std::size_t k = 0, begin = 0, end = 0;
        bool screen = crt_mode == CrtMode::resident || crt_mode == CrtMode::packed ||
                      crt_mode == CrtMode::fused;
        for (std::size_t i = 0; i < size; ++i) {
            if (!stages[i])
                continue;
            auto &s = *stages[i];
            if (!k) {
                begin = s.begin();
                end = s.end();
            }
            if (s.begin() != begin || s.end() != end)
                continue;
            const auto stream = s.stream();
            const auto &o = *jobs[i].options;
            screen = screen && !begin && o.screen > 0 && !o.prescreen && !o.retain_null &&
                     !s.sequential() && std::isfinite(jobs[i].statistic);
            ids[k] = i;
            tile.jobs[k++] = {lines[i], stream.seed, jobs[i].statistic, std::uint32_t(stream.test),
                              o.side == Side::left    ? -1
                              : o.side == Side::right ? 1
                                                      : 0};
        }
        if (!k)
            return;
        screen = screen && end <= capacity / k;
        for (std::size_t first = begin; first < end;) {
            const std::size_t count = std::min(end - first, capacity / k);
            const std::size_t elements = count * k * width;
            int length = int(count);
            draw(k, first, length);
            if (screen) {
                w.tails.resize(N);
                void *tail_args[] = {&tile, &w.sums.data, &length, &w.tails.data};
                CHECK_GPU(cuLaunchKernel(m.empirical, k, 1, 1, 128, 1, 1, 0, w.stream, tail_args,
                                         nullptr));
                double local[N];
                auto *values = pinned ? pinned : local;
                w.tails.receive(values, k, w.stream);
                empirical_pairs += k;
                result_bytes += k * sizeof(double);
                for (std::size_t j = 0; j < k; ++j) {
                    const auto i = ids[j];
                    const auto &o = *jobs[i].options;
                    require(values[j] >= 0, "nonfinite null statistic");
                    if (values[j] > o.screen || o.budgets.size() == 1) {
                        auto &r = results[i];
                        r.statistic = jobs[i].statistic;
                        r.p_value = values[j];
                        r.draws = count;
                        r.valid = true;
                        stages[i].reset();
                        ++screen_stops;
                    } else {
                        auto *dest = pinned ? pinned + N + j * count : stages[i]->null();
                        CHECK_GPU(cudaMemcpyAsync(dest, w.sums.data + j * count,
                                                  count * sizeof(double), cudaMemcpyDeviceToHost,
                                                  w.stream));
                        result_bytes += count * sizeof(double);
                    }
                }
                CHECK_GPU(cudaStreamSynchronize(w.stream));
                if (pinned)
                    for (std::size_t j = 0; j < k; ++j)
                        if (stages[ids[j]])
                            std::copy_n(pinned + N + j * count, count, stages[ids[j]]->null());
            } else {
                if (!pinned)
                    download.resize(elements);
                auto *host = pinned ? pinned : download.data();
                w.sums.receive(host, elements, w.stream);
                result_bytes += elements * sizeof(double);
                for (std::size_t j = 0; j < k; ++j) {
                    auto *dst = stages[ids[j]]->null() + first;
                    const auto *src = host + j * count * width;
                    if (!raw)
                        std::copy_n(src, count, dst);
                    else {
                        cross.resize(p);
                        for (std::size_t d = 0; d < count; ++d, src += width) {
                            std::copy(src + 2, src + width, cross.begin());
                            dst[d] =
                                model.statistic_from(model.finish(src[0], src[1], cross, scratch));
                        }
                    }
                }
            }
            first += count;
        }
        for (std::size_t j = 0; j < k; ++j) {
            const auto i = ids[j];
            if (stages[i] && stages[i]->next()) {
                results[i] = std::move(stages[i]->result());
                stages[i].reset();
            }
        }
    }
}

// Pool the independent draws of a response. Keep the pair's own stream, stage
// boundaries and destination for every draw even when a chunk straddles pairs.
void run_group(const BinaryScoreWorkspace &w, const CrtJob *jobs, const DeviceLine *lines,
               std::size_t size, ResampleResult *results) {
    require(w.columns <= (crt_tuning.seven_columns ? 7u : 6u), "CUDA CRT design width mismatch");
    if (crt_mode != CrtMode::original) {
        if (crt_tuning.seven_columns) {
            if (crt_tuning.targets == 64)
                return projected_group<64, 7>(w, jobs, lines, size, results);
            return projected_group<32, 7>(w, jobs, lines, size, results);
        }
        if (crt_tuning.targets == 64)
            return projected_group<64, 6>(w, jobs, lines, size, results);
        return projected_group<32, 6>(w, jobs, lines, size, results);
    }
    worker().lines.send(lines, size, worker().stream);
    std::vector<std::unique_ptr<detail::NullStages>> stages;
    for (std::size_t k = 0; k < size; ++k)
        stages.push_back(std::make_unique<detail::NullStages>(*jobs[k].options, jobs[k].statistic));
    constexpr std::size_t chunk = 32768;
    thread_local std::vector<DrawKey> keys;
    thread_local std::vector<double *> targets;
    thread_local Vector sums, cross;
    thread_local BinaryScoreScratch local;
    cross.resize(w.columns);
    auto flush = [&] {
        if (keys.empty())
            return;
        sums.resize(keys.size() * w.stride);
        simulate(keys.data(), keys.size(), worker().observations, w.stride, sums.data());
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const auto *s = sums.data() + i * w.stride;
            std::copy(s + 2, s + w.stride, cross.begin());
            *targets[i] = w.statistic_from(w.finish(s[0], s[1], cross, local));
        }
        keys.clear();
        targets.clear();
    };
    std::size_t active = size;
    while (active) {
        for (std::size_t k = 0; k < size; ++k) {
            if (!stages[k])
                continue;
            auto &s = *stages[k];
            const auto stream = s.stream();
            for (std::size_t i = s.begin(); i < s.end(); ++i) {
                CounterRng rng(stream.seed, stream.test, i);
                keys.push_back({rng.next64(), rng.next64(), k});
                targets.push_back(s.null() + i);
                if (keys.size() == chunk)
                    flush();
            }
        }
        flush();
        for (std::size_t k = 0; k < size; ++k)
            if (stages[k] && stages[k]->next()) {
                results[k] = std::move(stages[k]->result());
                stages[k].reset();
                --active;
            }
    }
}
} // namespace

// Owned by one response sweep. Source addresses remain stable because the
// target contexts retain their samplers until all response workers finish.
struct CrtCache {
    Buffer<std::uint64_t> alias;
    Buffer<double> ends;
    Buffer<std::uint32_t> guides;
    std::unordered_map<const detail::HazardLine *, DeviceLine> device;
};

namespace {
std::size_t table_bytes(const detail::HazardLine &line) {
    if (crt_mode == CrtMode::packed)
        return line.buckets * (sizeof(double) + 2 * sizeof(std::uint32_t));
    if (line.direct_probabilities)
        return line.end.size() * sizeof(double);
    return line.alias.entries.size() * sizeof(detail::AliasTable::Word);
}
} // namespace

CrtCachePlan
plan_crt_cache(std::size_t targets,
               const std::vector<std::pair<std::size_t, const detail::HazardLine *>> &ranked) {
    const bool packed = crt_mode == CrtMode::packed;
    const char *key = packed ? "RAPIDGLM_GPU_HAZARD_CACHE_MB" : "RAPIDGLM_GPU_ALIAS_CACHE_MB";
    const bool grouped = crt_tuning.memory != CrtMemory::single;
    const auto limit =
        cache_limit_bytes(key, std::getenv(key), packed || grouped ? unlimited_cache : 640u << 20);
    // The first sweep also handles single-use, CPU and uncacheable targets.
    CrtCachePlan plan;
    plan.groups.emplace_back();
    if (ranked.empty() || !limit)
        return plan;
    std::size_t available, total;
    CHECK_GPU(cudaMemGetInfo(&available, &total));
    auto capacity = cache_budget(available, limit, crt_tuning.memory == CrtMemory::grouped);
    record_peak(max_cache_budget, capacity);
    // Balance equal-sized tables across the minimum number of sweeps.
    const auto unit = table_bytes(*ranked.front().second);
    if (grouped && unit && unit <= capacity &&
        std::all_of(ranked.begin(), ranked.end(),
                    [unit](const auto &entry) { return table_bytes(*entry.second) == unit; })) {
        capacity = balanced_width(ranked.size(), unit, capacity) * unit;
    }
    std::size_t remaining = capacity;
    for (const auto &[target, line] : ranked) {
        const auto bytes = table_bytes(*line);
        if (bytes > remaining) {
            if (!grouped)
                break;
            if (bytes > capacity)
                continue; // stream this table in sweep zero
            if (plan.pass_by_target.empty())
                plan.pass_by_target.resize(targets);
            plan.groups.emplace_back();
            remaining = capacity;
        }
        if (!plan.pass_by_target.empty())
            plan.pass_by_target[target] = plan.groups.size() - 1;
        plan.groups.back().push_back(line);
        remaining -= bytes;
    }
    if (plan.groups.size() > 1)
        split_cache = true;
    return plan;
}

std::shared_ptr<const CrtCache> prepare_crt_cache(const CrtTableGroup &group) {
    auto cache = std::make_shared<CrtCache>();
    ++cache_passes;
    if (group.empty())
        return cache;
    std::size_t bytes = 0;
    for (auto *line : group)
        bytes += table_bytes(*line);
    cache->device.reserve(group.size());
    if (crt_mode == CrtMode::packed) {
        const auto buckets = bytes / (sizeof(double) + 2 * sizeof(std::uint32_t));
        cache->ends.resize(buckets);
        cache->guides.resize(2 * buckets);
        std::size_t offset = 0;
        for (auto *line : group) {
            auto info =
                upload_packed(*line, cache->ends.data + offset, cache->guides.data + 2 * offset);
            cache->device.emplace(line, info);
            offset += line->buckets;
        }
        // Publish the cache to other streams only once all packs are complete.
        CHECK_GPU(cudaStreamSynchronize(worker().stream));
    } else {
        cache->alias.resize(bytes / sizeof(std::uint64_t));
        auto *dest = cache->alias.data;
        for (auto *line : group) {
            const void *data = line->direct_probabilities
                                   ? static_cast<const void *>(line->end.data())
                                   : static_cast<const void *>(line->alias.entries.data());
            CHECK_GPU(cudaMemcpy(dest, data, table_bytes(*line), cudaMemcpyHostToDevice));
            DeviceLine info{reinterpret_cast<const double *>(dest), nullptr, line->total,
                            line->direct_probabilities ? 1. : line->scale};
            cache->device.emplace(line, info);
            dest += table_bytes(*line) / sizeof(*dest);
        }
        CHECK_GPU(cudaStreamSynchronize(nullptr));
    }
    cached_tables += group.size();
    cached_bytes += bytes;
    record_peak(largest_cache_bytes, bytes);
    return cache;
}

std::vector<ResampleResult> crt(const BinaryScoreWorkspace &w, const std::vector<CrtJob> &jobs,
                                const CrtCache *cache) {
    auto &device = worker();
    std::vector<ResampleResult> results(jobs.size());
    std::vector<DeviceLine> lines(jobs.size());
    for (std::size_t first = 0; first < jobs.size();) {
        std::size_t last = first;
        if (cache) {
            while (last < jobs.size()) {
                const auto *line = jobs[last].line.get();
                const auto it = cache->device.find(line);
                if (it == cache->device.end())
                    break;
                lines[last++] = it->second;
            }
            table_hits += last - first;
        } else if (jobs.size() >= 4 && crt_mode != CrtMode::packed && crt_mode != CrtMode::fused)
            while (last < jobs.size() && resident(jobs[last].line, lines[last]))
                ++last;
        if (first == last) {
            if (cache)
                ++streamed_tables;
            lines[first] = upload(*jobs[first].line, device.end, device.guide);
            ++last;
        }
        run_group(w, jobs.data() + first, lines.data() + first, last - first,
                  results.data() + first);
        first = last;
    }
    return results;
}
} // namespace rapidglm::gpu_trial
