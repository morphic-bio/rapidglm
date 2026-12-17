#pragma once

// Host-only planning, also used by the adaptive screen before it
// materializes the first set of targets. No CUDA context is needed in tests.
#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace rapidglm::gpu_trial {
inline constexpr std::size_t unlimited_cache = std::numeric_limits<std::size_t>::max();

inline std::size_t cache_limit_bytes(const char *key, const char *value,
                                     std::size_t fallback = unlimited_cache) {
    if (!value || !*value)
        return fallback;
    if (std::strcmp(value, "auto") == 0)
        return unlimited_cache;
    std::size_t mb = 0;
    const auto *end = value + std::strlen(value);
    const auto parsed = std::from_chars(value, end, mb);
    if (parsed.ec != std::errc{} || parsed.ptr != end || mb > (unlimited_cache >> 20))
        throw std::invalid_argument(std::string(key) +
                                    " expects a nonnegative whole number or auto");
    return mb << 20;
}

inline std::size_t cache_budget(std::size_t free_bytes, std::size_t limit,
                                bool use_two_thirds = false) {
    // Keep space for CUDA, per-worker scores and tables streamed on demand.
    return std::min(limit, use_two_thirds ? free_bytes - free_bytes / 3 : free_bytes / 2);
}

// Width of balanced groups of equally sized tables. Zero means no table
// can be preloaded. Such tables must stream, even in the first pass.
inline std::size_t balanced_width(std::size_t targets, std::size_t table_bytes,
                                  std::size_t budget) {
    if (!targets || !table_bytes || table_bytes > budget)
        return 0;
    const auto passes = 1 + (targets - 1) / (budget / table_bytes);
    return 1 + (targets - 1) / passes;
}
} // namespace rapidglm::gpu_trial
