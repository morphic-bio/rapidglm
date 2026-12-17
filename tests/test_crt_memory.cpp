#include "../src/crt_memory.hpp"
#include <boost/test/unit_test.hpp>
#include <rapidglm/gpu_alias.hpp>

using namespace rapidglm::gpu_trial;

BOOST_AUTO_TEST_CASE(crt_memory_scales_with_available_bytes) {
    using Alias = rapidglm::detail::AliasTable;
    const auto bytes = sizeof(Alias::Word) * (Alias::counts + Alias::slots(207324));
    const std::size_t mib = 1 << 20;
    BOOST_CHECK_EQUAL(bytes, 2129920u);
    // The same 3,776-target screen with different amounts of free memory.
    BOOST_CHECK_EQUAL(balanced_width(3776, bytes, cache_budget(16000 * mib, unlimited_cache)),
                      3776u);
    BOOST_CHECK_EQUAL(balanced_width(3776, bytes, cache_budget(7500 * mib, unlimited_cache)),
                      1259u);
    BOOST_CHECK_EQUAL(balanced_width(3776, bytes, cache_budget(7500 * mib, unlimited_cache, true)),
                      1888u);
    BOOST_CHECK_EQUAL(balanced_width(67, 36 * 1024, cache_budget(7500 * mib, mib)), 23u);
    BOOST_CHECK_EQUAL(balanced_width(0, bytes, mib), 0u);
    BOOST_CHECK_EQUAL(balanced_width(1, 0, mib), 0u);
    BOOST_CHECK_EQUAL(balanced_width(9, bytes, 0), 0u);
    BOOST_CHECK_EQUAL(balanced_width(9, bytes, bytes - 1), 0u);
    BOOST_CHECK_EQUAL(balanced_width(9, bytes, bytes), 1u);
    BOOST_CHECK_EQUAL(balanced_width(unlimited_cache, 1, unlimited_cache), unlimited_cache);
}

BOOST_AUTO_TEST_CASE(crt_memory_accepts_only_valid_cache_limits) {
    BOOST_CHECK_EQUAL(cache_limit_bytes("cap", nullptr), unlimited_cache);
    BOOST_CHECK_EQUAL(cache_limit_bytes("cap", "", 123), 123u);
    BOOST_CHECK_EQUAL(cache_limit_bytes("cap", "auto", 123), unlimited_cache);
    BOOST_CHECK_EQUAL(cache_limit_bytes("cap", "0"), 0u);
    BOOST_CHECK_EQUAL(cache_limit_bytes("cap", "640"), 640u << 20);
    for (auto value : {"-1", "2M", "1.2", " 3", "1 ", "AUTO", "18446744073709551615"})
        BOOST_CHECK_THROW(cache_limit_bytes("cap", value), std::invalid_argument);
}
