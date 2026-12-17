#pragma once

// Experimental sparse CRT sampler for the CUDA trial and its CPU reference.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace rapidglm::detail {
struct AliasTable {
    static constexpr unsigned counts = 4096;
    static constexpr unsigned max_cells = 1000000;
    using Word = std::uint64_t;
    using Mass = long double;
    // Poisson count table followed by the cell table. Low bits are the alternate
    // index, high bits are a fixed-point threshold for choosing the primary.
    std::vector<Word> entries;

    static unsigned slots(std::size_t cells) {
        unsigned n = 2;
        while (n < cells && n < (1u << 20))
            n *= 2;
        return n;
    }

    // Walker's alias method on a power of two. A self alias represents unit mass.
    void append(std::vector<Mass> &mass) {
        const unsigned n = mass.size(), base = entries.size();
        Mass sum = 0;
        for (auto v : mass)
            sum += v;
        std::vector<unsigned> small, large;
        small.reserve(n);
        large.reserve(n);
        entries.resize(base + n);
        for (unsigned i = 0; i < n; ++i) {
            mass[i] = mass[i] * n / sum;
            (mass[i] < 1 ? small : large).push_back(i);
            entries[base + i] = i;
        }
        const Word units = (Word(1) << 63) / (n / 2);
        while (!small.empty() && !large.empty()) {
            const auto a = small.back(), b = large.back();
            small.pop_back();
            large.pop_back();
            // The scaled threshold is nonnegative, so conversion takes the floor.
            const Word cut = Word(mass[a] * units + 0.5L);
            entries[base + a] = cut == units ? a : cut * n + b;
            mass[b] -= 1 - mass[a];
            (mass[b] < 1 ? small : large).push_back(b);
        }
    }

    // Poisson splitting gives independent cell counts with means equal to
    // the hazard increments. Only the first occurrence of each cell contributes.
    // Use the ordinary direct sampler when this finite table is inappropriate.
    bool build(const std::vector<double> &end) {
        entries.clear();
        if (end.empty() || end.size() > max_cells)
            return false;
        const Mass mean = end.back();
        if (!(mean > 0 && mean < counts))
            return false;
        std::vector<Mass> mass(counts);
        mass[0] = std::exp(-mean);
        if (!std::isnormal(mass[0]))
            return false;
        for (unsigned i = 1; i < counts; ++i)
            mass[i] = mass[i - 1] * mean / i;
        // Subsequent ratios are bounded above by mean / counts.
        if (mass.back() * mean > 1.e-20L * (counts - mean))
            return false;
        const unsigned n = slots(end.size());
        entries.reserve(counts + n);
        append(mass);
        mass.assign(n, 0);
        for (std::size_t i = 0; i < end.size(); ++i)
            mass[i] = Mass(end[i]) - (i ? Mass(end[i - 1]) : 0);
        append(mass);
        // No padding or zero-width cell can be selected, even on roundoff.
        for (unsigned i = 0; i < n; ++i) {
            const Word value = entries[counts + i];
            auto positive = [&](unsigned j) {
                return j < end.size() && end[j] > (j ? end[j - 1] : 0.);
            };
            if (!positive(value & (n - 1)) || (value >= n && !positive(i))) {
                entries.clear();
                return false;
            }
        }
        return true;
    }

    static unsigned pick(const Word *table, unsigned n, Word word) {
        const Word mask = n - 1;
        const unsigned slot = word & mask;
        const Word v = table[slot];
        return (word & ~mask) < (v & ~mask) ? slot : unsigned(v & mask);
    }

    template <class Rng> void draw(Rng &rng, std::vector<std::size_t> &out) const {
        out.clear();
        const unsigned k = pick(entries.data(), counts, rng.next64());
        rng.next64(); // start cell pairs at Philox block one
        for (unsigned j = 0; j < k; ++j)
            out.push_back(pick(entries.data() + counts, entries.size() - counts, rng.next64()));
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }
};
} // namespace rapidglm::detail
