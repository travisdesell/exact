#ifndef EXAMM_SEED_HXX
#define EXAMM_SEED_HXX

#include <chrono>
#include <cstdint>

/**
 * A random seed taken from the clock, for a run that was not given one.
 *
 * The clock count is mixed (SplitMix64 finaliser) with a per-stream salt, so two streams seeded
 * in the same instant (EXAMM's and the SOM's) still get unrelated seeds: minstd_rand0 seeded with
 * s and s + 1 would otherwise produce correlated streams. The result lies in [1, 2^31 - 2], the
 * range minstd_rand0 uses without reducing it, so the printed seed is the seed in effect and can
 * be passed back with --seed or --som_seed to repeat the stream.
 */
inline uint32_t clock_seed(uint64_t salt) {
    uint64_t x = (uint64_t) std::chrono::system_clock::now().time_since_epoch().count();
    x += salt * 0x9E3779B97F4A7C15ULL;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return 1 + (uint32_t) (x % 2147483646ULL);
}

#endif
