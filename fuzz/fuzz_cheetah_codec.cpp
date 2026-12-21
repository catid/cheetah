// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Within-Engine Cross-ISA Differential Parity Fuzzer.
// For valid (K, R, shard_bytes, engine) spanning:
//   - Direct GF8 (RAID-5, RAID-6, Cauchy M>=3 / ALGO-01) & Direct GF16
//   - GF8 LCH HighRate, LowRate, HighRate Spillover, LowRate Spillover
//   - GF16 Tower-LCH HighRate, LowRate, HighRate Spillover, LowRate Spillover
//   - GF32 PhiLCH32 (N > 65536, incl. 64B [16B x 4] tails S in {64, 192, 320}
//     and >= 1024B paths, ALGO-02/03/08)
//   - Non-prefix v != 0 parity erasures, DATA_ONLY & DECODE_ALL, 1T vs MT
// Runs against EVERY supported ISA on the host (SCALAR, SSSE3, AVX2, AVX512
// [when available], AVX2_GFNI, AVX512_GFNI, NEON) using the exact same resolved
// engine and asserts bit-for-bit identical parity, verify results, and recovery.

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cheetah.h"

namespace {

[[noreturn]] void fuzz_fail(const char* expr, int line) noexcept {
    std::fprintf(stderr, "fuzz_cheetah_codec invariant violation at line %d: %s\n", line, expr);
    std::fflush(stderr);
    std::abort();
}

#define FUZZ_CHECK(cond)                \
    do {                                \
        if (!(cond)) {                  \
            fuzz_fail(#cond, __LINE__); \
        }                               \
    } while (false)

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t bytes = 0u;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) : bytes(n) {
        if (n > 0u) {
            ptr = static_cast<uint8_t*>(cheetah_alloc_aligned(n));
            FUZZ_CHECK(ptr != nullptr);
            FUZZ_CHECK((reinterpret_cast<uintptr_t>(ptr) & uintptr_t{63u}) == 0u);
        }
    }
    ~AlignedBuf() noexcept {
        cheetah_free_aligned(ptr);
    }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0u;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            cheetah_free_aligned(ptr);
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0u;
        }
        return *this;
    }
};

struct PlanGuard {
    CheetahPlan* ptr = nullptr;
    ~PlanGuard() noexcept {
        cheetah_plan_destroy(ptr);
    }
    PlanGuard() = default;
    PlanGuard(const PlanGuard&) = delete;
    PlanGuard& operator=(const PlanGuard&) = delete;
};

uint64_t splitmix64(uint64_t& s) noexcept {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

void fill_pattern(uint8_t* dst, size_t n, uint64_t seed) noexcept {
    uint64_t s = seed;
    size_t i = 0u;
    while (i + 8u <= n) {
        const uint64_t v = splitmix64(s);
        std::memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    if (i < n) {
        const uint64_t v = splitmix64(s);
        std::memcpy(dst + i, &v, n - i);
    }
}

uint32_t next_pow2_u32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < v && p < (1u << 31u)) p <<= 1u;
    return p;
}

std::vector<CheetahCpuIsa> g_supported_isas;

bool init_codec_fuzzer() noexcept {
    // Order with SCALAR first so index 0 is always the canonical scalar reference.
    constexpr std::array<CheetahCpuIsa, 9> kCandidateIsas = {
        CHEETAH_ISA_SCALAR,
        CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_AVX2,
        CHEETAH_ISA_AVX512,
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_NEON,
        CHEETAH_ISA_NEON_SHA3,
        CHEETAH_ISA_SVE2,
    };
    for (CheetahCpuIsa isa : kCandidateIsas) {
        CheetahOptions opts = cheetah_options_default();
        opts.cpu_isa = isa;
        opts.hint_shard_bytes = 64u;
        PlanGuard pg;
        const CheetahResult rc = cheetah_plan_create(4u, 2u, &opts, &pg.ptr);
        if (rc == CHEETAH_SUCCESS) {
            FUZZ_CHECK(pg.ptr != nullptr);
            FUZZ_CHECK(cheetah_plan_isa(pg.ptr) == isa);
            g_supported_isas.push_back(isa);
        } else {
            FUZZ_CHECK(pg.ptr == nullptr);
            FUZZ_CHECK(rc == CHEETAH_PLATFORM_UNSUPPORTED);
        }
    }
    FUZZ_CHECK(!g_supported_isas.empty() && g_supported_isas[0] == CHEETAH_ISA_SCALAR);
    return true;
}

struct CodecCase {
    uint32_t K = 4u;
    uint32_t R = 2u;
    size_t S = 64u;
    CheetahEngine engine = CHEETAH_ENGINE_AUTO;
    bool large_slab = false;
};

CodecCase pick_case(FuzzedDataProvider& fdp) noexcept {
    CodecCase c{};
    // Critical shard sizes stressing 64B [16B x 4] GF32 tails, 128B packets, and >=1024B paths.
    constexpr std::array<size_t, 8> kCriticalSizes = {
        64u, 128u, 192u, 256u, 320u, 512u, 1024u, 4096u
    };

    const uint8_t roll = fdp.ConsumeIntegralInRange<uint8_t>(0u, 99u);
    if (roll < 20u) {
        // Bucket 0: Direct GF8 (RAID-5, RAID-6, normalized Cauchy M>=3 / ALGO-01, and R==0)
        c.K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 40u);
        c.R = fdp.ConsumeIntegralInRange<uint32_t>(0u, 16u);
        c.engine = fdp.ConsumeBool() ? CHEETAH_ENGINE_DIRECT : CHEETAH_ENGINE_AUTO;
        c.S = kCriticalSizes[fdp.ConsumeIntegralInRange<size_t>(0u, kCriticalSizes.size() - 1u)];
    } else if (roll < 32u) {
        // Bucket 1: Direct GF16 (N > 256)
        c.K = fdp.ConsumeIntegralInRange<uint32_t>(255u, 300u);
        c.R = fdp.ConsumeIntegralInRange<uint32_t>(1u, 8u);
        if (c.K + c.R <= 256u) c.K = 257u - c.R;
        c.engine = CHEETAH_ENGINE_DIRECT;
        c.S = kCriticalSizes[fdp.ConsumeIntegralInRange<size_t>(0u, 6u)];  // up to 1024B
    } else if (roll < 52u) {
        // Bucket 2: GF8 LCH HighRate & LowRate (non-spillover)
        c.engine = fdp.ConsumeBool() ? CHEETAH_ENGINE_GF256_LCH : CHEETAH_ENGINE_AUTO;
        if (fdp.ConsumeBool()) {
            // HighRate: R <= K, next_pow2(R) + K <= 256
            c.R = fdp.ConsumeIntegralInRange<uint32_t>(1u, 32u);
            const uint32_t blk = next_pow2_u32(c.R);
            const uint32_t max_k = std::min<uint32_t>(64u, 256u - blk);
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(std::min(c.R, max_k), max_k);
        } else {
            // LowRate: K < R, next_pow2(K) + R <= 256
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 24u);
            const uint32_t blk = next_pow2_u32(c.K);
            const uint32_t max_r = std::min<uint32_t>(64u, 256u - blk);
            c.R = fdp.ConsumeIntegralInRange<uint32_t>(std::min(c.K + 1u, max_r), max_r);
        }
        c.S = kCriticalSizes[fdp.ConsumeIntegralInRange<size_t>(0u, kCriticalSizes.size() - 1u)];
    } else if (roll < 72u) {
        // Bucket 3: GF8 LCH Spillover (HighRate & LowRate, Cauchy & Mini-LCH spillover!)
        c.engine = fdp.ConsumeBool() ? CHEETAH_ENGINE_GF256_LCH : CHEETAH_ENGINE_AUTO;
        if (fdp.ConsumeBool()) {
            // HighRate Spillover: next_pow2(R) + K > 256 and K + R <= 256
            // Requires R not a power of 2 (so next_pow2(R) > R; m=65 triggers Mini-LCH spillover).
            constexpr std::array<uint32_t, 13> kSpillR = {
                3u, 5u, 6u, 7u, 9u, 10u, 12u, 17u, 24u, 36u, 56u, 65u, 100u
            };
            c.R = kSpillR[fdp.ConsumeIntegralInRange<size_t>(0u, kSpillR.size() - 1u)];
            const uint32_t blk = next_pow2_u32(c.R);
            const uint32_t min_k = 256u - blk + 1u;
            const uint32_t max_k = 256u - c.R;
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(min_k, max_k);
        } else {
            // LowRate Spillover: next_pow2(K) + R > 256 and K + R <= 256
            constexpr std::array<uint32_t, 13> kSpillK = {
                3u, 5u, 6u, 7u, 9u, 10u, 12u, 17u, 24u, 36u, 56u, 65u, 100u
            };
            c.K = kSpillK[fdp.ConsumeIntegralInRange<size_t>(0u, kSpillK.size() - 1u)];
            const uint32_t blk = next_pow2_u32(c.K);
            const uint32_t min_r = 256u - blk + 1u;
            const uint32_t max_r = 256u - c.K;
            c.R = fdp.ConsumeIntegralInRange<uint32_t>(min_r, max_r);
        }
        c.S = kCriticalSizes[fdp.ConsumeIntegralInRange<size_t>(0u, 6u)];  // up to 1024B
    } else if (roll < 98u) {
        // Bucket 4: GF16 PhiLCH16 HighRate & LowRate (small N forced + N in [257..400])
        c.engine = fdp.ConsumeBool() ? CHEETAH_ENGINE_PHILCH16 : CHEETAH_ENGINE_AUTO;
        const uint8_t sub = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
        if (sub == 0u) {
            // Small N forced PHILCH16 HighRate
            c.engine = CHEETAH_ENGINE_PHILCH16;
            c.R = fdp.ConsumeIntegralInRange<uint32_t>(1u, 24u);
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(c.R, 64u);
            c.S = kCriticalSizes[fdp.ConsumeIntegralInRange<size_t>(0u, kCriticalSizes.size() - 1u)];
        } else if (sub == 1u) {
            // Small N forced PHILCH16 LowRate
            c.engine = CHEETAH_ENGINE_PHILCH16;
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 20u);
            c.R = fdp.ConsumeIntegralInRange<uint32_t>(c.K + 1u, 64u);
            c.S = kCriticalSizes[fdp.ConsumeIntegralInRange<size_t>(0u, kCriticalSizes.size() - 1u)];
        } else {
            // Medium N > 256 GF16 HighRate or LowRate
            if (fdp.ConsumeBool()) {
                c.K = fdp.ConsumeIntegralInRange<uint32_t>(250u, 360u);
                c.R = fdp.ConsumeIntegralInRange<uint32_t>(3u, 40u);
                if (c.K + c.R <= 256u) c.K = 257u - c.R;
            } else {
                c.K = fdp.ConsumeIntegralInRange<uint32_t>(3u, 24u);
                c.R = fdp.ConsumeIntegralInRange<uint32_t>(257u - c.K, 320u);
            }
            c.S = kCriticalSizes[fdp.ConsumeIntegralInRange<size_t>(0u, 6u)];  // up to 1024B
        }
    } else {
        // Bucket 5 (2%): Large-Domain GF16 Spillover (N = 65536) & GF32 PhiLCH32 (N > 65536)
        c.large_slab = true;
        if (fdp.ConsumeBool()) {
            c.engine = fdp.ConsumeBool() ? CHEETAH_ENGINE_PHILCH16 : CHEETAH_ENGINE_AUTO;
            // GF16 Spillover (N = 65536): HighRate or LowRate
            constexpr std::array<uint32_t, 6> kSpill = {3u, 5u, 6u, 9u, 12u, 17u};
            const uint32_t small_side = kSpill[fdp.ConsumeIntegralInRange<size_t>(0u, kSpill.size() - 1u)];
            if (fdp.ConsumeBool()) {
                c.R = small_side;
                c.K = 65536u - c.R;
            } else {
                c.K = small_side;
                c.R = 65536u - c.K;
            }
            constexpr std::array<size_t, 3> kLargeS = {64u, 128u, 192u};
            c.S = kLargeS[fdp.ConsumeIntegralInRange<size_t>(0u, kLargeS.size() - 1u)];
        } else {
            c.engine = fdp.ConsumeBool() ? CHEETAH_ENGINE_PHILCH32 : CHEETAH_ENGINE_AUTO;
            // GF32 PhiLCH32 (N > 65536): HighRate & LowRate, stressing 64B [16B x 4] tails
            // (S = 64, 192, 320) as well as 128B, 512B, and 1024B paths!
            constexpr std::array<uint32_t, 8> kGf32Small = {1u, 2u, 3u, 4u, 5u, 6u, 8u, 12u};
            const uint32_t small_side =
                kGf32Small[fdp.ConsumeIntegralInRange<size_t>(0u, kGf32Small.size() - 1u)];
            if (fdp.ConsumeBool() || small_side <= 2u) {
                // HighRate GF32 (N = 65537..65548 continuously)
                c.R = small_side;
                c.K = (65537u - c.R) + fdp.ConsumeIntegralInRange<uint32_t>(0u, 11u);
            } else {
                // LowRate GF32 (N = 65537..65540)
                c.K = small_side;
                c.R = 65537u - c.K + fdp.ConsumeIntegralInRange<uint32_t>(0u, 3u);
            }
            constexpr std::array<size_t, 6> kGf32Sizes = {64u, 128u, 192u, 320u, 512u, 1024u};
            // Bias toward fast tail sizes {64, 128, 192, 320} while still sampling 512 & 1024.
            const uint8_t s_sel = fdp.ConsumeIntegralInRange<uint8_t>(0u, 9u);
            c.S = (s_sel < 8u) ? kGf32Sizes[s_sel % 4u] : kGf32Sizes[4u + (s_sel - 8u)];
        }
    }
    return c;
}

// Build an erasure mask (erased_orig[K], erased_rec[R]) with total erasures <= R.
void build_erasure_mask(FuzzedDataProvider& fdp,
                        uint32_t K,
                        uint32_t R,
                        std::vector<uint8_t>& erased_orig,
                        std::vector<uint8_t>& erased_rec) noexcept {
    erased_orig.assign(K, 0u);
    erased_rec.assign(R, 0u);
    if (R == 0u) return;

    const uint32_t cap_orig = std::min(K, R);
    const uint8_t pat = fdp.ConsumeIntegralInRange<uint8_t>(0u, 6u);
    uint32_t rem = R;

    switch (pat) {
        case 0:
            // Zero erasures (no-op fastpath)
            break;
        case 1:
            // Single original erasure (e=1 pure-XOR / ALGO-01 / ALGO-02 cropped fastpath)
            erased_orig[fdp.ConsumeIntegralInRange<uint32_t>(0u, K - 1u)] = 1u;
            break;
        case 2: {
            // Two original erasures (e=2 1-MAC / RAID-6 / ALGO-01)
            const uint32_t cnt = std::min<uint32_t>(2u, cap_orig);
            for (uint32_t t = 0u; t < cnt; ++t) {
                const uint32_t idx = fdp.ConsumeIntegralInRange<uint32_t>(0u, K - 1u);
                if (!erased_orig[idx]) erased_orig[idx] = 1u;
            }
            break;
        }
        case 3: {
            // Non-prefix v != 0 parity erasures: erase parity 0..v-1 + data shards!
            const uint32_t max_v = (R > 1u) ? std::min<uint32_t>(R - 1u, 16u) : 0u;
            const uint32_t v = (max_v > 0u) ? fdp.ConsumeIntegralInRange<uint32_t>(1u, max_v) : 0u;
            for (uint32_t r = 0u; r < v; ++r) {
                erased_rec[r] = 1u;
            }
            rem = R - v;
            const uint32_t max_d = std::min<uint32_t>({K, rem, 24u});
            const uint32_t d_cnt = (max_d > 0u) ? fdp.ConsumeIntegralInRange<uint32_t>(1u, max_d) : 0u;
            for (uint32_t t = 0u; t < d_cnt; ++t) {
                const uint32_t idx = fdp.ConsumeIntegralInRange<uint32_t>(0u, K - 1u);
                if (!erased_orig[idx]) {
                    erased_orig[idx] = 1u;
                    --rem;
                }
            }
            break;
        }
        case 4: {
            // Tail / spillover-focused erasures (hits Block-0 spillover indices directly!)
            const uint32_t d_cnt = std::min<uint32_t>(
                {K, R, fdp.ConsumeIntegralInRange<uint32_t>(1u, std::min<uint32_t>(R, 12u))});
            for (uint32_t t = 0u; t < d_cnt && rem > 0u; ++t) {
                const uint32_t idx = K - 1u - (t % K);
                if (!erased_orig[idx]) {
                    erased_orig[idx] = 1u;
                    --rem;
                }
            }
            if (rem > 0u) {
                // Also drop a parity shard (possibly index 0 or tail parity R-1)
                const uint32_t r = fdp.ConsumeBool() ? 0u : (R - 1u);
                erased_rec[r] = 1u;
            }
            break;
        }
        case 5: {
            // Parity-only erasures (1..min(R, 16))
            const uint32_t p_cnt = fdp.ConsumeIntegralInRange<uint32_t>(1u, std::min<uint32_t>(R, 16u));
            for (uint32_t t = 0u; t < p_cnt; ++t) {
                const uint32_t r = fdp.ConsumeIntegralInRange<uint32_t>(0u, R - 1u);
                erased_rec[r] = 1u;
            }
            break;
        }
        case 6:
        default: {
            // General scattered mixed data + parity erasures up to min(R, 32) or full R (for small R)
            const uint32_t cap = (R <= 32u) ? R : 32u;
            const uint32_t total = fdp.ConsumeIntegralInRange<uint32_t>(1u, cap);
            for (uint32_t t = 0u; t < total && rem > 0u; ++t) {
                if (fdp.ConsumeBool()) {
                    const uint32_t idx = fdp.ConsumeIntegralInRange<uint32_t>(0u, K - 1u);
                    if (!erased_orig[idx]) {
                        erased_orig[idx] = 1u;
                        --rem;
                    }
                } else {
                    const uint32_t r = fdp.ConsumeIntegralInRange<uint32_t>(0u, R - 1u);
                    if (!erased_rec[r]) {
                        erased_rec[r] = 1u;
                        --rem;
                    }
                }
            }
            break;
        }
    }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    static const bool s_initialized = init_codec_fuzzer();
    FUZZ_CHECK(s_initialized);

    FuzzedDataProvider fdp(data, size);
    const CodecCase tc = pick_case(fdp);
    const uint32_t K = tc.K;
    const uint32_t R = tc.R;
    const size_t S = tc.S;

    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();
    const bool decode_all = fdp.ConsumeBool();
    const bool also_test_mt = (!tc.large_slab) && (fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u) == 0u);
    const uint32_t mt_threads = also_test_mt ? fdp.ConsumeIntegralInRange<uint32_t>(2u, 4u) : 1u;

    std::vector<uint8_t> erased_orig;
    std::vector<uint8_t> erased_rec;
    build_erasure_mask(fdp, K, R, erased_orig, erased_rec);

    // Allocate original data shards:
    //  - Small/medium N (<= 512): individual 64B-aligned allocations for tight ASan redzones.
    //  - Large N (> 512, GF16 Spillover / GF32): single contiguous 64B-aligned slab for speed.
    std::vector<AlignedBuf> orig_ind;
    AlignedBuf orig_slab;
    std::vector<const void*> orig_ptrs(K, nullptr);
    if (!tc.large_slab) {
        orig_ind.reserve(K);
        for (uint32_t i = 0u; i < K; ++i) {
            orig_ind.emplace_back(S);
            fill_pattern(orig_ind.back().ptr, S, seed + static_cast<uint64_t>(i) * 0x9E37u);
            orig_ptrs[i] = orig_ind.back().ptr;
        }
    } else {
        orig_slab = AlignedBuf(static_cast<size_t>(K) * S);
        fill_pattern(orig_slab.ptr, orig_slab.bytes, seed);
        for (uint32_t i = 0u; i < K; ++i) {
            orig_ptrs[i] = orig_slab.ptr + static_cast<size_t>(i) * S;
        }
    }

    // Allocate parity reference buffer + candidate parity buffer.
    std::vector<AlignedBuf> ref_rec_ind;
    std::vector<AlignedBuf> cur_rec_ind;
    AlignedBuf ref_rec_slab;
    AlignedBuf cur_rec_slab;
    std::vector<void*> ref_rec_m(R, nullptr);
    std::vector<const void*> ref_rec_c(R, nullptr);
    std::vector<void*> cur_rec_m(R, nullptr);
    std::vector<const void*> cur_rec_c(R, nullptr);

    if (R > 0u) {
        if (!tc.large_slab) {
            ref_rec_ind.reserve(R);
            cur_rec_ind.reserve(R);
            for (uint32_t r = 0u; r < R; ++r) {
                ref_rec_ind.emplace_back(S);
                cur_rec_ind.emplace_back(S);
                std::memset(ref_rec_ind.back().ptr, 0xA5, S);
                ref_rec_m[r] = ref_rec_ind.back().ptr;
                ref_rec_c[r] = ref_rec_ind.back().ptr;
                cur_rec_m[r] = cur_rec_ind.back().ptr;
                cur_rec_c[r] = cur_rec_ind.back().ptr;
            }
        } else {
            ref_rec_slab = AlignedBuf(static_cast<size_t>(R) * S);
            cur_rec_slab = AlignedBuf(static_cast<size_t>(R) * S);
            std::memset(ref_rec_slab.ptr, 0xA5, ref_rec_slab.bytes);
            for (uint32_t r = 0u; r < R; ++r) {
                ref_rec_m[r] = ref_rec_slab.ptr + static_cast<size_t>(r) * S;
                ref_rec_c[r] = ref_rec_m[r];
                cur_rec_m[r] = cur_rec_slab.ptr + static_cast<size_t>(r) * S;
                cur_rec_c[r] = cur_rec_m[r];
            }
        }
    }

    // Build list of (isa, threads) configurations to cross-check against SCALAR 1T.
    struct RunCfg {
        CheetahCpuIsa isa;
        uint32_t threads;
    };
    std::vector<RunCfg> runs;
    // Test EVERY supported host ISA (Scalar, SSSE3, AVX2, AVX512, AVX2_GFNI, AVX512_GFNI, NEON)
    // across all shapes including GF32 S in {64, 128, 192, 320, 512, 1024}!
    for (CheetahCpuIsa isa : g_supported_isas) {
        runs.push_back({isa, 1u});
    }
    if (also_test_mt && !g_supported_isas.empty()) {
        runs.push_back({g_supported_isas.back(), mt_threads});
    }

    // Pre-build erased input views and recovery destination buffers.
    std::vector<const void*> dec_orig(K, nullptr);
    std::vector<AlignedBuf> out_orig_bufs;
    std::vector<void*> out_orig_ptrs(K, nullptr);
    std::vector<uint32_t> erased_orig_indices;
    for (uint32_t i = 0u; i < K; ++i) {
        if (!erased_orig[i]) {
            dec_orig[i] = orig_ptrs[i];
        } else {
            erased_orig_indices.push_back(i);
            out_orig_bufs.emplace_back(S);
            out_orig_ptrs[i] = out_orig_bufs.back().ptr;
        }
    }

    std::vector<AlignedBuf> out_rec_bufs;
    std::vector<void*> out_rec_ptrs(R, nullptr);
    std::vector<uint32_t> erased_rec_indices;
    for (uint32_t r = 0u; r < R; ++r) {
        if (erased_rec[r]) {
            erased_rec_indices.push_back(r);
            if (decode_all) {
                out_rec_bufs.emplace_back(S);
                out_rec_ptrs[r] = out_rec_bufs.back().ptr;
            }
        }
    }

    CheetahEngine resolved_engine = CHEETAH_ENGINE_AUTO;
    AlignedBuf ws;

    for (size_t run_idx = 0u; run_idx < runs.size(); ++run_idx) {
        const RunCfg cfg = runs[run_idx];
        CheetahOptions opts = cheetah_options_default();
        opts.engine = tc.engine;
        opts.cpu_isa = cfg.isa;
        opts.num_threads = cfg.threads;
        opts.hint_shard_bytes = (S <= 0xFFFFFFFFu) ? static_cast<uint32_t>(S) : 0u;

        PlanGuard pg;
        const CheetahResult crc = cheetah_plan_create(K, R, &opts, &pg.ptr);
        FUZZ_CHECK(crc == CHEETAH_SUCCESS && pg.ptr != nullptr);
        const CheetahPlan* plan = pg.ptr;
        FUZZ_CHECK(cheetah_plan_isa(plan) == cfg.isa);

        const CheetahEngine eng = cheetah_plan_engine(plan);
        if (run_idx == 0u) {
            resolved_engine = eng;
        } else {
            // Within-engine contract: resolved engine MUST be identical across all ISAs & threads!
            FUZZ_CHECK(eng == resolved_engine);
        }

        size_t enc_ws = 0u, ver_ws = 0u, rec_ws = 0u;
        FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ENCODE, 0u, &enc_ws) == CHEETAH_SUCCESS);
        FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_VERIFY, 0u, &ver_ws) ==
                   ((R == 0u) ? CHEETAH_UNSUPPORTED : CHEETAH_SUCCESS));
        FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_RECOVER, 0u, &rec_ws) == CHEETAH_SUCCESS);
        const size_t need_ws = std::max({enc_ws, ver_ws, rec_ws});
        if (need_ws > ws.bytes) {
            ws = AlignedBuf(need_ws);
        }

        void* const* dst_rec_m = (R == 0u) ? nullptr : ((run_idx == 0u) ? ref_rec_m.data() : cur_rec_m.data());
        const void* const* dst_rec_c = (R == 0u) ? nullptr : ((run_idx == 0u) ? ref_rec_c.data() : cur_rec_c.data());

        if (run_idx > 0u && R > 0u) {
            if (!tc.large_slab) {
                for (uint32_t r = 0u; r < R; ++r) {
                    std::memset(cur_rec_m[r], 0x5A, S);
                }
            } else {
                std::memset(cur_rec_slab.ptr, 0x5A, cur_rec_slab.bytes);
            }
        }

        // 1. Encode and assert BIT-FOR-BIT identical parity across ALL host ISAs!
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_ptrs.data(), dst_rec_m,
                                       ws.ptr, enc_ws) == CHEETAH_SUCCESS);

        if (run_idx > 0u && R > 0u) {
            for (uint32_t r = 0u; r < R; ++r) {
                FUZZ_CHECK(std::memcmp(cur_rec_c[r], ref_rec_c[r], S) == 0);
            }
        }

        // 2. Verify intact stripe across every ISA
        if (R > 0u) {
            uint8_t valid = 0u;
            FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_ptrs.data(), dst_rec_c,
                                           &valid, ws.ptr, ver_ws) == CHEETAH_SUCCESS);
            FUZZ_CHECK(valid == 1u);
        }

        // 3. Poison recovery destination buffers & recover
        for (AlignedBuf& b : out_orig_bufs) {
            std::memset(b.ptr, 0x6B, S);
        }
        for (AlignedBuf& b : out_rec_bufs) {
            std::memset(b.ptr, 0xB6, S);
        }

        std::vector<void*> rec_shards(K + R, nullptr);
        std::vector<uint8_t> rec_erased(K + R, 0u);
        for (uint32_t i = 0u; i < K; ++i) {
            if (!erased_orig[i]) {
                rec_shards[i] = const_cast<void*>(orig_ptrs[i]);
            } else {
                rec_shards[i] = out_orig_ptrs[i];
                rec_erased[i] = 1u;
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (!erased_rec[r]) {
                rec_shards[K + r] = const_cast<void*>(dst_rec_c[r]);
            } else {
                rec_shards[K + r] = decode_all ? out_rec_ptrs[r] : nullptr;
                rec_erased[K + r] = 1u;
            }
        }

        const uint32_t rflags = decode_all ? CHEETAH_RECOVER_ALL : CHEETAH_RECOVER_DATA_ONLY;
        FUZZ_CHECK(cheetah_plan_recover(plan, S, rec_shards.data(), rec_erased.data(),
                                        rflags, ws.ptr, rec_ws) == CHEETAH_SUCCESS);

        // 4. Assert BIT-FOR-BIT exact decoded recovery across ALL host ISAs!
        for (uint32_t idx : erased_orig_indices) {
            FUZZ_CHECK(std::memcmp(out_orig_ptrs[idx], orig_ptrs[idx], S) == 0);
        }
        if (decode_all) {
            for (uint32_t r : erased_rec_indices) {
                FUZZ_CHECK(std::memcmp(out_rec_ptrs[r], ref_rec_c[r], S) == 0);
            }
        }
    }

    return 0;
}
