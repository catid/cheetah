// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Exhaustive C ABI fuzzer exercising ALL 38/38 exported
// cheetah_* functions in include/cheetah.h (33 CHEETAH_1.0 + 5 CHEETAH_1.1)
// under hostile and valid inputs:
//   1. cheetah_init                      20. cheetah_plan_isa
//   2. cheetah_is_supported              21. cheetah_plan_engine_detail
//   3. cheetah_detected_isa              22. cheetah_plan_original_count
//   4. cheetah_options_default           23. cheetah_plan_recovery_count
//   5. cheetah_result_string             24. cheetah_plan_num_threads
//   6. cheetah_engine_name               25. cheetah_plan_workspace_bytes
//   7. cheetah_isa_name                  26. cheetah_plan_encode
//   8. cheetah_alignment                 27. cheetah_plan_decode
//   9. cheetah_granularity               28. cheetah_plan_decode_ex
//  10. cheetah_alloc_aligned             29. cheetah_plan_verify_workspace_bytes
//  11. cheetah_free_aligned              30. cheetah_plan_verify
//  12. cheetah_encode_work_count         31. cheetah_plan_correct_workspace_bytes
//  13. cheetah_decode_work_count         32. cheetah_plan_locate
//  14. cheetah_workspace_bytes           33. cheetah_plan_correct
//  15. cheetah_encode                    34. cheetah_plan_granularity
//  16. cheetah_decode                    35. cheetah_plan_update_workspace_bytes
//  17. cheetah_plan_create               36. cheetah_plan_update_parity
//  18. cheetah_plan_destroy              37. cheetah_plan_update_parity_delta
//  19. cheetah_plan_engine               38. cheetah_plan_update_parity_batch

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <system_error>
#include <thread>
#include <vector>

#include "cheetah.h"

// Fixed-width ABI layout checks (mirrors include/cheetah.h & C11 -fshort-enums contract).
static_assert(sizeof(CheetahResult) == 4u, "CheetahResult must be 4 bytes");
static_assert(sizeof(CheetahEngine) == 4u, "CheetahEngine must be 4 bytes");
static_assert(sizeof(CheetahCpuIsa) == 4u, "CheetahCpuIsa must be 4 bytes");
static_assert(sizeof(CheetahOptions) == 20u, "CheetahOptions must be 20 bytes");
static_assert(offsetof(CheetahOptions, struct_size) == 0u, "struct_size offset");
static_assert(offsetof(CheetahOptions, engine) == 4u, "engine offset");
static_assert(offsetof(CheetahOptions, num_threads) == 8u, "num_threads offset");
static_assert(offsetof(CheetahOptions, flags) == 12u, "flags offset");
static_assert(offsetof(CheetahOptions, cpu_isa) == 16u, "cpu_isa offset");
static_assert(sizeof(CheetahErrorReport) == (sizeof(void*) == 4u ? 24u : 32u),
              "CheetahErrorReport ABI size mismatch");
static_assert(static_cast<uint32_t>(CHEETAH_ISA_AVX512) == 7u, "CHEETAH_ISA_AVX512 == 7");
static_assert(sizeof(CheetahUpdateKind) == 4u, "CheetahUpdateKind must be 4 bytes");
static_assert(offsetof(CheetahParityUpdate, struct_size) == 0u, "CheetahParityUpdate::struct_size offset");

namespace {

[[noreturn]] void fuzz_fail(const char* expr, int line) noexcept {
    std::fprintf(stderr, "fuzz_cheetah_c_api invariant violation at line %d: %s\n", line, expr);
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

std::vector<CheetahCpuIsa> g_supported_isas;

bool run_preinit_and_init() noexcept {
    // Exercise pre-init invariants once before cheetah_init() flips the global atomic.
    FUZZ_CHECK(cheetah_is_supported() == 1);
    const CheetahCpuIsa det = cheetah_detected_isa();
    FUZZ_CHECK(det != CHEETAH_ISA_AUTO);
    FUZZ_CHECK(cheetah_alignment() == CHEETAH_ALIGNMENT);
    FUZZ_CHECK(cheetah_granularity() == CHEETAH_GRANULARITY);
    FUZZ_CHECK(cheetah_workspace_bytes(4u, 2u, 64u, nullptr) == 0u);

    CheetahPlan* pre_plan = reinterpret_cast<CheetahPlan*>(uintptr_t{0x1234u});
    FUZZ_CHECK(cheetah_plan_create(4u, 2u, 64u, nullptr, &pre_plan) == CHEETAH_NOT_INITIALIZED);
    FUZZ_CHECK(pre_plan == nullptr);
    FUZZ_CHECK(cheetah_encode(64u, 4u, 2u, nullptr, nullptr, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
    FUZZ_CHECK(cheetah_decode(64u, 4u, 2u, nullptr, nullptr, nullptr, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
    FUZZ_CHECK(cheetah_plan_encode(nullptr, 64u, nullptr, nullptr, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
    FUZZ_CHECK(cheetah_plan_decode(nullptr, 64u, nullptr, nullptr, nullptr, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
    FUZZ_CHECK(cheetah_plan_decode_ex(nullptr, 64u, nullptr, nullptr, nullptr, nullptr, 0u, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
    FUZZ_CHECK(cheetah_plan_verify(nullptr, 64u, nullptr, nullptr, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
    FUZZ_CHECK(cheetah_plan_locate(nullptr, 64u, nullptr, nullptr, nullptr, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
    FUZZ_CHECK(cheetah_plan_correct(nullptr, 64u, nullptr, nullptr, nullptr, nullptr, 0u, nullptr, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
    FUZZ_CHECK(cheetah_plan_update_parity(nullptr, 64u, 0u, nullptr, nullptr, nullptr, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
    FUZZ_CHECK(cheetah_plan_update_parity_delta(nullptr, 64u, 0u, nullptr, nullptr, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
    FUZZ_CHECK(cheetah_plan_update_parity_batch(nullptr, 64u, 0u, nullptr, nullptr, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);

    FUZZ_CHECK(cheetah_init() == CHEETAH_SUCCESS);

    // Probe all supported ISAs on this host (including CHEETAH_ISA_AVX512 = 7 when available).
    constexpr std::array<CheetahCpuIsa, 7> kCandidateIsas = {
        CHEETAH_ISA_SCALAR,
        CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_AVX2,
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_NEON,
        CHEETAH_ISA_AVX512,
        CHEETAH_ISA_AVX512_GFNI,
    };
    for (CheetahCpuIsa isa : kCandidateIsas) {
        CheetahOptions opts = cheetah_options_default();
        opts.cpu_isa = isa;
        PlanGuard pg;
        const CheetahResult rc = cheetah_plan_create(4u, 2u, 64u, &opts, &pg.ptr);
        if (rc == CHEETAH_SUCCESS) {
            FUZZ_CHECK(pg.ptr != nullptr);
            FUZZ_CHECK(cheetah_plan_isa(pg.ptr) == isa);
            g_supported_isas.push_back(isa);
        } else {
            FUZZ_CHECK(pg.ptr == nullptr);
            FUZZ_CHECK(rc == CHEETAH_PLATFORM_UNSUPPORTED);
        }
    }
    FUZZ_CHECK(!g_supported_isas.empty());
    FUZZ_CHECK(std::find(g_supported_isas.begin(), g_supported_isas.end(), CHEETAH_ISA_SCALAR) !=
               g_supported_isas.end());
    return true;
}

bool is_supported_isa(CheetahCpuIsa isa) noexcept {
    if (isa == CHEETAH_ISA_AUTO) return true;
    return std::find(g_supported_isas.begin(), g_supported_isas.end(), isa) !=
           g_supported_isas.end();
}

// ----------------------------------------------------------------------------
// 1. Metadata, Stringizers, Allocator Edges, Work Counts, Null-Plan Getters
// ----------------------------------------------------------------------------
void fuzz_metadata_and_hostile_create(FuzzedDataProvider& fdp) noexcept {
    // Idempotent init & static helpers
    FUZZ_CHECK(cheetah_init() == CHEETAH_SUCCESS);
    FUZZ_CHECK(cheetah_is_supported() == 1);
    const CheetahCpuIsa det = cheetah_detected_isa();
    FUZZ_CHECK(det != CHEETAH_ISA_AUTO);
    FUZZ_CHECK(is_supported_isa(det));
    FUZZ_CHECK(cheetah_alignment() == 64u);
    FUZZ_CHECK(cheetah_granularity() == 64u);

    const CheetahOptions def = cheetah_options_default();
    FUZZ_CHECK(def.struct_size == sizeof(CheetahOptions));
    FUZZ_CHECK(def.engine == CHEETAH_ENGINE_AUTO);
    FUZZ_CHECK(def.num_threads == 1u);
    FUZZ_CHECK(def.flags == 0u);
    FUZZ_CHECK(def.cpu_isa == CHEETAH_ISA_AUTO);

    // Stringizers under arbitrary & out-of-range raw enum values (incl. CHEETAH_ISA_AVX512 = 7)
    const int32_t raw_res = fdp.ConsumeBool()
                                ? fdp.ConsumeIntegralInRange<int32_t>(-20, 4)
                                : fdp.ConsumeIntegral<int32_t>();
    const uint32_t raw_eng = fdp.ConsumeBool()
                                 ? fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u)
                                 : fdp.ConsumeIntegral<uint32_t>();
    const uint32_t raw_isa = fdp.ConsumeBool()
                                 ? fdp.ConsumeIntegralInRange<uint32_t>(0u, 12u)
                                 : fdp.ConsumeIntegral<uint32_t>();
    const char* rs = cheetah_result_string(static_cast<CheetahResult>(raw_res));
    const char* es = cheetah_engine_name(static_cast<CheetahEngine>(raw_eng));
    const char* is = cheetah_isa_name(static_cast<CheetahCpuIsa>(raw_isa));
    const char* is7 = cheetah_isa_name(CHEETAH_ISA_AVX512);
    FUZZ_CHECK(rs != nullptr && rs[0] != '\0');
    FUZZ_CHECK(es != nullptr && es[0] != '\0');
    FUZZ_CHECK(is != nullptr && is[0] != '\0');
    FUZZ_CHECK(is7 != nullptr && is7[0] != '\0');

    // Allocator edge cases: 0, near-SIZE_MAX overflow, small random sizes, free(NULL)
    FUZZ_CHECK(cheetah_alloc_aligned(0u) == nullptr);
    FUZZ_CHECK(cheetah_alloc_aligned(std::numeric_limits<size_t>::max()) == nullptr);
    FUZZ_CHECK(cheetah_alloc_aligned(std::numeric_limits<size_t>::max() - 62u) == nullptr);
    cheetah_free_aligned(nullptr);
    const size_t alloc_sz = fdp.ConsumeIntegralInRange<size_t>(1u, 4096u);
    void* mem = cheetah_alloc_aligned(alloc_sz);
    FUZZ_CHECK(mem != nullptr);
    FUZZ_CHECK((reinterpret_cast<uintptr_t>(mem) & uintptr_t{63u}) == 0u);
    std::memset(mem, 0x5A, alloc_sz);
    cheetah_free_aligned(mem);

    // Work count functions under hostile/overflowing K, R
    const uint32_t wk_k = fdp.ConsumeIntegral<uint32_t>();
    const uint32_t wk_r = fdp.ConsumeIntegral<uint32_t>();
    const uint32_t enc_wc = cheetah_encode_work_count(wk_k, wk_r);
    const uint32_t dec_wc = cheetah_decode_work_count(wk_k, wk_r);
    const uint64_t wk_tot = static_cast<uint64_t>(wk_k) + static_cast<uint64_t>(wk_r);
    if (wk_k == 0u || wk_r == 0u || wk_tot > CHEETAH_MAX_SHARDS) {
        FUZZ_CHECK(enc_wc == 0u);
        FUZZ_CHECK(dec_wc == 0u);
    } else {
        FUZZ_CHECK(enc_wc > 0u);
        FUZZ_CHECK(dec_wc > 0u);
    }

    // Null-plan getters & destroy(NULL)
    cheetah_plan_destroy(nullptr);
    FUZZ_CHECK(cheetah_plan_engine(nullptr) == CHEETAH_ENGINE_AUTO);
    FUZZ_CHECK(cheetah_plan_isa(nullptr) == CHEETAH_ISA_AUTO);
    const char* det_null = cheetah_plan_engine_detail(nullptr);
    FUZZ_CHECK(det_null != nullptr && det_null[0] != '\0');
    FUZZ_CHECK(cheetah_plan_original_count(nullptr) == 0u);
    FUZZ_CHECK(cheetah_plan_recovery_count(nullptr) == 0u);
    FUZZ_CHECK(cheetah_plan_num_threads(nullptr) == 0u);
    FUZZ_CHECK(cheetah_plan_workspace_bytes(nullptr, 64u) == 0u);
    FUZZ_CHECK(cheetah_plan_verify_workspace_bytes(nullptr, 64u) == 0u);
    FUZZ_CHECK(cheetah_plan_correct_workspace_bytes(nullptr, 64u) == 0u);
    FUZZ_CHECK(cheetah_plan_granularity(nullptr) == 0u);
    FUZZ_CHECK(cheetah_plan_update_workspace_bytes(nullptr, 64u, 1u) == 0u);

    // Hostile cheetah_plan_create & cheetah_workspace_bytes
    FUZZ_CHECK(cheetah_plan_create(4u, 2u, 64u, nullptr, nullptr) == CHEETAH_INVALID_ARGUMENT);

    // Hostile counts (0, overflow, > MAX_SHARDS)
    const std::array<std::pair<uint32_t, uint32_t>, 6> bad_counts = {{
        {0u, 0u},
        {0u, 4u},
        {CHEETAH_MAX_SHARDS + 1u, 0u},
        {CHEETAH_MAX_SHARDS, 1u},
        {0xFFFFFFFFu, 1u},
        {0x80000001u, 0x80000001u},
    }};
    const auto [bk, br] = bad_counts[fdp.ConsumeIntegralInRange<size_t>(0u, bad_counts.size() - 1u)];
    {
        CheetahPlan* p = reinterpret_cast<CheetahPlan*>(uintptr_t{0x100u});
        FUZZ_CHECK(cheetah_plan_create(bk, br, 64u, nullptr, &p) == CHEETAH_INVALID_COUNTS);
        FUZZ_CHECK(p == nullptr);
        FUZZ_CHECK(cheetah_workspace_bytes(bk, br, 64u, nullptr) == 0u);
        FUZZ_CHECK(cheetah_encode(64u, bk, br, nullptr, nullptr, nullptr, 0u) == CHEETAH_INVALID_COUNTS);
        FUZZ_CHECK(cheetah_decode(64u, bk, br, nullptr, nullptr, nullptr, nullptr, 0u) == CHEETAH_INVALID_COUNTS);
    }

    // Hostile buffer_bytes:
    //  (1) Universal invalid sizes (0 and > SIZE_MAX / 4) rejected across all fields incl. gran == 1
    //  (2) Non-multiple of field symbol granularity rejected on GF(2^16) (gran == 2) & GF(2^32) (gran == 4)
    constexpr size_t kMaxBuf = std::numeric_limits<size_t>::max() / size_t{4u};
    const std::array<size_t, 4> bad_sizes = {
        0u,
        kMaxBuf + 1u,
        (kMaxBuf & ~size_t{63u}) + 64u,
        std::numeric_limits<size_t>::max(),
    };
    const size_t bs = bad_sizes[fdp.ConsumeIntegralInRange<size_t>(0u, bad_sizes.size() - 1u)];
    {
        PlanGuard pg;
        FUZZ_CHECK(cheetah_plan_create(4u, 2u, bs, nullptr, &pg.ptr) == CHEETAH_INVALID_SIZE);
        FUZZ_CHECK(pg.ptr == nullptr);
        FUZZ_CHECK(cheetah_workspace_bytes(4u, 2u, bs, nullptr) == 0u);
        FUZZ_CHECK(cheetah_encode(bs, 4u, 2u, nullptr, nullptr, nullptr, 0u) == CHEETAH_INVALID_SIZE);
        FUZZ_CHECK(cheetah_decode(bs, 4u, 2u, nullptr, nullptr, nullptr, nullptr, 0u) == CHEETAH_INVALID_SIZE);
    }
    {
        const std::array<size_t, 4> odd16_sizes = {1u, 33u, 63u, 923u};
        const size_t os16 = odd16_sizes[fdp.ConsumeIntegralInRange<size_t>(0u, odd16_sizes.size() - 1u)];
        PlanGuard pg16;
        FUZZ_CHECK(cheetah_plan_create(300u, 4u, os16, nullptr, &pg16.ptr) == CHEETAH_INVALID_SIZE);
        FUZZ_CHECK(pg16.ptr == nullptr);
        FUZZ_CHECK(cheetah_workspace_bytes(300u, 4u, os16, nullptr) == 0u);
    }

    // Hostile CheetahOptions (bad struct_size, bad flags, out-of-range engine/ISA, domain violations)
    {
        CheetahOptions bad_opts = cheetah_options_default();
        const uint8_t kind = fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u);
        uint32_t k = 4u, r = 2u;
        CheetahResult expected_rc = CHEETAH_INVALID_ARGUMENT;
        switch (kind) {
            case 0: bad_opts.struct_size = 0u; break;
            case 1: bad_opts.struct_size = static_cast<uint32_t>(sizeof(CheetahOptions)) + 4u; break;
            case 2: bad_opts.flags = fdp.ConsumeIntegralInRange<uint32_t>(1u, 0xFFFFFFFFu); break;
            case 3:
                bad_opts.engine = static_cast<CheetahEngine>(
                    fdp.ConsumeIntegralInRange<uint32_t>(4u, 0xFFFFFFFFu));
                break;
            case 4:
                bad_opts.cpu_isa = static_cast<CheetahCpuIsa>(
                    fdp.ConsumeIntegralInRange<uint32_t>(8u, 0xFFFFFFFFu));
                break;
            case 5:
                bad_opts.engine = CHEETAH_ENGINE_GF256_LCH;
                k = 200u; r = 57u;  // N = 257 > 256
                expected_rc = CHEETAH_UNSUPPORTED;
                break;
            case 6:
                bad_opts.engine = CHEETAH_ENGINE_DIRECT;
                k = 65536u; r = 1u;  // N = 65537 > 65536
                expected_rc = CHEETAH_UNSUPPORTED;
                break;
            case 7:
                // Probe explicitly unavailable ISA (e.g. NEON on x86-64, or AVX512 if unsupported)
                bad_opts.cpu_isa = CHEETAH_ISA_NEON;
                if (is_supported_isa(CHEETAH_ISA_NEON)) {
                    bad_opts.cpu_isa = CHEETAH_ISA_AVX512_GFNI;
                }
                if (!is_supported_isa(bad_opts.cpu_isa)) {
                    expected_rc = CHEETAH_PLATFORM_UNSUPPORTED;
                } else {
                    bad_opts.flags = 1u;
                    expected_rc = CHEETAH_INVALID_ARGUMENT;
                }
                break;
        }
        PlanGuard pg;
        const CheetahResult rc = cheetah_plan_create(k, r, 64u, &bad_opts, &pg.ptr);
        FUZZ_CHECK(rc == expected_rc);
        FUZZ_CHECK(pg.ptr == nullptr);
        FUZZ_CHECK(cheetah_workspace_bytes(k, r, 64u, &bad_opts) == 0u);
    }

    // Explicitly probe CHEETAH_ISA_AVX512 = 7 after filling struct bytes with non-zero
    // sentinel 0xA5 before assigning the 5 public fields (verifies padding-byte immunity).
    {
        CheetahOptions opts7;
        std::memset(&opts7, 0xA5, sizeof(opts7));
        opts7.struct_size = static_cast<uint32_t>(sizeof(CheetahOptions));
        opts7.engine = CHEETAH_ENGINE_AUTO;
        opts7.num_threads = 1u;
        opts7.flags = 0u;
        opts7.cpu_isa = CHEETAH_ISA_AVX512;
        PlanGuard pg;
        const CheetahResult rc = cheetah_plan_create(4u, 2u, 64u, &opts7, &pg.ptr);
        if (is_supported_isa(CHEETAH_ISA_AVX512)) {
            FUZZ_CHECK(rc == CHEETAH_SUCCESS && pg.ptr != nullptr);
            FUZZ_CHECK(cheetah_plan_isa(pg.ptr) == CHEETAH_ISA_AVX512);
        } else {
            FUZZ_CHECK(rc == CHEETAH_PLATFORM_UNSUPPORTED);
            FUZZ_CHECK(pg.ptr == nullptr);
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Hostile Spans, Misalignment, Aliasing, Bad Flags/Reports on a Live Plan
// ----------------------------------------------------------------------------
void fuzz_hostile_plan_ops(FuzzedDataProvider& fdp) noexcept {
    const uint32_t K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 16u);
    const uint32_t R = fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u);

    CheetahOptions opts = cheetah_options_default();
    opts.engine = static_cast<CheetahEngine>(fdp.ConsumeIntegralInRange<uint32_t>(0u, 3u));
    opts.cpu_isa = g_supported_isas[fdp.ConsumeIntegralInRange<size_t>(0u, g_supported_isas.size() - 1u)];
    opts.num_threads = fdp.ConsumeIntegralInRange<uint32_t>(0u, 2u);

    PlanGuard pg;
    const CheetahResult crc = cheetah_plan_create(K, R, 64u, &opts, &pg.ptr);
    FUZZ_CHECK(crc == CHEETAH_SUCCESS && pg.ptr != nullptr);

    const CheetahPlan* plan = pg.ptr;
    const size_t gran = cheetah_plan_granularity(plan);
    FUZZ_CHECK(gran == 1u || gran == 2u || gran == 4u);
    const std::array<size_t, 9> kSizes = {
        gran, 3u * gran, 17u * gran, 63u * gran, 64u, 65u * gran, 128u, 192u, 512u
    };
    const size_t S = kSizes[fdp.ConsumeIntegralInRange<size_t>(0u, kSizes.size() - 1u)];

    FUZZ_CHECK(cheetah_plan_original_count(plan) == K);
    FUZZ_CHECK(cheetah_plan_recovery_count(plan) == R);
    FUZZ_CHECK(cheetah_plan_num_threads(plan) >= 1u);
    FUZZ_CHECK(cheetah_plan_engine(plan) != CHEETAH_ENGINE_AUTO);
    FUZZ_CHECK(cheetah_plan_isa(plan) == opts.cpu_isa);
    const char* detail = cheetah_plan_engine_detail(plan);
    FUZZ_CHECK(detail != nullptr && detail[0] != '\0');

    // Invalid buffer_bytes on workspace sizing helpers -> 0
    constexpr size_t kOverMaxBuf = std::numeric_limits<size_t>::max() / size_t{4u} + 1u;
    FUZZ_CHECK(cheetah_plan_workspace_bytes(plan, 0u) == 0u);
    FUZZ_CHECK(cheetah_plan_workspace_bytes(plan, kOverMaxBuf) == 0u);
    FUZZ_CHECK(cheetah_plan_verify_workspace_bytes(plan, 0u) == 0u);
    FUZZ_CHECK(cheetah_plan_verify_workspace_bytes(plan, kOverMaxBuf) == 0u);
    FUZZ_CHECK(cheetah_plan_correct_workspace_bytes(plan, 0u) == 0u);
    FUZZ_CHECK(cheetah_plan_correct_workspace_bytes(plan, kOverMaxBuf) == 0u);
    FUZZ_CHECK(cheetah_plan_update_workspace_bytes(plan, 0u, 1u) == 0u);
    FUZZ_CHECK(cheetah_plan_update_workspace_bytes(plan, kOverMaxBuf, 1u) == 0u);
    if (gran > 1u) {
        FUZZ_CHECK(cheetah_plan_workspace_bytes(plan, S + 1u) == 0u);
        FUZZ_CHECK(cheetah_plan_verify_workspace_bytes(plan, S + 1u) == 0u);
        FUZZ_CHECK(cheetah_plan_correct_workspace_bytes(plan, S + 1u) == 0u);
        FUZZ_CHECK(cheetah_plan_update_workspace_bytes(plan, S + 1u, 1u) == 0u);
    }

    const size_t enc_ws_bytes = cheetah_plan_workspace_bytes(plan, S);
    const size_t ver_ws_bytes = cheetah_plan_verify_workspace_bytes(plan, S);
    const size_t cor_ws_bytes = cheetah_plan_correct_workspace_bytes(plan, S);
    const size_t upd_ws_bytes = cheetah_plan_update_workspace_bytes(plan, S, 4u);
    FUZZ_CHECK(upd_ws_bytes == 0u);
    if (R == 0u) {
        FUZZ_CHECK(enc_ws_bytes == 0u);
        FUZZ_CHECK(ver_ws_bytes == 0u);
        FUZZ_CHECK(cor_ws_bytes == 0u);
    } else {
        FUZZ_CHECK(enc_ws_bytes > 0u);
        FUZZ_CHECK(cor_ws_bytes > 0u);
    }

    // Allocate oversized shard buffers (+64B) so misalignment tests stay within valid memory.
    std::vector<AlignedBuf> orig_bufs;
    std::vector<AlignedBuf> rec_bufs;
    std::vector<AlignedBuf> out_orig_bufs;
    std::vector<AlignedBuf> out_rec_bufs;
    orig_bufs.reserve(K);
    rec_bufs.reserve(R);
    out_orig_bufs.reserve(K);
    out_rec_bufs.reserve(R);

    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();
    for (uint32_t i = 0u; i < K; ++i) {
        orig_bufs.emplace_back(S + 64u);
        fill_pattern(orig_bufs.back().ptr, S, seed + i * 17u);
        out_orig_bufs.emplace_back(S + 64u);
        std::memset(out_orig_bufs.back().ptr, 0xCC, S + 64u);
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rec_bufs.emplace_back(S + 64u);
        std::memset(rec_bufs.back().ptr, 0xDD, S + 64u);
        out_rec_bufs.emplace_back(S + 64u);
        std::memset(out_rec_bufs.back().ptr, 0xEE, S + 64u);
    }

    const size_t max_ws = std::max<size_t>({enc_ws_bytes, ver_ws_bytes, cor_ws_bytes, 128u});
    AlignedBuf ws(max_ws + 64u);

    std::vector<const void*> orig_c(K);
    std::vector<void*> orig_m(K);
    std::vector<void*> rec_m(R);
    std::vector<const void*> rec_c(R);
    std::vector<void*> out_orig_m(K);
    std::vector<void*> out_rec_m(R);
    for (uint32_t i = 0u; i < K; ++i) {
        orig_c[i] = orig_bufs[i].ptr;
        orig_m[i] = orig_bufs[i].ptr;
        out_orig_m[i] = out_orig_bufs[i].ptr;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rec_m[r] = rec_bufs[r].ptr;
        rec_c[r] = rec_bufs[r].ptr;
        out_rec_m[r] = out_rec_bufs[r].ptr;
    }

    // Valid encode first so rec_bufs holds valid parity for subsequent hostile tests.
    FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(),
                                   R > 0u ? rec_m.data() : nullptr,
                                   ws.ptr, enc_ws_bytes) == CHEETAH_SUCCESS);

    // Snapshot pre-call shard buffers so every failing call below is verified zero-write!
    std::vector<std::vector<uint8_t>> snap_orig(K);
    std::vector<std::vector<uint8_t>> snap_rec(R);
    for (uint32_t i = 0u; i < K; ++i) {
        snap_orig[i].assign(orig_bufs[i].ptr, orig_bufs[i].ptr + S);
    }
    for (uint32_t r = 0u; r < R; ++r) {
        snap_rec[r].assign(rec_bufs[r].ptr, rec_bufs[r].ptr + S);
    }
    auto check_all_shards_untouched = [&]() {
        for (uint32_t i = 0u; i < K; ++i) {
            FUZZ_CHECK(std::memcmp(orig_bufs[i].ptr, snap_orig[i].data(), S) == 0);
            for (size_t b = 0u; b < S; ++b) {
                FUZZ_CHECK(out_orig_bufs[i].ptr[b] == 0xCCu);
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            FUZZ_CHECK(std::memcmp(rec_bufs[r].ptr, snap_rec[r].data(), S) == 0);
            for (size_t b = 0u; b < S; ++b) {
                FUZZ_CHECK(out_rec_bufs[r].ptr[b] == 0xEEu);
            }
        }
    };

    const size_t misalign = fdp.ConsumeIntegralInRange<size_t>(1u, 63u);

    // (a) Null plan on all plan ops
    FUZZ_CHECK(cheetah_plan_encode(nullptr, S, orig_c.data(), rec_m.data(), ws.ptr, enc_ws_bytes) ==
               CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_decode(nullptr, S, orig_c.data(), rec_c.data(), out_orig_m.data(),
                                   ws.ptr, enc_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_decode_ex(nullptr, S, orig_c.data(), rec_c.data(), out_orig_m.data(),
                                      out_rec_m.data(), CHEETAH_DECODE_ALL,
                                      ws.ptr, enc_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_verify(nullptr, S, orig_c.data(), rec_c.data(), ws.ptr, ver_ws_bytes) ==
               CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_locate(nullptr, S, orig_c.data(), rec_c.data(), nullptr,
                                   ws.ptr, cor_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_correct(nullptr, S, orig_m.data(), rec_m.data(), out_orig_m.data(),
                                    out_rec_m.data(), CHEETAH_CORRECT_ALL, nullptr,
                                    ws.ptr, cor_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_update_parity(nullptr, S, 0u, orig_c[0], orig_c[0],
                                          R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
               CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_update_parity_delta(nullptr, S, 0u, orig_c[0],
                                                R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
               CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_update_parity_batch(nullptr, S, 0u, nullptr,
                                                R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
               CHEETAH_INVALID_ARGUMENT);

    // (b) Bad buffer_bytes on all plan ops (respecting v1.1 field granularity!)
    const size_t bad_s = (gran == 1u)
                             ? (fdp.ConsumeBool() ? 0u : kOverMaxBuf)
                             : (fdp.ConsumeBool() ? 0u : (S + 1u));
    FUZZ_CHECK(cheetah_plan_encode(plan, bad_s, orig_c.data(),
                                   R > 0u ? rec_m.data() : nullptr, ws.ptr, enc_ws_bytes) ==
               CHEETAH_INVALID_SIZE);
    FUZZ_CHECK(cheetah_plan_decode_ex(plan, bad_s, orig_c.data(),
                                      R > 0u ? rec_c.data() : nullptr, out_orig_m.data(),
                                      R > 0u ? out_rec_m.data() : nullptr, CHEETAH_DECODE_DATA_ONLY,
                                      ws.ptr, enc_ws_bytes) == CHEETAH_INVALID_SIZE);
    if (R > 0u) {
        FUZZ_CHECK(cheetah_plan_verify(plan, bad_s, orig_c.data(), rec_c.data(), ws.ptr, ver_ws_bytes) ==
                   CHEETAH_INVALID_SIZE);
        FUZZ_CHECK(cheetah_plan_locate(plan, bad_s, orig_c.data(), rec_c.data(), nullptr,
                                       ws.ptr, cor_ws_bytes) == CHEETAH_INVALID_SIZE);
        FUZZ_CHECK(cheetah_plan_correct(plan, bad_s, orig_m.data(), rec_m.data(), out_orig_m.data(),
                                        out_rec_m.data(), CHEETAH_CORRECT_DATA_ONLY, nullptr,
                                        ws.ptr, cor_ws_bytes) == CHEETAH_INVALID_SIZE);
    }
    FUZZ_CHECK(cheetah_plan_update_parity(plan, bad_s, 0u, orig_c[0], orig_c[0],
                                          R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
               CHEETAH_INVALID_SIZE);
    FUZZ_CHECK(cheetah_plan_update_parity_delta(plan, bad_s, 0u, orig_c[0],
                                                R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
               CHEETAH_INVALID_SIZE);
    {
        CheetahParityUpdate u0{};
        u0.struct_size = sizeof(CheetahParityUpdate);
        u0.original_index = 0u;
        u0.kind = CHEETAH_UPDATE_DELTA;
        u0.delta = orig_c[0];
        FUZZ_CHECK(cheetah_plan_update_parity_batch(plan, bad_s, 1u, &u0,
                                                    R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                   CHEETAH_INVALID_SIZE);
    }

    // (c) Bad decode_flags & correct_flags
    const uint32_t bad_dflags = fdp.ConsumeIntegralInRange<uint32_t>(2u, 0xFFFFFFFFu);
    FUZZ_CHECK(cheetah_plan_decode_ex(plan, S, orig_c.data(), rec_c.data(), out_orig_m.data(),
                                      out_rec_m.data(), bad_dflags,
                                      ws.ptr, enc_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
    const uint32_t bad_cflags = fdp.ConsumeIntegralInRange<uint32_t>(4u, 0xFFFFFFFFu);
    FUZZ_CHECK(cheetah_plan_correct(plan, S, orig_m.data(), rec_m.data(), out_orig_m.data(),
                                    out_rec_m.data(), bad_cflags, nullptr,
                                    ws.ptr, cor_ws_bytes) == CHEETAH_INVALID_ARGUMENT);

    // (d) v1.1 Arbitrary 1-byte shard pointer alignment: +misalign shard pointers SUCCEED bit-identically!
    {
        const uint32_t idx = fdp.ConsumeIntegralInRange<uint32_t>(0u, K - 1u);
        AlignedBuf mis_in(S + 64u);
        std::memcpy(mis_in.ptr + misalign, orig_bufs[idx].ptr, S);
        auto unaligned_orig_c = orig_c;
        unaligned_orig_c[idx] = mis_in.ptr + misalign;

        std::vector<AlignedBuf> mis_par_bufs;
        std::vector<void*> mis_par_m(R);
        mis_par_bufs.reserve(R);
        for (uint32_t r = 0u; r < R; ++r) {
            mis_par_bufs.emplace_back(S + 64u);
            mis_par_m[r] = mis_par_bufs.back().ptr + misalign;
        }
        FUZZ_CHECK(cheetah_plan_encode(plan, S, unaligned_orig_c.data(),
                                       R > 0u ? mis_par_m.data() : nullptr,
                                       ws.ptr, enc_ws_bytes) == CHEETAH_SUCCESS);
        for (uint32_t r = 0u; r < R; ++r) {
            FUZZ_CHECK(std::memcmp(mis_par_m[r], snap_rec[r].data(), S) == 0);
        }
        if (R > 0u) {
            FUZZ_CHECK(cheetah_plan_verify(plan, S, unaligned_orig_c.data(), rec_c.data(),
                                           ws.ptr, ver_ws_bytes) == CHEETAH_SUCCESS);
        }
    }

    // (e) Near-UINTPTR_MAX span wraparound rejection (zero dereference!)
    if (S >= 128u) {
        void* const wrap_ptr = reinterpret_cast<void*>(
            std::numeric_limits<uintptr_t>::max() & ~uintptr_t{63u});
        auto wrap_orig = orig_c;
        wrap_orig[0] = wrap_ptr;
        FUZZ_CHECK(cheetah_plan_encode(plan, S, wrap_orig.data(), R > 0u ? rec_m.data() : nullptr,
                                       ws.ptr, enc_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_decode(plan, S, wrap_orig.data(), R > 0u ? rec_c.data() : nullptr,
                                       out_orig_m.data(), ws.ptr, enc_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
    }

    // (f) Misaligned / NULL / undersized workspace
    if (R > 0u) {
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), rec_m.data(),
                                       nullptr, enc_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), rec_m.data(),
                                       ws.ptr + misalign, enc_ws_bytes) == CHEETAH_BAD_ALIGNMENT);
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), rec_m.data(),
                                       ws.ptr, enc_ws_bytes - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);
        FUZZ_CHECK(cheetah_plan_decode(plan, S, orig_c.data(), rec_c.data(), out_orig_m.data(),
                                       ws.ptr, enc_ws_bytes - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);
        if (ver_ws_bytes > 0u) {
            FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(),
                                           ws.ptr, ver_ws_bytes - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);
            FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(),
                                           ws.ptr + misalign, ver_ws_bytes) == CHEETAH_BAD_ALIGNMENT);
        }
        FUZZ_CHECK(cheetah_plan_correct(plan, S, orig_m.data(), rec_m.data(),
                                        out_orig_m.data(), out_rec_m.data(),
                                        CHEETAH_CORRECT_DATA_ONLY, nullptr,
                                        ws.ptr, cor_ws_bytes - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);
        FUZZ_CHECK(cheetah_plan_locate(plan, S, orig_c.data(), rec_c.data(), nullptr,
                                       ws.ptr + misalign, cor_ws_bytes) == CHEETAH_BAD_ALIGNMENT);
    }
    check_all_shards_untouched();

    // (g) Aliasing / overlapping writable spans MUST be rejected with CHEETAH_INVALID_ARGUMENT!
    if (R > 0u) {
        // Verify: workspace overlapping surviving original shard (when ver_ws_bytes > 0)
        if (ver_ws_bytes > 0u && max_ws >= S) {
            auto bad_ver_orig = orig_c;
            bad_ver_orig[0] = ws.ptr;
            FUZZ_CHECK(cheetah_plan_verify(plan, S, bad_ver_orig.data(), rec_c.data(),
                                           ws.ptr, ver_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
        }
        // Encode: writable recovery_data[0] aliases original_data[0] (exact or +64B partial)
        auto alias_rec = rec_m;
        const size_t part_off = (S >= 128u && fdp.ConsumeBool()) ? 64u : 0u;
        alias_rec[0] = orig_bufs[0].ptr + part_off;
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), alias_rec.data(),
                                       ws.ptr, enc_ws_bytes) == CHEETAH_INVALID_ARGUMENT);

        // Encode: writable recovery_data[0] aliases workspace
        alias_rec[0] = ws.ptr;
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), alias_rec.data(),
                                       ws.ptr, enc_ws_bytes) == CHEETAH_INVALID_ARGUMENT);

        // Encode: pointer array itself overlaps workspace
        if (enc_ws_bytes >= static_cast<size_t>(K) * sizeof(const void*)) {
            std::memcpy(ws.ptr, orig_c.data(), static_cast<size_t>(K) * sizeof(const void*));
            FUZZ_CHECK(cheetah_plan_encode(plan, S,
                                           reinterpret_cast<const void* const*>(ws.ptr),
                                           rec_m.data(), ws.ptr, enc_ws_bytes) ==
                       CHEETAH_INVALID_ARGUMENT);
        }

        // Correct: erased recovered_original[0] aliases workspace or surviving shard
        {
            auto cor_orig = orig_m;
            cor_orig[0] = nullptr;
            auto bad_cor_out = out_orig_m;
            bad_cor_out[0] = ws.ptr;
            FUZZ_CHECK(cheetah_plan_correct(plan, S, cor_orig.data(), rec_m.data(),
                                            bad_cor_out.data(), out_rec_m.data(),
                                            CHEETAH_CORRECT_DATA_ONLY, nullptr,
                                            ws.ptr, cor_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
            bad_cor_out[0] = rec_m[0];
            FUZZ_CHECK(cheetah_plan_correct(plan, S, cor_orig.data(), rec_m.data(),
                                            bad_cor_out.data(), out_rec_m.data(),
                                            CHEETAH_CORRECT_DATA_ONLY, nullptr,
                                            ws.ptr, cor_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
        }

        // Encode: two writable recovery shards alias each other
        if (R >= 2u) {
            auto dup_rec = rec_m;
            dup_rec[1] = dup_rec[0];
            FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), dup_rec.data(),
                                           ws.ptr, enc_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
        }

        // Decode: erased original_data[0] with recovered_original[0] aliasing surviving shard or ws
        {
            auto dec_orig = orig_c;
            dec_orig[0] = nullptr;
            auto bad_out = out_orig_m;
            bad_out[0] = rec_m[0];
            FUZZ_CHECK(cheetah_plan_decode(plan, S, dec_orig.data(), rec_c.data(),
                                           bad_out.data(), ws.ptr, enc_ws_bytes) ==
                       CHEETAH_INVALID_ARGUMENT);
            bad_out[0] = ws.ptr;
            FUZZ_CHECK(cheetah_plan_decode(plan, S, dec_orig.data(), rec_c.data(),
                                           bad_out.data(), ws.ptr, enc_ws_bytes) ==
                       CHEETAH_INVALID_ARGUMENT);
            // Missing destination buffer for erased shard -> INVALID_ARGUMENT
            bad_out[0] = nullptr;
            FUZZ_CHECK(cheetah_plan_decode(plan, S, dec_orig.data(), rec_c.data(),
                                           bad_out.data(), ws.ptr, enc_ws_bytes) ==
                       CHEETAH_INVALID_ARGUMENT);
            FUZZ_CHECK(cheetah_plan_decode(plan, S, dec_orig.data(), rec_c.data(),
                                           nullptr, ws.ptr, enc_ws_bytes) ==
                       CHEETAH_INVALID_ARGUMENT);
        }

        // Decode_ex DECODE_ALL: duplicate writable output between recovered_original & recovered_recovery
        if (R >= 2u) {
            auto dec_orig = orig_c;
            auto dec_rec = rec_c;
            dec_orig[0] = nullptr;
            dec_rec[0] = nullptr;
            auto bad_out_rec = out_rec_m;
            bad_out_rec[0] = out_orig_m[0];
            FUZZ_CHECK(cheetah_plan_decode_ex(plan, S, dec_orig.data(), dec_rec.data(),
                                              out_orig_m.data(), bad_out_rec.data(),
                                              CHEETAH_DECODE_ALL, ws.ptr, enc_ws_bytes) ==
                       CHEETAH_INVALID_ARGUMENT);
        }
    }
    check_all_shards_untouched();

    // (h) Too many erasures (s > R, incl. R == 0 with s == 1) -> CHEETAH_NEED_MORE_DATA
    if (K + R > R) {
        auto erased_orig = orig_c;
        auto erased_rec = rec_c;
        auto erased_orig_m = orig_m;
        auto erased_rec_m = rec_m;
        uint32_t erased = 0u;
        for (uint32_t i = 0u; i < K && erased <= R; ++i) {
            erased_orig[i] = nullptr;
            erased_orig_m[i] = nullptr;
            ++erased;
        }
        for (uint32_t r = 0u; r < R && erased <= R; ++r) {
            erased_rec[r] = nullptr;
            erased_rec_m[r] = nullptr;
            ++erased;
        }
        if (erased > R) {
            FUZZ_CHECK(cheetah_plan_decode(plan, S, erased_orig.data(),
                                           R > 0u ? erased_rec.data() : nullptr,
                                           nullptr, ws.ptr, enc_ws_bytes) == CHEETAH_NEED_MORE_DATA);
            uint32_t sentinel_idx[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
            CheetahErrorReport rep{};
            rep.struct_size = sizeof(CheetahErrorReport);
            rep.max_locations = 4u;
            rep.error_indices = sentinel_idx;
            rep.num_errors = 99u;
            rep.num_erasures = 99u;
            rep.flags_out = 99u;
            FUZZ_CHECK(cheetah_plan_correct(plan, S, erased_orig_m.data(),
                                            R > 0u ? erased_rec_m.data() : nullptr,
                                            nullptr, nullptr, CHEETAH_CORRECT_DATA_ONLY,
                                            &rep, ws.ptr, cor_ws_bytes) == CHEETAH_NEED_MORE_DATA);
            FUZZ_CHECK(rep.num_errors == 0u);
            FUZZ_CHECK(rep.num_erasures == erased);
            FUZZ_CHECK(rep.flags_out == 0u);
            for (uint32_t v : sentinel_idx) FUZZ_CHECK(v == 0xDEADBEEFu);
        }
    }
    check_all_shards_untouched();

    // (i) Hostile CheetahErrorReport checks (wrong struct_size, NULL error_indices w/ max > 0, overlap)
    if (R > 0u) {
        CheetahErrorReport bad_rep{};
        bad_rep.struct_size = static_cast<uint32_t>(sizeof(CheetahErrorReport)) - 4u;
        bad_rep.max_locations = 0u;
        bad_rep.error_indices = nullptr;
        bad_rep.num_errors = 77u;
        bad_rep.num_erasures = 88u;
        bad_rep.flags_out = 99u;
        FUZZ_CHECK(cheetah_plan_locate(plan, S, orig_c.data(), rec_c.data(),
                                       &bad_rep, ws.ptr, cor_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
        // Preflight error MUST NOT touch out_report!
        FUZZ_CHECK(bad_rep.num_errors == 77u && bad_rep.num_erasures == 88u && bad_rep.flags_out == 99u);

        bad_rep.struct_size = static_cast<uint32_t>(sizeof(CheetahErrorReport));
        bad_rep.max_locations = 2u;
        bad_rep.error_indices = nullptr;
        FUZZ_CHECK(cheetah_plan_locate(plan, S, orig_c.data(), rec_c.data(),
                                       &bad_rep, ws.ptr, cor_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(bad_rep.num_errors == 77u && bad_rep.num_erasures == 88u && bad_rep.flags_out == 99u);

        // error_indices overlapping out_report
        bad_rep.max_locations = 1u;
        bad_rep.error_indices = reinterpret_cast<uint32_t*>(&bad_rep);
        FUZZ_CHECK(cheetah_plan_locate(plan, S, orig_c.data(), rec_c.data(),
                                       &bad_rep, ws.ptr, cor_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(bad_rep.num_errors == 77u && bad_rep.num_erasures == 88u && bad_rep.flags_out == 99u);

        // out_report overlapping workspace (explicit placement new for strict lifetime)
        auto* ws_rep = new (ws.ptr) CheetahErrorReport{};
        ws_rep->struct_size = static_cast<uint32_t>(sizeof(CheetahErrorReport));
        ws_rep->max_locations = 0u;
        ws_rep->error_indices = nullptr;
        ws_rep->num_errors = 77u;
        ws_rep->num_erasures = 88u;
        ws_rep->flags_out = 99u;
        FUZZ_CHECK(cheetah_plan_locate(plan, S, orig_c.data(), rec_c.data(),
                                       ws_rep, ws.ptr, cor_ws_bytes) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(ws_rep->num_errors == 77u && ws_rep->num_erasures == 88u && ws_rep->flags_out == 99u);
    }
    check_all_shards_untouched();

    // (j) Valid zero-byte workspace (NULL, 0) for R==0 encode/decode and 0-byte XOR verifier
    if (R == 0u) {
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), nullptr, nullptr, 0u) ==
                   CHEETAH_SUCCESS);
        FUZZ_CHECK(cheetah_plan_decode(plan, S, orig_c.data(), nullptr, nullptr, nullptr, 0u) ==
                   CHEETAH_SUCCESS);
    } else if (ver_ws_bytes == 0u) {
        FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(), nullptr, 0u) ==
                   CHEETAH_SUCCESS);
    }

    // (k) Hostile CHEETAH_1.1 incremental parity update checks (0 bytes mutated on every rejection!)
    {
        AlignedBuf delta_tmp(S);
        fill_pattern(delta_tmp.ptr, S, seed ^ 0xABCDEFULL);

        FUZZ_CHECK(cheetah_plan_update_parity(plan, S, K, orig_c[0], delta_tmp.ptr,
                                              R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                   CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_update_parity_delta(plan, S, K, delta_tmp.ptr,
                                                    R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                   CHEETAH_INVALID_ARGUMENT);

        FUZZ_CHECK(cheetah_plan_update_parity(plan, S, 0u, nullptr, delta_tmp.ptr,
                                              R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                   CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_update_parity(plan, S, 0u, orig_c[0], nullptr,
                                              R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                   CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_update_parity_delta(plan, S, 0u, nullptr,
                                                    R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                   CHEETAH_INVALID_ARGUMENT);
        if (R > 0u) {
            FUZZ_CHECK(cheetah_plan_update_parity(plan, S, 0u, orig_c[0], delta_tmp.ptr,
                                                  nullptr, nullptr, 0u) ==
                       CHEETAH_INVALID_ARGUMENT);
            auto alias_par = rec_m;
            alias_par[0] = delta_tmp.ptr;
            FUZZ_CHECK(cheetah_plan_update_parity_delta(plan, S, 0u, delta_tmp.ptr,
                                                        alias_par.data(), nullptr, 0u) ==
                       CHEETAH_INVALID_ARGUMENT);
            if (R >= 2u) {
                auto dup_par = rec_m;
                dup_par[1] = dup_par[0];
                FUZZ_CHECK(cheetah_plan_update_parity(plan, S, 0u, orig_c[0], delta_tmp.ptr,
                                                      dup_par.data(), nullptr, 0u) ==
                           CHEETAH_INVALID_ARGUMENT);
            }
        }

        CheetahParityUpdate bad_u{};
        bad_u.struct_size = sizeof(CheetahParityUpdate) - 4u;
        bad_u.original_index = 0u;
        bad_u.kind = CHEETAH_UPDATE_DELTA;
        bad_u.delta = delta_tmp.ptr;
        FUZZ_CHECK(cheetah_plan_update_parity_batch(plan, S, 1u, &bad_u,
                                                    R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                   CHEETAH_INVALID_ARGUMENT);
        bad_u.struct_size = sizeof(CheetahParityUpdate);
        bad_u.kind = static_cast<CheetahUpdateKind>(99u);
        FUZZ_CHECK(cheetah_plan_update_parity_batch(plan, S, 1u, &bad_u,
                                                    R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                   CHEETAH_INVALID_ARGUMENT);
        bad_u.kind = CHEETAH_UPDATE_DELTA;
        bad_u.flags = 1u;
        FUZZ_CHECK(cheetah_plan_update_parity_batch(plan, S, 1u, &bad_u,
                                                    R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                   CHEETAH_INVALID_ARGUMENT);
        bad_u.flags = 0u;
        bad_u.old_data = orig_c[0];
        FUZZ_CHECK(cheetah_plan_update_parity_batch(plan, S, 1u, &bad_u,
                                                    R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                   CHEETAH_INVALID_ARGUMENT);

        CheetahParityUpdate pair_u[2]{};
        for (int q = 0; q < 2; ++q) {
            pair_u[q].struct_size = sizeof(CheetahParityUpdate);
            pair_u[q].original_index = 0u;
            pair_u[q].kind = CHEETAH_UPDATE_DELTA;
            pair_u[q].delta = delta_tmp.ptr;
        }
        FUZZ_CHECK(cheetah_plan_update_parity_batch(plan, S, 2u, pair_u,
                                                    R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                   CHEETAH_INVALID_ARGUMENT);
        if (K >= 2u) {
            pair_u[0].original_index = 1u;
            pair_u[1].original_index = 0u;
            FUZZ_CHECK(cheetah_plan_update_parity_batch(plan, S, 2u, pair_u,
                                                        R > 0u ? rec_m.data() : nullptr, nullptr, 0u) ==
                       CHEETAH_INVALID_ARGUMENT);
        }
    }
    check_all_shards_untouched();
}

// ----------------------------------------------------------------------------
// 3. Valid Full Lifecycle: One-Shot, Plan Reuse, Dedup, Truncated Report, MT
// ----------------------------------------------------------------------------
void fuzz_valid_lifecycle(FuzzedDataProvider& fdp) noexcept {
    const uint32_t K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 24u);
    const uint32_t R = fdp.ConsumeIntegralInRange<uint32_t>(0u, 10u);

    CheetahOptions opts = cheetah_options_default();
    opts.engine = static_cast<CheetahEngine>(fdp.ConsumeIntegralInRange<uint32_t>(0u, 3u));
    opts.cpu_isa = g_supported_isas[fdp.ConsumeIntegralInRange<size_t>(0u, g_supported_isas.size() - 1u)];
    opts.num_threads = fdp.ConsumeBool() ? 1u : fdp.ConsumeIntegralInRange<uint32_t>(0u, 3u);

    PlanGuard pg;
    FUZZ_CHECK(cheetah_plan_create(K, R, 64u, &opts, &pg.ptr) == CHEETAH_SUCCESS);
    const CheetahPlan* plan = pg.ptr;
    const size_t gran = cheetah_plan_granularity(plan);
    FUZZ_CHECK(gran == 1u || gran == 2u || gran == 4u);
    const std::array<size_t, 9> kSizes = {
        gran, 2u * gran, 15u * gran, 63u * gran, 64u, 65u * gran, 128u, 307u * gran, 1024u
    };
    const size_t S1 = kSizes[fdp.ConsumeIntegralInRange<size_t>(0u, kSizes.size() - 1u)];
    const size_t S2 = kSizes[fdp.ConsumeIntegralInRange<size_t>(0u, kSizes.size() - 1u)];

    // Also test one-shot API (cheetah_workspace_bytes / cheetah_encode / cheetah_decode) on (K, R, S1).
    const size_t os_ws_sz = cheetah_workspace_bytes(K, R, S1, nullptr);
    if (R == 0u) {
        FUZZ_CHECK(os_ws_sz == 0u);
    } else {
        FUZZ_CHECK(os_ws_sz > 0u);
    }

    const size_t S = S2;  // Reuse plan at potentially different buffer_bytes (S1 -> S2 -> S1)!
    const size_t enc_ws_s1 = cheetah_plan_workspace_bytes(plan, S1);
    const size_t enc_ws_sz = cheetah_plan_workspace_bytes(plan, S);
    const size_t ver_ws_sz = cheetah_plan_verify_workspace_bytes(plan, S);
    const size_t cor_ws_sz = cheetah_plan_correct_workspace_bytes(plan, S);
    const size_t max_ws = std::max<size_t>({os_ws_sz, enc_ws_s1, enc_ws_sz, ver_ws_sz, cor_ws_sz, 64u});
    AlignedBuf ws(max_ws);

    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();
    const bool use_ro_dedup = (K >= 2u) && fdp.ConsumeBool();

    std::vector<AlignedBuf> orig_bufs;
    orig_bufs.reserve(K);
    for (uint32_t i = 0u; i < K; ++i) {
        orig_bufs.emplace_back(std::max(S1, S));
        fill_pattern(orig_bufs.back().ptr, std::max(S1, S), seed + i * 31u);
    }
    std::vector<const void*> orig_c(K);
    for (uint32_t i = 0u; i < K; ++i) {
        // Test read-only input deduplication when enabled (shard K-1 shares shard 0's buffer).
        orig_c[i] = (use_ro_dedup && i + 1u == K) ? orig_bufs[0].ptr : orig_bufs[i].ptr;
    }

    std::vector<AlignedBuf> rec_bufs;
    std::vector<void*> rec_m(R);
    std::vector<const void*> rec_c(R);
    rec_bufs.reserve(R);
    for (uint32_t r = 0u; r < R; ++r) {
        rec_bufs.emplace_back(std::max(S1, S));
        std::memset(rec_bufs.back().ptr, 0xA5, std::max(S1, S));
        rec_m[r] = rec_bufs.back().ptr;
        rec_c[r] = rec_bufs.back().ptr;
    }

    // 3a. One-shot encode + decode round-trip at S1
    {
        FUZZ_CHECK(cheetah_encode(S1, K, R, orig_c.data(),
                                  R > 0u ? rec_m.data() : nullptr,
                                  ws.ptr, os_ws_sz) == CHEETAH_SUCCESS);
        std::vector<const void*> dec_orig = orig_c;
        std::vector<const void*> dec_rec = rec_c;
        std::vector<AlignedBuf> out_bufs;
        std::vector<void*> out_ptrs(K, nullptr);
        const uint32_t max_drop = std::min(K, R);
        const uint32_t drop_k = max_drop > 0u ? fdp.ConsumeIntegralInRange<uint32_t>(0u, max_drop) : 0u;
        out_bufs.reserve(drop_k);
        // Select exact `drop_k` distinct original indices to erase.
        const uint32_t start = static_cast<uint32_t>(seed) % K;
        uint32_t dropped = 0u;
        for (uint32_t step = 0u; step < K && dropped < drop_k; ++step) {
            const uint32_t idx = (start + step) % K;
            if (dec_orig[idx] != nullptr) {
                dec_orig[idx] = nullptr;
                out_bufs.emplace_back(S1);
                std::memset(out_bufs.back().ptr, 0x5A, S1);
                out_ptrs[idx] = out_bufs.back().ptr;
                ++dropped;
            }
        }
        FUZZ_CHECK(cheetah_decode(S1, K, R, dec_orig.data(),
                                  R > 0u ? dec_rec.data() : nullptr,
                                  out_ptrs.data(), ws.ptr, os_ws_sz) == CHEETAH_SUCCESS);
        for (uint32_t i = 0u; i < K; ++i) {
            if (dec_orig[i] == nullptr) {
                FUZZ_CHECK(std::memcmp(out_ptrs[i], orig_c[i], S1) == 0);
            }
        }
    }

    // 3b. Plan reuse across S1 -> S2 -> S1: encode at S1, then encode/verify/decode at S2!
    FUZZ_CHECK(cheetah_plan_encode(plan, S1, orig_c.data(),
                                   R > 0u ? rec_m.data() : nullptr,
                                   ws.ptr, enc_ws_s1) == CHEETAH_SUCCESS);
    FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(),
                                   R > 0u ? rec_m.data() : nullptr,
                                   ws.ptr, enc_ws_sz) == CHEETAH_SUCCESS);

    if (R == 0u) {
        FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), nullptr, ws.ptr, ver_ws_sz) ==
                   CHEETAH_UNSUPPORTED);
        return;
    }

    // Verify intact stripe
    FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(), ws.ptr, ver_ws_sz) ==
               CHEETAH_SUCCESS);

    // 3b-upd. Valid CHEETAH_1.1 incremental parity updates (single replace, single delta, and batch)
    {
        std::vector<AlignedBuf> upd_par_bufs;
        std::vector<void*> upd_par_m(R);
        upd_par_bufs.reserve(R);
        for (uint32_t r = 0u; r < R; ++r) {
            upd_par_bufs.emplace_back(S);
            std::memcpy(upd_par_bufs.back().ptr, rec_c[r], S);
            upd_par_m[r] = upd_par_bufs.back().ptr;
        }
        std::vector<std::vector<uint8_t>> work_orig(K);
        std::vector<const void*> work_orig_c(K);
        for (uint32_t i = 0u; i < K; ++i) {
            const uint8_t* src_p = static_cast<const uint8_t*>(orig_c[i]);
            work_orig[i].assign(src_p, src_p + S);
            work_orig_c[i] = work_orig[i].data();
        }

        const uint32_t idx0 = fdp.ConsumeIntegralInRange<uint32_t>(0u, K - 1u);
        std::vector<uint8_t> next0(S);
        fill_pattern(next0.data(), S, seed ^ 0x515151ULL);
        FUZZ_CHECK(cheetah_plan_update_workspace_bytes(plan, S, 1u) == 0u);
        FUZZ_CHECK(cheetah_plan_update_parity(plan, S, idx0, work_orig[idx0].data(), next0.data(),
                                              upd_par_m.data(), nullptr, 0u) == CHEETAH_SUCCESS);
        work_orig[idx0] = next0;
        work_orig_c[idx0] = work_orig[idx0].data();

        const uint32_t idx1 = fdp.ConsumeIntegralInRange<uint32_t>(0u, K - 1u);
        std::vector<uint8_t> delta1(S);
        fill_pattern(delta1.data(), S, seed ^ 0x626262ULL);
        FUZZ_CHECK(cheetah_plan_update_parity_delta(plan, S, idx1, delta1.data(),
                                                    upd_par_m.data(), nullptr, 0u) == CHEETAH_SUCCESS);
        for (size_t b = 0u; b < S; ++b) work_orig[idx1][b] ^= delta1[b];

        const uint32_t max_u = std::min<uint32_t>(K, 4u);
        const uint32_t u_cnt = fdp.ConsumeIntegralInRange<uint32_t>(0u, max_u);
        std::vector<CheetahParityUpdate> batch_u;
        std::vector<std::vector<uint8_t>> batch_bufs;
        batch_u.reserve(u_cnt);
        batch_bufs.reserve(u_cnt * 2u);
        uint32_t cur_idx = 0u;
        for (uint32_t u = 0u; u < u_cnt && cur_idx < K; ++u) {
            const uint32_t rem_slots = K - cur_idx;
            const uint32_t rem_need = u_cnt - u;
            const uint32_t step = (rem_slots > rem_need)
                                      ? fdp.ConsumeIntegralInRange<uint32_t>(0u, rem_slots - rem_need)
                                      : 0u;
            const uint32_t slot = cur_idx + step;
            cur_idx = slot + 1u;

            CheetahParityUpdate desc{};
            desc.struct_size = sizeof(CheetahParityUpdate);
            desc.original_index = slot;
            batch_bufs.emplace_back(S);
            fill_pattern(batch_bufs.back().data(), S, seed ^ (0x730000ULL + slot));
            if (fdp.ConsumeBool()) {
                desc.kind = CHEETAH_UPDATE_REPLACE;
                desc.old_data = work_orig[slot].data();
                desc.new_data = batch_bufs.back().data();
            } else {
                desc.kind = CHEETAH_UPDATE_DELTA;
                desc.delta = batch_bufs.back().data();
            }
            batch_u.push_back(desc);
        }
        const uint32_t eff_u = static_cast<uint32_t>(batch_u.size());
        FUZZ_CHECK(cheetah_plan_update_workspace_bytes(plan, S, eff_u) == 0u);
        FUZZ_CHECK(cheetah_plan_update_parity_batch(plan, S, eff_u,
                                                    eff_u > 0u ? batch_u.data() : nullptr,
                                                    upd_par_m.data(), nullptr, 0u) == CHEETAH_SUCCESS);
        for (const auto& desc : batch_u) {
            if (desc.kind == CHEETAH_UPDATE_REPLACE) {
                const auto* np = static_cast<const uint8_t*>(desc.new_data);
                work_orig[desc.original_index].assign(np, np + S);
            } else {
                const auto* dp = static_cast<const uint8_t*>(desc.delta);
                for (size_t b = 0u; b < S; ++b) work_orig[desc.original_index][b] ^= dp[b];
            }
            work_orig_c[desc.original_index] = work_orig[desc.original_index].data();
        }

        std::vector<AlignedBuf> ref_par_bufs;
        std::vector<void*> ref_par_m(R);
        ref_par_bufs.reserve(R);
        for (uint32_t r = 0u; r < R; ++r) {
            ref_par_bufs.emplace_back(S);
            ref_par_m[r] = ref_par_bufs.back().ptr;
        }
        FUZZ_CHECK(cheetah_plan_encode(plan, S, work_orig_c.data(), ref_par_m.data(),
                                       ws.ptr, enc_ws_sz) == CHEETAH_SUCCESS);
        for (uint32_t r = 0u; r < R; ++r) {
            FUZZ_CHECK(std::memcmp(upd_par_m[r], ref_par_m[r], S) == 0);
        }
    }

    // Decode_ex with DECODE_ALL recovering mixed original + parity erasures
    {
        auto dec_orig = orig_c;
        auto dec_rec = rec_c;
        std::vector<AlignedBuf> out_o_bufs;
        std::vector<AlignedBuf> out_r_bufs;
        std::vector<void*> out_o(K, nullptr);
        std::vector<void*> out_r(R, nullptr);
        uint32_t erased = 0u;
        const uint32_t target_erased = fdp.ConsumeIntegralInRange<uint32_t>(0u, R);
        for (uint32_t step = 0u; step < target_erased; ++step) {
            const uint32_t slot = fdp.ConsumeIntegralInRange<uint32_t>(0u, K + R - 1u);
            if (slot < K) {
                if (dec_orig[slot] != nullptr) {
                    dec_orig[slot] = nullptr;
                    out_o_bufs.emplace_back(S);
                    std::memset(out_o_bufs.back().ptr, 0x3C, S);
                    out_o[slot] = out_o_bufs.back().ptr;
                    ++erased;
                }
            } else {
                const uint32_t r = slot - K;
                if (dec_rec[r] != nullptr) {
                    dec_rec[r] = nullptr;
                    out_r_bufs.emplace_back(S);
                    std::memset(out_r_bufs.back().ptr, 0xC3, S);
                    out_r[r] = out_r_bufs.back().ptr;
                    ++erased;
                }
            }
        }
        FUZZ_CHECK(erased <= R);
        const bool recover_all = fdp.ConsumeBool();
        FUZZ_CHECK(cheetah_plan_decode_ex(plan, S, dec_orig.data(), dec_rec.data(),
                                          out_o.data(), recover_all ? out_r.data() : nullptr,
                                          recover_all ? CHEETAH_DECODE_ALL : CHEETAH_DECODE_DATA_ONLY,
                                          ws.ptr, enc_ws_sz) == CHEETAH_SUCCESS);
        for (uint32_t i = 0u; i < K; ++i) {
            if (dec_orig[i] == nullptr) {
                FUZZ_CHECK(std::memcmp(out_o[i], orig_c[i], S) == 0);
            }
        }
        if (recover_all) {
            for (uint32_t r = 0u; r < R; ++r) {
                if (dec_rec[r] == nullptr) {
                    FUZZ_CHECK(std::memcmp(out_r[r], rec_c[r], S) == 0);
                }
            }
        }
    }

    // 3c. Verify detects corruption + locate (incl. truncated report!) + correct
    //     Covers R == 1 UNCORRECTABLE (atomicity), intact e >= 1, mixed s >= 1 & e >= 1,
    //     CHEETAH_CORRECT_DATA_ONLY (parity read-only), and CHEETAH_CORRECT_ALL!
    {
        auto make_mutable_stripe = [&](std::vector<AlignedBuf>& mo,
                                       std::vector<AlignedBuf>& mr,
                                       std::vector<void*>& mo_m,
                                       std::vector<void*>& mr_m,
                                       std::vector<const void*>& mo_c,
                                       std::vector<const void*>& mr_c) {
            mo.clear(); mr.clear();
            mo.reserve(K); mr.reserve(R);
            mo_m.resize(K); mr_m.resize(R);
            mo_c.resize(K); mr_c.resize(R);
            for (uint32_t i = 0u; i < K; ++i) {
                mo.emplace_back(S);
                std::memcpy(mo.back().ptr, orig_c[i], S);
                mo_m[i] = mo.back().ptr;
                mo_c[i] = mo.back().ptr;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                mr.emplace_back(S);
                std::memcpy(mr.back().ptr, rec_c[r], S);
                mr_m[r] = mr.back().ptr;
                mr_c[r] = mr.back().ptr;
            }
        };

        std::vector<AlignedBuf> mut_o, mut_r;
        std::vector<void*> mut_o_ptrs, mut_r_ptrs;
        std::vector<const void*> mut_o_c, mut_r_c;
        make_mutable_stripe(mut_o, mut_r, mut_o_ptrs, mut_r_ptrs, mut_o_c, mut_r_c);

        if (R == 1u) {
            // R == 1, s == 0, e == 1 -> guaranteed CHEETAH_UNCORRECTABLE + zero-write atomicity!
            const uint32_t slot = fdp.ConsumeIntegralInRange<uint32_t>(0u, K);
            const size_t off = fdp.ConsumeIntegralInRange<size_t>(0u, S - 1u);
            const uint8_t delta = fdp.ConsumeIntegralInRange<uint8_t>(1u, 255u);
            if (slot < K) mut_o[slot].ptr[off] ^= delta;
            else          mut_r[0].ptr[off] ^= delta;

            std::vector<std::vector<uint8_t>> pre_o(K);
            for (uint32_t i = 0u; i < K; ++i) pre_o[i].assign(mut_o[i].ptr, mut_o[i].ptr + S);
            std::vector<uint8_t> pre_r(mut_r[0].ptr, mut_r[0].ptr + S);

            FUZZ_CHECK(cheetah_plan_verify(plan, S, mut_o_c.data(), mut_r_c.data(),
                                           ws.ptr, ver_ws_sz) == CHEETAH_DATA_CORRUPTED);
            uint32_t u_idx[4] = {0x99999999u, 0x99999999u, 0x99999999u, 0x99999999u};
            CheetahErrorReport urep{};
            urep.struct_size = sizeof(CheetahErrorReport);
            urep.max_locations = 4u;
            urep.error_indices = u_idx;
            urep.num_errors = 55u;
            urep.num_erasures = 55u;
            urep.flags_out = 55u;
            FUZZ_CHECK(cheetah_plan_locate(plan, S, mut_o_c.data(), mut_r_c.data(),
                                           &urep, ws.ptr, cor_ws_sz) == CHEETAH_UNCORRECTABLE);
            FUZZ_CHECK(urep.num_errors == 0u && urep.num_erasures == 0u && urep.flags_out == 0u);
            for (uint32_t v : u_idx) FUZZ_CHECK(v == 0x99999999u);

            urep.num_errors = 66u; urep.num_erasures = 66u; urep.flags_out = 66u;
            FUZZ_CHECK(cheetah_plan_correct(plan, S, mut_o_ptrs.data(), mut_r_ptrs.data(),
                                            nullptr, nullptr, CHEETAH_CORRECT_ALL,
                                            &urep, ws.ptr, cor_ws_sz) == CHEETAH_UNCORRECTABLE);
            FUZZ_CHECK(urep.num_errors == 0u && urep.num_erasures == 0u && urep.flags_out == 0u);
            for (uint32_t v : u_idx) FUZZ_CHECK(v == 0x99999999u);
            for (uint32_t i = 0u; i < K; ++i) {
                FUZZ_CHECK(std::memcmp(mut_o[i].ptr, pre_o[i].data(), S) == 0);
            }
            FUZZ_CHECK(std::memcmp(mut_r[0].ptr, pre_r.data(), S) == 0);
        } else {
            // R >= 2: test mixed erasures + unknown errors when R >= 3 (else s = 0, e >= 1)
            const uint32_t max_s = (R >= 3u) ? std::min<uint32_t>(R - 2u, 2u) : 0u;
            const uint32_t s_pick = (max_s > 0u && fdp.ConsumeBool())
                                        ? fdp.ConsumeIntegralInRange<uint32_t>(1u, max_s)
                                        : 0u;
            std::vector<uint8_t> erased_slot(K + R, 0u);
            uint32_t s_actual = 0u;
            std::vector<AlignedBuf> out_co_bufs, out_cr_bufs;
            std::vector<void*> out_co(K, nullptr);
            std::vector<void*> out_cr(R, nullptr);
            for (uint32_t t = 0u; t < s_pick; ++t) {
                const uint32_t slot = fdp.ConsumeIntegralInRange<uint32_t>(0u, K + R - 1u);
                if (erased_slot[slot]) continue;
                erased_slot[slot] = 1u;
                ++s_actual;
                if (slot < K) {
                    mut_o_ptrs[slot] = nullptr;
                    mut_o_c[slot] = nullptr;
                    out_co_bufs.emplace_back(S);
                    std::memset(out_co_bufs.back().ptr, 0xA5, S);
                    out_co[slot] = out_co_bufs.back().ptr;
                } else {
                    const uint32_t r = slot - K;
                    mut_r_ptrs[r] = nullptr;
                    mut_r_c[r] = nullptr;
                    out_cr_bufs.emplace_back(S);
                    std::memset(out_cr_bufs.back().ptr, 0x5A, S);
                    out_cr[r] = out_cr_bufs.back().ptr;
                }
            }

            const uint32_t e_max = (R - s_actual) / 2u;
            const uint32_t e_pick =
                (e_max > 0u) ? fdp.ConsumeIntegralInRange<uint32_t>(1u, std::min(e_max, 3u)) : 0u;
            std::vector<uint32_t> corrupted;
            for (uint32_t c = 0u; c < e_pick; ++c) {
                const uint32_t start = fdp.ConsumeIntegralInRange<uint32_t>(0u, K + R - 1u);
                uint32_t slot = K + R;
                for (uint32_t step = 0u; step < K + R; ++step) {
                    const uint32_t cand = (start + step) % (K + R);
                    if (!erased_slot[cand] &&
                        std::find(corrupted.begin(), corrupted.end(), cand) == corrupted.end()) {
                        slot = cand;
                        break;
                    }
                }
                if (slot >= K + R) break;
                corrupted.push_back(slot);
                const size_t off = fdp.ConsumeIntegralInRange<size_t>(0u, S - 1u);
                const uint8_t delta = fdp.ConsumeIntegralInRange<uint8_t>(1u, 255u);
                if (slot < K) mut_o[slot].ptr[off] ^= delta;
                else          mut_r[slot - K].ptr[off] ^= delta;
            }
            std::sort(corrupted.begin(), corrupted.end());

            // Snapshot corrupted surviving parities for DATA_ONLY immutability verification.
            std::vector<std::vector<uint8_t>> pre_mut_r(R);
            for (uint32_t r = 0u; r < R; ++r) {
                pre_mut_r[r].assign(mut_r[r].ptr, mut_r[r].ptr + S);
            }

            if (s_actual == 0u && !corrupted.empty()) {
                FUZZ_CHECK(cheetah_plan_verify(plan, S, mut_o_c.data(), mut_r_c.data(),
                                               ws.ptr, ver_ws_sz) == CHEETAH_DATA_CORRUPTED);
            }

            // Test locate with potentially truncated max_locations (0..4)
            uint32_t loc_buf[4] = {0x99999999u, 0x99999999u, 0x99999999u, 0x99999999u};
            const uint32_t max_loc = fdp.ConsumeIntegralInRange<uint32_t>(0u, 4u);
            CheetahErrorReport rep{};
            rep.struct_size = sizeof(CheetahErrorReport);
            rep.max_locations = max_loc;
            rep.error_indices = (max_loc > 0u) ? loc_buf : nullptr;
            FUZZ_CHECK(cheetah_plan_locate(plan, S, mut_o_c.data(), mut_r_c.data(),
                                           &rep, ws.ptr, cor_ws_sz) == CHEETAH_SUCCESS);
            FUZZ_CHECK(rep.num_erasures == s_actual);
            FUZZ_CHECK(rep.num_errors == static_cast<uint32_t>(corrupted.size()));
            const bool expect_trunc = corrupted.size() > max_loc;
            FUZZ_CHECK(((rep.flags_out & CHEETAH_REPORT_TRUNCATED) != 0u) == expect_trunc);
            const uint32_t written =
                std::min<uint32_t>(max_loc, static_cast<uint32_t>(corrupted.size()));
            for (uint32_t i = 0u; i < written; ++i) {
                FUZZ_CHECK(loc_buf[i] == corrupted[i]);
            }
            for (uint32_t i = max_loc; i < 4u; ++i) {
                FUZZ_CHECK(loc_buf[i] == 0x99999999u);
            }

            // Test CHEETAH_CORRECT_DATA_ONLY on a copy first: repairs originals, preserves parities!
            {
                std::vector<AlignedBuf> do_o, do_r, do_out_o, do_out_r;
                do_o.reserve(K); do_r.reserve(R);
                std::vector<void*> do_o_p(K, nullptr), do_r_p(R, nullptr);
                std::vector<void*> do_oo_p(K, nullptr), do_or_p(R, nullptr);
                for (uint32_t i = 0u; i < K; ++i) {
                    do_o.emplace_back(S);
                    std::memcpy(do_o.back().ptr, mut_o[i].ptr, S);
                    if (!erased_slot[i]) {
                        do_o_p[i] = do_o.back().ptr;
                    } else {
                        do_out_o.emplace_back(S);
                        std::memset(do_out_o.back().ptr, 0xA5, S);
                        do_oo_p[i] = do_out_o.back().ptr;
                    }
                }
                for (uint32_t r = 0u; r < R; ++r) {
                    do_r.emplace_back(S);
                    std::memcpy(do_r.back().ptr, mut_r[r].ptr, S);
                    if (!erased_slot[K + r]) {
                        do_r_p[r] = do_r.back().ptr;
                    } else {
                        do_out_r.emplace_back(S);
                        std::memset(do_out_r.back().ptr, 0x5A, S);
                        do_or_p[r] = do_out_r.back().ptr;
                    }
                }
                uint32_t do_idx[4] = {0x77777777u, 0x77777777u, 0x77777777u, 0x77777777u};
                CheetahErrorReport drep{};
                drep.struct_size = sizeof(CheetahErrorReport);
                drep.max_locations = 4u;
                drep.error_indices = do_idx;
                FUZZ_CHECK(cheetah_plan_correct(plan, S, do_o_p.data(), do_r_p.data(),
                                                do_oo_p.data(), do_or_p.data(),
                                                CHEETAH_CORRECT_DATA_ONLY, &drep,
                                                ws.ptr, cor_ws_sz) == CHEETAH_SUCCESS);
                FUZZ_CHECK(drep.num_errors == static_cast<uint32_t>(corrupted.size()));
                FUZZ_CHECK(drep.num_erasures == s_actual);
                FUZZ_CHECK(drep.flags_out == 0u);
                for (uint32_t i = 0u; i < corrupted.size(); ++i) FUZZ_CHECK(do_idx[i] == corrupted[i]);
                for (uint32_t i = 0u; i < K; ++i) {
                    const void* p = erased_slot[i] ? do_oo_p[i] : do_o_p[i];
                    FUZZ_CHECK(std::memcmp(p, orig_c[i], S) == 0);
                }
                for (uint32_t r = 0u; r < R; ++r) {
                    if (!erased_slot[K + r]) {
                        FUZZ_CHECK(std::memcmp(do_r[r].ptr, pre_mut_r[r].data(), S) == 0);
                    } else {
                        const auto* rp = static_cast<const uint8_t*>(do_or_p[r]);
                        for (size_t b = 0u; b < S; ++b) FUZZ_CHECK(rp[b] == 0x5Au);
                    }
                }
            }

            // Now correct with CHEETAH_CORRECT_ALL (resetting loc_buf sentinels!) and verify full restoration!
            for (uint32_t& v : loc_buf) v = 0x88888888u;
            CheetahErrorReport rep2{};
            rep2.struct_size = sizeof(CheetahErrorReport);
            rep2.max_locations = 4u;
            rep2.error_indices = loc_buf;
            FUZZ_CHECK(cheetah_plan_correct(plan, S, mut_o_ptrs.data(), mut_r_ptrs.data(),
                                            out_co.data(), out_cr.data(), CHEETAH_CORRECT_ALL,
                                            &rep2, ws.ptr, cor_ws_sz) == CHEETAH_SUCCESS);
            FUZZ_CHECK(rep2.num_errors == static_cast<uint32_t>(corrupted.size()));
            FUZZ_CHECK(rep2.num_erasures == s_actual);
            FUZZ_CHECK(rep2.flags_out == 0u);
            for (uint32_t i = 0u; i < corrupted.size(); ++i) FUZZ_CHECK(loc_buf[i] == corrupted[i]);
            for (uint32_t i = static_cast<uint32_t>(corrupted.size()); i < 4u; ++i) {
                FUZZ_CHECK(loc_buf[i] == 0x88888888u);
            }
            for (uint32_t i = 0u; i < K; ++i) {
                const void* p = erased_slot[i] ? out_co[i] : mut_o_ptrs[i];
                FUZZ_CHECK(std::memcmp(p, orig_c[i], S) == 0);
            }
            for (uint32_t r = 0u; r < R; ++r) {
                const void* p = erased_slot[K + r] ? out_cr[r] : mut_r_ptrs[r];
                FUZZ_CHECK(std::memcmp(p, rec_c[r], S) == 0);
            }
        }
    }

    // Complete S1 -> S2 -> S1 reuse cycle on the same plan!
    FUZZ_CHECK(cheetah_plan_encode(plan, S1, orig_c.data(), rec_m.data(),
                                   ws.ptr, enc_ws_s1) == CHEETAH_SUCCESS);

    // 3d. Sparse concurrent 2-thread execution on shared const CheetahPlan* (disjoint workspaces!)
    //     Guard against exhausted fdp (requiring remaining_bytes > 0 and non-zero selector 17)
    //     and catch std::system_error so thread creation limits never trigger std::terminate.
    if (fdp.remaining_bytes() > 0u && fdp.ConsumeIntegralInRange<uint8_t>(0u, 31u) == 17u) {
        auto worker = [&](uint64_t tseed) {
            AlignedBuf tws(enc_ws_sz);
            std::vector<AlignedBuf> to;
            std::vector<AlignedBuf> tr;
            std::vector<const void*> to_c(K);
            std::vector<void*> tr_m(R);
            std::vector<const void*> tr_c(R);
            to.reserve(K);
            tr.reserve(R);
            for (uint32_t i = 0u; i < K; ++i) {
                to.emplace_back(S);
                fill_pattern(to.back().ptr, S, tseed + i * 13u);
                to_c[i] = to.back().ptr;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                tr.emplace_back(S);
                tr_m[r] = tr.back().ptr;
                tr_c[r] = tr.back().ptr;
            }
            FUZZ_CHECK(cheetah_plan_encode(plan, S, to_c.data(), tr_m.data(),
                                           tws.ptr, enc_ws_sz) == CHEETAH_SUCCESS);
            // Drop shard 0 and decode
            to_c[0] = nullptr;
            AlignedBuf rec0(S);
            std::vector<void*> out0(K, nullptr);
            out0[0] = rec0.ptr;
            FUZZ_CHECK(cheetah_plan_decode(plan, S, to_c.data(), tr_c.data(),
                                           out0.data(), tws.ptr, enc_ws_sz) == CHEETAH_SUCCESS);
            FUZZ_CHECK(std::memcmp(rec0.ptr, to[0].ptr, S) == 0);
        };
        struct ThreadJoinGuard {
            std::thread t;
            ~ThreadJoinGuard() noexcept {
                if (t.joinable()) {
                    t.join();
                }
            }
        };
        try {
            ThreadJoinGuard g1{std::thread(worker, seed ^ 0x1111ULL)};
            ThreadJoinGuard g2{std::thread(worker, seed ^ 0x2222ULL)};
        } catch (const std::system_error&) {
            // Transient OS thread-limit refusal is non-fatal in fuzzing environments.
        }
    }

    // CH-P2-10: Exercise nonzero update_workspace_bytes (R > 64 or U > 4) and GF32 (gran == 4) parity updates.
    if (fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u) == 0u) {
        const bool test_gf32 = fdp.ConsumeBool();
        const uint32_t wK = test_gf32 ? 65537u : 12u;
        const uint32_t wR = test_gf32 ? 2u : 66u;
        const size_t wS = test_gf32 ? (size_t{4u} * fdp.ConsumeIntegralInRange<size_t>(1u, 4u))
                                    : fdp.ConsumeIntegralInRange<size_t>(1u, 65u);
        PlanGuard wpg;
        const CheetahResult wrc = cheetah_plan_create(wK, wR, 64u, nullptr, &wpg.ptr);
        FUZZ_CHECK(wrc == CHEETAH_SUCCESS || wrc == CHEETAH_OUT_OF_MEMORY);
        if (wrc == CHEETAH_SUCCESS) {
            const uint32_t u_cnt = test_gf32 ? 1u : 5u;
            const size_t uws = cheetah_plan_update_workspace_bytes(wpg.ptr, wS, u_cnt);
            AlignedBuf uws_buf(std::max<size_t>(uws, 64u));
            std::vector<uint8_t> par_slab(static_cast<size_t>(wR) * wS, 0u);
            std::vector<void*> par_m(wR);
            for (uint32_t r = 0u; r < wR; ++r) par_m[r] = par_slab.data() + static_cast<size_t>(r) * wS;
            std::vector<uint8_t> d_buf(static_cast<size_t>(u_cnt) * wS, 0x5Au);
            std::vector<CheetahParityUpdate> upds(u_cnt);
            for (uint32_t u = 0u; u < u_cnt; ++u) {
                upds[u].struct_size = sizeof(CheetahParityUpdate);
                upds[u].original_index = test_gf32 ? (wK - 1u) : (u * 2u);
                upds[u].kind = CHEETAH_UPDATE_DELTA;
                upds[u].delta = d_buf.data() + static_cast<size_t>(u) * wS;
            }
            FUZZ_CHECK(cheetah_plan_update_parity_batch(wpg.ptr, wS, u_cnt, upds.data(), par_m.data(),
                                                        uws > 0u ? uws_buf.ptr : nullptr, uws) ==
                       CHEETAH_SUCCESS);
        }
    }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    static const bool s_initialized = run_preinit_and_init();
    FUZZ_CHECK(s_initialized);

    FuzzedDataProvider fdp(data, size);
    const uint8_t mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
    switch (mode) {
        case 0:
            fuzz_metadata_and_hostile_create(fdp);
            break;
        case 1:
            fuzz_hostile_plan_ops(fdp);
            break;
        case 2:
            fuzz_valid_lifecycle(fdp);
            break;
        case 3:
        default:
            fuzz_metadata_and_hostile_create(fdp);
            fuzz_hostile_plan_ops(fdp);
            fuzz_valid_lifecycle(fdp);
            break;
    }
    return 0;
}
