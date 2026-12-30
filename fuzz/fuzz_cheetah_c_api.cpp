// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Exhaustive CHEETAH_2.0 C ABI Contract & Hostile-Input Fuzzer.
// Exercises ALL 27/27 exported functions in include/cheetah.h (cmake/cheetah.map):
//   1. cheetah_detected_isa            15. cheetah_plan_isa
//   2. cheetah_options_default         16. cheetah_plan_engine_detail
//   3. cheetah_result_string           17. cheetah_plan_original_count
//   4. cheetah_engine_name             18. cheetah_plan_recovery_count
//   5. cheetah_isa_name                19. cheetah_plan_num_threads
//   6. cheetah_alignment               20. cheetah_plan_granularity
//   7. cheetah_alloc_aligned           21. cheetah_plan_scratch_bytes
//   8. cheetah_free_aligned            22. cheetah_plan_encode
//   9. cheetah_thread_pool_create      23. cheetah_plan_recover
//  10. cheetah_thread_pool_destroy     24. cheetah_plan_verify
//  11. cheetah_thread_pool_num_threads 25. cheetah_plan_locate
//  12. cheetah_plan_create             26. cheetah_plan_correct
//  13. cheetah_plan_destroy            27. cheetah_plan_update_parity
//  14. cheetah_plan_engine
//
// Restored coverage invariants:
//   - Near-UINTPTR_MAX wrapping pointer/workspace/report/update spans
//   - Hostile CheetahErrorReport layouts (NULL, max_locations > 0 && error_indices == NULL,
//     overlapping shard/table/mask/plan/workspace, and CHEETAH_REPORT_TRUNCATED 0/1-slot caps)
//   - Byte-exact before/after buffer & sentinel immutability snapshots on EVERY rejected call
//   - Read-only input deduplication, cross-size (S1 -> S2) plan reuse, shared CheetahThreadPool,
//     CHEETAH_CORRECT_COLLABORATIVE_IRS (incl. pre-retry bounded-distance immutability),
//     CHEETAH_FLAG_PREVALIDATED, and GF(2^32) (N > 65536) + non-zero-scratch parity updates.

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <system_error>
#include <thread>
#include <vector>

#include "cheetah.h"
#include "cheetah/scrub.h"

// Fixed-width CHEETAH_2.0 ABI layout checks.
static_assert(sizeof(CheetahResult) == 4u, "CheetahResult must be 4 bytes");
static_assert(sizeof(CheetahEngine) == 4u, "CheetahEngine must be 4 bytes");
static_assert(sizeof(CheetahCpuIsa) == 4u, "CheetahCpuIsa must be 4 bytes");
static_assert(sizeof(CheetahNtPolicy) == 4u, "CheetahNtPolicy must be 4 bytes");
static_assert(sizeof(CheetahOptions) == (sizeof(void*) == 4u ? 28u : 32u),
              "CheetahOptions ABI size mismatch");
static_assert(offsetof(CheetahOptions, pool) == 24u, "CheetahOptions.pool offset");
static_assert(sizeof(CheetahErrorReport) == (sizeof(void*) == 4u ? 20u : 24u),
              "CheetahErrorReport ABI size mismatch");
static_assert(sizeof(CheetahParityUpdate) == (sizeof(void*) == 4u ? 12u : 24u),
              "CheetahParityUpdate ABI size mismatch");
static_assert(CHEETAH_OP_ALL == 0x3Fu, "CHEETAH_OP_ALL == 0x3F");
static_assert(CHEETAH_FLAG_PREVALIDATED == 0x80u, "CHEETAH_FLAG_PREVALIDATED == 0x80");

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
    ~AlignedBuf() noexcept { cheetah_free_aligned(ptr); }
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
    ~PlanGuard() noexcept { cheetah_plan_destroy(ptr); }
    PlanGuard() = default;
    PlanGuard(const PlanGuard&) = delete;
    PlanGuard& operator=(const PlanGuard&) = delete;
};

struct PoolGuard {
    CheetahThreadPool* ptr = nullptr;
    ~PoolGuard() noexcept { cheetah_thread_pool_destroy(ptr); }
    PoolGuard() = default;
    PoolGuard(const PoolGuard&) = delete;
    PoolGuard& operator=(const PoolGuard&) = delete;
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

bool is_supported_isa(CheetahCpuIsa isa) noexcept {
    return std::find(g_supported_isas.begin(), g_supported_isas.end(), isa) !=
           g_supported_isas.end();
}

bool run_startup_checks() noexcept {
    FUZZ_CHECK(cheetah_alignment() == CHEETAH_ALIGNMENT);
    FUZZ_CHECK(CHEETAH_VERSION_MAJOR == 3u && CHEETAH_API_VERSION == 2u);

    const CheetahCpuIsa det = cheetah_detected_isa();
    FUZZ_CHECK(det >= CHEETAH_ISA_SCALAR && det <= CHEETAH_ISA_SVE2);
    FUZZ_CHECK(cheetah_isa_name(det) != nullptr);
    FUZZ_CHECK(cheetah_alloc_aligned(0u) == nullptr);
    FUZZ_CHECK(cheetah_alloc_aligned(std::numeric_limits<size_t>::max()) == nullptr);
    cheetah_free_aligned(nullptr);
    cheetah_plan_destroy(nullptr);
    cheetah_thread_pool_destroy(nullptr);
    FUZZ_CHECK(cheetah_thread_pool_num_threads(nullptr) == 0u);

    constexpr std::array<CheetahCpuIsa, 9> kAllIsas = {
        CHEETAH_ISA_SCALAR,      CHEETAH_ISA_SSSE3,       CHEETAH_ISA_AVX2,
        CHEETAH_ISA_AVX512,      CHEETAH_ISA_AVX2_GFNI,   CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_NEON,        CHEETAH_ISA_NEON_SHA3,   CHEETAH_ISA_SVE2,
    };
    for (CheetahCpuIsa isa : kAllIsas) {
        CheetahOptions opts = cheetah_options_default();
        opts.cpu_isa = isa;
        PlanGuard pg;
        const CheetahResult rc = cheetah_plan_create(4u, 2u, &opts, &pg.ptr);
        if (rc == CHEETAH_SUCCESS) {
            FUZZ_CHECK(pg.ptr != nullptr && cheetah_plan_isa(pg.ptr) == isa);
            const CheetahEngine eng = cheetah_plan_engine(pg.ptr);
            FUZZ_CHECK(eng >= CHEETAH_ENGINE_DIRECT && eng <= CHEETAH_ENGINE_PHILCH32);
            g_supported_isas.push_back(isa);
        } else {
            FUZZ_CHECK(rc == CHEETAH_PLATFORM_UNSUPPORTED && pg.ptr == nullptr);
        }
    }
    FUZZ_CHECK(!g_supported_isas.empty() && g_supported_isas[0] == CHEETAH_ISA_SCALAR);
    return true;
}

void fuzz_metadata_and_hostile_create(FuzzedDataProvider& fdp) noexcept {
    // Enum stringifiers on arbitrary int32 values must never return NULL or empty.
    const int32_t rand_rc = fdp.ConsumeIntegral<int32_t>();
    const char* rs = cheetah_result_string(static_cast<CheetahResult>(rand_rc));
    FUZZ_CHECK(rs != nullptr && rs[0] != '\0');
    const char* es = cheetah_engine_name(static_cast<CheetahEngine>(fdp.ConsumeIntegral<uint32_t>()));
    FUZZ_CHECK(es != nullptr && es[0] != '\0');
    const char* is = cheetah_isa_name(static_cast<CheetahCpuIsa>(fdp.ConsumeIntegral<uint32_t>()));
    FUZZ_CHECK(is != nullptr && is[0] != '\0');

    // Null plan accessors (including cheetah_plan_engine & cheetah_plan_isa)
    FUZZ_CHECK(cheetah_plan_engine(nullptr) == CHEETAH_ENGINE_AUTO);
    FUZZ_CHECK(cheetah_plan_isa(nullptr) == CHEETAH_ISA_AUTO);
    FUZZ_CHECK(cheetah_plan_original_count(nullptr) == 0u);
    FUZZ_CHECK(cheetah_plan_recovery_count(nullptr) == 0u);
    FUZZ_CHECK(cheetah_plan_granularity(nullptr) == 0u);
    FUZZ_CHECK(cheetah_plan_num_threads(nullptr) == 0u);
    const char* nd = cheetah_plan_engine_detail(nullptr);
    FUZZ_CHECK(nd != nullptr);

    // ThreadPool hostile & valid creation
    FUZZ_CHECK(cheetah_thread_pool_create(2u, 0u, nullptr) == CHEETAH_INVALID_ARGUMENT);
    {
        PoolGuard poolg;
        const uint32_t req_t = fdp.ConsumeIntegralInRange<uint32_t>(0u, 4u);
        const uint32_t spin = fdp.ConsumeBool() ? 0u : CHEETAH_SPIN_HOLD_OFF;
        FUZZ_CHECK(cheetah_thread_pool_create(req_t, spin, &poolg.ptr) == CHEETAH_SUCCESS);
        FUZZ_CHECK(poolg.ptr != nullptr && cheetah_thread_pool_num_threads(poolg.ptr) >= 1u);
    }

    // Hostile (K, R) & out_plan == nullptr
    FUZZ_CHECK(cheetah_plan_create(4u, 2u, nullptr, nullptr) == CHEETAH_INVALID_ARGUMENT);
    {
        PlanGuard pg;
        pg.ptr = reinterpret_cast<CheetahPlan*>(uintptr_t{0x1});
        FUZZ_CHECK(cheetah_plan_create(0u, 2u, nullptr, &pg.ptr) == CHEETAH_INVALID_COUNTS);
        FUZZ_CHECK(pg.ptr == nullptr);
        FUZZ_CHECK(cheetah_plan_create(CHEETAH_MAX_SHARDS + 1u, 1u, nullptr, &pg.ptr) ==
                   CHEETAH_INVALID_COUNTS);
        FUZZ_CHECK(pg.ptr == nullptr);
        FUZZ_CHECK(cheetah_plan_create(CHEETAH_MAX_SHARDS, 1u, nullptr, &pg.ptr) ==
                   CHEETAH_INVALID_COUNTS);
        FUZZ_CHECK(pg.ptr == nullptr);
        FUZZ_CHECK(cheetah_plan_create(0xFFFFFFFFu, 2u, nullptr, &pg.ptr) ==
                   CHEETAH_INVALID_COUNTS);
        FUZZ_CHECK(pg.ptr == nullptr);
    }

    // Hostile CheetahOptions (out-of-range engine/ISA/nt_policy, domain violations)
    {
        CheetahOptions bad_opts = cheetah_options_default();
        const uint8_t kind = fdp.ConsumeIntegralInRange<uint8_t>(0u, 6u);
        uint32_t k = 4u, r = 2u;
        CheetahResult expected_rc = CHEETAH_INVALID_ARGUMENT;
        switch (kind) {
            case 0:
                bad_opts.engine = static_cast<CheetahEngine>(
                    fdp.ConsumeIntegralInRange<uint32_t>(5u, 0xFFFFFFFFu));
                break;
            case 1:
                bad_opts.cpu_isa = static_cast<CheetahCpuIsa>(
                    fdp.ConsumeIntegralInRange<uint32_t>(10u, 0xFFFFFFFFu));
                break;
            case 2:
                bad_opts.nt_policy = static_cast<CheetahNtPolicy>(
                    fdp.ConsumeIntegralInRange<uint32_t>(3u, 0xFFFFFFFFu));
                break;
            case 3:
                bad_opts.engine = CHEETAH_ENGINE_GF256_LCH;
                k = 200u;
                r = 57u;  // N = 257 > 256
                expected_rc = CHEETAH_UNSUPPORTED;
                break;
            case 4:
                bad_opts.engine = fdp.ConsumeBool() ? CHEETAH_ENGINE_DIRECT : CHEETAH_ENGINE_PHILCH16;
                k = 65536u;
                r = 1u;  // N = 65537 > 65536
                expected_rc = CHEETAH_UNSUPPORTED;
                break;
            case 5:
                bad_opts.engine = CHEETAH_ENGINE_PHILCH16;
                bad_opts.hint_shard_bytes = 63u;  // Odd hint rejected on GF(2^16) granularity == 2
                expected_rc = CHEETAH_INVALID_SIZE;
                break;
            case 6:
            default:
                bad_opts.cpu_isa = is_supported_isa(CHEETAH_ISA_NEON) ? CHEETAH_ISA_AVX512_GFNI
                                                                      : CHEETAH_ISA_NEON;
                if (!is_supported_isa(bad_opts.cpu_isa)) {
                    expected_rc = CHEETAH_PLATFORM_UNSUPPORTED;
                } else {
                    bad_opts.nt_policy = static_cast<CheetahNtPolicy>(99u);
                    expected_rc = CHEETAH_INVALID_ARGUMENT;
                }
                break;
        }
        PlanGuard pg;
        const CheetahResult rc = cheetah_plan_create(k, r, &bad_opts, &pg.ptr);
        FUZZ_CHECK(rc == expected_rc && pg.ptr == nullptr);
    }
}

void fuzz_hostile_plan_ops(FuzzedDataProvider& fdp) noexcept {
    const bool use_gf16 = fdp.ConsumeBool();
    const uint32_t K = use_gf16 ? fdp.ConsumeIntegralInRange<uint32_t>(4u, 16u)
                                : fdp.ConsumeIntegralInRange<uint32_t>(1u, 16u);
    const uint32_t R = use_gf16 ? fdp.ConsumeIntegralInRange<uint32_t>(1u, 8u)
                                : fdp.ConsumeIntegralInRange<uint32_t>(0u, 8u);
    const uint32_t N = K + R;

    CheetahOptions opts = cheetah_options_default();
    opts.engine = use_gf16 ? CHEETAH_ENGINE_PHILCH16
                           : static_cast<CheetahEngine>(fdp.ConsumeIntegralInRange<uint32_t>(0u, 3u));
    opts.cpu_isa = g_supported_isas[fdp.ConsumeIntegralInRange<size_t>(0u, g_supported_isas.size() - 1u)];
    opts.num_threads = fdp.ConsumeIntegralInRange<uint32_t>(0u, 2u);
    opts.nt_policy = static_cast<CheetahNtPolicy>(fdp.ConsumeIntegralInRange<uint32_t>(0u, 2u));

    PlanGuard pg;
    FUZZ_CHECK(cheetah_plan_create(K, R, &opts, &pg.ptr) == CHEETAH_SUCCESS && pg.ptr != nullptr);
    const CheetahPlan* plan = pg.ptr;

    // Validate all plan metadata accessors
    const CheetahEngine res_eng = cheetah_plan_engine(plan);
    FUZZ_CHECK(res_eng >= CHEETAH_ENGINE_DIRECT && res_eng <= CHEETAH_ENGINE_PHILCH32);
    if (opts.engine != CHEETAH_ENGINE_AUTO) {
        FUZZ_CHECK(res_eng == opts.engine);
    }
    FUZZ_CHECK(cheetah_plan_isa(plan) == opts.cpu_isa);
    FUZZ_CHECK(cheetah_plan_original_count(plan) == K);
    FUZZ_CHECK(cheetah_plan_recovery_count(plan) == R);
    FUZZ_CHECK(cheetah_plan_num_threads(plan) >= 1u);
    const char* det_str = cheetah_plan_engine_detail(plan);
    FUZZ_CHECK(det_str != nullptr && det_str[0] != '\0');

    const size_t gran = cheetah_plan_granularity(plan);
    FUZZ_CHECK(gran == 1u || gran == 2u || gran == 4u);
    const std::array<size_t, 6> kSizes = {gran, 3u * gran, 17u * gran, 64u, 65u * gran, 256u};
    const size_t S = kSizes[fdp.ConsumeIntegralInRange<size_t>(0u, kSizes.size() - 1u)];

    // Scratch query edge cases
    constexpr size_t kOverMaxBuf = std::numeric_limits<size_t>::max() / size_t{4u} + 1u;
    size_t out_ws = 123u;
    FUZZ_CHECK(cheetah_plan_scratch_bytes(nullptr, S, CHEETAH_OP_ALL, 0u, &out_ws) ==
               CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ALL, 0u, nullptr) ==
               CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, 0x8000u, 0u, &out_ws) ==
               CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, 0u, CHEETAH_OP_ENCODE, 0u, &out_ws) ==
               CHEETAH_INVALID_SIZE);
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, kOverMaxBuf, CHEETAH_OP_ENCODE, 0u, &out_ws) ==
               CHEETAH_INVALID_SIZE);
    if (gran > 1u) {
        FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S + 1u, CHEETAH_OP_ENCODE, 0u, &out_ws) ==
                   CHEETAH_INVALID_SIZE);
    }

    size_t enc_ws = 0u, rec_ws = 0u, ver_ws = 0u, cor_ws = 0u, upd_ws = 0u, all_ws = 0u;
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ENCODE, 0u, &enc_ws) == CHEETAH_SUCCESS);
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_RECOVER, 0u, &rec_ws) == CHEETAH_SUCCESS);
    const CheetahResult exp_r_op = (R == 0u) ? CHEETAH_UNSUPPORTED : CHEETAH_SUCCESS;
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_VERIFY, 0u, &ver_ws) == exp_r_op);
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_ws) ==
               exp_r_op);
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_UPDATE, K + 1u, &upd_ws) == CHEETAH_INVALID_ARGUMENT);
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_UPDATE, std::min<uint32_t>(K, 4u), &upd_ws) ==
               CHEETAH_SUCCESS);
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ALL, K, &all_ws) == CHEETAH_SUCCESS);
    FUZZ_CHECK(upd_ws == 0u);
    FUZZ_CHECK(all_ws >= std::max({enc_ws, rec_ws, ver_ws, cor_ws}));

    std::vector<AlignedBuf> orig_bufs, rec_bufs;
    orig_bufs.reserve(K);
    rec_bufs.reserve(R);
    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();
    for (uint32_t i = 0u; i < K; ++i) {
        orig_bufs.emplace_back(S + 64u);
        fill_pattern(orig_bufs.back().ptr, S + 64u, seed + i * 17u);
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rec_bufs.emplace_back(S + 64u);
        std::memset(rec_bufs.back().ptr, 0xDD, S + 64u);
    }
    AlignedBuf ws(std::max<size_t>(all_ws, 128u) + 64u);

    std::vector<const void*> orig_c(K);
    std::vector<void*> rec_m(R);
    std::vector<const void*> rec_c(R);
    std::vector<void*> shards_rw(N);
    std::vector<const void*> shards_ro(N);
    std::vector<uint8_t> no_erased(N, 0u);
    for (uint32_t i = 0u; i < K; ++i) {
        orig_c[i] = orig_bufs[i].ptr;
        shards_rw[i] = orig_bufs[i].ptr;
        shards_ro[i] = orig_bufs[i].ptr;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rec_m[r] = rec_bufs[r].ptr;
        rec_c[r] = rec_bufs[r].ptr;
        shards_rw[K + r] = rec_bufs[r].ptr;
        shards_ro[K + r] = rec_bufs[r].ptr;
    }

    FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), R > 0u ? rec_m.data() : nullptr,
                                   enc_ws > 0u ? ws.ptr : nullptr, enc_ws) == CHEETAH_SUCCESS);

    // Byte-exact snapshot of ALL data + parity buffers (including +64B tail sentinels) so we verify
    // zero output/input mutations across EVERY rejected call below!
    std::vector<std::vector<uint8_t>> orig_snap(K), rec_snap(R);
    for (uint32_t i = 0u; i < K; ++i) {
        orig_snap[i].assign(orig_bufs[i].ptr, orig_bufs[i].ptr + S + 64u);
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rec_snap[r].assign(rec_bufs[r].ptr, rec_bufs[r].ptr + S + 64u);
    }
    auto check_buffers_untouched = [&]() noexcept {
        for (uint32_t i = 0u; i < K; ++i) {
            FUZZ_CHECK(std::memcmp(orig_bufs[i].ptr, orig_snap[i].data(), S + 64u) == 0);
        }
        for (uint32_t r = 0u; r < R; ++r) {
            FUZZ_CHECK(std::memcmp(rec_bufs[r].ptr, rec_snap[r].data(), S + 64u) == 0);
        }
    };

    // 1. Misaligned workspace rejection + immutability
    const size_t mis_off = fdp.ConsumeIntegralInRange<size_t>(1u, 63u);
    if (R > 0u) {
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), rec_m.data(),
                                       ws.ptr + mis_off, ws.bytes - 64u) == CHEETAH_BAD_ALIGNMENT);
        uint8_t valid = 0x7Eu;
        FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(), &valid,
                                       ws.ptr + mis_off, ws.bytes - 64u) == CHEETAH_BAD_ALIGNMENT);
        FUZZ_CHECK(valid == 0x7Eu);
        FUZZ_CHECK(cheetah_plan_recover(plan, S, shards_rw.data(), no_erased.data(),
                                        CHEETAH_RECOVER_DATA_ONLY,
                                        ws.ptr + mis_off, ws.bytes - 64u) == CHEETAH_BAD_ALIGNMENT);
        CheetahErrorReport rep{};
        FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), nullptr, &rep,
                                       ws.ptr + mis_off, ws.bytes - 64u) == CHEETAH_BAD_ALIGNMENT);
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), nullptr,
                                        CHEETAH_CORRECT_DATA_ONLY, &rep,
                                        ws.ptr + mis_off, ws.bytes - 64u) == CHEETAH_BAD_ALIGNMENT);
        CheetahParityUpdate u0{orig_bufs[0].ptr, orig_bufs[0].ptr, 0u};
        FUZZ_CHECK(cheetah_plan_update_parity(plan, S, &u0, 1u, rec_m.data(),
                                              ws.ptr + mis_off, ws.bytes - 64u) == CHEETAH_BAD_ALIGNMENT);
        check_buffers_untouched();
    }

    // 2. Undersized workspace rejection whenever required scratch > 0
    if (enc_ws > 0u) {
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), rec_m.data(),
                                       ws.ptr, enc_ws - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);
    }
    if (R > 0u && cor_ws > 0u) {
        CheetahErrorReport rep{};
        FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), nullptr, &rep,
                                       ws.ptr, cor_ws - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), nullptr,
                                        CHEETAH_CORRECT_ALL, &rep,
                                        ws.ptr, cor_ws - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);
    }
    check_buffers_untouched();

    // 3. Near-UINTPTR_MAX wrapping pointer / workspace / report / update spans (must reject without deref!)
    if (R > 0u && S >= 2u) {
        void* wrap_shard = reinterpret_cast<void*>(std::numeric_limits<uintptr_t>::max() - (S / 2u));
        void* wrap_ws64 = reinterpret_cast<void*>(~uintptr_t{63u});  // 64B-aligned, wraps on + 128!

        std::vector<const void*> bad_orig = orig_c;
        bad_orig[0] = wrap_shard;
        FUZZ_CHECK(cheetah_plan_encode(plan, S, bad_orig.data(), rec_m.data(),
                                       ws.ptr, ws.bytes) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), rec_m.data(),
                                       wrap_ws64, 128u) == CHEETAH_INVALID_ARGUMENT);

        uint8_t valid = 0x7Eu;
        FUZZ_CHECK(cheetah_plan_verify(plan, S, bad_orig.data(), rec_c.data(), &valid,
                                       ws.ptr, ver_ws) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(valid == 0x7Eu);

        std::vector<void*> bad_rw = shards_rw;
        bad_rw[0] = wrap_shard;
        FUZZ_CHECK(cheetah_plan_recover(plan, S, bad_rw.data(), no_erased.data(),
                                        CHEETAH_RECOVER_DATA_ONLY, ws.ptr, rec_ws) ==
                   CHEETAH_INVALID_ARGUMENT);

        std::vector<const void*> bad_ro = shards_ro;
        bad_ro[0] = wrap_shard;
        CheetahErrorReport rep{};
        FUZZ_CHECK(cheetah_plan_locate(plan, S, bad_ro.data(), nullptr, &rep,
                                       ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_correct(plan, S, bad_rw.data(), nullptr,
                                        CHEETAH_CORRECT_ALL, &rep, ws.ptr, cor_ws) ==
                   CHEETAH_INVALID_ARGUMENT);

        // Wrapping error_indices span
        CheetahErrorReport wrap_rep{};
        wrap_rep.error_indices = reinterpret_cast<uint32_t*>(~uintptr_t{3u});
        wrap_rep.max_locations = 4u;
        FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), nullptr, &wrap_rep,
                                       ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), nullptr,
                                        CHEETAH_CORRECT_ALL, &wrap_rep, ws.ptr, cor_ws) ==
                   CHEETAH_INVALID_ARGUMENT);

        // Wrapping update descriptor pointer
        CheetahParityUpdate wrap_upd{nullptr, wrap_shard, 0u};
        FUZZ_CHECK(cheetah_plan_update_parity(plan, S, &wrap_upd, 1u, rec_m.data(),
                                              nullptr, 0u) == CHEETAH_INVALID_ARGUMENT);
        check_buffers_untouched();
    }

    // 4. Hostile CheetahErrorReport layouts, aliasing/overlap, excess erasures, and bad update descriptors
    if (R > 0u) {
        std::vector<void*> alias_rec = rec_m;
        alias_rec[0] = orig_bufs[0].ptr;
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), alias_rec.data(),
                                       ws.ptr, ws.bytes) == CHEETAH_INVALID_ARGUMENT);
        if (R >= 2u && S > 1u) {
            // Partial +1 B overlap between parity outputs
            alias_rec = rec_m;
            alias_rec[1] = static_cast<uint8_t*>(alias_rec[0]) + 1u;
            FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), alias_rec.data(),
                                           ws.ptr, ws.bytes) == CHEETAH_INVALID_ARGUMENT);
        }
        if (enc_ws > 0u) {
            alias_rec = rec_m;
            alias_rec[0] = ws.ptr;
            FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), alias_rec.data(),
                                           ws.ptr, enc_ws) == CHEETAH_INVALID_ARGUMENT);
        }
        uint8_t* alias_valid = orig_bufs[0].ptr;
        FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(),
                                       nullptr, ws.ptr, ver_ws) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(),
                                       alias_valid, ws.ptr, ver_ws) == CHEETAH_INVALID_ARGUMENT);

        // Excess erasures (R + 1 <= N) must return CHEETAH_NEED_MORE_DATA with 0 mutations!
        if (R + 1u <= N) {
            std::vector<uint8_t> excess_er(N, 0u);
            for (uint32_t i = 0u; i < R + 1u; ++i) excess_er[i] = 1u;
            FUZZ_CHECK(cheetah_plan_recover(plan, S, shards_rw.data(), excess_er.data(),
                                            CHEETAH_RECOVER_ALL, ws.ptr, rec_ws) ==
                       CHEETAH_NEED_MORE_DATA);
            CheetahErrorReport rep_ex{};
            FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), excess_er.data(), &rep_ex,
                                           ws.ptr, cor_ws) == CHEETAH_NEED_MORE_DATA);
            FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), excess_er.data(),
                                            CHEETAH_CORRECT_ALL, &rep_ex, ws.ptr, cor_ws) ==
                       CHEETAH_NEED_MORE_DATA);
        }

        // Hostile CheetahErrorReport: NULL report on locate, max_locations > 0 && error_indices == NULL,
        // report struct overlapping shard[0], and error_indices overlapping shard[0] / workspace!
        FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), nullptr, nullptr,
                                       ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
        CheetahErrorReport bad_rep{};
        bad_rep.error_indices = nullptr;
        bad_rep.max_locations = 2u;
        FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), nullptr, &bad_rep,
                                       ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), nullptr,
                                        CHEETAH_CORRECT_ALL, &bad_rep, ws.ptr, cor_ws) ==
                   CHEETAH_INVALID_ARGUMENT);

        CheetahErrorReport alias_idx_rep{};
        alias_idx_rep.error_indices = reinterpret_cast<uint32_t*>(orig_bufs[0].ptr);
        alias_idx_rep.max_locations = 1u;
        FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), nullptr, &alias_idx_rep,
                                       ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), nullptr,
                                        CHEETAH_CORRECT_ALL, &alias_idx_rep, ws.ptr, cor_ws) ==
                   CHEETAH_INVALID_ARGUMENT);
        if (cor_ws >= sizeof(uint32_t)) {
            alias_idx_rep.error_indices = reinterpret_cast<uint32_t*>(ws.ptr);
            FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), nullptr, &alias_idx_rep,
                                           ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
            FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), nullptr,
                                            CHEETAH_CORRECT_ALL, &alias_idx_rep, ws.ptr, cor_ws) ==
                       CHEETAH_INVALID_ARGUMENT);
        }
        // R2-P1-24: error_indices & out_report overlapping pointer table, erased mask, and plan handle!
        alias_idx_rep.error_indices = reinterpret_cast<uint32_t*>(shards_ro.data());
        FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), no_erased.data(), &alias_idx_rep,
                                       ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
        alias_idx_rep.error_indices = reinterpret_cast<uint32_t*>(shards_rw.data());
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), no_erased.data(),
                                        CHEETAH_CORRECT_ALL, &alias_idx_rep, ws.ptr, cor_ws) ==
                   CHEETAH_INVALID_ARGUMENT);
        alias_idx_rep.error_indices = reinterpret_cast<uint32_t*>(no_erased.data());
        FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), no_erased.data(), &alias_idx_rep,
                                       ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), no_erased.data(),
                                        CHEETAH_CORRECT_ALL, &alias_idx_rep, ws.ptr, cor_ws) ==
                   CHEETAH_INVALID_ARGUMENT);
        alias_idx_rep.error_indices = reinterpret_cast<uint32_t*>(const_cast<CheetahPlan*>(plan));
        FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), no_erased.data(), &alias_idx_rep,
                                       ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), no_erased.data(),
                                        CHEETAH_CORRECT_ALL, &alias_idx_rep, ws.ptr, cor_ws) ==
                   CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), no_erased.data(),
                                       reinterpret_cast<CheetahErrorReport*>(const_cast<CheetahPlan*>(plan)),
                                       ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), no_erased.data(),
                                        CHEETAH_CORRECT_ALL,
                                        reinterpret_cast<CheetahErrorReport*>(const_cast<CheetahPlan*>(plan)),
                                        ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
        {
            // Embed all-zero CheetahErrorReport (error_indices=nullptr, max_locations=0) at slot N-1
            // where shard N-1 (parity) is erased (ptr == nullptr), so both ro_tbl/rw_tbl and *rep_in_tbl
            // are 100% well-formed while overlapping by sizeof(void*) bytes!
            alignas(CheetahErrorReport) std::vector<uint8_t> tbl_arena(
                N * sizeof(void*) + sizeof(CheetahErrorReport), 0u);
            std::vector<uint8_t> er_last(N, 0u);
            er_last[N - 1u] = 1u;
            auto* ro_tbl = reinterpret_cast<const void**>(tbl_arena.data());
            for (uint32_t i = 0u; i + 1u < N; ++i) ro_tbl[i] = shards_ro[i];
            ro_tbl[N - 1u] = nullptr;
            auto* rep_in_tbl = reinterpret_cast<CheetahErrorReport*>(
                tbl_arena.data() + (N - 1u) * sizeof(void*));
            std::vector<uint8_t> tbl_snap = tbl_arena;
            FUZZ_CHECK(cheetah_plan_locate(plan, S, ro_tbl, er_last.data(), rep_in_tbl,
                                           ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
            FUZZ_CHECK(tbl_arena == tbl_snap);

            std::fill(tbl_arena.begin(), tbl_arena.end(), uint8_t{0u});
            auto* rw_tbl = reinterpret_cast<void**>(tbl_arena.data());
            for (uint32_t i = 0u; i + 1u < N; ++i) rw_tbl[i] = shards_rw[i];
            rw_tbl[N - 1u] = nullptr;
            rep_in_tbl = reinterpret_cast<CheetahErrorReport*>(
                tbl_arena.data() + (N - 1u) * sizeof(void*));
            tbl_snap = tbl_arena;
            FUZZ_CHECK(cheetah_plan_correct(plan, S, rw_tbl, er_last.data(),
                                            CHEETAH_CORRECT_DATA_ONLY, rep_in_tbl,
                                            ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
            FUZZ_CHECK(tbl_arena == tbl_snap);

            alignas(CheetahErrorReport) std::vector<uint8_t> er_arena(
                std::max<size_t>(N, sizeof(CheetahErrorReport)), 0u);
            const std::vector<uint8_t> er_zero = er_arena;
            auto* rep_in_er = reinterpret_cast<CheetahErrorReport*>(er_arena.data());
            FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), er_arena.data(), rep_in_er,
                                           ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
            FUZZ_CHECK(er_arena == er_zero);
            FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), er_arena.data(),
                                            CHEETAH_CORRECT_ALL, rep_in_er,
                                            ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
            FUZZ_CHECK(er_arena == er_zero);
        }
        if (S >= sizeof(CheetahErrorReport)) {
            auto* rep_in_shard = reinterpret_cast<CheetahErrorReport*>(orig_bufs[0].ptr);
            CheetahErrorReport saved_bytes{};
            std::memcpy(&saved_bytes, rep_in_shard, sizeof(CheetahErrorReport));
            std::memset(rep_in_shard, 0, sizeof(CheetahErrorReport));
            FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), nullptr, rep_in_shard,
                                           ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
            FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), nullptr,
                                            CHEETAH_CORRECT_ALL, rep_in_shard,
                                            ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
            // R2-P1-24: Verify neither call mutated the embedded zeroed report OR the rest of shard 0
            // BEFORE restoring saved_bytes!
            for (size_t b = 0u; b < sizeof(CheetahErrorReport); ++b) {
                FUZZ_CHECK(orig_bufs[0].ptr[b] == 0u);
            }
            if (S > sizeof(CheetahErrorReport)) {
                FUZZ_CHECK(std::memcmp(orig_bufs[0].ptr + sizeof(CheetahErrorReport),
                                       orig_snap[0].data() + sizeof(CheetahErrorReport),
                                       S - sizeof(CheetahErrorReport)) == 0);
            }
            std::memcpy(rep_in_shard, &saved_bytes, sizeof(CheetahErrorReport));
        }

        // Invalid flags on recover & correct
        FUZZ_CHECK(cheetah_plan_recover(plan, S, shards_rw.data(), no_erased.data(),
                                        0x4000u, ws.ptr, rec_ws) == CHEETAH_INVALID_ARGUMENT);
        CheetahErrorReport rep{};
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), nullptr,
                                        0x4000u, &rep, ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);

        // Hostile update_parity rejections (out-of-range index, NULL new_data, input aliasing parity)
        CheetahParityUpdate bad_u1{nullptr, orig_bufs[0].ptr, K};
        FUZZ_CHECK(cheetah_plan_update_parity(plan, S, &bad_u1, 1u, rec_m.data(),
                                              nullptr, 0u) == CHEETAH_INVALID_ARGUMENT);
        CheetahParityUpdate bad_u2{orig_bufs[0].ptr, nullptr, 0u};
        FUZZ_CHECK(cheetah_plan_update_parity(plan, S, &bad_u2, 1u, rec_m.data(),
                                              nullptr, 0u) == CHEETAH_INVALID_ARGUMENT);
        CheetahParityUpdate bad_u3{rec_m[0], orig_bufs[0].ptr, 0u};
        FUZZ_CHECK(cheetah_plan_update_parity(plan, S, &bad_u3, 1u, rec_m.data(),
                                              nullptr, 0u) == CHEETAH_INVALID_ARGUMENT);
        CheetahParityUpdate bad_u4{orig_bufs[0].ptr, rec_m[0], 0u};
        FUZZ_CHECK(cheetah_plan_update_parity(plan, S, &bad_u4, 1u, rec_m.data(),
                                              nullptr, 0u) == CHEETAH_INVALID_ARGUMENT);
        check_buffers_untouched();

        // 5. Read-only input deduplication MUST SUCCEED:
        //    - All K input pointers identical on encode & verify
        //    - old_data == new_data zero-delta replacement on update_parity (leaves parity unchanged!)
        std::vector<const void*> dedup_orig(K, orig_bufs[0].ptr);
        std::vector<AlignedBuf> dedup_par_bufs;
        std::vector<void*> dedup_par_m(R);
        std::vector<const void*> dedup_par_c(R);
        dedup_par_bufs.reserve(R);
        for (uint32_t r = 0u; r < R; ++r) {
            dedup_par_bufs.emplace_back(S);
            dedup_par_m[r] = dedup_par_bufs.back().ptr;
            dedup_par_c[r] = dedup_par_bufs.back().ptr;
        }
        FUZZ_CHECK(cheetah_plan_encode(plan, S, dedup_orig.data(), dedup_par_m.data(),
                                       enc_ws > 0u ? ws.ptr : nullptr, enc_ws) == CHEETAH_SUCCESS);
        uint8_t dedup_valid = 0u;
        FUZZ_CHECK(cheetah_plan_verify(plan, S, dedup_orig.data(), dedup_par_c.data(), &dedup_valid,
                                       ver_ws > 0u ? ws.ptr : nullptr, ver_ws) == CHEETAH_SUCCESS);
        FUZZ_CHECK(dedup_valid == 1u);

        CheetahParityUpdate noop_upd{orig_bufs[0].ptr, orig_bufs[0].ptr, 0u};
        FUZZ_CHECK(cheetah_plan_update_parity(plan, S, &noop_upd, 1u, rec_m.data(),
                                              nullptr, 0u) == CHEETAH_SUCCESS);
        check_buffers_untouched();
    }
}

void fuzz_valid_lifecycle(FuzzedDataProvider& fdp) noexcept {
    const uint32_t K = fdp.ConsumeIntegralInRange<uint32_t>(2u, 20u);
    const uint32_t R = fdp.ConsumeIntegralInRange<uint32_t>(1u, 8u);
    const uint32_t N = K + R;

    PoolGuard shared_pool;
    const bool use_ext_pool = fdp.ConsumeBool();
    if (use_ext_pool) {
        FUZZ_CHECK(cheetah_thread_pool_create(2u, CHEETAH_SPIN_HOLD_OFF, &shared_pool.ptr) ==
                   CHEETAH_SUCCESS);
    }

    CheetahOptions opts = cheetah_options_default();
    opts.engine = static_cast<CheetahEngine>(fdp.ConsumeIntegralInRange<uint32_t>(0u, 3u));
    opts.cpu_isa = g_supported_isas[fdp.ConsumeIntegralInRange<size_t>(0u, g_supported_isas.size() - 1u)];
    opts.pool = shared_pool.ptr;
    opts.num_threads = use_ext_pool ? 0u : fdp.ConsumeIntegralInRange<uint32_t>(1u, 2u);

    PlanGuard pg;
    FUZZ_CHECK(cheetah_plan_create(K, R, &opts, &pg.ptr) == CHEETAH_SUCCESS);
    const CheetahPlan* plan = pg.ptr;
    FUZZ_CHECK(cheetah_plan_engine(plan) != CHEETAH_ENGINE_AUTO);
    const size_t gran = cheetah_plan_granularity(plan);
    const size_t S = gran * fdp.ConsumeIntegralInRange<size_t>(1u, 160u);
    const size_t mis = fdp.ConsumeIntegralInRange<size_t>(0u, 15u);  // Test arbitrary 1B alignment!

    size_t all_ws = 0u;
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ALL, K, &all_ws) == CHEETAH_SUCCESS);
    AlignedBuf ws(all_ws);

    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();
    std::vector<AlignedBuf> orig_bufs, rec_bufs;
    std::vector<uint8_t*> orig_p(K), rec_p(R);
    std::vector<const void*> orig_c(K), rec_c(R);
    std::vector<void*> rec_m(R);
    orig_bufs.reserve(K);
    rec_bufs.reserve(R);
    for (uint32_t i = 0u; i < K; ++i) {
        orig_bufs.emplace_back(S + 32u);
        orig_p[i] = orig_bufs.back().ptr + mis;
        fill_pattern(orig_p[i], S, seed + i * 31u);
        orig_c[i] = orig_p[i];
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rec_bufs.emplace_back(S + 32u);
        rec_p[r] = rec_bufs.back().ptr + mis;
        rec_m[r] = rec_p[r];
        rec_c[r] = rec_p[r];
    }

    FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), rec_m.data(),
                                   all_ws > 0u ? ws.ptr : nullptr, all_ws) == CHEETAH_SUCCESS);

    uint8_t valid = 0u;
    FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(), &valid,
                                   all_ws > 0u ? ws.ptr : nullptr, all_ws) == CHEETAH_SUCCESS);
    FUZZ_CHECK(valid == 1u);

    // 1. Unsorted + duplicate-index mixed REPLACE / DELTA parity update!
    const uint32_t u_cnt = fdp.ConsumeIntegralInRange<uint32_t>(1u, std::min<uint32_t>(K, 10u));
    std::vector<AlignedBuf> old_snaps, new_vals, deltas;
    old_snaps.reserve(u_cnt);
    new_vals.reserve(u_cnt);
    deltas.reserve(u_cnt);
    std::vector<CheetahParityUpdate> upds(u_cnt);
    for (uint32_t u = 0u; u < u_cnt; ++u) {
        const uint32_t idx = fdp.ConsumeIntegralInRange<uint32_t>(0u, K - 1u);
        upds[u].original_index = idx;
        if (fdp.ConsumeBool()) {
            deltas.emplace_back(S + 32u);
            uint8_t* dp = deltas.back().ptr + mis;
            fill_pattern(dp, S, seed ^ (0xD000ULL + u));
            for (size_t b = 0u; b < S; ++b) orig_p[idx][b] ^= dp[b];
            upds[u].old_data = nullptr;
            upds[u].new_data = dp;
        } else {
            old_snaps.emplace_back(S + 32u);
            new_vals.emplace_back(S + 32u);
            uint8_t* op = old_snaps.back().ptr + mis;
            uint8_t* np = new_vals.back().ptr + mis;
            std::memcpy(op, orig_p[idx], S);
            fill_pattern(np, S, seed ^ (0xE000ULL + u));
            std::memcpy(orig_p[idx], np, S);
            upds[u].old_data = op;
            upds[u].new_data = np;
        }
    }
    size_t dyn_upd_ws = 0u;
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_UPDATE, u_cnt, &dyn_upd_ws) ==
               CHEETAH_SUCCESS);
    AlignedBuf uws(dyn_upd_ws);
    FUZZ_CHECK(cheetah_plan_update_parity(plan, S, upds.data(), u_cnt, rec_m.data(),
                                          dyn_upd_ws > 0u ? uws.ptr : nullptr, dyn_upd_ws) ==
               CHEETAH_SUCCESS);

    // Verify updated codeword matches full re-encode, and negative verify sets valid == 0!
    valid = 0u;
    FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(), &valid,
                                   all_ws > 0u ? ws.ptr : nullptr, all_ws) == CHEETAH_SUCCESS);
    FUZZ_CHECK(valid == 1u);
    rec_p[0][S - 1u] ^= 0x01u;
    valid = 1u;
    FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(), &valid,
                                   all_ws > 0u ? ws.ptr : nullptr, all_ws) == CHEETAH_SUCCESS);
    FUZZ_CHECK(valid == 0u);
    rec_p[0][S - 1u] ^= 0x01u;

    // 2. Erase up to R shards and recover (DATA_ONLY or ALL, with optional CHEETAH_FLAG_PREVALIDATED)
    const uint32_t e_cnt = fdp.ConsumeIntegralInRange<uint32_t>(1u, R);
    std::vector<uint8_t> erased(N, 0u);
    for (uint32_t t = 0u; t < e_cnt; ++t) {
        erased[(t * 7u + fdp.ConsumeIntegralInRange<uint32_t>(0u, N - 1u)) % N] = 1u;
    }
    const bool rec_all = fdp.ConsumeBool();
    std::vector<AlignedBuf> out_bufs;
    out_bufs.reserve(N);
    std::vector<void*> shards_rw(N, nullptr);
    for (uint32_t i = 0u; i < N; ++i) {
        if (!erased[i]) {
            shards_rw[i] = (i < K) ? orig_p[i] : rec_p[i - K];
        } else if (i < K || rec_all) {
            out_bufs.emplace_back(S + 32u);
            uint8_t* dst = out_bufs.back().ptr + mis;
            std::memset(dst, 0x5A, S);
            shards_rw[i] = dst;
        }
    }
    const uint32_t rflags = (rec_all ? CHEETAH_RECOVER_ALL : CHEETAH_RECOVER_DATA_ONLY) |
                            (fdp.ConsumeBool() ? CHEETAH_FLAG_PREVALIDATED : 0u);
    FUZZ_CHECK(cheetah_plan_recover(plan, S, shards_rw.data(), erased.data(), rflags,
                                    all_ws > 0u ? ws.ptr : nullptr, all_ws) == CHEETAH_SUCCESS);
    for (uint32_t i = 0u; i < N; ++i) {
        if (erased[i] && (i < K || rec_all)) {
            const uint8_t* ref = (i < K) ? orig_p[i] : rec_p[i - K];
            FUZZ_CHECK(std::memcmp(shards_rw[i], ref, S) == 0);
        }
    }

    // 3. Locate (incl. CHEETAH_REPORT_TRUNCATED) & Correct (bounded-distance AND CHEETAH_CORRECT_COLLABORATIVE_IRS!)
    if (R >= 2u) {
        const bool try_collab = (R >= 3u && S >= 32u && fdp.ConsumeBool());
        const uint32_t max_e = try_collab ? (R - 1u) : (R / 2u);
        const uint32_t n_err = fdp.ConsumeIntegralInRange<uint32_t>(1u, max_e);

        std::vector<AlignedBuf> cor_bufs;
        cor_bufs.reserve(N);
        std::vector<void*> cor_rw(N);
        std::vector<const void*> cor_ro(N);
        for (uint32_t i = 0u; i < N; ++i) {
            cor_bufs.emplace_back(S + 32u);
            uint8_t* p = cor_bufs.back().ptr + mis;
            std::memcpy(p, (i < K) ? orig_p[i] : rec_p[i - K], S);
            cor_rw[i] = p;
            cor_ro[i] = p;
        }
        // R2-P0-14: Select exactly n_err distinct slots via Fisher-Yates permutation (never stride-5 mod N!).
        std::vector<uint32_t> perm(N);
        for (uint32_t i = 0u; i < N; ++i) perm[i] = i;
        for (uint32_t i = 0u; i < n_err; ++i) {
            uint64_t f_seed = seed ^ (0xBAD51075ULL + i);
            const uint64_t r = splitmix64(f_seed);
            const uint32_t j = i + static_cast<uint32_t>(r % (N - i));
            std::swap(perm[i], perm[j]);
        }
        std::vector<uint32_t> bad_slots(perm.begin(), perm.begin() + n_err);
        std::sort(bad_slots.begin(), bad_slots.end());
        FUZZ_CHECK(bad_slots.size() == n_err);
        for (size_t bi = 0u; bi < bad_slots.size(); ++bi) {
            auto* p = static_cast<uint8_t*>(cor_rw[bad_slots[bi]]);
            for (size_t b = 0u; b < S; ++b) {
                uint64_t mseed = seed ^ (static_cast<uint64_t>(bi + 1u) << 32u) ^ b;
                p[b] ^= static_cast<uint8_t>((splitmix64(mseed) & 0xFEu) | 1u);
            }
        }

        if (2u * n_err <= R) {
            // Bounded-distance locate with truncated report (max_locations = 0 or 1)
            uint32_t one_loc = 0xDEADBEEFu;
            CheetahErrorReport tr_rep{};
            tr_rep.max_locations = (n_err >= 2u && fdp.ConsumeBool()) ? 1u : 0u;
            tr_rep.error_indices = (tr_rep.max_locations > 0u) ? &one_loc : nullptr;
            FUZZ_CHECK(cheetah_plan_locate(plan, S, cor_ro.data(), nullptr, &tr_rep,
                                           all_ws > 0u ? ws.ptr : nullptr, all_ws) == CHEETAH_SUCCESS);
            FUZZ_CHECK(tr_rep.num_errors == n_err && tr_rep.num_erasures == 0u);
            FUZZ_CHECK(tr_rep.flags_out == CHEETAH_REPORT_TRUNCATED);
            if (tr_rep.max_locations == 1u) {
                FUZZ_CHECK(one_loc == bad_slots[0]);
            }

            const bool cor_all = fdp.ConsumeBool();
            std::vector<uint32_t> locs(R, 0u);
            CheetahErrorReport rep{};
            rep.error_indices = locs.data();
            rep.max_locations = R;
            const uint32_t cflags = (cor_all ? CHEETAH_CORRECT_ALL : CHEETAH_CORRECT_DATA_ONLY) |
                                    (try_collab ? CHEETAH_CORRECT_COLLABORATIVE_IRS : 0u);
            FUZZ_CHECK(cheetah_plan_correct(plan, S, cor_rw.data(), nullptr, cflags, &rep,
                                            all_ws > 0u ? ws.ptr : nullptr, all_ws) == CHEETAH_SUCCESS);
            FUZZ_CHECK(rep.num_errors == n_err && rep.flags_out == 0u);
            for (uint32_t t = 0u; t < n_err; ++t) FUZZ_CHECK(locs[t] == bad_slots[t]);
            for (uint32_t i = 0u; i < (cor_all ? N : K); ++i) {
                const uint8_t* ref = (i < K) ? orig_p[i] : rec_p[i - K];
                FUZZ_CHECK(std::memcmp(cor_rw[i], ref, S) == 0);
            }
        } else {
            // Beyond half-distance (2 * n_err > R):
            //   (i) Bounded-distance correct MUST reject with CHEETAH_UNCORRECTABLE and 0 buffer mutations!
            std::vector<std::vector<uint8_t>> pre_snap(N);
            for (uint32_t i = 0u; i < N; ++i) {
                const auto* p = static_cast<const uint8_t*>(cor_rw[i]);
                pre_snap[i].assign(p, p + S);
            }
            std::vector<uint32_t> locs(R, 0u);
            CheetahErrorReport rep{};
            rep.error_indices = locs.data();
            rep.max_locations = R;
            FUZZ_CHECK(cheetah_plan_correct(plan, S, cor_rw.data(), nullptr,
                                            CHEETAH_CORRECT_ALL, &rep,
                                            all_ws > 0u ? ws.ptr : nullptr, all_ws) ==
                       CHEETAH_UNCORRECTABLE);
            for (uint32_t i = 0u; i < N; ++i) {
                FUZZ_CHECK(std::memcmp(cor_rw[i], pre_snap[i].data(), S) == 0);
            }

            //   (ii) Retry with CHEETAH_CORRECT_COLLABORATIVE_IRS: either succeeds with exact truth or
            //        rejects rank-deficient inputs with 0 buffer mutations!
            const CheetahResult irc = cheetah_plan_correct(
                plan, S, cor_rw.data(), nullptr,
                CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                &rep, all_ws > 0u ? ws.ptr : nullptr, all_ws);
            if (irc == CHEETAH_SUCCESS) {
                for (uint32_t i = 0u; i < N; ++i) {
                    const uint8_t* ref = (i < K) ? orig_p[i] : rec_p[i - K];
                    FUZZ_CHECK(std::memcmp(cor_rw[i], ref, S) == 0);
                }
            } else {
                FUZZ_CHECK(irc == CHEETAH_UNCORRECTABLE);
                for (uint32_t i = 0u; i < N; ++i) {
                    FUZZ_CHECK(std::memcmp(cor_rw[i], pre_snap[i].data(), S) == 0);
                }
            }
        }
    }

    // 4. Cross-size (S -> S2) dynamic plan reuse on the SAME const CheetahPlan*!
    {
        const size_t S2 = (S >= 64u * gran) ? (3u * gran) : (S + 17u * gran);
        size_t ws2_b = 0u;
        FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S2, CHEETAH_OP_ENCODE | CHEETAH_OP_VERIFY | CHEETAH_OP_RECOVER,
                                              0u, &ws2_b) == CHEETAH_SUCCESS);
        AlignedBuf ws2(ws2_b);
        std::vector<AlignedBuf> o2, r2;
        std::vector<const void*> o2_c(K), r2_c(R);
        std::vector<void*> r2_m(R), rw2(N);
        o2.reserve(K);
        r2.reserve(R);
        for (uint32_t i = 0u; i < K; ++i) {
            o2.emplace_back(S2);
            fill_pattern(o2.back().ptr, S2, seed ^ (0x5252ULL + i));
            o2_c[i] = o2.back().ptr;
            rw2[i] = o2.back().ptr;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            r2.emplace_back(S2);
            r2_m[r] = r2.back().ptr;
            r2_c[r] = r2.back().ptr;
            rw2[K + r] = r2.back().ptr;
        }
        FUZZ_CHECK(cheetah_plan_encode(plan, S2, o2_c.data(), r2_m.data(),
                                       ws2_b > 0u ? ws2.ptr : nullptr, ws2_b) == CHEETAH_SUCCESS);
        uint8_t v2 = 0u;
        FUZZ_CHECK(cheetah_plan_verify(plan, S2, o2_c.data(), r2_c.data(), &v2,
                                       ws2_b > 0u ? ws2.ptr : nullptr, ws2_b) == CHEETAH_SUCCESS &&
                   v2 == 1u);
        AlignedBuf rec0_s2(S2);
        std::vector<uint8_t> er2(N, 0u);
        er2[0] = 1u;
        rw2[0] = rec0_s2.ptr;
        FUZZ_CHECK(cheetah_plan_recover(plan, S2, rw2.data(), er2.data(), CHEETAH_RECOVER_DATA_ONLY,
                                        ws2_b > 0u ? ws2.ptr : nullptr, ws2_b) == CHEETAH_SUCCESS);
        FUZZ_CHECK(std::memcmp(rec0_s2.ptr, o2[0].ptr, S2) == 0);
    }

    // 5. Occasional GF(2^32) (N > 65536, granularity == 4) & non-zero-scratch (R > 64, U > 4) parity updates!
    if (fdp.remaining_bytes() > 0u && fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u) == 0u) {
        const bool test_gf32 = fdp.ConsumeBool();
        const uint32_t wK = test_gf32 ? 65537u : 12u;
        const uint32_t wR = test_gf32 ? 2u : 66u;
        const size_t wS = test_gf32 ? (size_t{4u} * fdp.ConsumeIntegralInRange<size_t>(1u, 4u))
                                    : (size_t{2u} * fdp.ConsumeIntegralInRange<size_t>(1u, 33u));
        CheetahOptions wopts = cheetah_options_default();
        wopts.engine = test_gf32 ? CHEETAH_ENGINE_PHILCH32 : CHEETAH_ENGINE_AUTO;
        PlanGuard wpg;
        const CheetahResult wrc = cheetah_plan_create(wK, wR, &wopts, &wpg.ptr);
        FUZZ_CHECK(wrc == CHEETAH_SUCCESS || wrc == CHEETAH_OUT_OF_MEMORY);
        if (wrc == CHEETAH_SUCCESS) {
            if (test_gf32) {
                FUZZ_CHECK(cheetah_plan_engine(wpg.ptr) == CHEETAH_ENGINE_PHILCH32);
                FUZZ_CHECK(cheetah_plan_granularity(wpg.ptr) == 4u);
            }
            const uint32_t wU = test_gf32 ? 2u : 5u;
            size_t w_uws = 0u;
            FUZZ_CHECK(cheetah_plan_scratch_bytes(wpg.ptr, wS, CHEETAH_OP_UPDATE, wU, &w_uws) ==
                       CHEETAH_SUCCESS);
            if (!test_gf32) {
                FUZZ_CHECK(w_uws > 0u);  // R = 66 > 64 & U = 5 > 4 requires non-zero scratch!
            }
            AlignedBuf w_uws_buf(w_uws);
            std::vector<uint8_t> par_slab(static_cast<size_t>(wR) * wS, 0u);
            std::vector<void*> par_m(wR);
            for (uint32_t r = 0u; r < wR; ++r) par_m[r] = par_slab.data() + static_cast<size_t>(r) * wS;
            std::vector<uint8_t> old_b(static_cast<size_t>(wU) * wS, 0x11u);
            std::vector<uint8_t> new_b(static_cast<size_t>(wU) * wS, 0x5Au);
            std::vector<CheetahParityUpdate> w_upds(wU);
            for (uint32_t u = 0u; u < wU; ++u) {
                w_upds[u].original_index = test_gf32 ? (wK - 1u - (u & 1u)) : ((wU - 1u - u) * 2u);
                w_upds[u].old_data = ((u & 1u) == 0u) ? nullptr : (old_b.data() + static_cast<size_t>(u) * wS);
                w_upds[u].new_data = new_b.data() + static_cast<size_t>(u) * wS;
            }
            FUZZ_CHECK(cheetah_plan_update_parity(wpg.ptr, wS, w_upds.data(), wU, par_m.data(),
                                                  w_uws > 0u ? w_uws_buf.ptr : nullptr, w_uws) ==
                       CHEETAH_SUCCESS);
        }
    }

    // 5b. CHEETAH_2.1 sub-block witness & beyond-floor(R/2) scrub lifecycle
    if (R > 0u && S >= 64u && (S % 64u) == 0u && fdp.remaining_bytes() > 0u &&
        fdp.ConsumeIntegralInRange<uint8_t>(0u, 7u) == 3u) {
        const size_t blk_bytes = ((S % 256u) == 0u) ? 256u : 64u;
        const size_t nblk = S / blk_bytes;
        const uint64_t lba0 = fdp.ConsumeIntegral<uint64_t>() & 0x0000FFFFFFFFFFFFULL;
        const uint32_t sflags = fdp.ConsumeBool() ? CHEETAH_SCRUB_DEFAULT : CHEETAH_SCRUB_VERIFY_ONLY;
        const bool use_tags = fdp.ConsumeBool();
        size_t sws_bytes = 0u;
        FUZZ_CHECK(cheetah_plan_scrub_scratch_bytes(plan, S, use_tags ? blk_bytes : 0u, sflags, &sws_bytes) ==
                   CHEETAH_SUCCESS);
        AlignedBuf sws_buf(sws_bytes);
        std::vector<AlignedBuf> sb(N);
        std::vector<void*> sm(N);
        std::vector<const void*> sc(N);
        std::vector<const void*> sorig(K);
        std::vector<void*> spar(R);
        for (uint32_t i = 0u; i < N; ++i) {
            sb[i] = AlignedBuf(S);
            if (i < K) {
                fill_pattern(sb[i].ptr, S, seed ^ (static_cast<uint64_t>(i) * 0x9E37ULL));
                sorig[i] = sb[i].ptr;
            } else {
                spar[i - K] = sb[i].ptr;
            }
            sm[i] = sb[i].ptr;
            sc[i] = sb[i].ptr;
        }
        AlignedBuf enc_ws(all_ws);
        FUZZ_CHECK(cheetah_plan_encode(plan, S, sorig.data(), spar.data(),
                                       all_ws > 0u ? enc_ws.ptr : nullptr, all_ws) == CHEETAH_SUCCESS);
        FUZZ_CHECK(cheetah_plan_scrub_scratch_bytes(plan, S, blk_bytes, sflags, &sws_bytes) ==
                   CHEETAH_SUCCESS);
        sws_buf = AlignedBuf(sws_bytes);
        std::vector<CheetahWitness128> tag_slab(use_tags ? (static_cast<size_t>(N) * nblk) : 1u);
        if (use_tags) {
            FUZZ_CHECK(cheetah_plan_witness_generate(plan, lba0, S, blk_bytes, sc.data(),
                                                     tag_slab.data(), nullptr, 0u) == CHEETAH_SUCCESS);
        }
        const uint32_t max_e = use_tags ? R : (R / 2u);
        const uint32_t e_inj = (max_e > 0u) ? fdp.ConsumeIntegralInRange<uint32_t>(0u, std::min<uint32_t>(max_e, 4u)) : 0u;
        for (uint32_t e = 0u; e < e_inj; ++e) {
            sb[e].ptr[(e * blk_bytes) % S] ^= static_cast<uint8_t>(0xA5u + e);
        }
        CheetahScrubReport srep{};
        const CheetahResult src = cheetah_plan_scrub_extents(
            plan, lba0, S, blk_bytes, sm.data(), use_tags ? tag_slab.data() : nullptr,
            sflags, &srep, sws_bytes > 0u ? sws_buf.ptr : nullptr, sws_bytes);
        if (!use_tags && src == CHEETAH_UNSUPPORTED) {
            // Engine without locate support cleanly rejects 0%-tag fallback.
        } else if (sflags == CHEETAH_SCRUB_VERIFY_ONLY) {
            FUZZ_CHECK(src == CHEETAH_SUCCESS || src == CHEETAH_UNCORRECTABLE);
        } else if (use_tags || e_inj <= (R / 2u)) {
            FUZZ_CHECK(src == CHEETAH_SUCCESS || src == CHEETAH_UNCORRECTABLE);
        }
    }

    // 6. Occasional concurrent lock-free execution on shared const CheetahPlan*
    if (fdp.remaining_bytes() > 0u && fdp.ConsumeIntegralInRange<uint8_t>(0u, 31u) == 17u) {
        auto worker = [&](uint64_t tseed) {
            AlignedBuf tws(all_ws);
            std::vector<AlignedBuf> to, tr;
            std::vector<const void*> to_c(K);
            std::vector<void*> tr_m(R);
            std::vector<void*> tshards(N);
            std::vector<uint8_t> ter(N, 0u);
            to.reserve(K);
            tr.reserve(R);
            for (uint32_t i = 0u; i < K; ++i) {
                to.emplace_back(S);
                fill_pattern(to.back().ptr, S, tseed + i * 13u);
                to_c[i] = to.back().ptr;
                tshards[i] = to.back().ptr;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                tr.emplace_back(S);
                tr_m[r] = tr.back().ptr;
                tshards[K + r] = tr.back().ptr;
            }
            FUZZ_CHECK(cheetah_plan_encode(plan, S, to_c.data(), tr_m.data(),
                                           all_ws > 0u ? tws.ptr : nullptr, all_ws) == CHEETAH_SUCCESS);
            AlignedBuf rec0(S);
            tshards[0] = rec0.ptr;
            ter[0] = 1u;
            FUZZ_CHECK(cheetah_plan_recover(plan, S, tshards.data(), ter.data(),
                                            CHEETAH_RECOVER_DATA_ONLY,
                                            all_ws > 0u ? tws.ptr : nullptr, all_ws) == CHEETAH_SUCCESS);
            FUZZ_CHECK(std::memcmp(rec0.ptr, to[0].ptr, S) == 0);
        };
        struct ThreadJoinGuard {
            std::thread t;
            ~ThreadJoinGuard() noexcept {
                if (t.joinable()) t.join();
            }
        };
        try {
            ThreadJoinGuard g1{std::thread(worker, seed ^ 0x1111ULL)};
            ThreadJoinGuard g2{std::thread(worker, seed ^ 0x2222ULL)};
        } catch (const std::system_error&) {
        }
    }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    static const bool s_initialized = run_startup_checks();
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
