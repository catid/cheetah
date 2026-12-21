// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Exhaustive CHEETAH_2.0 C API Contract & Hostile-Input Fuzzer.
// Exercises all 27 exported functions in include/cheetah.h under hostile & valid inputs:
//   - Version/metadata queries, lazy lock-free CPU ISA detection, enum stringifiers
//   - cheetah_alloc_aligned / cheetah_free_aligned (0, valid, overflow)
//   - cheetah_thread_pool_create / num_threads / destroy (shared across plans & concurrent callers)
//   - Hostile cheetah_plan_create (zero/overflowing K, R, out-of-range enums, domain mismatches)
//   - cheetah_plan_scratch_bytes (op_mask combinations, max_updates, bad shard_bytes/granularity)
//   - Misaligned workspaces, wrapping/overlapping spans (including plan/report/out_valid aliasing),
//     undersized workspaces, bad flags, 1-byte misaligned shard buffers, read-only deduplication
//   - Unified recover (DATA_ONLY, ALL, PREVALIDATED), verify (out_valid 1/0),
//     locate & correct (DATA_ONLY, ALL, COLLABORATIVE_IRS), and auto-sorting / duplicate-coalescing
//     cheetah_plan_update_parity (mixed REPLACE + DELTA, 0B scratch for U <= 4 & Direct N <= 256).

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

    // Null plan accessors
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

    CheetahOptions opts = cheetah_options_default();
    opts.engine = use_gf16 ? CHEETAH_ENGINE_PHILCH16
                           : static_cast<CheetahEngine>(fdp.ConsumeIntegralInRange<uint32_t>(0u, 3u));
    opts.cpu_isa = g_supported_isas[fdp.ConsumeIntegralInRange<size_t>(0u, g_supported_isas.size() - 1u)];
    opts.num_threads = fdp.ConsumeIntegralInRange<uint32_t>(0u, 2u);
    opts.nt_policy = static_cast<CheetahNtPolicy>(fdp.ConsumeIntegralInRange<uint32_t>(0u, 2u));

    PlanGuard pg;
    FUZZ_CHECK(cheetah_plan_create(K, R, &opts, &pg.ptr) == CHEETAH_SUCCESS && pg.ptr != nullptr);
    const CheetahPlan* plan = pg.ptr;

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
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_UPDATE, std::min<uint32_t>(K, 4u), &upd_ws) == CHEETAH_SUCCESS);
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
    std::vector<void*> shards_rw(K + R);
    std::vector<const void*> shards_ro(K + R);
    std::vector<uint8_t> no_erased(K + R, 0u);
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

    // Misaligned workspace rejection
    const size_t mis_off = fdp.ConsumeIntegralInRange<size_t>(1u, 63u);
    if (R > 0u) {
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), rec_m.data(),
                                       ws.ptr + mis_off, ws.bytes - 64u) == CHEETAH_BAD_ALIGNMENT);
        uint8_t valid = 0u;
        FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(), &valid,
                                       ws.ptr + mis_off, ws.bytes - 64u) == CHEETAH_BAD_ALIGNMENT);
        FUZZ_CHECK(cheetah_plan_recover(plan, S, shards_rw.data(), no_erased.data(),
                                        CHEETAH_RECOVER_DATA_ONLY,
                                        ws.ptr + mis_off, ws.bytes - 64u) == CHEETAH_BAD_ALIGNMENT);
        CheetahErrorReport rep{};
        FUZZ_CHECK(cheetah_plan_locate(plan, S, shards_ro.data(), nullptr, &rep,
                                       ws.ptr + mis_off, ws.bytes - 64u) == CHEETAH_BAD_ALIGNMENT);
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), nullptr,
                                        CHEETAH_CORRECT_DATA_ONLY, &rep,
                                        ws.ptr + mis_off, ws.bytes - 64u) == CHEETAH_BAD_ALIGNMENT);
    }

    // Undersized workspace rejection whenever required scratch > 0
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

    // Aliasing / overlap checks: output parity overlapping input data or workspace!
    if (R > 0u) {
        std::vector<void*> alias_rec = rec_m;
        alias_rec[0] = orig_bufs[0].ptr;
        FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), alias_rec.data(),
                                       ws.ptr, ws.bytes) == CHEETAH_INVALID_ARGUMENT);
        if (enc_ws > 0u) {
            alias_rec[0] = ws.ptr;
            FUZZ_CHECK(cheetah_plan_encode(plan, S, orig_c.data(), alias_rec.data(),
                                           ws.ptr, enc_ws) == CHEETAH_INVALID_ARGUMENT);
        }
        uint8_t* alias_valid = orig_bufs[0].ptr;
        FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(),
                                       nullptr, ws.ptr, ver_ws) == CHEETAH_INVALID_ARGUMENT);
        FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(),
                                       alias_valid, ws.ptr, ver_ws) == CHEETAH_INVALID_ARGUMENT);

        // Invalid flags on recover & correct
        FUZZ_CHECK(cheetah_plan_recover(plan, S, shards_rw.data(), no_erased.data(),
                                        0x4000u, ws.ptr, rec_ws) == CHEETAH_INVALID_ARGUMENT);
        CheetahErrorReport rep{};
        FUZZ_CHECK(cheetah_plan_correct(plan, S, shards_rw.data(), nullptr,
                                        0x4000u, &rep, ws.ptr, cor_ws) == CHEETAH_INVALID_ARGUMENT);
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

    // Unsorted + duplicate-index mixed REPLACE / DELTA parity update!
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
            // DELTA update
            deltas.emplace_back(S + 32u);
            uint8_t* dp = deltas.back().ptr + mis;
            fill_pattern(dp, S, seed ^ (0xD000ULL + u));
            for (size_t b = 0u; b < S; ++b) orig_p[idx][b] ^= dp[b];
            upds[u].old_data = nullptr;
            upds[u].new_data = dp;
        } else {
            // REPLACE update (capture current state before overwriting so duplicate indices chain!)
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

    // Verify updated codeword matches full re-encode!
    valid = 0u;
    FUZZ_CHECK(cheetah_plan_verify(plan, S, orig_c.data(), rec_c.data(), &valid,
                                   all_ws > 0u ? ws.ptr : nullptr, all_ws) == CHEETAH_SUCCESS);
    FUZZ_CHECK(valid == 1u);

    // Erase up to R shards and recover (DATA_ONLY or ALL)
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

    // Occasional concurrent lock-free execution on shared const CheetahPlan*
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
