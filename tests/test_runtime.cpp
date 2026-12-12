// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Track 1 Runtime, Affinity, CPUID/AVX-512, Dispatch, Pool-Subset & SharedDecodePlan
// Regression Suite (`tests/test_runtime.cpp`):
//   1. BUG-04: Narrow->wide & disjoint CPU affinity transitions (first caller pinned to 1 CPU).
//   2. BUG-01: Workspace scratch pointer-array lifetime (R > 256 & W > 256 non-monotonic buffers).
//   3. BUG-05: Dynamic EINVAL-growing cpu_set_t query & non-broadening 1T fallback on error.
//   4. BUG-06: Pre-allocated ReusableCpuSet pinning & pinning_ok status tracking.
//   5. BUG-13 + XFER-05: Synthetic x86-64 CPUID matrices + CHEETAH_ISA_AVX512 = 7 API plumbing.
//   6. BUG-18/19: 618-entry optimal dispatch table + saturating analytic_fallback & clamp_chunk_64.
//   7. POLISH-02/03: Multi-CCD dispatch_ccd0_team (slot 0 on CCD 1 != 0), subset wakeups,
//      2D-hybrid CCD subset wakeups, and concurrent shared-plan stress (TSan-clean).
//   8. T0.2 / 7.5a: PreparedRepairPlan & SharedDecodePlan fallback, foreign-codec rejection,
//      self-reprepare aliasing safety, and concurrent 4-thread lockstep decode (TSan-clean).

#include "cheetah.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#if defined(__linux__)
# include <sched.h>
#endif

#include "core/codec_api.hpp"
#include "core/repair_contract.hpp"
#include "core/topology.hpp"
#include "optimal_rs_dispatch.hpp"
#include "portable/portable_factory.hpp"

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
#include "core/regime1_gf256_lch.hpp"
#include "core/regime2b_tower_lch.hpp"
#endif

// Internal non-exported CPUID evaluator helpers from src/cheetah_cpu.cpp (BUG-13 / XFER-05).
namespace cheetah_internal {

inline constexpr uint32_t kCapScalar     = 1u << 0u;
inline constexpr uint32_t kCapSsse3      = 1u << 1u;
inline constexpr uint32_t kCapAvx2       = 1u << 2u;
inline constexpr uint32_t kCapAvx2Gfni   = 1u << 3u;
inline constexpr uint32_t kCapNeon       = 1u << 4u;
inline constexpr uint32_t kCapAvx512Gfni = 1u << 5u;
inline constexpr uint32_t kCapAvx512     = 1u << 6u;

struct X86CpuidFeatures {
    bool has_ssse3 = false;
    bool has_fma = false;
    bool has_popcnt = false;
    bool has_osxsave = false;
    bool has_avx = false;
    bool has_f16c = false;
    uint64_t xcr0 = 0u;
    bool has_leaf7 = false;
    bool has_bmi1 = false;
    bool has_avx2 = false;
    bool has_bmi2 = false;
    bool has_gfni = false;
    bool has_avx512f = false;
    bool has_avx512dq = false;
    bool has_avx512cd = false;
    bool has_avx512bw = false;
    bool has_avx512vl = false;
};

uint32_t evaluate_x86_isa_caps(const X86CpuidFeatures& f,
                               bool msvc_abi_gates,
                               bool compiled_x86_simd,
                               bool compiled_avx512_portable,
                               bool compiled_avx512_gfni) noexcept;

bool isa_is_available(CheetahCpuIsa isa) noexcept;

CheetahCpuIsa resolve_isa_from_caps(CheetahCpuIsa requested, uint32_t caps) noexcept;

}  // namespace cheetah_internal

namespace {

std::atomic<int> g_failures{0};

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            g_failures.fetch_add(1, std::memory_order_relaxed);                          \
            return;                                                                      \
        }                                                                                \
    } while (0)

#define CHECK_KEEP_GOING(cond)                                                           \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            g_failures.fetch_add(1, std::memory_order_relaxed);                          \
        }                                                                                \
    } while (0)

uint8_t pattern_byte(uint32_t shard_idx, size_t byte_idx, uint32_t seed) noexcept {
    uint64_t x = (static_cast<uint64_t>(shard_idx + 1u) * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(byte_idx + 17u) * 0xBF58476D1CE4E5B9ULL) ^
                 (static_cast<uint64_t>(seed) * 0x94D049BB133111EBULL);
    x ^= (x >> 30u);
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= (x >> 27u);
    return static_cast<uint8_t>(x & 0xFFu);
}

struct PlanGuard {
    CheetahPlan* plan = nullptr;
    ~PlanGuard() {
        if (plan) {
            cheetah_plan_destroy(plan);
        }
    }
};

struct AlignedMemGuard {
    void* ptr = nullptr;
    explicit AlignedMemGuard(size_t bytes) : ptr(bytes > 0u ? cheetah_alloc_aligned(bytes) : nullptr) {}
    ~AlignedMemGuard() {
        if (ptr) {
            cheetah_free_aligned(ptr);
        }
    }
    AlignedMemGuard(const AlignedMemGuard&) = delete;
    AlignedMemGuard& operator=(const AlignedMemGuard&) = delete;
};

#if defined(__linux__)
struct AffinityRestoreGuard {
    cpu_set_t* saved = nullptr;
    size_t saved_bytes = 0u;
    std::vector<int> initial_cpus;

    AffinityRestoreGuard() {
        int cap = CPU_SETSIZE;
        while (cap <= (1 << 20)) {
            const size_t sz = CPU_ALLOC_SIZE(cap);
            cpu_set_t* set = CPU_ALLOC(cap);
            if (!set) {
                return;
            }
            CPU_ZERO_S(sz, set);
            if (sched_getaffinity(0, sz, set) == 0) {
                saved = set;
                saved_bytes = sz;
                for (int c = 0; c < cap; ++c) {
                    if (CPU_ISSET_S(c, sz, set)) {
                        initial_cpus.push_back(c);
                    }
                }
                return;
            }
            const int err = errno;
            CPU_FREE(set);
            if (err != EINVAL) {
                return;
            }
            cap *= 2;
        }
    }

    ~AffinityRestoreGuard() {
        if (saved) {
            (void)sched_setaffinity(0, saved_bytes, saved);
            CPU_FREE(saved);
        }
    }
};
#endif

// ============================================================================
// 1. BUG-04: Narrow->Wide & Disjoint Affinity Transitions (RUN FIRST!)
// ============================================================================
void test_bug04_affinity_narrow_to_wide() {
    std::printf("[1/8] BUG-04 narrow->wide & disjoint CPU affinity...\n");
#if defined(__linux__)
    AffinityRestoreGuard guard;
    CHECK(!guard.initial_cpus.empty());

    // Step A: Pin FIRST caller to a single CPU before any plan initializes the
    // unfiltered online topology singleton.
    const int c0 = guard.initial_cpus[0];
    CHECK(cheetah_core::pin_current_thread_to_cpu(c0));

    const auto online_topo = cheetah_core::discover_online_topology();
    const auto narrow_topo = cheetah_core::discover_topology();
    CHECK(narrow_topo.num_logical_cpus == 1);
    CHECK(static_cast<size_t>(online_topo.num_logical_cpus) >= guard.initial_cpus.size());

    CheetahOptions opts = cheetah_options_default();
    opts.num_threads = 4u;

    PlanGuard narrow_plan;
    CHECK(cheetah_plan_create(16u, 4u, 65536u, &opts, &narrow_plan.plan) == CHEETAH_SUCCESS);
    CHECK(cheetah_plan_num_threads(narrow_plan.plan) == 1u);

    // Step B: Widen affinity to 4 CPUs; a newly created plan MUST NOT stay locked at 1T.
    if (guard.initial_cpus.size() >= 4u) {
        std::vector<int> wide4(guard.initial_cpus.begin(), guard.initial_cpus.begin() + 4);
        CHECK(cheetah_core::pin_current_thread_to_cpus(wide4));

        const auto wide_topo = cheetah_core::discover_topology();
        CHECK(wide_topo.num_logical_cpus == 4);

        PlanGuard wide_plan;
        CHECK(cheetah_plan_create(16u, 4u, 65536u, &opts, &wide_plan.plan) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_num_threads(wide_plan.plan) == 4u);

        // Smoke encode + verify on the widened 4T plan.
        const size_t S = 4096u;
        const size_t wsb = cheetah_plan_workspace_bytes(wide_plan.plan, S);
        AlignedMemGuard ws(wsb);
        AlignedMemGuard orig_slab(16u * S);
        AlignedMemGuard par_slab(4u * S);
        CHECK(ws.ptr && orig_slab.ptr && par_slab.ptr);
        std::vector<const void*> orig(16u);
        std::vector<void*> par(4u);
        std::vector<const void*> par_c(4u);
        for (uint32_t i = 0; i < 16u; ++i) {
            uint8_t* p = static_cast<uint8_t*>(orig_slab.ptr) + static_cast<size_t>(i) * S;
            for (size_t b = 0; b < S; ++b) p[b] = pattern_byte(i, b, 101u);
            orig[i] = p;
        }
        for (uint32_t r = 0; r < 4u; ++r) {
            par[r] = static_cast<uint8_t*>(par_slab.ptr) + static_cast<size_t>(r) * S;
            par_c[r] = par[r];
        }
        CHECK(cheetah_plan_encode(wide_plan.plan, S, orig.data(), par.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_verify(wide_plan.plan, S, orig.data(), par_c.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);

        // Synthetic stale-base refresh test: base only has c0 while live mask has 4 CPUs.
        const auto refreshed = cheetah_core::filter_topology_by_affinity(narrow_topo);
        CHECK(refreshed.num_logical_cpus == 4);
    }

    // Step C: Switch to a disjoint 4-CPU set when >= 8 CPUs are available.
    if (guard.initial_cpus.size() >= 8u) {
        std::vector<int> disjoint4(guard.initial_cpus.begin() + 4, guard.initial_cpus.begin() + 8);
        CHECK(cheetah_core::pin_current_thread_to_cpus(disjoint4));

        PlanGuard disjoint_plan;
        CHECK(cheetah_plan_create(16u, 4u, 65536u, &opts, &disjoint_plan.plan) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_num_threads(disjoint_plan.plan) == 4u);
    }
#else
    std::printf("  (non-Linux host: testing discover_online_topology / discover_topology smoke)\n");
    const auto online = cheetah_core::discover_online_topology();
    const auto filtered = cheetah_core::discover_topology();
    CHECK(online.num_logical_cpus >= 1);
    CHECK(filtered.num_logical_cpus >= 1);
#endif
}

// ============================================================================
// 2. BUG-01: Workspace Scratch Pointer-Array Lifetime (R > 256 & W > 256)
// ============================================================================
void test_bug01_workspace_lifetime() {
    std::printf("[2/8] BUG-01 workspace pointer-array lifetime (K=1, R=257 > 256)...\n");
    constexpr uint32_t K = 1u;
    constexpr uint32_t R = 257u;
    constexpr size_t S = 64u;

    CheetahOptions opts = cheetah_options_default();
    opts.num_threads = 1u;

    PlanGuard pg;
    CHECK(cheetah_plan_create(K, R, S, &opts, &pg.plan) == CHEETAH_SUCCESS);
    const size_t wsb = cheetah_plan_workspace_bytes(pg.plan, S);
    CHECK(wsb >= static_cast<size_t>(R) * sizeof(uintptr_t));

    AlignedMemGuard ws(wsb);
    AlignedMemGuard orig_slab(static_cast<size_t>(K) * S);
    AlignedMemGuard par_slab(static_cast<size_t>(R) * S);
    AlignedMemGuard par_ref(static_cast<size_t>(R) * S);
    AlignedMemGuard rec_slab(static_cast<size_t>(R) * S);
    CHECK(ws.ptr && orig_slab.ptr && par_slab.ptr && par_ref.ptr && rec_slab.ptr);

    uint8_t* orig_bytes = static_cast<uint8_t*>(orig_slab.ptr);
    for (size_t b = 0; b < S; ++b) orig_bytes[b] = pattern_byte(0u, b, 202u);

    // Deliberately reverse/shuffle parity pointers to force non-monotonic sort inside
    // validate_encode_disjoint() and validate_decode_disjoint() using workspace scratch.
    std::vector<const void*> orig_ptrs(K, orig_bytes);
    std::vector<void*> par_ptrs(R);
    std::vector<const void*> par_const_ptrs(R);
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t slot = (r * 73u + 19u) % R;  // Coprime permutation of [0, 257)
        par_ptrs[r] = static_cast<uint8_t*>(par_slab.ptr) + static_cast<size_t>(slot) * S;
        par_const_ptrs[r] = par_ptrs[r];
    }

    for (int iter = 0; iter < 3; ++iter) {
        std::memset(ws.ptr, 0xCC, wsb);
        CHECK(cheetah_plan_encode(pg.plan, S, orig_ptrs.data(), par_ptrs.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_verify(pg.plan, S, orig_ptrs.data(), par_const_ptrs.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);

        // Save reference parities on first iteration.
        if (iter == 0) {
            for (uint32_t r = 0; r < R; ++r) {
                std::memcpy(static_cast<uint8_t*>(par_ref.ptr) + static_cast<size_t>(r) * S,
                            par_ptrs[r], S);
            }
        }

        // Erase data shard 0 AND 256 parity shards (keeping only parity 128), so W = 257 > 256!
        std::vector<const void*> orig_in(K, nullptr);
        std::vector<const void*> par_in(R, nullptr);
        par_in[128] = par_const_ptrs[128];

        std::vector<void*> orig_out(K, nullptr);
        std::vector<void*> par_out(R, nullptr);
        AlignedMemGuard rec_data(S);
        CHECK(rec_data.ptr != nullptr);
        std::memset(rec_data.ptr, 0x55, S);
        orig_out[0] = rec_data.ptr;

        for (uint32_t r = 0; r < R; ++r) {
            if (r == 128u) continue;
            const uint32_t slot = (r * 97u + 11u) % R;
            void* dst = static_cast<uint8_t*>(rec_slab.ptr) + static_cast<size_t>(slot) * S;
            std::memset(dst, 0x55, S);
            par_out[r] = dst;
        }

        std::memset(ws.ptr, 0xDD, wsb);
        CHECK(cheetah_plan_decode_ex(pg.plan, S,
                                     orig_in.data(), par_in.data(),
                                     orig_out.data(), par_out.data(),
                                     CHEETAH_DECODE_ALL,
                                     ws.ptr, wsb) == CHEETAH_SUCCESS);
        CHECK(std::memcmp(rec_data.ptr, orig_bytes, S) == 0);
        for (uint32_t r = 0; r < R; ++r) {
            if (r == 128u) continue;
            const uint8_t* expected = static_cast<const uint8_t*>(par_ref.ptr) + static_cast<size_t>(r) * S;
            CHECK(std::memcmp(par_out[r], expected, S) == 0);
        }
    }

    // Confirm duplicate/overlapping output detection still catches aliases in the R > 256 path.
    std::vector<void*> dup_par = par_ptrs;
    dup_par[200] = dup_par[5];
    CHECK(cheetah_plan_encode(pg.plan, S, orig_ptrs.data(), dup_par.data(), ws.ptr, wsb) == CHEETAH_INVALID_ARGUMENT);
}

// ============================================================================
// 3. BUG-05: Dynamic EINVAL-Growing cpu_set_t & Non-Broadening Fallback
// ============================================================================
void test_bug05_dynamic_cpuset_and_non_broadening() {
    std::printf("[3/8] BUG-05 dynamic EINVAL cpu_set_t growth & non-broadening fallback...\n");
#if defined(__linux__)
    struct GrowState {
        int calls = 0;
        size_t min_required_bytes = 0;
    };
    GrowState gs{};
    gs.min_required_bytes = CPU_ALLOC_SIZE(CPU_SETSIZE * 4);

    auto grow_fn = [](size_t set_sz, cpu_set_t* set, void* user) noexcept -> int {
        auto* st = static_cast<GrowState*>(user);
        ++st->calls;
        if (set_sz < st->min_required_bytes) {
            return EINVAL;
        }
        CPU_ZERO_S(set_sz, set);
        CPU_SET_S(0, set_sz, set);
        CPU_SET_S(2, set_sz, set);
        CPU_SET_S(1025, set_sz, set);
        CPU_SET_S(2050, set_sz, set);
        return 0;
    };

    const auto grown = cheetah_core::detail::query_allowed_cpus_with_fn(1, grow_fn, &gs);
    CHECK(grown.has_value());
    CHECK(gs.calls == 3);
    const std::vector<int> expected_cpus = {0, 2, 1025, 2050};
    CHECK(*grown == expected_cpus);

    // EPERM failure must return std::nullopt immediately (never broaden).
    int eperm_calls = 0;
    auto eperm_fn = [](size_t, cpu_set_t*, void* user) noexcept -> int {
        ++(*static_cast<int*>(user));
        return EPERM;
    };
    const auto failed_eperm = cheetah_core::detail::query_allowed_cpus_with_fn(1, eperm_fn, &eperm_calls);
    CHECK(!failed_eperm.has_value());
    CHECK(eperm_calls == 1);

    // Perpetual EINVAL must terminate cleanly at the 1<<20 cap and return std::nullopt.
    int einval_calls = 0;
    auto perpetual_einval = [](size_t, cpu_set_t*, void* user) noexcept -> int {
        ++(*static_cast<int*>(user));
        return EINVAL;
    };
    const auto failed_cap = cheetah_core::detail::query_allowed_cpus_with_fn(1, perpetual_einval, &einval_calls);
    CHECK(!failed_cap.has_value());
    CHECK(einval_calls > 1 && einval_calls <= 16);
#endif

    // Cross-platform: filter_topology_with_optional_affinity(wide, nullopt) must fall back
    // to a safe 1T topology while preserving cache metrics, NEVER broadening to wide.
    cheetah_core::HardwareTopology wide{};
    wide.num_logical_cpus = 8;
    wide.num_physical_cores = 8;
    wide.num_ccds = 2;
    wide.caches.l1d_bytes = 32768u;
    wide.caches.l2_bytes = 1048576u;
    wide.caches.l3_bytes_per_ccd = 33554432u;
    for (int ccd = 0; ccd < 2; ++ccd) {
        cheetah_core::CcdDomain dom{};
        dom.ccd_id = ccd;
        dom.l3_bytes = 33554432u;
        for (int i = 0; i < 4; ++i) {
            const int cpu = ccd * 4 + i;
            cheetah_core::PhysicalCoreInfo core{};
            core.physical_core_id = cpu;
            core.ccd_id = ccd;
            core.primary_cpu = cpu;
            dom.physical_core_indices.push_back(static_cast<int>(wide.cores.size()));
            dom.primary_cpus.push_back(cpu);
            dom.all_cpus.push_back(cpu);
            wide.cores.push_back(core);
        }
        wide.ccds.push_back(dom);
    }

    const auto fallback = cheetah_core::detail::filter_topology_with_optional_affinity(wide, std::nullopt);
    CHECK(fallback.num_logical_cpus == 1);
    CHECK(fallback.num_physical_cores == 1);
    CHECK(fallback.num_ccds == 1);
    CHECK(fallback.caches.l2_bytes == 1048576u);

    // Explicit empty affinity vector must also fall back to 1T (never broaden).
    const std::optional<std::vector<int>> empty_mask = std::vector<int>{};
    const auto fallback_empty = cheetah_core::detail::filter_topology_with_optional_affinity(wide, empty_mask);
    CHECK(fallback_empty.num_logical_cpus == 1);
}

// ============================================================================
// 4. BUG-06: Pre-Allocated Pinning & pinning_ok Tracking
// ============================================================================
void test_bug06_preallocated_pinning_and_status() {
    std::printf("[4/8] BUG-06 pre-allocated cpu_set_t pinning & pinning_ok tracking...\n");
    const auto topo = cheetah_core::discover_topology();
    const int nt = std::min<int>(std::max<int>(1, topo.num_logical_cpus), 4);
    const std::vector<int> valid_cpus = topo.select_cpus(nt, cheetah_core::PinningPolicy::PhysicalPackedByCcd);
    CHECK(!valid_cpus.empty());

    {
        cheetah_core::PinnedThreadPool pool(valid_cpus, &topo, /*pin_caller_thread=*/false);
        CHECK(pool.num_threads() == static_cast<uint32_t>(valid_cpus.size()));
#if defined(__linux__)
        CHECK(pool.pinning_ok());
#endif
        std::atomic<uint32_t> hits{0u};
        pool.dispatch_all([&](const cheetah_core::ThreadContext&) {
            hits.fetch_add(1u, std::memory_order_relaxed);
        });
        CHECK(hits.load(std::memory_order_relaxed) == pool.num_threads());
    }

#if defined(__linux__)
    // Pass an impossible CPU ID > CPU_SETSIZE with no spare valid CPUs in its synthetic
    // topology to exercise ReusableCpuSet (>1024) growth AND graceful pinning_ok() == false
    // tracking when pthread_setaffinity_np rejects the invalid CPU.
    {
        cheetah_core::HardwareTopology bad_topo{};
        bad_topo.num_logical_cpus = 2;
        bad_topo.num_physical_cores = 2;
        bad_topo.num_ccds = 1;
        cheetah_core::CcdDomain dom{};
        dom.ccd_id = 0;
        const std::vector<int> bad_cpus = {valid_cpus[0], 30000};
        for (int c : bad_cpus) {
            cheetah_core::PhysicalCoreInfo core{};
            core.physical_core_id = c;
            core.ccd_id = 0;
            core.primary_cpu = c;
            dom.physical_core_indices.push_back(static_cast<int>(bad_topo.cores.size()));
            dom.primary_cpus.push_back(c);
            dom.all_cpus.push_back(c);
            bad_topo.cores.push_back(core);
        }
        bad_topo.ccds.push_back(dom);

        cheetah_core::PinnedThreadPool bad_pool(bad_cpus, &bad_topo, /*pin_caller_thread=*/false);
        CHECK(bad_pool.num_threads() == 2u);
        CHECK(!bad_pool.pinning_ok());
        std::atomic<uint32_t> hits{0u};
        bad_pool.dispatch_all([&](const cheetah_core::ThreadContext&) {
            hits.fetch_add(1u, std::memory_order_relaxed);
        });
        CHECK(hits.load(std::memory_order_relaxed) == 2u);
    }
#endif
}

// ============================================================================
// 5. BUG-13 + XFER-05: Synthetic CPUID Matrix & CHEETAH_ISA_AVX512 = 7 API
// ============================================================================
void test_bug13_xfer05_cpuid_and_avx512_api() {
    std::printf("[5/8] BUG-13 + XFER-05 CPUID matrix & CHEETAH_ISA_AVX512 = 7 API...\n");
    using namespace cheetah_internal;

    // 5a. Baseline-only CPU
    {
        X86CpuidFeatures f{};
        const uint32_t caps = evaluate_x86_isa_caps(f, false, true, true, true);
        CHECK(caps == kCapScalar);
        CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO, caps) == CHEETAH_ISA_SCALAR);
    }

    // 5b. SSSE3-only CPU
    {
        X86CpuidFeatures f{};
        f.has_ssse3 = true;
        const uint32_t caps = evaluate_x86_isa_caps(f, false, true, true, true);
        CHECK(caps == (kCapScalar | kCapSsse3));
        CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO, caps) == CHEETAH_ISA_SSSE3);
    }

    // 5c. BUG-13: AVX2 without FMA/BMI1/BMI2 — allowed on GCC/Clang, rejected on MSVC /arch:AVX2
    {
        X86CpuidFeatures f{};
        f.has_ssse3 = true;
        f.has_osxsave = true;
        f.has_avx = true;
        f.xcr0 = 0x6u;
        f.has_leaf7 = true;
        f.has_avx2 = true;
        const uint32_t caps_gcc = evaluate_x86_isa_caps(f, /*msvc=*/false, true, true, true);
        const uint32_t caps_msvc = evaluate_x86_isa_caps(f, /*msvc=*/true, true, true, true);
        CHECK((caps_gcc & kCapAvx2) != 0u);
        CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO, caps_gcc) == CHEETAH_ISA_AVX2);
        CHECK((caps_msvc & kCapAvx2) == 0u);
        CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO, caps_msvc) == CHEETAH_ISA_SSSE3);

        // Adding FMA + BMI1 + BMI2 satisfies MSVC /arch:AVX2 gate.
        f.has_fma = true;
        f.has_bmi1 = true;
        f.has_bmi2 = true;
        const uint32_t caps_msvc_ok = evaluate_x86_isa_caps(f, /*msvc=*/true, true, true, true);
        CHECK((caps_msvc_ok & kCapAvx2) != 0u);
        CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO, caps_msvc_ok) == CHEETAH_ISA_AVX2);
    }

    // 5d. XFER-05: Plain AVX-512F+DQ+BW+VL (Skylake-X / Cascade Lake — NO GFNI!)
    {
        X86CpuidFeatures f{};
        f.has_ssse3 = true;
        f.has_fma = true;
        f.has_popcnt = true;
        f.has_osxsave = true;
        f.has_avx = true;
        f.has_f16c = true;
        f.xcr0 = 0xE6u;
        f.has_leaf7 = true;
        f.has_bmi1 = true;
        f.has_avx2 = true;
        f.has_bmi2 = true;
        f.has_gfni = false;
        f.has_avx512f = true;
        f.has_avx512dq = true;
        f.has_avx512cd = true;
        f.has_avx512bw = true;
        f.has_avx512vl = true;

        const uint32_t caps_on = evaluate_x86_isa_caps(f, false, true, /*compiled_512=*/true, true);
        CHECK((caps_on & kCapAvx512) != 0u);
        CHECK((caps_on & kCapAvx512Gfni) == 0u);
        CHECK((caps_on & kCapAvx2Gfni) == 0u);
        CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO, caps_on) == CHEETAH_ISA_AVX512);

        // Without compiled portable AVX-512 support, cleanly falls back to AVX2.
        const uint32_t caps_uncompiled = evaluate_x86_isa_caps(f, false, true, /*compiled_512=*/false, true);
        CHECK((caps_uncompiled & kCapAvx512) == 0u);
        CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO, caps_uncompiled) == CHEETAH_ISA_AVX2);

        // Without OS ZMM/opmask XCR0 bits (0xE6), AVX-512 must NOT be enabled.
        X86CpuidFeatures f_no_zmm = f;
        f_no_zmm.xcr0 = 0x6u;
        const uint32_t caps_no_zmm = evaluate_x86_isa_caps(f_no_zmm, false, true, true, true);
        CHECK((caps_no_zmm & kCapAvx512) == 0u);
        CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO, caps_no_zmm) == CHEETAH_ISA_AVX2);

        // Uniform AVX512DQ gate across compilers (aligned with tests/audit_isa.py).
        X86CpuidFeatures f_no_dq = f;
        f_no_dq.has_avx512dq = false;
        CHECK((evaluate_x86_isa_caps(f_no_dq, false, true, true, true) & kCapAvx512) == 0u);
        CHECK((evaluate_x86_isa_caps(f_no_dq, true, true, true, true) & kCapAvx512) == 0u);

        // MSVC /arch:AVX512 gate additionally requires CD + F16C + POPCNT.
        X86CpuidFeatures f_no_cd = f;
        f_no_cd.has_avx512cd = false;
        CHECK((evaluate_x86_isa_caps(f_no_cd, /*msvc=*/true, true, true, true) & kCapAvx512) == 0u);
        CHECK((evaluate_x86_isa_caps(f, /*msvc=*/true, true, true, true) & kCapAvx512) != 0u);
    }

    // 5e. Exact priority order: AVX512_GFNI > AVX2_GFNI > AVX512 > AVX2 > NEON > SSSE3 > SCALAR
    CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO,
                                kCapAvx512Gfni | kCapAvx2Gfni | kCapAvx512 | kCapAvx2 | kCapNeon | kCapSsse3 | kCapScalar) == CHEETAH_ISA_AVX512_GFNI);
    CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO,
                                kCapAvx2Gfni | kCapAvx512 | kCapAvx2 | kCapNeon | kCapSsse3 | kCapScalar) == CHEETAH_ISA_AVX2_GFNI);
    CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO,
                                kCapAvx512 | kCapAvx2 | kCapNeon | kCapSsse3 | kCapScalar) == CHEETAH_ISA_AVX512);
    CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO,
                                kCapAvx2 | kCapNeon | kCapSsse3 | kCapScalar) == CHEETAH_ISA_AVX2);
    CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO,
                                kCapNeon | kCapSsse3 | kCapScalar) == CHEETAH_ISA_NEON);
    CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO,
                                kCapSsse3 | kCapScalar) == CHEETAH_ISA_SSSE3);
    CHECK(resolve_isa_from_caps(CHEETAH_ISA_AUTO, kCapScalar) == CHEETAH_ISA_SCALAR);
    CHECK(resolve_isa_from_caps(CHEETAH_ISA_AVX512, kCapScalar) == CHEETAH_ISA_AVX512);

    // 5f. Public C API strings, compatibility guarantees & CHEETAH_ISA_AVX512 = 7 plan plumbing
    CHECK(std::strcmp(cheetah_isa_name(CHEETAH_ISA_AVX512), "AVX512") == 0);
    CHECK(std::strcmp(cheetah_isa_name(static_cast<CheetahCpuIsa>(8)), "UNKNOWN_ISA") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_TOWER_LCH), "TOWER_LCH_GF65536") == 0);

    CheetahOptions bad_opts = cheetah_options_default();
    bad_opts.cpu_isa = static_cast<CheetahCpuIsa>(8);
    PlanGuard bad_pg;
    CHECK(cheetah_plan_create(8u, 4u, 256u, &bad_opts, &bad_pg.plan) == CHEETAH_INVALID_ARGUMENT);

    // Try CHEETAH_ISA_AVX512 across Direct, GF256_LCH, and Tower_LCH; if host supports it,
    // verify bit-exact parity against SCALAR!
    struct Case {
        CheetahEngine eng;
        uint32_t K;
        uint32_t R;
        size_t S;
    };
    const Case cases[] = {
        {CHEETAH_ENGINE_DIRECT, 10u, 4u, 512u},
        {CHEETAH_ENGINE_GF256_LCH, 16u, 8u, 512u},
        {CHEETAH_ENGINE_TOWER_LCH, 20u, 8u, 512u},
    };
    for (const auto& c : cases) {
        CheetahOptions opts512 = cheetah_options_default();
        opts512.engine = c.eng;
        opts512.cpu_isa = CHEETAH_ISA_AVX512;
        opts512.num_threads = 1u;

        PlanGuard pg512;
        const CheetahResult rc = cheetah_plan_create(c.K, c.R, c.S, &opts512, &pg512.plan);
        CHECK(rc == CHEETAH_SUCCESS || rc == CHEETAH_PLATFORM_UNSUPPORTED);
        if (rc == CHEETAH_SUCCESS) {
            CHECK(cheetah_plan_isa(pg512.plan) == CHEETAH_ISA_AVX512);

            CheetahOptions opts_sc = cheetah_options_default();
            opts_sc.engine = c.eng;
            opts_sc.cpu_isa = CHEETAH_ISA_SCALAR;
            opts_sc.num_threads = 1u;
            PlanGuard pg_sc;
            CHECK(cheetah_plan_create(c.K, c.R, c.S, &opts_sc, &pg_sc.plan) == CHEETAH_SUCCESS);

            const size_t ws512_b = cheetah_plan_workspace_bytes(pg512.plan, c.S);
            const size_t wssc_b = cheetah_plan_workspace_bytes(pg_sc.plan, c.S);
            AlignedMemGuard ws512(ws512_b), wssc(wssc_b);
            AlignedMemGuard orig_slab(static_cast<size_t>(c.K) * c.S);
            AlignedMemGuard par512_slab(static_cast<size_t>(c.R) * c.S);
            AlignedMemGuard parsc_slab(static_cast<size_t>(c.R) * c.S);
            AlignedMemGuard rec_slab(static_cast<size_t>(c.K) * c.S);
            CHECK(ws512.ptr && wssc.ptr && orig_slab.ptr && par512_slab.ptr && parsc_slab.ptr && rec_slab.ptr);

            std::vector<const void*> orig(c.K);
            std::vector<void*> p512(c.R), psc(c.R);
            for (uint32_t i = 0; i < c.K; ++i) {
                uint8_t* p = static_cast<uint8_t*>(orig_slab.ptr) + static_cast<size_t>(i) * c.S;
                for (size_t b = 0; b < c.S; ++b) p[b] = pattern_byte(i, b, 512u + c.K);
                orig[i] = p;
            }
            for (uint32_t r = 0; r < c.R; ++r) {
                p512[r] = static_cast<uint8_t*>(par512_slab.ptr) + static_cast<size_t>(r) * c.S;
                psc[r] = static_cast<uint8_t*>(parsc_slab.ptr) + static_cast<size_t>(r) * c.S;
            }
            CHECK(cheetah_plan_encode(pg512.plan, c.S, orig.data(), p512.data(), ws512.ptr, ws512_b) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_encode(pg_sc.plan, c.S, orig.data(), psc.data(), wssc.ptr, wssc_b) == CHEETAH_SUCCESS);
            CHECK(std::memcmp(par512_slab.ptr, parsc_slab.ptr, static_cast<size_t>(c.R) * c.S) == 0);

            // Decode 2 data erasures using AVX512 plan.
            std::vector<const void*> orig_in = orig;
            std::vector<const void*> par_in(c.R);
            for (uint32_t r = 0; r < c.R; ++r) par_in[r] = p512[r];
            std::vector<void*> orig_out(c.K, nullptr);
            orig_in[0] = nullptr;
            orig_in[c.K - 1u] = nullptr;
            orig_out[0] = static_cast<uint8_t*>(rec_slab.ptr);
            orig_out[c.K - 1u] = static_cast<uint8_t*>(rec_slab.ptr) + c.S;
            CHECK(cheetah_plan_decode(pg512.plan, c.S, orig_in.data(), par_in.data(),
                                      orig_out.data(), ws512.ptr, ws512_b) == CHEETAH_SUCCESS);
            CHECK(std::memcmp(orig_out[0], orig[0], c.S) == 0);
            CHECK(std::memcmp(orig_out[c.K - 1u], orig[c.K - 1u], c.S) == 0);
        }
    }
}

// ============================================================================
// 6. BUG-18/19: Saturating Dispatch Fallback & 618-Entry Table Invariants
// ============================================================================
void test_bug18_19_dispatch_saturation() {
    std::printf("[6/8] BUG-18/19 618-entry dispatch table & saturating fallback...\n");
    using namespace cheetah_core::dispatch;
    CHECK(kOptimalDispatchCount == 618u);
    CHECK(kOptimalDispatchTable.size() == 618u);

    // Test BOTH a 64B-aligned near-zero wraparound size (16 * wrap_s < 64 KiB mod 2^64)
    // and a massive size to prove analytic_fallback saturates instead of wrapping.
    const size_t wrap_s = ((std::numeric_limits<size_t>::max() / size_t{16u}) + size_t{64u}) & ~size_t{63u};
    const auto fb_wrap = detail::analytic_fallback(16u, 12u, wrap_s, 8u);
    CHECK(fb_wrap.schedule.num_threads == 8u);
    CHECK(fb_wrap.schedule.use_hugepages);
    CHECK(fb_wrap.schedule.chunk_bytes > 0u);
    CHECK((fb_wrap.schedule.chunk_bytes & 63u) == 0u);

    const size_t huge_s = (std::numeric_limits<size_t>::max() / size_t{8u}) & ~size_t{63u};
    const auto fb_huge = detail::analytic_fallback(16u, 12u, huge_s, 8u);
    CHECK(fb_huge.schedule.num_threads == 8u);
    CHECK(fb_huge.schedule.use_hugepages);
    CHECK(fb_huge.schedule.chunk_bytes > 0u);
    CHECK((fb_huge.schedule.chunk_bytes & 63u) == 0u);

    const auto fb_ilp32 = detail::analytic_fallback(65536u, 32768u, size_t{65536u}, 8u);
    CHECK(fb_ilp32.schedule.num_threads == 8u);
    CHECK(fb_ilp32.schedule.use_hugepages);

    const auto fb_tiny = detail::analytic_fallback(4u, 2u, size_t{64u}, 8u);
    CHECK(fb_tiny.schedule.num_threads == 1u);
    CHECK(!fb_tiny.schedule.use_hugepages);
    CHECK(fb_tiny.schedule.chunk_bytes == 64u);

    CHECK(detail::clamp_chunk_64(0xFFFFFFFFu, size_t{65536u}) == 65536u);
    CHECK(detail::clamp_chunk_64(0xFFFFFFFFu, std::numeric_limits<size_t>::max()) == 0xFFFFFFC0u);
    CHECK(detail::clamp_chunk_64(0u, size_t{128u}) == 128u);
    CHECK(detail::clamp_chunk_64(0u, size_t{8192u}) == 4096u);
    CHECK(detail::clamp_chunk_64(1u, size_t{128u}) == 64u);

    // Out-of-table N > 65536 (PhiLCH32 domain) must cleanly hit analytic_fallback without wrap.
    const auto sel_big = select_optimal_dispatch(100000u, 80000u, size_t{4096u}, 8u);
    CHECK(!sel_big.exact_match);
    CHECK(sel_big.schedule.num_threads >= 1u && sel_big.schedule.num_threads <= 8u);
    CHECK((sel_big.schedule.chunk_bytes & 63u) == 0u);
}

// ============================================================================
// 7. POLISH-02/03: Multi-CCD dispatch_ccd0_team (slot 0 on CCD != 0) & Subsets
// ============================================================================
void test_polish02_ccd0_team_and_subset_wakeups() {
    std::printf("[7/8] POLISH-02/03 multi-CCD dispatch_ccd0_team (slot0 CCD!=0) & subset wakeups...\n");
    const auto live_topo = cheetah_core::discover_topology();
    const int avail = std::min<int>(live_topo.num_logical_cpus, 8);
    const auto allowed = live_topo.select_cpus(avail, cheetah_core::PinningPolicy::PhysicalPackedByCcd);
    CHECK(!allowed.empty());

    // Construct a synthetic 2-CCD topology where slot 0's CPU belongs to hardware CCD 1
    // (NOT CCD 0!), verifying Carbon's #1883 non-zero-CCD deadlock safety invariant.
    if (allowed.size() >= 4u) {
        const size_t half = allowed.size() / 2u;
        const size_t total = half * 2u;

        cheetah_core::HardwareTopology synth{};
        synth.num_logical_cpus = static_cast<int>(total);
        synth.num_physical_cores = static_cast<int>(total);
        synth.num_ccds = 2;
        synth.caches = live_topo.caches;

        for (int ccd = 0; ccd < 2; ++ccd) {
            cheetah_core::CcdDomain dom{};
            dom.ccd_id = ccd;
            dom.l3_bytes = 33554432u;
            for (size_t i = 0; i < half; ++i) {
                const int cpu = allowed[static_cast<size_t>(ccd) * half + i];
                cheetah_core::PhysicalCoreInfo core{};
                core.physical_core_id = cpu;
                core.ccd_id = ccd;
                core.primary_cpu = cpu;
                dom.physical_core_indices.push_back(static_cast<int>(synth.cores.size()));
                dom.primary_cpus.push_back(cpu);
                dom.all_cpus.push_back(cpu);
                synth.cores.push_back(core);
            }
            synth.ccds.push_back(dom);
        }

        // Order explicit_cpus so slot 0 is in CCD 1, followed by CCD 0 CPUs, then remaining CCD 1 CPUs.
        // Pin (and RAII-restore) caller onto allowed[half] (synthetic CCD 1) before constructing the
        // pool so PinnedThreadPool's library-mode caller-CPU swap deterministically places CCD 1 in slot 0.
        std::vector<int> explicit_cpus;
        explicit_cpus.reserve(total);
        explicit_cpus.push_back(allowed[half]);  // CCD 1 -> slot 0!
        for (size_t i = 0; i < half; ++i) explicit_cpus.push_back(allowed[i]);  // CCD 0
        for (size_t i = 1; i < half; ++i) explicit_cpus.push_back(allowed[half + i]);  // rest of CCD 1

#if defined(__linux__)
        AffinityRestoreGuard pin_restore;
        CHECK(cheetah_core::pin_current_thread_to_cpu(allowed[half]));
#endif
        cheetah_core::PinnedThreadPool pool(explicit_cpus, &synth, /*pin_caller_thread=*/false);
        CHECK(pool.num_threads() == static_cast<uint32_t>(total));
        CHECK(pool.num_active_ccds() == 2u);
        CHECK(pool.ccd0_team_size() == static_cast<uint32_t>(half));
        const uint32_t slot0_ccd = pool.thread_context(0).ccd_index;
        CHECK(pool.thread_context(0).hardware_ccd_id == 1);

#if defined(CHEETAH_ENABLE_POOL_DIAG)
        cheetah_core::reset_pool_diag();
#endif

        // 7a. dispatch_ccd0_team: MUST wake ONLY slot0's CCD team, null global_barrier (partial pool),
        // keep ccd_barrier valid (complete CCD team), and complete ccd_barrier 25x.
        std::vector<std::atomic<uint32_t>> hit_counts(total);
        for (auto& a : hit_counts) a.store(0u, std::memory_order_relaxed);

        for (int iter = 0; iter < 25; ++iter) {
            std::atomic<uint32_t> phase1{0u};
            std::atomic<uint32_t> phase2{0u};
            pool.dispatch_ccd0_team([&](const cheetah_core::ThreadContext& ctx) {
                CHECK_KEEP_GOING(ctx.ccd_index == slot0_ccd);
                CHECK_KEEP_GOING(ctx.global_barrier == nullptr);
                CHECK_KEEP_GOING(ctx.ccd_barrier != nullptr);
                hit_counts[ctx.global_tid].fetch_add(1u, std::memory_order_relaxed);
                phase1.fetch_add(1u, std::memory_order_relaxed);
                ctx.ccd_barrier->arrive_and_wait();
                CHECK_KEEP_GOING(phase1.load(std::memory_order_acquire) == static_cast<uint32_t>(half));
                phase2.fetch_add(1u, std::memory_order_relaxed);
                ctx.ccd_barrier->arrive_and_wait();
            });
            CHECK(phase1.load(std::memory_order_relaxed) == static_cast<uint32_t>(half));
            CHECK(phase2.load(std::memory_order_relaxed) == static_cast<uint32_t>(half));
        }
        for (uint32_t t = 0; t < static_cast<uint32_t>(total); ++t) {
            const uint32_t expected_hits = (pool.thread_context(t).ccd_index == slot0_ccd) ? 25u : 0u;
            CHECK(hit_counts[t].load(std::memory_order_relaxed) == expected_hits);
        }

#if defined(CHEETAH_ENABLE_POOL_DIAG)
        const auto diag_ccd0 = cheetah_core::get_pool_diag();
        CHECK(diag_ccd0.ccd0_team_dispatches == 25u);
        CHECK(diag_ccd0.worker_wakeups == 25u * static_cast<uint64_t>(half - 1u));
        cheetah_core::reset_pool_diag();
#endif

        // 7b. dispatch_shard_chunk_parallel: subset wakeups for chunks = 1, 2, 3, 5, 16;
        // verify dense [0, expected_t) global_tid/num_threads (P0-1) and nulled barriers (P1-2).
        const size_t chunk_cases[] = {1u, 2u, 3u, 5u, 16u};
        for (size_t chunks : chunk_cases) {
            std::vector<std::atomic<uint32_t>> covered(chunks);
            for (auto& c : covered) c.store(0u, std::memory_order_relaxed);
            std::vector<std::atomic<uint32_t>> tid_used(total);
            for (auto& u : tid_used) u.store(0u, std::memory_order_relaxed);
            const uint32_t expected_t = static_cast<uint32_t>(std::min<size_t>(total, chunks));

            pool.dispatch_shard_chunk_parallel(chunks, [&](const cheetah_core::ThreadContext& ctx,
                                                           size_t begin, size_t end) {
                CHECK_KEEP_GOING(ctx.global_tid < expected_t);
                CHECK_KEEP_GOING(ctx.num_threads == expected_t);
                CHECK_KEEP_GOING(ctx.global_barrier == nullptr);
                CHECK_KEEP_GOING(ctx.ccd_barrier == nullptr);
                tid_used[ctx.global_tid].fetch_add(1u, std::memory_order_relaxed);
                for (size_t i = begin; i < end; ++i) {
                    covered[i].fetch_add(1u, std::memory_order_relaxed);
                }
            });
            for (size_t i = 0; i < chunks; ++i) {
                CHECK(covered[i].load(std::memory_order_relaxed) == 1u);
            }
            for (size_t t = 0; t < total; ++t) {
                const uint32_t exp_use = (t < static_cast<size_t>(expected_t)) ? 1u : 0u;
                CHECK(tid_used[t].load(std::memory_order_relaxed) == exp_use);
            }
        }

        // 7b-2. P0-1 ASan regression: 4-thread 2-CCD PhysicalSpreadAcrossCcds pool
        // (tid 0,2 on CCD 0, tid 1,3 on CCD 1 => ccd_local_order_ = [0, 2, 1, 3]) running
        // Regime1GF256LCH (K=100, R=20, S=128 => 2 tiles < 4 threads) and Regime2BTowerLCH
        // (K=300, R=20, S=128 => 2 tiles < 4 threads) with exact-sized malloc-backed workspace.
        {
            const std::vector<int> spread_cpus = synth.select_cpus(
                4, cheetah_core::PinningPolicy::PhysicalSpreadAcrossCcds);
            CHECK(spread_cpus.size() == 4u);
#if defined(__linux__)
            AffinityRestoreGuard spread_restore;
            CHECK(cheetah_core::pin_current_thread_to_cpu(spread_cpus[0]));
#endif
            cheetah_core::PinnedThreadPool spread_pool(spread_cpus, &synth, /*pin_caller_thread=*/false);
            CHECK(spread_pool.num_threads() == 4u);
            CHECK(spread_pool.num_active_ccds() == 2u);

            auto run_spread_codec = [&](const cheetah_core::IErasureCodec& codec, uint32_t K, uint32_t R) {
                constexpr size_t S = 128u;
                const uint32_t N = K + R;
                const size_t wsb = codec.workspace_bytes(S);
                CHECK(wsb > 0u && wsb != cheetah_core::kWorkspaceOverflow);

                // Exact-sized allocation so ASan catches a 1-byte slab overrun immediately!
                AlignedMemGuard exact_ws(wsb);
                CHECK(exact_ws.ptr != nullptr);
                cheetah_core::CodecWorkspace ws{};
                ws.storage.ptr = static_cast<uint8_t*>(exact_ws.ptr);
                ws.storage.size = wsb;
                ws.storage.capacity = wsb;
                struct DetachWs {
                    cheetah_core::CodecWorkspace& w;
                    ~DetachWs() {
                        w.storage.ptr = nullptr;
                        w.storage.size = 0u;
                        w.storage.capacity = 0u;
                    }
                } detach{ws};

                AlignedMemGuard slab(static_cast<size_t>(N) * S);
                AlignedMemGuard ref_slab(static_cast<size_t>(N) * S);
                CHECK(slab.ptr && ref_slab.ptr);
                std::vector<const uint8_t*> orig_ptrs(K);
                std::vector<uint8_t*> par_ptrs(R);
                std::vector<uint8_t*> shards(N);
                for (uint32_t i = 0u; i < K; ++i) {
                    uint8_t* p = static_cast<uint8_t*>(slab.ptr) + static_cast<size_t>(i) * S;
                    for (size_t b = 0; b < S; ++b) p[b] = pattern_byte(i, b, 303u + K);
                    orig_ptrs[i] = p;
                    shards[i] = p;
                }
                for (uint32_t r = 0u; r < R; ++r) {
                    uint8_t* p = static_cast<uint8_t*>(slab.ptr) + static_cast<size_t>(K + r) * S;
                    par_ptrs[r] = p;
                    shards[K + r] = p;
                }
                CHECK(codec.encode(orig_ptrs.data(), par_ptrs.data(), S, ws, &spread_pool) ==
                      cheetah_core::CodecStatus::Ok);
                std::memcpy(ref_slab.ptr, slab.ptr, static_cast<size_t>(N) * S);

                std::vector<uint8_t> mask(N, 0u);
                mask[0] = 1u;
                mask[K / 2u] = 1u;
                mask[K + 1u] = 1u;
                for (uint32_t i = 0u; i < N; ++i) {
                    if (mask[i]) std::memset(shards[i], 0xEE, S);
                }
                CHECK(codec.decode(shards.data(), mask.data(), S, ws, &spread_pool,
                                   cheetah_core::DecodeMode::RecoverAllErased) ==
                      cheetah_core::CodecStatus::Ok);
                CHECK(std::memcmp(slab.ptr, ref_slab.ptr, static_cast<size_t>(N) * S) == 0);
            };

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
            if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
                cheetah_core::ScheduleConfig sc1 =
                    cheetah_core::dispatch::detail::analytic_fallback(120u, 100u, 128u, 4u).schedule;
                sc1.family = cheetah_core::CodecFamily::Regime1_LCH_GF256;
                sc1.chunk_bytes = 64u;
                sc1.num_threads = 4u;
                sc1.parallel_strategy = cheetah_core::ParallelStrategy::ShardChunkParallel;
                auto r1 = cheetah_core::make_regime1_codec(sc1);
                CHECK(r1 != nullptr);
                run_spread_codec(*r1, 100u, 20u);

                cheetah_core::ScheduleConfig sc2 =
                    cheetah_core::dispatch::detail::analytic_fallback(320u, 300u, 128u, 4u).schedule;
                sc2.family = cheetah_core::CodecFamily::Regime2B_TowerLCH;
                sc2.chunk_bytes = 64u;
                sc2.num_threads = 4u;
                sc2.parallel_strategy = cheetah_core::ParallelStrategy::ShardChunkParallel;
                auto r2 = cheetah_core::make_regime2b_codec(sc2);
                CHECK(r2 != nullptr);
                run_spread_codec(*r2, 300u, 20u);
            }
#endif
            // Also exercise portable LCH under the same 4-thread 2-CCD PhysicalSpreadAcrossCcds pool.
            cheetah_core::ScheduleConfig scp{};
            scp.family = cheetah_core::CodecFamily::Regime1_LCH_GF256;
            scp.K = 100u; scp.M = 20u; scp.N = 120u;
            scp.symbol_bits = 8u;
            scp.chunk_bytes = 64u;
            scp.num_threads = 4u;
            scp.parallel_strategy = cheetah_core::ParallelStrategy::ShardChunkParallel;
            scp.use_planar_layout = true;
            auto port = cheetah_core::portable::make_portable_codec(scp, CHEETAH_ISA_SCALAR);
            CHECK(port != nullptr);
            run_spread_codec(*port, 100u, 20u);
        }

        // 7c. dispatch_2d_ccd_hybrid: chunks = 1 (< num_active_ccds) wakes ONLY slot 0's CCD team;
        // chunks = 2 and 7 cover every slab cleanly across both CCDs with ccd_barrier sync.
        {
            std::vector<std::atomic<uint32_t>> tid_used(total);
            for (auto& u : tid_used) u.store(0u, std::memory_order_relaxed);
            std::atomic<uint32_t> chunk0_threads{0u};

            pool.dispatch_2d_ccd_hybrid(1u, [&](const cheetah_core::ThreadContext& ctx,
                                                size_t slab_begin, size_t slab_end) {
                CHECK_KEEP_GOING(ctx.global_barrier == nullptr);
                CHECK_KEEP_GOING(ctx.ccd_index == slot0_ccd);
                CHECK_KEEP_GOING(slab_begin == 0u && slab_end == 1u);
                tid_used[ctx.global_tid].store(1u, std::memory_order_relaxed);
                chunk0_threads.fetch_add(1u, std::memory_order_relaxed);
                ctx.ccd_barrier->arrive_and_wait();
            });
            CHECK(chunk0_threads.load(std::memory_order_relaxed) == static_cast<uint32_t>(half));
            for (uint32_t t = 0; t < static_cast<uint32_t>(total); ++t) {
                const uint32_t exp = (pool.thread_context(t).ccd_index == slot0_ccd) ? 1u : 0u;
                CHECK(tid_used[t].load(std::memory_order_relaxed) == exp);
            }
        }
        for (size_t chunks : {size_t{2u}, size_t{7u}}) {
            std::vector<std::atomic<uint32_t>> chunk_hits(chunks);
            for (auto& c : chunk_hits) c.store(0u, std::memory_order_relaxed);
            pool.dispatch_2d_ccd_hybrid(chunks, [&](const cheetah_core::ThreadContext& ctx,
                                                    size_t slab_begin, size_t slab_end) {
                CHECK_KEEP_GOING(ctx.global_barrier == nullptr);
                ctx.ccd_barrier->arrive_and_wait();
                if (ctx.local_tid == 0u) {
                    for (size_t i = slab_begin; i < slab_end; ++i) {
                        chunk_hits[i].fetch_add(1u, std::memory_order_relaxed);
                    }
                }
                ctx.ccd_barrier->arrive_and_wait();
            });
            for (size_t i = 0; i < chunks; ++i) {
                CHECK(chunk_hits[i].load(std::memory_order_relaxed) == 1u);
            }
        }
    }

    // 7d. Concurrent shared `const CheetahPlan*` torture across 4 threads (TSan verification).
    {
        CheetahOptions opts = cheetah_options_default();
        opts.num_threads = 2u;
        PlanGuard pg;
        CHECK(cheetah_plan_create(12u, 4u, 2048u, &opts, &pg.plan) == CHEETAH_SUCCESS);
        const size_t S = 2048u;
        const size_t wsb = cheetah_plan_workspace_bytes(pg.plan, S);

        std::atomic<int> thread_errs{0};
        std::vector<std::thread> threads;
        for (int th = 0; th < 4; ++th) {
            threads.emplace_back([&, th]() {
                AlignedMemGuard ws(wsb);
                AlignedMemGuard orig_slab(12u * S);
                AlignedMemGuard par_slab(4u * S);
                AlignedMemGuard rec_slab(2u * S);
                if (!ws.ptr || !orig_slab.ptr || !par_slab.ptr || !rec_slab.ptr) {
                    thread_errs.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                std::vector<const void*> orig(12u);
                std::vector<void*> par(4u);
                std::vector<const void*> par_c(4u);
                for (uint32_t i = 0; i < 12u; ++i) {
                    uint8_t* p = static_cast<uint8_t*>(orig_slab.ptr) + static_cast<size_t>(i) * S;
                    for (size_t b = 0; b < S; ++b) p[b] = pattern_byte(i, b, static_cast<uint32_t>(700 + th));
                    orig[i] = p;
                }
                for (uint32_t r = 0; r < 4u; ++r) {
                    par[r] = static_cast<uint8_t*>(par_slab.ptr) + static_cast<size_t>(r) * S;
                    par_c[r] = par[r];
                }
                for (int it = 0; it < 6; ++it) {
                    if (cheetah_plan_encode(pg.plan, S, orig.data(), par.data(), ws.ptr, wsb) != CHEETAH_SUCCESS ||
                        cheetah_plan_verify(pg.plan, S, orig.data(), par_c.data(), ws.ptr, wsb) != CHEETAH_SUCCESS) {
                        thread_errs.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    std::vector<const void*> orig_in = orig;
                    std::vector<void*> orig_out(12u, nullptr);
                    orig_in[1] = nullptr;
                    orig_in[9] = nullptr;
                    orig_out[1] = static_cast<uint8_t*>(rec_slab.ptr);
                    orig_out[9] = static_cast<uint8_t*>(rec_slab.ptr) + S;
                    if (cheetah_plan_decode(pg.plan, S, orig_in.data(), par_c.data(),
                                            orig_out.data(), ws.ptr, wsb) != CHEETAH_SUCCESS ||
                        std::memcmp(orig_out[1], orig[1], S) != 0 ||
                        std::memcmp(orig_out[9], orig[9], S) != 0) {
                        thread_errs.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        for (auto& t : threads) t.join();
        CHECK(thread_errs.load(std::memory_order_relaxed) == 0);
    }
}

// ============================================================================
// 8. Track 0 SharedDecodePlan / PreparedRepairPlan Fallback & Concurrency
// ============================================================================
void test_t0_shared_decode_plan_fallback() {
    std::printf("[8/8] T0.2 / 7.5a SharedDecodePlan & PreparedRepairPlan fallback + TSan...\n");
    using namespace cheetah_core;

    const CodecFamily families[] = {
        CodecFamily::Regime0_AffineGFNI,
        CodecFamily::Regime1_LCH_GF256,
    };

    for (CodecFamily fam : families) {
        ScheduleConfig sc{};
        sc.family = fam;
        sc.K = 12u;
        sc.M = 4u;
        sc.N = 16u;
        sc.symbol_bits = 8u;
        sc.chunk_bytes = 1024u;
        sc.num_threads = 1u;

        auto codec = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
        auto foreign_codec = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
        CHECK(codec != nullptr && foreign_codec != nullptr);

        // Prepare SharedDecodePlan for 2 data + 1 parity erasures.
        std::vector<uint8_t> mask(sc.N, 0u);
        mask[2] = 1u;
        mask[10] = 1u;
        mask[14] = 1u;  // parity index 2

        SharedDecodePlan shared;
        CHECK(codec->prepare_shared_decode_plan(mask.data(), DecodeMode::RecoverAllErased, shared) == CodecStatus::Ok);
        CHECK(shared != nullptr && shared->valid());
        CHECK(shared->desc.K == 12u && shared->desc.M == 4u && shared->desc.N == 16u);
        CHECK(shared->desc.erased_data_count == 2u);
        CHECK(shared->desc.erased_parity_count == 1u);
        CHECK(shared->desc.total_erased_count == 3u);
        CHECK(shared->desc.immutable_shared_safe);

        const size_t S = 1024u;
        const size_t req_ws = codec->prepared_repair_workspace_bytes(*shared, S);
        CHECK(req_ws != kWorkspaceOverflow);

        // Foreign codec instance must reject this PreparedRepairPlan!
        CHECK(foreign_codec->prepared_repair_workspace_bytes(*shared, S) == kWorkspaceOverflow);
        {
            auto ws_f = make_workspace(*foreign_codec, S, false, false);
            std::vector<uint8_t*> dummy(sc.N, nullptr);
            CHECK(foreign_codec->execute_repair_plan(*shared, dummy.data(), S, ws_f, nullptr) ==
                  CodecStatus::InvalidArguments);
        }

        // Self-reprepare aliasing safety: pass shared->desc.erased_mask.data() directly back in.
        CHECK(codec->prepare_shared_decode_plan(
                  shared->desc.erased_mask.data(), DecodeMode::RecoverAllErased, shared) == CodecStatus::Ok);
        CHECK(shared != nullptr && shared->valid());
        CHECK(shared->desc.total_erased_count == 3u);

        // Concurrent 4-thread lockstep execution sharing the exact same const codec & SharedDecodePlan.
        std::atomic<int> errs{0};
        std::vector<std::thread> workers;
        for (int th = 0; th < 4; ++th) {
            workers.emplace_back([&, th]() {
                auto ws = make_workspace(*codec, S, false, false);
                if (req_ws > ws.capacity_bytes()) {
                    ws.ensure(req_ws, false, false);
                }
                AlignedBuffer ref_slab = allocate_aligned_buffer(static_cast<size_t>(sc.N) * S, false, false);
                AlignedBuffer work_slab = allocate_aligned_buffer(static_cast<size_t>(sc.N) * S, false, false);
                if (!ref_slab || !work_slab) {
                    errs.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                std::vector<const uint8_t*> data_ptrs(sc.K);
                std::vector<uint8_t*> par_ptrs(sc.M);
                std::vector<uint8_t*> shards(sc.N);
                for (uint32_t i = 0; i < sc.K; ++i) {
                    uint8_t* p = ref_slab.ptr + static_cast<size_t>(i) * S;
                    for (size_t b = 0; b < S; ++b) p[b] = pattern_byte(i, b, static_cast<uint32_t>(900 + th));
                    data_ptrs[i] = p;
                }
                for (uint32_t r = 0; r < sc.M; ++r) {
                    par_ptrs[r] = ref_slab.ptr + static_cast<size_t>(sc.K + r) * S;
                }
                if (codec->encode(data_ptrs.data(), par_ptrs.data(), S, ws, nullptr) != CodecStatus::Ok) {
                    errs.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                for (int it = 0; it < 8; ++it) {
                    std::memcpy(work_slab.ptr, ref_slab.ptr, static_cast<size_t>(sc.N) * S);
                    for (uint32_t i = 0; i < sc.N; ++i) {
                        shards[i] = work_slab.ptr + static_cast<size_t>(i) * S;
                        if (mask[i]) {
                            std::memset(shards[i], 0xEE, S);
                        }
                    }
                    if (codec->execute_repair_plan(*shared, shards.data(), S, ws, nullptr) != CodecStatus::Ok) {
                        errs.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    if (std::memcmp(work_slab.ptr, ref_slab.ptr, static_cast<size_t>(sc.N) * S) != 0) {
                        errs.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        for (auto& t : workers) t.join();
        CHECK(errs.load(std::memory_order_relaxed) == 0);
    }
}

}  // namespace

int main() {
    if (cheetah_init() != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "FAIL: cheetah_init() failed\n");
        return 1;
    }

    // Run BUG-04 FIRST so it observes the initial unfiltered singleton creation under a 1-CPU mask!
    test_bug04_affinity_narrow_to_wide();
    test_bug01_workspace_lifetime();
    test_bug05_dynamic_cpuset_and_non_broadening();
    test_bug06_preallocated_pinning_and_status();
    test_bug13_xfer05_cpuid_and_avx512_api();
    test_bug18_19_dispatch_saturation();
    test_polish02_ccd0_team_and_subset_wakeups();
    test_t0_shared_decode_plan_fallback();

    const int total_failures = g_failures.load(std::memory_order_relaxed);
    if (total_failures != 0) {
        std::fprintf(stderr, "FAILED: %d runtime test failure(s)\n", total_failures);
        return 1;
    }
    std::printf("PASS: All 8 Track 1 runtime test suites succeeded (0 failures)!\n");
    return 0;
}
