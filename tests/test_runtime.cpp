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

#include <atomic>
#include <cstdio>
#include <vector>

namespace cheetah_test_v2 {
inline std::atomic<int>& failure_counter() noexcept {
    static std::atomic<int> cnt{0};
    return cnt;
}
[[nodiscard]] inline bool try_scratch_bytes(const CheetahPlan* p,
                                            size_t s,
                                            uint32_t mask,
                                            uint32_t max_u,
                                            size_t& out) noexcept {
    out = 0u;
    const CheetahResult rc = ::cheetah_plan_scratch_bytes(p, s, mask, max_u, &out);
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "FAIL [cheetah_plan_scratch_bytes]: s=%zu mask=0x%x u=%u rc=%s\n",
                     s, mask, max_u, ::cheetah_result_string(rc));
        failure_counter().fetch_add(1, std::memory_order_relaxed);
        out = 0u;
        return false;
    }
    return true;
}
[[nodiscard]] inline bool try_ws_bytes(const CheetahPlan* p, size_t s, size_t& out) noexcept {
    return try_scratch_bytes(p, s, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, out);
}
[[nodiscard]] inline bool try_ver_ws_bytes(const CheetahPlan* p, size_t s, size_t& out) noexcept {
    return try_scratch_bytes(p, s, CHEETAH_OP_VERIFY, 0u, out);
}
[[nodiscard]] inline bool try_cor_ws_bytes(const CheetahPlan* p, size_t s, size_t& out) noexcept {
    return try_scratch_bytes(p, s, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, out);
}
[[nodiscard]] inline bool try_upd_ws_bytes(const CheetahPlan* p, size_t s, uint32_t u, size_t& out) noexcept {
    return try_scratch_bytes(p, s, CHEETAH_OP_UPDATE, u, out);
}
inline CheetahResult plan_create_s(uint32_t k, uint32_t r, size_t s,
                                   const CheetahOptions* opts, CheetahPlan** out) noexcept {
    CheetahOptions o = opts ? *opts : ::cheetah_options_default();
    o.hint_shard_bytes = (s <= 0xFFFFFFFFu) ? static_cast<uint32_t>(s) : 0u;
    return ::cheetah_plan_create(k, r, &o, out);
}
inline CheetahResult plan_verify_s(const CheetahPlan* p, size_t s,
                                   const void* const* orig, const void* const* rec,
                                   void* ws, size_t ws_bytes) noexcept {
    uint8_t valid = 0u;
    const CheetahResult rc = ::cheetah_plan_verify(p, s, orig, rec, &valid, ws, ws_bytes);
    if (rc != CHEETAH_SUCCESS) return rc;
    return (valid == 1u) ? CHEETAH_SUCCESS : CHEETAH_UNCORRECTABLE;
}
inline CheetahResult plan_decode_s(const CheetahPlan* p, size_t s,
                                   const void* const* orig_in, const void* const* rec_in,
                                   void* const* out_orig, void* const* out_rec,
                                   uint32_t rflags, void* ws, size_t ws_bytes) noexcept {
    const uint32_t K = ::cheetah_plan_original_count(p);
    const uint32_t R = ::cheetah_plan_recovery_count(p);
    std::vector<void*> shards(K + R, nullptr);
    std::vector<uint8_t> erased(K + R, 0u);
    for (uint32_t i = 0u; i < K; ++i) {
        if (orig_in && orig_in[i] != nullptr) shards[i] = const_cast<void*>(orig_in[i]);
        else { shards[i] = out_orig ? out_orig[i] : nullptr; erased[i] = 1u; }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (rec_in && rec_in[r] != nullptr) shards[K + r] = const_cast<void*>(rec_in[r]);
        else {
            shards[K + r] = ((rflags & CHEETAH_RECOVER_ALL) != 0u && out_rec) ? out_rec[r] : nullptr;
            erased[K + r] = 1u;
        }
    }
    return ::cheetah_plan_recover(p, s, shards.data(), erased.data(), rflags, ws, ws_bytes);
}
inline CheetahResult plan_decode_data(const CheetahPlan* p, size_t s,
                                      const void* const* orig_in, const void* const* rec_in,
                                      void* const* out_orig, void* ws, size_t ws_bytes) noexcept {
    return plan_decode_s(p, s, orig_in, rec_in, out_orig, nullptr, CHEETAH_RECOVER_DATA_ONLY, ws, ws_bytes);
}
inline CheetahResult plan_locate_s(const CheetahPlan* p, size_t s,
                                   const void* const* orig_in, const void* const* rec_in,
                                   CheetahErrorReport* rep, void* ws, size_t ws_bytes) noexcept {
    const uint32_t K = ::cheetah_plan_original_count(p);
    const uint32_t R = ::cheetah_plan_recovery_count(p);
    std::vector<const void*> shards(K + R, nullptr);
    std::vector<uint8_t> erased(K + R, 0u);
    for (uint32_t i = 0u; i < K; ++i) {
        shards[i] = orig_in ? orig_in[i] : nullptr;
        if (!shards[i]) erased[i] = 1u;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        shards[K + r] = rec_in ? rec_in[r] : nullptr;
        if (!shards[K + r]) erased[K + r] = 1u;
    }
    return ::cheetah_plan_locate(p, s, shards.data(), erased.data(), rep, ws, ws_bytes);
}
inline CheetahResult plan_correct_s(const CheetahPlan* p, size_t s,
                                    void* const* orig_rw, void* const* rec_rw,
                                    void* const* out_orig, void* const* out_rec,
                                    uint32_t flags, CheetahErrorReport* rep,
                                    void* ws, size_t ws_bytes) noexcept {
    const uint32_t K = ::cheetah_plan_original_count(p);
    const uint32_t R = ::cheetah_plan_recovery_count(p);
    std::vector<void*> shards(K + R, nullptr);
    std::vector<uint8_t> erased(K + R, 0u);
    for (uint32_t i = 0u; i < K; ++i) {
        if (orig_rw && orig_rw[i] != nullptr) shards[i] = orig_rw[i];
        else { shards[i] = out_orig ? out_orig[i] : nullptr; erased[i] = 1u; }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (rec_rw && rec_rw[r] != nullptr) shards[K + r] = rec_rw[r];
        else {
            shards[K + r] = ((flags & CHEETAH_CORRECT_ALL) != 0u && out_rec) ? out_rec[r] : nullptr;
            erased[K + r] = 1u;
        }
    }
    return ::cheetah_plan_correct(p, s, shards.data(), erased.data(), flags, rep, ws, ws_bytes);
}
inline CheetahResult plan_update_single_s(const CheetahPlan* p, size_t s, uint32_t idx,
                                          const void* old_d, const void* new_d,
                                          void* const* rec, void* ws, size_t ws_bytes) noexcept {
    CheetahParityUpdate u{old_d, new_d, idx};
    return ::cheetah_plan_update_parity(p, s, &u, 1u, rec, ws, ws_bytes);
}
inline CheetahResult plan_update_delta_s(const CheetahPlan* p, size_t s, uint32_t idx,
                                         const void* delta,
                                         void* const* rec, void* ws, size_t ws_bytes) noexcept {
    CheetahParityUpdate u{nullptr, delta, idx};
    return ::cheetah_plan_update_parity(p, s, &u, 1u, rec, ws, ws_bytes);
}
inline bool oneshot_ws_query(uint32_t k, uint32_t r, size_t s,
                             const CheetahOptions* opts, size_t& out_ws) noexcept {
    CheetahPlan* p = nullptr;
    if (plan_create_s(k, r, s, opts, &p) != CHEETAH_SUCCESS || !p) {
        out_ws = 0u;
        return false;
    }
    size_t w = 0u;
    const CheetahResult rc = ::cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, &w);
    ::cheetah_plan_destroy(p);
    if (rc != CHEETAH_SUCCESS) {
        out_ws = 0u;
        return false;
    }
    out_ws = w;
    return true;
}

inline CheetahResult oneshot_encode_s(size_t s, uint32_t k, uint32_t r,
                                      const void* const* orig, void* const* rec,
                                      void* ws, size_t ws_bytes) noexcept {
    CheetahPlan* p = nullptr;
    const CheetahResult crc = plan_create_s(k, r, s, nullptr, &p);
    if (crc != CHEETAH_SUCCESS) return crc;
    const CheetahResult erc = ::cheetah_plan_encode(p, s, orig, rec, ws, ws_bytes);
    ::cheetah_plan_destroy(p);
    return erc;
}
}  // namespace cheetah_test_v2


#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#if defined(__linux__)
# include <pthread.h>
# include <sched.h>
# include <signal.h>
# include <sys/wait.h>
# include <unistd.h>
#endif

#include "core/codec_api.hpp"
#include "core/cpu_caps.hpp"
#include "core/repair_contract.hpp"
#include "core/topology.hpp"
#include "optimal_rs_dispatch.hpp"
#include "portable/portable_factory.hpp"
#include "regime2b/regime2b_tower_lch32.hpp"
#include "shard_ec/shard_ec.hpp"

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
#include "core/regime0_direct.hpp"
#include "core/regime1_gf256_lch.hpp"
#include "core/regime2b_tower_lch.hpp"
#include "regime0/regime0_kernels_gfni.hpp"
#endif

// Internal non-exported CPUID evaluator helpers from src/cheetah_cpu.cpp (BUG-13 / XFER-05).
namespace cheetah_internal {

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

#if defined(__linux__)
static char* g_runtime_argv0 = nullptr;

[[noreturn]] static void exec_self_child_flag(char* flag) noexcept {
    if (g_runtime_argv0 != nullptr && g_runtime_argv0[0] != '\0') {
        char* argv_direct[] = {g_runtime_argv0, flag, nullptr};
        ::execv(g_runtime_argv0, argv_direct);
        if (errno == ENOEXEC) {
            // Foreign-ISA user-mode QEMU without binfmt_misc: honor CHEETAH_TEST_QEMU_RUNNER,
            // then probe 32-bit ARM qemu-arm(-static) or 64-bit ARM qemu-aarch64(-static).
            if (const char* qrunner = ::getenv("CHEETAH_TEST_QEMU_RUNNER");
                qrunner != nullptr && qrunner[0] != 0) {
                char* argv_qr[] = {const_cast<char*>(qrunner), g_runtime_argv0, flag, nullptr};
                ::execv(qrunner, argv_qr);
            }
#if defined(__arm__)
            char lopt[] = "-L";
            const char* env_ldir = ::getenv("QEMU_LD_PREFIX");
            char def_ldir[] = "/usr/arm-linux-gnueabihf";
            char* ldir = (env_ldir && env_ldir[0] != 0) ? const_cast<char*>(env_ldir) : def_ldir;
            char qbin_s[] = "/usr/bin/qemu-arm-static";
            char* argv_qs[] = {qbin_s, lopt, ldir, g_runtime_argv0, flag, nullptr};
            ::execv(qbin_s, argv_qs);
            char qbin[] = "/usr/bin/qemu-arm";
            char* argv_qemu[] = {qbin, lopt, ldir, g_runtime_argv0, flag, nullptr};
            ::execv(qbin, argv_qemu);
#else
            char qbin[] = "/usr/bin/qemu-aarch64";
            char lopt[] = "-L";
            char ldir[] = "/usr/aarch64-linux-gnu";
            char* argv_qemu[] = {qbin, lopt, ldir, g_runtime_argv0, flag, nullptr};
            ::execv(qbin, argv_qemu);
#endif
            char pexe[] = "/proc/self/exe";
            char* argv_pexe[] = {pexe, g_runtime_argv0, flag, nullptr};
            ::execv(pexe, argv_pexe);
        }
    }
    char exe[] = "/proc/self/exe";
    char* argv_child[] = {exe, flag, nullptr};
    ::execv("/proc/self/exe", argv_child);
    _exit(127);
}
#endif


std::atomic<int>& g_failures = cheetah_test_v2::failure_counter();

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
    size_t requested = 0u;
    explicit AlignedMemGuard(size_t bytes)
        : ptr(bytes > 0u ? cheetah_alloc_aligned(bytes) : nullptr), requested(bytes) {
        if (bytes > 0u && !ptr) {
            std::fprintf(stderr, "FATAL: cheetah_alloc_aligned(%zu) failed\n", bytes);
            std::abort();
        }
    }
    ~AlignedMemGuard() {
        if (ptr) {
            cheetah_free_aligned(ptr);
        }
    }
    explicit operator bool() const noexcept { return requested == 0u || ptr != nullptr; }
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
    CHECK(cheetah_test_v2::plan_create_s(16u, 4u, 65536u, &opts, &narrow_plan.plan) == CHEETAH_SUCCESS);
    CHECK(cheetah_plan_num_threads(narrow_plan.plan) == 1u);

    // Step B: Widen affinity to 4 CPUs; a newly created plan MUST NOT stay locked at 1T.
    if (guard.initial_cpus.size() >= 4u) {
        std::vector<int> wide4(guard.initial_cpus.begin(), guard.initial_cpus.begin() + 4);
        CHECK(cheetah_core::pin_current_thread_to_cpus(wide4));

        const auto wide_topo = cheetah_core::discover_topology();
        CHECK(wide_topo.num_logical_cpus == 4);

        PlanGuard wide_plan;
        CHECK(cheetah_test_v2::plan_create_s(16u, 4u, 65536u, &opts, &wide_plan.plan) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_num_threads(wide_plan.plan) == 4u);

        // Smoke encode + verify on the widened 4T plan.
        const size_t S = 4096u;
        size_t wsb = 0u;
        CHECK(cheetah_test_v2::try_ws_bytes(wide_plan.plan, S, wsb));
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
        CHECK(cheetah_test_v2::plan_verify_s(wide_plan.plan, S, orig.data(), par_c.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);

        // Synthetic stale-base refresh test: base only has c0 while live mask has 4 CPUs.
        const auto refreshed = cheetah_core::filter_topology_by_affinity(narrow_topo);
        CHECK(refreshed.num_logical_cpus == 4);
    }

    // Step C: Switch to a disjoint 4-CPU set when >= 8 CPUs are available.
    if (guard.initial_cpus.size() >= 8u) {
        std::vector<int> disjoint4(guard.initial_cpus.begin() + 4, guard.initial_cpus.begin() + 8);
        CHECK(cheetah_core::pin_current_thread_to_cpus(disjoint4));

        PlanGuard disjoint_plan;
        CHECK(cheetah_test_v2::plan_create_s(16u, 4u, 65536u, &opts, &disjoint_plan.plan) == CHEETAH_SUCCESS);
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
    CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts, &pg.plan) == CHEETAH_SUCCESS);
    size_t wsb = 0u;
    CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, S, wsb));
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
        CHECK(cheetah_test_v2::plan_verify_s(pg.plan, S, orig_ptrs.data(), par_const_ptrs.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);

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
        CHECK(cheetah_test_v2::plan_decode_s(pg.plan, S,
                                     orig_in.data(), par_in.data(),
                                     orig_out.data(), par_out.data(),
                                     CHEETAH_RECOVER_ALL,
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
        CHECK(pool.dispatch_all([&](const cheetah_core::ThreadContext&) noexcept {
            hits.fetch_add(1u, std::memory_order_relaxed);
        }));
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
        CHECK(bad_pool.dispatch_all([&](const cheetah_core::ThreadContext&) noexcept {
            hits.fetch_add(1u, std::memory_order_relaxed);
        }));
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
    CHECK(std::strcmp(cheetah_isa_name(CHEETAH_ISA_NEON_SHA3), "NEON_SHA3") == 0);
    CHECK(std::strcmp(cheetah_isa_name(CHEETAH_ISA_SVE2), "SVE2") == 0);
    CHECK(std::strcmp(cheetah_isa_name(CHEETAH_ISA_WASM_SIMD128), "WASM_SIMD128") == 0);
    CHECK(std::strcmp(cheetah_isa_name(static_cast<CheetahCpuIsa>(11)), "UNKNOWN_ISA") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_PHILCH16), "PHILCH16") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_PHILCH32), "PHILCH32") == 0);

    CheetahOptions bad_opts = cheetah_options_default();
    bad_opts.cpu_isa = static_cast<CheetahCpuIsa>(11);
    PlanGuard bad_pg;
    CHECK(cheetah_test_v2::plan_create_s(8u, 4u, 256u, &bad_opts, &bad_pg.plan) == CHEETAH_INVALID_ARGUMENT);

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
        {CHEETAH_ENGINE_PHILCH16, 20u, 8u, 512u},
    };
    for (const auto& c : cases) {
        CheetahOptions opts512 = cheetah_options_default();
        opts512.engine = c.eng;
        opts512.cpu_isa = CHEETAH_ISA_AVX512;
        opts512.num_threads = 1u;

        PlanGuard pg512;
        const CheetahResult rc = cheetah_test_v2::plan_create_s(c.K, c.R, c.S, &opts512, &pg512.plan);
        CHECK(rc == CHEETAH_SUCCESS || rc == CHEETAH_PLATFORM_UNSUPPORTED);
        if (rc == CHEETAH_SUCCESS) {
            CHECK(cheetah_plan_isa(pg512.plan) == CHEETAH_ISA_AVX512);

            CheetahOptions opts_sc = cheetah_options_default();
            opts_sc.engine = c.eng;
            opts_sc.cpu_isa = CHEETAH_ISA_SCALAR;
            opts_sc.num_threads = 1u;
            PlanGuard pg_sc;
            CHECK(cheetah_test_v2::plan_create_s(c.K, c.R, c.S, &opts_sc, &pg_sc.plan) == CHEETAH_SUCCESS);

            size_t ws512_b = 0u;

            CHECK(cheetah_test_v2::try_ws_bytes(pg512.plan, c.S, ws512_b));
            size_t wssc_b = 0u;
            CHECK(cheetah_test_v2::try_ws_bytes(pg_sc.plan, c.S, wssc_b));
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
            CHECK(cheetah_test_v2::plan_decode_data(pg512.plan, c.S, orig_in.data(), par_in.data(),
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

    // Out-of-table N > 65536 (PhiLCH32 domain): 0 table entries may match N=100000,
    // analytic_fallback must saturate cleanly, AND production cheetah_plan_create(AUTO)
    // must route N=100000 strictly to CHEETAH_ENGINE_PHILCH32 while rejecting 8/16-bit engines!
    for (const auto& e : kOptimalDispatchTable) {
        CHECK(!detail::is_entry_domain_valid(e, 100000u, 80000u));
    }
    const auto sel_big = detail::analytic_fallback(100000u, 80000u, size_t{4096u}, 8u);
    CHECK(!sel_big.exact_match);
    CHECK(sel_big.schedule.num_threads >= 1u && sel_big.schedule.num_threads <= 8u);
    CHECK((sel_big.schedule.chunk_bytes & 63u) == 0u);

    {
        CheetahOptions opts_big = cheetah_options_default();
        opts_big.engine = CHEETAH_ENGINE_AUTO;
        opts_big.num_threads = 0u;
        opts_big.hint_shard_bytes = 4096u;
        PlanGuard pg_big;
        CHECK(cheetah_plan_create(99996u, 4u, &opts_big, &pg_big.plan) == CHEETAH_SUCCESS &&
              pg_big.plan != nullptr);
        CHECK(cheetah_plan_engine(pg_big.plan) == CHEETAH_ENGINE_PHILCH32);
        CHECK(cheetah_plan_granularity(pg_big.plan) == 4u);
        CHECK(cheetah_plan_num_threads(pg_big.plan) >= 1u &&
              cheetah_plan_num_threads(pg_big.plan) <= 64u);
        size_t big_ws = 0u;
        CHECK(cheetah_plan_scratch_bytes(pg_big.plan, 4096u, CHEETAH_OP_ENCODE, 0u, &big_ws) ==
                  CHEETAH_SUCCESS &&
              big_ws > 0u);

        for (CheetahEngine bad_eng : {CHEETAH_ENGINE_DIRECT, CHEETAH_ENGINE_GF256_LCH, CHEETAH_ENGINE_PHILCH16}) {
            CheetahOptions opts_bad = opts_big;
            opts_bad.engine = bad_eng;
            PlanGuard pg_bad;
            CHECK(cheetah_plan_create(99996u, 4u, &opts_bad, &pg_bad.plan) == CHEETAH_UNSUPPORTED &&
                  pg_bad.plan == nullptr);
        }
    }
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
            CHECK(pool.dispatch_ccd0_team([&](const cheetah_core::ThreadContext& ctx) noexcept {
                CHECK_KEEP_GOING(ctx.ccd_index == slot0_ccd);
                CHECK_KEEP_GOING(ctx.global_barrier == nullptr);
                CHECK_KEEP_GOING(ctx.ccd_barrier != nullptr);
                hit_counts[ctx.global_tid].fetch_add(1u, std::memory_order_relaxed);
                phase1.fetch_add(1u, std::memory_order_relaxed);
                CHECK_KEEP_GOING(ctx.ccd_barrier->arrive_and_wait());
                CHECK_KEEP_GOING(phase1.load(std::memory_order_acquire) == static_cast<uint32_t>(half));
                phase2.fetch_add(1u, std::memory_order_relaxed);
                CHECK_KEEP_GOING(ctx.ccd_barrier->arrive_and_wait());
            }));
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

            CHECK(pool.dispatch_shard_chunk_parallel(chunks, [&](const cheetah_core::ThreadContext& ctx,
                                                                 size_t begin, size_t end) noexcept {
                CHECK_KEEP_GOING(ctx.global_tid < expected_t);
                CHECK_KEEP_GOING(ctx.num_threads == expected_t);
                CHECK_KEEP_GOING(ctx.global_barrier == nullptr);
                CHECK_KEEP_GOING(ctx.ccd_barrier == nullptr);
                tid_used[ctx.global_tid].fetch_add(1u, std::memory_order_relaxed);
                for (size_t i = begin; i < end; ++i) {
                    covered[i].fetch_add(1u, std::memory_order_relaxed);
                }
            }));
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

            CHECK(pool.dispatch_2d_ccd_hybrid(1u, [&](const cheetah_core::ThreadContext& ctx,
                                                      size_t slab_begin, size_t slab_end) noexcept {
                CHECK_KEEP_GOING(ctx.global_barrier == nullptr);
                CHECK_KEEP_GOING(ctx.ccd_index == slot0_ccd);
                CHECK_KEEP_GOING(slab_begin == 0u && slab_end == 1u);
                tid_used[ctx.global_tid].store(1u, std::memory_order_relaxed);
                chunk0_threads.fetch_add(1u, std::memory_order_relaxed);
                CHECK_KEEP_GOING(ctx.ccd_barrier->arrive_and_wait());
            }));
            CHECK(chunk0_threads.load(std::memory_order_relaxed) == static_cast<uint32_t>(half));
            for (uint32_t t = 0; t < static_cast<uint32_t>(total); ++t) {
                const uint32_t exp = (pool.thread_context(t).ccd_index == slot0_ccd) ? 1u : 0u;
                CHECK(tid_used[t].load(std::memory_order_relaxed) == exp);
            }
        }
        for (size_t chunks : {size_t{2u}, size_t{7u}}) {
            std::vector<std::atomic<uint32_t>> chunk_hits(chunks);
            for (auto& c : chunk_hits) c.store(0u, std::memory_order_relaxed);
            CHECK(pool.dispatch_2d_ccd_hybrid(chunks, [&](const cheetah_core::ThreadContext& ctx,
                                                          size_t slab_begin, size_t slab_end) noexcept {
                CHECK_KEEP_GOING(ctx.global_barrier == nullptr);
                CHECK_KEEP_GOING(ctx.ccd_barrier->arrive_and_wait());
                if (ctx.local_tid == 0u) {
                    for (size_t i = slab_begin; i < slab_end; ++i) {
                        chunk_hits[i].fetch_add(1u, std::memory_order_relaxed);
                    }
                }
                CHECK_KEEP_GOING(ctx.ccd_barrier->arrive_and_wait());
            }));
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
        CHECK(cheetah_test_v2::plan_create_s(12u, 4u, 2048u, &opts, &pg.plan) == CHEETAH_SUCCESS);
        const size_t S = 2048u;
        size_t wsb = 0u;
        CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, S, wsb));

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
                        cheetah_test_v2::plan_verify_s(pg.plan, S, orig.data(), par_c.data(), ws.ptr, wsb) != CHEETAH_SUCCESS) {
                        thread_errs.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    std::vector<const void*> orig_in = orig;
                    std::vector<void*> orig_out(12u, nullptr);
                    orig_in[1] = nullptr;
                    orig_in[9] = nullptr;
                    orig_out[1] = static_cast<uint8_t*>(rec_slab.ptr);
                    orig_out[9] = static_cast<uint8_t*>(rec_slab.ptr) + S;
                    if (cheetah_test_v2::plan_decode_data(pg.plan, S, orig_in.data(), par_c.data(),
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

// ============================================================================
// Wave-1 Permanent Witness Suites (P1-20, C-1, C-2a, C-2b)
// ============================================================================

struct RtSha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t buf[64] = {};
    size_t len = 0u;
    uint64_t total_bits = 0u;

    static inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t n) noexcept {
        total_bits += static_cast<uint64_t>(n) * 8u;
        size_t pos = 0u;
        if (len > 0u) {
            const size_t take = std::min<size_t>(64u - len, n);
            std::memcpy(buf + len, data, take);
            len += take;
            pos += take;
            if (len == 64u) { compress(buf); len = 0u; }
        }
        while (pos + 64u <= n) { compress(data + pos); pos += 64u; }
        if (pos < n) { std::memcpy(buf, data + pos, n - pos); len = n - pos; }
    }

    std::string hex_digest() noexcept {
        buf[len++] = 0x80u;
        if (len > 56u) {
            std::memset(buf + len, 0, 64u - len);
            compress(buf);
            len = 0u;
        }
        std::memset(buf + len, 0, 56u - len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xFFu);
        }
        compress(buf);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[static_cast<size_t>(i * 8 + j)] = kHex[(h[i] >> (28 - j * 4)) & 0xFu];
            }
        }
        return out;
    }
};

std::string rt_bytes_to_hex(const uint8_t* p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(n * 2u, '0');
    for (size_t i = 0u; i < n; ++i) {
        out[i * 2u] = kHex[p[i] >> 4];
        out[i * 2u + 1u] = kHex[p[i] & 0xFu];
    }
    return out;
}

struct RtWireVector {
    std::string name;
    std::string engine;
    uint32_t k = 0u;
    uint32_t r = 0u;
    size_t shard_bytes = 0u;
    uint32_t seed = 0u;
    std::string parity_sha256;
    std::string parity_head32_hex;
    std::string parity_tail32_hex;
};

std::string rt_extract_json_str(const std::string& obj, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    const size_t p = obj.find(pat);
    if (p == std::string::npos) return {};
    const size_t q1 = obj.find('"', obj.find(':', p) + 1u);
    if (q1 == std::string::npos) return {};
    const size_t q2 = obj.find('"', q1 + 1u);
    if (q2 == std::string::npos) return {};
    return obj.substr(q1 + 1u, q2 - q1 - 1u);
}

uint64_t rt_extract_json_u64(const std::string& obj, const std::string& key) {
    const std::string pat = "\"" + key + "\"";
    const size_t p = obj.find(pat);
    if (p == std::string::npos) return 0u;
    size_t s = obj.find(':', p) + 1u;
    while (s < obj.size() && (obj[s] == ' ' || obj[s] == '\t')) ++s;
    size_t e = s;
    while (e < obj.size() && obj[e] >= '0' && obj[e] <= '9') ++e;
    if (e <= s) return 0u;
    return std::stoull(obj.substr(s, e - s));
}

CheetahEngine rt_parse_engine(const std::string& s, uint32_t k, uint32_t r) {
    if (s == "DIRECT") return CHEETAH_ENGINE_DIRECT;
    if (s == "GF256_LCH") return CHEETAH_ENGINE_GF256_LCH;
    if (s == "PHILCH16") return CHEETAH_ENGINE_PHILCH16;
    if (s == "PHILCH32") return CHEETAH_ENGINE_PHILCH32;
    if (s == "TOWER_LCH_GF65536") {
        return (static_cast<uint64_t>(k) + static_cast<uint64_t>(r) > 65536ULL)
                   ? CHEETAH_ENGINE_PHILCH32
                   : CHEETAH_ENGINE_PHILCH16;
    }
    return CHEETAH_ENGINE_AUTO;
}

// 9. P1-20 Mandatory Implementation Gate: 11/11 wire_vectors.json across AUTO,
// every host-runnable forced ISA, and {1, 2, 4, 8, 16, 32, 64, 128} threads.
void test_wave1_wire_vectors_full_grid() {
    using namespace cheetah_core;
    const std::filesystem::path src_dir = std::filesystem::path(__FILE__).parent_path();
    const std::filesystem::path candidates[] = {
        src_dir / "wire_vectors.json",
        std::filesystem::path("tests/wire_vectors.json"),
        std::filesystem::path("../tests/wire_vectors.json"),
    };
    std::string text;
    for (const auto& path : candidates) {
        std::ifstream f(path);
        if (f.good()) {
            std::ostringstream ss;
            ss << f.rdbuf();
            text = ss.str();
            break;
        }
    }
    CHECK(!text.empty());

    const size_t arr_start = text.find("\"vectors\"");
    CHECK(arr_start != std::string::npos);
    size_t pos = text.find('[', arr_start);
    CHECK(pos != std::string::npos);
    std::vector<RtWireVector> vecs;
    std::set<std::string> seen_names;
    while (true) {
        const size_t ob = text.find('{', pos);
        if (ob == std::string::npos) break;
        const size_t oe = text.find('}', ob);
        CHECK(oe != std::string::npos);
        const std::string obj = text.substr(ob, oe - ob + 1u);
        RtWireVector v;
        v.name = rt_extract_json_str(obj, "name");
        CHECK(!v.name.empty() && seen_names.insert(v.name).second);
        v.engine = rt_extract_json_str(obj, "engine");
        v.k = static_cast<uint32_t>(rt_extract_json_u64(obj, "k"));
        v.r = static_cast<uint32_t>(rt_extract_json_u64(obj, "r"));
        v.shard_bytes = static_cast<size_t>(rt_extract_json_u64(obj, "shard_bytes"));
        v.seed = static_cast<uint32_t>(rt_extract_json_u64(obj, "seed"));
        v.parity_sha256 = rt_extract_json_str(obj, "parity_sha256");
        v.parity_head32_hex = rt_extract_json_str(obj, "parity_head32_hex");
        v.parity_tail32_hex = rt_extract_json_str(obj, "parity_tail32_hex");
        vecs.push_back(std::move(v));
        pos = oe + 1u;
    }
    CHECK(vecs.size() == 11u);

    const CheetahCpuIsa all_isas[] = {
        CHEETAH_ISA_AUTO,        CHEETAH_ISA_SCALAR,    CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_AVX2,        CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_AVX512,
        CHEETAH_ISA_AVX512_GFNI, CHEETAH_ISA_NEON,      CHEETAH_ISA_NEON_SHA3,
        CHEETAH_ISA_SVE2};
    std::vector<CheetahCpuIsa> runnable_isas;
    for (CheetahCpuIsa isa : all_isas) {
        if (isa == CHEETAH_ISA_AUTO) {
            runnable_isas.push_back(isa);
        } else if (cheetah_internal::isa_is_available(isa)) {
#if !defined(CHEETAH_HAS_AVX512_PORTABLE)
            if (isa == CHEETAH_ISA_AVX512) continue;
#endif
            runnable_isas.push_back(isa);
        }
    }
    CHECK(!runnable_isas.empty());

    const uint32_t thread_grid[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    for (const auto& v : vecs) {
        const uint32_t N = v.k + v.r;
        const size_t pitch = std::max<size_t>(64u, (v.shard_bytes + 63u) & ~size_t(63u));
        AlignedBuffer storage =
            allocate_aligned_buffer(static_cast<size_t>(N) * pitch, false, false);
        CHECK(static_cast<bool>(storage));
        std::vector<uint8_t*> ptrs(N);
        for (uint32_t i = 0u; i < N; ++i) ptrs[i] = storage.ptr + static_cast<size_t>(i) * pitch;
        for (uint32_t i = 0u; i < v.k; ++i) {
            for (size_t b = 0u; b < v.shard_bytes; ++b) {
                ptrs[i][b] = static_cast<uint8_t>((i * 37u + b * 13u + v.seed) & 0xFFu);
            }
        }
        std::vector<const void*> data_ptrs(v.k);
        std::vector<void*> par_ptrs(v.r);
        std::vector<const void*> par_const_ptrs(v.r);
        for (uint32_t i = 0u; i < v.k; ++i) data_ptrs[i] = ptrs[i];
        for (uint32_t r = 0u; r < v.r; ++r) {
            par_ptrs[r] = ptrs[v.k + r];
            par_const_ptrs[r] = ptrs[v.k + r];
        }

        const uint32_t e = std::min<uint32_t>(std::min(v.k, v.r), (v.r >= 16u) ? 8u : v.r);
        AlignedBuffer out_storage =
            allocate_aligned_buffer(static_cast<size_t>(e) * pitch, false, false);
        CHECK(static_cast<bool>(out_storage));
        std::vector<uint8_t*> out_ptrs(e);
        for (uint32_t i = 0u; i < e; ++i) out_ptrs[i] = out_storage.ptr + static_cast<size_t>(i) * pitch;

        std::vector<uint32_t> erased_ids;
        std::vector<uint8_t> seen(v.k, 0u);
        for (uint32_t i = 0u; i < e; ++i) {
            uint32_t pick = (i * std::max<uint32_t>(1u, v.k / e)) % v.k;
            while (seen[pick]) pick = (pick + 1u) % v.k;
            seen[pick] = 1u;
            erased_ids.push_back(pick);
        }

        for (CheetahCpuIsa isa : runnable_isas) {
            for (uint32_t req_t : thread_grid) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = rt_parse_engine(v.engine, v.k, v.r);
                opts.cpu_isa = isa;
                opts.num_threads = req_t;
                PlanGuard pg_wv;
                CHECK(cheetah_test_v2::plan_create_s(v.k, v.r, v.shard_bytes, &opts, &pg_wv.plan) == CHEETAH_SUCCESS);
                CheetahPlan* plan = pg_wv.plan;
                CHECK(plan != nullptr);
                CHECK(cheetah_plan_isa(plan) == ((isa == CHEETAH_ISA_AUTO) ? cheetah_detected_isa() : isa));

                for (uint32_t r = 0u; r < v.r; ++r) std::memset(ptrs[v.k + r], 0xA5, v.shard_bytes);
                size_t ws_bytes = 0u;
                CHECK(cheetah_test_v2::try_ws_bytes(plan, v.shard_bytes, ws_bytes));
                size_t ver_bytes = 0u;
                CHECK(cheetah_test_v2::try_ver_ws_bytes(plan, v.shard_bytes, ver_bytes));
                const size_t buf_bytes = std::max(ws_bytes, ver_bytes);
                AlignedBuffer ws =
                    (buf_bytes > 0u) ? allocate_aligned_buffer(buf_bytes, false, false) : AlignedBuffer{};
                CHECK(buf_bytes == 0u || static_cast<bool>(ws));
                CHECK(cheetah_plan_encode(plan, v.shard_bytes, data_ptrs.data(), par_ptrs.data(),
                                          ws.ptr, ws_bytes) == CHEETAH_SUCCESS);

                RtSha256 sha;
                for (uint32_t r = 0u; r < v.r; ++r) sha.update(ptrs[v.k + r], v.shard_bytes);
                CHECK_KEEP_GOING(sha.hex_digest() == v.parity_sha256);
                CHECK_KEEP_GOING(rt_bytes_to_hex(ptrs[v.k], 32u) == v.parity_head32_hex);
                CHECK_KEEP_GOING(rt_bytes_to_hex(ptrs[v.k + v.r - 1u] + (v.shard_bytes - 32u), 32u) ==
                                 v.parity_tail32_hex);

                CHECK_KEEP_GOING(cheetah_test_v2::plan_verify_s(plan, v.shard_bytes, data_ptrs.data(),
                                                     par_const_ptrs.data(),
                                                     ver_bytes > 0u ? ws.ptr : nullptr,
                                                     ver_bytes) == CHEETAH_SUCCESS);

                // Round-trip decode on 1T, 4T, 16T, 64T, 128T (and all threads for N <= 1024).
                if (v.k <= 1024u || req_t == 1u || req_t == 8u || req_t == 64u || req_t == 128u) {
                    std::vector<const void*> orig_in = data_ptrs;
                    std::vector<void*> rec_out(v.k, nullptr);
                    for (uint32_t i = 0u; i < e; ++i) {
                        std::memset(out_ptrs[i], 0xDD, v.shard_bytes);
                        orig_in[erased_ids[i]] = nullptr;
                        rec_out[erased_ids[i]] = out_ptrs[i];
                    }
                    CHECK_KEEP_GOING(cheetah_test_v2::plan_decode_data(plan, v.shard_bytes, orig_in.data(),
                                                         par_const_ptrs.data(), rec_out.data(),
                                                         ws.ptr, ws_bytes) == CHEETAH_SUCCESS);
                    for (uint32_t i = 0u; i < e; ++i) {
                        CHECK_KEEP_GOING(std::memcmp(out_ptrs[i], ptrs[erased_ids[i]], v.shard_bytes) == 0);
                    }
                }
            }
        }
    }
}

// 10. C-2a: Zero Workspace Growth (`new_ws(S') <= legacy_ws(S')`) across ALL S'
// in {64, 1408, 4096, 4608, 65536, 262144, 1048576} on BOTH SIMD & Portable Regime1
// codecs across encode, decode, verify, and PreparedRepairPlan + live clamped execution.
void test_wave1_c2a_zero_ws_growth_and_reusable_plan() {
    using namespace cheetah_core;
    const std::pair<uint32_t, uint32_t> shapes[] = {
        {10u, 4u}, {48u, 16u}, {64u, 16u}, {96u, 32u}, {128u, 32u}, {192u, 64u}, {200u, 50u}, {300u, 4u}};
    const uint32_t hint_sizes[] = {0u, 64u, 1408u, 4096u, 4608u, 65536u};
    const size_t query_sizes[] = {64u, 1408u, 4096u, 4608u, 65536u, 262144u, 1048576u};

    for (const auto& [K, R] : shapes) {
        for (uint32_t hint_s : hint_sizes) {
            CheetahOptions opts = ::cheetah_options_default();
            opts.num_threads = 0u;
            opts.hint_shard_bytes = hint_s;
            PlanGuard pg;
            CHECK(::cheetah_plan_create(K, R, &opts, &pg.plan) == CHEETAH_SUCCESS && pg.plan != nullptr);
            CheetahPlan* plan = pg.plan;

            // Matched fixed-thread reference plan to verify off-hint dynamic tile clamping (C-3)
            CheetahOptions ref_opts = opts;
            ref_opts.num_threads = ::cheetah_plan_num_threads(plan);
            ref_opts.hint_shard_bytes = 0u;
            PlanGuard ref_pg;
            CHECK(::cheetah_plan_create(K, R, &ref_opts, &ref_pg.plan) == CHEETAH_SUCCESS &&
                  ref_pg.plan != nullptr);

            size_t ws_4096 = 0u, ws_65536 = 0u, ws_1m = 0u;
            CHECK(::cheetah_plan_scratch_bytes(plan, 4096u, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, &ws_4096) ==
                  CHEETAH_SUCCESS);
            CHECK(::cheetah_plan_scratch_bytes(plan, 65536u, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, &ws_65536) ==
                  CHEETAH_SUCCESS);
            CHECK(::cheetah_plan_scratch_bytes(plan, 1048576u, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, &ws_1m) ==
                  CHEETAH_SUCCESS);
            // Streaming O(1) tile scratch ceiling: 1 MiB scratch must not exceed 64 KiB scratch!
            CHECK_KEEP_GOING(ws_1m <= ws_65536);
            // R2-P0-01 & R3-P1-31: Assert public cheetah_plan_num_threads matches exact host-affinity-clamped
            // pool sizing AND exercise unclamped 32-thread / 64-thread internal codec schedules directly!
            const HardwareTopology cur_topo = discover_topology();
            const uint32_t hw_cap = static_cast<uint32_t>(std::max(1, cur_topo.num_logical_cpus));
            for (uint32_t forced_nt : {32u, 64u}) {
                CheetahOptions mt_opts = cheetah_options_default();
                mt_opts.num_threads = forced_nt;
                mt_opts.hint_shard_bytes = opts.hint_shard_bytes;
                PlanGuard mt_pg;
                CHECK(::cheetah_plan_create(K, R, &mt_opts, &mt_pg.plan) == CHEETAH_SUCCESS &&
                      mt_pg.plan != nullptr);
                const uint32_t req_capped = std::max<uint32_t>(1u, std::min<uint32_t>(forced_nt, hw_cap));
                const std::vector<int> exp_cpus =
                    (req_capped > 1u)
                        ? cur_topo.select_cpus_for_caller(
                              static_cast<int>(req_capped), PinningPolicy::PhysicalCallerCcdFirst, current_cpu_id())
                        : std::vector<int>{};
                const uint32_t exp_plan_nt =
                    (exp_cpus.size() > 1u) ? static_cast<uint32_t>(exp_cpus.size()) : 1u;
                const uint32_t got_plan_nt = ::cheetah_plan_num_threads(mt_pg.plan);
                CHECK_KEEP_GOING(got_plan_nt == exp_plan_nt);
                CHECK_KEEP_GOING(got_plan_nt >= 1u && got_plan_nt <= forced_nt);
                if (exp_cpus.size() >= forced_nt) {
                    CHECK_KEEP_GOING(got_plan_nt == forced_nt);
                }
                size_t mt_ws64k = 0u, mt_ws1m = 0u;
                CHECK(::cheetah_plan_scratch_bytes(mt_pg.plan, 65536u, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER,
                                                   0u, &mt_ws64k) == CHEETAH_SUCCESS);
                CHECK(::cheetah_plan_scratch_bytes(mt_pg.plan, 1048576u, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER,
                                                   0u, &mt_ws1m) == CHEETAH_SUCCESS);
                CHECK_KEEP_GOING(mt_ws1m <= mt_ws64k);

                // Unclamped internal codec schedule at true forced_nt (32T / 64T) even on narrow tasksets:
                const size_t eff_hint = (opts.hint_shard_bytes > 0u) ? opts.hint_shard_bytes : 4096u;
                ScheduleConfig sc_forced =
                    dispatch::detail::analytic_fallback(K + R, K, eff_hint, forced_nt).schedule;
                sc_forced.num_threads = forced_nt;
                if (sc_forced.parallel_strategy == ParallelStrategy::SingleThread) {
                    sc_forced.parallel_strategy = ParallelStrategy::ShardChunkParallel;
                }
                auto port_forced = portable::make_portable_codec(sc_forced, CHEETAH_ISA_SCALAR);
                CHECK_KEEP_GOING(port_forced != nullptr && port_forced->init_valid());
                if (port_forced && port_forced->init_valid()) {
                    CHECK_KEEP_GOING(port_forced->workspace_bytes(1048576u) <=
                                     port_forced->workspace_bytes(65536u));
                }
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
                if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
                    std::unique_ptr<IErasureCodec> simd_forced;
                    bool expect_simd_forced = false;
                    if (sc_forced.family == CodecFamily::Regime0_AffineGFNI &&
                        sc_forced.symbol_bits == 8u) {
                        simd_forced = std::make_unique<Regime0DirectGF256>(sc_forced.N, sc_forced.K, sc_forced.chunk_bytes);
                        expect_simd_forced = true;
                    } else if (sc_forced.family == CodecFamily::Regime0_AffineGFNI &&
                               sc_forced.symbol_bits == 16u) {
                        simd_forced = std::make_unique<Regime0DirectGF65536>(sc_forced.N, sc_forced.K, kDefaultTowerAlpha, true, sc_forced.chunk_bytes);
                        expect_simd_forced = true;
                    } else if (sc_forced.family == CodecFamily::Regime1_LCH_GF256) {
                        simd_forced = make_regime1_codec(sc_forced);
                        expect_simd_forced = true;
                    } else if (sc_forced.family == CodecFamily::Regime2B_TowerLCH &&
                               sc_forced.symbol_bits == 16u) {
                        simd_forced = make_regime2b_codec(sc_forced);
                        expect_simd_forced = true;
                    }
                    if (expect_simd_forced) {
                        CHECK_KEEP_GOING(simd_forced != nullptr && simd_forced->init_valid());
                        if (simd_forced && simd_forced->init_valid()) {
                            CHECK_KEEP_GOING(simd_forced->workspace_bytes(1048576u) <=
                                             simd_forced->workspace_bytes(65536u));
                        }
                    }
                }
#endif
            }

            for (size_t S : query_sizes) {
                size_t enc_ws = 0u, ver_ws = 0u, ref_enc_ws = 0u;
                CHECK(::cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, &enc_ws) ==
                      CHEETAH_SUCCESS);
                CHECK(::cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_VERIFY, 0u, &ver_ws) == CHEETAH_SUCCESS);
                CHECK(::cheetah_plan_scratch_bytes(ref_pg.plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u,
                                                   &ref_enc_ws) == CHEETAH_SUCCESS);

                // Workspace non-regression ceilings:
                CHECK_KEEP_GOING(ver_ws <= enc_ws);
                CHECK_KEEP_GOING(enc_ws <= ref_enc_ws);
                if (K == 10u && R == 4u) {
                    CHECK_KEEP_GOING(ver_ws == 0u);
                }
                if (S <= 4096u) {
                    CHECK_KEEP_GOING(enc_ws <= ws_4096);
                }

                // Execute full round-trip on hint_s in {0, 64, 4096} across S <= 4608
                if ((hint_s == 0u || hint_s == 64u || hint_s == 4096u) && S <= 4608u) {
                    const uint32_t N = K + R;
                    const size_t max_ws = std::max(enc_ws, ver_ws);
                    AlignedMemGuard ws(max_ws);
                    AlignedMemGuard orig(static_cast<size_t>(N) * S);
                    AlignedMemGuard rec(static_cast<size_t>(R) * S);
                    CHECK((max_ws == 0u || ws.ptr != nullptr) && orig.ptr != nullptr && rec.ptr != nullptr);

                    std::vector<const void*> d_in(K), p_ro(R);
                    std::vector<void*> p_out(R), shards(N);
                    std::vector<uint8_t> erased(N, 0u);
                    for (uint32_t i = 0u; i < K; ++i) {
                        uint8_t* p = static_cast<uint8_t*>(orig.ptr) + static_cast<size_t>(i) * S;
                        for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(i, b, 5150u);
                        d_in[i] = p;
                        shards[i] = p;
                    }
                    for (uint32_t r = 0u; r < R; ++r) {
                        uint8_t* p = static_cast<uint8_t*>(orig.ptr) + static_cast<size_t>(K + r) * S;
                        p_out[r] = p;
                        p_ro[r] = p;
                        shards[K + r] = p;
                    }
                    CHECK(::cheetah_plan_encode(plan, S, d_in.data(), p_out.data(),
                                                enc_ws > 0u ? ws.ptr : nullptr, enc_ws) == CHEETAH_SUCCESS);
                    uint8_t valid = 0u;
                    CHECK(::cheetah_plan_verify(plan, S, d_in.data(), p_ro.data(), &valid,
                                                ver_ws > 0u ? ws.ptr : nullptr, ver_ws) == CHEETAH_SUCCESS &&
                          valid == 1u);
                    for (uint32_t e = 0u; e < R; ++e) {
                        erased[e * 2u] = 1u;
                        shards[e * 2u] = static_cast<uint8_t*>(rec.ptr) + static_cast<size_t>(e) * S;
                        std::memset(shards[e * 2u], 0xEE, S);
                    }
                    CHECK(::cheetah_plan_recover(plan, S, shards.data(), erased.data(), CHEETAH_RECOVER_DATA_ONLY,
                                                 enc_ws > 0u ? ws.ptr : nullptr, enc_ws) == CHEETAH_SUCCESS);
                    for (uint32_t e = 0u; e < R; ++e) {
                        CHECK_KEEP_GOING(std::memcmp(shards[e * 2u], d_in[e * 2u], S) == 0);
                    }
                }
            }
        }
    }

    // Internal Regime1 SIMD & Portable PreparedRepairPlan workspace ceiling checks across 64 B .. 1 MiB
    std::vector<CheetahCpuIsa> port_isas = {CHEETAH_ISA_SCALAR};
    for (CheetahCpuIsa cand : {CHEETAH_ISA_SSSE3, CHEETAH_ISA_AVX2, CHEETAH_ISA_AVX512,
                               CHEETAH_ISA_NEON, CHEETAH_ISA_NEON_SHA3, CHEETAH_ISA_SVE2}) {
        if (!cheetah_internal::isa_is_available(cand)) continue;
#if !defined(CHEETAH_HAS_AVX512_PORTABLE)
        if (cand == CHEETAH_ISA_AVX512) continue;
#endif
        if (portable::get_portable_kernels_for_isa(cand) != nullptr) {
            port_isas.push_back(cand);
        }
    }
    const std::pair<uint32_t, uint32_t> r1_shapes[] = {{48u, 16u}, {96u, 32u}, {192u, 64u}};
    for (const auto& [K, R] : r1_shapes) {
        const uint32_t N = K + R;
        constexpr uint8_t kCantor8[8] = {0x01, 0xD7, 0x4E, 0x0A, 0xC5, 0x48, 0x09, 0xFA};
        ScheduleConfig sc{};
        sc.family = CodecFamily::Regime1_LCH_GF256;
        sc.N = N;
        sc.K = K;
        sc.M = R;
        sc.symbol_bits = 8u;
        sc.chunk_bytes = 4096u;
        sc.num_threads = 4u;
        sc.parallel_strategy = ParallelStrategy::ShardChunkParallel;
        sc.use_planar_layout = true;
        uint32_t dim = 1u;
        while ((uint32_t{1} << dim) < N && dim < 8u) ++dim;
        sc.num_stages = static_cast<uint8_t>(dim);
        for (uint32_t st = 0u; st < dim; ++st) sc.stage_radices[st] = StageRadix::Radix8;
        sc.basis.field_bits = 8u;
        sc.basis.frobenius_degree = 1u;
        sc.basis.dim = 8u;
        sc.basis.gl8_conjugation = kGF256AffineIdentity;
        sc.basis.is_standard_cantor = true;
        sc.basis.f4_stage_pair_mask = 0x0Fu;
        for (uint32_t j = 0u; j < 8u; ++j) sc.basis.basis_vectors[j] = kCantor8[j];

        std::vector<std::unique_ptr<IErasureCodec>> codecs;
        for (CheetahCpuIsa pisa : port_isas) {
            codecs.push_back(portable::make_portable_codec(sc, pisa));
        }
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
            codecs.push_back(make_regime1_codec(sc));
        }
# if defined(CHEETAH_HAS_AVX512_GFNI)
        if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
            codecs.push_back(make_regime1_codec_avx512(sc));
        }
# endif
#endif
        std::vector<uint8_t> m1(N, 0u), m4(N, 0u), m16(N, 0u);
        m1[0] = 1u;
        for (uint32_t i = 0u; i < 4u; ++i) m4[i * 3u] = 1u;
        for (uint32_t i = 0u; i < std::min<uint32_t>(16u, R); ++i) m16[i * 2u] = 1u;
        for (auto& c : codecs) {
            CHECK(c != nullptr);
            PreparedRepairPlan p1{}, p4{}, p16{};
            CHECK(c->prepare_repair_plan(m1.data(), DecodeMode::RecoverDataOnly, p1) == CodecStatus::Ok);
            CHECK(c->prepare_repair_plan(m4.data(), DecodeMode::RecoverAllErased, p4) == CodecStatus::Ok);
            CHECK(c->prepare_repair_plan(m16.data(), DecodeMode::RecoverAllErased, p16) == CodecStatus::Ok);
            const size_t ws_4k = c->workspace_bytes(4096u);
            const size_t ws_64k = c->workspace_bytes(65536u);
            for (size_t S : query_sizes) {
                const size_t w_enc = c->workspace_bytes(S);
                const size_t w_ver = c->verify_workspace_bytes(S);
                const size_t w_p1 = c->prepared_repair_workspace_bytes(p1, S);
                const size_t w_p4 = c->prepared_repair_workspace_bytes(p4, S);
                const size_t w_p16 = c->prepared_repair_workspace_bytes(p16, S);
                CHECK_KEEP_GOING(w_ver <= w_enc);
                CHECK_KEEP_GOING(w_p1 <= w_enc);
                CHECK_KEEP_GOING(w_p4 <= w_enc);
                CHECK_KEEP_GOING(w_p16 <= w_enc);
                if (S <= 4096u) {
                    CHECK_KEEP_GOING(w_enc <= ws_4k);
                } else if (S < 65536u) {
                    CHECK_KEEP_GOING(w_enc <= ws_64k);
                } else {
                    CHECK_KEEP_GOING(w_enc == ws_64k);
                }
            }
        }
    }
}

// 11. C-1: Direct Cold Partial < 4 KiB Tails (65600, 69568) & 11th-Arg nt_store Alignment/Tail Checks.
void test_wave1_c1_direct_tails_and_nt_store() {
    using namespace cheetah_core;
    const size_t sizes[] = {64u, 1408u, 4096u, 65600u, 69568u, 262144u, 262208u};
    const std::pair<uint32_t, uint32_t> shapes[] = {{10u, 4u}, {16u, 4u}};
    const uint32_t threads[] = {1u, 4u, 16u, 64u};

    for (const auto& [K, R] : shapes) {
        const uint32_t N = K + R;
        for (size_t S : sizes) {
            AlignedBuffer ref = allocate_aligned_buffer(static_cast<size_t>(N) * S, false, false);
            CHECK(static_cast<bool>(ref));
            std::vector<const void*> d_ptrs(K);
            std::vector<void*> p_ptrs(R);
            std::vector<const void*> pc_ptrs(R);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = ref.ptr + static_cast<size_t>(i) * S;
                for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(i, b, 3031u + static_cast<uint32_t>(S));
                d_ptrs[i] = p;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                p_ptrs[r] = ref.ptr + static_cast<size_t>(K + r) * S;
                pc_ptrs[r] = p_ptrs[r];
            }
            // Scalar truth
            {
                CheetahOptions sopts = cheetah_options_default();
                sopts.engine = CHEETAH_ENGINE_DIRECT;
                sopts.cpu_isa = CHEETAH_ISA_SCALAR;
                sopts.num_threads = 1u;
                PlanGuard spg;
                CHECK(cheetah_test_v2::plan_create_s(K, R, S, &sopts, &spg.plan) == CHEETAH_SUCCESS);
                size_t sws = 0u;
                CHECK(cheetah_test_v2::try_ws_bytes(spg.plan, S, sws));
                AlignedBuffer ws = (sws > 0u) ? allocate_aligned_buffer(sws, false, false) : AlignedBuffer{};
                CHECK(sws == 0u || static_cast<bool>(ws));
                CHECK(cheetah_plan_encode(spg.plan, S, d_ptrs.data(), p_ptrs.data(), ws.ptr, sws) ==
                      CHEETAH_SUCCESS);
            }

            AlignedBuffer par_out = allocate_aligned_buffer(static_cast<size_t>(R) * S, false, false);
            AlignedBuffer dec_out = allocate_aligned_buffer(static_cast<size_t>(N) * S, false, false);
            CHECK(static_cast<bool>(par_out) && static_cast<bool>(dec_out));

            for (uint32_t t : threads) {
                if (S >= 262144u && t == 4u) continue;  // Keep test brisk; still tests 1T, 16T, 64T.
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_DIRECT;
                opts.cpu_isa = CHEETAH_ISA_AUTO;
                opts.num_threads = t;
                PlanGuard pg_t;
                CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts, &pg_t.plan) == CHEETAH_SUCCESS);
                CheetahPlan* plan = pg_t.plan;
                size_t wsb = 0u;
                CHECK(cheetah_test_v2::try_ws_bytes(plan, S, wsb));
                AlignedBuffer ws = (wsb > 0u) ? allocate_aligned_buffer(wsb, false, false) : AlignedBuffer{};
                CHECK(wsb == 0u || static_cast<bool>(ws));

                std::vector<void*> po(R);
                for (uint32_t r = 0u; r < R; ++r) {
                    po[r] = par_out.ptr + static_cast<size_t>(r) * S;
                    std::memset(po[r], 0xAA, S);
                }
                CHECK(cheetah_plan_encode(plan, S, d_ptrs.data(), po.data(), ws.ptr, wsb) ==
                      CHEETAH_SUCCESS);
                CHECK_KEEP_GOING(std::memcmp(par_out.ptr, ref.ptr + static_cast<size_t>(K) * S,
                                             static_cast<size_t>(R) * S) == 0);

                // Decode ed=3 + ep=1 (RecoverAllErased — tests 1-pass merged M_dec + parity row)
                std::vector<const void*> oi = d_ptrs;
                std::vector<const void*> ri = pc_ptrs;
                std::vector<void*> od(K, nullptr);
                std::vector<void*> op(R, nullptr);
                const uint32_t ed_ids[3] = {0u, K / 2u, K - 1u};
                for (uint32_t j : ed_ids) {
                    oi[j] = nullptr;
                    od[j] = dec_out.ptr + static_cast<size_t>(j) * S;
                    std::memset(od[j], 0x55, S);
                }
                ri[1u] = nullptr;
                op[1u] = dec_out.ptr + static_cast<size_t>(K + 1u) * S;
                std::memset(op[1u], 0x55, S);
                CHECK(cheetah_test_v2::plan_decode_s(plan, S, oi.data(), ri.data(), od.data(), op.data(),
                                             CHEETAH_RECOVER_ALL, ws.ptr, wsb) == CHEETAH_SUCCESS);
                for (uint32_t j : ed_ids) {
                    CHECK_KEEP_GOING(std::memcmp(od[j], ref.ptr + static_cast<size_t>(j) * S, S) == 0);
                }
                CHECK_KEEP_GOING(std::memcmp(op[1u], ref.ptr + static_cast<size_t>(K + 1u) * S, S) == 0);

                // Decode ed=4 data-only (RecoverDataOnly — tests 1-pass merged M_dec 38S->14S)
                oi = d_ptrs;
                ri = pc_ptrs;
                std::fill(od.begin(), od.end(), nullptr);
                const uint32_t ed4[4] = {0u, 2u, K - 3u, K - 1u};
                for (uint32_t j : ed4) {
                    oi[j] = nullptr;
                    od[j] = dec_out.ptr + static_cast<size_t>(j) * S;
                    std::memset(od[j], 0x77, S);
                }
                CHECK(cheetah_test_v2::plan_decode_data(plan, S, oi.data(), ri.data(), od.data(), ws.ptr, wsb) ==
                      CHEETAH_SUCCESS);
                for (uint32_t j : ed4) {
                    CHECK_KEEP_GOING(std::memcmp(od[j], ref.ptr + static_cast<size_t>(j) * S, S) == 0);
                }
            }
        }
    }

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    // Direct 11th-arg nt_store kernel contract test: aligned/unaligned dst, <64B tail, 32-src vs 40-src.
    auto check_nt_kernel = [&](auto dispatch_fn) {
        for (uint32_t nsrc : {12u, 32u, 40u}) {
            const uint32_t ndst = 4u;
            const size_t alloc_len = 4096u;
            AlignedBuffer src_buf = allocate_aligned_buffer(static_cast<size_t>(nsrc) * alloc_len, false, false);
            AlignedBuffer dst_ref = allocate_aligned_buffer(static_cast<size_t>(ndst) * alloc_len, false, false);
            AlignedBuffer dst_nt  = allocate_aligned_buffer(static_cast<size_t>(ndst) * alloc_len, false, false);
            std::vector<const uint8_t*> sp(nsrc);
            for (uint32_t j = 0u; j < nsrc; ++j) {
                uint8_t* p = src_buf.ptr + static_cast<size_t>(j) * alloc_len;
                for (size_t b = 0u; b < alloc_len; ++b) p[b] = pattern_byte(j, b, 777u);
                sp[j] = p;
            }
            std::vector<uint8_t> mat(static_cast<size_t>(ndst) * nsrc);
            for (uint32_t r = 0u; r < ndst; ++r) {
                for (uint32_t j = 0u; j < nsrc; ++j) {
                    mat[static_cast<size_t>(r) * nsrc + j] =
                        (r == 0u) ? uint8_t{1u} : static_cast<uint8_t>(((r * 37u + j * 13u + 5u) & 0xFEu) | 1u);
                }
            }
            // Test aligned offset=0 len=256+32 (<64B tail!), unaligned offset=16 len=192+32, aligned len=4096.
            const std::pair<size_t, size_t> ranges[] = {{0u, 288u}, {16u, 224u}, {0u, 4096u}};
            for (const auto& [off, len] : ranges) {
                std::memset(dst_ref.ptr, 0xCC, static_cast<size_t>(ndst) * alloc_len);
                std::memset(dst_nt.ptr, 0xCC, static_cast<size_t>(ndst) * alloc_len);
                std::vector<uint8_t*> dp_ref(ndst), dp_nt(ndst);
                for (uint32_t r = 0u; r < ndst; ++r) {
                    dp_ref[r] = dst_ref.ptr + static_cast<size_t>(r) * alloc_len;
                    dp_nt[r]  = dst_nt.ptr + static_cast<size_t>(r) * alloc_len;
                }
                dispatch_fn(dp_ref.data(), ndst, sp.data(), nsrc, mat.data(), off, len, 4096u, true, false, false);
                dispatch_fn(dp_nt.data(), ndst, sp.data(), nsrc, mat.data(), off, len, 4096u, true, false, true);
                CHECK_KEEP_GOING(std::memcmp(dst_ref.ptr, dst_nt.ptr,
                                             static_cast<size_t>(ndst) * alloc_len) == 0);
            }
        }
    };
    if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
        check_nt_kernel(r0_gfni::gf256_matmul_dispatch_range);
    }
# if defined(CHEETAH_HAS_AVX512_GFNI)
    if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
        check_nt_kernel(r0_avx512_gfni::gf256_matmul_dispatch_range);
    }
# endif
#endif
}

// 12. C-2b: Wire-Exact 16-Point Aligned-Block Spillover Witness Suite
// (193/200/206+50 unit basis + 100 msgs + all admissible transform shapes + masked/null + gl8/gamma).
void test_wave1_c2b_aligned_spillover_witnesses() {
    using namespace cheetah_core;
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    const bool has_avx2_gfni = cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI);
# if defined(CHEETAH_HAS_AVX512_GFNI)
    const bool has_avx512_gfni = cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI);
# else
    const bool has_avx512_gfni = false;
# endif
    if (!has_avx2_gfni && !has_avx512_gfni) return;

    const HardwareTopology topo = discover_topology();
    const uint32_t hw = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.num_logical_cpus));
    PinnedThreadPool pool4(static_cast<int>(std::min<uint32_t>(hw, 4u)),
                           PinningPolicy::PhysicalPackedByCcd, nullptr, false);
    PinnedThreadPool pool8(static_cast<int>(std::min<uint32_t>(hw, 8u)),
                           PinningPolicy::PhysicalPackedByCcd, nullptr, false);

    auto build_r1_codecs = [&](const ScheduleConfig& sc) {
        std::vector<std::unique_ptr<IErasureCodec>> out;
        if (has_avx2_gfni) out.push_back(make_regime1_codec(sc));
# if defined(CHEETAH_HAS_AVX512_GFNI)
        if (has_avx512_gfni) out.push_back(make_regime1_codec_avx512(sc));
# endif
        return out;
    };

    // (A) 193+50, 200+50, 206+50: Full unit-basis across ALL K data shards vs SCALAR!
    for (uint32_t K : {193u, 200u, 206u}) {
        const uint32_t M = 50u;
        const uint32_t N = K + M;
        const size_t S = 64u;
        ScheduleConfig sc = make_default_regime1_config(N, K);
        auto ref_codec = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
        auto simd_codecs = build_r1_codecs(sc);
        AlignedBuffer data = allocate_aligned_buffer(static_cast<size_t>(K) * S, false, false);
        AlignedBuffer par_ref = allocate_aligned_buffer(static_cast<size_t>(M) * S, false, false);
        AlignedBuffer par_got = allocate_aligned_buffer(static_cast<size_t>(M) * S, false, false);
        std::memset(data.ptr, 0, static_cast<size_t>(K) * S);
        std::vector<const uint8_t*> dp(K);
        std::vector<uint8_t*> pr(M), pg(M);
        for (uint32_t j = 0u; j < K; ++j) dp[j] = data.ptr + static_cast<size_t>(j) * S;
        for (uint32_t r = 0u; r < M; ++r) {
            pr[r] = par_ref.ptr + static_cast<size_t>(r) * S;
            pg[r] = par_got.ptr + static_cast<size_t>(r) * S;
        }
        CodecWorkspace ws_ref = make_workspace(*ref_codec, S, false, false);
        for (uint32_t j = 0u; j < K; ++j) {
            uint8_t* slot = data.ptr + static_cast<size_t>(j) * S;
            for (size_t b = 0u; b < S; ++b) slot[b] = static_cast<uint8_t>(((j + b) & 0xFFu) | 1u);
            CHECK(ref_codec->encode(dp.data(), pr.data(), S, ws_ref, nullptr) == CodecStatus::Ok);
            for (auto& c : simd_codecs) {
                CodecWorkspace ws = make_workspace(*c, S, false, false);
                CHECK(c->encode(dp.data(), pg.data(), S, ws, nullptr) == CodecStatus::Ok);
                CHECK_KEEP_GOING(std::memcmp(par_got.ptr, par_ref.ptr, static_cast<size_t>(M) * S) == 0);
            }
            std::memset(slot, 0, S);
        }
    }

    // (B) 100 random messages across 193+50, 200+50, 206+50 (1T == 4T == 8T, verify, decode,
    //     encode_slice_zero_null with null bulk & spillover shards, and masked parity regen!).
    {
        const uint32_t ks[3] = {193u, 200u, 206u};
        const size_t ss[5] = {64u, 128u, 1408u, 4096u, 4608u};
        for (uint32_t msg = 0u; msg < 100u; ++msg) {
            const uint32_t K = ks[msg % 3u];
            const uint32_t M = 50u;
            const uint32_t N = K + M;
            const size_t S = ss[msg % 5u];
            ScheduleConfig sc = make_default_regime1_config(
                N, K, StageRadix::Radix8,
                (msg % 3u == 0u) ? ParallelStrategy::ButterflyParallel : ParallelStrategy::ShardChunkParallel,
                pool8.num_threads(), 4096u);
            auto ref_codec = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
            auto simd_codecs = build_r1_codecs(sc);

            AlignedBuffer orig = allocate_aligned_buffer(static_cast<size_t>(N) * S, false, false);
            AlignedBuffer par_g = allocate_aligned_buffer(static_cast<size_t>(M) * S, false, false);
            std::vector<const uint8_t*> dp(K);
            std::vector<uint8_t*> pr(M), pg(M);
            std::vector<const uint8_t*> prc(M);
            for (uint32_t j = 0u; j < K; ++j) {
                uint8_t* p = orig.ptr + static_cast<size_t>(j) * S;
                for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(j, b, 8000u + msg);
                dp[j] = p;
            }
            for (uint32_t r = 0u; r < M; ++r) {
                pr[r] = orig.ptr + static_cast<size_t>(K + r) * S;
                prc[r] = pr[r];
                pg[r] = par_g.ptr + static_cast<size_t>(r) * S;
            }
            CodecWorkspace ws_ref = make_workspace(*ref_codec, S, false, false);
            CHECK(ref_codec->encode(dp.data(), pr.data(), S, ws_ref, nullptr) == CodecStatus::Ok);

            for (auto& c : simd_codecs) {
                CodecWorkspace ws = make_workspace(*c, S, false, false);
                PinnedThreadPool* cur_pool = (msg % 3u == 0u) ? &pool8 : ((msg % 3u == 1u) ? &pool4 : nullptr);
                std::memset(par_g.ptr, 0xCC, static_cast<size_t>(M) * S);
                CHECK(c->encode(dp.data(), pg.data(), S, ws, cur_pool) == CodecStatus::Ok);
                CHECK_KEEP_GOING(std::memcmp(par_g.ptr, orig.ptr + static_cast<size_t>(K) * S,
                                             static_cast<size_t>(M) * S) == 0);
                // Verify clean + 1-bit corrupted parity rejection (both [0..h) and [h..M)!)
                bool match = false;
                CHECK(c->verify_fused(reinterpret_cast<const void* const*>(dp.data()),
                                      reinterpret_cast<const void* const*>(prc.data()),
                                      S, ws, match, cur_pool) == CodecStatus::Ok && match);
                if (msg < 12u) {
                    const uint32_t bad_r = (msg % 2u == 0u) ? 49u : 17u;
                    par_g.ptr[static_cast<size_t>(bad_r) * S + (msg * 7u) % S] ^= 0x01u;
                    std::vector<const void*> bad_pc(M);
                    for (uint32_t r = 0u; r < M; ++r) bad_pc[r] = pg[r];
                    CHECK(c->verify_fused(reinterpret_cast<const void* const*>(dp.data()),
                                          bad_pc.data(), S, ws, match, cur_pool) == CodecStatus::Ok && !match);

                    // Masked parity regen via decode (parity-only erasures in [0..h), [h..M), and mixed!)
                    AlignedBuffer dec_buf = allocate_aligned_buffer(static_cast<size_t>(N) * S, false, false);
                    std::memcpy(dec_buf.ptr, orig.ptr, static_cast<size_t>(N) * S);
                    std::vector<uint8_t*> sh(N);
                    std::vector<uint8_t> mask(N, 0u);
                    const bool parity_only_regen = (msg % 3u != 2u);
                    if (msg % 3u == 0u) { mask[K + 0u] = 1u; mask[K + 17u] = 1u; mask[K + 47u] = 1u; }
                    else if (msg % 3u == 1u) { mask[K + 48u] = 1u; mask[K + 49u] = 1u; }
                    else { mask[0u] = 1u; mask[K - 1u] = 1u; mask[K + 3u] = 1u; mask[K + 48u] = 1u; mask[K + 49u] = 1u; }
                    for (uint32_t i = 0u; i < N; ++i) {
                        sh[i] = dec_buf.ptr + static_cast<size_t>(i) * S;
                        if (mask[i]) {
                            std::memset(sh[i], 0xEE, S);
                        } else if (parity_only_regen && i >= K) {
                            // Sentinel-fill unrequested surviving parity rows to prove masked regen never touches them!
                            std::memset(sh[i], 0xA5, S);
                        }
                    }
                    CHECK(c->decode(sh.data(), mask.data(), S, ws, cur_pool, DecodeMode::RecoverAllErased) ==
                          CodecStatus::Ok);
                    if (parity_only_regen) {
                        std::vector<uint8_t> sentinel_row(S, 0xA5u);
                        for (uint32_t i = 0u; i < K; ++i) {
                            CHECK_KEEP_GOING(std::memcmp(sh[i], orig.ptr + static_cast<size_t>(i) * S, S) == 0);
                        }
                        for (uint32_t r = 0u; r < M; ++r) {
                            if (mask[K + r]) {
                                CHECK_KEEP_GOING(std::memcmp(sh[K + r], orig.ptr + static_cast<size_t>(K + r) * S, S) == 0);
                            } else {
                                CHECK_KEEP_GOING(std::memcmp(sh[K + r], sentinel_row.data(), S) == 0);
                            }
                        }
                    } else {
                        CHECK_KEEP_GOING(std::memcmp(dec_buf.ptr, orig.ptr, static_cast<size_t>(N) * S) == 0);
                    }
                }
            }

            // Test encode_slice_zero_null with null data shards (including null spillover shards & nonzero byte_offset!)
            if (msg < 9u && S >= 128u) {
                std::vector<const void*> null_dp(K);
                AlignedBuffer zero_s = allocate_aligned_buffer(S, false, false);
                std::memset(zero_s.ptr, 0, S);
                std::vector<const uint8_t*> zero_filled(K);
                for (uint32_t j = 0u; j < K; ++j) {
                    const bool is_null = (j == 0u || j == 192u || j == K - 1u || (j % 17u == 0u));
                    null_dp[j] = is_null ? nullptr : static_cast<const void*>(dp[j]);
                    zero_filled[j] = is_null ? zero_s.ptr : dp[j];
                }
                const size_t sub_off = 64u;
                const size_t sub_len = S - 64u;
                std::vector<const uint8_t*> zf_off(K);
                for (uint32_t j = 0u; j < K; ++j) zf_off[j] = zero_filled[j] + sub_off;
                CHECK(ref_codec->encode(zf_off.data(), pr.data(), sub_len, ws_ref, nullptr) == CodecStatus::Ok);
                for (auto& c : simd_codecs) {
                    CodecWorkspace ws = make_workspace(*c, sub_len, false, false);
                    std::memset(par_g.ptr, 0xBB, static_cast<size_t>(M) * sub_len);
                    CHECK(c->encode_slice_zero_null(null_dp.data(), sub_off, pg.data(), sub_len, ws, &pool4) ==
                          CodecStatus::Ok);
                    for (uint32_t r = 0u; r < M; ++r) {
                        CHECK_KEEP_GOING(std::memcmp(pg[r], pr[r], sub_len) == 0);
                    }
                }
            }
        }
    }

    // (C) ALL 71 distinct admissible (T <= 128, u, k) HighRate spillover transform tuples
    //     (56 minimal-u shapes incl. all M = T - 1 + 15 non-minimal-u transforms), verifying
    //     BOTH encode AND verify_fused (clean + 1-bit flip) against PortableLCHGF256 SCALAR!
    auto build_r1_spill_codecs = [&](const ScheduleConfig& sc, bool force_cauchy, uint32_t u_ov) {
        std::vector<std::unique_ptr<IErasureCodec>> out;
        if (has_avx2_gfni) {
            auto c = make_regime1_codec_with_spill(sc, force_cauchy, u_ov);
            if (c) out.push_back(std::move(c));
        }
#if defined(CHEETAH_HAS_AVX512_GFNI)
        if (has_avx512_gfni) {
            auto c = make_regime1_codec_avx512_with_spill(sc, force_cauchy, u_ov);
            if (c) out.push_back(std::move(c));
        }
#endif
        return out;
    };
    const size_t expected_spill_codecs =
        (has_avx2_gfni ? size_t{1u} : size_t{0u}) + (has_avx512_gfni ? size_t{1u} : size_t{0u});
    auto query_aligned_u = [](const IErasureCodec* codec, uint32_t& out_u) noexcept -> bool {
        if (query_regime1_aligned_spillover_u(codec, out_u)) return true;
#if defined(CHEETAH_HAS_AVX512_GFNI)
        if (query_regime1_avx512_aligned_spillover_u(codec, out_u)) return true;
#endif
        return false;
    };

    std::set<std::pair<uint32_t, uint32_t>> verified_minimal_shapes;
    std::set<std::tuple<uint32_t, uint32_t, uint32_t>> verified_admissible_tuples;
    for (uint32_t T : {4u, 8u, 16u, 32u, 64u, 128u}) {
        for (uint32_t M = (T >> 1) + 1u; M < T; ++M) {
            std::vector<uint32_t> adm_us;
            for (uint32_t u = 2u; u <= (T >> 1); u <<= 1u) {
                const uint32_t h = T - u;
                if (M >= h) {
                    const uint32_t k = M - h;
                    if (k == 0u || (k < u && (k & (k - 1u)) == 0u)) {
                        adm_us.push_back(u);
                    }
                }
            }
            if (adm_us.empty()) continue;

            const uint32_t d = T - M;
            const uint32_t bulk_k = 256u - T;
            for (int si = 0; si < 2; ++si) {
                if (si == 1 && d == 1u) continue;  // Deduplicate locally without skipping M = T - 1!
                const uint32_t sp = (si == 0) ? 1u : d;
                const uint32_t K = bulk_k + sp;
                if (K < M || K + M > 256u) continue;
                const uint32_t N = K + M;
                const size_t S = 128u;
                ScheduleConfig sc = make_default_regime1_config(
                    N, K, StageRadix::Radix8, ParallelStrategy::ButterflyParallel, pool4.num_threads(), 128u);
                auto ref_c = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
                AlignedBuffer data = allocate_aligned_buffer(static_cast<size_t>(K) * S, false, false);
                AlignedBuffer pr_buf = allocate_aligned_buffer(static_cast<size_t>(M) * S, false, false);
                AlignedBuffer pg_buf = allocate_aligned_buffer(static_cast<size_t>(M) * S, false, false);
                std::vector<const uint8_t*> dp(K);
                std::vector<uint8_t*> pr(M), pg(M);
                std::vector<const void*> vdp(K), vpr(M), vpg(M);
                for (uint32_t j = 0u; j < K; ++j) {
                    uint8_t* p = data.ptr + static_cast<size_t>(j) * S;
                    for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(j, b, 9100u + T * 7u + M + sp);
                    dp[j] = p;
                    vdp[j] = p;
                }
                for (uint32_t r = 0u; r < M; ++r) {
                    pr[r] = pr_buf.ptr + static_cast<size_t>(r) * S;
                    pg[r] = pg_buf.ptr + static_cast<size_t>(r) * S;
                    vpr[r] = pr[r];
                    vpg[r] = pg[r];
                }
                CodecWorkspace ws_ref = make_workspace(*ref_c, S, false, false);
                CHECK(ref_c->encode(dp.data(), pr.data(), S, ws_ref, nullptr) == CodecStatus::Ok);

                for (size_t ui = 0u; ui < adm_us.size(); ++ui) {
                    // For si == 1, test minimal-u (default); for si == 0, test EVERY admissible u (all 71 tuples!).
                    if (si == 1 && ui > 0u) break;
                    const uint32_t u_exp = adm_us[ui];
                    const uint32_t k_exp = M - (T - u_exp);
                    const uint32_t u_ov = (ui == 0u) ? 0u : u_exp;
                    auto simd_cs = build_r1_spill_codecs(sc, /*force_cauchy=*/false, u_ov);
                    CHECK(simd_cs.size() == expected_spill_codecs);
                    bool tuple_verified = (simd_cs.size() == expected_spill_codecs && expected_spill_codecs > 0u);
                    for (auto& c : simd_cs) {
                        uint32_t got_u = 0xFFFFFFFFu;
                        const bool identified = query_aligned_u(c.get(), got_u);
                        CHECK(identified);
                        CHECK(got_u == u_exp);
                        if (!identified || got_u != u_exp) tuple_verified = false;
                        CodecWorkspace ws = make_workspace(*c, S, false, false);
                        std::memset(pg_buf.ptr, 0xCC, static_cast<size_t>(M) * S);
                        const bool enc_ok =
                            (c->encode(dp.data(), pg.data(), S, ws, &pool4) == CodecStatus::Ok);
                        CHECK(enc_ok);
                        const bool eq_ok =
                            (std::memcmp(pg_buf.ptr, pr_buf.ptr, static_cast<size_t>(M) * S) == 0);
                        CHECK_KEEP_GOING(eq_ok);
                        bool match = false;
                        const bool ver_clean_ok =
                            (c->verify_fused(vdp.data(), vpr.data(), S, ws, match, &pool4) ==
                                 CodecStatus::Ok &&
                             match);
                        CHECK(ver_clean_ok);
                        // 1-bit flip in last parity row (exercises [h..M) spillover check!)
                        pg_buf.ptr[static_cast<size_t>(M - 1u) * S + 7u] ^= 0x04u;
                        const bool ver_flip_ok =
                            (c->verify_fused(vdp.data(), vpg.data(), S, ws, match, &pool4) ==
                                 CodecStatus::Ok &&
                             !match);
                        CHECK(ver_flip_ok);
                        pg_buf.ptr[static_cast<size_t>(M - 1u) * S + 7u] ^= 0x04u;
                        if (!enc_ok || !eq_ok || !ver_clean_ok || !ver_flip_ok) {
                            tuple_verified = false;
                        }
                    }
                    if (tuple_verified) {
                        if (ui == 0u) verified_minimal_shapes.insert({T, M});
                        verified_admissible_tuples.insert({T, u_exp, k_exp});
                    }
                }
            }
        }
    }
    CHECK(verified_minimal_shapes.size() == 56u);
    CHECK(verified_admissible_tuples.size() == 71u);

    // (D) [A-R1-P1-2] Explicit spill-free 8x1 Cauchy delta-MAC verification on general M and
    //     A/B forced-Cauchy override on 200+50 / 200+48 (full 8-row batches + 0..7 remainders).
    const std::pair<uint32_t, uint32_t> cauchy8x1_shapes[] = {
        {200u, 50u}, {200u, 51u}, {200u, 48u}, {200u, 45u}, {192u, 37u}
    };
    const size_t cauchy8x1_sizes[] = {64u, 128u, 1408u, 4096u};
    for (const auto& [K, M] : cauchy8x1_shapes) {
        const uint32_t N = K + M;
        for (size_t S : cauchy8x1_sizes) {
            ScheduleConfig sc = make_default_regime1_config(
                N, K, StageRadix::Radix8, ParallelStrategy::ShardChunkParallel, pool4.num_threads(),
                static_cast<uint32_t>(std::min<size_t>(4096u, S)));
            auto ref_c = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
            auto c8_codecs = build_r1_spill_codecs(sc, /*force_cauchy=*/true, 0u);
            CHECK(c8_codecs.size() == expected_spill_codecs);
            AlignedBuffer data = allocate_aligned_buffer(static_cast<size_t>(K) * S, false, false);
            AlignedBuffer pr_buf = allocate_aligned_buffer(static_cast<size_t>(M) * S, false, false);
            AlignedBuffer pg_buf = allocate_aligned_buffer(static_cast<size_t>(M) * S, false, false);
            std::vector<const uint8_t*> dp(K);
            std::vector<uint8_t*> pr(M), pg(M);
            std::vector<const void*> vdp(K), vpr(M), vpg(M);
            for (uint32_t j = 0u; j < K; ++j) {
                uint8_t* p = data.ptr + static_cast<size_t>(j) * S;
                for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(j, b, 9400u + M * 13u + S);
                dp[j] = p;
                vdp[j] = p;
            }
            for (uint32_t r = 0u; r < M; ++r) {
                pr[r] = pr_buf.ptr + static_cast<size_t>(r) * S;
                pg[r] = pg_buf.ptr + static_cast<size_t>(r) * S;
                vpr[r] = pr[r];
                vpg[r] = pg[r];
            }
            CodecWorkspace ws_ref = make_workspace(*ref_c, S, false, false);
            CHECK(ref_c->encode(dp.data(), pr.data(), S, ws_ref, nullptr) == CodecStatus::Ok);
            for (auto& c : c8_codecs) {
                uint32_t got_u = 0xFFFFFFFFu;
                const bool identified = query_aligned_u(c.get(), got_u);
                CHECK(identified);
                CHECK(got_u == 0u);
                CodecWorkspace ws = make_workspace(*c, S, false, false);
                for (PinnedThreadPool* cur_p : {static_cast<PinnedThreadPool*>(nullptr), &pool4}) {
                    std::memset(pg_buf.ptr, 0xCC, static_cast<size_t>(M) * S);
                    CHECK(c->encode(dp.data(), pg.data(), S, ws, cur_p) == CodecStatus::Ok);
                    CHECK_KEEP_GOING(std::memcmp(pg_buf.ptr, pr_buf.ptr, static_cast<size_t>(M) * S) == 0);
                    bool match = false;
                    CHECK(c->verify_fused(vdp.data(), vpr.data(), S, ws, match, cur_p) ==
                              CodecStatus::Ok &&
                          match);
                    const uint32_t bad_r = (cur_p == nullptr) ? 3u : (M - 1u);
                    pg_buf.ptr[static_cast<size_t>(bad_r) * S + (S - 1u)] ^= 0x80u;
                    CHECK(c->verify_fused(vdp.data(), vpg.data(), S, ws, match, cur_p) ==
                              CodecStatus::Ok &&
                          !match);
                    pg_buf.ptr[static_cast<size_t>(bad_r) * S + (S - 1u)] ^= 0x80u;
                }
            }
        }
    }

    // Non-Cantor basis + gamma != 0 + gl8_conjugation fallback check on 200+50:
    //   - Compare variants 0/1 bit-exact against PortableLCHGF256 (SCALAR HighRate Cauchy spillover)
    //   - Verify AVX2+GFNI == AVX-512+GFNI, 1T == 4T, verify_fused, and full M=50 MDS decode
    //     across ALL 3 variants (including gl8_conjugation fallback)!
    for (int variant = 0; variant < 3; ++variant) {
        const uint32_t K = 200u, M = 50u, N = 250u;
        const size_t S = 128u;
        ScheduleConfig sc = make_default_regime1_config(N, K);
        if (variant == 0) {
            sc.basis.affine_shift = 0x5Au;
        } else if (variant == 1) {
            sc.basis.affine_shift = 0xA3u;
            sc.basis.is_standard_cantor = false;
            sc.basis.f4_stage_pair_mask = 0u;
            for (uint32_t j = 0u; j < 8u; ++j) sc.basis.basis_vectors[j] = uint32_t{1u} << j;
        } else {
            // Invertible GL_8(F_2) bit-rotation conjugation (forces has_gl8_conj fallback!).
            sc.basis.gl8_conjugation = 0x0180402010080402ULL;
        }
        auto fast_cs = build_r1_codecs(sc);
        AlignedBuffer orig = allocate_aligned_buffer(static_cast<size_t>(N) * S, false, false);
        AlignedBuffer pg_buf = allocate_aligned_buffer(static_cast<size_t>(M) * S, false, false);
        AlignedBuffer work = allocate_aligned_buffer(static_cast<size_t>(N) * S, false, false);
        std::vector<const uint8_t*> dp(K);
        std::vector<uint8_t*> pr(M), pg(M);
        std::vector<const uint8_t*> prc(M);
        for (uint32_t j = 0u; j < K; ++j) {
            uint8_t* p = orig.ptr + static_cast<size_t>(j) * S;
            for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(j, b, 9900u + static_cast<uint32_t>(variant));
            dp[j] = p;
        }
        for (uint32_t r = 0u; r < M; ++r) {
            pr[r] = orig.ptr + static_cast<size_t>(K + r) * S;
            prc[r] = pr[r];
            pg[r] = pg_buf.ptr + static_cast<size_t>(r) * S;
        }
        if (variant < 2) {
            auto ref_c = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
            CHECK(ref_c != nullptr);
            CodecWorkspace ws_ref = make_workspace(*ref_c, S, false, false);
            CHECK(ref_c->encode(dp.data(), pr.data(), S, ws_ref, nullptr) == CodecStatus::Ok);
        } else {
            CodecWorkspace ws0 = make_workspace(*fast_cs[0], S, false, false);
            CHECK(fast_cs[0]->encode(dp.data(), pr.data(), S, ws0, nullptr) == CodecStatus::Ok);
        }
        for (auto& c : fast_cs) {
            CodecWorkspace ws = make_workspace(*c, S, false, false);
            std::memset(pg_buf.ptr, 0xCC, static_cast<size_t>(M) * S);
            CHECK(c->encode(dp.data(), pg.data(), S, ws, &pool4) == CodecStatus::Ok);
            CHECK_KEEP_GOING(std::memcmp(pg_buf.ptr, orig.ptr + static_cast<size_t>(K) * S,
                                         static_cast<size_t>(M) * S) == 0);
            bool match = false;
            CHECK(c->verify_fused(reinterpret_cast<const void* const*>(dp.data()),
                                  reinterpret_cast<const void* const*>(prc.data()),
                                  S, ws, match, &pool4) == CodecStatus::Ok && match);
            // Full M=50 mixed bulk + spillover + parity MDS decode round-trip!
            std::memcpy(work.ptr, orig.ptr, static_cast<size_t>(N) * S);
            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t j = 0u; j < 25u; ++j) mask[j * 7u] = 1u;     // 25 bulk data
            for (uint32_t j = 0u; j < 8u; ++j) mask[192u + j] = 1u;    // all 8 spillover data
            for (uint32_t r = 0u; r < 17u; ++r) mask[K + r * 2u] = 1u; // 17 parities (incl. [0..h))
            std::vector<uint8_t*> sh(N);
            for (uint32_t i = 0u; i < N; ++i) {
                sh[i] = work.ptr + static_cast<size_t>(i) * S;
                if (mask[i]) std::memset(sh[i], 0xEE, S);
            }
            CHECK(c->decode(sh.data(), mask.data(), S, ws, &pool4, DecodeMode::RecoverAllErased) ==
                  CodecStatus::Ok);
            CHECK_KEEP_GOING(std::memcmp(work.ptr, orig.ptr, static_cast<size_t>(N) * S) == 0);
        }
    }
#endif
}

// ============================================================================
// 13. Wave-3 CH-1..CH-5 Regressions & Internal Parity-Delta Bit-Exactness
// ============================================================================
void test_wave3_ch1_to_ch5_regressions() {
    std::printf("[13/13] Wave-3 CH-1..CH-5 regressions (locality, dec_shuf, prepdec, CH-4, Shard-EC, parity_delta)...\n");
    using namespace cheetah_core;

    // 13a. CH-1: PhysicalCallerCcdFirst on synthetic asymmetric 3-CCD topology
    {
        HardwareTopology synth{};
        synth.num_logical_cpus = 14;
        synth.num_physical_cores = 14;
        synth.num_ccds = 3;

        // CCD 0: 8 cores (0..7); CCD 1: 4 cores (8..11); CCD 2: 2-core sliver (12..13)
        auto add_ccd = [&](int ccd_id, int base_cpu, int n) {
            CcdDomain dom{};
            dom.ccd_id = ccd_id;
            dom.l3_bytes = 33554432u;
            for (int i = 0; i < n; ++i) {
                PhysicalCoreInfo core{};
                core.physical_core_id = base_cpu + i;
                core.ccd_id = ccd_id;
                core.primary_cpu = base_cpu + i;
                dom.physical_core_indices.push_back(static_cast<int>(synth.cores.size()));
                dom.primary_cpus.push_back(base_cpu + i);
                dom.all_cpus.push_back(base_cpu + i);
                synth.cores.push_back(core);
            }
            synth.ccds.push_back(dom);
        };
        add_ccd(0, 0, 8);
        add_ccd(1, 8, 4);
        add_ccd(2, 12, 2);

        // Request 4 threads from caller on CPU 10 (CCD 1 has 4 cores -> stays local on CCD 1!).
        const auto local4 = synth.select_cpus_for_caller(4, PinningPolicy::PhysicalCallerCcdFirst, 10);
        CHECK(local4.size() == 4u);
        for (int cpu : local4) CHECK(cpu >= 8 && cpu <= 11);

        // Request 6 threads from caller on CPU 12 (CCD 2 has 2-core sliver, 2*2 < 6 -> falls back to CCD 0!).
        const auto fallback6 = synth.select_cpus_for_caller(6, PinningPolicy::PhysicalCallerCcdFirst, 12);
        CHECK(fallback6.size() == 6u);
        for (int cpu : fallback6) CHECK(cpu >= 0 && cpu <= 7);

        // Unknown caller CPU (-1) -> falls back to fullest CCD 0.
        const auto unk4 = synth.select_cpus_for_caller(4, PinningPolicy::PhysicalCallerCcdFirst, -1);
        CHECK(unk4.size() == 4u);
        for (int cpu : unk4) CHECK(cpu >= 0 && cpu <= 7);
    }

    // 13b. CH-1 + CH-2A + CH-2B: S=1408 MT encode, Direct dec_shuf (12+4 & 16+16), Regime1 dec_shuf (48+16, 64+16, 192+64)
    {
        struct Case {
            CheetahEngine eng;
            uint32_t K;
            uint32_t R;
            size_t S;
            uint32_t T;
        };
        const Case cases[] = {
            {CHEETAH_ENGINE_DIRECT, 12u, 4u, 256u, 1u},
            {CHEETAH_ENGINE_DIRECT, 12u, 4u, 1408u, 1u},
            {CHEETAH_ENGINE_DIRECT, 12u, 4u, 4096u, 1u},
            {CHEETAH_ENGINE_DIRECT, 16u, 16u, 1408u, 1u},
            {CHEETAH_ENGINE_GF256_LCH, 48u, 16u, 4096u, 1u},
            {CHEETAH_ENGINE_GF256_LCH, 48u, 16u, 4096u, 4u},
            {CHEETAH_ENGINE_GF256_LCH, 64u, 16u, 1408u, 4u},
            {CHEETAH_ENGINE_GF256_LCH, 192u, 64u, 4096u, 4u},
            {CHEETAH_ENGINE_GF256_LCH, 200u, 50u, 1408u, 4u},
        };
        const CheetahCpuIsa isas[] = {
            CHEETAH_ISA_AUTO,
            CHEETAH_ISA_SSSE3,
            CHEETAH_ISA_AVX2,
            CHEETAH_ISA_AVX2_GFNI,
            CHEETAH_ISA_AVX512,
            CHEETAH_ISA_AVX512_GFNI,
            CHEETAH_ISA_NEON,
            CHEETAH_ISA_NEON_SHA3,
            CHEETAH_ISA_SVE2,
        };
        for (const auto& c : cases) {
            // Scalar reference parity
            CheetahOptions opts_ref = cheetah_options_default();
            opts_ref.engine = c.eng;
            opts_ref.cpu_isa = CHEETAH_ISA_SCALAR;
            opts_ref.num_threads = 1u;
            PlanGuard pg_ref;
            CHECK(cheetah_test_v2::plan_create_s(c.K, c.R, c.S, &opts_ref, &pg_ref.plan) == CHEETAH_SUCCESS);
            size_t ws_ref_b = 0u;
            CHECK(cheetah_test_v2::try_ws_bytes(pg_ref.plan, c.S, ws_ref_b));
            AlignedMemGuard ws_ref(ws_ref_b);
            AlignedMemGuard orig_slab(static_cast<size_t>(c.K) * c.S);
            AlignedMemGuard par_ref_slab(static_cast<size_t>(c.R) * c.S);
            AlignedMemGuard par_got_slab(static_cast<size_t>(c.R) * c.S);
            AlignedMemGuard rec_slab(static_cast<size_t>(c.K) * c.S);
            std::vector<const void*> orig(c.K);
            std::vector<void*> par_ref(c.R), par_got(c.R);
            for (uint32_t i = 0u; i < c.K; ++i) {
                uint8_t* p = static_cast<uint8_t*>(orig_slab.ptr) + static_cast<size_t>(i) * c.S;
                for (size_t b = 0u; b < c.S; ++b) p[b] = pattern_byte(i, b, 3100u + c.K);
                orig[i] = p;
            }
            for (uint32_t r = 0u; r < c.R; ++r) {
                par_ref[r] = static_cast<uint8_t*>(par_ref_slab.ptr) + static_cast<size_t>(r) * c.S;
                par_got[r] = static_cast<uint8_t*>(par_got_slab.ptr) + static_cast<size_t>(r) * c.S;
            }
            CHECK(cheetah_plan_encode(pg_ref.plan, c.S, orig.data(), par_ref.data(), ws_ref.ptr, ws_ref_b) ==
                  CHEETAH_SUCCESS);

            for (CheetahCpuIsa isa : isas) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = c.eng;
                opts.cpu_isa = isa;
                opts.num_threads = c.T;
                PlanGuard pg;
                const CheetahResult cr = cheetah_test_v2::plan_create_s(c.K, c.R, c.S, &opts, &pg.plan);
                if (cr == CHEETAH_PLATFORM_UNSUPPORTED) continue;
                CHECK(cr == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_isa(pg.plan) == ((isa == CHEETAH_ISA_AUTO) ? cheetah_detected_isa() : isa));
                size_t ws_b = 0u;
                CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, c.S, ws_b));
                AlignedMemGuard ws(ws_b);
                std::memset(par_got_slab.ptr, 0xCC, static_cast<size_t>(c.R) * c.S);
                CHECK(cheetah_plan_encode(pg.plan, c.S, orig.data(), par_got.data(), ws.ptr, ws_b) ==
                      CHEETAH_SUCCESS);
                CHECK(std::memcmp(par_got_slab.ptr, par_ref_slab.ptr, static_cast<size_t>(c.R) * c.S) == 0);

                // All-data-loss decode (`R` data erasures, 0 parity erasures = dec_shuf)
                std::vector<const void*> orig_in = orig;
                std::vector<const void*> par_in(c.R);
                std::vector<void*> orig_out(c.K, nullptr);
                for (uint32_t r = 0u; r < c.R; ++r) par_in[r] = par_got[r];
                const uint32_t ed = std::min(c.K, c.R);
                for (uint32_t e = 0u; e < ed; ++e) {
                    const uint32_t idx = (e * 3u) % c.K;
                    if (orig_in[idx] == nullptr) continue;
                    orig_in[idx] = nullptr;
                    orig_out[idx] = static_cast<uint8_t*>(rec_slab.ptr) + static_cast<size_t>(idx) * c.S;
                    std::memset(orig_out[idx], 0xEE, c.S);
                }
                CHECK(cheetah_test_v2::plan_decode_data(pg.plan, c.S, orig_in.data(), par_in.data(), orig_out.data(),
                                          ws.ptr, ws_b) == CHEETAH_SUCCESS);
                for (uint32_t i = 0u; i < c.K; ++i) {
                    if (orig_out[i] != nullptr) {
                        CHECK(std::memcmp(orig_out[i], orig[i], c.S) == 0);
                    }
                }
            }
        }
    }

    // 13c. CH-3B: Portable AVX-512 Regime2BTowerLCH32 prepared_decode (K=65537, R=16, S=64 & S=320)
    {
        const uint32_t K = 65537u, R = 16u;
        const size_t sizes[] = {64u, 320u};
        for (size_t S : sizes) {
            CheetahOptions opts_p = cheetah_options_default();
            opts_p.engine = CHEETAH_ENGINE_PHILCH32;
            opts_p.cpu_isa = CHEETAH_ISA_AVX512;
            opts_p.num_threads = 1u;
            PlanGuard pg_p;
            const CheetahResult cr = cheetah_test_v2::plan_create_s(K, R, S, &opts_p, &pg_p.plan);
            if (cr == CHEETAH_PLATFORM_UNSUPPORTED) break;
            CHECK(cr == CHEETAH_SUCCESS);

            size_t ws_b = 0u;

            CHECK(cheetah_test_v2::try_ws_bytes(pg_p.plan, S, ws_b));
            AlignedMemGuard ws(ws_b);
            AlignedMemGuard orig_slab(static_cast<size_t>(K) * S);
            AlignedMemGuard par_slab(static_cast<size_t>(R) * S);
            AlignedMemGuard rec_slab(static_cast<size_t>(R) * S);
            std::vector<const void*> orig(K);
            std::vector<void*> par(R);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = static_cast<uint8_t*>(orig_slab.ptr) + static_cast<size_t>(i) * S;
                const uint8_t b0 = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
                for (size_t b = 0u; b < S; ++b) p[b] = static_cast<uint8_t>(b0 ^ static_cast<uint8_t>(b * 13u));
                orig[i] = p;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                par[r] = static_cast<uint8_t*>(par_slab.ptr) + static_cast<size_t>(r) * S;
            }
            CHECK(cheetah_plan_encode(pg_p.plan, S, orig.data(), par.data(), ws.ptr, ws_b) == CHEETAH_SUCCESS);

            // Decode E = 16 all-data erasures (exercises dual-accumulator bary32 precomp path!)
            std::vector<const void*> orig_in = orig;
            std::vector<const void*> par_in(R);
            std::vector<void*> orig_out(K, nullptr);
            for (uint32_t r = 0u; r < R; ++r) par_in[r] = par[r];
            for (uint32_t e = 0u; e < R; ++e) {
                const uint32_t idx = (e == 0u) ? 0u : (e == R - 1u ? K - 1u : e * 4096u + 3u);
                orig_in[idx] = nullptr;
                orig_out[idx] = static_cast<uint8_t*>(rec_slab.ptr) + static_cast<size_t>(e) * S;
                std::memset(orig_out[idx], 0xEE, S);
            }
            CHECK(cheetah_test_v2::plan_decode_data(pg_p.plan, S, orig_in.data(), par_in.data(), orig_out.data(),
                                      ws.ptr, ws_b) == CHEETAH_SUCCESS);
            for (uint32_t e = 0u; e < R; ++e) {
                const uint32_t idx = (e == 0u) ? 0u : (e == R - 1u ? K - 1u : e * 4096u + 3u);
                CHECK(std::memcmp(orig_out[idx], orig[idx], S) == 0);
            }
        }
    }

    // 13d. CH-4: Fused parallel encode validation (`K >= 4096`) + encode_prevalidated + zero ws mutation on error
    {
        const uint32_t K = 4096u, R = 8u;
        const size_t S = 64u;
        CheetahOptions opts_sc = cheetah_options_default();
        opts_sc.cpu_isa = CHEETAH_ISA_SCALAR;
        opts_sc.num_threads = 1u;
        PlanGuard pg_sc;
        CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts_sc, &pg_sc.plan) == CHEETAH_SUCCESS);

        CheetahOptions opts_mt = cheetah_options_default();
        opts_mt.num_threads = 4u;
        PlanGuard pg_mt;
        CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts_mt, &pg_mt.plan) == CHEETAH_SUCCESS);

        size_t ws_sc_b = 0u;

        CHECK(cheetah_test_v2::try_ws_bytes(pg_sc.plan, S, ws_sc_b));
        size_t ws_mt_b = 0u;
        CHECK(cheetah_test_v2::try_ws_bytes(pg_mt.plan, S, ws_mt_b));
        AlignedMemGuard ws_sc(ws_sc_b), ws_mt(ws_mt_b);
        AlignedMemGuard orig_slab(static_cast<size_t>(K) * S);
        AlignedMemGuard par_sc_slab(static_cast<size_t>(R) * S);
        AlignedMemGuard par_mt_slab(static_cast<size_t>(R) * S);

        std::vector<const void*> orig(K);
        std::vector<void*> par_sc(R), par_mt(R);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* p = static_cast<uint8_t*>(orig_slab.ptr) + static_cast<size_t>(i) * S;
            for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(i, b, 4096u);
            orig[i] = p;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            par_sc[r] = static_cast<uint8_t*>(par_sc_slab.ptr) + static_cast<size_t>(r) * S;
            par_mt[r] = static_cast<uint8_t*>(par_mt_slab.ptr) + static_cast<size_t>(r) * S;
        }
        CHECK(cheetah_plan_encode(pg_sc.plan, S, orig.data(), par_sc.data(), ws_sc.ptr, ws_sc_b) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_encode(pg_mt.plan, S, orig.data(), par_mt.data(), ws_mt.ptr, ws_mt_b) == CHEETAH_SUCCESS);
        CHECK(std::memcmp(par_sc_slab.ptr, par_mt_slab.ptr, static_cast<size_t>(R) * S) == 0);

        auto check_ws_untouched = [&](const std::vector<const void*>& o, const std::vector<void*>& p,
                                      size_t wlen, CheetahResult expected) {
            std::memset(ws_mt.ptr, 0xA5, ws_mt_b);
            std::memset(par_mt_slab.ptr, 0x5A, static_cast<size_t>(R) * S);
            const CheetahResult got = cheetah_plan_encode(pg_mt.plan, S, o.data(), p.data(), ws_mt.ptr, wlen);
            CHECK(got == expected);
            const uint8_t* w8 = static_cast<const uint8_t*>(ws_mt.ptr);
            bool clean = true;
            for (size_t i = 0u; i < ws_mt_b; ++i) {
                if (w8[i] != 0xA5u) { clean = false; break; }
            }
            CHECK(clean);
        };

        // NULL original shard -> INVALID_ARGUMENT (even if ws is also too small -> orig takes precedence!)
        {
            auto o = orig;
            o[3000] = nullptr;
            check_ws_untouched(o, par_mt, ws_mt_b > 0u ? ws_mt_b - 1u : 0u, CHEETAH_INVALID_ARGUMENT);
        }
        // v1.1: +1B unaligned original shard succeeds; +1B misaligned workspace -> BAD_ALIGNMENT!
        {
            auto o = orig;
            o[2500] = static_cast<const uint8_t*>(orig[2500]) + 1u;
            CHECK(cheetah_plan_encode(pg_mt.plan, S, o.data(), par_mt.data(), ws_mt.ptr, ws_mt_b) ==
                  CHEETAH_SUCCESS);
            if (ws_mt_b > 1u) {
                std::memset(ws_mt.ptr, 0xA5, ws_mt_b);
                CHECK(cheetah_plan_encode(pg_mt.plan, S, orig.data(), par_mt.data(),
                                          static_cast<uint8_t*>(ws_mt.ptr) + 1u, ws_mt_b - 1u) ==
                      CHEETAH_BAD_ALIGNMENT);
            }
        }
        // NULL recovery shard -> INVALID_ARGUMENT
        {
            auto p = par_mt;
            p[5] = nullptr;
            check_ws_untouched(orig, p, ws_mt_b > 0u ? ws_mt_b - 1u : 0u, CHEETAH_INVALID_ARGUMENT);
        }
        // Workspace too small -> WORKSPACE_TOO_SMALL
        if (ws_mt_b > 0u) {
            check_ws_untouched(orig, par_mt, ws_mt_b - 1u, CHEETAH_WORKSPACE_TOO_SMALL);
        }
        // Recovery overlapping original -> INVALID_ARGUMENT
        {
            auto p = par_mt;
            p[3] = const_cast<void*>(orig[4000]);
            check_ws_untouched(orig, p, ws_mt_b, CHEETAH_INVALID_ARGUMENT);
        }
        // Recovery overlapping another recovery -> INVALID_ARGUMENT
        {
            auto p = par_mt;
            p[6] = p[1];
            check_ws_untouched(orig, p, ws_mt_b, CHEETAH_INVALID_ARGUMENT);
        }
        // Recovery overlapping workspace -> INVALID_ARGUMENT
        if (ws_mt_b >= S) {
            auto p = par_mt;
            p[2] = ws_mt.ptr;
            check_ws_untouched(orig, p, ws_mt_b, CHEETAH_INVALID_ARGUMENT);
        }
    }

    // 13e. CH-5A: Shard-EC multi-ISA regression + mathematical pigeonhole GF8 projection-0 cancellation test
    {
        struct EcCase {
            uint32_t K;
            uint32_t R;
            size_t S;
            uint32_t E;
        };
        const EcCase ec_cases[] = {
            {10u, 4u, 4096u, 2u},
            {48u, 16u, 4096u, 2u},
            {48u, 16u, 4096u, 8u},
            {192u, 64u, 4096u, 2u},
            {192u, 64u, 4096u, 32u},
            {1536u, 512u, 4096u, 2u},
            {1536u, 512u, 4096u, 256u},
        };
        const CheetahCpuIsa ec_isas[] = {CHEETAH_ISA_SCALAR, CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_AUTO};
        for (const auto& ec : ec_cases) {
            for (CheetahCpuIsa isa : ec_isas) {
                if (ec.K >= 1536u && isa == CHEETAH_ISA_SCALAR) continue;
                CheetahOptions opts = cheetah_options_default();
                opts.cpu_isa = isa;
                opts.num_threads = 1u;
                PlanGuard pg;
                const CheetahResult cr = cheetah_test_v2::plan_create_s(ec.K, ec.R, ec.S, &opts, &pg.plan);
                if (cr == CHEETAH_PLATFORM_UNSUPPORTED) continue;
                CHECK(cr == CHEETAH_SUCCESS);

                size_t enc_ws_b = 0u;

                CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, ec.S, enc_ws_b));
                size_t cor_ws_b = 0u;
                CHECK(cheetah_test_v2::try_cor_ws_bytes(pg.plan, ec.S, cor_ws_b));
                AlignedMemGuard enc_ws(enc_ws_b), cor_ws(cor_ws_b);
                AlignedMemGuard orig_slab(static_cast<size_t>(ec.K) * ec.S);
                AlignedMemGuard par_slab(static_cast<size_t>(ec.R) * ec.S);
                AlignedMemGuard work_o(static_cast<size_t>(ec.K) * ec.S);
                AlignedMemGuard work_p(static_cast<size_t>(ec.R) * ec.S);

                std::vector<const void*> oc(ec.K);
                std::vector<void*> om(ec.K), pm(ec.R), pc_w(ec.R);
                for (uint32_t i = 0u; i < ec.K; ++i) {
                    uint8_t* p = static_cast<uint8_t*>(orig_slab.ptr) + static_cast<size_t>(i) * ec.S;
                    for (size_t b = 0u; b < ec.S; ++b) p[b] = pattern_byte(i, b, 5500u + ec.K);
                    oc[i] = p;
                    om[i] = static_cast<uint8_t*>(work_o.ptr) + static_cast<size_t>(i) * ec.S;
                }
                for (uint32_t r = 0u; r < ec.R; ++r) {
                    pm[r] = static_cast<uint8_t*>(par_slab.ptr) + static_cast<size_t>(r) * ec.S;
                    pc_w[r] = static_cast<uint8_t*>(work_p.ptr) + static_cast<size_t>(r) * ec.S;
                }
                CHECK(cheetah_plan_encode(pg.plan, ec.S, oc.data(), pm.data(), enc_ws.ptr, enc_ws_b) ==
                      CHEETAH_SUCCESS);
                std::memcpy(work_o.ptr, orig_slab.ptr, static_cast<size_t>(ec.K) * ec.S);
                std::memcpy(work_p.ptr, par_slab.ptr, static_cast<size_t>(ec.R) * ec.S);

                // Corrupt `ec.E` data shards across distinct blocks
                for (uint32_t e = 0u; e < ec.E; ++e) {
                    const uint32_t idx = static_cast<uint32_t>((static_cast<uint64_t>(e) * ec.K) / ec.E);
                    uint8_t* dst = static_cast<uint8_t*>(om[idx]);
                    for (size_t b = 0u; b < ec.S; ++b) dst[b] ^= static_cast<uint8_t>(0x3Du + e + b);
                }
                CheetahErrorReport rep{};
                CHECK(cheetah_test_v2::plan_correct_s(pg.plan, ec.S, om.data(), pc_w.data(), nullptr, nullptr,
                                           CHEETAH_CORRECT_DATA_ONLY, &rep, cor_ws.ptr, cor_ws_b) ==
                      CHEETAH_SUCCESS);
                CHECK(rep.num_errors == ec.E);
                CHECK(std::memcmp(work_o.ptr, orig_slab.ptr, static_cast<size_t>(ec.K) * ec.S) == 0);
                CHECK(std::memcmp(work_p.ptr, par_slab.ptr, static_cast<size_t>(ec.R) * ec.S) == 0);
            }
        }

        // Pigeonhole GF8 projection-0 cancellation trigger:
        // On 10+4 S=64 e=2, vary byte 0 of corrupted shard 1 over all 256 values (with byte 1 = 0x5A).
        // By linearity in GF(2^8), EXACTLY ONE x in [0..255] makes dot(err_1, w_col[0]) == 0,
        // forcing lazy p=1..3 projection fallback and proving 100% bit-exact recovery!
        {
            const uint32_t K = 10u, R = 4u;
            const size_t S = 64u;
            CheetahOptions opts = cheetah_options_default();
            opts.num_threads = 1u;
            PlanGuard pg;
            CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts, &pg.plan) == CHEETAH_SUCCESS);
            size_t enc_ws_b = 0u;
            CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, S, enc_ws_b));
            size_t cor_ws_b = 0u;
            CHECK(cheetah_test_v2::try_cor_ws_bytes(pg.plan, S, cor_ws_b));
            AlignedMemGuard enc_ws(enc_ws_b), cor_ws(cor_ws_b);
            AlignedMemGuard orig_slab(static_cast<size_t>(K) * S);
            AlignedMemGuard par_slab(static_cast<size_t>(R) * S);
            AlignedMemGuard work_o(static_cast<size_t>(K) * S);
            AlignedMemGuard work_p(static_cast<size_t>(R) * S);
            std::vector<const void*> oc(K);
            std::vector<void*> om(K), pm(R), pw(R);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = static_cast<uint8_t*>(orig_slab.ptr) + static_cast<size_t>(i) * S;
                for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(i, b, 777u);
                oc[i] = p;
                om[i] = static_cast<uint8_t*>(work_o.ptr) + static_cast<size_t>(i) * S;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                pm[r] = static_cast<uint8_t*>(par_slab.ptr) + static_cast<size_t>(r) * S;
                pw[r] = static_cast<uint8_t*>(work_p.ptr) + static_cast<size_t>(r) * S;
            }
            CHECK(cheetah_plan_encode(pg.plan, S, oc.data(), pm.data(), enc_ws.ptr, enc_ws_b) == CHEETAH_SUCCESS);

            for (uint32_t x = 0u; x < 256u; ++x) {
                std::memcpy(work_o.ptr, orig_slab.ptr, static_cast<size_t>(K) * S);
                std::memcpy(work_p.ptr, par_slab.ptr, static_cast<size_t>(R) * S);
                static_cast<uint8_t*>(om[1])[0] ^= static_cast<uint8_t>(x);
                static_cast<uint8_t*>(om[1])[1] ^= 0x5Au;
                static_cast<uint8_t*>(om[7])[3] ^= 0xC3u;
                CheetahErrorReport rep{};
                CHECK(cheetah_test_v2::plan_correct_s(pg.plan, S, om.data(), pw.data(), nullptr, nullptr,
                                           CHEETAH_CORRECT_DATA_ONLY, &rep, cor_ws.ptr, cor_ws_b) ==
                      CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 2u);
                CHECK(std::memcmp(work_o.ptr, orig_slab.ptr, static_cast<size_t>(K) * S) == 0);
            }
        }
    }

    // 13f. CH-5B: Strictly internal `update_parity_delta` bit-exactness across all 5 wire engines & ISAs
    {
        struct DeltaCase {
            const char* name;
            uint32_t K;
            uint32_t R;
            size_t S;
            ScheduleConfig (*make_cfg)(uint32_t, uint32_t);
            uint32_t update_idx;
        };
        auto cfg_d8 = [](uint32_t K, uint32_t R) -> ScheduleConfig {
            ScheduleConfig sc{};
            sc.family = CodecFamily::Regime0_AffineGFNI;
            sc.K = K;
            sc.M = R;
            sc.N = K + R;
            sc.symbol_bits = 8u;
            sc.chunk_bytes = 4096u;
            sc.num_threads = 1u;
            return sc;
        };
        auto cfg_d16 = [](uint32_t K, uint32_t R) -> ScheduleConfig {
            ScheduleConfig sc{};
            sc.family = CodecFamily::Regime0_AffineGFNI;
            sc.K = K;
            sc.M = R;
            sc.N = K + R;
            sc.symbol_bits = 16u;
            sc.chunk_bytes = 4096u;
            sc.num_threads = 1u;
            return sc;
        };
        auto cfg_r1 = [](uint32_t K, uint32_t R) -> ScheduleConfig {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
            return make_default_regime1_config(K + R, K);
#else
            ScheduleConfig sc{};
            sc.family = CodecFamily::Regime1_LCH_GF256;
            sc.N = K + R;
            sc.K = K;
            sc.M = R;
            sc.symbol_bits = 8u;
            sc.chunk_bytes = 4096u;
            sc.num_threads = 1u;
            return sc;
#endif
        };
        auto cfg_r2a = [](uint32_t K, uint32_t R) -> ScheduleConfig {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
            return make_default_regime2b_config(K + R, K);
#else
            ScheduleConfig sc{};
            sc.family = CodecFamily::Regime2B_TowerLCH;
            sc.N = K + R;
            sc.K = K;
            sc.M = R;
            sc.symbol_bits = 16u;
            sc.basis.tower_alpha = kDefaultTowerAlpha;
            sc.use_planar_layout = true;
            sc.chunk_bytes = 4096u;
            sc.num_threads = 1u;
            return sc;
#endif
        };
        auto cfg_r2b = [](uint32_t K, uint32_t R) -> ScheduleConfig {
            return make_regime2b32_config(K + R, K);
        };

        const DeltaCase dcases[] = {
            {"DirectGF8_RAID5",   10u, 1u, 1408u, cfg_d8,  3u},
            {"DirectGF8_RAID6",   10u, 2u, 1408u, cfg_d8,  7u},
            {"DirectGF8_General", 12u, 4u, 4096u, cfg_d8,  5u},
            {"DirectGF16",        260u, 8u, 4096u, cfg_d16, 11u},
            {"Regime1_Aligned",   48u, 16u, 4096u, cfg_r1, 29u},
            {"Regime1_Spillover", 64u, 16u, 1408u, cfg_r1, 61u},
            {"PhiLCH16_HR",       300u, 32u, 4096u, cfg_r2a, 275u},
            {"PhiLCH16_LR",       16u, 48u, 4096u, cfg_r2a, 9u},
            {"PhiLCH32_Tail64",   65537u, 4u, 64u, cfg_r2b, 65536u},
            {"PhiLCH32_PktTail",  65537u, 4u, 192u, cfg_r2b, 12345u},
        };
        const auto live_topo = discover_topology();
        const auto cpus4 = live_topo.select_cpus(std::min<int>(live_topo.num_logical_cpus, 4),
                                                 PinningPolicy::PhysicalPackedByCcd);
        PinnedThreadPool pool4(cpus4, &live_topo, /*pin_caller_thread=*/false);

        const CheetahCpuIsa disas[] = {
            CHEETAH_ISA_SCALAR,
            CHEETAH_ISA_SSSE3,
            CHEETAH_ISA_AVX2,
            CHEETAH_ISA_AVX2_GFNI,
            CHEETAH_ISA_AVX512,
            CHEETAH_ISA_AVX512_GFNI,
            CHEETAH_ISA_NEON,
            CHEETAH_ISA_NEON_SHA3,
            CHEETAH_ISA_SVE2,
        };
        for (const auto& dc : dcases) {
            const ScheduleConfig sc = dc.make_cfg(dc.K, dc.R);
            auto codec = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
            CHECK(codec != nullptr);
            CodecWorkspace ws = make_workspace(*codec, dc.S, false, false);

            AlignedMemGuard orig_slab(static_cast<size_t>(dc.K) * dc.S);
            AlignedMemGuard new_shard(dc.S);
            AlignedMemGuard par_old_slab(static_cast<size_t>(dc.R) * dc.S);
            AlignedMemGuard par_exp_slab(static_cast<size_t>(dc.R) * dc.S);
            AlignedMemGuard par_got_slab(static_cast<size_t>(dc.R) * dc.S);

            std::vector<const uint8_t*> d_ptrs(dc.K);
            std::vector<uint8_t*> p_old(dc.R), p_exp(dc.R);
            std::vector<void*> p_got(dc.R);
            for (uint32_t i = 0u; i < dc.K; ++i) {
                uint8_t* p = static_cast<uint8_t*>(orig_slab.ptr) + static_cast<size_t>(i) * dc.S;
                const uint8_t s0 = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
                for (size_t b = 0u; b < dc.S; ++b) p[b] = static_cast<uint8_t>(s0 ^ static_cast<uint8_t>(b * 17u));
                d_ptrs[i] = p;
            }
            for (size_t b = 0u; b < dc.S; ++b) {
                static_cast<uint8_t*>(new_shard.ptr)[b] = pattern_byte(dc.update_idx, b, 9876u);
            }
            for (uint32_t r = 0u; r < dc.R; ++r) {
                p_old[r] = static_cast<uint8_t*>(par_old_slab.ptr) + static_cast<size_t>(r) * dc.S;
                p_exp[r] = static_cast<uint8_t*>(par_exp_slab.ptr) + static_cast<size_t>(r) * dc.S;
                p_got[r] = static_cast<uint8_t*>(par_got_slab.ptr) + static_cast<size_t>(r) * dc.S;
            }

            // Encode old stripe, then full re-encode with `update_idx` replaced by `new_shard`.
            CHECK(codec->encode(d_ptrs.data(), p_old.data(), dc.S, ws, nullptr) == CodecStatus::Ok);
            const uint8_t* old_shard = d_ptrs[dc.update_idx];
            d_ptrs[dc.update_idx] = static_cast<const uint8_t*>(new_shard.ptr);
            CHECK(codec->encode(d_ptrs.data(), p_exp.data(), dc.S, ws, nullptr) == CodecStatus::Ok);

            for (CheetahCpuIsa isa : disas) {
                if (!cheetah_internal::isa_is_available(isa)) continue;
                std::memcpy(par_got_slab.ptr, par_old_slab.ptr, static_cast<size_t>(dc.R) * dc.S);
                PinnedThreadPool* use_pool = (isa == cheetah_detected_isa()) ? &pool4 : nullptr;
                CHECK(shard_ec::update_parity_delta(codec.get(), dc.K, dc.R, isa, dc.update_idx, dc.S,
                                                    old_shard, new_shard.ptr, p_got.data(), use_pool) ==
                      CHEETAH_SUCCESS);
                CHECK(std::memcmp(par_got_slab.ptr, par_exp_slab.ptr, static_cast<size_t>(dc.R) * dc.S) == 0);
            }

            // P2-F12: Mirror public C ABI cheetah_plan_update_parity / _delta / _batch across all DeltaCase families!
            {
                CheetahOptions pub_opts = cheetah_options_default();
                if (sc.family == CodecFamily::Regime0_AffineGFNI) pub_opts.engine = CHEETAH_ENGINE_DIRECT;
                else if (sc.family == CodecFamily::Regime1_LCH_GF256) pub_opts.engine = CHEETAH_ENGINE_GF256_LCH;
                else pub_opts.engine = (dc.K + dc.R > 65536u) ? CHEETAH_ENGINE_PHILCH32 : CHEETAH_ENGINE_PHILCH16;
                PlanGuard pub_pg;
                CHECK(cheetah_test_v2::plan_create_s(dc.K, dc.R, dc.S, &pub_opts, &pub_pg.plan) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_isa(pub_pg.plan) == cheetah_detected_isa());
                if (dc.K + dc.R > 256u && dc.K + dc.R <= 65536u) {
                    CHECK(cheetah_plan_granularity(pub_pg.plan) == 2u);
                }
                size_t pub_ws_enc = 0u;
                CHECK(cheetah_test_v2::try_ws_bytes(pub_pg.plan, dc.S, pub_ws_enc));
                AlignedMemGuard pub_ws(pub_ws_enc);
                std::vector<const void*> pub_d(dc.K);
                for (uint32_t i = 0u; i < dc.K; ++i) {
                    pub_d[i] = static_cast<const uint8_t*>(orig_slab.ptr) + static_cast<size_t>(i) * dc.S;
                }
                AlignedMemGuard pub_p_init(static_cast<size_t>(dc.R) * dc.S);
                AlignedMemGuard pub_p_work(static_cast<size_t>(dc.R) * dc.S);
                AlignedMemGuard pub_p_ref(static_cast<size_t>(dc.R) * dc.S);
                std::vector<void*> vp_init(dc.R), vp_work(dc.R), vp_ref(dc.R);
                for (uint32_t r = 0u; r < dc.R; ++r) {
                    vp_init[r] = static_cast<uint8_t*>(pub_p_init.ptr) + static_cast<size_t>(r) * dc.S;
                    vp_work[r] = static_cast<uint8_t*>(pub_p_work.ptr) + static_cast<size_t>(r) * dc.S;
                    vp_ref[r] = static_cast<uint8_t*>(pub_p_ref.ptr) + static_cast<size_t>(r) * dc.S;
                }
                CHECK(cheetah_plan_encode(pub_pg.plan, dc.S, pub_d.data(), vp_init.data(),
                                          pub_ws.ptr, pub_ws_enc) == CHEETAH_SUCCESS);
                const void* old_u = pub_d[dc.update_idx];
                pub_d[dc.update_idx] = new_shard.ptr;
                CHECK(cheetah_plan_encode(pub_pg.plan, dc.S, pub_d.data(), vp_ref.data(),
                                          pub_ws.ptr, pub_ws_enc) == CHEETAH_SUCCESS);

                std::memcpy(pub_p_work.ptr, pub_p_init.ptr, static_cast<size_t>(dc.R) * dc.S);
                CHECK(cheetah_test_v2::plan_update_single_s(pub_pg.plan, dc.S, dc.update_idx, old_u, new_shard.ptr,
                                                 vp_work.data(), nullptr, 0u) == CHEETAH_SUCCESS);
                CHECK(std::memcmp(pub_p_work.ptr, pub_p_ref.ptr, static_cast<size_t>(dc.R) * dc.S) == 0);

                std::vector<uint8_t> d_xor(dc.S);
                for (size_t b = 0u; b < dc.S; ++b) {
                    d_xor[b] = static_cast<const uint8_t*>(old_u)[b] ^
                               static_cast<const uint8_t*>(new_shard.ptr)[b];
                }
                std::memcpy(pub_p_work.ptr, pub_p_init.ptr, static_cast<size_t>(dc.R) * dc.S);
                CHECK(cheetah_test_v2::plan_update_delta_s(pub_pg.plan, dc.S, dc.update_idx, d_xor.data(),
                                                       vp_work.data(), nullptr, 0u) == CHEETAH_SUCCESS);
                CHECK(std::memcmp(pub_p_work.ptr, pub_p_ref.ptr, static_cast<size_t>(dc.R) * dc.S) == 0);

                if (dc.K >= 2u) {
                    const uint32_t idx_other = (dc.update_idx == 0u) ? 1u : 0u;
                    const uint32_t idx_lo = std::min(dc.update_idx, idx_other);
                    const uint32_t idx_hi = std::max(dc.update_idx, idx_other);
                    std::vector<uint8_t> other_delta(dc.S, 0x5Au);
                    std::vector<uint8_t> other_new(dc.S);
                    const auto* other_old = static_cast<const uint8_t*>(orig_slab.ptr) +
                                            static_cast<size_t>(idx_other) * dc.S;
                    for (size_t b = 0u; b < dc.S; ++b) other_new[b] = other_old[b] ^ other_delta[b];

                    CheetahParityUpdate batch[2]{};
                    for (int q = 0; q < 2; ++q) {
                        const uint32_t slot = (q == 0) ? idx_lo : idx_hi;
                                                batch[q].original_index = slot;
                        if (slot == dc.update_idx) {
                            batch[q].old_data = old_u;
                            batch[q].new_data = new_shard.ptr;
                        } else {
                            batch[q].old_data = nullptr; batch[q].new_data = other_delta.data();
                        }
                    }
                    std::memcpy(pub_p_work.ptr, pub_p_init.ptr, static_cast<size_t>(dc.R) * dc.S);
                    CHECK(::cheetah_plan_update_parity(pub_pg.plan, dc.S, batch, 2u, vp_work.data(), nullptr, 0u) == CHEETAH_SUCCESS);
                    pub_d[idx_other] = other_new.data();
                    CHECK(cheetah_plan_encode(pub_pg.plan, dc.S, pub_d.data(), vp_ref.data(),
                                              pub_ws.ptr, pub_ws_enc) == CHEETAH_SUCCESS);
                    CHECK(std::memcmp(pub_p_work.ptr, pub_p_ref.ptr, static_cast<size_t>(dc.R) * dc.S) == 0);
                }
            }

            // Validation checks on first case
            if (dc.K == 12u && dc.R == 4u) {
                std::memcpy(par_got_slab.ptr, par_old_slab.ptr, static_cast<size_t>(dc.R) * dc.S);
                // Identical old/new -> fast no-op
                CHECK(shard_ec::update_parity_delta(codec.get(), dc.K, dc.R, CHEETAH_ISA_SCALAR, dc.update_idx,
                                                    dc.S, old_shard, old_shard, p_got.data(), nullptr) ==
                      CHEETAH_SUCCESS);
                CHECK(std::memcmp(par_got_slab.ptr, par_old_slab.ptr, static_cast<size_t>(dc.R) * dc.S) == 0);
                // Out-of-range shard_index
                CHECK(shard_ec::update_parity_delta(codec.get(), dc.K, dc.R, CHEETAH_ISA_SCALAR, dc.K,
                                                    dc.S, old_shard, new_shard.ptr, p_got.data(), nullptr) ==
                      CHEETAH_INVALID_ARGUMENT);
                // Overlapping recovery buffers rejected with 0 mutation
                auto p_bad = p_got;
                p_bad[2] = p_bad[0];
                CHECK(shard_ec::update_parity_delta(codec.get(), dc.K, dc.R, CHEETAH_ISA_SCALAR, dc.update_idx,
                                                    dc.S, old_shard, new_shard.ptr, p_bad.data(), nullptr) ==
                      CHEETAH_INVALID_ARGUMENT);
                CHECK(std::memcmp(par_got_slab.ptr, par_old_slab.ptr, static_cast<size_t>(dc.R) * dc.S) == 0);
                // v1.1: +1B unaligned new_data succeeds and matches aligned parity update bit-for-bit!
                std::vector<uint8_t> new_mis(dc.S + 16u, 0u);
                std::memcpy(new_mis.data() + 1u, new_shard.ptr, dc.S);
                std::memcpy(par_got_slab.ptr, par_old_slab.ptr, static_cast<size_t>(dc.R) * dc.S);
                CHECK(shard_ec::update_parity_delta(codec.get(), dc.K, dc.R, CHEETAH_ISA_SCALAR, dc.update_idx,
                                                    dc.S, old_shard, new_mis.data() + 1u,
                                                    p_got.data(), nullptr) == CHEETAH_SUCCESS);
                CHECK(std::memcmp(par_got_slab.ptr, par_exp_slab.ptr, static_cast<size_t>(dc.R) * dc.S) == 0);
            }
        }
    }
}

// ============================================================================
// 14. Wave-3 Round-2 Phase-0 Safety & Contract Regressions (M-FIX-1..M-FIX-5)
// ============================================================================
void test_wave3_round2_phase0_regressions() {
    std::printf("[14/14] Wave-3 Round-2 Phase-0 safety & contract regressions (F-01..F-10)...\n");
    using namespace cheetah_core;

    // 1. [P0] F-01 Minimal Reproducer & Boundary Matrix (W = 256 / 257 / 512 / 513):
    //    Surviving input aliased with workspace base must return CHEETAH_INVALID_ARGUMENT
    //    with 0 bytes mutated in survivor, destinations, OR workspace!
    {
        const uint32_t w_cases[] = {256u, 257u, 512u, 513u};
        for (uint32_t W_target : w_cases) {
            const uint32_t K = 1u;
            const uint32_t R = W_target;
            const size_t S = 64u;
            CheetahOptions opts = cheetah_options_default();
            opts.num_threads = 1u;
            PlanGuard pg;
            CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts, &pg.plan) == CHEETAH_SUCCESS);
            size_t wsb = 0u;
            CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, S, wsb));
            CHECK(wsb >= S);

            AlignedMemGuard ws(wsb);
            AlignedMemGuard orig_buf(S);
            AlignedMemGuard par_slab(static_cast<size_t>(R) * S);
            AlignedMemGuard rec_orig(S);
            AlignedMemGuard rec_par_slab(static_cast<size_t>(R) * S);
            CHECK(ws.ptr && orig_buf.ptr && par_slab.ptr && rec_orig.ptr && rec_par_slab.ptr);

            uint8_t* ob = static_cast<uint8_t*>(orig_buf.ptr);
            for (size_t b = 0; b < S; ++b) ob[b] = pattern_byte(7u, b, 31u);
            const void* o_arr[1] = {orig_buf.ptr};
            std::vector<void*> p_arr(R);
            for (uint32_t r = 0u; r < R; ++r) {
                p_arr[r] = static_cast<uint8_t*>(par_slab.ptr) + static_cast<size_t>(r) * S;
            }
            CHECK(cheetah_plan_encode(pg.plan, S, o_arr, p_arr.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);

            // (a) Surviving parity[128] placed at workspace base (sorted & shuffled destinations).
            for (int shuffled = 0; shuffled < 2; ++shuffled) {
                std::memset(ws.ptr, 0xA5, wsb);
                std::memcpy(ws.ptr, p_arr[128], S);
                std::vector<uint8_t> ws_snapshot(wsb);
                std::memcpy(ws_snapshot.data(), ws.ptr, wsb);

                std::vector<const void*> in_orig(K, nullptr);
                std::vector<const void*> in_par(R, nullptr);
                in_par[128] = ws.ptr;  // Aliased survivor at workspace base!
                std::vector<void*> out_orig(K, rec_orig.ptr);
                std::vector<void*> out_par(R, nullptr);
                std::memset(rec_orig.ptr, 0x5A, S);
                std::memset(rec_par_slab.ptr, 0x5A, static_cast<size_t>(R) * S);
                for (uint32_t r = 0u; r < R; ++r) {
                    if (r == 128u) continue;
                    const uint32_t slot = shuffled ? ((r * 97u + 13u) % R) : r;
                    out_par[r] = static_cast<uint8_t*>(rec_par_slab.ptr) + static_cast<size_t>(slot) * S;
                }
                CHECK(cheetah_test_v2::plan_decode_s(pg.plan, S, in_orig.data(), in_par.data(),
                                             out_orig.data(), out_par.data(),
                                             CHEETAH_RECOVER_ALL, ws.ptr, wsb) == CHEETAH_INVALID_ARGUMENT);
                CHECK(std::memcmp(ws.ptr, ws_snapshot.data(), wsb) == 0);
                for (size_t b = 0; b < S; ++b) {
                    CHECK(static_cast<const uint8_t*>(rec_orig.ptr)[b] == 0x5Au);
                }
                for (size_t b = 0; b < static_cast<size_t>(R) * S; ++b) {
                    if (static_cast<const uint8_t*>(rec_par_slab.ptr)[b] != 0x5Au) {
                        CHECK(false);
                        break;
                    }
                }
            }

            // (b) Surviving original[0] aliased with workspace base (all R parities erased, W = R).
            {
                std::memset(ws.ptr, 0xA5, wsb);
                std::memcpy(ws.ptr, orig_buf.ptr, S);
                std::vector<uint8_t> ws_snapshot(wsb);
                std::memcpy(ws_snapshot.data(), ws.ptr, wsb);
                std::vector<const void*> in_orig(K, ws.ptr);
                std::vector<const void*> in_par(R, nullptr);
                std::vector<void*> out_orig(K, nullptr);
                std::vector<void*> out_par(R, nullptr);
                for (uint32_t r = 0u; r < R; ++r) {
                    const uint32_t slot = (r * 73u + 19u) % R;
                    out_par[r] = static_cast<uint8_t*>(rec_par_slab.ptr) + static_cast<size_t>(slot) * S;
                }
                CHECK(cheetah_test_v2::plan_decode_s(pg.plan, S, in_orig.data(), in_par.data(),
                                             out_orig.data(), out_par.data(),
                                             CHEETAH_RECOVER_ALL, ws.ptr, wsb) == CHEETAH_INVALID_ARGUMENT);
                CHECK(std::memcmp(ws.ptr, ws_snapshot.data(), wsb) == 0);
            }

            // (c) Valid shuffled decode across W = 256 / 257 / 512 / 513 succeeds bit-exactly!
            {
                std::vector<const void*> in_orig(K, nullptr);
                std::vector<const void*> in_par(R, nullptr);
                in_par[128] = p_arr[128];
                std::vector<void*> out_orig(K, rec_orig.ptr);
                std::vector<void*> out_par(R, nullptr);
                for (uint32_t r = 0u; r < R; ++r) {
                    if (r == 128u) continue;
                    const uint32_t slot = (r * 97u + 13u) % R;
                    out_par[r] = static_cast<uint8_t*>(rec_par_slab.ptr) + static_cast<size_t>(slot) * S;
                }
                CHECK(cheetah_test_v2::plan_decode_s(pg.plan, S, in_orig.data(), in_par.data(),
                                             out_orig.data(), out_par.data(),
                                             CHEETAH_RECOVER_ALL, ws.ptr, wsb) == CHEETAH_SUCCESS);
                CHECK(std::memcmp(rec_orig.ptr, orig_buf.ptr, S) == 0);
            }
        }
    }

    // 2. [P1] F-05 0xA5 Workspace-Untouched-on-Error Sentinel Suite (R = 512 encode, W = 512 decode).
    {
        constexpr uint32_t K = 4u;
        constexpr uint32_t R = 512u;
        constexpr size_t S = 64u;
        CheetahOptions opts = cheetah_options_default();
        opts.num_threads = 1u;
        PlanGuard pg;
        CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts, &pg.plan) == CHEETAH_SUCCESS);
        size_t wsb = 0u;
        CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, S, wsb));
        AlignedMemGuard ws(wsb);
        AlignedMemGuard orig_slab(static_cast<size_t>(K) * S);
        AlignedMemGuard par_slab(static_cast<size_t>(R) * S);
        AlignedMemGuard rec_slab(static_cast<size_t>(R) * S);
        CHECK(ws.ptr && orig_slab.ptr && par_slab.ptr && rec_slab.ptr);

        auto check_ws_a5 = [&]() {
            const auto* wb = static_cast<const uint8_t*>(ws.ptr);
            for (size_t b = 0; b < wsb; ++b) {
                if (wb[b] != 0xA5u) {
                    CHECK(false);
                    return;
                }
            }
        };

        std::vector<const void*> o_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) {
            o_ptrs[i] = static_cast<uint8_t*>(orig_slab.ptr) + static_cast<size_t>(i) * S;
        }
        std::vector<void*> p_ptrs(R);
        for (uint32_t r = 0u; r < R; ++r) {
            const uint32_t slot = (r * 131u + 7u) % R;
            p_ptrs[r] = static_cast<uint8_t*>(par_slab.ptr) + static_cast<size_t>(slot) * S;
        }

        // (a) Unsorted encode duplicate recovery destination -> 0xA5 untouched.
        {
            auto p_dup = p_ptrs;
            p_dup[400] = p_dup[3];
            std::memset(ws.ptr, 0xA5, wsb);
            CHECK(cheetah_plan_encode(pg.plan, S, o_ptrs.data(), p_dup.data(), ws.ptr, wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            check_ws_a5();
        }
        // (b) Unsorted encode original/recovery overlap -> 0xA5 untouched.
        {
            auto p_ov = p_ptrs;
            p_ov[300] = const_cast<void*>(o_ptrs[2]);
            std::memset(ws.ptr, 0xA5, wsb);
            CHECK(cheetah_plan_encode(pg.plan, S, o_ptrs.data(), p_ov.data(), ws.ptr, wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            check_ws_a5();
        }
        // (c) W = 512 decode duplicate recovered destination -> 0xA5 untouched.
        {
            std::vector<const void*> in_par(R, nullptr);
            std::vector<void*> out_orig(K, nullptr);
            std::vector<void*> out_par(R);
            for (uint32_t r = 0u; r < R; ++r) {
                const uint32_t slot = (r * 131u + 7u) % R;
                out_par[r] = static_cast<uint8_t*>(rec_slab.ptr) + static_cast<size_t>(slot) * S;
            }
            out_par[500] = out_par[17];
            std::memset(ws.ptr, 0xA5, wsb);
            CHECK(cheetah_test_v2::plan_decode_s(pg.plan, S, o_ptrs.data(), in_par.data(),
                                         out_orig.data(), out_par.data(),
                                         CHEETAH_RECOVER_ALL, ws.ptr, wsb) == CHEETAH_INVALID_ARGUMENT);
            check_ws_a5();
        }
        // (d) W = 512 decode survivor/destination overlap -> 0xA5 untouched.
        {
            std::vector<const void*> in_par(R, nullptr);
            std::vector<void*> out_orig(K, nullptr);
            std::vector<void*> out_par(R);
            for (uint32_t r = 0u; r < R; ++r) {
                const uint32_t slot = (r * 131u + 7u) % R;
                out_par[r] = static_cast<uint8_t*>(rec_slab.ptr) + static_cast<size_t>(slot) * S;
            }
            out_par[255] = const_cast<void*>(o_ptrs[1]);
            std::memset(ws.ptr, 0xA5, wsb);
            CHECK(cheetah_test_v2::plan_decode_s(pg.plan, S, o_ptrs.data(), in_par.data(),
                                         out_orig.data(), out_par.data(),
                                         CHEETAH_RECOVER_ALL, ws.ptr, wsb) == CHEETAH_INVALID_ARGUMENT);
            check_ws_a5();
        }
    }

    // 3. [P1] F-02 / F-03 update_parity_delta Metadata Aliasing, Precedence & Descriptor Matrix.
    {
        // (a) Alias recovery_data[0] with recovery_data[] pointer array (S = 8192 multi-chunk).
        {
            constexpr uint32_t K = 12u, R = 4u;
            constexpr size_t S = 8192u;
            ScheduleConfig sc{};
            sc.N = K + R; sc.K = K; sc.M = R; sc.symbol_bits = 8u;
            sc.family = CodecFamily::Regime0_AffineGFNI;
            sc.chunk_bytes = 4096u;
            auto codec = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
            CHECK(codec != nullptr);

            AlignedMemGuard old_b(S), new_b(S), rec_slab(static_cast<size_t>(R) * S);
            CHECK(old_b.ptr && new_b.ptr && rec_slab.ptr);
            std::memset(old_b.ptr, 0x11, S);
            std::memset(new_b.ptr, 0x22, S);
            std::memset(rec_slab.ptr, 0x77, static_cast<size_t>(R) * S);

            // Place the `recovery_data[]` pointer array right inside `rec_slab` (aliased with recovery_data[0])!
            auto** aliased_arr = static_cast<void**>(rec_slab.ptr);
            for (uint32_t r = 0u; r < R; ++r) {
                aliased_arr[r] = static_cast<uint8_t*>(rec_slab.ptr) + static_cast<size_t>(r) * S;
            }
            std::vector<uint8_t> snap(static_cast<size_t>(R) * S);
            std::memcpy(snap.data(), rec_slab.ptr, snap.size());

            CHECK(shard_ec::update_parity_delta(codec.get(), K, R, CHEETAH_ISA_SCALAR, 0u, S,
                                                old_b.ptr, new_b.ptr, aliased_arr, nullptr) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(std::memcmp(rec_slab.ptr, snap.data(), snap.size()) == 0);

            // (b) v1.1: S = 0 -> CHEETAH_INVALID_SIZE; S = 65 & +1B shard alignment succeed on GF8!
            std::vector<void*> p_ok(R);
            for (uint32_t r = 0u; r < R; ++r) {
                p_ok[r] = static_cast<uint8_t*>(rec_slab.ptr) + static_cast<size_t>(r) * S;
            }
            CHECK(shard_ec::update_parity_delta(codec.get(), K, R, CHEETAH_ISA_SCALAR, 0u, 0u,
                                                old_b.ptr, new_b.ptr, p_ok.data(), nullptr) ==
                  CHEETAH_INVALID_SIZE);
            CHECK(shard_ec::update_parity_delta(codec.get(), K, R, CHEETAH_ISA_SCALAR, 0u, 65u,
                                                old_b.ptr, new_b.ptr, p_ok.data(), nullptr) ==
                  CHEETAH_SUCCESS);
            CHECK(shard_ec::update_parity_delta(codec.get(), K, R, CHEETAH_ISA_SCALAR, 0u, 63u,
                                                static_cast<const uint8_t*>(old_b.ptr) + 1u,
                                                new_b.ptr, p_ok.data(), nullptr) ==
                  CHEETAH_SUCCESS);
            auto p_mis = p_ok;
            p_mis[3] = static_cast<uint8_t*>(p_ok[3]) + 1u;
            CHECK(shard_ec::update_parity_delta(codec.get(), K, R, CHEETAH_ISA_SCALAR, 0u, 63u,
                                                old_b.ptr, new_b.ptr, p_mis.data(), nullptr) ==
                  CHEETAH_SUCCESS);
        }

        // (c) Alias recovery_data[0] with `*codec` storage (aligned placement-new concrete codec).
        {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
            constexpr uint32_t K = 12u, R = 4u;
            constexpr size_t S = 4096u;
            static_assert(sizeof(Regime0DirectGF256) <= S);
            AlignedMemGuard codec_mem(S);
            AlignedMemGuard old_b(S), new_b(S), par_rest(static_cast<size_t>(R - 1u) * S);
            CHECK(codec_mem.ptr && old_b.ptr && new_b.ptr && par_rest.ptr);
            std::memset(codec_mem.ptr, 0, S);
            std::memset(old_b.ptr, 0x33, S);
            std::memset(new_b.ptr, 0x44, S);
            std::memset(par_rest.ptr, 0x88, static_cast<size_t>(R - 1u) * S);
            auto* placed = ::new (codec_mem.ptr) Regime0DirectGF256(K + R, K, 4096u);
            std::vector<uint8_t> codec_snap(S);
            std::memcpy(codec_snap.data(), codec_mem.ptr, S);
            void* p_alias[R] = {
                codec_mem.ptr,
                static_cast<uint8_t*>(par_rest.ptr),
                static_cast<uint8_t*>(par_rest.ptr) + S,
                static_cast<uint8_t*>(par_rest.ptr) + 2u * S,
            };
            CHECK(shard_ec::update_parity_delta(placed, K, R, CHEETAH_ISA_SCALAR, 0u, S,
                                                old_b.ptr, new_b.ptr, p_alias, nullptr) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(std::memcmp(codec_mem.ptr, codec_snap.data(), S) == 0);
            placed->~Regime0DirectGF256();
#endif
        }

        // (d) R2B PhiLCH32 S = 64 update_parity_delta bit-exact vs full re-encode + MT pool.
        {
            constexpr uint32_t K = 65537u, R = 16u;
            constexpr size_t S = 64u;
            ScheduleConfig sc = make_regime2b32_config(K + R, K, 1u, 128u);
            auto codec = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
            CHECK(codec != nullptr);
            CodecWorkspace ws = make_workspace(*codec, S, false, false);
            AlignedMemGuard d_slab(static_cast<size_t>(K) * S);
            AlignedMemGuard new_s(S);
            AlignedMemGuard p_old_slab(static_cast<size_t>(R) * S);
            AlignedMemGuard p_exp_slab(static_cast<size_t>(R) * S);
            AlignedMemGuard p_got_slab(static_cast<size_t>(R) * S);
            CHECK(d_slab.ptr && new_s.ptr && p_old_slab.ptr && p_exp_slab.ptr && p_got_slab.ptr);

            std::vector<const uint8_t*> d_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = static_cast<uint8_t*>(d_slab.ptr) + static_cast<size_t>(i) * S;
                for (size_t b = 0; b < S; ++b) p[b] = pattern_byte(i, b, 19u);
                d_ptrs[i] = p;
            }
            for (size_t b = 0; b < S; ++b) {
                static_cast<uint8_t*>(new_s.ptr)[b] = pattern_byte(777u, b, 91u);
            }
            std::vector<uint8_t*> p_old(R), p_exp(R);
            std::vector<void*> p_got(R);
            for (uint32_t r = 0u; r < R; ++r) {
                p_old[r] = static_cast<uint8_t*>(p_old_slab.ptr) + static_cast<size_t>(r) * S;
                p_exp[r] = static_cast<uint8_t*>(p_exp_slab.ptr) + static_cast<size_t>(r) * S;
                p_got[r] = static_cast<uint8_t*>(p_got_slab.ptr) + static_cast<size_t>(r) * S;
            }
            CHECK(codec->encode(d_ptrs.data(), p_old.data(), S, ws, nullptr) == CodecStatus::Ok);
            const uint32_t upd = 12345u;
            const uint8_t* old_p = d_ptrs[upd];
            d_ptrs[upd] = static_cast<const uint8_t*>(new_s.ptr);
            CHECK(codec->encode(d_ptrs.data(), p_exp.data(), S, ws, nullptr) == CodecStatus::Ok);

            PinnedThreadPool pool2(2, PinningPolicy::PhysicalPackedByCcd, nullptr, false);
            std::memcpy(p_got_slab.ptr, p_old_slab.ptr, static_cast<size_t>(R) * S);
            CHECK(shard_ec::update_parity_delta(codec.get(), K, R, cheetah_detected_isa(), upd, S,
                                                old_p, new_s.ptr, p_got.data(), &pool2) == CHEETAH_SUCCESS);
            CHECK(std::memcmp(p_got_slab.ptr, p_exp_slab.ptr, static_cast<size_t>(R) * S) == 0);
        }

        // (e) R = 513 (crosses 512-entry stack chunk boundary) shuffled update_parity_delta + MidRateFull.
        {
            constexpr uint32_t K = 512u, R = 513u;
            constexpr size_t S = 64u;
            ScheduleConfig sc{};
            sc.N = K + R; sc.K = K; sc.M = R; sc.symbol_bits = 16u;
            sc.family = CodecFamily::Regime0_AffineGFNI;
            sc.chunk_bytes = 4096u;
            sc.use_planar_layout = true;
            auto codec = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
            CHECK(codec != nullptr);
            CodecWorkspace ws = make_workspace(*codec, S, false, false);
            AlignedMemGuard d_slab(static_cast<size_t>(K) * S);
            AlignedMemGuard new_s(S);
            AlignedMemGuard p_old_slab(static_cast<size_t>(R) * S);
            AlignedMemGuard p_exp_slab(static_cast<size_t>(R) * S);
            AlignedMemGuard p_got_slab(static_cast<size_t>(R) * S);
            CHECK(d_slab.ptr && new_s.ptr && p_old_slab.ptr && p_exp_slab.ptr && p_got_slab.ptr);

            std::vector<const uint8_t*> d_ptrs(K);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = static_cast<uint8_t*>(d_slab.ptr) + static_cast<size_t>(i) * S;
                for (size_t b = 0; b < S; ++b) p[b] = pattern_byte(i, b, 53u);
                d_ptrs[i] = p;
            }
            for (size_t b = 0; b < S; ++b) {
                static_cast<uint8_t*>(new_s.ptr)[b] = pattern_byte(99u, b, 77u);
            }
            std::vector<uint8_t*> p_old(R), p_exp(R);
            std::vector<void*> p_got(R);
            for (uint32_t r = 0u; r < R; ++r) {
                const uint32_t slot = (r * 137u + 29u) % R;  // Shuffled -> forces chunked sort (>512)
                p_old[r] = static_cast<uint8_t*>(p_old_slab.ptr) + static_cast<size_t>(slot) * S;
                p_exp[r] = static_cast<uint8_t*>(p_exp_slab.ptr) + static_cast<size_t>(slot) * S;
                p_got[r] = static_cast<uint8_t*>(p_got_slab.ptr) + static_cast<size_t>(slot) * S;
            }
            CHECK(codec->encode(d_ptrs.data(), p_old.data(), S, ws, nullptr) == CodecStatus::Ok);
            const uint8_t* old_p = d_ptrs[42];
            d_ptrs[42] = static_cast<const uint8_t*>(new_s.ptr);
            CHECK(codec->encode(d_ptrs.data(), p_exp.data(), S, ws, nullptr) == CodecStatus::Ok);
            std::memcpy(p_got_slab.ptr, p_old_slab.ptr, static_cast<size_t>(R) * S);
            CHECK(shard_ec::update_parity_delta(codec.get(), K, R, CHEETAH_ISA_SCALAR, 42u, S,
                                                old_p, new_s.ptr, p_got.data(), nullptr) == CHEETAH_SUCCESS);
            CHECK(std::memcmp(p_got_slab.ptr, p_exp_slab.ptr, static_cast<size_t>(R) * S) == 0);

            // Cross-chunk duplicate (index 512 duplicates index 5) rejected with 0 mutation!
            auto p_dup = p_got;
            p_dup[512] = p_dup[5];
            std::memcpy(p_got_slab.ptr, p_old_slab.ptr, static_cast<size_t>(R) * S);
            CHECK(shard_ec::update_parity_delta(codec.get(), K, R, CHEETAH_ISA_SCALAR, 42u, S,
                                                old_p, new_s.ptr, p_dup.data(), nullptr) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(std::memcmp(p_got_slab.ptr, p_old_slab.ptr, static_cast<size_t>(R) * S) == 0);
        }

        // (f) MidRateFull deterministically returns CHEETAH_UNSUPPORTED with 0 mutation.
        {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
            constexpr uint32_t K = 48u, R = 48u;
            constexpr size_t S = 256u;
            ScheduleConfig sc = make_default_regime1_config(K + R, K);
            Regime1GF256LCH mid_codec(sc, false, Regime1Profile::MidRateFull);
            AlignedMemGuard old_b(S), new_b(S), rec_slab(static_cast<size_t>(R) * S);
            CHECK(old_b.ptr && new_b.ptr && rec_slab.ptr);
            std::memset(old_b.ptr, 0x12, S);
            std::memset(new_b.ptr, 0x34, S);
            std::memset(rec_slab.ptr, 0x99, static_cast<size_t>(R) * S);
            std::vector<void*> p_arr(R);
            for (uint32_t r = 0u; r < R; ++r) {
                p_arr[r] = static_cast<uint8_t*>(rec_slab.ptr) + static_cast<size_t>(r) * S;
            }
            CHECK(shard_ec::update_parity_delta(&mid_codec, K, R, CHEETAH_ISA_SCALAR, 0u, S,
                                                old_b.ptr, new_b.ptr, p_arr.data(), nullptr) ==
                  CHEETAH_UNSUPPORTED);
            for (size_t b = 0; b < static_cast<size_t>(R) * S; ++b) {
                if (static_cast<const uint8_t*>(rec_slab.ptr)[b] != 0x99u) {
                    CHECK(false);
                    break;
                }
            }
#endif
        }
    }

    // 4. [P1] CH-1 Spread-Pool Reuse & R2B S in {64, 128, 192, 256, 320} 1T == 8T Bit-Exactness.
    {
        const HardwareTopology topo = discover_topology();
        const uint32_t req_t = std::min<uint32_t>(16u, static_cast<uint32_t>(std::max(1, topo.num_logical_cpus)));
        // Public API rejects hint == 0 with CHEETAH_INVALID_SIZE; > 2 MiB stripe hints (16384, 65536)
        // preserve PhysicalSpreadAcrossCcds when reused across S = 4096.
        {
            CheetahOptions o0 = cheetah_options_default();
            o0.engine = CHEETAH_ENGINE_PHILCH16;
            o0.num_threads = req_t;
            o0.hint_shard_bytes = 63u;  // Odd hint rejected on GF(2^16) granularity == 2
            PlanGuard pg0;
            CHECK(::cheetah_plan_create(192u, 64u, &o0, &pg0.plan) == CHEETAH_INVALID_SIZE);
        }
        for (size_t hint : {size_t{65536u}, size_t{16384u}}) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_GF256_LCH;
            opts.num_threads = req_t;
            PlanGuard pg;
            CHECK(cheetah_test_v2::plan_create_s(192u, 64u, hint, &opts, &pg.plan) == CHEETAH_SUCCESS);
            const size_t S = 4096u;
            size_t wsb = 0u;
            CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, S, wsb));
            AlignedMemGuard ws(wsb), d_slab(192u * S), p_slab(64u * S), rec_slab(8u * S);
            CHECK(ws.ptr && d_slab.ptr && p_slab.ptr && rec_slab.ptr);
            std::vector<const void*> orig(192u), par_c(64u);
            std::vector<void*> par(64u);
            for (uint32_t i = 0u; i < 192u; ++i) {
                auto* p = static_cast<uint8_t*>(d_slab.ptr) + static_cast<size_t>(i) * S;
                for (size_t b = 0; b < S; ++b) p[b] = pattern_byte(i, b, 41u);
                orig[i] = p;
            }
            for (uint32_t r = 0u; r < 64u; ++r) {
                par[r] = static_cast<uint8_t*>(p_slab.ptr) + static_cast<size_t>(r) * S;
                par_c[r] = par[r];
            }
            CHECK(cheetah_plan_encode(pg.plan, S, orig.data(), par.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
            auto in_o = orig;
            std::vector<void*> out_o(192u, nullptr);
            for (uint32_t e = 0u; e < 8u; ++e) {
                in_o[e * 17u] = nullptr;
                out_o[e * 17u] = static_cast<uint8_t*>(rec_slab.ptr) + static_cast<size_t>(e) * S;
            }
            CHECK(cheetah_test_v2::plan_decode_data(pg.plan, S, in_o.data(), par_c.data(), out_o.data(), ws.ptr, wsb) ==
                  CHEETAH_SUCCESS);
            for (uint32_t e = 0u; e < 8u; ++e) {
                CHECK(std::memcmp(out_o[e * 17u], orig[e * 17u], S) == 0);
            }
        }

        // Verify narrow-CCD mask (slot0_team == 2 with 16T spread pool) keeps spread placement & caller_on_slot0_ccd.
        if (topo.ccds.size() >= 2u && topo.num_physical_cores >= 16) {
            PinnedThreadPool spread16(16, PinningPolicy::PhysicalSpreadAcrossCcds, &topo, false);
            CHECK(spread16.num_active_ccds() >= 2u);
            CHECK(spread16.slot0_hw_ccd() >= 0);
        }

        // R2B S in {64, 128, 192, 256, 320} 1T == 8T bit-exactness on K = 65536, R = 16 (zero-spillover C-3b)
        // AND K = 65537, R = 16 (spillover).
        const uint32_t r2b_ks[] = {65536u, 65537u};
        const size_t r2b_ss[] = {64u, 128u, 192u, 256u, 320u};
        const uint32_t mt_t = std::min<uint32_t>(8u, static_cast<uint32_t>(std::max(1, topo.num_logical_cpus)));
        for (uint32_t K : r2b_ks) {
            constexpr uint32_t R = 16u;
            CheetahOptions o1 = cheetah_options_default();
            o1.num_threads = 1u;
            CheetahOptions o8 = cheetah_options_default();
            o8.num_threads = mt_t;
            PlanGuard p1, p8;
            CHECK(cheetah_test_v2::plan_create_s(K, R, 320u, &o1, &p1.plan) == CHEETAH_SUCCESS);
            CHECK(cheetah_test_v2::plan_create_s(K, R, 320u, &o8, &p8.plan) == CHEETAH_SUCCESS);
            size_t ws1_b = 0u;
            CHECK(cheetah_test_v2::try_ws_bytes(p1.plan, 320u, ws1_b));
            size_t ws8_b = 0u;
            CHECK(cheetah_test_v2::try_ws_bytes(p8.plan, 320u, ws8_b));
            AlignedMemGuard ws1(ws1_b), ws8(ws8_b);
            AlignedMemGuard d_slab(static_cast<size_t>(K) * 320u);
            AlignedMemGuard par1_slab(static_cast<size_t>(R) * 320u);
            AlignedMemGuard par8_slab(static_cast<size_t>(R) * 320u);
            CHECK(ws1.ptr && ws8.ptr && d_slab.ptr && par1_slab.ptr && par8_slab.ptr);
            std::vector<const void*> orig(K);
            for (uint32_t i = 0u; i < K; ++i) {
                auto* p = static_cast<uint8_t*>(d_slab.ptr) + static_cast<size_t>(i) * 320u;
                for (size_t b = 0; b < 320u; ++b) p[b] = pattern_byte(i, b, 63u);
                orig[i] = p;
            }
            for (size_t S : r2b_ss) {
                std::vector<void*> par1(R), par8(R);
                for (uint32_t r = 0u; r < R; ++r) {
                    par1[r] = static_cast<uint8_t*>(par1_slab.ptr) + static_cast<size_t>(r) * S;
                    par8[r] = static_cast<uint8_t*>(par8_slab.ptr) + static_cast<size_t>(r) * S;
                }
                std::memset(par1_slab.ptr, 0xCC, static_cast<size_t>(R) * S);
                std::memset(par8_slab.ptr, 0xDD, static_cast<size_t>(R) * S);
                CHECK(cheetah_plan_encode(p1.plan, S, orig.data(), par1.data(), ws1.ptr, ws1_b) ==
                      CHEETAH_SUCCESS);
                CHECK(cheetah_plan_encode(p8.plan, S, orig.data(), par8.data(), ws8.ptr, ws8_b) ==
                      CHEETAH_SUCCESS);
                CHECK(std::memcmp(par1_slab.ptr, par8_slab.ptr, static_cast<size_t>(R) * S) == 0);
            }
        }
    }

    // 5. [P2] Multi-Chunk Parallel Validation Error Precedence (K >= 4096, 1T == MT).
    {
        constexpr uint32_t K = 4096u, R = 16u;
        constexpr size_t S = 64u;
        CheetahOptions o1 = cheetah_options_default();
        o1.num_threads = 1u;
        CheetahOptions om = cheetah_options_default();
        om.num_threads = 8u;
        PlanGuard p1, pm;
        CHECK(cheetah_test_v2::plan_create_s(K, R, S, &o1, &p1.plan) == CHEETAH_SUCCESS);
        CHECK(cheetah_test_v2::plan_create_s(K, R, S, &om, &pm.plan) == CHEETAH_SUCCESS);
        size_t wsb_p1 = 0u, wsb_pm = 0u;
        CHECK(cheetah_test_v2::try_ws_bytes(p1.plan, S, wsb_p1));
        CHECK(cheetah_test_v2::try_ws_bytes(pm.plan, S, wsb_pm));
        const size_t wsb = std::max(wsb_p1, wsb_pm);
        AlignedMemGuard ws(wsb), d_slab(static_cast<size_t>(K) * S), p_slab(static_cast<size_t>(R) * S);
        CHECK(ws.ptr && d_slab.ptr && p_slab.ptr);
        std::vector<const void*> base_orig(K);
        std::vector<void*> par(R);
        for (uint32_t i = 0u; i < K; ++i) {
            base_orig[i] = static_cast<uint8_t*>(d_slab.ptr) + static_cast<size_t>(i) * S;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            par[r] = static_cast<uint8_t*>(p_slab.ptr) + static_cast<size_t>(r) * S;
        }
        for (int rep = 0; rep < 8; ++rep) {
            // v1.1: +1B shard at idx 10 is valid; nullptr in chunk 1 (idx 2000) -> INVALID_ARGUMENT!
            auto o_a = base_orig;
            o_a[10] = static_cast<const uint8_t*>(base_orig[10]) + 1u;
            o_a[2000] = nullptr;
            const CheetahResult r1a = cheetah_plan_encode(p1.plan, S, o_a.data(), par.data(), ws.ptr, wsb);
            const CheetahResult rma = cheetah_plan_encode(pm.plan, S, o_a.data(), par.data(), ws.ptr, wsb);
            CHECK(r1a == CHEETAH_INVALID_ARGUMENT);
            CHECK(rma == r1a);

            // nullptr in chunk 0 (idx 10), +1B shard in chunk 1 (idx 2000) -> INVALID_ARGUMENT!
            auto o_b = base_orig;
            o_b[10] = nullptr;
            o_b[2000] = static_cast<const uint8_t*>(base_orig[2000]) + 1u;
            const CheetahResult r1b = cheetah_plan_encode(p1.plan, S, o_b.data(), par.data(), ws.ptr, wsb);
            const CheetahResult rmb = cheetah_plan_encode(pm.plan, S, o_b.data(), par.data(), ws.ptr, wsb);
            CHECK(r1b == CHEETAH_INVALID_ARGUMENT);
            CHECK(rmb == r1b);
        }
    }

    // 6. [P2] F-06 Overflow-Safe fits_single_ccd_l3 Threshold Helper Check.
    {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
        constexpr size_t k2MiB = size_t{2u} << 20u;
        CHECK(fits_single_ccd_l3(0u, k2MiB));
        CHECK(!fits_single_ccd_l3(0u, k2MiB + 1u));
        CHECK(fits_single_ccd_l3(1u, k2MiB));
        CHECK(!fits_single_ccd_l3(1u, kMaxSz));
        for (uint32_t N : {uint32_t{16u}, uint32_t{64u}, uint32_t{256u}}) {
            CHECK(fits_single_ccd_l3(N, k2MiB / N));
            CHECK(!fits_single_ccd_l3(N, (k2MiB / N) + 1u));
            CHECK(!fits_single_ccd_l3(N, kMaxSz / N));
            CHECK(!fits_single_ccd_l3(N, (kMaxSz / N) + 1u));
            CHECK(!fits_single_ccd_l3(N, kMaxSz));
        }
#endif
    }

    // 7. [P3] GFNI Cauchy Merged Repair Edge Cases (sd=0 ed=16, K=64 ed=9..16 S=512..1408, zero-den).
    {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        const bool has_gfni = (cheetah_detected_isa() == CHEETAH_ISA_AVX512_GFNI ||
                               cheetah_detected_isa() == CHEETAH_ISA_AVX2_GFNI);
        if (has_gfni) {
            // (a) sd = 0, ed = 16, K = 16, R = 16 (all data shards erased, all 16 parities survive).
            {
                constexpr uint32_t K = 16u, R = 16u;
                constexpr size_t S = 512u;
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_DIRECT;
                opts.num_threads = 1u;
                PlanGuard pg;
                CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts, &pg.plan) == CHEETAH_SUCCESS);
                size_t wsb = 0u;
                CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, S, wsb));
                AlignedMemGuard ws(wsb), d_slab(K * S), p_slab(R * S), rec_slab(K * S);
                CHECK(ws.ptr && d_slab.ptr && p_slab.ptr && rec_slab.ptr);
                std::vector<const void*> orig(K), par_c(R);
                std::vector<void*> par(R), out_o(K);
                for (uint32_t i = 0u; i < K; ++i) {
                    auto* p = static_cast<uint8_t*>(d_slab.ptr) + i * S;
                    for (size_t b = 0; b < S; ++b) p[b] = pattern_byte(i, b, 101u);
                    orig[i] = p;
                    out_o[i] = static_cast<uint8_t*>(rec_slab.ptr) + i * S;
                }
                for (uint32_t r = 0u; r < R; ++r) {
                    par[r] = static_cast<uint8_t*>(p_slab.ptr) + r * S;
                    par_c[r] = par[r];
                }
                CHECK(cheetah_plan_encode(pg.plan, S, orig.data(), par.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
                std::vector<const void*> all_erased(K, nullptr);
                CHECK(cheetah_test_v2::plan_decode_data(pg.plan, S, all_erased.data(), par_c.data(), out_o.data(),
                                          ws.ptr, wsb) == CHEETAH_SUCCESS);
                CHECK(std::memcmp(rec_slab.ptr, d_slab.ptr, K * S) == 0);
            }
            // (b) K = 64, R = 16, ed in {9, 12, 16}, S in {512, 1024, 1408} -> hits new S >= 256 merged-1pass!
            for (size_t S : {size_t{512u}, size_t{1024u}, size_t{1408u}}) {
                constexpr uint32_t K = 64u, R = 16u;
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_DIRECT;
                opts.num_threads = 1u;
                PlanGuard pg;
                CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts, &pg.plan) == CHEETAH_SUCCESS);
                size_t wsb = 0u;
                CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, S, wsb));
                AlignedMemGuard ws(wsb), d_slab(K * S), p_slab(R * S), rec_slab(R * S);
                CHECK(ws.ptr && d_slab.ptr && p_slab.ptr && rec_slab.ptr);
                std::vector<const void*> orig(K), par_c(R);
                std::vector<void*> par(R);
                for (uint32_t i = 0u; i < K; ++i) {
                    auto* p = static_cast<uint8_t*>(d_slab.ptr) + i * S;
                    for (size_t b = 0; b < S; ++b) p[b] = pattern_byte(i, b, 137u);
                    orig[i] = p;
                }
                for (uint32_t r = 0u; r < R; ++r) {
                    par[r] = static_cast<uint8_t*>(p_slab.ptr) + r * S;
                    par_c[r] = par[r];
                }
                CHECK(cheetah_plan_encode(pg.plan, S, orig.data(), par.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
                for (uint32_t ed : {uint32_t{9u}, uint32_t{12u}, uint32_t{16u}}) {
                    auto in_o = orig;
                    std::vector<void*> out_o(K, nullptr);
                    for (uint32_t e = 0u; e < ed; ++e) {
                        const uint32_t idx = (e * 3u + 1u) % K;
                        in_o[idx] = nullptr;
                        out_o[idx] = static_cast<uint8_t*>(rec_slab.ptr) + e * S;
                    }
                    CHECK(cheetah_test_v2::plan_decode_data(pg.plan, S, in_o.data(), par_c.data(), out_o.data(),
                                              ws.ptr, wsb) == CHEETAH_SUCCESS);
                    for (uint32_t e = 0u; e < ed; ++e) {
                        const uint32_t idx = (e * 3u + 1u) % K;
                        CHECK(std::memcmp(out_o[idx], orig[idx], S) == 0);
                    }
                }
            }
            // (c) Zero-denominator / invalid-index rejection in gf256_build_cauchy_merged_repair_gfni.
            {
                uint8_t m_out[16 * 64]{};
                const uint32_t ed_dup[2] = {3u, 3u};  // Duplicate erased index -> zero denominator
                const uint32_t sd_ok[2] = {0u, 1u};
                const uint32_t sp_ok[2] = {0u, 1u};
                CHECK(!r0_gfni::gf256_build_cauchy_merged_repair_gfni(
                    m_out, ed_dup, 2u, sd_ok, 2u, sp_ok, 4u));
#if defined(CHEETAH_HAS_AVX512_GFNI)
                if (cheetah_detected_isa() == CHEETAH_ISA_AVX512_GFNI) {
                    CHECK(!r0_avx512_gfni::gf256_build_cauchy_merged_repair_gfni(
                        m_out, ed_dup, 2u, sd_ok, 2u, sp_ok, 4u));
                }
#endif
            }
        }
#endif
    }

    // 8. [P3] F-08 Variable-Subset Wake/Sleep Stress (1 .. min(63, hw_threads), 2,000+ dispatches, TSan Gate).
    {
        const HardwareTopology topo = discover_topology();
        const uint32_t max_t = std::min<uint32_t>(63u, static_cast<uint32_t>(std::max(1, topo.num_logical_cpus)));
        // Immediate sleep/destruction right after pool creation (exercises skip_next_spin = true).
        for (int rep = 0; rep < 4; ++rep) {
            PinnedThreadPool ephemeral(static_cast<int>(std::min<uint32_t>(max_t, 8u)),
                                       PinningPolicy::PhysicalCallerCcdFirst, &topo, false);
            CHECK(ephemeral.num_threads() >= 1u);
        }
        PinnedThreadPool stress_pool(static_cast<int>(max_t),
                                     PinningPolicy::PhysicalCallerCcdFirst, &topo, false);
        const uint32_t nt = stress_pool.num_threads();
        for (uint32_t iter = 0u; iter < 2048u; ++iter) {
            uint32_t active = 1u;
            if (nt > 1u) {
                switch (iter & 3u) {
                    case 0u: active = 1u + (iter % nt); break;
                    case 1u: active = nt - (iter % nt); break;
                    case 2u: active = ((iter >> 2u) & 1u) ? nt : 1u; break;
                    default: active = 1u + ((iter * 17u + 3u) % nt); break;
                }
            }
            std::atomic<uint32_t> done_cnt{0u};
            std::atomic<uint32_t> rank_xor{0u};
            CHECK(stress_pool.dispatch_subset(active, [&](uint32_t rank, uint32_t nw, const ThreadContext&) noexcept {
                CHECK_KEEP_GOING(nw == active);
                done_cnt.fetch_add(1u, std::memory_order_relaxed);
                rank_xor.fetch_xor(rank + 1u, std::memory_order_relaxed);
            }));
            uint32_t exp_xor = 0u;
            for (uint32_t r = 0u; r < active; ++r) exp_xor ^= (r + 1u);
            CHECK(done_cnt.load(std::memory_order_acquire) == active);
            CHECK(rank_xor.load(std::memory_order_acquire) == exp_xor);
        }
    }

    // 9. [P1-UB-1] C-3b native S=64 private-reduce tmp_for() exact-size scratch & public-API pointer-overflow regression.
    {
        const HardwareTopology topo = discover_topology();
        const uint32_t avail_t = static_cast<uint32_t>(std::max(1, topo.num_logical_cpus));
        // (a) Direct encode_private_reduce_with_scratch with exact 32,768 B scratch on 5T & 8T
        //     across both AVX512_GFNI and AVX2_GFNI (where worker_bytes == 4096 < pair_bytes == 16384).
        std::vector<const r2b32::R2B32KernelTable*> kts;
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        const CheetahCpuIsa host_isa = cheetah_detected_isa();
        if (host_isa == CHEETAH_ISA_AVX2_GFNI || host_isa == CHEETAH_ISA_AVX512_GFNI) {
            kts.push_back(&r2b32::r2b32_kernels_avx2_gfni());
        }
#if defined(CHEETAH_HAS_AVX512_GFNI)
        if (host_isa == CHEETAH_ISA_AVX512_GFNI) {
            kts.push_back(&r2b32::r2b32_kernels_avx512_gfni());
        }
#endif
#endif
        if (kts.empty()) {
            kts.push_back(portable::get_portable_kernels_scalar().r2b32);
        }
        constexpr size_t S = 64u;
        constexpr uint32_t R = 64u;
        constexpr size_t kExactScratch = 32768u;
        for (const uint32_t K : {uint32_t{4096u}, uint32_t{65472u}}) {
            AlignedMemGuard d_slab(static_cast<size_t>(K) * S);
            AlignedMemGuard p_ref(static_cast<size_t>(R) * S);
            AlignedMemGuard p_mt(static_cast<size_t>(R) * S);
            AlignedMemGuard priv_exact(kExactScratch);
            CHECK(d_slab.ptr && p_ref.ptr && p_mt.ptr && priv_exact.ptr);
            std::vector<const uint8_t*> data_ptrs(K);
            std::vector<uint8_t*> par_ref_ptrs(R), par_mt_ptrs(R);
            for (uint32_t i = 0u; i < K; ++i) {
                auto* dst = static_cast<uint8_t*>(d_slab.ptr) + static_cast<size_t>(i) * S;
                for (size_t b = 0u; b < S; ++b) dst[b] = pattern_byte(i, b, 173u);
                data_ptrs[i] = dst;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                par_ref_ptrs[r] = static_cast<uint8_t*>(p_ref.ptr) + static_cast<size_t>(r) * S;
                par_mt_ptrs[r] = static_cast<uint8_t*>(p_mt.ptr) + static_cast<size_t>(r) * S;
            }
            for (const r2b32::R2B32KernelTable* kt : kts) {
                const ScheduleConfig sc1 = make_regime2b32_config(K + R, K, 1u, 4096u);
                Regime2BTowerLCH32 codec_1t(sc1, kt);
                CodecWorkspace ws1;
                ws1.ensure(codec_1t.workspace_bytes(S), /*use_hugepage=*/false, /*populate=*/false);
                std::memset(p_ref.ptr, 0xCC, static_cast<size_t>(R) * S);
                CHECK(codec_1t.encode(data_ptrs.data(), par_ref_ptrs.data(), S, ws1, nullptr) == CodecStatus::Ok);
                for (const uint32_t want_t : {uint32_t{5u}, uint32_t{8u}}) {
                    const uint32_t nt = std::min<uint32_t>(want_t, avail_t);
                    if (nt < 2u) continue;
                    const ScheduleConfig sc_mt = make_regime2b32_config(K + R, K, nt, 4096u);
                    Regime2BTowerLCH32 codec_mt(sc_mt, kt);
                    CodecWorkspace ws_mt;
                    ws_mt.ensure(codec_mt.workspace_bytes(S), /*use_hugepage=*/false, /*populate=*/false);
                    PinnedThreadPool pool(static_cast<int>(nt), PinningPolicy::PhysicalCallerCcdFirst, &topo, false);
                    std::memset(p_mt.ptr, 0x55, static_cast<size_t>(R) * S);
                    CHECK(codec_mt.encode_private_reduce_with_scratch(
                              data_ptrs.data(), par_mt_ptrs.data(), S, ws_mt,
                              static_cast<uint8_t*>(priv_exact.ptr), kExactScratch, &pool) == CodecStatus::Ok);
                    CHECK(std::memcmp(p_mt.ptr, p_ref.ptr, static_cast<size_t>(R) * S) == 0);
                }
            }
        }
        // (b) Public C API cheetah_plan_encode on K in {262144, 393216}, R=64, S=64 (1T vs 8T).
        for (const uint32_t K : {uint32_t{262144u}, uint32_t{393216u}}) {
            CheetahOptions opts_1t = cheetah_options_default();
            opts_1t.num_threads = 1u;
            CheetahOptions opts_mt = cheetah_options_default();
            opts_mt.num_threads = std::min<uint32_t>(8u, avail_t);
            PlanGuard pg1, pg_mt;
            CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts_1t, &pg1.plan) == CHEETAH_SUCCESS);
            CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts_mt, &pg_mt.plan) == CHEETAH_SUCCESS);
            size_t ws1_b = 0u;
            CHECK(cheetah_test_v2::try_ws_bytes(pg1.plan, S, ws1_b));
            size_t wsm_b = 0u;
            CHECK(cheetah_test_v2::try_ws_bytes(pg_mt.plan, S, wsm_b));
            AlignedMemGuard ws1(ws1_b), wsm(wsm_b);
            AlignedMemGuard d_slab(static_cast<size_t>(K) * S);
            AlignedMemGuard p_ref(static_cast<size_t>(R) * S), p_mt(static_cast<size_t>(R) * S);
            CHECK(ws1.ptr && wsm.ptr && d_slab.ptr && p_ref.ptr && p_mt.ptr);
            std::vector<const void*> orig(K);
            std::vector<void*> par_ref(R), par_mt(R);
            for (uint32_t i = 0u; i < K; ++i) {
                auto* dst = static_cast<uint8_t*>(d_slab.ptr) + static_cast<size_t>(i) * S;
                for (size_t b = 0u; b < S; ++b) dst[b] = pattern_byte(i, b, 199u);
                orig[i] = dst;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                par_ref[r] = static_cast<uint8_t*>(p_ref.ptr) + static_cast<size_t>(r) * S;
                par_mt[r] = static_cast<uint8_t*>(p_mt.ptr) + static_cast<size_t>(r) * S;
            }
            std::memset(p_ref.ptr, 0xCC, static_cast<size_t>(R) * S);
            std::memset(p_mt.ptr, 0x55, static_cast<size_t>(R) * S);
            CHECK(cheetah_plan_encode(pg1.plan, S, orig.data(), par_ref.data(), ws1.ptr, ws1_b) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_encode(pg_mt.plan, S, orig.data(), par_mt.data(), wsm.ptr, wsm_b) == CHEETAH_SUCCESS);
            CHECK(std::memcmp(p_mt.ptr, p_ref.ptr, static_cast<size_t>(R) * S) == 0);
        }
    }

    // 10. [REG-1/2/3] Large-W decode disjointness fast-paths (A: bbox boundary, B: interleaved monotonic
    //     & W0/W1 merge & duplicate readable aliases, sorted-W vs unsorted-R, and Cold unsorted W > 512)
    //     with strict 0-workspace-mutation & 0-output-mutation checks on every rejection!
    {
        constexpr uint32_t K = 600u;
        constexpr uint32_t R = 600u;
        constexpr size_t S = 128u;
        CheetahOptions opts = cheetah_options_default();
        opts.num_threads = 1u;
        PlanGuard pg;
        CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts, &pg.plan) == CHEETAH_SUCCESS);
        size_t wsb = 0u;
        CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, S, wsb));
        AlignedMemGuard ws(wsb);
        std::vector<uint8_t> ws_sentinel(wsb, 0xA5u);
        // Allocate one single contiguous slab so we can construct exact-touching boundaries,
        // interleaved monotonic layouts, and adversarial overlaps inside valid allocation bounds!
        // Layout: [0..K) original data, [K..K+R) recovery data, [K+R..2K+2R) scratch/output slots.
        constexpr size_t kTotalSlots = static_cast<size_t>(2u * (K + R) + 4u);
        AlignedMemGuard slab(kTotalSlots * S);
        CHECK(ws.ptr && slab.ptr);
        std::memset(slab.ptr, 0, kTotalSlots * S);
        auto* base = static_cast<uint8_t*>(slab.ptr);

        std::vector<const void*> orig(K), par_c(R);
        std::vector<void*> par(R);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* p = base + static_cast<size_t>(i) * S;
            for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(i, b, 211u);
            orig[i] = p;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            par[r] = base + static_cast<size_t>(K + r) * S;
            par_c[r] = par[r];
        }
        CHECK(cheetah_plan_encode(pg.plan, S, orig.data(), par.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);

        std::vector<uint8_t> slab_snap(kTotalSlots * S);
        auto verify_reject_zero_mutation = [&](const std::vector<const void*>& in_o,
                                               const std::vector<const void*>& in_r,
                                               const std::vector<void*>& out_o,
                                               const std::vector<void*>& out_r,
                                               uint32_t flags) {
            std::memcpy(ws.ptr, ws_sentinel.data(), wsb);
            std::memcpy(slab_snap.data(), slab.ptr, kTotalSlots * S);
            const CheetahResult rc = cheetah_test_v2::plan_decode_s(
                pg.plan, S, in_o.data(), in_r.data(),
                out_o.data(), out_r.empty() ? nullptr : out_r.data(),
                flags, ws.ptr, wsb);
            CHECK(rc == CHEETAH_INVALID_ARGUMENT);
            CHECK(std::memcmp(ws.ptr, ws_sentinel.data(), wsb) == 0);
            CHECK(std::memcmp(slab.ptr, slab_snap.data(), kTotalSlots * S) == 0);
        };

        // (a) Fast-path A: exact touching bounding-box boundary (W = 550 > 512).
        //     Case A1: w_max + S == r_min (erased orig [0..549], surviving orig [550..599],
        //              outputs placed at [0..549] -> wait: outputs placed right BEFORE surviving orig[550]!).
        {
            constexpr uint32_t E = 550u;
            std::vector<const void*> in_o(K, nullptr);
            std::vector<void*> out_o(K, nullptr);
            // Surviving orig: [E..K) at base + [E..K)*S; outputs at base + [0..E)*S (exact touch: w_max + S == r_min!).
            for (uint32_t i = E; i < K; ++i) in_o[i] = orig[i];
            for (uint32_t i = 0u; i < E; ++i) {
                uint8_t* dst = base + static_cast<size_t>(i) * S;
                std::memset(dst, 0x33, S);
                out_o[i] = dst;
            }
            CHECK(cheetah_test_v2::plan_decode_data(pg.plan, S, in_o.data(), par_c.data(), out_o.data(), ws.ptr, wsb) ==
                  CHEETAH_SUCCESS);
            for (uint32_t i = 0u; i < E; ++i) {
                for (size_t b = 0u; b < S; ++b) {
                    CHECK(static_cast<uint8_t*>(out_o[i])[b] == pattern_byte(i, b, 211u));
                }
            }
            // Exact boundary overlap by 64 B: shift last output out_o[E-1] forward by 64 B into in_o[E]!
            out_o[E - 1u] = base + static_cast<size_t>(E - 1u) * S + 64u;
            verify_reject_zero_mutation(in_o, par_c, out_o, {}, 0u);
            // Restore original data slab bytes for subsequent subtests.
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = base + static_cast<size_t>(i) * S;
                for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(i, b, 211u);
            }
            // Case A2: r_max + S == w_min (outputs start right at base + (K + R)*S, exact touch after par_c[R-1]!).
            for (uint32_t i = 0u; i < E; ++i) {
                out_o[i] = base + static_cast<size_t>(K + R + i) * S;
                std::memset(out_o[i], 0x44, S);
            }
            CHECK(cheetah_test_v2::plan_decode_data(pg.plan, S, in_o.data(), par_c.data(), out_o.data(), ws.ptr, wsb) ==
                  CHEETAH_SUCCESS);
            for (uint32_t i = 0u; i < E; ++i) {
                CHECK(std::memcmp(out_o[i], orig[i], S) == 0);
            }
            // Exact boundary overlap by 64 B into par_c[R-1]: shift out_o[0] back by 64 B!
            out_o[0] = base + static_cast<size_t>(K + R) * S - 64u;
            verify_reject_zero_mutation(in_o, par_c, out_o, {}, 0u);
        }

        // (b) Fast-path B: interleaved monotonic W0 & R0 (ascending AND descending) + duplicate readable aliases
        //     + RECOVER_ALL with interleaved W0 & W1!
        {
            // Interleaved odd/even: erase all even indices (300 erased, > 64), outputs in-place in [0..K)!
            std::vector<const void*> in_o(K, nullptr);
            std::vector<void*> out_o(K, nullptr);
            for (uint32_t i = 0u; i < K; ++i) {
                if ((i & 1u) == 0u) {
                    uint8_t* dst = base + static_cast<size_t>(i) * S;
                    std::memset(dst, 0x77, S);
                    out_o[i] = dst;
                } else {
                    in_o[i] = orig[i];
                }
            }
            // Ascending W0 interleaved with ascending R0 -> MUST succeed!
            CHECK(cheetah_test_v2::plan_decode_data(pg.plan, S, in_o.data(), par_c.data(), out_o.data(), ws.ptr, wsb) ==
                  CHEETAH_SUCCESS);
            for (uint32_t i = 0u; i < K; ++i) {
                if ((i & 1u) == 0u) {
                    for (size_t b = 0u; b < S; ++b) {
                        CHECK(static_cast<uint8_t*>(out_o[i])[b] == pattern_byte(i, b, 211u));
                    }
                }
            }
            // Single 64 B overlap right in the middle of interleaved monotonic W0 & R0 -> MUST reject!
            {
                auto bad_out = out_o;
                bad_out[300u] = base + static_cast<size_t>(300u) * S + 64u;  // overlaps in_o[301]
                verify_reject_zero_mutation(in_o, par_c, bad_out, {}, 0u);
            }
            // Descending W0 interleaved with ascending R0 -> reverse erased slots in-place!
            {
                std::vector<void*> desc_out(K, nullptr);
                for (uint32_t i = 0u; i < K; i += 2u) {
                    const uint32_t rev_slot = (K - 2u) - i;
                    desc_out[i] = base + static_cast<size_t>(rev_slot) * S;
                    std::memset(desc_out[i], 0x22, S);
                }
                CHECK(cheetah_test_v2::plan_decode_data(pg.plan, S, in_o.data(), par_c.data(), desc_out.data(), ws.ptr, wsb) ==
                      CHEETAH_SUCCESS);
                // Check descending W0 vs ascending R0 overlap rejection!
                desc_out[200u] = static_cast<uint8_t*>(desc_out[200u]) + 64u;  // overlaps odd surviving slot
                verify_reject_zero_mutation(in_o, par_c, desc_out, {}, 0u);
                // Restore original data slab
                for (uint32_t i = 0u; i < K; ++i) {
                    uint8_t* p = base + static_cast<size_t>(i) * S;
                    for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(i, b, 211u);
                }
            }
            // RECOVER_ALL with W0 (200 orig) and W1 (200 rec) interleaved on output slab!
            {
                std::vector<const void*> in_o2 = orig;
                std::vector<const void*> in_r2 = par_c;
                std::vector<void*> out_o2(K, nullptr);
                std::vector<void*> out_r2(R, nullptr);
                uint8_t* out_base = base + static_cast<size_t>(K + R) * S;
                for (uint32_t k = 0u; k < 200u; ++k) {
                    in_o2[k] = nullptr;
                    out_o2[k] = out_base + static_cast<size_t>(2u * k) * S;
                    in_r2[k] = nullptr;
                    out_r2[k] = out_base + static_cast<size_t>(2u * k + 1u) * S;
                }
                CHECK(cheetah_test_v2::plan_decode_s(pg.plan, S, in_o2.data(), in_r2.data(),
                                             out_o2.data(), out_r2.data(),
                                             CHEETAH_RECOVER_ALL, ws.ptr, wsb) == CHEETAH_SUCCESS);
                for (uint32_t k = 0u; k < 200u; ++k) {
                    CHECK(std::memcmp(out_o2[k], orig[k], S) == 0);
                    CHECK(std::memcmp(out_r2[k], par_c[k], S) == 0);
                }
                // Overlap W0[100] with W1[100] by 64 B -> MUST reject with 0 WS mutation!
                out_r2[100u] = out_base + static_cast<size_t>(2u * 100u) * S + 64u;
                verify_reject_zero_mutation(in_o2, in_r2, out_o2, out_r2, CHEETAH_RECOVER_ALL);
            }
            // Readable duplicate/alias pointers (monotonic non-decreasing R0: in_o[i] == in_o[i-1])!
            {
                std::vector<const void*> dup_in_o(K, nullptr);
                std::vector<void*> dup_out_o(K, nullptr);
                uint8_t* shared_ro = base + static_cast<size_t>(K + R) * S;
                std::memset(shared_ro, 0x11, S);
                for (uint32_t i = 0u; i < 400u; ++i) {
                    dup_in_o[i] = shared_ro;  // 400 aliased read-only shards (valid!)
                }
                for (uint32_t i = 400u; i < K; ++i) {
                    dup_out_o[i] = base + static_cast<size_t>(K + R + 1u + (i - 400u)) * S;
                }
                // Re-encode with the aliased read-only inputs so decode result is well-defined.
                std::vector<const void*> enc_in(K);
                for (uint32_t i = 0u; i < 400u; ++i) enc_in[i] = shared_ro;
                for (uint32_t i = 400u; i < K; ++i) enc_in[i] = orig[i];
                CHECK(cheetah_plan_encode(pg.plan, S, enc_in.data(), par.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
                CHECK(cheetah_test_v2::plan_decode_data(pg.plan, S, dup_in_o.data(), par_c.data(), dup_out_o.data(),
                                          ws.ptr, wsb) == CHEETAH_SUCCESS);
                for (uint32_t i = 400u; i < K; ++i) {
                    CHECK(std::memcmp(dup_out_o[i], orig[i], S) == 0);
                }
                // Overlap one output with the shared read-only buffer -> MUST reject!
                dup_out_o[400u] = shared_ro + 64u;
                verify_reject_zero_mutation(dup_in_o, par_c, dup_out_o, {}, 0u);
                // Restore parity for original `orig[]`
                CHECK(cheetah_plan_encode(pg.plan, S, orig.data(), par.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
            }
        }

        // (c) Sorted W (W = 550 > 512) vs UNSORTED R with overlapping bounding box!
        {
            // Place 50 surviving orig pointers in shuffled order across [K+R .. K+R+599] interleaved
            // with 550 sorted writable outputs so R0 is unsorted AND bbox(R0) overlaps bbox(W0)!
            std::vector<const void*> enc_in(K);
            std::vector<const void*> in_o(K, nullptr);
            std::vector<void*> out_o(K, nullptr);
            uint8_t* region = base + static_cast<size_t>(K + R) * S;
            // Put surviving indices at i = 0, 12, 24, ..., 588 (50 slots), shuffled in address order!
            std::vector<uint32_t> surv_idx;
            for (uint32_t i = 0u; i < K; ++i) {
                if ((i % 12u) == 0u) surv_idx.push_back(i);
            }
            const size_t ns = surv_idx.size();  // 50 surviving, 550 erased (> 512!)
            for (size_t k = 0u; k < ns; ++k) {
                const uint32_t i = surv_idx[k];
                const uint32_t perm_slot = surv_idx[(k * 17u + 3u) % ns];  // shuffled!
                uint8_t* p = region + static_cast<size_t>(perm_slot) * S;
                for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(i, b, 223u);
                enc_in[i] = p;
                in_o[i] = p;
            }
            for (uint32_t i = 0u; i < K; ++i) {
                if (!in_o[i]) {
                    enc_in[i] = orig[i];
                    out_o[i] = region + static_cast<size_t>(i) * S;  // strictly ascending W0!
                }
            }
            CHECK(cheetah_plan_encode(pg.plan, S, enc_in.data(), par.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
            CHECK(cheetah_test_v2::plan_decode_data(pg.plan, S, in_o.data(), par_c.data(), out_o.data(), ws.ptr, wsb) ==
                  CHEETAH_SUCCESS);
            for (uint32_t i = 0u; i < K; ++i) {
                if (!in_o[i]) CHECK(std::memcmp(out_o[i], orig[i], S) == 0);
            }
            // Shift output index 587 (erased slot #538 -> strictly in chunk 1 past 512!) by +64 B
            // into surviving slot 588 while KEEPING W0 strictly ascending so this genuinely exercises
            // chunk 1 of `sorted_writable_vs_unsorted_readable_disjoint` (not the unsorted fallback)!
            out_o[587u] = region + static_cast<size_t>(587u) * S + 64u;
            verify_reject_zero_mutation(in_o, par_c, out_o, {}, 0u);
            CHECK(cheetah_plan_encode(pg.plan, S, orig.data(), par.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
        }

        // (d) Cold unsorted fallback with W = 600 > 512 (crosses kChunk = 512 boundary!):
        {
            std::vector<const void*> all_erased(K, nullptr);
            std::vector<void*> out_unsorted(K, nullptr);
            uint8_t* out_base = base + static_cast<size_t>(K + R) * S;
            // Bijective permutation of [0..599] (gcd(137, 600) == 1) -> genuinely unsorted W = 600!
            for (uint32_t i = 0u; i < K; ++i) {
                const uint32_t perm = (i * 137u + 19u) % K;
                out_unsorted[i] = out_base + static_cast<size_t>(perm) * S;
                std::memset(out_unsorted[i], 0x66, S);
            }
            CHECK(cheetah_test_v2::plan_decode_data(pg.plan, S, all_erased.data(), par_c.data(), out_unsorted.data(),
                                      ws.ptr, wsb) == CHEETAH_SUCCESS);
            for (uint32_t i = 0u; i < K; ++i) {
                CHECK(std::memcmp(out_unsorted[i], orig[i], S) == 0);
            }
            // Intra-chunk overlap (both inside chunk 0: idx 10 & idx 50).
            {
                auto bad = out_unsorted;
                bad[50u] = static_cast<uint8_t*>(bad[10u]) + 64u;
                verify_reject_zero_mutation(all_erased, par_c, bad, {}, 0u);
            }
            // Cross-chunk overlap (idx 10 in chunk 0 vs idx 550 in chunk 1!).
            {
                auto bad = out_unsorted;
                bad[550u] = static_cast<uint8_t*>(bad[10u]) + 64u;
                verify_reject_zero_mutation(all_erased, par_c, bad, {}, 0u);
            }
            // Chunk-1 writable vs surviving recovery shard overlap (idx 560 overlaps par_c[77]!).
            {
                auto bad = out_unsorted;
                bad[560u] = static_cast<uint8_t*>(par[77u]) + 64u;
                verify_reject_zero_mutation(all_erased, par_c, bad, {}, 0u);
            }
        }

        // (e) P1-2 SmtPackedByCcd exact logical slot-0 preservation: when caller's exact CPU is
        //     already at assigned_cpus_[0] AND its SMT sibling is at assigned_cpus_[1], init_pool
        //     must NOT swap slot 0 with slot 1 (which would pin Worker 1 onto the caller's CPU!).
        {
            const HardwareTopology live_topo = discover_topology();
            const int cur_cpu = current_cpu_id();
            int sibling_cpu = -1;
            int other_cpu = -1;
            for (const auto& core : live_topo.cores) {
                if (core.primary_cpu == cur_cpu && core.smt_sibling_cpu >= 0) {
                    sibling_cpu = core.smt_sibling_cpu;
                } else if (core.smt_sibling_cpu == cur_cpu && core.primary_cpu >= 0) {
                    sibling_cpu = core.primary_cpu;
                } else if (other_cpu < 0 && core.primary_cpu >= 0 && core.primary_cpu != cur_cpu) {
                    other_cpu = core.primary_cpu;
                }
            }
            if (cur_cpu >= 0 && sibling_cpu >= 0) {
                std::vector<int> smt_cpus = {cur_cpu, sibling_cpu};
                if (other_cpu >= 0) smt_cpus.push_back(other_cpu);
                PinnedThreadPool smt_pool(smt_cpus, &live_topo, /*pin_caller_thread=*/false);
                if (current_cpu_id() == cur_cpu) {
                    CHECK(smt_pool.assigned_cpus()[0] == cur_cpu);
                    CHECK(smt_pool.assigned_cpus()[1] == sibling_cpu);
                }
                std::atomic<uint32_t> ran{0u};
                CHECK(smt_pool.dispatch_all([&](const ThreadContext&) noexcept {
                    ran.fetch_add(1u, std::memory_order_relaxed);
                }));
                CHECK(ran.load(std::memory_order_acquire) == static_cast<uint32_t>(smt_cpus.size()));
            }
        }
    }
}


#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

} // namespace

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
namespace cheetah_core {
struct Regime0TestAccess {
    static void denormalize_gf8(Regime0DirectGF256& c) {
        const uint32_t K = c.cfg_.K;
        const uint32_t M = c.cfg_.M;
        for (uint32_t j = 0u; j < K; ++j) {
            c.parity_mat_[j] = gf256_mul(c.parity_mat_[j], uint8_t{0x03u});
        }
        for (uint32_t r = 0u; r < M; ++r) {
            c.parity_mat_[static_cast<size_t>(r) * K] =
                gf256_mul(c.parity_mat_[static_cast<size_t>(r) * K], uint8_t{0x05u});
        }
        if (c.has_col_parity_mat_) {
            for (uint32_t j = 0u; j < K; ++j) {
                for (uint32_t r = 0u; r < M; ++r) {
                    c.col_parity_mat_[static_cast<size_t>(j) * M + r] =
                        c.parity_mat_[static_cast<size_t>(r) * K + j];
                }
            }
        }
        c.row0_ones_ = false;
        c.col0_ones_ = false;
        c.is_norm_cauchy_ = false;
    }

    static void denormalize_gf16(Regime0DirectGF65536& c) {
        const uint32_t K = c.cfg_.K;
        const uint32_t M = c.cfg_.M;
        for (uint32_t j = 0u; j < K; ++j) {
            c.parity_mat_[j] = tower_mul(c.parity_mat_[j], uint16_t{0x0103u}, c.alpha_);
        }
        for (uint32_t r = 0u; r < M; ++r) {
            c.parity_mat_[static_cast<size_t>(r) * K] =
                tower_mul(c.parity_mat_[static_cast<size_t>(r) * K], uint16_t{0x0205u}, c.alpha_);
        }
        c.row0_ones_ = false;
        c.col0_ones_ = false;
        c.is_norm_cauchy_ = false;
    }
};
} // namespace cheetah_core
#endif

namespace {

void test_v111_hardening_regressions() {
    std::printf("[15/15] v1.1.1 hardening regressions ([P0-CH-1], F2 fork, P2-F1/F2 R>1024, P2-F10)...\n");
    using namespace cheetah_core;

    // 1. [P0-CH-1]: Small-R (R=1..4) small-S LCH & Direct locate/correct (Mode-1 1T & Mode-2 2T)
    {
        struct SmallCase {
            uint32_t K;
            uint32_t R;
            CheetahEngine eng;
        };
        const SmallCase scases[] = {
            {1u, 2u, CHEETAH_ENGINE_GF256_LCH},
            {1u, 1u, CHEETAH_ENGINE_GF256_LCH},
            {4u, 2u, CHEETAH_ENGINE_GF256_LCH},
            {15u, 3u, CHEETAH_ENGINE_GF256_LCH},
            {12u, 4u, CHEETAH_ENGINE_GF256_LCH},
            {4u, 2u, CHEETAH_ENGINE_PHILCH16},
            {260u, 2u, CHEETAH_ENGINE_PHILCH16},
            {260u, 4u, CHEETAH_ENGINE_PHILCH16},
            {65537u, 2u, CHEETAH_ENGINE_PHILCH32},
            {4u, 2u, CHEETAH_ENGINE_DIRECT},
            {10u, 4u, CHEETAH_ENGINE_DIRECT},
        };
        for (const auto& sc : scases) {
            for (uint32_t nt : {1u, 2u}) {
                if (sc.K > 1000u && nt == 2u) continue;
                CheetahOptions opts = cheetah_options_default();
                opts.engine = sc.eng;
                opts.num_threads = nt;
                PlanGuard pg;
                CHECK(cheetah_test_v2::plan_create_s(sc.K, sc.R, 64u, &opts, &pg.plan) == CHEETAH_SUCCESS);
                const size_t gran = cheetah_plan_granularity(pg.plan);
                const size_t s_list[] = {gran, 2u * gran, 63u * gran, 64u, 65u * gran, 8192u};
                for (size_t S : s_list) {
                    if (sc.K > 1000u && S != gran) continue;
                    size_t ews = 0u;
                    CHECK(cheetah_test_v2::try_ws_bytes(pg.plan, S, ews));
                    size_t cws = 0u;
                    CHECK(cheetah_test_v2::try_cor_ws_bytes(pg.plan, S, cws));
                    AlignedMemGuard ws(std::max<size_t>({ews, cws, 64u}));
                    std::vector<uint8_t> d_slab(static_cast<size_t>(sc.K) * S);
                    std::vector<uint8_t> p_slab(static_cast<size_t>(sc.R) * S);
                    std::vector<const void*> d_c(sc.K), p_c(sc.R);
                    std::vector<void*> d_m(sc.K), p_m(sc.R);
                    for (uint32_t i = 0u; i < sc.K; ++i) {
                        uint8_t* p = d_slab.data() + static_cast<size_t>(i) * S;
                        for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(i, b, 0x8525u);
                        d_c[i] = p;
                        d_m[i] = p;
                    }
                    for (uint32_t r = 0u; r < sc.R; ++r) {
                        uint8_t* p = p_slab.data() + static_cast<size_t>(r) * S;
                        p_c[r] = p;
                        p_m[r] = p;
                    }
                    CHECK(cheetah_plan_encode(pg.plan, S, d_c.data(), p_m.data(), ws.ptr, ews) ==
                          CHEETAH_SUCCESS);
                    size_t vws = 0u;
                    CHECK(cheetah_test_v2::try_ver_ws_bytes(pg.plan, S, vws));
                    AlignedMemGuard ws_ver(std::max<size_t>(vws, 64u));
                    CHECK(cheetah_test_v2::plan_verify_s(pg.plan, S, d_c.data(), p_c.data(),
                                              vws > 0u ? ws_ver.ptr : nullptr, vws) == CHEETAH_SUCCESS);

                    uint32_t err_idx[4] = {};
                    CheetahErrorReport rep{};
                    rep.max_locations = 4u;
                    rep.error_indices = err_idx;
                    CHECK(cheetah_test_v2::plan_locate_s(pg.plan, S, d_c.data(), p_c.data(), &rep, ws.ptr, cws) ==
                          CHEETAH_SUCCESS);
                    CHECK(rep.num_errors == 0u && rep.num_erasures == 0u);

                    const std::vector<uint8_t> orig0(d_slab.data(), d_slab.data() + S);
                    d_slab[0] ^= 0x5Au;
                    if (sc.R >= 2u) {
                        CHECK(cheetah_test_v2::plan_locate_s(pg.plan, S, d_c.data(), p_c.data(), &rep, ws.ptr, cws) ==
                              CHEETAH_SUCCESS);
                        CHECK(rep.num_errors == 1u && err_idx[0] == 0u);
                        CHECK(cheetah_test_v2::plan_correct_s(pg.plan, S, d_m.data(), p_m.data(),
                                                   d_m.data(), p_m.data(), CHEETAH_CORRECT_ALL,
                                                   &rep, ws.ptr, cws) == CHEETAH_SUCCESS);
                        CHECK(std::memcmp(d_slab.data(), orig0.data(), S) == 0);
                    } else {
                        CHECK(cheetah_test_v2::plan_locate_s(pg.plan, S, d_c.data(), p_c.data(), &rep, ws.ptr, cws) ==
                              CHEETAH_UNCORRECTABLE);
                        CHECK(cheetah_test_v2::plan_correct_s(pg.plan, S, d_m.data(), p_m.data(),
                                                   d_m.data(), p_m.data(), CHEETAH_CORRECT_ALL,
                                                   &rep, ws.ptr, cws) == CHEETAH_UNCORRECTABLE);
                        CHECK((d_slab[0] ^ 0x5Au) == orig0[0]);
                    }
                }
            }
        }
    }

    // 2. P2-F1 + P2-F2: R = 1030 (> 1024 stack threshold) untouched 0xA5 workspace + duplicate check
    {
        const uint32_t K = 4u, R = 1030u;
        const size_t S = 64u;
        PlanGuard pg;
        CHECK(cheetah_test_v2::plan_create_s(K, R, S, nullptr, &pg.plan) == CHEETAH_SUCCESS);
        size_t uws = 0u;
        CHECK(cheetah_test_v2::try_upd_ws_bytes(pg.plan, S, 1u, uws));
        CHECK(uws > 0u);
        AlignedMemGuard ws(uws);
        std::memset(ws.ptr, 0xA5, uws);

        std::vector<uint8_t> delta(S, 0x3Cu);
        std::vector<uint8_t> par_slab(static_cast<size_t>(R) * S, 0u);
        std::vector<void*> par_ptrs(R);
        for (uint32_t r = 0u; r < R; ++r) {
            par_ptrs[r] = par_slab.data() + static_cast<size_t>(R - 1u - r) * S;
        }
        // Make par_ptrs genuinely non-monotone (neither ascending nor descending).
        std::swap(par_ptrs[1u], par_ptrs[500u]);
        auto check_ws_untouched_a5 = [&]() {
            for (size_t b = 0u; b < uws; ++b) {
                if (static_cast<const uint8_t*>(ws.ptr)[b] != 0xA5u) {
                    CHECK(false);
                    break;
                }
            }
        };
        // (a) Input delta aliases workspace
        CHECK(cheetah_test_v2::plan_update_delta_s(pg.plan, S, 0u, ws.ptr, par_ptrs.data(), ws.ptr, uws) ==
              CHEETAH_INVALID_ARGUMENT);
        check_ws_untouched_a5();

        // (b) Duplicate parity pointer at R = 1030 (> 1024): workspace MUST remain 100% 0xA5 (CH-P1-05)
        void* saved_last = par_ptrs[R - 1u];
        par_ptrs[R - 1u] = par_ptrs[17u];
        CHECK(cheetah_test_v2::plan_update_delta_s(pg.plan, S, 0u, delta.data(), par_ptrs.data(), ws.ptr, uws) ==
              CHEETAH_INVALID_ARGUMENT);
        check_ws_untouched_a5();

        // (c) Partial 1-byte parity-parity overlap at R = 1030: workspace MUST remain 100% 0xA5
        par_ptrs[R - 1u] = static_cast<uint8_t*>(par_ptrs[333u]) + (S - 1u);
        CHECK(cheetah_test_v2::plan_update_delta_s(pg.plan, S, 0u, delta.data(), par_ptrs.data(), ws.ptr, uws) ==
              CHEETAH_INVALID_ARGUMENT);
        check_ws_untouched_a5();

        // (d) Input delta overlaps parity[900] at R = 1030: workspace MUST remain 100% 0xA5
        par_ptrs[R - 1u] = saved_last;
        CHECK(cheetah_test_v2::plan_update_delta_s(pg.plan, S, 0u,
                                               static_cast<const uint8_t*>(par_ptrs[900u]) + 7u,
                                               par_ptrs.data(), ws.ptr, uws) ==
              CHEETAH_INVALID_ARGUMENT);
        check_ws_untouched_a5();

        // (e) Valid non-monotone R = 1030 parity update succeeds cleanly
        CHECK(cheetah_test_v2::plan_update_delta_s(pg.plan, S, 0u, delta.data(), par_ptrs.data(), ws.ptr, uws) ==
              CHEETAH_SUCCESS);
    }

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    // 3. P2-F10: Non-normalized Regime0DirectGF256 & Regime0DirectGF65536 (row0_ones_==false, col0_ones_==false)
    {
        Regime0DirectGF256 c8(8u, 5u, 4096u);
        Regime0TestAccess::denormalize_gf8(c8);
        const size_t S = 128u;
        CodecWorkspace ws8 = make_workspace(c8, S, false, false);
        AlignedMemGuard d_slab(5u * S), z_buf(S), p_exp(3u * S), p_got(3u * S);
        std::memset(z_buf.ptr, 0, S);
        for (size_t b = 0u; b < 5u * S; ++b) static_cast<uint8_t*>(d_slab.ptr)[b] = static_cast<uint8_t>(b * 31u + 7u);
        const uint8_t* d_full[5];
        const uint8_t* d_null[5];
        for (uint32_t i = 0u; i < 5u; ++i) {
            d_full[i] = static_cast<const uint8_t*>(d_slab.ptr) + i * S;
            d_null[i] = d_full[i];
        }
        d_full[1] = static_cast<const uint8_t*>(z_buf.ptr);
        d_full[3] = static_cast<const uint8_t*>(z_buf.ptr);
        d_null[1] = nullptr;
        d_null[3] = nullptr;
        uint8_t* pe[3] = {static_cast<uint8_t*>(p_exp.ptr), static_cast<uint8_t*>(p_exp.ptr) + S, static_cast<uint8_t*>(p_exp.ptr) + 2u * S};
        uint8_t* pg[3] = {static_cast<uint8_t*>(p_got.ptr), static_cast<uint8_t*>(p_got.ptr) + S, static_cast<uint8_t*>(p_got.ptr) + 2u * S};
        const void* d_null_vp[5] = {d_null[0], d_null[1], d_null[2], d_null[3], d_null[4]};
        CHECK(c8.encode(d_full, pe, S, ws8, nullptr) == CodecStatus::Ok);
        CHECK(c8.encode_slice_zero_null(d_null_vp, 0u, pg, S, ws8, nullptr) == CodecStatus::Ok);
        CHECK(std::memcmp(p_exp.ptr, p_got.ptr, 3u * S) == 0);

        Regime0DirectGF65536 c16(8u, 5u, kDefaultTowerAlpha, true, 4096u);
        Regime0TestAccess::denormalize_gf16(c16);
        CodecWorkspace ws16 = make_workspace(c16, S, false, false);
        CHECK(c16.encode(d_full, pe, S, ws16, nullptr) == CodecStatus::Ok);
        CHECK(c16.encode_slice_zero_null(d_null_vp, 0u, pg, S, ws16, nullptr) == CodecStatus::Ok);
        CHECK(std::memcmp(p_exp.ptr, p_got.ptr, 3u * S) == 0);
    }
#endif

#if !defined(_WIN32)
    // 4. F2: Multithreaded C++ CheetahPlan + OneShotPlanCache POSIX fork() safety
    {
        CheetahOptions opts = cheetah_options_default();
        opts.num_threads = 4u;
        PlanGuard mt_pg;
        const uint32_t K = 12u, R = 4u;
        const size_t S = 307u;
        CHECK(cheetah_test_v2::plan_create_s(K, R, S, &opts, &mt_pg.plan) == CHEETAH_SUCCESS);
        size_t wsb = 0u;
        CHECK(cheetah_test_v2::try_ws_bytes(mt_pg.plan, S, wsb));
        AlignedMemGuard ws(wsb);
        std::vector<uint8_t> d_slab(K * S), p_ref(R * S);
        std::vector<const void*> d_c(K);
        std::vector<void*> p_m(R);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* p = d_slab.data() + i * S;
            for (size_t b = 0u; b < S; ++b) p[b] = pattern_byte(i, b, 0xF02Cu);
            d_c[i] = p;
        }
        for (uint32_t r = 0u; r < R; ++r) p_m[r] = p_ref.data() + r * S;
        CHECK(cheetah_plan_encode(mt_pg.plan, S, d_c.data(), p_m.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
        size_t os_wsb = 0u;
        CHECK(cheetah_test_v2::oneshot_ws_query(K, R, S, nullptr, os_wsb));
        AlignedMemGuard os_ws(os_wsb);
        std::vector<uint8_t> os_par(R * S);
        std::vector<void*> os_pm(R);
        for (uint32_t r = 0u; r < R; ++r) os_pm[r] = os_par.data() + r * S;
        CHECK(cheetah_test_v2::oneshot_encode_s(S, K, R, d_c.data(), os_pm.data(), os_ws.ptr, os_wsb) == CHEETAH_SUCCESS);

        std::fflush(stdout);
        const pid_t pid = ::fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            std::vector<uint8_t> child_p(R * S);
            std::vector<void*> child_pm(R);
            for (uint32_t r = 0u; r < R; ++r) child_pm[r] = child_p.data() + r * S;
            if (cheetah_plan_encode(mt_pg.plan, S, d_c.data(), child_pm.data(), ws.ptr, wsb) != CHEETAH_SUCCESS) _exit(11);
            if (std::memcmp(child_p.data(), p_ref.data(), R * S) != 0) _exit(12);
            if (cheetah_test_v2::oneshot_encode_s(S, K, R, d_c.data(), child_pm.data(), os_ws.ptr, os_wsb) != CHEETAH_SUCCESS) _exit(13);
            if (std::memcmp(child_p.data(), os_par.data(), R * S) != 0) _exit(14);

            CheetahOptions c_opts = cheetah_options_default();
#if defined(__SANITIZE_THREAD__)
            c_opts.num_threads = 1u;  // LLVM TSan forbids pthread_create after multi-threaded fork by default
#elif defined(__has_feature)
# if __has_feature(thread_sanitizer)
            c_opts.num_threads = 1u;
# else
            c_opts.num_threads = 2u;
# endif
#else
            c_opts.num_threads = 2u;
#endif
            CheetahPlan* fresh_plan = nullptr;
            if (cheetah_test_v2::plan_create_s(K, R, S, &c_opts, &fresh_plan) != CHEETAH_SUCCESS) _exit(15);
            if (cheetah_plan_encode(fresh_plan, S, d_c.data(), child_pm.data(), ws.ptr, wsb) != CHEETAH_SUCCESS) _exit(16);
            cheetah_plan_destroy(fresh_plan);
            cheetah_plan_destroy(mt_pg.plan);
            mt_pg.plan = nullptr;
            _exit(0);
        } else if (pid > 0) {
            int wstatus = 0;
            CHECK(::waitpid(pid, &wstatus, 0) == pid);
            CHECK(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
            std::vector<uint8_t> p_after(R * S);
            std::vector<void*> pm_after(R);
            for (uint32_t r = 0u; r < R; ++r) pm_after[r] = p_after.data() + r * S;
            CHECK(cheetah_plan_encode(mt_pg.plan, S, d_c.data(), pm_after.data(), ws.ptr, wsb) == CHEETAH_SUCCESS);
            CHECK(std::memcmp(p_after.data(), p_ref.data(), R * S) == 0);
        }

        // CH-P1-01 / CH-P1-02: Concurrent fork() from multiple threads with a populated OneShotPlanCache
        // (verifies zero global-latch data races under TSan and zero lost-unlock / child deadlocks).
        {
            constexpr int kForkThreads = 2;
            constexpr int kForkRounds = 4;
            for (int round = 0; round < kForkRounds; ++round) {
                std::atomic<int> ready{0};
                std::atomic<bool> go{false};
                std::atomic<int> failures{0};
                std::vector<std::thread> forkers;
                forkers.reserve(kForkThreads);
                for (int t = 0; t < kForkThreads; ++t) {
                    forkers.emplace_back([&, t]() {
                        AlignedMemGuard t_ws(os_wsb);
                        std::vector<uint8_t> t_par(R * S, 0u);
                        void* t_pm[4] = {
                            t_par.data() + 0u * S,
                            t_par.data() + 1u * S,
                            t_par.data() + 2u * S,
                            t_par.data() + 3u * S,
                        };
                        ready.fetch_add(1, std::memory_order_acq_rel);
                        while (!go.load(std::memory_order_acquire)) {
                            std::this_thread::yield();
                        }
                        const pid_t cpid = ::fork();
                        if (cpid < 0) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        if (cpid == 0) {
                            if (cheetah_test_v2::oneshot_encode_s(S, K, R, d_c.data(), t_pm, t_ws.ptr, os_wsb) != CHEETAH_SUCCESS) {
                                _exit(21 + t);
                            }
                            if (std::memcmp(t_par.data(), os_par.data(), R * S) != 0) {
                                _exit(31 + t);
                            }
                            _exit(0);
                        }
                        int st = 0;
                        if (::waitpid(cpid, &st, 0) != cpid || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                            return;
                        }
                        if (cheetah_test_v2::oneshot_encode_s(S, K, R, d_c.data(), t_pm, t_ws.ptr, os_wsb) != CHEETAH_SUCCESS ||
                            std::memcmp(t_par.data(), os_par.data(), R * S) != 0) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    });
                }
                while (ready.load(std::memory_order_acquire) < kForkThreads) {
                    std::this_thread::yield();
                }
                go.store(true, std::memory_order_release);
                for (auto& th : forkers) th.join();
                CHECK(failures.load(std::memory_order_relaxed) == 0);
            }
        }
    }
#endif

    // CH-P1-02 / CH-R4-P1-01: Bounded regression test for fork-tracking registration timeout
    // (abandoned same-(PID, epoch) claim across PID reuse) and PinnedThreadPool 1T fallback.
    {
        const uint32_t pid = cheetah_core::current_process_id();
        const uint64_t epoch = cheetah_core::current_fork_epoch();
        const uint64_t my_claim =
            (static_cast<uint64_t>(pid) << 32u) | ((epoch & 0x3FFFFFFFull) << 2u) | 1ull;

        // 1. Abandoned same-(pid, epoch) claim must time out within bounded deadline without mutating state.
        std::atomic<uint64_t> stuck_state{my_claim};
        int reg_calls = 0;
        auto dummy_reg = [](void* u) noexcept -> int {
            ++(*static_cast<int*>(u));
            return 0;
        };
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok_stuck = cheetah_core::detail::ensure_fork_tracking_registered_with_state(
            stuck_state, pid, epoch, dummy_reg, &reg_calls, /*wait_limit_ms=*/20u);
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
        CHECK(!ok_stuck);
        CHECK(reg_calls == 0);
        CHECK(stuck_state.load(std::memory_order_acquire) == my_claim);
        CHECK(elapsed_ms >= 15 && elapsed_ms < 2000);

        // 2. Foreign-PID claim must be taken over immediately and transition to registered (2).
        const uint64_t foreign_claim =
            (static_cast<uint64_t>(pid ^ 1u) << 32u) | ((epoch & 0x3FFFFFFFull) << 2u) | 1ull;
        std::atomic<uint64_t> foreign_state{foreign_claim};
        int foreign_calls = 0;
        CHECK(cheetah_core::detail::ensure_fork_tracking_registered_with_state(
            foreign_state, pid, epoch, dummy_reg, &foreign_calls, /*wait_limit_ms=*/20u));
        CHECK(foreign_calls == 1);
        CHECK(foreign_state.load(std::memory_order_acquire) == 2ull);

        // 3. PinnedThreadPool creation under registration timeout must degrade cleanly to 1T (0 workers).
        struct TimeoutTrackerCtx {
            std::atomic<uint64_t>* state;
            uint32_t pid;
            uint64_t epoch;
            int calls = 0;
        };
        TimeoutTrackerCtx tctx{&stuck_state, pid, epoch, 0};
        auto timeout_tracker = [](void* raw) noexcept -> bool {
            auto* c = static_cast<TimeoutTrackerCtx*>(raw);
            ++c->calls;
            auto noop_reg = [](void*) noexcept -> int { return 0; };
            return cheetah_core::detail::ensure_fork_tracking_registered_with_state(
                *c->state, c->pid, c->epoch, noop_reg, nullptr, /*wait_limit_ms=*/20u);
        };
        cheetah_core::HardwareTopology fake_topo;
        fake_topo.num_logical_cpus = 2;
        fake_topo.num_physical_cores = 2;
        fake_topo.num_ccds = 1;
        cheetah_core::PhysicalCoreInfo c0;
        c0.physical_core_id = 0; c0.ccd_id = 0; c0.primary_cpu = 0;
        cheetah_core::PhysicalCoreInfo c1;
        c1.physical_core_id = 1; c1.ccd_id = 0; c1.primary_cpu = 1;
        fake_topo.cores = {c0, c1};
        cheetah_core::CcdDomain dom;
        dom.ccd_id = 0; dom.primary_cpus = {0, 1}; dom.all_cpus = {0, 1};
        fake_topo.ccds = {dom};

        for (bool pin_caller : {false, true}) {
            const auto pt0 = std::chrono::steady_clock::now();
            auto degraded = cheetah_core::detail::make_pinned_thread_pool_with_fork_tracker(
                {0, 1}, fake_topo, pin_caller, timeout_tracker, &tctx);
            const auto pelapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - pt0).count();
            CHECK(degraded != nullptr);
            CHECK(pelapsed_ms < 2000);
            CHECK(degraded->num_threads() == 1u);
            CHECK(degraded->assigned_cpus().size() == 1u);
            if (pin_caller) {
                CHECK(!degraded->pinning_ok());
            }
            uint32_t ran = 0u;
            CHECK(degraded->dispatch_all([&](const cheetah_core::ThreadContext& ctx) noexcept {
                CHECK_KEEP_GOING(ctx.global_tid == 0u);
                CHECK_KEEP_GOING(ctx.num_threads == 1u);
                ++ran;
            }));
            CHECK(ran == 1u);
            uint32_t ran_sub = 0u;
            CHECK(degraded->dispatch_subset(2u, [&](uint32_t rank, uint32_t count, const cheetah_core::ThreadContext& ctx) noexcept {
                CHECK_KEEP_GOING(rank == 0u);
                CHECK_KEEP_GOING(count == 1u);
                CHECK_KEEP_GOING(ctx.global_tid == 0u);
                CHECK_KEEP_GOING(ctx.num_threads == 1u);
                ++ran_sub;
            }));
            CHECK(ran_sub == 1u);
        }
        CHECK(tctx.calls == 2);

        // 4. CH-R6-P1-01: rearm_wipe_marker() handles 0u->2u->epoch++->1u, concurrent 2u->1u wait,
        //    and bounded timeout on stuck 2u without hanging.
        {
            const uint64_t ep_before = cheetah_core::current_fork_epoch();
            std::atomic<uint32_t> m_wiped{cheetah_core::detail::kWipeMarkerWiped};
            CHECK(cheetah_core::detail::rearm_wipe_marker(&m_wiped, 20u));
            CHECK(m_wiped.load(std::memory_order_acquire) == cheetah_core::detail::kWipeMarkerArmed);
            CHECK(cheetah_core::current_fork_epoch() >= ep_before + 1ull);

            std::atomic<uint32_t> m_rearming{cheetah_core::detail::kWipeMarkerRearming};
            std::thread releaser([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                m_rearming.store(cheetah_core::detail::kWipeMarkerArmed, std::memory_order_release);
            });
            const bool ok_wait = cheetah_core::detail::rearm_wipe_marker(&m_rearming, 500u);
            releaser.join();
            CHECK(ok_wait);
            CHECK(m_rearming.load(std::memory_order_acquire) == cheetah_core::detail::kWipeMarkerArmed);

            std::atomic<uint32_t> m_stuck{cheetah_core::detail::kWipeMarkerRearming};
            const auto st0 = std::chrono::steady_clock::now();
            const bool ok_stuck_m = cheetah_core::detail::rearm_wipe_marker(&m_stuck, 20u);
            const auto st_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - st0).count();
            CHECK(!ok_stuck_m);
            CHECK(st_ms >= 15 && st_ms < 2000);
            CHECK(m_stuck.load(std::memory_order_acquire) == cheetah_core::detail::kWipeMarkerRearming);
        }

#if defined(__linux__)
        // 5. CH-R6-P1-01: Spawn a fresh /proc/self/exe subprocess (zero prior Cheetah state) to
        //    reproduce glibc 2.39 first-registration overlapping fork() while a prepare callback holds
        //    fork() open, proving MADV_WIPEONFORK catches the skipped child callback cleanly.
        {
            const pid_t spid = ::fork();
            CHECK(spid >= 0);
            if (spid == 0) {
                char flag[] = "--ch-r6-p1-01-child";
                exec_self_child_flag(flag);
            }
            const auto wd0 = std::chrono::steady_clock::now();
            int wst = 0;
            pid_t got = 0;
            while ((got = ::waitpid(spid, &wst, WNOHANG)) == 0) {
                if (std::chrono::steady_clock::now() - wd0 >= std::chrono::seconds(10)) {
                    (void)::kill(spid, SIGKILL);
                    (void)::waitpid(spid, &wst, 0);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(got == spid);
            CHECK(WIFEXITED(wst) && WEXITSTATUS(wst) == 0);
        }

        // 6. CH-R7-P1-01: Bounded virgin-process regression test for an earlier-registered
        //    application child atfork callback creating a live 2T plan BEFORE cheetah_atfork_child()
        //    runs (verifies zero double-bump, continued child ownership, and clean worker join).
        {
            const pid_t spid = ::fork();
            CHECK(spid >= 0);
            if (spid == 0) {
                char flag[] = "--ch-r7-p1-01-child";
                exec_self_child_flag(flag);
            }
            const auto wd0 = std::chrono::steady_clock::now();
            int wst = 0;
            pid_t got = 0;
            while ((got = ::waitpid(spid, &wst, WNOHANG)) == 0) {
                if (std::chrono::steady_clock::now() - wd0 >= std::chrono::seconds(10)) {
                    (void)::kill(spid, SIGKILL);
                    (void)::waitpid(spid, &wst, 0);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            CHECK(got == spid);
            CHECK(WIFEXITED(wst) && WEXITSTATUS(wst) == 0);
        }
#endif

        // 7. CH-R7-P1-01 (PID-fallback idempotency): sync_fork_epoch_for_pid() advances epoch
        //    at most once per child PID, handles concurrent busy wait, and times out cleanly.
        {
            std::atomic<uint64_t> pid_st{0ull};
            std::atomic<uint64_t> ep{1ull};
            // Initial parent PID 100: transitions 0 -> (100<<1), epoch stays 1.
            CHECK(cheetah_core::detail::sync_fork_epoch_for_pid(pid_st, ep, 100u, 20u));
            CHECK(pid_st.load(std::memory_order_acquire) == (uint64_t{100u} << 1u));
            CHECK(ep.load(std::memory_order_acquire) == 1ull);
            // Earlier child callback in PID 200: bumps epoch once (1 -> 2).
            CHECK(cheetah_core::detail::sync_fork_epoch_for_pid(pid_st, ep, 200u, 20u));
            CHECK(pid_st.load(std::memory_order_acquire) == (uint64_t{200u} << 1u));
            CHECK(ep.load(std::memory_order_acquire) == 2ull);
            // Late cheetah_atfork_child() in PID 200: idempotent NO-OP (epoch stays 2!).
            CHECK(cheetah_core::detail::sync_fork_epoch_for_pid(pid_st, ep, 200u, 20u));
            CHECK(ep.load(std::memory_order_acquire) == 2ull);
            // Concurrent sibling waiting on busy state ((300<<1)|1) -> observes completion & epoch.
            pid_st.store((uint64_t{300u} << 1u) | 1ull, std::memory_order_release);
            std::thread finisher([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                ep.fetch_add(1ull, std::memory_order_seq_cst);
                pid_st.store(uint64_t{300u} << 1u, std::memory_order_release);
            });
            CHECK(cheetah_core::detail::sync_fork_epoch_for_pid(pid_st, ep, 300u, 500u));
            finisher.join();
            CHECK(ep.load(std::memory_order_acquire) == 3ull);
            // Stuck busy state times out cleanly within bounded deadline.
            pid_st.store((uint64_t{400u} << 1u) | 1ull, std::memory_order_release);
            const auto pt0 = std::chrono::steady_clock::now();
            CHECK(!cheetah_core::detail::sync_fork_epoch_for_pid(pid_st, ep, 400u, 20u));
            const auto pms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - pt0).count();
            CHECK(pms >= 15 && pms < 2000);

            // CH-R8-P1-01: Skipped child callback -> untouched intermediate PID 200 -> prepare(200)
            // before second fork -> descendant recycling original ancestor PID 100 MUST advance epoch
            // past original PID 100 (and stay idempotent across earlier child cb + atfork child cb!).
            std::atomic<uint64_t> reuse_pid_st{0ull};
            std::atomic<uint64_t> reuse_ep{1ull};
            // Parent PID 100 registers & creates pool at (pid=100, epoch=1).
            CHECK(cheetah_core::detail::sync_fork_epoch_for_pid(reuse_pid_st, reuse_ep, 100u, 20u));
            const uint64_t orig_parent_ep = reuse_ep.load(std::memory_order_acquire);
            CHECK(orig_parent_ep == 1ull);
            // Overlapping fork -> untouched Child PID 200 (callback skipped; state still 100<<1).
            // Original PID 100 exits; PID 200 calls fork() -> prepare runs in PID 200 BEFORE clone()!
            CHECK(cheetah_core::detail::sync_fork_epoch_for_pid(reuse_pid_st, reuse_ep, 200u, 20u));
            CHECK(reuse_pid_st.load(std::memory_order_acquire) == (uint64_t{200u} << 1u));
            CHECK(reuse_ep.load(std::memory_order_acquire) == 2ull);
            // Descendant receives recycled PID 100: inherits 200<<1 != 100<<1 -> bumps epoch (2->3 != 1)!
            CHECK(cheetah_core::detail::sync_fork_epoch_for_pid(reuse_pid_st, reuse_ep, 100u, 20u));
            CHECK(reuse_pid_st.load(std::memory_order_acquire) == (uint64_t{100u} << 1u));
            CHECK(reuse_ep.load(std::memory_order_acquire) == 3ull);
            CHECK(reuse_ep.load(std::memory_order_acquire) != orig_parent_ep);
            // Second callback in same recycled PID 100 remains idempotent (stays 3).
            CHECK(cheetah_core::detail::sync_fork_epoch_for_pid(reuse_pid_st, reuse_ep, 100u, 20u));
            CHECK(reuse_ep.load(std::memory_order_acquire) == 3ull);

            // CH-R8-P1-01 residual (prepare timeout leaving foreign busy claim 401 before epoch bump):
            // Inherited (owner_pid=100, epoch=1) MUST be rejected by is_pid_fallback_owned() BEFORE
            // child synchronization when pid_st == (200<<1)|1 == 401 (or same-PID busy 201), AND
            // STILL rejected after child sync advances epoch 1 -> 2, while a fresh child pool
            // (owner_pid=100, epoch=2) is accepted once pid_st == 200!
            std::atomic<uint64_t> busy_pid_st{(uint64_t{200u} << 1u) | 1ull};  // 401
            std::atomic<uint64_t> busy_ep{1ull};
            const auto b_t0 = std::chrono::steady_clock::now();
            CHECK(!cheetah_core::detail::sync_fork_epoch_for_pid(busy_pid_st, busy_ep, 200u, 20u));
            const auto b_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - b_t0).count();
            CHECK(b_ms >= 15 && b_ms < 2000);
            CHECK(busy_pid_st.load(std::memory_order_acquire) == 401ull);
            CHECK(busy_ep.load(std::memory_order_acquire) == 1ull);
            // Before child sync in recycled PID 100: foreign busy state 401 rejected immediately!
            CHECK(!cheetah_core::detail::is_pid_fallback_owned(
                100u, 1ull, 100u, busy_pid_st.load(std::memory_order_acquire),
                busy_ep.load(std::memory_order_acquire)));
            // Same-PID incomplete busy state 201 also rejected immediately!
            CHECK(!cheetah_core::detail::is_pid_fallback_owned(100u, 1ull, 100u, 201ull, 1ull));
            // Child sync recovers foreign busy 401 -> 200 and bumps epoch 1 -> 2!
            CHECK(cheetah_core::detail::sync_fork_epoch_for_pid(busy_pid_st, busy_ep, 100u, 20u));
            CHECK(busy_pid_st.load(std::memory_order_acquire) == 200ull);
            CHECK(busy_ep.load(std::memory_order_acquire) == 2ull);
            // Inherited (100, 1) still rejected; fresh child-owned (100, 2) accepted!
            CHECK(!cheetah_core::detail::is_pid_fallback_owned(100u, 1ull, 100u, 200ull, 2ull));
            CHECK(cheetah_core::detail::is_pid_fallback_owned(100u, 2ull, 100u, 200ull, 2ull));
        }
    }
}

#if defined(__linux__)
std::atomic<bool> g_r6_prep_active{false};
std::atomic<bool> g_r6_prep_entered{false};
std::atomic<bool> g_r6_prep_release{false};

void r6_blocking_prepare_cb() {
    if (!g_r6_prep_active.load(std::memory_order_acquire)) {
        return;
    }
    g_r6_prep_entered.store(true, std::memory_order_release);
    const auto t0 = std::chrono::steady_clock::now();
    while (!g_r6_prep_release.load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() - t0 >= std::chrono::seconds(3)) {
            break;
        }
        std::this_thread::yield();
    }
}

int run_ch_r6_p1_01_overlapping_fork_child() {
    // Runs in a virgin process BEFORE CHEETAH_SUCCESS so Cheetah has NOT registered pthread_atfork yet.
    if (::pthread_atfork(&r6_blocking_prepare_cb, nullptr, nullptr) != 0) {
        return 11;
    }

    constexpr uint32_t K = 16u;
    constexpr uint32_t R = 4u;
    constexpr size_t S = 65536u;
    std::vector<uint8_t> orig_slab(K * S);
    for (size_t i = 0; i < orig_slab.size(); ++i) {
        orig_slab[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }
    std::vector<const void*> orig_c(K);
    for (uint32_t i = 0; i < K; ++i) orig_c[i] = orig_slab.data() + i * S;

    std::vector<uint8_t> par_ref(R * S, 0u);
    std::vector<uint8_t> os_par_ref(R * S, 0u);
    std::atomic<CheetahPlan*> shared_plan{nullptr};
    std::atomic<size_t> shared_wsb{0u};
    std::atomic<size_t> shared_os_wsb{0u};
    std::atomic<int> worker_err{0};
    std::atomic<bool> fork_done{false};

    g_r6_prep_active.store(true, std::memory_order_release);
    std::thread registrar([&]() {
        const auto t0 = std::chrono::steady_clock::now();
        while (!g_r6_prep_entered.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() - t0 >= std::chrono::seconds(3)) {
                worker_err.store(12, std::memory_order_release);
                g_r6_prep_release.store(true, std::memory_order_release);
                return;
            }
            std::this_thread::yield();
        }
        // Main thread is now paused inside glibc fork() prepare callback! Perform Cheetah's VERY
        // FIRST initialization, 2T pool creation, and OneShotPlanCache population right here.
        if (cheetah_detected_isa() == CHEETAH_ISA_AUTO) {
            worker_err.store(13, std::memory_order_release);
            g_r6_prep_release.store(true, std::memory_order_release);
            return;
        }
        CheetahOptions opts = cheetah_options_default();
        opts.num_threads = 2u;
        CheetahPlan* plan = nullptr;
        if (cheetah_test_v2::plan_create_s(K, R, S, &opts, &plan) != CHEETAH_SUCCESS || !plan) {
            worker_err.store(14, std::memory_order_release);
            g_r6_prep_release.store(true, std::memory_order_release);
            return;
        }
        if (cheetah_core::discover_topology().num_logical_cpus >= 2 &&
            cheetah_plan_num_threads(plan) != 2u) {
            cheetah_plan_destroy(plan);
            worker_err.store(32, std::memory_order_release);
            g_r6_prep_release.store(true, std::memory_order_release);
            return;
        }
        size_t wsb = 0u;
        const bool ws_q_ok = cheetah_test_v2::try_scratch_bytes(
            plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, wsb);
        void* ws = (wsb > 0u) ? cheetah_alloc_aligned(wsb) : nullptr;
        std::vector<void*> par_m(R);
        for (uint32_t r = 0; r < R; ++r) par_m[r] = par_ref.data() + r * S;
        if (!ws_q_ok || (wsb > 0u && !ws) ||
            cheetah_plan_encode(plan, S, orig_c.data(), par_m.data(), ws, wsb) != CHEETAH_SUCCESS) {
            cheetah_free_aligned(ws);
            cheetah_plan_destroy(plan);
            worker_err.store(15, std::memory_order_release);
            g_r6_prep_release.store(true, std::memory_order_release);
            return;
        }
        cheetah_free_aligned(ws);

        size_t oswsb = 0u;
        const bool os_q_ok = cheetah_test_v2::oneshot_ws_query(K, R, S, nullptr, oswsb);
        void* osws = (oswsb > 0u) ? cheetah_alloc_aligned(oswsb) : nullptr;
        std::vector<void*> os_par_m(R);
        for (uint32_t r = 0; r < R; ++r) os_par_m[r] = os_par_ref.data() + r * S;
        if (!os_q_ok || (oswsb > 0u && !osws) ||
            cheetah_test_v2::oneshot_encode_s(S, K, R, orig_c.data(), os_par_m.data(), osws, oswsb) != CHEETAH_SUCCESS) {
            cheetah_free_aligned(osws);
            cheetah_plan_destroy(plan);
            worker_err.store(16, std::memory_order_release);
            g_r6_prep_release.store(true, std::memory_order_release);
            return;
        }
        cheetah_free_aligned(osws);

        shared_wsb.store(wsb, std::memory_order_release);
        shared_os_wsb.store(oswsb, std::memory_order_release);
        shared_plan.store(plan, std::memory_order_release);
        g_r6_prep_release.store(true, std::memory_order_release);

        const auto t1 = std::chrono::steady_clock::now();
        while (!fork_done.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() - t1 >= std::chrono::seconds(6)) {
                break;
            }
            std::this_thread::yield();
        }
        cheetah_plan_destroy(plan);
    });

    const pid_t cpid = ::fork();
    if (cpid < 0) {
        g_r6_prep_release.store(true, std::memory_order_release);
        fork_done.store(true, std::memory_order_release);
        registrar.join();
        return 17;
    }
    if (cpid == 0) {
        g_r6_prep_active.store(false, std::memory_order_release);
        if (worker_err.load(std::memory_order_acquire) != 0) {
            _exit(20);
        }
        CheetahPlan* inherited = shared_plan.load(std::memory_order_acquire);
        const size_t wsb = shared_wsb.load(std::memory_order_acquire);
        const size_t oswsb = shared_os_wsb.load(std::memory_order_acquire);
        if (!inherited) {
            _exit(21);
        }
        // On Linux 4.14+, MADV_WIPEONFORK must be active and wiped to 0u if glibc skipped
        // cheetah_atfork_child() (or already re-armed with epoch >= 2 if callback ran).
        const auto* wm = cheetah_core::detail::g_wipe_marker.load(std::memory_order_acquire);
        if (wm != nullptr) {
            const uint32_t mval = wm->load(std::memory_order_acquire);
            const uint64_t ep = cheetah_core::current_fork_epoch();
            if (mval == cheetah_core::detail::kWipeMarkerArmed && ep <= 1ull) {
                _exit(22);  // Marker neither wiped nor epoch bumped: fork undetected!
            }
        }
        // 1. Encode on inherited 2T plan BEFORE re-arming (must safely fall back to 1T, no hang).
        void* ws = (wsb > 0u) ? cheetah_alloc_aligned(wsb) : nullptr;
        std::vector<uint8_t> cpar(R * S, 0u);
        std::vector<void*> cpar_m(R);
        for (uint32_t r = 0; r < R; ++r) cpar_m[r] = cpar.data() + r * S;
        if ((wsb > 0u && !ws) || cheetah_plan_encode(inherited, S, orig_c.data(), cpar_m.data(), ws, wsb) != CHEETAH_SUCCESS) {
            _exit(23);
        }
        if (std::memcmp(cpar.data(), par_ref.data(), R * S) != 0) {
            _exit(24);
        }
        // 2. One-shot encode must replace inherited cache cleanly and re-arm marker / bump epoch.
        void* osws = (oswsb > 0u) ? cheetah_alloc_aligned(oswsb) : nullptr;
        std::vector<uint8_t> cospar(R * S, 0u);
        std::vector<void*> cospar_m(R);
        for (uint32_t r = 0; r < R; ++r) cospar_m[r] = cospar.data() + r * S;
        if ((oswsb > 0u && !osws) ||
            cheetah_test_v2::oneshot_encode_s(S, K, R, orig_c.data(), cospar_m.data(), osws, oswsb) != CHEETAH_SUCCESS) {
            _exit(25);
        }
        if (std::memcmp(cospar.data(), os_par_ref.data(), R * S) != 0) {
            _exit(26);
        }
        if (wm != nullptr) {
            if (wm->load(std::memory_order_acquire) != cheetah_core::detail::kWipeMarkerArmed ||
                cheetah_core::current_fork_epoch() < 2ull) {
                _exit(27);
            }
        }
        // 3. Re-encode on inherited 2T plan AFTER marker re-arm: must STILL detect fork via epoch!
        std::fill(cpar.begin(), cpar.end(), 0u);
        if (cheetah_plan_encode(inherited, S, orig_c.data(), cpar_m.data(), ws, wsb) != CHEETAH_SUCCESS ||
            std::memcmp(cpar.data(), par_ref.data(), R * S) != 0) {
            _exit(28);
        }
        // 4. Create & encode with a fresh plan in the child, then destroy both cleanly.
        //    (TSan's default die_after_fork=1 aborts thread creation after a multi-threaded fork,
        //    so use 1T under TSan and 2T under non-TSan GCC/Clang/ASan builds.)
        CheetahOptions opts = cheetah_options_default();
#if defined(__SANITIZE_THREAD__)
        opts.num_threads = 1u;
#elif defined(__has_feature)
# if __has_feature(thread_sanitizer)
        opts.num_threads = 1u;
# else
        opts.num_threads = 2u;
# endif
#else
        opts.num_threads = 2u;
#endif
        CheetahPlan* fresh = nullptr;
        if (cheetah_test_v2::plan_create_s(K, R, S, &opts, &fresh) != CHEETAH_SUCCESS || !fresh) {
            _exit(29);
        }
        size_t fwsb = 0u;
        const bool fws_ok = cheetah_test_v2::try_scratch_bytes(
            fresh, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, fwsb);
        void* fws = (fwsb > 0u) ? cheetah_alloc_aligned(fwsb) : nullptr;
        std::fill(cpar.begin(), cpar.end(), 0u);
        if (!fws_ok || (fwsb > 0u && !fws) ||
            cheetah_plan_encode(fresh, S, orig_c.data(), cpar_m.data(), fws, fwsb) != CHEETAH_SUCCESS ||
            std::memcmp(cpar.data(), par_ref.data(), R * S) != 0 ||
            g_failures.load(std::memory_order_relaxed) != 0) {
            _exit(30);
        }
        cheetah_free_aligned(fws);
        cheetah_plan_destroy(fresh);
        cheetah_free_aligned(osws);
        cheetah_free_aligned(ws);
        cheetah_plan_destroy(inherited);
        _exit(0);
    }

    g_r6_prep_active.store(false, std::memory_order_release);
    const auto wd0 = std::chrono::steady_clock::now();
    int wst = 0;
    pid_t got = 0;
    while ((got = ::waitpid(cpid, &wst, WNOHANG)) == 0) {
        if (std::chrono::steady_clock::now() - wd0 >= std::chrono::seconds(5)) {
            (void)::kill(cpid, SIGKILL);
            (void)::waitpid(cpid, &wst, 0);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    fork_done.store(true, std::memory_order_release);
    registrar.join();
    if (worker_err.load(std::memory_order_acquire) != 0) {
        return worker_err.load(std::memory_order_acquire);
    }
    if (got != cpid || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0) {
        return 31;
    }
    if (g_failures.load(std::memory_order_relaxed) != 0) {
        return 33;
    }
    return 0;
}

std::atomic<bool> g_r7_child_cb_active{false};
std::atomic<CheetahPlan*> g_r7_child_plan{nullptr};
std::atomic<uint64_t> g_r7_child_epoch_in_cb{0ull};
std::atomic<int> g_r7_child_cb_err{0};

void r7_earlier_app_child_cb() {
    if (!g_r7_child_cb_active.load(std::memory_order_acquire)) {
        return;
    }
    // Single-threaded parent forked: runs BEFORE cheetah_atfork_child() (POSIX FIFO child order).
    // Create a live 2T Cheetah plan right inside this earlier child callback!
    constexpr uint32_t K = 16u;
    constexpr uint32_t R = 4u;
    constexpr size_t S = 65536u;
    CheetahOptions opts = cheetah_options_default();
    opts.num_threads = 2u;
    CheetahPlan* plan = nullptr;
    if (cheetah_test_v2::plan_create_s(K, R, S, &opts, &plan) != CHEETAH_SUCCESS || !plan) {
        g_r7_child_cb_err.store(41, std::memory_order_release);
        return;
    }
    if (cheetah_core::discover_topology().num_logical_cpus >= 2 &&
        cheetah_plan_num_threads(plan) != 2u) {
        cheetah_plan_destroy(plan);
        g_r7_child_cb_err.store(42, std::memory_order_release);
        return;
    }
    // Also exercise one-shot workspace query so fork-epoch sync runs even on 1-CPU hosts (R8 P2-01).
    size_t cb_os_ws = 0u;
    if (!cheetah_test_v2::oneshot_ws_query(K, R, S, nullptr, cb_os_ws)) {
        cheetah_plan_destroy(plan);
        g_r7_child_cb_err.store(42, std::memory_order_release);
        return;
    }
    g_r7_child_epoch_in_cb.store(cheetah_core::current_fork_epoch(), std::memory_order_release);
    g_r7_child_plan.store(plan, std::memory_order_release);
}

int run_ch_r7_p1_01_earlier_child_handler_test() {
    // Virgin process BEFORE CHEETAH_SUCCESS: register application child callback BEFORE Cheetah!
    if (::pthread_atfork(nullptr, nullptr, &r7_earlier_app_child_cb) != 0) {
        return 40;
    }
    if (cheetah_detected_isa() == CHEETAH_ISA_AUTO) {
        return 43;
    }
    constexpr uint32_t K = 16u;
    constexpr uint32_t R = 4u;
    constexpr size_t S = 65536u;
    // Register Cheetah's atfork handler via default 1T workspace query (parent stays single-threaded!).
    size_t oswsb = 0u;
    if (!cheetah_test_v2::oneshot_ws_query(K, R, S, nullptr, oswsb)) {
        return 44;
    }
    std::vector<uint8_t> orig_slab(K * S);
    for (size_t i = 0; i < orig_slab.size(); ++i) {
        orig_slab[i] = static_cast<uint8_t>((i * 41u + 7u) & 0xFFu);
    }
    std::vector<const void*> orig_c(K);
    for (uint32_t i = 0; i < K; ++i) orig_c[i] = orig_slab.data() + i * S;
    std::vector<uint8_t> ref_par(R * S, 0u);
    std::vector<void*> ref_par_m(R);
    for (uint32_t r = 0; r < R; ++r) ref_par_m[r] = ref_par.data() + r * S;
    void* osws = (oswsb > 0u) ? cheetah_alloc_aligned(oswsb) : nullptr;
    if ((oswsb > 0u && !osws) ||
        cheetah_test_v2::oneshot_encode_s(S, K, R, orig_c.data(), ref_par_m.data(), osws, oswsb) != CHEETAH_SUCCESS) {
        cheetah_free_aligned(osws);
        return 45;
    }
    cheetah_free_aligned(osws);

    g_r7_child_cb_active.store(true, std::memory_order_release);
    const pid_t cpid = ::fork();
    if (cpid < 0) {
        return 46;
    }
    if (cpid == 0) {
        g_r7_child_cb_active.store(false, std::memory_order_release);
        if (g_r7_child_cb_err.load(std::memory_order_acquire) != 0) {
            _exit(g_r7_child_cb_err.load(std::memory_order_acquire));
        }
        CheetahPlan* plan = g_r7_child_plan.load(std::memory_order_acquire);
        const uint64_t ep_cb = g_r7_child_epoch_in_cb.load(std::memory_order_acquire);
        if (!plan || ep_cb < 2ull) {
            _exit(47);
        }
        // CRITICAL (CH-R7-P1-01): cheetah_atfork_child() ran AFTER r7_earlier_app_child_cb().
        // g_fork_epoch MUST NOT have been double-bumped past ep_cb!
        const uint64_t ep_after = cheetah_core::current_fork_epoch();
        if (ep_after != ep_cb) {
            _exit(48);
        }
        const auto* wm = cheetah_core::detail::g_wipe_marker.load(std::memory_order_acquire);
        if (wm != nullptr && wm->load(std::memory_order_acquire) != cheetah_core::detail::kWipeMarkerArmed) {
            _exit(49);
        }
        // Encode using the live 2T child-owned plan created inside the earlier callback.
        size_t wsb = 0u;
        const bool wsb_ok = cheetah_test_v2::try_scratch_bytes(
            plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, wsb);
        void* ws = (wsb > 0u) ? cheetah_alloc_aligned(wsb) : nullptr;
        std::vector<uint8_t> cpar(R * S, 0u);
        std::vector<void*> cpar_m(R);
        for (uint32_t r = 0; r < R; ++r) cpar_m[r] = cpar.data() + r * S;
        if (!wsb_ok || (wsb > 0u && !ws) ||
            cheetah_plan_encode(plan, S, orig_c.data(), cpar_m.data(), ws, wsb) != CHEETAH_SUCCESS ||
            std::memcmp(cpar.data(), ref_par.data(), R * S) != 0 ||
            g_failures.load(std::memory_order_relaxed) != 0) {
            _exit(50);
        }
        cheetah_free_aligned(ws);
        // Destroying plan MUST cleanly shut down & join its live worker thread (0 UAF under ASan/TSan).
        cheetah_plan_destroy(plan);
        // Full exit (not _exit) would run atexit; _exit(0) after clean destroy matches fork child hygiene.
        _exit(0);
    }

    g_r7_child_cb_active.store(false, std::memory_order_release);
    const auto wd0 = std::chrono::steady_clock::now();
    int wst = 0;
    pid_t got = 0;
    while ((got = ::waitpid(cpid, &wst, WNOHANG)) == 0) {
        if (std::chrono::steady_clock::now() - wd0 >= std::chrono::seconds(5)) {
            (void)::kill(cpid, SIGKILL);
            (void)::waitpid(cpid, &wst, 0);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (got != cpid || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0) {
        return 51;
    }
    if (g_failures.load(std::memory_order_relaxed) != 0) {
        return 52;
    }
    return 0;
}
#endif

// ============================================================================
// 15. ARM64 3-Tier HWCAP Evaluator Matrix & Runtime Page-Size Buffer Tests
// ============================================================================
struct NonTrivialTemplateCopy {
    uint32_t v = 0u;
    NonTrivialTemplateCopy() noexcept = default;
    NonTrivialTemplateCopy(NonTrivialTemplateCopy&) = delete;
    template <typename U>
    NonTrivialTemplateCopy(const U&) noexcept : v(99u) {}
    NonTrivialTemplateCopy& operator=(const NonTrivialTemplateCopy&) noexcept = default;
};

void test_arm64_hwcap_tiers_and_64k_pages() {
    std::printf("[15/15] ARM64 3-tier HWCAP evaluator & runtime page-size allocator...\n");

    // Exhaustive 2048-case synthetic matrix: 256 HWCAP bitmasks x 8 compile-flag tuples.
    for (uint32_t hw = 0u; hw < 256u; ++hw) {
        cheetah_internal::Arm64HwcapFeatures f{};
        f.has_asimd = (hw & 1u) != 0u;
        f.has_sha3  = (hw & 2u) != 0u;
        f.has_sve   = (hw & 4u) != 0u;
        f.has_sve2  = (hw & 8u) != 0u;
        f.has_pmull = (hw & 16u) != 0u;
        f.has_aes = (hw & 32u) != 0u;
        f.has_dotprod = (hw & 64u) != 0u;
        f.has_i8mm = (hw & 128u) != 0u;
        for (uint32_t cf = 0u; cf < 8u; ++cf) {
            const bool c_neon = (cf & 1u) != 0u;
            const bool c_sha3 = (cf & 2u) != 0u;
            const bool c_sve2 = (cf & 4u) != 0u;
            const uint32_t caps =
                cheetah_internal::evaluate_arm64_isa_caps(f, c_neon, c_sha3, c_sve2);
            CHECK((caps & cheetah_internal::kCapScalar) != 0u);
            const bool exp_neon = c_neon && f.has_asimd;
            const bool exp_sha3 = exp_neon && c_sha3 && f.has_sha3;
            const bool exp_sve2 = exp_neon && c_sve2 && f.has_sha3 && f.has_sve && f.has_sve2;
            CHECK(((caps & cheetah_internal::kCapNeon) != 0u) == exp_neon);
            CHECK(((caps & cheetah_internal::kCapArm64Pmull) != 0u) == (exp_neon && f.has_pmull));
            CHECK(((caps & cheetah_internal::kCapArm64Aes) != 0u) == (exp_neon && f.has_aes));
            CHECK(((caps & cheetah_internal::kCapArm64DotProd) != 0u) == (exp_neon && f.has_dotprod));
            CHECK(((caps & cheetah_internal::kCapArm64I8mm) != 0u) == (exp_neon && f.has_i8mm));
            CHECK(((caps & cheetah_internal::kCapArm64Sha3) != 0u) == exp_sha3);
            CHECK(((caps & cheetah_internal::kCapArm64Sve2) != 0u) == exp_sve2);
            const CheetahCpuIsa auto_isa =
                cheetah_internal::resolve_isa_from_caps(CHEETAH_ISA_AUTO, caps);
            const CheetahCpuIsa exp_auto = exp_sve2 ? CHEETAH_ISA_SVE2 : (exp_sha3 ? CHEETAH_ISA_NEON_SHA3 : (exp_neon ? CHEETAH_ISA_NEON : CHEETAH_ISA_SCALAR));
            CHECK(auto_isa == exp_auto);
        }
    }

    // Raspberry Pi 3/4 (Cortex-A53/A72: NEON only), Raspberry Pi 5 (Cortex-A76: PMULL+AES+DotProd, NO SHA3),
    // and Apple Silicon / iPhone (PMULL+AES+DotProd+SHA3+I8MM, NO SVE2) capability gating.
    {
        cheetah_internal::Arm64HwcapFeatures pi4{};
        pi4.has_asimd = true;
        const uint32_t c_pi4 = cheetah_internal::evaluate_arm64_isa_caps(pi4, true, true, true, true);
        CHECK((c_pi4 & cheetah_internal::kCapNeon) != 0u);
        CHECK((c_pi4 & cheetah_internal::kCapArm64Pmull) == 0u);
        CHECK((c_pi4 & cheetah_internal::kCapArm64Sha3) == 0u);
        CHECK((c_pi4 & cheetah_internal::kCapArm64Sve2) == 0u);

        cheetah_internal::Arm64HwcapFeatures pi5{};
        pi5.has_asimd = true;
        pi5.has_pmull = true;
        pi5.has_aes = true;
        pi5.has_dotprod = true;
        const uint32_t c_pi5 = cheetah_internal::evaluate_arm64_isa_caps(pi5, true, true, true, true);
        CHECK((c_pi5 & cheetah_internal::kCapNeon) != 0u);
        CHECK((c_pi5 & cheetah_internal::kCapArm64Pmull) != 0u);
        CHECK((c_pi5 & cheetah_internal::kCapArm64Aes) != 0u);
        CHECK((c_pi5 & cheetah_internal::kCapArm64DotProd) != 0u);
        CHECK((c_pi5 & cheetah_internal::kCapArm64Sha3) == 0u);
        CHECK((cheetah_internal::evaluate_arm64_isa_caps(pi5, true, true, true, false) &
               cheetah_internal::kCapArm64Pmull) == 0u);
        CHECK(cheetah_internal::resolve_isa_from_caps(CHEETAH_ISA_AUTO, c_pi5) == CHEETAH_ISA_NEON);

        cheetah_internal::Arm64HwcapFeatures apple_m{};
        apple_m.has_asimd = true;
        apple_m.has_pmull = true;
        apple_m.has_aes = true;
        apple_m.has_dotprod = true;
        apple_m.has_sha3 = true;
        apple_m.has_i8mm = true;
        const uint32_t c_am = cheetah_internal::evaluate_arm64_isa_caps(apple_m, true, true, true, true);
        CHECK((c_am & cheetah_internal::kCapArm64Pmull) != 0u);
        CHECK((c_am & cheetah_internal::kCapArm64I8mm) != 0u);
        CHECK((c_am & cheetah_internal::kCapArm64Sha3) != 0u);
        CHECK((c_am & cheetah_internal::kCapArm64Sve2) == 0u);
        CHECK(cheetah_internal::resolve_isa_from_caps(CHEETAH_ISA_AUTO, c_am) == CHEETAH_ISA_NEON_SHA3);
    }

    // Verify dynamic page-size prefault + THP-threshold allocator across 4K/64K/2M boundaries.
    size_t host_page = 4096u;
#if defined(__linux__) || defined(__APPLE__)
    const long sc_pg = ::sysconf(_SC_PAGESIZE);
    if (sc_pg > 0) host_page = static_cast<size_t>(sc_pg);
#endif
    const size_t alloc_sizes[] = {
        64u,
        4096u,
        65536u,
        host_page + 64u,
        4u * host_page,
        2u * 1024u * 1024u,
    };
    for (size_t sz : alloc_sizes) {
        auto ab = cheetah_core::allocate_aligned_buffer(sz, /*use_hugepage=*/true,
                                                        /*populate=*/true);
        CHECK(ab.ptr != nullptr);
        CHECK((reinterpret_cast<uintptr_t>(ab.ptr) & 63u) == 0u);
        for (size_t off = 0u; off < sz; off += host_page) {
            ab.ptr[off] = static_cast<uint8_t>((off / host_page) ^ 0x5Au);
        }
        ab.ptr[sz - 1u] = 0xA5u;
        CHECK(ab.ptr[sz - 1u] == 0xA5u);
    }

    // R2-P0-08: SpinBarrier::abort() unblocks waiting participants with false, and reset() re-arms cleanly!
    {
        cheetah_core::SpinBarrier bar(2u);
        std::atomic<bool> entered{false};
        std::atomic<bool> waiter_ok{true};
        std::thread waiter([&]() {
            entered.store(true, std::memory_order_release);
            waiter_ok.store(bar.try_arrive_and_wait(), std::memory_order_release);
        });
        while (!entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        bar.abort();
        waiter.join();
        CHECK(bar.is_aborted());
        CHECK(!waiter_ok.load(std::memory_order_acquire));
        CHECK(!bar.try_arrive_and_wait());
        bar.reset();
        CHECK(!bar.is_aborted());
        std::atomic<bool> w2_ok{false};
        std::thread waiter2([&]() {
            w2_ok.store(bar.try_arrive_and_wait(), std::memory_order_release);
        });
        const bool main_ok = bar.try_arrive_and_wait();
        if (!main_ok) {
            bar.abort();
        }
        waiter2.join();
        CHECK(main_ok);
        CHECK(w2_ok.load(std::memory_order_acquire));
    }

    // R2-P0-09 & R2-P1-05: Direct invalid-codec fail-closed contracts (no vtable on invalid Regime0,
    // out_match = false before !impl_ early return on Regime1 / Regime2B / Regime2B32).
    {
        using namespace cheetah_core;
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        for (uint32_t m_bad : {0u, 1u, 2u, 3u}) {
            const uint32_t k_bad = 4u;
            const uint32_t n_bad = k_bad + m_bad;
            Regime0DirectGF256 bad_r0(n_bad, k_bad, 4096u, {1u});  // custom_eval_points.size() != N
            CHECK(!bad_r0.init_valid());
            uint8_t emask[8]{};
            if (m_bad > 0u) emask[0] = 1u;
            PreparedRepairPlan pplan{};
            CHECK(bad_r0.prepare_repair_plan(emask, DecodeMode::RecoverDataOnly, pplan) ==
                  CodecStatus::InvalidArguments);
            CHECK(!pplan.valid());
            bool match = true;
            CodecWorkspace empty_ws{};
            CHECK(bad_r0.verify_fused(nullptr, nullptr, 64u, empty_ws, match, nullptr) ==
                  CodecStatus::InvalidArguments);
            CHECK(!match);

            Regime0DirectGF65536 bad_r0_16(n_bad, k_bad, 0x2Bu, true, 4096u, {1u});
            CHECK(!bad_r0_16.init_valid());
            PreparedRepairPlan pplan16{};
            CHECK(bad_r0_16.prepare_repair_plan(emask, DecodeMode::RecoverDataOnly, pplan16) ==
                  CodecStatus::InvalidArguments);
            CHECK(!pplan16.valid());
        }

        ScheduleConfig bad_r1_cfg{};
        bad_r1_cfg.N = 300u;  // > 256 -> invalid Regime1GF256LCH
        bad_r1_cfg.K = 200u;
        bad_r1_cfg.M = 100u;
        bad_r1_cfg.family = CodecFamily::Regime1_LCH_GF256;
        bad_r1_cfg.symbol_bits = 8u;
        Regime1GF256LCH bad_r1(bad_r1_cfg);
        CHECK(!bad_r1.init_valid());
        {
            bool match = true;
            CodecWorkspace empty_ws{};
            CHECK(bad_r1.verify_fused(nullptr, nullptr, 64u, empty_ws, match, nullptr) ==
                  CodecStatus::InvalidArguments);
            CHECK(!match);
            (void)bad_r1.workspace_bytes(64u);
            PreparedRepairPlan pp{};
            uint8_t em[300]{};
            CHECK(bad_r1.prepare_repair_plan(em, DecodeMode::RecoverDataOnly, pp) ==
                  CodecStatus::InvalidArguments);
        }

        ScheduleConfig bad_r2_cfg{};
        bad_r2_cfg.N = 70000u;  // > 65536 -> invalid Regime2BTowerLCH
        bad_r2_cfg.K = 65536u;
        bad_r2_cfg.M = 4464u;
        bad_r2_cfg.family = CodecFamily::Regime2B_TowerLCH;
        bad_r2_cfg.symbol_bits = 16u;
        Regime2BTowerLCH bad_r2(bad_r2_cfg);
        CHECK(!bad_r2.init_valid());
        {
            bool match = true;
            CodecWorkspace empty_ws{};
            CHECK(bad_r2.verify_fused(nullptr, nullptr, 64u, empty_ws, match, nullptr) ==
                  CodecStatus::InvalidArguments);
            CHECK(!match);
            (void)bad_r2.workspace_bytes(64u);
        }
#endif
        ScheduleConfig bad_r32_cfg{};
        bad_r32_cfg.N = 10u;
        bad_r32_cfg.K = 0u;  // K == 0 -> invalid Regime2BTowerLCH32
        bad_r32_cfg.M = 10u;
        bad_r32_cfg.family = CodecFamily::Regime2B_TowerLCH;
        bad_r32_cfg.symbol_bits = 32u;
        Regime2BTowerLCH32 bad_r32(bad_r32_cfg, nullptr);
        CHECK(!bad_r32.init_valid());
        {
            bool match = true;
            CodecWorkspace empty_ws{};
            CHECK(bad_r32.verify_fused(nullptr, nullptr, 64u, empty_ws, match, nullptr) ==
                  CodecStatus::InvalidArguments);
            CHECK(!match);
            (void)bad_r32.workspace_bytes(64u);
        }
    }

    // R3-P0-03: NothrowVec self-aliasing try_push_back & overlapping copy_from_span safety!
    {
        using cheetah_core::NothrowVec;
        NothrowVec<uint32_t> nv;
        CHECK(nv.try_reserve(2u));
        CHECK(nv.try_push_back(0x11223344u));
        CHECK(nv.try_push_back(0x55667788u));
        CHECK(nv.size() == nv.capacity());
        // Reallocating self-push of nv[0] when size == capacity!
        CHECK(nv.try_push_back(nv[0]));
        CHECK(nv.size() == 3u && nv[0] == 0x11223344u && nv[1] == 0x55667788u && nv[2] == 0x11223344u);
        // In-place overlapping self-slice copy_from_span (memmove path when len <= cap)
        CHECK(nv.copy_from_span(nv.span().subspan(1u, 2u)));
        CHECK(nv.size() == 2u && nv[0] == 0x55667788u && nv[1] == 0x11223344u);
        CHECK(nv.copy_from_span(nv.span()));
        CHECK(nv.size() == 2u && nv[0] == 0x55667788u && nv[1] == 0x11223344u);
        // Explicit trivial copy constructor support + non-trivially-copy-constructible rejection!
        struct ExplicitTrivialCopy {
            uint32_t v = 7u;
            ExplicitTrivialCopy() noexcept = default;
            explicit ExplicitTrivialCopy(const ExplicitTrivialCopy&) noexcept = default;
            ExplicitTrivialCopy& operator=(const ExplicitTrivialCopy&) noexcept = default;
        };
        static_assert(cheetah_core::kNothrowVecElement<ExplicitTrivialCopy>);
        NothrowVec<ExplicitTrivialCopy> ev;
        ExplicitTrivialCopy e0{};
        e0.v = 42u;
        CHECK(ev.try_push_back(e0));
        CHECK(ev.try_assign(3u, ev[0]));
        CHECK(ev.size() == 3u && ev[2].v == 42u);

        static_assert(std::is_trivially_copyable_v<NonTrivialTemplateCopy>);
        static_assert(std::is_nothrow_copy_constructible_v<NonTrivialTemplateCopy>);
        static_assert(!std::is_trivially_copy_constructible_v<NonTrivialTemplateCopy>);
        static_assert(!cheetah_core::kNothrowVecElement<NonTrivialTemplateCopy>);

        // Non-zero default member initializers (ThreadContext) & over-aligned rejection!
        NothrowVec<cheetah_core::ThreadContext> tv;
        CHECK(tv.try_resize(2u));
        CHECK(tv[0].num_threads == 1u && tv[0].num_active_ccds == 1u && tv[0].ccd_team_size == 1u);
        CHECK(tv[1].num_threads == 1u && tv[1].ccd_barrier == nullptr);
        struct OverAligned64 { alignas(64) uint8_t bytes[64]{}; };
        static_assert(!cheetah_core::kNothrowVecElement<OverAligned64>);
    }

    // R3-P0-05: Compile-time enforcement that all 7 PinnedThreadPool::dispatch_* reject throwing callables!
    {
        using cheetah_core::PinnedThreadPool;
        using cheetah_core::ThreadContext;
        struct ThrowingAll { void operator()(const ThreadContext&) {} };
        struct NothrowAll { void operator()(const ThreadContext&) noexcept {} };
        struct ThrowingSub { void operator()(uint32_t, uint32_t, const ThreadContext&) {} };
        struct NothrowSub { void operator()(uint32_t, uint32_t, const ThreadContext&) noexcept {} };
        struct ThrowingSubChunk { void operator()(uint32_t, size_t, size_t) {} };
        struct NothrowSubChunk { void operator()(uint32_t, size_t, size_t) noexcept {} };
        struct ThrowingChunk { void operator()(const ThreadContext&, size_t, size_t) {} };
        struct NothrowChunk { void operator()(const ThreadContext&, size_t, size_t) noexcept {} };

        auto c_all = []<typename P, typename F>(int)
            -> std::bool_constant<requires(P& p, F f) { p.dispatch_all(f); }> { return {}; };
        auto c_sub = []<typename P, typename F>(int)
            -> std::bool_constant<requires(P& p, F f) { p.dispatch_subset(2u, f); }> { return {}; };
        auto c_sub_chk = []<typename P, typename F>(int)
            -> std::bool_constant<requires(P& p, F f) { p.dispatch_subset_chunks(4u, 2u, f); }> { return {}; };
        auto c_ccd0 = []<typename P, typename F>(int)
            -> std::bool_constant<requires(P& p, F f) { p.dispatch_ccd0_team(f); }> { return {}; };
        auto c_shard_chk = []<typename P, typename F>(int)
            -> std::bool_constant<requires(P& p, F f) { p.dispatch_shard_chunk_parallel(2u, f); }> { return {}; };
        auto c_bfly = []<typename P, typename F>(int)
            -> std::bool_constant<requires(P& p, F f) { p.dispatch_butterfly_parallel(f); }> { return {}; };
        auto c_2d = []<typename P, typename F>(int)
            -> std::bool_constant<requires(P& p, F f) { p.dispatch_2d_ccd_hybrid(2u, f); }> { return {}; };

        static_assert(decltype(c_all.template operator()<PinnedThreadPool, NothrowAll>(0))::value);
        static_assert(!decltype(c_all.template operator()<PinnedThreadPool, ThrowingAll>(0))::value);
        static_assert(decltype(c_sub.template operator()<PinnedThreadPool, NothrowSub>(0))::value);
        static_assert(!decltype(c_sub.template operator()<PinnedThreadPool, ThrowingSub>(0))::value);
        static_assert(decltype(c_sub_chk.template operator()<PinnedThreadPool, NothrowSubChunk>(0))::value);
        static_assert(!decltype(c_sub_chk.template operator()<PinnedThreadPool, ThrowingSubChunk>(0))::value);
        static_assert(decltype(c_ccd0.template operator()<PinnedThreadPool, NothrowAll>(0))::value);
        static_assert(!decltype(c_ccd0.template operator()<PinnedThreadPool, ThrowingAll>(0))::value);
        static_assert(decltype(c_shard_chk.template operator()<PinnedThreadPool, NothrowChunk>(0))::value);
        static_assert(!decltype(c_shard_chk.template operator()<PinnedThreadPool, ThrowingChunk>(0))::value);
        static_assert(decltype(c_bfly.template operator()<PinnedThreadPool, NothrowAll>(0))::value);
        static_assert(!decltype(c_bfly.template operator()<PinnedThreadPool, ThrowingAll>(0))::value);
        static_assert(decltype(c_2d.template operator()<PinnedThreadPool, NothrowChunk>(0))::value);
        static_assert(!decltype(c_2d.template operator()<PinnedThreadPool, ThrowingChunk>(0))::value);
    }

    // R3-P0-06: Cross-CCD SpinBarrier abort propagation (no cross-CCD hang!) & pool recovery on next dispatch!
    {
        using namespace cheetah_core;
        const HardwareTopology real_topo = discover_topology();
        const std::vector<int> allowed = real_topo.select_cpus(4, PinningPolicy::SmtPackedByCcd);
        const int c0 = allowed.empty() ? 0 : allowed[0];
        HardwareTopology syn2{};
        syn2.num_logical_cpus = 4;
        syn2.num_physical_cores = 4;
        syn2.num_ccds = 2;
        const int base_cpu = std::max(0, c0);
        std::vector<int> syn_cpus = {base_cpu, base_cpu + 10000, base_cpu + 10001, base_cpu + 10002};
        for (int ccd = 0; ccd < 2; ++ccd) {
            CcdDomain dom{};
            dom.ccd_id = ccd;
            for (int k = 0; k < 2; ++k) {
                const int idx = ccd * 2 + k;
                PhysicalCoreInfo ci{};
                ci.physical_core_id = idx;
                ci.ccd_id = ccd;
                ci.primary_cpu = syn_cpus[idx];
                dom.physical_core_indices.push_back(idx);
                dom.primary_cpus.push_back(syn_cpus[idx]);
                dom.all_cpus.push_back(syn_cpus[idx]);
                syn2.cores.push_back(ci);
            }
            syn2.ccds.push_back(dom);
        }
        PinnedThreadPool two_ccd_pool(syn_cpus, &syn2, /*pin_caller_thread=*/false);
        CHECK(two_ccd_pool.num_threads() == 4u);
        auto expect_clean_parallel_dispatch = [&]() {
            std::atomic<uint32_t> clean_hits{0u};
            const bool ok_clean = two_ccd_pool.dispatch_2d_ccd_hybrid(
                2u, [&](const ThreadContext& ctx, size_t, size_t) noexcept {
                    if (!ctx.ccd_barrier || ctx.ccd_barrier->arrive_and_wait()) {
                        clean_hits.fetch_add(1u, std::memory_order_relaxed);
                    }
                });
            CHECK(ok_clean);
            CHECK(clean_hits.load(std::memory_order_acquire) == 4u);
        };

        // R5-P1-09: Deterministic mid-barrier waiter synchronization!
        // Publish CCD 1 SpinBarrier* and wait until `b1->waiting_threads() >= 1u` so CCD 1 local_tid 0
        // is deterministically registered as a live futex waiter inside `try_arrive_and_wait()` when
        // CCD 0 local_tid 0 calls `ctx.ccd_barrier->abort()`.
        std::atomic<const SpinBarrier*> ccd1_bar{nullptr};
        std::atomic<uint32_t> ccd0_aborted{0u};
        std::atomic<uint32_t> ccd1_aborted{0u};
        const bool ok_abort = two_ccd_pool.dispatch_2d_ccd_hybrid(
            2u, [&](const ThreadContext& ctx, size_t, size_t) noexcept {
                if (!ctx.ccd_barrier) return;
                if (ctx.ccd_index == 1u) {
                    if (ctx.local_tid == 0u) {
                        ccd1_bar.store(ctx.ccd_barrier, std::memory_order_release);
                        if (!ctx.ccd_barrier->arrive_and_wait()) {
                            ccd1_aborted.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                    return;
                }
                if (ctx.local_tid == 0u) {
                    const SpinBarrier* b1 = nullptr;
                    while ((b1 = ccd1_bar.load(std::memory_order_acquire)) == nullptr ||
                           b1->waiting_threads() < 1u) {
                        std::this_thread::yield();
                    }
                    ctx.ccd_barrier->abort();
                    ccd0_aborted.fetch_add(1u, std::memory_order_relaxed);
                    return;
                }
                if (!ctx.ccd_barrier->arrive_and_wait()) {
                    ccd0_aborted.fetch_add(1u, std::memory_order_relaxed);
                }
            });
        CHECK(!ok_abort);
        CHECK(ccd0_aborted.load(std::memory_order_acquire) >= 1u);
        CHECK(ccd1_aborted.load(std::memory_order_acquire) == 1u);
        expect_clean_parallel_dispatch();

        // R5-P1-10: Single-thread subset callback calling pool.abort_barriers() MUST return false and
        // reset barriers immediately without any intervening dispatch_all masking leftover kAbortedBit!
        bool sub1_ran = false;
        const bool ok_sub1_abort = two_ccd_pool.dispatch_subset(
            1u, [&](uint32_t, uint32_t, const ThreadContext&) noexcept {
                sub1_ran = true;
                two_ccd_pool.abort_barriers();
            });
        CHECK(sub1_ran);
        CHECK(!ok_sub1_abort);
        expect_clean_parallel_dispatch();

        // R5-P0-02: Nested zero-chunk / serial dispatches inside an active parallel dispatch MUST NOT
        // clear `aborted_barriers_` / `kAbortedBit` while sibling workers are still entering barriers,
        // and nested `nt > 1` parallel dispatches MUST fail closed (`return false`).
        std::atomic<bool> nested_done{false};
        std::atomic<uint32_t> peer_aborts{0u};
        bool nested_zero_ok = false;
        bool nested_serial_ran = false;
        bool nested_mt_rejected = false;
        const bool ok_nested_abort = two_ccd_pool.dispatch_all(
            [&](const ThreadContext& ctx) noexcept {
                if (ctx.global_tid == 0u) {
                    ctx.global_barrier->abort();
                    nested_zero_ok =
                        two_ccd_pool.dispatch_subset_chunks(
                            0u, 2u, [&](uint32_t, size_t, size_t) noexcept {}) &&
                        two_ccd_pool.dispatch_2d_ccd_hybrid(
                            0u, [&](const ThreadContext&, size_t, size_t) noexcept {});
                    (void)two_ccd_pool.dispatch_subset(
                        1u, [&](uint32_t, uint32_t, const ThreadContext&) noexcept {
                            nested_serial_ran = true;
                        });
                    nested_mt_rejected = !two_ccd_pool.dispatch_subset(
                        2u, [&](uint32_t, uint32_t, const ThreadContext&) noexcept {});
                    nested_done.store(true, std::memory_order_release);
                    return;
                }
                while (!nested_done.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                if (!ctx.global_barrier->arrive_and_wait()) {
                    peer_aborts.fetch_add(1u, std::memory_order_relaxed);
                }
            });
        CHECK(!ok_nested_abort);
        CHECK(nested_zero_ok);
        CHECK(nested_serial_ran);
        CHECK(nested_mt_rejected);
        CHECK(peer_aborts.load(std::memory_order_acquire) == 3u);
        expect_clean_parallel_dispatch();

        // R5-P2-08: Overload-resolution safety without `throw` expressions under `-fno-exceptions`:
        // mutable `ThreadContext&` overload is non-`noexcept` and `const ThreadContext&` overload is
        // `noexcept`, so both 1T & MT MUST invoke the `const` overload!
        struct ConstOnlyNothrowCallable {
            std::atomic<uint32_t>* hits;
            void operator()(ThreadContext&) { std::abort(); }
            void operator()(const ThreadContext&) const noexcept {
                hits->fetch_add(1u, std::memory_order_relaxed);
            }
            void operator()(uint32_t, uint32_t, ThreadContext&) { std::abort(); }
            void operator()(uint32_t, uint32_t, const ThreadContext&) const noexcept {
                hits->fetch_add(1u, std::memory_order_relaxed);
            }
        };
        std::atomic<uint32_t> const_ov_hits{0u};
        ConstOnlyNothrowCallable cov{&const_ov_hits};
        CHECK(two_ccd_pool.dispatch_subset(1u, cov));
        CHECK(two_ccd_pool.dispatch_all(cov));
        CHECK(const_ov_hits.load(std::memory_order_acquire) == 5u);
    }
}

}  // namespace

int main(int argc, char** argv) {
#if defined(__linux__)
    g_runtime_argv0 = (argc >= 1) ? argv[0] : nullptr;
    if (argc >= 2 && std::strcmp(argv[1], "--ch-r6-p1-01-child") == 0) {
        return run_ch_r6_p1_01_overlapping_fork_child();
    }
    if (argc >= 2 && std::strcmp(argv[1], "--ch-r7-p1-01-child") == 0) {
        return run_ch_r7_p1_01_earlier_child_handler_test();
    }
#else
    (void)argc;
    (void)argv;
#endif
    if (cheetah_detected_isa() == CHEETAH_ISA_AUTO) {
        std::fprintf(stderr, "FAIL: cheetah_detected_isa() returned AUTO\n");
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
    test_wave1_wire_vectors_full_grid();
    test_wave1_c2a_zero_ws_growth_and_reusable_plan();
    test_wave1_c1_direct_tails_and_nt_store();
    test_wave1_c2b_aligned_spillover_witnesses();
    test_wave3_ch1_to_ch5_regressions();
    test_wave3_round2_phase0_regressions();
    test_v111_hardening_regressions();
    test_arm64_hwcap_tiers_and_64k_pages();

    const int total_failures = g_failures.load(std::memory_order_relaxed);
    if (total_failures != 0) {
        std::fprintf(stderr, "FAILED: %d runtime test failure(s)\n", total_failures);
        return 1;
    }
    std::printf("PASS: All 15 runtime + Wave-1/Wave-3 + ARM64 witness test suites succeeded (0 failures)!\n");
    return 0;
}
