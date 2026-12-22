// Comprehensive unit, edge-case, zero-allocation, concurrency, C++20 ranges,
// Shard-EC, parity-update, wire-vector, and extreme-scale N = 1..16,777,216
// test suite for CHEETAH_2.0 (include/cheetah.h & include/cheetah.hpp).

#include "cheetah.h"
#include "cheetah.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#elif defined(_MSC_VER)
#include <malloc.h>
#endif
#include <thread>
#include <vector>

#if defined(__SANITIZE_THREAD__)
# define CHEETAH_TEST_TSAN 1
#elif defined(__has_feature)
# if __has_feature(thread_sanitizer)
#  define CHEETAH_TEST_TSAN 1
# endif
#endif
#ifndef CHEETAH_TEST_TSAN
# define CHEETAH_TEST_TSAN 0
#endif

// ============================================================================
// Global operator new hook to strictly enforce ZERO hot-path heap allocations
// (Disabled under ThreadSanitizer, whose runtime owns global operator new/delete.)
// ============================================================================

#if !CHEETAH_TEST_TSAN

#if defined(_MSC_VER)
# define CHEETAH_TEST_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
# define CHEETAH_TEST_NOINLINE __attribute__((noinline))
#else
# define CHEETAH_TEST_NOINLINE
#endif

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<uint64_t> g_alloc_count{0};

struct ScopedZeroAllocCheck {
    const char* label = nullptr;
    explicit ScopedZeroAllocCheck(const char* lbl) noexcept : label(lbl) {
        g_alloc_count.store(0u, std::memory_order_seq_cst);
        g_track_allocs.store(true, std::memory_order_seq_cst);
    }
    ~ScopedZeroAllocCheck() {
        g_track_allocs.store(false, std::memory_order_seq_cst);
        const uint64_t count = g_alloc_count.load(std::memory_order_seq_cst);
        if (count != 0u) {
            std::fprintf(stderr, "FAIL [ZeroAlloc]: %s performed %llu dynamic heap allocation(s)!\n",
                         label, static_cast<unsigned long long>(count));
            std::abort();
        }
    }
};

}  // namespace

CHEETAH_TEST_NOINLINE void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}

CHEETAH_TEST_NOINLINE void* operator new[](std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz ? sz : 1u);
    if (!p) throw std::bad_alloc();
    return p;
}

CHEETAH_TEST_NOINLINE void* operator new(std::size_t sz, std::align_val_t al) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    const size_t align = std::max<size_t>(static_cast<size_t>(al), sizeof(void*));
#if defined(_MSC_VER)
    void* p = _aligned_malloc(sz ? sz : 1u, align);
    if (!p) throw std::bad_alloc();
    return p;
#else
    void* p = nullptr;
    if (posix_memalign(&p, align, sz ? sz : 1u) != 0) throw std::bad_alloc();
    return p;
#endif
}

CHEETAH_TEST_NOINLINE void* operator new[](std::size_t sz, std::align_val_t al) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    const size_t align = std::max<size_t>(static_cast<size_t>(al), sizeof(void*));
#if defined(_MSC_VER)
    void* p = _aligned_malloc(sz ? sz : 1u, align);
    if (!p) throw std::bad_alloc();
    return p;
#else
    void* p = nullptr;
    if (posix_memalign(&p, align, sz ? sz : 1u) != 0) throw std::bad_alloc();
    return p;
#endif
}

CHEETAH_TEST_NOINLINE void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    return std::malloc(sz ? sz : 1u);
}

CHEETAH_TEST_NOINLINE void* operator new[](std::size_t sz, const std::nothrow_t&) noexcept {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    return std::malloc(sz ? sz : 1u);
}

CHEETAH_TEST_NOINLINE void* operator new(std::size_t sz, std::align_val_t al,
                                         const std::nothrow_t&) noexcept {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    const size_t align = std::max<size_t>(static_cast<size_t>(al), sizeof(void*));
#if defined(_MSC_VER)
    return _aligned_malloc(sz ? sz : 1u, align);
#else
    void* p = nullptr;
    if (posix_memalign(&p, align, sz ? sz : 1u) != 0) return nullptr;
    return p;
#endif
}

CHEETAH_TEST_NOINLINE void* operator new[](std::size_t sz, std::align_val_t al,
                                           const std::nothrow_t&) noexcept {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1u, std::memory_order_relaxed);
    }
    const size_t align = std::max<size_t>(static_cast<size_t>(al), sizeof(void*));
#if defined(_MSC_VER)
    return _aligned_malloc(sz ? sz : 1u, align);
#else
    void* p = nullptr;
    if (posix_memalign(&p, align, sz ? sz : 1u) != 0) return nullptr;
    return p;
#endif
}

CHEETAH_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
#if defined(_MSC_VER)
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::align_val_t) noexcept { _aligned_free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::align_val_t) noexcept { _aligned_free(p); }
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::size_t, std::align_val_t) noexcept { _aligned_free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { _aligned_free(p); }
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { _aligned_free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { _aligned_free(p); }
#else
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { std::free(p); }
#endif

#else  // CHEETAH_TEST_TSAN

namespace {
struct ScopedZeroAllocCheck {
    explicit ScopedZeroAllocCheck(const char*) noexcept {}
};
}  // namespace

#endif  // !CHEETAH_TEST_TSAN

namespace {

std::atomic<int> g_checks{0};

#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__,         \
                         __LINE__, #cond);                                        \
            std::abort();                                                         \
        }                                                                         \
        g_checks.fetch_add(1, std::memory_order_relaxed);                         \
    } while (0)

bool test_under_sanitizer() noexcept {
#if CHEETAH_TEST_TSAN || defined(__SANITIZE_ADDRESS__)
    return true;
#elif defined(__has_feature)
# if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
    return true;
# endif
#endif
    return false;
}

void fill_pattern(uint8_t* dst, size_t n, uint64_t seed) noexcept {
    uint64_t x = seed ^ 0x9E3779B97F4A7C15ULL;
    size_t i = 0u;
    while (i + 8u <= n) {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        z ^= (z >> 31u);
        std::memcpy(dst + i, &z, 8u);
        i += 8u;
    }
    while (i < n) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        dst[i++] = static_cast<uint8_t>(x >> 56u);
    }
}

std::vector<CheetahCpuIsa> discover_host_isas() {
    std::vector<CheetahCpuIsa> out;
    constexpr std::array<CheetahCpuIsa, 9> kAll = {
        CHEETAH_ISA_SCALAR,      CHEETAH_ISA_SSSE3,       CHEETAH_ISA_AVX2,
        CHEETAH_ISA_AVX512,      CHEETAH_ISA_AVX2_GFNI,   CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_NEON,        CHEETAH_ISA_NEON_SHA3,   CHEETAH_ISA_SVE2,
    };
    for (CheetahCpuIsa isa : kAll) {
        CheetahOptions opts = cheetah_options_default();
        opts.cpu_isa = isa;
        CheetahPlan* p = nullptr;
        const CheetahResult rc = cheetah_plan_create(4u, 2u, &opts, &p);
        if (rc == CHEETAH_SUCCESS) {
            CHECK(p != nullptr && cheetah_plan_isa(p) == isa);
            cheetah_plan_destroy(p);
            out.push_back(isa);
        } else {
            CHECK(rc == CHEETAH_PLATFORM_UNSUPPORTED && p == nullptr);
        }
    }
    CHECK(!out.empty() && out[0] == CHEETAH_ISA_SCALAR);
    return out;
}

// ============================================================================
// 1. CHEETAH_2.0 ABI Layout, Lazy Init & Metadata Diagnostics
// ============================================================================
void test_abi_and_diagnostics() {
    static_assert(CHEETAH_VERSION_MAJOR == 3u);
    static_assert(CHEETAH_VERSION_MINOR == 0u);
    static_assert(CHEETAH_VERSION_PATCH == 0u);
    static_assert(CHEETAH_API_VERSION == 2u);
    static_assert(CHEETAH_HAS_SHARD_EC == 1u);
    static_assert(sizeof(cheetah::AlignedBuffer) == 2u * sizeof(void*),
                  "C-28: cheetah::AlignedBuffer must be pure 16B (LP64) / 8B (ILP32)");
    static_assert(std::is_same_v<cheetah::Codec, cheetah::Plan>);
    static_assert(std::is_same_v<cheetah::Workspace, cheetah::Scratch>);

    // Concurrent lazy ISA detection + plan creation right at process startup (0 cheetah_init!)
    std::vector<std::thread> startup_threads;
    std::atomic<int> ok{0};
    for (int t = 0; t < 6; ++t) {
        startup_threads.emplace_back([&]() {
            const CheetahCpuIsa isa = cheetah_detected_isa();
            CheetahPlan* p = nullptr;
            if (isa != CHEETAH_ISA_AUTO && cheetah_plan_create(8u, 3u, nullptr, &p) == CHEETAH_SUCCESS) {
                cheetah_plan_destroy(p);
                ok.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : startup_threads) th.join();
    CHECK(ok.load() == 6);

    CHECK(cheetah_alignment() == 64u);
    CHECK(cheetah::alignment() == 64u);
    CHECK(std::strcmp(cheetah_result_string(CHEETAH_SUCCESS), "CHEETAH_SUCCESS") == 0);
    CHECK(std::strcmp(cheetah_result_string(CHEETAH_UNCORRECTABLE), "CHEETAH_UNCORRECTABLE") == 0);
    CHECK(std::strcmp(cheetah_result_string(static_cast<CheetahResult>(-999)), "CHEETAH_UNKNOWN_RESULT") == 0);

    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_AUTO), "AUTO") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_DIRECT), "DIRECT") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_GF256_LCH), "GF256_LCH") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_PHILCH16), "PHILCH16") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_PHILCH32), "PHILCH32") == 0);
    for (int bad_e : {5, 6, -1}) {
        CHECK(std::strcmp(cheetah_engine_name(static_cast<CheetahEngine>(bad_e)), "UNKNOWN_ENGINE") == 0);
    }

    CHECK(std::strcmp(cheetah_isa_name(CHEETAH_ISA_AVX512_GFNI), "AVX512_GFNI") == 0);
    CHECK(std::strcmp(cheetah_isa_name(CHEETAH_ISA_AVX512), "AVX512") == 0);
    CHECK(std::strcmp(cheetah_isa_name(CHEETAH_ISA_NEON_SHA3), "NEON_SHA3") == 0);
    CHECK(std::strcmp(cheetah_isa_name(CHEETAH_ISA_SVE2), "SVE2") == 0);
    CHECK(std::strcmp(cheetah_isa_name(CHEETAH_ISA_WASM_SIMD128), "WASM_SIMD128") == 0);
    CHECK(std::strcmp(cheetah_isa_name(static_cast<CheetahCpuIsa>(11)), "UNKNOWN_ISA") == 0);

    CHECK(cheetah_alloc_aligned(0u) == nullptr);
    cheetah_free_aligned(nullptr);
    void* mem = cheetah_alloc_aligned(100u);
    CHECK(mem != nullptr && (reinterpret_cast<uintptr_t>(mem) & 63u) == 0u);
    cheetah_free_aligned(mem);

    std::printf("[PASS] CHEETAH_2.0 ABI layout, lazy runtime init & metadata diagnostics\n");
}

// ============================================================================
// 2. Hostile Inputs, Error Codes, Overlap & C-REJ-1 Untouched 0xA5 Workspace
// ============================================================================
void test_error_codes_and_adversarial_misuse() {
    CheetahPlan* p = nullptr;
    CHECK(cheetah_plan_create(0u, 2u, nullptr, &p) == CHEETAH_INVALID_COUNTS && p == nullptr);
    CHECK(cheetah_plan_create(CHEETAH_MAX_SHARDS + 1u, 1u, nullptr, &p) == CHEETAH_INVALID_COUNTS);
    CHECK(cheetah_plan_create(CHEETAH_MAX_SHARDS, 1u, nullptr, &p) == CHEETAH_INVALID_COUNTS);
    CHECK(cheetah_plan_create(4u, 2u, nullptr, nullptr) == CHEETAH_INVALID_ARGUMENT);

    // Domain mismatches & invalid options
    {
        CheetahOptions o = cheetah_options_default();
        o.engine = CHEETAH_ENGINE_GF256_LCH;
        CHECK(cheetah_plan_create(200u, 60u, &o, &p) == CHEETAH_UNSUPPORTED && p == nullptr);
        o.engine = CHEETAH_ENGINE_PHILCH16;
        CHECK(cheetah_plan_create(65536u, 1u, &o, &p) == CHEETAH_UNSUPPORTED && p == nullptr);
        o.engine = CHEETAH_ENGINE_DIRECT;
        CHECK(cheetah_plan_create(65536u, 1u, &o, &p) == CHEETAH_UNSUPPORTED && p == nullptr);
        o.engine = CHEETAH_ENGINE_PHILCH32;
        CHECK(cheetah_plan_create(256u, 16u, &o, &p) == CHEETAH_SUCCESS && p != nullptr);
        CHECK(cheetah_plan_engine(p) == CHEETAH_ENGINE_PHILCH32 && cheetah_plan_granularity(p) == 4u);
        cheetah_plan_destroy(p);
        p = nullptr;
        o = cheetah_options_default();
        o.nt_policy = static_cast<CheetahNtPolicy>(9u);
        CHECK(cheetah_plan_create(8u, 4u, &o, &p) == CHEETAH_INVALID_ARGUMENT && p == nullptr);
    }

    // Granularity enforcement (1 B vs 2 B vs 4 B)
    {
        cheetah::Plan p8(10u, 4u);
        CHECK(p8.granularity() == 1u);
        size_t out_b = 0u;
        CHECK(p8.scratch_bytes(923u, CHEETAH_OP_ALL, 4u, out_b) == CHEETAH_SUCCESS);
        CHECK(p8.scratch_bytes(0u, CHEETAH_OP_ALL, 0u, out_b) == CHEETAH_INVALID_SIZE);

        cheetah::Options o16;
        o16.engine = CHEETAH_ENGINE_PHILCH16;
        cheetah::Plan p16(260u, 8u, o16);
        CHECK(p16.granularity() == 2u);
        CHECK(p16.scratch_bytes(63u, CHEETAH_OP_ENCODE, 0u, out_b) == CHEETAH_INVALID_SIZE);
        CHECK(p16.scratch_bytes(66u, CHEETAH_OP_ENCODE, 0u, out_b) == CHEETAH_SUCCESS);

        cheetah::Options o32;
        o32.engine = CHEETAH_ENGINE_PHILCH32;
        cheetah::Plan p32(65537u, 2u, o32);
        CHECK(p32.granularity() == 4u);
        CHECK(p32.scratch_bytes(66u, CHEETAH_OP_ENCODE, 0u, out_b) == CHEETAH_INVALID_SIZE);
        CHECK(p32.scratch_bytes(68u, CHEETAH_OP_ENCODE, 0u, out_b) == CHEETAH_SUCCESS);
    }

    // Misalignment, overlap, sentinel report preservation & R == 0 symmetry
    {
        cheetah::Plan plan(6u, 3u);
        const size_t S = 128u;
        const size_t req = plan.scratch_bytes(S, CHEETAH_OP_ALL, 6u);
        cheetah::AlignedBuffer ws(req + 64u);
        cheetah::AlignedBuffer slab(9u * S);
        fill_pattern(slab.data(), 6u * S, 0x1234ULL);
        const void* oc[6];
        void* rm[3];
        const void* rc[3];
        void* srw[9];
        const void* sro[9];
        uint8_t no_er[9]{};
        for (uint32_t i = 0u; i < 6u; ++i) {
            oc[i] = slab.data() + i * S;
            srw[i] = slab.data() + i * S;
            sro[i] = slab.data() + i * S;
        }
        for (uint32_t r = 0u; r < 3u; ++r) {
            rm[r] = slab.data() + (6u + r) * S;
            rc[r] = rm[r];
            srw[6u + r] = rm[r];
            sro[6u + r] = rm[r];
        }
        CHECK(cheetah_plan_encode(plan.handle(), S, oc, rm, ws.data(), req) == CHEETAH_SUCCESS);

        // Misaligned workspace (+8)
        CHECK(cheetah_plan_encode(plan.handle(), S, oc, rm, ws.data() + 8u, req) == CHEETAH_BAD_ALIGNMENT);
        uint8_t valid = 2u;
        CHECK(cheetah_plan_verify(plan.handle(), S, oc, rc, &valid, ws.data() + 8u, req) == CHEETAH_BAD_ALIGNMENT);
        CHECK(valid == 2u);

        // Aliasing: out_valid overlapping input shard, parity overlapping input shard, pointer array inside workspace!
        CHECK(cheetah_plan_verify(plan.handle(), S, oc, rc, slab.data() + 7u, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        void* alias_rm[3] = {slab.data() + 16u, rm[1], rm[2]};
        CHECK(cheetah_plan_encode(plan.handle(), S, oc, alias_rm, ws.data(), req) == CHEETAH_INVALID_ARGUMENT);

        auto* ptrs_in_ws = reinterpret_cast<const void**>(ws.data());
        for (uint32_t i = 0u; i < 6u; ++i) ptrs_in_ws[i] = oc[i];
        CHECK(cheetah_plan_encode(plan.handle(), S, ptrs_in_ws, rm, ws.data(), req) == CHEETAH_INVALID_ARGUMENT);

        // Sentinel report untouched on preflight errors
        uint32_t err_idx[4] = {0xBEEFu, 0xBEEFu, 0xBEEFu, 0xBEEFu};
        CheetahErrorReport rep = cheetah::make_error_report(err_idx, 4u);
        rep.num_errors = 77u;
        rep.num_erasures = 88u;
        rep.flags_out = 99u;
        CHECK(cheetah_plan_locate(plan.handle(), S, sro, no_er, &rep, ws.data() + 4u, req) ==
              CHEETAH_BAD_ALIGNMENT);
        CHECK(rep.num_errors == 77u && rep.num_erasures == 88u && rep.flags_out == 99u && err_idx[0] == 0xBEEFu);
        CHECK(cheetah_plan_correct(plan.handle(), S, srw, no_er, 0x4000u, &rep, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(rep.num_errors == 77u && rep.num_erasures == 88u && rep.flags_out == 99u);

        // C-7: CheetahErrorReport struct & error_indices overlap rejection (vs shard, ptr table, workspace)
        auto* rep_in_shard = reinterpret_cast<CheetahErrorReport*>(slab.data());
        *rep_in_shard = cheetah::make_error_report(err_idx, 4u);
        CHECK(cheetah_plan_locate(plan.handle(), S, sro, no_er, rep_in_shard, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_correct(plan.handle(), S, srw, no_er, CHEETAH_CORRECT_ALL, rep_in_shard, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        // Restore slab[0] after placing rep_in_shard header
        fill_pattern(slab.data(), 6u * S, 0x1234ULL);
        CHECK(cheetah_plan_encode(plan.handle(), S, oc, rm, ws.data(), req) == CHEETAH_SUCCESS);

        std::vector<uint8_t> slab_snap(slab.data(), slab.data() + 9u * S);
        CheetahErrorReport rep_idx_in_shard =
            cheetah::make_error_report(reinterpret_cast<uint32_t*>(slab.data() + 16u), 2u);
        CHECK(cheetah_plan_locate(plan.handle(), S, sro, no_er, &rep_idx_in_shard, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_correct(plan.handle(), S, srw, no_er, CHEETAH_CORRECT_ALL, &rep_idx_in_shard, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(std::memcmp(slab.data(), slab_snap.data(), 9u * S) == 0);

        CheetahErrorReport rep_idx_in_ws =
            cheetah::make_error_report(reinterpret_cast<uint32_t*>(ws.data() + 32u), 2u);
        CHECK(cheetah_plan_locate(plan.handle(), S, sro, no_er, &rep_idx_in_ws, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_correct(plan.handle(), S, srw, no_er, CHEETAH_CORRECT_ALL, &rep_idx_in_ws, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);

        auto* rep_in_ws = reinterpret_cast<CheetahErrorReport*>(ws.data());
        *rep_in_ws = cheetah::make_error_report(err_idx, 4u);
        CHECK(cheetah_plan_locate(plan.handle(), S, sro, no_er, rep_in_ws, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_correct(plan.handle(), S, srw, no_er, CHEETAH_CORRECT_ALL, rep_in_ws, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);

        // R2-P1-24: error_indices & out_report overlapping shard pointer table, erased mask, and plan handle!
        CheetahErrorReport rep_idx_in_sro =
            cheetah::make_error_report(reinterpret_cast<uint32_t*>(const_cast<void**>(sro)), 2u);
        CHECK(cheetah_plan_locate(plan.handle(), S, sro, no_er, &rep_idx_in_sro, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CheetahErrorReport rep_idx_in_srw =
            cheetah::make_error_report(reinterpret_cast<uint32_t*>(srw), 2u);
        CHECK(cheetah_plan_correct(plan.handle(), S, srw, no_er, CHEETAH_CORRECT_ALL, &rep_idx_in_srw, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CheetahErrorReport rep_idx_in_er =
            cheetah::make_error_report(reinterpret_cast<uint32_t*>(no_er), 1u);
        CHECK(cheetah_plan_locate(plan.handle(), S, sro, no_er, &rep_idx_in_er, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_correct(plan.handle(), S, srw, no_er, CHEETAH_CORRECT_ALL, &rep_idx_in_er, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CheetahErrorReport rep_idx_in_plan =
            cheetah::make_error_report(reinterpret_cast<uint32_t*>(const_cast<CheetahPlan*>(plan.handle())), 1u);
        CHECK(cheetah_plan_locate(plan.handle(), S, sro, no_er, &rep_idx_in_plan, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_correct(plan.handle(), S, srw, no_er, CHEETAH_CORRECT_ALL, &rep_idx_in_plan, ws.data(), req) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_locate(plan.handle(), S, sro, no_er,
                                  reinterpret_cast<CheetahErrorReport*>(const_cast<CheetahPlan*>(plan.handle())),
                                  ws.data(), req) == CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_correct(plan.handle(), S, srw, no_er, CHEETAH_CORRECT_ALL,
                                   reinterpret_cast<CheetahErrorReport*>(const_cast<CheetahPlan*>(plan.handle())),
                                   ws.data(), req) == CHEETAH_INVALID_ARGUMENT);
        {
            // Place all-zero CheetahErrorReport at slot 8 (erased parity shard -> ptr == nullptr),
            // so both ro_tbl/rw_tbl and *rep_tbl are well-formed while overlapping by sizeof(void*)!
            alignas(CheetahErrorReport) uint8_t tbl_buf[9u * sizeof(void*) + sizeof(CheetahErrorReport)]{};
            uint8_t er_last9[9]{};
            er_last9[8] = 1u;
            auto* ro_tbl = reinterpret_cast<const void**>(tbl_buf);
            for (uint32_t i = 0u; i < 8u; ++i) ro_tbl[i] = sro[i];
            ro_tbl[8] = nullptr;
            auto* rep_tbl = reinterpret_cast<CheetahErrorReport*>(tbl_buf + 8u * sizeof(void*));
            uint8_t tbl_snap[sizeof(tbl_buf)]{};
            std::memcpy(tbl_snap, tbl_buf, sizeof(tbl_buf));
            CHECK(cheetah_plan_locate(plan.handle(), S, ro_tbl, er_last9, rep_tbl, ws.data(), req) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(std::memcmp(tbl_buf, tbl_snap, sizeof(tbl_buf)) == 0);

            std::memset(tbl_buf, 0, sizeof(tbl_buf));
            auto* rw_tbl = reinterpret_cast<void**>(tbl_buf);
            for (uint32_t i = 0u; i < 8u; ++i) rw_tbl[i] = srw[i];
            rw_tbl[8] = nullptr;
            rep_tbl = reinterpret_cast<CheetahErrorReport*>(tbl_buf + 8u * sizeof(void*));
            std::memcpy(tbl_snap, tbl_buf, sizeof(tbl_buf));
            CHECK(cheetah_plan_correct(plan.handle(), S, rw_tbl, er_last9,
                                       CHEETAH_CORRECT_DATA_ONLY, rep_tbl, ws.data(), req) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(std::memcmp(tbl_buf, tbl_snap, sizeof(tbl_buf)) == 0);

            alignas(CheetahErrorReport) uint8_t er_buf[sizeof(CheetahErrorReport) + 16u]{};
            const uint8_t er_zero[sizeof(er_buf)]{};
            auto* rep_er = reinterpret_cast<CheetahErrorReport*>(er_buf);
            CHECK(cheetah_plan_locate(plan.handle(), S, sro, er_buf, rep_er, ws.data(), req) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(std::memcmp(er_buf, er_zero, sizeof(er_buf)) == 0);
            CHECK(cheetah_plan_correct(plan.handle(), S, srw, er_buf, CHEETAH_CORRECT_ALL, rep_er, ws.data(), req) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(std::memcmp(er_buf, er_zero, sizeof(er_buf)) == 0);
        }
        CHECK(std::memcmp(slab.data(), slab_snap.data(), 9u * S) == 0);
    }

    // C-5 mixed-invalid preflight precedence matrix, exact vs (req - 1) scratch, & R == 0 zero-parity contracts
    {
        cheetah::Options o16;
        o16.engine = CHEETAH_ENGINE_PHILCH16;
        cheetah::Plan p16(16u, 6u, o16);
        const size_t S = 128u;
        const size_t enc_req = p16.scratch_bytes(S, CHEETAH_OP_ENCODE, 0u);
        const size_t rec_req = p16.scratch_bytes(S, CHEETAH_OP_RECOVER, 0u);
        const size_t ver_req = p16.scratch_bytes(S, CHEETAH_OP_VERIFY, 0u);
        const size_t cor_req = p16.scratch_bytes(S, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u);
        const size_t upd_req = p16.scratch_bytes(S, CHEETAH_OP_UPDATE, 8u);
        CHECK(enc_req > 0u && rec_req > 0u && ver_req > 0u && cor_req > 0u);

        const size_t max_req = std::max({enc_req, rec_req, ver_req, cor_req, upd_req}) + 128u;
        cheetah::AlignedBuffer ws(max_req);
        cheetah::AlignedBuffer slab(22u * S);
        cheetah::AlignedBuffer out_buf(6u * S);
        fill_pattern(slab.data(), 16u * S, 0xC5C5ULL);

        const void* oc[16];
        void* rm[6];
        const void* rc[6];
        void* srw[22];
        const void* sro[22];
        for (uint32_t i = 0u; i < 16u; ++i) {
            oc[i] = slab.data() + i * S;
            srw[i] = slab.data() + i * S;
            sro[i] = slab.data() + i * S;
        }
        for (uint32_t r = 0u; r < 6u; ++r) {
            rm[r] = slab.data() + (16u + r) * S;
            rc[r] = rm[r];
            srw[16u + r] = rm[r];
            sro[16u + r] = rm[r];
        }
        // Exact scratch succeeds; 1-byte-short scratch returns CHEETAH_WORKSPACE_TOO_SMALL without mutating outputs!
        CHECK(cheetah_plan_encode(p16.handle(), S, oc, rm, ws.data(), enc_req) == CHEETAH_SUCCESS);
        std::vector<uint8_t> par_snap(slab.data() + 16u * S, slab.data() + 22u * S);
        std::memset(out_buf.data(), 0xEE, 6u * S);

        void* short_rm[6];
        for (uint32_t r = 0u; r < 6u; ++r) short_rm[r] = out_buf.data() + r * S;
        CHECK(cheetah_plan_encode(p16.handle(), S, oc, short_rm, ws.data(), enc_req - 1u) ==
              CHEETAH_WORKSPACE_TOO_SMALL);
        for (size_t b = 0u; b < 6u * S; ++b) CHECK(out_buf.data()[b] == 0xEEu);

        uint8_t valid_sent = 0x5Au;
        CHECK(cheetah_plan_verify(p16.handle(), S, oc, rc, &valid_sent, ws.data(), ver_req - 1u) ==
              CHEETAH_WORKSPACE_TOO_SMALL);
        CHECK(valid_sent == 0x5Au);
        CHECK(cheetah_plan_verify(p16.handle(), S, oc, rc, &valid_sent, ws.data(), ver_req) ==
                  CHEETAH_SUCCESS &&
              valid_sent == 1u);

        uint8_t er1[22]{};
        er1[0] = 1u;
        void* srw_rec[22];
        for (uint32_t i = 0u; i < 22u; ++i) srw_rec[i] = srw[i];
        srw_rec[0] = out_buf.data();
        CHECK(cheetah_plan_recover(p16.handle(), S, srw_rec, er1, CHEETAH_RECOVER_DATA_ONLY,
                                   ws.data(), rec_req - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);
        for (size_t b = 0u; b < S; ++b) CHECK(out_buf.data()[b] == 0xEEu);
        CHECK(cheetah_plan_recover(p16.handle(), S, srw_rec, er1, CHEETAH_RECOVER_DATA_ONLY,
                                   ws.data(), rec_req) == CHEETAH_SUCCESS);
        CHECK(std::memcmp(out_buf.data(), slab.data(), S) == 0);

        uint32_t locs[6] = {0x9999u, 0x9999u, 0x9999u, 0x9999u, 0x9999u, 0x9999u};
        CheetahErrorReport rep = cheetah::make_error_report(locs, 6u);
        rep.num_errors = 0x77u;
        CHECK(cheetah_plan_locate(p16.handle(), S, sro, nullptr, &rep, ws.data(), cor_req - 1u) ==
              CHEETAH_WORKSPACE_TOO_SMALL);
        CHECK(rep.num_errors == 0x77u && locs[0] == 0x9999u);
        CHECK(cheetah_plan_correct(p16.handle(), S, srw, nullptr, CHEETAH_CORRECT_ALL, &rep,
                                   ws.data(), cor_req - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);
        CHECK(rep.num_errors == 0x77u);

        // Mixed-invalid precedence:
        //  (a) Null plan beats invalid size + misaligned workspace
        CHECK(cheetah_plan_encode(nullptr, 0u, oc, rm, ws.data() + 3u, 1u) == CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_recover(nullptr, 0u, srw, er1, 0xFFFFu, ws.data() + 3u, 1u) == CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_correct(nullptr, 0u, srw, er1, 0xFFFFu, &rep, ws.data() + 3u, 1u) ==
              CHEETAH_INVALID_ARGUMENT);
        //  (b) Invalid size (odd 63 B on granularity==2, 0 B, or 64B-aligned > SIZE_MAX/4) beats misaligned/short ws & excess erasures!
        uint8_t er_excess[22]{};
        for (uint32_t i = 0u; i < 7u; ++i) er_excess[i] = 1u;  // 7 > R = 6
        const size_t huge_even_sz = (std::numeric_limits<size_t>::max() / 4u) + 1u;  // 0x4000...00 (divisible by 64 & 2!)
        CHECK((huge_even_sz % p16.granularity()) == 0u && huge_even_sz > (std::numeric_limits<size_t>::max() / 4u));
        for (size_t bad_s : {size_t{0u}, size_t{63u}, huge_even_sz}) {
            CHECK(cheetah_plan_encode(p16.handle(), bad_s, oc, short_rm, ws.data() + 4u, 1u) ==
                  CHEETAH_INVALID_SIZE);
            CHECK(cheetah_plan_verify(p16.handle(), bad_s, oc, rc, &valid_sent, ws.data() + 4u, 1u) ==
                  CHEETAH_INVALID_SIZE);
            CHECK(cheetah_plan_recover(p16.handle(), bad_s, srw, er_excess, CHEETAH_RECOVER_ALL,
                                       ws.data() + 4u, 1u) == CHEETAH_INVALID_SIZE);
            CHECK(cheetah_plan_locate(p16.handle(), bad_s, sro, er_excess, &rep, ws.data() + 4u, 1u) ==
                  CHEETAH_INVALID_SIZE);
            CHECK(cheetah_plan_correct(p16.handle(), bad_s, srw, er_excess, 0x4000u, &rep, ws.data() + 4u, 1u) ==
                  CHEETAH_INVALID_SIZE);
        }
        //  (c) Excess erasures (s = 7 > R = 6) with absent (nullptr, 0), misaligned, or short scratch -> CHEETAH_NEED_MORE_DATA!
        void* srw_ex[22];
        const void* sro_ex[22];
        for (uint32_t i = 0u; i < 22u; ++i) {
            srw_ex[i] = (i < 7u) ? (out_buf.data() + (i % 6u) * S) : srw[i];
            sro_ex[i] = (i < 7u) ? nullptr : sro[i];
        }
        std::memset(out_buf.data(), 0xDD, 6u * S);
        for (std::pair<void*, size_t> bad_ws : {std::pair<void*, size_t>{nullptr, 0u},
                                                std::pair<void*, size_t>{ws.data() + 8u, 1u},
                                                std::pair<void*, size_t>{ws.data(), 1u}}) {
            CHECK(cheetah_plan_recover(p16.handle(), S, srw_ex, er_excess, CHEETAH_RECOVER_DATA_ONLY,
                                       bad_ws.first, bad_ws.second) == CHEETAH_NEED_MORE_DATA);
            CHECK(cheetah_plan_locate(p16.handle(), S, sro_ex, er_excess, &rep,
                                      bad_ws.first, bad_ws.second) == CHEETAH_NEED_MORE_DATA);
            CHECK(cheetah_plan_correct(p16.handle(), S, srw_ex, er_excess, CHEETAH_CORRECT_DATA_ONLY,
                                       &rep, bad_ws.first, bad_ws.second) == CHEETAH_NEED_MORE_DATA);
        }
        for (size_t b = 0u; b < 6u * S; ++b) CHECK(out_buf.data()[b] == 0xDDu);
        //  (d) Misaligned workspace beats workspace-too-small!
        CHECK(cheetah_plan_encode(p16.handle(), S, oc, short_rm, ws.data() + 8u, 1u) == CHEETAH_BAD_ALIGNMENT);
        CHECK(cheetah_plan_recover(p16.handle(), S, srw_rec, er1, 0u, ws.data() + 8u, 1u) ==
              CHEETAH_BAD_ALIGNMENT);
        CHECK(cheetah_plan_locate(p16.handle(), S, sro, nullptr, &rep, ws.data() + 8u, 1u) ==
              CHEETAH_BAD_ALIGNMENT);
        CHECK(cheetah_plan_correct(p16.handle(), S, srw, nullptr, 0u, &rep, ws.data() + 8u, 1u) ==
              CHEETAH_BAD_ALIGNMENT);
        CHECK(std::memcmp(slab.data() + 16u * S, par_snap.data(), 6u * S) == 0);

        //  (e) Zero-parity R == 0 plan contracts (granularity == 1, 0 scratch, excess erasure -> NEED_MORE_DATA)
        cheetah::Plan p_r0(5u, 0u);
        CHECK(p_r0.granularity() == 1u);
        CHECK(p_r0.scratch_bytes(77u, CHEETAH_OP_ALL, 5u) == 0u);
        const void* r0_oc[5] = {oc[0], oc[1], oc[2], oc[3], oc[4]};
        void* r0_srw[5] = {srw[0], srw[1], srw[2], srw[3], srw[4]};
        const void* r0_sro[5] = {sro[0], sro[1], sro[2], sro[3], sro[4]};
        uint8_t r0_no_er[5]{};
        uint8_t r0_er1[5] = {0, 1, 0, 0, 0};
        CHECK(cheetah_plan_encode(p_r0.handle(), 77u, r0_oc, nullptr, nullptr, 0u) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_encode(p_r0.handle(), 0u, r0_oc, nullptr, nullptr, 0u) == CHEETAH_INVALID_SIZE);
        uint8_t r0_valid = 0x77u;
        CHECK(cheetah_plan_verify(p_r0.handle(), 77u, r0_oc, nullptr, &r0_valid, nullptr, 0u) ==
                  CHEETAH_UNSUPPORTED &&
              r0_valid == 0x77u);
        CHECK(cheetah_plan_recover(p_r0.handle(), 77u, r0_srw, r0_no_er, 0u, nullptr, 0u) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_recover(p_r0.handle(), 77u, r0_srw, r0_er1, 0u, nullptr, 0u) ==
              CHEETAH_NEED_MORE_DATA);
        CheetahErrorReport r0_rep = cheetah::make_error_report(nullptr, 0u);
        CHECK(cheetah_plan_locate(p_r0.handle(), 77u, r0_sro, r0_no_er, &r0_rep, nullptr, 0u) ==
              CHEETAH_UNSUPPORTED);
        CHECK(cheetah_plan_correct(p_r0.handle(), 77u, r0_srw, r0_no_er, 0u, &r0_rep, nullptr, 0u) ==
              CHEETAH_UNSUPPORTED);
        CHECK(cheetah_plan_locate(p_r0.handle(), 77u, r0_sro, r0_er1, &r0_rep, nullptr, 0u) ==
              CHEETAH_NEED_MORE_DATA);
        CheetahParityUpdate r0_u = cheetah::make_delta_update(2u, oc[0]);
        CHECK(cheetah_plan_update_parity(p_r0.handle(), 77u, &r0_u, 1u, nullptr, nullptr, 0u) ==
              CHEETAH_SUCCESS);
        CheetahParityUpdate r0_bad_u = cheetah::make_delta_update(5u, oc[0]);
        CHECK(cheetah_plan_update_parity(p_r0.handle(), 77u, &r0_bad_u, 1u, nullptr, nullptr, 0u) ==
              CHEETAH_INVALID_ARGUMENT);
    }

    // C-REJ-1 & C-7: R = 1030 (> 1024 stack threshold) non-monotone duplicate & partial-overlap parity pointers —
    // BOTH workspace (100% 0xA5) AND existing parity bytes MUST remain 100% untouched on rejection!
    {
        cheetah::Plan wplan(4u, 1030u);
        const size_t S = 64u;
        const size_t uws_b = wplan.scratch_bytes(S, CHEETAH_OP_UPDATE, 1u);
        CHECK(uws_b > 0u);
        cheetah::AlignedBuffer uws(uws_b);
        std::memset(uws.data(), 0xA5, uws_b);
        std::vector<uint8_t> delta(S, 0x3Cu);
        std::vector<uint8_t> pslab(1030u * S + 64u);
        fill_pattern(pslab.data(), pslab.size(), 0x71030ULL);
        const std::vector<uint8_t> pslab_snap = pslab;
        std::vector<void*> pptrs(1030u);
        for (uint32_t r = 0u; r < 1030u; ++r) pptrs[r] = pslab.data() + static_cast<size_t>(1029u - r) * S;
        std::swap(pptrs[1u], pptrs[500u]);  // Non-monotone!
        void* saved = pptrs[1029u];
        CheetahParityUpdate u = cheetah::make_delta_update(0u, delta.data());

        // Exact duplicate parity pointer
        pptrs[1029u] = pptrs[17u];
        CHECK(cheetah_plan_update_parity(wplan.handle(), S, &u, 1u, pptrs.data(), uws.data(), uws_b) ==
              CHEETAH_INVALID_ARGUMENT);
        for (size_t b = 0u; b < uws_b; ++b) CHECK(uws.data()[b] == 0xA5u);
        CHECK(std::memcmp(pslab.data(), pslab_snap.data(), pslab.size()) == 0);

        // Partial +32 B parity overlap
        pptrs[1029u] = static_cast<uint8_t*>(pptrs[17u]) + 32u;
        CHECK(cheetah_plan_update_parity(wplan.handle(), S, &u, 1u, pptrs.data(), uws.data(), uws_b) ==
              CHEETAH_INVALID_ARGUMENT);
        for (size_t b = 0u; b < uws_b; ++b) CHECK(uws.data()[b] == 0xA5u);
        CHECK(std::memcmp(pslab.data(), pslab_snap.data(), pslab.size()) == 0);

        pptrs[1029u] = saved;
        CHECK(cheetah_plan_update_parity(wplan.handle(), S, &u, 1u, pptrs.data(), uws.data(), uws_b) ==
              CHEETAH_SUCCESS);
    }

    std::printf("[PASS] Hostile inputs, error codes, overlap & C-REJ-1 R=1030 0xA5 workspace protection\n");
}

// ============================================================================
// 3. Zero Hot-Path Heap Allocations, Shared ThreadPool & Lock-Free Concurrency
// ============================================================================
void test_zero_alloc_thread_pool_and_concurrency() {
    // 1. Strict ScopedZeroAllocCheck across C AND C++20 hot paths!
    {
        cheetah::Options opts;
        opts.num_threads = 2u;
        opts.spin_hold_us = 200u;
        opts.nt_policy = CHEETAH_NT_OFF;
        cheetah::Plan plan(12u, 4u, opts);
        const size_t S = 1024u;
        cheetah::Scratch scratch = plan.make_scratch(S, CHEETAH_OP_ALL, 12u);

        std::vector<cheetah::AlignedBuffer> dbufs, pbufs, outbufs;
        for (uint32_t i = 0u; i < 12u; ++i) {
            dbufs.emplace_back(S);
            fill_pattern(dbufs.back().data(), S, 1000u + i);
            outbufs.emplace_back(S);
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            pbufs.emplace_back(S);
            outbufs.emplace_back(S);
        }
        cheetah::AlignedBuffer delta(S);
        fill_pattern(delta.data(), S, 7777u);

        std::vector<std::span<const uint8_t>> d_spans;
        std::vector<std::span<uint8_t>> p_spans, all_spans;
        for (uint32_t i = 0u; i < 12u; ++i) {
            d_spans.emplace_back(dbufs[i].data(), S);
            all_spans.emplace_back(dbufs[i].data(), S);
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            p_spans.emplace_back(pbufs[r].data(), S);
            all_spans.emplace_back(pbufs[r].data(), S);
        }
        std::array<uint8_t, 16> erased{};
        erased[2] = 1u;
        erased[9] = 1u;
        std::vector<std::span<uint8_t>> rec_spans = all_spans;
        rec_spans[2] = std::span<uint8_t>(outbufs[2].data(), S);
        rec_spans[9] = std::span<uint8_t>(outbufs[9].data(), S);

        // Warm once to fault stacks/caches, then assert 0 heap allocations across ALL 6 operations!
        CHECK(plan.encode(S, d_spans, p_spans, scratch) == CHEETAH_SUCCESS);


        std::array<std::span<const uint8_t>, 4> p_ro_arr = {
            std::span<const uint8_t>(pbufs[0].data(), S),
            std::span<const uint8_t>(pbufs[1].data(), S),
            std::span<const uint8_t>(pbufs[2].data(), S),
            std::span<const uint8_t>(pbufs[3].data(), S),
        };
        std::array<std::span<const uint8_t>, 16> all_ro_arr;
        for (size_t i = 0; i < 12; ++i) all_ro_arr[i] = d_spans[i];
        for (size_t r = 0; r < 4; ++r) all_ro_arr[12 + r] = p_ro_arr[r];
        std::array<uint8_t, 16> no_er{};
        std::array<cheetah::ParityUpdate, 1> upd1 = {cheetah::make_delta_update(0u, delta.data())};

        {
            ScopedZeroAllocCheck guard("Zero-alloc C++20 all 6 operations");
            CHECK(plan.encode(S, d_spans, p_spans, scratch) == CHEETAH_SUCCESS);
            bool valid = false;
            CHECK(plan.verify(S, d_spans, p_ro_arr, valid, scratch) == CHEETAH_SUCCESS && valid);
            CHECK(plan.recover(S, rec_spans, erased, scratch, CHEETAH_RECOVER_DATA_ONLY) == CHEETAH_SUCCESS);
            CHECK(plan.locate(S, all_ro_arr, no_er, scratch) == CHEETAH_SUCCESS &&
                  scratch.error_indices().empty());
            CHECK(plan.correct(S, all_spans, no_er, CHEETAH_CORRECT_DATA_ONLY, scratch) == CHEETAH_SUCCESS);
            CHECK(plan.update_parity(S, upd1, p_spans, scratch) == CHEETAH_SUCCESS);
        }
        CHECK(std::memcmp(outbufs[2].data(), dbufs[2].data(), S) == 0);
        CHECK(std::memcmp(outbufs[9].data(), dbufs[9].data(), S) == 0);

        // Broaden zero-allocation check: actual multi-error + erasure correction, collaborative IRS,
        // unsorted+duplicate batch updates, cross-size reuse (64 -> 1024), and large PHILCH16 256+64!
        CHECK(plan.encode(S, d_spans, p_spans, scratch) == CHEETAH_SUCCESS);
        cheetah::AlignedBuffer d3_ref(S), p1_ref(S);
        std::memcpy(d3_ref.data(), dbufs[3].data(), S);
        std::memcpy(p1_ref.data(), pbufs[1].data(), S);
        std::array<uint8_t, 16> mix_er{};
        mix_er[5] = 1u;
        std::vector<std::span<uint8_t>> corr_spans = all_spans;
        corr_spans[5] = std::span<uint8_t>(outbufs[5].data(), S);
        std::array<cheetah::ParityUpdate, 4> batch4 = {
            cheetah::make_delta_update(7u, delta.data()),
            cheetah::make_replace_update(1u, dbufs[1].data(), delta.data()),
            cheetah::make_delta_update(7u, delta.data()),
            cheetah::make_delta_update(0u, delta.data()),
        };
        {
            ScopedZeroAllocCheck guard("Zero-alloc dirty ECC + collaborative IRS + unsorted/dup updates + cross-size");
            // (a) Real error + erasure locate & correct (e = 1, s = 1 on R = 4)
            dbufs[3].data()[17] ^= 0x7Fu;
            std::memset(outbufs[5].data(), 0xCC, S);
            CHECK(plan.correct(S, corr_spans, mix_er, CHEETAH_CORRECT_ALL, scratch) == CHEETAH_SUCCESS);
            CHECK(scratch.error_indices().size() == 1u && scratch.error_indices()[0] == 3u);
            // (b) Real collaborative IRS correction beyond half-distance (e = 3 > R/2 = 2 on 12+4!)
            for (size_t b = 0u; b < S; ++b) {
                dbufs[0].data()[b] ^= static_cast<uint8_t>(0x11u + b);
                dbufs[4].data()[b] ^= static_cast<uint8_t>(0x37u + b * 3u);
                pbufs[2].data()[b] ^= static_cast<uint8_t>(0x9Du + b * 5u);
            }
            CHECK(plan.correct(S, all_spans, no_er,
                               CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS, scratch) ==
                  CHEETAH_SUCCESS);
            CHECK(scratch.error_indices().size() == 3u);
            // (c) Unsorted + duplicate batch parity update
            CHECK(plan.update_parity(S, batch4, p_spans, scratch) == CHEETAH_SUCCESS);
            // (d) Cross-size smaller S = 64 encode + verify on the same pre-sized Scratch
            CHECK(plan.encode(64u, d_spans, p_spans, scratch) == CHEETAH_SUCCESS);
        }
        CHECK(std::memcmp(dbufs[3].data(), d3_ref.data(), S) == 0);
        CHECK(std::memcmp(outbufs[5].data(), dbufs[5].data(), S) == 0);

        // Large-transform PHILCH16 256+64 zero-alloc encode + verify + recover + Cantor U=32 update
        cheetah::Options o_lch16;
        o_lch16.engine = CHEETAH_ENGINE_PHILCH16;
        o_lch16.num_threads = 2u;
        cheetah::Plan p_lch16(256u, 64u, o_lch16);
        const size_t S16 = 512u;
        cheetah::Scratch sc16 = p_lch16.make_scratch(S16, CHEETAH_OP_ALL, 32u);
        cheetah::AlignedBuffer slab16((256u + 64u) * S16), rec16_out(4u * S16), dlt16(S16);
        fill_pattern(slab16.data(), 256u * S16, 0x25664ULL);
        fill_pattern(dlt16.data(), S16, 0xD16ULL);
        std::vector<const void*> oc16(256u), pc16(64u);
        std::vector<void*> pm16(64u), srw16(320u);
        std::vector<uint8_t> er16(320u, 0u);
        for (uint32_t i = 0u; i < 256u; ++i) {
            oc16[i] = slab16.data() + static_cast<size_t>(i) * S16;
            srw16[i] = slab16.data() + static_cast<size_t>(i) * S16;
        }
        for (uint32_t r = 0u; r < 64u; ++r) {
            pm16[r] = slab16.data() + static_cast<size_t>(256u + r) * S16;
            pc16[r] = pm16[r];
            srw16[256u + r] = pm16[r];
        }
        er16[0] = er16[77] = er16[255] = 1u;
        srw16[0] = rec16_out.data();
        srw16[77] = rec16_out.data() + S16;
        srw16[255] = rec16_out.data() + 2u * S16;
        std::array<CheetahParityUpdate, 32> upd32{};
        for (uint32_t u = 0u; u < 32u; ++u) {
            upd32[u] = cheetah::make_delta_update((31u - u) * 7u, dlt16.data());
        }
        // Warm once, then guard
        CHECK(p_lch16.encode(S16, oc16.data(), pm16.data(), sc16) == CHEETAH_SUCCESS);
        {
            ScopedZeroAllocCheck guard16("Zero-alloc PHILCH16 256+64 encode/verify/recover/Cantor-U32");
            CHECK(p_lch16.encode(S16, oc16.data(), pm16.data(), sc16) == CHEETAH_SUCCESS);
            bool v16 = false;
            CHECK(p_lch16.verify(S16, oc16.data(), pc16.data(), v16, sc16) == CHEETAH_SUCCESS && v16);
            CHECK(p_lch16.recover(S16, srw16.data(), er16.data(), sc16, CHEETAH_RECOVER_DATA_ONLY) ==
                  CHEETAH_SUCCESS);
            CHECK(p_lch16.update_parity(S16, upd32.data(), 32u, pm16.data(), sc16) == CHEETAH_SUCCESS);
        }
        CHECK(std::memcmp(rec16_out.data(), slab16.data(), S16) == 0);
        CHECK(std::memcmp(rec16_out.data() + S16, slab16.data() + 77u * S16, S16) == 0);
        CHECK(std::memcmp(rec16_out.data() + 2u * S16, slab16.data() + 255u * S16, S16) == 0);
    }

    // 2. C-30 synchronized-barrier multi-thread concurrency across shared ThreadPool plans + shared 1T plan,
    //    exercising concurrent encode, verify, recover, locate, correct (incl. collaborative IRS), & update_parity!
    {
        cheetah::ThreadPool shared_pool(4u, CHEETAH_SPIN_HOLD_OFF);
        CHECK(shared_pool.num_threads() >= 1u);

        cheetah::Options o1, o2, o_1t;
        o1.pool = shared_pool.handle();
        o2.pool = shared_pool.handle();
        o2.engine = CHEETAH_ENGINE_PHILCH16;
        o_1t.num_threads = 1u;
        o_1t.pool = nullptr;
        const cheetah::Plan plan_a(16u, 6u, o1);
        const cheetah::Plan plan_b(32u, 8u, o2);
        const cheetah::Plan plan_1t(12u, 6u, o_1t);

        constexpr uint32_t kCallers = 8u;
        std::atomic<uint32_t> ready{0u};
        std::atomic<bool> start_go{false};
        std::vector<std::thread> callers;
        for (uint32_t tid = 0u; tid < kCallers; ++tid) {
            callers.emplace_back([&, tid]() {
                const cheetah::Plan& pl = (tid % 3u == 0u) ? plan_a : ((tid % 3u == 1u) ? plan_b : plan_1t);
                const uint32_t K = pl.original_count();
                const uint32_t R = pl.recovery_count();
                const uint32_t N = K + R;
                const size_t S = 2048u;
                cheetah::Scratch sc = pl.make_scratch(S, CHEETAH_OP_ALL, 4u);
                cheetah::AlignedBuffer truth(static_cast<size_t>(N) * S);
                cheetah::AlignedBuffer work(static_cast<size_t>(N) * S);
                cheetah::AlignedBuffer out0(S), dlt(S);
                fill_pattern(truth.data(), static_cast<size_t>(K) * S, 0xABC000ULL + tid * 97u);
                fill_pattern(dlt.data(), S, 0xD17000ULL + tid * 31u);

                std::vector<const void*> oc(K), pc(R), sro(N);
                std::vector<void*> pm(R), srw(N);
                std::vector<uint8_t> er(N, 0u);
                for (uint32_t i = 0u; i < K; ++i) oc[i] = truth.data() + static_cast<size_t>(i) * S;
                for (uint32_t r = 0u; r < R; ++r) {
                    pm[r] = truth.data() + static_cast<size_t>(K + r) * S;
                    pc[r] = pm[r];
                }
                for (uint32_t i = 0u; i < N; ++i) {
                    srw[i] = work.data() + static_cast<size_t>(i) * S;
                    sro[i] = srw[i];
                }

                // Synchronized start barrier so all 8 threads hit the shared plans & pool simultaneously!
                if (ready.fetch_add(1u, std::memory_order_acq_rel) + 1u == kCallers) {
                    start_go.store(true, std::memory_order_release);
                } else {
                    while (!start_go.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                }

                for (int iter = 0; iter < 5; ++iter) {
                    CHECK(pl.encode(S, oc.data(), pm.data(), sc) == CHEETAH_SUCCESS);
                    bool valid = false;
                    CHECK(pl.verify(S, oc.data(), pc.data(), valid, sc) == CHEETAH_SUCCESS && valid);

                    // Recovery
                    std::memcpy(work.data(), truth.data(), static_cast<size_t>(N) * S);
                    const uint32_t lost = (tid + static_cast<uint32_t>(iter)) % K;
                    std::fill(er.begin(), er.end(), uint8_t{0u});
                    er[lost] = 1u;
                    void* saved = srw[lost];
                    std::memset(out0.data(), 0x5A, S);
                    srw[lost] = out0.data();
                    CHECK(pl.recover(S, srw.data(), er.data(), sc,
                                     CHEETAH_RECOVER_DATA_ONLY | CHEETAH_FLAG_PREVALIDATED) == CHEETAH_SUCCESS);
                    CHECK(std::memcmp(out0.data(), truth.data() + static_cast<size_t>(lost) * S, S) == 0);
                    srw[lost] = saved;

                    // Concurrent Shard-EC locate + correct (2 unknown errors + 1 erasure; 2*2 + 1 = 5 <= R)
                    std::memcpy(work.data(), truth.data(), static_cast<size_t>(N) * S);
                    const uint32_t e0 = (tid * 3u + static_cast<uint32_t>(iter)) % K;
                    const uint32_t e1 = K + (static_cast<uint32_t>(iter) % R);
                    const uint32_t er_idx = (e0 + 5u) % K;
                    std::fill(er.begin(), er.end(), uint8_t{0u});
                    er[er_idx] = 1u;
                    std::memset(work.data() + static_cast<size_t>(er_idx) * S, 0xEE, S);
                    for (size_t b = 0u; b < S; ++b) {
                        work.data()[static_cast<size_t>(e0) * S + b] ^= static_cast<uint8_t>(0x33u + b);
                        work.data()[static_cast<size_t>(e1) * S + b] ^= static_cast<uint8_t>(0x77u + b * 3u);
                    }
                    uint32_t locs[8]{};
                    CheetahErrorReport lrep = cheetah::make_error_report(locs, 8u);
                    CHECK(pl.locate(S, sro.data(), er.data(), lrep, sc) == CHEETAH_SUCCESS);
                    CHECK(lrep.num_errors == 2u && lrep.num_erasures == 1u);
                    CheetahErrorReport crep = cheetah::make_error_report(locs, 8u);
                    CHECK(pl.correct(S, srw.data(), er.data(), CHEETAH_CORRECT_ALL, &crep, sc) == CHEETAH_SUCCESS);
                    CHECK(std::memcmp(work.data(), truth.data(), static_cast<size_t>(N) * S) == 0);

                    // R2-P1-26 (a) & R3-P1-28: Concurrent update_parity (delta verified against fresh encode,
                    // then replace round-trip back to truth)!
                    dlt.data()[0] |= 1u;  // Guarantee non-zero delta so no-op update_parity cannot pass!
                    std::memcpy(work.data(), truth.data(), static_cast<size_t>(N) * S);
                    std::vector<void*> work_pm(R);
                    for (uint32_t r = 0u; r < R; ++r) work_pm[r] = work.data() + static_cast<size_t>(K + r) * S;
                    const uint32_t upd_idx = (tid * 5u + static_cast<uint32_t>(iter)) % K;
                    for (size_t b = 0u; b < S; ++b) {
                        out0.data()[b] = static_cast<uint8_t>(
                            truth.data()[static_cast<size_t>(upd_idx) * S + b] ^ dlt.data()[b]);
                    }
                    const CheetahParityUpdate u_delta = cheetah::make_delta_update(upd_idx, dlt.data());
                    CHECK(pl.update_parity(S, &u_delta, 1u, work_pm.data(), sc) == CHEETAH_SUCCESS);
                    {
                        std::vector<const void*> oc_mod = oc;
                        oc_mod[upd_idx] = out0.data();
                        cheetah::AlignedBuffer fresh_par(static_cast<size_t>(R) * S);
                        std::vector<void*> fresh_pm(R);
                        for (uint32_t r = 0u; r < R; ++r) fresh_pm[r] = fresh_par.data() + static_cast<size_t>(r) * S;
                        CHECK(pl.encode(S, oc_mod.data(), fresh_pm.data(), sc) == CHEETAH_SUCCESS);
                        CHECK(std::memcmp(work.data() + static_cast<size_t>(K) * S,
                                          fresh_par.data(), static_cast<size_t>(R) * S) == 0);
                        CHECK(std::memcmp(work.data() + static_cast<size_t>(K) * S,
                                          truth.data() + static_cast<size_t>(K) * S,
                                          static_cast<size_t>(R) * S) != 0);
                    }
                    const CheetahParityUpdate u_back = cheetah::make_replace_update(
                        upd_idx, out0.data(), truth.data() + static_cast<size_t>(upd_idx) * S);
                    CHECK(pl.update_parity(S, &u_back, 1u, work_pm.data(), sc) == CHEETAH_SUCCESS);
                    CHECK(std::memcmp(work.data() + static_cast<size_t>(K) * S,
                                      truth.data() + static_cast<size_t>(K) * S,
                                      static_cast<size_t>(R) * S) == 0);

                    // R2-P1-26 (b): Concurrent Collaborative IRS beyond half-distance (e = R/2 + 1 <= R - 1)!
                    std::memcpy(work.data(), truth.data(), static_cast<size_t>(N) * S);
                    const uint32_t e_irs = (R / 2u) + 1u;  // 4 for R=6, 5 for R=8
                    for (uint32_t ei = 0u; ei < e_irs; ++ei) {
                        const uint32_t slot = (tid + static_cast<uint32_t>(iter) * 3u + ei * 2u) % N;
                        uint8_t* sp = work.data() + static_cast<size_t>(slot) * S;
                        for (size_t b = 0u; b < S; ++b) {
                            uint64_t z = (static_cast<uint64_t>(tid + 1u) << 40u) ^
                                         (static_cast<uint64_t>(ei + 1u) << 24u) ^
                                         (static_cast<uint64_t>(iter + 1u) << 16u) ^ b;
                            z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
                            z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
                            sp[b] ^= static_cast<uint8_t>((z & 0xFEu) | 1u);
                        }
                    }
                    CheetahErrorReport irep = cheetah::make_error_report(locs, 8u);
                    CHECK(pl.correct(S, srw.data(), nullptr,
                                     CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                     &irep, sc) == CHEETAH_SUCCESS);
                    CHECK(irep.num_errors == e_irs);
                    CHECK(std::memcmp(work.data(), truth.data(), static_cast<size_t>(N) * S) == 0);
                }
            });
        }
        for (auto& th : callers) th.join();
    }

    std::printf("[PASS] Zero hot-path allocations, shared ThreadPool & 8-caller lock-free concurrency\n");
}

// ============================================================================
// 4. Multi-ISA Differential Parity, All 4 Concrete Engines & Extreme Scale
// ============================================================================
void test_multi_isa_engines_and_extreme_scale(const std::vector<CheetahCpuIsa>& host_isas) {
    // 0. Independent 0x11D GF(2^8) + PMULL.P8 deferred-reduction oracle & canonical impulse vectors!
    {
        auto gf256_mul_ref = [](uint8_t a, uint8_t b) noexcept -> uint8_t {
            uint8_t p = 0u;
            for (int bit = 0; bit < 8; ++bit) {
                if ((b & 1u) != 0u) p ^= a;
                const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
                a = static_cast<uint8_t>(a << 1u);
                if (hi != 0u) a ^= 0x1Du;
                b >>= 1u;
            }
            return p;
        };
        auto pmull_p8_ref = [](uint8_t a, uint8_t b) noexcept -> uint16_t {
            uint16_t acc = 0u;
            for (int bit = 0; bit < 8; ++bit) {
                if (((b >> bit) & 1u) != 0u) {
                    acc ^= static_cast<uint16_t>(static_cast<uint16_t>(a) << bit);
                }
            }
            return acc;
        };
        auto poly_mod_0x11d = [](uint16_t p) noexcept -> uint8_t {
            for (int bit = 14; bit >= 8; --bit) {
                if (((p >> bit) & 1u) != 0u) p ^= static_cast<uint16_t>(0x11Du << (bit - 8));
            }
            return static_cast<uint8_t>(p & 0xFFu);
        };
        std::array<uint8_t, 16> red_lo{}, red_hi{};
        for (uint32_t n = 0u; n < 16u; ++n) {
            red_lo[n] = gf256_mul_ref(0x1Du, static_cast<uint8_t>(n));
            red_hi[n] = gf256_mul_ref(0x1Du, static_cast<uint8_t>(n << 4u));
        }
        auto reduce_0x11d_tbl = [&](uint16_t p) noexcept -> uint8_t {
            const uint8_t lo = static_cast<uint8_t>(p & 0xFFu);
            const uint8_t hi = static_cast<uint8_t>(p >> 8u);
            return static_cast<uint8_t>(lo ^ red_lo[hi & 0x0Fu] ^ red_hi[hi >> 4u]);
        };
        for (uint32_t a = 0u; a < 256u; ++a) {
            for (uint32_t b = 0u; b < 256u; ++b) {
                const uint8_t want = gf256_mul_ref(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
                const uint16_t prod = pmull_p8_ref(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
                CHECK((prod & 0x8000u) == 0u && reduce_0x11d_tbl(prod) == want);
            }
        }
        for (uint32_t acc = 0u; acc < 32768u; ++acc) {
            CHECK(reduce_0x11d_tbl(static_cast<uint16_t>(acc)) == poly_mod_0x11d(static_cast<uint16_t>(acc)));
        }

        // Canonical 0x11D GF256_LCH 200+50 impulse (D_0[0] = 1 -> P_0[0] == 0xEC) + E_d = 13 > 12 mixed RECOVER_ALL!
        {
            const uint32_t K = 200u, R = 50u, N = 250u;
            const size_t S = 64u;
            cheetah::AlignedBuffer orig_imp(static_cast<size_t>(K) * S);
            orig_imp.zero();
            orig_imp.data()[0] = 0x01u;
            std::vector<const void*> op(K);
            for (uint32_t i = 0u; i < K; ++i) op[i] = orig_imp.data() + static_cast<size_t>(i) * S;
            cheetah::AlignedBuffer ref_rec(static_cast<size_t>(R) * S);
            cheetah::AlignedBuffer cur_rec(static_cast<size_t>(R) * S);
            bool have_ref = false;
            for (CheetahCpuIsa isa : host_isas) {
                for (uint32_t nt : {1u, 4u}) {
                    CheetahOptions opts = cheetah_options_default();
                    opts.engine = CHEETAH_ENGINE_GF256_LCH;
                    opts.cpu_isa = isa;
                    opts.num_threads = nt;
                    cheetah::Plan plan(K, R, opts);
                    cheetah::Scratch sc = plan.make_scratch(S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER);
                    uint8_t* pbase = have_ref ? cur_rec.data() : ref_rec.data();
                    std::vector<void*> rp(R);
                    for (uint32_t r = 0u; r < R; ++r) rp[r] = pbase + static_cast<size_t>(r) * S;
                    CHECK(plan.encode(S, op.data(), rp.data(), sc) == CHEETAH_SUCCESS);
                    CHECK(pbase[0] == 0xECu);
                    for (size_t b = 1u; b < S; ++b) CHECK(pbase[b] == 0x00u);
                    if (have_ref) {
                        CHECK(std::memcmp(ref_rec.data(), cur_rec.data(), ref_rec.size()) == 0);
                    } else {
                        have_ref = true;
                    }

                    const uint32_t ld_13[13] = {0u, 1u, 15u, 31u, 50u, 63u, 64u, 99u, 127u, 128u, 150u, 175u, 199u};
                    cheetah::AlignedBuffer out_d(13u * S), out_p(2u * S);
                    out_d.zero();
                    out_p.zero();
                    std::vector<void*> srw(N);
                    std::vector<uint8_t> er(N, 0u);
                    for (uint32_t i = 0u; i < K; ++i) srw[i] = orig_imp.data() + static_cast<size_t>(i) * S;
                    for (uint32_t r = 0u; r < R; ++r) srw[K + r] = ref_rec.data() + static_cast<size_t>(r) * S;
                    for (uint32_t i = 0u; i < 13u; ++i) {
                        er[ld_13[i]] = 1u;
                        srw[ld_13[i]] = out_d.data() + static_cast<size_t>(i) * S;
                    }
                    er[K + 0u] = 1u;  srw[K + 0u] = out_p.data();
                    er[K + 49u] = 1u; srw[K + 49u] = out_p.data() + S;
                    CHECK(plan.recover(S, srw.data(), er.data(), sc, CHEETAH_RECOVER_ALL) == CHEETAH_SUCCESS);
                    for (uint32_t i = 0u; i < 13u; ++i) {
                        CHECK(std::memcmp(srw[ld_13[i]], op[ld_13[i]], S) == 0);
                    }
                    CHECK(out_p.data()[0] == 0xECu);
                    CHECK(std::memcmp(out_p.data(), ref_rec.data(), S) == 0);
                    CHECK(std::memcmp(out_p.data() + S, ref_rec.data() + 49u * S, S) == 0);
                }
            }
        }

        // Canonical 0x11D Normalized Cauchy DIRECT 60+4 impulse at D_32 -> {0x01, 0xFE, 0xD1, 0xE3}!
        {
            const uint32_t K = 60u, R = 4u;
            const size_t S = 64u;
            cheetah::AlignedBuffer orig_imp(static_cast<size_t>(K) * S);
            orig_imp.zero();
            orig_imp.data()[32u * S] = 0x01u;
            std::vector<const void*> op(K);
            for (uint32_t i = 0u; i < K; ++i) op[i] = orig_imp.data() + static_cast<size_t>(i) * S;
            cheetah::AlignedBuffer rec_imp(static_cast<size_t>(R) * S);
            std::vector<void*> rp(R);
            for (uint32_t r = 0u; r < R; ++r) rp[r] = rec_imp.data() + static_cast<size_t>(r) * S;
            const uint8_t exp_d32[4] = {0x01u, 0xFEu, 0xD1u, 0xE3u};
            for (CheetahCpuIsa isa : host_isas) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_DIRECT;
                opts.cpu_isa = isa;
                cheetah::Plan plan(K, R, opts);
                cheetah::Scratch sc = plan.make_scratch(S, CHEETAH_OP_ENCODE);
                rec_imp.zero();
                CHECK(plan.encode(S, op.data(), rp.data(), sc) == CHEETAH_SUCCESS);
                for (uint32_t r = 0u; r < R; ++r) {
                    CHECK(rec_imp.data()[r * S] == exp_d32[r]);
                    for (size_t b = 1u; b < S; ++b) CHECK(rec_imp.data()[r * S + b] == 0x00u);
                }
            }
        }
    }

    struct Shape {
        uint32_t K, R;
        size_t S;
        CheetahEngine eng;
        CheetahEngine exp_resolved;
    };
    const Shape shapes[] = {
        {10u, 1u, 137u, CHEETAH_ENGINE_DIRECT, CHEETAH_ENGINE_DIRECT},           // RAID-5 arbitrary 1B S
        {10u, 2u, 513u, CHEETAH_ENGINE_DIRECT, CHEETAH_ENGINE_DIRECT},           // RAID-6 arbitrary 1B S
        {10u, 4u, 923u, CHEETAH_ENGINE_DIRECT, CHEETAH_ENGINE_DIRECT},           // Direct GF8 0-scratch verify (C-33)
        {10u, 6u, 1408u, CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_GF256_LCH},         // C-16: AUTO 10+6 -> GF256_LCH!
        {21u, 8u, 1025u, CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_GF256_LCH},         // C-16: 21+8 cross-ISA direct/FFT
        {22u, 8u, 1025u, CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_GF256_LCH},         // C-16: 22+8 cross-ISA direct/FFT
        {23u, 8u, 1025u, CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_GF256_LCH},         // C-16: 23+8 cross-ISA direct/FFT
        {24u, 8u, 1025u, CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_GF256_LCH},         // C-16: 24+8 cross-ISA direct/FFT
        {23u, 7u, 513u, CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_GF256_LCH},          // C-16: 23+7 cross-ISA direct/FFT
        {24u, 7u, 513u, CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_GF256_LCH},          // C-16: 24+7 cross-ISA direct/FFT
        {48u, 16u, 1024u, CHEETAH_ENGINE_GF256_LCH, CHEETAH_ENGINE_GF256_LCH},   // GF256_LCH HighRate
        {196u, 50u, 512u, CHEETAH_ENGINE_GF256_LCH, CHEETAH_ENGINE_GF256_LCH},   // GF256_LCH Spillover
        {12u, 50u, 512u, CHEETAH_ENGINE_GF256_LCH, CHEETAH_ENGINE_GF256_LCH},    // GF256_LCH LowRate
        {248u, 8u, 65u, CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_GF256_LCH},          // Boundary N = 256 (GF8, gran=1)
        {249u, 8u, 66u, CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_PHILCH16},           // Boundary N = 257 (GF16, gran=2)
        {260u, 12u, 66u, CHEETAH_ENGINE_DIRECT, CHEETAH_ENGINE_DIRECT},          // Direct GF(2^16) 0-scratch verify
        {256u, 64u, 1026u, CHEETAH_ENGINE_PHILCH16, CHEETAH_ENGINE_PHILCH16},    // PHILCH16 HighRate 2B S
        {16u, 260u, 258u, CHEETAH_ENGINE_PHILCH16, CHEETAH_ENGINE_PHILCH16},     // PHILCH16 LowRate 2B S
        {65532u, 4u, 66u, CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_PHILCH16},         // Boundary N = 65536 (GF16, gran=2)
        {65533u, 4u, 68u, CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_PHILCH32},         // Boundary N = 65537 (GF32, gran=4)
        {65537u, 4u, 68u, CHEETAH_ENGINE_PHILCH32, CHEETAH_ENGINE_PHILCH32},     // PHILCH32 HighRate 4B S
    };

    for (const auto& sh : shapes) {
        const uint32_t N = sh.K + sh.R;
        cheetah::AlignedBuffer orig(static_cast<size_t>(sh.K) * sh.S);
        fill_pattern(orig.data(), static_cast<size_t>(sh.K) * sh.S, 0x7000ULL + sh.K * 31u + sh.R);
        cheetah::AlignedBuffer ref_par(static_cast<size_t>(sh.R) * sh.S);
        cheetah::AlignedBuffer cur_par(static_cast<size_t>(sh.R) * sh.S);
        cheetah::AlignedBuffer out_rec(static_cast<size_t>(sh.R) * sh.S);

        std::vector<const void*> oc(sh.K);
        for (uint32_t i = 0u; i < sh.K; ++i) oc[i] = orig.data() + static_cast<size_t>(i) * sh.S;

        bool have_ref = false;
        for (size_t idx = 0u; idx < host_isas.size(); ++idx) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = sh.eng;
            opts.cpu_isa = host_isas[idx];
            cheetah::Plan plan(sh.K, sh.R, opts);
            CHECK(plan.isa() == host_isas[idx]);
            CHECK(plan.engine() == sh.exp_resolved);
            if (N == 256u) CHECK(plan.granularity() == 1u);
            if (N == 257u || N == 65536u) {
                CHECK(plan.granularity() == 2u);
                size_t dummy_b = 0u;
                CHECK(plan.scratch_bytes(65u, CHEETAH_OP_ENCODE, 0u, dummy_b) == CHEETAH_INVALID_SIZE);
            }
            if (N == 65537u) {
                CHECK(plan.granularity() == 4u);
                size_t dummy_b = 0u;
                CHECK(plan.scratch_bytes(66u, CHEETAH_OP_ENCODE, 0u, dummy_b) == CHEETAH_INVALID_SIZE);
            }
            const size_t ver_req = plan.scratch_bytes(sh.S, CHEETAH_OP_VERIFY, 0u);
            if (sh.exp_resolved == CHEETAH_ENGINE_DIRECT) {
                CHECK(ver_req == 0u);
            }
            cheetah::Scratch sc = plan.make_scratch(sh.S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER | CHEETAH_OP_VERIFY);

            uint8_t* pbase = (!have_ref) ? ref_par.data() : cur_par.data();
            std::memset(pbase, 0xCC, static_cast<size_t>(sh.R) * sh.S);
            std::vector<void*> pm(sh.R);
            std::vector<const void*> pc(sh.R);
            for (uint32_t r = 0u; r < sh.R; ++r) {
                pm[r] = pbase + static_cast<size_t>(r) * sh.S;
                pc[r] = pm[r];
            }
            CHECK(plan.encode(sh.S, oc.data(), pm.data(), sc) == CHEETAH_SUCCESS);
            if (have_ref) {
                CHECK(std::memcmp(cur_par.data(), ref_par.data(), static_cast<size_t>(sh.R) * sh.S) == 0);
            } else {
                have_ref = true;
            }
            bool valid = false;
            // C-33: Explicitly verify clean AND terminal-byte (S - 1) corrupt stripes, passing
            // nullptr / 0 workspace whenever ver_req == 0 (DIRECT GF8 & DIRECT GF16)!
            if (ver_req == 0u) {
                uint8_t v_c = 0u;
                CHECK(cheetah_plan_verify(plan.handle(), sh.S, oc.data(), pc.data(), &v_c, nullptr, 0u) ==
                          CHEETAH_SUCCESS &&
                      v_c == 1u);
                pbase[static_cast<size_t>(sh.R - 1u) * sh.S + (sh.S - 1u)] ^= 0x01u;
                v_c = 1u;
                CHECK(cheetah_plan_verify(plan.handle(), sh.S, oc.data(), pc.data(), &v_c, nullptr, 0u) ==
                          CHEETAH_SUCCESS &&
                      v_c == 0u);
                pbase[static_cast<size_t>(sh.R - 1u) * sh.S + (sh.S - 1u)] ^= 0x01u;
                orig.data()[static_cast<size_t>(sh.K - 1u) * sh.S + (sh.S - 1u)] ^= 0x80u;
                v_c = 1u;
                CHECK(cheetah_plan_verify(plan.handle(), sh.S, oc.data(), pc.data(), &v_c, nullptr, 0u) ==
                          CHEETAH_SUCCESS &&
                      v_c == 0u);
                orig.data()[static_cast<size_t>(sh.K - 1u) * sh.S + (sh.S - 1u)] ^= 0x80u;
            } else {
                CHECK(plan.verify(sh.S, oc.data(), pc.data(), valid, sc) == CHEETAH_SUCCESS && valid);
                pbase[static_cast<size_t>(sh.R - 1u) * sh.S + (sh.S - 1u)] ^= 0x01u;
                valid = true;
                CHECK(plan.verify(sh.S, oc.data(), pc.data(), valid, sc) == CHEETAH_SUCCESS && !valid);
                pbase[static_cast<size_t>(sh.R - 1u) * sh.S + (sh.S - 1u)] ^= 0x01u;
            }

            const uint32_t ecnt = std::min<uint32_t>({sh.K, sh.R, 4u});
            std::vector<void*> srw(N);
            std::vector<uint8_t> er(N, 0u);
            for (uint32_t i = 0u; i < sh.K; ++i) srw[i] = orig.data() + static_cast<size_t>(i) * sh.S;
            for (uint32_t r = 0u; r < sh.R; ++r) srw[sh.K + r] = pbase + static_cast<size_t>(r) * sh.S;
            for (uint32_t e = 0u; e < ecnt; ++e) {
                const uint32_t slot = (e * 17u) % sh.K;
                if (!er[slot]) {
                    er[slot] = 1u;
                    uint8_t* dst = out_rec.data() + static_cast<size_t>(e) * sh.S;
                    std::memset(dst, 0x5A, sh.S);
                    srw[slot] = dst;
                }
            }
            CHECK(plan.recover(sh.S, srw.data(), er.data(), sc, CHEETAH_RECOVER_DATA_ONLY) == CHEETAH_SUCCESS);
            for (uint32_t i = 0u; i < sh.K; ++i) {
                if (er[i]) {
                    CHECK(std::memcmp(srw[i], orig.data() + static_cast<size_t>(i) * sh.S, sh.S) == 0);
                }
            }
        }
    }

    // Extreme-scale N = 16,777,216 (PHILCH32 maximum capacity) plan + scratch sizing check
    if constexpr (sizeof(size_t) >= 8u) {
        if (!test_under_sanitizer()) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_PHILCH32;
            CheetahPlan* p16m = nullptr;
            const CheetahResult rc = cheetah_plan_create(16777200u, 16u, &opts, &p16m);
            CHECK(rc == CHEETAH_SUCCESS && p16m != nullptr);
            CHECK(cheetah_plan_engine(p16m) == CHEETAH_ENGINE_PHILCH32);
            CHECK(cheetah_plan_granularity(p16m) == 4u);
            size_t ws16m = 0u;
            CHECK(cheetah_plan_scratch_bytes(p16m, 64u, CHEETAH_OP_ENCODE, 0u, &ws16m) == CHEETAH_SUCCESS);
            CHECK(ws16m > 0u);
            cheetah_plan_destroy(p16m);
        }
    }

    std::printf("[PASS] Multi-ISA cross-backend parity across %zu ISAs, 4 engines & N=16,777,216\n",
                host_isas.size());
}

// ============================================================================
// 5. Frozen Golden Wire Vectors (tests/wire_vectors.json — UNTOUCHED)
// ============================================================================
void test_frozen_golden_wire_vectors(const std::vector<CheetahCpuIsa>& host_isas) {
    struct Sha256 {
        uint32_t s[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        uint8_t buf[64]{};
        size_t len = 0u;
        uint64_t bits = 0u;
        static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }
        void compress(const uint8_t blk[64]) noexcept {
            static constexpr uint32_t K256[64] = {
                0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
                0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
                0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
                0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
                0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
                0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
                0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
                0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
            };
            uint32_t w[64];
            for (int i = 0; i < 16; ++i) {
                w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                       (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
            }
            for (int i = 16; i < 64; ++i) {
                const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
                const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16] + s0 + w[i - 7] + s1;
            }
            uint32_t a = s[0], b = s[1], c = s[2], d = s[3], e = s[4], f = s[5], g = s[6], h = s[7];
            for (int i = 0; i < 64; ++i) {
                const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                const uint32_t ch = (e & f) ^ ((~e) & g);
                const uint32_t t1 = h + S1 + ch + K256[i] + w[i];
                const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                const uint32_t t2 = S0 + maj;
                h = g; g = f; f = e; e = d + t1;
                d = c; c = b; b = a; a = t1 + t2;
            }
            s[0] += a; s[1] += b; s[2] += c; s[3] += d;
            s[4] += e; s[5] += f; s[6] += g; s[7] += h;
        }
        void update(const uint8_t* p, size_t n) noexcept {
            bits += uint64_t(n) * 8ull;
            while (n > 0u) {
                const size_t take = std::min<size_t>(64u - len, n);
                std::memcpy(buf + len, p, take);
                len += take; p += take; n -= take;
                if (len == 64u) { compress(buf); len = 0u; }
            }
        }
        std::string hex() noexcept {
            const uint8_t pad = 0x80u;
            update(&pad, 1u);
            bits -= 8ull;
            while (len != 56u) {
                buf[len++] = 0u;
                if (len == 64u) { compress(buf); len = 0u; }
            }
            for (int i = 7; i >= 0; --i) buf[len++] = static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu);
            compress(buf);
            char out[65];
            for (int i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", s[i]);
            out[64] = '\0';
            return std::string(out);
        }
    };

    auto bytes_to_hex = [](const uint8_t* p, size_t n) -> std::string {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(n * 2u, '\0');
        for (size_t i = 0u; i < n; ++i) {
            out[i * 2u] = kHex[p[i] >> 4u];
            out[i * 2u + 1u] = kHex[p[i] & 0x0Fu];
        }
        return out;
    };
    auto extract_str = [](const std::string& obj, const char* key) -> std::string {
        const std::string pat = std::string("\"") + key + "\"";
        const size_t kpos = obj.find(pat);
        CHECK(kpos != std::string::npos);
        const size_t colon = obj.find(':', kpos + pat.size());
        const size_t q0 = obj.find('"', colon + 1u);
        const size_t q1 = obj.find('"', q0 + 1u);
        CHECK(q0 != std::string::npos && q1 != std::string::npos);
        return obj.substr(q0 + 1u, q1 - q0 - 1u);
    };
    auto extract_u64 = [](const std::string& obj, const char* key) -> uint64_t {
        const std::string pat = std::string("\"") + key + "\"";
        const size_t kpos = obj.find(pat);
        CHECK(kpos != std::string::npos);
        size_t pos = obj.find(':', kpos + pat.size()) + 1u;
        while (pos < obj.size() && (obj[pos] == ' ' || obj[pos] == '\t' || obj[pos] == '\n' || obj[pos] == '\r')) ++pos;
        uint64_t acc = 0u;
        while (pos < obj.size() && obj[pos] >= '0' && obj[pos] <= '9') {
            acc = acc * 10ull + static_cast<uint64_t>(obj[pos++] - '0');
        }
        return acc;
    };

    namespace fs = std::filesystem;
    const fs::path search_paths[] = {
        fs::path(__FILE__).parent_path() / "wire_vectors.json",
        fs::path("tests/wire_vectors.json"),
        fs::path("../tests/wire_vectors.json"),
    };
    std::string raw_json;
    for (const fs::path& cand : search_paths) {
        std::ifstream ifs(cand, std::ios::in | std::ios::binary);
        if (ifs.good()) {
            raw_json.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
            if (!raw_json.empty()) break;
        }
    }
    CHECK(!raw_json.empty());

    // Validate format_version == 1
    CHECK(extract_u64(raw_json, "format_version") == 1u);

    auto extract_opt_str = [](const std::string& obj, const char* key) -> std::string {
        const std::string pat = std::string("\"") + key + "\"";
        const size_t kpos = obj.find(pat);
        if (kpos == std::string::npos) return {};
        const size_t colon = obj.find(':', kpos + pat.size());
        const size_t q0 = obj.find('"', colon + 1u);
        const size_t q1 = obj.find('"', q0 + 1u);
        CHECK(q0 != std::string::npos && q1 != std::string::npos);
        return obj.substr(q0 + 1u, q1 - q0 - 1u);
    };

    struct Vec {
        std::string name, engine, resolved_engine, sha256, head32, tail32, parity_hex;
        uint32_t k, r, seed;
        size_t shard_bytes;
    };
    std::vector<Vec> vecs;
    std::set<std::string> seen_names;
    size_t parity_hex_vec_count = 0u;
    const size_t arr_pos = raw_json.find("\"vectors\"");
    CHECK(arr_pos != std::string::npos);
    size_t pos = raw_json.find('[', arr_pos);
    while (pos != std::string::npos) {
        const size_t ob = raw_json.find('{', pos);
        if (ob == std::string::npos) break;
        const size_t oe = raw_json.find('}', ob);
        CHECK(oe != std::string::npos);
        const std::string item = raw_json.substr(ob, oe - ob + 1u);
        Vec v;
        v.name = extract_str(item, "name");
        CHECK(!v.name.empty() && seen_names.insert(v.name).second);
        v.engine = extract_str(item, "engine");
        v.resolved_engine = extract_str(item, "resolved_engine");
        v.sha256 = extract_str(item, "parity_sha256");
        v.head32 = extract_str(item, "parity_head32_hex");
        v.tail32 = extract_str(item, "parity_tail32_hex");
        v.parity_hex = extract_opt_str(item, "parity_hex");
        if (!v.parity_hex.empty()) ++parity_hex_vec_count;
        v.k = static_cast<uint32_t>(extract_u64(item, "k"));
        v.r = static_cast<uint32_t>(extract_u64(item, "r"));
        v.shard_bytes = static_cast<size_t>(extract_u64(item, "shard_bytes"));
        v.seed = static_cast<uint32_t>(extract_u64(item, "seed"));
        vecs.push_back(std::move(v));
        pos = oe + 1u;
    }
    CHECK(vecs.size() == 11u);
    CHECK(parity_hex_vec_count == 6u);

    auto map_engine = [](const std::string& name, uint32_t k, uint32_t r) -> CheetahEngine {
        if (name == "AUTO") return CHEETAH_ENGINE_AUTO;
        if (name == "DIRECT") return CHEETAH_ENGINE_DIRECT;
        if (name == "GF256_LCH") return CHEETAH_ENGINE_GF256_LCH;
        if (name == "PHILCH16") return CHEETAH_ENGINE_PHILCH16;
        if (name == "PHILCH32") return CHEETAH_ENGINE_PHILCH32;
        if (name == "TOWER_LCH" || name == "TOWER_LCH_GF65536") {
            return (k + r > 65536u) ? CHEETAH_ENGINE_PHILCH32 : CHEETAH_ENGINE_PHILCH16;
        }
        CHECK(false);
        return CHEETAH_ENGINE_AUTO;
    };

    std::vector<uint32_t> exec_counts(vecs.size(), 0u);
    for (CheetahCpuIsa isa : host_isas) {
        for (size_t vi = 0u; vi < vecs.size(); ++vi) {
            const auto& v = vecs[vi];
            // R2-P1-22: Execute every frozen golden wire vector across EVERY advertised host ISA
            // (including SCALAR 65537+4 under ASan/UBSan/TSan) and assert exact resolved plan.isa()!
            ++exec_counts[vi];
            CheetahOptions opts = cheetah_options_default();
            opts.engine = map_engine(v.engine, v.k, v.r);
            opts.cpu_isa = isa;
            opts.hint_shard_bytes = static_cast<uint32_t>(v.shard_bytes);
            cheetah::Plan plan(v.k, v.r, opts);
            CHECK(plan.isa() == isa);
            const CheetahEngine exp_resolved = map_engine(v.resolved_engine, v.k, v.r);
            CHECK(exp_resolved != CHEETAH_ENGINE_AUTO);
            CHECK(plan.engine() == exp_resolved);
            CHECK(std::strcmp(cheetah_engine_name(plan.engine()), cheetah_engine_name(exp_resolved)) == 0);

            cheetah::Scratch sc =
                plan.make_scratch(v.shard_bytes, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER | CHEETAH_OP_VERIFY);

            const uint32_t N = v.k + v.r;
            const size_t total_par_bytes = static_cast<size_t>(v.r) * v.shard_bytes;
            cheetah::AlignedBuffer slab(static_cast<size_t>(N) * v.shard_bytes);
            for (uint32_t i = 0u; i < v.k; ++i) {
                uint8_t* p = slab.data() + static_cast<size_t>(i) * v.shard_bytes;
                for (size_t b = 0u; b < v.shard_bytes; ++b) {
                    p[b] = static_cast<uint8_t>((i * 37u + b * 13u + v.seed) & 0xFFu);
                }
            }
            std::vector<const void*> dp(v.k), ppc(v.r);
            std::vector<void*> pp(v.r);
            for (uint32_t i = 0u; i < v.k; ++i) dp[i] = slab.data() + static_cast<size_t>(i) * v.shard_bytes;
            for (uint32_t r = 0u; r < v.r; ++r) {
                pp[r] = slab.data() + static_cast<size_t>(v.k + r) * v.shard_bytes;
                ppc[r] = pp[r];
                std::memset(pp[r], 0xA5, v.shard_bytes);
            }
            CHECK(plan.encode(v.shard_bytes, dp.data(), pp.data(), sc) == CHEETAH_SUCCESS);

            Sha256 sha;
            for (uint32_t r = 0u; r < v.r; ++r) {
                sha.update(static_cast<const uint8_t*>(pp[r]), v.shard_bytes);
            }
            CHECK(sha.hex() == v.sha256);
            CHECK(total_par_bytes >= 32u);
            CHECK(bytes_to_hex(static_cast<const uint8_t*>(pp[0]), 32u) == v.head32);
            CHECK(bytes_to_hex(static_cast<const uint8_t*>(pp[v.r - 1u]) + (v.shard_bytes - 32u), 32u) == v.tail32);
            if (!v.parity_hex.empty()) {
                CHECK(bytes_to_hex(static_cast<const uint8_t*>(pp[0]), total_par_bytes) == v.parity_hex);
            }

            // Clean + terminal-byte corrupt verify across every wire vector!
            bool valid = false;
            CHECK(plan.verify(v.shard_bytes, dp.data(), ppc.data(), valid, sc) == CHEETAH_SUCCESS && valid);
            uint8_t* last_par = static_cast<uint8_t*>(pp[v.r - 1u]);
            last_par[v.shard_bytes - 1u] ^= 0x01u;
            valid = true;
            CHECK(plan.verify(v.shard_bytes, dp.data(), ppc.data(), valid, sc) == CHEETAH_SUCCESS && !valid);
            last_par[v.shard_bytes - 1u] ^= 0x01u;
        }
    }
    // Fail closed unless every one of the 11 frozen vectors executed on ALL host ISAs!
    for (size_t vi = 0u; vi < vecs.size(); ++vi) {
        CHECK(exec_counts[vi] == host_isas.size());
    }
    std::printf("[PASS] 11/11 Frozen Golden Wire Vectors (tests/wire_vectors.json) across %zu ISAs\n",
                host_isas.size());
}

// ============================================================================
// 6. Shard-EC (Bounded-Distance + Collaborative IRS), Parity Updates & C++20
// ============================================================================
void test_shard_ec_updates_guard_pages_and_cpp20() {
    // 1. Shard-EC: mixed errors + erasures (2e + s <= R), atomic failure, & CHEETAH_CORRECT_COLLABORATIVE_IRS (e <= R - s - 1)
    {
        cheetah::Plan plan(20u, 8u);
        const size_t S = 512u;
        cheetah::Scratch sc = plan.make_scratch(S, CHEETAH_OP_ALL, 20u);
        cheetah::AlignedBuffer truth(28u * S), work(28u * S);
        fill_pattern(truth.data(), 20u * S, 0xEC208ULL);

        std::vector<const void*> oc(20u), pc(8u);
        std::vector<void*> pm(8u), srw(28u);
        for (uint32_t i = 0u; i < 20u; ++i) oc[i] = truth.data() + i * S;
        for (uint32_t r = 0u; r < 8u; ++r) {
            pm[r] = truth.data() + (20u + r) * S;
            pc[r] = pm[r];
        }
        CHECK(plan.encode(S, oc.data(), pm.data(), sc) == CHEETAH_SUCCESS);

        // Mixed s = 2 erasures + e = 3 unknown errors (2*3 + 2 = 8 <= R)
        std::memcpy(work.data(), truth.data(), 28u * S);
        for (uint32_t i = 0u; i < 28u; ++i) srw[i] = work.data() + i * S;
        std::array<uint8_t, 28> er{};
        er[3] = 1u;
        er[22] = 1u;
        std::memset(work.data() + 3u * S, 0xEE, S);
        std::memset(work.data() + 22u * S, 0xEE, S);
        for (uint32_t bad : {1u, 11u, 25u}) {
            for (size_t b = 0u; b < S; ++b) work.data()[bad * S + b] ^= static_cast<uint8_t>(0x55u + bad + b);
        }
        uint32_t locs[8]{};
        CheetahErrorReport rep = cheetah::make_error_report(locs, 8u);
        CHECK(plan.correct(S, srw.data(), er.data(), CHEETAH_CORRECT_ALL, &rep, sc) == CHEETAH_SUCCESS);
        CHECK(rep.num_erasures == 2u && rep.num_errors == 3u);
        CHECK(locs[0] == 1u && locs[1] == 11u && locs[2] == 25u);
        CHECK(std::memcmp(work.data(), truth.data(), 28u * S) == 0);

        // Collaborative IRS: s = 1 erasure + e = 6 unknown errors (2*6 + 1 = 13 > 8, e = 6 <= R - s - 1 = 6!)
        std::memcpy(work.data(), truth.data(), 28u * S);
        er.fill(0u);
        er[5] = 1u;
        std::memset(work.data() + 5u * S, 0xAA, S);
        const uint32_t irs_bad[6] = {0u, 4u, 9u, 14u, 19u, 24u};
        for (uint32_t idx = 0u; idx < 6u; ++idx) {
            fill_pattern(work.data() + irs_bad[idx] * S, S, 0x999900ULL + idx * 131u);
        }
        std::vector<uint8_t> snap(work.data(), work.data() + 28u * S);
        rep = cheetah::make_error_report(locs, 8u);
        CHECK(plan.correct(S, srw.data(), er.data(), CHEETAH_CORRECT_ALL, &rep, sc) == CHEETAH_UNCORRECTABLE);
        CHECK(std::memcmp(work.data(), snap.data(), 28u * S) == 0);  // Atomic zero-partial-write!

        rep = cheetah::make_error_report(locs, 8u);
        CHECK(plan.correct(S, srw.data(), er.data(),
                           CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS, &rep, sc) == CHEETAH_SUCCESS);
        CHECK(rep.num_erasures == 1u && rep.num_errors == 6u);
        for (uint32_t idx = 0u; idx < 6u; ++idx) CHECK(locs[idx] == irs_bad[idx]);
        CHECK(std::memcmp(work.data(), truth.data(), 28u * S) == 0);

        // C-7 zero-capacity (max_locations = 0, nullptr) & one-capacity report truncation (CHEETAH_REPORT_TRUNCATED)
        std::memcpy(work.data(), truth.data(), 28u * S);
        er.fill(0u);
        for (uint32_t bad : {2u, 9u, 23u}) {
            for (size_t b = 0u; b < S; ++b) work.data()[bad * S + b] ^= static_cast<uint8_t>(0x61u + bad + b);
        }
        std::vector<const void*> sro(28u);
        for (uint32_t i = 0u; i < 28u; ++i) sro[i] = srw[i];
        CheetahErrorReport rep0 = cheetah::make_error_report(nullptr, 0u);
        CHECK(plan.locate(S, sro.data(), er.data(), rep0, sc) == CHEETAH_SUCCESS);
        CHECK(rep0.num_errors == 3u && rep0.num_erasures == 0u && rep0.flags_out == CHEETAH_REPORT_TRUNCATED);

        uint32_t guarded_loc[3] = {0xDEAD1111u, 0xDEAD2222u, 0xDEAD3333u};
        CheetahErrorReport rep1 = cheetah::make_error_report(&guarded_loc[1], 1u);
        CHECK(plan.locate(S, sro.data(), er.data(), rep1, sc) == CHEETAH_SUCCESS);
        CHECK(rep1.num_errors == 3u && rep1.flags_out == CHEETAH_REPORT_TRUNCATED);
        CHECK(guarded_loc[0] == 0xDEAD1111u && guarded_loc[1] == 2u && guarded_loc[2] == 0xDEAD3333u);

        // C-18 collaborative IRS failure atomicity:
        //  (i) Rank-deficient single-byte-lane 6-error corruption (only byte 11 flipped -> rank 1 < 6)
        std::memcpy(work.data(), truth.data(), 28u * S);
        for (uint32_t idx = 0u; idx < 6u; ++idx) {
            work.data()[irs_bad[idx] * S + 11u] ^= static_cast<uint8_t>(0x41u + idx * 17u);
        }
        snap.assign(work.data(), work.data() + 28u * S);
        rep = cheetah::make_error_report(locs, 8u);
        CHECK(plan.correct(S, srw.data(), er.data(),
                           CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS, &rep, sc) ==
              CHEETAH_UNCORRECTABLE);
        CHECK(std::memcmp(work.data(), snap.data(), 28u * S) == 0);

        //  (ii) Over-radius 8-error corruption under collaborative IRS (e = 8 > R - 1 = 7)
        std::memcpy(work.data(), truth.data(), 28u * S);
        for (uint32_t idx = 0u; idx < 8u; ++idx) {
            fill_pattern(work.data() + (idx * 3u) * S, S, 0x888800ULL + idx * 71u);
        }
        snap.assign(work.data(), work.data() + 28u * S);
        rep = cheetah::make_error_report(locs, 8u);
        CHECK(plan.correct(S, srw.data(), er.data(),
                           CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS, &rep, sc) ==
              CHEETAH_UNCORRECTABLE);
        CHECK(std::memcmp(work.data(), snap.data(), 28u * S) == 0);

        //  (iii) W4-P0-05 regression: DirectGF8 K=4, R=3 proportional 2-parity single-lane corruption
        //        (0x08 on P0, 0x0F on P1) under CHEETAH_CORRECT_COLLABORATIVE_IRS MUST return
        //        CHEETAH_UNCORRECTABLE with ZERO clean-data mutations!
        {
            cheetah::Options o_dir;
            o_dir.engine = CHEETAH_ENGINE_DIRECT;
            cheetah::Plan p43(4u, 3u, o_dir);
            const size_t S43 = 64u;
            cheetah::Scratch sc43 = p43.make_scratch(S43, CHEETAH_OP_ALL, 0u);
            cheetah::AlignedBuffer buf43(7u * S43);
            fill_pattern(buf43.data(), 4u * S43, 0x43080FULL);
            const void* oc43[4] = {buf43.data(), buf43.data() + S43, buf43.data() + 2u * S43, buf43.data() + 3u * S43};
            void* pm43[3] = {buf43.data() + 4u * S43, buf43.data() + 5u * S43, buf43.data() + 6u * S43};
            void* srw43[7] = {buf43.data(), buf43.data() + S43, buf43.data() + 2u * S43, buf43.data() + 3u * S43,
                              pm43[0], pm43[1], pm43[2]};
            CHECK(p43.encode(S43, oc43, pm43, sc43) == CHEETAH_SUCCESS);
            buf43.data()[4u * S43 + 0u] ^= 0x08u;
            buf43.data()[5u * S43 + 0u] ^= 0x0Fu;
            const std::vector<uint8_t> snap43(buf43.data(), buf43.data() + 7u * S43);
            uint32_t locs43[4]{};
            CheetahErrorReport rep43 = cheetah::make_error_report(locs43, 4u);
            CHECK(p43.correct(S43, srw43, std::span<const uint8_t>{},
                              CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS, sc43, &rep43) ==
                  CHEETAH_UNCORRECTABLE);
            CHECK(std::memcmp(buf43.data(), snap43.data(), 7u * S43) == 0);
        }

        //  (iv) R2-P1-25: Real Mode-2 multi-tile (R = 8 -> 8 MiB Mode-2 tile budget; S_m2 = 8 MiB + 64 B -> 2 tiles!)
        //       late-tile over-radius atomicity: tile 0 has 2 correctable errors, tile 1 (offset 8 MiB) has 8 > R-1 errors ->
        //       MUST return CHEETAH_UNCORRECTABLE without committing tile 0!
        {
            constexpr size_t kTileR8 = size_t{8u} << 20u;  // 8 MiB Mode-2 tile boundary for R = 8
            const size_t S_m2 = kTileR8 + 64u;
            cheetah::Scratch sc_m2 = plan.make_scratch(S_m2, CHEETAH_OP_ENCODE | CHEETAH_OP_CORRECT, 0u);
            cheetah::AlignedBuffer m2_buf(28u * S_m2);
            std::memset(m2_buf.data(), 0, 28u * S_m2);
            // Populate data boundaries in tile 0 and tile 1, then encode valid 2-tile stripe
            for (uint32_t i = 0u; i < 20u; ++i) {
                fill_pattern(m2_buf.data() + static_cast<size_t>(i) * S_m2, 256u, 0xA7012ULL + i);
                fill_pattern(m2_buf.data() + static_cast<size_t>(i) * S_m2 + kTileR8, 64u, 0xB8012ULL + i);
            }
            std::vector<const void*> m2_oc(20u);
            std::vector<void*> m2_pm(8u), m2_srw(28u);
            for (uint32_t i = 0u; i < 20u; ++i) m2_oc[i] = m2_buf.data() + static_cast<size_t>(i) * S_m2;
            for (uint32_t r = 0u; r < 8u; ++r) m2_pm[r] = m2_buf.data() + static_cast<size_t>(20u + r) * S_m2;
            for (uint32_t i = 0u; i < 28u; ++i) m2_srw[i] = m2_buf.data() + static_cast<size_t>(i) * S_m2;
            CHECK(plan.encode(S_m2, m2_oc.data(), m2_pm.data(), sc_m2) == CHEETAH_SUCCESS);

            // Corrupt 2 shards in tile 0 (offset 17, 33) and 8 shards in tile 1 (offset 8 MiB),
            // snapshot the ENTIRE 28 * S_m2 stripe, and verify byte-for-byte immutability on failure!
            m2_buf.data()[1u * S_m2 + 17u] ^= 0x55u;
            m2_buf.data()[9u * S_m2 + 33u] ^= 0xAAu;
            for (uint32_t idx = 0u; idx < 8u; ++idx) {
                uint8_t* p1 = m2_buf.data() + static_cast<size_t>(idx * 3u) * S_m2 + kTileR8;
                fill_pattern(p1, 64u, 0xBAD0ULL + idx);
            }
            cheetah::AlignedBuffer m2_snap(28u * S_m2);
            std::memcpy(m2_snap.data(), m2_buf.data(), 28u * S_m2);
            rep = cheetah::make_error_report(locs, 8u);
            CHECK(plan.correct(S_m2, m2_srw.data(), nullptr, CHEETAH_CORRECT_ALL, &rep, sc_m2) ==
                  CHEETAH_UNCORRECTABLE);
            CHECK(std::memcmp(m2_buf.data(), m2_snap.data(), 28u * S_m2) == 0);
            rep = cheetah::make_error_report(locs, 8u);
            CHECK(plan.correct(S_m2, m2_srw.data(), nullptr,
                               CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS, &rep, sc_m2) ==
                  CHEETAH_UNCORRECTABLE);
            CHECK(std::memcmp(m2_buf.data(), m2_snap.data(), 28u * S_m2) == 0);
        }

        //  (v) R2-P0-04, R3-P1-26, R3-P1-27 & R5-P1-08: Both Mode-2 multi-tile rank-deficient
        //      Collaborative IRS witnesses (DirectGF8 K=4, R=4, Mode-2 tile = 16 MiB, S = 16 MiB + 64 B):
        //      (v.a) 2+2 shared-shard-6 witness: Tile 0 corrupts {5, 6} with (1, 1) (2 <= R/2 = 2) and
        //            Tile 1 corrupts {6, 7} with (1, 1) (2 <= R/2 = 2). Union {5, 6, 7} has e_cnt = 3 > 2,
        //            while [(1, 1, 0)^T, (0, 1, 1)^T] has rank 2 < 3 (row(6) = row(5) ^ row(7)) -> rejects
        //            with CHEETAH_UNCORRECTABLE and 0 mutations; adding (0, 0, 2)^T on Tile 1 reaches rank 3!
        //      (v.b) 2+1 disjoint single-error-second-tile witness: Tile 0 corrupts {5, 6} with (1, 1)
        //            (rank 1) and Tile 1 corrupts only {7} with (1) (rank 1). Union {5, 6, 7} has e_cnt = 3 > 2
        //            with global rank 1 + 1 = 2 < 3 -> rejects with CHEETAH_UNCORRECTABLE and 0 mutations;
        //            adding (1, 2, 0)^T on Tile 0 reaches rank 3 while Tile 1 stays single-error {7}!
        {
            cheetah::Options o_r4;
            o_r4.engine = CHEETAH_ENGINE_DIRECT;
            cheetah::Plan p44(4u, 4u, o_r4);
            constexpr size_t kTileR4 = size_t{16u} << 20u;  // 16 MiB Mode-2 tile boundary for R = 4
            const size_t S44 = kTileR4 + 64u;
            cheetah::Scratch sc44 = p44.make_scratch(S44, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u);
            cheetah::AlignedBuffer b44(8u * S44);
            cheetah::AlignedBuffer b44_snap(8u * S44);
            void* rw44[8];
            const void* ro44[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                rw44[i] = b44.data() + static_cast<size_t>(i) * S44;
                ro44[i] = rw44[i];
            }

            // (v.a) 2+2 shared-shard-6 Mode-2 witness ({5, 6} in Tile 0 + {6, 7} in Tile 1)
            std::memset(b44.data(), 0, 8u * S44);
            b44.data()[5u * S44 + 0u] = 1u;
            b44.data()[6u * S44 + 0u] = 1u;
            b44.data()[6u * S44 + kTileR4] = 1u;
            b44.data()[7u * S44 + kTileR4] = 1u;
            std::memcpy(b44_snap.data(), b44.data(), 8u * S44);

            uint32_t locs44[4]{};
            CheetahErrorReport rep44 = cheetah::make_error_report(locs44, 4u);
            CHECK(cheetah_plan_locate(p44.handle(), S44, ro44, nullptr,
                                      &rep44, sc44.data(), sc44.size()) == CHEETAH_UNCORRECTABLE);
            CHECK(std::memcmp(b44.data(), b44_snap.data(), 8u * S44) == 0);
            rep44 = cheetah::make_error_report(locs44, 4u);
            CHECK(cheetah_plan_correct(p44.handle(), S44, rw44, nullptr,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                       &rep44, sc44.data(), sc44.size()) == CHEETAH_UNCORRECTABLE);
            CHECK(std::memcmp(b44.data(), b44_snap.data(), 8u * S44) == 0);

            b44.data()[7u * S44 + kTileR4 + 1u] = 2u;
            rep44 = cheetah::make_error_report(locs44, 4u);
            CHECK(cheetah_plan_correct(p44.handle(), S44, rw44, nullptr,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                       &rep44, sc44.data(), sc44.size()) == CHEETAH_SUCCESS);
            CHECK(rep44.num_errors == 3u && locs44[0] == 5u && locs44[1] == 6u && locs44[2] == 7u);
            std::memset(b44_snap.data(), 0, 8u * S44);
            CHECK(std::memcmp(b44.data(), b44_snap.data(), 8u * S44) == 0);

            // (v.b) 2+1 disjoint single-error-second-tile Mode-2 witness ({5, 6} in Tile 0 + {7} in Tile 1)
            b44.data()[5u * S44 + 0u] = 1u;
            b44.data()[6u * S44 + 0u] = 1u;
            b44.data()[7u * S44 + kTileR4] = 1u;
            std::memcpy(b44_snap.data(), b44.data(), 8u * S44);

            rep44 = cheetah::make_error_report(locs44, 4u);
            CHECK(cheetah_plan_locate(p44.handle(), S44, ro44, nullptr,
                                      &rep44, sc44.data(), sc44.size()) == CHEETAH_UNCORRECTABLE);
            CHECK(std::memcmp(b44.data(), b44_snap.data(), 8u * S44) == 0);
            rep44 = cheetah::make_error_report(locs44, 4u);
            CHECK(cheetah_plan_correct(p44.handle(), S44, rw44, nullptr,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                       &rep44, sc44.data(), sc44.size()) == CHEETAH_UNCORRECTABLE);
            CHECK(std::memcmp(b44.data(), b44_snap.data(), 8u * S44) == 0);

            b44.data()[5u * S44 + 1u] = 1u;
            b44.data()[6u * S44 + 1u] = 2u;
            rep44 = cheetah::make_error_report(locs44, 4u);
            CHECK(cheetah_plan_correct(p44.handle(), S44, rw44, nullptr,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                       &rep44, sc44.data(), sc44.size()) == CHEETAH_SUCCESS);
            CHECK(rep44.num_errors == 3u && locs44[0] == 5u && locs44[1] == 6u && locs44[2] == 7u);
            std::memset(b44_snap.data(), 0, 8u * S44);
            CHECK(std::memcmp(b44.data(), b44_snap.data(), 8u * S44) == 0);
        }
    }

    // 2. Unsorted + duplicate-index mixed REPLACE/DELTA updates across GF8, GF16 (Cantor), and GF32
    {
        struct UpdShape { uint32_t K, R; size_t S; CheetahEngine eng; };
        const UpdShape ushapes[] = {
            {12u, 4u, 333u, CHEETAH_ENGINE_GF256_LCH},
            {300u, 32u, 258u, CHEETAH_ENGINE_PHILCH16},
            {65537u, 2u, 68u, CHEETAH_ENGINE_PHILCH32},
        };
        for (const auto& us : ushapes) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = us.eng;
            cheetah::Plan plan(us.K, us.R, opts);
            cheetah::Scratch sc = plan.make_scratch(us.S, CHEETAH_OP_ENCODE | CHEETAH_OP_UPDATE, 6u);

            cheetah::AlignedBuffer dslab(static_cast<size_t>(us.K) * us.S);
            cheetah::AlignedBuffer p_inc(static_cast<size_t>(us.R) * us.S);
            cheetah::AlignedBuffer p_ref(static_cast<size_t>(us.R) * us.S);
            fill_pattern(dslab.data(), static_cast<size_t>(us.K) * us.S, 0x55AA00ULL + us.K);

            std::vector<const void*> oc(us.K);
            std::vector<void*> pinc_m(us.R), pref_m(us.R);
            for (uint32_t i = 0u; i < us.K; ++i) oc[i] = dslab.data() + static_cast<size_t>(i) * us.S;
            for (uint32_t r = 0u; r < us.R; ++r) {
                pinc_m[r] = p_inc.data() + static_cast<size_t>(r) * us.S;
                pref_m[r] = p_ref.data() + static_cast<size_t>(r) * us.S;
            }
            CHECK(plan.encode(us.S, oc.data(), pinc_m.data(), sc) == CHEETAH_SUCCESS);

            // Unsorted indices with duplicate on target_a!
            const uint32_t target_a = us.K - 1u;
            const uint32_t target_b = 1u;
            const uint32_t target_c = us.K / 2u;
            std::vector<uint8_t> old_a(us.S), new_a(us.S), old_c(us.S), new_c(us.S), dlt_b(us.S), dlt_a2(us.S);
            std::memcpy(old_a.data(), dslab.data() + static_cast<size_t>(target_a) * us.S, us.S);
            fill_pattern(new_a.data(), us.S, 0x1111ULL);
            std::memcpy(dslab.data() + static_cast<size_t>(target_a) * us.S, new_a.data(), us.S);

            fill_pattern(dlt_b.data(), us.S, 0x2222ULL);
            for (size_t b = 0u; b < us.S; ++b) dslab.data()[static_cast<size_t>(target_b) * us.S + b] ^= dlt_b[b];

            std::memcpy(old_c.data(), dslab.data() + static_cast<size_t>(target_c) * us.S, us.S);
            fill_pattern(new_c.data(), us.S, 0x3333ULL);
            std::memcpy(dslab.data() + static_cast<size_t>(target_c) * us.S, new_c.data(), us.S);

            fill_pattern(dlt_a2.data(), us.S, 0x4444ULL);
            for (size_t b = 0u; b < us.S; ++b) dslab.data()[static_cast<size_t>(target_a) * us.S + b] ^= dlt_a2[b];

            const CheetahParityUpdate batch[4] = {
                cheetah::make_replace_update(target_a, old_a.data(), new_a.data()),
                cheetah::make_delta_update(target_b, dlt_b.data()),
                cheetah::make_replace_update(target_c, old_c.data(), new_c.data()),
                cheetah::make_delta_update(target_a, dlt_a2.data()),
            };
            CHECK(plan.update_parity(us.S, &batch[0], 4u, pinc_m.data(), sc) == CHEETAH_SUCCESS);
            CHECK(plan.encode(us.S, oc.data(), pref_m.data(), sc) == CHEETAH_SUCCESS);
            CHECK(std::memcmp(p_inc.data(), p_ref.data(), static_cast<size_t>(us.R) * us.S) == 0);
        }
    }

    // 3. C-8 C++20 empty destination range validation on Plan::recover & Plan::correct
    {
        cheetah::Plan plan(4u, 2u);
        const size_t S = 128u;
        cheetah::Scratch sc = plan.make_scratch(S);
        std::vector<std::vector<uint8_t>> shards(6, std::vector<uint8_t>(S, 0x11u));
        std::array<uint8_t, 6> er = {0, 1, 0, 0, 0, 1};
        // Erased data shard 1 is empty -> MUST return CHEETAH_INVALID_ARGUMENT!
        shards[1].clear();
        CHECK(plan.recover(S, shards, er, sc, CHEETAH_RECOVER_DATA_ONLY) == CHEETAH_INVALID_ARGUMENT);
        CHECK(plan.correct(S, shards, er, CHEETAH_CORRECT_DATA_ONLY, sc) == CHEETAH_INVALID_ARGUMENT);

        // Restore data shard 1, leave erased parity shard 5 empty -> valid for DATA_ONLY, rejected for ALL!
        shards[1].assign(S, 0u);
        shards[5].clear();
        std::array<std::span<const uint8_t>, 4> d_in = {shards[0], shards[1], shards[2], shards[3]};
        std::vector<uint8_t> p1(S);
        std::array<std::span<uint8_t>, 2> p_out = {shards[4], p1};
        CHECK(plan.encode(S, d_in, p_out, sc) == CHEETAH_SUCCESS);
        CHECK(plan.recover(S, shards, er, sc, CHEETAH_RECOVER_DATA_ONLY) == CHEETAH_SUCCESS);
        CHECK(plan.recover(S, shards, er, sc, CHEETAH_RECOVER_ALL) == CHEETAH_INVALID_ARGUMENT);
        CHECK(plan.correct(S, shards, er, CHEETAH_CORRECT_ALL, sc) == CHEETAH_INVALID_ARGUMENT);
    }

#if defined(__unix__) || defined(__APPLE__)
    // 4. Read-only PROT_READ + PROT_NONE guard-page tail safety on non-64B S = 67 B!
    {
        const long pg_raw = ::sysconf(_SC_PAGESIZE);
        const size_t pg = (pg_raw > 0) ? static_cast<size_t>(pg_raw) : size_t{4096u};
        uint8_t* mapping = static_cast<uint8_t*>(
            ::mmap(nullptr, 2u * pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (mapping != MAP_FAILED) {
            CHECK(::mprotect(mapping + pg, pg, PROT_NONE) == 0);
            const size_t S = 67u;
            uint8_t* tail_shard = mapping + pg - S;  // Ends right at the PROT_NONE guard page!
            fill_pattern(tail_shard, S, 0x9988ULL);
            CHECK(::mprotect(mapping, pg, PROT_READ) == 0);

            cheetah::Plan plan(4u, 2u);
            cheetah::Scratch sc = plan.make_scratch(S, CHEETAH_OP_ALL, 1u);
            const void* oc[4] = {tail_shard, tail_shard, tail_shard, tail_shard};  // Read-only deduplication + guard page!
            std::vector<uint8_t> p0(S), p1(S);
            void* pm[2] = {p0.data(), p1.data()};
            const void* pc[2] = {p0.data(), p1.data()};
            CHECK(plan.encode(S, oc, pm, sc) == CHEETAH_SUCCESS);
            bool valid = false;
            CHECK(plan.verify(S, oc, pc, valid, sc) == CHEETAH_SUCCESS && valid);
            ::munmap(mapping, 2u * pg);
        }
    }
#endif

    // 5. C++20 cheetah.hpp safety checks: fixed-array decay exclusion, temporary range rejection,
    //    Scratch::ensure_for zero-alloc pre-sizing, move-reset error_indices, null-replace trap,
    //    and caller pointer-table overlap rejection.
    {
        constexpr auto check_bad_arr = []<typename B>() constexpr {
            return requires(cheetah::Plan& p, B& bad, const uint8_t* er, cheetah::Scratch& s) {
                p.recover(64u, bad, er, s);
            };
        };
        static_assert(!check_bad_arr.template operator()<void*[1]>(),
                      "Fixed C arrays must not decay into raw-pointer Plan::recover");

        auto make_temp_view = []() {
            static const int idx[2] = {0, 1};
            return std::views::all(idx) | std::views::transform([](int) { return std::vector<uint8_t>(64u, 0u); });
        };
        using TempVecView = decltype(make_temp_view());
        static_assert(!cheetah::detail::BorrowableShardRange<TempVecView>,
                      "By-value temporary owning range elements must be rejected at compile time");

        cheetah::Plan p(4u, 2u);
        const size_t S = 64u;
        cheetah::Scratch sc;
        CHECK(sc.ensure_for(p, S, CHEETAH_OP_ALL, 4u) == CHEETAH_SUCCESS);

        cheetah::AlignedBuffer slab(6u * S);
        fill_pattern(slab.data(), 4u * S, 0xC20A11ULL);
        std::array<std::span<const uint8_t>, 4> d_sp = {
            std::span<const uint8_t>(slab.data() + 0u * S, S),
            std::span<const uint8_t>(slab.data() + 1u * S, S),
            std::span<const uint8_t>(slab.data() + 2u * S, S),
            std::span<const uint8_t>(slab.data() + 3u * S, S),
        };
        std::array<std::span<uint8_t>, 2> p_sp = {
            std::span<uint8_t>(slab.data() + 4u * S, S),
            std::span<uint8_t>(slab.data() + 5u * S, S),
        };
        std::array<std::span<uint8_t>, 6> all_sp = {
            std::span<uint8_t>(slab.data() + 0u * S, S),
            std::span<uint8_t>(slab.data() + 1u * S, S),
            std::span<uint8_t>(slab.data() + 2u * S, S),
            std::span<uint8_t>(slab.data() + 3u * S, S),
            std::span<uint8_t>(slab.data() + 4u * S, S),
            std::span<uint8_t>(slab.data() + 5u * S, S),
        };
        {
            ScopedZeroAllocCheck z("ensure_for_encode");
            CHECK(p.encode(S, d_sp, p_sp, sc) == CHEETAH_SUCCESS);
        }
        // Null old_data in make_replace_update MUST fail closed with CHEETAH_INVALID_ARGUMENT (never DELTA!).
        const cheetah::ParityUpdate bad_rep = cheetah::make_replace_update(0u, nullptr, slab.data());
        CHECK(p.update_parity(S, std::span<const cheetah::ParityUpdate>(&bad_rep, 1u), p_sp, sc) ==
              CHEETAH_INVALID_ARGUMENT);

        // Corrupt 1 shard, populate sc.error_indices(), then verify move resets moved-from span and
        // explicit-report / failed locate clears last_reported_errors_!
        slab.data()[2u * S] ^= 0x33u;
        CHECK(p.locate(S, all_sp, {}, sc) == CHEETAH_SUCCESS);
        CHECK(sc.error_indices().size() == 1u && sc.error_indices()[0] == 2u);
        cheetah::Scratch sc_moved(std::move(sc));
        CHECK(sc.error_indices().empty());
        CHECK(sc_moved.error_indices().size() == 1u && sc_moved.error_indices()[0] == 2u);
        uint32_t ext_locs[2]{};
        cheetah::ErrorReport ext_rep = cheetah::make_error_report(ext_locs, 2u);
        CHECK(p.locate(S, all_sp, {}, sc_moved, &ext_rep) == CHEETAH_SUCCESS);
        CHECK(sc_moved.error_indices().empty());
        slab.data()[2u * S] ^= 0x33u;

        // Caller pointer-table overlapping destination shard MUST return CHEETAH_INVALID_ARGUMENT!
        auto* aliased_tbl = reinterpret_cast<uint8_t**>(slab.data() + 4u * S);
        aliased_tbl[0] = slab.data() + 4u * S;
        aliased_tbl[1] = slab.data() + 5u * S;
        std::span<uint8_t*> aliased_rec_span(aliased_tbl, 2u);
        CHECK(p.encode(S, d_sp, aliased_rec_span, sc_moved) == CHEETAH_INVALID_ARGUMENT);

        // R2-P0-10: BorrowableConstShardRange MUST also reject by-value owning range elements at compile time!
        static_assert(!cheetah::detail::BorrowableConstShardRange<TempVecView>,
                      "By-value temporary owning const range elements must be rejected at compile time");

        // R2-P1-10 & R2-P1-11: Self-move assignment and non-locating Scratch& ops clear stale error_indices()!
        slab.data()[4u * S] = 0u;
        CHECK(p.encode(S, d_sp, p_sp, sc_moved) == CHEETAH_SUCCESS);
        slab.data()[1u * S] ^= 0x77u;
        CHECK(p.locate(S, all_sp, {}, sc_moved) == CHEETAH_SUCCESS && sc_moved.error_indices().size() == 1u);
        {
            cheetah::Scratch* alias_self = &sc_moved;
            sc_moved = std::move(*alias_self);
            CHECK(sc_moved.error_indices().empty());
        }
        CHECK(p.locate(S, all_sp, {}, sc_moved) == CHEETAH_SUCCESS && sc_moved.error_indices().size() == 1u);
        slab.data()[1u * S] ^= 0x77u;
        bool v_ok = false;
        CHECK(p.verify(S, d_sp, p_sp, v_ok, sc_moved) == CHEETAH_SUCCESS && v_ok);
        CHECK(sc_moved.error_indices().empty());

        slab.data()[0u * S] ^= 0x11u;
        CHECK(p.locate(S, all_sp, {}, sc_moved) == CHEETAH_SUCCESS && sc_moved.error_indices().size() == 1u);
        slab.data()[0u * S] ^= 0x11u;
        CHECK(p.encode(S, d_sp, p_sp, sc_moved) == CHEETAH_SUCCESS);
        CHECK(sc_moved.error_indices().empty());

        slab.data()[3u * S] ^= 0x22u;
        CHECK(p.locate(S, all_sp, {}, sc_moved) == CHEETAH_SUCCESS && sc_moved.error_indices().size() == 1u);
        const std::array<uint8_t, 6> er_s3 = {0, 0, 0, 1, 0, 0};
        CHECK(p.recover(S, all_sp, er_s3, sc_moved) == CHEETAH_SUCCESS);
        CHECK(sc_moved.error_indices().empty());

        slab.data()[2u * S] ^= 0x44u;
        CHECK(p.locate(S, all_sp, {}, sc_moved) == CHEETAH_SUCCESS && sc_moved.error_indices().size() == 1u);
        slab.data()[2u * S] ^= 0x44u;
        const std::array<uint8_t, 64> zero_delta{};
        const cheetah::ParityUpdate nop_upd = cheetah::make_delta_update(0u, zero_delta.data());
        CHECK(p.update_parity(S, std::span<const cheetah::ParityUpdate>(&nop_upd, 1u), p_sp, sc_moved) ==
              CHEETAH_SUCCESS);
        CHECK(sc_moved.error_indices().empty());

        // R2-P1-12 & R2-P1-13: Inline 2D C arrays & std::array<std::array<uint8_t, 64>, N> MUST succeed,
        // while non-contiguous range views over overlapping raw pointer descriptors MUST fail closed!
        {
            alignas(64) uint8_t orig2d[4][64]{};
            alignas(64) uint8_t par2d[2][64]{};
            for (size_t r = 0u; r < 4u; ++r) {
                fill_pattern(orig2d[r], 64u, 0x2DA22ULL + r);
            }
            CHECK(p.encode(64u, orig2d, par2d, sc_moved) == CHEETAH_SUCCESS);
            bool ok2d = false;
            CHECK(p.verify(64u, orig2d, par2d, ok2d, sc_moved) == CHEETAH_SUCCESS && ok2d);

            std::array<std::array<uint8_t, 64>, 6> all2d{};
            for (size_t i = 0u; i < 4u; ++i) std::memcpy(all2d[i].data(), orig2d[i], 64u);
            for (size_t r = 0u; r < 2u; ++r) std::memcpy(all2d[4u + r].data(), par2d[r], 64u);
            all2d[1][5] ^= 0x5Au;
            CHECK(p.locate(64u, all2d, {}, sc_moved) == CHEETAH_SUCCESS &&
                  sc_moved.error_indices().size() == 1u && sc_moved.error_indices()[0] == 1u);
            CHECK(p.correct(64u, all2d, {}, CHEETAH_CORRECT_ALL, sc_moved) == CHEETAH_SUCCESS);
            CHECK(std::memcmp(all2d[1].data(), orig2d[1], 64u) == 0);
            std::memset(all2d[0].data(), 0xEE, 64u);
            const std::array<uint8_t, 6> er0 = {1, 0, 0, 0, 0, 0};
            CHECK(p.recover(64u, all2d, er0, sc_moved) == CHEETAH_SUCCESS);
            CHECK(std::memcmp(all2d[0].data(), orig2d[0], 64u) == 0);

            // Non-contiguous sized_range over lvalue std::span<uint8_t> descriptors stored INSIDE par2d[0]!
            struct StridedSpanIter {
                using difference_type = std::ptrdiff_t;
                using value_type = std::span<uint8_t>;
                std::span<uint8_t>* base = nullptr;
                size_t idx = 0u;
                StridedSpanIter() = default;
                StridedSpanIter(std::span<uint8_t>* b, size_t i) noexcept : base(b), idx(i) {}
                std::span<uint8_t>& operator*() const noexcept { return base[idx * 2u]; }
                StridedSpanIter& operator++() noexcept { ++idx; return *this; }
                StridedSpanIter operator++(int) noexcept { auto t = *this; ++idx; return t; }
                bool operator==(const StridedSpanIter& o) const noexcept { return base == o.base && idx == o.idx; }
            };
            struct NonContigSpanRange {
                std::span<uint8_t>* base = nullptr;
                StridedSpanIter begin() const noexcept { return StridedSpanIter(base, 0u); }
                StridedSpanIter end() const noexcept { return StridedSpanIter(base, 2u); }
                size_t size() const noexcept { return 2u; }
            };
            static_assert(!std::ranges::contiguous_range<NonContigSpanRange>);
            auto* embedded_spans = reinterpret_cast<std::span<uint8_t>*>(&par2d[0][0]);
            new (&embedded_spans[0]) std::span<uint8_t>(&par2d[0][0], 64u);
            new (&embedded_spans[1]) std::span<uint8_t>();
            new (&embedded_spans[2]) std::span<uint8_t>(&par2d[1][0], 64u);
            NonContigSpanRange non_contig_rec{embedded_spans};
            CHECK(p.encode(64u, orig2d, non_contig_rec, sc_moved) == CHEETAH_INVALID_ARGUMENT);
        }

        // R2-P1-14 & R3-P0-20: Plan::verify &out_valid overlapping a 1-byte shard backed by a genuine
        // live `bool` object (zero strict-aliasing / invalid-bool UB) + C-5 invalid-size precedence!
        {
            static_assert(sizeof(bool) == 1u);
            uint8_t d1[4][1] = {{0x11u}, {0x22u}, {0x33u}, {0x44u}};
            uint8_t r1[2][1] = {{0u}, {0u}};
            cheetah::Scratch sc1 = p.make_scratch(1u);
            CHECK(p.encode(1u, d1, r1, sc1) == CHEETAH_SUCCESS);
            bool live_bool = true;
            std::array<std::span<const uint8_t>, 4> d1_views = {
                std::span<const uint8_t>(d1[0], 1u),
                std::span<const uint8_t>(d1[1], 1u),
                std::span<const uint8_t>(d1[2], 1u),
                std::span<const uint8_t>(d1[3], 1u),
            };
            std::array<std::span<const uint8_t>, 2> r1_views = {
                std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(&live_bool), 1u),
                std::span<const uint8_t>(r1[1], 1u),
            };
            CHECK(p.verify(1u, d1_views, r1_views, live_bool, sc1) == CHEETAH_INVALID_ARGUMENT);
            CHECK(live_bool);
            CHECK(p.verify(0u, d1_views, r1_views, live_bool, sc1) == CHEETAH_INVALID_SIZE);
            CHECK(live_bool);
            const void* d1_raw[4] = {d1[0], d1[1], d1[2], d1[3]};
            const void* r1_raw[2] = {&live_bool, r1[1]};
            CHECK(p.verify(1u, +d1_raw, +r1_raw, live_bool, sc1.data(), sc1.size()) == CHEETAH_INVALID_ARGUMENT);
            CHECK(live_bool);
            CHECK(p.verify(0u, +d1_raw, +r1_raw, live_bool, sc1.data(), sc1.size()) == CHEETAH_INVALID_SIZE);
            CHECK(live_bool);
        }

        // R2-P0-11: K = 68 > 64, N = 80 > 64 hot-path zero-allocation StageArray contract!
        {
            cheetah::Plan p68(68u, 12u);
            const size_t ws68 = p68.scratch_bytes(64u, CHEETAH_OP_ALL, 4u);
            cheetah::Scratch unprepared_sc(ws68);  // Bytes allocated, but stage_cap == 64 < K == 68!
            cheetah::AlignedBuffer slab68(80u * 64u);
            std::vector<std::span<const uint8_t>> d68(68u);
            std::vector<std::span<uint8_t>> r68(12u), all68(80u);
            for (uint32_t i = 0u; i < 68u; ++i) {
                d68[i] = std::span<const uint8_t>(slab68.data() + i * 64u, 64u);
                all68[i] = std::span<uint8_t>(slab68.data() + i * 64u, 64u);
            }
            for (uint32_t r = 0u; r < 12u; ++r) {
                r68[r] = std::span<uint8_t>(slab68.data() + (68u + r) * 64u, 64u);
                all68[68u + r] = r68[r];
            }
            {
                ScopedZeroAllocCheck z("unprepared_n68_no_alloc");
                CHECK(p68.encode(64u, d68, r68, unprepared_sc) == CHEETAH_WORKSPACE_TOO_SMALL);
                CHECK(p68.locate(64u, all68, {}, unprepared_sc) == CHEETAH_WORKSPACE_TOO_SMALL);
            }
            CHECK(unprepared_sc.ensure_for(p68, 64u, CHEETAH_OP_ALL, 4u) == CHEETAH_SUCCESS);
            {
                ScopedZeroAllocCheck z("prepared_n68_zero_alloc");
                CHECK(p68.encode(64u, d68, r68, unprepared_sc) == CHEETAH_SUCCESS);
                bool ok68 = false;
                CHECK(p68.verify(64u, d68, r68, ok68, unprepared_sc) == CHEETAH_SUCCESS && ok68);
                CHECK(p68.locate(64u, all68, {}, unprepared_sc) == CHEETAH_SUCCESS);
            }
        }

        // R2-P0-03: PhiLCH16 (17 <= M <= 64) all-zero data encode/recover in 1T & 4T (try_nw7a_defer_encode
        // MUST NOT overwrite metadata_scratch_bytes() ws_par pointers at workspace[0..8*M))!
        for (uint32_t nt_z : {1u, 4u}) {
            for (size_t sz_z : {size_t{64u}, size_t{4096u}}) {
                cheetah::Options oz;
                oz.engine = CHEETAH_ENGINE_PHILCH16;
                oz.num_threads = nt_z;
                cheetah::Plan pz(64u, 32u, oz);
                cheetah::Scratch scz = pz.make_scratch(sz_z, CHEETAH_OP_ENCODE | CHEETAH_OP_VERIFY | CHEETAH_OP_RECOVER);
                cheetah::AlignedBuffer zslab(96u * sz_z);
                std::memset(zslab.data(), 0, 64u * sz_z);
                std::memset(zslab.data() + 64u * sz_z, 0xCC, 32u * sz_z);
                const void* zorig[64];
                void* zpar[32];
                const void* zparc[32];
                void* zall[96];
                for (uint32_t i = 0u; i < 64u; ++i) {
                    zorig[i] = zslab.data() + i * sz_z;
                    zall[i] = zslab.data() + i * sz_z;
                }
                for (uint32_t r = 0u; r < 32u; ++r) {
                    zpar[r] = zslab.data() + (64u + r) * sz_z;
                    zparc[r] = zpar[r];
                    zall[64u + r] = zpar[r];
                }
                CHECK(cheetah_plan_encode(pz.handle(), sz_z, zorig, zpar,
                                          scz.data(), scz.size()) ==
                      CHEETAH_SUCCESS);
                for (size_t b = 64u * sz_z; b < 96u * sz_z; ++b) {
                    CHECK(zslab.data()[b] == 0u);
                }
                bool zvalid = false;
                CHECK(pz.verify(sz_z, zorig, zparc, zvalid, scz) == CHEETAH_SUCCESS && zvalid);
                uint8_t zer[96]{};
                zer[0] = 1u;
                zer[64] = 1u;
                std::memset(zslab.data(), 0xAA, sz_z);
                std::memset(zslab.data() + 64u * sz_z, 0xAA, sz_z);
                CHECK(pz.recover(sz_z, zall, zer, scz,
                                 CHEETAH_RECOVER_ALL | CHEETAH_FLAG_PREVALIDATED) == CHEETAH_SUCCESS);
                for (size_t b = 0u; b < 96u * sz_z; ++b) {
                    CHECK(zslab.data()[b] == 0u);
                }
            }
        }

        // R2-P1-09: cheetah_plan_update_parity (num_updates == 1) MUST NOT dereference updates[0]
        // before validating shard_bytes (granularity / 0 / overflow), num_updates <= K, and updates != nullptr!
        {
            const auto* unmapped_upd = reinterpret_cast<const CheetahParityUpdate*>(uintptr_t{64u});
            void* dummy_rec[2] = {slab.data() + 4u * S, slab.data() + 5u * S};
            CHECK(cheetah_plan_update_parity(p.handle(), 0u, unmapped_upd, 1u, dummy_rec, nullptr, 0u) ==
                  CHEETAH_INVALID_SIZE);
            CHECK(cheetah_plan_update_parity(p.handle(), S, unmapped_upd, 5u, dummy_rec, nullptr, 0u) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_update_parity(p.handle(), S, nullptr, 1u, dummy_rec,
                                             slab.data() + 8u, 64u) == CHEETAH_INVALID_ARGUMENT);
            cheetah::Options o16_u;
            o16_u.engine = CHEETAH_ENGINE_PHILCH16;
            cheetah::Plan p16_u(16u, 4u, o16_u);
            void* dummy_rec4[4] = {slab.data(), slab.data() + S, slab.data() + 2u * S, slab.data() + 3u * S};
            CHECK(cheetah_plan_update_parity(p16_u.handle(), 63u, unmapped_upd, 1u, dummy_rec4,
                                             slab.data() + 8u, 1u) == CHEETAH_INVALID_SIZE);
        }

        // R3-P0-01: Mode-1 Collaborative IRS (K=6, R=4, S=64, s=0, 3 independent errors {D3, D4, D5}):
        // g.pivots MUST NOT clobber sup.u_data before validate_writable_commit_disjoint!
        {
            cheetah::Options o64;
            o64.engine = CHEETAH_ENGINE_DIRECT;
            cheetah::Plan p64(6u, 4u, o64);
            const size_t S64 = 64u;
            cheetah::Scratch sc64 = p64.make_scratch(S64, CHEETAH_OP_ENCODE | CHEETAH_OP_CORRECT);
            cheetah::AlignedBuffer truth64(10u * S64), work64(10u * S64);
            fill_pattern(truth64.data(), 6u * S64, 0x64001ULL);
            const void* d64[6];
            void* r64[4];
            for (uint32_t i = 0u; i < 6u; ++i) d64[i] = truth64.data() + i * S64;
            for (uint32_t r = 0u; r < 4u; ++r) r64[r] = truth64.data() + (6u + r) * S64;
            CHECK(p64.encode(S64, d64, r64, sc64) == CHEETAH_SUCCESS);

            // Inject 3 linearly independent errors on {D3, D4, D5} (slots 3, 4, 5)
            std::memcpy(work64.data(), truth64.data(), 10u * S64);
            work64.data()[3u * S64 + 0u] ^= 0x01u;
            work64.data()[4u * S64 + 1u] ^= 0x03u;
            work64.data()[5u * S64 + 2u] ^= 0x07u;

            // (a) Aliasing writable dirty slot D5 onto clean read-only survivor D0 (slot 0) with
            //     CHEETAH_CORRECT_DATA_ONLY MUST be rejected by validate_writable_commit_disjoint
            //     with zero mutations across all 10 stripe buffers!
            {
                cheetah::AlignedBuffer t_alias(10u * S64);
                fill_pattern(t_alias.data(), 6u * S64, 0xA11A5ULL);
                const void* da[6];
                void* ra[4];
                for (uint32_t i = 0u; i < 6u; ++i) da[i] = t_alias.data() + i * S64;
                for (uint32_t r = 0u; r < 4u; ++r) ra[r] = t_alias.data() + (6u + r) * S64;
                CHECK(p64.encode(S64, da, ra, sc64) == CHEETAH_SUCCESS);

                cheetah::AlignedBuffer w_alias(10u * S64);
                std::memcpy(w_alias.data(), t_alias.data(), 10u * S64);
                w_alias.data()[3u * S64 + 0u] ^= 0x13u;
                w_alias.data()[4u * S64 + 1u] ^= 0x29u;
                cheetah::AlignedBuffer alias_work(10u * S64);
                std::memcpy(alias_work.data(), w_alias.data(), 10u * S64);
                void* rw_alias[10];
                for (uint32_t i = 0u; i < 10u; ++i) rw_alias[i] = w_alias.data() + i * S64;
                rw_alias[5] = rw_alias[0];  // Writable dirty D5 aliases clean survivor D0!
                uint32_t alocs[4]{};
                CheetahErrorReport arep = cheetah::make_error_report(alocs, 4u);
                CHECK(p64.correct(S64, +rw_alias, nullptr,
                                  CHEETAH_CORRECT_DATA_ONLY | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                  &arep, sc64) == CHEETAH_INVALID_ARGUMENT);
                CHECK(std::memcmp(w_alias.data(), alias_work.data(), 10u * S64) == 0);
            }

            // (b) Disjoint writable buffers recover {D3, D4, D5} cleanly!
            void* rw64[10];
            for (uint32_t i = 0u; i < 10u; ++i) rw64[i] = work64.data() + i * S64;
            uint32_t locs64[4]{};
            CheetahErrorReport rep64 = cheetah::make_error_report(locs64, 4u);
            CHECK(p64.correct(S64, +rw64, nullptr,
                              CHEETAH_CORRECT_DATA_ONLY | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                              &rep64, sc64) == CHEETAH_SUCCESS);
            CHECK(rep64.num_errors == 3u && locs64[0] == 3u && locs64[1] == 4u && locs64[2] == 5u);
            CHECK(std::memcmp(work64.data(), truth64.data(), 10u * S64) == 0);
        }

        // R3-P1-03: Large-degree Collaborative IRS (e_cnt = 288 > 256, K=256, R=384, s=0, 2 tiles w/ 1 dirty):
        // At R=384, Mode-2 tile cap is 131,072 B (64 MiB / 512); S384 = 131,072 + 1,024 B has 2 tiles where
        // ONLY tile 0 is dirty across 288 independent PRNG-corrupted shards (tile 1 clean) -> MUST succeed!
        {
            cheetah::Options o384;
            o384.engine = CHEETAH_ENGINE_PHILCH16;
            cheetah::Plan p384(256u, 384u, o384);
            const size_t S384 = 131072u + 1024u;
            cheetah::Scratch sc384 = p384.make_scratch(S384, CHEETAH_OP_ENCODE | CHEETAH_OP_CORRECT);
            cheetah::AlignedBuffer buf384(640u * S384);
            std::memset(buf384.data(), 0, 640u * S384);  // All-zero valid codeword
            void* rw384[640];
            for (uint32_t i = 0u; i < 640u; ++i) rw384[i] = buf384.data() + static_cast<size_t>(i) * S384;
            for (uint32_t e = 0u; e < 288u; ++e) {
                fill_pattern(buf384.data() + static_cast<size_t>(e) * S384, 1024u, 0x38400ULL + e);
            }
            std::vector<uint32_t> locs384(300u, 0u);
            CheetahErrorReport rep384 = cheetah::make_error_report(locs384.data(), 300u);
            CHECK(p384.correct(S384, +rw384, nullptr,
                               CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                               &rep384, sc384) == CHEETAH_SUCCESS);
            CHECK(rep384.num_errors == 288u);
            for (size_t b = 0u; b < 640u * S384; ++b) {
                if (buf384.data()[b] != 0u) {
                    CHECK(buf384.data()[b] == 0u);
                    break;
                }
            }
        }

        // R3-P0-09 & R3-P1-15..19: C++20 wrapper concept & preflight hardening checks!
        {
            // (a) R3-P0-09: Single-pass input_range (non-forward_range) MUST be rejected by overload constraints!
            struct SinglePassIter {
                using difference_type = std::ptrdiff_t;
                using value_type = std::span<const uint8_t>;
                const std::span<const uint8_t>* ptr = nullptr;
                std::span<const uint8_t> operator*() const noexcept { return *ptr; }
                SinglePassIter& operator++() noexcept { ++ptr; return *this; }
                void operator++(int) noexcept { ++ptr; }
                bool operator==(const SinglePassIter& o) const noexcept { return ptr == o.ptr; }
            };
            struct SinglePassRange {
                const std::span<const uint8_t>* b = nullptr;
                const std::span<const uint8_t>* e = nullptr;
                SinglePassIter begin() const noexcept { return {b}; }
                SinglePassIter end() const noexcept { return {e}; }
                size_t size() const noexcept { return static_cast<size_t>(e - b); }
            };
            static_assert(std::ranges::input_range<SinglePassRange>);
            static_assert(std::ranges::sized_range<SinglePassRange>);
            static_assert(!std::ranges::forward_range<SinglePassRange>);
            auto probe_encode = []<typename P, typename R>(int)
                -> std::bool_constant<requires(const P& cp, R r,
                                               std::vector<std::span<uint8_t>>& out,
                                               cheetah::Scratch& sc) {
                    cp.encode(64u, r, out, sc);
                }> { return {}; };
            static_assert(decltype(probe_encode.template operator()<
                                   cheetah::Plan, std::vector<std::span<const uint8_t>>>(0))::value);
            static_assert(!decltype(probe_encode.template operator()<
                                    cheetah::Plan, SinglePassRange>(0))::value);

            // (b) R3-P1-15: Xvalue void*&& range yielding descriptor inside a shard MUST fail closed!
            struct XvalPtrIter {
                using difference_type = std::ptrdiff_t;
                using value_type = void*;
                void** base = nullptr;
                size_t idx = 0u;
                XvalPtrIter() = default;
                XvalPtrIter(void** b, size_t i) noexcept : base(b), idx(i) {}
                void*&& operator*() const noexcept { return std::move(base[idx]); }
                XvalPtrIter& operator++() noexcept { ++idx; return *this; }
                XvalPtrIter operator++(int) noexcept { auto t = *this; ++idx; return t; }
                bool operator==(const XvalPtrIter& o) const noexcept { return base == o.base && idx == o.idx; }
            };
            struct XvalPtrRange {
                void** base = nullptr;
                XvalPtrIter begin() const noexcept { return XvalPtrIter(base, 0u); }
                XvalPtrIter end() const noexcept { return XvalPtrIter(base, 2u); }
                size_t size() const noexcept { return 2u; }
            };
            static_assert(std::ranges::forward_range<XvalPtrRange>);
            alignas(64) uint8_t xv_orig[4][64]{};
            alignas(64) std::byte xv_par_storage[2u * 64u]{};
            auto** emb_ptrs = ::new (static_cast<void*>(xv_par_storage)) void*[2];
            emb_ptrs[0] = static_cast<void*>(xv_par_storage);
            emb_ptrs[1] = static_cast<void*>(xv_par_storage + 64u);
            CHECK(p.encode(64u, xv_orig, XvalPtrRange{emb_ptrs}, sc_moved) == CHEETAH_INVALID_ARGUMENT);
            alignas(64) uint8_t xv_par[2][64]{};

            // (c) R3-P1-16: std::optional<std::array<uint8_t, 64>> nullable inline-array shards!
            std::array<std::optional<std::array<uint8_t, 64>>, 6> opt_shards{};
            for (size_t i = 0u; i < 4u; ++i) {
                opt_shards[i].emplace();
                fill_pattern(opt_shards[i]->data(), 64u, 0x09700ULL + i);
            }
            for (size_t r = 0u; r < 2u; ++r) opt_shards[4u + r].emplace();
            std::array<std::span<const uint8_t>, 4> opt_d = {
                std::span<const uint8_t>(*opt_shards[0]),
                std::span<const uint8_t>(*opt_shards[1]),
                std::span<const uint8_t>(*opt_shards[2]),
                std::span<const uint8_t>(*opt_shards[3]),
            };
            std::array<std::span<uint8_t>, 2> opt_r = {
                std::span<uint8_t>(*opt_shards[4]),
                std::span<uint8_t>(*opt_shards[5]),
            };
            CHECK(p.encode(64u, opt_d, opt_r, sc_moved) == CHEETAH_SUCCESS);
            const auto saved_opt0 = *opt_shards[0];
            opt_shards[0].emplace();
            std::memset(opt_shards[0]->data(), 0xCC, 64u);
            opt_shards[5].reset();  // Erased parity shard -> std::nullopt!
            const std::array<uint8_t, 6> opt_er = {1u, 0u, 0u, 0u, 0u, 1u};
            CHECK(p.recover(64u, opt_shards, opt_er, sc_moved, CHEETAH_RECOVER_DATA_ONLY) == CHEETAH_SUCCESS);
            CHECK(*opt_shards[0] == saved_opt0);

            // (d) R3-P1-17: Raw Plan::verify misaligned non-empty workspace -> CHEETAH_BAD_ALIGNMENT!
            const void* raw_d4[4] = {xv_orig[0], xv_orig[1], xv_orig[2], xv_orig[3]};
            const void* raw_r2[2] = {xv_par[0], xv_par[1]};
            bool v_mis = true;
            CHECK(p.verify(64u, +raw_d4, +raw_r2, v_mis, sc_moved.data() + 1u, 64u) == CHEETAH_BAD_ALIGNMENT);
            CHECK(v_mis);

            // (e) Precedence & short-count checks:
            //   - recover checks unknown recover_flags BEFORE shard_bytes (matching C cheetah_plan_recover),
            //     and checks shard_bytes BEFORE short shard/erasure range counts!
            //   - locate/correct/encode/verify check shard_bytes BEFORE short counts / flags!
            std::array<std::span<uint8_t>, 6> bad_s6{};
            for (size_t i = 0u; i < 4u; ++i) bad_s6[i] = std::span<uint8_t>(xv_orig[i], 64u);
            for (size_t r = 0u; r < 2u; ++r) bad_s6[4u + r] = std::span<uint8_t>(xv_par[r], 64u);
            const std::array<uint8_t, 6> no_er6{};
            std::array<std::span<uint8_t>, 3> short_s3 = {bad_s6[0], bad_s6[1], bad_s6[2]};
            const std::array<uint8_t, 3> short_er3 = {0u, 0u, 0u};
            void* raw_rw6[6] = {xv_orig[0], xv_orig[1], xv_orig[2], xv_orig[3], xv_par[0], xv_par[1]};
            CHECK(cheetah_plan_recover(p.handle(), 0u, raw_rw6, no_er6.data(), 2u,
                                       sc_moved.data(), sc_moved.size()) == CHEETAH_INVALID_ARGUMENT);
            CHECK(p.recover(0u, bad_s6, no_er6, sc_moved, 2u) == CHEETAH_INVALID_ARGUMENT);
            CHECK(p.recover(0u, short_s3, short_er3, sc_moved, CHEETAH_RECOVER_DATA_ONLY) == CHEETAH_INVALID_SIZE);
            CHECK(p.recover(std::numeric_limits<size_t>::max() / 4u + 1u, short_s3, short_er3, sc_moved,
                            CHEETAH_RECOVER_DATA_ONLY) == CHEETAH_INVALID_SIZE);
            CHECK(p.locate(0u, short_s3, std::span<const uint8_t>(short_er3), sc_moved) == CHEETAH_INVALID_SIZE);
            CHECK(p.correct(0u, short_s3, std::span<const uint8_t>(short_er3), 0x4000u, sc_moved) ==
                  CHEETAH_INVALID_SIZE);

            // (f) Oversized inline-array slice (`std::array<uint8_t, 128>` with parity in trailing [64..128), S=64)
            //     succeeds cleanly while overlapping [32..96) is rejected!
            std::array<std::array<uint8_t, 128>, 4> over_orig{};
            for (size_t i = 0u; i < 4u; ++i) {
                fill_pattern(over_orig[i].data(), 64u, 0x12800ULL + i);
            }
            std::array<std::span<uint8_t>, 2> over_par_ok = {
                std::span<uint8_t>(over_orig[0].data() + 64u, 64u),
                std::span<uint8_t>(over_orig[1].data() + 64u, 64u),
            };
            CHECK(p.encode(64u, over_orig, over_par_ok, sc_moved) == CHEETAH_SUCCESS);
            bool over_valid = false;
            CHECK(p.verify(64u, over_orig, over_par_ok, over_valid, sc_moved) == CHEETAH_SUCCESS && over_valid);
            std::array<std::span<uint8_t>, 2> over_par_bad = {
                std::span<uint8_t>(over_orig[0].data() + 32u, 64u),
                std::span<uint8_t>(over_orig[1].data() + 64u, 64u),
            };
            CHECK(p.encode(64u, over_orig, over_par_bad, sc_moved) == CHEETAH_INVALID_ARGUMENT);

            // (g) Verify out_valid overlap protection (address-based plan interior +16 without fabricating bool&,
            //     live bool& inside workspace, and wider-bool verify_wide_bool_impl<uint32_t> destination checks)!
            for (size_t i = 0u; i < 4u; ++i) std::memcpy(xv_orig[i], over_orig[i].data(), 64u);
            for (size_t r = 0u; r < 2u; ++r) std::memcpy(xv_par[r], over_orig[r].data() + 64u, 64u);
            auto* plan_interior_u8 =
                reinterpret_cast<uint8_t*>(const_cast<CheetahPlan*>(p.handle())) + 16u;
            CHECK(cheetah_plan_verify(p.handle(), 64u, raw_d4, raw_r2, plan_interior_u8,
                                      sc_moved.data(), sc_moved.size()) == CHEETAH_INVALID_ARGUMENT);
            if (sc_moved.size() >= 64u) {
                bool* live_ws_bool = ::new (static_cast<void*>(sc_moved.data() + 16u)) bool(true);
                CHECK(p.verify(64u, +raw_d4, +raw_r2, *live_ws_bool, sc_moved.data(), sc_moved.size()) ==
                      CHEETAH_INVALID_ARGUMENT);
                uint32_t* live_ws_u32 = ::new (static_cast<void*>(sc_moved.data() + 16u)) uint32_t(7u);
                CHECK(cheetah::detail::verify_wide_bool_impl<uint32_t>(
                          p.handle(), 64u, raw_d4, raw_r2, *live_ws_u32,
                          sc_moved.data(), sc_moved.size()) == CHEETAH_INVALID_ARGUMENT);
                CHECK(*live_ws_u32 == 7u);
            }
            uint32_t* shard_ov_u32 = ::new (static_cast<void*>(&xv_orig[0][60])) uint32_t(0u);
            std::memcpy(&xv_orig[0][60], over_orig[0].data() + 60u, 4u);
            CHECK(cheetah::detail::verify_wide_bool_impl<uint32_t>(
                      p.handle(), 64u, raw_d4, raw_r2, *shard_ov_u32,
                      sc_moved.data(), sc_moved.size()) == CHEETAH_INVALID_ARGUMENT);
            uint32_t clean_wide_v = 0u;
            CHECK(cheetah::detail::verify_wide_bool_impl<uint32_t>(
                      p.handle(), 64u, raw_d4, raw_r2, clean_wide_v,
                      sc_moved.data(), sc_moved.size()) == CHEETAH_SUCCESS &&
                  clean_wide_v == 1u);

            // (h) R5-P1-02: Plan::recover() must never exempt trailing bytes of oversized optional-array
            //     erased-mask descriptors (`allow_inline_shard_slice = false`)!
            {
                cheetah::Plan p11(1u, 1u);
                cheetah::Scratch sc11 = p11.make_scratch(64u, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 1u);
                alignas(64) std::array<uint8_t, 64> d0_src{};
                alignas(64) std::array<uint8_t, 64> p0_buf{};
                alignas(64) std::array<uint8_t, 64> d0_rec{};
                fill_pattern(d0_src.data(), 64u, 0x5102ULL);
                std::array<std::span<const uint8_t>, 1> enc_d = {std::span<const uint8_t>(d0_src)};
                std::array<std::span<uint8_t>, 1> enc_p = {std::span<uint8_t>(p0_buf)};
                CHECK(p11.encode(64u, enc_d, enc_p, sc11) == CHEETAH_SUCCESS);

                std::array<std::optional<std::array<uint8_t, 128>>, 2> fat_erased{};
                fat_erased[0].emplace();  // truthy -> slot 0 is erased!
                fat_erased[1] = std::nullopt;
                // Aliasing writable erased slot 0 into trailing [64..128) bytes of fat_erased[0] MUST fail!
                std::array<std::span<uint8_t>, 2> bad_shards = {
                    std::span<uint8_t>(fat_erased[0]->data() + 64u, 64u),
                    std::span<uint8_t>(p0_buf),
                };
                CHECK(p11.recover(64u, bad_shards, fat_erased, sc11) == CHEETAH_INVALID_ARGUMENT);
                std::deque<std::optional<std::array<uint8_t, 128>>> noncontig_erased(
                    fat_erased.begin(), fat_erased.end());
                std::array<std::span<uint8_t>, 2> bad_noncontig_shards = {
                    std::span<uint8_t>(noncontig_erased[0]->data() + 64u, 64u),
                    std::span<uint8_t>(p0_buf),
                };
                CHECK(p11.recover(64u, bad_noncontig_shards, noncontig_erased, sc11) == CHEETAH_INVALID_ARGUMENT);

                std::array<std::span<uint8_t>, 2> good_shards = {
                    std::span<uint8_t>(d0_rec),
                    std::span<uint8_t>(p0_buf),
                };
                CHECK(p11.recover(64u, good_shards, fat_erased, sc11) == CHEETAH_SUCCESS);
                CHECK(std::memcmp(d0_rec.data(), d0_src.data(), 64u) == 0);
            }

            // (i) R5-P1-03: Linear O(M) contiguous std::optional<std::array<uint8_t, 64>> validation (M = 32)
            {
                cheetah::Plan p4_32(4u, 32u);
                cheetah::Scratch sc4_32 = p4_32.make_scratch(64u, CHEETAH_OP_ENCODE | CHEETAH_OP_VERIFY);
                std::array<std::array<uint8_t, 64>, 4> d4_src{};
                for (size_t i = 0u; i < 4u; ++i) fill_pattern(d4_src[i].data(), 64u, 0x51030ULL + i);
                std::array<std::optional<std::array<uint8_t, 64>>, 32> opt_p32{};
                for (auto& op : opt_p32) op.emplace();
                CHECK(p4_32.encode(64u, d4_src, opt_p32, sc4_32) == CHEETAH_SUCCESS);
                bool ok4_32 = false;
                CHECK(p4_32.verify(64u, d4_src, opt_p32, ok4_32, sc4_32) == CHEETAH_SUCCESS && ok4_32);

                std::array<std::span<const uint8_t>, 4> aliased_d4 = {
                    std::span<const uint8_t>(d4_src[0]),
                    std::span<const uint8_t>(d4_src[1]),
                    std::span<const uint8_t>(*opt_p32[17]),
                    std::span<const uint8_t>(d4_src[3]),
                };
                CHECK(p4_32.encode(64u, aliased_d4, opt_p32, sc4_32) == CHEETAH_INVALID_ARGUMENT);
            }
        }
    }

    std::printf("[PASS] Shard-EC (bounded + Collaborative IRS), unsorted/dup parity updates, C++20 ranges & guard pages\n");
}

}  // namespace

int main() {
    test_abi_and_diagnostics();
    const std::vector<CheetahCpuIsa> host_isas = discover_host_isas();
    test_error_codes_and_adversarial_misuse();
    test_zero_alloc_thread_pool_and_concurrency();
    test_multi_isa_engines_and_extreme_scale(host_isas);
    test_frozen_golden_wire_vectors(host_isas);
    test_shard_ec_updates_guard_pages_and_cpp20();

    std::printf("ALL CHEETAH_2.0 TESTS PASSED (%d checks)!\n", g_checks.load());
    return 0;
}
