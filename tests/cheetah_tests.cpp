// Comprehensive unit, edge-case, zero-allocation, concurrency, and full-scale
// N = 1..65,536 test suite for Cheetah-RS (include/cheetah.h & include/cheetah.hpp).

#include "cheetah.h"
#include "cheetah.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <numeric>
#include <random>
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

#if defined(_MSC_VER)
# define CHEETAH_TEST_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
# define CHEETAH_TEST_NOINLINE __attribute__((noinline))
#else
# define CHEETAH_TEST_NOINLINE
#endif

// ============================================================================
// Global operator new hook to strictly enforce ZERO hot-path heap allocations
// ============================================================================

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<uint64_t> g_alloc_count{0};

struct ScopedZeroAllocCheck {
    const char* label = nullptr;
    ScopedZeroAllocCheck(const char* lbl) noexcept : label(lbl) {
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

CHEETAH_TEST_NOINLINE void operator delete(void* p) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#if defined(_MSC_VER)
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::align_val_t) noexcept { _aligned_free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::align_val_t) noexcept { _aligned_free(p); }
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::size_t, std::align_val_t) noexcept { _aligned_free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { _aligned_free(p); }
#else
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
CHEETAH_TEST_NOINLINE void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
#endif

// ============================================================================
// Test Helpers
// ============================================================================

namespace {

std::atomic<int> g_checks{0};

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        g_checks.fetch_add(1, std::memory_order_relaxed);                                   \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                   \
        }                                                                                   \
    } while (0)

uint64_t fnv1a_64(const uint8_t* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void fill_deterministic(uint8_t* buf, size_t len, uint32_t seed) noexcept {
    uint64_t x = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(seed) * 0xbf58476d1ce4e5b9ULL);
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        const uint64_t v = x * 2685821657736338717ULL;
        std::memcpy(buf + i, &v, 8u);
    }
    for (; i < len; ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        buf[i] = static_cast<uint8_t>(x >> 56u);
    }
}

enum class Pattern : int {
    AllParity = 0,
    MaxData = 1,
    UniformRandom = 2,
    BurstAcrossCoset = 3,
    AdversarialFrobeniusHasse = 4
};

std::vector<uint8_t> build_erasure_mask(uint32_t K, uint32_t R, Pattern pat, uint32_t seed) {
    const uint32_t N = K + R;
    std::vector<uint8_t> mask(N, 0u);
    if (R == 0u) return mask;

    switch (pat) {
        case Pattern::AllParity:
            for (uint32_t r = 0; r < R; ++r) mask[K + r] = 1u;
            break;

        case Pattern::MaxData: {
            const uint32_t ed = std::min(K, R);
            for (uint32_t i = 0; i < ed; ++i) {
                const uint32_t idx = static_cast<uint32_t>((static_cast<uint64_t>(i) * K) / ed);
                mask[idx] = 1u;
            }
            break;
        }

        case Pattern::UniformRandom: {
            std::vector<uint32_t> perm(N);
            std::iota(perm.begin(), perm.end(), 0u);
            std::mt19937 rng(seed);
            std::shuffle(perm.begin(), perm.end(), rng);
            for (uint32_t i = 0; i < R; ++i) mask[perm[i]] = 1u;
            break;
        }

        case Pattern::BurstAcrossCoset: {
            const uint32_t boundary = (N > 128u) ? 128u : (N / 2u);
            const uint32_t start = (boundary > R / 2u) ? (boundary - R / 2u) : 0u;
            const uint32_t clamped = std::min(start, N - R);
            for (uint32_t i = 0; i < R; ++i) mask[clamped + i] = 1u;
            break;
        }

        case Pattern::AdversarialFrobeniusHasse: {
            uint32_t placed = 0u;
            // When N > 32,640, erase Hasse-extension points [32640..N-1] first!
            if (N > 32640u) {
                for (uint32_t i = 32640u; i < N && placed < R; ++i) {
                    mask[i] = 1u;
                    ++placed;
                }
            }
            // Erase Frobenius-paired / strided indices (0, 1, 128, 129, 256, 257, ...).
            for (uint32_t base = 0u; base < N && placed < R; base += 128u) {
                if (mask[base] == 0u && placed < R) { mask[base] = 1u; ++placed; }
                if (base + 1u < N && mask[base + 1u] == 0u && placed < R) {
                    mask[base + 1u] = 1u;
                    ++placed;
                }
            }
            // Top up to full R erasures if still short.
            for (uint32_t i = 0u; i < N && placed < R; ++i) {
                if (mask[i] == 0u) { mask[i] = 1u; ++placed; }
            }
            break;
        }
    }
    return mask;
}

void verify_plan_all_patterns(uint32_t K,
                              uint32_t R,
                              size_t S,
                              CheetahEngine engine,
                              uint32_t num_threads,
                              bool check_zero_alloc,
                              bool check_decode_all,
                              CheetahCpuIsa cpu_isa = CHEETAH_ISA_AUTO) {
    cheetah::Options opts{};
    opts.engine = engine;
    opts.cpu_isa = cpu_isa;
    opts.num_threads = num_threads;

    cheetah::Codec codec;
    CHECK(cheetah::Codec::create(K, R, S, opts, codec) == CHEETAH_SUCCESS);
    CHECK(codec.original_count() == K);
    CHECK(codec.recovery_count() == R);
    if (num_threads >= 1u && R > 0u) {
        CHECK(codec.num_threads() >= 1u);
        CHECK(codec.num_threads() <= num_threads);
    }

    const size_t ws_bytes = codec.workspace_bytes(S);
    cheetah::Workspace ws = codec.make_workspace(S);
    CHECK(ws.size() == ws_bytes);

    cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer rec_slab(static_cast<size_t>(std::max<uint32_t>(1u, R)) * S);
    cheetah::AlignedBuffer out_orig_slab(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer out_rec_slab(static_cast<size_t>(std::max<uint32_t>(1u, R)) * S);

    std::vector<const uint8_t*> orig_ptrs(K);
    std::vector<uint8_t*> rec_ptrs(R);
    std::vector<uint8_t*> out_orig_ptrs(K);
    std::vector<uint8_t*> out_rec_ptrs(R);

    for (uint32_t i = 0; i < K; ++i) {
        uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * S;
        fill_deterministic(p, S, 0x10000u * K + i + 17u);
        orig_ptrs[i] = p;
        out_orig_ptrs[i] = out_orig_slab.data() + static_cast<size_t>(i) * S;
    }
    for (uint32_t r = 0; r < R; ++r) {
        rec_ptrs[r] = rec_slab.data() + static_cast<size_t>(r) * S;
        out_rec_ptrs[r] = out_rec_slab.data() + static_cast<size_t>(r) * S;
    }

    // Poison workspace before encode.
    if (ws_bytes > 0u) std::memset(ws.data(), 0xEE, ws_bytes);

    if (check_zero_alloc) {
        ScopedZeroAllocCheck guard("cheetah_plan_encode");
        CHECK(codec.encode(S, orig_ptrs, rec_ptrs, ws) == CHEETAH_SUCCESS);
    } else {
        CHECK(codec.encode(S, orig_ptrs, rec_ptrs, ws) == CHEETAH_SUCCESS);
    }

    // Precompute expected checksums of all original + encoded parity shards.
    std::vector<uint64_t> orig_hashes(K);
    std::vector<uint64_t> rec_hashes(R);
    for (uint32_t i = 0; i < K; ++i) orig_hashes[i] = fnv1a_64(orig_ptrs[i], S);
    for (uint32_t r = 0; r < R; ++r) rec_hashes[r] = fnv1a_64(rec_ptrs[r], S);

    std::vector<const uint8_t*> dec_orig(K);
    std::vector<const uint8_t*> dec_rec(R);

    for (int p_idx = 0; p_idx < 5; ++p_idx) {
        const auto pat = static_cast<Pattern>(p_idx);
        const std::vector<uint8_t> mask =
            build_erasure_mask(K, R, pat, 0xA5A5u ^ (K * 31u + R * 7u + static_cast<uint32_t>(p_idx)));

        for (uint32_t i = 0; i < K; ++i) {
            dec_orig[i] = mask[i] ? nullptr : orig_ptrs[i];
            if (mask[i]) std::memset(out_orig_ptrs[i], 0x5A, S);
        }
        for (uint32_t r = 0; r < R; ++r) {
            dec_rec[r] = mask[K + r] ? nullptr : rec_ptrs[r];
            if (mask[K + r]) std::memset(out_rec_ptrs[r], 0xA5, S);
        }

        // Poison workspace before decode.
        if (ws_bytes > 0u) std::memset(ws.data(), 0x99, ws_bytes);

        // 1. RecoverDataOnly (erased recovery slots have NULL output buffers!).
        if (check_zero_alloc) {
            ScopedZeroAllocCheck guard("cheetah_plan_decode");
            CHECK(codec.decode(S, dec_orig, dec_rec, out_orig_ptrs, ws) == CHEETAH_SUCCESS);
        } else {
            CHECK(codec.decode(S, dec_orig, dec_rec, out_orig_ptrs, ws) == CHEETAH_SUCCESS);
        }

        // Verify surviving inputs were NEVER mutated AND lost originals recovered bit-exact.
        for (uint32_t i = 0; i < K; ++i) {
            if (mask[i]) {
                CHECK(std::memcmp(orig_ptrs[i], out_orig_ptrs[i], S) == 0);
            } else {
                CHECK(fnv1a_64(orig_ptrs[i], S) == orig_hashes[i]);
            }
        }
        for (uint32_t r = 0; r < R; ++r) {
            if (!mask[K + r]) {
                CHECK(fnv1a_64(rec_ptrs[r], S) == rec_hashes[r]);
            }
        }

        // 2. CHEETAH_DECODE_ALL (recover BOTH lost originals AND lost parities!).
        if (check_decode_all && R > 0u) {
            for (uint32_t i = 0; i < K; ++i) {
                if (mask[i]) std::memset(out_orig_ptrs[i], 0x3C, S);
            }
            for (uint32_t r = 0; r < R; ++r) {
                if (mask[K + r]) std::memset(out_rec_ptrs[r], 0xC3, S);
            }
            if (ws_bytes > 0u) std::memset(ws.data(), 0x77, ws_bytes);

            if (check_zero_alloc) {
                ScopedZeroAllocCheck guard("cheetah_plan_decode_all");
                CHECK(codec.decode_all(S, dec_orig, dec_rec, out_orig_ptrs, out_rec_ptrs, ws) ==
                      CHEETAH_SUCCESS);
            } else {
                CHECK(codec.decode_all(S, dec_orig, dec_rec, out_orig_ptrs, out_rec_ptrs, ws) ==
                      CHEETAH_SUCCESS);
            }

            for (uint32_t i = 0; i < K; ++i) {
                if (mask[i]) CHECK(std::memcmp(orig_ptrs[i], out_orig_ptrs[i], S) == 0);
            }
            for (uint32_t r = 0; r < R; ++r) {
                if (mask[K + r]) CHECK(std::memcmp(rec_ptrs[r], out_rec_ptrs[r], S) == 0);
            }
        }
    }
}

void test_pre_init_and_diagnostics() {
    CHECK(cheetah_alignment() == 64u);
    CHECK(cheetah_granularity() == 64u);
    CHECK(cheetah::alignment() == 64u);
    CHECK(cheetah::granularity() == 64u);
    CHECK(cheetah_is_supported() == 1);
    CHECK(cheetah::is_supported());

    // Before cheetah_init(), plan/encode/decode MUST return CHEETAH_NOT_INITIALIZED.
    CheetahPlan* plan = nullptr;
    CHECK(cheetah_plan_create(8, 4, 256, nullptr, &plan) == CHEETAH_NOT_INITIALIZED);
    CHECK(plan == nullptr);
    CHECK(cheetah_encode(256, 8, 4, nullptr, nullptr, nullptr, 0) == CHEETAH_NOT_INITIALIZED);
    CHECK(cheetah_decode(256, 8, 4, nullptr, nullptr, nullptr, nullptr, 0) == CHEETAH_NOT_INITIALIZED);
    CHECK(cheetah_workspace_bytes(8, 4, 256, nullptr) == 0u);

    // String helpers and allocator work safely even pre-init.
    CHECK(std::strcmp(cheetah_result_string(CHEETAH_SUCCESS), "CHEETAH_SUCCESS") == 0);
    CHECK(std::strcmp(cheetah_result_string(CHEETAH_NOT_INITIALIZED), "CHEETAH_NOT_INITIALIZED") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_DIRECT), "DIRECT") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_FAFFT), "FAFFT_LCH") == 0);
    CHECK(cheetah_detected_isa() != CHEETAH_ISA_AUTO);
    CHECK(cheetah::detected_isa() == cheetah_detected_isa());
    CHECK(std::strlen(cheetah_isa_name(cheetah_detected_isa())) > 0u);
    CHECK(std::strcmp(cheetah::isa_name(CHEETAH_ISA_SCALAR), "SCALAR") == 0);
    CHECK(std::strcmp(cheetah::isa_name(CHEETAH_ISA_AVX2), "AVX2") == 0);
    CHECK(std::strcmp(cheetah::isa_name(CHEETAH_ISA_NEON), "NEON") == 0);
    CHECK(cheetah_alloc_aligned(0u) == nullptr);
    cheetah_free_aligned(nullptr);
    void* p = cheetah_alloc_aligned(100u);
    CHECK(p != nullptr && (reinterpret_cast<uintptr_t>(p) & 63u) == 0u);
    cheetah_free_aligned(p);

    // Work count helpers work anytime.
    CHECK(cheetah_encode_work_count(0, 4) == 0u);
    CHECK(cheetah_encode_work_count(4, 0) == 0u);
    CHECK(cheetah_encode_work_count(32, 8) >= 8u);
    CHECK(cheetah_decode_work_count(32, 8) >= 40u);

    // Initialize concurrently from 4 threads (idempotent & thread-safe).
    std::vector<std::thread> threads;
    std::atomic<int> ok_cnt{0};
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&]() {
            if (cheetah_init() == CHEETAH_SUCCESS) ok_cnt.fetch_add(1);
        });
    }
    for (auto& th : threads) th.join();
    CHECK(ok_cnt.load() == 4);
    CHECK(cheetah::init() == CHEETAH_SUCCESS);
    std::printf("[PASS] pre-init, diagnostics, and thread-safe init\n");
}

void test_error_codes() {
    CheetahPlan* plan = nullptr;
    CHECK(cheetah_plan_create(8, 4, 256, nullptr, nullptr) == CHEETAH_INVALID_ARGUMENT);
    CHECK(cheetah_plan_create(0, 4, 256, nullptr, &plan) == CHEETAH_INVALID_COUNTS);
    CHECK(cheetah_plan_create(65537, 0, 256, nullptr, &plan) == CHEETAH_INVALID_COUNTS);
    CHECK(cheetah_plan_create(40000, 25537, 256, nullptr, &plan) == CHEETAH_INVALID_COUNTS);
    CHECK(cheetah_plan_create(8, 4, 0, nullptr, &plan) == CHEETAH_INVALID_SIZE);
    CHECK(cheetah_plan_create(8, 4, 63, nullptr, &plan) == CHEETAH_INVALID_SIZE);
    CHECK(cheetah_plan_create(8, 4, 100, nullptr, &plan) == CHEETAH_INVALID_SIZE);

    // Invalid options (populate out-of-range enum fields via memcpy to avoid C++ enum-load UB).
    CheetahOptions bad_opts = cheetah_options_default();
    bad_opts.struct_size = 4u;
    CHECK(cheetah_plan_create(8, 4, 256, &bad_opts, &plan) == CHEETAH_INVALID_ARGUMENT);
    bad_opts = cheetah_options_default();
    bad_opts.flags = 1u;
    CHECK(cheetah_plan_create(8, 4, 256, &bad_opts, &plan) == CHEETAH_INVALID_ARGUMENT);
    for (int bad_eng_val : {7, 99, -1}) {
        bad_opts = cheetah_options_default();
        const auto v = static_cast<std::underlying_type_t<CheetahEngine>>(bad_eng_val);
        std::memcpy(&bad_opts.engine, &v, sizeof(v));
        CHECK(cheetah_plan_create(8, 4, 256, &bad_opts, &plan) == CHEETAH_INVALID_ARGUMENT);
    }
    for (int bad_isa_val : {6, 99, -1}) {
        bad_opts = cheetah_options_default();
        const auto v = static_cast<std::underlying_type_t<CheetahCpuIsa>>(bad_isa_val);
        std::memcpy(&bad_opts.cpu_isa, &v, sizeof(v));
        CHECK(cheetah_plan_create(8, 4, 256, &bad_opts, &plan) == CHEETAH_INVALID_ARGUMENT);
    }

    // Overflow / huge buffer_bytes upper bound checks ([H1]).
    const size_t huge_aligned_1 = ((std::numeric_limits<size_t>::max() / 4u) & ~size_t(63u)) + 64u;
    const size_t huge_aligned_2 = std::numeric_limits<size_t>::max() & ~size_t(63u);
    CHECK(cheetah_plan_create(8, 4, huge_aligned_1, nullptr, &plan) == CHEETAH_INVALID_SIZE);
    CHECK(cheetah_plan_create(8, 4, huge_aligned_2, nullptr, &plan) == CHEETAH_INVALID_SIZE);
    CHECK(cheetah_workspace_bytes(8, 4, huge_aligned_1, nullptr) == 0u);
    CHECK(cheetah_workspace_bytes(8, 4, huge_aligned_2, nullptr) == 0u);
    CHECK(cheetah_alloc_aligned(std::numeric_limits<size_t>::max()) == nullptr);
    CHECK(cheetah_alloc_aligned(std::numeric_limits<size_t>::max() - 16u) == nullptr);

    // Requesting a foreign-architecture ISA must return CHEETAH_PLATFORM_UNSUPPORTED.
    {
        CheetahOptions foreign = cheetah_options_default();
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        foreign.cpu_isa = CHEETAH_ISA_NEON;
        CHECK(cheetah_plan_create(8, 4, 256, &foreign, &plan) == CHEETAH_PLATFORM_UNSUPPORTED);
#elif defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64)
        foreign.cpu_isa = CHEETAH_ISA_AVX2_GFNI;
        CHECK(cheetah_plan_create(8, 4, 256, &foreign, &plan) == CHEETAH_PLATFORM_UNSUPPORTED);
        foreign.cpu_isa = CHEETAH_ISA_AVX2;
        CHECK(cheetah_plan_create(8, 4, 256, &foreign, &plan) == CHEETAH_PLATFORM_UNSUPPORTED);
        foreign.cpu_isa = CHEETAH_ISA_SSSE3;
        CHECK(cheetah_plan_create(8, 4, 256, &foreign, &plan) == CHEETAH_PLATFORM_UNSUPPORTED);
#endif
    }

    // Unsupported engine domains.
    CheetahOptions uopts = cheetah_options_default();
    uopts.engine = CHEETAH_ENGINE_GF256_LCH;
    CHECK(cheetah_plan_create(200, 57, 256, &uopts, &plan) == CHEETAH_UNSUPPORTED);
    uopts.engine = CHEETAH_ENGINE_FAFFT;
    CHECK(cheetah_plan_create(8, 0, 256, &uopts, &plan) == CHEETAH_UNSUPPORTED);
    uopts.engine = CHEETAH_ENGINE_FAFFT_DIRECT;
    CHECK(cheetah_plan_create(32000, 897, 256, &uopts, &plan) == CHEETAH_UNSUPPORTED);
    uopts.engine = CHEETAH_ENGINE_FAFFT_DEG4;
    CHECK(cheetah_plan_create(1, 0, 256, &uopts, &plan) == CHEETAH_UNSUPPORTED);

    // Valid plan error checks.
    CHECK(cheetah_plan_create(8, 4, 256, nullptr, &plan) == CHEETAH_SUCCESS);
    const size_t req_ws = cheetah_plan_workspace_bytes(plan, 256);
    CHECK(req_ws > 0u);
    cheetah::AlignedBuffer ws(req_ws + 64u);
    cheetah::AlignedBuffer slab(12u * 256u + 64u);

    std::array<const void*, 8> orig{};
    std::array<void*, 4> rec{};
    std::array<const void*, 4> rec_const{};
    std::array<void*, 8> out{};
    for (size_t i = 0; i < 8; ++i) {
        orig[i] = slab.data() + i * 256u;
        out[i] = slab.data() + i * 256u;
    }
    for (size_t r = 0; r < 4; ++r) {
        rec[r] = slab.data() + (8u + r) * 256u;
        rec_const[r] = rec[r];
    }

    // Bad alignment, huge overflow size, & workspace too small on encode.
    CHECK(cheetah_plan_workspace_bytes(plan, huge_aligned_1) == 0u);
    CHECK(cheetah_plan_workspace_bytes(plan, huge_aligned_2) == 0u);
    CHECK(cheetah_plan_encode(plan, huge_aligned_1, orig.data(), rec.data(), ws.data(), req_ws) ==
          CHEETAH_INVALID_SIZE);
    CHECK(cheetah_plan_decode(plan, huge_aligned_1, orig.data(), rec_const.data(), out.data(),
                              ws.data(), req_ws) == CHEETAH_INVALID_SIZE);
    CHECK(cheetah_plan_encode(nullptr, 256, orig.data(), rec.data(), ws.data(), req_ws) ==
          CHEETAH_INVALID_ARGUMENT);
    CHECK(cheetah_plan_encode(plan, 127, orig.data(), rec.data(), ws.data(), req_ws) ==
          CHEETAH_INVALID_SIZE);
    CHECK(cheetah_plan_encode(plan, 256, orig.data(), rec.data(), nullptr, req_ws) ==
          CHEETAH_INVALID_ARGUMENT);
    CHECK(cheetah_plan_encode(plan, 256, orig.data(), rec.data(), ws.data() + 16, req_ws) ==
          CHEETAH_BAD_ALIGNMENT);
    CHECK(cheetah_plan_encode(plan, 256, orig.data(), rec.data(), ws.data(), req_ws - 1u) ==
          CHEETAH_WORKSPACE_TOO_SMALL);

    auto orig_unaligned = orig;
    orig_unaligned[3] = slab.data() + 3u * 256u + 32u;
    CHECK(cheetah_plan_encode(plan, 256, orig_unaligned.data(), rec.data(), ws.data(), req_ws) ==
          CHEETAH_BAD_ALIGNMENT);

    // Encode valid data, then test decode errors.
    CHECK(cheetah_plan_encode(plan, 256, orig.data(), rec.data(), ws.data(), req_ws) ==
          CHEETAH_SUCCESS);

    // Too many erasures (5 > 4) -> CHEETAH_NEED_MORE_DATA.
    auto dec_orig = orig;
    for (int i = 0; i < 5; ++i) dec_orig[i] = nullptr;
    CHECK(cheetah_plan_decode(plan, 256, dec_orig.data(), rec_const.data(), out.data(),
                              ws.data(), req_ws) == CHEETAH_NEED_MORE_DATA);

    // Missing recovered_original when data lost -> CHEETAH_INVALID_ARGUMENT.
    dec_orig = orig;
    dec_orig[0] = nullptr;
    CHECK(cheetah_plan_decode(plan, 256, dec_orig.data(), rec_const.data(), nullptr,
                              ws.data(), req_ws) == CHEETAH_INVALID_ARGUMENT);
    auto out_unaligned = out;
    out_unaligned[0] = slab.data() + 8u;
    CHECK(cheetah_plan_decode(plan, 256, dec_orig.data(), rec_const.data(), out_unaligned.data(),
                              ws.data(), req_ws) == CHEETAH_BAD_ALIGNMENT);

    // Invalid decode flags -> CHEETAH_INVALID_ARGUMENT.
    CHECK(cheetah_plan_decode_ex(plan, 256, orig.data(), rec_const.data(), out.data(), nullptr,
                                 42u, ws.data(), req_ws) == CHEETAH_INVALID_ARGUMENT);

    // Zero erasures with NULL recovered_original -> CHEETAH_SUCCESS!
    CHECK(cheetah_plan_decode(plan, 256, orig.data(), rec_const.data(), nullptr,
                              ws.data(), req_ws) == CHEETAH_SUCCESS);

    cheetah_plan_destroy(plan);
    cheetah_plan_destroy(nullptr);

    // Recovery count == 0 error behavior.
    CHECK(cheetah_plan_create(4, 0, 128, nullptr, &plan) == CHEETAH_SUCCESS);
    CHECK(cheetah_plan_workspace_bytes(plan, 128) == 0u);
    CHECK(cheetah_plan_encode(plan, 128, orig.data(), nullptr, nullptr, 0u) == CHEETAH_SUCCESS);
    dec_orig = orig;
    dec_orig[2] = nullptr;
    CHECK(cheetah_plan_decode(plan, 128, dec_orig.data(), nullptr, nullptr, nullptr, 0u) ==
          CHEETAH_NEED_MORE_DATA);
    cheetah_plan_destroy(plan);

    std::printf("[PASS] all error codes and boundary checks\n");
}

void test_oneshot_and_plan_reuse() {
    const uint32_t K = 40, R = 10;
    const size_t S = 1024;
    const size_t ws_bytes = cheetah_workspace_bytes(K, R, S, nullptr);
    CHECK(ws_bytes > 0u);
    cheetah::Workspace ws(ws_bytes);

    cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer rec_slab(static_cast<size_t>(R) * S);
    cheetah::AlignedBuffer out_slab(static_cast<size_t>(K) * S);
    std::vector<const void*> orig(K), dec_orig(K), dec_rec(R);
    std::vector<void*> rec(R), out(K);
    for (uint32_t i = 0; i < K; ++i) {
        uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * S;
        fill_deterministic(p, S, 777u + i);
        orig[i] = dec_orig[i] = p;
        out[i] = out_slab.data() + static_cast<size_t>(i) * S;
    }
    for (uint32_t r = 0; r < R; ++r) {
        rec[r] = rec_slab.data() + static_cast<size_t>(r) * S;
        dec_rec[r] = rec[r];
    }

    CHECK(cheetah_encode(S, K, R, orig.data(), rec.data(), ws.data(), ws.size()) == CHEETAH_SUCCESS);
    for (uint32_t i = 0; i < 7u; ++i) dec_orig[i * 5u] = nullptr;
    for (uint32_t r = 0; r < 3u; ++r) dec_rec[r * 3u] = nullptr;
    CHECK(cheetah_decode(S, K, R, dec_orig.data(), dec_rec.data(), out.data(),
                         ws.data(), ws.size()) == CHEETAH_SUCCESS);
    for (uint32_t i = 0; i < 7u; ++i) {
        CHECK(std::memcmp(orig[i * 5u], out[i * 5u], S) == 0);
    }

    // Reuse a single plan created for S=4096 at multiple different valid sizes {64, 512, 8192}!
    cheetah::Codec codec(K, R, 4096u);
    for (size_t s_cur : {size_t(64), size_t(512), size_t(8192)}) {
        ws.ensure(codec.workspace_bytes(s_cur));
        cheetah::AlignedBuffer os(static_cast<size_t>(K) * s_cur);
        cheetah::AlignedBuffer rs(static_cast<size_t>(R) * s_cur);
        cheetah::AlignedBuffer out_s(static_cast<size_t>(K) * s_cur);
        std::vector<const uint8_t*> op(K), dop(K), drp(R);
        std::vector<uint8_t*> rp(R), outp(K);
        for (uint32_t i = 0; i < K; ++i) {
            uint8_t* p = os.data() + static_cast<size_t>(i) * s_cur;
            fill_deterministic(p, s_cur, static_cast<uint32_t>(s_cur) + i);
            op[i] = dop[i] = p;
            outp[i] = out_s.data() + static_cast<size_t>(i) * s_cur;
        }
        for (uint32_t r = 0; r < R; ++r) {
            rp[r] = rs.data() + static_cast<size_t>(r) * s_cur;
            drp[r] = rp[r];
        }
        CHECK(codec.encode(s_cur, op, rp, ws) == CHEETAH_SUCCESS);
        for (uint32_t i = 0; i < R; ++i) dop[i * 4u] = nullptr;
        CHECK(codec.decode(s_cur, dop, drp, outp, ws) == CHEETAH_SUCCESS);
        for (uint32_t i = 0; i < R; ++i) {
            CHECK(std::memcmp(op[i * 4u], outp[i * 4u], s_cur) == 0);
        }
    }
    std::printf("[PASS] one-shot C API and cross-size plan reuse\n");
}

void test_concurrent_shared_plan() {
    // Share ONE const CheetahPlan* simultaneously across 4 threads with disjoint workspaces,
    // for BOTH a 1T plan (lock-free!) and a 4T plan (pool_mutex serialized!).
    for (uint32_t plan_threads : {1u, 4u}) {
        cheetah::Options opts{};
        opts.engine = CHEETAH_ENGINE_TOWER_LCH;
        opts.num_threads = plan_threads;
        cheetah::Codec codec(192, 64, 1024, opts);

        std::vector<std::thread> workers;
        for (int tid = 0; tid < 4; ++tid) {
            workers.emplace_back([&, tid]() {
                const uint32_t K = 192, R = 64;
                const size_t S = 1024;
                cheetah::Workspace ws = codec.make_workspace(S);
                cheetah::AlignedBuffer os(static_cast<size_t>(K) * S);
                cheetah::AlignedBuffer rs(static_cast<size_t>(R) * S);
                cheetah::AlignedBuffer outs(static_cast<size_t>(K) * S);
                std::vector<const uint8_t*> op(K), dop(K), drp(R);
                std::vector<uint8_t*> rp(R), outp(K);
                for (uint32_t i = 0; i < K; ++i) {
                    uint8_t* p = os.data() + static_cast<size_t>(i) * S;
                    fill_deterministic(p, S, static_cast<uint32_t>(tid * 10000 + i));
                    op[i] = dop[i] = p;
                    outp[i] = outs.data() + static_cast<size_t>(i) * S;
                }
                for (uint32_t r = 0; r < R; ++r) {
                    rp[r] = rs.data() + static_cast<size_t>(r) * S;
                    drp[r] = rp[r];
                }
                CHECK(codec.encode(S, op, rp, ws) == CHEETAH_SUCCESS);
                for (uint32_t i = 0; i < 48; ++i) dop[i * 3u + static_cast<uint32_t>(tid % 3)] = nullptr;
                for (uint32_t r = 0; r < 16; ++r) drp[r * 4u + static_cast<uint32_t>(tid % 4)] = nullptr;
                CHECK(codec.decode(S, dop, drp, outp, ws) == CHEETAH_SUCCESS);
                for (uint32_t i = 0; i < 48; ++i) {
                    const uint32_t idx = i * 3u + static_cast<uint32_t>(tid % 3);
                    CHECK(std::memcmp(op[idx], outp[idx], S) == 0);
                }
            });
        }
        for (auto& w : workers) w.join();
    }
    std::printf("[PASS] concurrent calls sharing const CheetahPlan* (1T and 4T plans)\n");
}

void test_full_range_and_all_engines() {
    // 1. AUTO engine sweep across N = 1 .. 65,536 (all 5 erasure patterns, poisoned workspaces,
    //    strict zero-allocation hot-path checks!).
    struct Case { uint32_t K; uint32_t R; size_t S; uint32_t threads; bool decode_all; };
    const std::vector<Case> auto_cases = {
        {1,     0,    64,   1, false},
        {1,     1,    64,   1, true},
        {4,     2,    128,  1, true},
        {10,    4,    256,  1, true},
        {16,    4,    512,  1, true},
        {40,    8,    512,  1, true},
        {64,    16,   512,  1, true},
        {150,   106,  256,  1, true},   // N = 256 mid-rate
        {200,   50,   256,  1, true},   // N = 250
        {256,   64,   256,  1, true},   // N = 320
        {384,   128,  256,  4, true},   // N = 512 MT
        {1024,  256,  256,  4, true},   // N = 1280 MT
        {3072,  1024, 256,  4, true},   // N = 4096 MT
        {12288, 4096, 128,  8, true},   // N = 16384 MT (incl. DECODE_ALL)
        {24480, 8160, 128,  8, true},   // N = 32640 (3B Rem block-aligned Hasse promotion + DECODE_ALL)
        {28672, 4096, 128,  8, true},   // N = 32768 (Hasse extension + DECODE_ALL)
        {28800, 4096, 128,  8, true},   // N = 32896 (max 16-bit FAFFT+Hasse + DECODE_ALL)
        {45056, 4096, 64,   8, true},   // N = 49152 (incl. DECODE_ALL)
        {61440, 4096, 64,   8, true},   // N = 65536 (full 16-bit limit + DECODE_ALL)
        {1024,  256,  1024, 0, true},   // num_threads = 0 (auto-tuned!)
    };

    for (const auto& c : auto_cases) {
        verify_plan_all_patterns(c.K, c.R, c.S, CHEETAH_ENGINE_AUTO, c.threads,
                                 /*check_zero_alloc=*/true, c.decode_all);
    }
    std::printf("[PASS] AUTO engine full range N = 1..65,536 (all 5 patterns, zero hot allocs)\n");

    // 2. Explicit forced engine matrix (every single engine verified + zero allocs!).
    struct EngineCase { CheetahEngine eng; uint32_t K; uint32_t R; size_t S; uint32_t threads; };
    const std::vector<EngineCase> forced_cases = {
        {CHEETAH_ENGINE_DIRECT,       16,    1,    256, 1},  // RAID-5 fastpath
        {CHEETAH_ENGINE_DIRECT,       12,    2,    256, 1},  // RAID-6 fastpath
        {CHEETAH_ENGINE_DIRECT,       10,    4,    256, 1},  // GF(2^8) Cauchy small
        {CHEETAH_ENGINE_DIRECT,       80,    40,   128, 4},  // GF(2^8) ed > 32 two-phase MT
        {CHEETAH_ENGINE_DIRECT,       320,   8,    256, 4},  // GF(2^16) Direct MT
        {CHEETAH_ENGINE_GF256_LCH,    10,    4,    256, 1},
        {CHEETAH_ENGINE_GF256_LCH,    150,   106,  256, 4},
        {CHEETAH_ENGINE_TOWER_LCH,    10,    4,    256, 1},
        {CHEETAH_ENGINE_TOWER_LCH,    256,   64,   256, 4},
        {CHEETAH_ENGINE_TOWER_LCH,    3072,  1024, 128, 4},
        {CHEETAH_ENGINE_FAFFT,        10,    4,    256, 1},
        {CHEETAH_ENGINE_FAFFT,        256,   64,   256, 4},
        {CHEETAH_ENGINE_FAFFT,        24480, 8160, 64,  8},  // N = 32640 Variant 3B Rem (96 Hasse parity slots)
        {CHEETAH_ENGINE_FAFFT,        28800, 4096, 64,  8},  // N = 32896 Variant 3B Hasse!
        {CHEETAH_ENGINE_FAFFT,        45056, 4096, 64,  8},  // N = 49152 auto-promotes to Deg-4 4B
        {CHEETAH_ENGINE_FAFFT_DIRECT, 256,   64,   256, 4},  // Variant 3A
        {CHEETAH_ENGINE_FAFFT_DIRECT, 28800, 4096, 64,  8},  // Variant 3A Hasse!
        {CHEETAH_ENGINE_FAFFT_DEG4,   256,   64,   256, 4},  // Variant 4B
        {CHEETAH_ENGINE_FAFFT_DEG4,   61440, 4096, 64,  8},  // Variant 4B N = 65536!
    };

    for (const auto& fc : forced_cases) {
        verify_plan_all_patterns(fc.K, fc.R, fc.S, fc.eng, fc.threads,
                                 /*check_zero_alloc=*/true, /*check_decode_all=*/true);
    }
    std::printf("[PASS] all 6 explicit engines verified across 1T/MT with ZERO hot-path heap allocs\n");
}

int read_process_thread_count() {
#if defined(__linux__)
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("Threads:", 0) == 0) {
            return std::atoi(line.c_str() + 8);
        }
    }
#endif
    return -1;
}

void test_const_prot_read_and_no_thread_leak() {
    // 1. Regression test for [V-CHEETAH-BUG-2]: cheetah_workspace_bytes() with num_threads != 1
    //    must NEVER spawn/leak persistent OS worker threads!
    const int threads_before = read_process_thread_count();
    for (uint32_t i = 0; i < 40u; ++i) {
        CheetahOptions opts = cheetah_options_default();
        opts.num_threads = (i % 3u == 0u) ? 0u : ((i % 3u == 1u) ? 8u : 16u);
        opts.engine = (i % 2u == 0u) ? CHEETAH_ENGINE_AUTO : CHEETAH_ENGINE_TOWER_LCH;
        const size_t ws = cheetah_workspace_bytes(64u + i * 4u, 16u + (i % 8u), 4096u, &opts);
        CHECK(ws > 0u);
    }
    if (threads_before >= 1) {
        const int threads_after = read_process_thread_count();
        CHECK(threads_after == threads_before);
    }

#if defined(__unix__) || defined(__APPLE__)
    // 2. Regression test for [V-CHEETAH-BUG-1]: mprotect(PROT_READ) on ALL surviving
    //    original AND surviving parity shards across ALL 6 engines under CHEETAH_DECODE_ALL
    //    (both pure partial-parity loss AND mixed data + partial-parity loss!).
    const long page_sz_raw = sysconf(_SC_PAGESIZE);
    const size_t page_sz = (page_sz_raw > 0) ? static_cast<size_t>(page_sz_raw) : size_t(4096u);
    const size_t S = page_sz;  // Exact page size (multiple of 64B) so every shard is page-isolated!

    struct ProtCase { CheetahEngine eng; uint32_t K; uint32_t R; };
    const std::vector<ProtCase> prot_cases = {
        {CHEETAH_ENGINE_DIRECT,       12, 4},
        {CHEETAH_ENGINE_GF256_LCH,    48, 16},
        {CHEETAH_ENGINE_TOWER_LCH,    192, 64},
        {CHEETAH_ENGINE_FAFFT,        192, 64},
        {CHEETAH_ENGINE_FAFFT_DIRECT, 192, 64},
        {CHEETAH_ENGINE_FAFFT_DEG4,   192, 64},
    };

    // Test mprotect(PROT_READ) on BOTH the host's detected ISA and portable Scalar/AVX2!
    std::vector<CheetahCpuIsa> prot_isas = {cheetah_detected_isa()};
    if (cheetah_detected_isa() != CHEETAH_ISA_SCALAR) prot_isas.push_back(CHEETAH_ISA_SCALAR);
    {
        CheetahOptions probe = cheetah_options_default();
        probe.cpu_isa = CHEETAH_ISA_AVX2;
        CheetahPlan* p = nullptr;
        if (cheetah_detected_isa() != CHEETAH_ISA_AVX2 &&
            cheetah_plan_create(8, 4, 256, &probe, &p) == CHEETAH_SUCCESS) {
            cheetah_plan_destroy(p);
            prot_isas.push_back(CHEETAH_ISA_AVX2);
        }
    }

    for (CheetahCpuIsa isa : prot_isas) {
    for (const auto& pc : prot_cases) {
        cheetah::Options opts{};
        opts.engine = pc.eng;
        opts.cpu_isa = isa;
        opts.num_threads = 1u;
        cheetah::Codec codec(pc.K, pc.R, S, opts);
        CHECK(codec.isa() == isa);
        cheetah::Workspace ws = codec.make_workspace(S);

        // Allocate mmap page-aligned slabs for originals and parities so we can mprotect(PROT_READ).
        const size_t orig_bytes = static_cast<size_t>(pc.K) * S;
        const size_t rec_bytes = static_cast<size_t>(pc.R) * S;
        uint8_t* orig_mem = static_cast<uint8_t*>(
            mmap(nullptr, orig_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        uint8_t* rec_mem = static_cast<uint8_t*>(
            mmap(nullptr, rec_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        CHECK(orig_mem != MAP_FAILED && rec_mem != MAP_FAILED);

        cheetah::AlignedBuffer out_orig_slab(orig_bytes);
        cheetah::AlignedBuffer out_rec_slab(rec_bytes);

        std::vector<const uint8_t*> orig_ptrs(pc.K);
        std::vector<uint8_t*> rec_ptrs(pc.R);
        std::vector<uint8_t*> out_orig_ptrs(pc.K);
        std::vector<uint8_t*> out_rec_ptrs(pc.R);
        for (uint32_t i = 0; i < pc.K; ++i) {
            fill_deterministic(orig_mem + static_cast<size_t>(i) * S, S, 0x3300u + i);
            orig_ptrs[i] = orig_mem + static_cast<size_t>(i) * S;
            out_orig_ptrs[i] = out_orig_slab.data() + static_cast<size_t>(i) * S;
        }
        for (uint32_t r = 0; r < pc.R; ++r) {
            rec_ptrs[r] = rec_mem + static_cast<size_t>(r) * S;
            out_rec_ptrs[r] = out_rec_slab.data() + static_cast<size_t>(r) * S;
        }

        CHECK(codec.encode(S, orig_ptrs, rec_ptrs, ws) == CHEETAH_SUCCESS);

        // Lock ALL original and parity pages strictly READ-ONLY!
        CHECK(mprotect(orig_mem, orig_bytes, PROT_READ) == 0);
        CHECK(mprotect(rec_mem, rec_bytes, PROT_READ) == 0);

        // Case A: Pure partial parity erasure (0 data lost, half of parities lost -> surviving parities are PROT_READ!).
        {
            std::vector<const uint8_t*> dec_orig = orig_ptrs;
            std::vector<const uint8_t*> dec_rec(pc.R);
            for (uint32_t r = 0; r < pc.R; ++r) {
                dec_rec[r] = (r % 2u == 0u) ? nullptr : rec_ptrs[r];
                if (r % 2u == 0u) std::memset(out_rec_ptrs[r], 0xAA, S);
            }
            CHECK(codec.decode_all(S, dec_orig, dec_rec, out_orig_ptrs, out_rec_ptrs, ws) == CHEETAH_SUCCESS);
            for (uint32_t r = 0; r < pc.R; r += 2u) {
                CHECK(std::memcmp(rec_ptrs[r], out_rec_ptrs[r], S) == 0);
            }
        }

        // Case B: Mixed data + partial parity erasure (some data lost, some parities lost, some parities PROT_READ!).
        {
            std::vector<const uint8_t*> dec_orig = orig_ptrs;
            std::vector<const uint8_t*> dec_rec(pc.R);
            const uint32_t lose_d = std::max<uint32_t>(1u, pc.R / 2u);
            const uint32_t lose_p = std::max<uint32_t>(1u, pc.R - lose_d - 1u);
            for (uint32_t i = 0; i < lose_d; ++i) {
                dec_orig[i * 2u] = nullptr;
                std::memset(out_orig_ptrs[i * 2u], 0x55, S);
            }
            for (uint32_t r = 0; r < pc.R; ++r) {
                if (r < lose_p) {
                    dec_rec[r] = nullptr;
                    std::memset(out_rec_ptrs[r], 0xBB, S);
                } else {
                    dec_rec[r] = rec_ptrs[r];  // Strictly PROT_READ!
                }
            }
            CHECK(codec.decode_all(S, dec_orig, dec_rec, out_orig_ptrs, out_rec_ptrs, ws) == CHEETAH_SUCCESS);
            for (uint32_t i = 0; i < lose_d; ++i) {
                CHECK(std::memcmp(orig_ptrs[i * 2u], out_orig_ptrs[i * 2u], S) == 0);
            }
            for (uint32_t r = 0; r < lose_p; ++r) {
                CHECK(std::memcmp(rec_ptrs[r], out_rec_ptrs[r], S) == 0);
            }
        }

        munmap(orig_mem, orig_bytes);
        munmap(rec_mem, rec_bytes);
    }
    }
#endif

    std::printf("[PASS] mprotect(PROT_READ) const-correctness across all 6 engines & ISAs + zero thread-pool leak\n");
}

void test_multi_isa_interop_and_backends() {
    const CheetahCpuIsa candidates[] = {
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_AVX2,
        CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_NEON,
        CHEETAH_ISA_SCALAR,
    };
    std::vector<CheetahCpuIsa> avail;
    for (CheetahCpuIsa isa : candidates) {
        CheetahOptions probe = cheetah_options_default();
        probe.cpu_isa = isa;
        CheetahPlan* p = nullptr;
        if (cheetah_plan_create(8, 4, 256, &probe, &p) == CHEETAH_SUCCESS) {
            CHECK(cheetah_plan_isa(p) == isa);
            cheetah_plan_destroy(p);
            avail.push_back(isa);
        }
    }
    CHECK(!avail.empty());
    CHECK(std::find(avail.begin(), avail.end(), CHEETAH_ISA_SCALAR) != avail.end());
    CHECK(avail[0] == cheetah_detected_isa());

    // 1. Cross-ISA bit-exact wire-format interop across ALL 6 engines and all rate profiles!
    struct InteropCase { CheetahEngine eng; uint32_t K; uint32_t R; size_t S; };
    const std::vector<InteropCase> interop_cases = {
        {CHEETAH_ENGINE_DIRECT,       16,   1,   256},  // RAID-5
        {CHEETAH_ENGINE_DIRECT,       12,   2,   256},  // RAID-6
        {CHEETAH_ENGINE_DIRECT,       10,   4,   256},  // GF(2^8) Cauchy
        {CHEETAH_ENGINE_DIRECT,       300,  6,   256},  // GF(2^16) Cauchy
        {CHEETAH_ENGINE_GF256_LCH,    48,   16,  256},  // GF256 LCH HighRate
        {CHEETAH_ENGINE_GF256_LCH,    16,   48,  256},  // GF256 LCH LowRate
        {CHEETAH_ENGINE_GF256_LCH,    150,  106, 256},  // GF256 LCH MidRateFull
        {CHEETAH_ENGINE_TOWER_LCH,    256,  64,  256},  // Tower LCH HighRate
        {CHEETAH_ENGINE_TOWER_LCH,    64,   256, 256},  // Tower LCH LowRate
        {CHEETAH_ENGINE_TOWER_LCH,    300,   212,   256},  // Tower LCH HighRate (N=512)
        {CHEETAH_ENGINE_TOWER_LCH,    40000, 25536, 64},   // Tower LCH true MidRateFull (N=65536)
        {CHEETAH_ENGINE_FAFFT,        256,   64,    256},  // FAFFT 3B Hasse-free
        {CHEETAH_ENGINE_FAFFT,        28672, 4096, 64},  // FAFFT 3B Hasse extension (N > 32,640)
        {CHEETAH_ENGINE_FAFFT_DIRECT, 256,   64,  256},  // FAFFT 3A Direct
        {CHEETAH_ENGINE_FAFFT_DEG4,   256,   64,  256},  // FAFFT 4B Deg-4 (M2=1)
        {CHEETAH_ENGINE_FAFFT_DEG4,   16000, 2000, 64},  // FAFFT 4B Deg-4 (M2=2 outer Taylor!)
    };

    const CheetahCpuIsa ref_isa = avail[0];
    for (const auto& ic : interop_cases) {
        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(ic.K) * ic.S);
        cheetah::AlignedBuffer ref_rec_slab(static_cast<size_t>(ic.R) * ic.S);
        std::vector<const uint8_t*> orig_ptrs(ic.K);
        std::vector<uint8_t*> ref_rec_ptrs(ic.R);
        for (uint32_t i = 0; i < ic.K; ++i) {
            uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * ic.S;
            fill_deterministic(p, ic.S, 0x7700u + static_cast<uint32_t>(ic.eng) * 1000u + i);
            orig_ptrs[i] = p;
        }
        for (uint32_t r = 0; r < ic.R; ++r) {
            ref_rec_ptrs[r] = ref_rec_slab.data() + static_cast<size_t>(r) * ic.S;
        }

        // Encode reference parities on fastest detected host ISA.
        cheetah::Options ropts{};
        ropts.engine = ic.eng;
        ropts.cpu_isa = ref_isa;
        ropts.num_threads = 1u;
        cheetah::Codec ref_codec(ic.K, ic.R, ic.S, ropts);
        cheetah::Workspace ref_ws = ref_codec.make_workspace(ic.S);
        CHECK(ref_codec.encode(ic.S, orig_ptrs, ref_rec_ptrs, ref_ws) == CHEETAH_SUCCESS);

        // Verify EVERY available ISA produces 100% bit-exact parity bytes AND decodes ref parities!
        const auto mask = build_erasure_mask(ic.K, ic.R, Pattern::UniformRandom, 0xABCDu + ic.K);
        for (CheetahCpuIsa isa : avail) {
            cheetah::Options opts{};
            opts.engine = ic.eng;
            opts.cpu_isa = isa;
            opts.num_threads = 2u;
            cheetah::Codec codec(ic.K, ic.R, ic.S, opts);
            CHECK(codec.isa() == isa);
            cheetah::Workspace ws = codec.make_workspace(ic.S);

            cheetah::AlignedBuffer isa_rec_slab(static_cast<size_t>(ic.R) * ic.S);
            std::vector<uint8_t*> isa_rec_ptrs(ic.R);
            for (uint32_t r = 0; r < ic.R; ++r) {
                isa_rec_ptrs[r] = isa_rec_slab.data() + static_cast<size_t>(r) * ic.S;
            }
            {
                ScopedZeroAllocCheck guard("cross_isa_encode");
                CHECK(codec.encode(ic.S, orig_ptrs, isa_rec_ptrs, ws) == CHEETAH_SUCCESS);
            }
            // Bit-exact wire parity check against ref_isa!
            for (uint32_t r = 0; r < ic.R; ++r) {
                CHECK(std::memcmp(ref_rec_ptrs[r], isa_rec_ptrs[r], ic.S) == 0);
            }

            // Cross-decode ref_isa's encoded parities on `isa`!
            cheetah::AlignedBuffer out_orig(static_cast<size_t>(ic.K) * ic.S);
            cheetah::AlignedBuffer out_rec(static_cast<size_t>(ic.R) * ic.S);
            std::vector<const uint8_t*> dec_orig(ic.K), dec_rec(ic.R);
            std::vector<uint8_t*> out_orig_ptrs(ic.K), out_rec_ptrs(ic.R);
            for (uint32_t i = 0; i < ic.K; ++i) {
                dec_orig[i] = mask[i] ? nullptr : orig_ptrs[i];
                out_orig_ptrs[i] = out_orig.data() + static_cast<size_t>(i) * ic.S;
                std::memset(out_orig_ptrs[i], 0x5A, ic.S);
            }
            for (uint32_t r = 0; r < ic.R; ++r) {
                dec_rec[r] = mask[ic.K + r] ? nullptr : ref_rec_ptrs[r];
                out_rec_ptrs[r] = out_rec.data() + static_cast<size_t>(r) * ic.S;
                std::memset(out_rec_ptrs[r], 0xA5, ic.S);
            }
            {
                ScopedZeroAllocCheck guard("cross_isa_decode");
                CHECK(codec.decode_all(ic.S, dec_orig, dec_rec, out_orig_ptrs, out_rec_ptrs, ws) ==
                      CHEETAH_SUCCESS);
            }
            for (uint32_t i = 0; i < ic.K; ++i) {
                if (mask[i]) CHECK(std::memcmp(orig_ptrs[i], out_orig_ptrs[i], ic.S) == 0);
            }
            for (uint32_t r = 0; r < ic.R; ++r) {
                if (mask[ic.K + r]) CHECK(std::memcmp(ref_rec_ptrs[r], out_rec_ptrs[r], ic.S) == 0);
            }
        }
    }

    // 2. CHEETAH_ENGINE_AUTO cross-ISA bit-exact wire interop covering non-default tower_alpha
    //    (0xCA in kOptimalDispatchTable) and nearest-neighbor interpolated Direct GF(2^16) cases
    //    across 1T, explicit MT (4T), and auto-tuned (0T)!
    struct AutoInteropCase { uint32_t K; uint32_t R; size_t S; uint32_t num_threads; };
    const std::vector<AutoInteropCase> auto_cases = {
        {4092, 4, 4096, 1},
        {4092, 4, 4096, 4},
        {4092, 4, 4096, 0},
        {4094, 2, 4096, 1},
        {4094, 2, 4096, 4},
        {4094, 2, 4096, 0},
        {3000, 4, 4096, 1},
        {3000, 4, 4096, 4},
        {256,  64, 4096, 1},
        {256,  64, 4096, 4},
        {1024, 256, 4096, 1},
    };
    for (const auto& ac : auto_cases) {
        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(ac.K) * ac.S);
        cheetah::AlignedBuffer ref_rec_slab(static_cast<size_t>(ac.R) * ac.S);
        std::vector<const uint8_t*> orig_ptrs(ac.K);
        std::vector<uint8_t*> ref_rec_ptrs(ac.R);
        for (uint32_t i = 0; i < ac.K; ++i) {
            uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * ac.S;
            fill_deterministic(p, ac.S, 0x99000u + ac.K * 7u + ac.num_threads * 13u + i);
            orig_ptrs[i] = p;
        }
        for (uint32_t r = 0; r < ac.R; ++r) {
            ref_rec_ptrs[r] = ref_rec_slab.data() + static_cast<size_t>(r) * ac.S;
        }
        cheetah::Options ropts{};
        ropts.engine = CHEETAH_ENGINE_AUTO;
        ropts.cpu_isa = ref_isa;
        ropts.num_threads = ac.num_threads;
        cheetah::Codec ref_codec(ac.K, ac.R, ac.S, ropts);
        cheetah::Workspace ref_ws = ref_codec.make_workspace(ac.S);
        CHECK(ref_codec.encode(ac.S, orig_ptrs, ref_rec_ptrs, ref_ws) == CHEETAH_SUCCESS);

        const auto mask = build_erasure_mask(ac.K, ac.R, Pattern::UniformRandom, 0xCAFEu + ac.K + ac.R);
        for (CheetahCpuIsa isa : avail) {
            if (isa == ref_isa) continue;
            cheetah::Options opts{};
            opts.engine = CHEETAH_ENGINE_AUTO;
            opts.cpu_isa = isa;
            opts.num_threads = ac.num_threads;
            cheetah::Codec codec(ac.K, ac.R, ac.S, opts);
            CHECK(codec.isa() == isa);
            CHECK(codec.engine() == ref_codec.engine());
            cheetah::Workspace ws = codec.make_workspace(ac.S);

            cheetah::AlignedBuffer isa_rec_slab(static_cast<size_t>(ac.R) * ac.S);
            std::vector<uint8_t*> isa_rec_ptrs(ac.R);
            for (uint32_t r = 0; r < ac.R; ++r) {
                isa_rec_ptrs[r] = isa_rec_slab.data() + static_cast<size_t>(r) * ac.S;
            }
            CHECK(codec.encode(ac.S, orig_ptrs, isa_rec_ptrs, ws) == CHEETAH_SUCCESS);
            for (uint32_t r = 0; r < ac.R; ++r) {
                CHECK(std::memcmp(ref_rec_ptrs[r], isa_rec_ptrs[r], ac.S) == 0);
            }

            cheetah::AlignedBuffer out_orig(static_cast<size_t>(ac.K) * ac.S);
            cheetah::AlignedBuffer out_rec(static_cast<size_t>(ac.R) * ac.S);
            std::vector<const uint8_t*> dec_orig(ac.K), dec_rec(ac.R);
            std::vector<uint8_t*> out_orig_ptrs(ac.K), out_rec_ptrs(ac.R);
            for (uint32_t i = 0; i < ac.K; ++i) {
                dec_orig[i] = mask[i] ? nullptr : orig_ptrs[i];
                out_orig_ptrs[i] = out_orig.data() + static_cast<size_t>(i) * ac.S;
                std::memset(out_orig_ptrs[i], 0x5A, ac.S);
            }
            for (uint32_t r = 0; r < ac.R; ++r) {
                dec_rec[r] = mask[ac.K + r] ? nullptr : ref_rec_ptrs[r];
                out_rec_ptrs[r] = out_rec.data() + static_cast<size_t>(r) * ac.S;
                std::memset(out_rec_ptrs[r], 0xA5, ac.S);
            }
            CHECK(codec.decode_all(ac.S, dec_orig, dec_rec, out_orig_ptrs, out_rec_ptrs, ws) ==
                  CHEETAH_SUCCESS);
            for (uint32_t i = 0; i < ac.K; ++i) {
                if (mask[i]) CHECK(std::memcmp(orig_ptrs[i], out_orig_ptrs[i], ac.S) == 0);
            }
            for (uint32_t r = 0; r < ac.R; ++r) {
                if (mask[ac.K + r]) CHECK(std::memcmp(ref_rec_ptrs[r], out_rec_ptrs[r], ac.S) == 0);
            }
        }
    }

    // 3. Full 5-pattern stress (incl. Hasse N = 32,768 and MT) on every non-default ISA!
    for (CheetahCpuIsa isa : avail) {
        if (isa == ref_isa) continue;
        verify_plan_all_patterns(256, 64, 256, CHEETAH_ENGINE_AUTO, 4, true, true, isa);
        verify_plan_all_patterns(28672, 4096, 64, CHEETAH_ENGINE_FAFFT, 4, true, false, isa);
    }

    std::printf("[PASS] cross-ISA bit-exact wire interop & multi-ISA backends (%zu ISAs verified:", avail.size());
    for (CheetahCpuIsa isa : avail) std::printf(" %s", cheetah_isa_name(isa));
    std::printf(")\n");
}

void test_hardening_regressions() {
    // 1. [H2] Compile-time concept restriction: non-byte/non-void pointer ranges must be rejected!
    static_assert(cheetah::detail::ContiguousPointerRange<std::vector<void*>>);
    static_assert(cheetah::detail::ContiguousPointerRange<std::vector<const void*>>);
    static_assert(cheetah::detail::ContiguousPointerRange<std::vector<uint8_t*>>);
    static_assert(cheetah::detail::ContiguousPointerRange<std::vector<const uint8_t*>>);
    static_assert(cheetah::detail::ContiguousPointerRange<std::vector<char*>>);
    static_assert(cheetah::detail::ContiguousPointerRange<std::vector<std::byte*>>);
    static_assert(!cheetah::detail::ContiguousPointerRange<std::vector<uint32_t*>>);
    static_assert(!cheetah::detail::ContiguousPointerRange<std::vector<int*>>);

    // Verify void*, char*, and std::byte* ranges execute cleanly with ZERO hot-path allocations!
    {
        const uint32_t K = 16, R = 4;
        const size_t S = 256;
        cheetah::Codec codec(K, R, S);
        const size_t ws_bytes = codec.workspace_bytes(S);
        cheetah::AlignedBuffer orig_slab(K * S), rec_slab(R * S), out_slab(K * S);
        for (uint32_t i = 0; i < K; ++i) {
            fill_deterministic(orig_slab.data() + i * S, S, 0x5500u + i);
        }

        // Direct void* zero-copy pass-through works with raw Workspace(ws_bytes) at 0 allocs!
        {
            cheetah::Workspace raw_ws(ws_bytes);
            std::vector<const void*> op(K), dop(K), drp(R);
            std::vector<void*> rp(R), outp(K);
            for (uint32_t i = 0; i < K; ++i) {
                op[i] = dop[i] = orig_slab.data() + i * S;
                outp[i] = out_slab.data() + i * S;
            }
            for (uint32_t r = 0; r < R; ++r) {
                rp[r] = rec_slab.data() + r * S;
                drp[r] = rp[r];
            }
            {
                ScopedZeroAllocCheck guard("void_ptr_direct_encode");
                CHECK(codec.encode(S, op, rp, raw_ws) == CHEETAH_SUCCESS);
            }
            for (uint32_t i = 0; i < R; ++i) dop[i * 3u] = nullptr;
            {
                ScopedZeroAllocCheck guard("void_ptr_direct_decode");
                CHECK(codec.decode(S, dop, drp, outp, raw_ws) == CHEETAH_SUCCESS);
            }
            for (uint32_t i = 0; i < R; ++i) {
                CHECK(std::memcmp(op[i * 3u], outp[i * 3u], S) == 0);
            }
        }

        // std::byte* and char* ranges with make_workspace() execute at 0 allocs & 0 aliasing UB!
        {
            cheetah::Workspace ws = codec.make_workspace(S);
            std::vector<const std::byte*> op(K), dop(K), drp(R);
            std::vector<std::byte*> rp(R), outp(K);
            for (uint32_t i = 0; i < K; ++i) {
                op[i] = dop[i] = reinterpret_cast<const std::byte*>(orig_slab.data() + i * S);
                outp[i] = reinterpret_cast<std::byte*>(out_slab.data() + i * S);
            }
            for (uint32_t r = 0; r < R; ++r) {
                rp[r] = reinterpret_cast<std::byte*>(rec_slab.data() + r * S);
                drp[r] = rp[r];
            }
            {
                ScopedZeroAllocCheck guard("std_byte_ptr_encode");
                CHECK(codec.encode(S, op, rp, ws) == CHEETAH_SUCCESS);
            }
            for (uint32_t i = 0; i < R; ++i) dop[i * 2u] = nullptr;
            {
                ScopedZeroAllocCheck guard("std_byte_ptr_decode");
                CHECK(codec.decode(S, dop, drp, outp, ws) == CHEETAH_SUCCESS);
            }
            for (uint32_t i = 0; i < R; ++i) {
                CHECK(std::memcmp(op[i * 2u], outp[i * 2u], S) == 0);
            }
        }
    }

    // 2. [H1] Bounded O(1) Direct workspace_bytes + multi-tile ed > 32 decode on ALL available ISAs!
    {
        const CheetahCpuIsa candidates[] = {
            CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_AVX2, CHEETAH_ISA_SSSE3, CHEETAH_ISA_NEON, CHEETAH_ISA_SCALAR
        };
        for (CheetahCpuIsa isa : candidates) {
            CheetahOptions probe = cheetah_options_default();
            probe.engine = CHEETAH_ENGINE_DIRECT;
            probe.cpu_isa = isa;
            probe.num_threads = 4u;
            CheetahPlan* p8 = nullptr;
            if (cheetah_plan_create(80, 40, 4096, &probe, &p8) != CHEETAH_SUCCESS) continue;

            // Workspace for S = 16 MiB must stay O(1) (identical to S = 4 KiB, well under 4 MiB)!
            const size_t ws_4k = cheetah_plan_workspace_bytes(p8, 4096u);
            const size_t ws_16m = cheetah_plan_workspace_bytes(p8, 16u * 1024u * 1024u);
            CHECK(ws_4k > 0u);
            CHECK(ws_16m == ws_4k);
            CHECK(ws_16m < 4u * 1024u * 1024u);
            cheetah_plan_destroy(p8);

            // GF(2^16) Direct (K=300, R=40): workspace for S = 16 MiB also strictly O(1)!
            CheetahPlan* p16 = nullptr;
            CHECK(cheetah_plan_create(300, 40, 4096, &probe, &p16) == CHEETAH_SUCCESS);
            const size_t ws16_4k = cheetah_plan_workspace_bytes(p16, 4096u);
            const size_t ws16_16m = cheetah_plan_workspace_bytes(p16, 16u * 1024u * 1024u);
            CHECK(ws16_4k > 0u);
            CHECK(ws16_16m == ws16_4k);
            CHECK(ws16_16m < 8u * 1024u * 1024u);
            cheetah_plan_destroy(p16);

            // Multi-tile outer-chunked ed = 40 > 32 decode at S = 16,384 B (4x syn_tile)!
            verify_plan_all_patterns(80, 40, 16384, CHEETAH_ENGINE_DIRECT, 4, true, true, isa);
            verify_plan_all_patterns(300, 40, 16384, CHEETAH_ENGINE_DIRECT, 4, true, true, isa);
        }
    }

    // 3. [M3] Linux sched_getaffinity clamping + preserved AUTO wire invariance!
#if defined(__linux__)
    {
        cpu_set_t orig_mask;
        CPU_ZERO(&orig_mask);
        if (sched_getaffinity(0, sizeof(orig_mask), &orig_mask) == 0) {
            std::vector<int> allowed_cpus;
            for (int c = 0; c < CPU_SETSIZE; ++c) {
                if (CPU_ISSET(c, &orig_mask)) allowed_cpus.push_back(c);
            }
            if (allowed_cpus.size() >= 3u) {
                // Encode reference with unrestricted 16T explicit AUTO options first.
                const uint32_t K = 256, R = 64;
                const size_t S = 4096;
                cheetah::Options opts{};
                opts.engine = CHEETAH_ENGINE_AUTO;
                opts.num_threads = 16u;
                cheetah::Codec full_codec(K, R, S, opts);
                cheetah::Workspace full_ws = full_codec.make_workspace(S);
                cheetah::AlignedBuffer orig_slab(K * S), ref_rec(R * S), aff_rec(R * S);
                std::vector<const uint8_t*> op(K);
                std::vector<uint8_t*> r1(R), r2(R);
                for (uint32_t i = 0; i < K; ++i) {
                    fill_deterministic(orig_slab.data() + i * S, S, 0x8800u + i);
                    op[i] = orig_slab.data() + i * S;
                }
                for (uint32_t r = 0; r < R; ++r) {
                    r1[r] = ref_rec.data() + r * S;
                    r2[r] = aff_rec.data() + r * S;
                }
                CHECK(full_codec.encode(S, op, r1, full_ws) == CHEETAH_SUCCESS);

                // Restrict process affinity to 2 CPUs and restore cleanly via RAII.
                struct AffinityRestore {
                    cpu_set_t saved;
                    ~AffinityRestore() noexcept {
                        (void)sched_setaffinity(0, sizeof(saved), &saved);
                    }
                } restore_guard{orig_mask};

                cpu_set_t small_mask;
                CPU_ZERO(&small_mask);
                CPU_SET(allowed_cpus[0], &small_mask);
                CPU_SET(allowed_cpus[1], &small_mask);
                if (sched_setaffinity(0, sizeof(small_mask), &small_mask) == 0) {
                    cheetah::Codec aff_codec(K, R, S, opts);
                    CHECK(aff_codec.num_threads() >= 1u);
                    CHECK(aff_codec.num_threads() <= 2u);
                    CHECK(aff_codec.engine() == full_codec.engine());
                    cheetah::Workspace aff_ws = aff_codec.make_workspace(S);
                    CHECK(aff_codec.encode(S, op, r2, aff_ws) == CHEETAH_SUCCESS);
                    for (uint32_t r = 0; r < R; ++r) {
                        CHECK(std::memcmp(r1[r], r2[r], S) == 0);
                    }
                }
            }
        }
    }
#endif

    std::printf("[PASS] hardening regressions (H1 bounded Direct O(1) ws, H2 strict-aliasing ranges, M3 affinity)\n");
}

}  // namespace

int main() {
    test_pre_init_and_diagnostics();
    test_error_codes();
    test_oneshot_and_plan_reuse();
    test_concurrent_shared_plan();
    test_const_prot_read_and_no_thread_leak();
    test_hardening_regressions();
    test_multi_isa_interop_and_backends();
    test_full_range_and_all_engines();

    std::printf("ALL CHEETAH TESTS PASSED (%d checks)!\n", g_checks.load());
    return 0;
}
