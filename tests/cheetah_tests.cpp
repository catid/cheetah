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
    CHECK(cheetah_plan_create(CHEETAH_MAX_SHARDS + 1u, 0, 256, nullptr, &plan) == CHEETAH_INVALID_COUNTS);
    CHECK(cheetah_plan_create(3000000u, CHEETAH_MAX_SHARDS - 2999999u, 256, nullptr, &plan) == CHEETAH_INVALID_COUNTS);
    {
        CheetahOptions unsup = cheetah_options_default();
        unsup.engine = CHEETAH_ENGINE_DIRECT;
        CHECK(cheetah_plan_create(65530u, 7u, 256, &unsup, &plan) == CHEETAH_UNSUPPORTED);
        unsup.engine = CHEETAH_ENGINE_GF256_LCH;
        CHECK(cheetah_plan_create(250u, 7u, 256, &unsup, &plan) == CHEETAH_UNSUPPORTED);
        unsup.engine = CHEETAH_ENGINE_FAFFT_DIRECT;
        CHECK(cheetah_plan_create(32800u, 100u, 256, &unsup, &plan) == CHEETAH_UNSUPPORTED);
    }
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
        if (cheetah_detected_isa() != CHEETAH_ISA_AVX2) {
            const CheetahResult rc = cheetah_plan_create(8, 4, 256, &probe, &p);
            if (rc != CHEETAH_PLATFORM_UNSUPPORTED) {
                CHECK(rc == CHEETAH_SUCCESS);
                cheetah_plan_destroy(p);
                prot_isas.push_back(CHEETAH_ISA_AVX2);
            }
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

bool test_under_tsan() noexcept {
#if defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
# if __has_feature(thread_sanitizer)
    return true;
# else
    return false;
# endif
#else
    return false;
#endif
}

bool test_under_sanitizer() noexcept {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
# if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    return true;
# else
    return false;
# endif
#else
    return false;
#endif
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
        const CheetahResult rc = cheetah_plan_create(8, 4, 256, &probe, &p);
        if (rc == CHEETAH_PLATFORM_UNSUPPORTED) continue;
        CHECK(rc == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_isa(p) == isa);
        cheetah_plan_destroy(p);
        avail.push_back(isa);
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
        {CHEETAH_ENGINE_GF256_LCH,    150,  106, 256},  // GF256 LCH Spillover HighRate
        {CHEETAH_ENGINE_TOWER_LCH,    256,  64,  256},  // Tower LCH HighRate
        {CHEETAH_ENGINE_TOWER_LCH,    64,   256, 256},  // Tower LCH LowRate
        {CHEETAH_ENGINE_TOWER_LCH,    300,   212,   256},  // Tower LCH HighRate (N=512)
        {CHEETAH_ENGINE_TOWER_LCH,    40000, 25536, 64},   // Tower LCH Spillover HighRate (N=65536)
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
        // Under sanitizers (e.g. TSan), skip SCALAR on huge N >= 16,384 to keep runtime < 60s
        // while still covering AVX2_GFNI/AVX2/SSSE3 at 64K and SCALAR at N <= 4,096.
        const auto mask = build_erasure_mask(ic.K, ic.R, Pattern::UniformRandom, 0xABCDu + ic.K);
        for (CheetahCpuIsa isa : avail) {
            if (test_under_sanitizer() && isa == CHEETAH_ISA_SCALAR &&
                isa != ref_isa && (ic.K + ic.R) >= 16384u) {
                continue;
            }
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

    // 2. CHEETAH_ENGINE_AUTO pure-(K, R) wire invariance across ALL available ISAs,
    //    thread counts (1T, 4T, 0T), AND hint_buffer_bytes (64, 4096, 65536)!
    //    Input shards are seeded purely from (K, R, i) — independent of threads/hint/ISA.
    struct AutoInteropCase { uint32_t K; uint32_t R; size_t S; };
    const std::vector<AutoInteropCase> auto_cases = {
        {10,    4,     256},
        {16,    4,     256},
        {200,   50,    256},
        {256,   64,    4096},
        {1024,  256,   4096},
        {3000,  4,     4096},
        {4092,  4,     4096},
        {4094,  2,     4096},
        {16448, 16448, 64},
        {40000, 25536, 64},
    };
    const uint32_t auto_threads[] = {1u, 4u, 0u};
    const size_t auto_hints[] = {64u, 4096u, 65536u};
    for (const auto& ac : auto_cases) {
        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(ac.K) * ac.S);
        cheetah::AlignedBuffer ref_rec_slab(static_cast<size_t>(ac.R) * ac.S);
        std::vector<const uint8_t*> orig_ptrs(ac.K);
        std::vector<uint8_t*> ref_rec_ptrs(ac.R);
        for (uint32_t i = 0; i < ac.K; ++i) {
            uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * ac.S;
            fill_deterministic(p, ac.S, 0x99000u + ac.K * 7u + ac.R * 31u + i);
            orig_ptrs[i] = p;
        }
        for (uint32_t r = 0; r < ac.R; ++r) {
            ref_rec_ptrs[r] = ref_rec_slab.data() + static_cast<size_t>(r) * ac.S;
        }
        // Single canonical reference: (ref_isa, 1T, hint = ac.S).
        cheetah::Options ropts{};
        ropts.engine = CHEETAH_ENGINE_AUTO;
        ropts.cpu_isa = ref_isa;
        ropts.num_threads = 1u;
        cheetah::Codec ref_codec(ac.K, ac.R, ac.S, ropts);
        cheetah::Workspace ref_ws = ref_codec.make_workspace(ac.S);
        CHECK(ref_codec.encode(ac.S, orig_ptrs, ref_rec_ptrs, ref_ws) == CHEETAH_SUCCESS);

        const auto mask = build_erasure_mask(ac.K, ac.R, Pattern::UniformRandom, 0xCAFEu + ac.K + ac.R);
        cheetah::AlignedBuffer isa_rec_slab(static_cast<size_t>(ac.R) * ac.S);
        cheetah::AlignedBuffer out_orig(static_cast<size_t>(ac.K) * ac.S);
        cheetah::AlignedBuffer out_rec(static_cast<size_t>(ac.R) * ac.S);
        std::vector<uint8_t*> isa_rec_ptrs(ac.R);
        std::vector<const uint8_t*> dec_orig(ac.K), dec_rec(ac.R);
        std::vector<uint8_t*> out_orig_ptrs(ac.K), out_rec_ptrs(ac.R);
        for (uint32_t r = 0; r < ac.R; ++r) {
            isa_rec_ptrs[r] = isa_rec_slab.data() + static_cast<size_t>(r) * ac.S;
            dec_rec[r] = mask[ac.K + r] ? nullptr : ref_rec_ptrs[r];
            out_rec_ptrs[r] = out_rec.data() + static_cast<size_t>(r) * ac.S;
        }
        for (uint32_t i = 0; i < ac.K; ++i) {
            dec_orig[i] = mask[i] ? nullptr : orig_ptrs[i];
            out_orig_ptrs[i] = out_orig.data() + static_cast<size_t>(i) * ac.S;
        }

        // (a) Verify hint_buffer_bytes & num_threads invariance on ref_isa!
        for (size_t hint : auto_hints) {
            for (uint32_t nt : auto_threads) {
                cheetah::Options opts{};
                opts.engine = CHEETAH_ENGINE_AUTO;
                opts.cpu_isa = ref_isa;
                opts.num_threads = nt;
                cheetah::Codec codec(ac.K, ac.R, hint, opts);
                CHECK(codec.engine() == ref_codec.engine());
                cheetah::Workspace ws = codec.make_workspace(ac.S);
                CHECK(codec.encode(ac.S, orig_ptrs, isa_rec_ptrs, ws) == CHEETAH_SUCCESS);
                for (uint32_t r = 0; r < ac.R; ++r) {
                    CHECK(std::memcmp(ref_rec_ptrs[r], isa_rec_ptrs[r], ac.S) == 0);
                }
            }
        }

        // (b) Verify EVERY available ISA at 1T & 4T (and 0T for <= 4096) produces 100% bit-exact parity
        //     and decodes ref_isa's parities cleanly!
        for (CheetahCpuIsa isa : avail) {
            if (test_under_sanitizer() && isa == CHEETAH_ISA_SCALAR &&
                isa != ref_isa && (ac.K + ac.R) >= 16384u) {
                continue;
            }
            for (uint32_t nt : auto_threads) {
                if (isa == ref_isa && nt == 1u) continue;
                if (ac.K + ac.R > 8192u && nt == 0u) continue;
                cheetah::Options opts{};
                opts.engine = CHEETAH_ENGINE_AUTO;
                opts.cpu_isa = isa;
                opts.num_threads = nt;
                const size_t hint = (nt == 4u) ? 65536u : 64u;
                cheetah::Codec codec(ac.K, ac.R, hint, opts);
                CHECK(codec.isa() == isa);
                CHECK(codec.engine() == ref_codec.engine());
                cheetah::Workspace ws = codec.make_workspace(ac.S);

                CHECK(codec.encode(ac.S, orig_ptrs, isa_rec_ptrs, ws) == CHEETAH_SUCCESS);
                for (uint32_t r = 0; r < ac.R; ++r) {
                    CHECK(std::memcmp(ref_rec_ptrs[r], isa_rec_ptrs[r], ac.S) == 0);
                }

                if (nt == 4u || (nt == 1u && isa != ref_isa && ac.K + ac.R <= 8192u)) {
                    for (uint32_t i = 0; i < ac.K; ++i) std::memset(out_orig_ptrs[i], 0x5A, ac.S);
                    for (uint32_t r = 0; r < ac.R; ++r) std::memset(out_rec_ptrs[r], 0xA5, ac.S);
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
        }
    }

    // 3. Full 5-pattern stress (incl. Hasse N = 32,768 and MT) on every non-default ISA!
    for (CheetahCpuIsa isa : avail) {
        if (isa == ref_isa) continue;
        verify_plan_all_patterns(256, 64, 256, CHEETAH_ENGINE_AUTO, 4, true, true, isa);
        if (!(test_under_sanitizer() && isa == CHEETAH_ISA_SCALAR)) {
            verify_plan_all_patterns(28672, 4096, 64, CHEETAH_ENGINE_FAFFT, 4, true, false, isa);
        }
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
            const CheetahResult rc8 = cheetah_plan_create(80, 40, 4096, &probe, &p8);
            if (rc8 == CHEETAH_PLATFORM_UNSUPPORTED) continue;
            CHECK(rc8 == CHEETAH_SUCCESS);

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
            const size_t d_sz = (test_under_tsan() && isa == CHEETAH_ISA_SCALAR) ? 4096u : 16384u;
            verify_plan_all_patterns(80, 40, d_sz, CHEETAH_ENGINE_DIRECT, 4, true, true, isa);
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

void verify_large_n_case(uint32_t K,
                         uint32_t R,
                         size_t S,
                         CheetahEngine engine,
                         uint32_t threads,
                         CheetahCpuIsa isa,
                         bool check_decode_all,
                         uint32_t seed,
                         bool full_patterns = true) {
    CheetahOptions opts = cheetah_options_default();
    opts.engine = engine;
    opts.num_threads = threads;
    opts.cpu_isa = isa;

    CheetahPlan* plan = nullptr;
    const CheetahResult prc = cheetah_plan_create(K, R, S, &opts, &plan);
    if (prc == CHEETAH_PLATFORM_UNSUPPORTED) return;
    CHECK(prc == CHEETAH_SUCCESS);
    CHECK(plan != nullptr);
    const size_t ws_bytes = cheetah_plan_workspace_bytes(plan, S);
    CHECK(ws_bytes > 0u);

    cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer rec_slab(static_cast<size_t>(R) * S);
    cheetah::AlignedBuffer ws_buf(ws_bytes);

    std::vector<const void*> orig_ptrs(K);
    std::vector<void*> rec_ptrs(R);
    // Fill shards with fast deterministic 64-bit pattern (handles 4M shards in milliseconds!).
    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * S;
        uint64_t x = (static_cast<uint64_t>(seed) << 32u) ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 1ULL);
        for (size_t off = 0u; off < S; off += 8u) {
            x ^= x >> 12u;
            x ^= x << 25u;
            x ^= x >> 27u;
            const uint64_t v = x * 0x2545F4914F6CDD1DULL;
            std::memcpy(p + off, &v, 8u);
        }
        orig_ptrs[i] = p;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rec_ptrs[r] = rec_slab.data() + static_cast<size_t>(r) * S;
    }

    // Dirty 0xDE workspace before encode + ZERO hot-path heap allocations check!
    std::memset(ws_buf.data(), 0xDE, ws_bytes);
    {
        ScopedZeroAllocCheck guard("large_n_encode");
        CHECK(cheetah_plan_encode(plan, S, orig_ptrs.data(), rec_ptrs.data(),
                                  ws_buf.data(), ws_bytes) == CHEETAH_SUCCESS);
    }

    auto run_erasure_pattern = [&](const std::vector<uint32_t>& e_data,
                                   const std::vector<uint32_t>& e_par,
                                   uint32_t decode_flags) {
        std::vector<const void*> dec_orig = orig_ptrs;
        std::vector<const void*> dec_rec(R);
        for (uint32_t r = 0u; r < R; ++r) dec_rec[r] = rec_ptrs[r];

        cheetah::AlignedBuffer out_data_slab(std::max<size_t>(size_t{1u}, e_data.size()) * S);
        cheetah::AlignedBuffer out_par_slab(std::max<size_t>(size_t{1u}, e_par.size()) * S);
        std::vector<void*> out_orig(K, nullptr);
        std::vector<void*> out_rec(R, nullptr);

        for (size_t idx = 0u; idx < e_data.size(); ++idx) {
            const uint32_t d = e_data[idx];
            dec_orig[d] = nullptr;
            out_orig[d] = out_data_slab.data() + idx * S;
            std::memset(out_orig[d], 0xA5, S);
        }
        for (size_t idx = 0u; idx < e_par.size(); ++idx) {
            const uint32_t p = e_par[idx];
            dec_rec[p] = nullptr;
            if (decode_flags == CHEETAH_DECODE_ALL) {
                out_rec[p] = out_par_slab.data() + idx * S;
                std::memset(out_rec[p], 0x5A, S);
            }
        }
        std::memset(ws_buf.data(), 0xDE, ws_bytes);
        {
            ScopedZeroAllocCheck guard("large_n_decode");
            CHECK(cheetah_plan_decode_ex(
                      plan, S, dec_orig.data(), dec_rec.data(),
                      out_orig.data(), (decode_flags == CHEETAH_DECODE_ALL) ? out_rec.data() : nullptr,
                      decode_flags, ws_buf.data(), ws_bytes) == CHEETAH_SUCCESS);
        }
        for (size_t idx = 0u; idx < e_data.size(); ++idx) {
            const uint32_t d = e_data[idx];
            CHECK(std::memcmp(orig_ptrs[d], out_orig[d], S) == 0);
        }
        if (decode_flags == CHEETAH_DECODE_ALL) {
            for (size_t idx = 0u; idx < e_par.size(); ++idx) {
                const uint32_t p = e_par[idx];
                CHECK(std::memcmp(rec_ptrs[p], out_rec[p], S) == 0);
            }
        }
    };

    // Pattern 1: Barycentric / few data losses (E_d = 3)
    if (K >= 4u && R >= 3u) {
        run_erasure_pattern({0u, K / 2u, K - 1u}, {}, CHEETAH_DECODE_DATA_ONLY);
    }

    // Pattern 2: Single-block / contiguous burst on data (up to min(R, K, 256))
    if (full_patterns) {
        const uint32_t burst = std::min<uint32_t>(std::min<uint32_t>(R, K), 256u);
        std::vector<uint32_t> ed(burst);
        for (uint32_t i = 0u; i < burst; ++i) ed[i] = i;
        run_erasure_pattern(ed, {}, CHEETAH_DECODE_DATA_ONLY);
    }

    // Pattern 3: Max erasures (E_data + E_par == R), hitting boundary/spillover tail + DECODE_ALL!
    {
        const uint32_t e_par_cnt = std::min<uint32_t>(R / 4u + 1u, R);
        const uint32_t e_data_cnt = std::min<uint32_t>(K, R - e_par_cnt);
        std::vector<uint32_t> ed, ep;
        ed.reserve(e_data_cnt);
        ep.reserve(e_par_cnt);
        // Include tail spillover/Hasse slots near K - 1 AND front/middle spread slots!
        const uint32_t tail_take = std::min<uint32_t>(e_data_cnt, 64u);
        for (uint32_t i = 0u; i < tail_take; ++i) ed.push_back(K - 1u - i);
        const uint32_t rem_ed = e_data_cnt - tail_take;
        const uint32_t avail = K - tail_take;
        const uint32_t stride = std::max<uint32_t>(1u, avail / std::max<uint32_t>(1u, rem_ed));
        for (uint32_t i = 0u; i < rem_ed; ++i) {
            ed.push_back(static_cast<uint32_t>((static_cast<uint64_t>(i) * stride) % avail));
        }
        std::sort(ed.begin(), ed.end());
        ed.erase(std::unique(ed.begin(), ed.end()), ed.end());
        for (uint32_t i = 0u; i < e_par_cnt; ++i) {
            ep.push_back(static_cast<uint32_t>((static_cast<uint64_t>(i) * R) / e_par_cnt));
        }
        std::sort(ep.begin(), ep.end());
        ep.erase(std::unique(ep.begin(), ep.end()), ep.end());
        if (full_patterns || !check_decode_all) {
            run_erasure_pattern(ed, ep, CHEETAH_DECODE_DATA_ONLY);
        }
        if (check_decode_all) {
            run_erasure_pattern(ed, ep, CHEETAH_DECODE_ALL);
        }
    }

    cheetah_plan_destroy(plan);
}

void test_large_n_4m() {
    // 1. PhiLCH32 (TOWER_LCH & AUTO) across the entire N = 65,537 .. 4,194,304 range,
    //    covering S in {64, 128, 192}, Zero-Spillover, Spillover Cauchy, Spillover Mini-LCH,
    //    LowRate 4M, DECODE_DATA_ONLY & DECODE_ALL, 1T and multi-threaded!
    struct LargeCase {
        CheetahEngine engine;
        uint32_t K;
        uint32_t R;
        size_t S;
        uint32_t threads;
    };
    const LargeCase cases[] = {
        {CHEETAH_ENGINE_TOWER_LCH, 65281u,   256u,   64u,  1u},  // N = 65,537, S = 64B tail
        {CHEETAH_ENGINE_TOWER_LCH, 65281u,   256u,  128u,  4u},  // N = 65,537, S = 128B full
        {CHEETAH_ENGINE_TOWER_LCH, 65281u,   256u,  192u,  4u},  // N = 65,537, S = 128B + 64B tail
        {CHEETAH_ENGINE_AUTO,      130816u,  256u,  128u,  4u},  // N = 131,072 Zero-Spill (Bary + SingleBlk + Alg5)
        {CHEETAH_ENGINE_TOWER_LCH, 130072u, 1000u,  128u,  4u},  // N = 131,072
        {CHEETAH_ENGINE_TOWER_LCH, 128000u, 3000u,   64u,  4u},  // N = 131,072 S = 64B
        {CHEETAH_ENGINE_TOWER_LCH, 261120u, 1024u,  128u,  8u},  // N = 262,144
        {CHEETAH_ENGINE_TOWER_LCH, 1044480u, 4096u,  64u,  8u},  // N = 1,048,576
        {CHEETAH_ENGINE_TOWER_LCH, 4177664u,  256u,  64u, 16u},  // N = 4,177,920 (255-coset boundary)
        {CHEETAH_ENGINE_TOWER_LCH, 4177665u,  256u,  64u, 16u},  // N = 4,177,921 (Hasse boundary)
        {CHEETAH_ENGINE_TOWER_LCH, 4193304u, 1000u,  64u, 16u},  // N = 4,194,304 Spillover HighRate CAUCHY (d=24)!
        {CHEETAH_ENGINE_TOWER_LCH, 4191304u, 3000u,  64u, 16u},  // N = 4,194,304 Spillover HighRate MINI-LCH (d=1096)!
        {CHEETAH_ENGINE_TOWER_LCH, 256u,  130816u,   64u,  4u},  // N = 131,072 LowRate Zero-Spill
        {CHEETAH_ENGINE_TOWER_LCH, 1000u, 4193304u,  64u, 16u},  // N = 4,194,304 Spillover LowRate CAUCHY (d=24)!
        {CHEETAH_ENGINE_TOWER_LCH, 3000u, 4191304u,  64u, 16u},  // N = 4,194,304 Spillover LowRate MINI-LCH (d=1096)!
    };
    uint32_t seed = 0x4C415247u;
    for (const auto& tc : cases) {
        if (test_under_tsan() && (tc.K + tc.R) > 262144u) continue;
        verify_large_n_case(tc.K, tc.R, tc.S, tc.engine, tc.threads, CHEETAH_ISA_AUTO, true, ++seed);
    }

    // 2. Cross-ISA bit-exact encode + decode wire parity & hint/thread invariance
    //    for BOTH PhiLCH32 (TOWER_LCH) and Variant 4C (FAFFT_DEG4) at N > 65,536!
    {
        const CheetahCpuIsa isa_list[] = {
            CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_AVX2, CHEETAH_ISA_SSSE3, CHEETAH_ISA_NEON, CHEETAH_ISA_SCALAR
        };
        struct CrossCase { CheetahEngine engine; uint32_t K; uint32_t R; size_t S; };
        const CrossCase xcases[] = {
            {CHEETAH_ENGINE_TOWER_LCH,  65281u,   256u,  64u},
            {CHEETAH_ENGINE_TOWER_LCH,  65281u,   256u, 192u},
            {CHEETAH_ENGINE_TOWER_LCH, 130072u,  1000u, 128u},
            {CHEETAH_ENGINE_FAFFT_DEG4, 65281u,   256u,  64u},
            {CHEETAH_ENGINE_FAFFT_DEG4, 65281u,   256u, 192u},
        };
        for (const auto& xc : xcases) {
            cheetah::AlignedBuffer orig_slab(static_cast<size_t>(xc.K) * xc.S);
            cheetah::AlignedBuffer ref_rec(static_cast<size_t>(xc.R) * xc.S);
            cheetah::AlignedBuffer cur_rec(static_cast<size_t>(xc.R) * xc.S);
            std::vector<const void*> op(xc.K);
            std::vector<void*> rp_ref(xc.R), rp_cur(xc.R);
            for (uint32_t i = 0u; i < xc.K; ++i) {
                fill_deterministic(orig_slab.data() + static_cast<size_t>(i) * xc.S, xc.S, 0x77000u + i);
                op[i] = orig_slab.data() + static_cast<size_t>(i) * xc.S;
            }
            for (uint32_t r = 0u; r < xc.R; ++r) {
                rp_ref[r] = ref_rec.data() + static_cast<size_t>(r) * xc.S;
                rp_cur[r] = cur_rec.data() + static_cast<size_t>(r) * xc.S;
            }

            // Pick a mix of erased data & parity slots to cross-decode across all ISAs!
            const uint32_t e_par_cnt = std::min<uint32_t>(32u, xc.R / 4u);
            const uint32_t e_data_cnt = std::min<uint32_t>(xc.K, xc.R - e_par_cnt);
            std::vector<uint32_t> ed(e_data_cnt), ep(e_par_cnt);
            for (uint32_t i = 0u; i < e_data_cnt; ++i) {
                ed[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * xc.K) / e_data_cnt);
            }
            for (uint32_t i = 0u; i < e_par_cnt; ++i) {
                ep[i] = static_cast<uint32_t>((static_cast<uint64_t>(i) * xc.R) / e_par_cnt);
            }
            cheetah::AlignedBuffer out_d(static_cast<size_t>(e_data_cnt) * xc.S);
            cheetah::AlignedBuffer out_p(std::max<size_t>(size_t{1u}, e_par_cnt) * xc.S);

            bool have_ref = false;
            for (CheetahCpuIsa isa : isa_list) {
                if (test_under_sanitizer() && isa == CHEETAH_ISA_SCALAR && have_ref) continue;
                for (uint32_t nt : {1u, 4u}) {
                    CheetahOptions opts = cheetah_options_default();
                    opts.engine = xc.engine;
                    opts.cpu_isa = isa;
                    opts.num_threads = nt;
                    CheetahPlan* plan = nullptr;
                    const CheetahResult rc = cheetah_plan_create(xc.K, xc.R, (nt == 1u ? 64u : 4096u), &opts, &plan);
                    if (rc == CHEETAH_PLATFORM_UNSUPPORTED) continue;
                    CHECK(rc == CHEETAH_SUCCESS);
                    const size_t wsb = cheetah_plan_workspace_bytes(plan, xc.S);
                    cheetah::AlignedBuffer ws(wsb);
                    std::memset(ws.data(), 0xDE, wsb);
                    void** dst_rp = have_ref ? rp_cur.data() : rp_ref.data();
                    CHECK(cheetah_plan_encode(plan, xc.S, op.data(), dst_rp, ws.data(), wsb) == CHEETAH_SUCCESS);
                    if (have_ref) {
                        CHECK(std::memcmp(ref_rec.data(), cur_rec.data(), static_cast<size_t>(xc.R) * xc.S) == 0);
                        // Cross-ISA decode using ref_rec parities!
                        if (nt == 4u) {
                            std::vector<const void*> dec_orig = op;
                            std::vector<const void*> dec_rec(xc.R);
                            for (uint32_t r = 0u; r < xc.R; ++r) dec_rec[r] = rp_ref[r];
                            std::vector<void*> out_orig(xc.K, nullptr), out_rec(xc.R, nullptr);
                            for (uint32_t i = 0u; i < e_data_cnt; ++i) {
                                dec_orig[ed[i]] = nullptr;
                                out_orig[ed[i]] = out_d.data() + static_cast<size_t>(i) * xc.S;
                                std::memset(out_orig[ed[i]], 0xA5, xc.S);
                            }
                            for (uint32_t i = 0u; i < e_par_cnt; ++i) {
                                dec_rec[ep[i]] = nullptr;
                                out_rec[ep[i]] = out_p.data() + static_cast<size_t>(i) * xc.S;
                                std::memset(out_rec[ep[i]], 0x5A, xc.S);
                            }
                            std::memset(ws.data(), 0xDE, wsb);
                            CHECK(cheetah_plan_decode_ex(plan, xc.S, dec_orig.data(), dec_rec.data(),
                                                         out_orig.data(), out_rec.data(),
                                                         CHEETAH_DECODE_ALL, ws.data(), wsb) == CHEETAH_SUCCESS);
                            for (uint32_t i = 0u; i < e_data_cnt; ++i) {
                                CHECK(std::memcmp(op[ed[i]], out_orig[ed[i]], xc.S) == 0);
                            }
                            for (uint32_t i = 0u; i < e_par_cnt; ++i) {
                                CHECK(std::memcmp(rp_ref[ep[i]], out_rec[ep[i]], xc.S) == 0);
                            }
                        }
                    } else {
                        have_ref = true;
                    }
                    cheetah_plan_destroy(plan);
                }
            }
            CHECK(have_ref);
        }
    }

    // 3. Variant 4C (CHEETAH_ENGINE_FAFFT & CHEETAH_ENGINE_FAFFT_DEG4) up to N = 4,194,304
    {
        struct V4CCase { CheetahEngine engine; uint32_t K; uint32_t R; size_t S; uint32_t threads; bool full; };
        const V4CCase v4c_cases[] = {
            {CHEETAH_ENGINE_FAFFT,      65281u,   256u,  64u,  4u, true},
            {CHEETAH_ENGINE_FAFFT_DEG4, 65281u,   256u, 192u,  4u, true},
            {CHEETAH_ENGINE_FAFFT_DEG4, 130072u, 1000u, 128u,  8u, true},
            {CHEETAH_ENGINE_FAFFT_DEG4, 4177664u, 256u,  64u, 16u, false},
            {CHEETAH_ENGINE_FAFFT_DEG4, 4177665u, 256u,  64u, 16u, false},
            {CHEETAH_ENGINE_FAFFT_DEG4, 4194048u, 256u,  64u, 16u, true},
        };
        for (const auto& tc : v4c_cases) {
            if (test_under_tsan() && (tc.K + tc.R) > 262144u) continue;
            verify_large_n_case(tc.K, tc.R, tc.S, tc.engine, tc.threads, CHEETAH_ISA_AUTO, true, ++seed, tc.full);
        }
    }

    // 4. mprotect(PROT_READ) const-safety on N = 65,537 for BOTH PhiLCH32 and Variant 4C!
#if defined(__unix__) || defined(__APPLE__)
    {
        const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const uint32_t K = 65281u, R = 256u;
        const size_t S = 64u;
        const size_t data_bytes = ((static_cast<size_t>(K) * S + page_sz - 1u) / page_sz) * page_sz;
        const size_t par_bytes = ((static_cast<size_t>(R) * S + page_sz - 1u) / page_sz) * page_sz;
        for (CheetahEngine eng : {CHEETAH_ENGINE_TOWER_LCH, CHEETAH_ENGINE_FAFFT_DEG4}) {
            void* ro_data = mmap(nullptr, data_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            void* ro_par  = mmap(nullptr, par_bytes,  PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            CHECK(ro_data != MAP_FAILED && ro_par != MAP_FAILED);
            std::vector<const void*> op(K);
            std::vector<void*> rp(R);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = static_cast<uint8_t*>(ro_data) + static_cast<size_t>(i) * S;
                fill_deterministic(p, S, 0x33000u + i);
                op[i] = p;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                rp[r] = static_cast<uint8_t*>(ro_par) + static_cast<size_t>(r) * S;
            }
            CHECK(mprotect(ro_data, data_bytes, PROT_READ) == 0);

            CheetahOptions opts = cheetah_options_default();
            opts.engine = eng;
            opts.num_threads = 4u;
            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
            const size_t wsb = cheetah_plan_workspace_bytes(plan, S);
            cheetah::AlignedBuffer ws(wsb);
            CHECK(cheetah_plan_encode(plan, S, op.data(), rp.data(), ws.data(), wsb) == CHEETAH_SUCCESS);

            // Protect parities PROT_READ too before decode!
            CHECK(mprotect(ro_par, par_bytes, PROT_READ) == 0);
            std::vector<const void*> dec_orig = op;
            std::vector<const void*> dec_rec(R);
            for (uint32_t r = 0u; r < R; ++r) dec_rec[r] = rp[r];
            cheetah::AlignedBuffer out_d(static_cast<size_t>(R) * S);
            std::vector<void*> out_orig(K, nullptr);
            for (uint32_t i = 0u; i < R; ++i) {
                const uint32_t slot = K - 1u - i;
                dec_orig[slot] = nullptr;
                out_orig[slot] = out_d.data() + static_cast<size_t>(i) * S;
            }
            CHECK(cheetah_plan_decode(plan, S, dec_orig.data(), dec_rec.data(),
                                      out_orig.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
            for (uint32_t i = 0u; i < R; ++i) {
                const uint32_t slot = K - 1u - i;
                CHECK(std::memcmp(op[slot], out_orig[slot], S) == 0);
            }
            cheetah_plan_destroy(plan);
            munmap(ro_data, data_bytes);
            munmap(ro_par, par_bytes);
        }
    }
#endif

    std::printf("[PASS] large-N 4M suite (PhiLCH32 + Variant 4C + cross-ISA + PROT_READ up to N=4,194,304)\n");
}

uint64_t detect_available_ram_bytes() noexcept {
    uint64_t avail = 0u;
#if defined(__linux__)
    // Prefer MemAvailable from /proc/meminfo, capped by effective cgroup v2/v1 limit!
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string key;
        uint64_t kb = 0u;
        std::string unit;
        while (meminfo >> key >> kb) {
            std::getline(meminfo, unit);
            if (key == "MemAvailable:") {
                avail = kb * 1024ULL;
                break;
            }
        }
    }
    if (avail == 0u) {
# if defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
        const long pages = sysconf(_SC_AVPHYS_PAGES);
        const long pg_sz = sysconf(_SC_PAGESIZE);
        if (pages > 0 && pg_sz > 0) avail = static_cast<uint64_t>(pages) * static_cast<uint64_t>(pg_sz);
# endif
    }
    const char* cg_paths[] = {
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    };
    for (const char* path : cg_paths) {
        std::ifstream cg(path);
        std::string tok;
        if (cg >> tok && tok != "max") {
            char* endp = nullptr;
            const unsigned long long lim = std::strtoull(tok.c_str(), &endp, 10);
            if (endp && *endp == '\0' && lim > 0ULL && lim < (1ULL << 60)) {
                if (avail == 0u || lim < avail) avail = static_cast<uint64_t>(lim);
                break;
            }
        }
    }
    if (avail > 0u) return avail;
#endif
#if (defined(__unix__) || defined(__APPLE__)) && defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long pg_sz = sysconf(_SC_PAGESIZE);
    if (pages > 0 && pg_sz > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(pg_sz);
    }
#endif
    return 0u;
}

std::vector<CheetahCpuIsa> probe_available_isas() {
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
        const CheetahResult rc = cheetah_plan_create(8, 4, 256, &probe, &p);
        if (rc == CHEETAH_PLATFORM_UNSUPPORTED) continue;
        CHECK(rc == CHEETAH_SUCCESS);
        cheetah_plan_destroy(p);
        avail.push_back(isa);
    }
    CHECK(!avail.empty());
    return avail;
}

void verify_specific_erasures_cross_isa(uint32_t K,
                                        uint32_t R,
                                        size_t S,
                                        CheetahEngine eng,
                                        const std::vector<CheetahCpuIsa>& isas,
                                        const std::vector<uint32_t>& lost_d,
                                        const std::vector<uint32_t>& lost_p,
                                        uint32_t threads,
                                        uint64_t seed) {
    cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer ref_rec_slab(static_cast<size_t>(R) * S);
    cheetah::AlignedBuffer cur_rec_slab(static_cast<size_t>(R) * S);
    cheetah::AlignedBuffer out_d_slab(std::max<size_t>(1u, lost_d.size()) * S);
    cheetah::AlignedBuffer out_p_slab(std::max<size_t>(1u, lost_p.size()) * S);
    std::vector<const void*> op(K);
    std::vector<void*> rp_ref(R), rp_cur(R);
    for (uint32_t i = 0; i < K; ++i) {
        uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * S;
        fill_deterministic(p, S, seed + i);
        op[i] = p;
    }
    for (uint32_t r = 0; r < R; ++r) {
        rp_ref[r] = ref_rec_slab.data() + static_cast<size_t>(r) * S;
        rp_cur[r] = cur_rec_slab.data() + static_cast<size_t>(r) * S;
    }

    bool have_ref = false;
    for (CheetahCpuIsa isa : isas) {
        CheetahOptions opts = cheetah_options_default();
        opts.engine = eng;
        opts.cpu_isa = isa;
        opts.num_threads = threads;
        CheetahPlan* plan = nullptr;
        CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
        const size_t wsb = cheetah_plan_workspace_bytes(plan, S);
        CHECK(wsb > 0u);
        cheetah::AlignedBuffer ws(wsb);
        std::memset(ws.data(), 0xDE, wsb);
        void** dst_rp = have_ref ? rp_cur.data() : rp_ref.data();
        {
            ScopedZeroAllocCheck guard("stage3_encode");
            CHECK(cheetah_plan_encode(plan, S, op.data(), dst_rp, ws.data(), wsb) == CHEETAH_SUCCESS);
        }
        if (have_ref) {
            CHECK(std::memcmp(ref_rec_slab.data(), cur_rec_slab.data(), static_cast<size_t>(R) * S) == 0);
        } else {
            have_ref = true;
        }

        std::vector<const void*> dop = op;
        std::vector<const void*> drp(R);
        for (uint32_t r = 0; r < R; ++r) drp[r] = rp_ref[r];
        std::vector<void*> out_orig(K, nullptr), out_rec(R, nullptr);
        for (size_t i = 0; i < lost_d.size(); ++i) {
            dop[lost_d[i]] = nullptr;
            out_orig[lost_d[i]] = out_d_slab.data() + i * S;
            std::memset(out_orig[lost_d[i]], 0xA5, S);
        }
        for (size_t i = 0; i < lost_p.size(); ++i) {
            drp[lost_p[i]] = nullptr;
            out_rec[lost_p[i]] = out_p_slab.data() + i * S;
            std::memset(out_rec[lost_p[i]], 0x5A, S);
        }
        // DATA_ONLY decode
        std::memset(ws.data(), 0xDE, wsb);
        {
            ScopedZeroAllocCheck guard("stage3_decode_data_only");
            CHECK(cheetah_plan_decode_ex(plan, S, dop.data(), drp.data(),
                                         out_orig.data(), nullptr,
                                         CHEETAH_DECODE_DATA_ONLY, ws.data(), wsb) == CHEETAH_SUCCESS);
        }
        for (uint32_t idx : lost_d) {
            CHECK(std::memcmp(op[idx], out_orig[idx], S) == 0);
        }
        // DECODE_ALL decode
        for (uint32_t idx : lost_d) std::memset(out_orig[idx], 0x33, S);
        for (uint32_t idx : lost_p) std::memset(out_rec[idx], 0x44, S);
        std::memset(ws.data(), 0xDE, wsb);
        {
            ScopedZeroAllocCheck guard("stage3_decode_all");
            CHECK(cheetah_plan_decode_ex(plan, S, dop.data(), drp.data(),
                                         out_orig.data(), out_rec.data(),
                                         CHEETAH_DECODE_ALL, ws.data(), wsb) == CHEETAH_SUCCESS);
        }
        for (uint32_t idx : lost_d) {
            CHECK(std::memcmp(op[idx], out_orig[idx], S) == 0);
        }
        for (uint32_t idx : lost_p) {
            CHECK(std::memcmp(rp_ref[idx], out_rec[idx], S) == 0);
        }
        cheetah_plan_destroy(plan);
    }
}

void test_stage3_features_and_16m() {
    static_assert(CHEETAH_MAX_SHARDS == 16777216u, "CHEETAH_MAX_SHARDS must be 16,777,216 (2^24)");
    const auto avail = probe_available_isas();
    const CheetahCpuIsa ref_isa = avail[0];

    // 1. Frozen canonical impulse vectors across ALL available ISAs & 1T/4T:
    //    (a) GF256_LCH 200+50: D_0 = 1 -> P_0[0] == 0x93 (plus mixed data+parity DECODE_ALL!)
    {
        const uint32_t K = 200u, R = 50u;
        const size_t S = 64u;
        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
        std::memset(orig_slab.data(), 0, orig_slab.size());
        orig_slab.data()[0] = 0x01u;
        std::vector<const void*> op(K);
        for (uint32_t i = 0; i < K; ++i) op[i] = orig_slab.data() + static_cast<size_t>(i) * S;
        cheetah::AlignedBuffer ref_rec(static_cast<size_t>(R) * S);
        cheetah::AlignedBuffer cur_rec(static_cast<size_t>(R) * S);
        std::vector<void*> rp_ref(R), rp_cur(R);
        for (uint32_t r = 0; r < R; ++r) {
            rp_ref[r] = ref_rec.data() + static_cast<size_t>(r) * S;
            rp_cur[r] = cur_rec.data() + static_cast<size_t>(r) * S;
        }
        bool have_ref = false;
        for (CheetahCpuIsa isa : avail) {
            for (uint32_t nt : {1u, 4u}) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_GF256_LCH;
                opts.cpu_isa = isa;
                opts.num_threads = nt;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
                const size_t wsb = cheetah_plan_workspace_bytes(plan, S);
                cheetah::AlignedBuffer ws(wsb);
                std::memset(ws.data(), 0xDE, wsb);
                void** dst_rp = have_ref ? rp_cur.data() : rp_ref.data();
                CHECK(cheetah_plan_encode(plan, S, op.data(), dst_rp, ws.data(), wsb) == CHEETAH_SUCCESS);
                const uint8_t* p0 = static_cast<const uint8_t*>(dst_rp[0]);
                CHECK(p0[0] == 0x93u);
                for (size_t b = 1u; b < S; ++b) CHECK(p0[b] == 0x00u);
                if (have_ref) {
                    CHECK(std::memcmp(ref_rec.data(), cur_rec.data(), ref_rec.size()) == 0);
                } else {
                    have_ref = true;
                }
                // Mixed data+parity loss with E_d = 13 > 12 (bypasses GF256 barycentric ceiling!)
                // + P_0 & P_49 lost -> forces sparse Block-0 egress recovery == 0x93!
                std::vector<const void*> dop = op;
                std::vector<const void*> drp(R);
                for (uint32_t r = 0; r < R; ++r) drp[r] = rp_ref[r];
                const uint32_t ld_13[13] = {0u, 1u, 15u, 31u, 50u, 63u, 64u, 99u, 127u, 128u, 150u, 175u, 199u};
                cheetah::AlignedBuffer out_d(13u * S), out_p(2u * S);
                std::vector<void*> out_orig(K, nullptr), out_rec(R, nullptr);
                for (uint32_t i = 0; i < 13u; ++i) {
                    dop[ld_13[i]] = nullptr;
                    out_orig[ld_13[i]] = out_d.data() + static_cast<size_t>(i) * S;
                }
                drp[0] = nullptr;  out_rec[0] = out_p.data();
                drp[49] = nullptr; out_rec[49] = out_p.data() + S;
                std::memset(ws.data(), 0xDE, wsb);
                CHECK(cheetah_plan_decode_ex(plan, S, dop.data(), drp.data(),
                                             out_orig.data(), out_rec.data(),
                                             CHEETAH_DECODE_ALL, ws.data(), wsb) == CHEETAH_SUCCESS);
                for (uint32_t i = 0; i < 13u; ++i) {
                    CHECK(std::memcmp(op[ld_13[i]], out_orig[ld_13[i]], S) == 0);
                }
                CHECK(std::memcmp(rp_ref[0], out_rec[0], S) == 0);
                CHECK(static_cast<const uint8_t*>(out_rec[0])[0] == 0x93u);
                CHECK(std::memcmp(rp_ref[49], out_rec[49], S) == 0);
                cheetah_plan_destroy(plan);
            }
        }
    }

    //    (b) Normalized Cauchy DIRECT 10+4 (GF8), 300+4 (GF16), and batched 60+4 impulse at D_32!
    {
        for (uint32_t K : {10u, 300u}) {
            const uint32_t R = 4u;
            const size_t S = 64u;
            cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
            cheetah::AlignedBuffer rec_slab(static_cast<size_t>(R) * S);
            std::vector<const void*> op(K);
            std::vector<void*> rp(R);
            for (uint32_t i = 0; i < K; ++i) op[i] = orig_slab.data() + static_cast<size_t>(i) * S;
            for (uint32_t r = 0; r < R; ++r) rp[r] = rec_slab.data() + static_cast<size_t>(r) * S;

            for (CheetahCpuIsa isa : avail) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_DIRECT;
                opts.cpu_isa = isa;
                opts.num_threads = 1u;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
                const size_t wsb = cheetah_plan_workspace_bytes(plan, S);
                cheetah::AlignedBuffer ws(wsb);

                // Col-0 all-ones check: D_0 = 1 -> all P_r[0] == 0x01!
                std::memset(orig_slab.data(), 0, orig_slab.size());
                orig_slab.data()[0] = 0x01u;
                CHECK(cheetah_plan_encode(plan, S, op.data(), rp.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
                for (uint32_t r = 0; r < R; ++r) {
                    const uint8_t* pr = static_cast<const uint8_t*>(rp[r]);
                    CHECK(pr[0] == 0x01u);
                    for (size_t b = 1u; b < S; ++b) CHECK(pr[b] == 0x00u);
                }

                // Row-0 all-ones check: D_{K-1} = 1 -> P_0[0] == 0x01!
                std::memset(orig_slab.data(), 0, orig_slab.size());
                orig_slab.data()[static_cast<size_t>(K - 1u) * S] = 0x01u;
                CHECK(cheetah_plan_encode(plan, S, op.data(), rp.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
                CHECK(static_cast<const uint8_t*>(rp[0])[0] == 0x01u);

                cheetah_plan_destroy(plan);
            }
        }

        // Batched >32 sources (DIRECT 60+4) explicit impulse at D_32 across ALL available ISAs & 1T/4T!
        const uint32_t K = 60u, R = 4u;
        const size_t S = 256u;
        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
        std::memset(orig_slab.data(), 0, orig_slab.size());
        orig_slab.data()[static_cast<size_t>(32u) * S] = 0x01u;
        cheetah::AlignedBuffer ref_rec(static_cast<size_t>(R) * S);
        cheetah::AlignedBuffer cur_rec(static_cast<size_t>(R) * S);
        std::vector<const void*> op(K);
        std::vector<void*> rp_ref(R), rp_cur(R);
        for (uint32_t i = 0; i < K; ++i) op[i] = orig_slab.data() + static_cast<size_t>(i) * S;
        for (uint32_t r = 0; r < R; ++r) {
            rp_ref[r] = ref_rec.data() + static_cast<size_t>(r) * S;
            rp_cur[r] = cur_rec.data() + static_cast<size_t>(r) * S;
        }
        bool have_ref = false;
        for (CheetahCpuIsa isa : avail) {
            for (uint32_t nt : {1u, 4u}) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_DIRECT;
                opts.cpu_isa = isa;
                opts.num_threads = nt;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
                const size_t wsb = cheetah_plan_workspace_bytes(plan, S);
                cheetah::AlignedBuffer ws(wsb);
                void** dst_rp = have_ref ? rp_cur.data() : rp_ref.data();
                CHECK(cheetah_plan_encode(plan, S, op.data(), dst_rp, ws.data(), wsb) == CHEETAH_SUCCESS);
                // Independent Python Normalized Cauchy C'[0..3, 32] bytes for K=60, R=4: {0x01, 0xF2, 0x3A, 0xC3}!
                const uint8_t exp_d32[4] = {0x01u, 0xF2u, 0x3Au, 0xC3u};
                for (uint32_t r = 0u; r < R; ++r) {
                    const uint8_t* pr = static_cast<const uint8_t*>(dst_rp[r]);
                    CHECK(pr[0] == exp_d32[r]);
                    for (size_t b = 1u; b < S; ++b) CHECK(pr[b] == 0x00u);
                }
                if (have_ref) {
                    CHECK(std::memcmp(ref_rec.data(), cur_rec.data(), ref_rec.size()) == 0);
                } else {
                    have_ref = true;
                }
                cheetah_plan_destroy(plan);
            }
        }
        verify_specific_erasures_cross_isa(60u, 4u, 256u, CHEETAH_ENGINE_DIRECT, avail,
                                           {0u, 31u, 32u}, {2u}, 4u, 0x60401u);

        // (c) Independent Python wire vectors for AUTO Band 3 (DIRECT GF16 4094+2) & Band 4 (PhiLCH16 448+64)!
        //     S=64B planar GF(2^16) layout: [32B lo | 32B hi] -> symbol 0 at (p[0], p[32]).
        {
            // Band 3: AUTO 4094+2 -> DIRECT GF(2^16): D[1]=1 -> P[0]=0x0001, P[1]=0xFB66; D[4093]=1 -> P[1]=0x6A2F.
            const uint32_t K3 = 4094u, R3 = 2u;
            const size_t S3 = 64u;
            cheetah::AlignedBuffer zero_s(S3), unit_s(S3), rec_s(R3 * S3);
            std::memset(zero_s.data(), 0, S3);
            std::memset(unit_s.data(), 0, S3);
            unit_s.data()[0] = 0x01u;
            std::vector<const void*> op3(K3, zero_s.data());
            std::vector<void*> rp3 = {rec_s.data(), rec_s.data() + S3};
            for (CheetahCpuIsa isa : avail) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_AUTO;
                opts.cpu_isa = isa;
                opts.num_threads = 1u;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(K3, R3, S3, &opts, &plan) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_engine(plan) == CHEETAH_ENGINE_DIRECT);
                const size_t wsb = cheetah_plan_workspace_bytes(plan, S3);
                cheetah::AlignedBuffer ws(wsb);
                op3[1] = unit_s.data();
                CHECK(cheetah_plan_encode(plan, S3, op3.data(), rp3.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
                const uint8_t* p0 = rec_s.data();
                const uint8_t* p1 = rec_s.data() + S3;
                CHECK((static_cast<uint16_t>(p0[0]) | (static_cast<uint16_t>(p0[32]) << 8u)) == 0x0001u);
                CHECK((static_cast<uint16_t>(p1[0]) | (static_cast<uint16_t>(p1[32]) << 8u)) == 0xFB66u);
                op3[1] = zero_s.data();
                op3[4093] = unit_s.data();
                CHECK(cheetah_plan_encode(plan, S3, op3.data(), rp3.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
                CHECK((static_cast<uint16_t>(p0[0]) | (static_cast<uint16_t>(p0[32]) << 8u)) == 0x0001u);
                CHECK((static_cast<uint16_t>(p1[0]) | (static_cast<uint16_t>(p1[32]) << 8u)) == 0x6A2Fu);
                op3[4093] = zero_s.data();
                cheetah_plan_destroy(plan);
            }

            // Band 4: AUTO 448+64 -> TOWER_LCH PhiLCH16: D[447]=1 -> P[0]=0xE5C9, P[1]=0xE52C, P[63]=0x8260.
            const uint32_t K4 = 448u, R4 = 64u;
            cheetah::AlignedBuffer rec4(R4 * S3);
            std::vector<const void*> op4(K4, zero_s.data());
            op4[447] = unit_s.data();
            std::vector<void*> rp4(R4);
            for (uint32_t r = 0; r < R4; ++r) rp4[r] = rec4.data() + static_cast<size_t>(r) * S3;
            for (CheetahCpuIsa isa : avail) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_AUTO;
                opts.cpu_isa = isa;
                opts.num_threads = 1u;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(K4, R4, S3, &opts, &plan) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_engine(plan) == CHEETAH_ENGINE_TOWER_LCH);
                const size_t wsb = cheetah_plan_workspace_bytes(plan, S3);
                cheetah::AlignedBuffer ws(wsb);
                CHECK(cheetah_plan_encode(plan, S3, op4.data(), rp4.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
                auto read_sym16 = [&](uint32_t r) -> uint16_t {
                    const uint8_t* p = static_cast<const uint8_t*>(rp4[r]);
                    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[32]) << 8u);
                };
                CHECK(read_sym16(0u) == 0xE5C9u);
                CHECK(read_sym16(1u) == 0xE52Cu);
                CHECK(read_sym16(63u) == 0x8260u);
                cheetah_plan_destroy(plan);
            }
        }

        // (d) Astra P1-4 regression: Large 2-phase DIRECT decode (K=64, R=64, E_d=33 > 32, 4T, S=16384)!
        {
            std::vector<uint32_t> ld33;
            for (uint32_t i = 0; i < 33u; ++i) ld33.push_back(i * 2u - (i >= 32u ? 1u : 0u));
            verify_specific_erasures_cross_isa(64u, 64u, 16384u, CHEETAH_ENGINE_DIRECT, {ref_isa},
                                               ld33, {0u, 31u, 63u}, 4u, 0xD16464u);
        }
    }

    // 2. Workspace monotonicity (Direct + PhiLCH32 incl. Astra P1-1 S=320 vs S=384) &
    //    Astra P1-2 cold first-encode zero-alloc at a different S (S=192 after workspace_bytes(4096))!
    {
        const size_t sizes[] = {64u, 4096u, 8128u, 8192u, 16384u, 16u * 1024u * 1024u};
        for (uint32_t K : {10u, 300u}) {
            for (CheetahCpuIsa isa : avail) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_DIRECT;
                opts.cpu_isa = isa;
                opts.num_threads = 4u;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(K, 4u, 64u, &opts, &plan) == CHEETAH_SUCCESS);
                size_t prev = 0u;
                for (size_t sz : sizes) {
                    const size_t cur = cheetah_plan_workspace_bytes(plan, sz);
                    CHECK(cur > 0u);
                    CHECK(cur >= prev);
                    prev = cur;
                }
                CHECK(cheetah_plan_workspace_bytes(plan, 16u * 1024u * 1024u) ==
                      cheetah_plan_workspace_bytes(plan, 8192u));
                cheetah_plan_destroy(plan);
            }
        }

        // Astra P1-1: PhiLCH32 workspace MUST be monotone non-decreasing across tile transitions
        // (explicitly checking K=16,777,152, R=64, 2T, hint=4096 across S=64..4096 incl. 320 vs 384!).
        {
            const size_t p32_sizes[] = {64u, 128u, 192u, 256u, 320u, 384u, 512u, 1024u, 4096u, 16384u};
            for (uint32_t nt : {1u, 2u, 4u}) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_AUTO;
                opts.num_threads = nt;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(16777152u, 64u, 4096u, &opts, &plan) == CHEETAH_SUCCESS);
                size_t prev = 0u;
                for (size_t sz : p32_sizes) {
                    const size_t cur = cheetah_plan_workspace_bytes(plan, sz);
                    CHECK(cur > 144u * 1024u * 1024u);
                    CHECK(cur >= prev);
                    prev = cur;
                }
                cheetah_plan_destroy(plan);
            }
        }

        // Astra P1-2 + Carbon [BUG-1]: Cold workspace_bytes(4096) AND cold first encode at S=192
        // (NEVER pre-querying at S=192!) across ALL native families (GF256, PhiLCH16, PhiLCH32,
        // FAFFT 3B, FAFFT_DIRECT 3A, FAFFT_DEG4 4B) -> MUST perform ZERO heap allocations!
        struct ColdCase { CheetahEngine eng; uint32_t K; uint32_t R; };
        const ColdCase cold_cases[] = {
            {CHEETAH_ENGINE_GF256_LCH,    200u,    50u},
            {CHEETAH_ENGINE_TOWER_LCH,    1024u,   256u},
            {CHEETAH_ENGINE_TOWER_LCH,    130816u, 256u},
            {CHEETAH_ENGINE_FAFFT,        192u,    64u},
            {CHEETAH_ENGINE_FAFFT_DIRECT, 192u,    64u},
            {CHEETAH_ENGINE_FAFFT_DEG4,   192u,    64u},
        };
        for (const auto& cc : cold_cases) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = cc.eng;
            opts.num_threads = 4u;
            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(cc.K, cc.R, 4096u, &opts, &plan) == CHEETAH_SUCCESS);
            // Query ONLY at S=4096 under ScopedZeroAllocCheck (NOT S=192!), then execute cold at S=192!
            size_t wsb_4k = 0u;
            {
                ScopedZeroAllocCheck guard("cold_workspace_bytes_4096");
                wsb_4k = cheetah_plan_workspace_bytes(plan, 4096u);
            }
            CHECK(wsb_4k > 0u);
            cheetah::AlignedBuffer ws(wsb_4k);
            cheetah::AlignedBuffer orig(static_cast<size_t>(cc.K) * 192u);
            cheetah::AlignedBuffer rec(static_cast<size_t>(cc.R) * 192u);
            std::memset(orig.data(), 0x42, orig.size());
            std::vector<const void*> op(cc.K);
            std::vector<void*> rp(cc.R);
            for (uint32_t i = 0; i < cc.K; ++i) op[i] = orig.data() + static_cast<size_t>(i) * 192u;
            for (uint32_t r = 0; r < cc.R; ++r) rp[r] = rec.data() + static_cast<size_t>(r) * 192u;
            {
                ScopedZeroAllocCheck guard("cold_encode_diff_size_192");
                CHECK(cheetah_plan_encode(plan, 192u, op.data(), rp.data(), ws.data(), wsb_4k) == CHEETAH_SUCCESS);
            }
            cheetah_plan_destroy(plan);
        }
    }

    // 3. Stage-3 shapes across ALL available ISAs (1T + 4T, DATA_ONLY + DECODE_ALL, 0 allocs):
    {
        struct S3Shape { CheetahEngine eng; uint32_t K; uint32_t R; size_t S; };
        const S3Shape shapes[] = {
            {CHEETAH_ENGINE_GF256_LCH,  200u,   50u,    256u},
            {CHEETAH_ENGINE_AUTO,       200u,   50u,    256u},
            {CHEETAH_ENGINE_GF256_LCH,  170u,   85u,    256u},
            {CHEETAH_ENGINE_AUTO,       170u,   85u,    256u},
            {CHEETAH_ENGINE_GF256_LCH,  110u,   140u,   256u},
            {CHEETAH_ENGINE_GF256_LCH,  80u,    170u,   256u},
            {CHEETAH_ENGINE_DIRECT,     10u,    4u,     256u},
            {CHEETAH_ENGINE_AUTO,       10u,    4u,     256u},
            {CHEETAH_ENGINE_DIRECT,     16u,    4u,     256u},
            {CHEETAH_ENGINE_DIRECT,     10u,    3u,     256u},
            {CHEETAH_ENGINE_DIRECT,     4095u,  1u,     256u},
            {CHEETAH_ENGINE_AUTO,       4095u,  1u,     256u},
            {CHEETAH_ENGINE_DIRECT,     4094u,  2u,     256u},
            {CHEETAH_ENGINE_AUTO,       4094u,  2u,     256u},
            {CHEETAH_ENGINE_TOWER_LCH,  40000u, 25536u, 64u},
            {CHEETAH_ENGINE_AUTO,       40000u, 25536u, 64u},
            {CHEETAH_ENGINE_TOWER_LCH,  40000u, 20000u, 64u},
            {CHEETAH_ENGINE_TOWER_LCH,  62914u, 2622u,  64u},
            {CHEETAH_ENGINE_TOWER_LCH,  43690u, 21846u, 64u},
            {CHEETAH_ENGINE_TOWER_LCH,  16448u, 16448u, 64u},
            {CHEETAH_ENGINE_AUTO,       16448u, 16448u, 64u},
            {CHEETAH_ENGINE_FAFFT,      16448u, 16448u, 64u},
            {CHEETAH_ENGINE_TOWER_LCH,  20000u, 45536u, 64u},
        };
        uint64_t seed = 0x530000u;
        for (const auto& sh : shapes) {
            const uint32_t ed_cnt = std::min<uint32_t>({sh.K, sh.R, (sh.R >= 4u) ? (sh.R - 1u) : sh.R});
            const uint32_t ep_cnt = (sh.R > ed_cnt) ? (sh.R - ed_cnt) : 0u;
            std::vector<uint32_t> ld, lp;
            // Spread erasures across start, middle, and tail (hitting Block-0 spillover + bulk blocks!).
            const uint32_t take_d = std::min<uint32_t>(ed_cnt, 12u);
            for (uint32_t i = 0; i < take_d; ++i) {
                uint32_t idx = (i == 0u) ? 0u : ((i + 1u == take_d) ? (sh.K - 1u)
                                : static_cast<uint32_t>((static_cast<uint64_t>(i) * (sh.K - 1u)) / (take_d - 1u)));
                if (std::find(ld.begin(), ld.end(), idx) == ld.end()) ld.push_back(idx);
            }
            const uint32_t take_p = std::min<uint32_t>(ep_cnt, 4u);
            for (uint32_t i = 0; i < take_p; ++i) {
                uint32_t idx = (i == 0u) ? 0u : (sh.R - 1u - (i - 1u));
                if (std::find(lp.begin(), lp.end(), idx) == lp.end()) lp.push_back(idx);
            }
            std::vector<CheetahCpuIsa> shape_isas = avail;
            if (test_under_sanitizer() && (sh.K + sh.R) >= 16384u && shape_isas.size() > 1u) {
                shape_isas.erase(
                    std::remove(shape_isas.begin(), shape_isas.end(), CHEETAH_ISA_SCALAR),
                    shape_isas.end());
            }
            verify_specific_erasures_cross_isa(sh.K, sh.R, sh.S, sh.eng, shape_isas, ld, lp, 1u, ++seed);
            verify_specific_erasures_cross_isa(sh.K, sh.R, sh.S, sh.eng, shape_isas, ld, lp, 4u, ++seed);
        }
    }

    // 4. Exhaustive Wider Barycentric E_d = 1..16 + Sparse FFT edge masks bypassing pure-XOR & barycentric!
    {
        uint64_t seed = 0xB40000u;
        // Regime1 GF256_LCH (200+50, T=64; barycentric ceiling = 12, E_d=13..16 forces sparse/Alg-5!)
        for (uint32_t ed = 1u; ed <= 16u; ++ed) {
            std::vector<uint32_t> ld;
            for (uint32_t i = 0; i < ed; ++i) ld.push_back((i * 11u + 3u) % 200u);
            std::sort(ld.begin(), ld.end());
            ld.erase(std::unique(ld.begin(), ld.end()), ld.end());
            verify_specific_erasures_cross_isa(200u, 50u, 128u, CHEETAH_ENGINE_GF256_LCH, avail,
                                               ld, {}, 4u, ++seed);
            verify_specific_erasures_cross_isa(200u, 50u, 128u, CHEETAH_ENGINE_GF256_LCH, avail,
                                               ld, {0u, 25u, 49u}, 4u, ++seed);
        }
        // Boundary erasures at 0, T-1 (63), K-1 (199): singleton (pure-XOR), E_d=1+E_p=1 (tot=2 bypasses pure-XOR),
        // AND E_d=13 including 0, 63, 199 (bypasses barycentric ceiling -> forces sparse FFT at both edges!).
        for (uint32_t edge : {0u, 63u, 199u}) {
            verify_specific_erasures_cross_isa(200u, 50u, 128u, CHEETAH_ENGINE_GF256_LCH, avail,
                                               {edge}, {}, 1u, ++seed);
            verify_specific_erasures_cross_isa(200u, 50u, 128u, CHEETAH_ENGINE_GF256_LCH, avail,
                                               {edge}, {0u}, 1u, ++seed);
        }
        verify_specific_erasures_cross_isa(200u, 50u, 128u, CHEETAH_ENGINE_GF256_LCH, avail,
                                           {0u, 1u, 10u, 20u, 30u, 40u, 63u, 64u, 90u, 120u, 150u, 198u, 199u},
                                           {0u, 49u}, 4u, ++seed);

        // PhiLCH16 (1024+256, T=256; barycentric ceiling = 16, E_d=17 forces sparse FFT at both edges!)
        for (uint32_t ed = 1u; ed <= 16u; ++ed) {
            std::vector<uint32_t> ld;
            for (uint32_t i = 0; i < ed; ++i) ld.push_back((i * 59u + 7u) % 1024u);
            std::sort(ld.begin(), ld.end());
            ld.erase(std::unique(ld.begin(), ld.end()), ld.end());
            verify_specific_erasures_cross_isa(1024u, 256u, 128u, CHEETAH_ENGINE_TOWER_LCH, avail,
                                               ld, {}, 4u, ++seed);
            verify_specific_erasures_cross_isa(1024u, 256u, 128u, CHEETAH_ENGINE_TOWER_LCH, avail,
                                               ld, {0u, 127u, 255u}, 4u, ++seed);
        }
        for (uint32_t edge : {0u, 255u, 1023u}) {
            verify_specific_erasures_cross_isa(1024u, 256u, 128u, CHEETAH_ENGINE_TOWER_LCH, avail,
                                               {edge}, {}, 1u, ++seed);
            verify_specific_erasures_cross_isa(1024u, 256u, 128u, CHEETAH_ENGINE_TOWER_LCH, avail,
                                               {edge}, {0u}, 1u, ++seed);
        }
        verify_specific_erasures_cross_isa(1024u, 256u, 128u, CHEETAH_ENGINE_TOWER_LCH, avail,
                                           {0u, 1u, 32u, 64u, 128u, 200u, 255u, 256u, 384u, 512u, 600u,
                                            700u, 767u, 768u, 900u, 1022u, 1023u},
                                           {0u, 127u, 255u}, 4u, ++seed);

        // PhiLCH32 (65536+256, T=256) across ref_isa + (SCALAR when not under sanitizer)
        std::vector<CheetahCpuIsa> r32_isas = {ref_isa};
        if (ref_isa != CHEETAH_ISA_SCALAR && !test_under_sanitizer()) r32_isas.push_back(CHEETAH_ISA_SCALAR);
        for (uint32_t ed : {1u, 4u, 5u, 8u, 12u, 16u, 17u}) {
            std::vector<uint32_t> ld;
            for (uint32_t i = 0; i < ed; ++i) ld.push_back((i * 3989u + 13u) % 65536u);
            std::sort(ld.begin(), ld.end());
            ld.erase(std::unique(ld.begin(), ld.end()), ld.end());
            verify_specific_erasures_cross_isa(65536u, 256u, 64u, CHEETAH_ENGINE_TOWER_LCH, r32_isas,
                                               ld, {}, 4u, ++seed);
            verify_specific_erasures_cross_isa(65536u, 256u, 64u, CHEETAH_ENGINE_TOWER_LCH, r32_isas,
                                               ld, {0u, 255u}, 4u, ++seed);
        }
        for (uint32_t edge : {0u, 255u, 65535u}) {
            verify_specific_erasures_cross_isa(65536u, 256u, 64u, CHEETAH_ENGINE_TOWER_LCH, r32_isas,
                                               {edge}, {}, 4u, ++seed);
            verify_specific_erasures_cross_isa(65536u, 256u, 64u, CHEETAH_ENGINE_TOWER_LCH, r32_isas,
                                               {edge}, {0u}, 4u, ++seed);
        }
    }

    // 5. 4M wire-format preservation: K=3, R=4,194,301 with D_0=D_1=D_2=1 -> P_0[0] == 0x01 (NOT 0x0C!)
    if (!test_under_tsan()) {
        const uint32_t K = 3u, R = 4194301u;
        const size_t S = 64u;
        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
        std::memset(orig_slab.data(), 0, orig_slab.size());
        for (uint32_t i = 0; i < K; ++i) orig_slab.data()[static_cast<size_t>(i) * S] = 0x01u;
        cheetah::AlignedBuffer rec_slab(static_cast<size_t>(R) * S);
        std::vector<const void*> op(K);
        std::vector<void*> rp(R);
        for (uint32_t i = 0; i < K; ++i) op[i] = orig_slab.data() + static_cast<size_t>(i) * S;
        for (uint32_t r = 0; r < R; ++r) rp[r] = rec_slab.data() + static_cast<size_t>(r) * S;

        for (CheetahEngine eng : {CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_TOWER_LCH}) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = eng;
            opts.num_threads = 4u;
            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
            const size_t wsb = cheetah_plan_workspace_bytes(plan, S);
            cheetah::AlignedBuffer ws(wsb);
            std::memset(ws.data(), 0xDE, wsb);
            CHECK(cheetah_plan_encode(plan, S, op.data(), rp.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
            // Constant polynomial P(x) == 1 under 4M Spillover Cauchy (d=1) -> every parity shard has byte 0 == 0x01!
            for (uint32_t idx : {0u, 1u, 3u, 65535u, R - 1u}) {
                const uint8_t* pr = static_cast<const uint8_t*>(rp[idx]);
                CHECK(pr[0] == 0x01u);
                for (size_t b = 1u; b < S; ++b) CHECK(pr[b] == 0x00u);
            }
            // Decode erasing D_0, D_2 and P_0, P_{R-1}!
            std::vector<const void*> dop = op;
            std::vector<const void*> drp(R);
            for (uint32_t r = 0; r < R; ++r) drp[r] = rp[r];
            cheetah::AlignedBuffer out_d(2u * S), out_p(2u * S);
            std::vector<void*> out_orig(K, nullptr), out_rec(R, nullptr);
            dop[0] = nullptr; out_orig[0] = out_d.data();
            dop[2] = nullptr; out_orig[2] = out_d.data() + S;
            drp[0] = nullptr; out_rec[0] = out_p.data();
            drp[R - 1u] = nullptr; out_rec[R - 1u] = out_p.data() + S;
            std::memset(ws.data(), 0xDE, wsb);
            CHECK(cheetah_plan_decode_ex(plan, S, dop.data(), drp.data(),
                                         out_orig.data(), out_rec.data(),
                                         CHEETAH_DECODE_ALL, ws.data(), wsb) == CHEETAH_SUCCESS);
            CHECK(std::memcmp(op[0], out_orig[0], S) == 0);
            CHECK(std::memcmp(op[2], out_orig[2], S) == 0);
            CHECK(std::memcmp(rp[0], out_rec[0], S) == 0);
            CHECK(std::memcmp(rp[R - 1u], out_rec[R - 1u], S) == 0);
            cheetah_plan_destroy(plan);
        }
    }

    // 6. 2^24 (16,777,216) Public API, Error Codes, R == 0 & Workspace Queries (always runs!)
    {
        CheetahPlan* plan = nullptr;
        // N = 4,194,305: FAFFT / FAFFT_DEG4 / DIRECT / GF256_LCH / FAFFT_DIRECT -> CHEETAH_UNSUPPORTED!
        for (CheetahEngine bad : {CHEETAH_ENGINE_FAFFT, CHEETAH_ENGINE_FAFFT_DEG4,
                                  CHEETAH_ENGINE_DIRECT, CHEETAH_ENGINE_GF256_LCH,
                                  CHEETAH_ENGINE_FAFFT_DIRECT}) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = bad;
            CHECK(cheetah_plan_create(4194304u, 1u, 64u, &opts, &plan) == CHEETAH_UNSUPPORTED);
            CHECK(plan == nullptr);
        }
        // N = 4,194,305: AUTO & TOWER_LCH -> CHEETAH_SUCCESS!
        for (CheetahEngine ok : {CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_TOWER_LCH}) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = ok;
            CHECK(cheetah_plan_create(4194304u, 1u, 64u, &opts, &plan) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_engine(plan) == CHEETAH_ENGINE_TOWER_LCH);
            CHECK(cheetah_plan_workspace_bytes(plan, 64u) > 0u);
            cheetah_plan_destroy(plan);
            plan = nullptr;
        }
        // N = 16,777,216, R = 0: AUTO & TOWER_LCH -> NOOP_ZERO_RECOVERY (0 ws, 0 work); FAFFT -> UNSUPPORTED!
        for (CheetahEngine ok : {CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_TOWER_LCH}) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = ok;
            CHECK(cheetah_plan_create(16777216u, 0u, 64u, &opts, &plan) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_workspace_bytes(plan, 64u) == 0u);
            CHECK(cheetah_encode_work_count(16777216u, 0u) == 0u);
            cheetah_plan_destroy(plan);
            plan = nullptr;
        }
        for (CheetahEngine bad : {CHEETAH_ENGINE_FAFFT, CHEETAH_ENGINE_FAFFT_DEG4}) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = bad;
            CHECK(cheetah_plan_create(16777216u, 0u, 64u, &opts, &plan) == CHEETAH_UNSUPPORTED);
        }
        // N = 16,777,217 -> CHEETAH_INVALID_COUNTS!
        CHECK(cheetah_plan_create(16777216u, 1u, 64u, nullptr, &plan) == CHEETAH_INVALID_COUNTS);
        CHECK(cheetah_plan_create(16777217u, 0u, 64u, nullptr, &plan) == CHEETAH_INVALID_COUNTS);
        CHECK(cheetah_workspace_bytes(16777152u, 64u, 64u, nullptr) > 144u * 1024u * 1024u);
    }

    // 7. Available-RAM & Cgroup-Guarded Live N = 16,777,216 Round-Trip + Independent Python 2^24 Vector!
    //    (Skipped under TSan to keep TSan ctest < 60s; runs live on Release and ASan/UBSan!)
    {
        const uint64_t avail_ram = detect_available_ram_bytes();
        const uint64_t min_ram = test_under_sanitizer()
                                     ? (32ULL * 1024ULL * 1024ULL * 1024ULL)
                                     : (8ULL * 1024ULL * 1024ULL * 1024ULL);
        if (!test_under_tsan() && avail_ram >= min_ram) {
            // (a) Independent Python 2^24 wire vector on 16,777,152 + 64 (D[16,777,151] = 1 -> P[0]=0x1EC7D9D3, P[63]=0x71901F78)!
            {
                const uint32_t K = 16777152u, R = 64u;
                const size_t S = 64u;
                cheetah::AlignedBuffer zero_s(S), unit_s(S), rec_s(static_cast<size_t>(R) * S);
                std::memset(zero_s.data(), 0, S);
                std::memset(unit_s.data(), 0, S);
                unit_s.data()[0] = 0x01u;
                std::vector<const void*> op(K, zero_s.data());
                op[K - 1u] = unit_s.data();
                std::vector<void*> rp(R);
                for (uint32_t r = 0; r < R; ++r) rp[r] = rec_s.data() + static_cast<size_t>(r) * S;
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_AUTO;
                opts.num_threads = 8u;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
                const size_t wsb = cheetah_plan_workspace_bytes(plan, S);
                cheetah::AlignedBuffer ws(wsb);
                CHECK(cheetah_plan_encode(plan, S, op.data(), rp.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
                auto read_sym32 = [&](uint32_t r) -> uint32_t {
                    const uint8_t* p = static_cast<const uint8_t*>(rp[r]);
                    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[16]) << 8u) |
                           (static_cast<uint32_t>(p[32]) << 16u) | (static_cast<uint32_t>(p[48]) << 24u);
                };
                CHECK(read_sym32(0u) == 0x1EC7D9D3u);
                CHECK(read_sym32(1u) == 0x33DDDC2Bu);
                CHECK(read_sym32(31u) == 0xE67788F2u);
                CHECK(read_sym32(63u) == 0x71901F78u);
                cheetah_plan_destroy(plan);
            }
            struct Case16M { CheetahEngine eng; uint32_t K; uint32_t R; };
            const Case16M cases16m[] = {
                {CHEETAH_ENGINE_AUTO,      16777152u, 64u},  // HighRate None (n_dim=24, pt2[255], blk=262143)
                {CHEETAH_ENGINE_TOWER_LCH, 16777160u, 56u},  // HighRate 2^24 Spillover Cauchy (d=8)
            };
            const size_t S = 64u;
            for (const auto& tc : cases16m) {
                // Sparse 64-entry unique shard bank + 1 shared zero shard avoids allocating a 1 GiB data slab
                // while still exercising every non-zero index across [0 .. 16,777,159] and blk 262,143!
                cheetah::AlignedBuffer bank(65u * S);
                std::memset(bank.data(), 0, S);  // slot 0 = all-zero shard
                for (uint32_t b = 1u; b < 65u; ++b) {
                    fill_deterministic(bank.data() + static_cast<size_t>(b) * S, S, 0x160000u + tc.R * 97u + b);
                }
                std::vector<const void*> op(tc.K, bank.data());
                const uint32_t hot_idx[] = {
                    0u, 1u, 7u, 8u, 55u, 63u, 64u, 255u, 256u, 65535u, 65536u,
                    4194303u, 4194304u, 8388607u, 8388608u, 12582911u, 12582912u,
                    tc.K - 65u, tc.K - 64u, tc.K - 2u, tc.K - 1u
                };
                for (size_t h = 0; h < sizeof(hot_idx) / sizeof(hot_idx[0]); ++h) {
                    if (hot_idx[h] < tc.K) {
                        op[hot_idx[h]] = bank.data() + static_cast<size_t>((h % 64u) + 1u) * S;
                    }
                }
                cheetah::AlignedBuffer rec_slab(static_cast<size_t>(tc.R) * S);
                std::vector<void*> rp(tc.R);
                for (uint32_t r = 0; r < tc.R; ++r) rp[r] = rec_slab.data() + static_cast<size_t>(r) * S;

                CheetahOptions opts = cheetah_options_default();
                opts.engine = tc.eng;
                opts.num_threads = 8u;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(tc.K, tc.R, S, &opts, &plan) == CHEETAH_SUCCESS);
                const size_t wsb = cheetah_plan_workspace_bytes(plan, S);
                CHECK(wsb > 144u * 1024u * 1024u);
                cheetah::AlignedBuffer ws(wsb);
                std::memset(ws.data(), 0xDE, wsb);
                {
                    ScopedZeroAllocCheck guard("16m_encode");
                    CHECK(cheetah_plan_encode(plan, S, op.data(), rp.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
                }

                // Erase Block-0 (0, 1, 7), mid-range (65536, 4194304, 8388608), and top block (K-2, K-1) + parities!
                const std::vector<uint32_t> ld = {0u, 1u, 7u, 65536u, 4194304u, 8388608u, tc.K - 2u, tc.K - 1u};
                const std::vector<uint32_t> lp = {0u, tc.R / 2u, tc.R - 1u};
                std::vector<const void*> dop = op;
                std::vector<const void*> drp(tc.R);
                for (uint32_t r = 0; r < tc.R; ++r) drp[r] = rp[r];
                cheetah::AlignedBuffer out_d(ld.size() * S), out_p(lp.size() * S);
                std::vector<void*> out_orig(tc.K, nullptr), out_rec(tc.R, nullptr);
                for (size_t i = 0; i < ld.size(); ++i) {
                    dop[ld[i]] = nullptr;
                    out_orig[ld[i]] = out_d.data() + i * S;
                    std::memset(out_orig[ld[i]], 0xA5, S);
                }
                for (size_t i = 0; i < lp.size(); ++i) {
                    drp[lp[i]] = nullptr;
                    out_rec[lp[i]] = out_p.data() + i * S;
                    std::memset(out_rec[lp[i]], 0x5A, S);
                }
                std::memset(ws.data(), 0xDE, wsb);
                {
                    ScopedZeroAllocCheck guard("16m_decode_all");
                    CHECK(cheetah_plan_decode_ex(plan, S, dop.data(), drp.data(),
                                                 out_orig.data(), out_rec.data(),
                                                 CHEETAH_DECODE_ALL, ws.data(), wsb) == CHEETAH_SUCCESS);
                }
                for (uint32_t idx : ld) CHECK(std::memcmp(op[idx], out_orig[idx], S) == 0);
                for (uint32_t idx : lp) CHECK(std::memcmp(rp[idx], out_rec[idx], S) == 0);
                cheetah_plan_destroy(plan);
            }
            std::printf("[PASS] Stage-3 suite (impulses, ws-monotone, cold-0alloc, shapes, E_d=1..16, 4M-wire, 16M live PASS)\n");
        } else {
            std::printf("[PASS] Stage-3 suite (impulses, ws-monotone, cold-0alloc, shapes, E_d=1..16, 4M-wire; 16M live skipped: avail_RAM=%llu MiB)\n",
                        static_cast<unsigned long long>(avail_ram / (1024ULL * 1024ULL)));
        }
    }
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
    test_large_n_4m();
    test_stage3_features_and_16m();

    std::printf("ALL CHEETAH TESTS PASSED (%d checks)!\n", g_checks.load());
    return 0;
}
