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
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <random>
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

#else  // CHEETAH_TEST_TSAN

namespace {

struct ScopedZeroAllocCheck {
    ScopedZeroAllocCheck(const char* lbl) noexcept { (void)lbl; }
    ~ScopedZeroAllocCheck() noexcept {}
};

}  // namespace

#endif  // !CHEETAH_TEST_TSAN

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
    AdversarialStridedTail = 4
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

        case Pattern::AdversarialStridedTail: {
            uint32_t placed = 0u;
            // When N > 32,640, erase high tail indices [32640..N-1] first.
            if (N > 32640u) {
                for (uint32_t i = 32640u; i < N && placed < R; ++i) {
                    mask[i] = 1u;
                    ++placed;
                }
            }
            // Erase paired strided indices (0, 1, 128, 129, 256, 257, ...).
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

    // Before cheetah_init(), plan/encode/decode/shard-ec MUST return CHEETAH_NOT_INITIALIZED.
    static_assert(CHEETAH_VERSION_MAJOR == 2u, "CHEETAH_VERSION_MAJOR");
    static_assert(CHEETAH_VERSION_MINOR == 2u, "CHEETAH_VERSION_MINOR");
    static_assert(CHEETAH_API_VERSION == 2u, "CHEETAH_API_VERSION");
    static_assert(CHEETAH_HAS_SHARD_EC == 1u, "CHEETAH_HAS_SHARD_EC");
    static_assert(CHEETAH_DATA_CORRUPTED == -12, "CHEETAH_DATA_CORRUPTED");
    static_assert(CHEETAH_UNCORRECTABLE == -13, "CHEETAH_UNCORRECTABLE");
    static_assert(sizeof(CheetahErrorReport) == (sizeof(void*) == 4u ? 24u : 32u),
                  "CheetahErrorReport ABI size");

    CheetahPlan* plan = nullptr;
    CHECK(cheetah_plan_create(8, 4, 256, nullptr, &plan) == CHEETAH_NOT_INITIALIZED);
    CHECK(plan == nullptr);
    CHECK(cheetah_encode(256, 8, 4, nullptr, nullptr, nullptr, 0) == CHEETAH_NOT_INITIALIZED);
    CHECK(cheetah_decode(256, 8, 4, nullptr, nullptr, nullptr, nullptr, 0) == CHEETAH_NOT_INITIALIZED);
    CHECK(cheetah_workspace_bytes(8, 4, 256, nullptr) == 0u);
    {
        uint32_t pre_idx[2] = {0xDEADBEEFu, 0xDEADBEEFu};
        CheetahErrorReport pre_rep{};
        pre_rep.struct_size = static_cast<uint32_t>(sizeof(CheetahErrorReport));
        pre_rep.max_locations = 2u;
        pre_rep.error_indices = pre_idx;
        pre_rep.num_errors = 0xCAFEBABEu;
        pre_rep.num_erasures = 0x12345678u;
        pre_rep.flags_out = 0xA5A5A5A5u;
        CHECK(cheetah_plan_verify(nullptr, 64u, nullptr, nullptr, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
        CHECK(cheetah_plan_locate(nullptr, 64u, nullptr, nullptr, &pre_rep, nullptr, 0u) == CHEETAH_NOT_INITIALIZED);
        CHECK(cheetah_plan_correct(nullptr, 64u, nullptr, nullptr, nullptr, nullptr, 0u, &pre_rep, nullptr, 0u) ==
              CHEETAH_NOT_INITIALIZED);
        CHECK(pre_rep.num_errors == 0xCAFEBABEu && pre_rep.num_erasures == 0x12345678u &&
              pre_rep.flags_out == 0xA5A5A5A5u && pre_idx[0] == 0xDEADBEEFu);
    }

    // String helpers and allocator work safely even pre-init.
    CHECK(std::strcmp(cheetah_result_string(CHEETAH_SUCCESS), "CHEETAH_SUCCESS") == 0);
    CHECK(std::strcmp(cheetah_result_string(CHEETAH_NOT_INITIALIZED), "CHEETAH_NOT_INITIALIZED") == 0);
    CHECK(std::strcmp(cheetah_result_string(CHEETAH_DATA_CORRUPTED), "CHEETAH_DATA_CORRUPTED") == 0);
    CHECK(std::strcmp(cheetah_result_string(CHEETAH_UNCORRECTABLE), "CHEETAH_UNCORRECTABLE") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_DIRECT), "DIRECT") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_GF256_LCH), "GF256_LCH") == 0);
    CHECK(std::strcmp(cheetah_engine_name(CHEETAH_ENGINE_TOWER_LCH), "TOWER_LCH_GF65536") == 0);
    for (int bad_eng : {4, 5, 6, -1}) {
        CHECK(std::strcmp(cheetah_engine_name(static_cast<CheetahEngine>(bad_eng)), "UNKNOWN_ENGINE") == 0);
    }
    CHECK(std::strcmp(cheetah_isa_name(CHEETAH_ISA_AVX512_GFNI), "AVX512_GFNI") == 0);
    CHECK(std::strcmp(cheetah_isa_name(CHEETAH_ISA_AVX512), "AVX512") == 0);
    CHECK(std::strcmp(cheetah_isa_name(static_cast<CheetahCpuIsa>(8)), "UNKNOWN_ISA") == 0);
    CHECK(std::strcmp(cheetah_result_string(static_cast<CheetahResult>(-99)), "CHEETAH_UNKNOWN_RESULT") == 0);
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
    }
    CHECK(cheetah_plan_create(8, 4, 0, nullptr, &plan) == CHEETAH_INVALID_SIZE);
    // v1.1: GF8 (8+4) has granularity 1 (arbitrary S >= 1 succeeds); GF16 (300+4) rejects odd S; GF32 (65537+4) rejects S % 4 != 0!
    {
        CheetahPlan* p_odd = nullptr;
        CHECK(cheetah_plan_create(8, 4, 63, nullptr, &p_odd) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_granularity(p_odd) == 1u);
        cheetah_plan_destroy(p_odd);
        p_odd = nullptr;
        CHECK(cheetah_plan_create(8, 4, 100, nullptr, &p_odd) == CHEETAH_SUCCESS);
        cheetah_plan_destroy(p_odd);
        CHECK(cheetah_plan_create(300, 4, 63, nullptr, &plan) == CHEETAH_INVALID_SIZE);
        CHECK(cheetah_plan_create(65537, 4, 62, nullptr, &plan) == CHEETAH_INVALID_SIZE);
    }

    // Invalid options (populate out-of-range enum fields via memcpy to avoid C++ enum-load UB).
    CheetahOptions bad_opts = cheetah_options_default();
    bad_opts.struct_size = 4u;
    CHECK(cheetah_plan_create(8, 4, 256, &bad_opts, &plan) == CHEETAH_INVALID_ARGUMENT);
    bad_opts = cheetah_options_default();
    bad_opts.flags = 1u;
    CHECK(cheetah_plan_create(8, 4, 256, &bad_opts, &plan) == CHEETAH_INVALID_ARGUMENT);
    for (int bad_eng_val : {4, 5, 6, 7, 99, -1}) {
        bad_opts = cheetah_options_default();
        const auto v = static_cast<std::underlying_type_t<CheetahEngine>>(bad_eng_val);
        std::memcpy(&bad_opts.engine, &v, sizeof(v));
        CHECK(cheetah_plan_create(8, 4, 256, &bad_opts, &plan) == CHEETAH_INVALID_ARGUMENT);
    }
    for (int bad_isa_val : {8, 99, -1}) {
        bad_opts = cheetah_options_default();
        const auto v = static_cast<std::underlying_type_t<CheetahCpuIsa>>(bad_isa_val);
        std::memcpy(&bad_opts.cpu_isa, &v, sizeof(v));
        CHECK(cheetah_plan_create(8, 4, 256, &bad_opts, &plan) == CHEETAH_INVALID_ARGUMENT);
    }

    // Auto-tuned multi-threading (num_threads == 0) must keep full 64T schedule hints
    // (clamped to min(hw_cpus, 64u)) on all 7 Tower-LCH 64T benchmark shapes!
    {
        CheetahOptions probe = cheetah_options_default();
        probe.num_threads = 64u;
        CheetahPlan* p_probe = nullptr;
        CHECK(cheetah_plan_create(64u, 16u, 64u, &probe, &p_probe) == CHEETAH_SUCCESS);
        const uint32_t hw_cpus = cheetah_plan_num_threads(p_probe);
        cheetah_plan_destroy(p_probe);
        if (hw_cpus > 1u) {
            const uint32_t expect_64t = std::min<uint32_t>(hw_cpus, 64u);
            struct AutoMtShape { uint32_t K; uint32_t R; size_t S; };
            const AutoMtShape mt_shapes[] = {
                {  256u,  256u, 4096u},
                {  384u,  128u, 4096u},
                {  512u,  512u, 4096u},
                { 1024u, 1024u, 4096u},
                { 4096u, 4096u, 4096u},
                { 8192u, 8192u, 4096u},
                {14336u, 2048u, 1024u},
            };
            for (const auto& sh : mt_shapes) {
                CheetahOptions ao = cheetah_options_default();
                ao.engine = CHEETAH_ENGINE_AUTO;
                ao.num_threads = 0u;
                CheetahPlan* ap = nullptr;
                CHECK(cheetah_plan_create(sh.K, sh.R, sh.S, &ao, &ap) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_num_threads(ap) == expect_64t);
                cheetah_plan_destroy(ap);

                ao.num_threads = 1u;
                CHECK(cheetah_plan_create(sh.K, sh.R, sh.S, &ao, &ap) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_num_threads(ap) == 1u);
                cheetah_plan_destroy(ap);
            }
        }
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
        foreign.cpu_isa = CHEETAH_ISA_AVX512_GFNI;
        CHECK(cheetah_plan_create(8, 4, 256, &foreign, &plan) == CHEETAH_PLATFORM_UNSUPPORTED);
        foreign.cpu_isa = CHEETAH_ISA_AVX512;
        CHECK(cheetah_plan_create(8, 4, 256, &foreign, &plan) == CHEETAH_PLATFORM_UNSUPPORTED);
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
    CHECK(cheetah_plan_encode(plan, 0, orig.data(), rec.data(), ws.data(), req_ws) ==
          CHEETAH_INVALID_SIZE);
    CHECK(cheetah_plan_encode(plan, 127, orig.data(), rec.data(), ws.data(), req_ws) ==
          CHEETAH_SUCCESS);
    CHECK(cheetah_plan_encode(plan, 256, orig.data(), rec.data(), nullptr, req_ws) ==
          CHEETAH_INVALID_ARGUMENT);
    CHECK(cheetah_plan_encode(plan, 256, orig.data(), rec.data(), ws.data() + 16, req_ws) ==
          CHEETAH_BAD_ALIGNMENT);
    CHECK(cheetah_plan_encode(plan, 256, orig.data(), rec.data(), ws.data(), req_ws - 1u) ==
          CHEETAH_WORKSPACE_TOO_SMALL);

    std::vector<uint8_t> unaligned_s3(256u + 64u, 0x5Au);
    auto orig_unaligned = orig;
    orig_unaligned[3] = unaligned_s3.data() + 31u;
    CHECK(cheetah_plan_encode(plan, 256, orig_unaligned.data(), rec.data(), ws.data(), req_ws) ==
          CHEETAH_SUCCESS);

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
    std::vector<uint8_t> out_mis0(256u + 64u, 0u);
    auto out_unaligned = out;
    out_unaligned[0] = out_mis0.data() + 7u;
    CHECK(cheetah_plan_decode(plan, 256, dec_orig.data(), rec_const.data(), out_unaligned.data(),
                              ws.data(), req_ws) == CHEETAH_SUCCESS);
    CHECK(std::memcmp(out_mis0.data() + 7u, orig[0], 256u) == 0);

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
        {24480, 8160, 128,  8, true},   // N = 32640 (incl. DECODE_ALL)
        {28672, 4096, 128,  8, true},   // N = 32768 (incl. DECODE_ALL)
        {28800, 4096, 128,  8, true},   // N = 32896 (incl. DECODE_ALL)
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
        {CHEETAH_ENGINE_TOWER_LCH,    61440, 4096, 64,  8},
    };

    for (const auto& fc : forced_cases) {
        verify_plan_all_patterns(fc.K, fc.R, fc.S, fc.eng, fc.threads,
                                 /*check_zero_alloc=*/true, /*check_decode_all=*/true);
    }
    std::printf("[PASS] all explicit engines verified across 1T/MT with ZERO hot-path heap allocs\n");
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
    //    Wait briefly for the kernel /proc/self/status Threads: counter to finish reaping
    //    the previous test's just-joined worker pthreads (especially under qemu-user TCG).
    int threads_before = read_process_thread_count();
    for (int spin = 0; spin < 100 && threads_before > 1; ++spin) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        threads_before = read_process_thread_count();
    }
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
    //    original AND surviving parity shards across all engines under CHEETAH_DECODE_ALL
    //    (both pure partial-parity loss AND mixed data + partial-parity loss!).
    const long page_sz_raw = sysconf(_SC_PAGESIZE);
    const size_t page_sz = (page_sz_raw > 0) ? static_cast<size_t>(page_sz_raw) : size_t(4096u);
    const size_t S = page_sz;  // Exact page size (multiple of 64B) so every shard is page-isolated!

    struct ProtCase { CheetahEngine eng; uint32_t K; uint32_t R; };
    const std::vector<ProtCase> prot_cases = {
        {CHEETAH_ENGINE_DIRECT,       12, 4},
        {CHEETAH_ENGINE_GF256_LCH,    48, 16},
        {CHEETAH_ENGINE_TOWER_LCH,    192, 64},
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
        CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_AVX512,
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

    // 1. Cross-ISA bit-exact wire-format interop across all engines and all rate profiles!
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

    // 3. Full 5-pattern stress (incl. N = 32,768 and MT) on every non-default ISA!
    for (CheetahCpuIsa isa : avail) {
        if (isa == ref_isa) continue;
        verify_plan_all_patterns(256, 64, 256, CHEETAH_ENGINE_AUTO, 4, true, true, isa);
        if (!(test_under_sanitizer() && isa == CHEETAH_ISA_SCALAR)) {
            verify_plan_all_patterns(28672, 4096, 64, CHEETAH_ENGINE_TOWER_LCH, 4, true, false, isa);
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
            CHEETAH_ISA_AVX512_GFNI, CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_AVX512, CHEETAH_ISA_AVX2, CHEETAH_ISA_SSSE3, CHEETAH_ISA_NEON, CHEETAH_ISA_SCALAR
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
        // Include tail spillover slots near K - 1 AND front/middle spread slots.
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
        {CHEETAH_ENGINE_TOWER_LCH, 4177664u,  256u,  64u, 16u},  // N = 4,177,920 (large non-pow2 Tower-LCH32)
        {CHEETAH_ENGINE_TOWER_LCH, 4177665u,  256u,  64u, 16u},  // N = 4,177,921 (odd non-pow2 Tower-LCH32)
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
    //    for PhiLCH32 (TOWER_LCH) at N > 65,536!
    {
        const CheetahCpuIsa isa_list[] = {
            CHEETAH_ISA_AVX512_GFNI, CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_AVX512, CHEETAH_ISA_AVX2, CHEETAH_ISA_SSSE3, CHEETAH_ISA_NEON, CHEETAH_ISA_SCALAR
        };
        struct CrossCase { CheetahEngine engine; uint32_t K; uint32_t R; size_t S; };
        const CrossCase xcases[] = {
            {CHEETAH_ENGINE_TOWER_LCH,  65281u,   256u,  64u},
            {CHEETAH_ENGINE_TOWER_LCH,  65281u,   256u, 192u},
            {CHEETAH_ENGINE_TOWER_LCH, 130072u,  1000u, 128u},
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

    // 3. mprotect(PROT_READ) const-safety on N = 65,537 for PhiLCH32!
#if defined(__unix__) || defined(__APPLE__)
    {
        const size_t page_sz = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const uint32_t K = 65281u, R = 256u;
        const size_t S = 64u;
        const size_t data_bytes = ((static_cast<size_t>(K) * S + page_sz - 1u) / page_sz) * page_sz;
        const size_t par_bytes = ((static_cast<size_t>(R) * S + page_sz - 1u) / page_sz) * page_sz;
        for (CheetahEngine eng : {CHEETAH_ENGINE_TOWER_LCH}) {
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

    std::printf("[PASS] large-N 4M suite (PhiLCH32 + cross-ISA + PROT_READ up to N=4,194,304)\n");
}

uint64_t detect_available_ram_bytes() noexcept {
#if defined(__linux__)
    uint64_t avail = 0u;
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
        CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_AVX512,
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
    //    (a) GF256_LCH 200+50 (0x11D): D_0 = 1 -> P_0[0] == 0xEC (plus mixed data+parity DECODE_ALL!)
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
                CHECK(p0[0] == 0xECu);
                for (size_t b = 1u; b < S; ++b) CHECK(p0[b] == 0x00u);
                if (have_ref) {
                    CHECK(std::memcmp(ref_rec.data(), cur_rec.data(), ref_rec.size()) == 0);
                } else {
                    have_ref = true;
                }
                // Mixed data+parity loss with E_d = 13 > 12 (bypasses GF256 barycentric ceiling!)
                // + P_0 & P_49 lost -> forces sparse Block-0 egress recovery == 0xEC!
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
                CHECK(static_cast<const uint8_t*>(out_rec[0])[0] == 0xECu);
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
                // Independent Python Normalized Cauchy C'[0..3, 32] bytes for K=60, R=4 (GF(2^8)/0x11D): {0x01, 0xFE, 0xD1, 0xE3}!
                const uint8_t exp_d32[4] = {0x01u, 0xFEu, 0xD1u, 0xE3u};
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
            // Band 3: AUTO 4094+2 -> DIRECT GF(2^16)/0x11D: D[1]=1 -> P[0]=0x0001, P[1]=0xFBCC; D[4093]=1 -> P[1]=0x15A3.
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
                CHECK((static_cast<uint16_t>(p1[0]) | (static_cast<uint16_t>(p1[32]) << 8u)) == 0xFBCCu);
                op3[1] = zero_s.data();
                op3[4093] = unit_s.data();
                CHECK(cheetah_plan_encode(plan, S3, op3.data(), rp3.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
                CHECK((static_cast<uint16_t>(p0[0]) | (static_cast<uint16_t>(p0[32]) << 8u)) == 0x0001u);
                CHECK((static_cast<uint16_t>(p1[0]) | (static_cast<uint16_t>(p1[32]) << 8u)) == 0x15A3u);
                op3[4093] = zero_s.data();
                cheetah_plan_destroy(plan);
            }

            // Band 4: AUTO 448+64 -> TOWER_LCH PhiLCH16 (0x11D): D[447]=1 -> P[0]=0x8941, P[1]=0x89C8, P[63]=0x04EF.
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
                CHECK(read_sym16(0u) == 0x8941u);
                CHECK(read_sym16(1u) == 0x89C8u);
                CHECK(read_sym16(63u) == 0x04EFu);
                cheetah_plan_destroy(plan);
            }
        }

        // (d) regression: Large 2-phase DIRECT decode (K=64, R=64, E_d=33 > 32, 4T, S=16384)!
        {
            std::vector<uint32_t> ld33;
            for (uint32_t i = 0; i < 33u; ++i) ld33.push_back(i * 2u - (i >= 32u ? 1u : 0u));
            verify_specific_erasures_cross_isa(64u, 64u, 16384u, CHEETAH_ENGINE_DIRECT, {ref_isa},
                                               ld33, {0u, 31u, 63u}, 4u, 0xD16464u);
        }
    }

    // 2. Workspace monotonicity (Direct + PhiLCH32 incl. S=320 vs S=384) &
    // cold first-encode zero-alloc at a different S (S=192 after workspace_bytes(4096))!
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

        // PhiLCH32 workspace MUST be monotone non-decreasing across tile transitions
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

        // Cold workspace_bytes(4096) AND cold first encode at S=192
        // (NEVER pre-querying at S=192!) across all native LCH families (GF256, PhiLCH16, PhiLCH32)
        // -> MUST perform ZERO heap allocations!
        struct ColdCase { CheetahEngine eng; uint32_t K; uint32_t R; };
        const ColdCase cold_cases[] = {
            {CHEETAH_ENGINE_GF256_LCH,    200u,    50u},
            {CHEETAH_ENGINE_TOWER_LCH,    1024u,   256u},
            {CHEETAH_ENGINE_TOWER_LCH,    130816u, 256u},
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
        // N = 4,194,305: DIRECT / GF256_LCH -> CHEETAH_UNSUPPORTED!
        for (CheetahEngine bad : {CHEETAH_ENGINE_DIRECT, CHEETAH_ENGINE_GF256_LCH}) {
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
        // N = 16,777,216, R = 0: AUTO & TOWER_LCH -> NOOP_ZERO_RECOVERY (0 ws, 0 work)!
        for (CheetahEngine ok : {CHEETAH_ENGINE_AUTO, CHEETAH_ENGINE_TOWER_LCH}) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = ok;
            CHECK(cheetah_plan_create(16777216u, 0u, 64u, &opts, &plan) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_workspace_bytes(plan, 64u) == 0u);
            CHECK(cheetah_encode_work_count(16777216u, 0u) == 0u);
            cheetah_plan_destroy(plan);
            plan = nullptr;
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
            // (a) Independent Python 2^24 wire vector on 16,777,152 + 64 (0x11D: D[16,777,151] = 1 -> P[0]=0x137E6D71, P[63]=0x01D11F42)!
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
                CHECK(read_sym32(0u) == 0x137E6D71u);
                CHECK(read_sym32(1u) == 0x3756C02Au);
                CHECK(read_sym32(31u) == 0xCEA4C110u);
                CHECK(read_sym32(63u) == 0x01D11F42u);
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

// ============================================================================
// Shard-Level Integrity Verification & Errors-and-Erasures Correction (v1.1)
// ============================================================================

constexpr uint32_t kRepSentErr = 0xCAFEBABEu;
constexpr uint32_t kRepSentEra = 0x12345678u;
constexpr uint32_t kRepSentFlg = 0xA5A5A5A5u;
constexpr uint32_t kRepSentIdx = 0xDEADBEEFu;

CheetahErrorReport make_sentinel_report(uint32_t* indices, uint32_t max_locs) noexcept {
    CheetahErrorReport rep{};
    rep.struct_size = static_cast<uint32_t>(sizeof(CheetahErrorReport));
    rep.max_locations = max_locs;
    rep.error_indices = indices;
    rep.num_errors = kRepSentErr;
    rep.num_erasures = kRepSentEra;
    rep.flags_out = kRepSentFlg;
    return rep;
}

void check_report_untouched(const CheetahErrorReport& rep,
                            const uint32_t* indices,
                            size_t n_idx) noexcept {
    CHECK(rep.num_errors == kRepSentErr);
    CHECK(rep.num_erasures == kRepSentEra);
    CHECK(rep.flags_out == kRepSentFlg);
    for (size_t i = 0u; i < n_idx; ++i) {
        CHECK(indices[i] == kRepSentIdx);
    }
}

void test_shard_ec_abi_and_precedence() {
    uint32_t idx_buf[8];
    auto reset_idx = [&]() {
        for (uint32_t& v : idx_buf) v = kRepSentIdx;
    };

    // Step 1: plan == NULL -> INVALID_ARGUMENT (report untouched)
    {
        reset_idx();
        CheetahErrorReport rep = make_sentinel_report(idx_buf, 4u);
        CHECK(cheetah_plan_verify_workspace_bytes(nullptr, 64u) == 0u);
        CHECK(cheetah_plan_correct_workspace_bytes(nullptr, 64u) == 0u);
        CHECK(cheetah_plan_verify(nullptr, 64u, nullptr, nullptr, nullptr, 0u) == CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_locate(nullptr, 64u, nullptr, nullptr, &rep, nullptr, 0u) == CHEETAH_INVALID_ARGUMENT);
        check_report_untouched(rep, idx_buf, 4u);
        CHECK(cheetah_plan_correct(nullptr, 64u, nullptr, nullptr, nullptr, nullptr, 0u, &rep, nullptr, 0u) ==
              CHEETAH_INVALID_ARGUMENT);
        check_report_untouched(rep, idx_buf, 4u);
    }

    // Step 2 & Step 5 precedence: R == 0 (AUTO 4+0)
    {
        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_AUTO;
        CheetahPlan* plan0 = nullptr;
        CHECK(cheetah_plan_create(4u, 0u, 64u, &opts, &plan0) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_verify_workspace_bytes(plan0, 64u) == 0u);
        CHECK(cheetah_plan_correct_workspace_bytes(plan0, 64u) == 0u);

        // Step 2 (INVALID_SIZE) MUST fire BEFORE Step 5 (R == 0 UNSUPPORTED)!
        const size_t huge_s = (std::numeric_limits<size_t>::max() / 4u) + 64u;
        for (size_t bad_s : {size_t(0u), huge_s}) {
            reset_idx();
            CheetahErrorReport rep = make_sentinel_report(idx_buf, 4u);
            CHECK(cheetah_plan_verify(plan0, bad_s, nullptr, nullptr, nullptr, 0u) == CHEETAH_INVALID_SIZE);
            CHECK(cheetah_plan_locate(plan0, bad_s, nullptr, nullptr, &rep, nullptr, 0u) == CHEETAH_INVALID_SIZE);
            check_report_untouched(rep, idx_buf, 4u);
            CHECK(cheetah_plan_correct(plan0, bad_s, nullptr, nullptr, nullptr, nullptr, 0u, &rep, nullptr, 0u) ==
                  CHEETAH_INVALID_SIZE);
            check_report_untouched(rep, idx_buf, 4u);
        }

        // Step 5 on R == 0: verify -> UNSUPPORTED (before WS check)
        CHECK(cheetah_plan_verify(plan0, 64u, nullptr, nullptr, nullptr, 0u) == CHEETAH_UNSUPPORTED);

        // Step 5 on R == 0 correct/locate:
        // (a) original_data == NULL -> INVALID_ARGUMENT (report untouched)
        reset_idx();
        CheetahErrorReport rep = make_sentinel_report(idx_buf, 4u);
        CHECK(cheetah_plan_locate(plan0, 64u, nullptr, nullptr, &rep, nullptr, 0u) == CHEETAH_INVALID_ARGUMENT);
        check_report_untouched(rep, idx_buf, 4u);

        cheetah::AlignedBuffer buf(5u * 64u);
        std::memset(buf.data(), 0x11, 5u * 64u);
        const void* c_ok[4] = {buf.data(), buf.data() + 64u, buf.data() + 128u, buf.data() + 192u};
        void* m_ok[4] = {buf.data(), buf.data() + 64u, buf.data() + 128u, buf.data() + 192u};

        // (b) v1.1: 1B-misaligned original_data[0] is valid; on R == 0 intact returns UNSUPPORTED (report untouched)
        const void* c_mis[4] = {buf.data() + 1u, c_ok[1], c_ok[2], c_ok[3]};
        reset_idx();
        rep = make_sentinel_report(idx_buf, 4u);
        CHECK(cheetah_plan_locate(plan0, 63u, c_mis, nullptr, &rep, nullptr, 0u) == CHEETAH_UNSUPPORTED);
        check_report_untouched(rep, idx_buf, 4u);

        // (c) 1B-misaligned workspace on R == 0 -> BAD_ALIGNMENT (report untouched)!
        const void* c_mis_er[4] = {buf.data() + 1u, nullptr, c_ok[2], c_ok[3]};
        reset_idx();
        rep = make_sentinel_report(idx_buf, 4u);
        CHECK(cheetah_plan_locate(plan0, 63u, c_mis_er, nullptr, &rep, buf.data() + 256u + 1u, 32u) ==
              CHEETAH_BAD_ALIGNMENT);
        check_report_untouched(rep, idx_buf, 4u);

        // (d) 2 erased original shards -> writes (0, 2, 0), indices untouched, returns NEED_MORE_DATA!
        const void* c_er[4] = {c_ok[0], nullptr, c_ok[2], nullptr};
        reset_idx();
        rep = make_sentinel_report(idx_buf, 4u);
        CHECK(cheetah_plan_locate(plan0, 64u, c_er, nullptr, &rep, nullptr, 0u) == CHEETAH_NEED_MORE_DATA);
        CHECK(rep.num_errors == 0u && rep.num_erasures == 2u && rep.flags_out == 0u);
        for (size_t i = 0u; i < 4u; ++i) CHECK(idx_buf[i] == kRepSentIdx);

        // (e) Intact aligned R == 0 -> UNSUPPORTED (report untouched!)
        reset_idx();
        rep = make_sentinel_report(idx_buf, 4u);
        CHECK(cheetah_plan_locate(plan0, 64u, c_ok, nullptr, &rep, nullptr, 0u) == CHEETAH_UNSUPPORTED);
        check_report_untouched(rep, idx_buf, 4u);
        CHECK(cheetah_plan_correct(plan0, 64u, m_ok, nullptr, nullptr, nullptr, 0u, &rep, nullptr, 0u) ==
              CHEETAH_UNSUPPORTED);
        check_report_untouched(rep, idx_buf, 4u);

        cheetah_plan_destroy(plan0);
    }

    // Step 3, 4, 6, 7 + Null/Misaligned Recovery Destination 0-Mutation Snapshot Proof on DIRECT 4+4
    {
        const uint32_t K = 4u, R = 4u;
        const size_t S = 64u;
        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_DIRECT;
        CheetahPlan* plan = nullptr;
        CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);

        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t ver_wsb = cheetah_plan_verify_workspace_bytes(plan, S);
        const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
        CHECK(ver_wsb == 0u && cor_wsb > 0u);  // DirectGF8 verify is 100% stack-resident!
        cheetah::AlignedBuffer enc_ws(enc_wsb), ver_ws(128u), cor_ws(cor_wsb + 64u);

        cheetah::AlignedBuffer orig_s(K * S + 64u), rec_s(R * S + 64u);
        cheetah::AlignedBuffer out_d_s(K * S + 64u), out_p_s(R * S + 64u);
        std::vector<const void*> c_orig(K), c_rec(R);
        std::vector<void*> m_orig(K), m_rec(R), o_orig(K), o_rec(R);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(orig_s.data() + i * S, S, 0x4400u + i);
            c_orig[i] = orig_s.data() + i * S;
            m_orig[i] = orig_s.data() + i * S;
            o_orig[i] = out_d_s.data() + i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            c_rec[r] = rec_s.data() + r * S;
            m_rec[r] = rec_s.data() + r * S;
            o_rec[r] = out_p_s.data() + r * S;
        }
        CHECK(cheetah_plan_encode(plan, S, c_orig.data(), m_rec.data(), enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);

        // Step 3: unknown correct_flags -> INVALID_ARGUMENT (report untouched)
        for (uint32_t bad_f : {4u, 8u, 0x80u, 0xFFFFFFFFu}) {
            reset_idx();
            CheetahErrorReport rep = make_sentinel_report(idx_buf, 4u);
            CHECK(cheetah_plan_correct(plan, S, m_orig.data(), m_rec.data(), o_orig.data(), o_rec.data(),
                                       bad_f, &rep, cor_ws.data(), cor_wsb) == CHEETAH_INVALID_ARGUMENT);
            check_report_untouched(rep, idx_buf, 4u);
        }

        // Step 4: bad struct_size & max_locations > 0 with NULL error_indices -> INVALID_ARGUMENT
        for (uint32_t bad_sz : {0u, static_cast<uint32_t>(sizeof(CheetahErrorReport)) - 1u,
                                static_cast<uint32_t>(sizeof(CheetahErrorReport)) + 4u}) {
            reset_idx();
            CheetahErrorReport rep = make_sentinel_report(idx_buf, 4u);
            rep.struct_size = bad_sz;
            CHECK(cheetah_plan_locate(plan, S, c_orig.data(), c_rec.data(), &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            check_report_untouched(rep, idx_buf, 4u);
        }
        {
            CheetahErrorReport rep = make_sentinel_report(nullptr, 2u);
            CHECK(cheetah_plan_locate(plan, S, c_orig.data(), c_rec.data(), &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(rep.num_errors == kRepSentErr && rep.num_erasures == kRepSentEra && rep.flags_out == kRepSentFlg);
        }
        // Valid max_locations == 0 && error_indices == nullptr MUST succeed!
        {
            CheetahErrorReport rep = make_sentinel_report(nullptr, 0u);
            CHECK(cheetah_plan_locate(plan, S, c_orig.data(), c_rec.data(), &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 0u && rep.num_erasures == 0u && rep.flags_out == 0u);
        }

        // Step 6: verify NULL & misaligned shard checks
        {
            auto c_null = c_orig;
            c_null[1] = nullptr;
            CHECK(cheetah_plan_verify(plan, S, c_null.data(), c_rec.data(), ver_ws.data(), ver_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            std::vector<uint8_t> mis_o2(S + 16u), mis_r3(S + 16u);
            std::memcpy(mis_o2.data() + 1u, orig_s.data() + 2u * S, S);
            std::memcpy(mis_r3.data() + 3u, rec_s.data() + 3u * S, S);
            auto c_mis = c_orig;
            c_mis[2] = mis_o2.data() + 1u;
            CHECK(cheetah_plan_verify(plan, S, c_mis.data(), c_rec.data(), ver_ws.data(), ver_wsb) ==
                  CHEETAH_SUCCESS);
            auto r_mis = c_rec;
            r_mis[3] = mis_r3.data() + 3u;
            CHECK(cheetah_plan_verify(plan, S, c_orig.data(), r_mis.data(), ver_ws.data(), ver_wsb) ==
                  CHEETAH_SUCCESS);
        }

        // Step 6: s > R -> NEED_MORE_DATA with out_report = (0, s, 0), indices untouched!
        {
            auto c_many_d = c_orig;
            auto c_many_p = c_rec;
            c_many_d[0] = c_many_d[1] = c_many_d[2] = nullptr;
            c_many_p[0] = c_many_p[1] = nullptr;  // s = 5 > R = 4
            reset_idx();
            CheetahErrorReport rep = make_sentinel_report(idx_buf, 4u);
            CHECK(cheetah_plan_locate(plan, S, c_many_d.data(), c_many_p.data(), &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_NEED_MORE_DATA);
            CHECK(rep.num_errors == 0u && rep.num_erasures == 5u && rep.flags_out == 0u);
            for (size_t i = 0u; i < 4u; ++i) CHECK(idx_buf[i] == kRepSentIdx);
        }

        // Step 6: NULL and 1B-misaligned recovery destinations MUST fail BEFORE ANY mutation!
        {
            // Corrupt orig[0] (1 error) + erase orig[1] and rec[0] (2 erasures; 2*1 + 2 = 4 <= R)
            std::vector<uint8_t> snap_orig(orig_s.data(), orig_s.data() + K * S);
            std::vector<uint8_t> snap_rec(rec_s.data(), rec_s.data() + R * S);
            orig_s.data()[17] ^= 0x55u;
            std::vector<uint8_t> snap_orig_cor(orig_s.data(), orig_s.data() + K * S);
            std::memset(out_d_s.data(), 0x5A, K * S);
            std::memset(out_p_s.data(), 0xA5, R * S);
            std::vector<uint8_t> snap_od(out_d_s.data(), out_d_s.data() + K * S);
            std::vector<uint8_t> snap_op(out_p_s.data(), out_p_s.data() + R * S);

            auto m_o_er = m_orig;
            auto m_r_er = m_rec;
            m_o_er[1] = nullptr;
            m_r_er[0] = nullptr;

            // (a) recovered_original == nullptr -> INVALID_ARGUMENT, 0 bytes mutated
            reset_idx();
            CheetahErrorReport rep = make_sentinel_report(idx_buf, 4u);
            CHECK(cheetah_plan_correct(plan, S, m_o_er.data(), m_r_er.data(), nullptr, o_rec.data(),
                                       CHEETAH_CORRECT_ALL, &rep, cor_ws.data(), cor_wsb) == CHEETAH_INVALID_ARGUMENT);
            check_report_untouched(rep, idx_buf, 4u);
            CHECK(std::memcmp(orig_s.data(), snap_orig_cor.data(), K * S) == 0);
            CHECK(std::memcmp(rec_s.data(), snap_rec.data(), R * S) == 0);
            CHECK(std::memcmp(out_d_s.data(), snap_od.data(), K * S) == 0);
            CHECK(std::memcmp(out_p_s.data(), snap_op.data(), R * S) == 0);

            // (b) recovered_original[1] == nullptr -> INVALID_ARGUMENT, 0 bytes mutated
            auto o_d_bad = o_orig;
            o_d_bad[1] = nullptr;
            reset_idx();
            rep = make_sentinel_report(idx_buf, 4u);
            CHECK(cheetah_plan_correct(plan, S, m_o_er.data(), m_r_er.data(), o_d_bad.data(), o_rec.data(),
                                       CHEETAH_CORRECT_ALL, &rep, cor_ws.data(), cor_wsb) == CHEETAH_INVALID_ARGUMENT);
            check_report_untouched(rep, idx_buf, 4u);
            CHECK(std::memcmp(orig_s.data(), snap_orig_cor.data(), K * S) == 0);
            CHECK(std::memcmp(out_p_s.data(), snap_op.data(), R * S) == 0);

            // (c) v1.1: 1B-misaligned recovered_original[1] & recovered_recovery[0] succeed;
            //     1B-misaligned workspace -> BAD_ALIGNMENT with 0 bytes mutated!
            {
                std::vector<uint8_t> mis_od1(S + 16u, 0u), mis_op0(S + 16u, 0u);
                auto o_d_mis = o_orig;
                auto o_p_mis = o_rec;
                o_d_mis[1] = mis_od1.data() + 1u;
                o_p_mis[0] = mis_op0.data() + 3u;
                reset_idx();
                rep = make_sentinel_report(idx_buf, 4u);
                CHECK(cheetah_plan_correct(plan, S, m_o_er.data(), m_r_er.data(), o_d_mis.data(), o_p_mis.data(),
                                           CHEETAH_CORRECT_ALL, &rep, cor_ws.data() + 1u, cor_wsb - 1u) ==
                      CHEETAH_BAD_ALIGNMENT);
                check_report_untouched(rep, idx_buf, 4u);
                CHECK(std::memcmp(orig_s.data(), snap_orig_cor.data(), K * S) == 0);
                CHECK(std::memcmp(out_d_s.data(), snap_od.data(), K * S) == 0);
                CHECK(std::memcmp(out_p_s.data(), snap_op.data(), R * S) == 0);
            }

            // (e) ALL | LOCATE_ONLY (3u) takes LOCATE_ONLY precedence -> succeeds with NULL recovered_* and 0 mutations!
            reset_idx();
            rep = make_sentinel_report(idx_buf, 4u);
            CHECK(cheetah_plan_correct(plan, S, m_o_er.data(), m_r_er.data(), nullptr, nullptr,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_LOCATE_ONLY,
                                       &rep, cor_ws.data(), cor_wsb) == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 1u && rep.num_erasures == 2u && rep.flags_out == 0u && idx_buf[0] == 0u);
            CHECK(std::memcmp(orig_s.data(), snap_orig_cor.data(), K * S) == 0);
            orig_s.data()[17] ^= 0x55u;
            CHECK(std::memcmp(orig_s.data(), snap_orig.data(), K * S) == 0);
        }

        // Step 7: Workspace checks on DIRECT 4+4 (0B stack-resident verify -> (NULL,0) succeeds,
        //         misaligned non-NULL ws -> BAD_ALIGNMENT; correct WS-1, NULL, 1B-misaligned)
        CHECK(cheetah_plan_verify(plan, S, c_orig.data(), c_rec.data(), nullptr, 0u) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_verify(plan, S, c_orig.data(), c_rec.data(), ver_ws.data() + 1u, 64u) ==
              CHEETAH_BAD_ALIGNMENT);

        reset_idx();
        CheetahErrorReport rep = make_sentinel_report(idx_buf, 4u);
        CHECK(cheetah_plan_locate(plan, S, c_orig.data(), c_rec.data(), &rep, cor_ws.data(), cor_wsb - 1u) ==
              CHEETAH_WORKSPACE_TOO_SMALL);
        check_report_untouched(rep, idx_buf, 4u);
        CHECK(cheetah_plan_locate(plan, S, c_orig.data(), c_rec.data(), &rep, nullptr, 0u) ==
              CHEETAH_INVALID_ARGUMENT);
        check_report_untouched(rep, idx_buf, 4u);
        CHECK(cheetah_plan_locate(plan, S, c_orig.data(), c_rec.data(), &rep, cor_ws.data() + 1u, cor_wsb) ==
              CHEETAH_BAD_ALIGNMENT);
        check_report_untouched(rep, idx_buf, 4u);

        // Positive-capacity & zero-capacity truncation + sentinel preservation + repeated 0-alloc!
        {
            orig_s.data()[1u * S + 5u] ^= 0x3Cu;
            rec_s.data()[2u * S + 41u] ^= 0xC3u;
            // (a) max_locations = 0 (error_indices = nullptr) -> SUCCESS, num_errors=2, TRUNCATED
            CheetahErrorReport rep0 = make_sentinel_report(nullptr, 0u);
            {
                ScopedZeroAllocCheck guard("truncate_zero_cap");
                CHECK(cheetah_plan_locate(plan, S, c_orig.data(), c_rec.data(), &rep0, cor_ws.data(), cor_wsb) ==
                      CHEETAH_SUCCESS);
            }
            CHECK(rep0.num_errors == 2u && rep0.num_erasures == 0u && rep0.flags_out == CHEETAH_REPORT_TRUNCATED);
            // (b) max_locations = 1 -> SUCCESS, num_errors=2, TRUNCATED, idx[0]==1, idx[1..3] sentinel untouched!
            reset_idx();
            CheetahErrorReport rep1 = make_sentinel_report(idx_buf, 1u);
            {
                ScopedZeroAllocCheck guard("truncate_one_cap");
                CHECK(cheetah_plan_locate(plan, S, c_orig.data(), c_rec.data(), &rep1, cor_ws.data(), cor_wsb) ==
                      CHEETAH_SUCCESS);
            }
            CHECK(rep1.num_errors == 2u && rep1.num_erasures == 0u && rep1.flags_out == CHEETAH_REPORT_TRUNCATED);
            CHECK(idx_buf[0] == 1u && idx_buf[1] == kRepSentIdx && idx_buf[2] == kRepSentIdx);
            orig_s.data()[1u * S + 5u] ^= 0x3Cu;
            rec_s.data()[2u * S + 41u] ^= 0xC3u;
        }

        cheetah_plan_destroy(plan);
    }

    // Step 7: Non-zero verify workspace checks (exact WS, WS-1, NULL, 1B-misaligned) on Regime 1 200+50 & PhiLCH16 256+64!
    struct VerWsCase { CheetahEngine eng; uint32_t K; uint32_t R; };
    for (const VerWsCase& vc : std::array<VerWsCase, 2>{
             VerWsCase{CHEETAH_ENGINE_GF256_LCH, 200u, 50u},
             VerWsCase{CHEETAH_ENGINE_TOWER_LCH, 256u, 64u}}) {
        const CheetahEngine eng = vc.eng;
        const uint32_t K = vc.K;
        const uint32_t R = vc.R;
        const size_t S = 128u;
        CheetahOptions opts = cheetah_options_default();
        opts.engine = eng;
        CheetahPlan* plan = nullptr;
        CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t ver_wsb = cheetah_plan_verify_workspace_bytes(plan, S);
        CHECK(ver_wsb > 0u);
        cheetah::AlignedBuffer enc_ws(enc_wsb), ver_ws(ver_wsb + 64u);
        cheetah::AlignedBuffer orig_s(K * S), rec_s(R * S);
        std::vector<const void*> co(K), cr(R);
        std::vector<void*> mr(R);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(orig_s.data() + i * S, S, 0x7700u + K + i);
            co[i] = orig_s.data() + i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) { mr[r] = rec_s.data() + r * S; cr[r] = mr[r]; }
        CHECK(cheetah_plan_encode(plan, S, co.data(), mr.data(), enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_verify(plan, S, co.data(), cr.data(), ver_ws.data(), ver_wsb) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_verify(plan, S, co.data(), cr.data(), ver_ws.data(), ver_wsb - 1u) ==
              CHEETAH_WORKSPACE_TOO_SMALL);
        CHECK(cheetah_plan_verify(plan, S, co.data(), cr.data(), nullptr, 0u) == CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_verify(plan, S, co.data(), cr.data(), ver_ws.data() + 1u, ver_wsb) ==
              CHEETAH_BAD_ALIGNMENT);
        cheetah_plan_destroy(plan);
    }

    // Step 7: Valid 0-byte XOR verify codecs (R == 1 LCH) MUST accept (NULL, 0) cleanly!
    for (auto pair : std::vector<std::pair<CheetahEngine, uint32_t>>{
             {CHEETAH_ENGINE_GF256_LCH, 10u},
             {CHEETAH_ENGINE_TOWER_LCH, 300u}}) {
        const CheetahEngine eng = pair.first;
        const uint32_t K = pair.second;
        const size_t S = 128u;
        CheetahOptions opts = cheetah_options_default();
        opts.engine = eng;
        CheetahPlan* plan = nullptr;
        CHECK(cheetah_plan_create(K, 1u, S, &opts, &plan) == CHEETAH_SUCCESS);
        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t ver_wsb = cheetah_plan_verify_workspace_bytes(plan, S);
        cheetah::AlignedBuffer enc_ws(enc_wsb), orig_s(K * S), rec_s(S);
        std::vector<const void*> co(K);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(orig_s.data() + i * S, S, 0x9100u + K + i);
            co[i] = orig_s.data() + i * S;
        }
        void* rp[1] = {rec_s.data()};
        const void* crp[1] = {rec_s.data()};
        CHECK(cheetah_plan_encode(plan, S, co.data(), rp, enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);
        if (ver_wsb == 0u) {
            CHECK(cheetah_plan_verify(plan, S, co.data(), crp, nullptr, 0u) == CHEETAH_SUCCESS);
            rec_s.data()[127] ^= 0x01u;
            CHECK(cheetah_plan_verify(plan, S, co.data(), crp, nullptr, 0u) == CHEETAH_DATA_CORRUPTED);
        } else {
            cheetah::AlignedBuffer ver_ws(ver_wsb);
            CHECK(cheetah_plan_verify(plan, S, co.data(), crp, ver_ws.data(), ver_wsb) == CHEETAH_SUCCESS);
            rec_s.data()[127] ^= 0x01u;
            CHECK(cheetah_plan_verify(plan, S, co.data(), crp, ver_ws.data(), ver_wsb) == CHEETAH_DATA_CORRUPTED);
        }
        cheetah_plan_destroy(plan);
    }

    std::printf("[PASS] Shard-EC 7-step ABI, precedence, sentinels & 0-mutation preflight\n");
}

void run_shard_ec_case(uint32_t K,
                       uint32_t R,
                       size_t S,
                       CheetahEngine engine,
                       CheetahCpuIsa isa,
                       uint32_t threads,
                       const std::vector<uint32_t>& err_d,
                       const std::vector<uint32_t>& err_p,
                       const std::vector<uint32_t>& erase_d,
                       const std::vector<uint32_t>& erase_p,
                       bool check_zero_alloc,
                       bool test_zero_erased = false,
                       uint32_t seed_base = 0x5EC00u) {
    cheetah::Options opts{};
    opts.engine = engine;
    opts.cpu_isa = isa;
    opts.num_threads = threads;
    cheetah::Codec codec;
    CHECK(cheetah::Codec::create(K, R, S, opts, codec) == CHEETAH_SUCCESS);

    cheetah::Workspace enc_ws = codec.make_workspace(S);
    cheetah::Workspace ver_ws = codec.make_verify_workspace(S);
    cheetah::Workspace cor_ws = codec.make_correct_workspace(S);
    CHECK(cor_ws.size() > 0u);

    cheetah::AlignedBuffer gt_orig(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer gt_rec(static_cast<size_t>(R) * S);
    cheetah::AlignedBuffer work_orig(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer work_rec(static_cast<size_t>(R) * S);
    cheetah::AlignedBuffer out_orig(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer out_rec(static_cast<size_t>(R) * S);

    std::vector<uint8_t> is_erase_d(K, 0u), is_erase_p(R, 0u);
    for (uint32_t d : erase_d) is_erase_d[d] = 1u;
    for (uint32_t p : erase_p) is_erase_p[p] = 1u;

    std::vector<const uint8_t*> gt_op(K);
    std::vector<uint8_t*> gt_rp(R);
    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* ptr = gt_orig.data() + static_cast<size_t>(i) * S;
        if (test_zero_erased) {
            std::memset(ptr, 0, S);  // All-zero codeword => Syn == 0 even with erasures!
        } else {
            fill_deterministic(ptr, S, seed_base + K * 131u + R * 17u + i);
        }
        gt_op[i] = ptr;
    }
    for (uint32_t r = 0u; r < R; ++r) gt_rp[r] = gt_rec.data() + static_cast<size_t>(r) * S;

    CHECK(codec.encode(S, gt_op, gt_rp, enc_ws) == CHEETAH_SUCCESS);

    // 1. Verify clean stripe (0 hot-path allocs on first call + repeated call!)
    std::vector<const uint8_t*> gt_crp(R);
    for (uint32_t r = 0u; r < R; ++r) gt_crp[r] = gt_rp[r];
    if (ver_ws.size() > 0u) std::memset(ver_ws.data(), 0xDE, ver_ws.size());
    if (check_zero_alloc) {
        ScopedZeroAllocCheck guard("shard_ec_verify_clean");
        CHECK(codec.verify(S, gt_op, gt_crp, ver_ws) == CHEETAH_SUCCESS);
    } else {
        CHECK(codec.verify(S, gt_op, gt_crp, ver_ws) == CHEETAH_SUCCESS);
    }

    // 2. Copy to working buffers and inject corruptions + erasures
    std::memcpy(work_orig.data(), gt_orig.data(), static_cast<size_t>(K) * S);
    std::memcpy(work_rec.data(), gt_rec.data(), static_cast<size_t>(R) * S);
    std::memset(out_orig.data(), 0xA5, static_cast<size_t>(K) * S);
    std::memset(out_rec.data(), 0x5A, static_cast<size_t>(R) * S);

    std::vector<uint32_t> expected_errs;
    for (size_t idx = 0u; idx < err_d.size(); ++idx) {
        const uint32_t d = err_d[idx];
        const size_t off = (idx == 0u) ? 0u : ((idx == err_d.size() - 1u) ? (S - 1u) : ((idx * 37u + 5u) % S));
        work_orig.data()[static_cast<size_t>(d) * S + off] ^= static_cast<uint8_t>(0x13u + (idx * 29u) % 200u);
        expected_errs.push_back(d);
    }
    for (size_t idx = 0u; idx < err_p.size(); ++idx) {
        const uint32_t p = err_p[idx];
        const size_t off = (idx == 0u) ? (S - 1u) : ((idx * 53u + 11u) % S);
        work_rec.data()[static_cast<size_t>(p) * S + off] ^= static_cast<uint8_t>(0x47u + (idx * 31u) % 180u);
        expected_errs.push_back(K + p);
    }
    std::sort(expected_errs.begin(), expected_errs.end());

    // Intact verify sees corruption whenever err_d or err_p is non-empty!
    if (!expected_errs.empty()) {
        std::vector<const uint8_t*> wc_op(K), wc_rp(R);
        for (uint32_t i = 0u; i < K; ++i) wc_op[i] = work_orig.data() + static_cast<size_t>(i) * S;
        for (uint32_t r = 0u; r < R; ++r) wc_rp[r] = work_rec.data() + static_cast<size_t>(r) * S;
        CHECK(codec.verify(S, wc_op, wc_rp, ver_ws) == CHEETAH_DATA_CORRUPTED);
    }

    std::vector<const uint8_t*> loc_op(K), loc_rp(R);
    std::vector<uint8_t*> cor_op(K), cor_rp(R), rec_op(K), rec_rp(R);
    for (uint32_t i = 0u; i < K; ++i) {
        loc_op[i] = is_erase_d[i] ? nullptr : (work_orig.data() + static_cast<size_t>(i) * S);
        cor_op[i] = is_erase_d[i] ? nullptr : (work_orig.data() + static_cast<size_t>(i) * S);
        rec_op[i] = out_orig.data() + static_cast<size_t>(i) * S;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        loc_rp[r] = is_erase_p[r] ? nullptr : (work_rec.data() + static_cast<size_t>(r) * S);
        cor_rp[r] = is_erase_p[r] ? nullptr : (work_rec.data() + static_cast<size_t>(r) * S);
        rec_rp[r] = out_rec.data() + static_cast<size_t>(r) * S;
    }

    // 3. Locate (read-only, 0 hot-path allocs, 0 mutations!)
    std::vector<uint8_t> snap_wo(work_orig.data(), work_orig.data() + static_cast<size_t>(K) * S);
    std::vector<uint8_t> snap_wr(work_rec.data(), work_rec.data() + static_cast<size_t>(R) * S);
    std::vector<uint32_t> found_idx(expected_errs.size() + 2u, kRepSentIdx);
    CheetahErrorReport rep = make_sentinel_report(found_idx.data(), static_cast<uint32_t>(found_idx.size()));
    std::memset(cor_ws.data(), 0xDE, cor_ws.size());
    if (check_zero_alloc) {
        ScopedZeroAllocCheck guard("shard_ec_locate");
        CHECK(codec.locate(S, loc_op, loc_rp, &rep, cor_ws) == CHEETAH_SUCCESS);
    } else {
        CHECK(codec.locate(S, loc_op, loc_rp, &rep, cor_ws) == CHEETAH_SUCCESS);
    }
    CHECK(rep.num_errors == static_cast<uint32_t>(expected_errs.size()));
    CHECK(rep.num_erasures == static_cast<uint32_t>(erase_d.size() + erase_p.size()));
    CHECK(rep.flags_out == 0u);
    for (size_t i = 0u; i < expected_errs.size(); ++i) CHECK(found_idx[i] == expected_errs[i]);
    CHECK(found_idx[expected_errs.size()] == kRepSentIdx);
    CHECK(std::memcmp(work_orig.data(), snap_wo.data(), static_cast<size_t>(K) * S) == 0);
    CHECK(std::memcmp(work_rec.data(), snap_wr.data(), static_cast<size_t>(R) * S) == 0);

    // 4. Correct DATA_ONLY via const-recovery C++20 overload (parities strictly untouched!)
    {
        cheetah::AlignedBuffer d_only_o(static_cast<size_t>(K) * S);
        cheetah::AlignedBuffer d_only_out(static_cast<size_t>(K) * S);
        std::memcpy(d_only_o.data(), work_orig.data(), static_cast<size_t>(K) * S);
        std::memset(d_only_out.data(), 0xA5, static_cast<size_t>(K) * S);
        std::vector<uint8_t*> do_op(K), do_out(K);
        for (uint32_t i = 0u; i < K; ++i) {
            do_op[i] = is_erase_d[i] ? nullptr : (d_only_o.data() + static_cast<size_t>(i) * S);
            do_out[i] = d_only_out.data() + static_cast<size_t>(i) * S;
        }
        std::fill(found_idx.begin(), found_idx.end(), kRepSentIdx);
        rep = make_sentinel_report(found_idx.data(), static_cast<uint32_t>(found_idx.size()));
        std::memset(cor_ws.data(), 0xCC, cor_ws.size());
        if (check_zero_alloc) {
            ScopedZeroAllocCheck guard("shard_ec_correct_data_only");
            CHECK(codec.correct(S, do_op, loc_rp, do_out, &rep, cor_ws) == CHEETAH_SUCCESS);
        } else {
            CHECK(codec.correct(S, do_op, loc_rp, do_out, &rep, cor_ws) == CHEETAH_SUCCESS);
        }
        CHECK(rep.num_errors == static_cast<uint32_t>(expected_errs.size()));
        CHECK(std::memcmp(work_rec.data(), snap_wr.data(), static_cast<size_t>(R) * S) == 0);
        for (uint32_t i = 0u; i < K; ++i) {
            const uint8_t* got = is_erase_d[i] ? do_out[i] : do_op[i];
            CHECK(std::memcmp(got, gt_op[i], S) == 0);
        }
    }

    // 5. Correct ALL (first call + repeated call zero-alloc!)
    std::fill(found_idx.begin(), found_idx.end(), kRepSentIdx);
    rep = make_sentinel_report(found_idx.data(), static_cast<uint32_t>(found_idx.size()));
    std::memset(cor_ws.data(), 0xBB, cor_ws.size());
    if (check_zero_alloc) {
        ScopedZeroAllocCheck guard("shard_ec_correct_all");
        CHECK(codec.correct(S, cor_op, cor_rp, rec_op, rec_rp, CHEETAH_CORRECT_ALL, &rep, cor_ws) == CHEETAH_SUCCESS);
    } else {
        CHECK(codec.correct(S, cor_op, cor_rp, rec_op, rec_rp, CHEETAH_CORRECT_ALL, &rep, cor_ws) == CHEETAH_SUCCESS);
    }
    CHECK(rep.num_errors == static_cast<uint32_t>(expected_errs.size()));
    CHECK(rep.num_erasures == static_cast<uint32_t>(erase_d.size() + erase_p.size()));
    for (size_t i = 0u; i < expected_errs.size(); ++i) CHECK(found_idx[i] == expected_errs[i]);
    for (uint32_t i = 0u; i < K; ++i) {
        const uint8_t* got = is_erase_d[i] ? rec_op[i] : cor_op[i];
        CHECK(std::memcmp(got, gt_op[i], S) == 0);
    }
    for (uint32_t r = 0u; r < R; ++r) {
        const uint8_t* got = is_erase_p[r] ? rec_rp[r] : cor_rp[r];
        CHECK(std::memcmp(got, gt_rp[r], S) == 0);
    }
}

void test_shard_ec_regimes_modes_and_isa() {
    // 1. Core AUTO & forced regimes across §7.1 (GF8 Direct/LCH, GF16 Direct/Tower, GF32 PhiLCH32)
    run_shard_ec_case(10u, 1u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {}, {}, {3u}, {}, true);
    run_shard_ec_case(10u, 1u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {}, {}, {3u}, {}, true, true);
    run_shard_ec_case(10u, 2u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {7u}, {}, {}, {}, true);
    run_shard_ec_case(10u, 2u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {}, {1u}, {}, {}, true);
    run_shard_ec_case(10u, 2u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {}, {}, {0u}, {1u}, true);
    run_shard_ec_case(10u, 4u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {0u, 9u}, {}, {}, {}, true);
    run_shard_ec_case(10u, 4u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {4u}, {}, {1u}, {3u}, true);
    run_shard_ec_case(10u, 4u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {}, {}, {2u, 7u}, {0u, 3u}, true, true);
    run_shard_ec_case(60u, 4u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {32u}, {2u}, {}, {}, true);
    run_shard_ec_case(4u, 12u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {0u, 3u}, {1u, 11u}, {2u}, {5u, 8u}, true);

    // Direct GF16: 300+1, 300+2, 4094+2 (Möbius), forced 180+140!
    run_shard_ec_case(300u, 1u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {}, {}, {123u}, {}, true);
    run_shard_ec_case(300u, 2u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {255u}, {}, {}, {}, true);
    run_shard_ec_case(300u, 2u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {}, {0u}, {}, {}, true);
    run_shard_ec_case(4094u, 2u, 128u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {4093u}, {}, {}, {}, true);
    run_shard_ec_case(180u, 140u, 128u, CHEETAH_ENGINE_DIRECT, CHEETAH_ISA_AUTO, 1u,
                      {0u, 17u, 64u, 129u, 179u}, {0u, 70u, 139u}, {3u, 50u}, {10u, 90u}, true);

    // Regime 1 GF(2^8) LCH: HR None (192+64), HR Spillover (200+50), HR MiniLCH (170+85),
    // LR None (16+64, 17+239), LR Spillover no-clean-block (50+200!), LR MiniLCH (85+170)
    run_shard_ec_case(192u, 64u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u,
                      {0u, 63u, 64u, 128u, 191u}, {0u, 31u, 63u}, {1u, 100u}, {5u, 60u}, true);
    run_shard_ec_case(200u, 50u, 512u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u,
                      {0u, 1u, 2u, 3u, 10u, 50u, 64u, 100u, 127u, 128u, 150u, 192u, 193u, 194u, 195u, 196u, 197u, 198u, 199u},
                      {0u, 49u}, {5u, 65u, 130u}, {10u, 25u, 40u}, true);  // m_D=22 > 16 -> Path B Alg 5!
    run_shard_ec_case(200u, 50u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {}, {}, {0u, 199u}, {0u, 49u}, true, true);
    run_shard_ec_case(170u, 85u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u,
                      {0u, 64u, 128u, 169u}, {0u, 42u, 84u}, {10u, 160u}, {20u, 60u}, true);
    run_shard_ec_case(16u, 64u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u,
                      {0u, 7u, 15u}, {0u, 16u, 32u, 48u, 63u}, {3u, 11u}, {1u, 17u, 33u, 49u}, true);
    {
        // 17+239: full 17 data + 222 parity erasures (s = R = 239) AND mixed errors+erasures (Path C!)
        std::vector<uint32_t> ed17(17u), ep222(222u);
        std::iota(ed17.begin(), ed17.end(), 0u);
        std::iota(ep222.begin(), ep222.end(), 0u);
        run_shard_ec_case(17u, 239u, 512u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {}, {}, ed17, ep222, true);
        std::vector<uint32_t> ep_mix;
        for (uint32_t r = 0u; r < 180u; ++r) ep_mix.push_back(r);
        run_shard_ec_case(17u, 239u, 512u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u,
                          {0u, 3u, 8u, 16u}, {180u, 200u, 220u, 238u},
                          {1u, 2u, 4u, 5u, 6u, 7u, 9u, 10u, 11u, 12u, 13u, 14u, 15u}, ep_mix, true);
    }
    // 50+200 permanent no-clean-block LR spillover fixture (1 dirty parity in EVERY bulk block + dirty spillover r=192!)
    run_shard_ec_case(50u, 200u, 512u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u,
                      {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 49u},
                      {0u, 64u, 128u, 192u, 199u},  // hits ALL 3 bulk blocks AND Block-0 spillover r=192!
                      {20u, 30u}, {1u, 65u, 129u, 193u}, true);
    run_shard_ec_case(85u, 170u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u,
                      {0u, 42u, 84u}, {0u, 64u, 128u, 169u}, {10u, 70u}, {20u, 160u}, true);

    // PhiLCH16: HR (256+64) & LR (64+256)
    run_shard_ec_case(256u, 64u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u,
                      {0u, 127u, 128u, 255u}, {0u, 31u, 63u}, {5u, 200u}, {10u, 50u}, true);
    run_shard_ec_case(64u, 256u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u,
                      {0u, 31u, 63u}, {0u, 64u, 128u, 192u, 255u}, {10u, 50u}, {1u, 65u, 129u, 193u}, true);

    // PhiLCH32: 4+65533 at S = 64, 128, 192 (128B full packet + 64B tail!)
    for (size_t s32 : {size_t(64u), size_t(128u), size_t(192u)}) {
        run_shard_ec_case(4u, 65533u, s32, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 2u,
                          {0u, 3u}, {0u, 32766u, 65532u}, {1u}, {100u, 65531u}, !test_under_sanitizer());
    }

    // 2. Bounded-Distance Outside-Radius Exact Counterexamples on 1+2 (repetition code (x, x, x))
    {
        const size_t S = 64u;
        cheetah::Codec c12(1u, 2u, S);
        cheetah::Workspace cor_ws = c12.make_correct_workspace(S);
        cheetah::AlignedBuffer d0(S), p0(S), p1(S), od0(S), op0(S), op1(S);
        std::memset(d0.data(), 0x01, S);
        std::memset(p0.data(), 0x01, S);
        std::memset(p1.data(), 0x00, S);
        std::memset(op1.data(), 0xEE, S);

        // (1, 1, erased): distance 0 from codeword (1, 1, 1) -> SUCCESS, recovers 1, num_errors=0, num_erasures=1
        void* mo[1] = {d0.data()};
        void* mr[2] = {p0.data(), nullptr};
        void* oo[1] = {od0.data()};
        void* orp[2] = {op0.data(), op1.data()};
        uint32_t idx[2] = {kRepSentIdx, kRepSentIdx};
        CheetahErrorReport rep = make_sentinel_report(idx, 2u);
        CHECK(cheetah_plan_correct(c12.handle(), S, mo, mr, oo, orp, CHEETAH_CORRECT_ALL,
                                   &rep, cor_ws.data(), cor_ws.size()) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 0u && rep.num_erasures == 1u && rep.flags_out == 0u);
        CHECK(op1.data()[0] == 0x01u && op1.data()[63] == 0x01u);

        // (1, 1, 0): distance 1 from codeword (1, 1, 1) -> SUCCESS, error_indices=[2], repairs p1 -> 1!
        mr[1] = p1.data();
        rep = make_sentinel_report(idx, 2u);
        CHECK(cheetah_plan_correct(c12.handle(), S, mo, mr, oo, orp, CHEETAH_CORRECT_ALL,
                                   &rep, cor_ws.data(), cor_ws.size()) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 1u && rep.num_erasures == 0u && idx[0] == 2u);
        CHECK(p1.data()[0] == 0x01u && p1.data()[63] == 0x01u);
    }

    // 3. s == R - 1 (single surviving error rejected) & Over-Radius Atomicity (0 bytes mutated!)
    for (auto shape : std::vector<std::pair<uint32_t, uint32_t>>{
             {10u, 1u}, {10u, 2u}, {300u, 2u}, {10u, 4u}, {200u, 50u}, {50u, 200u}}) {
        const uint32_t K = shape.first, R = shape.second;
        const size_t S = 256u;
        cheetah::Codec codec(K, R, S);
        cheetah::Workspace enc_ws = codec.make_workspace(S);
        cheetah::Workspace cor_ws = codec.make_correct_workspace(S);
        cheetah::AlignedBuffer os(K * S), rs(R * S), od(K * S), op(R * S);
        std::vector<const uint8_t*> cop(K);
        std::vector<uint8_t*> mrp(R);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(os.data() + i * S, S, 0xBAD00u + K + i);
            cop[i] = os.data() + i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) mrp[r] = rs.data() + r * S;
        CHECK(codec.encode(S, cop, mrp, enc_ws) == CHEETAH_SUCCESS);

        // (a) s = R - 1 erasures + 1 surviving error -> MUST return UNCORRECTABLE with 0 mutations!
        {
            cheetah::AlignedBuffer wo(K * S), wr(R * S);
            std::memcpy(wo.data(), os.data(), K * S);
            std::memcpy(wr.data(), rs.data(), R * S);
            wo.data()[0] ^= 0x7Fu;  // 1 error on surviving data shard 0
            std::vector<uint8_t> snap_o(wo.data(), wo.data() + K * S);
            std::vector<uint8_t> snap_r(wr.data(), wr.data() + R * S);
            std::memset(od.data(), 0x5A, K * S);
            std::memset(op.data(), 0xA5, R * S);
            std::vector<uint8_t*> mop(K), mr2(R), oop(K), or2(R);
            for (uint32_t i = 0u; i < K; ++i) {
                mop[i] = wo.data() + i * S;
                oop[i] = od.data() + i * S;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                mr2[r] = (r + 1u < R) ? nullptr : (wr.data() + r * S);  // R - 1 erased parities
                or2[r] = op.data() + r * S;
            }
            uint32_t idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
            CheetahErrorReport rep = make_sentinel_report(idx, 4u);
            CHECK(codec.correct(S, mop, mr2, oop, or2, CHEETAH_CORRECT_ALL, &rep, cor_ws) == CHEETAH_UNCORRECTABLE);
            CHECK(rep.num_errors == 0u && rep.num_erasures == R - 1u && rep.flags_out == 0u);
            for (uint32_t v : idx) CHECK(v == kRepSentIdx);
            CHECK(std::memcmp(wo.data(), snap_o.data(), K * S) == 0);
            CHECK(std::memcmp(wr.data(), snap_r.data(), R * S) == 0);
            for (size_t b = 0u; b < R * S; ++b) CHECK(op.data()[b] == 0xA5u);
        }

        // (b) 2e > R (corrupt R/2 + 2 full shards with independent random bytes) -> UNCORRECTABLE, 0 mutations!
        {
            cheetah::AlignedBuffer wo(K * S), wr(R * S);
            std::memcpy(wo.data(), os.data(), K * S);
            std::memcpy(wr.data(), rs.data(), R * S);
            const uint32_t over_e = std::min<uint32_t>(K + R, R / 2u + 2u);
            for (uint32_t e = 0u; e < over_e; ++e) {
                uint8_t* dst = (e < K) ? (wo.data() + e * S) : (wr.data() + (e - K) * S);
                for (size_t b = 0u; b < S; ++b) dst[b] ^= static_cast<uint8_t>((e * 73u + b * 19u + 1u) & 0xFFu);
            }
            std::vector<uint8_t> snap_o(wo.data(), wo.data() + K * S);
            std::vector<uint8_t> snap_r(wr.data(), wr.data() + R * S);
            std::vector<uint8_t*> mop(K), mr2(R), oop(K), or2(R);
            for (uint32_t i = 0u; i < K; ++i) { mop[i] = wo.data() + i * S; oop[i] = od.data() + i * S; }
            for (uint32_t r = 0u; r < R; ++r) { mr2[r] = wr.data() + r * S; or2[r] = op.data() + r * S; }
            uint32_t idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
            CheetahErrorReport rep = make_sentinel_report(idx, 4u);
            CHECK(codec.correct(S, mop, mr2, oop, or2, CHEETAH_CORRECT_ALL, &rep, cor_ws) == CHEETAH_UNCORRECTABLE);
            CHECK(rep.num_errors == 0u && rep.num_erasures == 0u && rep.flags_out == 0u);
            for (uint32_t v : idx) CHECK(v == kRepSentIdx);
            CHECK(std::memcmp(wo.data(), snap_o.data(), K * S) == 0);
            CHECK(std::memcmp(wr.data(), snap_r.data(), R * S) == 0);
        }
    }

    // 4. Hardware mprotect(PROT_READ) enforcement on DATA_ONLY parities & LOCATE_ONLY all shards!
#if defined(__unix__) || defined(__APPLE__)
    {
        const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        auto round_pg = [&](size_t n) { return ((n + ps - 1u) / ps) * ps; };
        for (auto sc : std::vector<std::pair<uint32_t, uint32_t>>{{10u, 4u}, {200u, 50u}, {50u, 200u}}) {
            const uint32_t K = sc.first, R = sc.second;
            const size_t S = 256u;
            const size_t ob = round_pg(static_cast<size_t>(K) * S);
            const size_t rb = round_pg(static_cast<size_t>(R) * S);
            void* omem = mmap(nullptr, ob, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            void* rmem = mmap(nullptr, rb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            CHECK(omem != MAP_FAILED && rmem != MAP_FAILED);
            uint8_t* op_base = static_cast<uint8_t*>(omem);
            uint8_t* rp_base = static_cast<uint8_t*>(rmem);
            cheetah::AlignedBuffer gt(static_cast<size_t>(K) * S), out_d(static_cast<size_t>(K) * S);
            std::vector<const void*> cop(K), crp(R);
            std::vector<void*> mop(K), mrp(R), oop(K);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_deterministic(op_base + i * S, S, 0x9090u + K + i);
                cop[i] = mop[i] = op_base + i * S;
                oop[i] = out_d.data() + i * S;
            }
            std::memcpy(gt.data(), op_base, static_cast<size_t>(K) * S);
            for (uint32_t r = 0u; r < R; ++r) crp[r] = mrp[r] = rp_base + r * S;

            cheetah::Codec codec(K, R, S);
            cheetah::Workspace ews = codec.make_workspace(S);
            cheetah::Workspace cws = codec.make_correct_workspace(S);
            CHECK(cheetah_plan_encode(codec.handle(), S, cop.data(), mrp.data(), ews.data(), ews.size()) ==
                  CHEETAH_SUCCESS);

            // Corrupt data[0] & data[K-1], then lock parity pages strictly PROT_READ!
            op_base[19] ^= 0x33u;
            op_base[(K - 1u) * S + 200u] ^= 0x77u;
            CHECK(mprotect(rmem, rb, PROT_READ) == 0);

            // LOCATE_ONLY with BOTH orig & rec PROT_READ!
            CHECK(mprotect(omem, ob, PROT_READ) == 0);
            uint32_t loc_idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
            CheetahErrorReport rep = make_sentinel_report(loc_idx, 4u);
            CHECK(cheetah_plan_locate(codec.handle(), S, cop.data(), crp.data(), &rep, cws.data(), cws.size()) ==
                  CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 2u && loc_idx[0] == 0u && loc_idx[1] == K - 1u);

            // DATA_ONLY with orig RW and parities strictly PROT_READ -> repairs data, NEVER touches parity!
            CHECK(mprotect(omem, ob, PROT_READ | PROT_WRITE) == 0);
            rep = make_sentinel_report(loc_idx, 4u);
            CHECK(cheetah_plan_correct(codec.handle(), S, mop.data(), mrp.data(), oop.data(), nullptr,
                                       CHEETAH_CORRECT_DATA_ONLY, &rep, cws.data(), cws.size()) == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 2u && std::memcmp(op_base, gt.data(), static_cast<size_t>(K) * S) == 0);

            munmap(omem, ob);
            munmap(rmem, rb);
        }
    }
#endif

    // 5. Mode 2 (Bounded-Tiled, S > b_tile_cap(R)): disjoint-tile union, zero-fill & late-tile atomic abort!
    {
        const uint32_t K = 50u, R = 200u;
        const size_t S = 384u * 1024u;  // > b_tile_cap(200) = 335,488 B -> 2 Mode-2 super-tiles!
        cheetah::Codec codec(K, R, S);
        cheetah::Workspace ews = codec.make_workspace(S);
        cheetah::Workspace cws = codec.make_correct_workspace(S);
        cheetah::AlignedBuffer gt_o(K * S), gt_r(R * S), wo(K * S), wr(R * S), oo(K * S), op(R * S);
        std::vector<const uint8_t*> gop(K);
        std::vector<uint8_t*> grp(R);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(gt_o.data() + i * S, S, 0x2002u + i);
            gop[i] = gt_o.data() + i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) grp[r] = gt_r.data() + r * S;
        CHECK(codec.encode(S, gop, grp, ews) == CHEETAH_SUCCESS);

        // (a) Disjoint-tile corruption: shard 3 corrupted ONLY in tile 0 (off 64), shard 49 ONLY in tile 1 (off S-1)!
        std::memcpy(wo.data(), gt_o.data(), K * S);
        std::memcpy(wr.data(), gt_r.data(), R * S);
        wo.data()[3u * S + 64u] ^= 0x5Au;
        wo.data()[49u * S + (S - 1u)] ^= 0xA5u;
        std::vector<uint8_t*> mop(K), mrp(R), oop(K), orp(R);
        for (uint32_t i = 0u; i < K; ++i) { mop[i] = wo.data() + i * S; oop[i] = oo.data() + i * S; }
        for (uint32_t r = 0u; r < R; ++r) { mrp[r] = wr.data() + r * S; orp[r] = op.data() + r * S; }
        uint32_t idx[8];
        for (uint32_t& v : idx) v = kRepSentIdx;
        CheetahErrorReport rep = make_sentinel_report(idx, 8u);
        CHECK(codec.correct(S, mop, mrp, oop, orp, CHEETAH_CORRECT_ALL, &rep, cws) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 2u && idx[0] == 3u && idx[1] == 49u);
        CHECK(std::memcmp(wo.data(), gt_o.data(), K * S) == 0);
        CHECK(std::memcmp(wr.data(), gt_r.data(), R * S) == 0);

        // (b) Late-tile over-radius atomicity: tile 0 has 60 errors (<= 100), tile 1 adds 50 new errors (110 > 100)!
        //     MUST abort with UNCORRECTABLE leaving tile 0 AND tile 1 100% untouched!
        for (uint32_t e = 0u; e < 60u; ++e) {
            if (e < K) wo.data()[e * S + 17u] ^= static_cast<uint8_t>(0x11u + e);
            else       wr.data()[(e - K) * S + 17u] ^= static_cast<uint8_t>(0x11u + e);
        }
        for (uint32_t e = 60u; e < 110u; ++e) {
            wr.data()[(e - K) * S + (S - 17u)] ^= static_cast<uint8_t>(0x21u + e);
        }
        const uint64_t h_o_before = fnv1a_64(wo.data(), K * S);
        const uint64_t h_r_before = fnv1a_64(wr.data(), R * S);
        rep = make_sentinel_report(idx, 8u);
        CHECK(codec.correct(S, mop, mrp, oop, orp, CHEETAH_CORRECT_ALL, &rep, cws) == CHEETAH_UNCORRECTABLE);
        CHECK(rep.num_errors == 0u && rep.num_erasures == 0u);
        CHECK(fnv1a_64(wo.data(), K * S) == h_o_before);
        CHECK(fnv1a_64(wr.data(), R * S) == h_r_before);
    }

    // Native Mode 2 on R=1, R=2, 4+4 (Release with >= 4 GiB RAM so sanitizers stay fast!)
    if (!test_under_sanitizer() && detect_available_ram_bytes() >= (4ULL * 1024ULL * 1024ULL * 1024ULL)) {
        // R = 1 Mode 2: S = 64 MiB + 64 B -> 1 erasure
        run_shard_ec_case(2u, 1u, 64u * 1024u * 1024u + 64u, CHEETAH_ENGINE_DIRECT, CHEETAH_ISA_AUTO, 2u,
                          {}, {}, {1u}, {}, true);
        // R = 2 Mode 2: S = 32 MiB + 64 B -> 1 error in tile 1
        run_shard_ec_case(2u, 2u, 32u * 1024u * 1024u + 64u, CHEETAH_ENGINE_DIRECT, CHEETAH_ISA_AUTO, 2u,
                          {0u}, {}, {}, {}, true);
        // R = 4 Mode 2: S = 16 MiB + 64 B -> 2 errors across tile 0 & tile 1
        run_shard_ec_case(4u, 4u, 16u * 1024u * 1024u + 64u, CHEETAH_ENGINE_DIRECT, CHEETAH_ISA_AUTO, 2u,
                          {0u, 3u}, {}, {}, {}, true);
    }

    // 6. Concurrent shared-plan verify + locate + correct (TSan!) & 1T == 4T determinism
    {
        const uint32_t K = 200u, R = 50u;
        const size_t S = 256u;
        cheetah::Options opts{};
        opts.engine = CHEETAH_ENGINE_AUTO;
        opts.num_threads = 2u;
        cheetah::Codec shared_codec(K, R, S, opts);
        cheetah::AlignedBuffer gt_o(K * S), gt_r(R * S);
        std::vector<const uint8_t*> gop(K);
        std::vector<uint8_t*> grp(R);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(gt_o.data() + i * S, S, 0xC0C0u + i);
            gop[i] = gt_o.data() + i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) grp[r] = gt_r.data() + r * S;
        {
            cheetah::Workspace ews = shared_codec.make_workspace(S);
            CHECK(shared_codec.encode(S, gop, grp, ews) == CHEETAH_SUCCESS);
        }

        std::vector<std::thread> workers;
        for (int tid = 0; tid < 4; ++tid) {
            workers.emplace_back([&, tid]() {
                cheetah::Workspace vws = shared_codec.make_verify_workspace(S);
                cheetah::Workspace cws = shared_codec.make_correct_workspace(S);
                cheetah::AlignedBuffer wo(K * S), wr(R * S), oo(K * S), op(R * S);
                std::vector<const uint8_t*> cop(K), crp(R);
                std::vector<uint8_t*> mop(K), mrp(R), oop(K), orp(R);
                for (uint32_t i = 0u; i < K; ++i) {
                    cop[i] = mop[i] = wo.data() + i * S;
                    oop[i] = oo.data() + i * S;
                }
                for (uint32_t r = 0u; r < R; ++r) {
                    crp[r] = mrp[r] = wr.data() + r * S;
                    orp[r] = op.data() + r * S;
                }
                const int iters = test_under_tsan() ? 8 : 20;
                for (int it = 0; it < iters; ++it) {
                    std::memcpy(wo.data(), gt_o.data(), K * S);
                    std::memcpy(wr.data(), gt_r.data(), R * S);
                    if (tid == 0) {
                        CHECK(shared_codec.verify(S, cop, crp, vws) == CHEETAH_SUCCESS);
                    } else {
                        const uint32_t d_bad = static_cast<uint32_t>((tid * 17 + it * 7) % K);
                        const uint32_t p_bad = static_cast<uint32_t>((tid * 11 + it * 5) % R);
                        wo.data()[d_bad * S + 13u] ^= 0x55u;
                        wr.data()[p_bad * S + 211u] ^= 0xAAu;
                        uint32_t idx[4] = {0u, 0u, 0u, 0u};
                        CheetahErrorReport rep = make_sentinel_report(idx, 4u);
                        if (tid == 1) {
                            CHECK(shared_codec.locate(S, cop, crp, &rep, cws) == CHEETAH_SUCCESS);
                            CHECK(rep.num_errors == 2u && idx[0] == d_bad && idx[1] == K + p_bad);
                        } else if (tid == 2) {
                            CHECK(shared_codec.correct(S, mop, crp, oop, &rep, cws) == CHEETAH_SUCCESS);
                            CHECK(rep.num_errors == 2u && std::memcmp(wo.data(), gt_o.data(), K * S) == 0);
                        } else {
                            CHECK(shared_codec.correct(S, mop, mrp, oop, orp, CHEETAH_CORRECT_ALL, &rep, cws) ==
                                  CHEETAH_SUCCESS);
                            CHECK(rep.num_errors == 2u && std::memcmp(wo.data(), gt_o.data(), K * S) == 0 &&
                                  std::memcmp(wr.data(), gt_r.data(), R * S) == 0);
                        }
                    }
                }
            });
        }
        for (auto& th : workers) th.join();

        // 1T == 4T determinism
        run_shard_ec_case(200u, 50u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u,
                          {0u, 44u, 199u}, {0u, 49u}, {10u}, {20u}, true);
        run_shard_ec_case(200u, 50u, 256u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 4u,
                          {0u, 44u, 199u}, {0u, 49u}, {10u}, {20u}, !test_under_tsan());
    }

    // 7. Multi-ISA Parity across ALL available host ISAs (AVX512+GFNI, AVX2+GFNI, AVX512, AVX2, SSSE3, NEON, SCALAR)!
    {
        const CheetahCpuIsa candidates[] = {
            CHEETAH_ISA_AVX512_GFNI, CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_AVX512, CHEETAH_ISA_AVX2, CHEETAH_ISA_SSSE3, CHEETAH_ISA_NEON, CHEETAH_ISA_SCALAR
        };
        std::vector<CheetahCpuIsa> avail;
        for (CheetahCpuIsa isa : candidates) {
            CheetahOptions probe = cheetah_options_default();
            probe.cpu_isa = isa;
            CheetahPlan* p = nullptr;
            const CheetahResult rc = cheetah_plan_create(8u, 4u, 64u, &probe, &p);
            if (rc == CHEETAH_PLATFORM_UNSUPPORTED) continue;
            CHECK(rc == CHEETAH_SUCCESS);
            cheetah_plan_destroy(p);
            avail.push_back(isa);
        }
        for (CheetahCpuIsa isa : avail) {
            run_shard_ec_case(10u, 1u, 128u, CHEETAH_ENGINE_DIRECT, isa, 1u, {}, {}, {5u}, {}, true);
            run_shard_ec_case(10u, 2u, 128u, CHEETAH_ENGINE_DIRECT, isa, 1u, {3u}, {}, {}, {}, true);
            run_shard_ec_case(10u, 4u, 128u, CHEETAH_ENGINE_DIRECT, isa, 1u, {1u}, {2u}, {}, {}, true);
            run_shard_ec_case(10u, 4u, 128u, CHEETAH_ENGINE_DIRECT, isa, 1u, {1u}, {}, {8u}, {2u}, true);
            run_shard_ec_case(300u, 2u, 128u, CHEETAH_ENGINE_DIRECT, isa, 1u, {120u}, {}, {}, {}, true);
            run_shard_ec_case(300u, 6u, 128u, CHEETAH_ENGINE_DIRECT, isa, 1u, {5u, 299u}, {3u}, {}, {}, true);
            run_shard_ec_case(300u, 6u, 128u, CHEETAH_ENGINE_DIRECT, isa, 1u, {5u}, {3u}, {10u}, {0u}, true);
            run_shard_ec_case(200u, 50u, 256u, CHEETAH_ENGINE_GF256_LCH, isa, 1u, {0u, 199u}, {0u, 49u}, {7u}, {11u}, true);
            run_shard_ec_case(50u, 200u, 256u, CHEETAH_ENGINE_GF256_LCH, isa, 1u,
                              {0u, 49u}, {0u, 64u, 128u, 192u}, {5u}, {1u, 65u, 129u}, true);
            run_shard_ec_case(256u, 64u, 128u, CHEETAH_ENGINE_TOWER_LCH, isa, 1u, {0u, 255u}, {0u, 63u}, {3u}, {}, true);
            run_shard_ec_case(64u, 256u, 128u, CHEETAH_ENGINE_TOWER_LCH, isa, 1u, {0u, 63u}, {0u, 128u, 255u}, {5u}, {}, true);
            if (!(test_under_sanitizer() && isa == CHEETAH_ISA_SCALAR)) {
                run_shard_ec_case(4u, 65533u, 192u, CHEETAH_ENGINE_TOWER_LCH, isa, 1u,
                                  {0u}, {32766u, 65532u}, {2u}, {10u}, !test_under_sanitizer());
            }
        }
    }

    std::printf("[PASS] Shard-EC all regimes, Mode 1/2, mprotect(PROT_READ), 0-alloc, TSan & multi-ISA parity\n");
}

void test_shard_ec_wave1_regressions() {
    auto sm64 = [](uint64_t x) noexcept -> uint64_t {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31u);
    };

    // 1. C++20 range Codec::correct(...) with empty std::span<uint8_t*>{}
    //    AND strict rejection of non-empty wrong-size ranges!
    for (auto shape : std::vector<std::pair<uint32_t, uint32_t>>{{10u, 4u}, {200u, 50u}}) {
        const uint32_t K = shape.first, R = shape.second;
        const size_t S = 256u;
        cheetah::Codec codec(K, R, S);
        cheetah::Workspace ews = codec.make_workspace(S);
        cheetah::Workspace cws = codec.make_correct_workspace(S);
        cheetah::AlignedBuffer gt_o(K * S), gt_r(R * S), wo(K * S), wr(R * S), oo(K * S);
        std::vector<const uint8_t*> gop(K);
        std::vector<uint8_t*> grp(R);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(gt_o.data() + i * S, S, 0xB100u + K + i);
            gop[i] = gt_o.data() + i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) grp[r] = gt_r.data() + r * S;
        CHECK(codec.encode(S, gop, grp, ews) == CHEETAH_SUCCESS);

        std::span<uint8_t*> empty_span{};
        uint32_t idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
        std::vector<uint8_t*> bad_one(1u, oo.data());

        // (a) Intact in-place bit-rot repair (s_D == 0, s_P == 0) with empty recovered_original & recovered_recovery!
        std::memcpy(wo.data(), gt_o.data(), K * S);
        std::memcpy(wr.data(), gt_r.data(), R * S);
        wo.data()[1u * S + 19u] ^= 0x5Au;
        wr.data()[0u * S + 200u] ^= 0xA5u;
        std::vector<uint8_t*> mop(K), mrp(R), oop(K);
        std::vector<const uint8_t*> crp(R);
        for (uint32_t i = 0u; i < K; ++i) { mop[i] = wo.data() + i * S; oop[i] = oo.data() + i * S; }
        for (uint32_t r = 0u; r < R; ++r) { mrp[r] = wr.data() + r * S; crp[r] = wr.data() + r * S; }

        // 3-range DATA_ONLY overload (const recovery) with empty recovered_original (s_D == 0):
        {
            cheetah::AlignedBuffer wo2(K * S);
            std::memcpy(wo2.data(), wo.data(), K * S);
            std::vector<uint8_t*> mop2(K);
            for (uint32_t i = 0u; i < K; ++i) mop2[i] = wo2.data() + i * S;
            CheetahErrorReport rep = make_sentinel_report(idx, 4u);
            {
                ScopedZeroAllocCheck guard("range_data_only_empty_out");
                CHECK(codec.correct(S, mop2, crp, empty_span, &rep, cws) == CHEETAH_SUCCESS);
            }
            CHECK(rep.num_errors == 2u && rep.num_erasures == 0u && idx[0] == 1u && idx[1] == K);
            CHECK(std::memcmp(wo2.data(), gt_o.data(), K * S) == 0);
            // Wrong non-empty size (size == 1 != K) MUST return INVALID_ARGUMENT!
            rep = make_sentinel_report(idx, 4u);
            CHECK(codec.correct(S, mop2, crp, bad_one, &rep, cws) == CHEETAH_INVALID_ARGUMENT);
        }

        // 4-range CORRECT_ALL overload with BOTH empty spans (s_D == 0, s_P == 0):
        {
            CheetahErrorReport rep = make_sentinel_report(idx, 4u);
            {
                ScopedZeroAllocCheck guard("range_all_empty_outs");
                CHECK(codec.correct(S, mop, mrp, empty_span, empty_span, CHEETAH_CORRECT_ALL, &rep, cws) ==
                      CHEETAH_SUCCESS);
            }
            CHECK(rep.num_errors == 2u && rep.num_erasures == 0u);
            CHECK(std::memcmp(wo.data(), gt_o.data(), K * S) == 0);
            CHECK(std::memcmp(wr.data(), gt_r.data(), R * S) == 0);
        }

        // (b) DATA_ONLY with s_P > 0 and empty recovered_recovery (both s_D == 1 and s_D == 0):
        {
            std::memcpy(wo.data(), gt_o.data(), K * S);
            std::memcpy(wr.data(), gt_r.data(), R * S);
            std::memset(oo.data(), 0xEE, K * S);
            wo.data()[3u * S + 7u] ^= 0x33u;
            auto mop_er = mop;
            auto mrp_er = mrp;
            mop_er[2] = nullptr;  // s_D = 1
            mrp_er[0] = nullptr;  // s_P = 1
            CheetahErrorReport rep = make_sentinel_report(idx, 4u);
            CHECK(codec.correct(S, mop_er, mrp_er, oop, empty_span, CHEETAH_CORRECT_DATA_ONLY, &rep, cws) ==
                  CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 1u && rep.num_erasures == 2u && idx[0] == 3u);
            CHECK(std::memcmp(wo.data() + 3u * S, gt_o.data() + 3u * S, S) == 0);
            CHECK(std::memcmp(oo.data() + 2u * S, gt_o.data() + 2u * S, S) == 0);

            // Empty recovered_original when s_D > 0 under DATA_ONLY MUST fail in Step 6 with INVALID_ARGUMENT!
            rep = make_sentinel_report(idx, 4u);
            CHECK(codec.correct(S, mop_er, mrp_er, empty_span, empty_span, CHEETAH_CORRECT_DATA_ONLY, &rep, cws) ==
                  CHEETAH_INVALID_ARGUMENT);

            // s_D == 0, s_P == 1 under DATA_ONLY with BOTH empty spans MUST succeed!
            wo.data()[3u * S + 7u] ^= 0x44u;
            rep = make_sentinel_report(idx, 4u);
            CHECK(codec.correct(S, mop, mrp_er, empty_span, empty_span, CHEETAH_CORRECT_DATA_ONLY, &rep, cws) ==
                  CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 1u && rep.num_erasures == 1u && idx[0] == 3u);
            CHECK(std::memcmp(wo.data(), gt_o.data(), K * S) == 0);
        }

        // (c) LOCATE_ONLY (and ALL | LOCATE_ONLY) with s_D > 0, s_P > 0 and BOTH empty spans!
        {
            std::memcpy(wo.data(), gt_o.data(), K * S);
            std::memcpy(wr.data(), gt_r.data(), R * S);
            wo.data()[0u * S + 11u] ^= 0x7Fu;
            std::vector<uint8_t> snap_o(wo.data(), wo.data() + K * S);
            auto mop_er = mop;
            auto mrp_er = mrp;
            mop_er[4] = nullptr;
            mrp_er[1] = nullptr;
            CheetahErrorReport rep = make_sentinel_report(idx, 4u);
            CHECK(codec.correct(S, mop_er, mrp_er, empty_span, empty_span,
                                CHEETAH_CORRECT_LOCATE_ONLY, &rep, cws) == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 1u && rep.num_erasures == 2u && idx[0] == 0u);
            CHECK(std::memcmp(wo.data(), snap_o.data(), K * S) == 0);

            // Wrong non-empty sizes (size == 1 != K or size == 1 != R) MUST STILL return INVALID_ARGUMENT!
            rep = make_sentinel_report(idx, 4u);
            CHECK(codec.correct(S, mop_er, mrp_er, bad_one, empty_span,
                                CHEETAH_CORRECT_LOCATE_ONLY, &rep, cws) == CHEETAH_INVALID_ARGUMENT);
            CHECK(codec.correct(S, mop_er, mrp_er, empty_span, bad_one,
                                CHEETAH_CORRECT_LOCATE_ONLY, &rep, cws) == CHEETAH_INVALID_ARGUMENT);
        }

        // (d) When s_D + s_P > R (NEED_MORE_DATA), C++20 range Codec::correct(...) MUST skip
        //     staging recovered_original / recovered_recovery (works with empty spans, poisoned spans, AND
        //     0-staged Workspace under ScopedZeroAllocCheck!).
        {
            std::vector<void*> many_d(K), many_p(R);
            for (uint32_t i = 0u; i < K; ++i) many_d[i] = (i < R) ? nullptr : static_cast<void*>(wo.data() + i * S);
            for (uint32_t r = 0u; r < R; ++r) many_p[r] = (r == 0u) ? nullptr : static_cast<void*>(wr.data() + r * S);
            // Total erasures s = min(K, R) + 1 > R (for 10+4: s=5; for 200+50: s=51)
            const uint32_t expected_s = std::min(K, R) + 1u;
            std::vector<const void*> many_p_const(R);
            for (uint32_t r = 0u; r < R; ++r) many_p_const[r] = many_p[r];

            // Poisoned 1B-misaligned destination spans (must NOT be staged/read before NEED_MORE_DATA!)
            std::vector<uint8_t*> poison_d(K, wo.data() + 1u);
            std::vector<uint8_t*> poison_p(R, wr.data() + 1u);
            // Unstaged workspace (stage_mut_ptrs_.size() == 0): if Codec::correct skips dest staging, 0 allocs!
            cheetah::Workspace ws_nostage(codec.correct_workspace_bytes(S));

            uint32_t idx_s[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
            CheetahErrorReport rep = make_sentinel_report(idx_s, 4u);
            {
                ScopedZeroAllocCheck guard("range_need_more_data_skip_dest_staging_4arg");
                CHECK(codec.correct(S, many_d, many_p, poison_d, poison_p,
                                    CHEETAH_CORRECT_ALL, &rep, ws_nostage) == CHEETAH_NEED_MORE_DATA);
            }
            CHECK(rep.num_errors == 0u && rep.num_erasures == expected_s && rep.flags_out == 0u);
            CHECK(idx_s[0] == kRepSentIdx);

            rep = make_sentinel_report(idx_s, 4u);
            {
                ScopedZeroAllocCheck guard("range_need_more_data_skip_dest_staging_3arg");
                CHECK(codec.correct(S, many_d, many_p_const, poison_d, &rep, ws_nostage) ==
                      CHEETAH_NEED_MORE_DATA);
            }
            CHECK(rep.num_errors == 0u && rep.num_erasures == expected_s && rep.flags_out == 0u);
            CHECK(idx_s[0] == kRepSentIdx);

            // Empty destination spans also return NEED_MORE_DATA cleanly!
            rep = make_sentinel_report(idx_s, 4u);
            CHECK(codec.correct(S, many_d, many_p, empty_span, empty_span,
                                CHEETAH_CORRECT_ALL, &rep, ws_nostage) == CHEETAH_NEED_MORE_DATA);
            CHECK(rep.num_errors == 0u && rep.num_erasures == expected_s && idx_s[0] == kRepSentIdx);
        }
    }

    // 1b. Preserve exact 1-arg member-function pointer signatures on make_{verify,correct}_workspace!
    static_assert(std::is_same_v<decltype(&cheetah::Codec::make_verify_workspace),
                                 cheetah::Workspace (cheetah::Codec::*)(size_t) const>,
                  "make_verify_workspace must keep exact 1-arg signature");
    static_assert(std::is_same_v<decltype(&cheetah::Codec::make_correct_workspace),
                                 cheetah::Workspace (cheetah::Codec::*)(size_t) const>,
                  "make_correct_workspace must keep exact 1-arg signature");

    // 2. ALL R == 1 RAID-5 engines AND stack-resident
    //    Direct engines (DIRECT 4+4 GF8, DIRECT 300+6 GF16 K<=1024) across ALL host ISAs
    //    MUST report verify_workspace_bytes == 0 and succeed with (nullptr, 0)!
    {
        const CheetahCpuIsa candidates[] = {
            CHEETAH_ISA_AVX512_GFNI, CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_AVX512, CHEETAH_ISA_AVX2, CHEETAH_ISA_SSSE3, CHEETAH_ISA_NEON, CHEETAH_ISA_SCALAR
        };
        std::vector<CheetahCpuIsa> avail;
        for (CheetahCpuIsa isa : candidates) {
            CheetahOptions probe = cheetah_options_default();
            probe.cpu_isa = isa;
            CheetahPlan* p = nullptr;
            if (cheetah_plan_create(8u, 4u, 64u, &probe, &p) == CHEETAH_SUCCESS) {
                cheetah_plan_destroy(p);
                avail.push_back(isa);
            }
        }
        struct ZeroWsVerifyCase { CheetahEngine eng; uint32_t K; uint32_t R; size_t S; };
        const ZeroWsVerifyCase z_cases[] = {
            {CHEETAH_ENGINE_DIRECT,    10u,    1u, 128u},  // DirectGF8 RAID-5
            {CHEETAH_ENGINE_DIRECT,    4u,     4u,  64u},  // DirectGF8 Cauchy
            {CHEETAH_ENGINE_DIRECT,    300u,   1u, 128u},  // DirectGF16 RAID-5
            {CHEETAH_ENGINE_DIRECT,    300u,   6u, 128u},  // DirectGF16 K<=1024
            {CHEETAH_ENGINE_GF256_LCH, 10u,    1u, 128u},  // Regime1GF8LCH RAID-5
            {CHEETAH_ENGINE_TOWER_LCH, 300u,   1u, 128u},  // PhiLCH16 RAID-5
            {CHEETAH_ENGINE_TOWER_LCH, 65536u, 1u, 192u},  // PhiLCH32 RAID-5 (128B pkt + 64B tail!)
        };
        for (CheetahCpuIsa isa : avail) {
            for (const auto& tc : z_cases) {
                if (test_under_sanitizer() && isa == CHEETAH_ISA_SCALAR && tc.K >= 65536u) continue;
                CheetahOptions opts = cheetah_options_default();
                opts.engine = tc.eng;
                opts.cpu_isa = isa;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(tc.K, tc.R, tc.S, &opts, &plan) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_verify_workspace_bytes(plan, tc.S) == 0u);

                // Sparse bank keeps 65536+1 tiny & fast
                const uint32_t bank_n = std::min<uint32_t>(tc.K, 8u);
                cheetah::AlignedBuffer bank((static_cast<size_t>(bank_n) + 1u) * tc.S);
                std::memset(bank.data(), 0, tc.S);
                for (uint32_t b = 0u; b < bank_n; ++b) {
                    fill_deterministic(bank.data() + static_cast<size_t>(b + 1u) * tc.S, tc.S,
                                       0x51000u + tc.K + tc.R + b);
                }
                std::vector<const void*> co(tc.K, bank.data());
                for (uint32_t b = 0u; b < bank_n; ++b) {
                    const uint32_t slot = static_cast<uint32_t>((static_cast<uint64_t>(b) * tc.K) / bank_n);
                    co[slot] = bank.data() + static_cast<size_t>(b + 1u) * tc.S;
                }
                cheetah::AlignedBuffer rec_s(static_cast<size_t>(tc.R) * tc.S);
                std::vector<void*> mr(tc.R);
                std::vector<const void*> cr(tc.R);
                for (uint32_t r = 0u; r < tc.R; ++r) {
                    mr[r] = rec_s.data() + static_cast<size_t>(r) * tc.S;
                    cr[r] = mr[r];
                }
                const size_t ewsb = cheetah_plan_workspace_bytes(plan, tc.S);
                cheetah::AlignedBuffer ews(ewsb);
                CHECK(cheetah_plan_encode(plan, tc.S, co.data(), mr.data(), ews.data(), ewsb) == CHEETAH_SUCCESS);
                {
                    ScopedZeroAllocCheck guard("zero_ws_verify_all_isas");
                    CHECK(cheetah_plan_verify(plan, tc.S, co.data(), cr.data(), nullptr, 0u) == CHEETAH_SUCCESS);
                }
                rec_s.data()[17] ^= 0x04u;
                CHECK(cheetah_plan_verify(plan, tc.S, co.data(), cr.data(), nullptr, 0u) == CHEETAH_DATA_CORRUPTED);
                rec_s.data()[17] ^= 0x04u;
                rec_s.data()[static_cast<size_t>(tc.R - 1u) * tc.S + tc.S - 1u] ^= 0x80u;  // 64B tail on S=192!
                CHECK(cheetah_plan_verify(plan, tc.S, co.data(), cr.data(), nullptr, 0u) == CHEETAH_DATA_CORRUPTED);
                cheetah_plan_destroy(plan);
            }
        }
    }

    // 3. (s == 0 clean speculative verify_fused path) & (s == R - 1 e_max == 0 clean!)
    for (auto shape : std::vector<std::pair<uint32_t, uint32_t>>{
             {10u, 1u}, {10u, 2u}, {10u, 4u}, {300u, 2u}, {200u, 50u}, {50u, 200u}, {256u, 64u}}) {
        const uint32_t K = shape.first, R = shape.second;
        const size_t S = 256u;
        // (a) Clean s == 0, e == 0 through locate + DATA_ONLY + ALL (0-alloc speculative verify_fused!)
        run_shard_ec_case(K, R, S, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 2u, {}, {}, {}, {}, true);
        // (b) Clean s == R - 1 (e_max == 0): skips projection/solver & recovers all R - 1 erasures!
        if (R >= 2u) {
            std::vector<uint32_t> ep_rm1(R - 1u);
            std::iota(ep_rm1.begin(), ep_rm1.end(), 0u);
            run_shard_ec_case(K, R, S, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 1u, {}, {}, {}, ep_rm1, true);
        }
    }
    // Also clean s == 0 speculative verify_fused on PhiLCH32 4+65533 S=192!
    run_shard_ec_case(4u, 65533u, 192u, CHEETAH_ENGINE_AUTO, CHEETAH_ISA_AUTO, 2u, {}, {}, {}, {}, !test_under_sanitizer());

    // 4. GF(2^16) & GF(2^32) lazy p=0 -> p=1 fallback against a p=0-only nullspace adversary!
    //    Put e_0 = lam_p0[1] at lane 0 and e_1 = lam_p0[0] at lane 1 of hidden shard `h` in pkt 0:
    //    in char 2, mu * lam_p0[0] * lam_p0[1] ^ mu * lam_p0[1] * lam_p0[0] === 0 identically in p=0,
    //    while remaining nonzero in p=1!
    {
        struct LazyProjCase { CheetahEngine eng; uint32_t K; uint32_t R; size_t S; uint8_t bits; bool planar; };
        const LazyProjCase lcases[] = {
            {CHEETAH_ENGINE_DIRECT,    300u, 6u,     64u,  16u, false},  // DirectGF16 interleaved
            {CHEETAH_ENGINE_TOWER_LCH, 256u, 64u,    64u,  16u, true},   // PhiLCH16 planar [32B lo | 32B hi]
            {CHEETAH_ENGINE_TOWER_LCH, 4u,   65533u, 128u, 32u, true},   // PhiLCH32 planar [4 x 32B]
        };
        for (const auto& lc : lcases) {
            const uint32_t mask = (lc.bits == 32u) ? 0xFFFFFFFFu : 0xFFFFu;
            uint64_t st = sm64(0x5EED1234ULL);
            st = sm64(st);
            const uint32_t lam0 = (static_cast<uint32_t>(st & mask) != 0u) ? static_cast<uint32_t>(st & mask) : 1u;
            st = sm64(st);
            const uint32_t lam1 = (static_cast<uint32_t>(st & mask) != 0u) ? static_cast<uint32_t>(st & mask) : 1u;
            const uint32_t e0 = lam1;
            const uint32_t e1 = lam0;

            cheetah::Options opts{};
            opts.engine = lc.eng;
            opts.num_threads = 2u;
            cheetah::Codec codec(lc.K, lc.R, lc.S, opts);
            cheetah::Workspace ews = codec.make_workspace(lc.S);
            cheetah::Workspace cws = codec.make_correct_workspace(lc.S);
            cheetah::AlignedBuffer gt_o(static_cast<size_t>(lc.K) * lc.S);
            cheetah::AlignedBuffer gt_r(static_cast<size_t>(lc.R) * lc.S);
            cheetah::AlignedBuffer wo(static_cast<size_t>(lc.K) * lc.S);
            cheetah::AlignedBuffer wr(static_cast<size_t>(lc.R) * lc.S);
            std::vector<const uint8_t*> gop(lc.K);
            std::vector<uint8_t*> grp(lc.R), mop(lc.K), mrp(lc.R);
            for (uint32_t i = 0u; i < lc.K; ++i) {
                fill_deterministic(gt_o.data() + static_cast<size_t>(i) * lc.S, lc.S, 0xE600u + lc.K + i);
                gop[i] = gt_o.data() + static_cast<size_t>(i) * lc.S;
                mop[i] = wo.data() + static_cast<size_t>(i) * lc.S;
            }
            for (uint32_t r = 0u; r < lc.R; ++r) {
                grp[r] = gt_r.data() + static_cast<size_t>(r) * lc.S;
                mrp[r] = wr.data() + static_cast<size_t>(r) * lc.S;
            }
            CHECK(codec.encode(lc.S, gop, grp, ews) == CHEETAH_SUCCESS);
            std::memcpy(wo.data(), gt_o.data(), static_cast<size_t>(lc.K) * lc.S);
            std::memcpy(wr.data(), gt_r.data(), static_cast<size_t>(lc.R) * lc.S);

            // Visible corrupted shard `v0 = 0` at lane 10; hidden corrupted shard `h = lc.K - 1` at lanes (0, 1)
            // with (e0, e1) = (lam1, lam0) cancelling p = 0 identically!
            const uint32_t v0 = 0u;
            const uint32_t h = lc.K - 1u;
            uint8_t* pv = wo.data() + static_cast<size_t>(v0) * lc.S;
            uint8_t* ph = wo.data() + static_cast<size_t>(h) * lc.S;
            if (lc.bits == 16u && !lc.planar) {
                pv[20] ^= 0x5Au;
                ph[0] ^= static_cast<uint8_t>(e0 & 0xFFu);
                ph[1] ^= static_cast<uint8_t>((e0 >> 8u) & 0xFFu);
                ph[2] ^= static_cast<uint8_t>(e1 & 0xFFu);
                ph[3] ^= static_cast<uint8_t>((e1 >> 8u) & 0xFFu);
            } else if (lc.bits == 16u) {
                pv[10] ^= 0x5Au;
                ph[0]  ^= static_cast<uint8_t>(e0 & 0xFFu);
                ph[32] ^= static_cast<uint8_t>((e0 >> 8u) & 0xFFu);
                ph[1]  ^= static_cast<uint8_t>(e1 & 0xFFu);
                ph[33] ^= static_cast<uint8_t>((e1 >> 8u) & 0xFFu);
            } else {
                pv[10] ^= 0x5Au;
                for (uint32_t b = 0u; b < 4u; ++b) {
                    ph[b * 32u + 0u] ^= static_cast<uint8_t>((e0 >> (8u * b)) & 0xFFu);
                    ph[b * 32u + 1u] ^= static_cast<uint8_t>((e1 >> (8u * b)) & 0xFFu);
                }
            }
            uint32_t idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
            CheetahErrorReport rep = make_sentinel_report(idx, 4u);
            std::span<uint8_t*> empty_span{};
            if (!test_under_sanitizer()) {
                ScopedZeroAllocCheck guard("lazy_p0_to_p1_fallback");
                CHECK(codec.correct(lc.S, mop, mrp, empty_span, empty_span, CHEETAH_CORRECT_ALL, &rep, cws) ==
                      CHEETAH_SUCCESS);
            } else {
                CHECK(codec.correct(lc.S, mop, mrp, empty_span, empty_span, CHEETAH_CORRECT_ALL, &rep, cws) ==
                      CHEETAH_SUCCESS);
            }
            CHECK(rep.num_errors == 2u && rep.num_erasures == 0u && idx[0] == v0 && idx[1] == h);
            CHECK(std::memcmp(wo.data(), gt_o.data(), static_cast<size_t>(lc.K) * lc.S) == 0);
            CHECK(std::memcmp(wr.data(), gt_r.data(), static_cast<size_t>(lc.R) * lc.S) == 0);
        }
    }

    // 5. Forced DirectGF16 K=383, R=130, S=64 with e=65 errors on slots 0..63 + 512
    //    (L = 65 > 64 Tier-3b coset pruning + non-contiguous Cantor high-byte mapping for slot 512!).
    {
        const uint32_t K = 383u, R = 130u;
        const size_t S = 64u;
        cheetah::Options opts{};
        opts.engine = CHEETAH_ENGINE_DIRECT;
        opts.num_threads = 2u;
        cheetah::Codec codec(K, R, S, opts);
        cheetah::Workspace ews = codec.make_workspace(S);
        cheetah::Workspace cws = codec.make_correct_workspace(S);
        cheetah::AlignedBuffer gt_o(static_cast<size_t>(K) * S);
        cheetah::AlignedBuffer gt_r(static_cast<size_t>(R) * S);
        cheetah::AlignedBuffer wo(static_cast<size_t>(K) * S);
        cheetah::AlignedBuffer wr(static_cast<size_t>(R) * S);
        std::vector<const uint8_t*> gop(K);
        std::vector<uint8_t*> grp(R), mop(K), mrp(R);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(gt_o.data() + static_cast<size_t>(i) * S, S, 0xD160u + i);
            gop[i] = gt_o.data() + static_cast<size_t>(i) * S;
            mop[i] = wo.data() + static_cast<size_t>(i) * S;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            grp[r] = gt_r.data() + static_cast<size_t>(r) * S;
            mrp[r] = wr.data() + static_cast<size_t>(r) * S;
        }
        CHECK(codec.encode(S, gop, grp, ews) == CHEETAH_SUCCESS);
        std::memcpy(wo.data(), gt_o.data(), static_cast<size_t>(K) * S);
        std::memcpy(wr.data(), gt_r.data(), static_cast<size_t>(R) * S);

        // Corrupt lane 0 (interleaved bytes [0, 1]) in original slots 0..63 and recovery slot 512 (par idx 129).
        for (uint32_t i = 0u; i < 64u; ++i) {
            wo.data()[static_cast<size_t>(i) * S + 0u] ^= static_cast<uint8_t>(0x31u + i);
            wo.data()[static_cast<size_t>(i) * S + 1u] ^= static_cast<uint8_t>(0xA5u ^ i);
        }
        wr.data()[static_cast<size_t>(512u - K) * S + 0u] ^= 0x5Du;
        wr.data()[static_cast<size_t>(512u - K) * S + 1u] ^= 0xC3u;

        std::vector<uint32_t> idx(68u, kRepSentIdx);
        CheetahErrorReport rep = make_sentinel_report(idx.data(), static_cast<uint32_t>(idx.size()));
        std::span<uint8_t*> empty_span{};
        CHECK(codec.correct(S, mop, mrp, empty_span, empty_span, CHEETAH_CORRECT_ALL, &rep, cws) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 65u && rep.num_erasures == 0u && rep.flags_out == 0u);
        for (uint32_t i = 0u; i < 64u; ++i) CHECK(idx[i] == i);
        CHECK(idx[64u] == 512u);
        CHECK(idx[65u] == kRepSentIdx);
        CHECK(std::memcmp(wo.data(), gt_o.data(), static_cast<size_t>(K) * S) == 0);
        CHECK(std::memcmp(wr.data(), gt_r.data(), static_cast<size_t>(R) * S) == 0);
    }

    // 6. Mode-2 HR 192+64, S = 1 MiB + 64 with 5 errors in tile 0 + 12 new errors in tile 1:
    //    Tile 0 uses Path A with `path_a_g_cache` carved in `hr_blk_items` (295B > 192B support_tables tail);
    //    Tile 1 grows m_D to 17 > 16, cleanly resetting the cache and transitioning to Path B (`hr_blk_items` CSR)!
    if (detect_available_ram_bytes() >= (2ULL * 1024ULL * 1024ULL * 1024ULL)) {
        const uint32_t K = 192u, R = 64u;
        const size_t S = size_t{1024u} * 1024u + 64u;
        cheetah::Options opts{};
        opts.engine = CHEETAH_ENGINE_GF256_LCH;
        opts.num_threads = 2u;
        cheetah::Codec codec(K, R, S, opts);
        cheetah::Workspace ews = codec.make_workspace(S);
        cheetah::Workspace cws = codec.make_correct_workspace(S);
        cheetah::AlignedBuffer wo(static_cast<size_t>(K) * S);
        cheetah::AlignedBuffer wr(static_cast<size_t>(R) * S);
        std::vector<const uint8_t*> cop(K);
        std::vector<uint8_t*> mop(K), mrp(R);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(wo.data() + static_cast<size_t>(i) * S, S, 0xA3C0u + i);
            cop[i] = wo.data() + static_cast<size_t>(i) * S;
            mop[i] = wo.data() + static_cast<size_t>(i) * S;
        }
        for (uint32_t r = 0u; r < R; ++r) mrp[r] = wr.data() + static_cast<size_t>(r) * S;
        CHECK(codec.encode(S, cop, mrp, ews) == CHEETAH_SUCCESS);

        const uint64_t h_o_ref = fnv1a_64(wo.data(), static_cast<size_t>(K) * S);
        const uint64_t h_r_ref = fnv1a_64(wr.data(), static_cast<size_t>(R) * S);

        const uint32_t tile0_errs[5] = {2u, 17u, 53u, 109u, 177u};
        const uint32_t tile1_errs[12] = {5u, 19u, 31u, 47u, 67u, 83u, 97u, 113u, 131u, 149u, 163u, 191u};
        uint8_t saved_t0[5];
        uint8_t saved_t1[12];
        for (uint32_t k = 0u; k < 5u; ++k) {
            uint8_t& b = wo.data()[static_cast<size_t>(tile0_errs[k]) * S + 128u];
            saved_t0[k] = b;
            b ^= static_cast<uint8_t>(0x41u + k);
        }
        for (uint32_t k = 0u; k < 12u; ++k) {
            uint8_t& b = wo.data()[static_cast<size_t>(tile1_errs[k]) * S + (S - 32u)];
            saved_t1[k] = b;
            b ^= static_cast<uint8_t>(0x81u + k);
        }

        std::vector<uint32_t> expected_slots;
        expected_slots.insert(expected_slots.end(), std::begin(tile0_errs), std::end(tile0_errs));
        expected_slots.insert(expected_slots.end(), std::begin(tile1_errs), std::end(tile1_errs));
        std::sort(expected_slots.begin(), expected_slots.end());

        std::vector<uint32_t> idx(20u, kRepSentIdx);
        CheetahErrorReport rep = make_sentinel_report(idx.data(), static_cast<uint32_t>(idx.size()));
        std::span<uint8_t*> empty_span{};
        CHECK(codec.correct(S, mop, mrp, empty_span, empty_span, CHEETAH_CORRECT_ALL, &rep, cws) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 17u && rep.num_erasures == 0u && rep.flags_out == 0u);
        for (uint32_t k = 0u; k < 17u; ++k) CHECK(idx[k] == expected_slots[k]);
        CHECK(idx[17u] == kRepSentIdx);
        for (uint32_t k = 0u; k < 5u; ++k) {
            CHECK(wo.data()[static_cast<size_t>(tile0_errs[k]) * S + 128u] == saved_t0[k]);
        }
        for (uint32_t k = 0u; k < 12u; ++k) {
            CHECK(wo.data()[static_cast<size_t>(tile1_errs[k]) * S + (S - 32u)] == saved_t1[k]);
        }
        CHECK(fnv1a_64(wo.data(), static_cast<size_t>(K) * S) == h_o_ref);
        CHECK(fnv1a_64(wr.data(), static_cast<size_t>(R) * S) == h_r_ref);
    }

    std::printf("[PASS] Shard-EC Wave-1/Wave-2 regressions (empty C++20 spans, 0B RAID-5 all ISAs, OPT-1/5/6, DirectGF16 e=65 coset prune, Mode-2 HR PathA->PathB)\n");
}

void test_adversarial_api_misuse() {
    auto make_rep = [](uint32_t* idx, uint32_t max_loc) noexcept -> CheetahErrorReport {
        return make_sentinel_report(idx, max_loc);
    };
    auto verify_rep_untouched = [](const CheetahErrorReport& rep, const uint32_t* idx, size_t n) {
        CHECK(rep.num_errors == kRepSentErr);
        CHECK(rep.num_erasures == kRepSentEra);
        CHECK(rep.flags_out == kRepSentFlg);
        for (size_t i = 0u; i < n; ++i) CHECK(idx[i] == kRepSentIdx);
    };

    // ========================================================================
    // 1. Workspace / Metadata / Shard Overlap, Aliasing & Near-UINTPTR_MAX
    // ========================================================================
    {
        // Typed 64B-aligned arena so workspace overlaps each target individually with zero UB!
        struct alignas(64) OverlapArena {
            alignas(64) uint8_t pad_head[64];
            alignas(64) const void* c_orig[200];
            alignas(64) const void* c_rec[50];
            alignas(64) void* m_orig[200];
            alignas(64) void* m_rec[50];
            alignas(64) void* o_orig[200];
            alignas(64) void* o_rec[50];
            alignas(64) CheetahErrorReport rep;
            alignas(64) uint32_t err_idx[16];
            alignas(64) uint8_t shard_in[128];
            alignas(64) uint8_t shard_out[128];
            alignas(64) uint8_t tail[256u * 1024u];
        };

        // Test BOTH 0B-verify-WS (DIRECT 10+4) and >0B-verify-WS (GF256_LCH 200+50)!
        struct OverlapShape { CheetahEngine eng; uint32_t K; uint32_t R; };
        const OverlapShape shapes[] = {
            {CHEETAH_ENGINE_DIRECT,    10u,  4u},
            {CHEETAH_ENGINE_GF256_LCH, 200u, 50u},
        };
        auto arena = std::make_unique<OverlapArena>();
        for (const auto& sh : shapes) {
            const uint32_t K = sh.K;
            const uint32_t R = sh.R;
            const size_t S = 128u;
            CheetahOptions opts = cheetah_options_default();
            opts.engine = sh.eng;
            opts.num_threads = 1u;
            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);

            const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
            const size_t ver_wsb = cheetah_plan_verify_workspace_bytes(plan, S);
            const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
            const size_t arena_wsb = std::min(sizeof(OverlapArena),
                                              std::max<size_t>({enc_wsb, ver_wsb, cor_wsb, 16384u}));
            CHECK(arena_wsb >= enc_wsb && arena_wsb >= ver_wsb && arena_wsb >= cor_wsb);
            CHECK(reinterpret_cast<uintptr_t>(arena->shard_out) + S <=
                  reinterpret_cast<uintptr_t>(arena.get()) + arena_wsb);

            cheetah::AlignedBuffer orig_s(K * S), rec_s(R * S), out_d_s(K * S), out_p_s(R * S);
            cheetah::AlignedBuffer enc_ws(enc_wsb), cor_ws(cor_wsb);
            std::vector<const void*> co(K), cr(R);
            std::vector<void*> mo(K), mr(R), od(K), op(R);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_deterministic(orig_s.data() + i * S, S, 0xAD00u + K + i);
                co[i] = orig_s.data() + i * S;
                mo[i] = orig_s.data() + i * S;
                od[i] = out_d_s.data() + i * S;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                mr[r] = rec_s.data() + r * S;
                cr[r] = mr[r];
                op[r] = out_p_s.data() + r * S;
            }
            CHECK(cheetah_plan_encode(plan, S, co.data(), mr.data(), enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);

            std::memset(out_d_s.data(), 0xA5, K * S);
            std::memset(out_p_s.data(), 0x5A, R * S);
            std::vector<uint8_t> snap_o(orig_s.data(), orig_s.data() + K * S);
            std::vector<uint8_t> snap_r(rec_s.data(), rec_s.data() + R * S);
            std::vector<uint8_t> snap_od(out_d_s.data(), out_d_s.data() + K * S);
            std::vector<uint8_t> snap_op(out_p_s.data(), out_p_s.data() + R * S);
            auto check_zero_mut = [&]() {
                CHECK(std::memcmp(orig_s.data(), snap_o.data(), K * S) == 0);
                CHECK(std::memcmp(rec_s.data(), snap_r.data(), R * S) == 0);
                CHECK(std::memcmp(out_d_s.data(), snap_od.data(), K * S) == 0);
                CHECK(std::memcmp(out_p_s.data(), snap_op.data(), R * S) == 0);
            };

            void* ws_ov = static_cast<void*>(arena.get());
            const size_t ver_ov_wsb = std::max<size_t>(ver_wsb, arena_wsb);
            uint32_t ext_idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
            CheetahErrorReport ext_rep = make_rep(ext_idx, 4u);

            // Prepare arena copies of pointer arrays (erasing slot 0 on decode/correct)
            for (uint32_t i = 0u; i < K; ++i) {
                arena->c_orig[i] = co[i];
                arena->m_orig[i] = mo[i];
                arena->o_orig[i] = od[i];
            }
            for (uint32_t r = 0u; r < R; ++r) {
                arena->c_rec[r] = cr[r];
                arena->m_rec[r] = mr[r];
                arena->o_rec[r] = op[r];
            }
            std::memcpy(arena->shard_in, orig_s.data(), S);
            std::memset(arena->shard_out, 0xCC, S);

            // (a) workspace overlapping original_data[] across all 6 entry points
            CHECK(cheetah_plan_encode(plan, S, arena->c_orig, mr.data(), ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_verify(plan, S, arena->c_orig, cr.data(), ws_ov, ver_ov_wsb) == CHEETAH_INVALID_ARGUMENT);
            ext_rep = make_rep(ext_idx, 4u);
            CHECK(cheetah_plan_locate(plan, S, arena->c_orig, cr.data(), &ext_rep, ws_ov, arena_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, ext_idx, 4u);
            arena->c_orig[0] = nullptr;
            arena->m_orig[0] = nullptr;
            CHECK(cheetah_plan_decode(plan, S, arena->c_orig, cr.data(), od.data(), ws_ov, arena_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_decode_ex(plan, S, arena->c_orig, cr.data(), od.data(), op.data(),
                                         CHEETAH_DECODE_ALL, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            ext_rep = make_rep(ext_idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, arena->m_orig, mr.data(), od.data(), op.data(),
                                       CHEETAH_CORRECT_ALL, &ext_rep, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, ext_idx, 4u);
            arena->c_orig[0] = co[0];
            arena->m_orig[0] = mo[0];
            check_zero_mut();

            // (b) workspace overlapping recovery_data[] across all 6 entry points
            CHECK(cheetah_plan_encode(plan, S, co.data(), arena->m_rec, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_verify(plan, S, co.data(), arena->c_rec, ws_ov, ver_ov_wsb) == CHEETAH_INVALID_ARGUMENT);
            ext_rep = make_rep(ext_idx, 4u);
            CHECK(cheetah_plan_locate(plan, S, co.data(), arena->c_rec, &ext_rep, ws_ov, arena_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, ext_idx, 4u);
            auto co_er = co; co_er[0] = nullptr;
            auto mo_er = mo; mo_er[0] = nullptr;
            CHECK(cheetah_plan_decode(plan, S, co_er.data(), arena->c_rec, od.data(), ws_ov, arena_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_decode_ex(plan, S, co_er.data(), arena->c_rec, od.data(), op.data(),
                                         CHEETAH_DECODE_ALL, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            ext_rep = make_rep(ext_idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo_er.data(), arena->m_rec, od.data(), op.data(),
                                       CHEETAH_CORRECT_ALL, &ext_rep, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, ext_idx, 4u);
            check_zero_mut();

            // (c) workspace overlapping recovered_original[] & recovered_recovery[]
            CHECK(cheetah_plan_decode(plan, S, co_er.data(), cr.data(), arena->o_orig, ws_ov, arena_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            auto cr_er = cr; cr_er[0] = nullptr;
            auto mr_er = mr; mr_er[0] = nullptr;
            CHECK(cheetah_plan_decode_ex(plan, S, co_er.data(), cr_er.data(), od.data(), arena->o_rec,
                                         CHEETAH_DECODE_ALL, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            ext_rep = make_rep(ext_idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo_er.data(), mr.data(), arena->o_orig, op.data(),
                                       CHEETAH_CORRECT_ALL, &ext_rep, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, ext_idx, 4u);
            ext_rep = make_rep(ext_idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo_er.data(), mr_er.data(), od.data(), arena->o_rec,
                                       CHEETAH_CORRECT_ALL, &ext_rep, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, ext_idx, 4u);
            check_zero_mut();

            // (d) workspace overlapping out_report and out_report->error_indices
            for (int i = 0; i < 4; ++i) arena->err_idx[i] = kRepSentIdx;
            arena->rep = make_rep(ext_idx, 4u);
            CHECK(cheetah_plan_locate(plan, S, co.data(), cr.data(), &arena->rep, ws_ov, arena_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(arena->rep, ext_idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo.data(), mr.data(), od.data(), op.data(),
                                       CHEETAH_CORRECT_ALL, &arena->rep, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(arena->rep, ext_idx, 4u);

            ext_rep = make_rep(arena->err_idx, 4u);
            CHECK(cheetah_plan_locate(plan, S, co.data(), cr.data(), &ext_rep, ws_ov, arena_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, arena->err_idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo.data(), mr.data(), od.data(), op.data(),
                                       CHEETAH_CORRECT_ALL, &ext_rep, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, arena->err_idx, 4u);
            check_zero_mut();

            // (e) workspace overlapping shard input/output data buffers across all 6 entry points
            auto co_sh = co; co_sh[1] = arena->shard_in;
            auto mo_sh = mo; mo_sh[1] = arena->shard_in;
            auto mr_sh = mr; mr_sh[0] = arena->shard_out;
            auto od_sh = od; od_sh[0] = arena->shard_out;
            CHECK(cheetah_plan_encode(plan, S, co_sh.data(), mr.data(), ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_encode(plan, S, co.data(), mr_sh.data(), ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_verify(plan, S, co_sh.data(), cr.data(), ws_ov, ver_ov_wsb) == CHEETAH_INVALID_ARGUMENT);
            ext_rep = make_rep(ext_idx, 4u);
            CHECK(cheetah_plan_locate(plan, S, co_sh.data(), cr.data(), &ext_rep, ws_ov, arena_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, ext_idx, 4u);
            co_sh[0] = nullptr;
            CHECK(cheetah_plan_decode(plan, S, co_sh.data(), cr.data(), od.data(), ws_ov, arena_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_decode(plan, S, co_er.data(), cr.data(), od_sh.data(), ws_ov, arena_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_decode_ex(plan, S, co_er.data(), cr.data(), od_sh.data(), op.data(),
                                         CHEETAH_DECODE_ALL, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            ext_rep = make_rep(ext_idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo_sh.data(), mr.data(), od.data(), op.data(),
                                       CHEETAH_CORRECT_ALL, &ext_rep, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, ext_idx, 4u);
            ext_rep = make_rep(ext_idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo_er.data(), mr.data(), od_sh.data(), op.data(),
                                       CHEETAH_CORRECT_ALL, &ext_rep, ws_ov, arena_wsb) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, ext_idx, 4u);
            check_zero_mut();

            // (f) out_report overlapping error_indices and shard buffers (with clean external workspace)
            union alignas(64) RepOverlap {
                CheetahErrorReport rep;
                uint32_t idx[32];
                uint8_t shard[128];
            };
            RepOverlap ro{};
            // (f1) out_report overlapping out_report->error_indices (disjoint shards)
            ro.rep = make_rep(ro.idx, 4u);
            CHECK(cheetah_plan_locate(plan, S, co.data(), cr.data(), &ro.rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_correct(plan, S, mo.data(), mr.data(), od.data(), op.data(),
                                       CHEETAH_CORRECT_ALL, &ro.rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            // (f2) out_report overlapping a shard buffer (error_indices points to disjoint ext_idx!)
            auto co_ro = co; co_ro[0] = ro.shard;
            ro.rep = make_rep(ext_idx, 4u);
            CHECK(cheetah_plan_locate(plan, S, co_ro.data(), cr.data(), &ro.rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ro.rep, ext_idx, 4u);
            // (f3) out_report->error_indices overlapping a shard buffer (out_report is disjoint ext_rep!)
            for (int i = 0; i < 4; ++i) ro.idx[i] = kRepSentIdx;
            ext_rep = make_rep(ro.idx, 4u);
            CHECK(cheetah_plan_locate(plan, S, co_ro.data(), cr.data(), &ext_rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(ext_rep, ro.idx, 4u);
            check_zero_mut();

            cheetah_plan_destroy(plan);
        }
    }

    // 1b. Aliased in-place writable shards in correct
    for (uint32_t threads : {1u, 2u}) {
        const uint32_t K = 4u, R = 4u;
        const size_t S = 64u;
        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_DIRECT;
        opts.num_threads = threads;
        CheetahPlan* plan = nullptr;
        CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
        cheetah::AlignedBuffer enc_ws(enc_wsb), cor_ws(cor_wsb);

        // all-zero stripe with orig[0] == orig[1] == shared_buf; flip shared_buf[0] = 0xFF (e=2)
        cheetah::AlignedBuffer shared_buf(S), o2(S), o3(S), rec_s(R * S);
        std::memset(shared_buf.data(), 0, S);
        std::memset(o2.data(), 0, S);
        std::memset(o3.data(), 0, S);
        std::memset(rec_s.data(), 0, R * S);
        const void* co[4] = {shared_buf.data(), shared_buf.data(), o2.data(), o3.data()};
        void* mo[4] = {shared_buf.data(), shared_buf.data(), o2.data(), o3.data()};
        void* mr[4] = {rec_s.data(), rec_s.data() + S, rec_s.data() + 2u * S, rec_s.data() + 3u * S};
        const void* cr[4] = {mr[0], mr[1], mr[2], mr[3]};
        CHECK(cheetah_plan_encode(plan, S, co, mr, enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);

        shared_buf.data()[0] = 0xFFu;
        std::vector<uint8_t> snap_shared(shared_buf.data(), shared_buf.data() + S);
        std::vector<uint8_t> snap_rec(rec_s.data(), rec_s.data() + R * S);

        // Read-only locate MUST succeed cleanly on aliased read-only shards (reports {0, 1}, zero mutation!)
        uint32_t idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
        CheetahErrorReport rep = make_rep(idx, 4u);
        CHECK(cheetah_plan_locate(plan, S, co, cr, &rep, cor_ws.data(), cor_wsb) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 2u && rep.num_erasures == 0u && idx[0] == 0u && idx[1] == 1u);
        CHECK(std::memcmp(shared_buf.data(), snap_shared.data(), S) == 0);

        // Writable correct (DATA_ONLY & CORRECT_ALL) MUST reject aliased writable shards with INVALID_ARGUMENT & 0 mutations!
        for (uint32_t fl : {CHEETAH_CORRECT_DATA_ONLY, CHEETAH_CORRECT_ALL}) {
            std::fill(std::begin(idx), std::end(idx), kRepSentIdx);
            rep = make_rep(idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo, mr, nullptr, nullptr, fl, &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            CHECK(shared_buf.data()[0] == 0xFFu);
            CHECK(std::memcmp(shared_buf.data(), snap_shared.data(), S) == 0);
            CHECK(std::memcmp(rec_s.data(), snap_rec.data(), R * S) == 0);
        }

        // e=1 writable corrupted orig[0] aliasing surviving clean orig[1] -> INVALID_ARGUMENT & 0 mutations!
        cheetah::AlignedBuffer d_orig(K * S), d_rec(R * S);
        for (uint32_t i = 0u; i < K; ++i) fill_deterministic(d_orig.data() + i * S, S, 0xE100u + i);
        const void* d_co[4] = {d_orig.data(), d_orig.data() + S, d_orig.data() + 2u * S, d_orig.data() + 3u * S};
        void* d_mr[4] = {d_rec.data(), d_rec.data() + S, d_rec.data() + 2u * S, d_rec.data() + 3u * S};
        CHECK(cheetah_plan_encode(plan, S, d_co, d_mr, enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);
        // Point slot 0 to slot 1's buffer: slot 0 has error (orig0 ^ orig1), slot 1 is clean surviving!
        void* d_mo_alias[4] = {d_orig.data() + S, d_orig.data() + S, d_orig.data() + 2u * S, d_orig.data() + 3u * S};
        std::vector<uint8_t> snap_d_orig(d_orig.data(), d_orig.data() + K * S);
        for (uint32_t fl : {CHEETAH_CORRECT_DATA_ONLY, CHEETAH_CORRECT_ALL}) {
            std::fill(std::begin(idx), std::end(idx), kRepSentIdx);
            rep = make_rep(idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, d_mo_alias, d_mr, nullptr, nullptr, fl, &rep,
                                       cor_ws.data(), cor_wsb) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            CHECK(std::memcmp(d_orig.data(), snap_d_orig.data(), K * S) == 0);
        }

        cheetah_plan_destroy(plan);
    }

    // 1c. Duplicate & partial-64B-overlapping writable outputs + writable overlapping surviving input (encode/decode/correct)
    {
        const uint32_t K = 10u, R = 4u;
        const size_t S = 128u;
        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_DIRECT;
        opts.num_threads = 1u;
        CheetahPlan* plan = nullptr;
        CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
        cheetah::AlignedBuffer enc_ws(enc_wsb), cor_ws(cor_wsb);
        cheetah::AlignedBuffer orig_s(K * S), rec_s((R + 1u) * S), out_d((K + 1u) * S), out_p((R + 1u) * S);
        std::vector<const void*> co(K), cr(R);
        std::vector<void*> mo(K), mr(R), od(K), op(R);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(orig_s.data() + i * S, S, 0x1C00u + i);
            co[i] = orig_s.data() + i * S;
            mo[i] = orig_s.data() + i * S;
            od[i] = out_d.data() + i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            mr[r] = rec_s.data() + r * S;
            cr[r] = mr[r];
            op[r] = out_p.data() + r * S;
        }
        CHECK(cheetah_plan_encode(plan, S, co.data(), mr.data(), enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);

        std::memset(out_d.data(), 0xEE, (K + 1u) * S);
        std::memset(out_p.data(), 0xDD, (R + 1u) * S);
        std::vector<uint8_t> snap_o(orig_s.data(), orig_s.data() + K * S);
        std::vector<uint8_t> snap_r(rec_s.data(), rec_s.data() + (R + 1u) * S);
        std::vector<uint8_t> snap_od(out_d.data(), out_d.data() + (K + 1u) * S);
        std::vector<uint8_t> snap_op(out_p.data(), out_p.data() + (R + 1u) * S);
        auto check_unmut = [&]() {
            CHECK(std::memcmp(orig_s.data(), snap_o.data(), K * S) == 0);
            CHECK(std::memcmp(rec_s.data(), snap_r.data(), (R + 1u) * S) == 0);
            CHECK(std::memcmp(out_d.data(), snap_od.data(), (K + 1u) * S) == 0);
            CHECK(std::memcmp(out_p.data(), snap_op.data(), (R + 1u) * S) == 0);
        };

        // encode: duplicate parity, partial 64B overlap (buf+64 for S=128), parity == original[1]
        {
            auto mr_dup = mr; mr_dup[1] = mr_dup[0];
            CHECK(cheetah_plan_encode(plan, S, co.data(), mr_dup.data(), enc_ws.data(), enc_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            auto mr_part = mr; mr_part[1] = rec_s.data() + 64u;
            CHECK(cheetah_plan_encode(plan, S, co.data(), mr_part.data(), enc_ws.data(), enc_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            auto mr_in = mr; mr_in[0] = mo[1];
            CHECK(cheetah_plan_encode(plan, S, co.data(), mr_in.data(), enc_ws.data(), enc_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            check_unmut();
        }

        // decode & decode_ex: duplicate recovered_original, partial 64B overlap, overlap surviving orig/rec, out_d == out_p
        {
            auto co_er = co; co_er[0] = nullptr; co_er[1] = nullptr;
            auto cr_er = cr; cr_er[0] = nullptr;
            auto od_dup = od; od_dup[1] = od_dup[0];
            CHECK(cheetah_plan_decode(plan, S, co_er.data(), cr.data(), od_dup.data(), enc_ws.data(), enc_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            auto od_part = od; od_part[1] = out_d.data() + 64u;
            CHECK(cheetah_plan_decode(plan, S, co_er.data(), cr.data(), od_part.data(), enc_ws.data(), enc_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            auto od_surv_o = od; od_surv_o[0] = mo[2];
            CHECK(cheetah_plan_decode(plan, S, co_er.data(), cr.data(), od_surv_o.data(), enc_ws.data(), enc_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            auto od_surv_r = od; od_surv_r[0] = mr[1];
            CHECK(cheetah_plan_decode(plan, S, co_er.data(), cr.data(), od_surv_r.data(), enc_ws.data(), enc_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            auto op_dup_d = op; op_dup_d[0] = od[0];
            CHECK(cheetah_plan_decode_ex(plan, S, co_er.data(), cr_er.data(), od.data(), op_dup_d.data(),
                                         CHEETAH_DECODE_ALL, enc_ws.data(), enc_wsb) == CHEETAH_INVALID_ARGUMENT);
            check_unmut();
        }

        // correct: duplicate erased outputs, partial 64B overlap, erased output == surviving orig/rec, and clean zero-fill dup!
        {
            uint32_t idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
            auto mo_er = mo; mo_er[0] = nullptr; mo_er[1] = nullptr;
            auto mr_er = mr; mr_er[0] = nullptr;
            auto od_dup = od; od_dup[1] = od_dup[0];
            auto od_part = od; od_part[1] = out_d.data() + 64u;
            auto od_surv_o = od; od_surv_o[0] = mo[2];
            auto op_dup_d = op; op_dup_d[0] = od[0];

            CheetahErrorReport rep = make_rep(idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo_er.data(), mr.data(), od_dup.data(), op.data(),
                                       CHEETAH_CORRECT_DATA_ONLY, &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            rep = make_rep(idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo_er.data(), mr.data(), od_part.data(), op.data(),
                                       CHEETAH_CORRECT_DATA_ONLY, &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            rep = make_rep(idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo_er.data(), mr.data(), od_surv_o.data(), op.data(),
                                       CHEETAH_CORRECT_DATA_ONLY, &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            rep = make_rep(idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo_er.data(), mr_er.data(), od.data(), op_dup_d.data(),
                                       CHEETAH_CORRECT_ALL, &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);

            // Partial 64B overlap between two in-place surviving shards (slot 0 corrupted, overlaps slot 1 by 64B)
            cheetah::AlignedBuffer part_slab(3u * S);
            std::memset(part_slab.data(), 0, 3u * S);
            std::memcpy(part_slab.data(), orig_s.data(), S);
            part_slab.data()[0] ^= 0x55u;
            std::vector<uint8_t> snap_part(part_slab.data(), part_slab.data() + 3u * S);
            auto mo_part = mo;
            mo_part[0] = part_slab.data();
            mo_part[1] = part_slab.data() + 64u;
            rep = make_rep(idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo_part.data(), mr.data(), od.data(), op.data(),
                                       CHEETAH_CORRECT_DATA_ONLY, &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            CHECK(std::memcmp(part_slab.data(), snap_part.data(), 3u * S) == 0);

            // Clean all-zero stripe with s=2 erased (clean zero-fill fastpath!) & duplicate recovered_original -> INVALID_ARGUMENT!
            cheetah::AlignedBuffer zbuf(S);
            std::memset(zbuf.data(), 0, S);
            std::vector<void*> z_mo(K, zbuf.data()), z_mr(R, zbuf.data());
            z_mo[0] = nullptr; z_mo[1] = nullptr;
            rep = make_rep(idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, z_mo.data(), z_mr.data(), od_dup.data(), op.data(),
                                       CHEETAH_CORRECT_DATA_ONLY, &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            check_unmut();
        }
        cheetah_plan_destroy(plan);
    }

    // 1d. Out-of-order W > 256 writable shards (PhiLCH16 256+300, S=64): valid shuffled succeeds 0-alloc,
    //     injected duplicate fails with INVALID_ARGUMENT + 0-alloc + 0 mutations!
    {
        const uint32_t K = 256u, R = 300u;
        const size_t S = 64u;
        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_TOWER_LCH;
        opts.num_threads = 1u;
        CheetahPlan* plan = nullptr;
        CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
        cheetah::AlignedBuffer enc_ws(enc_wsb), cor_ws(cor_wsb);
        cheetah::AlignedBuffer gt_o(K * S), gt_r(R * S), rec_shuf_s(R * S), out_d_s(K * S), out_p_s(R * S);
        std::vector<const void*> co(K);
        std::vector<void*> mr_ref(R);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(gt_o.data() + i * S, S, 0x2563u + i);
            co[i] = gt_o.data() + i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) mr_ref[r] = gt_r.data() + r * S;
        CHECK(cheetah_plan_encode(plan, S, co.data(), mr_ref.data(), enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);

        // Deterministic out-of-order permutation of [0..R-1]
        std::vector<uint32_t> perm_r(R);
        std::iota(perm_r.begin(), perm_r.end(), 0u);
        std::mt19937 rng(0x5A17BEEFu);
        std::shuffle(perm_r.begin(), perm_r.end(), rng);
        std::vector<void*> mr_shuf(R);
        for (uint32_t r = 0u; r < R; ++r) mr_shuf[r] = rec_shuf_s.data() + static_cast<size_t>(perm_r[r]) * S;

        // Valid shuffled W=300 > 256 encode: 0 hot-path allocs & exact match
        {
            ScopedZeroAllocCheck guard("w_gt_256_encode_valid");
            CHECK(cheetah_plan_encode(plan, S, co.data(), mr_shuf.data(), enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);
        }
        for (uint32_t r = 0u; r < R; ++r) {
            CHECK(std::memcmp(mr_shuf[r], mr_ref[r], S) == 0);
        }

        // Inject 1 duplicate in shuffled W=300 encode: INVALID_ARGUMENT, 0 allocs, 0 mutations
        std::memset(rec_shuf_s.data(), 0x77, R * S);
        std::vector<uint8_t> snap_shuf(rec_shuf_s.data(), rec_shuf_s.data() + R * S);
        auto mr_bad = mr_shuf;
        mr_bad[211] = mr_bad[17];
        {
            ScopedZeroAllocCheck guard("w_gt_256_encode_dup");
            CHECK(cheetah_plan_encode(plan, S, co.data(), mr_bad.data(), enc_ws.data(), enc_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
        }
        CHECK(std::memcmp(rec_shuf_s.data(), snap_shuf.data(), R * S) == 0);

        // Shuffled W=265 > 256 decode_ex (DECODE_ALL: erase 200 data + 65 parity)
        std::vector<uint32_t> perm_k(K);
        std::iota(perm_k.begin(), perm_k.end(), 0u);
        std::shuffle(perm_k.begin(), perm_k.end(), rng);
        std::vector<const void*> dec_o = co;
        std::vector<const void*> dec_r(R);
        std::vector<void*> od_shuf(K), op_shuf(R);
        for (uint32_t i = 0u; i < K; ++i) {
            od_shuf[i] = out_d_s.data() + static_cast<size_t>(perm_k[i]) * S;
            if (i < 200u) dec_o[i] = nullptr;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            dec_r[r] = (r < 65u) ? nullptr : static_cast<const void*>(gt_r.data() + r * S);
            op_shuf[r] = out_p_s.data() + static_cast<size_t>(perm_r[r]) * S;
        }
        std::memset(out_d_s.data(), 0xAA, K * S);
        std::memset(out_p_s.data(), 0xBB, R * S);
        {
            ScopedZeroAllocCheck guard("w_gt_256_decode_valid");
            CHECK(cheetah_plan_decode_ex(plan, S, dec_o.data(), dec_r.data(), od_shuf.data(), op_shuf.data(),
                                         CHEETAH_DECODE_ALL, enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);
        }
        for (uint32_t i = 0u; i < 200u; ++i) CHECK(std::memcmp(od_shuf[i], gt_o.data() + i * S, S) == 0);
        for (uint32_t r = 0u; r < 65u; ++r) CHECK(std::memcmp(op_shuf[r], gt_r.data() + r * S, S) == 0);

        // Inject 1 duplicate across od_shuf & op_shuf in decode_ex: INVALID_ARGUMENT, 0 allocs, 0 mutations
        std::memset(out_d_s.data(), 0xAA, K * S);
        std::memset(out_p_s.data(), 0xBB, R * S);
        std::vector<uint8_t> snap_od2(out_d_s.data(), out_d_s.data() + K * S);
        std::vector<uint8_t> snap_op2(out_p_s.data(), out_p_s.data() + R * S);
        auto od_bad = od_shuf;
        od_bad[150] = op_shuf[33];
        {
            ScopedZeroAllocCheck guard("w_gt_256_decode_dup");
            CHECK(cheetah_plan_decode_ex(plan, S, dec_o.data(), dec_r.data(), od_bad.data(), op_shuf.data(),
                                         CHEETAH_DECODE_ALL, enc_ws.data(), enc_wsb) == CHEETAH_INVALID_ARGUMENT);
        }
        CHECK(std::memcmp(out_d_s.data(), snap_od2.data(), K * S) == 0);
        CHECK(std::memcmp(out_p_s.data(), snap_op2.data(), R * S) == 0);

        // Large decode_ex (W = 265 > 256) where the FINAL destination (W - 1) overlaps workspace:
        // MUST return INVALID_ARGUMENT with ZERO bytes of workspace (or outputs) mutated!
        {
            fill_deterministic(enc_ws.data(), enc_wsb, 0xD3C0DEu);
            std::vector<uint8_t> snap_ws(enc_ws.data(), enc_ws.data() + enc_wsb);
            auto op_ws_ov = op_shuf;
            op_ws_ov[64] = enc_ws.data() + 64u;
            {
                ScopedZeroAllocCheck guard("w_gt_256_decode_last_dest_overlaps_ws");
                CHECK(cheetah_plan_decode_ex(plan, S, dec_o.data(), dec_r.data(), od_shuf.data(), op_ws_ov.data(),
                                             CHEETAH_DECODE_ALL, enc_ws.data(), enc_wsb) == CHEETAH_INVALID_ARGUMENT);
            }
            CHECK(std::memcmp(enc_ws.data(), snap_ws.data(), enc_wsb) == 0);
            CHECK(std::memcmp(out_d_s.data(), snap_od2.data(), K * S) == 0);
            CHECK(std::memcmp(out_p_s.data(), snap_op2.data(), R * S) == 0);
        }

        // Shuffled W=265 > 256 correct (CORRECT_ALL: erase 200 data + 60 parity + corrupt 5 surviving data; 2*5+260=270<=300)
        cheetah::AlignedBuffer wo(K * S), wr(R * S);
        std::memcpy(wo.data(), gt_o.data(), K * S);
        std::memcpy(wr.data(), gt_r.data(), R * S);
        for (uint32_t c = 0u; c < 5u; ++c) wo.data()[(210u + c) * S + 7u] ^= static_cast<uint8_t>(0x11u + c);
        std::vector<void*> c_mo(K), c_mr(R);
        for (uint32_t i = 0u; i < K; ++i) c_mo[i] = (i < 200u) ? nullptr : static_cast<void*>(wo.data() + i * S);
        for (uint32_t r = 0u; r < R; ++r) c_mr[r] = (r < 60u) ? nullptr : static_cast<void*>(wr.data() + r * S);

        uint32_t idx[8];
        std::fill(std::begin(idx), std::end(idx), kRepSentIdx);
        CheetahErrorReport rep = make_rep(idx, 8u);
        std::vector<uint8_t> snap_wo_cor(wo.data(), wo.data() + K * S);
        // First test duplicate injected in od_shuf -> INVALID_ARGUMENT, 0 allocs, 0 mutations, report untouched!
        {
            ScopedZeroAllocCheck guard("w_gt_256_correct_dup");
            CHECK(cheetah_plan_correct(plan, S, c_mo.data(), c_mr.data(), od_bad.data(), op_shuf.data(),
                                       CHEETAH_CORRECT_ALL, &rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
        }
        verify_rep_untouched(rep, idx, 8u);
        CHECK(std::memcmp(wo.data(), snap_wo_cor.data(), K * S) == 0);
        CHECK(std::memcmp(out_d_s.data(), snap_od2.data(), K * S) == 0);
        CHECK(std::memcmp(out_p_s.data(), snap_op2.data(), R * S) == 0);

        // Now valid shuffled W=265 correct -> SUCCESS, 0 allocs, bit-exact!
        rep = make_rep(idx, 8u);
        {
            ScopedZeroAllocCheck guard("w_gt_256_correct_valid");
            CHECK(cheetah_plan_correct(plan, S, c_mo.data(), c_mr.data(), od_shuf.data(), op_shuf.data(),
                                       CHEETAH_CORRECT_ALL, &rep, cor_ws.data(), cor_wsb) == CHEETAH_SUCCESS);
        }
        CHECK(rep.num_errors == 5u && rep.num_erasures == 260u && rep.flags_out == 0u);
        for (uint32_t c = 0u; c < 5u; ++c) CHECK(idx[c] == 210u + c);
        for (uint32_t i = 0u; i < 200u; ++i) CHECK(std::memcmp(od_shuf[i], gt_o.data() + i * S, S) == 0);
        for (uint32_t i = 200u; i < K; ++i) CHECK(std::memcmp(wo.data() + i * S, gt_o.data() + i * S, S) == 0);
        for (uint32_t r = 0u; r < 60u; ++r) CHECK(std::memcmp(op_shuf[r], gt_r.data() + r * S, S) == 0);

        cheetah_plan_destroy(plan);
    }

    // 1e. Valid Read-Only Zero-Page Deduplication MUST remain supported across encode/decode/verify/locate/clean correct!
    {
        const uint32_t K = 10u, R = 4u;
        const size_t S = 128u;
        cheetah::Codec codec(K, R, S);
        cheetah::Workspace ews = codec.make_workspace(S);
        cheetah::Workspace vws = codec.make_verify_workspace(S);
        cheetah::Workspace cws = codec.make_correct_workspace(S);
        cheetah::AlignedBuffer zero_buf(S), orig_s(K * S), rec_s(R * S), out_d(K * S);
        std::memset(zero_buf.data(), 0, S);
        std::vector<const uint8_t*> co(K), cr(R);
        std::vector<uint8_t*> mo(K), mr(R), od(K);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(orig_s.data() + i * S, S, 0xDED0u + i);
            uint8_t* p = (i < 2u) ? zero_buf.data() : (orig_s.data() + i * S);
            co[i] = p;
            mo[i] = p;
            od[i] = out_d.data() + i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) { mr[r] = rec_s.data() + r * S; cr[r] = mr[r]; }

        CHECK(codec.encode(S, co, mr, ews) == CHEETAH_SUCCESS);
        CHECK(codec.verify(S, co, cr, vws) == CHEETAH_SUCCESS);

        // decode with aliased read-only orig[0] == orig[1] == zero_buf
        auto co_er = co; co_er[2] = nullptr;
        std::memset(out_d.data(), 0x55, K * S);
        CHECK(codec.decode(S, co_er, cr, od, ews) == CHEETAH_SUCCESS);
        CHECK(std::memcmp(od[2], orig_s.data() + 2u * S, S) == 0);

        // locate (clean & with corrupted disjoint shard 3)
        uint32_t idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
        CheetahErrorReport rep = make_rep(idx, 4u);
        CHECK(codec.locate(S, co, cr, &rep, cws) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 0u && rep.num_erasures == 0u);

        orig_s.data()[3u * S + 11u] ^= 0xA5u;
        rep = make_rep(idx, 4u);
        CHECK(codec.locate(S, co, cr, &rep, cws) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 1u && idx[0] == 3u);
        orig_s.data()[3u * S + 11u] ^= 0xA5u;

        // Clean correct (0 errors, intact AND 1-erasure on disjoint shard 2) MUST succeed with aliased read-only zero_buf!
        std::span<uint8_t*> empty_span{};
        rep = make_rep(idx, 4u);
        CHECK(codec.correct(S, mo, cr, empty_span, &rep, cws) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 0u && rep.num_erasures == 0u);

        auto mo_er = mo; mo_er[2] = nullptr;
        std::memset(out_d.data(), 0x55, K * S);
        rep = make_rep(idx, 4u);
        CHECK(codec.correct(S, mo_er, cr, od, &rep, cws) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 0u && rep.num_erasures == 1u);
        CHECK(std::memcmp(od[2], orig_s.data() + 2u * S, S) == 0);
    }

    // 1f. Near-UINTPTR_MAX fake 64B-aligned pointers -> INVALID_ARGUMENT without crashing!
    {
        const uint32_t K = 10u, R = 4u;
        const size_t S = 128u;
        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_DIRECT;
        CheetahPlan* plan = nullptr;
        CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
        cheetah::AlignedBuffer enc_ws(enc_wsb), cor_ws(cor_wsb), orig_s(K * S), rec_s(R * S), out_d(K * S);
        std::vector<const void*> co(K), cr(R);
        std::vector<void*> mo(K), mr(R), od(K);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(orig_s.data() + i * S, S, 0xFF00u + i);
            co[i] = orig_s.data() + i * S;
            mo[i] = orig_s.data() + i * S;
            od[i] = out_d.data() + i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) { mr[r] = rec_s.data() + r * S; cr[r] = mr[r]; }
        CHECK(cheetah_plan_encode(plan, S, co.data(), mr.data(), enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);

        void* const near_max = reinterpret_cast<void*>(~uintptr_t{63u});
        uint32_t* const near_max_u32 = reinterpret_cast<uint32_t*>(~uintptr_t{63u});
        uint32_t idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
        CheetahErrorReport rep = make_rep(idx, 4u);

        // near_max as workspace (4096B and SIZE_MAX)
        for (size_t bad_len : {size_t{4096u}, std::numeric_limits<size_t>::max()}) {
            CHECK(cheetah_plan_encode(plan, S, co.data(), mr.data(), near_max, bad_len) == CHEETAH_INVALID_ARGUMENT);
            auto co_er = co; co_er[0] = nullptr;
            CHECK(cheetah_plan_decode(plan, S, co_er.data(), cr.data(), od.data(), near_max, bad_len) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_verify(plan, S, co.data(), cr.data(), near_max, bad_len) == CHEETAH_INVALID_ARGUMENT);
            rep = make_rep(idx, 4u);
            CHECK(cheetah_plan_locate(plan, S, co.data(), cr.data(), &rep, near_max, bad_len) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            rep = make_rep(idx, 4u);
            CHECK(cheetah_plan_correct(plan, S, mo.data(), mr.data(), od.data(), nullptr,
                                       CHEETAH_CORRECT_DATA_ONLY, &rep, near_max, bad_len) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
        }

        // near_max as shard pointer (original, recovery, recovered_original)
        auto co_nm = co; co_nm[0] = near_max;
        auto mo_nm = mo; mo_nm[0] = near_max;
        auto cr_nm = cr; cr_nm[0] = near_max;
        auto mr_nm = mr; mr_nm[0] = near_max;
        auto co_er = co; co_er[0] = nullptr;
        auto mo_er = mo; mo_er[0] = nullptr;
        auto od_nm = od; od_nm[0] = near_max;
        CHECK(cheetah_plan_encode(plan, S, co_nm.data(), mr.data(), enc_ws.data(), enc_wsb) == CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_encode(plan, S, co.data(), mr_nm.data(), enc_ws.data(), enc_wsb) == CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_decode(plan, S, co_er.data(), cr.data(), od_nm.data(), enc_ws.data(), enc_wsb) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_verify(plan, S, co_nm.data(), cr.data(), nullptr, 0u) == CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_verify(plan, S, co.data(), cr_nm.data(), nullptr, 0u) == CHEETAH_INVALID_ARGUMENT);
        rep = make_rep(idx, 4u);
        CHECK(cheetah_plan_locate(plan, S, co_nm.data(), cr.data(), &rep, cor_ws.data(), cor_wsb) ==
              CHEETAH_INVALID_ARGUMENT);
        verify_rep_untouched(rep, idx, 4u);
        rep = make_rep(idx, 4u);
        CHECK(cheetah_plan_correct(plan, S, mo_nm.data(), mr.data(), od.data(), nullptr,
                                   CHEETAH_CORRECT_DATA_ONLY, &rep, cor_ws.data(), cor_wsb) ==
              CHEETAH_INVALID_ARGUMENT);
        verify_rep_untouched(rep, idx, 4u);
        rep = make_rep(idx, 4u);
        CHECK(cheetah_plan_correct(plan, S, mo_er.data(), mr.data(), od_nm.data(), nullptr,
                                   CHEETAH_CORRECT_DATA_ONLY, &rep, cor_ws.data(), cor_wsb) ==
              CHEETAH_INVALID_ARGUMENT);
        verify_rep_untouched(rep, idx, 4u);

        // near_max as out_report->error_indices (max_locations = 16 and UINT32_MAX)
        for (uint32_t mloc : {16u, std::numeric_limits<uint32_t>::max()}) {
            CheetahErrorReport bad_rep = make_rep(near_max_u32, mloc);
            CHECK(cheetah_plan_locate(plan, S, co.data(), cr.data(), &bad_rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(bad_rep.num_errors == kRepSentErr && bad_rep.num_erasures == kRepSentEra &&
                  bad_rep.flags_out == kRepSentFlg);
            CHECK(cheetah_plan_correct(plan, S, mo.data(), mr.data(), od.data(), nullptr,
                                       CHEETAH_CORRECT_DATA_ONLY, &bad_rep, cor_ws.data(), cor_wsb) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(bad_rep.num_errors == kRepSentErr && bad_rep.num_erasures == kRepSentEra &&
                  bad_rep.flags_out == kRepSentFlg);
        }

        cheetah_plan_destroy(plan);
    }

    // ========================================================================
    // 2. & [P2-1]: (NULL, >0) & Misaligned Workspace on 0B-WS / R==0, decode_ex Precedence
    // ========================================================================
    {
        void* const mis_ws = reinterpret_cast<void*>(uintptr_t{1u});
        const size_t S = 128u;

        // 2a. 0B-verify-WS plans: DirectGF8 10+4 and RAID-5 10+1
        for (uint32_t R : {1u, 4u}) {
            const uint32_t K = 10u;
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_DIRECT;
            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_verify_workspace_bytes(plan, S) == 0u);
            const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
            cheetah::AlignedBuffer enc_ws(enc_wsb), orig_s(K * S), rec_s(R * S);
            std::vector<const void*> co(K), cr(R);
            std::vector<void*> mr(R);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_deterministic(orig_s.data() + i * S, S, 0xB000u + R * 16u + i);
                co[i] = orig_s.data() + i * S;
            }
            for (uint32_t r = 0u; r < R; ++r) { mr[r] = rec_s.data() + r * S; cr[r] = mr[r]; }
            CHECK(cheetah_plan_encode(plan, S, co.data(), mr.data(), enc_ws.data(), enc_wsb) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_verify(plan, S, co.data(), cr.data(), nullptr, 0u) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_verify(plan, S, co.data(), cr.data(), nullptr, 4096u) == CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_verify(plan, S, co.data(), cr.data(), mis_ws, 0u) == CHEETAH_BAD_ALIGNMENT);
            CHECK(cheetah_plan_verify(plan, S, co.data(), cr.data(), mis_ws, 4096u) == CHEETAH_BAD_ALIGNMENT);

            // 2c. decode_ex with s > R and (NULL, 0) workspace MUST return NEED_MORE_DATA!
            std::vector<const void*> co_many = co;
            for (uint32_t i = 0u; i <= R; ++i) co_many[i] = nullptr;
            CHECK(cheetah_plan_decode_ex(plan, S, co_many.data(), cr.data(), nullptr, nullptr,
                                         CHEETAH_DECODE_DATA_ONLY, nullptr, 0u) == CHEETAH_NEED_MORE_DATA);
            CHECK(cheetah_plan_decode(plan, S, co_many.data(), cr.data(), nullptr, nullptr, 0u) ==
                  CHEETAH_NEED_MORE_DATA);

            cheetah_plan_destroy(plan);
        }

        // 2b. R == 0 plan (10+0): (NULL, >0) -> INVALID_ARGUMENT; (void*)1 -> BAD_ALIGNMENT!
        {
            const uint32_t K = 10u;
            CheetahOptions opts = cheetah_options_default();
            CheetahPlan* plan0 = nullptr;
            CHECK(cheetah_plan_create(K, 0u, S, &opts, &plan0) == CHEETAH_SUCCESS);
            cheetah::AlignedBuffer orig_s(K * S);
            std::vector<const void*> co(K);
            std::vector<void*> mo(K);
            for (uint32_t i = 0u; i < K; ++i) {
                fill_deterministic(orig_s.data() + i * S, S, 0xA000u + i);
                co[i] = orig_s.data() + i * S;
                mo[i] = orig_s.data() + i * S;
            }
            CHECK(cheetah_plan_encode(plan0, S, co.data(), nullptr, nullptr, 0u) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_encode(plan0, S, co.data(), nullptr, nullptr, 4096u) == CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_encode(plan0, S, co.data(), nullptr, mis_ws, 0u) == CHEETAH_BAD_ALIGNMENT);
            CHECK(cheetah_plan_encode(plan0, S, co.data(), nullptr, mis_ws, 64u) == CHEETAH_BAD_ALIGNMENT);

            CHECK(cheetah_plan_decode(plan0, S, co.data(), nullptr, nullptr, nullptr, 0u) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_decode(plan0, S, co.data(), nullptr, nullptr, nullptr, 4096u) == CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_decode(plan0, S, co.data(), nullptr, nullptr, mis_ws, 0u) == CHEETAH_BAD_ALIGNMENT);
            CHECK(cheetah_plan_decode_ex(plan0, S, co.data(), nullptr, nullptr, nullptr,
                                         CHEETAH_DECODE_DATA_ONLY, mis_ws, 64u) == CHEETAH_BAD_ALIGNMENT);

            auto mo_er0 = mo; mo_er0[0] = nullptr;
            uint32_t idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
            CheetahErrorReport rep = make_rep(idx, 4u);
            CHECK(cheetah_plan_correct(plan0, S, mo_er0.data(), nullptr, nullptr, nullptr,
                                       CHEETAH_CORRECT_DATA_ONLY, &rep, nullptr, 4096u) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            CHECK(cheetah_plan_correct(plan0, S, mo_er0.data(), nullptr, nullptr, nullptr,
                                       CHEETAH_CORRECT_DATA_ONLY, &rep, mis_ws, 64u) == CHEETAH_BAD_ALIGNMENT);
            verify_rep_untouched(rep, idx, 4u);

            cheetah_plan_destroy(plan0);
        }
    }

    // ========================================================================
    // 3. & , P1-2, P2s: C++20 Wrapper Hardening (include/cheetah.hpp)
    // ========================================================================
    {
        auto expect_logic_err = [](auto&& fn) {
            bool threw = false;
            try { (void)fn(); } catch (const std::logic_error&) { threw = true; }
            CHECK(threw);
        };
        auto expect_invalid_arg = [](auto&& fn) {
            bool threw = false;
            try { (void)fn(); } catch (const std::invalid_argument&) { threw = true; }
            CHECK(threw);
        };
        auto expect_runtime_err = [](auto&& fn) {
            bool threw = false;
            try { (void)fn(); } catch (const std::runtime_error&) { threw = true; }
            CHECK(threw);
        };

        // 3a. make_*_workspace factories MUST throw on uninitialized/moved-from Codec,
        //     invalid S (0, 63, SIZE_MAX), and R==0 verify/correct!
        cheetah::Codec empty_codec;
        cheetah::Codec src_codec(10u, 4u, 256u);
        cheetah::Codec dst_codec(std::move(src_codec));
        for (const cheetah::Codec* bad_c : {&empty_codec, &src_codec}) {
            expect_logic_err([&] { return bad_c->make_workspace(256u); });
            expect_logic_err([&] { return bad_c->make_verify_workspace(256u); });
            expect_logic_err([&] { return bad_c->make_verify_workspace_raw(256u); });
            expect_logic_err([&] { return bad_c->make_correct_workspace(256u); });
            expect_logic_err([&] { return bad_c->make_correct_workspace_raw(256u); });
        }

        CHECK(dst_codec.granularity() == 1u);
        CHECK(dst_codec.make_workspace(63u).size() == dst_codec.workspace_bytes(63u));
        for (size_t bad_s : {size_t{0u}, std::numeric_limits<size_t>::max()}) {
            expect_invalid_arg([&] { return dst_codec.make_workspace(bad_s); });
            expect_invalid_arg([&] { return dst_codec.make_verify_workspace(bad_s); });
            expect_invalid_arg([&] { return dst_codec.make_verify_workspace_raw(bad_s); });
            expect_invalid_arg([&] { return dst_codec.make_correct_workspace(bad_s); });
            expect_invalid_arg([&] { return dst_codec.make_correct_workspace_raw(bad_s); });
        }
        {
            cheetah::Codec gf16_c(300u, 4u, 256u);
            CHECK(gf16_c.granularity() == 2u);
            expect_invalid_arg([&] { return gf16_c.make_workspace(63u); });
            expect_invalid_arg([&] { return gf16_c.make_verify_workspace(63u); });
            expect_invalid_arg([&] { return gf16_c.make_correct_workspace(63u); });
        }

        cheetah::Codec codec_r0(10u, 0u, 256u);
        CHECK(codec_r0.make_workspace(256u).size() == 0u);
        expect_runtime_err([&] { return codec_r0.make_verify_workspace(256u); });
        expect_runtime_err([&] { return codec_r0.make_verify_workspace_raw(256u); });
        expect_runtime_err([&] { return codec_r0.make_correct_workspace(256u); });
        expect_runtime_err([&] { return codec_r0.make_correct_workspace_raw(256u); });

        // 3b. Short fixed-extent C-arrays MUST hit the size-checked range overload (NOT raw pointer decay!)
        const uint32_t K = 10u, R = 4u;
        const size_t S = 128u;
        cheetah::Codec c(K, R, S);
        cheetah::Workspace ews = c.make_workspace(S);
        cheetah::Workspace vws = c.make_verify_workspace(S);
        cheetah::Workspace cws = c.make_correct_workspace(S);
        cheetah::AlignedBuffer orig_s(K * S), rec_s(R * S), out_d(K * S), out_p(R * S);
        const void* full_co[10];
        void* full_mo[10];
        const void* full_cr[4];
        void* full_mr[4];
        void* full_od[10];
        void* full_op[4];
        for (uint32_t i = 0u; i < K; ++i) {
            fill_deterministic(orig_s.data() + i * S, S, 0xCA10u + i);
            full_co[i] = orig_s.data() + i * S;
            full_mo[i] = orig_s.data() + i * S;
            full_od[i] = out_d.data() + i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            full_mr[r] = rec_s.data() + r * S;
            full_cr[r] = full_mr[r];
            full_op[r] = out_p.data() + r * S;
        }
        // Full exact-extent C-arrays MUST succeed!
        CHECK(c.encode(S, full_co, full_mr, ews) == CHEETAH_SUCCESS);
        CHECK(c.verify(S, full_co, full_cr, vws) == CHEETAH_SUCCESS);

        // Short fixed-extent C-arrays (size 1 != K or R) MUST return INVALID_ARGUMENT with zero OOB reads!
        const void* const short_co[1] = {orig_s.data()};
        void* const short_mo[1] = {orig_s.data()};
        const void* const short_cr[1] = {rec_s.data()};
        void* const short_mr[1] = {rec_s.data()};
        void* const short_od[1] = {out_d.data()};
        uint32_t idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};
        CheetahErrorReport rep = make_rep(idx, 4u);

        CHECK(c.encode(S, short_co, full_mr, ews) == CHEETAH_INVALID_ARGUMENT);
        CHECK(c.encode(S, full_co, short_mr, ews) == CHEETAH_INVALID_ARGUMENT);
        CHECK(c.verify(S, short_co, full_cr, vws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(c.verify(S, full_co, short_cr, vws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(c.decode(S, short_co, full_cr, full_od, ews) == CHEETAH_INVALID_ARGUMENT);
        CHECK(c.decode_all(S, short_co, full_cr, full_od, full_op, ews) == CHEETAH_INVALID_ARGUMENT);
        rep = make_rep(idx, 4u);
        CHECK(c.locate(S, short_co, full_cr, &rep, cws) == CHEETAH_INVALID_ARGUMENT);
        verify_rep_untouched(rep, idx, 4u);
        rep = make_rep(idx, 4u);
        CHECK(c.correct(S, short_mo, full_cr, full_od, &rep, cws) == CHEETAH_INVALID_ARGUMENT);
        verify_rep_untouched(rep, idx, 4u);
        rep = make_rep(idx, 4u);
        CHECK(c.correct(S, full_mo, full_cr, short_od, &rep, cws) == CHEETAH_INVALID_ARGUMENT);
        verify_rep_untouched(rep, idx, 4u);
        rep = make_rep(idx, 4u);
        CHECK(c.correct(S, short_mo, full_mr, full_od, full_op, CHEETAH_CORRECT_ALL, &rep, cws) ==
              CHEETAH_INVALID_ARGUMENT);
        verify_rep_untouched(rep, idx, 4u);

        // 3c. Codec::decode & decode_all MUST NOT read non-erased destination entries
        //     (hardware-enforced with PROT_NONE guard page on non-erased slots [1..K-1] / [1..R-1]!).
        {
            std::vector<const uint8_t*> dec_o(K), dec_r(R);
            for (uint32_t i = 0u; i < K; ++i) dec_o[i] = orig_s.data() + i * S;
            for (uint32_t r = 0u; r < R; ++r) dec_r[r] = rec_s.data() + r * S;
            dec_o[0] = nullptr;
            dec_r[0] = nullptr;
            std::memset(out_d.data(), 0xCC, S);
            std::memset(out_p.data(), 0xCC, S);

#if defined(__unix__) || defined(__APPLE__)
            const long ps_raw = ::sysconf(_SC_PAGESIZE);
            const size_t ps = (ps_raw > 0) ? static_cast<size_t>(ps_raw) : size_t{4096u};
            void* map_d = ::mmap(nullptr, 2u * ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            void* map_p = ::mmap(nullptr, 2u * ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            CHECK(map_d != MAP_FAILED && map_p != MAP_FAILED);
            CHECK(::mprotect(static_cast<uint8_t*>(map_d) + ps, ps, PROT_NONE) == 0);
            CHECK(::mprotect(static_cast<uint8_t*>(map_p) + ps, ps, PROT_NONE) == 0);
            // Place entry [0] as the final pointer of page 0; entries [1..] lie in PROT_NONE page 1!
            uint8_t** guard_od = reinterpret_cast<uint8_t**>(static_cast<uint8_t*>(map_d) + ps) - 1;
            uint8_t** guard_op = reinterpret_cast<uint8_t**>(static_cast<uint8_t*>(map_p) + ps) - 1;
            guard_od[0] = out_d.data();
            guard_op[0] = out_p.data();
            std::span<uint8_t*> sp_od(guard_od, K);
            std::span<uint8_t*> sp_op(guard_op, R);
            {
                ScopedZeroAllocCheck guard("decode_prot_none_nonerased_dest");
                CHECK(c.decode(S, dec_o, dec_r, sp_od, ews) == CHEETAH_SUCCESS);
            }
            CHECK(std::memcmp(out_d.data(), orig_s.data(), S) == 0);
            std::memset(out_d.data(), 0xCC, S);
            std::memset(out_p.data(), 0xCC, S);
            {
                ScopedZeroAllocCheck guard("decode_all_prot_none_nonerased_dest");
                CHECK(c.decode_all(S, dec_o, dec_r, sp_od, sp_op, ews) == CHEETAH_SUCCESS);
            }
            CHECK(std::memcmp(out_d.data(), orig_s.data(), S) == 0);
            CHECK(std::memcmp(out_p.data(), rec_s.data(), S) == 0);
            ::munmap(map_d, 2u * ps);
            ::munmap(map_p, 2u * ps);
#else
            std::vector<uint8_t*> poison_od(K, reinterpret_cast<uint8_t*>(uintptr_t{1u}));
            std::vector<uint8_t*> poison_op(R, reinterpret_cast<uint8_t*>(uintptr_t{1u}));
            poison_od[0] = out_d.data();
            poison_op[0] = out_p.data();
            {
                ScopedZeroAllocCheck guard("decode_poison_nonerased_dest");
                CHECK(c.decode(S, dec_o, dec_r, poison_od, ews) == CHEETAH_SUCCESS);
            }
            CHECK(std::memcmp(out_d.data(), orig_s.data(), S) == 0);
            {
                ScopedZeroAllocCheck guard("decode_all_poison_nonerased_dest");
                CHECK(c.decode_all(S, dec_o, dec_r, poison_od, poison_op, ews) == CHEETAH_SUCCESS);
            }
            CHECK(std::memcmp(out_d.data(), orig_s.data(), S) == 0);
            CHECK(std::memcmp(out_p.data(), rec_s.data(), S) == 0);
#endif
        }

        // 3g. Literal nullptr optional destination ranges on C++20 Codec::correct +
        //     hostile custom (size > 0, data == nullptr) range -> INVALID_ARGUMENT!
        {
            std::vector<uint8_t*> mo_v(K), mr_v(R);
            std::vector<const uint8_t*> cr_v(R);
            for (uint32_t i = 0u; i < K; ++i) mo_v[i] = orig_s.data() + i * S;
            for (uint32_t r = 0u; r < R; ++r) { mr_v[r] = rec_s.data() + r * S; cr_v[r] = mr_v[r]; }

            // Literal nullptr destinations on 3-arg DATA_ONLY, 4-arg CORRECT_ALL, and LOCATE_ONLY!
            rep = make_rep(idx, 4u);
            CHECK(c.correct(S, mo_v, cr_v, nullptr, &rep, cws) == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 0u && rep.num_erasures == 0u);

            rep = make_rep(idx, 4u);
            CHECK(c.correct(S, mo_v, mr_v, nullptr, nullptr, CHEETAH_CORRECT_ALL, &rep, cws) == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 0u && rep.num_erasures == 0u);

            auto mo_er_v = mo_v; mo_er_v[0] = nullptr;
            auto mr_er_v = mr_v; mr_er_v[0] = nullptr;
            rep = make_rep(idx, 4u);
            CHECK(c.correct(S, mo_er_v, mr_er_v, nullptr, nullptr, CHEETAH_CORRECT_LOCATE_ONLY, &rep, cws) ==
                  CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 0u && rep.num_erasures == 2u);

            // Hostile custom range with size() == K > 0 and data() == nullptr -> INVALID_ARGUMENT (zero null deref!)
            struct NullDataConstRange {
                size_t n;
                const uint8_t* const* data() const noexcept { return nullptr; }
                size_t size() const noexcept { return n; }
            };
            struct NullDataMutRange {
                size_t n;
                uint8_t* const* data() const noexcept { return nullptr; }
                size_t size() const noexcept { return n; }
            };
            NullDataConstRange null_orig{K};
            NullDataMutRange null_mut_orig{K};
            std::vector<uint8_t*> od_v(K), op_v(R);
            for (uint32_t i = 0u; i < K; ++i) od_v[i] = out_d.data() + i * S;
            for (uint32_t r = 0u; r < R; ++r) op_v[r] = out_p.data() + r * S;

            CHECK(c.encode(S, null_orig, mr_v, ews) == CHEETAH_INVALID_ARGUMENT);
            CHECK(c.decode(S, null_orig, cr_v, od_v, ews) == CHEETAH_INVALID_ARGUMENT);
            CHECK(c.decode_all(S, null_orig, cr_v, od_v, op_v, ews) == CHEETAH_INVALID_ARGUMENT);
            CHECK(c.verify(S, null_orig, cr_v, vws) == CHEETAH_INVALID_ARGUMENT);
            rep = make_rep(idx, 4u);
            CHECK(c.locate(S, null_orig, cr_v, &rep, cws) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            rep = make_rep(idx, 4u);
            CHECK(c.correct(S, null_mut_orig, cr_v, od_v, &rep, cws) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            rep = make_rep(idx, 4u);
            CHECK(c.correct(S, null_mut_orig, mr_v, od_v, op_v, CHEETAH_CORRECT_ALL, &rep, cws) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);

            // Wrapping custom pointer-table range (base near UINTPTR_MAX, size() == K) -> INVALID_ARGUMENT
            // without ever dereferencing the wrapping table (incl. mixed direct/typed locate & correct!).
            struct WrappingConstVoidRange {
                size_t n;
                const void* const* data() const noexcept {
                    return reinterpret_cast<const void* const*>(
                        std::numeric_limits<uintptr_t>::max() - sizeof(void*) + 1u);
                }
                size_t size() const noexcept { return n; }
            };
            struct WrappingMutVoidRange {
                size_t n;
                void* const* data() const noexcept {
                    return reinterpret_cast<void* const*>(
                        std::numeric_limits<uintptr_t>::max() - sizeof(void*) + 1u);
                }
                size_t size() const noexcept { return n; }
            };
            WrappingConstVoidRange wrap_const_orig{K};
            WrappingMutVoidRange wrap_mut_orig{K};
            CHECK(c.encode(S, wrap_const_orig, mr_v, ews) == CHEETAH_INVALID_ARGUMENT);
            CHECK(c.decode(S, wrap_const_orig, cr_v, od_v, ews) == CHEETAH_INVALID_ARGUMENT);
            CHECK(c.verify(S, wrap_const_orig, cr_v, vws) == CHEETAH_INVALID_ARGUMENT);
            rep = make_rep(idx, 4u);
            CHECK(c.locate(S, wrap_const_orig, cr_v, &rep, cws) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            rep = make_rep(idx, 4u);
            CHECK(c.correct(S, wrap_mut_orig, cr_v, od_v, &rep, cws) == CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);
            rep = make_rep(idx, 4u);
            CHECK(c.correct(S, wrap_mut_orig, mr_v, od_v, op_v, CHEETAH_CORRECT_ALL, &rep, cws) ==
                  CHEETAH_INVALID_ARGUMENT);
            verify_rep_untouched(rep, idx, 4u);

            // Mixed-invalid C++20 precedence: s <= R, s_D > 0, misaligned erased out_orig_raw[0]
            // takes precedence (BAD_ALIGNMENT) over out_report overlapping parity dest table out_rec_raw!
            {
                std::vector<uint8_t*> mo_e1 = mo_v;
                mo_e1[0] = nullptr;
                std::vector<uint8_t*> od_mis = od_v;
                od_mis[0] = out_d.data() + 1u;  // 1B misaligned
                union {
                    CheetahErrorReport rep_slot;
                    uint8_t* ptrs[8];
                } op_alias{};
                op_alias.rep_slot = make_rep(idx, 4u);
                const CheetahErrorReport saved_rep = op_alias.rep_slot;
                std::span<uint8_t*> sp_op_alias(op_alias.ptrs, R);
                CHECK(c.correct(S, mo_e1, mr_v, od_mis, sp_op_alias, CHEETAH_CORRECT_ALL,
                                &op_alias.rep_slot, cws) == CHEETAH_INVALID_ARGUMENT);
                CHECK(std::memcmp(&op_alias.rep_slot, &saved_rep, sizeof(CheetahErrorReport)) == 0);
            }
        }

        // 3d. AlignedBuffer::ensure(SIZE_MAX) strong exception safety (old buffer & bytes preserved!)
        {
            cheetah::AlignedBuffer ab(256u);
            fill_deterministic(ab.data(), 256u, 0x5AFE01u);
            std::vector<uint8_t> saved(ab.data(), ab.data() + 256u);
            bool threw_bad_alloc = false;
            try {
                ab.ensure(std::numeric_limits<size_t>::max());
            } catch (const std::bad_alloc&) {
                threw_bad_alloc = true;
            }
            CHECK(threw_bad_alloc);
            CHECK(ab.size() == 256u && ab.data() != nullptr);
            CHECK(std::memcmp(ab.data(), saved.data(), 256u) == 0);
        }

        // 3e. Invalid correct_flags = 4 on raw/unstaged Workspace returns INVALID_ARGUMENT with 0 allocs!
        {
            cheetah::Workspace raw_cws = c.make_correct_workspace_raw(S);
            std::vector<uint8_t*> mo_v(K), mr_v(R), od_v(K), op_v(R);
            for (uint32_t i = 0u; i < K; ++i) { mo_v[i] = orig_s.data() + i * S; od_v[i] = out_d.data() + i * S; }
            for (uint32_t r = 0u; r < R; ++r) { mr_v[r] = rec_s.data() + r * S; op_v[r] = out_p.data() + r * S; }
            rep = make_rep(idx, 4u);
            {
                ScopedZeroAllocCheck guard("invalid_correct_flags_early_return");
                CHECK(c.correct(S, mo_v, mr_v, od_v, op_v, 4u, &rep, raw_cws) == CHEETAH_INVALID_ARGUMENT);
            }
            verify_rep_untouched(rep, idx, 4u);
        }

        // 3f. Throwing custom contiguous pointer range MUST NOT call std::terminate!
        {
            struct ThrowingRange {
                const uint8_t* dummy = nullptr;
                const uint8_t* const* data() const { return &dummy; }
                size_t size() const { throw std::runtime_error("hostile_range_size"); }
            };
            ThrowingRange tr{};
            std::vector<uint8_t*> mr_v(R);
            for (uint32_t r = 0u; r < R; ++r) mr_v[r] = rec_s.data() + r * S;
            bool handled_without_terminate = false;
            try {
                const CheetahResult rc = c.encode(S, tr, mr_v, ews);
                handled_without_terminate = (rc != CHEETAH_SUCCESS);
            } catch (const std::runtime_error&) {
                handled_without_terminate = true;
            }
            CHECK(handled_without_terminate);
        }

        // 3h. (#602/#605):
        //     (1) C++20 range Codec::correct on s > R (both R > 0 and R == 0, DATA_ONLY & CORRECT_ALL):
        //         out_report / error_indices overlapping supplied recovered_* backing pointer tables -> INVALID_ARGUMENT
        //         (0 mutations, 0 allocs), while disjoint PROT_NONE destination tables stay completely unread -> NEED_MORE_DATA!
        //     (2) Mixed-invalid precedence in cheetah_plan_correct: BAD_ALIGNMENT on erased dest & WORKSPACE_TOO_SMALL
        //         MUST beat plan-overlap INVALID_ARGUMENT (and valid alignment/ws still rejects plan-overlap cleanly!).
        {
            union alignas(64) OutTableRepOverlap {
                CheetahErrorReport rep;
                uint32_t idx[32];
                uint8_t* ptrs[16];
            };
            OutTableRepOverlap ov{};
            std::vector<uint8_t*> mo_er(K), mr_er(R);
            std::vector<const uint8_t*> cr_er(R);
            for (uint32_t i = 0u; i < K; ++i) mo_er[i] = (i < 5u) ? nullptr : (orig_s.data() + i * S);  // s = 5 > R = 4
            for (uint32_t r = 0u; r < R; ++r) { mr_er[r] = rec_s.data() + r * S; cr_er[r] = mr_er[r]; }
            std::vector<uint8_t*> od_ok(K), op_ok(R);
            for (uint32_t i = 0u; i < K; ++i) od_ok[i] = out_d.data() + i * S;
            for (uint32_t r = 0u; r < R; ++r) op_ok[r] = out_p.data() + r * S;
            std::span<uint8_t*> ov_k(ov.ptrs, K);
            std::span<uint8_t*> ov_r(ov.ptrs, R);
            uint32_t s_idx[4] = {kRepSentIdx, kRepSentIdx, kRepSentIdx, kRepSentIdx};

            // R > 0 (10+4, s = 5 > 4): report & error_indices vs recovered_original / recovered_recovery tables
            ov.rep = make_rep(s_idx, 4u);
            {
                ScopedZeroAllocCheck guard("sr_cpp_data_only_rep_ov_out_d_tbl");
                CHECK(c.correct(S, mo_er, cr_er, ov_k, &ov.rep, cws) == CHEETAH_INVALID_ARGUMENT);
            }
            verify_rep_untouched(ov.rep, s_idx, 4u);

            for (int i = 0; i < 4; ++i) ov.idx[i] = kRepSentIdx;
            rep = make_rep(ov.idx, 4u);
            {
                ScopedZeroAllocCheck guard("sr_cpp_data_only_idx_ov_out_d_tbl");
                CHECK(c.correct(S, mo_er, cr_er, ov_k, &rep, cws) == CHEETAH_INVALID_ARGUMENT);
            }
            verify_rep_untouched(rep, ov.idx, 4u);

            ov.rep = make_rep(s_idx, 4u);
            {
                ScopedZeroAllocCheck guard("sr_cpp_all_rep_ov_out_d_tbl");
                CHECK(c.correct(S, mo_er, mr_er, ov_k, op_ok, CHEETAH_CORRECT_ALL, &ov.rep, cws) ==
                      CHEETAH_INVALID_ARGUMENT);
            }
            verify_rep_untouched(ov.rep, s_idx, 4u);

            ov.rep = make_rep(s_idx, 4u);
            {
                ScopedZeroAllocCheck guard("sr_cpp_all_rep_ov_out_p_tbl");
                CHECK(c.correct(S, mo_er, mr_er, od_ok, ov_r, CHEETAH_CORRECT_ALL, &ov.rep, cws) ==
                      CHEETAH_INVALID_ARGUMENT);
            }
            verify_rep_untouched(ov.rep, s_idx, 4u);

            for (int i = 0; i < 4; ++i) ov.idx[i] = kRepSentIdx;
            rep = make_rep(ov.idx, 4u);
            {
                ScopedZeroAllocCheck guard("sr_cpp_all_idx_ov_out_p_tbl");
                CHECK(c.correct(S, mo_er, mr_er, od_ok, ov_r, CHEETAH_CORRECT_ALL, &rep, cws) ==
                      CHEETAH_INVALID_ARGUMENT);
            }
            verify_rep_untouched(rep, ov.idx, 4u);

            // R == 0 (10+0, s = 1 > 0): report & error_indices vs recovered_original backing pointer table
            {
                cheetah::Workspace ws0 = codec_r0.make_workspace(S);
                std::vector<uint8_t*> mo0(K);
                for (uint32_t i = 0u; i < K; ++i) mo0[i] = (i == 0u) ? nullptr : (orig_s.data() + i * S);
                std::span<const uint8_t*> empty_cr{};
                std::span<uint8_t*> empty_mr{};
                ov.rep = make_rep(s_idx, 4u);
                CHECK(codec_r0.correct(S, mo0, empty_cr, ov_k, &ov.rep, ws0) == CHEETAH_INVALID_ARGUMENT);
                verify_rep_untouched(ov.rep, s_idx, 4u);

                for (int i = 0; i < 4; ++i) ov.idx[i] = kRepSentIdx;
                rep = make_rep(ov.idx, 4u);
                CHECK(codec_r0.correct(S, mo0, empty_cr, ov_k, &rep, ws0) == CHEETAH_INVALID_ARGUMENT);
                verify_rep_untouched(rep, ov.idx, 4u);

                ov.rep = make_rep(s_idx, 4u);
                CHECK(codec_r0.correct(S, mo0, empty_mr, ov_k, empty_mr, CHEETAH_CORRECT_ALL, &ov.rep, ws0) ==
                      CHEETAH_INVALID_ARGUMENT);
                verify_rep_untouched(ov.rep, s_idx, 4u);

                // Disjoint PROT_NONE destination pointer tables on s > R MUST NEVER be read (-> NEED_MORE_DATA)!
#if defined(__unix__) || defined(__APPLE__)
                const long ps_raw = ::sysconf(_SC_PAGESIZE);
                const size_t ps = (ps_raw > 0) ? static_cast<size_t>(ps_raw) : size_t{4096u};
                void* pnone_d = ::mmap(nullptr, ps, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                void* pnone_p = ::mmap(nullptr, ps, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                CHECK(pnone_d != MAP_FAILED && pnone_p != MAP_FAILED);
                std::span<uint8_t*> sp_none_d(static_cast<uint8_t**>(pnone_d), K);
                std::span<uint8_t*> sp_none_p(static_cast<uint8_t**>(pnone_p), R);

                rep = make_rep(s_idx, 4u);
                {
                    ScopedZeroAllocCheck guard("sr_cpp_disjoint_prot_none_data_only");
                    CHECK(c.correct(S, mo_er, cr_er, sp_none_d, &rep, cws) == CHEETAH_NEED_MORE_DATA);
                }
                CHECK(rep.num_errors == 0u && rep.num_erasures == 5u && rep.flags_out == 0u);
                CHECK(s_idx[0] == kRepSentIdx);

                rep = make_rep(s_idx, 4u);
                {
                    ScopedZeroAllocCheck guard("sr_cpp_disjoint_prot_none_all");
                    CHECK(c.correct(S, mo_er, mr_er, sp_none_d, sp_none_p, CHEETAH_CORRECT_ALL, &rep, cws) ==
                          CHEETAH_NEED_MORE_DATA);
                }
                CHECK(rep.num_errors == 0u && rep.num_erasures == 5u && rep.flags_out == 0u);
                CHECK(s_idx[0] == kRepSentIdx);

                rep = make_rep(s_idx, 4u);
                CHECK(codec_r0.correct(S, mo0, empty_cr, sp_none_d, &rep, ws0) == CHEETAH_NEED_MORE_DATA);
                CHECK(rep.num_errors == 0u && rep.num_erasures == 1u && rep.flags_out == 0u);
                CHECK(s_idx[0] == kRepSentIdx);

                ::munmap(pnone_d, ps);
                ::munmap(pnone_p, ps);
#endif
            }

            // (2) Mixed-invalid precedence in cheetah_plan_correct:
            //     (a) BAD_ALIGNMENT on erased destination beats plan-overlapping error_indices;
            //     (b) WORKSPACE_TOO_SMALL beats plan-overlapping writable shard;
            //     (c) With valid alignment & workspace, both plan-overlap cases return INVALID_ARGUMENT cleanly!
            {
                const CheetahPlan* plan_p = c.handle();
                const size_t cor_wsb = c.correct_workspace_bytes(S);
                CHECK(plan_p != nullptr && cor_wsb > 0u);
                void* mo1[10];
                void* mr1[4];
                void* od_mis[10];
                void* od_ok_raw[10];
                for (uint32_t i = 0u; i < K; ++i) {
                    mo1[i] = (i == 0u) ? nullptr : static_cast<void*>(orig_s.data() + i * S);
                    od_mis[i] = static_cast<void*>(out_d.data() + i * S);
                    od_ok_raw[i] = static_cast<void*>(out_d.data() + i * S);
                }
                for (uint32_t r = 0u; r < R; ++r) mr1[r] = static_cast<void*>(rec_s.data() + r * S);
                od_mis[0] = static_cast<void*>(out_d.data() + 1u);  // 1B misaligned erased destination

                uint32_t* plan_idx = reinterpret_cast<uint32_t*>(const_cast<CheetahPlan*>(plan_p));
                CheetahErrorReport plan_rep = make_rep(plan_idx, 4u);
                CHECK(cheetah_plan_correct(plan_p, S, mo1, mr1, od_mis, nullptr, CHEETAH_CORRECT_DATA_ONLY,
                                           &plan_rep, cws.data(), cor_wsb) == CHEETAH_INVALID_ARGUMENT);
                CHECK(plan_rep.num_errors == kRepSentErr && plan_rep.num_erasures == kRepSentEra &&
                      plan_rep.flags_out == kRepSentFlg);

                // With aligned erased destination, plan-overlapping error_indices -> INVALID_ARGUMENT!
                CHECK(cheetah_plan_correct(plan_p, S, mo1, mr1, od_ok_raw, nullptr, CHEETAH_CORRECT_DATA_ONLY,
                                           &plan_rep, cws.data(), cor_wsb) == CHEETAH_INVALID_ARGUMENT);
                CHECK(plan_rep.num_errors == kRepSentErr && plan_rep.num_erasures == kRepSentEra &&
                      plan_rep.flags_out == kRepSentFlg);

                // 64B-aligned span overlapping CheetahPlan as writable erased destination or surviving shard:
                // short workspace (cor_wsb - 1) MUST return WORKSPACE_TOO_SMALL before plan-overlap INVALID_ARGUMENT!
                const uintptr_t plan_addr = reinterpret_cast<uintptr_t>(plan_p);
                void* plan_aligned_shard = reinterpret_cast<void*>(plan_addr & ~uintptr_t{63u});
                void* od_plan[10];
                void* mo_plan[10];
                for (uint32_t i = 0u; i < K; ++i) {
                    od_plan[i] = od_ok_raw[i];
                    mo_plan[i] = static_cast<void*>(orig_s.data() + i * S);
                }
                od_plan[0] = plan_aligned_shard;
                mo_plan[0] = plan_aligned_shard;

                rep = make_rep(s_idx, 4u);
                CHECK(cheetah_plan_correct(plan_p, S, mo1, mr1, od_plan, nullptr, CHEETAH_CORRECT_DATA_ONLY,
                                           &rep, cws.data(), cor_wsb - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);
                verify_rep_untouched(rep, s_idx, 4u);

                rep = make_rep(s_idx, 4u);
                CHECK(cheetah_plan_correct(plan_p, S, mo1, mr1, od_plan, nullptr, CHEETAH_CORRECT_DATA_ONLY,
                                           &rep, cws.data(), cor_wsb) == CHEETAH_INVALID_ARGUMENT);
                verify_rep_untouched(rep, s_idx, 4u);

                rep = make_rep(s_idx, 4u);
                CHECK(cheetah_plan_correct(plan_p, S, mo_plan, mr1, od_ok_raw, nullptr, CHEETAH_CORRECT_DATA_ONLY,
                                           &rep, cws.data(), cor_wsb - 1u) == CHEETAH_WORKSPACE_TOO_SMALL);
                verify_rep_untouched(rep, s_idx, 4u);

                rep = make_rep(s_idx, 4u);
                CHECK(cheetah_plan_correct(plan_p, S, mo_plan, mr1, od_ok_raw, nullptr, CHEETAH_CORRECT_DATA_ONLY,
                                           &rep, cws.data(), cor_wsb) == CHEETAH_INVALID_ARGUMENT);
                verify_rep_untouched(rep, s_idx, 4u);

                // Plan itself remains 100% intact and functional after all hostile overlap attempts!
                CHECK(c.verify(S, full_co, full_cr, vws) == CHEETAH_SUCCESS);
            }
        }
    }

    std::printf("[PASS] Adversarial API-misuse red-team suite (overlap/alias/wraparound, W>256 0-alloc, dedup, R=0/0B-WS, C++20 factories/arrays/exceptions)\n");
}

void test_shard_ec_solver_v2() {
    auto splitmix64_local = [](uint64_t& x) noexcept -> uint64_t {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };

    auto run_case = [&](uint32_t K, uint32_t R, size_t S, uint32_t e, uint32_t s,
                        uint32_t force_era_slot, uint32_t force_err_slot,
                        CheetahCpuIsa isa, uint64_t seed, uint32_t num_threads = 1u) {
        CheetahOptions opts = cheetah_options_default();
        opts.num_threads = num_threads;
        opts.cpu_isa = isa;
        CheetahPlan* plan = nullptr;
        CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);

        const size_t enc_ws = cheetah_plan_workspace_bytes(plan, S);
        const size_t cor_ws = cheetah_plan_correct_workspace_bytes(plan, S);
        const size_t ws_bytes = std::max(enc_ws, cor_ws);
        cheetah::AlignedBuffer ws(ws_bytes);
        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
        cheetah::AlignedBuffer par_slab(static_cast<size_t>(R) * S);
        cheetah::AlignedBuffer rec_slab(static_cast<size_t>(s > 0u ? s : 1u) * S);

        uint64_t rng = seed;
        for (size_t i = 0u; i < static_cast<size_t>(K) * S; i += 8u) {
            const uint64_t v = splitmix64_local(rng);
            std::memcpy(orig_slab.data() + i, &v, 8u);
        }
        std::vector<const void*> orig_c(K);
        std::vector<void*> par_m(R);
        for (uint32_t i = 0u; i < K; ++i) orig_c[i] = orig_slab.data() + static_cast<size_t>(i) * S;
        for (uint32_t i = 0u; i < R; ++i) par_m[i] = par_slab.data() + static_cast<size_t>(i) * S;
        CHECK(cheetah_plan_encode(plan, S, orig_c.data(), par_m.data(), ws.data(), ws_bytes) == CHEETAH_SUCCESS);

        const uint32_t N = K + R;
        std::vector<uint32_t> era;
        std::vector<uint32_t> err;
        std::vector<uint8_t> used(N, 0u);
        if (force_era_slot < N && s > 0u) {
            era.push_back(force_era_slot);
            used[force_era_slot] = 1u;
        }
        if (force_err_slot < N && e > 0u && !used[force_err_slot]) {
            err.push_back(force_err_slot);
            used[force_err_slot] = 1u;
        }
        std::vector<uint32_t> pool_idx;
        pool_idx.reserve(N);
        for (uint32_t i = 0u; i < N; ++i) {
            if (!used[i]) pool_idx.push_back(i);
        }
        const size_t need_more = (s - era.size()) + (e - err.size());
        for (size_t i = 0u; i < need_more; ++i) {
            const size_t j = i + static_cast<size_t>(splitmix64_local(rng) % (pool_idx.size() - i));
            std::swap(pool_idx[i], pool_idx[j]);
        }
        size_t cursor = 0u;
        while (era.size() < s) era.push_back(pool_idx[cursor++]);
        while (err.size() < e) err.push_back(pool_idx[cursor++]);
        std::sort(era.begin(), era.end());
        std::sort(err.begin(), err.end());

        std::vector<uint8_t> saved_orig(orig_slab.data(), orig_slab.data() + static_cast<size_t>(K) * S);
        std::vector<uint8_t> saved_par(par_slab.data(), par_slab.data() + static_cast<size_t>(R) * S);

        std::vector<void*> cor_orig(K);
        std::vector<void*> cor_par(R);
        std::vector<void*> rec_orig(K, nullptr);
        std::vector<void*> rec_par(R, nullptr);
        for (uint32_t i = 0u; i < K; ++i) cor_orig[i] = orig_slab.data() + static_cast<size_t>(i) * S;
        for (uint32_t i = 0u; i < R; ++i) cor_par[i] = par_slab.data() + static_cast<size_t>(i) * S;
        uint32_t rpos = 0u;
        for (uint32_t sl : era) {
            if (sl < K) {
                cor_orig[sl] = nullptr;
                rec_orig[sl] = rec_slab.data() + static_cast<size_t>(rpos++) * S;
            } else {
                cor_par[sl - K] = nullptr;
                rec_par[sl - K] = rec_slab.data() + static_cast<size_t>(rpos++) * S;
            }
        }
        for (size_t idx = 0u; idx < err.size(); ++idx) {
            const uint32_t sl = err[idx];
            uint8_t* ptr = (sl < K) ? (orig_slab.data() + static_cast<size_t>(sl) * S)
                                    : (par_slab.data() + static_cast<size_t>(sl - K) * S);
            const uint8_t mask = static_cast<uint8_t>(1u + ((idx * 73u + 0x5Au) % 255u));
            for (size_t b = 0u; b < S; b += 4u) ptr[b] ^= mask;
        }

        std::vector<uint32_t> found(std::max<uint32_t>(1u, e + 4u), 0xFFFFFFFFu);
        CheetahErrorReport rep{};
        rep.struct_size = sizeof(rep);
        rep.max_locations = static_cast<uint32_t>(found.size());
        rep.error_indices = found.data();

        {
            ScopedZeroAllocCheck z("shard_ec_solver_v2");
            CHECK(cheetah_plan_correct(plan, S, cor_orig.data(), cor_par.data(),
                                       rec_orig.data(), rec_par.data(),
                                       CHEETAH_CORRECT_ALL, &rep, ws.data(), ws_bytes) == CHEETAH_SUCCESS);
        }
        CHECK(rep.num_errors == e);
        CHECK(rep.num_erasures == s);
        CHECK(rep.flags_out == 0u);
        CHECK(std::equal(err.begin(), err.end(), found.begin()));

        // Verify ALL surviving shards (both repaired AND untouched clean shards) and ALL recovered erasures!
        for (uint32_t i = 0u; i < K; ++i) {
            const uint8_t* got = static_cast<const uint8_t*>(cor_orig[i] ? cor_orig[i] : rec_orig[i]);
            CHECK(std::memcmp(got, saved_orig.data() + static_cast<size_t>(i) * S, S) == 0);
        }
        for (uint32_t r = 0u; r < R; ++r) {
            const uint8_t* got = static_cast<const uint8_t*>(cor_par[r] ? cor_par[r] : rec_par[r]);
            CHECK(std::memcmp(got, saved_par.data() + static_cast<size_t>(r) * S, S) == 0);
        }
        cheetah_plan_destroy(plan);
    };

    std::vector<CheetahCpuIsa> isas;
    const CheetahCpuIsa all_isas[] = {
        CHEETAH_ISA_AVX512_GFNI, CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_AVX512, CHEETAH_ISA_AVX2, CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_NEON, CHEETAH_ISA_SCALAR};
    for (CheetahCpuIsa cand : all_isas) {
        CheetahOptions o = cheetah_options_default();
        o.cpu_isa = cand;
        CheetahPlan* p = nullptr;
        const CheetahResult rc = cheetah_plan_create(8u, 4u, 64u, &o, &p);
        if (rc == CHEETAH_PLATFORM_UNSUPPORTED) continue;
        CHECK(rc == CHEETAH_SUCCESS);
        cheetah_plan_destroy(p);
        isas.push_back(cand);
    }
    CHECK(!isas.empty());

    constexpr uint32_t kNoForce = 0xFFFFFFFFu;

    // 1. Direct R = 4 unrolled 4-moment fastpath (all ISAs, e=1..2, s=0..2, alpha_0=0 slot 0 edge cases)
    for (CheetahCpuIsa isa : isas) {
        run_case(10u, 4u, 64u, 1u, 0u, kNoForce, 0u, isa, 0x1001ULL);
        run_case(10u, 4u, 64u, 2u, 0u, kNoForce, 0u, isa, 0x1002ULL);
        run_case(10u, 4u, 64u, 1u, 2u, 0u, kNoForce, isa, 0x1003ULL);
        run_case(10u, 4u, 64u, 0u, 4u, 0u, kNoForce, isa, 0x1004ULL);
    }

    // 2. Unit-constant `(1+zA)(1+zB)` Gamma product tree (dyadic & odd `s`, forcing TRUE HighRate
    //    zero-alpha parity slot `K = 512` erased OR corrupted alongside data slot `0`!)
    const uint32_t gamma_s[] = {1u, 16u, 32u, 33u, 64u, 65u, 128u, 129u, 256u};
    for (uint32_t s_val : gamma_s) {
        run_case(512u, 512u, 64u, 20u, s_val, 512u, kNoForce, CHEETAH_ISA_AUTO, 0x2000ULL + s_val);
        run_case(512u, 512u, 64u, 20u, s_val, kNoForce, 512u, CHEETAH_ISA_AUTO, 0x2100ULL + s_val);
    }

    // 3. Adaptive doubling Prefix-BM boundaries (`64 -> 256 -> 1024`) + Half-GCD cached mat2_mul/mat2_apply
    const uint32_t bm_es[] = {3u, 30u, 31u, 32u, 33u, 127u, 128u, 129u, 511u, 512u, 600u};
    for (uint32_t e_val : bm_es) {
        run_case(2048u, 2048u, 64u, e_val, 0u, kNoForce,
                 (e_val & 1u) != 0u ? 2048u : kNoForce, CHEETAH_ISA_AUTO, 0x3000ULL + e_val);
    }
    // Cross-ISA parity across all host ISAs on GF16 & GF32 Half-GCD + Prefix-BM + 3-thread partial-batch MT!
    for (CheetahCpuIsa isa : isas) {
        run_case(1024u, 1200u, 64u, 560u, 0u, kNoForce, 1024u, isa, 0x4001ULL);
        run_case(65536u, 1536u, 64u, 100u, 64u, 65536u, kNoForce, isa, 0x4002ULL);
        run_case(65536u, 1536u, 64u, 560u, 0u, kNoForce, 65536u, isa, 0x4003ULL);
    }
    run_case(65536u, 4096u, 64u, 200u, 32u, 65536u, kNoForce, CHEETAH_ISA_AUTO, 0x4100ULL, 3u);
    run_case(65536u, 4096u, 64u, 600u, 0u, kNoForce, 65536u, CHEETAH_ISA_AUTO, 0x4101ULL, 3u);

    // 4. Tier 1.75 Prefix-Half-GCD (`p = 4096` hit at e=1500 & fallback to full Half-GCD at e=4000)
    run_case(2048u, 13000u, 64u, 1500u, 0u, kNoForce, kNoForce, CHEETAH_ISA_AUTO, 0x5001ULL);
    run_case(2048u, 13000u, 64u, 4000u, 0u, kNoForce, 2048u, CHEETAH_ISA_AUTO, 0x5002ULL);

    // 5. Pure-strided `y = x^2` `poly_mul_lch` (`full_len > 65,536 = cap` on GF16 `R = 34,000`!)
    run_case(1000u, 34000u, 64u, 10u, 33000u, 0u, kNoForce, CHEETAH_ISA_AUTO, 0x6001ULL);
    run_case(1000u, 34000u, 64u, 16000u, 0u, kNoForce, 0u, CHEETAH_ISA_AUTO, 0x6002ULL);

    std::printf("[PASS] Shard-EC Solver v2 suite (5-ISA pointwise_mul, 1+zA gamma tree, adaptive BM 64->256->1024, cached mat2_mul/apply, strided y=x^2 >cap)\n");
}

void test_portable_radix4_and_pmull_p8_algebra() {
    // ========================================================================
    // 1. Exhaustive Algebraic Proof of AArch64 Baseline PMULL.P8 + Deferred 0x11D Reduction
    //    Mirrors vec_ops_neon.hpp's exact vmull_p8 + RED_LO/RED_HI (kSplitNibbleTbl[0x1D])
    //    and neon_reduce_p16_0x11d epilogue reduction across ALL 65,536 byte pairs and ALL
    //    32,768 possible 15-bit unreduced polynomial accumulator states.
    // ========================================================================
    auto gf256_mul_ref = [](uint8_t a, uint8_t b) -> uint8_t {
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
    auto pmull_p8_ref = [](uint8_t a, uint8_t b) -> uint16_t {
        uint16_t acc = 0u;
        for (int bit = 0; bit < 8; ++bit) {
            if (((b >> bit) & 1u) != 0u) acc ^= static_cast<uint16_t>(static_cast<uint16_t>(a) << bit);
        }
        return acc;
    };
    auto poly_mod_0x11d = [](uint16_t p) -> uint8_t {
        for (int bit = 14; bit >= 8; --bit) {
            if (((p >> bit) & 1u) != 0u) p ^= static_cast<uint16_t>(0x11Du << (bit - 8));
        }
        return static_cast<uint8_t>(p & 0xFFu);
    };

    // Exact RED_LO / RED_HI tables = kSplitNibbleTbl.{lo,hi}[0x1D] used by vqtbl1q_u8 in vec_ops_neon.hpp
    std::array<uint8_t, 16> red_lo{};
    std::array<uint8_t, 16> red_hi{};
    for (uint32_t n = 0u; n < 16u; ++n) {
        red_lo[n] = gf256_mul_ref(0x1Du, static_cast<uint8_t>(n));
        red_hi[n] = gf256_mul_ref(0x1Du, static_cast<uint8_t>(n << 4u));
    }
    auto reduce_0x11d_tbl = [&](uint16_t p) -> uint8_t {
        const uint8_t lo = static_cast<uint8_t>(p & 0xFFu);
        const uint8_t hi = static_cast<uint8_t>((p >> 8u) & 0x7Fu);
        return static_cast<uint8_t>(lo ^ red_lo[hi & 0x0Fu] ^ red_hi[hi >> 4u]);
    };
    // Exact scalar epilogue used by NeonOps::neon_reduce_p16_0x11d
    auto neon_reduce_p16_0x11d_ref = [&](uint16_t p) -> uint8_t {
        const uint8_t lo = static_cast<uint8_t>(p & 0xFFu);
        const uint8_t hi = static_cast<uint8_t>(p >> 8u);
        return static_cast<uint8_t>(lo ^ red_lo[hi & 0x0Fu] ^ red_hi[hi >> 4u]);
    };

    // Exhaustive check: ALL 65,536 (a, b) byte pairs
    for (uint32_t a = 0u; a < 256u; ++a) {
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint8_t want = gf256_mul_ref(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
            const uint16_t p = pmull_p8_ref(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
            CHECK((p & 0x8000u) == 0u);  // deg(a*b) <= 14
            CHECK(reduce_0x11d_tbl(p) == want);
            CHECK(neon_reduce_p16_0x11d_ref(p) == want);
        }
    }

    // Exhaustive check: ALL 32,768 possible 15-bit deferred XOR accumulator states
    for (uint32_t acc = 0u; acc < 32768u; ++acc) {
        const uint8_t want = poly_mod_0x11d(static_cast<uint16_t>(acc));
        CHECK(reduce_0x11d_tbl(static_cast<uint16_t>(acc)) == want);
        CHECK(neon_reduce_p16_0x11d_ref(static_cast<uint16_t>(acc)) == want);
    }

    // Deferred multi-term Karatsuba GF(2^16) & GF(2^32) tower dot-product verification
    // using Cheetah's exact production wire-format tower constants (kDefaultTowerAlpha = 0x20,
    // kDefaultTower32Beta = 0x2000; mirrors NeonOps::project_dot_gf8/16/32 & bary_accum_gf32).
    constexpr uint8_t kAlpha = 0x20u;    // u^2 + u + 0x20 = 0
    constexpr uint16_t kBeta = 0x2000u;  // v^2 + v + 0x2000 = 0
    auto tower16_mul_ref = [&](uint16_t a, uint16_t b) -> uint16_t {
        const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
        const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
        const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
        const uint8_t p0 = gf256_mul_ref(a0, b0);
        const uint8_t p1 = gf256_mul_ref(a1, b1);
        const uint8_t p2 = gf256_mul_ref(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
        const uint8_t r0 = static_cast<uint8_t>(p0 ^ gf256_mul_ref(kAlpha, p1));
        const uint8_t r1 = static_cast<uint8_t>(p0 ^ p2);
        return static_cast<uint16_t>(r0 | (static_cast<uint16_t>(r1) << 8u));
    };
    auto tower32_mul_ref = [&](uint32_t a, uint32_t b) -> uint32_t {
        const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
        const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
        const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
        const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
        const uint16_t p0 = tower16_mul_ref(a0, b0);
        const uint16_t p1 = tower16_mul_ref(kBeta, tower16_mul_ref(a1, b1));
        const uint16_t p2 = tower16_mul_ref(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
        const uint16_t r0 = static_cast<uint16_t>(p0 ^ p1);
        const uint16_t r1 = static_cast<uint16_t>(p0 ^ p2);
        return static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16u);
    };
    // Explicit known-answer checks on production wire-format tower relations:
    //   u^2 = u + 0x20 = 0x0120,  v^2 = v + 0x2000 = 0x00012000
    CHECK(tower16_mul_ref(0x0100u, 0x0100u) == 0x0120u);
    CHECK(tower32_mul_ref(0x00010000u, 0x00010000u) == 0x00012000u);
    {
        std::mt19937 rng(0xA46411Bu);
        uint8_t ref8 = 0u;
        uint16_t def8 = 0u;
        uint16_t ref16 = 0u;
        uint16_t def16_p0 = 0u, def16_p1 = 0u, def16_p2 = 0u;
        uint32_t ref32 = 0u;
        uint16_t def32[9] = {};  // 3x3 Karatsuba GF(2^8) unreduced 15-bit accumulators
        for (uint32_t t = 0u; t < 2048u; ++t) {
            const uint32_t a = rng();
            const uint32_t b = rng();
            const uint8_t a8 = static_cast<uint8_t>(a);
            const uint8_t b8 = static_cast<uint8_t>(b);
            ref8 ^= gf256_mul_ref(a8, b8);
            def8 ^= pmull_p8_ref(a8, b8);

            const uint16_t a16 = static_cast<uint16_t>(a);
            const uint16_t b16 = static_cast<uint16_t>(b);
            ref16 ^= tower16_mul_ref(a16, b16);
            const uint8_t a16_0 = static_cast<uint8_t>(a16 & 0xFFu);
            const uint8_t a16_1 = static_cast<uint8_t>(a16 >> 8u);
            const uint8_t b16_0 = static_cast<uint8_t>(b16 & 0xFFu);
            const uint8_t b16_1 = static_cast<uint8_t>(b16 >> 8u);
            def16_p0 ^= pmull_p8_ref(a16_0, b16_0);
            def16_p1 ^= pmull_p8_ref(a16_1, b16_1);
            def16_p2 ^= pmull_p8_ref(static_cast<uint8_t>(a16_0 ^ a16_1), static_cast<uint8_t>(b16_0 ^ b16_1));

            ref32 ^= tower32_mul_ref(a, b);
            const uint8_t x0 = static_cast<uint8_t>(a & 0xFFu);
            const uint8_t x1 = static_cast<uint8_t>((a >> 8u) & 0xFFu);
            const uint8_t x2 = static_cast<uint8_t>((a >> 16u) & 0xFFu);
            const uint8_t x3 = static_cast<uint8_t>((a >> 24u) & 0xFFu);
            const uint8_t y0 = static_cast<uint8_t>(b & 0xFFu);
            const uint8_t y1 = static_cast<uint8_t>((b >> 8u) & 0xFFu);
            const uint8_t y2 = static_cast<uint8_t>((b >> 16u) & 0xFFu);
            const uint8_t y3 = static_cast<uint8_t>((b >> 24u) & 0xFFu);
            const uint8_t xs0 = static_cast<uint8_t>(x0 ^ x2);
            const uint8_t xs1 = static_cast<uint8_t>(x1 ^ x3);
            const uint8_t ys0 = static_cast<uint8_t>(y0 ^ y2);
            const uint8_t ys1 = static_cast<uint8_t>(y1 ^ y3);
            // Outer Karatsuba (a0*b0), (a1*b1), ((a0^a1)*(b0^b1)), each via inner Karatsuba
            def32[0] ^= pmull_p8_ref(x0, y0);
            def32[1] ^= pmull_p8_ref(x1, y1);
            def32[2] ^= pmull_p8_ref(static_cast<uint8_t>(x0 ^ x1), static_cast<uint8_t>(y0 ^ y1));
            def32[3] ^= pmull_p8_ref(x2, y2);
            def32[4] ^= pmull_p8_ref(x3, y3);
            def32[5] ^= pmull_p8_ref(static_cast<uint8_t>(x2 ^ x3), static_cast<uint8_t>(y2 ^ y3));
            def32[6] ^= pmull_p8_ref(xs0, ys0);
            def32[7] ^= pmull_p8_ref(xs1, ys1);
            def32[8] ^= pmull_p8_ref(static_cast<uint8_t>(xs0 ^ xs1), static_cast<uint8_t>(ys0 ^ ys1));
        }
        CHECK(reduce_0x11d_tbl(def8) == ref8);

        const uint8_t r16_p0 = reduce_0x11d_tbl(def16_p0);
        const uint8_t r16_p1 = reduce_0x11d_tbl(def16_p1);
        const uint8_t r16_p2 = reduce_0x11d_tbl(def16_p2);
        const uint16_t got16 = static_cast<uint16_t>(
            static_cast<uint8_t>(r16_p0 ^ gf256_mul_ref(kAlpha, r16_p1)) |
            (static_cast<uint16_t>(static_cast<uint8_t>(r16_p0 ^ r16_p2)) << 8u));
        CHECK(got16 == ref16);

        auto combine16 = [&](int base) -> uint16_t {
            const uint8_t p0 = reduce_0x11d_tbl(def32[base + 0]);
            const uint8_t p1 = reduce_0x11d_tbl(def32[base + 1]);
            const uint8_t p2 = reduce_0x11d_tbl(def32[base + 2]);
            return static_cast<uint16_t>(
                static_cast<uint8_t>(p0 ^ gf256_mul_ref(kAlpha, p1)) |
                (static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p2)) << 8u));
        };
        const uint16_t t32_p0 = combine16(0);
        const uint16_t t32_p1 = tower16_mul_ref(kBeta, combine16(3));
        const uint16_t t32_p2 = combine16(6);
        const uint32_t got32 = static_cast<uint32_t>(static_cast<uint16_t>(t32_p0 ^ t32_p1)) |
                               (static_cast<uint32_t>(static_cast<uint16_t>(t32_p0 ^ t32_p2)) << 16u);
        CHECK(got32 == ref32);
    }

    // ========================================================================
    // 2. Multi-ISA Batched Radix-4 + Cache/Thread Tile-Sizing Bit-Exact Parity
    //    Covers Regime 1 (high-rate, low-rate, non-pow2), PhiLCH16 (even q, odd q > 8
    //    subfield/general split, L1-strip >512B), and Shard-EC verify/locate/correct
    //    across ALL host-supported ISAs at both 1T and 4T!
    // ========================================================================
    const CheetahCpuIsa candidates[] = {
        CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_AVX512,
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
        if (cheetah_plan_create(8u, 4u, 64u, &probe, &p) == CHEETAH_SUCCESS) {
            cheetah_plan_destroy(p);
            avail.push_back(isa);
        }
    }
    CHECK(!avail.empty());

    struct R4Case {
        CheetahEngine eng;
        uint32_t K;
        uint32_t R;
        size_t S;
        uint32_t threads;
    };
    const std::vector<R4Case> cases = {
        {CHEETAH_ENGINE_GF256_LCH,  64u,   16u,   192u, 1u},
        {CHEETAH_ENGINE_GF256_LCH,  64u,   16u,  4096u, 4u},
        {CHEETAH_ENGINE_GF256_LCH, 192u,   64u,  4096u, 4u},
        {CHEETAH_ENGINE_GF256_LCH, 200u,   50u,   768u, 4u},
        {CHEETAH_ENGINE_GF256_LCH,  50u,  200u,   768u, 4u},
        {CHEETAH_ENGINE_TOWER_LCH, 768u,  256u,  1024u, 1u},   // q=8, 1T 2x512B L1-strip batch
        {CHEETAH_ENGINE_TOWER_LCH, 768u,  256u,  1024u, 4u},   // q=8, 4T subset-chunk parallel
        {CHEETAH_ENGINE_TOWER_LCH, 1536u, 512u,   192u, 1u},   // odd q=9 > 8 subfield/general split!
        {CHEETAH_ENGINE_TOWER_LCH, 1536u, 512u,  2304u, 4u},   // odd q=9 > 8, 4T x 576B = 512B+64B >512B strip!
        {CHEETAH_ENGINE_TOWER_LCH, 512u, 1536u,   192u, 4u},   // low-rate odd q=9 > 8
        {CHEETAH_ENGINE_TOWER_LCH, 4096u, 1024u, 1024u, 4u},   // even q=10 > 8
    };

    const CheetahCpuIsa ref_isa = avail[0];
    for (const auto& tc : cases) {
        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(tc.K) * tc.S);
        cheetah::AlignedBuffer ref_rec_slab(static_cast<size_t>(tc.R) * tc.S);
        std::vector<const uint8_t*> orig_ptrs(tc.K);
        std::vector<uint8_t*> ref_rec_ptrs(tc.R);
        for (uint32_t i = 0u; i < tc.K; ++i) {
            uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * tc.S;
            fill_deterministic(p, tc.S, 0x4400u + tc.K * 3u + i);
            orig_ptrs[i] = p;
        }
        for (uint32_t r = 0u; r < tc.R; ++r) {
            ref_rec_ptrs[r] = ref_rec_slab.data() + static_cast<size_t>(r) * tc.S;
        }

        cheetah::Options ropts{};
        ropts.engine = tc.eng;
        ropts.cpu_isa = ref_isa;
        ropts.num_threads = 1u;
        cheetah::Codec ref_codec(tc.K, tc.R, tc.S, ropts);
        cheetah::Workspace ref_ws = ref_codec.make_workspace(tc.S);
        CHECK(ref_codec.encode(tc.S, orig_ptrs, ref_rec_ptrs, ref_ws) == CHEETAH_SUCCESS);

        const auto mask = build_erasure_mask(tc.K, tc.R, Pattern::UniformRandom, 0x9900u + tc.K + tc.R);
        for (CheetahCpuIsa isa : avail) {
            if (test_under_sanitizer() && isa == CHEETAH_ISA_SCALAR &&
                isa != ref_isa && (tc.K + tc.R) >= 2048u) {
                continue;
            }
            cheetah::Options opts{};
            opts.engine = tc.eng;
            opts.cpu_isa = isa;
            opts.num_threads = tc.threads;
            cheetah::Codec codec(tc.K, tc.R, tc.S, opts);
            CHECK(codec.isa() == isa);
            cheetah::Workspace ws = codec.make_workspace(tc.S);

            cheetah::AlignedBuffer rec_slab(static_cast<size_t>(tc.R) * tc.S);
            std::vector<uint8_t*> rec_ptrs(tc.R);
            for (uint32_t r = 0u; r < tc.R; ++r) rec_ptrs[r] = rec_slab.data() + static_cast<size_t>(r) * tc.S;
            {
                ScopedZeroAllocCheck guard("portable_r4_encode");
                CHECK(codec.encode(tc.S, orig_ptrs, rec_ptrs, ws) == CHEETAH_SUCCESS);
            }
            CHECK(std::memcmp(rec_slab.data(), ref_rec_slab.data(), static_cast<size_t>(tc.R) * tc.S) == 0);

            std::vector<const uint8_t*> in_o(tc.K);
            std::vector<const uint8_t*> in_r(tc.R);
            for (uint32_t i = 0u; i < tc.K; ++i) in_o[i] = mask[i] ? nullptr : orig_ptrs[i];
            for (uint32_t r = 0u; r < tc.R; ++r) in_r[r] = mask[tc.K + r] ? nullptr : rec_ptrs[r];

            cheetah::AlignedBuffer out_o_slab(static_cast<size_t>(tc.K) * tc.S);
            cheetah::AlignedBuffer out_r_slab(static_cast<size_t>(tc.R) * tc.S);
            std::vector<uint8_t*> out_o(tc.K), out_r(tc.R);
            for (uint32_t i = 0u; i < tc.K; ++i) out_o[i] = out_o_slab.data() + static_cast<size_t>(i) * tc.S;
            for (uint32_t r = 0u; r < tc.R; ++r) out_r[r] = out_r_slab.data() + static_cast<size_t>(r) * tc.S;
            {
                ScopedZeroAllocCheck guard("portable_r4_decode");
                CHECK(codec.decode_all(tc.S, in_o, in_r, out_o, out_r, ws) == CHEETAH_SUCCESS);
            }
            for (uint32_t i = 0u; i < tc.K; ++i) {
                if (mask[i]) CHECK(std::memcmp(out_o[i], orig_ptrs[i], tc.S) == 0);
            }
            for (uint32_t r = 0u; r < tc.R; ++r) {
                if (mask[tc.K + r]) CHECK(std::memcmp(out_r[r], ref_rec_ptrs[r], tc.S) == 0);
            }
        }
    }

    // ========================================================================
    // 3. Fixed Cross-ISA Golden Wire-Format Digests + Multi-ISA Shard-EC
    //    (Shared identical hashes across x86-64 AND ARM64/ARM32 CI, exercising
    //    DirectGF8 matmul, DirectGF16 interleaved dot, GF256 LCH, Tower LCH
    //    planar dot, and PhiLCH32 bary_accum_gf32 + 128B+64B tail dot!)
    // ========================================================================
    auto fill_golden = [](uint8_t* dst, size_t n, uint32_t seed) {
        uint64_t s = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ULL);
        for (size_t i = 0u; i < n; ++i) {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            dst[i] = static_cast<uint8_t>((s * 0x2545F4914F6CDD1DULL) >> 56);
        }
    };
    auto fnv1a64 = [](const uint8_t* p, size_t n) -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0u; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
        return h;
    };
    struct GoldenCase {
        CheetahEngine eng;
        uint32_t K;
        uint32_t R;
        size_t S;
        uint64_t expected_fnv1a64;
        bool test_shard_ec;
    };
    const std::vector<GoldenCase> golden_cases = {
        {CHEETAH_ENGINE_DIRECT,    10u,    4u,  192u, 0x62feaff2e80e5bd2ULL, true},
        {CHEETAH_ENGINE_DIRECT,   300u,    6u,  192u, 0x66e43a1beb45377eULL, true},
        {CHEETAH_ENGINE_GF256_LCH, 200u,  50u,  192u, 0x3b49a3c96df23589ULL, true},
        {CHEETAH_ENGINE_TOWER_LCH, 1536u, 512u, 192u, 0x12c26cfdfe2b830eULL, true},
        {CHEETAH_ENGINE_TOWER_LCH, 65536u, 16u, 192u, 0xce7e4db37f480e4aULL, true},
    };
    for (const auto& gc : golden_cases) {
        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(gc.K) * gc.S);
        std::vector<const uint8_t*> orig_ptrs(gc.K);
        for (uint32_t i = 0u; i < gc.K; ++i) {
            uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * gc.S;
            fill_golden(p, gc.S, 0xCAFE00u + gc.K + i);
            orig_ptrs[i] = p;
        }
        for (CheetahCpuIsa isa : avail) {
            if (test_under_sanitizer() && isa == CHEETAH_ISA_SCALAR && gc.K >= 65536u) {
                continue;
            }
            cheetah::Options opts{};
            opts.engine = gc.eng;
            opts.cpu_isa = isa;
            opts.num_threads = 1u;
            cheetah::Codec codec(gc.K, gc.R, gc.S, opts);
            cheetah::Workspace ws = codec.make_workspace(gc.S);
            cheetah::AlignedBuffer rec_slab(static_cast<size_t>(gc.R) * gc.S);
            std::vector<uint8_t*> rec_ptrs(gc.R);
            for (uint32_t r = 0u; r < gc.R; ++r) rec_ptrs[r] = rec_slab.data() + static_cast<size_t>(r) * gc.S;
            CHECK(codec.encode(gc.S, orig_ptrs, rec_ptrs, ws) == CHEETAH_SUCCESS);
            CHECK(fnv1a64(rec_slab.data(), static_cast<size_t>(gc.R) * gc.S) == gc.expected_fnv1a64);

            if (gc.test_shard_ec) {
                // Corrupt 1 data shard (across unequal lanes including byte 191 in 64B tail!)
                // and verify Shard-EC locate + correct (sec_project_dot_gf{8,16,32}) across every ISA!
                const uint32_t bad_idx = gc.K / 2u;
                cheetah::AlignedBuffer work_orig(static_cast<size_t>(gc.K) * gc.S);
                std::memcpy(work_orig.data(), orig_slab.data(), static_cast<size_t>(gc.K) * gc.S);
                work_orig.data()[static_cast<size_t>(bad_idx) * gc.S + 7u] ^= 0x5Au;
                work_orig.data()[static_cast<size_t>(bad_idx) * gc.S + gc.S - 1u] ^= 0xA5u;
                std::vector<const uint8_t*> co(gc.K), cr(gc.R);
                std::vector<uint8_t*> mo(gc.K), mr(gc.R);
                for (uint32_t i = 0u; i < gc.K; ++i) {
                    mo[i] = work_orig.data() + static_cast<size_t>(i) * gc.S;
                    co[i] = mo[i];
                }
                for (uint32_t r = 0u; r < gc.R; ++r) {
                    mr[r] = rec_ptrs[r];
                    cr[r] = mr[r];
                }
                cheetah::Workspace cws = codec.make_correct_workspace(gc.S);
                uint32_t locs[4] = {};
                CheetahErrorReport rep{};
                rep.struct_size = sizeof(CheetahErrorReport);
                rep.error_indices = locs;
                rep.max_locations = 4u;
                CHECK(codec.locate(gc.S, co, cr, &rep, cws) == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 1u && rep.num_erasures == 0u && locs[0] == bad_idx);

                std::span<uint8_t*> empty_out{};
                rep = CheetahErrorReport{};
                rep.struct_size = sizeof(CheetahErrorReport);
                rep.error_indices = locs;
                rep.max_locations = 4u;
                CHECK(codec.correct(gc.S, mo, cr, empty_out, &rep, cws) == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 1u && locs[0] == bad_idx);
                CHECK(std::memcmp(mo[bad_idx], orig_ptrs[bad_idx], gc.S) == 0);
            }
        }
    }

    // ========================================================================
    // 4. Cache-Capped workspace_bytes(S) Monotonicity & 32-Bit Budget Safety
    // ========================================================================
    for (CheetahCpuIsa isa : avail) {
        for (uint32_t nt : {1u, 16u}) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_TOWER_LCH;
            opts.cpu_isa = isa;
            opts.num_threads = nt;
            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(32768u, 32768u, 4096u, &opts, &plan) == CHEETAH_SUCCESS);
            size_t prev_ws = 0u;
            for (size_t s : {size_t{64u}, size_t{128u}, size_t{256u}, size_t{1024u}, size_t{4096u}, size_t{65536u}}) {
                const size_t w = cheetah_plan_workspace_bytes(plan, s);
                CHECK(w > 0u && w >= prev_ws);
                prev_ws = w;
            }
            if (isa != CHEETAH_ISA_AVX2_GFNI && nt == 16u) {
                // Portable MT cache cap (64B tile) keeps 32K+32K 16T workspace << 256 MiB (never 4 GiB!).
                CHECK(cheetah_plan_workspace_bytes(plan, 4096u) < (size_t{256} << 20));
            }
            cheetah_plan_destroy(plan);
        }
    }

    std::printf("[PASS] Portable Radix-4 batching, cross-ISA golden wire/Shard-EC, workspace cap, & AArch64 PMULL.P8 0x11D suite\n");
}

void test_philch32_l2_staging() {
    // 1. Strict workspace monotonicity for workspace_bytes(S) & verify_workspace_bytes(S)
    //    across PhiLCH32 HighRate, LowRate, Mini-LCH Spillover, and 16.7M shapes at 1T..64T,
    //    plus verification that 2T & 4T (ineligible for >=2 cooperative top passes) add +0 B!
    {
        struct MonotoneShape { uint32_t K; uint32_t R; bool big_bp; };
        const MonotoneShape shapes[] = {
            {98304u,    32768u,   false},  // 131K HighRate
            {786432u,   262144u,  false},  // 1M HighRate
            {524288u,   524288u,  false},  // 1M 50/50 HighRate
            {3145728u,  1048576u, true},   // 4M HighRate (eff_cap=4M)
            {1048576u,  3145728u, true},   // 4M LowRate
            {2097152u,  2097152u, true},   // 4M 50/50 HighRate
            {2796202u,  1398102u, true},   // 4M HighRate Mini-LCH Spillover (T=2^21, spillover_d=699050)
            {12582912u, 4194304u, true},   // 16.7M HighRate
        };
        const size_t sizes[] = {64u, 128u, 192u, 256u, 384u, 512u, 1024u, 4096u, 65536u};
        for (const auto& sh : shapes) {
            size_t ws_1t_128 = 0u;
            for (uint32_t nt : {1u, 2u, 3u, 4u, 8u, 16u, 64u}) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_TOWER_LCH;
                opts.num_threads = nt;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(sh.K, sh.R, 4096u, &opts, &plan) == CHEETAH_SUCCESS);
                size_t prev_ws = 0u;
                size_t prev_vws = 0u;
                for (size_t s : sizes) {
                    const size_t ws = cheetah_plan_workspace_bytes(plan, s);
                    const size_t vws = cheetah_plan_verify_workspace_bytes(plan, s);
                    CHECK(ws > 0u);
                    CHECK(vws > 0u);
                    CHECK(ws >= prev_ws);
                    CHECK(vws >= prev_vws);
                    if (s == 128u) {
                        if (nt == 1u) ws_1t_128 = ws;
                        else if (sh.big_bp) { const uint32_t eff_nt = cheetah_plan_num_threads(plan); if (eff_nt == 2u || eff_nt == 4u) CHECK(ws == ws_1t_128); }
                    }
                    prev_ws = ws;
                    prev_vws = vws;
                }
                cheetah_plan_destroy(plan);
            }
        }
    }

    // 2. Unconditional low-RAM public PhiLCH32 128K+3K (S = 192 = 128B+64B tail) across 1T..8T
    //    (runs even under ASan/UBSan/TSan and memory-constrained CI; capped Mini-LCH spillover
    //    is additionally asserted directly in cheetah_internal_tests!).
    const auto avail_isas = probe_available_isas();
    {
        const uint32_t K = 128000u;
        const uint32_t R = 3000u;
        const size_t S = 192u;
        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
        cheetah::AlignedBuffer ref_rec(static_cast<size_t>(R) * S);
        cheetah::AlignedBuffer cur_rec(static_cast<size_t>(R) * S);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * S;
            const uint32_t v = i * 2654435761u ^ 0xA1B2C3D4u;
            std::memset(p, static_cast<int>(v & 0xFFu), S);
            p[0] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
            p[128] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            p[S - 1u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
        }
        std::vector<const void*> op(K);
        std::vector<void*> rp_ref(R), rp_cur(R);
        for (uint32_t i = 0u; i < K; ++i) op[i] = orig_slab.data() + static_cast<size_t>(i) * S;
        for (uint32_t r = 0u; r < R; ++r) {
            rp_ref[r] = ref_rec.data() + static_cast<size_t>(r) * S;
            rp_cur[r] = cur_rec.data() + static_cast<size_t>(r) * S;
        }
        bool have_ref = false;
        for (uint32_t nt : {1u, 2u, 3u, 4u, 8u}) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_TOWER_LCH;
            opts.num_threads = nt;
            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
            const size_t wsb = cheetah_plan_workspace_bytes(plan, S);
            const size_t vwsb = cheetah_plan_verify_workspace_bytes(plan, S);
            cheetah::AlignedBuffer ws(std::max(wsb, vwsb));
            void** dst_rp = have_ref ? rp_cur.data() : rp_ref.data();
            {
                ScopedZeroAllocCheck guard("philch32_128k_192_encode");
                CHECK(cheetah_plan_encode(plan, S, op.data(), dst_rp, ws.data(), wsb) == CHEETAH_SUCCESS);
            }
            if (have_ref) {
                CHECK(std::memcmp(ref_rec.data(), cur_rec.data(), ref_rec.size()) == 0);
            } else {
                have_ref = true;
            }
            std::vector<const void*> crp(R);
            for (uint32_t r = 0u; r < R; ++r) crp[r] = rp_ref[r];
            {
                ScopedZeroAllocCheck guard("philch32_128k_192_verify");
                CHECK(cheetah_plan_verify(plan, S, op.data(), crp.data(), ws.data(), vwsb) == CHEETAH_SUCCESS);
            }
            const uint32_t ld[6] = {0u, 1u, 4095u, 65535u, 127000u, 127999u};
            const uint32_t lp[3] = {0u, 1500u, 2999u};
            cheetah::AlignedBuffer od(6u * S), op_out(3u * S);
            std::vector<const void*> dop = op, drp = crp;
            std::vector<void*> out_d(K, nullptr), out_p(R, nullptr);
            for (uint32_t i = 0u; i < 6u; ++i) { dop[ld[i]] = nullptr; out_d[ld[i]] = od.data() + i * S; }
            for (uint32_t i = 0u; i < 3u; ++i) { drp[lp[i]] = nullptr; out_p[lp[i]] = op_out.data() + i * S; }
            {
                ScopedZeroAllocCheck guard("philch32_128k_192_decode_all");
                CHECK(cheetah_plan_decode_ex(plan, S, dop.data(), drp.data(),
                                             out_d.data(), out_p.data(), CHEETAH_DECODE_ALL,
                                             ws.data(), wsb) == CHEETAH_SUCCESS);
            }
            for (uint32_t i = 0u; i < 6u; ++i) CHECK(std::memcmp(op[ld[i]], out_d[ld[i]], S) == 0);
            for (uint32_t i = 0u; i < 3u; ++i) CHECK(std::memcmp(crp[lp[i]], out_p[lp[i]], S) == 0);
            cheetah_plan_destroy(plan);
        }
    }

    // 3. RAM-guarded live cooperative L2-staged PhiLCH32 4M (3,145,728 + 1,048,576, slab = 128 MiB):
    //    Picks a staging-eligible thread count (incl. 3T on 3-4 CPU hosts!) and verifies bit-exact
    //    parity vs 1T DFS across S = 64 & S = 192, burst decode, mixed DECODE_ALL, verify, and AVX2!
    const uint64_t avail_ram = detect_available_ram_bytes();
    const bool run_4m_live = !test_under_tsan() && !test_under_sanitizer() &&
                             avail_ram >= (4ULL * 1024ULL * 1024ULL * 1024ULL);
    uint32_t live_nt_used = 1u;
    bool live_ws_staged = false;
    if (run_4m_live) {
        const uint32_t K = 3145728u;
        const uint32_t R = 1048576u;
        uint32_t live_nt = 1u;
        {
            CheetahOptions p_opts = cheetah_options_default();
            p_opts.engine = CHEETAH_ENGINE_TOWER_LCH;
            p_opts.num_threads = 64u;
            CheetahPlan* p_probe = nullptr;
            CHECK(cheetah_plan_create(64u, 16u, 64u, &p_opts, &p_probe) == CHEETAH_SUCCESS);
            const uint32_t p_cpus = cheetah_plan_num_threads(p_probe);
            cheetah_plan_destroy(p_probe);
            live_nt = (p_cpus >= 5u) ? p_cpus : ((p_cpus >= 3u) ? 3u : p_cpus);
        }
        live_nt_used = live_nt;
        for (size_t S : {size_t{64u}, size_t{192u}}) {
            cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
            cheetah::AlignedBuffer ref_rec(static_cast<size_t>(R) * S);
            cheetah::AlignedBuffer cur_rec(static_cast<size_t>(R) * S);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * S;
                const uint32_t v = i * 2654435761u ^ 0x5A3C9611u;
                std::memset(p, static_cast<int>(v & 0xFFu), S);
                p[0] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
                if (S > 128u) p[128] = static_cast<uint8_t>((v >> 12u) & 0xFFu);
                p[S - 1u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            }
            std::vector<const void*> op(K);
            std::vector<void*> rp_ref(R), rp_cur(R);
            for (uint32_t i = 0u; i < K; ++i) op[i] = orig_slab.data() + static_cast<size_t>(i) * S;
            for (uint32_t r = 0u; r < R; ++r) {
                rp_ref[r] = ref_rec.data() + static_cast<size_t>(r) * S;
                rp_cur[r] = cur_rec.data() + static_cast<size_t>(r) * S;
            }

            // Reference: 1T non-staged DFS
            size_t ws_1t_4m = 0u;
            {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_TOWER_LCH;
                opts.num_threads = 1u;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
                ws_1t_4m = cheetah_plan_workspace_bytes(plan, S);
                cheetah::AlignedBuffer ws(ws_1t_4m);
                CHECK(cheetah_plan_encode(plan, S, op.data(), rp_ref.data(), ws.data(), ws_1t_4m) == CHEETAH_SUCCESS);
                cheetah_plan_destroy(plan);
            }

            // Cooperative live_nt across primary ISA + portable AVX2
            std::vector<CheetahCpuIsa> test_isas = {avail_isas[0]};
            if (S == 192u) {
                for (CheetahCpuIsa isa : avail_isas) {
                    if (isa == CHEETAH_ISA_AVX2 && isa != avail_isas[0]) {
                        test_isas.push_back(isa);
                        break;
                    }
                }
            }
            for (CheetahCpuIsa isa : test_isas) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_TOWER_LCH;
                opts.cpu_isa = isa;
                opts.num_threads = live_nt;
                CheetahPlan* plan = nullptr;
                CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
                const size_t wsb = cheetah_plan_workspace_bytes(plan, S);
                const size_t vwsb = cheetah_plan_verify_workspace_bytes(plan, S);
                if (wsb > ws_1t_4m) live_ws_staged = true;
                cheetah::AlignedBuffer ws(std::max(wsb, vwsb));

                // Short workspace rejection (encode + verify public advertised checks)
                CHECK(cheetah_plan_encode(plan, S, op.data(), rp_cur.data(), ws.data(), wsb - 1u) ==
                      CHEETAH_WORKSPACE_TOO_SMALL);
                std::vector<const void*> crp_ref(R);
                for (uint32_t r = 0u; r < R; ++r) crp_ref[r] = rp_ref[r];
                CHECK(cheetah_plan_verify(plan, S, op.data(), crp_ref.data(), ws.data(), vwsb - 1u) ==
                      CHEETAH_WORKSPACE_TOO_SMALL);

                // Bit-exact encode with 0 hot-path heap allocs!
                std::memset(cur_rec.data(), 0xA5, cur_rec.size());
                {
                    ScopedZeroAllocCheck guard("philch32_4m_staged_encode");
                    CHECK(cheetah_plan_encode(plan, S, op.data(), rp_cur.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
                }
                CHECK(std::memcmp(ref_rec.data(), cur_rec.data(), ref_rec.size()) == 0);

                // Verify (clean + 1-bit corruption)
                std::vector<const void*> crp(R);
                for (uint32_t r = 0u; r < R; ++r) crp[r] = rp_cur[r];
                {
                    ScopedZeroAllocCheck guard("philch32_4m_staged_verify");
                    CHECK(cheetah_plan_verify(plan, S, op.data(), crp.data(), ws.data(), vwsb) == CHEETAH_SUCCESS);
                }
                cur_rec.data()[0] ^= 0x01u;
                CHECK(cheetah_plan_verify(plan, S, op.data(), crp.data(), ws.data(), vwsb) ==
                      CHEETAH_DATA_CORRUPTED);
                cur_rec.data()[0] ^= 0x01u;

                // Burst decode (entire Block 1 [0..R) erased -> hits from_ptrs + to_ptrs path!)
                if (isa == avail_isas[0]) {
                    cheetah::AlignedBuffer burst_out(static_cast<size_t>(R) * S);
                    std::memset(burst_out.data(), 0x5A, burst_out.size());
                    std::vector<const void*> dec_orig = op;
                    std::vector<void*> out_orig(K, nullptr);
                    for (uint32_t i = 0u; i < R; ++i) {
                        dec_orig[i] = nullptr;
                        out_orig[i] = burst_out.data() + static_cast<size_t>(i) * S;
                    }
                    {
                        ScopedZeroAllocCheck guard("philch32_4m_staged_burst_decode");
                        CHECK(cheetah_plan_decode_ex(plan, S, dec_orig.data(), crp.data(),
                                                     out_orig.data(), nullptr, CHEETAH_DECODE_DATA_ONLY,
                                                     ws.data(), wsb) == CHEETAH_SUCCESS);
                    }
                    CHECK(std::memcmp(orig_slab.data(), burst_out.data(), burst_out.size()) == 0);

                    // Mixed data+parity DECODE_ALL (hits Alg 5 fft_slab / ifft_slab / fft_slab_from_src!)
                    if (S == 192u) {
                        const uint32_t e_d = 32u;
                        const uint32_t e_p = 8u;
                        cheetah::AlignedBuffer md_out(static_cast<size_t>(e_d) * S);
                        cheetah::AlignedBuffer mp_out(static_cast<size_t>(e_p) * S);
                        std::vector<const void*> m_orig = op;
                        std::vector<const void*> m_rec = crp;
                        std::vector<void*> mo(K, nullptr), mr(R, nullptr);
                        for (uint32_t i = 0u; i < e_d; ++i) {
                            const uint32_t idx = i * 97123u;
                            m_orig[idx] = nullptr;
                            mo[idx] = md_out.data() + static_cast<size_t>(i) * S;
                        }
                        for (uint32_t i = 0u; i < e_p; ++i) {
                            const uint32_t idx = i * 131071u;
                            m_rec[idx] = nullptr;
                            mr[idx] = mp_out.data() + static_cast<size_t>(i) * S;
                        }
                        {
                            ScopedZeroAllocCheck guard("philch32_4m_staged_mixed_decode_all");
                            CHECK(cheetah_plan_decode_ex(plan, S, m_orig.data(), m_rec.data(),
                                                         mo.data(), mr.data(), CHEETAH_DECODE_ALL,
                                                         ws.data(), wsb) == CHEETAH_SUCCESS);
                        }
                        for (uint32_t i = 0u; i < e_d; ++i) {
                            const uint32_t idx = i * 97123u;
                            CHECK(std::memcmp(op[idx], mo[idx], S) == 0);
                        }
                        for (uint32_t i = 0u; i < e_p; ++i) {
                            const uint32_t idx = i * 131071u;
                            CHECK(std::memcmp(crp[idx], mr[idx], S) == 0);
                        }
                    }
                }
                cheetah_plan_destroy(plan);
            }
        }
    }

    const char* live_tag = !run_4m_live
                               ? "skipped-ram-or-sanitizer"
                               : (live_ws_staged ? "staged-ws" : "fallback");
    std::printf("[PASS] PhiLCH32 Multi-Stage Strided L2 Staging (monotone WS, public 128K+3K S=192, "
                "4M live=%s[nt=%u])\n",
                live_tag, live_nt_used);
}

void test_frozen_golden_wire_vectors() {
    // Minimal self-contained SHA-256 to verify frozen v2.0.0 wire-format vectors
    // from tests/wire_vectors.json across every host-supported CPU ISA.
    struct Sha256 {
        uint32_t s[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        uint64_t bits = 0u;
        uint8_t buf[64]{};
        size_t len = 0u;
        static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
        void compress(const uint8_t blk[64]) {
            static constexpr uint32_t k[64] = {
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
                w[i] = (uint32_t(blk[4 * i]) << 24) | (uint32_t(blk[4 * i + 1]) << 16) |
                       (uint32_t(blk[4 * i + 2]) << 8) | uint32_t(blk[4 * i + 3]);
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
                const uint32_t t1 = h + S1 + ch + k[i] + w[i];
                const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                const uint32_t t2 = S0 + maj;
                h = g; g = f; f = e; e = d + t1;
                d = c; c = b; b = a; a = t1 + t2;
            }
            s[0] += a; s[1] += b; s[2] += c; s[3] += d;
            s[4] += e; s[5] += f; s[6] += g; s[7] += h;
        }
        void update(const uint8_t* p, size_t n) {
            bits += uint64_t(n) * 8ull;
            while (n > 0u) {
                const size_t take = std::min<size_t>(64u - len, n);
                std::memcpy(buf + len, p, take);
                len += take; p += take; n -= take;
                if (len == 64u) { compress(buf); len = 0u; }
            }
        }
        std::string hex() {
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

    // Read-only parser directly consuming the canonical frozen tests/wire_vectors.json
    // (zero hardcoded shadow copy, NEVER writes to tests/wire_vectors.json).
    auto bytes_to_hex = [](const uint8_t* p, size_t n) -> std::string {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.resize(n * 2u);
        for (size_t i = 0u; i < n; ++i) {
            out[i * 2u] = kHex[p[i] >> 4u];
            out[i * 2u + 1u] = kHex[p[i] & 0x0Fu];
        }
        return out;
    };
    auto extract_json_str = [](const std::string& obj, const char* key, std::string& out) -> bool {
        const std::string pat = std::string("\"") + key + "\"";
        const size_t kpos = obj.find(pat);
        if (kpos == std::string::npos) return false;
        const size_t colon = obj.find(':', kpos + pat.size());
        if (colon == std::string::npos) return false;
        const size_t q0 = obj.find('"', colon + 1u);
        if (q0 == std::string::npos) return false;
        const size_t q1 = obj.find('"', q0 + 1u);
        if (q1 == std::string::npos) return false;
        out = obj.substr(q0 + 1u, q1 - q0 - 1u);
        return true;
    };
    auto extract_json_u64 = [](const std::string& obj, const char* key, uint64_t& out) -> bool {
        const std::string pat = std::string("\"") + key + "\"";
        const size_t kpos = obj.find(pat);
        if (kpos == std::string::npos) return false;
        size_t pos = obj.find(':', kpos + pat.size());
        if (pos == std::string::npos) return false;
        ++pos;
        while (pos < obj.size() && (obj[pos] == ' ' || obj[pos] == '\t' || obj[pos] == '\n' || obj[pos] == '\r')) {
            ++pos;
        }
        if (pos >= obj.size() || obj[pos] < '0' || obj[pos] > '9') return false;
        uint64_t acc = 0u;
        while (pos < obj.size() && obj[pos] >= '0' && obj[pos] <= '9') {
            const uint64_t d = static_cast<uint64_t>(obj[pos] - '0');
            if (acc > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
            acc = acc * 10ull + d;
            ++pos;
        }
        if (pos < obj.size() && obj[pos] != ',' && obj[pos] != '}' && obj[pos] != ']' &&
            obj[pos] != ' ' && obj[pos] != '\t' && obj[pos] != '\n' && obj[pos] != '\r') {
            return false;
        }
        out = acc;
        return true;
    };
    auto parse_engine = [](const std::string& name) -> CheetahEngine {
        if (name == "AUTO") return CHEETAH_ENGINE_AUTO;
        if (name == "DIRECT") return CHEETAH_ENGINE_DIRECT;
        if (name == "GF256_LCH") return CHEETAH_ENGINE_GF256_LCH;
        if (name == "TOWER_LCH" || name == "TOWER_LCH_GF65536") return CHEETAH_ENGINE_TOWER_LCH;
        CHECK(false && "unknown engine name in tests/wire_vectors.json");
        return CHEETAH_ENGINE_AUTO;
    };

    namespace fs = std::filesystem;
    const fs::path search_paths[] = {
        fs::path(__FILE__).parent_path() / "wire_vectors.json",
        fs::path("tests/wire_vectors.json"),
        fs::path("../tests/wire_vectors.json"),
        fs::path("../../tests/wire_vectors.json"),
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

    uint64_t fmt_ver = 0u;
    CHECK(extract_json_u64(raw_json, "format_version", fmt_ver));
    CHECK(fmt_ver == 1u);

    const size_t vecs_key = raw_json.find("\"vectors\"");
    CHECK(vecs_key != std::string::npos);
    const size_t arr_open = raw_json.find('[', vecs_key);
    const size_t arr_close = raw_json.rfind(']');
    CHECK(arr_open != std::string::npos && arr_close != std::string::npos && arr_close > arr_open);
    const std::string arr_body = raw_json.substr(arr_open + 1u, arr_close - arr_open - 1u);

    struct GoldenVec {
        std::string name;
        CheetahEngine eng;
        CheetahEngine resolved;
        std::string resolved_name;
        uint32_t k;
        uint32_t r;
        size_t sb;
        uint32_t seed;
        std::string sha256;
        std::string head32_hex;
        std::string tail32_hex;
        std::string parity_hex;
    };
    std::vector<GoldenVec> vecs;
    size_t cursor = 0u;
    while (true) {
        const size_t ob = arr_body.find('{', cursor);
        if (ob == std::string::npos) break;
        const size_t cb = arr_body.find('}', ob);
        CHECK(cb != std::string::npos);
        const std::string obj = arr_body.substr(ob, cb - ob + 1u);
        cursor = cb + 1u;

        GoldenVec gv{};
        std::string eng_s;
        uint64_t kv = 0u, rv = 0u, sbv = 0u, seedv = 0u;
        CHECK(extract_json_str(obj, "name", gv.name));
        CHECK(extract_json_str(obj, "engine", eng_s));
        CHECK(extract_json_str(obj, "resolved_engine", gv.resolved_name));
        CHECK(extract_json_u64(obj, "k", kv));
        CHECK(extract_json_u64(obj, "r", rv));
        CHECK(extract_json_u64(obj, "shard_bytes", sbv));
        CHECK(extract_json_u64(obj, "seed", seedv));
        CHECK(extract_json_str(obj, "parity_sha256", gv.sha256));
        CHECK(extract_json_str(obj, "parity_head32_hex", gv.head32_hex));
        CHECK(extract_json_str(obj, "parity_tail32_hex", gv.tail32_hex));
        (void)extract_json_str(obj, "parity_hex", gv.parity_hex);

        gv.eng = parse_engine(eng_s);
        gv.resolved = parse_engine(gv.resolved_name);
        gv.k = static_cast<uint32_t>(kv);
        gv.r = static_cast<uint32_t>(rv);
        gv.sb = static_cast<size_t>(sbv);
        gv.seed = static_cast<uint32_t>(seedv);
        vecs.push_back(std::move(gv));
    }
    CHECK(vecs.size() == 11u);
    {
        // Verify unique expected 11 frozen vector names and full-hex payload count (6 full-hex vectors).
        std::vector<std::string> names;
        names.reserve(vecs.size());
        size_t full_hex_count = 0u;
        for (const auto& v : vecs) {
            CHECK(!v.name.empty());
            CHECK(v.sha256.size() == 64u);
            CHECK(v.head32_hex.size() == 64u);
            CHECK(v.tail32_hex.size() == 64u);
            if (!v.parity_hex.empty()) {
                CHECK(v.parity_hex.size() == static_cast<size_t>(v.r) * v.sb * 2u);
                ++full_hex_count;
            }
            names.push_back(v.name);
        }
        std::sort(names.begin(), names.end());
        CHECK(std::unique(names.begin(), names.end()) == names.end());
        CHECK(full_hex_count == 6u);
    }

    const std::vector<CheetahCpuIsa> avail = probe_available_isas();
    CHECK(!avail.empty());
    for (const auto& v : vecs) {
        cheetah::AlignedBuffer data_slab(static_cast<size_t>(v.k) * v.sb);
        std::vector<const void*> data_ptrs(v.k);
        for (uint32_t i = 0u; i < v.k; ++i) {
            uint8_t* p = data_slab.data() + static_cast<size_t>(i) * v.sb;
            for (size_t j = 0u; j < v.sb; ++j) {
                p[j] = static_cast<uint8_t>((uint64_t(i) * 37ull + uint64_t(j) * 13ull + uint64_t(v.seed)) & 0xFFu);
            }
            data_ptrs[i] = p;
        }
        const size_t total_par_bytes = static_cast<size_t>(v.r) * v.sb;
        for (CheetahCpuIsa isa : avail) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = v.eng;
            opts.cpu_isa = isa;
            opts.num_threads = 1u;
            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(v.k, v.r, v.sb, &opts, &plan) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_engine(plan) == v.resolved);
            CHECK(std::strcmp(cheetah_engine_name(cheetah_plan_engine(plan)), v.resolved_name.c_str()) == 0);
            const size_t wsb = cheetah_plan_workspace_bytes(plan, v.sb);
            cheetah::AlignedBuffer ws(wsb);
            cheetah::AlignedBuffer par_slab(total_par_bytes);
            std::vector<void*> par_ptrs(v.r);
            std::vector<const void*> par_cptrs(v.r);
            for (uint32_t r = 0u; r < v.r; ++r) {
                par_ptrs[r] = par_slab.data() + static_cast<size_t>(r) * v.sb;
                par_cptrs[r] = par_ptrs[r];
            }
            CHECK(cheetah_plan_encode(plan, v.sb, data_ptrs.data(), par_ptrs.data(), ws.data(), wsb) == CHEETAH_SUCCESS);
            Sha256 h;
            h.update(par_slab.data(), total_par_bytes);
            CHECK(h.hex() == v.sha256);
            CHECK(total_par_bytes >= 32u);
            CHECK(bytes_to_hex(par_slab.data(), 32u) == v.head32_hex);
            CHECK(bytes_to_hex(par_slab.data() + total_par_bytes - 32u, 32u) == v.tail32_hex);
            if (!v.parity_hex.empty()) {
                CHECK(bytes_to_hex(par_slab.data(), total_par_bytes) == v.parity_hex);
            }
            const size_t vwsb = cheetah_plan_verify_workspace_bytes(plan, v.sb);
            cheetah::AlignedBuffer vws(vwsb);
            CHECK(cheetah_plan_verify(plan, v.sb, data_ptrs.data(), par_cptrs.data(),
                                      vws.data(), vws.size()) == CHEETAH_SUCCESS);
            cheetah_plan_destroy(plan);
        }
    }
    std::printf("[PASS] Frozen v2.0.0 Golden Wire Vectors (11/11 parsed directly from tests/wire_vectors.json across all host ISAs)\n");
}

void test_cpp20_concepts_staged_overlap_and_boundaries() {
    // 1. BUG-20: Compile-time rejection of volatile pointees in cheetah.hpp concepts
    static_assert(cheetah::detail::ByteOrVoidPointer<void*>);
    static_assert(cheetah::detail::ByteOrVoidPointer<const void*>);
    static_assert(cheetah::detail::ByteOrVoidPointer<uint8_t*>);
    static_assert(cheetah::detail::ByteOrVoidPointer<const uint8_t*>);
    static_assert(cheetah::detail::ByteOrVoidPointer<char*>);
    static_assert(cheetah::detail::ByteOrVoidPointer<const char*>);
    static_assert(cheetah::detail::ByteOrVoidPointer<unsigned char*>);
    static_assert(cheetah::detail::ByteOrVoidPointer<const unsigned char*>);
    static_assert(cheetah::detail::ByteOrVoidPointer<std::byte*>);
    static_assert(cheetah::detail::ByteOrVoidPointer<const std::byte*>);

    static_assert(!cheetah::detail::ByteOrVoidPointer<volatile void*>);
    static_assert(!cheetah::detail::ByteOrVoidPointer<const volatile void*>);
    static_assert(!cheetah::detail::ByteOrVoidPointer<volatile uint8_t*>);
    static_assert(!cheetah::detail::ByteOrVoidPointer<const volatile uint8_t*>);
    static_assert(!cheetah::detail::ByteOrVoidPointer<volatile char*>);
    static_assert(!cheetah::detail::ByteOrVoidPointer<const volatile char*>);
    static_assert(!cheetah::detail::ByteOrVoidPointer<volatile unsigned char*>);
    static_assert(!cheetah::detail::ByteOrVoidPointer<volatile std::byte*>);
    static_assert(!cheetah::detail::ByteOrVoidPointer<const volatile std::byte*>);
    static_assert(!cheetah::detail::ByteOrVoidPointer<int*>);

    static_assert(cheetah::detail::ContiguousPointerRange<std::vector<const uint8_t*>>);
    static_assert(cheetah::detail::ContiguousMutPointerRange<std::vector<uint8_t*>>);
    static_assert(!cheetah::detail::ContiguousMutPointerRange<std::vector<const uint8_t*>>);
    static_assert(CHEETAH_ISA_AVX512_GFNI == 6u && CHEETAH_ISA_AVX512 == 7u);
    static_assert(!cheetah::detail::ContiguousPointerRange<uint8_t* volatile[4]>);
    static_assert(!cheetah::detail::ContiguousMutPointerRange<uint8_t* volatile[4]>);
    static_assert(!cheetah::detail::ContiguousPointerRange<std::array<volatile uint8_t*, 4>>);
    static_assert(!cheetah::detail::ContiguousMutPointerRange<std::array<volatile uint8_t*, 4>>);
    static_assert(!cheetah::detail::ContiguousPointerRange<std::vector<const volatile std::byte*>>);
    static_assert(!cheetah::detail::ContiguousPointerRange<std::vector<volatile void*>>);

    // Wraparound-safe cpp_spans_overlap near and actually wrapping past UINTPTR_MAX
    {
        const uintptr_t near_max = std::numeric_limits<uintptr_t>::max() - uintptr_t{128u};
        const void* p1 = reinterpret_cast<const void*>(near_max);
        const void* p2 = reinterpret_cast<const void*>(near_max + uintptr_t{64u});
        CHECK(cheetah::detail::cpp_spans_overlap(p1, 64u, p2, 64u) == false);
        CHECK(cheetah::detail::cpp_spans_overlap(p1, 65u, p2, 64u) == true);
        CHECK(cheetah::detail::cpp_spans_overlap(p2, 64u, p1, 65u) == true);
        // True past-UINTPTR_MAX wraparound: p_hi + 256 would wrap past max without subtraction guard.
        const void* p_hi = reinterpret_cast<const void*>(std::numeric_limits<uintptr_t>::max() - uintptr_t{63u});
        const void* p_lo = reinterpret_cast<const void*>(uintptr_t{64u});
        CHECK(cheetah::detail::cpp_spans_overlap(p_hi, 256u, p_lo, 64u) == false);
        CHECK(cheetah::detail::cpp_spans_overlap(p_hi, 256u, p_hi, 64u) == true);
    }

    // 2. BUG-21: Typed pointer-range overlap validation matches raw C API parity!
    {
        const uint32_t K = 8u;
        const uint32_t R = 4u;
        const size_t S = 128u;
        cheetah::Codec codec(K, R, S);
        const size_t enc_wsb = codec.workspace_bytes(S);
        const size_t cor_wsb = codec.correct_workspace_bytes(S);
        const size_t ws_size = std::max<size_t>({enc_wsb, cor_wsb, 8192u});
        cheetah::Workspace ws(ws_size);
        ws.reserve_pointer_staging(K + R, 2u * (K + R));

        cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
        cheetah::AlignedBuffer par_slab(static_cast<size_t>(R) * S);
        cheetah::AlignedBuffer out_orig_slab(static_cast<size_t>(K) * S);
        cheetah::AlignedBuffer out_par_slab(static_cast<size_t>(R) * S);
        std::vector<uint8_t*> orig_ptrs(K);
        std::vector<const uint8_t*> orig_cptrs(K);
        std::vector<uint8_t*> par_ptrs(R);
        std::vector<const uint8_t*> par_cptrs(R);
        std::vector<uint8_t*> out_orig_ptrs(K);
        std::vector<uint8_t*> out_par_ptrs(R);
        for (uint32_t i = 0u; i < K; ++i) {
            orig_ptrs[i] = orig_slab.data() + static_cast<size_t>(i) * S;
            fill_deterministic(orig_ptrs[i], S, 0xB2100u + i);
            orig_cptrs[i] = orig_ptrs[i];
            out_orig_ptrs[i] = out_orig_slab.data() + static_cast<size_t>(i) * S;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            par_ptrs[r] = par_slab.data() + static_cast<size_t>(r) * S;
            par_cptrs[r] = par_ptrs[r];
            out_par_ptrs[r] = out_par_slab.data() + static_cast<size_t>(r) * S;
        }
        CHECK(codec.encode(S, orig_cptrs, par_ptrs, ws) == CHEETAH_SUCCESS);

        // (a) Typed pointer array residing inside `workspace` MUST be rejected across all 6 entry points!
        auto* ws_const_orig = ::new (static_cast<void*>(ws.data())) const uint8_t*[K];
        auto* ws_mut_orig = ::new (static_cast<void*>(ws.data() + 256u)) uint8_t*[K];
        auto* ws_mut_par = ::new (static_cast<void*>(ws.data() + 512u)) uint8_t*[R];
        auto* ws_const_par = ::new (static_cast<void*>(ws.data() + 768u)) const uint8_t*[R];
        for (uint32_t i = 0u; i < K; ++i) {
            ws_const_orig[i] = orig_cptrs[i];
            ws_mut_orig[i] = orig_ptrs[i];
        }
        for (uint32_t r = 0u; r < R; ++r) {
            ws_mut_par[r] = par_ptrs[r];
            ws_const_par[r] = par_cptrs[r];
        }
        std::span<const uint8_t*> ws_co_span(ws_const_orig, K);
        std::span<uint8_t*> ws_mo_span(ws_mut_orig, K);
        std::span<uint8_t*> ws_mp_span(ws_mut_par, R);
        std::span<const uint8_t*> ws_cp_span(ws_const_par, R);

        CHECK(codec.encode(S, ws_co_span, par_ptrs, ws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(codec.encode(S, orig_cptrs, ws_mp_span, ws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(codec.verify(S, ws_co_span, par_cptrs, ws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(codec.verify(S, orig_cptrs, ws_cp_span, ws) == CHEETAH_INVALID_ARGUMENT);

        uint32_t err_idx[4] = {99u, 99u, 99u, 99u};
        cheetah::ErrorReport rep = cheetah::make_error_report(err_idx, 4u);
        rep.num_errors = 77u;
        rep.num_erasures = 88u;
        CHECK(codec.locate(S, ws_co_span, par_cptrs, &rep, ws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(rep.num_errors == 77u && rep.num_erasures == 88u && err_idx[0] == 99u);
        CHECK(codec.correct(S, ws_mo_span, par_cptrs, out_orig_ptrs, &rep, ws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(codec.correct(S, orig_ptrs, ws_mp_span, out_orig_ptrs, out_par_ptrs,
                            CHEETAH_CORRECT_ALL, &rep, ws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(rep.num_errors == 77u && rep.num_erasures == 88u && err_idx[0] == 99u);

        ws_const_orig[0] = nullptr;
        CHECK(codec.decode(S, ws_co_span, par_cptrs, out_orig_ptrs, ws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(codec.decode_all(S, ws_co_span, par_cptrs, out_orig_ptrs, out_par_ptrs, ws) == CHEETAH_INVALID_ARGUMENT);

        // v1.1: +1B shard is valid, so pointer-array-vs-workspace overlap returns INVALID_ARGUMENT!
        ws_const_orig[0] = orig_cptrs[0] + 1u;
        CHECK(codec.encode(S, ws_co_span, par_ptrs, ws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(codec.verify(S, ws_co_span, par_cptrs, ws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(codec.locate(S, ws_co_span, par_cptrs, &rep, ws) == CHEETAH_INVALID_ARGUMENT);

        // Precedence parity: s > R in typed correct returns CHEETAH_NEED_MORE_DATA even when array overlaps ws!
        for (uint32_t i = 0u; i <= R; ++i) ws_mut_orig[i] = nullptr;
        CHECK(codec.correct(S, ws_mo_span, par_cptrs, out_orig_ptrs, &rep, ws) == CHEETAH_NEED_MORE_DATA);
        CHECK(rep.num_erasures == R + 1u);

        // (b) Typed pointer array residing inside a writable parity/recovered shard MUST be rejected!
        auto* par_arr_in_shard = ::new (static_cast<void*>(par_ptrs[0])) uint8_t*[R];
        for (uint32_t r = 0u; r < R; ++r) par_arr_in_shard[r] = par_ptrs[r];
        std::span<uint8_t*> par_in_shard_span(par_arr_in_shard, R);
        CHECK(codec.encode(S, orig_cptrs, par_in_shard_span, ws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(codec.correct(S, orig_ptrs, par_in_shard_span, out_orig_ptrs, out_par_ptrs,
                            CHEETAH_CORRECT_ALL, &rep, ws) == CHEETAH_INVALID_ARGUMENT);

        auto* out_arr_in_shard = ::new (static_cast<void*>(out_orig_ptrs[0])) uint8_t*[K];
        for (uint32_t i = 0u; i < K; ++i) out_arr_in_shard[i] = out_orig_ptrs[i];
        std::span<uint8_t*> out_in_shard_span(out_arr_in_shard, K);
        std::vector<const uint8_t*> er_orig_c = orig_cptrs;
        er_orig_c[0] = nullptr;
        CHECK(codec.decode(S, er_orig_c, par_cptrs, out_in_shard_span, ws) == CHEETAH_INVALID_ARGUMENT);
        CHECK(codec.decode_all(S, er_orig_c, par_cptrs, out_in_shard_span, out_par_ptrs, ws) == CHEETAH_INVALID_ARGUMENT);
        std::vector<uint8_t*> er_orig_m = orig_ptrs;
        er_orig_m[0] = nullptr;
        CHECK(codec.correct(S, er_orig_m, par_cptrs, out_in_shard_span, &rep, ws) == CHEETAH_INVALID_ARGUMENT);

        // P1-1 regression: invalid survivor span in resolve_report_array_overlap MUST NOT
        // dereference unread out_orig_raw[i] (even when partial ov_sd > 0 && rec_dest_overlap)!
        {
            std::vector<uint8_t*> bad_surv_orig = orig_ptrs;
            bad_surv_orig[0] = nullptr;
            // Aligned pointer whose [p, p+S) wraps past UINTPTR_MAX triggers early INVALID_ARGUMENT in survivor scan.
            const uintptr_t wrap_aligned = (std::numeric_limits<uintptr_t>::max() - uintptr_t{63u}) & ~uintptr_t{63u};
            bad_surv_orig[1] = reinterpret_cast<uint8_t*>(wrap_aligned);
            // Make total erasures > R after index 1 so out_orig_raw[0] is an unread destination.
            for (uint32_t i = 2u; i <= R + 1u && i < K; ++i) bad_surv_orig[i] = nullptr;
            std::vector<uint8_t*> poison_out_orig = out_orig_ptrs;
            poison_out_orig[0] = out_orig_ptrs[0] + 1u;  // Misaligned sentinel: must NEVER be checked!

            // Place out_par array overlapping out_report->error_indices (disjoint from *out_report)
            // so rec_dest_overlap triggers resolve_report_array_overlap with zero object-lifetime UB.
            alignas(64) uint8_t rep_arr_buf[128] = {};
            auto* out_par_ov = ::new (static_cast<void*>(rep_arr_buf)) uint8_t*[R];
            for (uint32_t r = 0u; r < R; ++r) out_par_ov[r] = out_par_ptrs[r];
            std::span<uint8_t*> out_par_ov_span(out_par_ov, R);
            CheetahErrorReport rep_ov = cheetah::make_error_report(
                reinterpret_cast<uint32_t*>(rep_arr_buf), R);
            CHECK(codec.correct(S, bad_surv_orig, par_ptrs, poison_out_orig, out_par_ov_span,
                                CHEETAH_CORRECT_ALL, &rep_ov, ws) == CHEETAH_INVALID_ARGUMENT);
        }
    }

    // 3. BUG-32 & BUG-33: Field transitions (N=256/257, 65536/65537), HR/LR spillover,
    //    sparse impulse cross-ISA parity, and GF32 64/128/192/320B tails across all ISAs & 1T/4T!
    const std::vector<CheetahCpuIsa> avail = probe_available_isas();
    CHECK(!avail.empty());
    {
        struct BoundaryCase {
            CheetahEngine eng;
            uint32_t K;
            uint32_t R;
            size_t S;
            uint32_t impulse_shard;
            size_t impulse_off;
            uint8_t impulse_val;
        };
        const BoundaryCase bcases[] = {
            // GF8 -> GF16 transition (N=256 vs N=257)
            {CHEETAH_ENGINE_AUTO,      240u,  16u,  64u,    0u,   0u, 0x01u},
            {CHEETAH_ENGINE_AUTO,      252u,   4u,  64u,  251u,  63u, 0x80u},
            {CHEETAH_ENGINE_AUTO,      241u,  16u,  64u,  120u,  31u, 0x5Au},
            {CHEETAH_ENGINE_AUTO,      253u,   4u,  64u,  252u,  63u, 0xA5u},
            // HR & LR spillover profiles
            {CHEETAH_ENGINE_GF256_LCH, 200u,  56u,  64u,   55u,  17u, 0x01u},
            {CHEETAH_ENGINE_GF256_LCH,  56u, 200u,  64u,   55u,  63u, 0x7Fu},
            {CHEETAH_ENGINE_TOWER_LCH, 300u,  40u,  64u,  299u,  63u, 0x01u},
            {CHEETAH_ENGINE_TOWER_LCH,  40u, 300u,  64u,   39u,  32u, 0x80u},
            // GF16 -> GF32 transition (N=65536 vs N=65537) + sparse impulses
            {CHEETAH_ENGINE_AUTO,    65532u,   4u,  64u, 65531u,  63u, 0x01u},
            {CHEETAH_ENGINE_AUTO,    65533u,   4u,  64u, 65532u,  63u, 0x01u},
            {CHEETAH_ENGINE_AUTO,    65533u,   4u, 128u,     0u,  64u, 0x80u},
            {CHEETAH_ENGINE_AUTO,    65533u,   4u, 192u, 32768u, 191u, 0x3Cu},
            {CHEETAH_ENGINE_AUTO,    65533u,   4u, 320u, 65532u, 257u, 0xC3u},
        };
        for (const auto& bc : bcases) {
            cheetah::AlignedBuffer zero_shard(bc.S);
            cheetah::AlignedBuffer imp_shard(bc.S);
            std::memset(zero_shard.data(), 0, bc.S);
            std::memset(imp_shard.data(), 0, bc.S);
            imp_shard.data()[bc.impulse_off] = bc.impulse_val;

            std::vector<const void*> data_ptrs(bc.K, zero_shard.data());
            data_ptrs[bc.impulse_shard] = imp_shard.data();

            // Compute scalar reference parity first
            CheetahOptions ref_opts = cheetah_options_default();
            ref_opts.engine = bc.eng;
            ref_opts.cpu_isa = CHEETAH_ISA_SCALAR;
            ref_opts.num_threads = 1u;
            CheetahPlan* ref_plan = nullptr;
            CHECK(cheetah_plan_create(bc.K, bc.R, bc.S, &ref_opts, &ref_plan) == CHEETAH_SUCCESS);
            const size_t ref_wsb = cheetah_plan_workspace_bytes(ref_plan, bc.S);
            cheetah::AlignedBuffer ref_ws(ref_wsb);
            cheetah::AlignedBuffer ref_par(static_cast<size_t>(bc.R) * bc.S);
            std::vector<void*> ref_par_ptrs(bc.R);
            for (uint32_t r = 0u; r < bc.R; ++r) ref_par_ptrs[r] = ref_par.data() + static_cast<size_t>(r) * bc.S;
            CHECK(cheetah_plan_encode(ref_plan, bc.S, data_ptrs.data(), ref_par_ptrs.data(),
                                      ref_ws.data(), ref_wsb) == CHEETAH_SUCCESS);
            cheetah_plan_destroy(ref_plan);

            const uint32_t thread_list[] = {1u, 4u};
            for (CheetahCpuIsa isa : avail) {
                for (uint32_t nt : thread_list) {
                    if (nt > 1u && bc.K < 65532u && isa != avail[0]) continue;
                    CheetahOptions opts = cheetah_options_default();
                    opts.engine = bc.eng;
                    opts.cpu_isa = isa;
                    opts.num_threads = nt;
                    CheetahPlan* plan = nullptr;
                    CHECK(cheetah_plan_create(bc.K, bc.R, bc.S, &opts, &plan) == CHEETAH_SUCCESS);
                    const size_t wsb = cheetah_plan_workspace_bytes(plan, bc.S);
                    cheetah::AlignedBuffer ws(wsb);
                    cheetah::AlignedBuffer par_slab(static_cast<size_t>(bc.R) * bc.S);
                    std::vector<void*> par_ptrs(bc.R);
                    std::vector<const void*> par_cptrs(bc.R);
                    for (uint32_t r = 0u; r < bc.R; ++r) {
                        par_ptrs[r] = par_slab.data() + static_cast<size_t>(r) * bc.S;
                        par_cptrs[r] = par_ptrs[r];
                    }
                    CHECK(cheetah_plan_encode(plan, bc.S, data_ptrs.data(), par_ptrs.data(),
                                              ws.data(), wsb) == CHEETAH_SUCCESS);
                    CHECK(std::memcmp(par_slab.data(), ref_par.data(), par_slab.size()) == 0);

                    const size_t vwsb = cheetah_plan_verify_workspace_bytes(plan, bc.S);
                    cheetah::AlignedBuffer vws(vwsb);
                    CHECK(cheetah_plan_verify(plan, bc.S, data_ptrs.data(), par_cptrs.data(),
                                              vws.data(), vws.size()) == CHEETAH_SUCCESS);

                    // Mixed data + parity erasure decode_all (erase impulse shard + shard 0 if distinct + parity 0)
                    std::vector<const void*> dec_d = data_ptrs;
                    std::vector<const void*> dec_p = par_cptrs;
                    cheetah::AlignedBuffer rec_imp(bc.S);
                    cheetah::AlignedBuffer rec_d0(bc.S);
                    cheetah::AlignedBuffer rec_p0(bc.S);
                    std::vector<void*> out_d(bc.K, nullptr);
                    std::vector<void*> out_p(bc.R, nullptr);
                    dec_d[bc.impulse_shard] = nullptr;
                    out_d[bc.impulse_shard] = rec_imp.data();
                    if (bc.impulse_shard != 0u && bc.R >= 3u) {
                        dec_d[0] = nullptr;
                        out_d[0] = rec_d0.data();
                    }
                    if (bc.R >= 2u) {
                        dec_p[0] = nullptr;
                        out_p[0] = rec_p0.data();
                    }
                    CHECK(cheetah_plan_decode_ex(plan, bc.S, dec_d.data(), dec_p.data(),
                                                 out_d.data(), out_p.data(), CHEETAH_DECODE_ALL,
                                                 ws.data(), wsb) == CHEETAH_SUCCESS);
                    CHECK(std::memcmp(rec_imp.data(), imp_shard.data(), bc.S) == 0);
                    if (bc.impulse_shard != 0u && bc.R >= 3u) {
                        CHECK(std::memcmp(rec_d0.data(), zero_shard.data(), bc.S) == 0);
                    }
                    if (bc.R >= 2u) {
                        CHECK(std::memcmp(rec_p0.data(), ref_par.data(), bc.S) == 0);
                    }

                    // For GF32 tail geometries (64/128/192/320B), verify corrupted-tail verify + Shard-EC locate
                    if (bc.K == 65533u && nt == 1u) {
                        cheetah::AlignedBuffer bad_imp(bc.S);
                        std::memcpy(bad_imp.data(), imp_shard.data(), bc.S);
                        bad_imp.data()[bc.S - 1u] ^= 0x55u;
                        std::vector<const void*> loc_d = data_ptrs;
                        loc_d[bc.impulse_shard] = bad_imp.data();
                        CHECK(cheetah_plan_verify(plan, bc.S, loc_d.data(), par_cptrs.data(),
                                                  vws.data(), vws.size()) == CHEETAH_DATA_CORRUPTED);
                        uint32_t eidx[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
                        CheetahErrorReport lrep = cheetah::make_error_report(eidx, 4u);
                        const size_t cwsb = cheetah_plan_correct_workspace_bytes(plan, bc.S);
                        CHECK(cwsb > 0u);
                        cheetah::AlignedBuffer cws(cwsb);
                        CHECK(cheetah_plan_locate(plan, bc.S, loc_d.data(), par_cptrs.data(),
                                                  &lrep, cws.data(), cwsb) == CHEETAH_SUCCESS);
                        CHECK(lrep.num_errors == 1u && lrep.num_erasures == 0u && eidx[0] == bc.impulse_shard);
                    }
                    cheetah_plan_destroy(plan);
                }
            }
        }
    }

    // 4. BUG-33: Allocation-free large-shard arithmetic boundaries (2^31 ± 64, 2^32 ± 64, SIZE_MAX/4)
    if constexpr (sizeof(size_t) >= 8u) {
        const size_t boundary_sizes[] = {
            size_t{64u},
            size_t{4096u},
            (size_t{1u} << 31u) - size_t{64u},
            (size_t{1u} << 31u),
            (size_t{1u} << 31u) + size_t{64u},
            (size_t{1u} << 32u) - size_t{64u},
            (size_t{1u} << 32u),
            (size_t{1u} << 32u) + size_t{64u},
        };
        struct SizeShape { CheetahEngine eng; uint32_t K; uint32_t R; };
        const SizeShape sshapes[] = {
            {CHEETAH_ENGINE_DIRECT,    10u, 4u},
            {CHEETAH_ENGINE_GF256_LCH, 48u, 16u},
            {CHEETAH_ENGINE_TOWER_LCH, 300u, 16u},
            {CHEETAH_ENGINE_TOWER_LCH, 65537u, 4u},
        };
        const size_t over_max = ((std::numeric_limits<size_t>::max() / size_t{4u}) & ~size_t{63u}) + size_t{64u};
        for (const auto& ss : sshapes) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = ss.eng;
            opts.num_threads = 1u;
            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(ss.K, ss.R, 64u, &opts, &plan) == CHEETAH_SUCCESS);
            size_t prev_ws = 0u;
            size_t prev_cws = 0u;
            size_t prev_one_ws = 0u;
            for (size_t sb : boundary_sizes) {
                const size_t ws = cheetah_plan_workspace_bytes(plan, sb);
                const size_t cws = cheetah_plan_correct_workspace_bytes(plan, sb);
                const size_t one_ws = cheetah_workspace_bytes(ss.K, ss.R, sb, &opts);
                CHECK(ws > 0u);
                CHECK(cws > 0u);
                CHECK(one_ws > 0u);
                CHECK(ws >= prev_ws);
                CHECK(cws >= prev_cws);
                CHECK(one_ws >= prev_one_ws);
                // A plan created with hint_buffer_bytes == sb must match one-shot sizing exactly.
                CheetahPlan* plan_sb = nullptr;
                CHECK(cheetah_plan_create(ss.K, ss.R, sb, &opts, &plan_sb) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_workspace_bytes(plan_sb, sb) == one_ws);
                CHECK(cheetah_plan_correct_workspace_bytes(plan_sb, sb) > 0u);
                cheetah_plan_destroy(plan_sb);
                prev_ws = ws;
                prev_cws = cws;
                prev_one_ws = one_ws;
            }
            CHECK(cheetah_plan_workspace_bytes(plan, over_max) == 0u);
            CHECK(cheetah_plan_verify_workspace_bytes(plan, over_max) == 0u);
            CHECK(cheetah_plan_correct_workspace_bytes(plan, over_max) == 0u);
            cheetah_plan_destroy(plan);
        }
    }

    std::printf("[PASS] C++20 concepts (BUG-20), staged pointer-array overlap (BUG-21), field/tail impulses (BUG-32), & large-shard sizing (BUG-33)\n");
}


enum class V11GuardMode : int {
    EndAdjacent = 0,
    StartAdjacent = 1
};

struct V11GuardedBuf {
    uint8_t* raw = nullptr;
    size_t total_bytes = 0u;
    uint8_t* mid = nullptr;
    size_t mid_bytes = 0u;
    uint8_t* ptr = nullptr;
    size_t len = 0u;
    bool is_mmap = false;

    V11GuardedBuf() = default;
    V11GuardedBuf(const V11GuardedBuf&) = delete;
    V11GuardedBuf& operator=(const V11GuardedBuf&) = delete;

    V11GuardedBuf(V11GuardedBuf&& o) noexcept
        : raw(o.raw),
          total_bytes(o.total_bytes),
          mid(o.mid),
          mid_bytes(o.mid_bytes),
          ptr(o.ptr),
          len(o.len),
          is_mmap(o.is_mmap) {
        o.raw = nullptr;
        o.total_bytes = 0u;
        o.mid = nullptr;
        o.mid_bytes = 0u;
        o.ptr = nullptr;
        o.len = 0u;
        o.is_mmap = false;
    }

    V11GuardedBuf& operator=(V11GuardedBuf&& o) noexcept {
        if (this != &o) {
            release();
            raw = o.raw;
            total_bytes = o.total_bytes;
            mid = o.mid;
            mid_bytes = o.mid_bytes;
            ptr = o.ptr;
            len = o.len;
            is_mmap = o.is_mmap;
            o.raw = nullptr;
            o.total_bytes = 0u;
            o.mid = nullptr;
            o.mid_bytes = 0u;
            o.ptr = nullptr;
            o.len = 0u;
            o.is_mmap = false;
        }
        return *this;
    }

    ~V11GuardedBuf() { release(); }

    void release() noexcept {
        if (!raw) return;
#if defined(__unix__) || defined(__APPLE__)
        if (is_mmap) {
            (void)::munmap(raw, total_bytes);
            raw = nullptr;
            return;
        }
#endif
        cheetah_free_aligned(raw);
        raw = nullptr;
    }

    void init(size_t s_bytes, V11GuardMode mode, size_t misalign) {
        release();
        CHECK(s_bytes > 0u);
        len = s_bytes;
#if defined(__unix__) || defined(__APPLE__)
        const long psz_raw = ::sysconf(_SC_PAGESIZE);
        const size_t psz = (psz_raw > 0) ? static_cast<size_t>(psz_raw) : size_t(4096u);
        mid_bytes = ((s_bytes + 128u + psz - 1u) / psz) * psz;
        total_bytes = psz + mid_bytes + psz;
        void* m = ::mmap(nullptr, total_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(m != MAP_FAILED);
        raw = static_cast<uint8_t*>(m);
        mid = raw + psz;
        is_mmap = true;
        CHECK(::mprotect(mid, mid_bytes, PROT_READ | PROT_WRITE) == 0);
        if (mode == V11GuardMode::EndAdjacent) {
            ptr = mid + mid_bytes - s_bytes;
        } else {
            CHECK(misalign < 64u);
            ptr = mid + misalign;
        }
#else
        mid_bytes = s_bytes + 256u;
        total_bytes = mid_bytes;
        raw = static_cast<uint8_t*>(cheetah_alloc_aligned(total_bytes));
        CHECK(raw != nullptr);
        mid = raw;
        is_mmap = false;
        if (mode == V11GuardMode::EndAdjacent) {
            ptr = mid + 128u - (s_bytes & 63u);
        } else {
            ptr = mid + 64u + (misalign & 63u);
        }
#endif
        if (ptr > mid) {
            std::memset(mid, 0xC7, static_cast<size_t>(ptr - mid));
        }
        uint8_t* after = ptr + len;
        uint8_t* mid_end = mid + mid_bytes;
        if (mid_end > after) {
            std::memset(after, 0xE3, static_cast<size_t>(mid_end - after));
        }
    }

    void set_read_only() const {
#if defined(__unix__) || defined(__APPLE__)
        if (is_mmap) {
            CHECK(::mprotect(mid, mid_bytes, PROT_READ) == 0);
        }
#endif
    }

    void set_read_write() const {
#if defined(__unix__) || defined(__APPLE__)
        if (is_mmap) {
            CHECK(::mprotect(mid, mid_bytes, PROT_READ | PROT_WRITE) == 0);
        }
#endif
    }

    void verify_canaries() const {
        for (const uint8_t* p = mid; p < ptr; ++p) {
            CHECK(*p == 0xC7u);
        }
        const uint8_t* mid_end = mid + mid_bytes;
        for (const uint8_t* p = ptr + len; p < mid_end; ++p) {
            CHECK(*p == 0xE3u);
        }
    }
};

void test_v11_arbitrary_s_and_guard_pages() {
    // Discover all explicit SIMD/Scalar ISAs supported on the running host.
    std::vector<CheetahCpuIsa> host_isas;
    const CheetahCpuIsa candidate_isas[] = {
        CHEETAH_ISA_SCALAR,
        CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_AVX2,
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_AVX512,
        CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_NEON,
    };
    for (CheetahCpuIsa isa : candidate_isas) {
        CheetahOptions probe = cheetah_options_default();
        probe.cpu_isa = isa;
        CheetahPlan* p = nullptr;
        const CheetahResult rc = cheetah_plan_create(8u, 4u, 256u, &probe, &p);
        if (rc == CHEETAH_SUCCESS) {
            host_isas.push_back(isa);
            cheetah_plan_destroy(p);
        } else {
            CHECK(rc == CHEETAH_PLATFORM_UNSUPPORTED);
        }
    }
    CHECK(!host_isas.empty() && host_isas.front() == CHEETAH_ISA_SCALAR);

    // 1. All GF(2^8) & GF(2^16) engine regimes with PROT_NONE start/end guard pages,
    //    PROT_READ inputs, +0..+63 B misalignments, zero hot-path allocations, and cross-ISA parity.
    struct V11Shape {
        CheetahEngine engine;
        uint32_t K;
        uint32_t R;
        size_t gran;
        bool full_size_sweep;
    };
    const V11Shape shapes[] = {
        {CHEETAH_ENGINE_DIRECT,    8u,   1u,   1u, false}, // RAID-5 (R=1, 0B verify ws)
        {CHEETAH_ENGINE_DIRECT,    10u,  2u,   1u, false}, // RAID-6 (R=2, 0B verify ws)
        {CHEETAH_ENGINE_DIRECT,    1u,   3u,   1u, false}, // K=1 regression guard
        {CHEETAH_ENGINE_DIRECT,    10u,  4u,   1u, true},  // Direct Cauchy GF8
        {CHEETAH_ENGINE_DIRECT,    20u,  12u,  1u, false}, // Direct GF8 merged-row ed<=16
        {CHEETAH_ENGINE_GF256_LCH, 32u,  32u,  1u, true},  // Solana Agave 32+32
        {CHEETAH_ENGINE_GF256_LCH, 96u,  24u,  1u, false}, // Multi-level LCH GF8
        {CHEETAH_ENGINE_DIRECT,    300u, 4u,   2u, true},  // Direct Cauchy GF16
        {CHEETAH_ENGINE_TOWER_LCH, 300u, 20u,  2u, true},  // Tower PhiLCH16 high-rate
        {CHEETAH_ENGINE_TOWER_LCH, 64u,  140u, 2u, false}, // Tower PhiLCH16 low-rate (R > K)
    };

    const size_t gf8_full_sizes[] = {
        1u, 2u, 3u, 4u, 31u, 32u, 33u, 60u, 62u, 63u, 64u, 65u, 66u, 68u,
        124u, 127u, 128u, 129u, 923u, 987u, 1228u, 4095u, 4097u
    };
    const size_t gf8_fast_sizes[] = {
        1u, 3u, 31u, 63u, 65u, 127u, 129u, 923u, 1228u, 4095u, 4097u
    };
    const size_t gf16_full_sizes[] = {
        2u, 4u, 30u, 32u, 34u, 60u, 62u, 64u, 66u, 68u,
        124u, 126u, 128u, 130u, 132u, 922u, 986u, 1228u, 4094u, 4098u
    };
    const size_t gf16_fast_sizes[] = {
        2u, 30u, 62u, 66u, 130u, 986u, 4098u
    };

    for (size_t shi = 0u; shi < sizeof(shapes) / sizeof(shapes[0]); ++shi) {
        const V11Shape& sh = shapes[shi];
        const size_t* s_list = nullptr;
        size_t s_count = 0u;
        if (sh.gran == 1u) {
            s_list = sh.full_size_sweep ? gf8_full_sizes : gf8_fast_sizes;
            s_count = sh.full_size_sweep
                          ? (sizeof(gf8_full_sizes) / sizeof(gf8_full_sizes[0]))
                          : (sizeof(gf8_fast_sizes) / sizeof(gf8_fast_sizes[0]));
        } else {
            s_list = sh.full_size_sweep ? gf16_full_sizes : gf16_fast_sizes;
            s_count = sh.full_size_sweep
                          ? (sizeof(gf16_full_sizes) / sizeof(gf16_full_sizes[0]))
                          : (sizeof(gf16_fast_sizes) / sizeof(gf16_fast_sizes[0]));
        }

        // Reusable plans per ISA (1T across all ISAs + 4T on SCALAR & best host ISA)
        struct PlanEntry {
            CheetahCpuIsa isa;
            uint32_t threads;
            CheetahPlan* plan;
        };
        std::vector<PlanEntry> plans;
        for (CheetahCpuIsa isa : host_isas) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = sh.engine;
            opts.cpu_isa = isa;
            opts.num_threads = 1u;
            CheetahPlan* p = nullptr;
            CHECK(cheetah_plan_create(sh.K, sh.R, 128u, &opts, &p) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_granularity(p) == sh.gran);
            plans.push_back({isa, 1u, p});
        }
        if (sh.full_size_sweep) {
            for (CheetahCpuIsa mt_isa : {CHEETAH_ISA_SCALAR, host_isas.back()}) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = sh.engine;
                opts.cpu_isa = mt_isa;
                opts.num_threads = 4u;
                CheetahPlan* p = nullptr;
                CHECK(cheetah_plan_create(sh.K, sh.R, 4096u, &opts, &p) == CHEETAH_SUCCESS);
                plans.push_back({mt_isa, 4u, p});
            }
        }

        for (size_t si = 0u; si < s_count; ++si) {
            const size_t S = s_list[si];
#if CHEETAH_TEST_TSAN
            if (!sh.full_size_sweep && S > 1228u && S != 4097u && S != 4098u) continue;
#endif
            std::vector<uint8_t> truth_data(static_cast<size_t>(sh.K) * S);
            std::vector<uint8_t> ref_parity(static_cast<size_t>(sh.R) * S);
            for (uint32_t i = 0u; i < sh.K; ++i) {
                fill_deterministic(truth_data.data() + static_cast<size_t>(i) * S, S,
                                   0x510000u + static_cast<uint32_t>(shi * 997u + si * 37u) + i);
            }

            std::vector<V11GuardedBuf> g_orig(sh.K);
            std::vector<V11GuardedBuf> g_par(sh.R);
            std::vector<V11GuardedBuf> g_out_d(sh.R);
            std::vector<V11GuardedBuf> g_out_p(sh.R);

            for (size_t pi = 0u; pi < plans.size(); ++pi) {
                const PlanEntry& pe = plans[pi];
                if (pe.threads > 1u && S < 922u) continue;

                // Alternate EndAdjacent (trailing PROT_NONE at ptr+S) and StartAdjacent (+0..+63 B).
                const size_t mis_choices[7] = {0u, 1u, 2u, 3u, 7u, 31u, 63u};
                const int max_mode = (sh.full_size_sweep && (S == 1u || S == 2u || S == 63u || S == 65u ||
                                      S == 66u || S == 923u || S == 986u || S == 4097u || S == 4098u))
                                         ? 2
                                         : 1;
                for (int gm = 0; gm < max_mode; ++gm) {
                    const V11GuardMode gmode =
                        (gm == 0) ? V11GuardMode::EndAdjacent : V11GuardMode::StartAdjacent;

                    std::vector<const void*> orig_c(sh.K);
                    std::vector<void*> par_m(sh.R);
                    std::vector<const void*> par_c(sh.R);

                    for (uint32_t i = 0u; i < sh.K; ++i) {
                        const size_t mis = mis_choices[(i + si + pi) % 7u];
                        g_orig[i].init(S, gmode, mis);
                        std::memcpy(g_orig[i].ptr, truth_data.data() + static_cast<size_t>(i) * S, S);
                        g_orig[i].set_read_only();
                        orig_c[i] = g_orig[i].ptr;
                    }
                    for (uint32_t r = 0u; r < sh.R; ++r) {
                        const size_t mis = mis_choices[(r * 3u + si + 1u) % 7u];
                        g_par[r].init(S, gmode, mis);
                        std::memset(g_par[r].ptr, 0xCC, S);
                        par_m[r] = g_par[r].ptr;
                        par_c[r] = g_par[r].ptr;
                    }

                    // Non-multiple of granularity must fail cleanly with CHEETAH_INVALID_SIZE.
                    if (sh.gran > 1u && pi == 0u && gm == 0) {
                        CHECK(cheetah_plan_workspace_bytes(pe.plan, S - 1u) == 0u);
                        CHECK(cheetah_plan_encode(pe.plan, S - 1u, orig_c.data(), par_m.data(),
                                                  nullptr, 0u) == CHEETAH_INVALID_SIZE);
                        for (uint32_t r = 0u; r < sh.R; ++r) {
                            for (size_t b = 0u; b < S; ++b) CHECK(g_par[r].ptr[b] == 0xCCu);
                        }
                    }

                    const size_t ws_b = cheetah_plan_workspace_bytes(pe.plan, S);
                    cheetah::AlignedBuffer ws_buf(ws_b > 0u ? ws_b : 64u);
                    void* ws_ptr = (ws_b > 0u) ? ws_buf.data() : nullptr;

                    // Encode with PROT_READ original shards & zero dynamic allocations.
                    {
                        ScopedZeroAllocCheck z("v1.1 plan_encode");
                        CHECK(cheetah_plan_encode(pe.plan, S, orig_c.data(), par_m.data(),
                                                  ws_ptr, ws_b) == CHEETAH_SUCCESS);
                    }
                    for (uint32_t i = 0u; i < sh.K; ++i) g_orig[i].verify_canaries();
                    for (uint32_t r = 0u; r < sh.R; ++r) {
                        g_par[r].verify_canaries();
                        if (pi == 0u && gm == 0) {
                            std::memcpy(ref_parity.data() + static_cast<size_t>(r) * S,
                                        g_par[r].ptr, S);
                        } else {
                            CHECK(std::memcmp(g_par[r].ptr,
                                              ref_parity.data() + static_cast<size_t>(r) * S,
                                              S) == 0);
                        }
                        g_par[r].set_read_only();
                    }

                    // Verify intact stripe on PROT_READ original + parity shards (NULL ws when vws_b==0).
                    const size_t vws_b = cheetah_plan_verify_workspace_bytes(pe.plan, S);
                    cheetah::AlignedBuffer vws_buf(vws_b > 0u ? vws_b : 64u);
                    void* vws_ptr = (vws_b > 0u) ? vws_buf.data() : nullptr;
                    {
                        ScopedZeroAllocCheck z("v1.1 plan_verify clean");
                        CHECK(cheetah_plan_verify(pe.plan, S, orig_c.data(), par_c.data(),
                                                  vws_ptr, vws_b) == CHEETAH_SUCCESS);
                    }

                    // Flip the very last byte (S - 1) of shard K - 1 and confirm detection.
                    g_orig[sh.K - 1u].set_read_write();
                    g_orig[sh.K - 1u].ptr[S - 1u] ^= 0x80u;
                    g_orig[sh.K - 1u].set_read_only();
                    {
                        ScopedZeroAllocCheck z("v1.1 plan_verify tail corrupt");
                        CHECK(cheetah_plan_verify(pe.plan, S, orig_c.data(), par_c.data(),
                                                  vws_ptr, vws_b) == CHEETAH_DATA_CORRUPTED);
                    }
                    g_orig[sh.K - 1u].set_read_write();
                    g_orig[sh.K - 1u].ptr[S - 1u] ^= 0x80u;
                    g_orig[sh.K - 1u].set_read_only();

                    // Decode mixed data + parity erasures (PROT_READ survivors, guarded outputs).
                    const uint32_t max_e = sh.R;
                    const uint32_t ed = std::min<uint32_t>(sh.K, std::max<uint32_t>(1u, (max_e * 3u) / 4u));
                    const uint32_t ep = max_e - ed;
                    std::vector<const void*> avail_d = orig_c;
                    std::vector<const void*> avail_p = par_c;
                    std::vector<void*> out_d(sh.K, nullptr);
                    std::vector<void*> out_p(sh.R, nullptr);
                    std::vector<uint32_t> erased_d_idx;
                    std::vector<uint32_t> erased_p_idx;

                    for (uint32_t e = 0u; e < ed; ++e) {
                        const uint32_t idx = (ed == 1u)
                                                 ? (sh.K - 1u)
                                                 : static_cast<uint32_t>((static_cast<uint64_t>(e) * (sh.K - 1u)) / (ed - 1u));
                        if (avail_d[idx] != nullptr) {
                            avail_d[idx] = nullptr;
                            const uint32_t slot = static_cast<uint32_t>(erased_d_idx.size());
                            g_out_d[slot].init(S, gmode, mis_choices[(slot * 5u + 1u) % 7u]);
                            std::memset(g_out_d[slot].ptr, 0xEE, S);
                            out_d[idx] = g_out_d[slot].ptr;
                            erased_d_idx.push_back(idx);
                        }
                    }
                    for (uint32_t e = 0u; e < ep; ++e) {
                        const uint32_t idx = (e * 3u) % sh.R;
                        if (avail_p[idx] != nullptr) {
                            avail_p[idx] = nullptr;
                            const uint32_t slot = static_cast<uint32_t>(erased_p_idx.size());
                            g_out_p[slot].init(S, gmode, mis_choices[(slot * 5u + 2u) % 7u]);
                            std::memset(g_out_p[slot].ptr, 0xDD, S);
                            out_p[idx] = g_out_p[slot].ptr;
                            erased_p_idx.push_back(idx);
                        }
                    }

                    {
                        ScopedZeroAllocCheck z("v1.1 plan_decode_ex ALL");
                        CHECK(cheetah_plan_decode_ex(pe.plan, S, avail_d.data(), avail_p.data(),
                                                     out_d.data(), out_p.data(), CHEETAH_DECODE_ALL,
                                                     ws_ptr, ws_b) == CHEETAH_SUCCESS);
                    }
                    for (size_t k = 0u; k < erased_d_idx.size(); ++k) {
                        const uint32_t idx = erased_d_idx[k];
                        g_out_d[k].verify_canaries();
                        CHECK(std::memcmp(g_out_d[k].ptr,
                                          truth_data.data() + static_cast<size_t>(idx) * S, S) == 0);
                    }
                    for (size_t k = 0u; k < erased_p_idx.size(); ++k) {
                        const uint32_t idx = erased_p_idx[k];
                        g_out_p[k].verify_canaries();
                        CHECK(std::memcmp(g_out_p[k].ptr,
                                          ref_parity.data() + static_cast<size_t>(idx) * S, S) == 0);
                    }

                    // Also exercise sub-16 barycentric path on Tower (300+20) at non-64B S!
                    if (sh.engine == CHEETAH_ENGINE_TOWER_LCH && sh.R >= 16u) {
                        std::vector<const void*> sub_d = orig_c;
                        std::vector<void*> sub_out(sh.K, nullptr);
                        const uint32_t sub_idx[3] = {0u, sh.K / 2u, sh.K - 1u};
                        for (uint32_t e = 0u; e < 3u; ++e) {
                            sub_d[sub_idx[e]] = nullptr;
                            g_out_d[e].init(S, gmode, mis_choices[(e + 3u) % 7u]);
                            std::memset(g_out_d[e].ptr, 0x77, S);
                            sub_out[sub_idx[e]] = g_out_d[e].ptr;
                        }
                        {
                            ScopedZeroAllocCheck z("v1.1 tower sub16 decode");
                            CHECK(cheetah_plan_decode(pe.plan, S, sub_d.data(), par_c.data(),
                                                      sub_out.data(), ws_ptr, ws_b) == CHEETAH_SUCCESS);
                        }
                        for (uint32_t e = 0u; e < 3u; ++e) {
                            g_out_d[e].verify_canaries();
                            CHECK(std::memcmp(g_out_d[e].ptr,
                                              truth_data.data() + static_cast<size_t>(sub_idx[e]) * S,
                                              S) == 0);
                        }
                    }

                    // Locate (PROT_READ) & Correct (guarded RW) on terminal-tail + disjoint bulk+tail errors.
                    if (sh.R >= 2u && gm == 0 &&
                        (S == sh.gran || S == 63u || S == 62u || S == 65u || S == 66u ||
                         S == 923u || S == 986u || S == 4097u || S == 4098u)) {
                        const size_t cws_b = cheetah_plan_correct_workspace_bytes(pe.plan, S);
                        CHECK(cws_b > 0u);
                        cheetah::AlignedBuffer cws_buf(cws_b);

                        const uint32_t c0 = 0u;
                        g_orig[c0].set_read_write();
                        // If S > 64 and R >= 4, corrupt c0 at byte 0 (bulk) and parity R-1 at byte S-1 (tail)!
                        const bool split_bulk_tail = (S > 64u && sh.R >= 4u);
                        if (split_bulk_tail) {
                            g_orig[c0].ptr[0u] ^= 0x55u;
                            g_par[sh.R - 1u].set_read_write();
                            g_par[sh.R - 1u].ptr[S - 1u] ^= 0xA9u;
                            g_par[sh.R - 1u].set_read_only();
                        } else {
                            g_orig[c0].ptr[S - 1u] ^= 0x55u;
                        }
                        g_orig[c0].set_read_only();

                        uint32_t err_idx[8] = {};
                        CheetahErrorReport rep{};
                        rep.struct_size = static_cast<uint32_t>(sizeof(rep));
                        rep.max_locations = 8u;
                        rep.error_indices = err_idx;
                        {
                            ScopedZeroAllocCheck z("v1.1 plan_locate");
                            CHECK(cheetah_plan_locate(pe.plan, S, orig_c.data(), par_c.data(),
                                                      &rep, cws_buf.data(), cws_b) == CHEETAH_SUCCESS);
                        }
                        const uint32_t exp_e = split_bulk_tail ? 2u : 1u;
                        CHECK(rep.num_errors == exp_e && rep.num_erasures == 0u);
                        CHECK(err_idx[0] == c0);
                        if (split_bulk_tail) CHECK(err_idx[1] == sh.K + sh.R - 1u);

                        std::vector<void*> orig_rw(sh.K);
                        for (uint32_t i = 0u; i < sh.K; ++i) {
                            g_orig[i].set_read_write();
                            orig_rw[i] = g_orig[i].ptr;
                        }
                        for (uint32_t r = 0u; r < sh.R; ++r) {
                            g_par[r].set_read_write();
                        }
                        rep = CheetahErrorReport{};
                        rep.struct_size = static_cast<uint32_t>(sizeof(rep));
                        rep.max_locations = 8u;
                        rep.error_indices = err_idx;
                        {
                            ScopedZeroAllocCheck z("v1.1 plan_correct");
                            CHECK(cheetah_plan_correct(pe.plan, S, orig_rw.data(), par_m.data(),
                                                       nullptr, nullptr, CHEETAH_CORRECT_ALL,
                                                       &rep, cws_buf.data(), cws_b) == CHEETAH_SUCCESS);
                        }
                        CHECK(rep.num_errors == exp_e);
                        for (uint32_t i = 0u; i < sh.K; ++i) {
                            g_orig[i].verify_canaries();
                            CHECK(std::memcmp(g_orig[i].ptr,
                                              truth_data.data() + static_cast<size_t>(i) * S, S) == 0);
                            g_orig[i].set_read_only();
                        }
                        for (uint32_t r = 0u; r < sh.R; ++r) {
                            g_par[r].verify_canaries();
                            CHECK(std::memcmp(g_par[r].ptr,
                                              ref_parity.data() + static_cast<size_t>(r) * S, S) == 0);
                        }
                    }

                    // Incremental update_parity on guarded PROT_READ old/new shards & guarded RW parity.
                    if (gm == 0 && (S == sh.gran || S == 63u || S == 62u || S == 923u || S == 986u ||
                                    S == 4097u || S == 4098u)) {
                        for (uint32_t r = 0u; r < sh.R; ++r) g_par[r].set_read_write();
                        const uint32_t uidx = sh.K - 1u;
                        V11GuardedBuf g_old;
                        V11GuardedBuf g_new;
                        g_old.init(S, V11GuardMode::EndAdjacent, 0u);
                        g_new.init(S, V11GuardMode::EndAdjacent, 0u);
                        std::memcpy(g_old.ptr, truth_data.data() + static_cast<size_t>(uidx) * S, S);
                        fill_deterministic(g_new.ptr, S, 0x998877u + static_cast<uint32_t>(S));
                        g_old.set_read_only();
                        g_new.set_read_only();

                        const size_t uws_b = cheetah_plan_update_workspace_bytes(pe.plan, S, 1u);
                        if (sh.R <= 64u) CHECK(uws_b == 0u);
                        cheetah::AlignedBuffer uws_buf(uws_b > 0u ? uws_b : 64u);
                        void* uws_ptr = (uws_b > 0u) ? uws_buf.data() : nullptr;
                        {
                            ScopedZeroAllocCheck z("v1.1 plan_update_parity");
                            CHECK(cheetah_plan_update_parity(pe.plan, S, uidx, g_old.ptr, g_new.ptr,
                                                             par_m.data(), uws_ptr, uws_b) ==
                                  CHEETAH_SUCCESS);
                        }
                        for (uint32_t r = 0u; r < sh.R; ++r) g_par[r].verify_canaries();

                        // Compare against fresh encode with updated shard uidx.
                        std::vector<const void*> upd_orig = orig_c;
                        upd_orig[uidx] = g_new.ptr;
                        for (uint32_t r = 0u; r < sh.R; ++r) {
                            g_out_p[r].init(S, V11GuardMode::EndAdjacent, 0u);
                            par_m[r] = g_out_p[r].ptr;
                        }
                        CHECK(cheetah_plan_encode(pe.plan, S, upd_orig.data(), par_m.data(),
                                                  ws_ptr, ws_b) == CHEETAH_SUCCESS);
                        for (uint32_t r = 0u; r < sh.R; ++r) {
                            CHECK(std::memcmp(g_par[r].ptr, g_out_p[r].ptr, S) == 0);
                        }
                    }
                }
            }
        }

        for (const PlanEntry& pe : plans) {
            cheetah_plan_destroy(pe.plan);
        }
    }

    // 2. PhiLCH32 (65537 + 4, g = 4, S % 4 == 0) bounded-VMA PROT_NONE end-guard + PROT_READ slab test.
    {
        const uint32_t K = 65537u;
        const uint32_t R = 4u;
#if CHEETAH_TEST_TSAN
        const size_t gf32_sizes[] = {4u, 60u, 68u, 132u};
#else
        const size_t gf32_sizes[] = {4u, 8u, 60u, 64u, 68u, 124u, 128u, 132u, 4100u};
#endif
        std::vector<CheetahCpuIsa> gf32_isas = {CHEETAH_ISA_SCALAR};
        for (CheetahCpuIsa isa : host_isas) {
            if (isa == CHEETAH_ISA_AVX2 || isa == host_isas.back()) {
                if (std::find(gf32_isas.begin(), gf32_isas.end(), isa) == gf32_isas.end()) {
                    gf32_isas.push_back(isa);
                }
            }
        }

        std::vector<CheetahPlan*> p32s;
        for (CheetahCpuIsa isa : gf32_isas) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_TOWER_LCH;
            opts.cpu_isa = isa;
            opts.num_threads = (isa == host_isas.back()) ? 4u : 1u;
            CheetahPlan* p = nullptr;
            CHECK(cheetah_plan_create(K, R, 132u, &opts, &p) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_granularity(p) == 4u);
            CHECK(cheetah_plan_workspace_bytes(p, 66u) == 0u);
            p32s.push_back(p);
        }

        const uint32_t guarded_idx[7] = {0u, 1u, 2u, 32768u, 65534u, 65535u, 65536u};
        auto find_guarded_slot = [&](uint32_t idx) -> int {
            for (int g = 0; g < 7; ++g) {
                if (guarded_idx[g] == idx) return g;
            }
            return -1;
        };

        for (size_t si = 0u; si < sizeof(gf32_sizes) / sizeof(gf32_sizes[0]); ++si) {
            const size_t S = gf32_sizes[si];
            const size_t stride = S + 64u;
#if defined(__unix__) || defined(__APPLE__)
            const long psz_raw = ::sysconf(_SC_PAGESIZE);
            const size_t psz = (psz_raw > 0) ? static_cast<size_t>(psz_raw) : size_t(4096u);
            const size_t slab_bytes =
                ((static_cast<size_t>(K) * stride + psz - 1u) / psz) * psz;
            void* slab_m = ::mmap(nullptr, slab_bytes, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            CHECK(slab_m != MAP_FAILED);
            uint8_t* shared_slab = static_cast<uint8_t*>(slab_m);
#else
            const size_t slab_bytes = static_cast<size_t>(K) * stride;
            uint8_t* shared_slab = static_cast<uint8_t*>(cheetah_alloc_aligned(slab_bytes));
            CHECK(shared_slab != nullptr);
#endif
            std::vector<V11GuardedBuf> bnd_orig(7);
            for (int g = 0; g < 7; ++g) {
                bnd_orig[g].init(S, V11GuardMode::EndAdjacent, 0u);
            }

            std::vector<const void*> orig_c(K);
            for (uint32_t i = 0u; i < K; ++i) {
                const int gs = find_guarded_slot(i);
                uint8_t* dst = nullptr;
                if (gs >= 0) {
                    dst = bnd_orig[gs].ptr;
                } else {
                    const size_t mis = (static_cast<size_t>(i) * 13u + 1u + si) & 63u;
                    dst = shared_slab + static_cast<size_t>(i) * stride + mis;
                }
                // Fast deterministic fill per 4B word.
                uint64_t st = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ULL + S);
                for (size_t off = 0u; off < S; off += 4u) {
                    st ^= st >> 12u;
                    st ^= st << 25u;
                    st ^= st >> 27u;
                    const uint32_t w = static_cast<uint32_t>((st * 2685821657736338717ULL) >> 32u);
                    std::memcpy(dst + off, &w, 4u);
                }
                orig_c[i] = dst;
            }
            for (int g = 0; g < 7; ++g) bnd_orig[g].set_read_only();
#if defined(__unix__) || defined(__APPLE__)
            CHECK(::mprotect(shared_slab, slab_bytes, PROT_READ) == 0);
#endif

            std::vector<uint8_t> ref_par(static_cast<size_t>(R) * S);
            for (size_t pi = 0u; pi < p32s.size(); ++pi) {
                CheetahPlan* plan = p32s[pi];
                std::vector<V11GuardedBuf> g_par(R);
                std::vector<void*> par_m(R);
                std::vector<const void*> par_c(R);
                for (uint32_t r = 0u; r < R; ++r) {
                    g_par[r].init(S, V11GuardMode::EndAdjacent, 0u);
                    std::memset(g_par[r].ptr, 0xAA, S);
                    par_m[r] = g_par[r].ptr;
                    par_c[r] = g_par[r].ptr;
                }

                if (pi == 0u && si == 0u) {
                    CHECK(cheetah_plan_encode(plan, 66u, orig_c.data(), par_m.data(),
                                              nullptr, 0u) == CHEETAH_INVALID_SIZE);
                }

                const size_t ws_b = cheetah_plan_workspace_bytes(plan, S);
                CHECK(ws_b > 0u);
                cheetah::AlignedBuffer ws_buf(ws_b);
                CHECK(cheetah_plan_encode(plan, S, orig_c.data(), par_m.data(),
                                          ws_buf.data(), ws_b) == CHEETAH_SUCCESS);

                for (int g = 0; g < 7; ++g) bnd_orig[g].verify_canaries();
                for (uint32_t r = 0u; r < R; ++r) {
                    g_par[r].verify_canaries();
                    if (pi == 0u) {
                        std::memcpy(ref_par.data() + static_cast<size_t>(r) * S, g_par[r].ptr, S);
                    } else {
                        CHECK(std::memcmp(g_par[r].ptr,
                                          ref_par.data() + static_cast<size_t>(r) * S, S) == 0);
                    }
                    g_par[r].set_read_only();
                }

                const size_t vws_b = cheetah_plan_verify_workspace_bytes(plan, S);
                cheetah::AlignedBuffer vws_buf(vws_b > 0u ? vws_b : 64u);
                CHECK(cheetah_plan_verify(plan, S, orig_c.data(), par_c.data(),
                                          vws_b > 0u ? vws_buf.data() : nullptr, vws_b) ==
                      CHEETAH_SUCCESS);

                // Flip terminal byte S - 1 of spillover shard 65536 and confirm verify catches it.
                bnd_orig[6].set_read_write();
                bnd_orig[6].ptr[S - 1u] ^= 0x41u;
                bnd_orig[6].set_read_only();
                CHECK(cheetah_plan_verify(plan, S, orig_c.data(), par_c.data(),
                                          vws_b > 0u ? vws_buf.data() : nullptr, vws_b) ==
                      CHEETAH_DATA_CORRUPTED);
                bnd_orig[6].set_read_write();
                bnd_orig[6].ptr[S - 1u] ^= 0x41u;
                bnd_orig[6].set_read_only();

                // Decode erasing boundary shards {0, 32768, 65536} + parity 1 (total 4 == R).
                std::vector<const void*> avail_d = orig_c;
                std::vector<const void*> avail_p = par_c;
                std::vector<void*> out_d(K, nullptr);
                std::vector<void*> out_p(R, nullptr);
                V11GuardedBuf rec_d[3];
                V11GuardedBuf rec_p1;
                const uint32_t lost_d[3] = {0u, 32768u, 65536u};
                for (int e = 0; e < 3; ++e) {
                    avail_d[lost_d[e]] = nullptr;
                    rec_d[e].init(S, V11GuardMode::EndAdjacent, 0u);
                    std::memset(rec_d[e].ptr, 0xEE, S);
                    out_d[lost_d[e]] = rec_d[e].ptr;
                }
                avail_p[1] = nullptr;
                rec_p1.init(S, V11GuardMode::EndAdjacent, 0u);
                std::memset(rec_p1.ptr, 0xDD, S);
                out_p[1] = rec_p1.ptr;

                CHECK(cheetah_plan_decode_ex(plan, S, avail_d.data(), avail_p.data(),
                                             out_d.data(), out_p.data(), CHEETAH_DECODE_ALL,
                                             ws_buf.data(), ws_b) == CHEETAH_SUCCESS);
                for (int e = 0; e < 3; ++e) {
                    rec_d[e].verify_canaries();
                    CHECK(std::memcmp(rec_d[e].ptr, orig_c[lost_d[e]], S) == 0);
                }
                rec_p1.verify_canaries();
                CHECK(std::memcmp(rec_p1.ptr, ref_par.data() + S, S) == 0);

                // Update parity on spillover shard 65536 at arbitrary S % 4 == 0.
                if (pi == p32s.size() - 1u) {
                    for (uint32_t r = 0u; r < R; ++r) g_par[r].set_read_write();
                    V11GuardedBuf g_new;
                    g_new.init(S, V11GuardMode::EndAdjacent, 0u);
                    fill_deterministic(g_new.ptr, S, 0x65536u + static_cast<uint32_t>(S));
                    g_new.set_read_only();
                    CHECK(cheetah_plan_update_workspace_bytes(plan, S, 1u) == 0u);
                    CHECK(cheetah_plan_update_parity(plan, S, 65536u, bnd_orig[6].ptr, g_new.ptr,
                                                     par_m.data(), nullptr, 0u) == CHEETAH_SUCCESS);
                    std::vector<const void*> upd_orig = orig_c;
                    upd_orig[65536u] = g_new.ptr;
                    std::vector<V11GuardedBuf> exp_par(R);
                    std::vector<void*> exp_m(R);
                    for (uint32_t r = 0u; r < R; ++r) {
                        exp_par[r].init(S, V11GuardMode::EndAdjacent, 0u);
                        exp_m[r] = exp_par[r].ptr;
                    }
                    CHECK(cheetah_plan_encode(plan, S, upd_orig.data(), exp_m.data(),
                                              ws_buf.data(), ws_b) == CHEETAH_SUCCESS);
                    for (uint32_t r = 0u; r < R; ++r) {
                        g_par[r].verify_canaries();
                        CHECK(std::memcmp(g_par[r].ptr, exp_par[r].ptr, S) == 0);
                    }
                }
            }

#if defined(__unix__) || defined(__APPLE__)
            (void)::munmap(shared_slab, slab_bytes);
#else
            cheetah_free_aligned(shared_slab);
#endif
        }
        for (CheetahPlan* p : p32s) cheetah_plan_destroy(p);
    }

    // 3. C++20 cheetah::Codec wrapper (include/cheetah.hpp) + monotone workspace_bytes(S) across arbitrary S.
    {
        cheetah::Codec agave(32u, 32u, 1228u);
        CHECK(agave.granularity() == 1u);
        const size_t S = 923u;
        cheetah::Workspace ws = agave.make_workspace(S);
        cheetah::Workspace vws = agave.make_verify_workspace(S);
        cheetah::Workspace cws = agave.make_correct_workspace(S);
        cheetah::Workspace uws = agave.make_update_workspace(S, 2u);

        std::vector<uint8_t> slab((32u + 32u + 32u + 6u) * (S + 64u), 0u);
        std::vector<const uint8_t*> d_in(32u);
        std::vector<uint8_t*> d_mut(32u);
        std::vector<uint8_t*> p_mut(32u);
        std::vector<const uint8_t*> p_in(32u);
        size_t cur = 0u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            uint8_t* p = slab.data() + (cur++) * (S + 64u) + ((i * 7u + 3u) & 63u);
            fill_deterministic(p, S, 0xC200u + i);
            d_mut[i] = p;
            d_in[i] = p;
        }
        for (uint32_t r = 0u; r < 32u; ++r) {
            uint8_t* p = slab.data() + (cur++) * (S + 64u) + ((r * 11u + 5u) & 63u);
            p_mut[r] = p;
            p_in[r] = p;
        }
        CHECK(agave.encode(S, d_in, p_mut, ws) == CHEETAH_SUCCESS);
        CHECK(agave.verify(S, d_in, p_in, vws) == CHEETAH_SUCCESS);

        // Misaligned workspace must still return CHEETAH_BAD_ALIGNMENT even when shards are 1B aligned!
        cheetah::AlignedBuffer bad_ws(agave.workspace_bytes(S) + 64u);
        std::vector<const void*> raw_d(32u);
        std::vector<void*> raw_p(32u);
        for (uint32_t i = 0u; i < 32u; ++i) raw_d[i] = d_in[i];
        for (uint32_t r = 0u; r < 32u; ++r) raw_p[r] = p_mut[r];
        CHECK(cheetah_encode(S, 32u, 32u, raw_d.data(), raw_p.data(),
                             bad_ws.data() + 1u, agave.workspace_bytes(S)) == CHEETAH_BAD_ALIGNMENT);

        // C++20 update_parity, update_parity_delta & update_parity_batch on unaligned 923 B pointers.
        uint8_t* old_p = slab.data() + (cur++) * (S + 64u) + 9u;
        uint8_t* new_p = slab.data() + (cur++) * (S + 64u) + 27u;
        uint8_t* dlt_p = slab.data() + (cur++) * (S + 64u) + 51u;
        uint8_t* dlt2_p = slab.data() + (cur++) * (S + 64u) + 13u;
        std::memcpy(old_p, d_mut[4], S);
        fill_deterministic(new_p, S, 0xEE44u);
        std::memcpy(d_mut[4], new_p, S);
        CHECK(agave.update_parity(S, 4u, old_p, new_p, p_mut, uws) == CHEETAH_SUCCESS);

        fill_deterministic(dlt_p, S, 0xDD55u);
        for (size_t b = 0u; b < S; ++b) {
            d_mut[21][b] ^= dlt_p[b];
        }
        CHECK(agave.update_parity_delta(S, 21u, dlt_p, p_mut, uws) == CHEETAH_SUCCESS);

        std::memcpy(old_p, d_mut[2], S);
        fill_deterministic(new_p, S, 0xCC66u);
        std::memcpy(d_mut[2], new_p, S);
        fill_deterministic(dlt2_p, S, 0xBB77u);
        for (size_t b = 0u; b < S; ++b) {
            d_mut[29][b] ^= dlt2_p[b];
        }
        CheetahParityUpdate batch[2]{};
        batch[0].struct_size = sizeof(CheetahParityUpdate);
        batch[0].original_index = 2u;
        batch[0].kind = CHEETAH_UPDATE_REPLACE;
        batch[0].old_data = old_p;
        batch[0].new_data = new_p;
        batch[1].struct_size = sizeof(CheetahParityUpdate);
        batch[1].original_index = 29u;
        batch[1].kind = CHEETAH_UPDATE_DELTA;
        batch[1].delta = dlt2_p;
        CHECK(agave.update_parity_batch(S, 2u, batch, p_mut, uws) == CHEETAH_SUCCESS);
        CHECK(agave.verify(S, d_in, p_in, vws) == CHEETAH_SUCCESS);

        // C++20 locate & correct on terminal byte S - 1.
        d_mut[31][S - 1u] ^= 0x73u;
        uint32_t locs[4] = {};
        CheetahErrorReport rep{};
        rep.struct_size = static_cast<uint32_t>(sizeof(rep));
        rep.max_locations = 4u;
        rep.error_indices = locs;
        CHECK(agave.locate(S, d_in, p_in, &rep, cws) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 1u && locs[0] == 31u);
        CHECK(agave.correct(S, d_mut, p_mut, nullptr, nullptr,
                            CHEETAH_CORRECT_ALL, &rep, cws) == CHEETAH_SUCCESS);
        CHECK(agave.verify(S, d_in, p_in, vws) == CHEETAH_SUCCESS);

        // Monotone workspace_bytes(S) & correct_workspace_bytes(S) across arbitrary S % g == 0.
        struct MonoCase { CheetahEngine eng; uint32_t K; uint32_t R; size_t g; };
        const MonoCase mcases[] = {
            {CHEETAH_ENGINE_DIRECT,    10u,    4u,  1u},
            {CHEETAH_ENGINE_GF256_LCH, 32u,    32u, 1u},
            {CHEETAH_ENGINE_TOWER_LCH, 300u,   20u, 2u},
            {CHEETAH_ENGINE_TOWER_LCH, 65537u, 4u,  4u},
        };
        for (const auto& mc : mcases) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = mc.eng;
            opts.num_threads = 4u;
            CheetahPlan* mp = nullptr;
            CHECK(cheetah_plan_create(mc.K, mc.R, 128u, &opts, &mp) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_granularity(mp) == mc.g);
            size_t prev_w = 0u;
            size_t prev_cw = 0u;
            for (size_t s = mc.g; s <= 264u; s += mc.g) {
                const size_t w = cheetah_plan_workspace_bytes(mp, s);
                const size_t cw = cheetah_plan_correct_workspace_bytes(mp, s);
                CHECK(w >= prev_w);
                CHECK(cw > 0u && cw >= prev_cw);
                prev_w = w;
                prev_cw = cw;
            }
            for (size_t base : {size_t(920u), size_t(1224u), size_t(4092u), size_t(8188u), size_t(65532u)}) {
                for (size_t s = base; s <= base + 12u; s += mc.g) {
                    const size_t w = cheetah_plan_workspace_bytes(mp, s);
                    const size_t cw = cheetah_plan_correct_workspace_bytes(mp, s);
                    CHECK(w >= prev_w);
                    CHECK(cw >= prev_cw);
                    prev_w = w;
                    prev_cw = cw;
                }
            }
            cheetah_plan_destroy(mp);
        }
    }

    std::printf("[PASS] v1.1 arbitrary S %% g == 0, 1B external alignment, PROT_NONE start/end guard pages & PROT_READ across %zu ISAs\n",
                host_isas.size());
}


void test_v11_cross_track_parity_updates() {
    std::vector<CheetahCpuIsa> host_isas;
    for (CheetahCpuIsa isa : {
             CHEETAH_ISA_SCALAR,
             CHEETAH_ISA_SSSE3,
             CHEETAH_ISA_AVX2,
             CHEETAH_ISA_AVX2_GFNI,
             CHEETAH_ISA_AVX512,
             CHEETAH_ISA_AVX512_GFNI,
             CHEETAH_ISA_NEON,
         }) {
        CheetahOptions probe = cheetah_options_default();
        probe.cpu_isa = isa;
        CheetahPlan* p = nullptr;
        const CheetahResult rc = cheetah_plan_create(8u, 4u, 256u, &probe, &p);
        if (rc == CHEETAH_SUCCESS) {
            host_isas.push_back(isa);
            cheetah_plan_destroy(p);
        } else {
            CHECK(rc == CHEETAH_PLATFORM_UNSUPPORTED);
        }
    }
    CHECK(!host_isas.empty() && host_isas.front() == CHEETAH_ISA_SCALAR);

    auto fill_det = [](uint8_t* p, size_t n, uint64_t seed) {
        uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
        for (size_t i = 0; i < n; ++i) {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            p[i] = static_cast<uint8_t>((st * 0x2545F4914F6CDD1DULL) >> 56);
        }
    };

    // 1. Cross-ISA x (1T, 4T) x arbitrary S % g == 0 x unaligned PROT_NONE end-guarded
    //    zero-workspace (R <= 64, U <= 4), RAID-5 (R == 1), AND wide-tier (U > 4 & R > 64 & U > 32)!
    struct UpdateCase {
        CheetahEngine eng;
        uint32_t K;
        uint32_t R;
        uint32_t U;
        size_t S;
        uint32_t nt;
    };
    const UpdateCase ucases[] = {
        // RAID-5 1-pass ternary-XOR fastpath (1T & 4T, tiny/odd/multi-tile)
        {CHEETAH_ENGINE_DIRECT,    8u,   1u,  1u, 1u,    1u},
        {CHEETAH_ENGINE_DIRECT,    8u,   1u,  4u, 63u,   1u},
        {CHEETAH_ENGINE_DIRECT,    8u,   1u,  6u, 923u,  1u},
        {CHEETAH_ENGINE_DIRECT,    12u,  1u,  7u, 8195u, 4u},
        // GF(2^8) Direct & LCH zero-workspace (U <= 4, R <= 64) on odd/prime/Solana S
        {CHEETAH_ENGINE_DIRECT,    4u,   2u,  3u, 65u,   1u},
        {CHEETAH_ENGINE_DIRECT,    10u,  6u,  4u, 987u,  1u},
        {CHEETAH_ENGINE_DIRECT,    10u,  6u,  4u, 4097u, 4u},
        {CHEETAH_ENGINE_GF256_LCH, 32u,  32u, 4u, 1u,    1u},
        {CHEETAH_ENGINE_GF256_LCH, 32u,  32u, 4u, 923u,  1u},
        {CHEETAH_ENGINE_GF256_LCH, 32u,  32u, 4u, 1228u, 4u},
        {CHEETAH_ENGINE_GF256_LCH, 40u,  12u, 4u, 4097u, 4u},
        // GF(2^8) Wide-tier (U > 4 and R > 64 and U > 32 multi-chunk!)
        {CHEETAH_ENGINE_GF256_LCH, 32u,  32u, 9u,  923u,  1u},
        {CHEETAH_ENGINE_GF256_LCH, 32u,  32u, 9u,  8195u, 4u},
        {CHEETAH_ENGINE_GF256_LCH, 180u, 70u, 35u, 987u,  4u},
        // GF(2^16) Direct & Tower LCH (zero-workspace U <= 4 AND wide-tier R = 80 > 64, U = 7 > 4!)
        {CHEETAH_ENGINE_DIRECT,    200u, 12u, 4u, 66u,   1u},
        {CHEETAH_ENGINE_TOWER_LCH, 300u, 20u, 4u, 2u,    1u},
        {CHEETAH_ENGINE_TOWER_LCH, 300u, 20u, 4u, 986u,  1u},
        {CHEETAH_ENGINE_TOWER_LCH, 300u, 20u, 6u, 4098u, 4u},
        {CHEETAH_ENGINE_TOWER_LCH, 200u, 80u, 7u, 986u,  4u},
        {CHEETAH_ENGINE_TOWER_LCH, 200u, 80u, 7u, 4098u, 4u},
    };

    for (CheetahCpuIsa isa : host_isas) {
        for (const auto& uc : ucases) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = uc.eng;
            opts.cpu_isa = isa;
            opts.num_threads = uc.nt;
            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(uc.K, uc.R, 128u, &opts, &plan) == CHEETAH_SUCCESS);
            const size_t g = cheetah_plan_granularity(plan);
            CHECK((uc.S % g) == 0u);

            const size_t ews_b = cheetah_plan_workspace_bytes(plan, uc.S);
            const size_t uws_b = cheetah_plan_update_workspace_bytes(plan, uc.S, uc.U);
            const size_t cws_b = cheetah_plan_correct_workspace_bytes(plan, uc.S);
            if (uc.R <= 64u && uc.U <= 4u) {
                CHECK(uws_b == 0u);
            } else {
                CHECK(uws_b > 0u);
            }

            cheetah::AlignedBuffer ews(ews_b ? ews_b : 64u);
            cheetah::AlignedBuffer uws(uws_b ? uws_b : 64u);
            cheetah::AlignedBuffer cws(cws_b ? cws_b : 64u);

            std::vector<std::vector<uint8_t>> data_vec(uc.K, std::vector<uint8_t>(uc.S));
            std::vector<const void*> data_ptrs(uc.K);
            for (uint32_t i = 0; i < uc.K; ++i) {
                fill_det(data_vec[i].data(), uc.S, (uint64_t(isa) << 40) ^ (uint64_t(uc.K) << 20) ^ i);
                data_ptrs[i] = data_vec[i].data();
            }

            // Allocate unaligned PROT_NONE end-adjacent guarded parity shards!
            std::vector<V11GuardedBuf> par_guarded(uc.R);
            std::vector<void*> par_ptrs(uc.R);
            std::vector<std::vector<uint8_t>> par_ref(uc.R, std::vector<uint8_t>(uc.S));
            std::vector<void*> par_ref_ptrs(uc.R);
            for (uint32_t r = 0; r < uc.R; ++r) {
                par_guarded[r].init(uc.S, V11GuardMode::EndAdjacent, 0u);
                par_ptrs[r] = par_guarded[r].ptr;
                par_ref_ptrs[r] = par_ref[r].data();
            }

            CHECK(cheetah_plan_encode(plan, uc.S, data_ptrs.data(), par_ptrs.data(),
                                      ews_b ? ews.data() : nullptr, ews_b) == CHEETAH_SUCCESS);

            // Build strictly ascending mixed REPLACE + DELTA + (old==new) + zero-delta batch
            // in PROT_NONE end-adjacent PROT_READ input buffers!
            std::vector<uint32_t> chosen;
            chosen.reserve(uc.U);
            for (uint32_t u = 0; u < uc.U; ++u) {
                const uint32_t idx = static_cast<uint32_t>(
                    (static_cast<uint64_t>(u) * uc.K) / uc.U);
                chosen.push_back(idx);
            }
            for (uint32_t u = 1; u < uc.U; ++u) {
                if (chosen[u] <= chosen[u - 1u]) chosen[u] = chosen[u - 1u] + 1u;
            }
            CHECK(chosen.back() < uc.K);

            std::vector<V11GuardedBuf> g_old(uc.U), g_new(uc.U), g_del(uc.U);
            std::vector<CheetahParityUpdate> descs(uc.U);
            for (uint32_t u = 0; u < uc.U; ++u) {
                const uint32_t idx = chosen[u];
                std::memset(&descs[u], 0, sizeof(CheetahParityUpdate));
                descs[u].struct_size = sizeof(CheetahParityUpdate);
                descs[u].original_index = idx;

                if (uc.U >= 4u && u == 1u) {
                    // Exercise old_data == new_data no-op elision!
                    g_old[u].init(uc.S, V11GuardMode::EndAdjacent, 0u);
                    std::memcpy(g_old[u].ptr, data_vec[idx].data(), uc.S);
                    g_old[u].set_read_only();
                    descs[u].kind = CHEETAH_UPDATE_REPLACE;
                    descs[u].old_data = g_old[u].ptr;
                    descs[u].new_data = g_old[u].ptr;
                } else if ((u & 1u) == 0u) {
                    g_old[u].init(uc.S, V11GuardMode::EndAdjacent, 0u);
                    g_new[u].init(uc.S, V11GuardMode::StartAdjacent, (u * 7u + 3u) % 63u + 1u);
                    std::memcpy(g_old[u].ptr, data_vec[idx].data(), uc.S);
                    fill_det(g_new[u].ptr, uc.S, 0xCAFE0000ULL ^ (uint64_t(u) << 16) ^ uc.S);
                    std::memcpy(data_vec[idx].data(), g_new[u].ptr, uc.S);
                    g_old[u].set_read_only();
                    g_new[u].set_read_only();
                    descs[u].kind = CHEETAH_UPDATE_REPLACE;
                    descs[u].old_data = g_old[u].ptr;
                    descs[u].new_data = g_new[u].ptr;
                } else {
                    g_del[u].init(uc.S, V11GuardMode::EndAdjacent, 0u);
                    if (uc.U >= 4u && u == 3u) {
                        std::memset(g_del[u].ptr, 0, uc.S);
                    } else {
                        fill_det(g_del[u].ptr, uc.S, 0xBEEF0000ULL ^ (uint64_t(u) << 16) ^ uc.S);
                        for (size_t b = 0; b < uc.S; ++b) {
                            data_vec[idx][b] ^= g_del[u].ptr[b];
                        }
                    }
                    g_del[u].set_read_only();
                    descs[u].kind = CHEETAH_UPDATE_DELTA;
                    descs[u].delta = g_del[u].ptr;
                }
            }

            {
                ScopedZeroAllocCheck z("v1.1 cross-track plan_update_parity_batch");
                CHECK(cheetah_plan_update_parity_batch(
                          plan, uc.S, uc.U, descs.data(), par_ptrs.data(),
                          uws_b ? uws.data() : nullptr, uws_b) == CHEETAH_SUCCESS);
            }

            // Verify canaries, bit-for-bit equality against fresh encode, AND valid Shard-EC codeword!
            CHECK(cheetah_plan_encode(plan, uc.S, data_ptrs.data(), par_ref_ptrs.data(),
                                      ews_b ? ews.data() : nullptr, ews_b) == CHEETAH_SUCCESS);
            for (uint32_t r = 0; r < uc.R; ++r) {
                par_guarded[r].verify_canaries();
                CHECK(std::memcmp(par_ptrs[r], par_ref[r].data(), uc.S) == 0);
            }
            CHECK(cheetah_plan_verify(plan, uc.S, data_ptrs.data(),
                                      const_cast<const void* const*>(par_ptrs.data()),
                                      ews_b ? ews.data() : nullptr, ews_b) == CHEETAH_SUCCESS);
            CheetahErrorReport rep{};
            rep.struct_size = static_cast<uint32_t>(sizeof(rep));
            CHECK(cheetah_plan_locate(plan, uc.S, data_ptrs.data(),
                                      const_cast<const void* const*>(par_ptrs.data()),
                                      &rep, cws.data(), cws_b) == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 0u);

            cheetah_plan_destroy(plan);
        }
    }

    // 2. GF(2^32) PhiLCH32 (65537+5: 4-row fused panel + 1-row remainder!) across S in {4, 68, 4100}
    //    with unaligned PROT_NONE end-adjacent buffers: wide batch U=5 vs sequential single updates!
    {
        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_TOWER_LCH;
        opts.num_threads = 4u;
        constexpr uint32_t K32 = 65537u;
        constexpr uint32_t R32 = 5u;
        CheetahPlan* plan32 = nullptr;
        CHECK(cheetah_plan_create(K32, R32, 132u, &opts, &plan32) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_granularity(plan32) == 4u);

        for (size_t S : {size_t(4u), size_t(68u), size_t(4100u)}) {
            CHECK(cheetah_plan_update_workspace_bytes(plan32, S, 3u) == 0u);
            const size_t uws5_b = cheetah_plan_update_workspace_bytes(plan32, S, 5u);
            CHECK(uws5_b > 0u);
            cheetah::AlignedBuffer uws5(uws5_b);

            std::vector<V11GuardedBuf> par_batch(R32), par_seq(R32);
            void* pb_ptrs[R32]{};
            void* ps_ptrs[R32]{};
            for (uint32_t r = 0; r < R32; ++r) {
                par_batch[r].init(S, V11GuardMode::EndAdjacent, 0u);
                par_seq[r].init(S, V11GuardMode::StartAdjacent, (r * 3u + 1u) % 7u + 1u);
                fill_det(par_batch[r].ptr, S, 0x32320000ULL ^ (uint64_t(r) << 8) ^ S);
                std::memcpy(par_seq[r].ptr, par_batch[r].ptr, S);
                pb_ptrs[r] = par_batch[r].ptr;
                ps_ptrs[r] = par_seq[r].ptr;
            }

            const uint32_t idxs[5] = {0u, 17u, 1024u, 32768u, 65536u};
            V11GuardedBuf o_buf[5], n_buf[5], d_buf[5];
            CheetahParityUpdate batch5[5]{};
            for (uint32_t u = 0; u < 5u; ++u) {
                batch5[u].struct_size = sizeof(CheetahParityUpdate);
                batch5[u].original_index = idxs[u];
                if ((u & 1u) == 0u) {
                    o_buf[u].init(S, V11GuardMode::EndAdjacent, 0u);
                    n_buf[u].init(S, V11GuardMode::StartAdjacent, (u * 5u + 1u) % 15u + 1u);
                    fill_det(o_buf[u].ptr, S, 0x11110000ULL ^ u ^ S);
                    fill_det(n_buf[u].ptr, S, 0x22220000ULL ^ u ^ S);
                    o_buf[u].set_read_only();
                    n_buf[u].set_read_only();
                    batch5[u].kind = CHEETAH_UPDATE_REPLACE;
                    batch5[u].old_data = o_buf[u].ptr;
                    batch5[u].new_data = n_buf[u].ptr;
                    CHECK(cheetah_plan_update_parity(plan32, S, idxs[u], o_buf[u].ptr, n_buf[u].ptr,
                                                     ps_ptrs, nullptr, 0u) == CHEETAH_SUCCESS);
                } else {
                    d_buf[u].init(S, V11GuardMode::EndAdjacent, 0u);
                    fill_det(d_buf[u].ptr, S, 0x33330000ULL ^ u ^ S);
                    d_buf[u].set_read_only();
                    batch5[u].kind = CHEETAH_UPDATE_DELTA;
                    batch5[u].delta = d_buf[u].ptr;
                    CHECK(cheetah_plan_update_parity_delta(plan32, S, idxs[u], d_buf[u].ptr,
                                                           ps_ptrs, nullptr, 0u) == CHEETAH_SUCCESS);
                }
            }
            {
                ScopedZeroAllocCheck z("v1.1 GF32 U=5 wide update_parity_batch");
                CHECK(cheetah_plan_update_parity_batch(plan32, S, 5u, batch5, pb_ptrs,
                                                       uws5.data(), uws5_b) == CHEETAH_SUCCESS);
            }
            for (uint32_t r = 0; r < R32; ++r) {
                par_batch[r].verify_canaries();
                par_seq[r].verify_canaries();
                CHECK(std::memcmp(pb_ptrs[r], ps_ptrs[r], S) == 0);
            }
        }
        cheetah_plan_destroy(plan32);
    }

    // 3. R = 260 > 256 non-monotonic shuffled recovery_data:
    //    (a) overlapping recovery_data[17] & recovery_data[243] rejected with CHEETAH_INVALID_ARGUMENT
    //        and ZERO bytes mutated in 0xA5-poisoned workspace or parity shards!
    //    (b) valid non-monotonic shuffled R = 260 U = 5 batch matches fresh encode bit-for-bit!
    {
        constexpr uint32_t K = 300u;
        constexpr uint32_t R = 260u;
        constexpr size_t S = 130u;  // g = 2, non-multiple of 64!
        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_TOWER_LCH;
        CheetahPlan* plan = nullptr;
        CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);

        const size_t ews_b = cheetah_plan_workspace_bytes(plan, S);
        const size_t uws_b = cheetah_plan_update_workspace_bytes(plan, S, 5u);
        CHECK(uws_b > 0u);
        cheetah::AlignedBuffer ews(ews_b);
        cheetah::AlignedBuffer uws(uws_b);

        std::vector<std::vector<uint8_t>> data(K, std::vector<uint8_t>(S));
        std::vector<const void*> data_ptrs(K);
        for (uint32_t i = 0; i < K; ++i) {
            fill_det(data[i].data(), S, 0x260000ULL ^ i);
            data_ptrs[i] = data[i].data();
        }
        // Single slab with shuffled non-monotonic slice assignments so !mono_asc && !mono_desc!
        std::vector<uint8_t> par_slab(static_cast<size_t>(R) * (S + 13u), 0u);
        std::vector<void*> par_ptrs(R);
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t perm = static_cast<uint32_t>((r * 97u + 41u) % R);
            par_ptrs[r] = par_slab.data() + static_cast<size_t>(perm) * (S + 13u);
        }
        CHECK(cheetah_plan_encode(plan, S, data_ptrs.data(), par_ptrs.data(), ews.data(), ews_b) ==
              CHEETAH_SUCCESS);
        const std::vector<uint8_t> slab_before = par_slab;

        std::vector<uint8_t> dlt(5u * S);
        CheetahParityUpdate upds[5]{};
        for (uint32_t u = 0; u < 5u; ++u) {
            fill_det(dlt.data() + u * S, S, 0x777000ULL ^ u);
            upds[u].struct_size = sizeof(CheetahParityUpdate);
            upds[u].original_index = u * 50u + 3u;
            upds[u].kind = CHEETAH_UPDATE_DELTA;
            upds[u].delta = dlt.data() + u * S;
        }

        // (a) Overlap recovery_data[243] into recovery_data[17] + 2: must fail WITHOUT touching workspace!
        std::vector<void*> bad_par = par_ptrs;
        bad_par[243] = static_cast<uint8_t*>(bad_par[17]) + 2u;
        uint8_t* uws_raw = static_cast<uint8_t*>(uws.data());
        std::memset(uws_raw, 0xA5, uws_b);
        CHECK(cheetah_plan_update_parity_batch(plan, S, 5u, upds, bad_par.data(), uws.data(), uws_b) ==
              CHEETAH_INVALID_ARGUMENT);
        for (size_t b = 0; b < uws_b; ++b) {
            CHECK(uws_raw[b] == 0xA5u);
        }
        CHECK(par_slab == slab_before);
        // Precedence consistency: overlap INVALID_ARGUMENT also wins when workspace is undersized!
        CHECK(cheetah_plan_update_parity_batch(plan, S, 5u, upds, bad_par.data(), nullptr, 0u) ==
              CHEETAH_INVALID_ARGUMENT);

        // (b) Valid non-monotonic R = 260 U = 5 update matches fresh encode!
        CHECK(cheetah_plan_update_parity_batch(plan, S, 5u, upds, par_ptrs.data(), uws.data(), uws_b) ==
              CHEETAH_SUCCESS);
        for (uint32_t u = 0; u < 5u; ++u) {
            const uint32_t idx = upds[u].original_index;
            for (size_t b = 0; b < S; ++b) data[idx][b] ^= dlt[u * S + b];
        }
        std::vector<std::vector<uint8_t>> fresh(R, std::vector<uint8_t>(S));
        std::vector<void*> fresh_ptrs(R);
        for (uint32_t r = 0; r < R; ++r) fresh_ptrs[r] = fresh[r].data();
        CHECK(cheetah_plan_encode(plan, S, data_ptrs.data(), fresh_ptrs.data(), ews.data(), ews_b) ==
              CHEETAH_SUCCESS);
        for (uint32_t r = 0; r < R; ++r) {
            CHECK(std::memcmp(par_ptrs[r], fresh[r].data(), S) == 0);
        }

        // Negative & precedence checks (granularity, unsorted batch, workspace alignment/size, U=0):
        CHECK(cheetah_plan_update_parity_batch(plan, S + 1u, 5u, upds, par_ptrs.data(), uws.data(), uws_b) ==
              CHEETAH_INVALID_SIZE);
        CHECK(cheetah_plan_update_parity_batch(plan, S, 5u, upds, par_ptrs.data(), nullptr, 0u) ==
              CHEETAH_WORKSPACE_TOO_SMALL);
        cheetah::AlignedBuffer uws_pad(uws_b + 64u);
        uint8_t* uws_pad_raw = static_cast<uint8_t*>(uws_pad.data());
        CHECK(cheetah_plan_update_parity_batch(plan, S, 5u, upds, par_ptrs.data(), uws_pad_raw + 1u, uws_b) ==
              CHEETAH_BAD_ALIGNMENT);
        CHECK(cheetah_plan_update_parity_batch(plan, S, 0u, nullptr, par_ptrs.data(), nullptr, 0u) ==
              CHEETAH_SUCCESS);
        CHECK(cheetah_plan_update_parity_batch(plan, S, 0u, nullptr, nullptr, nullptr, 0u) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_update_parity_batch(plan, S, 0u, nullptr, par_ptrs.data(), uws_pad_raw + 1u, 64u) ==
              CHEETAH_BAD_ALIGNMENT);

        CheetahParityUpdate dup_upds[2] = {upds[0], upds[0]};
        CHECK(cheetah_plan_update_parity_batch(plan, S, 2u, dup_upds, par_ptrs.data(), nullptr, 0u) ==
              CHEETAH_INVALID_ARGUMENT);
        // [P2-CARBON-01] (nullptr, non_zero_ws) rejected consistently when req_ws == 0 and on R == 0:
        CHECK(cheetah_plan_update_parity_batch(plan, S, 0u, nullptr, par_ptrs.data(), nullptr, 64u) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_update_parity(plan, S, 0u, data_ptrs[0], data_ptrs[1], par_ptrs.data(), nullptr, 64u) ==
              CHEETAH_INVALID_ARGUMENT);

        cheetah_plan_destroy(plan);
    }

    // 4. [P1-CARBON-01] C++20 Codec::update_parity* ContiguousMutPointerRange staged-pointer
    //    overlap rejection (zero pointer-array corruption when std::span<uint8_t*> aliases recovery_data[0]
    //    or workspace) + [P2-CARBON-01] R == 0 workspace validation!
    {
        cheetah::Codec c8;
        CHECK(cheetah::Codec::create(8u, 4u, 256u, cheetah::Options{}, c8) == CHEETAH_SUCCESS);
        cheetah::Workspace uws;
        std::vector<std::vector<uint8_t>> pbufs(4u, std::vector<uint8_t>(256u, 0x5Au));
        std::vector<uint8_t> old_b(256u, 0x11u), new_b(256u, 0x22u), del_b(256u, 0x33u);

        // Place typed uint8_t* pointer array INSIDE writable pbufs[0]!
        auto* typed_in_p0 = reinterpret_cast<uint8_t**>(pbufs[0].data());
        for (size_t r = 0; r < 4u; ++r) typed_in_p0[r] = pbufs[r].data();
        uint8_t* const saved_ptrs[4] = {
            typed_in_p0[0], typed_in_p0[1], typed_in_p0[2], typed_in_p0[3]
        };
        std::span<uint8_t*> sp_in_p0(typed_in_p0, 4u);

        CHECK(c8.update_parity(256u, 0u, old_b.data(), new_b.data(), sp_in_p0, uws) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(c8.update_parity_delta(256u, 0u, del_b.data(), sp_in_p0, uws) ==
              CHEETAH_INVALID_ARGUMENT);
        CheetahParityUpdate u1{};
        u1.struct_size = sizeof(CheetahParityUpdate);
        u1.original_index = 0u;
        u1.kind = CHEETAH_UPDATE_DELTA;
        u1.delta = del_b.data();
        CHECK(c8.update_parity_batch(256u, 1u, &u1, sp_in_p0, uws) ==
              CHEETAH_INVALID_ARGUMENT);
        for (size_t r = 0; r < 4u; ++r) {
            CHECK(typed_in_p0[r] == saved_ptrs[r]);
        }

        // Also place typed uint8_t* pointer array INSIDE caller Workspace buffer!
        uws = cheetah::Workspace(256u);
        auto* typed_in_ws = reinterpret_cast<uint8_t**>(uws.data());
        for (size_t r = 0; r < 4u; ++r) typed_in_ws[r] = pbufs[r].data();
        std::span<uint8_t*> sp_in_ws(typed_in_ws, 4u);
        CHECK(c8.update_parity_delta(256u, 0u, del_b.data(), sp_in_ws, uws) ==
              CHEETAH_INVALID_ARGUMENT);

        // req_ws == 0 (8+4, U=1) workspace (nullptr, non-zero) also rejected with INVALID_ARGUMENT:
        {
            CheetahPlan* plan84 = nullptr;
            CHECK(cheetah_plan_create(8u, 4u, 256u, nullptr, &plan84) == CHEETAH_SUCCESS);
            void* p4[4] = {pbufs[0].data(), pbufs[1].data(), pbufs[2].data(), pbufs[3].data()};
            CHECK(cheetah_plan_update_parity(plan84, 256u, 0u, old_b.data(), new_b.data(), p4, nullptr, 64u) ==
                  CHEETAH_INVALID_ARGUMENT);
            CHECK(cheetah_plan_update_parity_delta(plan84, 256u, 0u, del_b.data(), p4, nullptr, 64u) ==
                  CHEETAH_INVALID_ARGUMENT);
            cheetah_plan_destroy(plan84);
        }

        // R == 0 workspace validation symmetry:
        CheetahPlan* plan_r0 = nullptr;
        CHECK(cheetah_plan_create(8u, 0u, 256u, nullptr, &plan_r0) == CHEETAH_SUCCESS);
        CHECK(cheetah_plan_update_parity_delta(plan_r0, 256u, 0u, del_b.data(), nullptr, nullptr, 64u) ==
              CHEETAH_INVALID_ARGUMENT);
        CHECK(cheetah_plan_update_parity_delta(plan_r0, 256u, 0u, del_b.data(), nullptr,
                                               static_cast<uint8_t*>(uws.data()) + 1u, 64u) ==
              CHEETAH_BAD_ALIGNMENT);
        cheetah_plan_destroy(plan_r0);
    }

    std::printf("[PASS] v1.1 cross-track Pillar-1 x Pillar-2 incremental parity updates (zero-ws + wide-tier + R=260 + GF32) across %zu ISAs\n",
                host_isas.size());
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
    test_shard_ec_abi_and_precedence();
    test_shard_ec_regimes_modes_and_isa();
    test_shard_ec_wave1_regressions();
    test_adversarial_api_misuse();
    test_shard_ec_solver_v2();
    test_portable_radix4_and_pmull_p8_algebra();
    test_philch32_l2_staging();
    test_frozen_golden_wire_vectors();
    test_cpp20_concepts_staged_overlap_and_boundaries();
    test_v11_arbitrary_s_and_guard_pages();
    test_v11_cross_track_parity_updates();

    std::printf("ALL CHEETAH TESTS PASSED (%d checks)!\n", g_checks.load());
    return 0;
}
