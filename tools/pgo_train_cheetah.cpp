/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.

    Deterministic Multi-ISA Memory-Bounded PGO Training Driver for Cheetah-RS
    (RECONCILED_SPEC.md R5 §5.2):
      - Driver A (1T, <= 512 MiB RSS): exercises all live host x86-64 / ARM tiers
        across Direct GF256/GF65536, Regime1 GF256 LCH (incl. aligned 16-pt spillover),
        PhiLCH16, PhiLCH32 (65,537+16 @ 4 KiB + S=1,472 B tail + Gap 1/2 spillover),
        and Shard-EC (1e, multi-error, Mode-1 verify-only, and e=500 transposed).
      - Driver B (MT 8T/16T, <= 128 MiB RSS): exercises 65,537+16 @ 1 KiB (8T),
        the dedicated internal C-3b private-reduction helper
        (Regime2BTowerLCH32::encode_private_reduce_with_scratch on K=4,096, M=64,
        S=64 B with 16 workers and a separate bounds-checked 262,144 B scratch buffer)
        across all live host tiers, plus 16+4 / 64+16 / 256+32 @ 64 KiB MT.
      - All training sizes and deterministic PRNG seeds are strictly disjoint from
        the 6 pre-declared Cheetah holdout anchors in RECONCILED_SPEC.md §5.2.2.
*/

#include "cheetah.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "core/codec_api.hpp"
#include "core/topology.hpp"
#include "portable/portable_kernels.hpp"
#include "regime2b/r2b32_kernel_table.hpp"
#include "regime2b/regime2b_tower_lch32.hpp"

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
# define CHEETAH_PGO_UNDER_SANITIZER 1
#elif defined(__has_feature)
# if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
     __has_feature(memory_sanitizer)
#  define CHEETAH_PGO_UNDER_SANITIZER 1
# else
#  define CHEETAH_PGO_UNDER_SANITIZER 0
# endif
#else
# define CHEETAH_PGO_UNDER_SANITIZER 0
#endif

namespace {

using namespace cheetah_core;

constexpr uint64_t kDriverARssCapKiB = 512ull * 1024ull;  // 512 MiB
constexpr uint64_t kDriverBRssCapKiB = 128ull * 1024ull;  // 128 MiB

static size_t g_checks_passed = 0u;

[[noreturn]] void fail_check(const char* expr, int line, const char* msg = nullptr) noexcept {
    if (msg) {
        std::fprintf(stderr, "pgo_train_cheetah: FAIL at line %d (%s): %s\n", line, expr, msg);
    } else {
        std::fprintf(stderr, "pgo_train_cheetah: FAIL at line %d: %s\n", line, expr);
    }
    std::fflush(stderr);
    std::exit(1);
}

#define PGO_REQUIRE(cond)                                             \
    do {                                                              \
        if (!(cond)) {                                                \
            fail_check(#cond, __LINE__);                              \
        }                                                             \
        ++g_checks_passed;                                            \
    } while (0)

#define PGO_REQUIRE_OK(res_expr)                                      \
    do {                                                              \
        const CheetahResult _r = (res_expr);                          \
        if (_r != CHEETAH_SUCCESS) {                                  \
            fail_check(#res_expr, __LINE__, cheetah_result_string(_r)); \
        }                                                             \
        ++g_checks_passed;                                            \
    } while (0)

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    state += UINT64_C(0x9E3779B97F4A7C15);
    uint64_t z = state;
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

inline size_t align64(size_t n) noexcept {
    return (n + size_t{63u}) & ~size_t{63u};
}

// Read VmHWM or VmRSS in KiB from /proc/self/status on Linux (0 elsewhere).
uint64_t read_proc_status_kib(const char* key) noexcept {
#if defined(__linux__)
    FILE* f = std::fopen("/proc/self/status", "r");
    if (!f) return 0ull;
    const size_t klen = std::strlen(key);
    char line[256]{};
    uint64_t val = 0ull;
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::strncmp(line, key, klen) == 0) {
            const char* p = line + klen;
            while (*p == ' ' || *p == '\t') ++p;
            val = std::strtoull(p, nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return val;
#else
    (void)key;
    return 0ull;
#endif
}

// Contiguous 64B-aligned mmap-backed shard slab so large fixtures release RSS
// immediately via munmap() upon scope exit.
struct ContiguousShardSlab {
    AlignedBuffer buf;
    uint32_t count = 0u;
    size_t stride = 0u;
    std::vector<uint8_t*> ptrs;

    ContiguousShardSlab(uint32_t num_shards, size_t shard_bytes)
        : count(num_shards), stride(align64(shard_bytes)), ptrs(num_shards, nullptr) {
        PGO_REQUIRE(num_shards > 0u && stride > 0u);
        const size_t total = static_cast<size_t>(num_shards) * stride;
        buf = allocate_aligned_buffer(total, /*use_hugepage=*/false, /*populate=*/false);
        PGO_REQUIRE(buf.ptr != nullptr);
        for (uint32_t i = 0u; i < num_shards; ++i) {
            ptrs[i] = buf.ptr + static_cast<size_t>(i) * stride;
        }
    }

    void fill_deterministic(uint32_t fill_count, uint64_t seed) noexcept {
        PGO_REQUIRE(fill_count <= count);
        uint64_t st = seed ^ UINT64_C(0xA11CE50474F00001);
        for (uint32_t i = 0u; i < fill_count; ++i) {
            uint8_t* p = ptrs[i];
            size_t off = 0u;
            uint64_t row_st = splitmix64_next(st) ^ (static_cast<uint64_t>(i) * UINT64_C(0xD6E8FEB86659FD93));
            while (off + 8u <= stride) {
                const uint64_t v = splitmix64_next(row_st);
                std::memcpy(p + off, &v, 8u);
                off += 8u;
            }
            if (off < stride) {
                const uint64_t v = splitmix64_next(row_st);
                std::memcpy(p + off, &v, stride - off);
            }
        }
    }

    void copy_range_from(const ContiguousShardSlab& other, uint32_t n, size_t bytes) noexcept {
        PGO_REQUIRE(n <= count && n <= other.count && bytes <= stride && bytes <= other.stride);
        for (uint32_t i = 0u; i < n; ++i) {
            std::memcpy(ptrs[i], other.ptrs[i], bytes);
        }
    }
};

struct PlanGuard {
    CheetahPlan* plan = nullptr;
    PlanGuard() noexcept = default;
    ~PlanGuard() noexcept {
        if (plan) cheetah_plan_destroy(plan);
    }
    PlanGuard(const PlanGuard&) = delete;
    PlanGuard& operator=(const PlanGuard&) = delete;
};

struct WorkspaceSlab {
    AlignedBuffer buf;
    void ensure(size_t bytes) {
        const size_t need = (bytes == 0u) ? size_t{64u} : align64(bytes);
        if (!buf.ptr || buf.size < need) {
            buf.reset();
            buf = allocate_aligned_buffer(need, /*use_hugepage=*/false, /*populate=*/false);
            PGO_REQUIRE(buf.ptr != nullptr);
        }
    }
    uint8_t* ptr() noexcept { return buf.ptr; }
    size_t capacity() const noexcept { return buf.size; }
};

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool parse_isa_token(const std::string& tok, CheetahCpuIsa& out) noexcept {
    const std::string t = to_lower_ascii(tok);
    if (t == "scalar") { out = CHEETAH_ISA_SCALAR; return true; }
    if (t == "ssse3") { out = CHEETAH_ISA_SSSE3; return true; }
    if (t == "avx2") { out = CHEETAH_ISA_AVX2; return true; }
    if (t == "avx2_gfni" || t == "avx2-gfni") { out = CHEETAH_ISA_AVX2_GFNI; return true; }
    if (t == "avx512") { out = CHEETAH_ISA_AVX512; return true; }
    if (t == "avx512_gfni" || t == "avx512-gfni") { out = CHEETAH_ISA_AVX512_GFNI; return true; }
    if (t == "neon") { out = CHEETAH_ISA_NEON; return true; }
    if (t == "neon_sha3" || t == "neon-sha3") { out = CHEETAH_ISA_NEON_SHA3; return true; }
    if (t == "sve2") { out = CHEETAH_ISA_SVE2; return true; }
    return false;
}

bool probe_isa_supported(CheetahCpuIsa isa) noexcept {
    CheetahOptions opts = cheetah_options_default();
    opts.engine = CHEETAH_ENGINE_DIRECT;
    opts.num_threads = 1u;
    opts.cpu_isa = isa;
    CheetahPlan* plan = nullptr;
    opts.hint_shard_bytes = 64u;
    const CheetahResult rc = cheetah_plan_create(4u, 2u, &opts, &plan);
    if (plan) cheetah_plan_destroy(plan);
    if (rc == CHEETAH_SUCCESS) return true;
    if (rc == CHEETAH_PLATFORM_UNSUPPORTED) return false;
    fail_check("cheetah_plan_create(probe_isa)", __LINE__, cheetah_result_string(rc));
}

std::vector<CheetahCpuIsa> discover_live_tiers(const std::string& tier_spec) {
    std::vector<CheetahCpuIsa> out;
    const std::string spec_lc = to_lower_ascii(tier_spec);
    if (spec_lc == "auto") {
        out.push_back(cheetah_detected_isa());
        return out;
    }
    if (spec_lc == "all") {
        const CheetahCpuIsa candidates[] = {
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
        for (CheetahCpuIsa isa : candidates) {
            if (probe_isa_supported(isa)) {
                out.push_back(isa);
            }
        }
        PGO_REQUIRE(!out.empty());
        return out;
    }

    if (tier_spec.empty()) {
        std::fprintf(stderr, "pgo_train_cheetah: --tiers must not be empty\n");
        std::exit(2);
    }

    size_t pos = 0u;
    for (;;) {
        const size_t comma = tier_spec.find(',', pos);
        const size_t end = (comma == std::string::npos) ? tier_spec.size() : comma;
        const std::string tok = tier_spec.substr(pos, end - pos);
        if (tok.empty()) {
            std::fprintf(stderr, "pgo_train_cheetah: empty ISA token in --tiers '%s'\n",
                         tier_spec.c_str());
            std::exit(2);
        }
        CheetahCpuIsa isa = CHEETAH_ISA_SCALAR;
        if (!parse_isa_token(tok, isa)) {
            std::fprintf(stderr, "pgo_train_cheetah: unknown ISA tier '%s'\n", tok.c_str());
            std::exit(2);
        }
        if (!probe_isa_supported(isa)) {
            std::fprintf(stderr, "pgo_train_cheetah: requested ISA tier '%s' is not supported on this host\n",
                         tok.c_str());
            std::exit(2);
        }
        if (std::find(out.begin(), out.end(), isa) == out.end()) {
            out.push_back(isa);
        }
        if (comma == std::string::npos) break;
        pos = comma + 1u;
    }
    return out;
}

const r2b32::R2B32KernelTable* r2b32_table_for_isa(CheetahCpuIsa isa) noexcept {
    switch (isa) {
        case CHEETAH_ISA_SCALAR:
            return portable::get_portable_kernels_scalar().r2b32;
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        case CHEETAH_ISA_SSSE3:
            return portable::get_portable_kernels_ssse3().r2b32;
        case CHEETAH_ISA_AVX2:
            return portable::get_portable_kernels_avx2().r2b32;
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
        case CHEETAH_ISA_AVX512:
            return portable::get_portable_kernels_avx512().r2b32;
# endif
        case CHEETAH_ISA_AVX2_GFNI:
            return &r2b32::r2b32_kernels_avx2_gfni();
# if defined(CHEETAH_HAS_AVX512_GFNI)
        case CHEETAH_ISA_AVX512_GFNI:
            return &r2b32::r2b32_kernels_avx512_gfni();
# endif
#endif
#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON:
            return portable::get_portable_kernels_neon().r2b32;
# if defined(CHEETAH_HAS_NEON_SHA3) && (defined(__aarch64__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON_SHA3:
            return portable::get_portable_kernels_neon_sha3().r2b32;
# endif
# if defined(CHEETAH_HAS_SVE2) && (defined(__aarch64__) || defined(_M_ARM64))
        case CHEETAH_ISA_SVE2:
            return portable::get_portable_kernels_sve2().r2b32;
# endif
#endif
        default:
            return nullptr;
    }
}


size_t pgo_scratch_bytes(const CheetahPlan* plan, size_t S, uint32_t op_mask) {
    size_t out = 0u;
    PGO_REQUIRE_OK(cheetah_plan_scratch_bytes(plan, S, op_mask, 0u, &out));
    return out;
}

CheetahResult pgo_plan_create(uint32_t K, uint32_t R, size_t S,
                              const CheetahOptions* in_opts, CheetahPlan** out_plan) noexcept {
    CheetahOptions opts = in_opts ? *in_opts : cheetah_options_default();
    opts.hint_shard_bytes = (S <= 0xFFFFFFFFu) ? static_cast<uint32_t>(S) : 0u;
    return cheetah_plan_create(K, R, &opts, out_plan);
}

CheetahResult pgo_plan_verify_bool(const CheetahPlan* plan, size_t S,
                                   const void* const* orig, const void* const* rec,
                                   void* ws, size_t ws_bytes, bool expect_valid = true) {
    uint8_t valid = 0u;
    const CheetahResult rc = cheetah_plan_verify(plan, S, orig, rec, &valid, ws, ws_bytes);
    if (rc != CHEETAH_SUCCESS) return rc;
    PGO_REQUIRE((valid != 0u) == expect_valid);
    return CHEETAH_SUCCESS;
}

CheetahResult pgo_plan_decode_compat(const CheetahPlan* plan, size_t S,
                                     const void* const* orig_in, const void* const* rec_in,
                                     void* const* out_orig, void* const* out_rec,
                                     uint32_t recover_flags, void* ws, size_t ws_bytes) noexcept {
    const uint32_t K = cheetah_plan_original_count(plan);
    const uint32_t R = cheetah_plan_recovery_count(plan);
    std::vector<void*> shards(K + R, nullptr);
    std::vector<uint8_t> erased(K + R, 0u);
    for (uint32_t i = 0u; i < K; ++i) {
        if (orig_in[i] != nullptr) {
            shards[i] = const_cast<void*>(orig_in[i]);
        } else {
            shards[i] = out_orig ? out_orig[i] : nullptr;
            erased[i] = 1u;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (rec_in != nullptr && rec_in[r] != nullptr) {
            shards[K + r] = const_cast<void*>(rec_in[r]);
        } else {
            shards[K + r] = ((recover_flags & CHEETAH_RECOVER_ALL) != 0u && out_rec != nullptr)
                                ? out_rec[r]
                                : nullptr;
            erased[K + r] = 1u;
        }
    }
    return cheetah_plan_recover(plan, S, shards.data(), erased.data(), recover_flags, ws, ws_bytes);
}

CheetahResult pgo_plan_locate_compat(const CheetahPlan* plan, size_t S,
                                     const void* const* orig_in, const void* const* rec_in,
                                     CheetahErrorReport* rep, void* ws, size_t ws_bytes) noexcept {
    const uint32_t K = cheetah_plan_original_count(plan);
    const uint32_t R = cheetah_plan_recovery_count(plan);
    std::vector<const void*> shards(K + R, nullptr);
    std::vector<uint8_t> erased(K + R, 0u);
    for (uint32_t i = 0u; i < K; ++i) {
        shards[i] = orig_in[i];
        if (orig_in[i] == nullptr) erased[i] = 1u;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        shards[K + r] = rec_in ? rec_in[r] : nullptr;
        if (!rec_in || rec_in[r] == nullptr) erased[K + r] = 1u;
    }
    return cheetah_plan_locate(plan, S, shards.data(), erased.data(), rep, ws, ws_bytes);
}

CheetahResult pgo_plan_correct_compat(const CheetahPlan* plan, size_t S,
                                      void* const* orig_rw, void* const* rec_rw,
                                      void* const* out_orig, void* const* out_rec,
                                      uint32_t flags, CheetahErrorReport* rep,
                                      void* ws, size_t ws_bytes) noexcept {
    const uint32_t K = cheetah_plan_original_count(plan);
    const uint32_t R = cheetah_plan_recovery_count(plan);
    std::vector<void*> shards(K + R, nullptr);
    std::vector<uint8_t> erased(K + R, 0u);
    for (uint32_t i = 0u; i < K; ++i) {
        if (orig_rw[i] != nullptr) {
            shards[i] = orig_rw[i];
        } else {
            shards[i] = out_orig ? out_orig[i] : nullptr;
            erased[i] = 1u;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (rec_rw != nullptr && rec_rw[r] != nullptr) {
            shards[K + r] = rec_rw[r];
        } else {
            shards[K + r] = ((flags & CHEETAH_CORRECT_ALL) != 0u && out_rec != nullptr)
                                ? out_rec[r]
                                : nullptr;
            erased[K + r] = 1u;
        }
    }
    return cheetah_plan_correct(plan, S, shards.data(), erased.data(), flags, rep, ws, ws_bytes);
}

// Generic reusable exercise over a caller-provided ContiguousShardSlab (orig[0..K+R-1])
// using the public Cheetah C API: encode, verify (intact & 1-bit corrupt), decode
// (DATA_ONLY & DECODE_ALL across erasure counts), and Shard-EC locate/correct.
void exercise_public_shape(CheetahEngine engine,
                           CheetahCpuIsa isa,
                           uint32_t num_threads,
                           uint32_t K,
                           uint32_t R,
                           size_t S,
                           uint32_t encode_reps,
                           const std::vector<uint32_t>& erasure_counts,
                           const std::vector<uint32_t>& error_counts,
                           bool test_mixed_err_era,
                           bool test_uncorrectable_atomicity,
                           uint64_t seed) {
    const uint32_t N = K + R;
    ContiguousShardSlab ref_slab(N, S);
    ref_slab.fill_deterministic(K, seed);

    CheetahOptions opts = cheetah_options_default();
    opts.engine = engine;
    opts.num_threads = num_threads;
    opts.cpu_isa = isa;

    PlanGuard pg;
    PGO_REQUIRE_OK(pgo_plan_create(K, R, S, &opts, &pg.plan));
    PGO_REQUIRE(pg.plan != nullptr);
    PGO_REQUIRE(cheetah_plan_original_count(pg.plan) == K);
    PGO_REQUIRE(cheetah_plan_recovery_count(pg.plan) == R);
    PGO_REQUIRE(cheetah_plan_isa(pg.plan) == isa);
    PGO_REQUIRE(cheetah_plan_engine_detail(pg.plan) != nullptr);

    const size_t enc_ws = pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER);
    const size_t ver_ws = pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_VERIFY);
    const size_t cor_ws = (R > 0u) ? pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT) : 0u;
    const size_t max_ws = std::max(enc_ws, std::max(ver_ws, cor_ws));

    WorkspaceSlab ws;
    ws.ensure(max_ws);

    std::vector<const void*> orig_ro(K);
    std::vector<void*> rec_rw(R);
    std::vector<const void*> rec_ro(R);
    for (uint32_t i = 0u; i < K; ++i) orig_ro[i] = ref_slab.ptrs[i];
    for (uint32_t r = 0u; r < R; ++r) {
        rec_rw[r] = ref_slab.ptrs[K + r];
        rec_ro[r] = ref_slab.ptrs[K + r];
    }

    for (uint32_t rep = 0u; rep < encode_reps; ++rep) {
        PGO_REQUIRE_OK(cheetah_plan_encode(pg.plan, S, orig_ro.data(), rec_rw.data(),
                                           ws.ptr(), ws.capacity()));
    }

    // Fused intact-stripe verify (clean + 1-bit corruption rejection).
    if (R > 0u) {
        PGO_REQUIRE_OK(pgo_plan_verify_bool(pg.plan, S, orig_ro.data(), rec_ro.data(),
                                            (ver_ws > 0u) ? ws.ptr() : nullptr,
                                            (ver_ws > 0u) ? ws.capacity() : 0u, true));
        ref_slab.ptrs[K / 2u][S / 2u] ^= 0x40u;
        PGO_REQUIRE_OK(pgo_plan_verify_bool(pg.plan, S, orig_ro.data(), rec_ro.data(),
                                            (ver_ws > 0u) ? ws.ptr() : nullptr,
                                            (ver_ws > 0u) ? ws.capacity() : 0u, false));
        ref_slab.ptrs[K / 2u][S / 2u] ^= 0x40u;
    }

    // Erasure decode sweeps (DATA_ONLY + DECODE_ALL).
    if (!erasure_counts.empty() && R > 0u) {
        uint32_t max_e = 0u;
        for (uint32_t e : erasure_counts) {
            max_e = std::max(max_e, std::min(e, R));
        }
        ContiguousShardSlab out_slab(std::max<uint32_t>(1u, max_e), S);
        std::vector<const void*> dec_orig(K);
        std::vector<const void*> dec_rec(R);
        std::vector<void*> out_orig(K, nullptr);
        std::vector<void*> out_rec(R, nullptr);

        for (size_t ci = 0u; ci < erasure_counts.size(); ++ci) {
            const uint32_t e_req = std::min(erasure_counts[ci], R);
            if (e_req == 0u) continue;
            const uint32_t e_data = std::min(e_req, K);
            const uint32_t e_par = (e_req > e_data) ? (e_req - e_data)
                                                    : ((ci % 2u == 1u && e_req >= 2u && R >= 2u) ? 1u : 0u);
            const uint32_t eff_data = e_req - e_par;

            for (uint32_t i = 0u; i < K; ++i) {
                dec_orig[i] = ref_slab.ptrs[i];
                out_orig[i] = nullptr;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                dec_rec[r] = ref_slab.ptrs[K + r];
                out_rec[r] = nullptr;
            }

            uint32_t slot = 0u;
            std::vector<uint32_t> lost_d;
            lost_d.reserve(eff_data);
            const uint32_t step_d = std::max<uint32_t>(1u, K / std::max<uint32_t>(1u, eff_data));
            for (uint32_t t = 0u; t < eff_data; ++t) {
                uint32_t idx = (t * step_d + static_cast<uint32_t>(ci * 3u)) % K;
                while (dec_orig[idx] == nullptr) idx = (idx + 1u) % K;
                dec_orig[idx] = nullptr;
                PGO_REQUIRE(slot < out_slab.count);
                out_orig[idx] = out_slab.ptrs[slot++];
                std::memset(out_orig[idx], 0x5Au, S);
                lost_d.push_back(idx);
            }
            std::vector<uint32_t> lost_p;
            lost_p.reserve(e_par);
            for (uint32_t t = 0u; t < e_par; ++t) {
                const uint32_t idx = (t * 3u + static_cast<uint32_t>(ci)) % R;
                if (dec_rec[idx] == nullptr) continue;
                dec_rec[idx] = nullptr;
                PGO_REQUIRE(slot < out_slab.count);
                out_rec[idx] = out_slab.ptrs[slot++];
                std::memset(out_rec[idx], 0xA5u, S);
                lost_p.push_back(idx);
            }

            if (lost_p.empty()) {
                PGO_REQUIRE_OK(pgo_plan_decode_compat(pg.plan, S, dec_orig.data(), dec_rec.data(), out_orig.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY, ws.ptr(), ws.capacity()));
            } else {
                PGO_REQUIRE_OK(pgo_plan_decode_compat(
                    pg.plan, S, dec_orig.data(), dec_rec.data(),
                    out_orig.data(), out_rec.data(), CHEETAH_RECOVER_ALL,
                    ws.ptr(), ws.capacity()));
                for (uint32_t idx : lost_p) {
                    PGO_REQUIRE(std::memcmp(out_rec[idx], ref_slab.ptrs[K + idx], S) == 0);
                }
            }
            for (uint32_t idx : lost_d) {
                PGO_REQUIRE(std::memcmp(out_orig[idx], ref_slab.ptrs[idx], S) == 0);
            }
        }
    }

    // Shard-EC locate + correct sweeps (DATA_ONLY, ALL, mixed errors+erasures, uncorrectable).
    if ((!error_counts.empty() || test_mixed_err_era || test_uncorrectable_atomicity) && R >= 2u) {
        ContiguousShardSlab work_slab(N, S);
        std::vector<void*> work_orig(K);
        std::vector<void*> work_rec(R);
        std::vector<const void*> work_orig_ro(K);
        std::vector<const void*> work_rec_ro(R);
        for (uint32_t i = 0u; i < K; ++i) {
            work_orig[i] = work_slab.ptrs[i];
            work_orig_ro[i] = work_slab.ptrs[i];
        }
        for (uint32_t r = 0u; r < R; ++r) {
            work_rec[r] = work_slab.ptrs[K + r];
            work_rec_ro[r] = work_slab.ptrs[K + r];
        }

        std::vector<uint32_t> loc_buf(R, 0u);
        for (uint32_t e_cnt : error_counts) {
            if (e_cnt == 0u || 2u * e_cnt > R) continue;
            work_slab.copy_range_from(ref_slab, N, S);

            std::vector<uint32_t> corrupt_idx;
            corrupt_idx.reserve(e_cnt);
            const uint32_t stride_idx = std::max<uint32_t>(1u, N / e_cnt);
            for (uint32_t t = 0u; t < e_cnt; ++t) {
                uint32_t idx = (t * stride_idx + 1u) % N;
                while (std::find(corrupt_idx.begin(), corrupt_idx.end(), idx) != corrupt_idx.end()) {
                    idx = (idx + 1u) % N;
                }
                corrupt_idx.push_back(idx);
                const size_t byte_pos = (static_cast<size_t>(t) * 37u + 5u) % S;
                work_slab.ptrs[idx][byte_pos] ^= static_cast<uint8_t>(0x11u + (t & 0x3Fu));
            }
            std::sort(corrupt_idx.begin(), corrupt_idx.end());

            CheetahErrorReport rep{};
                        rep.max_locations = static_cast<uint32_t>(loc_buf.size());
            rep.error_indices = loc_buf.data();
            PGO_REQUIRE_OK(pgo_plan_locate_compat(
                pg.plan, S, work_orig_ro.data(), work_rec_ro.data(),
                &rep, ws.ptr(), ws.capacity()));
            PGO_REQUIRE(rep.num_errors == e_cnt);
            PGO_REQUIRE(rep.num_erasures == 0u);
            for (uint32_t t = 0u; t < e_cnt; ++t) {
                PGO_REQUIRE(loc_buf[t] == corrupt_idx[t]);
            }

            // Correct ALL and verify exact byte restoration.
            std::memset(loc_buf.data(), 0, loc_buf.size() * sizeof(uint32_t));
            rep.num_errors = 0u;
            rep.num_erasures = 0u;
            rep.flags_out = 0u;
            PGO_REQUIRE_OK(pgo_plan_correct_compat(
                pg.plan, S, work_orig.data(), work_rec.data(),
                nullptr, nullptr, CHEETAH_CORRECT_ALL, &rep, ws.ptr(), ws.capacity()));
            PGO_REQUIRE(rep.num_errors == e_cnt);
            for (uint32_t idx : corrupt_idx) {
                PGO_REQUIRE(std::memcmp(work_slab.ptrs[idx], ref_slab.ptrs[idx], S) == 0);
            }
        }

        if (test_mixed_err_era && R >= 4u) {
            const uint32_t e_cnt = std::min<uint32_t>(2u, R / 4u);
            const uint32_t s_cnt = std::min<uint32_t>(std::min<uint32_t>(2u, K), R - 2u * e_cnt);
            if (e_cnt > 0u && s_cnt > 0u) {
                work_slab.copy_range_from(ref_slab, N, S);
                ContiguousShardSlab rec_out(s_cnt, S);
                std::vector<void*> cur_orig = work_orig;
                std::vector<void*> rec_orig(K, nullptr);
                for (uint32_t t = 0u; t < s_cnt; ++t) {
                    const uint32_t idx = t * std::max<uint32_t>(1u, K / (s_cnt + 1u));
                    cur_orig[idx] = nullptr;
                    rec_orig[idx] = rec_out.ptrs[t];
                    std::memset(rec_orig[idx], 0x33u, S);
                }
                std::vector<uint32_t> corrupt_idx;
                for (uint32_t t = 0u; t < e_cnt; ++t) {
                    uint32_t idx = (K - 1u - t * 3u) % K;
                    while (cur_orig[idx] == nullptr ||
                           std::find(corrupt_idx.begin(), corrupt_idx.end(), idx) != corrupt_idx.end()) {
                        idx = (idx + 1u) % K;
                    }
                    corrupt_idx.push_back(idx);
                    work_slab.ptrs[idx][(t * 19u + 7u) % S] ^= 0x5Du;
                }
                std::sort(corrupt_idx.begin(), corrupt_idx.end());

                CheetahErrorReport rep{};
                                rep.max_locations = static_cast<uint32_t>(loc_buf.size());
                rep.error_indices = loc_buf.data();
                PGO_REQUIRE_OK(pgo_plan_correct_compat(pg.plan, S, cur_orig.data(), work_rec.data(),
                    rec_orig.data(), nullptr, CHEETAH_CORRECT_DATA_ONLY,
                    &rep, ws.ptr(), ws.capacity()));
                PGO_REQUIRE(rep.num_errors == e_cnt);
                PGO_REQUIRE(rep.num_erasures == s_cnt);
                for (uint32_t idx : corrupt_idx) {
                    PGO_REQUIRE(std::memcmp(work_slab.ptrs[idx], ref_slab.ptrs[idx], S) == 0);
                }
                for (uint32_t i = 0u; i < K; ++i) {
                    if (cur_orig[i] == nullptr) {
                        PGO_REQUIRE(std::memcmp(rec_orig[i], ref_slab.ptrs[i], S) == 0);
                    }
                }
            }
        }

        if (test_uncorrectable_atomicity && R >= 4u && K >= (R / 2u + 2u)) {
            const uint32_t bad_e = R / 2u + 1u;
            work_slab.copy_range_from(ref_slab, N, S);
            for (uint32_t t = 0u; t < bad_e; ++t) {
                work_slab.ptrs[t][0] ^= static_cast<uint8_t>(0x80u + (t & 0x3Fu));
            }
            ContiguousShardSlab snap_slab(N, S);
            snap_slab.copy_range_from(work_slab, N, S);
            CheetahErrorReport rep{};
                        rep.max_locations = static_cast<uint32_t>(loc_buf.size());
            rep.error_indices = loc_buf.data();
            const CheetahResult urc = pgo_plan_correct_compat(
                pg.plan, S, work_orig.data(), work_rec.data(),
                nullptr, nullptr, CHEETAH_CORRECT_ALL, &rep, ws.ptr(), ws.capacity());
            PGO_REQUIRE(urc == CHEETAH_UNCORRECTABLE);
            // Full-stripe atomic zero-mutation verification across all N shards.
            for (uint32_t idx = 0u; idx < N; ++idx) {
                PGO_REQUIRE(std::memcmp(work_slab.ptrs[idx], snap_slab.ptrs[idx], S) == 0);
            }
        }
    }
}

// ============================================================================
// Driver A (1T, <= 512 MiB RSS) across all live host tiers
// ============================================================================

void run_driver_a(const std::vector<CheetahCpuIsa>& tiers) {
    std::printf("[Driver A] Starting 1T multi-ISA corpus (%zu tiers, RSS budget <= 512 MiB)\n",
                tiers.size());

    // A0: Public CHEETAH_2.0 API, ThreadPool, and metadata coverage (cheetah.cpp + cheetah_cpu.cpp).
    {
        PGO_REQUIRE(cheetah_alignment() == CHEETAH_ALIGNMENT);
        PGO_REQUIRE(cheetah_engine_name(CHEETAH_ENGINE_AUTO) != nullptr);
        PGO_REQUIRE(cheetah_isa_name(cheetah_detected_isa()) != nullptr);

        CheetahThreadPool* pool = nullptr;
        PGO_REQUIRE_OK(cheetah_thread_pool_create(2u, CHEETAH_SPIN_HOLD_OFF, &pool));
        const uint32_t pool_nt = cheetah_thread_pool_num_threads(pool);
        PGO_REQUIRE(pool_nt >= 1u && pool_nt <= 2u);

        {
            const uint32_t K = 10u, R = 3u;
            const size_t S = 1024u;
            CheetahOptions opts = cheetah_options_default();
            opts.pool = pool;
            opts.hint_shard_bytes = static_cast<uint32_t>(S);
            PlanGuard pg;
            PGO_REQUIRE_OK(cheetah_plan_create(K, R, &opts, &pg.plan));
            PGO_REQUIRE(cheetah_plan_granularity(pg.plan) == 1u);
            size_t ws_bytes = 0u;
            PGO_REQUIRE_OK(cheetah_plan_scratch_bytes(pg.plan, S, CHEETAH_OP_ALL, K, &ws_bytes));
            void* ws_raw = (ws_bytes > 0u) ? cheetah_alloc_aligned(ws_bytes) : nullptr;

            ContiguousShardSlab slab(K + R, S);
            slab.fill_deterministic(K, UINT64_C(0xA0000001));
            std::vector<const void*> dptrs(K);
            std::vector<void*> pptrs(R);
            for (uint32_t i = 0u; i < K; ++i) dptrs[i] = slab.ptrs[i];
            for (uint32_t r = 0u; r < R; ++r) pptrs[r] = slab.ptrs[K + r];

            PGO_REQUIRE_OK(cheetah_plan_encode(pg.plan, S, dptrs.data(), pptrs.data(), ws_raw, ws_bytes));

            ContiguousShardSlab rec_out(2u, S);
            std::vector<const void*> dec_d = dptrs;
            std::vector<const void*> dec_p(R);
            std::vector<void*> out_d(K, nullptr);
            for (uint32_t r = 0u; r < R; ++r) dec_p[r] = slab.ptrs[K + r];
            dec_d[1] = nullptr;
            dec_d[7] = nullptr;
            out_d[1] = rec_out.ptrs[0];
            out_d[7] = rec_out.ptrs[1];
            PGO_REQUIRE_OK(pgo_plan_decode_compat(pg.plan, S, dec_d.data(), dec_p.data(),
                                                  out_d.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY,
                                                  ws_raw, ws_bytes));
            PGO_REQUIRE(std::memcmp(out_d[1], slab.ptrs[1], S) == 0);
            PGO_REQUIRE(std::memcmp(out_d[7], slab.ptrs[7], S) == 0);
            cheetah_free_aligned(ws_raw);
        }
        cheetah_thread_pool_destroy(pool);
    }

    // A1–A3: Direct GF256/GF65536, Regime1 GF256 LCH (incl. 16-pt spillover), PhiLCH16,
    // and small/medium Shard-EC across ALL live host tiers.
    for (CheetahCpuIsa isa : tiers) {
        const bool is_scalar = (isa == CHEETAH_ISA_SCALAR);
        const uint32_t reps = is_scalar ? 1u : 3u;
        const uint64_t isa_salt = static_cast<uint64_t>(isa) * UINT64_C(0x10001);

        // A1: Direct GF(2^8) (RAID-5, RAID-6, Cauchy, merged M_dec; disjoint from 12+4@1408).
        exercise_public_shape(CHEETAH_ENGINE_DIRECT, isa, 1u, 10u, 1u, 2048u, reps,
                              {1u}, {}, false, false, UINT64_C(0xA101) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_DIRECT, isa, 1u, 10u, 2u, 2048u, reps,
                              {1u, 2u}, {1u}, false, false, UINT64_C(0xA102) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_DIRECT, isa, 1u, 14u, 4u, 1024u, reps,
                              {1u, 2u, 3u, 4u}, {1u, 2u}, true, true, UINT64_C(0xA103) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_DIRECT, isa, 1u, 14u, 4u, 2048u, reps,
                              {1u, 3u, 4u}, {1u, 2u}, true, false, UINT64_C(0xA104) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_DIRECT, isa, 1u, 32u, 8u, 2048u, reps,
                              {2u, 4u, 8u}, {1u, 4u}, true, false, UINT64_C(0xA105) ^ isa_salt);
        // Direct GF(2^16) (N > 256).
        exercise_public_shape(CHEETAH_ENGINE_DIRECT, isa, 1u, 256u, 1u, 2048u, 1u,
                              {1u}, {}, false, false, UINT64_C(0xA106) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_DIRECT, isa, 1u, 256u, 4u, 2048u, is_scalar ? 1u : 2u,
                              {1u, 3u, 4u}, {1u, 2u}, true, false, UINT64_C(0xA107) ^ isa_salt);

        // A2: Regime1 GF(2^8) Pruned LCH (standard + cold T=16 dual-acc + aligned 16-pt
        // spillover 196+50@2048; strictly disjoint from all Microscope holdout shapes!).
        exercise_public_shape(CHEETAH_ENGINE_GF256_LCH, isa, 1u, 12u, 4u, 1024u, reps,
                              {1u, 3u, 4u}, {1u, 2u}, true, false, UINT64_C(0xA201) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_GF256_LCH, isa, 1u, 48u, 16u, 2048u, reps,
                              {1u, 4u, 12u, 16u}, {1u, 4u}, true, true, UINT64_C(0xA202) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_GF256_LCH, isa, 1u, 80u, 16u, 65536u, 1u,
                              {1u, 4u}, {}, false, false, UINT64_C(0xA205) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_GF256_LCH, isa, 1u, 196u, 50u, 2048u, is_scalar ? 1u : 2u,
                              {2u, 16u, 40u}, {1u, 10u}, true, false, UINT64_C(0xA203) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_GF256_LCH, isa, 1u, 190u, 50u, 2048u, 1u,
                              {4u, 24u}, {1u}, false, false, UINT64_C(0xA204) ^ isa_salt);

        // A3: Regime2B PhiLCH16 (HighRate, q<=128 deferred shear, MidRate/non-pow2, LowRate;
        // disjoint from 1536+512@4096 & 192+64@4096!).
        exercise_public_shape(CHEETAH_ENGINE_PHILCH16, isa, 1u, 192u, 64u, 2048u, is_scalar ? 1u : 2u,
                              {1u, 4u, 32u}, {1u, 16u}, true, true, UINT64_C(0xA301) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_PHILCH16, isa, 1u, 384u, 96u, 2048u, 1u,
                              {4u, 48u}, {1u}, false, false, UINT64_C(0xA302) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_PHILCH16, isa, 1u, 1024u, 256u, 2048u, 1u,
                              {2u, 64u, 128u}, {1u, 32u}, false, false, UINT64_C(0xA303) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_PHILCH16, isa, 1u, 64u, 192u, 2048u, 1u,
                              {32u}, {1u}, false, false, UINT64_C(0xA304) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_PHILCH16, isa, 1u, 200u, 56u, 1472u, 1u,
                              {3u, 20u}, {1u}, false, false, UINT64_C(0xA305) ^ isa_salt);

        // A3b: Small/medium Shard-EC on 128+32@2048 (disjoint from 192+64@4096).
        exercise_public_shape(CHEETAH_ENGINE_AUTO, isa, 1u, 128u, 32u, 2048u, reps,
                              {1u, 8u}, {1u, 8u}, true, true, UINT64_C(0xA310) ^ isa_salt);
    }

    // A3c: Real PhiLCH16 65,536 capacity-boundary spillover (K=65,524, R=12, next_pow2(R)=16,
    // K + 16 = 65,540 > 65,536 => spill=4; 4.0 MiB slab across all live host tiers!).
    {
        const uint32_t K = 65524u, R = 12u, N = K + R;
        const size_t S = 64u;
        ContiguousShardSlab slab(N, S);
        slab.fill_deterministic(K, UINT64_C(0xA3C65524));
        ContiguousShardSlab rec_out(8u, S);

        std::vector<const void*> orig_ro(K);
        std::vector<void*> rec_rw(R);
        std::vector<const void*> rec_ro(R);
        for (uint32_t i = 0u; i < K; ++i) orig_ro[i] = slab.ptrs[i];
        for (uint32_t r = 0u; r < R; ++r) {
            rec_rw[r] = slab.ptrs[K + r];
            rec_ro[r] = slab.ptrs[K + r];
        }
        std::vector<const void*> dec_orig(K);
        std::vector<void*> out_orig(K, nullptr);
        WorkspaceSlab ws;

        for (CheetahCpuIsa isa : tiers) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_PHILCH16;
            opts.num_threads = 1u;
            opts.cpu_isa = isa;
            PlanGuard pg;
            PGO_REQUIRE_OK(pgo_plan_create(K, R, S, &opts, &pg.plan));
            PGO_REQUIRE(cheetah_plan_isa(pg.plan) == isa);
            ws.ensure(std::max(pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER),
                               pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_VERIFY)));
            PGO_REQUIRE_OK(cheetah_plan_encode(pg.plan, S, orig_ro.data(), rec_rw.data(),
                                               ws.ptr(), ws.capacity()));
            PGO_REQUIRE_OK(pgo_plan_verify_bool(pg.plan, S, orig_ro.data(), rec_ro.data(),
                                               ws.ptr(), ws.capacity()));
            for (uint32_t ed : {uint32_t{2u}, uint32_t{8u}}) {
                for (uint32_t i = 0u; i < K; ++i) {
                    dec_orig[i] = slab.ptrs[i];
                    out_orig[i] = nullptr;
                }
                std::vector<uint32_t> lost;
                for (uint32_t t = 0u; t < ed; ++t) {
                    const uint32_t idx = (t * 7919u + 13u) % K;
                    dec_orig[idx] = nullptr;
                    out_orig[idx] = rec_out.ptrs[t];
                    std::memset(out_orig[idx], 0x5Au, S);
                    lost.push_back(idx);
                }
                PGO_REQUIRE_OK(pgo_plan_decode_compat(pg.plan, S, dec_orig.data(), rec_ro.data(), out_orig.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY, ws.ptr(), ws.capacity()));
                for (uint32_t idx : lost) {
                    PGO_REQUIRE(std::memcmp(out_orig[idx], slab.ptrs[idx], S) == 0);
                }
            }
        }
    }

    // A4: PhiLCH32 65,537+16 @ 3,072 B + S=1,472 B tail (strictly disjoint from holdout
    // 65,537+16 @ 4,096 B; single scoped ~192 MiB slab reused across all live host tiers!).
    {
        const uint32_t K = 65537u, R = 16u, N = K + R;
        const size_t S_full = 3072u;
        const size_t S_tail = 1472u;

        ContiguousShardSlab slab(N, S_full);
        slab.fill_deterministic(K, UINT64_C(0xA4065537));

        ContiguousShardSlab rec_out(12u, S_full);
        std::vector<const void*> orig_ro(K);
        std::vector<void*> rec_rw(R);
        std::vector<const void*> rec_ro(R);
        for (uint32_t i = 0u; i < K; ++i) orig_ro[i] = slab.ptrs[i];
        for (uint32_t r = 0u; r < R; ++r) {
            rec_rw[r] = slab.ptrs[K + r];
            rec_ro[r] = slab.ptrs[K + r];
        }

        std::vector<const void*> dec_orig(K);
        std::vector<void*> out_orig(K, nullptr);
        WorkspaceSlab ws;

        for (CheetahCpuIsa isa : tiers) {
            const bool is_scalar = (isa == CHEETAH_ISA_SCALAR);
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_PHILCH32;
            opts.num_threads = 1u;
            opts.cpu_isa = isa;

            PlanGuard pg;
            PGO_REQUIRE_OK(pgo_plan_create(K, R, S_full, &opts, &pg.plan));
            PGO_REQUIRE(cheetah_plan_isa(pg.plan) == isa);
            const size_t need_ws = std::max(
                pgo_scratch_bytes(pg.plan, S_full, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER),
                pgo_scratch_bytes(pg.plan, S_full, CHEETAH_OP_VERIFY));
            ws.ensure(need_ws);

            // Full 4,096 B encode + verify + dual-Lagrange (ed=4) + full LCH32 (ed=12).
            PGO_REQUIRE_OK(cheetah_plan_encode(pg.plan, S_full, orig_ro.data(), rec_rw.data(),
                                               ws.ptr(), ws.capacity()));
            PGO_REQUIRE_OK(pgo_plan_verify_bool(pg.plan, S_full, orig_ro.data(), rec_ro.data(),
                                               ws.ptr(), ws.capacity()));
            slab.ptrs[K - 1u][S_full - 1u] ^= 0x80u;
            PGO_REQUIRE_OK(pgo_plan_verify_bool(pg.plan, S_full, orig_ro.data(), rec_ro.data(),
                                                ws.ptr(), ws.capacity(), false));
            slab.ptrs[K - 1u][S_full - 1u] ^= 0x80u;

            for (uint32_t ed : {uint32_t{4u}, uint32_t{12u}}) {
                if (is_scalar && ed == 12u) continue;  // Keep Scalar fast while hitting dual-Lagrange
                for (uint32_t i = 0u; i < K; ++i) {
                    dec_orig[i] = slab.ptrs[i];
                    out_orig[i] = nullptr;
                }
                std::vector<uint32_t> lost;
                for (uint32_t t = 0u; t < ed; ++t) {
                    const uint32_t idx = (t * 4999u + 17u) % K;
                    dec_orig[idx] = nullptr;
                    out_orig[idx] = rec_out.ptrs[t];
                    std::memset(out_orig[idx], 0x5Au, S_full);
                    lost.push_back(idx);
                }
                PGO_REQUIRE_OK(pgo_plan_decode_compat(pg.plan, S_full, dec_orig.data(), rec_ro.data(), out_orig.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY, ws.ptr(), ws.capacity()));
                for (uint32_t idx : lost) {
                    PGO_REQUIRE(std::memcmp(out_orig[idx], slab.ptrs[idx], S_full) == 0);
                }
            }

            // NW-7a S = 1,472 B quarter-lane tail on the exact same buffers (+0 B extra RSS).
            PGO_REQUIRE_OK(cheetah_plan_encode(pg.plan, S_tail, orig_ro.data(), rec_rw.data(),
                                               ws.ptr(), ws.capacity()));
            PGO_REQUIRE_OK(pgo_plan_verify_bool(pg.plan, S_tail, orig_ro.data(), rec_ro.data(),
                                               ws.ptr(), ws.capacity()));
            for (uint32_t i = 0u; i < K; ++i) {
                dec_orig[i] = slab.ptrs[i];
                out_orig[i] = nullptr;
            }
            const uint32_t tail_lost[3] = {0u, 32768u, K - 1u};
            for (uint32_t t = 0u; t < 3u; ++t) {
                dec_orig[tail_lost[t]] = nullptr;
                out_orig[tail_lost[t]] = rec_out.ptrs[t];
                std::memset(out_orig[tail_lost[t]], 0x3Cu, S_tail);
            }
            PGO_REQUIRE_OK(pgo_plan_decode_compat(pg.plan, S_tail, dec_orig.data(), rec_ro.data(), out_orig.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY, ws.ptr(), ws.capacity()));
            for (uint32_t t = 0u; t < 3u; ++t) {
                PGO_REQUIRE(std::memcmp(out_orig[tail_lost[t]], slab.ptrs[tail_lost[t]], S_tail) == 0);
            }
        }
        std::printf("[Driver A] A4 65,537+16 @ 3 KiB + 1,472 B done (VmRSS=%.1f MiB, VmHWM=%.1f MiB)\n",
                    static_cast<double>(read_proc_status_kib("VmRSS:")) / 1024.0,
                    static_cast<double>(read_proc_status_kib("VmHWM:")) / 1024.0);
    }

    // A4b: PhiLCH32 non-pow2 parity (65,537+15 @ 1,024 B, M=15 != T=16 => hits decode_barycentric
    // directly for ed=1..4 instead of decode_dual_lagrange; ~64 MiB scoped slab!).
    {
        const uint32_t K = 65537u, R = 15u, N = K + R;
        const size_t S = 1024u;
        ContiguousShardSlab slab(N, S);
        slab.fill_deterministic(K, UINT64_C(0xA4B65537));
        ContiguousShardSlab rec_out(4u, S);

        std::vector<const void*> orig_ro(K);
        std::vector<void*> rec_rw(R);
        std::vector<const void*> rec_ro(R);
        for (uint32_t i = 0u; i < K; ++i) orig_ro[i] = slab.ptrs[i];
        for (uint32_t r = 0u; r < R; ++r) {
            rec_rw[r] = slab.ptrs[K + r];
            rec_ro[r] = slab.ptrs[K + r];
        }
        std::vector<const void*> dec_orig(K);
        std::vector<void*> out_orig(K, nullptr);
        WorkspaceSlab ws;

        for (CheetahCpuIsa isa : tiers) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_PHILCH32;
            opts.num_threads = 1u;
            opts.cpu_isa = isa;
            PlanGuard pg;
            PGO_REQUIRE_OK(pgo_plan_create(K, R, S, &opts, &pg.plan));
            PGO_REQUIRE(cheetah_plan_isa(pg.plan) == isa);
            ws.ensure(std::max(pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER),
                               pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_VERIFY)));
            PGO_REQUIRE_OK(cheetah_plan_encode(pg.plan, S, orig_ro.data(), rec_rw.data(),
                                               ws.ptr(), ws.capacity()));
            PGO_REQUIRE_OK(pgo_plan_verify_bool(pg.plan, S, orig_ro.data(), rec_ro.data(),
                                               ws.ptr(), ws.capacity()));
            for (uint32_t ed : {uint32_t{1u}, uint32_t{4u}}) {
                for (uint32_t i = 0u; i < K; ++i) {
                    dec_orig[i] = slab.ptrs[i];
                    out_orig[i] = nullptr;
                }
                std::vector<uint32_t> lost;
                for (uint32_t t = 0u; t < ed; ++t) {
                    const uint32_t idx = (t * 6151u + 23u) % K;
                    dec_orig[idx] = nullptr;
                    out_orig[idx] = rec_out.ptrs[t];
                    std::memset(out_orig[idx], 0x5Au, S);
                    lost.push_back(idx);
                }
                PGO_REQUIRE_OK(pgo_plan_decode_compat(pg.plan, S, dec_orig.data(), rec_ro.data(), out_orig.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY, ws.ptr(), ws.capacity()));
                for (uint32_t idx : lost) {
                    PGO_REQUIRE(std::memcmp(out_orig[idx], slab.ptrs[idx], S) == 0);
                }
            }
        }
    }

    // A5: Real Gap 1/2 PhiLCH32 spillover shapes (internal allow_parent_bump=false,
    // max_capacity=131,072 => verifies Cauchy spillover & Mini-LCH spillover directly)
    // plus public 65,537+4 @ 256 B small-R PhiLCH32.
    {
        // Public small-R PhiLCH32 (65,537+4 @ 256 B).
        {
            const uint32_t K = 65537u, R = 4u, N = K + R;
            const size_t S = 256u;
            ContiguousShardSlab slab(N, S);
            slab.fill_deterministic(K, UINT64_C(0xA501));
            ContiguousShardSlab rec_out(3u, S);
            std::vector<const void*> orig_ro(K);
            std::vector<void*> rec_rw(R);
            std::vector<const void*> rec_ro(R);
            for (uint32_t i = 0u; i < K; ++i) orig_ro[i] = slab.ptrs[i];
            for (uint32_t r = 0u; r < R; ++r) {
                rec_rw[r] = slab.ptrs[K + r];
                rec_ro[r] = slab.ptrs[K + r];
            }
            std::vector<const void*> dec_orig(K);
            std::vector<void*> out_orig(K, nullptr);
            WorkspaceSlab ws;
            for (CheetahCpuIsa isa : tiers) {
                CheetahOptions opts = cheetah_options_default();
                opts.engine = CHEETAH_ENGINE_PHILCH32;
                opts.num_threads = 1u;
                opts.cpu_isa = isa;
                PlanGuard pg;
                PGO_REQUIRE_OK(pgo_plan_create(K, R, S, &opts, &pg.plan));
                PGO_REQUIRE(cheetah_plan_isa(pg.plan) == isa);
                ws.ensure(std::max(pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER),
                                   pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_VERIFY)));
                PGO_REQUIRE_OK(cheetah_plan_encode(pg.plan, S, orig_ro.data(), rec_rw.data(),
                                                   ws.ptr(), ws.capacity()));
                PGO_REQUIRE_OK(pgo_plan_verify_bool(pg.plan, S, orig_ro.data(), rec_ro.data(),
                                                   ws.ptr(), ws.capacity()));
                for (uint32_t i = 0u; i < K; ++i) {
                    dec_orig[i] = slab.ptrs[i];
                    out_orig[i] = nullptr;
                }
                const uint32_t lost[3] = {31u, 7950u, 15869u};
                for (uint32_t t = 0u; t < 3u; ++t) {
                    dec_orig[lost[t]] = nullptr;
                    out_orig[lost[t]] = rec_out.ptrs[t];
                    std::memset(out_orig[lost[t]], 0x5Au, S);
                }
                PGO_REQUIRE_OK(pgo_plan_decode_compat(pg.plan, S, dec_orig.data(), rec_ro.data(), out_orig.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY, ws.ptr(), ws.capacity()));
                for (uint32_t t = 0u; t < 3u; ++t) {
                    PGO_REQUIRE(std::memcmp(out_orig[lost[t]], slab.ptrs[lost[t]], S) == 0);
                }
            }
        }

        // True PhiLCH32 Cauchy spillover (131,067+5, spill=3<=32) & Mini-LCH spillover
        // (131,000+68, spill=56>32, d=60) via allow_parent_bump=false, max_capacity=131,072
        // (<= 34 MiB per scope!).
        struct TrueSpillCase {
            uint32_t K;
            uint32_t R;
            size_t S;
            uint32_t ed;
            PhiLCH32SpilloverMode expected_mode;
            uint64_t seed;
        };
        const TrueSpillCase spill_cases[] = {
            {131067u, 5u, 256u, 3u, PhiLCH32SpilloverMode::Cauchy, UINT64_C(0xA502)},
            {131000u, 68u, 256u, 16u, PhiLCH32SpilloverMode::MiniLCH, UINT64_C(0xA503)},
        };
        for (const auto& sc : spill_cases) {
            const uint32_t N = sc.K + sc.R;
            ContiguousShardSlab slab(N, sc.S);
            slab.fill_deterministic(sc.K, sc.seed);
            ContiguousShardSlab saved_erased(sc.ed, sc.S);

            std::vector<const uint8_t*> dptrs_u8(sc.K);
            std::vector<uint8_t*> pptrs_u8(sc.R);
            std::vector<const void*> dptrs_v(sc.K);
            std::vector<const void*> pptrs_v(sc.R);
            for (uint32_t i = 0u; i < sc.K; ++i) {
                dptrs_u8[i] = slab.ptrs[i];
                dptrs_v[i] = slab.ptrs[i];
            }
            for (uint32_t r = 0u; r < sc.R; ++r) {
                pptrs_u8[r] = slab.ptrs[sc.K + r];
                pptrs_v[r] = slab.ptrs[sc.K + r];
            }

            std::vector<uint8_t> erased_mask(N, 0u);
            std::vector<uint32_t> lost(sc.ed);
            for (uint32_t t = 0u; t < sc.ed; ++t) {
                // Include sc.K - 1u so spillover decode recovers a genuinely spilled data shard!
                lost[t] = (t + 1u == sc.ed) ? (sc.K - 1u) : ((t * 7919u + 31u) % sc.K);
                std::memcpy(saved_erased.ptrs[t], slab.ptrs[lost[t]], sc.S);
            }

            size_t executed_tiers = 0u;
            for (CheetahCpuIsa isa : tiers) {
                const r2b32::R2B32KernelTable* kt = r2b32_table_for_isa(isa);
                PGO_REQUIRE(kt != nullptr);
                Regime2BTowerLCH32 codec(
                    make_regime2b32_config(N, sc.K, 1u, 4096u),
                    kt, /*allow_parent_bump=*/false, /*max_capacity=*/131072u);
                PGO_REQUIRE(codec.has_spillover());
                PGO_REQUIRE(codec.spillover_mode() == sc.expected_mode);

                const size_t need_ws = std::max(codec.workspace_bytes(sc.S),
                                                codec.verify_workspace_bytes(sc.S));
                CodecWorkspace ws;
                ws.ensure(std::max<size_t>(64u, align64(need_ws)), false, false);
                PGO_REQUIRE(ws.data() != nullptr);

                PGO_REQUIRE(codec.encode(dptrs_u8.data(), pptrs_u8.data(), sc.S, ws, nullptr) ==
                            CodecStatus::Ok);
                bool match = false;
                PGO_REQUIRE(codec.verify_fused(dptrs_v.data(), pptrs_v.data(), sc.S, ws, match, nullptr) ==
                            CodecStatus::Ok);
                PGO_REQUIRE(match);

                // Flip 1 bit -> verify_fused detects mismatch, then restore.
                slab.ptrs[sc.K - 1u][sc.S - 1u] ^= 0x20u;
                match = true;
                PGO_REQUIRE(codec.verify_fused(dptrs_v.data(), pptrs_v.data(), sc.S, ws, match, nullptr) ==
                            CodecStatus::Ok);
                PGO_REQUIRE(!match);
                slab.ptrs[sc.K - 1u][sc.S - 1u] ^= 0x20u;

                // Erase `sc.ed` data shards in-place (including spilled sc.K - 1) and recover!
                std::fill(erased_mask.begin(), erased_mask.end(), uint8_t{0u});
                for (uint32_t t = 0u; t < sc.ed; ++t) {
                    erased_mask[lost[t]] = 1u;
                    std::memset(slab.ptrs[lost[t]], 0x5Au, sc.S);
                }
                PGO_REQUIRE(codec.decode(slab.ptrs.data(), erased_mask.data(), sc.S, ws,
                                         nullptr, DecodeMode::RecoverAllErased) == CodecStatus::Ok);
                for (uint32_t t = 0u; t < sc.ed; ++t) {
                    PGO_REQUIRE(std::memcmp(slab.ptrs[lost[t]], saved_erased.ptrs[t], sc.S) == 0);
                }
                ++executed_tiers;
            }
            PGO_REQUIRE(executed_tiers == tiers.size());
        }
    }

    // A6: High-R Shard-EC corpus (4,096+1,024 @ 1,024 B & 65,537+1,000 @ 1,024 B e=500 NW-6;
    // disjoint from holdout 65,537+1,000 @ 4,096 B!).
    {
        for (CheetahCpuIsa isa : tiers) {
            const bool is_scalar = (isa == CHEETAH_ISA_SCALAR);
            exercise_public_shape(CHEETAH_ENGINE_PHILCH16, isa, 1u, 4096u, 1024u, 1024u, 1u,
                                  {2u, 64u}, is_scalar ? std::vector<uint32_t>{1u} : std::vector<uint32_t>{1u, 128u},
                                  !is_scalar, !is_scalar,
                                  UINT64_C(0xA601) ^ static_cast<uint64_t>(isa));
        }
    }
    {
        // 65,537+1,000 @ 1,024 B (~65 MiB payload slab; e=1 and e=500 NW-6 transposed repair!).
        const uint32_t K = 65537u, R = 1000u, N = K + R;
        const size_t S = 1024u;
        ContiguousShardSlab slab(N, S);
        slab.fill_deterministic(K, UINT64_C(0xA6065537));

        std::vector<const void*> orig_ro(K);
        std::vector<void*> rec_rw(R);
        std::vector<const void*> rec_ro(R);
        std::vector<void*> orig_rw(K);
        for (uint32_t i = 0u; i < K; ++i) {
            orig_ro[i] = slab.ptrs[i];
            orig_rw[i] = slab.ptrs[i];
        }
        for (uint32_t r = 0u; r < R; ++r) {
            rec_rw[r] = slab.ptrs[K + r];
            rec_ro[r] = slab.ptrs[K + r];
        }

        // Encode canonical parity once with host-fastest ISA.
        {
            CheetahOptions enc_opts = cheetah_options_default();
            enc_opts.engine = CHEETAH_ENGINE_PHILCH32;
            enc_opts.num_threads = 1u;
            enc_opts.cpu_isa = cheetah_detected_isa();
            PlanGuard pg;
            PGO_REQUIRE_OK(pgo_plan_create(K, R, S, &enc_opts, &pg.plan));
            WorkspaceSlab ews;
            ews.ensure(pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER));
            PGO_REQUIRE_OK(cheetah_plan_encode(pg.plan, S, orig_ro.data(), rec_rw.data(),
                                               ews.ptr(), ews.capacity()));
        }

        WorkspaceSlab ws;
        std::vector<uint32_t> loc_buf(R, 0u);
        ContiguousShardSlab saved_shards(500u, S);

        for (CheetahCpuIsa isa : tiers) {
            const bool is_scalar = (isa == CHEETAH_ISA_SCALAR);
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_PHILCH32;
            opts.num_threads = 1u;
            opts.cpu_isa = isa;
            PlanGuard pg;
            PGO_REQUIRE_OK(pgo_plan_create(K, R, S, &opts, &pg.plan));
            PGO_REQUIRE(cheetah_plan_isa(pg.plan) == isa);
            const size_t need_ws = std::max(
                pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_VERIFY),
                pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT));
            ws.ensure(need_ws);

            // Intact verify + 1e locate/correct (full-shard verification).
            PGO_REQUIRE_OK(pgo_plan_verify_bool(pg.plan, S, orig_ro.data(), rec_ro.data(),
                                               ws.ptr(), ws.capacity()));
            const uint32_t e1_idx = 12345u;
            std::memcpy(saved_shards.ptrs[0], slab.ptrs[e1_idx], S);
            slab.ptrs[e1_idx][77u] ^= 0xA3u;
            CheetahErrorReport rep{};
                        rep.max_locations = static_cast<uint32_t>(loc_buf.size());
            rep.error_indices = loc_buf.data();
            PGO_REQUIRE_OK(pgo_plan_correct_compat(
                pg.plan, S, orig_rw.data(), rec_rw.data(),
                nullptr, nullptr, CHEETAH_CORRECT_DATA_ONLY, &rep, ws.ptr(), ws.capacity()));
            PGO_REQUIRE(rep.num_errors == 1u && loc_buf[0] == e1_idx);
            PGO_REQUIRE(std::memcmp(slab.ptrs[e1_idx], saved_shards.ptrs[0], S) == 0);

            // Full e=500 NW-6 transposed Shard-EC on SIMD tiers (e=8 on Scalar; full-shard verify).
            const uint32_t e_multi = is_scalar ? 8u : 500u;
            std::vector<uint32_t> cidx(e_multi);
            for (uint32_t t = 0u; t < e_multi; ++t) {
                const uint32_t idx = t * 131u + 5u;  // Strictly inside [0, K)
                cidx[t] = idx;
                std::memcpy(saved_shards.ptrs[t], slab.ptrs[idx], S);
                slab.ptrs[idx][(t * 17u) % S] ^= static_cast<uint8_t>(0x19u + (t & 0x3Fu));
            }
            rep.num_errors = 0u;
            rep.num_erasures = 0u;
            rep.flags_out = 0u;
            PGO_REQUIRE_OK(pgo_plan_correct_compat(
                pg.plan, S, orig_rw.data(), rec_rw.data(),
                nullptr, nullptr, CHEETAH_CORRECT_DATA_ONLY, &rep, ws.ptr(), ws.capacity()));
            PGO_REQUIRE(rep.num_errors == e_multi);
            for (uint32_t t = 0u; t < e_multi; ++t) {
                PGO_REQUIRE(loc_buf[t] == cidx[t]);
                PGO_REQUIRE(std::memcmp(slab.ptrs[cidx[t]], saved_shards.ptrs[t], S) == 0);
            }
        }
        std::printf("[Driver A] A6 65,537+1,000 @ 1 KiB (1e + e=500) done (VmRSS=%.1f MiB, VmHWM=%.1f MiB)\n",
                    static_cast<double>(read_proc_status_kib("VmRSS:")) / 1024.0,
                    static_cast<double>(read_proc_status_kib("VmHWM:")) / 1024.0);
    }

    std::printf("[Driver A] Complete (checks=%zu, VmRSS=%.1f MiB, VmHWM=%.1f MiB)\n",
                g_checks_passed,
                static_cast<double>(read_proc_status_kib("VmRSS:")) / 1024.0,
                static_cast<double>(read_proc_status_kib("VmHWM:")) / 1024.0);
}

// ============================================================================
// Driver B (MT 8T/16T, <= 128 MiB RSS) across all live host tiers
// ============================================================================

void run_driver_b(const std::vector<CheetahCpuIsa>& tiers, uint32_t requested_threads) {
    const uint32_t mt_8 = (requested_threads > 0u) ? std::min<uint32_t>(requested_threads, 8u) : 8u;
    const uint32_t mt_16 = (requested_threads > 0u) ? requested_threads : 16u;
    std::printf("[Driver B] Starting MT corpus (mt_8=%u, mt_16=%u, %zu tiers, RSS budget <= 128 MiB)\n",
                mt_8, mt_16, tiers.size());

    // B1: 65,537+16 @ 1,024 B (8T MT, ~64 MiB payload slab, munmap'd before B2/B3!).
    {
        const uint32_t K = 65537u, R = 16u, N = K + R;
        const size_t S = 1024u;
        ContiguousShardSlab slab(N, S);
        slab.fill_deterministic(K, UINT64_C(0xB1065537));
        ContiguousShardSlab rec_out(12u, S);

        std::vector<const void*> orig_ro(K);
        std::vector<void*> rec_rw(R);
        std::vector<const void*> rec_ro(R);
        for (uint32_t i = 0u; i < K; ++i) orig_ro[i] = slab.ptrs[i];
        for (uint32_t r = 0u; r < R; ++r) {
            rec_rw[r] = slab.ptrs[K + r];
            rec_ro[r] = slab.ptrs[K + r];
        }
        std::vector<const void*> dec_orig(K);
        std::vector<void*> out_orig(K, nullptr);
        WorkspaceSlab ws;

        for (CheetahCpuIsa isa : tiers) {
            const bool is_scalar = (isa == CHEETAH_ISA_SCALAR);
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_PHILCH32;
            opts.num_threads = mt_8;
            opts.cpu_isa = isa;

            PlanGuard pg;
            PGO_REQUIRE_OK(pgo_plan_create(K, R, S, &opts, &pg.plan));
            PGO_REQUIRE(cheetah_plan_isa(pg.plan) == isa);
            const size_t need_ws = std::max(
                pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER),
                pgo_scratch_bytes(pg.plan, S, CHEETAH_OP_VERIFY));
            ws.ensure(need_ws);

            PGO_REQUIRE_OK(cheetah_plan_encode(pg.plan, S, orig_ro.data(), rec_rw.data(),
                                               ws.ptr(), ws.capacity()));
            PGO_REQUIRE_OK(pgo_plan_verify_bool(pg.plan, S, orig_ro.data(), rec_ro.data(),
                                               ws.ptr(), ws.capacity()));

            const uint32_t ed = is_scalar ? 4u : 12u;
            for (uint32_t i = 0u; i < K; ++i) {
                dec_orig[i] = slab.ptrs[i];
                out_orig[i] = nullptr;
            }
            std::vector<uint32_t> lost;
            for (uint32_t t = 0u; t < ed; ++t) {
                const uint32_t idx = (t * 4993u + 11u) % K;
                dec_orig[idx] = nullptr;
                out_orig[idx] = rec_out.ptrs[t];
                std::memset(out_orig[idx], 0x5Au, S);
                lost.push_back(idx);
            }
            PGO_REQUIRE_OK(pgo_plan_decode_compat(pg.plan, S, dec_orig.data(), rec_ro.data(), out_orig.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY, ws.ptr(), ws.capacity()));
            for (uint32_t idx : lost) {
                PGO_REQUIRE(std::memcmp(out_orig[idx], slab.ptrs[idx], S) == 0);
            }
        }
        std::printf("[Driver B] B1 65,537+16 @ 1 KiB (%uT) done (VmRSS=%.1f MiB, VmHWM=%.1f MiB)\n",
                    mt_8,
                    static_cast<double>(read_proc_status_kib("VmRSS:")) / 1024.0,
                    static_cast<double>(read_proc_status_kib("VmHWM:")) / 1024.0);
    }

    // B2: Dedicated internal C-3b private-reduction helper on K=4,096, M=64, S=64 B
    // (16 workers + 8 workers) with separate, bounds-checked 262,144 B (256 KiB =
    // 16,384 B prefix + 15 * 16,384 B pairs, < 8 MiB total RSS) scratch buffer across
    // ALL live host tiers!
    {
        const uint32_t K = 4096u, M = 64u, N = K + M;
        const size_t S = 64u;
        const size_t kDriverBScratchBytes = 262144u;  // 16,384 B prefix + 15 * 16,384 B pairs

        ContiguousShardSlab ref_slab(N, S);
        ref_slab.fill_deterministic(K, UINT64_C(0xB2C3B4096));
        ContiguousShardSlab out_slab(M, S);
        AlignedBuffer priv_scratch = allocate_aligned_buffer(
            kDriverBScratchBytes, /*use_hugepage=*/false, /*populate=*/false);
        PGO_REQUIRE(priv_scratch.ptr != nullptr);

        std::vector<const uint8_t*> dptrs(K);
        std::vector<uint8_t*> ref_pptrs(M);
        std::vector<uint8_t*> out_pptrs(M);
        for (uint32_t j = 0u; j < K; ++j) dptrs[j] = ref_slab.ptrs[j];
        for (uint32_t r = 0u; r < M; ++r) {
            ref_pptrs[r] = ref_slab.ptrs[K + r];
            out_pptrs[r] = out_slab.ptrs[r];
        }

        // Single-threaded reference parity via Scalar R2B32 kernel table.
        {
            const r2b32::R2B32KernelTable* ref_kt = portable::get_portable_kernels_scalar().r2b32;
            PGO_REQUIRE(ref_kt != nullptr);
            Regime2BTowerLCH32 ref_codec(make_regime2b32_config(N, K, 1u, 4096u), ref_kt);
            const size_t rws_bytes = ref_codec.workspace_bytes(S);
            CodecWorkspace rws;
            rws.ensure(std::max<size_t>(64u, align64(rws_bytes)), false, false);
            PGO_REQUIRE(rws.data() != nullptr);
            PGO_REQUIRE(ref_codec.encode(dptrs.data(), ref_pptrs.data(), S, rws, nullptr) ==
                        CodecStatus::Ok);
        }

        // Pin worker pool strictly inside the caller's CPU affinity mask.
        const HardwareTopology eff_topo = discover_topology();
        std::vector<int> base_cpus = eff_topo.select_cpus(
            std::max<int>(1, eff_topo.num_logical_cpus), PinningPolicy::PhysicalPackedByCcd);
        PGO_REQUIRE(!base_cpus.empty());

        const uint32_t worker_counts[2] = {mt_8, mt_16};
        std::string active_ranks;
        for (uint32_t wi = 0u; wi < 2u; ++wi) {
            const uint32_t W = worker_counts[wi];
            if (W < 2u) continue;
            if (wi == 1u && W == worker_counts[0]) continue;
            const uint32_t eff_ranks = std::min<uint32_t>(W, 16u);
            if (!active_ranks.empty()) active_ranks += "/";
            active_ranks += std::to_string(eff_ranks) + "T";
            std::vector<int> w_cpus(W);
            for (uint32_t i = 0u; i < W; ++i) {
                w_cpus[i] = base_cpus[i % base_cpus.size()];
            }
            PinnedThreadPool w_pool(w_cpus, &eff_topo, /*pin_caller_thread=*/false);
#if defined(__linux__)
            PGO_REQUIRE(w_pool.pinning_ok());
#endif

            for (CheetahCpuIsa isa : tiers) {
                const r2b32::R2B32KernelTable* kt = r2b32_table_for_isa(isa);
                PGO_REQUIRE(kt != nullptr);
                Regime2BTowerLCH32 codec(make_regime2b32_config(N, K, W, 4096u), kt);
                const size_t ws_bytes = codec.workspace_bytes(S);
                CodecWorkspace ws;
                ws.ensure(std::max<size_t>(64u, align64(ws_bytes)), false, false);
                PGO_REQUIRE(ws.data() != nullptr);

                const uint32_t reps = (isa == CHEETAH_ISA_SCALAR) ? 2u : 6u;
                for (uint32_t rep = 0u; rep < reps; ++rep) {
                    for (uint32_t r = 0u; r < M; ++r) std::memset(out_pptrs[r], 0xA5u, S);
                    const CodecStatus st = codec.encode_private_reduce_with_scratch(
                        dptrs.data(), out_pptrs.data(), S, ws,
                        priv_scratch.ptr, kDriverBScratchBytes, &w_pool);
                    PGO_REQUIRE(st == CodecStatus::Ok);
                    for (uint32_t r = 0u; r < M; ++r) {
                        PGO_REQUIRE(std::memcmp(out_pptrs[r], ref_pptrs[r], S) == 0);
                    }
                }
            }
        }
        if (active_ranks.empty()) active_ranks = "skipped(threads<2)";
        std::printf("[Driver B] B2 C-3b private-reduce 4,096+64 @ 64 B (%s, 256 KiB scratch) done "
                    "(VmRSS=%.1f MiB, VmHWM=%.1f MiB)\n",
                    active_ranks.c_str(),
                    static_cast<double>(read_proc_status_kib("VmRSS:")) / 1024.0,
                    static_cast<double>(read_proc_status_kib("VmHWM:")) / 1024.0);
    }

    // B3: 14+4 / 80+16 / 256+32 @ 64 KiB MT + AUTO stack-slab Regime1 + 128+32 @ 4 KiB Shard-EC
    // (100% strictly disjoint from all Microscope holdout shapes!).
    for (CheetahCpuIsa isa : tiers) {
        const bool is_scalar = (isa == CHEETAH_ISA_SCALAR);
        const uint32_t reps = is_scalar ? 1u : 2u;
        const uint64_t isa_salt = static_cast<uint64_t>(isa) * UINT64_C(0x20003);

        exercise_public_shape(CHEETAH_ENGINE_DIRECT, isa, mt_8, 14u, 4u, 65536u, reps,
                              {1u, 4u}, {1u, 2u}, true, false, UINT64_C(0xB301) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_GF256_LCH, isa, mt_8, 80u, 16u, 65536u, reps,
                              {4u, 16u}, {1u, 4u}, true, false, UINT64_C(0xB302) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_PHILCH16, isa, mt_8, 256u, 32u, 65536u, 1u,
                              {4u, 16u, 32u}, {1u, 8u}, false, false, UINT64_C(0xB303) ^ isa_salt);
        // AUTO thread-selection & L1D stack-slab MT paths (strictly disjoint from holdouts).
        exercise_public_shape(CHEETAH_ENGINE_GF256_LCH, isa, 0u, 48u, 16u, 2048u, reps,
                              {4u, 16u}, {}, false, false, UINT64_C(0xB304) ^ isa_salt);
        exercise_public_shape(CHEETAH_ENGINE_GF256_LCH, isa, 0u, 80u, 32u, 2048u, 1u,
                              {8u, 32u}, {}, false, false, UINT64_C(0xB305) ^ isa_salt);

        if (!is_scalar && mt_16 != mt_8) {
            exercise_public_shape(CHEETAH_ENGINE_DIRECT, isa, mt_16, 14u, 4u, 65536u, 1u,
                                  {2u, 4u}, {1u}, false, false, UINT64_C(0xB311) ^ isa_salt);
            exercise_public_shape(CHEETAH_ENGINE_GF256_LCH, isa, mt_16, 80u, 16u, 65536u, 1u,
                                  {4u, 16u}, {1u}, false, false, UINT64_C(0xB312) ^ isa_salt);
            exercise_public_shape(CHEETAH_ENGINE_PHILCH16, isa, mt_16, 256u, 32u, 65536u, 1u,
                                  {4u, 16u}, {1u}, false, false, UINT64_C(0xB313) ^ isa_salt);
            // 128+32 @ 4 KiB 16T Shard-EC (disjoint from 192+64@4096 holdout).
            exercise_public_shape(CHEETAH_ENGINE_AUTO, isa, mt_16, 128u, 32u, 4096u, 1u,
                                  {4u}, {1u, 8u}, true, false, UINT64_C(0xB314) ^ isa_salt);
        }
    }

    std::printf("[Driver B] Complete (checks=%zu, VmRSS=%.1f MiB, VmHWM=%.1f MiB)\n",
                g_checks_passed,
                static_cast<double>(read_proc_status_kib("VmRSS:")) / 1024.0,
                static_cast<double>(read_proc_status_kib("VmHWM:")) / 1024.0);
}

void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s [options]\n"
        "  --driver a|b|all       Select training driver (default: all)\n"
        "                           a   : 1T multi-ISA corpus (<= 512 MiB RSS)\n"
        "                           b   : MT 8T/16T + C-3b 256 KiB scratch (<= 128 MiB RSS)\n"
        "                           all : run Driver B (checked <= 128 MiB) then Driver A\n"
        "                                 (checked <= 512 MiB)\n"
        "  --tiers all|auto|<csv> ISA tiers to exercise (default: all live host tiers)\n"
        "  --threads <N>          Override Driver B worker thread count (default: 8/16)\n"
        "  --verify-rss           Enforce Linux VmHWM budget (default: on outside sanitizers)\n"
        "  --no-verify-rss        Report VmHWM without failing on RSS cap\n"
        "  -h, --help             Show this help message\n",
        argv0);
}

bool check_rss_budget(const char* label, uint64_t cap_kib, bool verify_rss, uint64_t& out_hwm_kib) noexcept {
    out_hwm_kib = read_proc_status_kib("VmHWM:");
    if (!verify_rss) return true;
#if defined(__linux__)
    if (out_hwm_kib == 0ull) {
        std::fprintf(stderr,
                     "pgo_train_cheetah: RSS CHECK FAILED (%s): unable to read VmHWM from /proc/self/status\n",
                     label);
        return false;
    }
    if (out_hwm_kib > cap_kib) {
        std::fprintf(stderr,
                     "pgo_train_cheetah: RSS BUDGET EXCEEDED (%s): VmHWM=%llu KiB (%.2f MiB) > cap=%llu KiB (%.0f MiB)\n",
                     label,
                     static_cast<unsigned long long>(out_hwm_kib),
                     static_cast<double>(out_hwm_kib) / 1024.0,
                     static_cast<unsigned long long>(cap_kib),
                     static_cast<double>(cap_kib) / 1024.0);
        return false;
    }
#else
    (void)label;
    (void)cap_kib;
#endif
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string driver = "all";
    std::string tier_spec = "all";
    uint32_t requested_threads = 0u;
    bool verify_rss = (CHEETAH_PGO_UNDER_SANITIZER == 0);

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--driver") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "pgo_train_cheetah: --driver requires a|b|all\n");
                return 2;
            }
            driver = to_lower_ascii(argv[++i]);
            if (driver != "a" && driver != "b" && driver != "all") {
                std::fprintf(stderr, "pgo_train_cheetah: invalid --driver '%s' (expected a|b|all)\n",
                             driver.c_str());
                return 2;
            }
        } else if (arg == "--tiers") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "pgo_train_cheetah: --tiers requires all|auto|<csv>\n");
                return 2;
            }
            tier_spec = argv[++i];
        } else if (arg == "--threads") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "pgo_train_cheetah: --threads requires positive integer\n");
                return 2;
            }
            const char* raw = argv[++i];
            const size_t len = std::strlen(raw);
            uint32_t v = 0u;
            const auto [ptr, ec] = std::from_chars(raw, raw + len, v);
            if (ec != std::errc{} || ptr != raw + len || v == 0u || v > 128u) {
                std::fprintf(stderr, "pgo_train_cheetah: invalid --threads value '%s' (expected 1..128)\n", raw);
                return 2;
            }
            requested_threads = v;
        } else if (arg == "--verify-rss") {
            verify_rss = true;
        } else if (arg == "--no-verify-rss") {
            verify_rss = false;
        } else {
            std::fprintf(stderr, "pgo_train_cheetah: unknown option '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    const std::vector<CheetahCpuIsa> tiers = discover_live_tiers(tier_spec);

    std::printf("pgo_train_cheetah: driver=%s detected_isa=%s live_tiers=[",
                driver.c_str(), cheetah_isa_name(cheetah_detected_isa()));
    for (size_t i = 0u; i < tiers.size(); ++i) {
        std::printf("%s%s", (i > 0u) ? "," : "", cheetah_isa_name(tiers[i]));
    }
    std::printf("] verify_rss=%s\n", verify_rss ? "on" : "off");

    // In --driver all, run Driver B BEFORE Driver A so Driver B's tighter <= 128 MiB
    // VmHWM cap is strictly verified prior to Driver A's <= 512 MiB allocations.
    uint64_t hwm_kib = 0ull;
    if (driver == "b" || driver == "all") {
        run_driver_b(tiers, requested_threads);
        if (!check_rss_budget("Driver B", kDriverBRssCapKiB, verify_rss, hwm_kib)) {
            return 1;
        }
    }
    if (driver == "a" || driver == "all") {
        run_driver_a(tiers);
        if (!check_rss_budget("Driver A", kDriverARssCapKiB, verify_rss, hwm_kib)) {
            return 1;
        }
    }

    const uint64_t cap_kib = (driver == "b") ? kDriverBRssCapKiB : kDriverARssCapKiB;
    std::printf("pgo_train_cheetah: PASS checks=%zu VmHWM=%.2f MiB (budget <= %.0f MiB)\n",
                g_checks_passed,
                static_cast<double>(hwm_kib) / 1024.0,
                static_cast<double>(cap_kib) / 1024.0);
    return 0;
}
