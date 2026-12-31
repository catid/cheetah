// Cheetah Phase 3 Track 5 Regression & Verification Suite (test_ec_candidate.cpp)
//
// Covers all Track-5 deliverables:
//   - T5.7: CHEETAH_ISA_AVX512 (= 7) kernel dispatch & fallback + cross-ISA parity
//   - T5.4 (XFER-06): Fused num_cols == 2 project_dot_gf16 (planar & interleaved) &
//                     project_dot_gf32 differential tests vs Scalar (incl. 64B tail & 4096B wrap)
//   - T5.3 (ALGO-06): Deterministic e=1, s=0, R>=3 Cauchy syndrome ratio fast-path & lazy
//                     projection deferral across GF8 / GF16 / GF32 and ALL generator families
//                     (Direct, RAID-5/6, HighRate/LowRate No-Spillover, Cauchy & MiniLCH Spillover)
//   - T5.1 (BUG-17): Strict all-or-nothing Mode-2 multi-tile atomicity (split-tile errors,
//                    uncorrectable 2e+s>R zero-mutation guarantee, whitebox FaultInjectCodec
//                    preflight refusal, Pass-2 error return & noexcept Pass-2 commit contract)
//   - T5.2 (XFER-11): Footprint-aware thread cap determinism (1T == 4T == 8T) & TSan stress
//   - --bench mode: Pinned #987 A/B microbenchmarks for XFER-11, ALGO-06, and XFER-06

#include "cheetah.h"
#include "cheetah.hpp"
#include "core/codec_api.hpp"
#include "core/cpu_caps.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "core/regime0_direct.hpp"
#include "core/regime1_gf256_lch.hpp"
#include "core/regime2b_tower_lch.hpp"
#include "core/topology.hpp"
#include "portable/portable_factory.hpp"
#include "portable/portable_kernels.hpp"
#include "regime2b/r2b32_kernel_table.hpp"
#include "regime2b/regime2b_tower_lch32.hpp"
#include "shard_ec/shard_ec.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

using namespace cheetah_core;
using namespace cheetah_core::shard_ec;

// Local test flag & adapter mapping 10-arg whitebox test harness calls to CHEETAH_2.0 execute_plan_correct
constexpr uint32_t CHEETAH_CORRECT_LOCATE_ONLY = 0x80000000u;

inline CheetahResult execute_plan_correct(const cheetah_core::IErasureCodec* codec,
                                          uint32_t K,
                                          uint32_t R,
                                          CheetahEngine resolved_engine,
                                          CheetahCpuIsa resolved_isa,
                                          size_t buffer_bytes,
                                          void* const* original_data,
                                          void* const* recovery_data,
                                          void* const* recovered_original,
                                          void* const* recovered_recovery,
                                          uint32_t correct_flags,
                                          CheetahErrorReport* out_report,
                                          void* workspace,
                                          size_t workspace_bytes,
                                          cheetah_core::PinnedThreadPool* pool) noexcept {
    const bool locate_only = (correct_flags & CHEETAH_CORRECT_LOCATE_ONLY) != 0u;
    const uint32_t clean_flags = correct_flags & ~CHEETAH_CORRECT_LOCATE_ONLY;
    const uint32_t N = K + R;
    std::vector<void*> shards(N, nullptr);
    std::vector<uint8_t> erased(N, 0u);
    bool any_erased = false;
    for (uint32_t i = 0u; i < K; ++i) {
        if (original_data && original_data[i] != nullptr) {
            shards[i] = original_data[i];
        } else {
            erased[i] = 1u;
            any_erased = true;
            shards[i] = (!locate_only && recovered_original) ? recovered_original[i] : nullptr;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (recovery_data && recovery_data[r] != nullptr) {
            shards[K + r] = recovery_data[r];
        } else {
            erased[K + r] = 1u;
            any_erased = true;
            shards[K + r] = (!locate_only && ((clean_flags & CHEETAH_CORRECT_ALL) != 0u) && recovered_recovery)
                                ? recovered_recovery[r]
                                : nullptr;
        }
    }
    return cheetah_core::shard_ec::execute_plan_correct(
        codec, K, R, resolved_engine, resolved_isa, buffer_bytes,
        shards.data(), any_erased ? erased.data() : nullptr,
        locate_only, clean_flags, out_report, workspace, workspace_bytes, pool);
}


std::atomic<uint64_t> g_checks{0};

#define CHECK(cond)                                                                          \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "EC CANDIDATE CHECK FAILED at %s:%d: %s\n",                 \
                         __FILE__, __LINE__, #cond);                                         \
            std::abort();                                                                    \
        }                                                                                    \
        g_checks.fetch_add(1u, std::memory_order_relaxed);                                   \
    } while (0)

bool under_sanitizer() noexcept {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
# if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
    return true;
# else
    return false;
# endif
#else
    return false;
#endif
}

inline uint64_t splitmix64_next(uint64_t& x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

void fill_random_bytes(uint8_t* dst, size_t len, uint64_t seed) noexcept {
    uint64_t st = seed;
    size_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = splitmix64_next(st);
        std::memcpy(dst + i, &v, 8u);
        i += 8u;
    }
    if (i < len) {
        const uint64_t v = splitmix64_next(st);
        std::memcpy(dst + i, &v, len - i);
    }
}

bool all_bytes_eq(const uint8_t* ptr, size_t len, uint8_t val) noexcept {
    for (size_t i = 0u; i < len; ++i) {
        if (ptr[i] != val) return false;
    }
    return true;
}

void xor_pattern_bytes(uint8_t* dst, size_t off, size_t len, uint64_t seed) noexcept {
    uint64_t st = seed;
    for (size_t i = 0u; i < len; ++i) {
        uint8_t b = static_cast<uint8_t>(splitmix64_next(st) & 0xFFu);
        if (b == 0u) b = 0x5Au;
        dst[off + i] ^= b;
    }
}

bool host_supports_isa(CheetahCpuIsa isa) noexcept {
    if (isa == CHEETAH_ISA_SCALAR) {
        return true;
    }
    CheetahOptions opts = cheetah_options_default();
    opts.cpu_isa = isa;
    opts.num_threads = 1u;
    CheetahPlan* plan = nullptr;
    const CheetahResult rc = cheetah_plan_create(4u, 2u, &opts, &plan);
    if (rc == CHEETAH_PLATFORM_UNSUPPORTED) {
        CHECK(plan == nullptr);
        return false;
    }
    CHECK(rc == CHEETAH_SUCCESS);
    CHECK(plan != nullptr);
    CHECK(cheetah_plan_isa(plan) == isa);
    cheetah_plan_destroy(plan);
    return true;
}

const ShardECKernelTable* expected_shard_ec_table_for_isa(CheetahCpuIsa isa) noexcept {
    switch (isa) {
        case CHEETAH_ISA_SCALAR:
            return &get_shard_ec_kernels_scalar();
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        case CHEETAH_ISA_SSSE3:
            return &get_shard_ec_kernels_ssse3();
        case CHEETAH_ISA_AVX2:
            return &get_shard_ec_kernels_avx2();
        case CHEETAH_ISA_AVX2_GFNI:
            return &get_shard_ec_kernels_gfni();
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
        case CHEETAH_ISA_AVX512:
            return &get_shard_ec_kernels_avx512();
# endif
# if defined(CHEETAH_HAS_AVX512_GFNI)
        case CHEETAH_ISA_AVX512_GFNI:
            return &get_shard_ec_kernels_avx512_gfni();
# endif
#endif
#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON:
# if defined(CHEETAH_HAS_ARM64_PMULL) && (defined(__aarch64__) || defined(_M_ARM64))
            if (cheetah_internal::arm64_has_pmull()) {
                return &get_shard_ec_kernels_neon_pmull();
            }
# endif
            return &get_shard_ec_kernels_neon_armv80();
# if defined(CHEETAH_HAS_ARM64_SHA3) && (defined(__aarch64__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON_SHA3:
            return &get_shard_ec_kernels_neon_sha3();
# endif
# if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
        case CHEETAH_ISA_SVE2:
            return &get_shard_ec_kernels_sve2();
# endif
#endif
        default:
            return nullptr;
    }
}

CheetahCpuIsa detect_best_host_isa() noexcept {
    return cheetah_detected_isa();
}

const r2b32::R2B32KernelTable* best_r2b32_kernels(CheetahCpuIsa isa) noexcept {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
# if defined(CHEETAH_HAS_AVX512_GFNI)
    if (isa == CHEETAH_ISA_AVX512_GFNI) return &r2b32::r2b32_kernels_avx512_gfni();
# endif
    if (isa == CHEETAH_ISA_AVX2_GFNI) return &r2b32::r2b32_kernels_avx2_gfni();
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
    if (isa == CHEETAH_ISA_AVX512) return portable::get_portable_kernels_avx512().r2b32;
# endif
    if (isa == CHEETAH_ISA_AVX2) return portable::get_portable_kernels_avx2().r2b32;
    if (isa == CHEETAH_ISA_SSSE3) return portable::get_portable_kernels_ssse3().r2b32;
#endif
#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
    if (isa == CHEETAH_ISA_NEON || isa == CHEETAH_ISA_NEON_SHA3 || isa == CHEETAH_ISA_SVE2) {
        if (const auto* pkt = portable::get_portable_kernels_for_isa(isa)) {
            return pkt->r2b32;
        }
    }
#endif
    (void)isa;
    return portable::get_portable_kernels_scalar().r2b32;
}

std::unique_ptr<IErasureCodec> make_codec_for_family(ShardECFamily fam,
                                                     uint32_t K,
                                                     uint32_t R,
                                                     bool planar_altmap,
                                                     CheetahCpuIsa isa) {
    const uint32_t N = K + R;
    [[maybe_unused]] const bool use_gfni =
        (isa == CHEETAH_ISA_AVX2_GFNI || isa == CHEETAH_ISA_AVX512_GFNI);
    const CheetahCpuIsa port_isa =
        (isa == CHEETAH_ISA_AVX2_GFNI || isa == CHEETAH_ISA_AVX512_GFNI)
            ? (host_supports_isa(CHEETAH_ISA_AVX2) ? CHEETAH_ISA_AVX2 : CHEETAH_ISA_SCALAR)
            : isa;

    switch (fam) {
        case ShardECFamily::DirectGF8: {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
# if defined(CHEETAH_HAS_AVX512_GFNI)
            if (isa == CHEETAH_ISA_AVX512_GFNI) {
                return make_regime0_direct_gf256_avx512(N, K);
            }
# endif
            if (use_gfni) {
                return std::make_unique<Regime0DirectGF256>(N, K);
            }
#endif
            ScheduleConfig sc{};
            sc.family = CodecFamily::Regime0_AffineGFNI;
            sc.N = N;
            sc.K = K;
            sc.M = R;
            sc.symbol_bits = 8u;
            sc.use_planar_layout = false;
            return portable::make_portable_codec(sc, port_isa);
        }
        case ShardECFamily::DirectGF16: {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
# if defined(CHEETAH_HAS_AVX512_GFNI)
            if (isa == CHEETAH_ISA_AVX512_GFNI) {
                return make_regime0_direct_gf65536_avx512(N, K, kDefaultTowerAlpha, planar_altmap);
            }
# endif
            if (use_gfni) {
                return std::make_unique<Regime0DirectGF65536>(N, K, kDefaultTowerAlpha, planar_altmap);
            }
#endif
            ScheduleConfig sc{};
            sc.family = CodecFamily::Regime0_AffineGFNI;
            sc.N = N;
            sc.K = K;
            sc.M = R;
            sc.symbol_bits = 16u;
            sc.basis.tower_alpha = kDefaultTowerAlpha;
            sc.use_planar_layout = planar_altmap;
            return portable::make_portable_codec(sc, port_isa);
        }
        case ShardECFamily::Regime1GF8LCH: {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
            ScheduleConfig sc = make_default_regime1_config(N, K);
# if defined(CHEETAH_HAS_AVX512_GFNI)
            if (isa == CHEETAH_ISA_AVX512_GFNI) {
                return make_regime1_codec_avx512(sc);
            }
# endif
            if (use_gfni) {
                return std::make_unique<Regime1GF256LCH>(sc);
            }
#else
            ScheduleConfig sc{};
            sc.family = CodecFamily::Regime1_LCH_GF256;
            sc.N = N;
            sc.K = K;
            sc.M = R;
            sc.symbol_bits = 8u;
            sc.chunk_bytes = 4096u;
            sc.num_threads = 1u;
#endif
            return portable::make_portable_codec(sc, port_isa);
        }
        case ShardECFamily::PhiLCH16: {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
            ScheduleConfig sc = make_default_regime2b_config(N, K, kDefaultTowerAlpha, planar_altmap);
# if defined(CHEETAH_HAS_AVX512_GFNI)
            if (isa == CHEETAH_ISA_AVX512_GFNI) {
                return make_regime2b_codec_avx512(sc);
            }
# endif
            if (use_gfni) {
                return std::make_unique<Regime2BTowerLCH>(sc);
            }
#else
            ScheduleConfig sc{};
            sc.family = CodecFamily::Regime2B_TowerLCH;
            sc.N = N;
            sc.K = K;
            sc.M = R;
            sc.symbol_bits = 16u;
            sc.basis.tower_alpha = kDefaultTowerAlpha;
            sc.use_planar_layout = planar_altmap;
            sc.chunk_bytes = 4096u;
            sc.num_threads = 1u;
#endif
            return portable::make_portable_codec(sc, port_isa);
        }
        case ShardECFamily::PhiLCH32: {
            ScheduleConfig sc = make_regime2b32_config(N, K);
            return std::make_unique<Regime2BTowerLCH32>(sc, best_r2b32_kernels(isa));
        }
        case ShardECFamily::Unsupported:
        default:
            std::abort();
    }
}

struct CorruptionSpec {
    uint32_t slot = 0u;      // 0..K-1 data, K..K+R-1 parity
    size_t   off = 0u;
    size_t   len = 0u;       // 0 => entire shard
    uint64_t seed = 1u;
};

struct CorrectCaseResult {
    CheetahResult rc = CHEETAH_INTERNAL_ERROR;
    CheetahErrorReport report{};
    std::vector<uint32_t> reported_indices;
};

// End-to-end deterministic harness exercising `execute_plan_correct` and asserting strict
// correctness (when expect_ok) or byte-for-byte zero-mutation atomicity (when !expect_ok).
CorrectCaseResult run_correct_case(const IErasureCodec* codec,
                                   CheetahCpuIsa isa,
                                   size_t S,
                                   const std::vector<uint32_t>& erased_slots,
                                   const std::vector<CorruptionSpec>& corruptions,
                                   uint32_t flags,
                                   bool expect_ok,
                                   CheetahResult expected_fail_rc,
                                   uint32_t max_report_locs,
                                   PinnedThreadPool* pool,
                                   uint64_t data_seed) {
    const ScheduleConfig& sc = codec->config();
    const uint32_t K = sc.K;
    const uint32_t R = sc.M;
    const uint32_t N = sc.N;

    cheetah::AlignedBuffer orig_truth(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer par_truth(static_cast<size_t>(R) * S);
    fill_random_bytes(orig_truth.data(), static_cast<size_t>(K) * S, data_seed);

    std::vector<const uint8_t*> enc_d(K);
    std::vector<uint8_t*> enc_p(R);
    for (uint32_t j = 0u; j < K; ++j) enc_d[j] = orig_truth.data() + static_cast<size_t>(j) * S;
    for (uint32_t r = 0u; r < R; ++r) enc_p[r] = par_truth.data() + static_cast<size_t>(r) * S;

    CodecWorkspace enc_ws = make_workspace(*codec, S, /*use_hugepage=*/false, /*populate=*/false);
    CHECK(codec->encode(enc_d.data(), enc_p.data(), S, enc_ws, pool) == CodecStatus::Ok);

    // Working copies of data + parity shards.
    cheetah::AlignedBuffer orig_work(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer par_work(static_cast<size_t>(R) * S);
    std::memcpy(orig_work.data(), orig_truth.data(), static_cast<size_t>(K) * S);
    std::memcpy(par_work.data(), par_truth.data(), static_cast<size_t>(R) * S);

    std::vector<uint8_t> is_erased(N, 0u);
    for (uint32_t slot : erased_slots) {
        CHECK(slot < N);
        is_erased[slot] = 1u;
    }

    // Apply corruptions to surviving shards.
    std::vector<uint32_t> expected_errs;
    for (const auto& c : corruptions) {
        CHECK(c.slot < N);
        CHECK(!is_erased[c.slot]);
        const size_t clen = (c.len == 0u) ? S : c.len;
        CHECK(c.off + clen <= S);
        uint8_t* target = (c.slot < K)
                              ? (orig_work.data() + static_cast<size_t>(c.slot) * S)
                              : (par_work.data() + static_cast<size_t>(c.slot - K) * S);
        xor_pattern_bytes(target, c.off, clen, c.seed);
        expected_errs.push_back(c.slot);
    }
    std::sort(expected_errs.begin(), expected_errs.end());
    expected_errs.erase(std::unique(expected_errs.begin(), expected_errs.end()), expected_errs.end());

    // Snapshot pre-call state for byte-for-byte zero-mutation checks!
    std::vector<uint8_t> orig_before(orig_work.data(), orig_work.data() + static_cast<size_t>(K) * S);
    std::vector<uint8_t> par_before(par_work.data(), par_work.data() + static_cast<size_t>(R) * S);

    // Destination buffers for erased shards filled with 0xA5 sentinel.
    const uint8_t kSentinel = 0xA5u;
    std::vector<cheetah::AlignedBuffer> rec_orig_bufs;
    std::vector<cheetah::AlignedBuffer> rec_par_bufs;
    std::vector<void*> orig_ptrs(K, nullptr);
    std::vector<void*> par_ptrs(R, nullptr);
    std::vector<void*> rec_orig_ptrs(K, nullptr);
    std::vector<void*> rec_par_ptrs(R, nullptr);

    for (uint32_t j = 0u; j < K; ++j) {
        if (is_erased[j]) {
            rec_orig_bufs.emplace_back(S);
            std::memset(rec_orig_bufs.back().data(), kSentinel, S);
            rec_orig_ptrs[j] = rec_orig_bufs.back().data();
        } else {
            orig_ptrs[j] = orig_work.data() + static_cast<size_t>(j) * S;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (is_erased[K + r]) {
            rec_par_bufs.emplace_back(S);
            std::memset(rec_par_bufs.back().data(), kSentinel, S);
            rec_par_ptrs[r] = rec_par_bufs.back().data();
        } else {
            par_ptrs[r] = par_work.data() + static_cast<size_t>(r) * S;
        }
    }

    size_t ws_req = 0u;
    CHECK(layout_correct_workspace(codec, K, R, S, ws_req));
    CHECK(ws_req > 0u);
    cheetah::AlignedBuffer ws_buf(ws_req);

    CorrectCaseResult out{};
    out.reported_indices.assign(std::max<uint32_t>(1u, max_report_locs), 0xDEADBEEFu);
    out.report.num_errors = 999u;
    out.report.num_erasures = 999u;
    out.report.flags_out = 999u;
    out.report.max_locations = max_report_locs;
    out.report.error_indices = (max_report_locs > 0u) ? out.reported_indices.data() : nullptr;

    const uint32_t* orig_err_idx_ptr = out.report.error_indices;

    out.rc = execute_plan_correct(
        codec, K, R, CHEETAH_ENGINE_AUTO, isa, S,
        orig_ptrs.data(), par_ptrs.data(),
        rec_orig_ptrs.data(), rec_par_ptrs.data(),
        flags, &out.report, ws_buf.data(), ws_req, pool);

    const bool locate_only = (flags & CHEETAH_CORRECT_LOCATE_ONLY) != 0u;
    const bool correct_all = (flags & CHEETAH_CORRECT_ALL) != 0u;

    if (expect_ok) {
        if (out.rc != CHEETAH_SUCCESS) {
            std::fprintf(stderr, "FAIL K=%u R=%u S=%zu flags=%u s=%zu e=%zu rc=%d (%s) first_err=%u\n",
                         K, R, S, flags, erased_slots.size(), expected_errs.size(),
                         static_cast<int>(out.rc), cheetah_result_string(out.rc),
                         expected_errs.empty() ? 999999u : expected_errs[0]);
        }
        CHECK(out.rc == CHEETAH_SUCCESS);
        CHECK(out.report.max_locations == max_report_locs);
        CHECK(out.report.error_indices == orig_err_idx_ptr);
        CHECK(out.report.num_erasures == static_cast<uint32_t>(erased_slots.size()));
        CHECK(out.report.num_errors == static_cast<uint32_t>(expected_errs.size()));
        const uint32_t exp_trunc =
            (expected_errs.size() > max_report_locs) ? CHEETAH_REPORT_TRUNCATED : 0u;
        CHECK(out.report.flags_out == exp_trunc);
        const uint32_t chk_n = std::min<uint32_t>(static_cast<uint32_t>(expected_errs.size()), max_report_locs);
        for (uint32_t i = 0u; i < chk_n; ++i) {
            CHECK(out.reported_indices[i] == expected_errs[i]);
        }
        for (uint32_t i = chk_n; i < static_cast<uint32_t>(out.reported_indices.size()); ++i) {
            CHECK(out.reported_indices[i] == 0xDEADBEEFu);
        }

        if (locate_only) {
            CHECK(std::memcmp(orig_work.data(), orig_before.data(), static_cast<size_t>(K) * S) == 0);
            CHECK(std::memcmp(par_work.data(), par_before.data(), static_cast<size_t>(R) * S) == 0);
            for (const auto& b : rec_orig_bufs) {
                CHECK(all_bytes_eq(b.data(), S, kSentinel));
            }
            for (const auto& b : rec_par_bufs) {
                CHECK(all_bytes_eq(b.data(), S, kSentinel));
            }
        } else {
            // Every data shard (in-place or recovered) MUST match ground truth bit-for-bit!
            for (uint32_t j = 0u; j < K; ++j) {
                const uint8_t* truth = orig_truth.data() + static_cast<size_t>(j) * S;
                const uint8_t* got = is_erased[j]
                                         ? static_cast<const uint8_t*>(rec_orig_ptrs[j])
                                         : (orig_work.data() + static_cast<size_t>(j) * S);
                CHECK(std::memcmp(got, truth, S) == 0);
            }
            // Parity shards: repaired iff correct_all; untouched otherwise!
            for (uint32_t r = 0u; r < R; ++r) {
                if (correct_all) {
                    const uint8_t* truth = par_truth.data() + static_cast<size_t>(r) * S;
                    const uint8_t* got = is_erased[K + r]
                                             ? static_cast<const uint8_t*>(rec_par_ptrs[r])
                                             : (par_work.data() + static_cast<size_t>(r) * S);
                    CHECK(std::memcmp(got, truth, S) == 0);
                } else {
                    if (is_erased[K + r]) {
                        const uint8_t* got = static_cast<const uint8_t*>(rec_par_ptrs[r]);
                        CHECK(all_bytes_eq(got, S, kSentinel));
                    } else {
                        CHECK(std::memcmp(par_work.data() + static_cast<size_t>(r) * S,
                                          par_before.data() + static_cast<size_t>(r) * S, S) == 0);
                    }
                }
            }
        }
    } else {
        CHECK(out.rc == expected_fail_rc);
        CHECK(out.report.max_locations == max_report_locs);
        CHECK(out.report.error_indices == orig_err_idx_ptr);
        if (expected_fail_rc == CHEETAH_UNCORRECTABLE || expected_fail_rc == CHEETAH_NEED_MORE_DATA) {
            CHECK(out.report.num_errors == 0u);
            CHECK(out.report.num_erasures == static_cast<uint32_t>(erased_slots.size()));
            CHECK(out.report.flags_out == 0u);
        } else {
            // Contract (cheetah.h): preflight / internal / argument errors never touch out_report!
            CHECK(out.report.num_errors == 999u);
            CHECK(out.report.num_erasures == 999u);
            CHECK(out.report.flags_out == 999u);
        }
        // error_indices[] MUST remain byte-for-byte untouched on every error status!
        for (uint32_t v : out.reported_indices) {
            CHECK(v == 0xDEADBEEFu);
        }
        // BUG-17 STRICT ATOMICITY: ZERO bytes mutated across ANY caller or recovery buffer!
        CHECK(std::memcmp(orig_work.data(), orig_before.data(), static_cast<size_t>(K) * S) == 0);
        CHECK(std::memcmp(par_work.data(), par_before.data(), static_cast<size_t>(R) * S) == 0);
        for (const auto& b : rec_orig_bufs) {
            CHECK(all_bytes_eq(b.data(), S, kSentinel));
        }
        for (const auto& b : rec_par_bufs) {
            CHECK(all_bytes_eq(b.data(), S, kSentinel));
        }
    }
    return out;
}

// ============================================================================
// Group 1 (T5.7): CHEETAH_ISA_AVX512 = 7 Dispatch & Fallback
// ============================================================================
void test_t57_avx512_dispatch() {
    std::printf("[T5.7] Testing CHEETAH_ISA_AVX512 dispatch & fallback...\n");
    static_assert(static_cast<uint32_t>(CHEETAH_ISA_AVX512) == 7u,
                  "CHEETAH_ISA_AVX512 ABI constant must remain 7");
    const ShardECKernelTable& tbl = get_shard_ec_kernels(static_cast<uint32_t>(CHEETAH_ISA_AVX512));
    CHECK(tbl.isa_name != nullptr);
    CHECK(tbl.xor_and_or_reduce != nullptr);
    CHECK(tbl.xor_cmp_or_reduce != nullptr);
    CHECK(tbl.or_reduce != nullptr);
    CHECK(tbl.mem_xor != nullptr);
    CHECK(tbl.mem_xor3 != nullptr);
    CHECK(tbl.first_nonzero_lane_gf8 != nullptr);
    CHECK(tbl.first_nonzero_lane_gf16 != nullptr);
    CHECK(tbl.first_nonzero_lane_gf32 != nullptr);
    CHECK(tbl.first_diff_lane_gf8 != nullptr);
    CHECK(tbl.first_diff_lane_gf16 != nullptr);
    CHECK(tbl.first_diff_lane_gf32 != nullptr);
    CHECK(tbl.project_dot_gf8 != nullptr);
    CHECK(tbl.project_dot_gf16 != nullptr);
    CHECK(tbl.project_dot_gf32 != nullptr);
    CHECK(tbl.scale_gf8 != nullptr);
    CHECK(tbl.scale_gf16 != nullptr);
    CHECK(tbl.scale_gf32 != nullptr);
    CHECK(tbl.scale_gf32_interleaved != nullptr);
    CHECK(tbl.pointwise_mul_gf8 != nullptr);
    CHECK(tbl.pointwise_mul_gf16 != nullptr);
    CHECK(tbl.pointwise_mul_gf32 != nullptr);

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
    CHECK(&tbl == &get_shard_ec_kernels_avx512());
# else
    CHECK(&tbl == &get_shard_ec_kernels_avx2());
# endif
#else
    CHECK(&tbl == &get_shard_ec_kernels_scalar());
#endif

    // Unknown ISA tier must fall back safely to Scalar.
    CHECK(&get_shard_ec_kernels(99u) == &get_shard_ec_kernels_scalar());
    CHECK(&get_shard_ec_kernels(0u) == &get_shard_ec_kernels_scalar());

    // If host supports AVX-512F/BW/VL (and portable AVX-512 compiled in), verify live execution.
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    if (host_supports_isa(CHEETAH_ISA_AVX512)) {
        const ShardECKernelTable& sc = get_shard_ec_kernels_scalar();
        const size_t len = 4160u;
        cheetah::AlignedBuffer a(len), b(len), d_sc(len), d_512(len);
        fill_random_bytes(a.data(), len, 0x512001ULL);
        fill_random_bytes(b.data(), len, 0x512002ULL);
        std::memcpy(d_sc.data(), a.data(), len);
        std::memcpy(d_512.data(), a.data(), len);
        const uint8_t r_sc = sc.xor_and_or_reduce(d_sc.data(), b.data(), len);
        const uint8_t r_512 = tbl.xor_and_or_reduce(d_512.data(), b.data(), len);
        CHECK((r_sc != 0u) == (r_512 != 0u));
        CHECK(std::memcmp(d_sc.data(), d_512.data(), len) == 0);

        // Equal inputs: a ^ a == 0 must return 0 and zero the buffer!
        std::memcpy(d_sc.data(), a.data(), len);
        std::memcpy(d_512.data(), a.data(), len);
        CHECK(sc.xor_and_or_reduce(d_sc.data(), a.data(), len) == 0u);
        CHECK(tbl.xor_and_or_reduce(d_512.data(), a.data(), len) == 0u);
        CHECK(all_bytes_eq(d_512.data(), len, 0u));

        sc.scale_gf16(d_sc.data(), a.data(), len, 0x3A7Cu, kDefaultTowerAlpha, true, false);
        tbl.scale_gf16(d_512.data(), a.data(), len, 0x3A7Cu, kDefaultTowerAlpha, true, false);
        CHECK(std::memcmp(d_sc.data(), d_512.data(), len) == 0);

        sc.scale_gf32(d_sc.data(), a.data(), len, 0x91234567u, kDefaultTowerAlpha, 0x2000u, false);
        tbl.scale_gf32(d_512.data(), a.data(), len, 0x91234567u, kDefaultTowerAlpha, 0x2000u, false);
        CHECK(std::memcmp(d_sc.data(), d_512.data(), len) == 0);
    }
#endif
}

// ============================================================================
// Group 2 (T5.4 / XFER-06): Fused num_cols == 2 project_dot_gf16 & project_dot_gf32
// ============================================================================
void test_t54_xfer06_project_dot_differential() {
    std::printf("[T5.4] Testing XFER-06 fused project_dot_gf16 / project_dot_gf32 vs Scalar...\n");
    const ShardECKernelTable& sc = get_shard_ec_kernels_scalar();

    std::vector<const ShardECKernelTable*> isas;
    isas.push_back(&sc);
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    if (host_supports_isa(CHEETAH_ISA_SSSE3)) isas.push_back(&get_shard_ec_kernels_ssse3());
    if (host_supports_isa(CHEETAH_ISA_AVX2)) isas.push_back(&get_shard_ec_kernels_avx2());
    if (host_supports_isa(CHEETAH_ISA_AVX2_GFNI)) isas.push_back(&get_shard_ec_kernels_gfni());
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
    if (host_supports_isa(CHEETAH_ISA_AVX512)) {
        isas.push_back(&get_shard_ec_kernels_avx512());
    }
# endif
# if defined(CHEETAH_HAS_AVX512_GFNI)
    if (host_supports_isa(CHEETAH_ISA_AVX512_GFNI)) {
        isas.push_back(&get_shard_ec_kernels_avx512_gfni());
    }
# endif
#endif
#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
    if (host_supports_isa(CHEETAH_ISA_NEON)) {
        isas.push_back(&get_shard_ec_kernels_neon_armv80());
# if defined(CHEETAH_HAS_ARM64_PMULL) && (defined(__aarch64__) || defined(_M_ARM64))
        if (cheetah_internal::arm64_has_pmull()) {
            isas.push_back(&get_shard_ec_kernels_neon_pmull());
        }
# endif
    }
# if defined(CHEETAH_HAS_ARM64_SHA3) && (defined(__aarch64__) || defined(_M_ARM64))
    if (host_supports_isa(CHEETAH_ISA_NEON_SHA3)) isas.push_back(&get_shard_ec_kernels_neon_sha3());
# endif
# if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
    if (host_supports_isa(CHEETAH_ISA_SVE2)) isas.push_back(&get_shard_ec_kernels_sve2());
# endif
#endif

    const size_t kMaxLen = 12352u;  // Crosses 4096B L1d chunks x3 + 64B quarter-lane tail!
    const size_t kBufPad = 16u;
    cheetah::AlignedBuffer syn(kMaxLen + kBufPad);
    cheetah::AlignedBuffer w0(kMaxLen + kBufPad), w1(kMaxLen + kBufPad);
    cheetah::AlignedBuffer w2(kMaxLen + kBufPad), w3(kMaxLen + kBufPad);
    fill_random_bytes(syn.data(), kMaxLen + kBufPad, 0xD071001ULL);
    fill_random_bytes(w0.data(), kMaxLen + kBufPad, 0xD071002ULL);
    fill_random_bytes(w1.data(), kMaxLen + kBufPad, 0xD071003ULL);
    fill_random_bytes(w2.data(), kMaxLen + kBufPad, 0xD071004ULL);
    fill_random_bytes(w3.data(), kMaxLen + kBufPad, 0xD071005ULL);
    const uint8_t* wptrs[4] = {w0.data(), w1.data(), w2.data(), w3.data()};

    const size_t lens[] = {64u, 128u, 192u, 256u, 320u, 512u, 4096u, 4160u, 4224u, 8192u, 8256u, 12352u};
    const uint8_t alphas[] = {0x20u, 0x80u, 0x10u};
    const uint16_t betas[] = {0x2000u, 0x8000u};

    for (const ShardECKernelTable* kt : isas) {
        if (kt == &sc) continue;

        // GF8 (1..4 cols)
        for (size_t len : lens) {
            for (uint32_t nc = 1u; nc <= 4u; ++nc) {
                uint8_t a_sc[4] = {0x11u, 0x22u, 0x33u, 0x44u};
                uint8_t a_kt[4] = {0x11u, 0x22u, 0x33u, 0x44u};
                sc.project_dot_gf8(syn.data(), wptrs, nc, len, a_sc);
                kt->project_dot_gf8(syn.data(), wptrs, nc, len, a_kt);
                for (uint32_t c = 0u; c < nc; ++c) CHECK(a_sc[c] == a_kt[c]);
            }
        }

        // GF16 (num_cols = 1 & 2, planar & interleaved, zero & non-zero initial acc)
        for (bool planar : {true, false}) {
            for (uint8_t alpha : alphas) {
                for (size_t len : lens) {
                    for (uint32_t nc : {1u, 2u}) {
                        for (int init_mode = 0; init_mode < 2; ++init_mode) {
                            uint16_t a_sc[2] = {
                                static_cast<uint16_t>(init_mode ? 0xBEEFu : 0u),
                                static_cast<uint16_t>(init_mode ? 0xCAFEu : 0u)};
                            uint16_t a_kt[2] = {a_sc[0], a_sc[1]};
                            sc.project_dot_gf16(syn.data(), wptrs, nc, len, alpha, planar, a_sc);
                            kt->project_dot_gf16(syn.data(), wptrs, nc, len, alpha, planar, a_kt);
                            for (uint32_t c = 0u; c < nc; ++c) CHECK(a_sc[c] == a_kt[c]);
                        }
                    }
                }
            }
        }

        // GF32 (num_cols = 1 & 2, full 128B blocks + 64B quarter-lane tail, zero & non-zero acc)
        for (uint8_t alpha : {uint8_t{0x20u}, uint8_t{0x80u}}) {
            for (uint16_t beta : betas) {
                for (size_t len : lens) {
                    for (uint32_t nc : {1u, 2u}) {
                        for (int init_mode = 0; init_mode < 2; ++init_mode) {
                            uint32_t a_sc[2] = {
                                init_mode ? 0x13579BDFu : 0u,
                                init_mode ? 0x2468ACE0u : 0u};
                            uint32_t a_kt[2] = {a_sc[0], a_sc[1]};
                            sc.project_dot_gf32(syn.data(), wptrs, nc, len, alpha, beta, a_sc);
                            kt->project_dot_gf32(syn.data(), wptrs, nc, len, alpha, beta, a_kt);
                            for (uint32_t c = 0u; c < nc; ++c) CHECK(a_sc[c] == a_kt[c]);
                        }
                    }
                }
            }
        }

        // Unaligned pointer offsets (+1, +3, +7): verifies safe unaligned SIMD loads (loadu)!
        for (size_t mis : {size_t{1u}, size_t{3u}, size_t{7u}}) {
            const uint8_t* s_mis = syn.data() + mis;
            const uint8_t* w_mis[4] = {
                w0.data() + mis, w1.data() + ((mis + 2u) & 7u),
                w2.data() + ((mis + 4u) & 7u), w3.data() + ((mis + 6u) & 7u)};
            for (size_t len : {size_t{64u}, size_t{192u}, size_t{4160u}}) {
                uint8_t a8_sc[4] = {1u, 2u, 3u, 4u}, a8_kt[4] = {1u, 2u, 3u, 4u};
                sc.project_dot_gf8(s_mis, w_mis, 4u, len, a8_sc);
                kt->project_dot_gf8(s_mis, w_mis, 4u, len, a8_kt);
                for (uint32_t c = 0u; c < 4u; ++c) CHECK(a8_sc[c] == a8_kt[c]);

                for (bool planar : {true, false}) {
                    uint16_t a16_sc[2] = {0x1234u, 0x5678u}, a16_kt[2] = {0x1234u, 0x5678u};
                    sc.project_dot_gf16(s_mis, w_mis, 2u, len, kDefaultTowerAlpha, planar, a16_sc);
                    kt->project_dot_gf16(s_mis, w_mis, 2u, len, kDefaultTowerAlpha, planar, a16_kt);
                    CHECK(a16_sc[0] == a16_kt[0] && a16_sc[1] == a16_kt[1]);
                }

                uint32_t a32_sc[2] = {0x11223344u, 0x55667788u};
                uint32_t a32_kt[2] = {0x11223344u, 0x55667788u};
                sc.project_dot_gf32(s_mis, w_mis, 2u, len, kDefaultTowerAlpha, 0x2000u, a32_sc);
                kt->project_dot_gf32(s_mis, w_mis, 2u, len, kDefaultTowerAlpha, 0x2000u, a32_kt);
                CHECK(a32_sc[0] == a32_kt[0] && a32_sc[1] == a32_kt[1]);
            }
        }
    }
}

// ============================================================================
// Group 3 (T5.3 / ALGO-06): Exhaustive Single-Error & Multi-Error across ALL Families
// ============================================================================
void test_t53_algo06_direct_gf8_exhaustive(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    std::printf("[T5.3] Testing ALGO-06 DirectGF8 exhaustive (10+4, 16+3, RAID-6, RAID-5)...\n");

    // 1. DirectGF8 10+4 (R=4, e_max=2): exhaustive EVERY single slot 0..13!
    {
        auto codec = make_codec_for_family(ShardECFamily::DirectGF8, 10u, 4u, false, isa);
        for (size_t S : {size_t{64u}, size_t{4096u}, size_t{65536u}}) {
            for (uint32_t slot = 0u; slot < 14u; ++slot) {
                const uint32_t fl = (slot & 1u) ? CHEETAH_CORRECT_ALL : CHEETAH_CORRECT_DATA_ONLY;
                run_correct_case(codec.get(), isa, S, {}, {{slot, 0u, 0u, 100u + slot}},
                                 fl, true, CHEETAH_SUCCESS, 8u, (S >= 4096u) ? pool : nullptr, 0x1040u + slot);
            }
            // Single-byte corruptions at lane 0, middle, and final byte (S-1)
            run_correct_case(codec.get(), isa, S, {}, {{0u, 0u, 1u, 11u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x1041u);
            run_correct_case(codec.get(), isa, S, {}, {{9u, S - 1u, 1u, 12u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x1042u);
            run_correct_case(codec.get(), isa, S, {}, {{12u, S / 2u, 1u, 13u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x1043u);
            run_correct_case(codec.get(), isa, S, {}, {{13u, S - 1u, 1u, 14u}},
                             CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 4u, pool, 0x1044u);
            // LOCATE_ONLY on data and parity slots
            run_correct_case(codec.get(), isa, S, {}, {{5u, 0u, 0u, 15u}},
                             CHEETAH_CORRECT_LOCATE_ONLY, true, CHEETAH_SUCCESS, 4u, pool, 0x1045u);
            run_correct_case(codec.get(), isa, S, {}, {{11u, 0u, 0u, 16u}},
                             CHEETAH_CORRECT_LOCATE_ONLY, true, CHEETAH_SUCCESS, 4u, pool, 0x1046u);
            // e=2, s=0 (data+data, data+parity incl. byte-0 + last-byte trap, parity+parity)
            run_correct_case(codec.get(), isa, S, {}, {{1u, 0u, 0u, 21u}, {7u, 0u, 0u, 22u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x1047u);
            run_correct_case(codec.get(), isa, S, {}, {{2u, 0u, 1u, 23u}, {10u, S - 1u, 1u, 24u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x1048u);
            run_correct_case(codec.get(), isa, S, {}, {{10u, 0u, 0u, 25u}, {13u, 0u, 0u, 26u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x1049u);
            // Truncation check: e=2 with max_locations=1
            run_correct_case(codec.get(), isa, S, {}, {{3u, 0u, 0u, 27u}, {8u, 0u, 0u, 28u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 1u, pool, 0x104Au);
            // Mixed e=1 + s=1 and e=1 + s=2
            run_correct_case(codec.get(), isa, S, {0u}, {{4u, 0u, 0u, 31u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x104Bu);
            run_correct_case(codec.get(), isa, S, {1u, 11u}, {{6u, 0u, 0u, 32u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x104Cu);
            // Uncorrectable patterns (2e + s > 4): e=3, e=2+s=1, e=1+s=3 -> ZERO mutation!
            run_correct_case(codec.get(), isa, S, {}, {{0u, 0u, 0u, 41u}, {3u, 0u, 0u, 42u}, {9u, 0u, 0u, 43u}},
                             CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 4u, pool, 0x104Du);
            run_correct_case(codec.get(), isa, S, {2u}, {{4u, 0u, 0u, 44u}, {8u, 0u, 0u, 45u}},
                             CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 4u, pool, 0x104Eu);
            run_correct_case(codec.get(), isa, S, {0u, 5u, 12u}, {{7u, 0u, 0u, 46u}},
                             CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 4u, pool, 0x104Fu);
        }

        // Crafted NOGO-25 adversarial case: at lane 0, corrupt shard 1 AND shard 2 so
        // Syn[0][0] and Syn[1][0] happen to mimic shard 0's ratio (e=2 masked at lane 0!),
        // verifying ALGO-06 checks ALL R rows & lanes and falls back cleanly to general solver!
        {
            const size_t S = 4096u;
            // Construct exact magnitudes d1, d2 at byte 0 such that:
            //   d1 + d2 = g0(0)*delta = delta, G[1,1]*d1 + G[1,2]*d2 = G[1,0]*delta
            const ShardECWireDescriptor d = codec->describe_shard_ec();
            const uint8_t g10 = d.direct_parity_mat_8[10u + 0u];
            const uint8_t g11 = d.direct_parity_mat_8[10u + 1u];
            const uint8_t g12 = d.direct_parity_mat_8[10u + 2u];
            const uint8_t d1 = gf256_mul(static_cast<uint8_t>(g10 ^ g12),
                                         gf256_inv(static_cast<uint8_t>(g11 ^ g12)));
            const uint8_t d2 = static_cast<uint8_t>(1u ^ d1);
            CHECK(d1 != 0u && d2 != 0u);
            cheetah::AlignedBuffer orig(10u * S), par(4u * S);
            fill_random_bytes(orig.data(), 10u * S, 0x906025ULL);
            std::vector<const uint8_t*> ed(10u);
            std::vector<uint8_t*> ep(4u);
            for (uint32_t j = 0u; j < 10u; ++j) ed[j] = orig.data() + j * S;
            for (uint32_t r = 0u; r < 4u; ++r) ep[r] = par.data() + r * S;
            CodecWorkspace ews = make_workspace(*codec, S, false, false);
            CHECK(codec->encode(ed.data(), ep.data(), S, ews, nullptr) == CodecStatus::Ok);

            std::vector<uint8_t> truth_orig(orig.data(), orig.data() + 10u * S);
            std::vector<uint8_t> truth_par(par.data(), par.data() + 4u * S);
            orig.data()[1u * S + 0u] ^= d1;
            orig.data()[2u * S + 0u] ^= d2;

            std::vector<void*> op(10u), pp(4u);
            for (uint32_t j = 0u; j < 10u; ++j) op[j] = orig.data() + j * S;
            for (uint32_t r = 0u; r < 4u; ++r) pp[r] = par.data() + r * S;
            size_t ws_req = 0u;
            CHECK(layout_correct_workspace(codec.get(), 10u, 4u, S, ws_req));
            cheetah::AlignedBuffer ws_buf(ws_req);
            uint32_t locs[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
            CheetahErrorReport rep{};
            rep.max_locations = 4u;
            rep.error_indices = locs;
            const CheetahResult rc = execute_plan_correct(
                codec.get(), 10u, 4u, CHEETAH_ENGINE_AUTO, isa, S,
                op.data(), pp.data(), nullptr, nullptr,
                CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req, pool);
            CHECK(rc == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 2u);
            CHECK(locs[0] == 1u && locs[1] == 2u);
            CHECK(std::memcmp(orig.data(), truth_orig.data(), 10u * S) == 0);
            CHECK(std::memcmp(par.data(), truth_par.data(), 4u * S) == 0);

            // Deliberate Syn[0] == 0 equal-magnitude two-data-error cancellation attack:
            // Since G[0, j] == 1 for DirectGF8, identical XOR delta on shard 1 and shard 2
            // makes Syn[0] identically all-zero while Syn[1..3] are nonzero! Exercises
            // identify_algo06_candidate()'s lockstep O(1) parity spot-check rejection + fallback.
            orig.data()[1u * S + 0u] ^= 0x5Au;
            orig.data()[2u * S + 0u] ^= 0x5Au;
            orig.data()[1u * S + (S - 1u)] ^= 0xC3u;
            orig.data()[2u * S + (S - 1u)] ^= 0xC3u;
            locs[0] = locs[1] = locs[2] = locs[3] = 0xDEADBEEFu;
            const CheetahResult rc_cancel = execute_plan_correct(
                codec.get(), 10u, 4u, CHEETAH_ENGINE_AUTO, isa, S,
                op.data(), pp.data(), nullptr, nullptr,
                CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req, pool);
            CHECK(rc_cancel == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 2u);
            CHECK(locs[0] == 1u && locs[1] == 2u);
            CHECK(std::memcmp(orig.data(), truth_orig.data(), 10u * S) == 0);
            CHECK(std::memcmp(par.data(), truth_par.data(), 4u * S) == 0);
        }
    }

    // 2. DirectGF8 16+3 (R=3 exact lower boundary of ALGO-06)
    {
        auto codec = make_codec_for_family(ShardECFamily::DirectGF8, 16u, 3u, false, isa);
        const size_t S = 4096u;
        for (uint32_t slot = 0u; slot < 19u; ++slot) {
            run_correct_case(codec.get(), isa, S, {}, {{slot, 0u, 0u, 200u + slot}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x1630u + slot);
        }
        // e=1, s=1 valid (2*1 + 1 = 3 <= 3)
        run_correct_case(codec.get(), isa, S, {3u}, {{14u, 0u, 0u, 250u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x163Fu);
        // e=2, s=0 uncorrectable (2*2 = 4 > 3)
        run_correct_case(codec.get(), isa, S, {}, {{2u, 0u, 0u, 251u}, {11u, 0u, 0u, 252u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 4u, pool, 0x163Eu);
    }

    // 3. DirectGF8 RAID-6 (8+2) and RAID-5 (8+1)
    {
        auto r6 = make_codec_for_family(ShardECFamily::DirectGF8, 8u, 2u, false, isa);
        for (uint32_t slot = 0u; slot < 10u; ++slot) {
            run_correct_case(r6.get(), isa, 4096u, {}, {{slot, 0u, 0u, 300u + slot}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x820u + slot);
        }
        run_correct_case(r6.get(), isa, 4096u, {}, {{1u, 0u, 0u, 320u}, {5u, 0u, 0u, 321u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 4u, pool, 0x82Fu);

        auto r5 = make_codec_for_family(ShardECFamily::DirectGF8, 8u, 1u, false, isa);
        run_correct_case(r5.get(), isa, 4096u, {4u}, {},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x810u);
        run_correct_case(r5.get(), isa, 4096u, {}, {{4u, 0u, 0u, 330u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 4u, pool, 0x811u);
    }
}

void test_t53_algo06_all_families(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    std::printf("[T5.3] Testing ALGO-06 across DirectGF16, GF8-LCH, PhiLCH16, PhiLCH32 (HR/LR/Spillover)...\n");

    // 1. DirectGF16 (planar AND interleaved): 260+4 and 300+3
    for (bool planar : {true, false}) {
        auto c4 = make_codec_for_family(ShardECFamily::DirectGF16, 260u, 4u, planar, isa);
        for (uint32_t slot : {0u, 1u, 129u, 259u, 260u, 261u, 262u, 263u}) {
            run_correct_case(c4.get(), isa, 4096u, {}, {{slot, 0u, 0u, 400u + slot}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x2600u + slot);
        }
        run_correct_case(c4.get(), isa, 4096u, {}, {{5u, 0u, 64u, 420u}, {261u, 4032u, 64u, 421u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x260Au);
        run_correct_case(c4.get(), isa, 4096u, {}, {{0u, 0u, 0u, 422u}, {100u, 0u, 0u, 423u}, {250u, 0u, 0u, 424u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 4u, pool, 0x260Bu);

        auto c3 = make_codec_for_family(ShardECFamily::DirectGF16, 300u, 3u, planar, isa);
        for (uint32_t slot : {0u, 150u, 299u, 300u, 301u, 302u}) {
            run_correct_case(c3.get(), isa, 2048u, {}, {{slot, 0u, 0u, 450u + slot}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x3000u + slot);
        }
    }

    // 2. Regime1GF8LCH: HighRate No-Spill (192+64), HighRate Spillover (200+56, 250+6),
    //                   LowRate No-Spill (64+192), LowRate Spillover (50+200, 10+100)
    struct ShapeCfg { uint32_t K; uint32_t R; size_t S; bool expect_hr; bool expect_spill; };
    const ShapeCfg gf8_shapes[] = {
        {192u, 64u,  4096u, true,  false},
        {200u, 56u,  4096u, true,  true},
        {250u, 6u,   4096u, true,  true},
        {64u,  192u, 4096u, false, false},
        {50u,  200u, 4096u, false, true},
        {12u,  244u, 4096u, false, true},
        {10u,  100u, 4096u, false, false},
    };
    for (const auto& sh : gf8_shapes) {
        auto codec = make_codec_for_family(ShardECFamily::Regime1GF8LCH, sh.K, sh.R, false, isa);
        const ShardECWireDescriptor desc = codec->describe_shard_ec();
        CHECK(desc.is_highrate == sh.expect_hr);
        CHECK(desc.has_spillover == sh.expect_spill);

        // Single-error ALGO-06 hits across boundary data & parity slots (incl. Block-0 spillover!)
        const uint32_t test_slots[] = {
            0u, sh.K / 2u, sh.K - 1u,
            sh.K, sh.K + 1u, sh.K + 2u, sh.K + sh.R - 1u
        };
        for (uint32_t slot : test_slots) {
            run_correct_case(codec.get(), isa, sh.S, {}, {{slot, 0u, 0u, 500u + slot}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x8000u + sh.K + slot);
        }
        // Single-byte error at final lane
        run_correct_case(codec.get(), isa, sh.S, {}, {{sh.K - 1u, sh.S - 1u, 1u, 580u}},
                         CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 4u, pool, 0x8050u + sh.K);
        // e=2 fallback (1 data + 1 parity)
        run_correct_case(codec.get(), isa, sh.S, {},
                         {{0u, 0u, 64u, 581u}, {sh.K + sh.R - 1u, sh.S - 64u, 64u, 582u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x8051u + sh.K);
        // Mixed e + s
        run_correct_case(codec.get(), isa, sh.S, {1u, sh.K + 1u}, {{sh.K - 1u, 0u, 0u, 583u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x8052u + sh.K);
        // Uncorrectable: s = R - 2 -> e_max = 1, inject e = 2 -> ZERO mutation!
        std::vector<uint32_t> many_er;
        for (uint32_t i = 0u; i < sh.R - 2u; ++i) many_er.push_back(sh.K + i);
        run_correct_case(codec.get(), isa, sh.S, many_er,
                         {{0u, 0u, 0u, 590u}, {sh.K - 1u, 0u, 0u, 591u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 4u, pool, 0x8053u + sh.K);
    }

    // 3. PhiLCH16 (GF16 LCH): HighRate No-Spill (300+40, planar & interleaved),
    //                         HighRate Spillover (500+12, 1000+100), LowRate Spillover (64+300)
    struct Shape16 { uint32_t K; uint32_t R; size_t S; bool planar; };
    const Shape16 gf16_shapes[] = {
        {300u,  40u,  4096u, true},
        {300u,  40u,  4096u, false},
        {500u,  12u,  4096u, true},
        {1000u, 100u, 1024u, true},
        {64u,   300u, 2048u, true},
    };
    for (const auto& sh : gf16_shapes) {
        auto codec = make_codec_for_family(ShardECFamily::PhiLCH16, sh.K, sh.R, sh.planar, isa);
        const uint32_t test_slots[] = {
            0u, 1u, sh.K / 2u, sh.K - 1u,
            sh.K, sh.K + 1u, sh.K + 2u, sh.K + sh.R - 1u
        };
        for (uint32_t slot : test_slots) {
            run_correct_case(codec.get(), isa, sh.S, {}, {{slot, 0u, 0u, 600u + slot}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x16000u + sh.K + slot);
        }
        // e=2 fallback
        run_correct_case(codec.get(), isa, sh.S, {},
                         {{0u, 0u, 0u, 650u}, {sh.K - 1u, 0u, 0u, 651u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x16050u + sh.K);
        // e=4 + s=2 (Path A -> exercises multi-error & projection)
        run_correct_case(codec.get(), isa, sh.S, {2u, sh.K + 2u},
                         {{0u, 0u, 0u, 660u}, {10u, 0u, 0u, 661u}, {sh.K - 1u, 0u, 0u, 662u}, {sh.K + sh.R - 1u, 0u, 0u, 663u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x16060u + sh.K);
    }

    // 4. PhiLCH32 (GF32 LCH): HighRate No-Spill (300+40), HighRate Spillover (500+12),
    //                         LowRate Spillover (50+200) across 64B quarter-lane tails!
    struct Shape32 { uint32_t K; uint32_t R; };
    const Shape32 gf32_shapes[] = {
        {300u, 40u},
        {500u, 12u},
        {50u,  200u},
    };
    for (const auto& sh : gf32_shapes) {
        auto codec = make_codec_for_family(ShardECFamily::PhiLCH32, sh.K, sh.R, true, isa);
        for (size_t S : {size_t{64u}, size_t{192u}, size_t{320u}, size_t{4096u}}) {
            // Data slot (lane 0 & terminal 64B tail byte S-1!) + parity slots 0, 1, last
            run_correct_case(codec.get(), isa, S, {}, {{0u, 0u, 1u, 700u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x32000u + sh.K + S);
            run_correct_case(codec.get(), isa, S, {}, {{sh.K - 1u, S - 1u, 1u, 701u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x32001u + sh.K + S);
            run_correct_case(codec.get(), isa, S, {}, {{sh.K, 0u, 0u, 702u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x32002u + sh.K + S);
            run_correct_case(codec.get(), isa, S, {}, {{sh.K + sh.R - 1u, S - 64u, 64u, 703u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x32003u + sh.K + S);
            // e=2 fallback with tail corruption
            run_correct_case(codec.get(), isa, S, {},
                             {{1u, 0u, 1u, 710u}, {sh.K - 1u, S - 1u, 1u, 711u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0x32010u + sh.K + S);
        }
    }
}

// ============================================================================
// Whitebox FaultInjectCodec for BUG-17 Mode-2 Atomicity Verification
// ============================================================================
class FaultInjectCodec final : public IErasureCodec {
public:
    enum class FaultMode : uint8_t {
        None = 0,
        FailPreflight = 1,          // preflight_encode_slice_zero_null returns false
        FailPass1Call = 2,          // encode_slice_zero_null returns InternalError on target_call
        FailPass2ReturnError = 3,   // encode_slice_zero_null returns InternalError on Pass-2 replay
        FailPass2InvalidArgs = 4,   // encode_slice_zero_null returns InvalidArguments on Pass-2 replay
    };

    explicit FaultInjectCodec(std::unique_ptr<IErasureCodec> inner)
        : inner_(std::move(inner)) {}

    void arm(FaultMode m, uint32_t trigger_call = 0u) noexcept {
        mode_ = m;
        trigger_call_ = trigger_call;
        encode_slice_calls_.store(0u, std::memory_order_relaxed);
        preflight_calls_.store(0u, std::memory_order_relaxed);
        pass2_faults_injected_.store(0u, std::memory_order_relaxed);
    }

    uint32_t encode_slice_calls() const noexcept {
        return encode_slice_calls_.load(std::memory_order_relaxed);
    }
    uint32_t preflight_calls() const noexcept {
        return preflight_calls_.load(std::memory_order_relaxed);
    }
    uint32_t pass2_faults_injected() const noexcept {
        return pass2_faults_injected_.load(std::memory_order_relaxed);
    }

    const char* name() const noexcept override { return "FaultInjectCodec"; }
    CodecFamily family() const noexcept override { return inner_->family(); }
    const ScheduleConfig& config() const noexcept override { return inner_->config(); }
    size_t min_shard_alignment() const noexcept override { return inner_->min_shard_alignment(); }
    size_t shard_size_granularity() const noexcept override { return inner_->shard_size_granularity(); }
    size_t workspace_bytes(size_t shard_bytes) const noexcept override {
        return inner_->workspace_bytes(shard_bytes);
    }
    size_t verify_workspace_bytes(size_t shard_bytes) const noexcept override {
        return inner_->verify_workspace_bytes(shard_bytes);
    }
    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool = nullptr) const override {
        return inner_->encode(data_shards, parity_shards, shard_bytes, workspace, pool);
    }
    CodecStatus decode(uint8_t* const* shards,
                       const uint8_t* erased_mask,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool = nullptr,
                       DecodeMode mode = DecodeMode::RecoverAllErased) const override {
        return inner_->decode(shards, erased_mask, shard_bytes, workspace, pool, mode);
    }
    ShardECWireDescriptor describe_shard_ec() const noexcept override {
        return inner_->describe_shard_ec();
    }
    CodecStatus verify_fused(const void* const* original_data,
                             const void* const* recovery_data,
                             size_t shard_bytes,
                             CodecWorkspace& workspace,
                             bool& out_match,
                             PinnedThreadPool* pool = nullptr,
                             bool prevalidated = false) const override {
        return inner_->verify_fused(original_data, recovery_data, shard_bytes, workspace,
                                    out_match, pool, prevalidated);
    }
    bool preflight_encode_slice_zero_null(const void* const* data_shards,
                                          size_t byte_offset,
                                          uint8_t* const* parity_out,
                                          size_t slice_bytes,
                                          const CodecWorkspace& workspace,
                                          PinnedThreadPool* pool = nullptr,
                                          size_t total_shard_bytes = 0u) const noexcept override {
        const uint32_t c = preflight_calls_.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (mode_ == FaultMode::FailPreflight && c >= trigger_call_) {
            return false;
        }
        return inner_->preflight_encode_slice_zero_null(data_shards, byte_offset, parity_out,
                                                        slice_bytes, workspace, pool, total_shard_bytes);
    }
    CodecStatus encode_slice_zero_null(const void* const* data_shards,
                                       size_t byte_offset,
                                       uint8_t* const* parity_out,
                                       size_t slice_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool = nullptr) const override {
        const uint32_t c = encode_slice_calls_.fetch_add(1u, std::memory_order_relaxed) + 1u;
        if (mode_ == FaultMode::FailPass1Call && c == trigger_call_) {
            return CodecStatus::InternalError;
        }
        if (mode_ == FaultMode::FailPass2ReturnError && c >= trigger_call_) {
            pass2_faults_injected_.fetch_add(1u, std::memory_order_relaxed);
            return CodecStatus::InternalError;
        }
        if (mode_ == FaultMode::FailPass2InvalidArgs && c >= trigger_call_) {
            pass2_faults_injected_.fetch_add(1u, std::memory_order_relaxed);
            return CodecStatus::InvalidArguments;
        }
        return inner_->encode_slice_zero_null(data_shards, byte_offset, parity_out,
                                              slice_bytes, workspace, pool);
    }
    bool lch_block_fft(uint8_t* slab, uint32_t block_idx, size_t stride,
                       bool inverse, PinnedThreadPool* pool = nullptr) const noexcept override {
        return inner_->lch_block_fft(slab, block_idx, stride, inverse, pool);
    }
    bool lch_formal_deriv(uint8_t* slab, size_t stride,
                          PinnedThreadPool* pool = nullptr) const noexcept override {
        return inner_->lch_formal_deriv(slab, stride, pool);
    }

private:
    std::unique_ptr<IErasureCodec> inner_;
    FaultMode mode_ = FaultMode::None;
    uint32_t trigger_call_ = 0u;
    mutable std::atomic<uint32_t> encode_slice_calls_{0u};
    mutable std::atomic<uint32_t> preflight_calls_{0u};
    mutable std::atomic<uint32_t> pass2_faults_injected_{0u};
};

// ============================================================================
// Group 4 (T5.1 / BUG-17): Adversarial Mode-2 Multi-Tile Atomicity & Fault Injection
// ============================================================================
void test_t51_bug17_mode2_atomicity(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    std::printf("[T5.1] Testing BUG-17 Mode-2 multi-tile split-error & fault-injected atomicity...\n");

    // 0. Mode-1 Multi-Slice ALGO-06 coverage on 192+64 (Regime1GF8LCH) at S = 196,608 (192 KiB):
    //    b_tile_cap(64) = 1 MiB (Mode-1), b_slice_min = 64 KiB => EXACTLY 3 Mode-1 slices!
    //    Exercises sparse dirty-slice ALGO-06 commit, split-slice ALGO-06 rejection + lazy
    //    projection backfill across slices 0..2, and two-parity candidate rejections (r >= 2).
    {
        const uint32_t K = 192u, R = 64u;
        const size_t slice = 65536u;
        const size_t S = 3u * slice;
        auto m1_codec = make_codec_for_family(ShardECFamily::Regime1GF8LCH, K, R, false, isa);

        // (a) Sparse e=1 in middle slice 1 only (dirty_tile_count == 1 < num_exec_tiles == 3):
        //     both data and parity slots across DATA_ONLY and CORRECT_ALL.
        run_correct_case(m1_codec.get(), isa, S, {}, {{17u, slice, 128u, 1101u}},
                         CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 4u, pool, 0xA601u);
        run_correct_case(m1_codec.get(), isa, S, {}, {{17u, slice, 128u, 1102u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xA602u);
        run_correct_case(m1_codec.get(), isa, S, {}, {{K + 3u, slice + 64u, 128u, 1103u}},
                         CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 4u, pool, 0xA603u);
        run_correct_case(m1_codec.get(), isa, S, {}, {{K + 3u, slice + 64u, 128u, 1104u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xA604u);

        // (b) Mode-1 split-slice e=2: slot 11 in slice 0, clean slice 1, slot 42 in slice 2 ->
        //     ALGO-06 accepts slice 0, rejects slice 2, backfills lazy projection over slices 0..2!
        run_correct_case(m1_codec.get(), isa, S, {},
                         {{11u, 0u, 128u, 1105u}, {42u, 2u * slice, 128u, 1106u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xA605u);

        // (c) Mode-1 two-parity e=2 candidate rejections across slices and rows r >= 2:
        run_correct_case(m1_codec.get(), isa, S, {},
                         {{K, 0u, 64u, 1107u}, {K + 1u, slice, 64u, 1108u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xA606u);
        run_correct_case(m1_codec.get(), isa, S, {},
                         {{K + 2u, 0u, 64u, 1109u}, {K + 3u, 0u, 64u, 1110u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xA607u);
    }

    // 1. 192+64 Regime1GF8LCH at S = 3 MiB: b_tile_cap(64) = 1 MiB => EXACTLY 3 Mode-2 tiles!
    //    Fast enough to run ALWAYS (including under ASan + UBSan and Clang TSan!).
    if constexpr (sizeof(size_t) >= 8u) {
        const uint32_t K = 192u, R = 64u;
        const size_t tile = 1024u * 1024u;
        const size_t S = 3u * tile;
        FaultInjectCodec fcodec(make_codec_for_family(ShardECFamily::Regime1GF8LCH, K, R, false, isa));

        // (a) Valid ALGO-06 e=1 across all 3 Mode-2 tiles (data & parity)
        fcodec.arm(FaultInjectCodec::FaultMode::None);
        run_correct_case(&fcodec, isa, S, {},
                         {{17u, 0u, 128u, 1u}, {17u, tile + 64u, 128u, 2u}, {17u, 2u * tile + 128u, 128u, 3u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xB1701u);
        run_correct_case(&fcodec, isa, S, {},
                         {{K + 5u, 0u, 64u, 4u}, {K + 5u, tile, 64u, 5u}, {K + 5u, 2u * tile, 64u, 6u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xB1702u);

        // (b) Valid Mode-2 split-tile error (ALGO-06 tile 0 accepts {11}, tile 1 disagrees ->
        //     seamless handoff seeding cand_err={11} and unioning {11, 42} -> atomic repair!)
        run_correct_case(&fcodec, isa, S, {},
                         {{11u, 0u, 256u, 7u}, {42u, tile + 64u, 256u, 8u}, {11u, 2u * tile, 256u, 9u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xB1703u);

        // (c) Uncorrectable Mode-2 3-tile split error: s = 60 erasures => e_max = 2;
        //     tile 0 corrupts shard 1, tile 1 corrupts shard 2, tile 2 corrupts shard 3 (e = 3 > 2)!
        //     Asserts CHEETAH_UNCORRECTABLE + byte-for-byte ZERO mutation on all 256 shards & 60 dsts!
        std::vector<uint32_t> er60;
        for (uint32_t i = 0u; i < 60u; ++i) er60.push_back(K + i);
        run_correct_case(&fcodec, isa, S, er60,
                         {{1u, 0u, 128u, 10u}, {2u, tile, 128u, 11u}, {3u, 2u * tile, 128u, 12u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 8u, pool, 0xB1704u);

        // (d) Whitebox BUG-17 Fault Injection: Preflight refusal on tile 2 BEFORE Pass-2 commit!
        //     Tested on ALGO-06 (e=1), Path A (e=2), AND mixed erasures + errors (s=4, e=2)!
        //     MUST return CHEETAH_INTERNAL_ERROR with ZERO bytes mutated & untouched report/sentinels!
        fcodec.arm(FaultInjectCodec::FaultMode::FailPreflight, 2u);
        run_correct_case(&fcodec, isa, S, {},
                         {{19u, 0u, 128u, 20u}, {19u, tile, 128u, 21u}, {19u, 2u * tile, 128u, 22u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_INTERNAL_ERROR, 4u, pool, 0xB1705u);
        CHECK(fcodec.preflight_calls() >= 2u);

        fcodec.arm(FaultInjectCodec::FaultMode::FailPreflight, 2u);
        run_correct_case(&fcodec, isa, S, {},
                         {{19u, 0u, 128u, 23u}, {25u, tile, 128u, 24u}, {19u, 2u * tile, 128u, 25u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_INTERNAL_ERROR, 4u, pool, 0xB1706u);
        CHECK(fcodec.preflight_calls() >= 2u);

        // Preflight refusal with non-empty erased_slots (s=4: 2 data + 2 parity) -> recovered_* untouched!
        fcodec.arm(FaultInjectCodec::FaultMode::FailPreflight, 2u);
        run_correct_case(&fcodec, isa, S, {0u, 10u, K + 2u, K + 15u},
                         {{19u, 0u, 128u, 28u}, {25u, tile, 128u, 29u}, {19u, 2u * tile, 128u, 30u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_INTERNAL_ERROR, 4u, pool, 0xB1715u);
        CHECK(fcodec.preflight_calls() >= 2u);

        // (e) Whitebox BUG-17 Fault Injection: Pass-1 error on tile 2 -> ZERO bytes mutated!
        fcodec.arm(FaultInjectCodec::FaultMode::FailPass1Call, 2u);
        run_correct_case(&fcodec, isa, S, {},
                         {{19u, 0u, 128u, 26u}, {25u, tile, 128u, 27u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_INTERNAL_ERROR, 4u, pool, 0xB1707u);

        // (f) Whitebox BUG-17 Fault Injection: Pass-2 replay returns CodecStatus::InternalError
        //     BOTH on first replay tile (trigger=4) AND mid-commit AFTER tile 0 committed via
        //     normal replay (trigger=5!) -> recovers 100% bit-exact via infallible noexcept fallback!
        for (uint32_t trig : {4u, 5u}) {
            fcodec.arm(FaultInjectCodec::FaultMode::FailPass2ReturnError, trig);
            run_correct_case(&fcodec, isa, S, {},
                             {{33u, 0u, 128u, 30u + trig}, {33u, tile, 128u, 31u + trig},
                              {33u, 2u * tile, 128u, 32u + trig}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xB1708u + trig);
            CHECK(fcodec.encode_slice_calls() >= trig && fcodec.pass2_faults_injected() >= 1u);

            fcodec.arm(FaultInjectCodec::FaultMode::FailPass2ReturnError, trig);
            run_correct_case(&fcodec, isa, S, {},
                             {{33u, 0u, 128u, 33u + trig}, {44u, tile, 128u, 34u + trig},
                              {33u, 2u * tile, 128u, 35u + trig}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xB1709u + trig);
            CHECK(fcodec.encode_slice_calls() >= trig && fcodec.pass2_faults_injected() >= 1u);
        }

        // Path B (e = 20 > 16) with Pass-2 replay returning InvalidArguments mid-commit (trigger=5)!
        {
            std::vector<CorruptionSpec> e20;
            for (uint32_t i = 0u; i < 20u; ++i) {
                e20.push_back({i * 3u, (i % 3u) * tile, 64u, 70u + i});
            }
            for (uint32_t trig : {4u, 5u}) {
                fcodec.arm(FaultInjectCodec::FaultMode::FailPass2InvalidArgs, trig);
                run_correct_case(&fcodec, isa, S, {}, e20,
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 24u, pool, 0xB170Au + trig);
                CHECK(fcodec.encode_slice_calls() >= trig && fcodec.pass2_faults_injected() >= 1u);
            }
        }

        // (g) Whitebox BUG-17 Fault Injection: Pass-2 replay returns InvalidArguments on ALGO-06,
        //     Path A (trigger=4 & mid-commit trigger=5), AND mixed erasures + errors (s=4, e=2, trigger=5)
        //     -> handled by encode_slice_zero_null_noexcept fallback, heals all shards + recovered_* bit-exact!
        for (uint32_t trig : {4u, 5u}) {
            fcodec.arm(FaultInjectCodec::FaultMode::FailPass2InvalidArgs, trig);
            run_correct_case(&fcodec, isa, S, {},
                             {{55u, 0u, 128u, 40u + trig}, {55u, tile, 128u, 41u + trig},
                              {55u, 2u * tile, 128u, 42u + trig}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xB170Bu + trig);
            CHECK(fcodec.encode_slice_calls() >= trig && fcodec.pass2_faults_injected() >= 1u);

            fcodec.arm(FaultInjectCodec::FaultMode::FailPass2InvalidArgs, trig);
            run_correct_case(&fcodec, isa, S, {},
                             {{55u, 0u, 128u, 43u + trig}, {66u, tile, 128u, 44u + trig},
                              {55u, 2u * tile, 128u, 45u + trig}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xB170Cu + trig);
            CHECK(fcodec.encode_slice_calls() >= trig && fcodec.pass2_faults_injected() >= 1u);
        }

        fcodec.arm(FaultInjectCodec::FaultMode::FailPass2InvalidArgs, 5u);
        run_correct_case(&fcodec, isa, S, {0u, 10u, K + 2u, K + 15u},
                         {{55u, 0u, 128u, 51u}, {66u, tile, 128u, 52u}, {55u, 2u * tile, 128u, 53u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xB1716u);
        CHECK(fcodec.encode_slice_calls() >= 5u && fcodec.pass2_faults_injected() >= 1u);

        // (h) BUG-17 Mode-2 aliased writable shard check: when an in-place corrupted shard
        //     aliases a surviving read-only shard, Mode-2 Pass-2 rejects BEFORE mutating 1 byte
        //     and leaves out_report & error_indices[] 100% untouched!
        {
            fcodec.arm(FaultInjectCodec::FaultMode::None);
            cheetah::AlignedBuffer orig_m(static_cast<size_t>(K) * S);
            cheetah::AlignedBuffer par_m(static_cast<size_t>(R) * S);
            fill_random_bytes(orig_m.data(), static_cast<size_t>(K) * S, 0xB170Du);
            std::memcpy(orig_m.data() + S, orig_m.data(), S);
            std::vector<const uint8_t*> ed(K);
            std::vector<uint8_t*> ep(R);
            for (uint32_t j = 0u; j < K; ++j) ed[j] = orig_m.data() + static_cast<size_t>(j) * S;
            for (uint32_t r = 0u; r < R; ++r) ep[r] = par_m.data() + static_cast<size_t>(r) * S;
            CodecWorkspace ews = make_workspace(fcodec, S, false, false);
            orig_m.data()[0] ^= 0x77u;  // Make shard 0's true content differ from shard 1's buffer
            CHECK(fcodec.encode(ed.data(), ep.data(), S, ews, pool) == CodecStatus::Ok);
            std::vector<uint8_t> orig_snap(orig_m.data(), orig_m.data() + static_cast<size_t>(K) * S);
            std::vector<uint8_t> par_snap(par_m.data(), par_m.data() + static_cast<size_t>(R) * S);
            std::vector<void*> op(K), pp(R);
            for (uint32_t j = 0u; j < K; ++j) op[j] = orig_m.data() + static_cast<size_t>(j) * S;
            for (uint32_t r = 0u; r < R; ++r) pp[r] = par_m.data() + static_cast<size_t>(r) * S;
            op[0] = op[1];  // Shard 0 appears as e=1 silent error, aliasing intact shard 1!
            size_t ws_req = 0u;
            CHECK(layout_correct_workspace(&fcodec, K, R, S, ws_req));
            cheetah::AlignedBuffer ws_buf(ws_req);
            uint32_t locs[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
            CheetahErrorReport rep{};
            rep.num_errors = 999u;
            rep.num_erasures = 999u;
            rep.flags_out = 999u;
            rep.max_locations = 4u;
            rep.error_indices = locs;
            const CheetahResult rc = execute_plan_correct(
                &fcodec, K, R, CHEETAH_ENGINE_AUTO, isa, S,
                op.data(), pp.data(), nullptr, nullptr,
                CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req, pool);
            CHECK(rc == CHEETAH_INVALID_ARGUMENT);
            CHECK(rep.num_errors == 999u);
            CHECK(rep.num_erasures == 999u);
            CHECK(rep.flags_out == 999u);
            CHECK(rep.max_locations == 4u);
            CHECK(rep.error_indices == locs);
            for (uint32_t v : locs) CHECK(v == 0xDEADBEEFu);
            CHECK(std::memcmp(orig_m.data(), orig_snap.data(), static_cast<size_t>(K) * S) == 0);
            CHECK(std::memcmp(par_m.data(), par_snap.data(), static_cast<size_t>(R) * S) == 0);
        }
    }

    // 2. DirectGF8 Mode-2 multi-tile (b_tile_cap(4) = 16 MiB => 32 MiB = 2 tiles, 48 MiB = 3 tiles).
    //    Skip 48 MiB x 14 = 672 MiB allocation on 32-bit or under ASan/TSan shadow overhead; run full size in Release!
    if constexpr (sizeof(size_t) >= 8u) {
        if (!under_sanitizer()) {
            const size_t tile = 16u * 1024u * 1024u;
            {
                auto c10_4 = make_codec_for_family(ShardECFamily::DirectGF8, 10u, 4u, false, isa);
                // 2-tile ALGO-06 e=1 (both tiles dirty, and tile-1-only dirty!)
                run_correct_case(c10_4.get(), isa, 2u * tile, {},
                                 {{3u, 0u, 64u, 1u}, {3u, tile + 128u, 64u, 2u}},
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xD201u);
                run_correct_case(c10_4.get(), isa, 2u * tile, {},
                                 {{7u, tile + 4096u, 64u, 3u}},
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xD202u);
                // 2-tile valid split error (tile 0 shard 1, tile 1 shard 2 -> e=2 <= 2!)
                run_correct_case(c10_4.get(), isa, 2u * tile, {},
                                 {{1u, 0u, 128u, 4u}, {2u, tile + 64u, 128u, 5u}},
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, pool, 0xD203u);
                // 3-tile uncorrectable split error (tile 0 shard 1, tile 1 shard 2, tile 2 shard 3 -> e=3 > 2!)
                run_correct_case(c10_4.get(), isa, 3u * tile, {},
                                 {{1u, 0u, 64u, 6u}, {2u, tile, 64u, 7u}, {3u, 2u * tile, 64u, 8u}},
                                 CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 4u, pool, 0xD204u);
            }
            {
                // 16+3 (R=3, e_max=1): 2-tile split error (tile 0 shard 1, tile 1 shard 2 -> e=2 > 1!)
                auto c16_3 = make_codec_for_family(ShardECFamily::DirectGF8, 16u, 3u, false, isa);
                run_correct_case(c16_3.get(), isa, 2u * tile, {},
                                 {{1u, 0u, 64u, 9u}, {2u, tile, 64u, 10u}},
                                 CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 4u, pool, 0xD205u);
            }
        }
    }
}

// ============================================================================
// R2-3B.3 + 3B.5: Exhaustive Root-Finder Correctness Suite & #987 A/B Harness
// ============================================================================

// Zero-encode proxy codec for isolating ShardEC locator stage (syndromes + BM + locate_roots)
// on exact production descriptors (10000+1000, 65537+1000) without masking latency behind
// 65K-shard encode bandwidth.
class ZeroEncodeProxyCodec final : public IErasureCodec {
public:
    ZeroEncodeProxyCodec(const IErasureCodec* inner,
                         const uint8_t* const* cached_enc_par,
                         uint32_t R,
                         size_t S)
        : inner_(inner), cached_enc_par_(cached_enc_par), R_(R), S_(S) {}

    const char* name() const noexcept override { return "ZeroEncodeProxyCodec"; }
    CodecFamily family() const noexcept override { return inner_->family(); }
    const ScheduleConfig& config() const noexcept override { return inner_->config(); }
    size_t min_shard_alignment() const noexcept override { return inner_->min_shard_alignment(); }
    size_t shard_size_granularity() const noexcept override { return inner_->shard_size_granularity(); }
    size_t workspace_bytes(size_t shard_bytes) const noexcept override {
        return inner_->workspace_bytes(shard_bytes);
    }
    size_t verify_workspace_bytes(size_t shard_bytes) const noexcept override {
        return inner_->verify_workspace_bytes(shard_bytes);
    }
    ShardECWireDescriptor describe_shard_ec() const noexcept override {
        return inner_->describe_shard_ec();
    }
    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool) const override {
        return inner_->encode(data_shards, parity_shards, shard_bytes, workspace, pool);
    }
    CodecStatus decode(uint8_t* const* shards,
                       const uint8_t* erased_mask,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool,
                       DecodeMode mode) const override {
        return inner_->decode(shards, erased_mask, shard_bytes, workspace, pool, mode);
    }
    CodecStatus verify_fused(const void* const*,
                             const void* const*,
                             size_t,
                             CodecWorkspace&,
                             bool& out_match,
                             PinnedThreadPool*,
                             bool) const override {
        out_match = false;
        return CodecStatus::Ok;
    }
    CodecStatus encode_slice_zero_null(const void* const*,
                                       size_t byte_offset,
                                       uint8_t* const* dst_par_ptrs,
                                       size_t slice_bytes,
                                       CodecWorkspace&,
                                       PinnedThreadPool*) const override {
        if (byte_offset + slice_bytes > S_) return CodecStatus::InvalidArguments;
        for (uint32_t r = 0u; r < R_; ++r) {
            std::memcpy(dst_par_ptrs[r], cached_enc_par_[r] + byte_offset, slice_bytes);
        }
        return CodecStatus::Ok;
    }

private:
    const IErasureCodec*  inner_ = nullptr;
    const uint8_t* const* cached_enc_par_ = nullptr;
    uint32_t              R_ = 0u;
    size_t                S_ = 0u;
};

// Reusable fast in-place locator/corrector harness (encodes ground truth once, XORs error slots
// in/out in O(e * S) so 32,640 + 10,800 + 500 cases run in seconds even under ASan/TSan!).
struct FastSlotTester {
    const IErasureCodec* codec = nullptr;
    CheetahCpuIsa isa = CHEETAH_ISA_SCALAR;
    PinnedThreadPool* pool = nullptr;
    uint32_t K = 0u, R = 0u, N = 0u;
    size_t S = 64u;
    cheetah::AlignedBuffer orig_truth{};
    cheetah::AlignedBuffer par_truth{};
    cheetah::AlignedBuffer orig_work{};
    cheetah::AlignedBuffer par_work{};
    cheetah::AlignedBuffer rec_orig{};
    cheetah::AlignedBuffer rec_par{};
    cheetah::AlignedBuffer ws_buf{};
    size_t ws_req = 0u;
    std::vector<void*> op{};
    std::vector<void*> pp{};
    std::vector<void*> ro{};
    std::vector<void*> rp{};
    std::vector<uint32_t> locs{};

    FastSlotTester() = default;
    FastSlotTester(const FastSlotTester&) = delete;
    FastSlotTester& operator=(const FastSlotTester&) = delete;

    void verify_all_buffers_match_truth() const {
        if (codec == nullptr) return;
        CHECK(std::memcmp(orig_work.data(), orig_truth.data(), static_cast<size_t>(K) * S) == 0);
        CHECK(std::memcmp(par_work.data(), par_truth.data(), static_cast<size_t>(R) * S) == 0);
    }

    ~FastSlotTester() {
        verify_all_buffers_match_truth();
    }

    void init(const IErasureCodec* c, CheetahCpuIsa isa_in, size_t S_in,
              PinnedThreadPool* pool_in, uint64_t seed) {
        codec = c;
        isa = isa_in;
        pool = pool_in;
        const ShardECWireDescriptor d = c->describe_shard_ec();
        K = d.K;
        R = d.R;
        N = d.N;
        S = S_in;
        orig_truth = cheetah::AlignedBuffer(static_cast<size_t>(K) * S);
        par_truth = cheetah::AlignedBuffer(static_cast<size_t>(R) * S);
        orig_work = cheetah::AlignedBuffer(static_cast<size_t>(K) * S);
        par_work = cheetah::AlignedBuffer(static_cast<size_t>(R) * S);
        rec_orig = cheetah::AlignedBuffer(static_cast<size_t>(K) * S);
        rec_par = cheetah::AlignedBuffer(static_cast<size_t>(R) * S);

        fill_random_bytes(orig_truth.data(), static_cast<size_t>(K) * S, seed);
        std::vector<const uint8_t*> ed(K);
        std::vector<uint8_t*> ep(R);
        for (uint32_t j = 0u; j < K; ++j) ed[j] = orig_truth.data() + static_cast<size_t>(j) * S;
        for (uint32_t r = 0u; r < R; ++r) ep[r] = par_truth.data() + static_cast<size_t>(r) * S;
        CodecWorkspace ews = make_workspace(*c, S, false, false);
        CHECK(c->encode(ed.data(), ep.data(), S, ews, pool) == CodecStatus::Ok);

        std::memcpy(orig_work.data(), orig_truth.data(), static_cast<size_t>(K) * S);
        std::memcpy(par_work.data(), par_truth.data(), static_cast<size_t>(R) * S);

        CHECK(layout_correct_workspace(c, K, R, S, ws_req));
        ws_buf = cheetah::AlignedBuffer(ws_req);

        op.resize(K);
        pp.resize(R);
        ro.assign(K, nullptr);
        rp.assign(R, nullptr);
        for (uint32_t j = 0u; j < K; ++j) op[j] = orig_work.data() + static_cast<size_t>(j) * S;
        for (uint32_t r = 0u; r < R; ++r) pp[r] = par_work.data() + static_cast<size_t>(r) * S;
        locs.resize(std::max<size_t>(16u, static_cast<size_t>(R) + 4u));
    }

    // Injects `err_slots` (with optional uniform-pattern flag for T_0 == 0 cancellation) and
    // `erased_slots`, executes `LOCATE_ONLY` or full `CHEETAH_CORRECT_ALL`, asserts exact slots
    // (and byte-exact repair on full mode), and restores working buffers in O((e + s) * S).
    void check_case(const std::vector<uint32_t>& err_slots,
                    const std::vector<uint32_t>& erased_slots,
                    uint64_t seed,
                    bool full_repair,
                    bool equal_first_two = false,
                    bool collaborative_irs = false) {
        const uint32_t e = static_cast<uint32_t>(err_slots.size());
        const uint32_t s = static_cast<uint32_t>(erased_slots.size());
        std::vector<uint32_t> exp_errs = err_slots;
        std::sort(exp_errs.begin(), exp_errs.end());

        // Apply erasures
        for (uint32_t sl : erased_slots) {
            if (sl < K) {
                op[sl] = nullptr;
                ro[sl] = rec_orig.data() + static_cast<size_t>(sl) * S;
                std::memset(ro[sl], 0xA5, S);
            } else {
                const uint32_t r = sl - K;
                pp[r] = nullptr;
                rp[r] = rec_par.data() + static_cast<size_t>(r) * S;
                std::memset(rp[r], 0x5A, S);
            }
        }
        // Apply corruptions
        for (uint32_t idx = 0u; idx < e; ++idx) {
            const uint32_t sl = err_slots[idx];
            uint8_t* ptr = (sl < K) ? (orig_work.data() + static_cast<size_t>(sl) * S)
                                    : (par_work.data() + static_cast<size_t>(sl - K) * S);
            const uint64_t pseed = (equal_first_two && idx < 2u) ? (seed ^ 0x55AAULL) : (seed + idx * 131u + 1u);
            xor_pattern_bytes(ptr, 0u, S, pseed);
        }

        const uint32_t cap = static_cast<uint32_t>(locs.size());
        std::fill(locs.begin(), locs.begin() + std::min<uint32_t>(cap, e + 4u), 0xDEADBEEFu);
        CheetahErrorReport rep{};
        rep.max_locations = cap;
        rep.error_indices = locs.data();

        const uint32_t flags = (full_repair ? CHEETAH_CORRECT_ALL : CHEETAH_CORRECT_LOCATE_ONLY) | (collaborative_irs ? CHEETAH_CORRECT_COLLABORATIVE_IRS : 0u);
        const CheetahResult rc = execute_plan_correct(
            codec, K, R, CHEETAH_ENGINE_AUTO, isa, S,
            op.data(), pp.data(),
            (s > 0u && full_repair) ? ro.data() : nullptr,
            (s > 0u && full_repair) ? rp.data() : nullptr,
            flags, &rep, ws_buf.data(), ws_req, pool);
        CHECK(rc == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == e);
        CHECK(rep.num_erasures == s);
        CHECK(rep.flags_out == 0u);
        for (uint32_t i = 0u; i < e; ++i) {
            CHECK(locs[i] == exp_errs[i]);
        }
        if (e < cap) CHECK(locs[e] == 0xDEADBEEFu);

        if (full_repair) {
            // Verify BOTH repaired error slots AND every untouched healthy data/parity shard!
            verify_all_buffers_match_truth();
            for (uint32_t sl : erased_slots) {
                if (sl < K) {
                    CHECK(std::memcmp(rec_orig.data() + static_cast<size_t>(sl) * S,
                                      orig_truth.data() + static_cast<size_t>(sl) * S, S) == 0);
                } else {
                    const uint32_t r = sl - K;
                    CHECK(std::memcmp(rec_par.data() + static_cast<size_t>(r) * S,
                                      par_truth.data() + static_cast<size_t>(r) * S, S) == 0);
                }
            }
        } else {
            // LOCATE_ONLY: undo corruptions back to truth and verify zero mutations!
            for (uint32_t idx = 0u; idx < e; ++idx) {
                const uint32_t sl = err_slots[idx];
                uint8_t* ptr = (sl < K) ? (orig_work.data() + static_cast<size_t>(sl) * S)
                                        : (par_work.data() + static_cast<size_t>(sl - K) * S);
                const uint64_t pseed = (equal_first_two && idx < 2u) ? (seed ^ 0x55AAULL) : (seed + idx * 131u + 1u);
                xor_pattern_bytes(ptr, 0u, S, pseed);
            }
            if (static_cast<size_t>(N) * S <= 65536u) {
                verify_all_buffers_match_truth();
            } else {
                // Large-N LOCATE_ONLY: verify corrupted slots untouched immediately; full-buffer
                // check runs on every full_repair/uncorrectable call and in ~FastSlotTester().
                for (uint32_t sl : err_slots) {
                    if (sl < K) {
                        CHECK(std::memcmp(orig_work.data() + static_cast<size_t>(sl) * S,
                                          orig_truth.data() + static_cast<size_t>(sl) * S, S) == 0);
                    } else {
                        const uint32_t r = sl - K;
                        CHECK(std::memcmp(par_work.data() + static_cast<size_t>(r) * S,
                                          par_truth.data() + static_cast<size_t>(r) * S, S) == 0);
                    }
                }
            }
        }
        // Restore erasure pointers
        for (uint32_t sl : erased_slots) {
            if (sl < K) {
                op[sl] = orig_work.data() + static_cast<size_t>(sl) * S;
                ro[sl] = nullptr;
            } else {
                const uint32_t r = sl - K;
                pp[r] = par_work.data() + static_cast<size_t>(r) * S;
                rp[r] = nullptr;
            }
        }
    }

    void check_uncorrectable(const std::vector<uint32_t>& err_slots,
                             const std::vector<uint32_t>& erased_slots,
                             uint64_t seed) {
        for (uint32_t sl : erased_slots) {
            if (sl < K) {
                op[sl] = nullptr;
                ro[sl] = rec_orig.data() + static_cast<size_t>(sl) * S;
                std::memset(ro[sl], 0xA5, S);
            } else {
                const uint32_t r = sl - K;
                pp[r] = nullptr;
                rp[r] = rec_par.data() + static_cast<size_t>(r) * S;
                std::memset(rp[r], 0x5A, S);
            }
        }
        std::vector<uint8_t> err_snaps(err_slots.size() * S);
        for (size_t idx = 0u; idx < err_slots.size(); ++idx) {
            const uint32_t sl = err_slots[idx];
            uint8_t* ptr = (sl < K) ? (orig_work.data() + static_cast<size_t>(sl) * S)
                                    : (par_work.data() + static_cast<size_t>(sl - K) * S);
            xor_pattern_bytes(ptr, 0u, S, seed + idx * 131u + 1u);
            std::memcpy(err_snaps.data() + idx * S, ptr, S);
        }
        CheetahErrorReport rep{};
        rep.max_locations = static_cast<uint32_t>(locs.size());
        rep.error_indices = locs.data();
        const CheetahResult rc = execute_plan_correct(
            codec, K, R, CHEETAH_ENGINE_AUTO, isa, S,
            op.data(), pp.data(),
            erased_slots.empty() ? nullptr : ro.data(),
            erased_slots.empty() ? nullptr : rp.data(),
            CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req, pool);
        CHECK(rc == CHEETAH_UNCORRECTABLE);
        // Zero partial writes on corrupted surviving shards, untouched healthy shards, and erasure targets!
        for (size_t idx = 0u; idx < err_slots.size(); ++idx) {
            const uint32_t sl = err_slots[idx];
            uint8_t* ptr = (sl < K) ? (orig_work.data() + static_cast<size_t>(sl) * S)
                                    : (par_work.data() + static_cast<size_t>(sl - K) * S);
            CHECK(std::memcmp(ptr, err_snaps.data() + idx * S, S) == 0);
            xor_pattern_bytes(ptr, 0u, S, seed + idx * 131u + 1u);
        }
        verify_all_buffers_match_truth();
        for (uint32_t sl : erased_slots) {
            if (sl < K) {
                CHECK(all_bytes_eq(rec_orig.data() + static_cast<size_t>(sl) * S, S, 0xA5u));
                op[sl] = orig_work.data() + static_cast<size_t>(sl) * S;
                ro[sl] = nullptr;
            } else {
                const uint32_t r = sl - K;
                CHECK(all_bytes_eq(rec_par.data() + static_cast<size_t>(r) * S, S, 0x5Au));
                pp[r] = par_work.data() + static_cast<size_t>(r) * S;
                rp[r] = nullptr;
            }
        }
    }
};

std::vector<uint32_t> pick_distinct_slots(uint32_t N,
                                          uint32_t count,
                                          uint64_t& rng,
                                          const std::vector<uint32_t>& forbid = {}) {
    std::vector<uint32_t> out;
    out.reserve(count);
    while (out.size() < count) {
        const uint32_t cand = static_cast<uint32_t>(splitmix64_next(rng) % N);
        if (std::find(out.begin(), out.end(), cand) != out.end()) continue;
        if (std::find(forbid.begin(), forbid.end(), cand) != forbid.end()) continue;
        out.push_back(cand);
    }
    return out;
}

void test_r2_3b_root_finders(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    std::printf("[R2-3B] Testing closed-form L=2/3/4, GF32 Subfield-GCD & Coord-Bit Subspace-GCD...\n");
    uint64_t rng = 0x3B033B05987ULL;

    // 1. Exhaustive ALL 32,640 unordered distinct GF(2^8) pairs (0 <= i < j < 256) on DirectGF8 (248+8)
    {
        auto c248_8 = make_codec_for_family(ShardECFamily::DirectGF8, 248u, 8u, false, isa);
        FastSlotTester ft{};
        ft.init(c248_8.get(), isa, 64u, nullptr, 0x3B8001u);
        uint32_t pair_cnt = 0u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            for (uint32_t j = i + 1u; j < 256u; ++j) {
                ft.check_case({i, j}, {}, 0x900000ULL + pair_cnt, /*full_repair=*/false);
                ++pair_cnt;
            }
        }
        CHECK(pair_cnt == 32640u);
        // 20-seed beyond-radius e = 5 on R = 8 (e_max = 4): drives bogus deg-3/4 locators
        // through solve_monic_cubic / solve_monic_quartic and verifies 0 partial writes!
        for (uint32_t s = 0u; s < 20u; ++s) {
            ft.check_uncorrectable(pick_distinct_slots(256u, 5u, rng), {}, 0x3B8E80ULL + s);
        }
    }

    // 2. 3,600 GF8 cases (1,200 each for e = 2, 3, 4) incl. adversarial corners + mixed erasures
    {
        auto c240_16 = make_codec_for_family(ShardECFamily::DirectGF8, 240u, 16u, false, isa);
        FastSlotTester ft{};
        ft.init(c240_16.get(), isa, 64u, nullptr, 0x3B8002u);

        // e = 2 (1,200): x=0, max=255, cancelling T_0, mixed s in {0..3}, randomized
        uint32_t n2 = 0u;
        ft.check_case({0u, 255u}, {}, 1001u, true); ++n2;
        ft.check_case({0u, 1u}, {}, 1002u, true, /*equal_first_two=*/true); ++n2;
        ft.check_case({5u, 250u}, {0u, 128u, 255u}, 1003u, true); ++n2;
        for (; n2 < 1200u; ++n2) {
            const uint32_t s = n2 % 4u;
            auto er = pick_distinct_slots(256u, s, rng);
            auto err = pick_distinct_slots(256u, 2u, rng, er);
            ft.check_case(err, er, 0x10000ULL + n2, (n2 % 16u) == 0u, (n2 % 7u) == 0u);
        }

        // e = 3 (1,200): x=0 (c==0), p==0 cube-root orbits {a^u, a^0xD7*u, a^0xD6*u}, max=255, mixed s
        uint32_t n3 = 0u;
        // Cube-root orbits (p == a^2 ^ b == 0 in depressed cubic Y^3 = q!)
        for (uint32_t a : {0u, 1u, 0x37u, 0xA5u, 0xFFu}) {
            for (uint32_t u : {1u, 2u, 0x19u, 0x7Eu}) {
                const uint32_t x0 = a ^ u;
                const uint32_t x1 = a ^ gf256_mul(kF4_W, static_cast<uint8_t>(u));
                const uint32_t x2 = a ^ gf256_mul(kF4_W2, static_cast<uint8_t>(u));
                ft.check_case({x0, x1, x2}, {}, 2000u + n3, (n3 % 4u) == 0u);
                ++n3;
            }
        }
        // x == 0 (c == 0) + max coord 255 + parity slots
        ft.check_case({0u, 1u, 255u}, {}, 2500u, true); ++n3;
        ft.check_case({0u, 241u, 254u}, {10u, 245u}, 2501u, true); ++n3;
        for (; n3 < 1200u; ++n3) {
            const uint32_t s = n3 % 4u;
            auto er = pick_distinct_slots(256u, s, rng);
            auto err = pick_distinct_slots(256u, 3u, rng, er);
            ft.check_case(err, er, 0x20000ULL + n3, (n3 % 16u) == 0u, (n3 % 9u) == 0u);
        }

        // e = 4 (1,200): x=0 (d==0), affine 4-sets (a==0 depressed quartic), a!=0 & c==0 (h==0), mixed s
        uint32_t n4 = 0u;
        // Affine 4-sets {x0, x0^u, x0^v, x0^u^v} -> a = x0^x1^x2^x3 == 0!
        for (uint32_t x0 : {0u, 7u, 0x55u, 0xC0u}) {
            for (uint32_t u : {1u, 0x13u, 0x80u}) {
                const uint32_t v = (u == 1u) ? 2u : 1u;
                ft.check_case({x0, x0 ^ u, x0 ^ v, x0 ^ u ^ v}, {}, 3000u + n4, (n4 % 3u) == 0u);
                ++n4;
            }
        }
        // Deliberate a != 0, c == 0 (h = sqrt(c/a) == 0 reciprocal Ferrari path!)
        for (uint32_t k = 0u; k < 20u; ++k) {
            const uint8_t x0 = static_cast<uint8_t>(1u + k * 7u);
            const uint8_t x1 = static_cast<uint8_t>(2u + k * 11u);
            const uint8_t x2 = static_cast<uint8_t>(5u + k * 5u);
            const uint8_t denom = static_cast<uint8_t>(
                gf256_mul(x0, x1) ^ gf256_mul(x0, x2) ^ gf256_mul(x1, x2));
            if (denom == 0u) continue;
            const uint8_t num = gf256_mul(gf256_mul(x0, x1), x2);
            const uint8_t x3 = gf256_mul(num, gf256_inv(denom));
            if (x3 == 0u || x3 == x0 || x3 == x1 || x3 == x2) continue;
            if ((x0 ^ x1 ^ x2 ^ x3) == 0u) continue;
            ft.check_case({x0, x1, x2, x3}, {}, 3500u + n4, (n4 % 4u) == 0u);
            ++n4;
        }
        // d == 0 (x == 0) + max coord 255
        ft.check_case({0u, 17u, 240u, 255u}, {1u, 241u, 254u}, 3900u, true); ++n4;
        for (; n4 < 1200u; ++n4) {
            const uint32_t s = n4 % 4u;
            auto er = pick_distinct_slots(256u, s, rng);
            auto err = pick_distinct_slots(256u, 4u, rng, er);
            ft.check_case(err, er, 0x30000ULL + n4, (n4 % 16u) == 0u, (n4 % 11u) == 0u);
        }

        // Beyond-radius / uncorrectable rejections on GF8 (R=16 => 20 seeds of e=9 / mixed e=8+s=1)
        for (uint32_t s = 0u; s < 20u; ++s) {
            if ((s % 4u) == 0u) {
                auto er = pick_distinct_slots(256u, 1u, rng);
                ft.check_uncorrectable(pick_distinct_slots(256u, 8u, rng, er), er, 0x3B8E01ULL + s);
            } else {
                ft.check_uncorrectable(pick_distinct_slots(256u, 9u, rng), {}, 0x3B8E01ULL + s);
            }
        }

        // Regime1GF8LCH e=3, 4 full repair spot-checks
        auto lch8 = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 192u, 64u, false, isa);
        run_correct_case(lch8.get(), isa, 256u, {0u, 193u},
                         {{1u, 0u, 64u, 11u}, {77u, 64u, 64u, 12u}, {220u, 128u, 64u, 13u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x3B8101u);
        run_correct_case(lch8.get(), isa, 256u, {5u, 195u, 250u},
                         {{2u, 0u, 64u, 21u}, {44u, 64u, 64u, 22u}, {150u, 128u, 64u, 23u}, {240u, 192u, 64u, 24u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x3B8102u);
    }

    // 3. 3,600 GF16 cases (1,200 each for e = 2, 3, 4) across DirectGF16 (300+16) & PhiLCH16 (500+16)
    {
        auto d16 = make_codec_for_family(ShardECFamily::DirectGF16, 300u, 16u, true, isa);
        FastSlotTester ft_d{};
        ft_d.init(d16.get(), isa, 64u, nullptr, 0x3B1601u);
        auto l16 = make_codec_for_family(ShardECFamily::PhiLCH16, 500u, 16u, true, isa);
        FastSlotTester ft_l{};
        ft_l.init(l16.get(), isa, 64u, nullptr, 0x3B1602u);

        // DirectGF16: 600 each for e = 2, 3, 4 (incl. x=0, p=0 cube orbits, affine 4-sets, a!=0 c==0)
        for (uint32_t deg = 2u; deg <= 4u; ++deg) {
            uint32_t done = 0u;
            if (deg == 3u) {
                for (uint16_t a : {uint16_t{0u}, uint16_t{0x0102u}, uint16_t{0x0055u}}) {
                    for (uint16_t u : {uint16_t{1u}, uint16_t{0x0101u}, uint16_t{0x0013u}}) {
                        const uint16_t x0 = static_cast<uint16_t>(a ^ u);
                        const uint16_t x1 = static_cast<uint16_t>(
                            a ^ tower_mul(static_cast<uint16_t>(kF4_W), u, kDefaultTowerAlpha));
                        const uint16_t x2 = static_cast<uint16_t>(
                            a ^ tower_mul(static_cast<uint16_t>(kF4_W2), u, kDefaultTowerAlpha));
                        // Verify depressed-cubic p = s2 ^ s1^2 == 0 under GF(2^8) 0x11D F4 roots!
                        const uint16_t s1 = static_cast<uint16_t>(x0 ^ x1 ^ x2);
                        const uint16_t s2 = static_cast<uint16_t>(
                            tower_mul(x0, x1, kDefaultTowerAlpha) ^
                            tower_mul(x0, x2, kDefaultTowerAlpha) ^
                            tower_mul(x1, x2, kDefaultTowerAlpha));
                        CHECK((s2 ^ tower_mul(s1, s1, kDefaultTowerAlpha)) == 0u);
                        if (x0 < 316u && x1 < 316u && x2 < 316u) {
                            ft_d.check_case({x0, x1, x2}, {}, 0x41000ULL + done, true);
                            ++done;
                        }
                    }
                }
                ft_d.check_case({0u, 150u, 315u}, {1u, 305u}, 0x41100ULL, true);
                ++done;
            } else if (deg == 4u) {
                // Affine 4-sets (a == 0)
                ft_d.check_case({0u, 1u, 256u, 257u}, {}, 0x42000ULL, true); ++done;
                ft_d.check_case({16u, 17u, 272u, 273u}, {0u, 310u}, 0x42001ULL, true); ++done;
                // Deliberate a != 0, c == 0 in GF16!
                for (uint16_t k = 1u; k <= 40u && done < 15u; ++k) {
                    const uint16_t x0 = static_cast<uint16_t>(k);
                    const uint16_t x1 = static_cast<uint16_t>(k + 17u);
                    const uint16_t x2 = static_cast<uint16_t>(k + 73u);
                    const uint16_t denom = static_cast<uint16_t>(
                        tower_mul(x0, x1, kDefaultTowerAlpha) ^
                        tower_mul(x0, x2, kDefaultTowerAlpha) ^
                        tower_mul(x1, x2, kDefaultTowerAlpha));
                    if (denom == 0u) continue;
                    const uint16_t x3 = tower_mul(tower_mul(tower_mul(x0, x1, kDefaultTowerAlpha), x2, kDefaultTowerAlpha),
                                                  tower_inv(denom, kDefaultTowerAlpha), kDefaultTowerAlpha);
                    if (x3 == 0u || x3 >= 316u || x3 == x0 || x3 == x1 || x3 == x2) continue;
                    if ((x0 ^ x1 ^ x2 ^ x3) == 0u) continue;
                    ft_d.check_case({x0, x1, x2, x3}, {}, 0x42100ULL + done, true);
                    ++done;
                }
            }
            for (; done < 600u; ++done) {
                const uint32_t s = done % 4u;
                auto er = pick_distinct_slots(316u, s, rng);
                auto err = pick_distinct_slots(316u, deg, rng, er);
                ft_d.check_case(err, er, 0x43000ULL + deg * 10000u + done, (done % 25u) == 0u);
            }
        }
        for (uint32_t s = 0u; s < 20u; ++s) {
            ft_d.check_uncorrectable(pick_distinct_slots(316u, 9u, rng), {}, 0x3B16E1ULL + s);
        }
        // R = 8 (e_max = 4) 20-seed e = 5 bogus cubic/quartic rejection sweep on DirectGF16
        {
            auto d16_r8 = make_codec_for_family(ShardECFamily::DirectGF16, 300u, 8u, true, isa);
            FastSlotTester ft_r8{};
            ft_r8.init(d16_r8.get(), isa, 64u, nullptr, 0x3B1608u);
            for (uint32_t s = 0u; s < 20u; ++s) {
                ft_r8.check_uncorrectable(pick_distinct_slots(308u, 5u, rng), {}, 0x3B16E8ULL + s);
            }
        }

        // PhiLCH16: 600 each for e = 2, 3, 4 (total GF16 = 3,600!)
        for (uint32_t deg = 2u; deg <= 4u; ++deg) {
            for (uint32_t done = 0u; done < 600u; ++done) {
                const uint32_t s = done % 4u;
                auto er = pick_distinct_slots(516u, s, rng);
                auto err = pick_distinct_slots(516u, deg, rng, er);
                ft_l.check_case(err, er, 0x48000ULL + deg * 10000u + done, (done % 25u) == 0u);
            }
        }
        for (uint32_t s = 0u; s < 20u; ++s) {
            ft_l.check_uncorrectable(pick_distinct_slots(516u, 9u, rng), {}, 0x3B16E2ULL + s);
        }

        // Non-default tower_alpha = 0x21 (Tr(0x21) == 1) on DirectGF16 + PhiLCH16 for e = 2, 3, 4, 8, 16!
        {
            const uint8_t alt_alpha = 0x21u;
            ScheduleConfig sc_d16{};
            sc_d16.family = CodecFamily::Regime0_AffineGFNI;
            sc_d16.N = 340u;
            sc_d16.K = 300u;
            sc_d16.M = 40u;
            sc_d16.symbol_bits = 16u;
            sc_d16.basis.tower_alpha = alt_alpha;
            sc_d16.use_planar_layout = true;
            auto alt_d16 = portable::make_portable_codec(sc_d16, CHEETAH_ISA_SCALAR);
            CHECK(alt_d16->describe_shard_ec().tower_alpha == alt_alpha);
            FastSlotTester ft_ad{};
            ft_ad.init(alt_d16.get(), CHEETAH_ISA_SCALAR, 64u, nullptr, 0x3BA171u);
            ft_ad.check_case({0u, 17u}, {}, 0xA171u, true);
            ft_ad.check_case({1u, 120u, 330u}, {5u}, 0xA172u, true);
            ft_ad.check_case({0u, 33u, 200u, 339u}, {2u, 310u}, 0xA173u, true);
            ft_ad.check_case({1u, 19u, 45u, 88u, 130u, 210u, 301u, 335u}, {}, 0xA174u, true);
            ft_ad.check_case(pick_distinct_slots(340u, 16u, rng), {}, 0xA175u, true);

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
            ScheduleConfig sc_l16 = make_default_regime2b_config(540u, 500u, alt_alpha, true);
#else
            ScheduleConfig sc_l16{};
            sc_l16.family = CodecFamily::Regime2B_TowerLCH;
            sc_l16.N = 540u;
            sc_l16.K = 500u;
            sc_l16.M = 40u;
            sc_l16.symbol_bits = 16u;
            sc_l16.basis.tower_alpha = alt_alpha;
            sc_l16.use_planar_layout = true;
            sc_l16.chunk_bytes = 4096u;
            sc_l16.num_threads = 1u;
#endif
            auto alt_l16 = portable::make_portable_codec(sc_l16, CHEETAH_ISA_SCALAR);
            CHECK(alt_l16->describe_shard_ec().tower_alpha == alt_alpha);
            FastSlotTester ft_al{};
            ft_al.init(alt_l16.get(), CHEETAH_ISA_SCALAR, 64u, nullptr, 0x3BA172u);
            ft_al.check_case({0u, 520u}, {}, 0xA180u, true);
            ft_al.check_case({3u, 250u, 510u}, {}, 0xA181u, true);
            ft_al.check_case({0u, 77u, 310u, 535u}, {10u}, 0xA182u, true);
            ft_al.check_case({2u, 44u, 99u, 180u, 260u, 370u, 490u, 538u}, {}, 0xA184u, true);
            ft_al.check_case(pick_distinct_slots(540u, 16u, rng, {505u}), {505u}, 0xA183u, true);
        }
    }

    // 4. 3,600 GF32 cases (1,200 each for e = 2, 3, 4): 3,540 on PhiLCH32 (300+16) + 60 exterior/conjugate on (65537+20)
    {
        auto l32 = make_codec_for_family(ShardECFamily::PhiLCH32, 300u, 16u, true, isa);
        FastSlotTester ft{};
        ft.init(l32.get(), isa, 64u, nullptr, 0x3B3201u);
        for (uint32_t deg = 2u; deg <= 4u; ++deg) {
            for (uint32_t done = 0u; done < 1180u; ++done) {
                const uint32_t s = done % 4u;
                auto er = pick_distinct_slots(316u, s, rng);
                auto err = pick_distinct_slots(316u, deg, rng, er);
                ft.check_case(err, er, 0x50000ULL + deg * 10000u + done, (done % 40u) == 0u);
            }
        }
        for (uint32_t s = 0u; s < 20u; ++s) {
            ft.check_uncorrectable(pick_distinct_slots(316u, 9u, rng), {}, 0x3B32E1ULL + s);
        }
        // R = 8 (e_max = 4) 20-seed e = 5 bogus cubic/quartic rejection sweep on PhiLCH32
        {
            auto l32_r8 = make_codec_for_family(ShardECFamily::PhiLCH32, 300u, 8u, true, isa);
            FastSlotTester ft_r8{};
            ft_r8.init(l32_r8.get(), isa, 64u, nullptr, 0x3B3208u);
            for (uint32_t s = 0u; s < 20u; ++s) {
                ft_r8.check_uncorrectable(pick_distinct_slots(308u, 5u, rng), {}, 0x3B32E8ULL + s);
            }
        }

        // Exterior & conjugate-pair e = 2, 3, 4 on PhiLCH32 (65537+20, T=32 => slots 65504..65536 map to c = 65536..65568!)
        if constexpr (sizeof(size_t) >= 8u) {
            auto l32_big = make_codec_for_family(ShardECFamily::PhiLCH32, 65537u, 20u, true, isa);
            FastSlotTester ft_b{};
            ft_b.init(l32_big.get(), isa, 64u, pool, 0x3B3202u);
            const uint32_t ext0 = 65536u - 32u;  // data slot 65504 -> c = 65536 (v), 65505 -> c = 65537 (v+1)
            // 20 cases each for e = 2, 3, 4 (total GF32 = 3 * 1,200 = 3,600!)
            for (uint32_t i = 0u; i < 20u; ++i) {
                if (i == 0u) {
                    ft_b.check_case({ext0, ext0 + 1u}, {}, 0x59200u, true);  // exact conjugate pair {v, v+1}!
                } else if (i < 10u) {
                    ft_b.check_case({ext0 + i, ext0 + i + 1u}, {}, 0x59200u + i, false);
                } else {
                    ft_b.check_case({i * 100u, ext0 + (i % 30u)}, {65537u + (i % 20u)}, 0x59200u + i, false);
                }
            }
            for (uint32_t i = 0u; i < 20u; ++i) {
                if (i == 0u) {
                    // 1 interior (c = T+0) + 1 conjugate pair {v, v+1}
                    ft_b.check_case({0u, ext0, ext0 + 1u}, {}, 0x59300u, true);
                } else if (i == 1u) {
                    // 3 exterior coords
                    ft_b.check_case({ext0, ext0 + 2u, ext0 + 5u}, {}, 0x59301u, true);
                } else {
                    auto err = pick_distinct_slots(65557u, 2u, rng, {ext0 + (i % 30u)});
                    err.push_back(ext0 + (i % 30u));
                    ft_b.check_case(err, {}, 0x59300u + i, false);
                }
            }
            for (uint32_t i = 0u; i < 20u; ++i) {
                if (i == 0u) {
                    // 2 exact conjugate pairs {v, v+1} and {v^c2, v^c2^1} -> affine 4-set in exterior GF32!
                    ft_b.check_case({ext0, ext0 + 1u, ext0 + 2u, ext0 + 3u}, {}, 0x59400u, true);
                } else if (i == 1u) {
                    // 2 interior + 1 conjugate pair
                    ft_b.check_case({10u, 65537u, ext0, ext0 + 1u}, {}, 0x59401u, true);
                } else if (i == 2u) {
                    // 4 distinct non-conjugate exterior coords
                    ft_b.check_case({ext0, ext0 + 2u, ext0 + 4u, ext0 + 6u}, {65538u}, 0x59402u, true);
                } else {
                    auto err = pick_distinct_slots(65557u, 3u, rng, {ext0 + (i % 30u)});
                    err.push_back(ext0 + (i % 30u));
                    ft_b.check_case(err, {}, 0x59400u + i, false);
                }
            }
        }
    }

    // 5. 515+ cases across L = 5..128 Coordinate-GCD & GF32 Subfield-GCD + L = 129 LCH-FFT handoff
    //    (DirectGF16, PhiLCH16 HR / LR / Spillover, Regime1GF8LCH Spillover, PhiLCH32 n_dim=10, 17 & 18)
    {
        const uint32_t deg_sweep[] = {5u, 6u, 7u, 8u, 12u, 16u, 24u, 32u, 48u, 64u, 96u, 128u};

        // 5a. DirectGF16 (300+260, N=560 > 256, m=10): 150 cases + e=129 FFT handoff + 8x uncorrectable e=131
        {
            auto d16 = make_codec_for_family(ShardECFamily::DirectGF16, 300u, 260u, true, isa);
            FastSlotTester ft{};
            ft.init(d16.get(), isa, 64u, pool, 0x3B5A01u);
            uint32_t cnt = 0u;
            // Clustered contiguous errors (hits O(1) b_poly == 0 and b_poly == c_j single-side shortcuts!)
            for (uint32_t deg : {5u, 16u, 32u, 64u}) {
                std::vector<uint32_t> lo_err(deg), hi_err(deg);
                for (uint32_t k = 0u; k < deg; ++k) {
                    lo_err[k] = k;
                    hi_err[k] = 560u - deg + k;
                }
                ft.check_case(lo_err, {}, 0x60000u + cnt++, true);
                ft.check_case(hi_err, {}, 0x60000u + cnt++, false);
            }
            for (uint32_t rep = 0u; cnt < 150u; ++rep) {
                const uint32_t deg = deg_sweep[rep % 12u];
                const uint32_t s = (2u * deg + 2u <= 260u) ? (rep % 3u) : 0u;
                auto er = pick_distinct_slots(560u, s, rng);
                auto err = pick_distinct_slots(560u, deg, rng, er);
                // Coprime stride 11 hits every degree in deg_sweep (incl. deg == 128 at rep == 11!)
                ft.check_case(err, er, 0x60100u + cnt, (rep % 11u) == 0u);
                ++cnt;
            }
            // Boundary handoff e = 129 -> Tier 3b LCH-FFT (L > 128)
            ft.check_case(pick_distinct_slots(560u, 129u, rng), {}, 0x60999u, true);
            // Beyond-radius rejection e = 131 on R = 260 (8 deterministic seeds)
            for (uint32_t s = 0u; s < 8u; ++s) {
                ft.check_uncorrectable(pick_distinct_slots(560u, 131u, rng), {}, 0x6099AULL + s);
            }
        }

        // 5b. PhiLCH16 HighRate (500+260), LowRate (100+260), true Spillover (65324+200) & GF8LCH Spillover (150+90)
        {
            auto hr16 = make_codec_for_family(ShardECFamily::PhiLCH16, 500u, 260u, true, isa);
            FastSlotTester ft{};
            ft.init(hr16.get(), isa, 64u, pool, 0x3B5B01u);
            for (uint32_t i = 0u; i < 140u; ++i) {
                const uint32_t deg = deg_sweep[i % 12u];
                const uint32_t s = (2u * deg + 3u <= 260u) ? (i % 4u) : 0u;
                auto er = pick_distinct_slots(760u, s, rng);
                auto err = pick_distinct_slots(760u, deg, rng, er);
                // Coprime stride 11 ensures full_repair exercises every degree incl. deg == 128 (i == 11)
                ft.check_case(err, er, 0x61000u + i, (i % 11u) == 0u);
            }
            ft.check_case(pick_distinct_slots(760u, 129u, rng), {}, 0x61999u, true);
        }
        {
            auto lr16 = make_codec_for_family(ShardECFamily::PhiLCH16, 100u, 260u, true, isa);
            CHECK(!lr16->describe_shard_ec().is_highrate);
            FastSlotTester ft{};
            ft.init(lr16.get(), isa, 64u, pool, 0x3B5B02u);
            for (uint32_t i = 0u; i < 60u; ++i) {
                const uint32_t deg = deg_sweep[i % 12u];
                const uint32_t s = (2u * deg + 2u <= 260u) ? (i % 3u) : 0u;
                auto er = pick_distinct_slots(360u, s, rng);
                auto err = pick_distinct_slots(360u, deg, rng, er);
                ft.check_case(err, er, 0x62000u + i, (i % 11u) == 0u);
            }
        }
        {
            // True PhiLCH16 HighRate spillover (eff_cap=65536, T=256, bulk_k=65280, spill_count=44, MiniLCH!)
            if constexpr (sizeof(size_t) >= 8u) {
                auto sp16 = make_codec_for_family(ShardECFamily::PhiLCH16, 65324u, 200u, true, isa);
                const ShardECWireDescriptor sp_desc = sp16->describe_shard_ec();
                CHECK(sp_desc.has_spillover && sp_desc.spill_count == 44u && sp_desc.bulk_k == 65280u);
                FastSlotTester ft{};
                ft.init(sp16.get(), isa, 64u, pool, 0x3B5B03u);
                const uint32_t sp_degs[] = {5u, 8u, 16u, 32u, 64u, 96u};
                for (uint32_t i = 0u; i < 12u; ++i) {
                    const uint32_t deg = sp_degs[i % 6u];
                    std::vector<uint32_t> err = {sp_desc.bulk_k, sp_desc.bulk_k + sp_desc.spill_count - 1u};
                    auto extra = pick_distinct_slots(65524u, deg - 2u, rng, err);
                    err.insert(err.end(), extra.begin(), extra.end());
                    // Coprime stride 5 covers deg = 5, 96, 64 with full_repair
                    ft.check_case(err, {}, 0x63000u + i, (i % 5u) == 0u);
                }
            }
            // True Regime1GF8LCH spillover (eff_cap=256, T=128, bulk_k=128, spill_count=22)
            auto sp8 = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 150u, 90u, false, isa);
            const ShardECWireDescriptor sp8_desc = sp8->describe_shard_ec();
            CHECK(sp8_desc.has_spillover && sp8_desc.spill_count > 0u);
            FastSlotTester ft8{};
            ft8.init(sp8.get(), isa, 64u, nullptr, 0x3B5B04u);
            for (uint32_t deg : {3u, 4u, 5u, 16u, 32u, 44u}) {
                std::vector<uint32_t> err = {sp8_desc.bulk_k, sp8_desc.bulk_k + sp8_desc.spill_count - 1u};
                auto extra = pick_distinct_slots(240u, deg - 2u, rng, err);
                err.insert(err.end(), extra.begin(), extra.end());
                ft8.check_case(err, {}, 0x63500u + deg, true);
            }
        }

        // 5c. PhiLCH32 n_dim=10 (600+260): 100 cases across e = 5..128 (coprime full_repair) + e = 129 FFT handoff
        {
            auto l32_s = make_codec_for_family(ShardECFamily::PhiLCH32, 600u, 260u, true, isa);
            FastSlotTester ft{};
            ft.init(l32_s.get(), isa, 64u, pool, 0x3B5C01u);
            for (uint32_t i = 0u; i < 100u; ++i) {
                const uint32_t deg = deg_sweep[i % 12u];
                const uint32_t s = (2u * deg + 2u <= 260u) ? (i % 3u) : 0u;
                auto er = pick_distinct_slots(860u, s, rng);
                auto err = pick_distinct_slots(860u, deg, rng, er);
                ft.check_case(err, er, 0x64000u + i, (i % 11u) == 0u);
            }
            ft.check_case(pick_distinct_slots(860u, 129u, rng), {}, 0x64999u, true);
        }

        // 5d. PhiLCH32 n_dim=17 (65537+280, T=512 => slots 65024..65536 map to exterior c = 65536..66048!):
        //     46+ cases covering pure interior, pure exterior, pure conjugate pairs, FULL {<=4, >=5}^3 matrix!
        if constexpr (sizeof(size_t) >= 8u) {
            auto l32_b = make_codec_for_family(ShardECFamily::PhiLCH32, 65537u, 280u, true, isa);
            FastSlotTester ft{};
            ft.init(l32_b.get(), isa, 64u, pool, 0x3B5D01u);
            const uint32_t ext0 = 65536u - 512u;  // slot 65024 -> c = 65536 (v), 65025 -> c = 65537 (v+1)

            // (i) Pure interior (P1 == 0): e in {5, 16, 32, 64, 128} (explicit full_repair at deg == 128!)
            for (uint32_t deg : {5u, 16u, 32u, 64u, 128u}) {
                ft.check_case(pick_distinct_slots(ext0, deg, rng), {}, 0x65000u + deg,
                              deg == 16u || deg == 128u);
            }
            // (ii) Pure non-conjugate exterior (G_16 == 1, all roots in Q_ext): e in {5, 8, 16, 32, 64}
            for (uint32_t deg : {5u, 8u, 16u, 32u, 64u}) {
                std::vector<uint32_t> err(deg);
                for (uint32_t k = 0u; k < deg; ++k) err[k] = ext0 + 2u * k;  // even coords -> 0 conjugate pairs!
                ft.check_case(err, {}, 0x65100u + deg, deg == 8u);
            }
            // (iii) Pure conjugate pairs (P1 == 0, G_int == 1, G_conj == G_16!): e in {6, 8, 12, 16, 32}
            for (uint32_t deg : {6u, 8u, 12u, 16u, 32u}) {
                std::vector<uint32_t> err(deg);
                for (uint32_t k = 0u; k < deg; ++k) err[k] = ext0 + k;  // adjacent (2m, 2m+1) conjugate pairs!
                ft.check_case(err, {}, 0x65200u + deg, deg == 6u || deg == 12u);
            }
            // (iv) Mixed interior + conjugate pairs + non-conjugate exterior exercising ALL 8 {<=4, >=5}^3 cells!
            const std::array<std::array<uint32_t, 3>, 16> mix_specs = {{
                {2u, 2u, 1u},   // SSS deg=5:  G_16(deg 4 -> fails GF16 -> GF32 quartic!), Q_ext(deg 1)
                {1u, 2u, 2u},   // SSS deg=5:  G_16(deg 3 -> fails GF16 -> GF32 cubic!), Q_ext(deg 2)
                {4u, 2u, 2u},   // SSS deg=8:  G_16(deg 6 -> G_int=4, G_conj=2), Q_ext=2
                {6u, 2u, 2u},   // LSS deg=10: G_int=6 (coord-GCD16), G_conj=2 (GF32 quad), Q_ext=2
                {3u, 6u, 3u},   // SLS deg=12: G_int=3 (GF16 cubic), G_conj=6 (coord-GCD32), Q_ext=3
                {8u, 6u, 6u},   // LLL deg=20: ALL THREE >= 5 (coord-GCD16 + coord-GCD32 + coord-GCD32!)
                {14u, 4u, 2u},  // LSS deg=20: realistic mixed + full CORRECT_ALL
                {24u, 4u, 4u},  // LSS deg=32
                {50u, 8u, 6u},  // LLL deg=64
                {110u, 10u, 8u},// LLL deg=128 (explicit full_repair!)
                {10u, 0u, 6u},  // L0L deg=16: interior + non-conj exterior (0 conj pairs)
                {60u, 0u, 4u},  // L0S deg=64: typical 65537+1000 distribution (94% int, 6% ext)
                {2u, 2u, 6u},   // SSL deg=10: G_16(deg 4 -> GF32 quartic), Q_ext(deg 6 -> coord-GCD32)
                {2u, 6u, 6u},   // SLL deg=14: G_int=2, G_conj=6 (coord-GCD32), Q_ext=6 (coord-GCD32)
                {6u, 6u, 2u},   // LLS deg=14: G_int=6 (coord-GCD16), G_conj=6 (coord-GCD32), Q_ext=2
                {6u, 2u, 6u},   // LSL deg=14: G_int=6 (coord-GCD16), G_conj=2 (GF32 quad), Q_ext=6 (coord-GCD32)
            }};
            for (size_t mi = 0u; mi < mix_specs.size(); ++mi) {
                const uint32_t n_int = mix_specs[mi][0];
                const uint32_t n_conj = mix_specs[mi][1];  // even
                const uint32_t n_ext = mix_specs[mi][2];
                std::vector<uint32_t> err = pick_distinct_slots(ext0, n_int, rng);
                for (uint32_t k = 0u; k < n_conj; ++k) err.push_back(ext0 + k);
                for (uint32_t k = 0u; k < n_ext; ++k) err.push_back(ext0 + n_conj + 2u * k);
                const bool full = (mi == 0u || mi == 5u || mi == 6u || mi == 9u || mi == 12u || mi == 14u);
                ft.check_case(err, {}, 0x65300u + static_cast<uint64_t>(mi), full);
            }
            // (v) Mixed erasures (incl. exterior erasure) + random mixed errors + e=129 handoff + 8x uncorrectable e=141
            for (uint32_t i = 0u; i < 15u; ++i) {
                const uint32_t deg = deg_sweep[(i + 2u) % 12u];
                const std::vector<uint32_t> er = (2u * deg + 4u <= 280u)
                                                     ? std::vector<uint32_t>{0u, ext0 + 400u, 65537u, 65540u}
                                                     : std::vector<uint32_t>{};
                auto err = pick_distinct_slots(65817u, deg, rng, er);
                ft.check_case(err, er, 0x65400u + i, i == 0u || deg == 128u);
            }
            ft.check_case(pick_distinct_slots(65817u, 129u, rng), {}, 0x65999u, false);
            for (uint32_t s = 0u; s < 8u; ++s) {
                ft.check_uncorrectable(pick_distinct_slots(65817u, 141u, rng), {}, 0x6599AULL + s);
            }
        }

        // 5e. PhiLCH32 n_dim=18 (131073+32, T=32 => slot ext2=131040 maps to c=0x020000):
        //     Verifies general Frobenius conjugate pairing c' = c ^ ((c >> 16) & 0xFF) for c_hi == 2 (c' = c ^ 2)!
        if constexpr (sizeof(size_t) >= 8u) {
            auto l32_c2 = make_codec_for_family(ShardECFamily::PhiLCH32, 131073u, 32u, true, isa);
            FastSlotTester ft{};
            ft.init(l32_c2.get(), isa, 64u, pool, 0x3B5E01u);
            const uint32_t ext2 = 131072u - 32u;  // c = 0x020000; conjugate ext2+2 -> c' = 0x020002 = c ^ 2
            ft.check_case({ext2, ext2 + 2u}, {}, 0x66001u, true);
            ft.check_case({0u, ext2, ext2 + 2u}, {}, 0x66002u, true);
            ft.check_case({0u, 17u, ext2, ext2 + 2u}, {}, 0x66003u, true);
            ft.check_case({ext2, ext2 + 2u, ext2 + 4u, ext2 + 6u}, {}, 0x66004u, true);
            // 3 pure c_hi == 2 conjugate pairs: (0x20000,0x20002), (0x20001,0x20003), (0x20004,0x20006)
            ft.check_case({ext2, ext2 + 2u, ext2 + 1u, ext2 + 3u, ext2 + 4u, ext2 + 6u}, {}, 0x66005u, true);
            // Mixed: 4 interior + 6 c_hi==2 conjugate pairs + 2 non-conjugate exterior {0x20008, 0x20009}
            ft.check_case({0u, 100u, 5000u, 50000u,
                           ext2, ext2 + 2u, ext2 + 1u, ext2 + 3u, ext2 + 4u, ext2 + 6u,
                           ext2 + 8u, ext2 + 9u},
                          {}, 0x66006u, true);
        }

        // 5f. Multi-threaded Tier 3b coset root search when arena is tight (DirectGF16 300+96, e=65,
        //     work_blks=4 across `pool`) and when q_bytes == 4096 B (PhiLCH32 4096+1024, e=512,
        //     domain=8192 -> work_blks=8 across `pool`)!
        {
            auto d16_96 = make_codec_for_family(ShardECFamily::DirectGF16, 300u, 96u, true, isa);
            FastSlotTester ft_d96{};
            ft_d96.init(d16_96.get(), isa, 128u, pool, 0x3B5F01u);
            ft_d96.check_case(pick_distinct_slots(396u, 65u, rng), {}, 0x67001u, true, false, true);
            ft_d96.check_case(pick_distinct_slots(396u, 65u, rng), {}, 0x67002u, true, false, true);

            auto l32_1k = make_codec_for_family(ShardECFamily::PhiLCH32, 4096u, 1024u, true, isa);
            FastSlotTester ft_l32{};
            ft_l32.init(l32_1k.get(), isa, 128u, pool, 0x3B5F02u);
            ft_l32.check_case(pick_distinct_slots(5120u, 512u, rng), {}, 0x67101u, false);
            ft_l32.check_case(pick_distinct_slots(5120u, 512u, rng), {}, 0x67102u, true);
        }
    }
}

void run_r2_3b_benchmarks(uint64_t seed, uint32_t reps, const char* filter) {
    const CheetahCpuIsa isa = detect_best_host_isa();
    auto want = [&](const char* tag) -> bool {
        return !filter || filter[0] == '\0' || std::strstr(tag, filter) != nullptr;
    };
    std::printf("# R2_3B_BENCH isa=%u seed=%llu reps=%u\n",
                static_cast<unsigned>(isa),
                static_cast<unsigned long long>(seed),
                reps);

    struct ShapeSpec {
        const char* label;
        ShardECFamily fam;
        uint32_t K, R;
    };
    const ShapeSpec shapes[] = {
        {"10000+1000", ShardECFamily::PhiLCH16, 10000u, 1000u},
        {"65537+1000", ShardECFamily::PhiLCH32, 65537u, 1000u},
    };

    auto measure_us = [&](const char* tag, auto&& prep, auto&& fn, auto&& verify) {
        for (int w = 0; w < 3; ++w) {
            prep();
            fn();
            verify();
        }
        std::vector<double> us;
        us.reserve(reps);
        for (uint32_t r = 0u; r < reps; ++r) {
            prep();
            const auto t0 = std::chrono::steady_clock::now();
            fn();
            const auto t1 = std::chrono::steady_clock::now();
            verify();
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(us.begin(), us.end());
        const double med = us[reps / 2u];
        const double p10 = us[reps / 10u];
        const double p90 = us[(reps * 9u) / 10u];
        std::printf("R2_3B %-34s median=%10.2f us  (p10=%9.2f, p90=%9.2f)\n", tag, med, p10, p90);
        std::fflush(stdout);
    };

    for (const auto& sh : shapes) {
        auto codec = make_codec_for_family(sh.fam, sh.K, sh.R, true, isa);
        const uint32_t K = sh.K;
        const uint32_t R = sh.R;
        const uint32_t N = K + R;

        // 1. Isolated locator stage (ZeroEncodeProxyCodec, S=64B) & Real LOCATE_ONLY (S=64B)
        {
            const size_t S = 64u;
            cheetah::AlignedBuffer orig_buf(static_cast<size_t>(K) * S);
            cheetah::AlignedBuffer par_buf(static_cast<size_t>(R) * S);
            cheetah::AlignedBuffer cached_enc(static_cast<size_t>(R) * S);
            std::memset(orig_buf.data(), 0, static_cast<size_t>(K) * S);
            std::memset(par_buf.data(), 0, static_cast<size_t>(R) * S);
            std::vector<void*> op(K), pp(R);
            std::vector<const void*> op_c(K);
            std::vector<uint8_t*> cp_w(R);
            std::vector<const uint8_t*> cp_r(R);
            for (uint32_t j = 0u; j < K; ++j) {
                op[j] = orig_buf.data() + static_cast<size_t>(j) * S;
                op_c[j] = op[j];
            }
            for (uint32_t r = 0u; r < R; ++r) {
                pp[r] = par_buf.data() + static_cast<size_t>(r) * S;
                cp_w[r] = cached_enc.data() + static_cast<size_t>(r) * S;
                cp_r[r] = cached_enc.data() + static_cast<size_t>(r) * S;
            }
            std::vector<void*> flat_shards(N);
            for (uint32_t j = 0u; j < K; ++j) flat_shards[j] = op[j];
            for (uint32_t r = 0u; r < R; ++r) flat_shards[K + r] = pp[r];
            size_t ws_req = 0u;
            CHECK(layout_correct_workspace(codec.get(), K, R, S, ws_req));
            cheetah::AlignedBuffer ws_buf(ws_req);
            CodecWorkspace ews = make_workspace(*codec, S, false, false);
            std::vector<uint32_t> locs(256u);

            for (uint32_t e : {3u, 4u, 16u, 32u, 64u, 128u}) {
                uint64_t rng = seed ^ (static_cast<uint64_t>(K) << 16u) ^ e;
                auto err = pick_distinct_slots(N, e, rng);
                std::vector<uint32_t> exp_err = err;
                std::sort(exp_err.begin(), exp_err.end());
                for (uint32_t idx = 0u; idx < e; ++idx) {
                    const uint32_t sl = err[idx];
                    uint8_t* p = (sl < K) ? (orig_buf.data() + static_cast<size_t>(sl) * S)
                                          : (par_buf.data() + static_cast<size_t>(sl - K) * S);
                    xor_pattern_bytes(p, 0u, S, seed + idx * 97u + 1u);
                }
                CHECK(codec->encode_slice_zero_null(op_c.data(), 0u, cp_w.data(), S, ews, nullptr) == CodecStatus::Ok);
                ZeroEncodeProxyCodec proxy(codec.get(), cp_r.data(), R, S);

                char tag_iso[64], tag_loc[64];
                std::snprintf(tag_iso, sizeof(tag_iso), "iso_loc_%s_S64_e%u", sh.label, e);
                std::snprintf(tag_loc, sizeof(tag_loc), "locate_%s_S64_e%u", sh.label, e);

                if (want(tag_iso)) {
                    CheetahResult last_rc = CHEETAH_UNCORRECTABLE;
                    CheetahErrorReport last_rep{};
                    measure_us(
                        tag_iso,
                        [&]() {
                            std::fill(locs.begin(), locs.begin() + std::min<size_t>(locs.size(), e + 2u), 0xDEADBEEFu);
                            last_rep = CheetahErrorReport{};
                            last_rep.max_locations = static_cast<uint32_t>(locs.size());
                            last_rep.error_indices = locs.data();
                        },
                        [&]() {
                            last_rc = cheetah_core::shard_ec::execute_plan_correct(
                                &proxy, K, R, CHEETAH_ENGINE_AUTO, isa, S,
                                flat_shards.data(), nullptr, /*locate_only=*/true, 0u,
                                &last_rep, ws_buf.data(), ws_req, nullptr);
                        },
                        [&]() {
                            CHECK(last_rc == CHEETAH_SUCCESS && last_rep.num_errors == e);
                            for (uint32_t i = 0u; i < e; ++i) CHECK(locs[i] == exp_err[i]);
                        });
                }
                if (want(tag_loc)) {
                    CheetahResult last_rc = CHEETAH_UNCORRECTABLE;
                    CheetahErrorReport last_rep{};
                    measure_us(
                        tag_loc,
                        [&]() {
                            std::fill(locs.begin(), locs.begin() + std::min<size_t>(locs.size(), e + 2u), 0xDEADBEEFu);
                            last_rep = CheetahErrorReport{};
                            last_rep.max_locations = static_cast<uint32_t>(locs.size());
                            last_rep.error_indices = locs.data();
                        },
                        [&]() {
                            last_rc = cheetah_core::shard_ec::execute_plan_correct(
                                codec.get(), K, R, CHEETAH_ENGINE_AUTO, isa, S,
                                flat_shards.data(), nullptr, /*locate_only=*/true, 0u,
                                &last_rep, ws_buf.data(), ws_req, nullptr);
                        },
                        [&]() {
                            CHECK(last_rc == CHEETAH_SUCCESS && last_rep.num_errors == e);
                            for (uint32_t i = 0u; i < e; ++i) CHECK(locs[i] == exp_err[i]);
                        });
                }

                // Undo errors cleanly
                for (uint32_t idx = 0u; idx < e; ++idx) {
                    const uint32_t sl = err[idx];
                    uint8_t* p = (sl < K) ? (orig_buf.data() + static_cast<size_t>(sl) * S)
                                          : (par_buf.data() + static_cast<size_t>(sl - K) * S);
                    xor_pattern_bytes(p, 0u, S, seed + idx * 97u + 1u);
                }
            }
        }

        // 2. Real End-to-End `cheetah_plan_correct` (S = 256B, 4096B, 65536B) on 1T!
        const size_t e2e_sizes[] = {256u, 4096u, 65536u};
        for (size_t S : e2e_sizes) {
            // For S = 65536B on 65537+1000 (~4.3 GB), run control e in {1, 2, 16}; on 10000+1000 run full sweep.
            std::vector<uint32_t> es;
            if (S == 65536u && K > 20000u) {
                continue;  // Control S=65536B measured on 10000+1000 (~720 MB) to stay comfortably in RAM/L3
            } else if (S == 65536u) {
                es = {1u, 2u, 16u, 64u};
            } else {
                es = {1u, 2u, 16u, 32u, 64u};
            }

            // Skip allocating large buffers if none of this shape's tags match --filter
            bool any_wanted = false;
            for (uint32_t e : es) {
                char tag[64];
                std::snprintf(tag, sizeof(tag), "e2e_%s_S%zu_e%u", sh.label, S, e);
                if (want(tag)) any_wanted = true;
            }
            if (!any_wanted) continue;

            cheetah::AlignedBuffer orig_buf(static_cast<size_t>(K) * S);
            cheetah::AlignedBuffer par_buf(static_cast<size_t>(R) * S);
            std::memset(orig_buf.data(), 0, static_cast<size_t>(K) * S);
            std::memset(par_buf.data(), 0, static_cast<size_t>(R) * S);
            std::vector<void*> flat_shards(N);
            for (uint32_t j = 0u; j < K; ++j) flat_shards[j] = orig_buf.data() + static_cast<size_t>(j) * S;
            for (uint32_t r = 0u; r < R; ++r) flat_shards[K + r] = par_buf.data() + static_cast<size_t>(r) * S;
            size_t ws_req = 0u;
            CHECK(layout_correct_workspace(codec.get(), K, R, S, ws_req));
            cheetah::AlignedBuffer ws_buf(ws_req);
            std::vector<uint32_t> locs(256u);

            for (uint32_t e : es) {
                char tag[64];
                std::snprintf(tag, sizeof(tag), "e2e_%s_S%zu_e%u", sh.label, S, e);
                if (!want(tag)) continue;

                uint64_t rng = seed ^ (static_cast<uint64_t>(K) << 16u) ^ (static_cast<uint64_t>(S) << 8u) ^ e;
                auto err = pick_distinct_slots(N, e, rng);
                std::vector<uint32_t> exp_err = err;
                std::sort(exp_err.begin(), exp_err.end());
                auto corrupt_once = [&]() {
                    for (uint32_t idx = 0u; idx < e; ++idx) {
                        const uint32_t sl = err[idx];
                        uint8_t* p = (sl < K) ? (orig_buf.data() + static_cast<size_t>(sl) * S)
                                              : (par_buf.data() + static_cast<size_t>(sl - K) * S);
                        xor_pattern_bytes(p, 0u, S, seed + idx * 97u + 1u);
                    }
                };
                // Warmup + timed reps (0 timed heap allocations: flat_shards hoisted outside timer!)
                for (int w = 0; w < 3; ++w) {
                    corrupt_once();
                    std::fill(locs.begin(), locs.begin() + std::min<size_t>(locs.size(), e + 2u), 0xDEADBEEFu);
                    CheetahErrorReport rep{};
                    rep.max_locations = static_cast<uint32_t>(locs.size());
                    rep.error_indices = locs.data();
                    CHECK(cheetah_core::shard_ec::execute_plan_correct(
                              codec.get(), K, R, CHEETAH_ENGINE_AUTO, isa, S,
                              flat_shards.data(), nullptr, /*locate_only=*/false,
                              CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req, nullptr) == CHEETAH_SUCCESS);
                    CHECK(rep.num_errors == e);
                    for (uint32_t i = 0u; i < e; ++i) CHECK(locs[i] == exp_err[i]);
                }
                // Verify E2E warmup restored all-zero ground truth byte-for-byte
                CHECK(all_bytes_eq(orig_buf.data(), static_cast<size_t>(K) * S, 0u));
                CHECK(all_bytes_eq(par_buf.data(), static_cast<size_t>(R) * S, 0u));
                const uint32_t eff_reps = (S == 65536u) ? std::min<uint32_t>(reps, 11u) : reps;
                std::vector<double> us;
                us.reserve(eff_reps);
                for (uint32_t r = 0u; r < eff_reps; ++r) {
                    corrupt_once();
                    std::fill(locs.begin(), locs.begin() + std::min<size_t>(locs.size(), e + 2u), 0xDEADBEEFu);
                    CheetahErrorReport rep{};
                    rep.max_locations = static_cast<uint32_t>(locs.size());
                    rep.error_indices = locs.data();
                    const auto t0 = std::chrono::steady_clock::now();
                    const CheetahResult rc = cheetah_core::shard_ec::execute_plan_correct(
                        codec.get(), K, R, CHEETAH_ENGINE_AUTO, isa, S,
                        flat_shards.data(), nullptr, /*locate_only=*/false,
                        CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req, nullptr);
                    const auto t1 = std::chrono::steady_clock::now();
                    CHECK(rc == CHEETAH_SUCCESS && rep.num_errors == e);
                    for (uint32_t i = 0u; i < e; ++i) CHECK(locs[i] == exp_err[i]);
                    us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                }
                std::sort(us.begin(), us.end());
                std::printf("R2_3B %-34s median=%10.2f us  (p10=%9.2f, p90=%9.2f)\n",
                            tag, us[eff_reps / 2u], us[eff_reps / 10u], us[(eff_reps * 9u) / 10u]);
                std::fflush(stdout);
            }
        }
    }
}

// ============================================================================
// Group 5 (T5.2 / XFER-11 & TSan): Multi-Thread Parity & Concurrent Stress
// ============================================================================
void test_t52_xfer11_and_tsan_concurrency(CheetahCpuIsa isa) {
    std::printf("[T5.2] Testing XFER-11 multi-thread parity & concurrent TSan stress...\n");
    const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    const uint32_t n4 = std::min<uint32_t>(4u, hw);
    const uint32_t n8 = std::min<uint32_t>(8u, hw);
    PinnedThreadPool pool4(n4);
    PinnedThreadPool pool8(n8);

    // 1T == 4T == 8T bit-exact across small (serial-capped) and large (multi-CCD) stripes
    {
        auto c10_4 = make_codec_for_family(ShardECFamily::DirectGF8, 10u, 4u, false, isa);
        for (size_t S : {size_t{65536u}, size_t{1048576u}}) {
            for (PinnedThreadPool* p : {static_cast<PinnedThreadPool*>(nullptr), &pool4, &pool8}) {
                run_correct_case(c10_4.get(), isa, S, {}, {{4u, 0u, 0u, 801u}},
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, p, 0x7101u + S);
                run_correct_case(c10_4.get(), isa, S, {}, {{1u, 0u, 0u, 802u}, {8u, 0u, 0u, 803u}},
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, p, 0x7102u + S);
            }
        }
    }
    {
        auto c192 = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 192u, 64u, false, isa);
        for (PinnedThreadPool* p : {static_cast<PinnedThreadPool*>(nullptr), &pool4, &pool8}) {
            run_correct_case(c192.get(), isa, 65536u, {}, {{50u, 0u, 0u, 810u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, p, 0x7103u);
            std::vector<CorruptionSpec> e20;
            for (uint32_t i = 0u; i < 20u; ++i) e20.push_back({i * 4u, 0u, 0u, 820u + i});
            run_correct_case(c192.get(), isa, 65536u, {}, e20,
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 24u, p, 0x7104u);
        }
    }

    // Concurrent independent callers sharing immutable codecs (TSan race check, incl. R2-3B L=3,4,16!)
    {
        auto shared_direct = make_codec_for_family(ShardECFamily::DirectGF8, 10u, 4u, false, isa);
        auto shared_lch = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 192u, 64u, false, isa);
        auto shared_lch16 = make_codec_for_family(ShardECFamily::PhiLCH16, 300u, 40u, true, isa);
        auto shared_lch32 = make_codec_for_family(ShardECFamily::PhiLCH32, 300u, 40u, true, isa);
        std::vector<std::thread> threads;
        const uint32_t num_callers = 4u;
        threads.reserve(num_callers);
        for (uint32_t t = 0u; t < num_callers; ++t) {
            threads.emplace_back([&, t]() {
                PinnedThreadPool local_pool(std::min<uint32_t>(2u, hw));
                PinnedThreadPool* p = (t & 1u) ? &local_pool : nullptr;
                for (uint32_t iter = 0u; iter < 3u; ++iter) {
                    run_correct_case(shared_direct.get(), isa, 65536u, {},
                                     {{(t + iter) % 14u, 0u, 0u, 900u + t * 10u + iter}},
                                     CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, p, 0x9000u + t);
                    run_correct_case(shared_lch.get(), isa, 4096u, {},
                                     {{t * 5u, 0u, 0u, 950u + iter}, {t * 5u + 1u, 0u, 0u, 960u + iter}},
                                     CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 4u, p, 0x9100u + t);
                }
                // Concurrent R2-3B Tier 2b (L=3), Tier 2c (L=4), and Tier 3c (L=16) on PhiLCH16 & PhiLCH32!
                const uint32_t base = t * 17u + 1u;
                run_correct_case(shared_lch16.get(), isa, 256u, {},
                                 {{base, 0u, 64u, 1101u + t},
                                  {base + 60u, 0u, 64u, 1102u + t},
                                  {300u + t, 0u, 64u, 1103u + t}},
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, p, 0x9200u + t);
                run_correct_case(shared_lch32.get(), isa, 256u, {},
                                 {{base, 0u, 64u, 1201u + t},
                                  {base + 40u, 0u, 64u, 1202u + t},
                                  {base + 110u, 0u, 64u, 1203u + t},
                                  {310u + t, 0u, 64u, 1204u + t}},
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, p, 0x9300u + t);
                std::vector<CorruptionSpec> c16;
                c16.reserve(16u);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    c16.push_back({(t * 7u + k * 21u) % 340u, 0u, 64u, 1300u + t * 32u + k});
                }
                const IErasureCodec* c_big = (t & 1u) ? shared_lch32.get() : shared_lch16.get();
                run_correct_case(c_big, isa, 256u, {}, c16,
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 20u, p, 0x9400u + t);
            });
        }
        for (auto& th : threads) th.join();

        // Concurrent NW-6 (Transposed Spectral `U^T`) shared-codec stress across GF16 & GF32!
        auto shared_nw6_16 = make_codec_for_family(ShardECFamily::PhiLCH16, 1000u, 100u, true, isa);
        auto shared_nw6_32 = std::make_unique<Regime2BTowerLCH32>(
            make_regime2b32_config(512u, 460u), best_r2b32_kernels(isa), false, 512u);
        CHECK(shared_nw6_32->describe_shard_ec().is_highrate &&
              shared_nw6_32->describe_shard_ec().has_spillover);
        threads.clear();
        for (uint32_t t = 0u; t < num_callers; ++t) {
            threads.emplace_back([&, t]() {
                PinnedThreadPool local_pool(std::min<uint32_t>(4u, hw));
                PinnedThreadPool* p = (t & 1u) ? &local_pool : nullptr;
                // PhiLCH16 1000+100: e=34 data + 6 parities (incl. prefix holes -> c > 2)
                std::vector<CorruptionSpec> c16_nw6;
                for (uint32_t k = 0u; k < 34u; ++k) {
                    c16_nw6.push_back({(t * 13u + k * 29u) % 1000u, 0u, 0u, 1400u + t * 64u + k});
                }
                for (uint32_t k = 0u; k < 6u; ++k) {
                    c16_nw6.push_back({1000u + k * 3u + (t % 2u), 0u, 0u, 1500u + t * 16u + k});
                }
                run_correct_case(shared_nw6_16.get(), isa, 4096u, {}, c16_nw6,
                                 (t & 1u) ? CHEETAH_CORRECT_ALL : CHEETAH_CORRECT_DATA_ONLY,
                                 true, CHEETAH_SUCCESS, 50u, p, 0x9500u + t);

                // PhiLCH32 460+52 (Spillover + 64B quarter-lane tail S=320): e=22 incl. spillover
                std::vector<CorruptionSpec> c32_nw6;
                for (uint32_t k = 0u; k < 18u; ++k) {
                    c32_nw6.push_back({(t * 7u + k * 23u) % 448u, 0u, 0u, 1600u + t * 64u + k});
                }
                c32_nw6.push_back({450u + t, 0u, 0u, 1700u + t});
                c32_nw6.push_back({460u + t, 0u, 0u, 1710u + t});
                run_correct_case(shared_nw6_32.get(), isa, 320u, {}, c32_nw6,
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 26u, p, 0x9600u + t);
            });
        }
        for (auto& th : threads) th.join();
    }
}

// ============================================================================
// Group 6 (NW-3 / R2-3B-MultiRow): Narrow-Prefix e = 2..4 Adversarial Suite
// ============================================================================
void test_nw3_multirow_adversarial(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    std::printf("[NW-3] Testing narrow-prefix MultiRow e=2..4 adversarial suite...\n");

    struct ShapeCfg {
        ShardECFamily fam;
        uint32_t K;
        uint32_t R;
        size_t S;
        bool planar;
    };
    const ShapeCfg shapes[] = {
        {ShardECFamily::DirectGF8,     16u,  12u, 1024u, false},
        {ShardECFamily::DirectGF16,    300u, 40u, 1024u, true},
        {ShardECFamily::DirectGF16,    300u, 40u, 1024u, false},
        {ShardECFamily::Regime1GF8LCH, 192u, 64u, 4096u, false},  // HR No-Spill
        {ShardECFamily::Regime1GF8LCH, 200u, 56u, 4096u, false},  // HR Spillover
        {ShardECFamily::PhiLCH16,      300u, 40u, 4096u, true},   // HR No-Spill
        {ShardECFamily::PhiLCH16,      970u, 54u, 1024u, true},   // HR Spillover
        {ShardECFamily::PhiLCH16,      64u, 200u, 1024u, true},   // LR Spillover
        {ShardECFamily::PhiLCH32,      300u, 40u, 4096u, true},   // HR No-Spill
        {ShardECFamily::PhiLCH32,      460u, 52u,  320u, true},   // HR Spillover + 64B tail!
        {ShardECFamily::PhiLCH32,      40u, 100u,  192u, true},   // LR + 64B tail!
    };

    for (size_t si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const auto& sh = shapes[si];
        auto codec = make_codec_for_family(sh.fam, sh.K, sh.R, sh.planar, isa);
        const uint32_t K = sh.K, R = sh.R;
        const size_t S = sh.S;
        const uint64_t base_seed = 0x3B0000u + si * 0x1000u;

        // 1. Rank-1 proportional errors (all e=2,3,4 slots XORed with IDENTICAL bytes -> rank 1!)
        for (uint32_t e = 2u; e <= 4u; ++e) {
            std::vector<CorruptionSpec> corrs;
            const uint32_t cand_slots[4] = {0u, K / 3u, K - 1u, K + R - 1u};
            for (uint32_t i = 0u; i < e; ++i) {
                corrs.push_back({cand_slots[i], 0u, 0u, 0x7777u + si * 10u + e});  // identical seed!
            }
            run_correct_case(codec.get(), isa, S, {}, corrs,
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, base_seed + e);
        }

        // 2. Rank-2 deficient e=3,4 (slot 2 == slot 0 ^ slot 1 across every lane!)
        {
            const uint32_t s0 = 1u, s1 = K / 2u, s2 = K - 1u, s3 = K + R - 1u;
            // Construct rank-2 by XORing slot s2 with BOTH s0's pattern and s1's pattern.
            auto run_rank2 = [&](bool include_fourth) {
                cheetah::AlignedBuffer orig_truth(static_cast<size_t>(K) * S);
                cheetah::AlignedBuffer par_truth(static_cast<size_t>(R) * S);
                fill_random_bytes(orig_truth.data(), static_cast<size_t>(K) * S, base_seed + 100u + include_fourth);
                std::vector<const uint8_t*> ed(K);
                std::vector<uint8_t*> ep(R);
                for (uint32_t j = 0u; j < K; ++j) ed[j] = orig_truth.data() + static_cast<size_t>(j) * S;
                for (uint32_t r = 0u; r < R; ++r) ep[r] = par_truth.data() + static_cast<size_t>(r) * S;
                CodecWorkspace ews = make_workspace(*codec, S, false, false);
                CHECK(codec->encode(ed.data(), ep.data(), S, ews, pool) == CodecStatus::Ok);

                cheetah::AlignedBuffer orig_w(static_cast<size_t>(K) * S);
                cheetah::AlignedBuffer par_w(static_cast<size_t>(R) * S);
                std::memcpy(orig_w.data(), orig_truth.data(), static_cast<size_t>(K) * S);
                std::memcpy(par_w.data(), par_truth.data(), static_cast<size_t>(R) * S);
                xor_pattern_bytes(orig_w.data() + static_cast<size_t>(s0) * S, 0u, S, 0xA101u + si);
                xor_pattern_bytes(orig_w.data() + static_cast<size_t>(s1) * S, 0u, S, 0xA202u + si);
                xor_pattern_bytes(orig_w.data() + static_cast<size_t>(s2) * S, 0u, S, 0xA101u + si);
                xor_pattern_bytes(orig_w.data() + static_cast<size_t>(s2) * S, 0u, S, 0xA202u + si);
                if (include_fourth) {
                    xor_pattern_bytes(par_w.data() + static_cast<size_t>(s3 - K) * S, 0u, S, 0xA101u + si);
                }
                std::vector<void*> op(K), pp(R);
                for (uint32_t j = 0u; j < K; ++j) op[j] = orig_w.data() + static_cast<size_t>(j) * S;
                for (uint32_t r = 0u; r < R; ++r) pp[r] = par_w.data() + static_cast<size_t>(r) * S;
                size_t ws_req = 0u;
                CHECK(layout_correct_workspace(codec.get(), K, R, S, ws_req));
                cheetah::AlignedBuffer ws_buf(ws_req);
                std::vector<uint32_t> locs(8u, 0xDEADBEEFu);
                CheetahErrorReport rep{};
                rep.max_locations = 8u;
                rep.error_indices = locs.data();
                CHECK(execute_plan_correct(codec.get(), K, R, CHEETAH_ENGINE_AUTO, isa, S,
                                           op.data(), pp.data(), nullptr, nullptr,
                                           CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req, pool) == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == (include_fourth ? 4u : 3u));
                CHECK(std::memcmp(orig_w.data(), orig_truth.data(), static_cast<size_t>(K) * S) == 0);
                CHECK(std::memcmp(par_w.data(), par_truth.data(), static_cast<size_t>(R) * S) == 0);
            };
            run_rank2(false);
            run_rank2(true);
        }

        // 3. Disjoint-lane errors (e = 2, 3, 4 on completely non-overlapping byte slices incl. final 64B tail!)
        if (S >= 192u) {
            const size_t seg = (S >= 320u) ? size_t{64u} : size_t{32u};
            run_correct_case(codec.get(), isa, S, {},
                             {{0u, 0u, seg, 0xD101u + si},
                              {K - 1u, S - 64u, 64u, 0xD102u + si}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, base_seed + 200u);
            run_correct_case(codec.get(), isa, S, {},
                             {{0u, 0u, seg, 0xD201u + si},
                              {K / 2u, 64u, seg, 0xD202u + si},
                              {K + R - 1u, S - 64u, 64u, 0xD203u + si}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, base_seed + 201u);
            if (S >= 320u) {
                run_correct_case(codec.get(), isa, S, {},
                                 {{0u, 0u, 64u, 0xD301u + si},
                                  {1u, 64u, 64u, 0xD302u + si},
                                  {K - 1u, 128u, 64u, 0xD303u + si},
                                  {K + R - 1u, S - 64u, 64u, 0xD304u + si}},
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, base_seed + 202u);
            }
        }

        // 4. Corrupted parities OUTSIDE narrow prefix `B` (`r >= 8`):
        //    (a) pure outside-prefix parity errors (u = 0 data errors)
        //    (b) mixed data + prefix parity (r = 0) + outside-prefix parities
        if (R >= 12u) {
            run_correct_case(codec.get(), isa, S, {},
                             {{K + 9u, 0u, 0u, 0xE101u + si},
                              {K + R - 1u, 0u, 0u, 0xE102u + si}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, base_seed + 300u);
            run_correct_case(codec.get(), isa, S, {},
                             {{0u, 0u, 0u, 0xE201u + si},
                              {K, 0u, 0u, 0xE202u + si},
                              {K + 9u, 0u, 0u, 0xE203u + si},
                              {K + R - 1u, 0u, 0u, 0xE204u + si}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, base_seed + 301u);
            // DATA_ONLY mode with mixed data + outside-prefix parity
            run_correct_case(codec.get(), isa, S, {},
                             {{0u, 0u, 0u, 0xE301u + si},
                              {K / 2u, 0u, 0u, 0xE302u + si},
                              {K + R - 1u, 0u, 0u, 0xE303u + si}},
                             CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 8u, pool, base_seed + 302u);
        }

        // 5. Mixed data + parity erasures (incl. erased prefix parities r=0,1!) + e=2..4 errors
        if (R >= 12u) {
            run_correct_case(codec.get(), isa, S,
                             {2u, K, K + 1u},
                             {{0u, 0u, 0u, 0xF101u + si},
                              {K - 1u, 0u, 0u, 0xF102u + si},
                              {K + R - 1u, 0u, 0u, 0xF103u + si}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, base_seed + 400u);
        }
    }

    // 6. Outside-prefix parity burst > 8 (exceeds NW-3 outside-prefix cap -> clean Tier-3 fallback!)
    {
        auto c192 = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 192u, 64u, false, isa);
        std::vector<CorruptionSpec> c_par12;
        c_par12.push_back({5u, 0u, 0u, 0x8801u});
        c_par12.push_back({100u, 0u, 0u, 0x8802u});
        for (uint32_t k = 0u; k < 12u; ++k) {
            c_par12.push_back({192u + 16u + k * 3u, 0u, 0u, 0x8810u + k});
        }
        run_correct_case(c192.get(), isa, 4096u, {}, c_par12,
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 20u, pool, 0x3B9001u);
    }

    // 7. GF32 S = 64B (pure 64B quarter-lane tail, 0 full 128B packets!) + capped-parent PhiLCH32 Spillover
    {
        auto c32 = make_codec_for_family(ShardECFamily::PhiLCH32, 300u, 40u, true, isa);
        run_correct_case(c32.get(), isa, 64u, {1u, 300u},
                         {{0u, 0u, 64u, 0x6401u}, {150u, 0u, 64u, 0x6401u}, {339u, 0u, 64u, 0x6403u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x3B6400u);

        auto c32_sp = std::make_unique<Regime2BTowerLCH32>(
            make_regime2b32_config(512u, 460u), best_r2b32_kernels(isa), false, 512u);
        CHECK(c32_sp->describe_shard_ec().is_highrate && c32_sp->describe_shard_ec().has_spillover);
        run_correct_case(c32_sp.get(), isa, 320u, {460u},
                         {{0u, 0u, 64u, 0x6411u}, {448u, 64u, 64u, 0x6411u},
                          {459u, 128u, 64u, 0x6413u}, {511u, 256u, 64u, 0x6414u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x3B6410u);
    }

    // 8. Split-tile Mode-1 (S = 192 KiB = 3 tiles) & Mode-2 (S = 2 MiB = 2 tiles):
    //    - Tile 0 passes NW-3 (e=2), Tile 1 adds 3rd data error -> backfill/handoff!
    //    - Tile 0 passes NW-3 (e=2 data), Tile 1 adds outside-prefix parity r=50!
    //    - Tile 0 clean, Tile 1 has e=3 rank-1!
    {
        auto c192 = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 192u, 64u, false, isa);
        const size_t s_m1 = 196608u;
        run_correct_case(c192.get(), isa, s_m1, {},
                         {{3u, 0u, 65536u, 0x5101u},
                          {90u, 0u, 131072u, 0x5102u},
                          {180u, 65536u, 65536u, 0x5103u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x3B5100u);
        run_correct_case(c192.get(), isa, s_m1, {},
                         {{10u, 0u, 65536u, 0x5201u},
                          {120u, 0u, 65536u, 0x5202u},
                          {192u + 50u, 65536u, 65536u, 0x5203u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x3B5200u);
        run_correct_case(c192.get(), isa, s_m1, {},
                         {{0u, 65536u, 65536u, 0x5301u},
                          {77u, 65536u, 65536u, 0x5301u},
                          {192u + 40u, 65536u, 65536u, 0x5301u}},
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x3B5300u);

        if constexpr (sizeof(size_t) >= 8u) {
            const size_t tile2 = 1024u * 1024u;
            run_correct_case(c192.get(), isa, 2u * tile2, {5u, 192u},
                             {{2u, 0u, 128u, 0x5401u},
                              {88u, 0u, 128u, 0x5402u},
                              {170u, tile2 + 64u, 128u, 0x5403u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x3B5400u);
            run_correct_case(c192.get(), isa, 2u * tile2, {},
                             {{4u, 0u, 128u, 0x5501u},
                              {64u, 0u, 128u, 0x5502u},
                              {192u + 55u, tile2, 128u, 0x5503u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0x3B5500u);
        }
    }

    // 9. Beyond-radius uncorrectable rejection + zero-mutation atomicity + ambiguity witness
    {
        // R = 8 (e_max = 4): inject e = 5 (2e > R) AND e = 3, s = 3 (2e + s = 9 > 8) -> ZERO mutation!
        auto c16_8 = make_codec_for_family(ShardECFamily::DirectGF8, 16u, 8u, false, isa);
        run_correct_case(c16_8.get(), isa, 1024u, {},
                         {{0u, 0u, 0u, 0xB01u}, {3u, 0u, 0u, 0xB02u}, {7u, 0u, 0u, 0xB03u},
                          {11u, 0u, 0u, 0xB04u}, {15u, 0u, 0u, 0xB05u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 8u, pool, 0x3BB001u);
        run_correct_case(c16_8.get(), isa, 1024u, {1u, 16u, 17u},
                         {{0u, 0u, 0u, 0xB11u}, {5u, 0u, 0u, 0xB12u}, {10u, 0u, 0u, 0xB13u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 8u, pool, 0x3BB002u);

        // R = 9 (odd, e_max = 4): inject e = 5 -> ZERO mutation!
        auto c16_9 = make_codec_for_family(ShardECFamily::DirectGF8, 16u, 9u, false, isa);
        run_correct_case(c16_9.get(), isa, 1024u, {},
                         {{0u, 0u, 0u, 0xB21u}, {2u, 0u, 0u, 0xB22u}, {6u, 0u, 0u, 0xB23u},
                          {12u, 0u, 0u, 0xB24u}, {24u, 0u, 0u, 0xB25u}},
                         CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 8u, pool, 0x3BB003u);

        // R = 16 (e_max = 8): inject e = 9 -> ZERO mutation on PhiLCH16!
        auto c16_lch = make_codec_for_family(ShardECFamily::PhiLCH16, 200u, 16u, true, isa);
        std::vector<CorruptionSpec> c9;
        for (uint32_t k = 0u; k < 9u; ++k) c9.push_back({k * 20u, 0u, 0u, 0xB30u + k});
        run_correct_case(c16_lch.get(), isa, 1024u, {}, c9,
                         CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 12u, pool, 0x3BB004u);

        // Documented beyond-radius ambiguity witness (R = 8 = 2h, h = 4):
        // A weight-(R+1)=9 codeword delta differs on {data 0, par 0..7}. Flipping h+1=5 of those
        // 9 slots yields distance 5 from truth and distance 4 <= h from the alternate codeword!
        // Bounded-distance decoding MUST deterministically converge to that exact distance-4 codeword.
        const size_t S = 256u;
        cheetah::AlignedBuffer d_alt(16u * S), p_alt(8u * S);
        std::memset(d_alt.data(), 0, 16u * S);
        xor_pattern_bytes(d_alt.data(), 0u, S, 0xA4B1u);  // nonzero only on data slot 0
        std::vector<const uint8_t*> ed(16u);
        std::vector<uint8_t*> ep(8u);
        for (uint32_t j = 0u; j < 16u; ++j) ed[j] = d_alt.data() + static_cast<size_t>(j) * S;
        for (uint32_t r = 0u; r < 8u; ++r) ep[r] = p_alt.data() + static_cast<size_t>(r) * S;
        CodecWorkspace ews = make_workspace(*c16_8, S, false, false);
        CHECK(c16_8->encode(ed.data(), ep.data(), S, ews, nullptr) == CodecStatus::Ok);

        // Start from all-zero codeword and inject 5 positions of the weight-9 codeword: {data 0, par 0..3}.
        // Distance to all-zero is 5 (>4); distance to (d_alt, p_alt) is 4 ({par 4..7})!
        cheetah::AlignedBuffer dw(16u * S), pw(8u * S);
        std::memset(dw.data(), 0, 16u * S);
        std::memset(pw.data(), 0, 8u * S);
        std::memcpy(dw.data(), d_alt.data(), S);
        std::memcpy(pw.data(), p_alt.data(), 4u * S);
        std::vector<void*> op(16u), pp(8u);
        for (uint32_t j = 0u; j < 16u; ++j) op[j] = dw.data() + static_cast<size_t>(j) * S;
        for (uint32_t r = 0u; r < 8u; ++r) pp[r] = pw.data() + static_cast<size_t>(r) * S;
        size_t ws_req = 0u;
        CHECK(layout_correct_workspace(c16_8.get(), 16u, 8u, S, ws_req));
        cheetah::AlignedBuffer ws_buf(ws_req);
        std::vector<uint32_t> locs(8u, 0xDEADBEEFu);
        CheetahErrorReport rep{};
        rep.max_locations = 8u;
        rep.error_indices = locs.data();
        CHECK(execute_plan_correct(c16_8.get(), 16u, 8u, CHEETAH_ENGINE_AUTO, isa, S,
                                   op.data(), pp.data(), nullptr, nullptr,
                                   CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req, pool) == CHEETAH_SUCCESS);
        CHECK(rep.num_errors == 4u);
        CHECK(locs[0] == 20u && locs[1] == 21u && locs[2] == 22u && locs[3] == 23u);
        CHECK(std::memcmp(dw.data(), d_alt.data(), 16u * S) == 0);
        CHECK(std::memcmp(pw.data(), p_alt.data(), 8u * S) == 0);
    }

    // 10. 1T == 4T == 8T bit-exact determinism for NW-3 (mixed data + outside-prefix parities + erasures)
    {
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        PinnedThreadPool p4(std::min<uint32_t>(4u, hw));
        PinnedThreadPool p8(std::min<uint32_t>(8u, hw));
        auto c32 = make_codec_for_family(ShardECFamily::PhiLCH32, 300u, 40u, true, isa);
        for (PinnedThreadPool* p : {static_cast<PinnedThreadPool*>(nullptr), &p4, &p8}) {
            run_correct_case(c32.get(), isa, 65536u, {2u, 300u},
                             {{0u, 0u, 0u, 0x7701u},
                              {123u, 0u, 0u, 0x7701u},  // rank-1 pair!
                              {299u, 65472u, 64u, 0x7702u},
                              {339u, 0u, 0u, 0x7703u}},
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, p, 0x3B7700u);
        }
    }
}

// ============================================================================
// Group 7 (NW-6 / R2-3B.6 / 3C.3-4): Transposed Spectral `U^T` Adversarial Suite
// ============================================================================
void test_nw6_transposed_forney_adversarial(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    std::printf("[NW-6] Testing transposed spectral U^T Forney adversarial suite...\n");

    auto pick_spread_data = [](uint32_t K, uint32_t count, uint32_t salt) -> std::vector<uint32_t> {
        std::vector<uint32_t> out;
        out.reserve(count);
        std::vector<uint8_t> used(K, 0u);
        const uint32_t step = std::max<uint32_t>(1u, K / std::max<uint32_t>(1u, count));
        for (uint32_t i = 0u; i < count; ++i) {
            uint32_t idx = (salt + i * step + (i % 7u)) % K;
            while (used[idx]) idx = (idx + 1u) % K;
            used[idx] = 1u;
            out.push_back(idx);
        }
        std::sort(out.begin(), out.end());
        return out;
    };

    // 1. Regime1GF8LCH: HighRate No-Spill (192+64) & HighRate Spillover (200+56, 8 spillover data in [56..63]!)
    {
        auto c_nospill = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 192u, 64u, false, isa);
        CHECK(c_nospill->describe_shard_ec().is_highrate && !c_nospill->describe_shard_ec().has_spillover);
        for (uint32_t m_D : {17u, 24u, 31u, 32u}) {
            auto ds = pick_spread_data(192u, m_D, 11u + m_D);
            std::vector<CorruptionSpec> corrs;
            for (uint32_t idx : ds) corrs.push_back({idx, 0u, 0u, 0x6001u + idx});
            run_correct_case(c_nospill.get(), isa, 4096u, {}, corrs,
                             CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 40u, pool, 0x6100u + m_D);
            run_correct_case(c_nospill.get(), isa, 4096u, {}, corrs,
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 40u, pool, 0x6150u + m_D);
        }

        // Spillover GF8 LCH (200+56): corrupt BOTH bulk data [0..191] AND spillover data [192..199] + prefix parities!
        auto c_spill = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 200u, 56u, false, isa);
        CHECK(c_spill->describe_shard_ec().is_highrate && c_spill->describe_shard_ec().has_spillover);
        {
            std::vector<CorruptionSpec> corrs;
            auto ds = pick_spread_data(192u, 17u, 5u);
            for (uint32_t idx : ds) corrs.push_back({idx, 0u, 0u, 0x6201u + idx});
            // Spillover data shards living in Block 0 [56..63]!
            corrs.push_back({192u, 0u, 0u, 0x6280u});
            corrs.push_back({195u, 0u, 0u, 0x6281u});
            corrs.push_back({199u, 0u, 0u, 0x6282u});
            // Prefix parities punched out (m_P = 6 -> irregular B0, q_obs = 32, c > 2!)
            for (uint32_t p = 0u; p < 6u; ++p) corrs.push_back({200u + p * 2u, 0u, 0u, 0x6290u + p});
            run_correct_case(c_spill.get(), isa, 4096u, {}, corrs,
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 32u, pool, 0x6200u);
            run_correct_case(c_spill.get(), isa, 4096u, {}, corrs,
                             CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 32u, pool, 0x6201u);
        }
    }

    // 2. PhiLCH16:
    //    (a) 1000+100 HR No-Spill: powers of 2, off-by-1 (`17, 31, 32, 33, 50`), irregular `c > 2` (m_D=20, m_P=28!),
    //        erased prefix parities (`s_P = 18`, `m_D = 18` -> `B0` shifted past 18 -> `q_obs = 64, c = 4`!),
    //        single-block burst fallback (`e = 32` all inside blk 1 -> legacy Path B!).
    //    (b) 970+54 HR Spillover (10 spillover data shards [960..969] in Block 0 [54..63]!).
    //    (c) 4000+1000 HR No-Spill (`e = 64, 127, 128, 129, 256, 500` -> deep NW-6 tree up to `q_obs = 512`!).
    {
        auto c1000 = make_codec_for_family(ShardECFamily::PhiLCH16, 1000u, 100u, true, isa);
        for (uint32_t m_D : {17u, 31u, 32u, 33u, 50u}) {
            auto ds = pick_spread_data(1000u, m_D, 17u + m_D);
            std::vector<CorruptionSpec> corrs;
            for (uint32_t idx : ds) corrs.push_back({idx, 0u, 0u, 0x6300u + idx});
            run_correct_case(c1000.get(), isa, 4096u, {}, corrs,
                             CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 64u, pool, 0x6300u + m_D);
        }

        // Irregular B0 forcing c > 2: m_D = 17, m_P = 32 prefix parities corrupted -> r_last = 48, q_obs = 64, f_l=8, f_r=16 (c=8, c=4)!
        {
            auto ds = pick_spread_data(1000u, 17u, 3u);
            std::vector<CorruptionSpec> corrs;
            for (uint32_t idx : ds) corrs.push_back({idx, 0u, 0u, 0x6350u + idx});
            for (uint32_t p = 0u; p < 32u; ++p) corrs.push_back({1000u + p, 0u, 0u, 0x63A0u + p});
            run_correct_case(c1000.get(), isa, 4096u, {}, corrs,
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 60u, pool, 0x6350u);
            run_correct_case(c1000.get(), isa, 4096u, {}, corrs,
                             CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 60u, pool, 0x6351u);
        }

        // Mixed data + prefix parity erasures + data errors (s_D = 6, s_P = 20 in prefix, e_D = 18 -> m_D = 24, q_obs = 64!)
        {
            std::vector<uint32_t> erased;
            for (uint32_t i = 0u; i < 6u; ++i) erased.push_back(i * 150u + 10u);
            for (uint32_t p = 0u; p < 20u; ++p) erased.push_back(1000u + p);
            std::vector<CorruptionSpec> corrs;
            for (uint32_t i = 0u; i < 18u; ++i) corrs.push_back({i * 53u + 3u, 0u, 0u, 0x63D0u + i});
            corrs.push_back({1000u + 50u, 0u, 0u, 0x63F0u});
            run_correct_case(c1000.get(), isa, 4096u, erased, corrs,
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 32u, pool, 0x63D0u);
        }

        // Single-block burst (`e = 32` all inside blk 1 [0..127]): verifies clean legacy Path B fallback!
        {
            std::vector<CorruptionSpec> burst;
            for (uint32_t i = 0u; i < 32u; ++i) burst.push_back({i * 3u, 0u, 0u, 0x6400u + i});
            run_correct_case(c1000.get(), isa, 4096u, {}, burst,
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 40u, pool, 0x6400u);
        }

        // PhiLCH16 HR Spillover (65480+56, T=64, bulk_k=65472, 8 spillover data in Block 0 [56..63]!):
        // Uses S=64B (4.2 MB) so it runs in <15ms even under ASan/TSan!
        auto c_spill16 = make_codec_for_family(ShardECFamily::PhiLCH16, 65480u, 56u, true, isa);
        CHECK(c_spill16->describe_shard_ec().is_highrate && c_spill16->describe_shard_ec().has_spillover);
        {
            auto ds = pick_spread_data(65472u, 18u, 7u);
            std::vector<CorruptionSpec> corrs;
            for (uint32_t idx : ds) corrs.push_back({idx, 0u, 0u, 0x6450u + idx});
            corrs.push_back({65472u, 0u, 0u, 0x6490u});  // spillover data in Block 0 [56..63]
            corrs.push_back({65475u, 0u, 0u, 0x6491u});
            corrs.push_back({65479u, 0u, 0u, 0x6492u});
            for (uint32_t p = 0u; p < 5u; ++p) corrs.push_back({65480u + p * 3u, 0u, 0u, 0x64A0u + p});
            run_correct_case(c_spill16.get(), isa, 64u, {}, corrs,
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 32u, pool, 0x6450u);
            run_correct_case(c_spill16.get(), isa, 64u, {}, corrs,
                             CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 32u, pool, 0x6451u);
        }

        // Large-e NW-6 (`e = 64, 127, 128, 129, 256, 500`, q_obs up to 512!) on PhiLCH16 4000+1000 @ S=1024B
        auto c4000 = make_codec_for_family(ShardECFamily::PhiLCH16, 4000u, 1000u, true, isa);
        FastSlotTester t4000;
        t4000.init(c4000.get(), isa, 1024u, pool, 0x6500u);
        for (uint32_t m_D : {64u, 127u, 128u, 129u, 256u, 500u}) {
            auto ds = pick_spread_data(4000u, m_D, 19u + m_D);
            t4000.check_case(ds, {}, 0x6510u + m_D, /*full_repair=*/true);
        }
        // Large-e irregular B0: e_D = 200 + e_P = 80 prefix parities -> q_obs = 512!
        {
            auto ds = pick_spread_data(4000u, 200u, 37u);
            for (uint32_t p = 0u; p < 80u; ++p) ds.push_back(4000u + p * 2u);
            t4000.check_case(ds, {}, 0x6599u, /*full_repair=*/true);
        }
    }

    // 3. PhiLCH32: HR No-Spill (1000+100) & HR Spillover (460+52, capped n_par=512, 12 spillover!)
    //    Tests `S in {64, 192, 320, 1088, 4160}` (non-coalesced per-row path of `slab_lch_sub_fft`!)
    {
        auto c32_spill = std::make_unique<Regime2BTowerLCH32>(
            make_regime2b32_config(512u, 460u), best_r2b32_kernels(isa), false, 512u);
        CHECK(c32_spill->describe_shard_ec().is_highrate && c32_spill->describe_shard_ec().has_spillover);
        auto ds = pick_spread_data(448u, 18u, 13u);
        std::vector<CorruptionSpec> corrs;
        for (uint32_t idx : ds) corrs.push_back({idx, 0u, 0u, 0x6600u + idx});
        corrs.push_back({448u, 0u, 0u, 0x6680u});  // spillover data in Block 0 [52..63]!
        corrs.push_back({459u, 0u, 0u, 0x6681u});  // spillover data last slot!
        corrs.push_back({460u, 0u, 0u, 0x6682u});  // parity 0 (irregular B0!)
        corrs.push_back({462u, 0u, 0u, 0x6683u});  // parity 2
        for (size_t S : {size_t{64u}, size_t{192u}, size_t{320u}, size_t{1088u}, size_t{4160u}}) {
            run_correct_case(c32_spill.get(), isa, S, {}, corrs,
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 28u, pool, 0x6600u + S);
            run_correct_case(c32_spill.get(), isa, S, {}, corrs,
                             CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 28u, pool, 0x6650u + S);
        }

        // PhiLCH32 1000+100: e = 32, 33, 48 @ S = 4160B (full 128B packets + terminal 64B tail!)
        auto c32_hr = make_codec_for_family(ShardECFamily::PhiLCH32, 1000u, 100u, true, isa);
        for (uint32_t m_D : {32u, 33u, 48u}) {
            auto ds32 = pick_spread_data(1000u, m_D, 23u + m_D);
            std::vector<CorruptionSpec> c32;
            for (uint32_t idx : ds32) c32.push_back({idx, 0u, 0u, 0x6700u + idx});
            run_correct_case(c32_hr.get(), isa, 4160u, {}, c32,
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 56u, pool, 0x6700u + m_D);
        }
    }

    // 4. Multi-tile Mode-1 (`S = 192 KiB`, tree cached across tiles + `preserve_slab1`) AND
    //    Mode-2 (`S = 2 MiB`, tree invalidated on Overlay-1 replay + rebuilt cleanly!) with NW-6!
    {
        auto c192 = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 192u, 64u, false, isa);
        auto ds = pick_spread_data(192u, 24u, 29u);
        std::vector<CorruptionSpec> c_m1;
        for (uint32_t idx : ds) c_m1.push_back({idx, 0u, 0u, 0x6800u + idx});
        c_m1.push_back({192u, 0u, 0u, 0x6880u});
        c_m1.push_back({192u + 5u, 0u, 0u, 0x6881u});
        run_correct_case(c192.get(), isa, 196608u, {}, c_m1,
                         CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 32u, pool, 0x6800u);
        run_correct_case(c192.get(), isa, 196608u, {}, c_m1,
                         CHEETAH_CORRECT_DATA_ONLY, true, CHEETAH_SUCCESS, 32u, pool, 0x6801u);

        if constexpr (sizeof(size_t) >= 8u) {
            const size_t tile2 = 1024u * 1024u;
            std::vector<CorruptionSpec> c_m2;
            // Tile 0 has 18 errors, Tile 1 adds 6 more (forces Mode-2 Overlay-1 replay & tree rebuild!)
            for (uint32_t i = 0u; i < 18u; ++i) {
                c_m2.push_back({ds[i], 0u, 256u, 0x6900u + i});
            }
            for (uint32_t i = 18u; i < 24u; ++i) {
                c_m2.push_back({ds[i], tile2 + 128u, 256u, 0x6920u + i});
            }
            c_m2.push_back({192u + 1u, tile2, 256u, 0x6950u});
            run_correct_case(c192.get(), isa, 2u * tile2, {}, c_m2,
                             CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 32u, pool, 0x6900u);
        }
    }

    // 5. 1T == 4T == 8T bit-exact determinism for MT chunk-parallel NW-6 (`S = 4096B` & `S = 65536B`)!
    {
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        PinnedThreadPool p4(std::min<uint32_t>(4u, hw));
        PinnedThreadPool p8(std::min<uint32_t>(8u, hw));
        auto c1000 = make_codec_for_family(ShardECFamily::PhiLCH16, 1000u, 100u, true, isa);
        auto ds = pick_spread_data(1000u, 40u, 41u);
        std::vector<CorruptionSpec> c_mt;
        for (uint32_t idx : ds) c_mt.push_back({idx, 0u, 0u, 0x6A00u + idx});
        c_mt.push_back({1000u, 0u, 0u, 0x6A90u});
        c_mt.push_back({1003u, 0u, 0u, 0x6A91u});
        for (size_t S : {size_t{4096u}, size_t{65536u}}) {
            for (PinnedThreadPool* p : {static_cast<PinnedThreadPool*>(nullptr), &p4, &p8}) {
                run_correct_case(c1000.get(), isa, S, {}, c_mt,
                                 CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 50u, p, 0x6A00u + S);
            }
        }
    }
}

// ============================================================================
// #987 A/B Benchmark Mode (`--bench`)
// ============================================================================
double bench_correct_gbs(const IErasureCodec* codec,
                         CheetahCpuIsa isa,
                         size_t S,
                         const std::vector<uint32_t>& erased_slots,
                         const std::vector<uint32_t>& err_slots,
                         PinnedThreadPool* pool,
                         int trials = 7) {
    const ScheduleConfig& sc = codec->config();
    const uint32_t K = sc.K, R = sc.M, N = sc.N;
    cheetah::AlignedBuffer orig_ref(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer par_ref(static_cast<size_t>(R) * S);
    fill_random_bytes(orig_ref.data(), static_cast<size_t>(K) * S, 0xBE4C11u + K + R + S);

    std::vector<const uint8_t*> ed(K);
    std::vector<uint8_t*> ep(R);
    for (uint32_t j = 0u; j < K; ++j) ed[j] = orig_ref.data() + static_cast<size_t>(j) * S;
    for (uint32_t r = 0u; r < R; ++r) ep[r] = par_ref.data() + static_cast<size_t>(r) * S;
    CodecWorkspace ews = make_workspace(*codec, S, false, false);
    CHECK(codec->encode(ed.data(), ep.data(), S, ews, pool) == CodecStatus::Ok);

    cheetah::AlignedBuffer orig_work(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer par_work(static_cast<size_t>(R) * S);
    std::vector<uint8_t> is_er(N, 0u);
    for (uint32_t s : erased_slots) is_er[s] = 1u;

    std::vector<cheetah::AlignedBuffer> ro_bufs, rp_bufs;
    std::vector<void*> op(K, nullptr), pp(R, nullptr), ro(K, nullptr), rp(R, nullptr);
    for (uint32_t j = 0u; j < K; ++j) {
        if (is_er[j]) {
            ro_bufs.emplace_back(S);
            ro[j] = ro_bufs.back().data();
        } else {
            op[j] = orig_work.data() + static_cast<size_t>(j) * S;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (is_er[K + r]) {
            rp_bufs.emplace_back(S);
            rp[r] = rp_bufs.back().data();
        } else {
            pp[r] = par_work.data() + static_cast<size_t>(r) * S;
        }
    }

    size_t ws_req = 0u;
    CHECK(layout_correct_workspace(codec, K, R, S, ws_req));
    cheetah::AlignedBuffer ws_buf(ws_req);

    auto re_corrupt = [&]() {
        for (uint32_t slot : err_slots) {
            uint8_t* p = (slot < K) ? (orig_work.data() + static_cast<size_t>(slot) * S)
                                    : (par_work.data() + static_cast<size_t>(slot - K) * S);
            p[0] ^= 0x5Au;
            p[S / 2u] ^= 0xA5u;
            p[S - 1u] ^= 0x3Cu;
        }
    };
    std::memcpy(orig_work.data(), orig_ref.data(), static_cast<size_t>(K) * S);
    std::memcpy(par_work.data(), par_ref.data(), static_cast<size_t>(R) * S);

    std::vector<uint32_t> locs(std::max<size_t>(4u, err_slots.size()));
    CheetahErrorReport rep{};
    rep.max_locations = static_cast<uint32_t>(locs.size());
    rep.error_indices = locs.data();

    std::vector<void*> flat_shards(K + R, nullptr);
    std::vector<uint8_t> flat_erased(K + R, 0u);
    bool any_erased = false;
    for (uint32_t i = 0u; i < K; ++i) {
        if (op[i] != nullptr) {
            flat_shards[i] = op[i];
        } else {
            flat_shards[i] = ro[i];
            flat_erased[i] = 1u;
            any_erased = true;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (pp[r] != nullptr) {
            flat_shards[K + r] = pp[r];
        } else {
            flat_shards[K + r] = rp[r];
            flat_erased[K + r] = 1u;
            any_erased = true;
        }
    }
    const uint8_t* er_ptr = any_erased ? flat_erased.data() : nullptr;

    const double total_bytes = static_cast<double>(K) * static_cast<double>(S);
    const int iters = (total_bytes >= 8e6) ? 5 : ((total_bytes >= 1e6) ? 20 : 80);

    // Warmup (0 timed heap allocations)
    for (int w = 0; w < 3; ++w) {
        re_corrupt();
        CHECK(cheetah_core::shard_ec::execute_plan_correct(
                  codec, K, R, CHEETAH_ENGINE_AUTO, isa, S,
                  flat_shards.data(), er_ptr, /*locate_only=*/false,
                  CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req, pool) == CHEETAH_SUCCESS);
    }

    std::vector<double> gbs;
    gbs.reserve(static_cast<size_t>(trials));
    for (int t = 0; t < trials; ++t) {
        double acc_sec = 0.0;
        for (int it = 0; it < iters; ++it) {
            re_corrupt();
            const auto t0 = std::chrono::steady_clock::now();
            const CheetahResult rc = cheetah_core::shard_ec::execute_plan_correct(
                codec, K, R, CHEETAH_ENGINE_AUTO, isa, S,
                flat_shards.data(), er_ptr, /*locate_only=*/false,
                CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req, pool);
            const auto t1 = std::chrono::steady_clock::now();
            CHECK(rc == CHEETAH_SUCCESS);
            acc_sec += std::chrono::duration<double>(t1 - t0).count();
        }
        gbs.push_back((total_bytes * iters) / (acc_sec * 1e9));
    }
    std::sort(gbs.begin(), gbs.end());
    return gbs[static_cast<size_t>(trials / 2)];
}

void run_benchmarks(uint32_t req_threads, const char* filter) {
    const CheetahCpuIsa isa = detect_best_host_isa();
    std::unique_ptr<PinnedThreadPool> pool;
    if (req_threads > 1u) {
        pool = std::make_unique<PinnedThreadPool>(req_threads);
    }
    PinnedThreadPool* p = pool.get();
    auto want = [&](const char* tag) -> bool {
        return !filter || filter[0] == '\0' || std::strstr(tag, filter) != nullptr;
    };

    std::printf("# BENCH isa=%u threads=%u\n", static_cast<unsigned>(isa), req_threads);

    // 1. XFER-11 & ALGO-06 ShardEC benchmarks
    {
        struct BenchSpec {
            const char* name;
            ShardECFamily fam;
            uint32_t K, R;
            size_t S;
            std::vector<uint32_t> er;
            std::vector<uint32_t> err;
        };
        const BenchSpec specs[] = {
            {"10+4_64K_1e",     ShardECFamily::DirectGF8,     10u,  4u,   65536u,  {},      {3u}},
            {"10+4_64K_2e",     ShardECFamily::DirectGF8,     10u,  4u,   65536u,  {},      {2u, 7u}},
            {"10+4_64K_1e1s",   ShardECFamily::DirectGF8,     10u,  4u,   65536u,  {0u},    {4u}},
            {"10+4_1M_1e",      ShardECFamily::DirectGF8,     10u,  4u,   1048576u,{},      {3u}},
            {"10+4_1M_2e",      ShardECFamily::DirectGF8,     10u,  4u,   1048576u,{},      {2u, 7u}},
            {"60+4_64K_1e",     ShardECFamily::DirectGF8,     60u,  4u,   65536u,  {},      {19u}},
            {"60+4_64K_2e",     ShardECFamily::DirectGF8,     60u,  4u,   65536u,  {},      {10u, 45u}},
            {"200+50_4K_1e",    ShardECFamily::Regime1GF8LCH, 200u, 50u,  4096u,   {},      {77u}},
            {"200+50_4K_4e",    ShardECFamily::Regime1GF8LCH, 200u, 50u,  4096u,   {},      {5u, 40u, 110u, 180u}},
            {"192+64_64K_1e",   ShardECFamily::Regime1GF8LCH, 192u, 64u,  65536u,  {},      {50u}},
            {"192+64_64K_2e",   ShardECFamily::Regime1GF8LCH, 192u, 64u,  65536u,  {},      {10u, 100u}},
            {"300+40_64K_1e16", ShardECFamily::PhiLCH16,      300u, 40u,  65536u,  {},      {120u}},
            {"300+40_64K_2e16", ShardECFamily::PhiLCH16,      300u, 40u,  65536u,  {},      {30u, 220u}},
            {"500+12_64K_1e16", ShardECFamily::PhiLCH16,      500u, 12u,  65536u,  {},      {250u}},
            {"300+40_64K_1e32", ShardECFamily::PhiLCH32,      300u, 40u,  65536u,  {},      {120u}},
            {"300+40_64K_2e32", ShardECFamily::PhiLCH32,      300u, 40u,  65536u,  {},      {30u, 220u}},
        };
        const bool all_ec = want("ec");
        for (const auto& sp : specs) {
            if (!all_ec && !want(sp.name)) continue;
            auto codec = make_codec_for_family(sp.fam, sp.K, sp.R, true, isa);
            const double val = bench_correct_gbs(codec.get(), isa, sp.S, sp.er, sp.err, p);
            std::printf("BENCH_EC %-18s %8.3f GB/s\n", sp.name, val);
        }
    }

    // 2. XFER-06 project_dot_gf16 / project_dot_gf32 kernel microbenchmarks (1T)
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    if (want("dot") && req_threads == 1u) {
        const size_t len = 65536u;
        cheetah::AlignedBuffer syn(len), w0(len), w1(len);
        fill_random_bytes(syn.data(), len, 0xD07501u);
        fill_random_bytes(w0.data(), len, 0xD07502u);
        fill_random_bytes(w1.data(), len, 0xD07503u);
        const uint8_t* wptrs[2] = {w0.data(), w1.data()};

        auto bench_kt = [&](const char* isa_label, const ShardECKernelTable& kt) {
            auto run_16 = [&](const char* mode_label, bool planar) {
                uint16_t acc[2] = {0u, 0u};
                const int iters = 4000;
                for (int w = 0; w < 200; ++w) {
                    kt.project_dot_gf16(syn.data(), wptrs, 2u, len, kDefaultTowerAlpha, planar, acc);
                }
                std::vector<double> gbs;
                for (int t = 0; t < 7; ++t) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < iters; ++it) {
                        kt.project_dot_gf16(syn.data(), wptrs, 2u, len, kDefaultTowerAlpha, planar, acc);
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    const double sec = std::chrono::duration<double>(t1 - t0).count();
                    gbs.push_back((static_cast<double>(len) * iters) / (sec * 1e9));
                }
                std::sort(gbs.begin(), gbs.end());
                std::printf("BENCH_DOT %-12s gf16_2col_%-11s %8.3f GB/s (chk=%04x,%04x)\n",
                            isa_label, mode_label, gbs[3], acc[0], acc[1]);
            };
            run_16("planar", true);
            run_16("interleaved", false);

            uint32_t acc32[2] = {0u, 0u};
            const int iters32 = 2000;
            for (int w = 0; w < 100; ++w) {
                kt.project_dot_gf32(syn.data(), wptrs, 2u, len, kDefaultTowerAlpha, 0x2000u, acc32);
            }
            std::vector<double> gbs32;
            for (int t = 0; t < 7; ++t) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters32; ++it) {
                    kt.project_dot_gf32(syn.data(), wptrs, 2u, len, kDefaultTowerAlpha, 0x2000u, acc32);
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double sec = std::chrono::duration<double>(t1 - t0).count();
                gbs32.push_back((static_cast<double>(len) * iters32) / (sec * 1e9));
            }
            std::sort(gbs32.begin(), gbs32.end());
            std::printf("BENCH_DOT %-12s gf32_2col_planar      %8.3f GB/s (chk=%08x,%08x)\n",
                        isa_label, gbs32[3], acc32[0], acc32[1]);
        };

        if (host_supports_isa(CHEETAH_ISA_AVX2_GFNI)) {
            bench_kt("AVX2_GFNI", get_shard_ec_kernels_gfni());
        }
# if defined(CHEETAH_HAS_AVX512_GFNI)
        if (host_supports_isa(CHEETAH_ISA_AVX512_GFNI)) {
            bench_kt("AVX512_GFNI", get_shard_ec_kernels_avx512_gfni());
        }
# endif
    }
#endif
}

// ============================================================================
// Wave-1 C-4a/b/c Permanent Witness Suites
//   - C-4a: Differential scale_xor_cmp_gf{8,16,32} across all host ISAs + nullptr
//           fallback + 106,590 1e checks across 10+4 / 16+4 / 192+64 / 200+50
//           + 192+64 1T==16T + small-R verify_algo06_tile.
//   - C-4b: 8 NW-6 transposed mixed cases at 128 B chunks (1T == MT, !preserve_slab1
//           & preserve_slab1, S=4096 & S=4160 64B tail).
//   - C-4c: 12,288+4,096 @ 4 KiB Mode-1 Verify-Only widened 16 MiB 1-pass
//           (out_slab1_ready == false) clean commit + 0-mutation uncorrectable rejection
//           + S=2048 slab1-reuse preservation.
// ============================================================================

uint8_t w1_gf8_mul(uint8_t a, uint8_t b) noexcept {
    uint8_t r = 0u;
    for (int i = 0; i < 8; ++i) {
        if (b & 1u) r ^= a;
        const bool hi = (a & 0x80u) != 0u;
        a = static_cast<uint8_t>(a << 1u);
        if (hi) a ^= 0x1Du;
        b >>= 1u;
    }
    return r;
}

uint16_t w1_gf16_mul(uint16_t a, uint16_t b, uint8_t alpha) noexcept {
    const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
    const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
    const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
    const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
    const uint8_t p0 = w1_gf8_mul(a0, b0);
    const uint8_t p1 = w1_gf8_mul(a1, b1);
    const uint8_t p2 = w1_gf8_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
    return static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ w1_gf8_mul(alpha, p1))) |
           (static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p2)) << 8u);
}

uint32_t w1_gf32_mul(uint32_t a, uint32_t b, uint8_t alpha, uint16_t beta) noexcept {
    const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
    const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
    const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
    const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
    const uint16_t p0 = w1_gf16_mul(a0, b0, alpha);
    const uint16_t p1 = w1_gf16_mul(a1, b1, alpha);
    const uint16_t p2 = w1_gf16_mul(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1), alpha);
    return static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ w1_gf16_mul(beta, p1, alpha))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(p0 ^ p2)) << 16u);
}

void test_wave1_c4a_scale_xor_cmp_and_106590_1e(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    // 1. Differential unit tests of scale_xor_cmp_gf{8,16,32} across ALL host ISAs!
    std::vector<const ShardECKernelTable*> kts;
    kts.push_back(&get_shard_ec_kernels(CHEETAH_ISA_SCALAR));
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    if (host_supports_isa(CHEETAH_ISA_SSSE3)) kts.push_back(&get_shard_ec_kernels(CHEETAH_ISA_SSSE3));
    if (host_supports_isa(CHEETAH_ISA_AVX2)) kts.push_back(&get_shard_ec_kernels(CHEETAH_ISA_AVX2));
    if (host_supports_isa(CHEETAH_ISA_AVX2_GFNI)) kts.push_back(&get_shard_ec_kernels_gfni());
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
    if (host_supports_isa(CHEETAH_ISA_AVX512)) kts.push_back(&get_shard_ec_kernels(CHEETAH_ISA_AVX512));
# endif
# if defined(CHEETAH_HAS_AVX512_GFNI)
    if (host_supports_isa(CHEETAH_ISA_AVX512_GFNI)) kts.push_back(&get_shard_ec_kernels_avx512_gfni());
# endif
#endif

    const size_t test_lens[] = {64u, 128u, 192u, 320u, 4096u};
    const uint8_t alpha = kDefaultTowerAlpha;
    const uint16_t beta = 0x2000u;

    for (size_t len : test_lens) {
        cheetah::AlignedBuffer src(len), cmp(len);
        fill_random_bytes(src.data(), len, 0xC4A0u + len);

        // GF(2^8)
        for (uint8_t c : {uint8_t{0u}, uint8_t{1u}, uint8_t{0x02u}, uint8_t{0xB7u}, uint8_t{0xFFu}}) {
            for (size_t i = 0u; i < len; ++i) cmp.data()[i] = w1_gf8_mul(src.data()[i], c);
            for (const ShardECKernelTable* kt : kts) {
                CHECK(kt->scale_xor_cmp_gf8 != nullptr);
                CHECK(kt->scale_xor_cmp_gf8(src.data(), cmp.data(), len, c) == 0u);
                for (size_t bad : {size_t{0u}, len / 2u, len - 1u}) {
                    cmp.data()[bad] ^= 0x01u;
                    CHECK(kt->scale_xor_cmp_gf8(src.data(), cmp.data(), len, c) != 0u);
                    cmp.data()[bad] ^= 0x01u;
                }
            }
        }

        // GF(2^16) planar_altmap = true & false
        for (bool planar : {true, false}) {
            for (uint16_t c : {uint16_t{0u}, uint16_t{1u}, uint16_t{0x0053u}, uint16_t{0x3D00u}, uint16_t{0xA7C9u}}) {
                if (planar) {
                    for (size_t pkt_off = 0u; pkt_off < len; pkt_off += 64u) {
                        for (size_t lane = 0u; lane < 32u; ++lane) {
                            const uint16_t v = static_cast<uint16_t>(src.data()[pkt_off + lane]) |
                                               (static_cast<uint16_t>(src.data()[pkt_off + 32u + lane]) << 8u);
                            const uint16_t r = w1_gf16_mul(v, c, alpha);
                            cmp.data()[pkt_off + lane] = static_cast<uint8_t>(r & 0xFFu);
                            cmp.data()[pkt_off + 32u + lane] = static_cast<uint8_t>(r >> 8u);
                        }
                    }
                } else {
                    for (size_t i = 0u; i < len; i += 2u) {
                        const uint16_t v = static_cast<uint16_t>(src.data()[i]) |
                                           (static_cast<uint16_t>(src.data()[i + 1u]) << 8u);
                        const uint16_t r = w1_gf16_mul(v, c, alpha);
                        cmp.data()[i] = static_cast<uint8_t>(r & 0xFFu);
                        cmp.data()[i + 1u] = static_cast<uint8_t>(r >> 8u);
                    }
                }
                for (const ShardECKernelTable* kt : kts) {
                    CHECK(kt->scale_xor_cmp_gf16 != nullptr);
                    CHECK(kt->scale_xor_cmp_gf16(src.data(), cmp.data(), len, c, alpha, planar) == 0u);
                    for (size_t bad : {size_t{0u}, size_t{31u}, size_t{32u}, len / 2u, len - 1u}) {
                        cmp.data()[bad] ^= 0x80u;
                        CHECK(kt->scale_xor_cmp_gf16(src.data(), cmp.data(), len, c, alpha, planar) != 0u);
                        cmp.data()[bad] ^= 0x80u;
                    }
                }
            }
        }

        // GF(2^32) full 128B packets + terminal 64B quarter-lane tail (len in {64, 192, 320}!)
        for (uint32_t c : {uint32_t{0u}, uint32_t{1u}, uint32_t{0x0000004Du}, uint32_t{0x0000B371u}, uint32_t{0x5A19D4E3u}}) {
            const size_t full = len & ~size_t{127u};
            for (size_t p = 0u; p < full; p += 128u) {
                for (size_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t v = static_cast<uint32_t>(src.data()[p + lane]) |
                                       (static_cast<uint32_t>(src.data()[p + 32u + lane]) << 8u) |
                                       (static_cast<uint32_t>(src.data()[p + 64u + lane]) << 16u) |
                                       (static_cast<uint32_t>(src.data()[p + 96u + lane]) << 24u);
                    const uint32_t r = w1_gf32_mul(v, c, alpha, beta);
                    cmp.data()[p + lane] = static_cast<uint8_t>(r & 0xFFu);
                    cmp.data()[p + 32u + lane] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
                    cmp.data()[p + 64u + lane] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
                    cmp.data()[p + 96u + lane] = static_cast<uint8_t>((r >> 24u) & 0xFFu);
                }
            }
            if (full + 64u <= len) {
                for (size_t lane = 0u; lane < 16u; ++lane) {
                    const uint32_t v = static_cast<uint32_t>(src.data()[full + lane]) |
                                       (static_cast<uint32_t>(src.data()[full + 16u + lane]) << 8u) |
                                       (static_cast<uint32_t>(src.data()[full + 32u + lane]) << 16u) |
                                       (static_cast<uint32_t>(src.data()[full + 48u + lane]) << 24u);
                    const uint32_t r = w1_gf32_mul(v, c, alpha, beta);
                    cmp.data()[full + lane] = static_cast<uint8_t>(r & 0xFFu);
                    cmp.data()[full + 16u + lane] = static_cast<uint8_t>((r >> 8u) & 0xFFu);
                    cmp.data()[full + 32u + lane] = static_cast<uint8_t>((r >> 16u) & 0xFFu);
                    cmp.data()[full + 48u + lane] = static_cast<uint8_t>((r >> 24u) & 0xFFu);
                }
            }
            for (const ShardECKernelTable* kt : kts) {
                CHECK(kt->scale_xor_cmp_gf32 != nullptr);
                CHECK(kt->scale_xor_cmp_gf32(src.data(), cmp.data(), len, c, alpha, beta) == 0u);
                std::vector<size_t> bad_offs = {0u, 15u, 48u, 63u, len - 1u};
                if (full > 0u) { bad_offs.push_back(full - 1u); bad_offs.push_back(full / 2u); }
                if (full + 64u <= len) { bad_offs.push_back(full); bad_offs.push_back(full + 33u); }
                for (size_t bad : bad_offs) {
                    if (bad >= len) continue;
                    cmp.data()[bad] ^= 0x04u;
                    CHECK(kt->scale_xor_cmp_gf32(src.data(), cmp.data(), len, c, alpha, beta) != 0u);
                    cmp.data()[bad] ^= 0x04u;
                }
            }
        }
    }

    // 2. 106,590 deterministic single-error (1e) checks across 10+4 (2,550), 16+4 (4,080),
    //    192+64 (48,960), and 200+50 (51,000), plus 192+64 1T==MT and small-R 10+4/16+3 checks!
    const struct { ShardECFamily fam; uint32_t K; uint32_t R; } shapes_1e[4] = {
        {ShardECFamily::DirectGF8,     10u,  4u},
        {ShardECFamily::DirectGF8,     16u,  4u},
        {ShardECFamily::Regime1GF8LCH, 192u, 64u},
        {ShardECFamily::Regime1GF8LCH, 200u, 50u},
    };
    uint64_t verified_1e_cases = 0u;
    for (const auto& sh : shapes_1e) {
        const size_t S = 256u;  // Lanes 0..254 hold ALL 255 nonzero byte error magnitudes {1..255}!
        auto codec = make_codec_for_family(sh.fam, sh.K, sh.R, true, isa);
        cheetah::AlignedBuffer orig_truth(static_cast<size_t>(sh.K) * S);
        cheetah::AlignedBuffer par_truth(static_cast<size_t>(sh.R) * S);
        fill_random_bytes(orig_truth.data(), static_cast<size_t>(sh.K) * S, 0x1E00u + sh.K);
        std::vector<const uint8_t*> d_ptrs(sh.K);
        std::vector<uint8_t*> p_ptrs(sh.R);
        for (uint32_t j = 0u; j < sh.K; ++j) d_ptrs[j] = orig_truth.data() + static_cast<size_t>(j) * S;
        for (uint32_t r = 0u; r < sh.R; ++r) p_ptrs[r] = par_truth.data() + static_cast<size_t>(r) * S;
        CodecWorkspace enc_ws = make_workspace(*codec, S, false, false);
        CHECK(codec->encode(d_ptrs.data(), p_ptrs.data(), S, enc_ws, nullptr) == CodecStatus::Ok);

        size_t ws_req = 0u;
        CHECK(layout_correct_workspace(codec.get(), sh.K, sh.R, S, ws_req));
        cheetah::AlignedBuffer ws_buf(ws_req);
        cheetah::AlignedBuffer orig_w(static_cast<size_t>(sh.K) * S);
        cheetah::AlignedBuffer par_w(static_cast<size_t>(sh.R) * S);
        std::vector<void*> op(sh.K), pp(sh.R);
        for (uint32_t j = 0u; j < sh.K; ++j) op[j] = orig_w.data() + static_cast<size_t>(j) * S;
        for (uint32_t r = 0u; r < sh.R; ++r) pp[r] = par_w.data() + static_cast<size_t>(r) * S;

        for (uint32_t j = 0u; j < sh.K; ++j) {
            std::memcpy(orig_w.data(), orig_truth.data(), static_cast<size_t>(sh.K) * S);
            std::memcpy(par_w.data(), par_truth.data(), static_cast<size_t>(sh.R) * S);
            uint8_t* target = orig_w.data() + static_cast<size_t>(j) * S;
            for (uint32_t v = 1u; v <= 255u; ++v) target[v - 1u] ^= static_cast<uint8_t>(v);
            uint32_t locs[8] = {};
            CheetahErrorReport rep{};
            rep.max_locations = 8u;
            rep.error_indices = locs;
            CHECK(execute_plan_correct(
                      codec.get(), sh.K, sh.R, CHEETAH_ENGINE_AUTO, isa, S,
                      op.data(), pp.data(), nullptr, nullptr,
                      CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req, nullptr) == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 1u && locs[0] == j);
            CHECK(std::memcmp(orig_w.data(), orig_truth.data(), static_cast<size_t>(sh.K) * S) == 0);
            CHECK(std::memcmp(par_w.data(), par_truth.data(), static_cast<size_t>(sh.R) * S) == 0);
            verified_1e_cases += 255u;
        }
    }
    CHECK(verified_1e_cases == 106590u);

    // 192+64 @ 4 KiB 1T == MT (15-worker check_rows/4u scaling path!) + e=2 rejection of 1e + small-R 16+3.
    {
        auto c192 = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 192u, 64u, true, isa);
        for (PinnedThreadPool* p : {static_cast<PinnedThreadPool*>(nullptr), pool}) {
            auto r1 = run_correct_case(c192.get(), isa, 4096u, {}, {{77u, 0u, 0u, 0xA601u}},
                                       CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 16u, p, 0xA610u);
            CHECK(r1.report.num_errors == 1u && r1.reported_indices[0] == 77u);
            auto r2 = run_correct_case(c192.get(), isa, 4096u, {}, {{200u, 128u, 256u, 0xA602u}},
                                       CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 16u, p, 0xA611u);
            CHECK(r2.report.num_errors == 1u && r2.reported_indices[0] == 200u);
            auto r3 = run_correct_case(c192.get(), isa, 4096u, {},
                                       {{13u, 0u, 64u, 0xA603u}, {144u, 2048u, 64u, 0xA604u}},
                                       CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 16u, p, 0xA612u);
            CHECK(r3.report.num_errors == 2u);
        }
        auto c16 = make_codec_for_family(ShardECFamily::DirectGF8, 16u, 3u, true, isa);
        auto r16 = run_correct_case(c16.get(), isa, 4096u, {}, {{9u, 0u, 0u, 0xA605u}},
                                    CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, pool, 0xA613u);
        CHECK(r16.report.num_errors == 1u && r16.reported_indices[0] == 9u);
    }
}

void test_wave1_c4b_nw6_128b_8_cases(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    // 8 NW-6 transposed mixed cases exercising 128 B min_mt_chunk across:
    //   - PhiLCH16 & PhiLCH32
    //   - !preserve_slab1 (DATA_ONLY / m_P == 0) & preserve_slab1 (CORRECT_ALL && m_P > 0)
    //   - S = 4096 (32 x 128 B slabs) & S = 4160 (32 x 128 B + 64 B quarter-lane tail!)
    //   - 1T == MT determinism!
    auto make_err_list = [](uint32_t K, uint32_t R, uint32_t n_data, uint32_t n_par,
                            bool include_spill, uint64_t seed) {
        std::vector<CorruptionSpec> cs;
        const uint32_t step = std::max<uint32_t>(1u, K / (n_data + 1u));
        for (uint32_t i = 0u; i < n_data; ++i) {
            const uint32_t slot = (include_spill && i + 1u == n_data) ? (K - 1u) : ((i * step + 1u) % K);
            cs.push_back({slot, 0u, 0u, seed + i});
        }
        for (uint32_t p = 0u; p < n_par; ++p) {
            cs.push_back({K + (p * 3u) % R, 0u, 0u, seed + 100u + p});
        }
        return cs;
    };

    const struct {
        ShardECFamily fam;
        uint32_t K, R;
        size_t S;
        uint32_t nd, np;
        bool spill;
        uint32_t flags;
    } cases[8] = {
        {ShardECFamily::PhiLCH32, 1024u, 128u, 4096u, 40u, 0u, false, CHEETAH_CORRECT_DATA_ONLY},
        {ShardECFamily::PhiLCH32, 1024u, 128u, 4096u, 36u, 4u, false, CHEETAH_CORRECT_ALL},
        {ShardECFamily::PhiLCH32, 1024u, 128u, 4160u, 40u, 0u, false, CHEETAH_CORRECT_DATA_ONLY},
        {ShardECFamily::PhiLCH32, 1024u, 128u, 4160u, 34u, 6u, false, CHEETAH_CORRECT_ALL},
        {ShardECFamily::PhiLCH32,  460u,  52u, 4096u, 18u, 2u, true,  CHEETAH_CORRECT_ALL},
        {ShardECFamily::PhiLCH32,  460u,  52u, 4160u, 18u, 2u, true,  CHEETAH_CORRECT_DATA_ONLY},
        {ShardECFamily::PhiLCH16, 1000u, 100u, 4096u, 34u, 0u, false, CHEETAH_CORRECT_DATA_ONLY},
        {ShardECFamily::PhiLCH16, 1000u, 100u, 4096u, 32u, 6u, false, CHEETAH_CORRECT_ALL},
    };
    for (uint32_t ci = 0u; ci < 8u; ++ci) {
        const auto& c = cases[ci];
        auto codec = make_codec_for_family(c.fam, c.K, c.R, true, isa);
        auto corrs = make_err_list(c.K, c.R, c.nd, c.np, c.spill, 0xC4B0u + ci * 1000u);
        auto r1t = run_correct_case(codec.get(), isa, c.S, {}, corrs, c.flags, true,
                                    CHEETAH_SUCCESS, 128u, nullptr, 0xC4B1u + ci);
        auto rmt = run_correct_case(codec.get(), isa, c.S, {}, corrs, c.flags, true,
                                    CHEETAH_SUCCESS, 128u, pool, 0xC4B1u + ci);
        CHECK(r1t.report.num_errors == corrs.size());
        CHECK(rmt.report.num_errors == r1t.report.num_errors);
        CHECK(rmt.reported_indices == r1t.reported_indices);
    }
}

void test_wave1_c4c_mode1_verify_widened_16mib(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    // 12,288+4,096 @ 4 KiB (PhiLCH16, T = 4096, r_tile_bc = 2048, ov3b_slab_stride_bc = 8 MiB):
    //   - Uses m_D = 20 > kPathAMaxTargets (16) so Path B (`path_b_hr_verify_only_tile`) executes!
    //   - Exercises C-4c widened 16 MiB 1-pass Verify-Only (`verify_max_sub = 4096`, `out_slab1_ready == false`):
    //     (1) Clean 20 data + 4 parity recovery across all 3 bulk blocks (`correct_all = true` ->
    //         verifies `out_slab1_ready == false` prevents any slab2 clobber during commit!)
    //     (2) Late-offset hidden 21st data error at byte 3968 (inside [2048..4096) of the widened 1-pass!)
    //         caught by widened Verify-Only -> support expands to 21 + 4 and recovers bit-exact!
    //     (3) S = 2048 (`slen <= r_tile_bc` preserving `out_slab1_ready == true` slab1 reuse!)
    //     (4) Uncorrectable case (2*e + s > R) -> zero-mutation atomicity across all 16,384 shards!
    const uint32_t K = 12288u, R = 4096u;
    auto codec = make_codec_for_family(ShardECFamily::PhiLCH16, K, R, true, isa);

    std::vector<CorruptionSpec> corrs_20_4;
    for (uint32_t i = 0u; i < 20u; ++i) {
        corrs_20_4.push_back({i * 600u + 3u, 0u, 0u, 0xC4C1u + i});
    }
    corrs_20_4.push_back({K + 0u, 0u, 0u, 0xC4E0u});
    corrs_20_4.push_back({K + 17u, 0u, 0u, 0xC4E1u});
    corrs_20_4.push_back({K + 2047u, 0u, 0u, 0xC4E2u});
    corrs_20_4.push_back({K + 4095u, 0u, 0u, 0xC4E3u});

    auto r4k = run_correct_case(codec.get(), isa, 4096u, {}, corrs_20_4, CHEETAH_CORRECT_ALL,
                                true, CHEETAH_SUCCESS, 64u, pool, 0xC4C0u);
    CHECK(r4k.report.num_errors == corrs_20_4.size());

    // Directly verify seed 0x1281B over [3968, 4096) produces zero 1st GF(2^16) projection
    // and nonzero 2nd projection (pure hidden sub-tile-2 discovery witness).
    {
        constexpr uint64_t kProjSalt = 0x5EED1234ULL;
        auto sm64 = [](uint64_t x) noexcept -> uint64_t {
            x += 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
            return x ^ (x >> 31u);
        };
        const auto& kt_sc = get_shard_ec_kernels(CHEETAH_ISA_SCALAR);
        alignas(64) uint8_t err_blk[128]{};
        xor_pattern_bytes(err_blk, 0u, 128u, 0x1281Bu);
        alignas(64) uint8_t w_cols[2][128]{};
        for (uint32_t p = 0u; p < 2u; ++p) {
            uint64_t st_lam = sm64(kProjSalt ^ (static_cast<uint64_t>(p) * 0xD1B54A32D192ED03ULL));
            alignas(64) uint8_t lam_pkt[64]{};
            for (size_t l = 0u; l < 32u; ++l) {
                st_lam = sm64(st_lam);
                const uint16_t v = static_cast<uint16_t>(st_lam & 0xFFFFu);
                const uint16_t nz = (v != 0u) ? v : uint16_t{1u};
                lam_pkt[l] = static_cast<uint8_t>(nz & 0xFFu);
                lam_pkt[32u + l] = static_cast<uint8_t>((nz >> 8u) & 0xFFu);
            }
            const uint64_t p_salt = kProjSalt ^ (static_cast<uint64_t>(p) * 0x9E3779B97F4A7C15ULL);
            for (size_t pi = 0u; pi < 2u; ++pi) {
                const size_t abs_p = (3968u / 64u) + pi;
                const uint64_t h = sm64(p_salt ^ (static_cast<uint64_t>(abs_p) * 0xBF58476D1CE4E5B9ULL));
                const uint16_t raw_mu = static_cast<uint16_t>(h & 0xFFFFu);
                const uint16_t mu = (raw_mu != 0u) ? raw_mu : uint16_t{1u};
                kt_sc.scale_gf16(w_cols[p] + pi * 64u, lam_pkt, 64u, mu, kDefaultTowerAlpha, true,
                                 false);
            }
        }
        const uint8_t* w_ptrs[2] = {w_cols[0], w_cols[1]};
        uint16_t acc[2] = {0u, 0u};
        kt_sc.project_dot_gf16(err_blk, w_ptrs, 2u, 128u, kDefaultTowerAlpha, true, acc);
        CHECK(acc[0] == 0u);
        CHECK(acc[1] != 0u);
    }

    // Hidden 21st error exclusively at offset [3968, 4096) with seed 0x1281B (zero 1st projection,
    // nonzero 2nd) -> invisible to initial Pass-1 locator, caught inside the single 16 MiB
    // widened Verify-Only pass, expands support, and recovers cleanly!
    std::vector<CorruptionSpec> corrs_late = corrs_20_4;
    corrs_late.push_back({12287u, 3968u, 128u, 0x1281Bu});
    auto rlate = run_correct_case(codec.get(), isa, 4096u, {}, corrs_late, CHEETAH_CORRECT_ALL,
                                  true, CHEETAH_SUCCESS, 64u, pool, 0xC4C2u);
    CHECK(rlate.report.num_errors == corrs_late.size());

    // S = 2048 (`slen <= ws.r_tile_bc`) preserves slab1 reuse (`out_slab1_ready == true`).
    auto r2k = run_correct_case(codec.get(), isa, 2048u, {}, corrs_20_4, CHEETAH_CORRECT_ALL,
                                true, CHEETAH_SUCCESS, 64u, pool, 0xC4C9u);
    CHECK(r2k.report.num_errors == corrs_20_4.size());

    // Uncorrectable Path-B case at S = 4096 (17 data erasures + R-19 parity erasures -> s = R-2,
    // m_D >= 17 entering Path B + 1 visible error + 1 hidden 0x1281B sub-tile-2 error -> 2*2 + s > R):
    // must fail closed with 0-byte mutation across all 16,384 shards!
    std::vector<uint32_t> erasures;
    erasures.reserve(R - 2u);
    for (uint32_t i = 0u; i < 17u; ++i) erasures.push_back(i);
    for (uint32_t i = 0u; i < R - 19u; ++i) erasures.push_back(K + i);
    (void)run_correct_case(codec.get(), isa, 4096u, erasures,
                           {{100u, 0u, 0u, 0xC4CAu}, {500u, 3968u, 128u, 0x1281Bu}},
                           CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 16u, pool, 0xC4CCu);

    // [A-R1-P0-1] Low-Rate Mode-1 Path-C regression (`K = 4096, R = 12288, S = 4096 B, m_D = 20`):
    // `T = 4096, r_tile_bc = 2048 < slen = 4096`, `ov3b_slab_stride_bc = 8 MiB`.
    // Path C uses `slab1` and `slab2` simultaneously and MUST keep `sub_len <= r_tile_bc` (zero
    // OOB write past `ov3b_slabs` and zero `slab1`/`slab2` overlap UB under ASan!).
    {
        const uint32_t lr_K = 4096u, lr_R = 12288u;
        auto lr_codec = make_codec_for_family(ShardECFamily::PhiLCH16, lr_K, lr_R, true, isa);
        CHECK(!lr_codec->describe_shard_ec().is_highrate);
        std::vector<CorruptionSpec> lr_corrs;
        for (uint32_t i = 0u; i < 20u; ++i) {
            lr_corrs.push_back({i * 199u + 7u, 0u, 0u, 0xC4D0u + i});
        }
        lr_corrs.push_back({lr_K + 0u, 0u, 0u, 0xC4E8u});
        lr_corrs.push_back({lr_K + 4097u, 0u, 0u, 0xC4E9u});
        lr_corrs.push_back({lr_K + 12287u, 0u, 0u, 0xC4EAu});

        auto r_lr_ok = run_correct_case(lr_codec.get(), isa, 4096u, {}, lr_corrs,
                                        CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 64u, pool,
                                        0xC4D1u);
        CHECK(r_lr_ok.report.num_errors == lr_corrs.size());

        // Pure hidden 21st error at [3968, 4096) with seed 0x1281B (zero 1st projection, nonzero 2nd)
        // in sub-tile 2 of Path C!
        std::vector<CorruptionSpec> lr_late = lr_corrs;
        lr_late.push_back({4095u, 3968u, 128u, 0x1281Bu});
        auto r_lr_late = run_correct_case(lr_codec.get(), isa, 4096u, {}, lr_late,
                                          CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 64u, pool,
                                          0xC4D2u);
        CHECK(r_lr_late.report.num_errors == lr_late.size());

        // Low-Rate Path-C uncorrectable atomicity (17 data erasures + lr_R-19 parity erasures ->
        // s = lr_R-2, m_D >= 17 entering Path C + 1 visible + 1 hidden 0x1281B error -> 2*2 + s > lr_R)
        std::vector<uint32_t> lr_er;
        lr_er.reserve(lr_R - 2u);
        for (uint32_t i = 0u; i < 17u; ++i) lr_er.push_back(i);
        for (uint32_t i = 0u; i < lr_R - 19u; ++i) lr_er.push_back(lr_K + i);
        (void)run_correct_case(lr_codec.get(), isa, 4096u, lr_er,
                               {{100u, 0u, 0u, 0xC4F8u}, {500u, 3968u, 128u, 0x1281Bu}},
                               CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 16u, pool,
                               0xC4D3u);
    }
}

void test_wave4_ch_t1_residual_hazards(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    std::printf("[CH-T1] Testing H01..H54 residual discovery, skip_v, TWOHIDE & atomicity...\n");

    auto sm64 = [](uint64_t x) noexcept -> uint64_t {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31u);
    };
    auto gf8_mul_11d = [](uint8_t a, uint8_t b) noexcept -> uint8_t {
        uint8_t p = 0u;
        for (int i = 0; i < 8; ++i) {
            if (b & 1u) p ^= a;
            const uint8_t hi = static_cast<uint8_t>(a & 0x80u);
            a = static_cast<uint8_t>(a << 1u);
            if (hi) a ^= 0x1Du;
            b >>= 1u;
        }
        return p;
    };
    auto gf16_mul_11d = [&](uint16_t a, uint16_t b) noexcept -> uint16_t {
        const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
        const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
        const uint8_t b0 = static_cast<uint8_t>(b & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(b >> 8u);
        const uint8_t p0 = gf8_mul_11d(a0, b0);
        const uint8_t p1 = gf8_mul_11d(a1, b1);
        const uint8_t pm = gf8_mul_11d(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
        return static_cast<uint16_t>(p0 ^ gf8_mul_11d(p1, kDefaultTowerAlpha)) |
               static_cast<uint16_t>(static_cast<uint16_t>(pm ^ p0) << 8u);
    };
    auto gf32_mul_11d = [&](uint32_t a, uint32_t b) noexcept -> uint32_t {
        const uint16_t a0 = static_cast<uint16_t>(a & 0xFFFFu);
        const uint16_t a1 = static_cast<uint16_t>(a >> 16u);
        const uint16_t b0 = static_cast<uint16_t>(b & 0xFFFFu);
        const uint16_t b1 = static_cast<uint16_t>(b >> 16u);
        const uint16_t p0 = gf16_mul_11d(a0, b0);
        const uint16_t p1 = gf16_mul_11d(a1, b1);
        const uint16_t pm = gf16_mul_11d(static_cast<uint16_t>(a0 ^ a1), static_cast<uint16_t>(b0 ^ b1));
        return static_cast<uint32_t>(p0 ^ gf16_mul_11d(p1, 0x2000u)) |
               (static_cast<uint32_t>(pm ^ p0) << 16u);
    };

    // Projection weights matching shard_ec.cpp kConstProjLam for exact p=0 / p=1 cancellation!
    constexpr uint64_t kProjSalt = 0x5EED1234ULL;
    uint8_t lam8_p0[2]{};
    {
        uint64_t st = sm64(kProjSalt);
        for (int l = 0; l < 2; ++l) {
            st = sm64(st);
            const uint8_t v = static_cast<uint8_t>(st & 0xFFu);
            lam8_p0[l] = (v != 0u) ? v : uint8_t{1u};
        }
    }
    uint16_t lam16[2][3]{};
    for (int p = 0; p < 2; ++p) {
        uint64_t st = sm64(kProjSalt ^ (static_cast<uint64_t>(p) * 0xD1B54A32D192ED03ULL));
        for (int l = 0; l < 3; ++l) {
            st = sm64(st);
            const uint16_t v = static_cast<uint16_t>(st & 0xFFFFu);
            lam16[p][l] = (v != 0u) ? v : uint16_t{1u};
        }
    }
    const uint16_t w16_0 = static_cast<uint16_t>(gf16_mul_11d(lam16[0][1], lam16[1][2]) ^
                                                 gf16_mul_11d(lam16[0][2], lam16[1][1]));
    const uint16_t w16_1 = static_cast<uint16_t>(gf16_mul_11d(lam16[0][0], lam16[1][2]) ^
                                                 gf16_mul_11d(lam16[0][2], lam16[1][0]));
    const uint16_t w16_2 = static_cast<uint16_t>(gf16_mul_11d(lam16[0][0], lam16[1][1]) ^
                                                 gf16_mul_11d(lam16[0][1], lam16[1][0]));
    CHECK(w16_0 != 0u && w16_1 != 0u && w16_2 != 0u);
    CHECK((gf16_mul_11d(lam16[0][0], w16_0) ^ gf16_mul_11d(lam16[0][1], w16_1) ^
           gf16_mul_11d(lam16[0][2], w16_2)) == 0u);
    CHECK((gf16_mul_11d(lam16[1][0], w16_0) ^ gf16_mul_11d(lam16[1][1], w16_1) ^
           gf16_mul_11d(lam16[1][2], w16_2)) == 0u);

    uint32_t lam32_p0[2]{};
    {
        uint64_t st = sm64(kProjSalt);
        for (int l = 0; l < 2; ++l) {
            st = sm64(st);
            const uint32_t v = static_cast<uint32_t>(st & 0xFFFFFFFFu);
            lam32_p0[l] = (v != 0u) ? v : uint32_t{1u};
        }
    }

    auto xor_sym16_pl = [](uint8_t* sh, size_t pkt_off, size_t lane, uint16_t val) noexcept {
        sh[pkt_off + lane] ^= static_cast<uint8_t>(val & 0xFFu);
        sh[pkt_off + 32u + lane] ^= static_cast<uint8_t>(val >> 8u);
    };
    auto xor_sym32_pl = [](uint8_t* sh, size_t pkt_off, size_t stride, size_t lane, uint32_t val) noexcept {
        sh[pkt_off + lane] ^= static_cast<uint8_t>(val & 0xFFu);
        sh[pkt_off + stride + lane] ^= static_cast<uint8_t>((val >> 8u) & 0xFFu);
        sh[pkt_off + 2u * stride + lane] ^= static_cast<uint8_t>((val >> 16u) & 0xFFu);
        sh[pkt_off + 3u * stride + lane] ^= static_cast<uint8_t>((val >> 24u) & 0xFFu);
    };

    // Generic raw-injection harness: encodes ground truth, calls `inject_fn(orig, par)`, runs
    // `execute_plan_correct`, and checks exact status, sorted report, & byte-exact repair/0-mutation!
    auto run_raw = [&](IErasureCodec* codec,
                       uint32_t K,
                       uint32_t R,
                       size_t S,
                       const std::vector<uint32_t>& erasures,
                       auto inject_fn,
                       uint32_t flags,
                       CheetahResult exp_rc,
                       const std::vector<uint32_t>& exp_errors,
                       PinnedThreadPool* use_pool,
                       uint64_t seed) {
        cheetah::AlignedBuffer orig_truth(static_cast<size_t>(K) * S);
        cheetah::AlignedBuffer par_truth(static_cast<size_t>(R) * S);
        fill_random_bytes(orig_truth.data(), orig_truth.size(), seed);
        std::vector<const uint8_t*> ed(K);
        std::vector<uint8_t*> ep(R);
        for (uint32_t j = 0u; j < K; ++j) ed[j] = orig_truth.data() + static_cast<size_t>(j) * S;
        for (uint32_t r = 0u; r < R; ++r) ep[r] = par_truth.data() + static_cast<size_t>(r) * S;
        CodecWorkspace ews = make_workspace(*codec, S, false, false);
        CHECK(codec->encode(ed.data(), ep.data(), S, ews, use_pool) == CodecStatus::Ok);

        cheetah::AlignedBuffer orig_bad(orig_truth.size()), par_bad(par_truth.size());
        std::memcpy(orig_bad.data(), orig_truth.data(), orig_truth.size());
        std::memcpy(par_bad.data(), par_truth.data(), par_truth.size());
        inject_fn(orig_bad.data(), par_bad.data());

        cheetah::AlignedBuffer orig_w(orig_bad.size()), par_w(par_bad.size());
        std::memcpy(orig_w.data(), orig_bad.data(), orig_bad.size());
        std::memcpy(par_w.data(), par_bad.data(), par_bad.size());

        std::vector<uint8_t> is_er(K + R, 0u);
        for (uint32_t idx : erasures) is_er[idx] = 1u;

        std::vector<void*> op(K, nullptr), pp(R, nullptr), rec_o(K, nullptr), rec_p(R, nullptr);
        cheetah::AlignedBuffer rec_o_buf(static_cast<size_t>(std::max<size_t>(1u, erasures.size())) * S);
        std::memset(rec_o_buf.data(), 0xCC, rec_o_buf.size());
        size_t rslot = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            if (is_er[j]) {
                rec_o[j] = rec_o_buf.data() + (rslot++) * S;
            } else {
                op[j] = orig_w.data() + static_cast<size_t>(j) * S;
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (is_er[K + r]) {
                rec_p[r] = rec_o_buf.data() + (rslot++) * S;
            } else {
                pp[r] = par_w.data() + static_cast<size_t>(r) * S;
            }
        }

        size_t ws_req = 0u;
        CHECK(layout_correct_workspace(codec, K, R, S, ws_req));
        cheetah::AlignedBuffer ws_buf(ws_req);
        std::vector<uint32_t> locs(R + 4u, 0xDEADBEEFu);
        CheetahErrorReport rep{};
        rep.error_indices = locs.data();
        rep.max_locations = R + 4u;

        const CheetahResult rc = execute_plan_correct(
            codec, K, R, CHEETAH_ENGINE_AUTO, isa, S,
            op.data(), pp.data(),
            erasures.empty() ? nullptr : rec_o.data(),
            (erasures.empty() || flags != CHEETAH_CORRECT_ALL) ? nullptr : rec_p.data(),
            flags, &rep, ws_buf.data(), ws_req, use_pool);
        CHECK(rc == exp_rc);
        if (exp_rc == CHEETAH_SUCCESS) {
            CHECK(rep.num_errors == exp_errors.size());
            CHECK(rep.num_erasures == erasures.size());
            std::vector<uint32_t> got(locs.begin(), locs.begin() + rep.num_errors);
            CHECK(got == exp_errors);
            if (flags == CHEETAH_CORRECT_LOCATE_ONLY) {
                CHECK(std::memcmp(orig_w.data(), orig_bad.data(), orig_bad.size()) == 0);
                CHECK(std::memcmp(par_w.data(), par_bad.data(), par_bad.size()) == 0);
            } else {
                for (uint32_t j = 0u; j < K; ++j) {
                    const uint8_t* ptr = is_er[j] ? static_cast<const uint8_t*>(rec_o[j])
                                                  : (orig_w.data() + static_cast<size_t>(j) * S);
                    CHECK(std::memcmp(ptr, orig_truth.data() + static_cast<size_t>(j) * S, S) == 0);
                }
                if (flags == CHEETAH_CORRECT_ALL) {
                    for (uint32_t r = 0u; r < R; ++r) {
                        const uint8_t* ptr = is_er[K + r] ? static_cast<const uint8_t*>(rec_p[r])
                                                          : (par_w.data() + static_cast<size_t>(r) * S);
                        CHECK(std::memcmp(ptr, par_truth.data() + static_cast<size_t>(r) * S, S) == 0);
                    }
                } else {
                    // DATA_ONLY MUST leave parity buffers untouched!
                    CHECK(std::memcmp(par_w.data(), par_bad.data(), par_bad.size()) == 0);
                }
            }
        } else {
            // Atomic 0-mutation guarantee across every surviving buffer and recovery buffer!
            CHECK(std::memcmp(orig_w.data(), orig_bad.data(), orig_bad.size()) == 0);
            CHECK(std::memcmp(par_w.data(), par_bad.data(), par_bad.size()) == 0);
            for (size_t b = 0u; b < rec_o_buf.size(); ++b) CHECK(rec_o_buf.data()[b] == 0xCCu);
        }
    };

    // 1. [H01] 255 leading zero moments on 1024+512 GF16:
    //    Setting epsilon_r = 1 on parity r = 0..255 (exact V_8 subgroup!) produces
    //    M_j = sum_{y in V_8} y^j = 0 for all 0 <= j <= 254 and M_255 = 1!
    {
        auto c1024 = make_codec_for_family(ShardECFamily::PhiLCH16, 1024u, 512u, true, isa);
        std::vector<uint32_t> exp256;
        for (uint32_t r = 0u; r < 256u; ++r) exp256.push_back(1024u + r);
        run_raw(c1024.get(), 1024u, 512u, 64u, {},
                [&](uint8_t*, uint8_t* p) {
                    for (uint32_t r = 0u; r < 256u; ++r) {
                        xor_sym16_pl(p + static_cast<size_t>(r) * 64u, 0u, 0u, 0x0001u);
                    }
                },
                CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, exp256, pool, 0x401u);

        // 2. [H26/H27/H30/H32/H38/H43/H44/H45/H51] TWOHIDE 2-projection cancellation (1T == MT!),
        //    including parity-0 (H03: alpha == 0), Path A -> Path B crossing, and 1 KiB window boundaries!
        {
            const size_t S = 16384u;  // 16 KiB: crosses 1 KiB, 4 KiB, and 8 KiB exec-tile boundaries!
            std::vector<uint32_t> exp_twohide;
            for (uint32_t i = 0u; i < 64u; ++i) exp_twohide.push_back(i * 3u);
            for (uint32_t b = 0u; b < 60u; ++b) exp_twohide.push_back(500u + b * 3u);
            exp_twohide.push_back(1024u + 0u);    // H03: parity 0 (alpha == 0) hidden!
            exp_twohide.push_back(1024u + 17u);   // hidden parity
            exp_twohide.push_back(1024u + 255u);  // hidden parity
            exp_twohide.push_back(1024u + 511u);  // hidden parity at R-1
            std::sort(exp_twohide.begin(), exp_twohide.end());

            auto inject_twohide = [&](uint8_t* o, uint8_t* p) {
                for (uint32_t i = 0u; i < 64u; ++i) {
                    xor_pattern_bytes(o + static_cast<size_t>(i * 3u) * S, 0u, S, 0x7100u + i);
                }
                for (uint32_t b = 0u; b < 60u; ++b) {
                    uint8_t* sh = o + static_cast<size_t>(500u + b * 3u) * S;
                    const size_t po = static_cast<size_t>(b) * 256u;
                    const uint16_t z = static_cast<uint16_t>(0x101u + b * 19u);
                    xor_sym16_pl(sh, po, 0u, gf16_mul_11d(z, w16_0));
                    xor_sym16_pl(sh, po, 1u, gf16_mul_11d(z, w16_1));
                    xor_sym16_pl(sh, po, 2u, gf16_mul_11d(z, w16_2));
                }
                const uint32_t hp[4] = {0u, 17u, 255u, 511u};
                const size_t hpo[4] = {960u, 1024u, 8128u, S - 64u};  // Straddles 1 KiB & 8 KiB boundaries!
                for (int k = 0; k < 4; ++k) {
                    uint8_t* sh = p + static_cast<size_t>(hp[k]) * S;
                    const uint16_t z = static_cast<uint16_t>(0x305u + k * 41u);
                    xor_sym16_pl(sh, hpo[k], 0u, gf16_mul_11d(z, w16_0));
                    xor_sym16_pl(sh, hpo[k], 1u, gf16_mul_11d(z, w16_1));
                    xor_sym16_pl(sh, hpo[k], 2u, gf16_mul_11d(z, w16_2));
                }
            };
            // Verify 1T, MT, LOCATE_ONLY, DATA_ONLY, and ALL!
            run_raw(c1024.get(), 1024u, 512u, S, {}, inject_twohide, CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, exp_twohide, nullptr, 0x427u);
            run_raw(c1024.get(), 1024u, 512u, S, {}, inject_twohide, CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, exp_twohide, pool, 0x427u);
            run_raw(c1024.get(), 1024u, 512u, S, {}, inject_twohide, CHEETAH_CORRECT_DATA_ONLY, CHEETAH_SUCCESS, exp_twohide, pool, 0x427u);
            run_raw(c1024.get(), 1024u, 512u, S, {}, inject_twohide, CHEETAH_CORRECT_LOCATE_ONLY, CHEETAH_SUCCESS, exp_twohide, pool, 0x427u);
        }

        // 3. [H38] Path A -> Path B transition during retries (14 visible -> 20 total data targets)!
        {
            const size_t S = 4096u;
            std::vector<uint32_t> exp20;
            for (uint32_t i = 0u; i < 14u; ++i) exp20.push_back(i * 10u);
            for (uint32_t i = 0u; i < 6u; ++i) exp20.push_back(400u + i * 11u);
            std::sort(exp20.begin(), exp20.end());
            run_raw(c1024.get(), 1024u, 512u, S, {},
                    [&](uint8_t* o, uint8_t*) {
                        for (uint32_t i = 0u; i < 14u; ++i)
                            xor_pattern_bytes(o + static_cast<size_t>(i * 10u) * S, 0u, S, 0x3800u + i);
                        for (uint32_t i = 0u; i < 6u; ++i) {
                            uint8_t* sh = o + static_cast<size_t>(400u + i * 11u) * S;
                            const size_t po = static_cast<size_t>(i + 1u) * 512u;
                            xor_sym16_pl(sh, po, 0u, w16_0);
                            xor_sym16_pl(sh, po, 1u, w16_1);
                            xor_sym16_pl(sh, po, 2u, w16_2);
                        }
                    },
                    CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, exp20, pool, 0x438u);
        }

        // 4. [H14/H15/H22/H23/H24] Dense mixed erasures: s=448+e=32 (m=480), s=512+e=0 (m=R),
        //    and s=448 + 33 disjoint parity errors (atomic 0-write rejection)!
        {
            const size_t S = 2048u;
            std::vector<uint32_t> er448;
            for (uint32_t i = 0u; i < 224u; ++i) er448.push_back(i * 2u);
            for (uint32_t r = 0u; r < 224u; ++r) er448.push_back(1024u + r);
            std::vector<uint32_t> exp32;
            for (uint32_t i = 0u; i < 24u; ++i) exp32.push_back(600u + i * 3u);
            for (uint32_t i = 0u; i < 8u; ++i) exp32.push_back(1024u + 300u + i * 4u);
            std::sort(exp32.begin(), exp32.end());
            run_raw(c1024.get(), 1024u, 512u, S, er448,
                    [&](uint8_t* o, uint8_t* p) {
                        for (uint32_t i = 0u; i < 20u; ++i)
                            xor_pattern_bytes(o + static_cast<size_t>(600u + i * 3u) * S, 0u, S, 0x4480u + i);
                        for (uint32_t i = 20u; i < 24u; ++i) {
                            uint8_t* sh = o + static_cast<size_t>(600u + i * 3u) * S;
                            xor_sym16_pl(sh, static_cast<size_t>(i - 19u) * 256u, 0u, w16_0);
                            xor_sym16_pl(sh, static_cast<size_t>(i - 19u) * 256u, 1u, w16_1);
                            xor_sym16_pl(sh, static_cast<size_t>(i - 19u) * 256u, 2u, w16_2);
                        }
                        for (uint32_t i = 0u; i < 8u; ++i) {
                            uint8_t* sh = p + static_cast<size_t>(300u + i * 4u) * S;
                            xor_sym16_pl(sh, static_cast<size_t>(i + 1u) * 192u, 0u, w16_0);
                            xor_sym16_pl(sh, static_cast<size_t>(i + 1u) * 192u, 1u, w16_1);
                            xor_sym16_pl(sh, static_cast<size_t>(i + 1u) * 192u, 2u, w16_2);
                        }
                    },
                    CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, exp32, pool, 0x448u);

            // H23: s=448 + 33 disjoint parity errors -> UNCORRECTABLE, 0-write!
            run_raw(c1024.get(), 1024u, 512u, S, er448,
                    [&](uint8_t*, uint8_t* p) {
                        for (uint32_t i = 0u; i < 33u; ++i) {
                            p[static_cast<size_t>(250u + i) * S + (i % 32u) * 64u] ^= 0x5Au;
                        }
                    },
                    CHEETAH_CORRECT_ALL, CHEETAH_UNCORRECTABLE, {}, pool, 0x423u);

            // H24: m == R (512 erasures, 0 errors -> vacuous zero-tail!)
            std::vector<uint32_t> er512;
            for (uint32_t i = 0u; i < 256u; ++i) er512.push_back(i * 3u);
            for (uint32_t r = 0u; r < 256u; ++r) er512.push_back(1024u + r * 2u);
            run_raw(c1024.get(), 1024u, 512u, 256u, er512,
                    [](uint8_t*, uint8_t*) {},
                    CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, {}, pool, 0x424u);
        }

        // 5. [H17/H19] c4=257 disjoint bad shards & late 257th hidden overflow -> atomic 0-write!
        {
            const size_t S = 32768u;
            run_raw(c1024.get(), 1024u, 512u, S, {},
                    [&](uint8_t* o, uint8_t*) {
                        for (uint32_t i = 0u; i < 257u; ++i) {
                            o[static_cast<size_t>(i * 3u) * S + static_cast<size_t>(i) * 64u] ^= 0x7Eu;
                        }
                    },
                    CHEETAH_CORRECT_ALL, CHEETAH_UNCORRECTABLE, {}, pool, 0x417u);

            // H19: 256 valid errors + 257th hidden error at final packet S-64!
            run_raw(c1024.get(), 1024u, 512u, S, {},
                    [&](uint8_t* o, uint8_t*) {
                        for (uint32_t i = 0u; i < 256u; ++i) {
                            xor_pattern_bytes(o + static_cast<size_t>(i * 3u) * S, 0u, 1024u, 0x4190u + i);
                        }
                        uint8_t* sh = o + static_cast<size_t>(999u) * S;
                        xor_sym16_pl(sh, S - 64u, 0u, w16_0);
                        xor_sym16_pl(sh, S - 64u, 1u, w16_1);
                        xor_sym16_pl(sh, S - 64u, 2u, w16_2);
                    },
                    CHEETAH_CORRECT_ALL, CHEETAH_UNCORRECTABLE, {}, pool, 0x419u);
        }

        // 6. [H34] Mode 1 -> Mode 2 transition boundary (1024+512 @ S=131136 = 128 KiB + 64 B = 2 Mode-2 tiles!)
        //    with split-tile TWOHIDE cancellation across both tiles + 257-shard Mode-2 atomic rejection!
        if (!under_sanitizer()) {
            const size_t S = 131136u;
            std::vector<uint32_t> exp_m2;
            for (uint32_t i = 0u; i < 20u; ++i) exp_m2.push_back(i * 5u);
            for (uint32_t i = 0u; i < 6u; ++i) exp_m2.push_back(400u + i * 7u);
            for (uint32_t i = 0u; i < 6u; ++i) exp_m2.push_back(700u + i * 7u);
            std::sort(exp_m2.begin(), exp_m2.end());
            run_raw(c1024.get(), 1024u, 512u, S, {},
                    [&](uint8_t* o, uint8_t*) {
                        for (uint32_t i = 0u; i < 20u; ++i)
                            xor_pattern_bytes(o + static_cast<size_t>(i * 5u) * S, 0u, 4096u, 0x3400u + i);
                        // 6 hidden TWOHIDE errors in Tile 0 [0..131072)
                        for (uint32_t i = 0u; i < 6u; ++i) {
                            uint8_t* sh = o + static_cast<size_t>(400u + i * 7u) * S;
                            const size_t po = 8192u + static_cast<size_t>(i) * 4096u;
                            xor_sym16_pl(sh, po, 0u, w16_0);
                            xor_sym16_pl(sh, po, 1u, w16_1);
                            xor_sym16_pl(sh, po, 2u, w16_2);
                        }
                        // 6 MORE hidden TWOHIDE errors in Tile 1 [131072..131136)
                        for (uint32_t i = 0u; i < 6u; ++i) {
                            uint8_t* sh = o + static_cast<size_t>(700u + i * 7u) * S;
                            xor_sym16_pl(sh, 131072u, 0u, w16_0);
                            xor_sym16_pl(sh, 131072u, 1u, w16_1);
                            xor_sym16_pl(sh, 131072u, 2u, w16_2);
                        }
                    },
                    CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, exp_m2, pool, 0x434u);
            // Mode-2 257-shard atomic rejection: 256 errors in Tile 0 + projection-cancelling 257th
            // error in final 64 B Tile 1 [131072..131136) -> CHEETAH_UNCORRECTABLE with 0-byte mutation!
            run_raw(c1024.get(), 1024u, 512u, S, {},
                    [&](uint8_t* o, uint8_t*) {
                        for (uint32_t i = 0u; i < 256u; ++i) {
                            xor_pattern_bytes(o + static_cast<size_t>(i * 3u) * S, 0u, 1024u, 0x34A0u + i);
                        }
                        uint8_t* sh = o + static_cast<size_t>(999u) * S;
                        xor_sym16_pl(sh, 131072u, 0u, w16_0);
                        xor_sym16_pl(sh, 131072u, 1u, w16_1);
                        xor_sym16_pl(sh, 131072u, 2u, w16_2);
                    },
                    CHEETAH_CORRECT_ALL, CHEETAH_UNCORRECTABLE, {}, pool, 0x435u);
        }
    }

    // 7. [H06] CRITICAL skip_v trap: Punctured GF8 HR 83+33 (non-unit v(y) != 1!)
    //    s_D = 11 data erasures + 11 errors (m_D = 22 > 16 -> Path B live lam_par!) with hidden
    //    GF8 p=0-cancelling pairs! Without skip_v=true, v(y)^2 would corrupt residual moments!
    {
        auto c83 = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 83u, 33u, true, isa);
        const size_t S = 1024u;
        std::vector<uint32_t> er11;
        for (uint32_t i = 0u; i < 11u; ++i) er11.push_back(i);
        std::vector<uint32_t> exp11;
        for (uint32_t i = 0u; i < 7u; ++i) exp11.push_back(20u + i * 2u);
        for (uint32_t i = 0u; i < 4u; ++i) exp11.push_back(50u + i * 3u);
        std::sort(exp11.begin(), exp11.end());
        run_raw(c83.get(), 83u, 33u, S, er11,
                [&](uint8_t* o, uint8_t*) {
                    for (uint32_t i = 0u; i < 7u; ++i)
                        xor_pattern_bytes(o + static_cast<size_t>(20u + i * 2u) * S, 0u, S, 0x8300u + i);
                    // 4 hidden errors cancelling p=0 in GF8: lam8_p0[0]*w0 ^ lam8_p0[1]*w1 == 0!
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        uint8_t* sh = o + static_cast<size_t>(50u + i * 3u) * S;
                        const size_t po = static_cast<size_t>(i + 1u) * 192u;
                        const uint8_t scale = static_cast<uint8_t>(0x13u + i * 7u);
                        sh[po + 0u] ^= gf8_mul_11d(scale, lam8_p0[1]);
                        sh[po + 1u] ^= gf8_mul_11d(scale, lam8_p0[0]);
                    }
                },
                CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, exp11, pool, 0x406u);
    }

    // 8. [H05] GF8 HR Spillover 200+50 (unit v(y) despite non-constant rho_r, m_D = 22 > 16 -> Path B!)
    {
        auto c200 = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 200u, 50u, true, isa);
        const size_t S = 1024u;
        std::vector<uint32_t> exp22;
        for (uint32_t i = 0u; i < 18u; ++i) exp22.push_back(i * 4u);
        // Include spillover data shards [192..199] + parity 0 (alpha == 0)!
        exp22.push_back(192u);
        exp22.push_back(197u);
        exp22.push_back(199u);
        exp22.push_back(200u);  // parity 0!
        std::sort(exp22.begin(), exp22.end());
        run_raw(c200.get(), 200u, 50u, S, {},
                [&](uint8_t* o, uint8_t* p) {
                    for (uint32_t i = 0u; i < 18u; ++i)
                        xor_pattern_bytes(o + static_cast<size_t>(i * 4u) * S, 0u, S, 0x2000u + i);
                    const uint32_t hslots[4] = {192u, 197u, 199u, 200u};
                    for (int k = 0; k < 4; ++k) {
                        uint8_t* sh = (hslots[k] < 200u) ? (o + static_cast<size_t>(hslots[k]) * S)
                                                         : (p + static_cast<size_t>(hslots[k] - 200u) * S);
                        const size_t po = static_cast<size_t>(k + 1u) * 192u;
                        const uint8_t sc = static_cast<uint8_t>(0x21u + k * 9u);
                        sh[po + 0u] ^= gf8_mul_11d(sc, lam8_p0[1]);
                        sh[po + 1u] ^= gf8_mul_11d(sc, lam8_p0[0]);
                    }
                },
                CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, exp22, pool, 0x405u);
    }

    // 9. [H07/H08] GF8 Low-Rate 53+178 (variable v(y)) & 53+203 (LR spillover, Path C + known_alphas deflation!)
    for (uint32_t R_lr : {178u, 203u}) {
        auto clr = make_codec_for_family(ShardECFamily::Regime1GF8LCH, 53u, R_lr, true, isa);
        const size_t S = 1024u;
        std::vector<uint32_t> exp_lr;
        for (uint32_t i = 0u; i < 18u; ++i) exp_lr.push_back(i * 2u);  // includes data 0 (alpha == 0, H02!)
        for (uint32_t i = 0u; i < 4u; ++i) exp_lr.push_back(40u + i * 3u);
        exp_lr.push_back(53u + 0u);
        exp_lr.push_back(53u + R_lr - 1u);
        std::sort(exp_lr.begin(), exp_lr.end());
        run_raw(clr.get(), 53u, R_lr, S, {},
                [&](uint8_t* o, uint8_t* p) {
                    for (uint32_t i = 0u; i < 18u; ++i)
                        xor_pattern_bytes(o + static_cast<size_t>(i * 2u) * S, 0u, S, 0x5300u + i);
                    const uint32_t hs[6] = {40u, 43u, 46u, 49u, 53u, 53u + R_lr - 1u};
                    for (int k = 0; k < 6; ++k) {
                        uint8_t* sh = (hs[k] < 53u) ? (o + static_cast<size_t>(hs[k]) * S)
                                                    : (p + static_cast<size_t>(hs[k] - 53u) * S);
                        const size_t po = static_cast<size_t>(k + 1u) * 128u;
                        const uint8_t sc = static_cast<uint8_t>(0x35u + k * 5u);
                        sh[po + 0u] ^= gf8_mul_11d(sc, lam8_p0[1]);
                        sh[po + 1u] ^= gf8_mul_11d(sc, lam8_p0[0]);
                    }
                },
                CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, exp_lr, pool, 0x407u + R_lr);
    }

    // 10. [H09/H33] CRITICAL skip_v trap on GF32 punctured 65537+55 (non-unit v(y) != 1, S=192 = 128B + 64B tail!)
    //     m_D = 20 > 16 (Path B live lam_par!) with hidden GF32 p=0-cancelling errors in BOTH 128B pkt & 64B tail!
    {
        auto c32 = make_codec_for_family(ShardECFamily::PhiLCH32, 65537u, 55u, true, isa);
        const size_t S = 192u;
        std::vector<uint32_t> exp21;
        for (uint32_t i = 0u; i < 18u; ++i) exp21.push_back(i * 3000u + 1u);
        exp21.push_back(65536u);         // last data shard (> 2^16!)
        exp21.push_back(32768u);         // hidden in 64B final tail!
        exp21.push_back(65537u + 54u);   // hidden parity at R-1!
        std::sort(exp21.begin(), exp21.end());
        run_raw(c32.get(), 65537u, 55u, S, {},
                [&](uint8_t* o, uint8_t* p) {
                    for (uint32_t i = 0u; i < 18u; ++i)
                        xor_pattern_bytes(o + static_cast<size_t>(i * 3000u + 1u) * S, 0u, S, 0x3200u + i);
                    // Hidden GF32 p=0 cancellation in full 128B packet [0..128) (stride = 32)
                    xor_sym32_pl(o + static_cast<size_t>(65536u) * S, 0u, 32u, 0u,
                                 gf32_mul_11d(0x11223344u, lam32_p0[1]));
                    xor_sym32_pl(o + static_cast<size_t>(65536u) * S, 0u, 32u, 1u,
                                 gf32_mul_11d(0x11223344u, lam32_p0[0]));
                    // Hidden GF32 p=0 cancellation in 64B tail packet [128..192) (stride = 16!)
                    xor_sym32_pl(o + static_cast<size_t>(32768u) * S, 128u, 16u, 0u,
                                 gf32_mul_11d(0x55667788u, lam32_p0[1]));
                    xor_sym32_pl(o + static_cast<size_t>(32768u) * S, 128u, 16u, 1u,
                                 gf32_mul_11d(0x55667788u, lam32_p0[0]));
                    // Hidden parity in 64B tail
                    xor_sym32_pl(p + static_cast<size_t>(54u) * S, 128u, 16u, 0u,
                                 gf32_mul_11d(0x99AABBCCu, lam32_p0[1]));
                    xor_sym32_pl(p + static_cast<size_t>(54u) * S, 128u, 16u, 1u,
                                 gf32_mul_11d(0x99AABBCCu, lam32_p0[0]));
                },
                CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, exp21, pool, 0x409u);
    }

    // 11. [H10] DirectGF8 (10+4) & DirectGF16 (300+40) hidden multi-retry with known_alphas deflation!
    {
        auto cd8 = make_codec_for_family(ShardECFamily::DirectGF8, 10u, 4u, true, isa);
        const size_t S = 512u;
        run_raw(cd8.get(), 10u, 4u, S, {},
                [&](uint8_t* o, uint8_t*) {
                    xor_pattern_bytes(o + static_cast<size_t>(0u) * S, 0u, S, 0x1040u);  // alpha == 0 (H02!)
                    uint8_t* sh = o + static_cast<size_t>(7u) * S;
                    sh[256u + 0u] ^= gf8_mul_11d(0x73u, lam8_p0[1]);
                    sh[256u + 1u] ^= gf8_mul_11d(0x73u, lam8_p0[0]);
                },
                CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, {0u, 7u}, pool, 0x410u);

        auto cd16 = make_codec_for_family(ShardECFamily::DirectGF16, 300u, 40u, true, isa);
        std::vector<uint32_t> exp12;
        for (uint32_t i = 0u; i < 8u; ++i) exp12.push_back(i * 25u);
        for (uint32_t i = 0u; i < 4u; ++i) exp12.push_back(210u + i * 17u);
        std::sort(exp12.begin(), exp12.end());
        run_raw(cd16.get(), 300u, 40u, 1024u, {},
                [&](uint8_t* o, uint8_t*) {
                    for (uint32_t i = 0u; i < 8u; ++i)
                        xor_pattern_bytes(o + static_cast<size_t>(i * 25u) * 1024u, 0u, 1024u, 0x3040u + i);
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        uint8_t* sh = o + static_cast<size_t>(210u + i * 17u) * 1024u;
                        const size_t po = static_cast<size_t>(i + 1u) * 192u;
                        xor_sym16_pl(sh, po, 0u, w16_0);
                        xor_sym16_pl(sh, po, 1u, w16_1);
                        xor_sym16_pl(sh, po, 2u, w16_2);
                    }
                },
                CHEETAH_CORRECT_ALL, CHEETAH_SUCCESS, exp12, pool, 0x411u);
    }
}


struct EcEndGuardedShard {
    uint8_t* raw = nullptr;
    size_t total_bytes = 0u;
    uint8_t* mid = nullptr;
    size_t mid_bytes = 0u;
    uint8_t* ptr = nullptr;
    size_t len = 0u;
    bool is_mmap = false;

    EcEndGuardedShard() = default;
    EcEndGuardedShard(const EcEndGuardedShard&) = delete;
    EcEndGuardedShard& operator=(const EcEndGuardedShard&) = delete;
    EcEndGuardedShard(EcEndGuardedShard&& o) noexcept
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
    EcEndGuardedShard& operator=(EcEndGuardedShard&& o) noexcept {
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
    ~EcEndGuardedShard() { release(); }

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

    void init(size_t s_bytes) {
        release();
        CHECK(s_bytes > 0u);
        len = s_bytes;
#if defined(__unix__) || defined(__APPLE__)
        const long psz_raw = ::sysconf(_SC_PAGESIZE);
        const size_t psz = (psz_raw > 0) ? static_cast<size_t>(psz_raw) : size_t(4096u);
        mid_bytes = ((s_bytes + 64u + psz - 1u) / psz) * psz;
        total_bytes = psz + mid_bytes + psz;
        void* m = ::mmap(nullptr, total_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(m != MAP_FAILED);
        raw = static_cast<uint8_t*>(m);
        mid = raw + psz;
        is_mmap = true;
        CHECK(::mprotect(mid, mid_bytes, PROT_READ | PROT_WRITE) == 0);
        ptr = mid + mid_bytes - s_bytes;
#else
        mid_bytes = s_bytes + 128u;
        total_bytes = mid_bytes;
        raw = static_cast<uint8_t*>(cheetah_alloc_aligned(total_bytes));
        CHECK(raw != nullptr);
        mid = raw;
        is_mmap = false;
        ptr = mid + mid_bytes - s_bytes;
#endif
        if (ptr > mid) {
            std::memset(mid, 0xB6, static_cast<size_t>(ptr - mid));
        }
    }

    void verify_canary() const {
        for (const uint8_t* p = mid; p < ptr; ++p) {
            CHECK(*p == 0xB6u);
        }
    }
};

void test_v11_arbitrary_s_shard_ec_and_prepared_repair(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    std::printf("[V1.1] Verifying PreparedRepairPlan + Shard-EC disjoint bulk/tail union & atomicity across arbitrary S...\n");

    // 1. IErasureCodec::prepare_repair_plan & execute_repair_plan across all internal engine classes
    //    (Native GFNI + Portable SIMD/Scalar) at non-64B S % g == 0 with PROT_NONE end-guarded shards!
    {
        std::vector<CheetahCpuIsa> test_isas = {CHEETAH_ISA_SCALAR};
        if (host_supports_isa(CHEETAH_ISA_AVX2)) test_isas.push_back(CHEETAH_ISA_AVX2);
        if (isa != CHEETAH_ISA_SCALAR && isa != CHEETAH_ISA_AVX2) test_isas.push_back(isa);

        struct PrepCase {
            ShardECFamily fam;
            uint32_t K;
            uint32_t R;
            bool altmap;
            size_t gran;
            std::array<size_t, 4> sizes;
        };
        const PrepCase pcases[] = {
            {ShardECFamily::DirectGF8,     12u,  6u,  false, 1u, {1u, 63u, 65u, 923u}},
            {ShardECFamily::Regime1GF8LCH, 32u,  16u, false, 1u, {1u, 63u, 65u, 923u}},
            {ShardECFamily::DirectGF16,    40u,  6u,  false, 2u, {2u, 62u, 66u, 922u}},
            {ShardECFamily::DirectGF16,    40u,  6u,  true,  2u, {2u, 62u, 66u, 922u}},
            {ShardECFamily::PhiLCH16,      72u,  18u, false, 2u, {2u, 62u, 66u, 986u}},
            {ShardECFamily::PhiLCH16,      72u,  18u, true,  2u, {2u, 62u, 66u, 986u}},
            {ShardECFamily::PhiLCH32,      72u,  12u, false, 4u, {4u, 60u, 68u, 132u}},
        };

        for (const auto& pc : pcases) {
            const uint32_t N = pc.K + pc.R;
            for (CheetahCpuIsa cur_isa : test_isas) {
                auto codec = make_codec_for_family(pc.fam, pc.K, pc.R, pc.altmap, cur_isa);
                for (size_t S : pc.sizes) {
                    std::vector<uint8_t> truth(static_cast<size_t>(N) * S);
                    fill_random_bytes(truth.data(), static_cast<size_t>(pc.K) * S,
                                      0x710000ULL + static_cast<uint64_t>(pc.K * 97u + S));

                    std::vector<EcEndGuardedShard> g_shards(N);
                    std::vector<const uint8_t*> enc_d(pc.K);
                    std::vector<uint8_t*> enc_p(pc.R);
                    for (uint32_t i = 0u; i < N; ++i) {
                        g_shards[i].init(S);
                        if (i < pc.K) {
                            std::memcpy(g_shards[i].ptr, truth.data() + static_cast<size_t>(i) * S, S);
                            enc_d[i] = g_shards[i].ptr;
                        } else {
                            enc_p[i - pc.K] = g_shards[i].ptr;
                        }
                    }

                    CodecWorkspace enc_ws = make_workspace(*codec, S, false, false);
                    CHECK(codec->encode(enc_d.data(), enc_p.data(), S, enc_ws, pool) == CodecStatus::Ok);
                    for (uint32_t r = 0u; r < pc.R; ++r) {
                        g_shards[pc.K + r].verify_canary();
                        std::memcpy(truth.data() + static_cast<size_t>(pc.K + r) * S,
                                    g_shards[pc.K + r].ptr, S);
                    }

                    // Test both sub-16 / small erasure count AND near-max erasure count in both DecodeModes.
                    const uint32_t erase_counts[2] = {
                        std::min<uint32_t>(3u, pc.R),
                        pc.R,
                    };
                    for (uint32_t ec : erase_counts) {
                        for (DecodeMode mode : {DecodeMode::RecoverDataOnly, DecodeMode::RecoverAllErased}) {
                            std::vector<uint8_t> mask(N, 0u);
                            const uint32_t ed = std::min<uint32_t>(pc.K, std::max<uint32_t>(1u, (ec * 2u) / 3u));
                            const uint32_t ep = ec - ed;
                            for (uint32_t e = 0u; e < ed; ++e) {
                                const uint32_t idx =
                                    (ed == 1u) ? (pc.K - 1u)
                                               : static_cast<uint32_t>((static_cast<uint64_t>(e) * (pc.K - 1u)) / (ed - 1u));
                                mask[idx] = 1u;
                            }
                            for (uint32_t e = 0u; e < ep; ++e) {
                                mask[pc.K + ((e * 2u) % pc.R)] = 1u;
                            }

                            PreparedRepairPlan plan{};
                            CHECK(codec->prepare_repair_plan(mask.data(), mode, plan) == CodecStatus::Ok);
                            CHECK(plan.valid());
                            if (pc.gran > 1u) {
                                CHECK(codec->prepared_repair_workspace_bytes(plan, S - 1u) == kWorkspaceOverflow);
                            }
                            const size_t pws_b = codec->prepared_repair_workspace_bytes(plan, S);
                            CHECK(pws_b != kWorkspaceOverflow);
                            CodecWorkspace pws;
                            if (pws_b > 0u) pws.ensure(pws_b, false, false);

                            std::vector<uint8_t*> ptrs(N);
                            for (uint32_t i = 0u; i < N; ++i) {
                                if (mask[i] != 0u) {
                                    std::memset(g_shards[i].ptr, 0xEE, S);
                                } else {
                                    std::memcpy(g_shards[i].ptr, truth.data() + static_cast<size_t>(i) * S, S);
                                }
                                ptrs[i] = g_shards[i].ptr;
                            }

                            if (pc.gran > 1u) {
                                CHECK(codec->execute_repair_plan(plan, ptrs.data(), S - 1u, pws, nullptr) ==
                                      CodecStatus::InvalidArguments);
                            }
                            CHECK(codec->execute_repair_plan(plan, ptrs.data(), S, pws,
                                                             (cur_isa == CHEETAH_ISA_SCALAR) ? nullptr : pool) ==
                                  CodecStatus::Ok);
                            const uint32_t lim = (mode == DecodeMode::RecoverAllErased) ? N : pc.K;
                            for (uint32_t i = 0u; i < N; ++i) {
                                g_shards[i].verify_canary();
                                if (i < lim) {
                                    if (std::memcmp(g_shards[i].ptr,
                                                    truth.data() + static_cast<size_t>(i) * S, S) != 0) {
                                        size_t fb = 0u;
                                        while (fb < S && g_shards[i].ptr[fb] == truth[static_cast<size_t>(i) * S + fb]) ++fb;
                                        std::fprintf(stderr,
                                                     "PREP REPAIR MISMATCH: fam=%u K=%u R=%u alt=%u isa=%u S=%zu ec=%u mode=%u strat=%u slot=%u erased=%u first_diff=%zu got=0x%02x exp=0x%02x\n",
                                                     static_cast<unsigned>(pc.fam), pc.K, pc.R,
                                                     static_cast<unsigned>(pc.altmap),
                                                     static_cast<unsigned>(cur_isa), S, ec,
                                                     static_cast<unsigned>(mode),
                                                     static_cast<unsigned>(plan.desc.strategy),
                                                     i, static_cast<unsigned>(mask[i]), fb,
                                                     static_cast<unsigned>(g_shards[i].ptr[fb]),
                                                     static_cast<unsigned>(truth[static_cast<size_t>(i) * S + fb]));
                                    }
                                    CHECK(std::memcmp(g_shards[i].ptr,
                                                      truth.data() + static_cast<size_t>(i) * S, S) == 0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Shard-EC disjoint bulk + terminal-tail error union (E_bulk U E_tail) AND
    //    mixed bulk+tail CHEETAH_UNCORRECTABLE zero-mutation atomicity across Mode-1 & Mode-2!
    {
        std::vector<CheetahCpuIsa> ec_isas = {CHEETAH_ISA_SCALAR};
        if (isa != CHEETAH_ISA_SCALAR) ec_isas.push_back(isa);

        struct UnionCase {
            ShardECFamily fam;
            uint32_t K;
            uint32_t R;
            size_t gran;
            std::vector<size_t> tail_only_sizes;
            std::vector<size_t> split_sizes; // S > packet_quantum so [0, bulk) and [bulk, S) BOTH exist!
        };
        const std::vector<UnionCase> ucases = {
            {ShardECFamily::DirectGF8,     10u,  4u,  1u,
             {1u, 31u, 63u},
             {65u, 923u, 65537u}},
            {ShardECFamily::Regime1GF8LCH, 32u,  8u,  1u,
             {1u, 63u},
             {65u, 923u, 1228u, 65537u}},
            {ShardECFamily::DirectGF16,    40u,  6u,  2u,
             {2u, 62u},
             {66u, 986u, 65538u}},
            {ShardECFamily::PhiLCH16,      72u,  8u,  2u,
             {2u, 62u},
             {66u, 986u, 65538u}},
            {ShardECFamily::PhiLCH32,      72u,  6u,  4u,
             {4u, 60u, 68u},
             {132u, 964u, 65540u}},
        };

        for (const auto& uc : ucases) {
            const uint32_t tmax = uc.R / 2u;
            CHECK(tmax >= 2u);
            for (CheetahCpuIsa cur_isa : ec_isas) {
                auto codec = make_codec_for_family(uc.fam, uc.K, uc.R, true, cur_isa);
                PinnedThreadPool* cur_pool = (cur_isa == CHEETAH_ISA_SCALAR) ? nullptr : pool;

                // 2a. Pure terminal-tail-only corruptions (S < P_pkt, bulk_bytes == 0):
                //     e = 1 (ALGO-06 Cauchy ratio fastpath on tail!) and e = tmax (BM/Forney on tail!).
                for (size_t S : uc.tail_only_sizes) {
                    run_correct_case(codec.get(), cur_isa, S, {},
                                     {{1u, S - uc.gran, uc.gran, 0xA101ULL}},
                                     CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 8u, cur_pool,
                                     0x810000ULL + S);
                    std::vector<CorruptionSpec> c_tmax;
                    for (uint32_t e = 0u; e < tmax; ++e) {
                        c_tmax.push_back({e * 3u, S - uc.gran, uc.gran, 0xA200ULL + e});
                    }
                    run_correct_case(codec.get(), cur_isa, S, {}, c_tmax,
                                     CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 16u, cur_pool,
                                     0x820000ULL + S);
                    // Exceeding tmax purely in terminal tail -> CHEETAH_UNCORRECTABLE with 0 mutation!
                    std::vector<CorruptionSpec> c_over = c_tmax;
                    c_over.push_back({uc.K + uc.R - 1u, S - uc.gran, uc.gran, 0xA2FFULL});
                    run_correct_case(codec.get(), cur_isa, S, {}, c_over,
                                     CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 16u, cur_pool,
                                     0x830000ULL + S);
                }

                // 2b. Disjoint bulk-only + terminal-tail-only error union across Mode-1 & Mode-2 (S >= 65537)!
                for (size_t S : uc.split_sizes) {
                    if (under_sanitizer() && S > 65536u && uc.K > 40u && cur_isa == CHEETAH_ISA_SCALAR) {
                        continue;
                    }
                    // Correctable disjoint union: shard 1 corrupted ONLY at byte 0 (bulk),
                    // shard K-2 corrupted ONLY at terminal symbol [S - gran, S) (tail)!
                    const std::vector<CorruptionSpec> split_ok = {
                        {1u,        0u,          uc.gran, 0xB101ULL},
                        {uc.K - 2u, S - uc.gran, uc.gran, 0xB102ULL},
                    };
                    for (uint32_t fl : {uint32_t(CHEETAH_CORRECT_ALL),
                                        uint32_t(CHEETAH_CORRECT_DATA_ONLY),
                                        uint32_t(CHEETAH_CORRECT_LOCATE_ONLY)}) {
                        const auto res = run_correct_case(codec.get(), cur_isa, S, {}, split_ok,
                                                          fl, true, CHEETAH_SUCCESS, 8u, cur_pool,
                                                          0x840000ULL + S + fl);
                        CHECK(res.report.num_errors == 2u);
                        CHECK(res.reported_indices[0] == 1u);
                        CHECK(res.reported_indices[1] == uc.K - 2u);
                    }

                    // CRITICAL ATOMICITY CASE 1:
                    // |E_bulk| == tmax (individually correctable in bulk!) AND
                    // |E_tail| == 1 on a DISJOINT shard (individually correctable in tail!),
                    // so |E_bulk U E_tail| == tmax + 1 > tmax!
                    // MUST return CHEETAH_UNCORRECTABLE with ZERO bytes mutated in bulk OR tail!
                    std::vector<CorruptionSpec> split_uncorr_a;
                    for (uint32_t e = 0u; e < tmax; ++e) {
                        split_uncorr_a.push_back({e * 2u, 0u, uc.gran, 0xC100ULL + e});
                    }
                    split_uncorr_a.push_back({uc.K - 1u, S - uc.gran, uc.gran, 0xC1FFULL});
                    run_correct_case(codec.get(), cur_isa, S, {}, split_uncorr_a,
                                     CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 16u, cur_pool,
                                     0x850000ULL + S);

                    // CRITICAL ATOMICITY CASE 2 (Symmetric):
                    // |E_bulk| == 1 AND |E_tail| == tmax on DISJOINT shards -> |E_total| == tmax + 1 > tmax!
                    // MUST return CHEETAH_UNCORRECTABLE with ZERO bytes mutated in bulk OR tail!
                    std::vector<CorruptionSpec> split_uncorr_b;
                    split_uncorr_b.push_back({0u, 0u, uc.gran, 0xD100ULL});
                    for (uint32_t e = 0u; e < tmax; ++e) {
                        split_uncorr_b.push_back({2u + e * 2u, S - uc.gran, uc.gran, 0xD200ULL + e});
                    }
                    run_correct_case(codec.get(), cur_isa, S, {}, split_uncorr_b,
                                     CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 16u, cur_pool,
                                     0x860000ULL + S);

                    // CRITICAL ATOMICITY CASE 3 (Erasures + Disjoint Bulk/Tail Errors):
                    // s = R - 2 erasures (leaving budget for at most 1 error: 2*1 + (R-2) == R),
                    // plus 1 bulk-only error AND 1 disjoint tail-only error (2*2 + (R-2) = R + 2 > R)!
                    std::vector<uint32_t> erasures;
                    for (uint32_t s = 0u; s < uc.R - 2u; ++s) {
                        erasures.push_back(10u + s);
                    }
                    const std::vector<CorruptionSpec> split_with_erasures = {
                        {0u,              0u,          uc.gran, 0xE101ULL},
                        {uc.K + uc.R - 1u, S - uc.gran, uc.gran, 0xE102ULL},
                    };
                    run_correct_case(codec.get(), cur_isa, S, erasures, split_with_erasures,
                                     CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 16u, cur_pool,
                                     0x870000ULL + S);
                }
            }
        }
    }
}

void test_philch16_subfield_proj_locator(CheetahCpuIsa isa, PinnedThreadPool* pool) {
    // Collect all live ShardECKernelTables compiled on this target.
    struct KtItem {
        const char* label;
        const ShardECKernelTable* kt;
        bool is_gfni;
    };
    std::vector<KtItem> kts;
    const ShardECKernelTable& scalar_kt = get_shard_ec_kernels_scalar();
    // Pure Scalar keeps `locate_roots_philch16 == nullptr` (0 scalar bloat/regression).
    CHECK(scalar_kt.locate_roots_philch16 == nullptr);

#if defined(__wasm__) && (defined(CHEETAH_HAS_WASM_SIMD128) || defined(__wasm_simd128__))
    kts.push_back({"WASM_SIMD128", &get_shard_ec_kernels_wasm_simd128(), false});
#endif

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    if (host_supports_isa(CHEETAH_ISA_SSSE3)) {
        kts.push_back({"SSSE3", &get_shard_ec_kernels_ssse3(), false});
    }
    if (host_supports_isa(CHEETAH_ISA_AVX2)) {
        kts.push_back({"AVX2", &get_shard_ec_kernels_avx2(), false});
    }
    if (host_supports_isa(CHEETAH_ISA_AVX2_GFNI)) {
        kts.push_back({"AVX2_GFNI", &get_shard_ec_kernels_gfni(), true});
    }
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
    if (host_supports_isa(CHEETAH_ISA_AVX512)) {
        kts.push_back({"AVX512", &get_shard_ec_kernels_avx512(), false});
    }
# endif
# if defined(CHEETAH_HAS_AVX512_GFNI)
    if (host_supports_isa(CHEETAH_ISA_AVX512_GFNI)) {
        kts.push_back({"AVX512_GFNI", &get_shard_ec_kernels_avx512_gfni(), true});
    }
# endif
#endif
#if (defined(CHEETAH_HAS_NEON) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
    if (host_supports_isa(CHEETAH_ISA_NEON)) {
        kts.push_back({"NEON_ARMV80", &get_shard_ec_kernels_neon_armv80(), false});
        kts.push_back({"NEON", &get_shard_ec_kernels_neon(), false});
    }
    if (host_supports_isa(CHEETAH_ISA_NEON_SHA3)) {
        kts.push_back({"NEON_SHA3", &get_shard_ec_kernels(static_cast<uint32_t>(CHEETAH_ISA_NEON_SHA3)), false});
    }
    if (host_supports_isa(CHEETAH_ISA_SVE2)) {
        kts.push_back({"SVE2", &get_shard_ec_kernels(static_cast<uint32_t>(CHEETAH_ISA_SVE2)), false});
    }
#endif

    auto cb8_pt = [](uint32_t idx) noexcept -> uint8_t {
        uint8_t x = 0u;
        for (uint32_t b = 0u; b < 8u; ++b) {
            if (((idx >> b) & 1u) != 0u) x ^= kCantor8[b];
        }
        return x;
    };
    auto cantor16_pt = [&](uint32_t coord) noexcept -> uint16_t {
        return static_cast<uint16_t>(cb8_pt(coord & 0xFFu)) |
               (static_cast<uint16_t>(cb8_pt((coord >> 8u) & 0xFFu)) << 8u);
    };
    auto poly_mul_linear = [](uint16_t* p, uint32_t cur_deg, uint16_t root) noexcept {
        p[cur_deg + 1u] = p[cur_deg];
        for (uint32_t j = cur_deg; j > 0u; --j) {
            p[j] = static_cast<uint16_t>(
                p[j - 1u] ^ tower_mul(p[j], root, kDefaultTowerAlpha));
        }
        p[0] = tower_mul(p[0], root, kDefaultTowerAlpha);
    };
    auto poly_mul_quad = [](uint16_t* p, uint32_t cur_deg, uint16_t c1, uint16_t c0) noexcept {
        uint16_t out[40]{};
        for (uint32_t j = 0u; j <= cur_deg; ++j) {
            out[j + 2u] ^= p[j];
            out[j + 1u] ^= tower_mul(p[j], c1, kDefaultTowerAlpha);
            out[j] ^= tower_mul(p[j], c0, kDefaultTowerAlpha);
        }
        std::memcpy(p, out, static_cast<size_t>(cur_deg + 3u) * sizeof(uint16_t));
    };

    // Find a verified c1 in GF(2^8) outside {z1^2 ^ z1} so X^2 ^ X ^ (c1 << 8) is
    // provably irreducible over GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20).
    uint8_t as_img[256]{};
    for (uint32_t z1 = 0u; z1 < 256u; ++z1) {
        const uint8_t b = static_cast<uint8_t>(z1);
        as_img[gf256_mul(b, b) ^ b] = 1u;
    }
    uint16_t irr_q0 = 0u, irr_q1 = 0u;
    for (uint32_t c1 = 1u; c1 < 256u; ++c1) {
        if (as_img[c1] == 0u) {
            if (irr_q0 == 0u) irr_q0 = static_cast<uint16_t>(c1 << 8u);
            else { irr_q1 = static_cast<uint16_t>(c1 << 8u); break; }
        }
    }
    CHECK(irr_q0 != 0u && irr_q1 != 0u && irr_q0 != irr_q1);

    // Find a verified non-cube `non_cube16` in GF(2^16)^* so (X^3 ^ non_cube16) has 0 roots
    // in GF(2^16) (hence irreducible cubic over GF(2^16)).
    std::vector<uint8_t> is_cube16(65536u, 0u);
    for (uint32_t z = 0u; z < 65536u; ++z) {
        const uint16_t z16 = static_cast<uint16_t>(z);
        const uint16_t z3 = tower_mul(tower_square(z16, kDefaultTowerAlpha), z16, kDefaultTowerAlpha);
        is_cube16[z3] = 1u;
    }
    uint16_t non_cube16 = 0u;
    for (uint32_t g = 2u; g < 65536u; ++g) {
        if (is_cube16[g] == 0u) { non_cube16 = static_cast<uint16_t>(g); break; }
    }
    CHECK(non_cube16 != 0u);

    // 1. Direct whitebox verification of `locate_roots_philch16` across every live SIMD kernel table:
    //    - All degrees deg = 5..32 across n_par in {256, 512, 1024, 2048, 4096}
    //    - Guard & crossover-gate behavior
    //    - Single-coset clusters, boundary coordinates, and low-byte projection collisions
    //    - Invalid locators: duplicate roots, out-of-domain cosets, irreducible quadratic,
    //      irreducible cubic, and rootless quartic factors.
    for (const auto& item : kts) {
        CHECK(item.kt != nullptr && item.kt->locate_roots_philch16 != nullptr);
        uint16_t dummy_p[40]{};
        dummy_p[5] = 1u;
        uint32_t out_c[40]{};
        CHECK(item.kt->locate_roots_philch16(dummy_p, 4u, 1024u, out_c) == ~uint32_t{0u});
        CHECK(item.kt->locate_roots_philch16(dummy_p, 33u, 1024u, out_c) == ~uint32_t{0u});
        CHECK(item.kt->locate_roots_philch16(dummy_p, 8u, 1001u, out_c) == ~uint32_t{0u});
        CHECK(item.kt->locate_roots_philch16(dummy_p, 8u, 8192u, out_c) == ~uint32_t{0u});

        uint64_t rng = 0x51BF1E1D16ULL;
        const uint32_t n_pars[5] = {256u, 512u, 1024u, 2048u, 4096u};
        for (uint32_t n_par : n_pars) {
            for (uint32_t deg = 5u; deg <= 32u; ++deg) {
                const bool expect_decline = (!item.is_gfni && n_par > 2048u && deg < 11u);

                const int n_pats = under_sanitizer() ? 2 : 3;
                for (int pat = 0; pat < n_pats; ++pat) {
                    uint32_t want[32]{};
                    for (uint32_t i = 0u; i < deg; ++i) {
                        uint32_t c = 0u;
                        if (pat == 0) {
                            if (i == 0u) c = 0u;
                            else if (i == 1u) c = n_par - 1u;
                            else c = static_cast<uint32_t>(splitmix64_next(rng) % n_par);
                        } else if (pat == 1) {
                            const uint32_t coset = ((deg + n_par) % (n_par >> 8u));
                            c = (coset << 8u) | static_cast<uint32_t>((i * 7u + 3u) & 0xFFu);
                        } else {
                            const uint32_t n_cos = n_par >> 8u;
                            const uint32_t low_r =
                                static_cast<uint32_t>((i / std::max<uint32_t>(1u, n_cos)) * 13u + 5u) & 0xFFu;
                            const uint32_t coset = i % n_cos;
                            c = (coset << 8u) | low_r;
                        }
                        while (std::find(want, want + i, c) != want + i) {
                            c = (c + 1u) % n_par;
                        }
                        want[i] = c;
                    }
                    std::sort(want, want + deg);

                    uint16_t p_monic[36]{};
                    p_monic[0] = 1u;
                    for (uint32_t i = 0u; i < deg; ++i) {
                        poly_mul_linear(p_monic, i, cantor16_pt(want[i]));
                    }
                    CHECK(p_monic[deg] == 1u);

                    uint32_t got[36]{};
                    const uint32_t cnt =
                        item.kt->locate_roots_philch16(p_monic, deg, n_par, got);
                    if (expect_decline) {
                        CHECK(cnt == ~uint32_t{0u});
                        continue;
                    }
                    CHECK(cnt == deg);
                    std::sort(got, got + cnt);
                    CHECK(std::memcmp(got, want, deg * sizeof(uint32_t)) == 0);
                }

                if (expect_decline) continue;

                // (a) Duplicate root: (X ^ r0)^2 * prod_{i=2}^{deg-1} (X ^ r_i)
                {
                    uint16_t p_dup[36]{};
                    p_dup[0] = 1u;
                    const uint16_t r0 = cantor16_pt(static_cast<uint32_t>(splitmix64_next(rng) % n_par));
                    poly_mul_linear(p_dup, 0u, r0);
                    poly_mul_linear(p_dup, 1u, r0);
                    for (uint32_t i = 2u; i < deg; ++i) {
                        const uint32_t ci = (i * 19u + 1u) % n_par;
                        poly_mul_linear(p_dup, i, cantor16_pt(ci));
                    }
                    uint32_t got[36]{};
                    const uint32_t cnt = item.kt->locate_roots_philch16(p_dup, deg, n_par, got);
                    CHECK(cnt != ~uint32_t{0u} && cnt < deg);
                }

                // (b) Out-of-domain root in [n_par, 65536)
                {
                    uint16_t p_ood[36]{};
                    p_ood[0] = 1u;
                    const uint32_t bad_c = n_par + static_cast<uint32_t>(splitmix64_next(rng) % (65536u - n_par));
                    poly_mul_linear(p_ood, 0u, cantor16_pt(bad_c));
                    for (uint32_t i = 1u; i < deg; ++i) {
                        poly_mul_linear(p_ood, i, cantor16_pt((i * 23u + 7u) % n_par));
                    }
                    uint32_t got[36]{};
                    const uint32_t cnt = item.kt->locate_roots_philch16(p_ood, deg, n_par, got);
                    CHECK(cnt != ~uint32_t{0u} && cnt < deg);
                }

                // (c) Irreducible quadratic factor over GF(2^16): (X^2 ^ X ^ irr_q0) * (deg - 2 valid roots)
                {
                    uint16_t p_irr2[36]{};
                    p_irr2[0] = 1u;
                    for (uint32_t i = 0u; i < deg - 2u; ++i) {
                        poly_mul_linear(p_irr2, i, cantor16_pt((i * 17u + 3u) % n_par));
                    }
                    poly_mul_quad(p_irr2, deg - 2u, 1u, irr_q0);
                    CHECK(p_irr2[deg] == 1u);
                    uint32_t got[36]{};
                    const uint32_t cnt = item.kt->locate_roots_philch16(p_irr2, deg, n_par, got);
                    CHECK(cnt != ~uint32_t{0u} && cnt == deg - 2u);
                }

                // (d) Irreducible cubic factor over GF(2^16): (X^3 ^ non_cube16) * (deg - 3 valid roots)
                {
                    uint16_t p_irr3[36]{};
                    p_irr3[0] = 1u;
                    for (uint32_t i = 0u; i < deg - 3u; ++i) {
                        poly_mul_linear(p_irr3, i, cantor16_pt((i * 29u + 11u) % n_par));
                    }
                    uint16_t out[40]{};
                    for (uint32_t j = 0u; j <= deg - 3u; ++j) {
                        out[j + 3u] ^= p_irr3[j];
                        out[j] ^= tower_mul(p_irr3[j], non_cube16, kDefaultTowerAlpha);
                    }
                    CHECK(out[deg] == 1u);
                    uint32_t got[36]{};
                    const uint32_t cnt = item.kt->locate_roots_philch16(out, deg, n_par, got);
                    CHECK(cnt != ~uint32_t{0u} && cnt == deg - 3u);
                }

                // (e) Rootless quartic factor over GF(2^16): (X^2 ^ X ^ irr_q0)(X^2 ^ X ^ irr_q1) * (deg - 4 valid roots)
                {
                    uint16_t p_irr4[40]{};
                    p_irr4[0] = 1u;
                    for (uint32_t i = 0u; i < deg - 4u; ++i) {
                        poly_mul_linear(p_irr4, i, cantor16_pt((i * 31u + 2u) % n_par));
                    }
                    poly_mul_quad(p_irr4, deg - 4u, 1u, irr_q0);
                    poly_mul_quad(p_irr4, deg - 2u, 1u, irr_q1);
                    CHECK(p_irr4[deg] == 1u);
                    uint32_t got[36]{};
                    const uint32_t cnt = item.kt->locate_roots_philch16(p_irr4, deg, n_par, got);
                    CHECK(cnt != ~uint32_t{0u} && cnt == deg - 4u);
                }
            }
        }
    }

    // 2. End-to-end `execute_plan_correct` & `LOCATE_ONLY` sweep across ALL error counts
    //    d = 1..65 on shortened N = 1001 (K = 871, R = 130, n_par = 1024, punctured gap [489, 512))
    //    comparing host SIMD ISA vs SCALAR ground truth.
    {
        const uint32_t K = 871u;
        const uint32_t R = 130u;
        const uint32_t N = K + R;  // 1001 (shortened PhiLCH16)
        const size_t S = 64u;
        auto simd_codec = make_codec_for_family(ShardECFamily::PhiLCH16, K, R, true, isa);
        auto scal_codec = make_codec_for_family(ShardECFamily::PhiLCH16, K, R, true, CHEETAH_ISA_SCALAR);

        cheetah::AlignedBuffer orig_truth(static_cast<size_t>(K) * S);
        cheetah::AlignedBuffer par_truth(static_cast<size_t>(R) * S);
        fill_random_bytes(orig_truth.data(), orig_truth.size(), 0x1001D65ULL);
        std::vector<const uint8_t*> ed(K);
        std::vector<uint8_t*> ep(R);
        for (uint32_t j = 0u; j < K; ++j) ed[j] = orig_truth.data() + static_cast<size_t>(j) * S;
        for (uint32_t r = 0u; r < R; ++r) ep[r] = par_truth.data() + static_cast<size_t>(r) * S;
        CodecWorkspace ews = make_workspace(*simd_codec, S, false, false);
        CHECK(simd_codec->encode(ed.data(), ep.data(), S, ews, pool) == CodecStatus::Ok);

        size_t ws_simd = 0u, ws_scal = 0u;
        CHECK(layout_correct_workspace(simd_codec.get(), K, R, S, ws_simd));
        CHECK(layout_correct_workspace(scal_codec.get(), K, R, S, ws_scal));
        cheetah::AlignedBuffer wbuf_simd(ws_simd), wbuf_scal(ws_scal);

        uint64_t rng = 0xBEEF1001ULL;
        for (uint32_t d = 1u; d <= 65u; ++d) {
            if (under_sanitizer() && d > 12u && d < 31u && (d & 3u) != 0u) continue;
            if (under_sanitizer() && d > 34u && d < 64u && (d & 7u) != 0u) continue;

            std::vector<uint32_t> bad_slots;
            bad_slots.reserve(d);
            for (uint32_t i = 0u; i < d; ++i) {
                uint32_t s = 0u;
                if (i == 0u) s = 0u;                          // bulk data 0
                else if (i == 1u) s = K - 1u;                 // spillover data K-1 (870)
                else if (i == 2u) s = K;                      // parity 0 (alpha == 0)
                else if (i == 3u) s = N - 1u;                 // parity R-1 (1000)
                else s = static_cast<uint32_t>(splitmix64_next(rng) % N);
                while (std::find(bad_slots.begin(), bad_slots.end(), s) != bad_slots.end()) {
                    s = (s + 1u) % N;
                }
                bad_slots.push_back(s);
            }
            std::sort(bad_slots.begin(), bad_slots.end());

            auto run_one = [&](IErasureCodec* c, CheetahCpuIsa c_isa, uint8_t* ws_p, size_t ws_n,
                               PinnedThreadPool* use_p, uint32_t flags) {
                cheetah::AlignedBuffer ow(orig_truth.size()), pw(par_truth.size());
                std::memcpy(ow.data(), orig_truth.data(), orig_truth.size());
                std::memcpy(pw.data(), par_truth.data(), par_truth.size());
                for (uint32_t idx = 0u; idx < d; ++idx) {
                    const uint32_t s = bad_slots[idx];
                    uint8_t* sh = (s < K) ? (ow.data() + static_cast<size_t>(s) * S)
                                          : (pw.data() + static_cast<size_t>(s - K) * S);
                    xor_pattern_bytes(sh, 0u, S, 0xD1000ULL + d * 128ULL + idx);
                }
                std::vector<void*> op(K), pp(R);
                for (uint32_t j = 0u; j < K; ++j) op[j] = ow.data() + static_cast<size_t>(j) * S;
                for (uint32_t r = 0u; r < R; ++r) pp[r] = pw.data() + static_cast<size_t>(r) * S;
                std::vector<uint32_t> locs(R + 4u, 0xDEADBEEFu);
                CheetahErrorReport rep{};
                rep.max_locations = R + 4u;
                rep.error_indices = locs.data();
                const CheetahResult rc = execute_plan_correct(
                    c, K, R, CHEETAH_ENGINE_AUTO, c_isa, S,
                    op.data(), pp.data(), nullptr, nullptr,
                    flags, &rep, ws_p, ws_n, use_p);
                CHECK(rc == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == d && rep.num_erasures == 0u);
                std::vector<uint32_t> got(locs.begin(), locs.begin() + d);
                CHECK(got == bad_slots);
                if (flags == CHEETAH_CORRECT_ALL) {
                    CHECK(std::memcmp(ow.data(), orig_truth.data(), orig_truth.size()) == 0);
                    CHECK(std::memcmp(pw.data(), par_truth.data(), par_truth.size()) == 0);
                }
            };

            run_one(simd_codec.get(), isa, wbuf_simd.data(), ws_simd, pool, CHEETAH_CORRECT_ALL);
            if (d == 5u || d == 11u || d == 16u || d == 32u || d == 33u || d == 65u) {
                run_one(simd_codec.get(), isa, wbuf_simd.data(), ws_simd, nullptr, CHEETAH_CORRECT_LOCATE_ONLY);
                run_one(scal_codec.get(), CHEETAH_ISA_SCALAR, wbuf_scal.data(), ws_scal, nullptr, CHEETAH_CORRECT_ALL);
            }
        }

        // Mixed erasures (data + parity) + unlocated errors at L = 32 + 66-error atomic rejection.
        {
            const std::vector<uint32_t> er = {2u, 515u, K + 1u, K + 77u};
            std::vector<CorruptionSpec> cs32;
            for (uint32_t i = 0u; i < 32u; ++i) {
                uint32_t s = (i < 28u) ? (10u + i * 30u) : (K + 5u + (i - 28u) * 15u);
                cs32.push_back({s, 0u, 0u, 0x7700ULL + i});
            }
            auto ok_mix = run_correct_case(simd_codec.get(), isa, S, er, cs32,
                                           CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 64u, pool, 0x9911ULL);
            CHECK(ok_mix.report.num_errors == 32u && ok_mix.report.num_erasures == 4u);

            std::vector<CorruptionSpec> cs66;
            for (uint32_t i = 0u; i < 66u; ++i) cs66.push_back({i * 15u, 0u, 0u, 0x8800ULL + i});
            run_correct_case(simd_codec.get(), isa, S, {}, cs66,
                             CHEETAH_CORRECT_ALL, false, CHEETAH_UNCORRECTABLE, 128u, pool, 0x9922ULL);
        }
    }

    // 3. Multi-coset shapes exercising both GFNI and non-GFNI 4096-coset crossover gate (deg=8 vs deg=16).
    {
        const struct { uint32_t K; uint32_t R; uint32_t e; } extra_shapes[] = {
            {480u,  32u,  11u},  // N = 512,  L = 11
            {992u,  32u,  11u},  // N = 1024, L = 11
            {960u,  64u,  32u},  // N = 1024, L = 32
            {130u,  871u, 16u},  // N = 1001 LowRate shortened, L = 16
            {4032u, 64u,   8u},  // N = 4096, L = 8  (crossover gate on non-GFNI, GFNI half-Horner on GFNI)
            {4032u, 64u,  16u},  // N = 4096, L = 16 (Monic Subfield-Projection on all SIMD ISAs)
        };
        for (const auto& sh : extra_shapes) {
            if (under_sanitizer() && sh.K > 2000u && sh.e == 16u) continue;
            auto c = make_codec_for_family(ShardECFamily::PhiLCH16, sh.K, sh.R, true, isa);
            std::vector<CorruptionSpec> cs;
            const uint32_t N = sh.K + sh.R;
            const uint32_t step = N / sh.e;
            for (uint32_t i = 0u; i < sh.e; ++i) {
                cs.push_back({(i * step + 3u) % N, 0u, 0u, 0xA500ULL + sh.K + i});
            }
            auto res = run_correct_case(c.get(), isa, 64u, {}, cs,
                                        CHEETAH_CORRECT_ALL, true, CHEETAH_SUCCESS, 64u, pool, 0xB600ULL + sh.K);
            CHECK(res.report.num_errors == sh.e);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool do_bench_r2_3b = false;
    uint32_t bench_threads = 1u;
    uint64_t bench_seed = 987ULL;
    uint32_t bench_reps = 31u;
    const char* bench_filter = "";
    auto parse_u64_pos = [](const char* s, uint64_t lo, uint64_t hi, uint64_t fallback) noexcept -> uint64_t {
        if (!s || !std::isdigit(static_cast<unsigned char>(s[0]))) return fallback;
        errno = 0;
        char* endp = nullptr;
        const unsigned long long parsed = std::strtoull(s, &endp, 10);
        return (errno == 0 && endp != nullptr && *endp == '\0' && parsed >= lo && parsed <= hi)
                   ? static_cast<uint64_t>(parsed)
                   : fallback;
    };
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (std::strcmp(argv[i], "--bench-r2-3b") == 0) {
            do_bench_r2_3b = true;
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            bench_threads = static_cast<uint32_t>(parse_u64_pos(argv[++i], 1u, 256u, 1u));
        } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            bench_seed = parse_u64_pos(argv[++i], 1u, 0xFFFFFFFFFFFFFFFFULL, 987ULL);
        } else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            bench_reps = static_cast<uint32_t>(parse_u64_pos(argv[++i], 1u, 1001u, 31u));
        } else if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            bench_filter = argv[++i];
        }
    }
    if (do_bench_r2_3b) {
        run_r2_3b_benchmarks(bench_seed, bench_reps, bench_filter);
        return 0;
    }
    if (do_bench) {
        run_benchmarks(bench_threads, bench_filter);
        return 0;
    }

    const CheetahCpuIsa isa = detect_best_host_isa();
    const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
    PinnedThreadPool pool(std::min<uint32_t>(8u, hw));

    test_t57_avx512_dispatch();
    test_t54_xfer06_project_dot_differential();
    test_t53_algo06_direct_gf8_exhaustive(isa, &pool);
    test_t53_algo06_all_families(isa, &pool);
    test_t51_bug17_mode2_atomicity(isa, &pool);
    test_t52_xfer11_and_tsan_concurrency(isa);
    test_r2_3b_root_finders(isa, &pool);
    test_nw3_multirow_adversarial(isa, &pool);
    test_nw6_transposed_forney_adversarial(isa, &pool);
    test_wave1_c4a_scale_xor_cmp_and_106590_1e(isa, &pool);
    test_wave1_c4b_nw6_128b_8_cases(isa, &pool);
    test_wave1_c4c_mode1_verify_widened_16mib(isa, &pool);
    test_wave4_ch_t1_residual_hazards(isa, &pool);
    test_v11_arbitrary_s_shard_ec_and_prepared_repair(isa, &pool);
    test_philch16_subfield_proj_locator(isa, &pool);

    // Large-degree (> 256) non-echelon Collaborative IRS sparse raw-lane recovery (GF16 R=384, e_cnt=288
    // across 3 groups of 96 errors confined strictly to raw lanes 1, 2, 3 in a 512-lane tile)!
    {
        constexpr uint32_t K384 = 384u;
        constexpr uint32_t R384 = 384u;
        constexpr uint32_t N384 = K384 + R384;
        constexpr size_t S384 = 1024u;  // 512 GF16 lanes -> 64 strided probes hit 0, 8, 16, ... (skipping 1, 2, 3!)
        CheetahOptions o384 = cheetah_options_default();
        o384.cpu_isa = isa;
        o384.num_threads = 1u;
        CheetahPlan* pl384 = nullptr;
        CHECK(cheetah_plan_create(K384, R384, &o384, &pl384) == CHEETAH_SUCCESS && pl384 != nullptr);
        size_t ws384_b = 0u;
        CHECK(cheetah_plan_scratch_bytes(pl384, S384, CHEETAH_OP_ENCODE | CHEETAH_OP_CORRECT, 0u, &ws384_b) ==
              CHEETAH_SUCCESS);
        cheetah::AlignedBuffer ws384(ws384_b);
        cheetah::AlignedBuffer buf384(static_cast<size_t>(N384) * S384);
        std::memset(buf384.data(), 0, static_cast<size_t>(N384) * S384);  // Valid all-zero codeword
        void* rw384[N384];
        for (uint32_t i = 0u; i < N384; ++i) {
            rw384[i] = buf384.data() + static_cast<size_t>(i) * S384;
        }
        // Group 0 (slots 0..95) at wire lane 1; Group 1 (slots 96..191) at wire lane 2;
        // Group 2 (slots 192..287) at wire lane 3 -> e_cnt = 288 > 256 (non-echelon BM path)!
        // Note PhiLCH16 planar 64B layout maps lane l in [0, 32) to low byte +l and high byte +(32+l).
        for (uint32_t g = 0u; g < 3u; ++g) {
            const size_t lane = static_cast<size_t>(g + 1u);
            for (uint32_t i = 0u; i < 96u; ++i) {
                const uint32_t slot = g * 96u + i;
                uint8_t* sh = static_cast<uint8_t*>(rw384[slot]);
                sh[lane] = static_cast<uint8_t>((i + 1u) & 0xFFu);
                sh[32u + lane] = static_cast<uint8_t>(((i + 1u) * 3u + g) & 0xFFu);
            }
        }
        std::vector<uint32_t> locs384(300u, 0u);
        CheetahErrorReport rep384 = cheetah::make_error_report(locs384.data(), 300u);
        CHECK(cheetah_plan_correct(pl384, S384, rw384, nullptr,
                                   CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                   &rep384, ws384.data(), ws384.size()) == CHEETAH_SUCCESS);
        CHECK(rep384.num_errors == 288u);
        for (uint32_t i = 0u; i < 288u; ++i) {
            CHECK(locs384[i] == i);
        }
        CHECK(all_bytes_eq(buf384.data(), static_cast<size_t>(N384) * S384, 0u));
        cheetah_plan_destroy(pl384);
    }

    // Multi-tile (2 Mode-1 slices) non-echelon Collaborative IRS pass-1 -> pass-2 cursor resumption &
    // linear-independence filter test (GF16 R=384, S=16384 -> 2 slices [0, 10880) and [10880, 16384);
    // e_cnt=288 > 256 across 14 disjoint groups at raw lanes 1..14 in slice 0 + duplicate group-0
    // direction in slice 1 so pass 1 caps slice 0 at pass1_quota=6, slice 1 adds 0 independent columns,
    // and pass 2 resumes slice 0 via tile_lane_cursor[0] with skip_proj=true to reach target_m=12)!
    {
        constexpr uint32_t K384 = 384u;
        constexpr uint32_t R384 = 384u;
        constexpr uint32_t N384 = K384 + R384;
        constexpr size_t S384_2T = 16384u;
        CheetahOptions o384 = cheetah_options_default();
        o384.cpu_isa = isa;
        o384.num_threads = 1u;
        CheetahPlan* pl384 = nullptr;
        CHECK(cheetah_plan_create(K384, R384, &o384, &pl384) == CHEETAH_SUCCESS && pl384 != nullptr);
        size_t ws384_b = 0u;
        CHECK(cheetah_plan_scratch_bytes(pl384, S384_2T, CHEETAH_OP_CORRECT, 0u, &ws384_b) ==
              CHEETAH_SUCCESS);
        cheetah::AlignedBuffer ws384(ws384_b);
        cheetah::AlignedBuffer buf384(static_cast<size_t>(N384) * S384_2T);
        std::memset(buf384.data(), 0, static_cast<size_t>(N384) * S384_2T);
        void* rw384[N384];
        for (uint32_t i = 0u; i < N384; ++i) {
            rw384[i] = buf384.data() + static_cast<size_t>(i) * S384_2T;
        }
        // 14 disjoint groups covering slots 0..287 (13 * 20 + 28 = 288) placed at raw lanes 1..14 in slice 0
        // (stride in 5440-lane slice 0 is 85, so all 64 strided probes miss lanes 1..14!).
        uint32_t slot_cur = 0u;
        for (uint32_t g = 0u; g < 14u; ++g) {
            const uint32_t g_cnt = (g == 13u) ? 28u : 20u;
            const size_t lane = static_cast<size_t>(g + 1u);
            for (uint32_t i = 0u; i < g_cnt; ++i) {
                const uint32_t slot = slot_cur++;
                uint8_t* sh = static_cast<uint8_t*>(rw384[slot]);
                sh[lane] = static_cast<uint8_t>((i + 1u) & 0xFFu);
                sh[32u + lane] = static_cast<uint8_t>(((i + 1u) * 5u + g) & 0xFFu);
                if (g == 0u) {
                    // Identical group-0 corruption in slice 1 (byte offset 10880, lane 1):
                    // marks slice 1 dirty (dirty_tile_count == 2) without adding any new linear span!
                    sh[10880u + 1u] = sh[lane];
                    sh[10880u + 32u + 1u] = sh[32u + lane];
                }
            }
        }
        CHECK(slot_cur == 288u);
        std::vector<uint32_t> locs384(300u, 0u);
        CheetahErrorReport rep384 = cheetah::make_error_report(locs384.data(), 300u);
        CHECK(cheetah_plan_correct(pl384, S384_2T, rw384, nullptr,
                                   CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                   &rep384, ws384.data(), ws384.size()) == CHEETAH_SUCCESS);
        CHECK(rep384.num_errors == 288u);
        for (uint32_t i = 0u; i < 288u; ++i) {
            CHECK(locs384[i] == i);
        }
        CHECK(all_bytes_eq(buf384.data(), static_cast<size_t>(N384) * S384_2T, 0u));
        cheetah_plan_destroy(pl384);
    }

    // Cross-ISA differential parity: run IDENTICAL inputs/seeds across SCALAR and every compiled +
    // host-supported SIMD ISA tier across Mode-1 (single & multi-slice) and Mode-2, asserting exact
    // ShardECKernelTable tier selection, identical CheetahErrorReport, and byte-identical repaired shards!
    {
        std::vector<CheetahCpuIsa> cmp_isas;
        auto add_cmp_isa = [&](CheetahCpuIsa cand) {
            if (cand == CHEETAH_ISA_SCALAR || host_supports_isa(cand)) {
                if (std::find(cmp_isas.begin(), cmp_isas.end(), cand) == cmp_isas.end()) {
                    cmp_isas.push_back(cand);
                }
            }
        };
        add_cmp_isa(CHEETAH_ISA_SCALAR);
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        add_cmp_isa(CHEETAH_ISA_SSSE3);
        add_cmp_isa(CHEETAH_ISA_AVX2);
        add_cmp_isa(CHEETAH_ISA_AVX2_GFNI);
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
        add_cmp_isa(CHEETAH_ISA_AVX512);
# endif
# if defined(CHEETAH_HAS_AVX512_GFNI)
        add_cmp_isa(CHEETAH_ISA_AVX512_GFNI);
# endif
#endif
#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
        add_cmp_isa(CHEETAH_ISA_NEON);
# if defined(CHEETAH_HAS_ARM64_SHA3) && (defined(__aarch64__) || defined(_M_ARM64))
        add_cmp_isa(CHEETAH_ISA_NEON_SHA3);
# endif
# if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
        add_cmp_isa(CHEETAH_ISA_SVE2);
# endif
#endif
        add_cmp_isa(isa);
        if (cmp_isas.size() >= 2u) {
            std::printf("[CrossISA] Verifying Scalar == all %zu host-supported ISA tiers parity (Mode-1 & Mode-2)...\n",
                        cmp_isas.size());
            auto check_cross_isa = [&](ShardECFamily fam,
                                       uint32_t K,
                                       uint32_t R,
                                       size_t S,
                                       const std::vector<CorruptionSpec>& corrs,
                                       uint64_t seed) {
                // Encode once on Scalar ground truth, then run identical corrupted stripe on every ISA!
                auto ref_codec = make_codec_for_family(fam, K, R, true, CHEETAH_ISA_SCALAR);
                cheetah::AlignedBuffer orig_truth(static_cast<size_t>(K) * S);
                cheetah::AlignedBuffer par_truth(static_cast<size_t>(R) * S);
                fill_random_bytes(orig_truth.data(), static_cast<size_t>(K) * S, seed);
                std::vector<const uint8_t*> ed(K);
                std::vector<uint8_t*> ep(R);
                for (uint32_t j = 0u; j < K; ++j) ed[j] = orig_truth.data() + static_cast<size_t>(j) * S;
                for (uint32_t r = 0u; r < R; ++r) ep[r] = par_truth.data() + static_cast<size_t>(r) * S;
                CodecWorkspace ews = make_workspace(*ref_codec, S, false, false);
                CHECK(ref_codec->encode(ed.data(), ep.data(), S, ews, nullptr) == CodecStatus::Ok);

                std::vector<uint8_t> ref_orig_out;
                std::vector<uint8_t> ref_par_out;
                CheetahErrorReport ref_rep{};
                std::vector<uint32_t> ref_locs;

                for (size_t idx = 0u; idx < cmp_isas.size(); ++idx) {
                    const CheetahCpuIsa cur_isa = cmp_isas[idx];
                    const ShardECKernelTable* exp_kt = expected_shard_ec_table_for_isa(cur_isa);
                    CHECK(exp_kt != nullptr);
                    CHECK(&get_shard_ec_kernels(static_cast<uint32_t>(cur_isa)) == exp_kt);
                    auto cur_codec = make_codec_for_family(fam, K, R, true, cur_isa);
                    cheetah::AlignedBuffer orig_w(static_cast<size_t>(K) * S);
                    cheetah::AlignedBuffer par_w(static_cast<size_t>(R) * S);
                    std::memcpy(orig_w.data(), orig_truth.data(), static_cast<size_t>(K) * S);
                    std::memcpy(par_w.data(), par_truth.data(), static_cast<size_t>(R) * S);
                    for (const auto& c : corrs) {
                        const size_t clen = (c.len == 0u) ? S : c.len;
                        uint8_t* target = (c.slot < K)
                                              ? (orig_w.data() + static_cast<size_t>(c.slot) * S)
                                              : (par_w.data() + static_cast<size_t>(c.slot - K) * S);
                        xor_pattern_bytes(target, c.off, clen, c.seed);
                    }
                    std::vector<void*> op(K), pp(R);
                    for (uint32_t j = 0u; j < K; ++j) op[j] = orig_w.data() + static_cast<size_t>(j) * S;
                    for (uint32_t r = 0u; r < R; ++r) pp[r] = par_w.data() + static_cast<size_t>(r) * S;
                    size_t ws_req = 0u;
                    CHECK(layout_correct_workspace(cur_codec.get(), K, R, S, ws_req));
                    cheetah::AlignedBuffer ws_buf(ws_req);
                    const uint32_t loc_cap = static_cast<uint32_t>(std::max<size_t>(32u, corrs.size() + 8u));
                    std::vector<uint32_t> locs(loc_cap, 0xDEADBEEFu);
                    CheetahErrorReport rep{};
                    rep.max_locations = loc_cap;
                    rep.error_indices = locs.data();
                    const CheetahResult rc = execute_plan_correct(
                        cur_codec.get(), K, R, CHEETAH_ENGINE_AUTO, cur_isa, S,
                        op.data(), pp.data(), nullptr, nullptr,
                        CHEETAH_CORRECT_ALL, &rep, ws_buf.data(), ws_req,
                        (cur_isa == CHEETAH_ISA_SCALAR) ? nullptr : &pool);
                    CHECK(rc == CHEETAH_SUCCESS);
                    CHECK(rep.max_locations == loc_cap);
                    CHECK(rep.error_indices == locs.data());
                    CHECK(std::memcmp(orig_w.data(), orig_truth.data(), static_cast<size_t>(K) * S) == 0);
                    CHECK(std::memcmp(par_w.data(), par_truth.data(), static_cast<size_t>(R) * S) == 0);
                    if (idx == 0u) {
                        ref_rep = rep;
                        ref_locs = locs;
                        ref_orig_out.assign(orig_w.data(), orig_w.data() + static_cast<size_t>(K) * S);
                        ref_par_out.assign(par_w.data(), par_w.data() + static_cast<size_t>(R) * S);
                    } else {
                        CHECK(rep.num_errors == ref_rep.num_errors);
                        CHECK(rep.num_erasures == ref_rep.num_erasures);
                        CHECK(rep.flags_out == ref_rep.flags_out);
                        CHECK(locs == ref_locs);
                        CHECK(std::memcmp(orig_w.data(), ref_orig_out.data(), static_cast<size_t>(K) * S) == 0);
                        CHECK(std::memcmp(par_w.data(), ref_par_out.data(), static_cast<size_t>(R) * S) == 0);
                    }
                }
            };

            // Mode-1 DirectGF8 (e=1 ALGO-06 data & parity, e=2 fallback)
            check_cross_isa(ShardECFamily::DirectGF8, 10u, 4u, 4096u, {{5u, 0u, 0u, 991u}}, 0xC15Au);
            check_cross_isa(ShardECFamily::DirectGF8, 10u, 4u, 4096u, {{12u, 64u, 128u, 994u}}, 0xC15Cu);
            check_cross_isa(ShardECFamily::DirectGF8, 10u, 4u, 4096u,
                            {{2u, 0u, 0u, 992u}, {11u, 0u, 0u, 993u}}, 0xC15Bu);
            // R2-3B Cross-ISA parity (L=3 cubic, L=4 Ferrari quartic, L=16 Coordinate-GCD on DirectGF16 & PhiLCH16)
            check_cross_isa(ShardECFamily::DirectGF16, 300u, 40u, 256u,
                            {{0u, 0u, 64u, 1101u}, {120u, 0u, 64u, 1102u}, {325u, 0u, 64u, 1103u}}, 0xC161u);
            check_cross_isa(ShardECFamily::PhiLCH16, 300u, 40u, 256u,
                            {{3u, 0u, 64u, 1104u}, {77u, 0u, 64u, 1105u}, {211u, 0u, 64u, 1106u}, {330u, 0u, 64u, 1107u}}, 0xC162u);
            {
                std::vector<CorruptionSpec> c16;
                for (uint32_t k = 0u; k < 16u; ++k) c16.push_back({k * 20u + 1u, 0u, 64u, 1200u + k});
                check_cross_isa(ShardECFamily::PhiLCH16, 300u, 40u, 256u, c16, 0xC163u);
            }
            // NW-3 Cross-ISA parity (rank-1 proportional, disjoint-lane, outside-prefix parity, GF32 64B tail)
            check_cross_isa(ShardECFamily::PhiLCH16, 300u, 40u, 1024u,
                            {{0u, 0u, 0u, 1401u}, {150u, 0u, 0u, 1401u}, {339u, 0u, 0u, 1401u}}, 0xC170u);
            check_cross_isa(ShardECFamily::PhiLCH32, 300u, 40u, 320u,
                            {{0u, 0u, 64u, 1411u}, {100u, 64u, 64u, 1412u},
                             {299u, 128u, 64u, 1413u}, {339u, 256u, 64u, 1414u}}, 0xC171u);
            // NW-6 Cross-ISA parity (PhiLCH16 1000+100 irregular B0 c>2 & PhiLCH32 460+52 spillover + 64B tail)
            {
                std::vector<CorruptionSpec> nw6_16;
                for (uint32_t k = 0u; k < 34u; ++k) nw6_16.push_back({k * 29u + 3u, 0u, 0u, 1500u + k});
                for (uint32_t p = 0u; p < 6u; ++p) nw6_16.push_back({1000u + p * 2u, 0u, 0u, 1550u + p});
                check_cross_isa(ShardECFamily::PhiLCH16, 1000u, 100u, 1024u, nw6_16, 0xC172u);

                std::vector<CorruptionSpec> nw6_32;
                for (uint32_t k = 0u; k < 18u; ++k) nw6_32.push_back({k * 24u + 1u, 0u, 0u, 1600u + k});
                nw6_32.push_back({450u, 0u, 0u, 1650u});  // spillover data
                nw6_32.push_back({460u, 0u, 0u, 1651u});  // parity 0
                check_cross_isa(ShardECFamily::PhiLCH32, 460u, 52u, 320u, nw6_32, 0xC173u);
            }
            // Mode-1 Multi-Slice LCH (192+64 @ 192 KiB = 3 slices: ALGO-06 sparse + split-slice e=2)
            check_cross_isa(ShardECFamily::Regime1GF8LCH, 192u, 64u, 196608u,
                            {{37u, 65536u, 128u, 995u}}, 0xC15Du);
            check_cross_isa(ShardECFamily::Regime1GF8LCH, 192u, 64u, 196608u,
                            {{11u, 0u, 128u, 996u}, {42u, 131072u, 128u, 997u}}, 0xC15Eu);
            // Mode-2 Multi-Tile LCH (192+64 @ 2 MiB = 2 Mode-2 tiles: ALGO-06 e=1 + split-tile e=2)
            if constexpr (sizeof(size_t) >= 8u) {
                const size_t tile2 = 1024u * 1024u;
                check_cross_isa(ShardECFamily::Regime1GF8LCH, 192u, 64u, 2u * tile2,
                                {{29u, 0u, 128u, 998u}, {29u, tile2 + 64u, 128u, 999u}}, 0xC15Fu);
                check_cross_isa(ShardECFamily::Regime1GF8LCH, 192u, 64u, 2u * tile2,
                                {{14u, 0u, 128u, 1001u}, {88u, tile2 + 64u, 128u, 1002u}}, 0xC160u);
            }
        }
    }


    // C-18 + Wave-4 R2 ECC Regressions:
    //   (a) Collaborative IRS (s=0 & mixed s>0 erasures) with pre-retry corrupted-buffer immutability snapshots;
    //   (b) Observable NW3 Vandermonde (m_fast=5) -> stacked Hankel (m_full=8) single-lane fallback witness;
    //   (c) W4-P0-04: R=12 NW3 5-row prefix-vanishing 1 data + 5 prefix parity = 6 <= floor(12/2) errors;
    //   (d) W4-P0-05: DirectGF8 4+3 parity (0x08, 0x0F) + general rank-deficient single-lane rejection atomicity;
    //   (e) W4-P0-06: GF16 K=1000, R=40000 Mode-2 2-tile collaborative residual scratch canary check.
    {
        struct IrsCase { uint32_t K, R, S_er, E; size_t S; };
        const IrsCase irs_cases[] = {
            {10u, 6u, 0u, 5u, 256u},
            {10u, 6u, 2u, 3u, 256u},   // Mixed s=2 erasures + e=3 errors (2e + s = 8 > 6, e <= R - s - 1 = 3)!
            {64u, 16u, 0u, 15u, 512u},
            {64u, 16u, 3u, 12u, 512u}, // Mixed s=3 erasures + e=12 errors (2e + s = 27 > 16, e <= 12)!
            {256u, 64u, 0u, 56u, 1024u},
        };
        for (const auto& ic : irs_cases) {
            CheetahPlan* iplan = nullptr;
            CheetahOptions iopts = cheetah_options_default();
            iopts.cpu_isa = isa;
            CHECK(cheetah_plan_create(ic.K, ic.R, &iopts, &iplan) == CHEETAH_SUCCESS);
            size_t iws_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(iplan, ic.S, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &iws_b) ==
                  CHEETAH_SUCCESS);
            cheetah::AlignedBuffer iws(iws_b);
            const uint32_t N = ic.K + ic.R;
            const size_t total_b = static_cast<size_t>(N) * ic.S;
            cheetah::AlignedBuffer truth(total_b);
            cheetah::AlignedBuffer work(total_b);
            cheetah::AlignedBuffer bad_snap(total_b);
            std::vector<const void*> oc(ic.K);
            std::vector<void*> pm(ic.R), srw(N);
            uint64_t s64 = 0xC18BEEFULL ^ (static_cast<uint64_t>(ic.K) << 16u) ^ (ic.S_er << 8u) ^ ic.E;
            for (uint32_t i = 0u; i < ic.K; ++i) {
                uint8_t* p = truth.data() + static_cast<size_t>(i) * ic.S;
                for (size_t b = 0u; b < ic.S; ++b) {
                    s64 = s64 * 6364136223846793005ULL + 1442695040888963407ULL;
                    p[b] = static_cast<uint8_t>(s64 >> 56u);
                }
                oc[i] = p;
            }
            for (uint32_t r = 0u; r < ic.R; ++r) {
                pm[r] = truth.data() + static_cast<size_t>(ic.K + r) * ic.S;
            }
            size_t ews_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(iplan, ic.S, CHEETAH_OP_ENCODE, 0u, &ews_b) == CHEETAH_SUCCESS);
            cheetah::AlignedBuffer ews(ews_b);
            CHECK(cheetah_plan_encode(iplan, ic.S, oc.data(), pm.data(), ews.data(), ews_b) == CHEETAH_SUCCESS);
            std::memcpy(work.data(), truth.data(), total_b);
            for (uint32_t i = 0u; i < N; ++i) srw[i] = work.data() + static_cast<size_t>(i) * ic.S;

            auto chosen = pick_distinct_slots(N, ic.S_er + ic.E, s64);
            std::vector<uint8_t> emask(N, 0u);
            for (uint32_t i = 0u; i < ic.S_er; ++i) {
                const uint32_t esl = chosen[i];
                emask[esl] = 1u;
                std::memset(work.data() + static_cast<size_t>(esl) * ic.S, 0xCC, ic.S);
            }
            std::vector<uint32_t> bad(chosen.begin() + ic.S_er, chosen.end());
            std::sort(bad.begin(), bad.end());
            for (uint32_t sl : bad) {
                uint8_t* p = work.data() + static_cast<size_t>(sl) * ic.S;
                for (size_t b = 0u; b < ic.S; ++b) {
                    s64 = s64 * 6364136223846793005ULL + 1442695040888963407ULL;
                    p[b] ^= static_cast<uint8_t>((s64 >> 56u) | 1u);
                }
            }
            // Snapshot exact corrupted + erased state BEFORE bounded-distance rejection!
            std::memcpy(bad_snap.data(), work.data(), total_b);

            std::vector<uint32_t> locs(ic.R, 0xDEADBEEFu);
            CheetahErrorReport rep{};
            rep.error_indices = locs.data();
            rep.max_locations = ic.R;
            const uint8_t* er_arg = (ic.S_er > 0u) ? emask.data() : nullptr;

            // Without COLLABORATIVE_IRS: bounded-distance 2e + s > R fails atomically with 0 buffer mutations!
            CHECK(cheetah_plan_correct(iplan, ic.S, srw.data(), er_arg,
                                       CHEETAH_CORRECT_ALL, &rep, iws.data(), iws_b) == CHEETAH_UNCORRECTABLE);
            CHECK(std::memcmp(work.data(), bad_snap.data(), total_b) == 0);

            // With COLLABORATIVE_IRS: recovers all erased + e <= R - s - 1 corrupted shards byte-for-byte!
            CHECK(cheetah_plan_correct(iplan, ic.S, srw.data(), er_arg,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                       &rep, iws.data(), iws_b) == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == ic.E);
            CHECK(rep.num_erasures == ic.S_er);
            for (uint32_t t = 0u; t < ic.E; ++t) CHECK(locs[t] == bad[t]);
            CHECK(std::memcmp(work.data(), truth.data(), total_b) == 0);
            cheetah_plan_destroy(iplan);
        }

        // (b) Observable NW3 Vandermonde (m_fast = 5) -> stacked Hankel (m_full = 8) fallback witness:
        //     On LCH 32+12 (s=0, h_max=4), corrupt 4 data shards {1, 7, 15, 29} ONLY in byte 0 (rho == 1)
        //     with weights chosen from the 3x4 GF(256) kernel of parities r = 0, 1, 2 so S_0 = S_1 = S_2 = 0!
        //     In m_fast = 5, u <= 3 have 0 = S_3 != 0 (inconsistent) and u = 4 has n_eq = rho*(5-4) = 1 < 4,
        //     forcing fallback to m_full = 8 (4x4 anti-triangular Hankel system, n_eq = 1*(8-4) = 4)!
        {
            const uint32_t K = 32u, R = 12u, N = K + R;
            const size_t S = 64u;
            CheetahOptions o = cheetah_options_default();
            o.engine = CHEETAH_ENGINE_GF256_LCH;
            o.cpu_isa = isa;
            CheetahPlan* plan = nullptr;
            CHECK(cheetah_plan_create(K, R, &o, &plan) == CHEETAH_SUCCESS);
            size_t ws_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ALL, 0u, &ws_b) == CHEETAH_SUCCESS);
            cheetah::AlignedBuffer ws(ws_b);

            // Measure exact generator column entries G[r, sl] (r=0..3) for slots {1, 7, 15, 29} via 1-hot impulses!
            const uint32_t slots4[4] = {1u, 7u, 15u, 29u};
            uint8_t G4[4][4]{};
            cheetah::AlignedBuffer imp(static_cast<size_t>(N) * S);
            std::vector<const void*> imp_d(K);
            std::vector<void*> imp_p(R);
            for (uint32_t i = 0u; i < K; ++i) imp_d[i] = imp.data() + static_cast<size_t>(i) * S;
            for (uint32_t r = 0u; r < R; ++r) imp_p[r] = imp.data() + static_cast<size_t>(K + r) * S;
            for (uint32_t c = 0u; c < 4u; ++c) {
                std::memset(imp.data(), 0, static_cast<size_t>(N) * S);
                imp.data()[static_cast<size_t>(slots4[c]) * S] = 1u;
                CHECK(cheetah_plan_encode(plan, S, imp_d.data(), imp_p.data(), ws.data(), ws_b) == CHEETAH_SUCCESS);
                for (uint32_t r = 0u; r < 4u; ++r) {
                    G4[r][c] = imp.data()[static_cast<size_t>(K + r) * S];
                }
            }
            // Solve 3x4 homogeneous system G4[0..2][0..3] * delta[0..3] = 0 in GF(256) (0x11D) with delta[3] = 1!
            uint8_t A3[3][4]{};
            for (uint32_t r = 0u; r < 3u; ++r) {
                A3[r][0] = G4[r][0];
                A3[r][1] = G4[r][1];
                A3[r][2] = G4[r][2];
                A3[r][3] = G4[r][3];  // RHS since -1 == +1 in char 2
            }
            for (uint32_t col = 0u; col < 3u; ++col) {
                uint32_t piv = col;
                while (piv < 3u && A3[piv][col] == 0u) ++piv;
                CHECK(piv < 3u);
                if (piv != col) {
                    for (uint32_t k = 0u; k < 4u; ++k) std::swap(A3[piv][k], A3[col][k]);
                }
                const uint8_t inv_p = gf256_inv(A3[col][col]);
                for (uint32_t k = col; k < 4u; ++k) A3[col][k] = gf256_mul(A3[col][k], inv_p);
                for (uint32_t r = 0u; r < 3u; ++r) {
                    if (r != col && A3[r][col] != 0u) {
                        const uint8_t f = A3[r][col];
                        for (uint32_t k = col; k < 4u; ++k) A3[r][k] ^= gf256_mul(f, A3[col][k]);
                    }
                }
            }
            const uint8_t delta4[4] = {A3[0][3], A3[1][3], A3[2][3], 1u};
            CHECK(delta4[0] != 0u && delta4[1] != 0u && delta4[2] != 0u);  // MDS 3x3 minor nonsingular!

            cheetah::AlignedBuffer truth(static_cast<size_t>(N) * S), work(static_cast<size_t>(N) * S);
            fill_random_bytes(truth.data(), static_cast<size_t>(K) * S, 0xC18FA11BACULL);
            std::vector<const void*> dc(K);
            std::vector<void*> pm(R), srw(N);
            for (uint32_t i = 0u; i < K; ++i) dc[i] = truth.data() + static_cast<size_t>(i) * S;
            for (uint32_t r = 0u; r < R; ++r) pm[r] = truth.data() + static_cast<size_t>(K + r) * S;
            CHECK(cheetah_plan_encode(plan, S, dc.data(), pm.data(), ws.data(), ws_b) == CHEETAH_SUCCESS);

            for (uint32_t cflags : {static_cast<uint32_t>(CHEETAH_CORRECT_ALL),
                                    static_cast<uint32_t>(CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS)}) {
                std::memcpy(work.data(), truth.data(), static_cast<size_t>(N) * S);
                for (uint32_t c = 0u; c < 4u; ++c) {
                    work.data()[static_cast<size_t>(slots4[c]) * S] ^= delta4[c];
                }
                for (uint32_t i = 0u; i < N; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S;
                uint32_t locs[12]{};
                CheetahErrorReport rep{};
                rep.error_indices = locs;
                rep.max_locations = 12u;
                CHECK(cheetah_plan_correct(plan, S, srw.data(), nullptr, cflags, &rep, ws.data(), ws_b) ==
                      CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 4u);
                for (uint32_t c = 0u; c < 4u; ++c) CHECK(locs[c] == slots4[c]);
                CHECK(std::memcmp(work.data(), truth.data(), static_cast<size_t>(N) * S) == 0);
            }

            // (c) W4-P0-04 regression on the same 32+12 NW3-eligible shape:
            //     Corrupt 1 data shard (j = 5) by delta = 0x73 AND the 5 NW3 prefix parities (r = 0..4)
            //     by G[r, 5] * 0x73 so the 5-row prefix syndrome vanishes identically!
            //     Total errors = 6 <= floor(12 / 2) = 6 (uniquely correctable).
            //     Both bounded-distance and COLLABORATIVE_IRS MUST recover all 6 corrupted shards and
            //     NEVER misclassify the 7 clean exterior parities (r = 5..11) as parity errors!
            std::memset(imp.data(), 0, static_cast<size_t>(N) * S);
            imp.data()[5u * S + 3u] = 0x73u;
            CHECK(cheetah_plan_encode(plan, S, imp_d.data(), imp_p.data(), ws.data(), ws_b) == CHEETAH_SUCCESS);

            for (uint32_t cflags : {static_cast<uint32_t>(CHEETAH_CORRECT_ALL),
                                    static_cast<uint32_t>(CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS),
                                    static_cast<uint32_t>(CHEETAH_CORRECT_DATA_ONLY | CHEETAH_CORRECT_COLLABORATIVE_IRS)}) {
                std::memcpy(work.data(), truth.data(), static_cast<size_t>(N) * S);
                work.data()[5u * S + 3u] ^= 0x73u;
                for (uint32_t r = 0u; r < 5u; ++r) {
                    work.data()[static_cast<size_t>(K + r) * S + 3u] ^=
                        imp.data()[static_cast<size_t>(K + r) * S + 3u];
                }
                cheetah::AlignedBuffer par_snap(static_cast<size_t>(R) * S);
                std::memcpy(par_snap.data(), work.data() + static_cast<size_t>(K) * S, static_cast<size_t>(R) * S);
                for (uint32_t i = 0u; i < N; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S;

                uint32_t locs[12]{};
                CheetahErrorReport rep{};
                rep.error_indices = locs;
                rep.max_locations = 12u;
                CHECK(cheetah_plan_correct(plan, S, srw.data(), nullptr, cflags, &rep, ws.data(), ws_b) ==
                      CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 6u);
                const uint32_t exp6[6] = {5u, K + 0u, K + 1u, K + 2u, K + 3u, K + 4u};
                for (uint32_t c = 0u; c < 6u; ++c) CHECK(locs[c] == exp6[c]);
                CHECK(std::memcmp(work.data(), truth.data(), static_cast<size_t>(K) * S) == 0);
                if ((cflags & CHEETAH_CORRECT_ALL) != 0u) {
                    CHECK(std::memcmp(work.data() + static_cast<size_t>(K) * S,
                                      truth.data() + static_cast<size_t>(K) * S,
                                      static_cast<size_t>(R) * S) == 0);
                } else {
                    CHECK(std::memcmp(work.data() + static_cast<size_t>(K) * S,
                                      par_snap.data(), static_cast<size_t>(R) * S) == 0);
                }
            }
            cheetah_plan_destroy(plan);
        }

        // (d) W4-P0-05 regression (DirectGF8 4+3 parity 0 -> ^0x08, parity 1 -> ^0x0F) + rank-deficient
        //     single-lane 5-error rejection on 10+6: MUST return CHEETAH_UNCORRECTABLE with 0 mutations!
        {
            CheetahOptions o43 = cheetah_options_default();
            o43.engine = CHEETAH_ENGINE_DIRECT;
            o43.cpu_isa = isa;
            CheetahPlan* p43 = nullptr;
            CHECK(cheetah_plan_create(4u, 3u, &o43, &p43) == CHEETAH_SUCCESS);
            const size_t S = 64u;
            size_t ws_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(p43, S, CHEETAH_OP_ALL, 0u, &ws_b) == CHEETAH_SUCCESS);
            cheetah::AlignedBuffer ws(ws_b), truth(7u * S), work(7u * S), snap(7u * S);
            fill_random_bytes(truth.data(), 4u * S, 0x50050403ULL);
            const void* dc[4] = {truth.data(), truth.data() + S, truth.data() + 2u * S, truth.data() + 3u * S};
            void* pm[3] = {truth.data() + 4u * S, truth.data() + 5u * S, truth.data() + 6u * S};
            CHECK(cheetah_plan_encode(p43, S, dc, pm, ws.data(), ws_b) == CHEETAH_SUCCESS);
            std::memcpy(work.data(), truth.data(), 7u * S);
            work.data()[4u * S + 0u] ^= 0x08u;  // Parity 0 lane 0
            work.data()[5u * S + 0u] ^= 0x0Fu;  // Parity 1 lane 0
            std::memcpy(snap.data(), work.data(), 7u * S);
            void* srw[7];
            for (uint32_t i = 0u; i < 7u; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S;

            for (uint32_t cflags : {static_cast<uint32_t>(CHEETAH_CORRECT_DATA_ONLY | CHEETAH_CORRECT_COLLABORATIVE_IRS),
                                    static_cast<uint32_t>(CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS)}) {
                uint32_t locs[4]{};
                CheetahErrorReport rep{};
                rep.error_indices = locs;
                rep.max_locations = 4u;
                CHECK(cheetah_plan_correct(p43, S, srw, nullptr, cflags, &rep, ws.data(), ws_b) ==
                      CHEETAH_UNCORRECTABLE);
                // Clean data shards 0..3 AND corrupted parities MUST remain 100% untouched!
                CHECK(std::memcmp(work.data(), snap.data(), 7u * S) == 0);
            }
            cheetah_plan_destroy(p43);

            // Single-lane rank-deficient 5 errors on 10+6 (only byte 7 corrupted across 5 shards)
            CheetahOptions o106 = cheetah_options_default();
            o106.cpu_isa = isa;
            CheetahPlan* p106 = nullptr;
            CHECK(cheetah_plan_create(10u, 6u, &o106, &p106) == CHEETAH_SUCCESS);
            size_t ws106_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(p106, S, CHEETAH_OP_ALL, 0u, &ws106_b) == CHEETAH_SUCCESS);
            cheetah::AlignedBuffer ws106(ws106_b), t16(16u * S), w16(16u * S), s16(16u * S);
            fill_random_bytes(t16.data(), 10u * S, 0x50051006ULL);
            const void* d10[10];
            void* p6[6];
            void* rw16[16];
            for (uint32_t i = 0u; i < 10u; ++i) d10[i] = t16.data() + static_cast<size_t>(i) * S;
            for (uint32_t r = 0u; r < 6u; ++r) p6[r] = t16.data() + static_cast<size_t>(10u + r) * S;
            CHECK(cheetah_plan_encode(p106, S, d10, p6, ws106.data(), ws106_b) == CHEETAH_SUCCESS);
            std::memcpy(w16.data(), t16.data(), 16u * S);
            for (uint32_t j = 0u; j < 5u; ++j) w16.data()[static_cast<size_t>(j * 2u) * S + 7u] ^= static_cast<uint8_t>(0x11u + j * 19u);
            std::memcpy(s16.data(), w16.data(), 16u * S);
            for (uint32_t i = 0u; i < 16u; ++i) rw16[i] = w16.data() + static_cast<size_t>(i) * S;
            uint32_t locs6[6]{};
            CheetahErrorReport rep6{};
            rep6.error_indices = locs6;
            rep6.max_locations = 6u;
            CHECK(cheetah_plan_correct(p106, S, rw16, nullptr,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                       &rep6, ws106.data(), ws106_b) == CHEETAH_UNCORRECTABLE);
            CHECK(std::memcmp(w16.data(), s16.data(), 16u * S) == 0);
            cheetah_plan_destroy(p106);
        }

        // (e) W4-P0-06 regression: GF16 K=1000, R=40000 Mode-2 2-tile collaborative residual scratch safety!
        //     At R=40000, b_tile_cap = 1664 B -> S = 3328 B has 2 Mode-2 tiles ([0, 1664) and [1664, 3328)).
        //     Tile 0 seeds 1 known error (slot 17), Tile 1 adds 2 independent errors (slots 311, 888) under
        //     CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS with exact canary-guarded scratch!
        if constexpr (sizeof(size_t) >= 8u) {
            const uint32_t K = 1000u, R = 40000u, N = K + R;
            const size_t S = 3328u;  // 2 * 1664 B Mode-2 tiles
            CheetahOptions o40k = cheetah_options_default();
            o40k.engine = CHEETAH_ENGINE_PHILCH16;
            o40k.cpu_isa = isa;
            o40k.num_threads = 1u;
            CheetahPlan* p40k = nullptr;
            CHECK(cheetah_plan_create(K, R, &o40k, &p40k) == CHEETAH_SUCCESS);
            size_t cws_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(p40k, S, CHEETAH_OP_CORRECT, 0u, &cws_b) == CHEETAH_SUCCESS);

            // Exact cws_b window surrounded by 64 B prefix & suffix 0x5A canaries
            cheetah::AlignedBuffer cws_canary(cws_b + 128u);
            std::memset(cws_canary.data(), 0x5A, cws_b + 128u);
            uint8_t* exact_cws = cws_canary.data() + 64u;

            // Zero-codeword valid stripe (avoids unnecessary encode time on 41,000 shards under ASan!)
            cheetah::AlignedBuffer work(static_cast<size_t>(N) * S);
            std::memset(work.data(), 0, static_cast<size_t>(N) * S);
            // Tile 0 ([0, 1664)): 1 error at slot 17
            xor_pattern_bytes(work.data() + 17u * S, 0u, 256u, 0x50060017ULL);
            // Tile 1 ([1664, 3328)): 2 independent errors at slots 311 and 888
            xor_pattern_bytes(work.data() + 311u * S, 1664u, 512u, 0x50060311ULL);
            xor_pattern_bytes(work.data() + 888u * S, 1664u, 512u, 0x50060888ULL);

            std::vector<void*> srw(N);
            for (uint32_t i = 0u; i < N; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S;
            uint32_t locs[16]{};
            CheetahErrorReport rep{};
            rep.error_indices = locs;
            rep.max_locations = 16u;
            CHECK(cheetah_plan_correct(p40k, S, srw.data(), nullptr,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                       &rep, exact_cws, cws_b) == CHEETAH_SUCCESS);
            for (size_t k = 0u; k < 64u; ++k) {
                CHECK(cws_canary.data()[k] == 0x5Au);
                CHECK(cws_canary.data()[64u + cws_b + k] == 0x5Au);
            }
            CHECK(rep.num_errors == 3u);
            CHECK(locs[0] == 17u && locs[1] == 311u && locs[2] == 888u);
            CHECK(all_bytes_eq(work.data() + 17u * S, S, 0u));
            CHECK(all_bytes_eq(work.data() + 311u * S, S, 0u));
            CHECK(all_bytes_eq(work.data() + 888u * S, S, 0u));
            cheetah_plan_destroy(p40k);

            // Also verify Shard 3B P1-1: R=4 Mode-2 2-tile collaborative residual discovery (1 error in tile 0
            // + 2 independent errors in tile 1 -> e = 3 <= R - 1 = 3 beyond half-distance in Mode-2!)
            // At R=4, b_tile_cap = 16 MiB -> S = 16 MiB + 4096 B has 2 Mode-2 tiles ([0, 16 MiB) and [16 MiB, S)).
            const uint32_t K4 = 4u, R4 = 4u, N4 = K4 + R4;
            const size_t S4 = size_t{16u} * 1024u * 1024u + 4096u;
            CheetahOptions o44 = cheetah_options_default();
            o44.cpu_isa = isa;
            o44.num_threads = 1u;
            CheetahPlan* p44 = nullptr;
            CHECK(cheetah_plan_create(K4, R4, &o44, &p44) == CHEETAH_SUCCESS);
            size_t ws44_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(p44, S4, CHEETAH_OP_CORRECT, 0u, &ws44_b) == CHEETAH_SUCCESS);
            cheetah::AlignedBuffer ws44(ws44_b);
            cheetah::AlignedBuffer w44(static_cast<size_t>(N4) * S4);
            std::memset(w44.data(), 0, static_cast<size_t>(N4) * S4);
            // Tile 0: 1 error on shard 0; Tile 1 (offset 16 MiB): 2 independent errors on shards 1 & 2!
            xor_pattern_bytes(w44.data() + 0u * S4, 0u, 256u, 0x3B110000ULL);
            xor_pattern_bytes(w44.data() + 1u * S4, size_t{16u} * 1024u * 1024u, 512u, 0x3B110001ULL);
            xor_pattern_bytes(w44.data() + 2u * S4, size_t{16u} * 1024u * 1024u, 512u, 0x3B110002ULL);
            void* srw44[8];
            for (uint32_t i = 0u; i < N4; ++i) srw44[i] = w44.data() + static_cast<size_t>(i) * S4;
            uint32_t locs44[4]{};
            CheetahErrorReport rep44{};
            rep44.error_indices = locs44;
            rep44.max_locations = 4u;
            CHECK(cheetah_plan_correct(p44, S4, srw44, nullptr,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                       &rep44, ws44.data(), ws44_b) == CHEETAH_SUCCESS);
            CHECK(rep44.num_errors == 3u);
            CHECK(locs44[0] == 0u && locs44[1] == 1u && locs44[2] == 2u);
            for (uint32_t i = 0u; i < 3u; ++i) {
                CHECK(all_bytes_eq(w44.data() + static_cast<size_t>(i) * S4, S4, 0u));
            }
            cheetah_plan_destroy(p44);

            // R5-P0-03: GF16 K=256, R=256, e=144 (137 <= e <= 256) collaborative IRS transitions
            // ws.collab_rank_buf from solve_collaborative_irs_columns (136 u32s) into
            // init_global_collab_rank_ctx echelon branch (g.pivots[0..143] explicit array lifetime)!
            {
                const uint32_t K16 = 256u, R16 = 256u, N16 = K16 + R16, E16 = 144u;
                const size_t S16 = 256u;
                CheetahOptions o16 = cheetah_options_default();
                o16.cpu_isa = isa;
                o16.num_threads = 1u;
                CheetahPlan* p16 = nullptr;
                CHECK(cheetah_plan_create(K16, R16, &o16, &p16) == CHEETAH_SUCCESS);
                size_t ws16_b = 0u;
                CHECK(cheetah_plan_scratch_bytes(p16, S16, CHEETAH_OP_CORRECT, 0u, &ws16_b) == CHEETAH_SUCCESS);
                cheetah::AlignedBuffer ws16(ws16_b);
                cheetah::AlignedBuffer w16(static_cast<size_t>(N16) * S16);
                std::memset(w16.data(), 0, static_cast<size_t>(N16) * S16);
                for (uint32_t e = 0u; e < E16; ++e) {
                    const uint32_t slot = e * 3u;
                    xor_pattern_bytes(w16.data() + static_cast<size_t>(slot) * S16, 0u, S16,
                                      0x50030000ULL + e * 977ULL);
                }
                std::vector<void*> srw16(N16);
                for (uint32_t i = 0u; i < N16; ++i) srw16[i] = w16.data() + static_cast<size_t>(i) * S16;
                std::vector<uint32_t> locs16(R16, 0u);
                CheetahErrorReport rep16{};
                rep16.error_indices = locs16.data();
                rep16.max_locations = R16;
                CHECK(cheetah_plan_correct(p16, S16, srw16.data(), nullptr,
                                           CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                           &rep16, ws16.data(), ws16_b) == CHEETAH_SUCCESS);
                CHECK(rep16.num_errors == E16);
                for (uint32_t e = 0u; e < E16; ++e) {
                    CHECK(locs16[e] == e * 3u);
                    CHECK(all_bytes_eq(w16.data() + static_cast<size_t>(e * 3u) * S16, S16, 0u));
                }
                cheetah_plan_destroy(p16);
            }

            // R5-P1-01: GF16 K=640, R=384, S=8192 (4,096 nonzero lanes cycling through 3 disjoint 96-error
            // vectors -> e=288 > 192, m_true = 3 < target_m): verifies early Schmidt-Sidorenko solve +
            // RawColSpanFilter (completes in milliseconds without 4,096x compute_grs_syndromes cliff),
            // AND verifies 2-vector rank-deficient e=288 stripe rejects quickly with 0 byte mutations!
            {
                const uint32_t K384 = 640u, R384 = 384u, N384 = K384 + R384, E384 = 288u;
                const size_t S384 = 8192u;
                const size_t lanes384 = S384 / 2u;
                CheetahOptions o384 = cheetah_options_default();
                o384.engine = CHEETAH_ENGINE_PHILCH16;  // Explicit planar GF16 wire layout (`lo`=[0..4095], `hi`=[4096..8191])
                o384.cpu_isa = isa;
                o384.num_threads = 1u;
                CheetahPlan* p384 = nullptr;
                CHECK(cheetah_plan_create(K384, R384, &o384, &p384) == CHEETAH_SUCCESS);
                size_t ws384_b = 0u;
                CHECK(cheetah_plan_scratch_bytes(p384, S384, CHEETAH_OP_CORRECT, 0u, &ws384_b) == CHEETAH_SUCCESS);
                cheetah::AlignedBuffer ws384(ws384_b);
                cheetah::AlignedBuffer w384(static_cast<size_t>(N384) * S384);
                std::vector<void*> srw384(N384);
                for (uint32_t i = 0u; i < N384; ++i) srw384[i] = w384.data() + static_cast<size_t>(i) * S384;
                std::vector<uint32_t> locs384(R384, 0u);

                // (a) Rank-deficient 2-vector e=288 witness across all 4,096 planar lanes -> CHEETAH_UNCORRECTABLE
                std::memset(w384.data(), 0, static_cast<size_t>(N384) * S384);
                for (size_t ln = 0u; ln < lanes384; ++ln) {
                    const uint32_t grp = static_cast<uint32_t>(ln & 1u);
                    const uint32_t base_e = grp * 144u;
                    for (uint32_t j = 0u; j < 144u; ++j) {
                        const uint32_t slot = (base_e + j) * 3u;
                        uint8_t* sh = w384.data() + static_cast<size_t>(slot) * S384;
                        const uint16_t val = static_cast<uint16_t>(1u + ((j * 73u + grp * 19u) & 0xFFFEu));
                        const size_t pkt_off = (ln >> 5u) * 64u + (ln & 31u);
                        sh[pkt_off] = static_cast<uint8_t>(val & 0xFFu);
                        sh[pkt_off + 32u] = static_cast<uint8_t>((val >> 8u) & 0xFFu);
                    }
                }
                cheetah::AlignedBuffer snap384(static_cast<size_t>(N384) * S384);
                std::memcpy(snap384.data(), w384.data(), static_cast<size_t>(N384) * S384);
                CheetahErrorReport rep384{};
                rep384.error_indices = locs384.data();
                rep384.max_locations = R384;
                CHECK(cheetah_plan_correct(p384, S384, srw384.data(), nullptr,
                                           CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                           &rep384, ws384.data(), ws384_b) == CHEETAH_UNCORRECTABLE);
                CHECK(std::memcmp(w384.data(), snap384.data(), static_cast<size_t>(N384) * S384) == 0);

                // (b) Full-rank 3-vector e=288 witness across all 4,096 planar lanes -> CHEETAH_SUCCESS
                std::memset(w384.data(), 0, static_cast<size_t>(N384) * S384);
                for (size_t ln = 0u; ln < lanes384; ++ln) {
                    const uint32_t grp = static_cast<uint32_t>(ln % 3u);
                    const uint32_t base_e = grp * 96u;
                    for (uint32_t j = 0u; j < 96u; ++j) {
                        const uint32_t slot = (base_e + j) * 3u;
                        uint8_t* sh = w384.data() + static_cast<size_t>(slot) * S384;
                        const uint16_t val = static_cast<uint16_t>(1u + ((j * 97u + grp * 31u) & 0xFFFEu));
                        const size_t pkt_off = (ln >> 5u) * 64u + (ln & 31u);
                        sh[pkt_off] = static_cast<uint8_t>(val & 0xFFu);
                        sh[pkt_off + 32u] = static_cast<uint8_t>((val >> 8u) & 0xFFu);
                    }
                }
                std::fill(locs384.begin(), locs384.end(), 0u);
                rep384 = CheetahErrorReport{};
                rep384.error_indices = locs384.data();
                rep384.max_locations = R384;
                CHECK(cheetah_plan_correct(p384, S384, srw384.data(), nullptr,
                                           CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                           &rep384, ws384.data(), ws384_b) == CHEETAH_SUCCESS);
                CHECK(rep384.num_errors == E384);
                for (uint32_t e = 0u; e < E384; ++e) {
                    CHECK(locs384[e] == e * 3u);
                    CHECK(all_bytes_eq(w384.data() + static_cast<size_t>(e * 3u) * S384, S384, 0u));
                }
                cheetah_plan_destroy(p384);
            }
        }
        std::printf("  [PASS] C-18 Collaborative IRS (s=0 & s>0, pre-retry immutability, NW3 Hankel fallback, W4-P0-04/05/06, R5-P0-03, R5-P1-01)\n");
    }

    // =========================================================================
    // C-19: Tier-1.0 Cauchy Prefix `Q_I = [C_{I,D} | Y_I]` (`5 <= u_B <= 16`) Fastpath &
    //       Adversarial Hiding / Innocent-Clean-Shard / Equal-Error / Rank-2 Suite
    // =========================================================================
    {
        auto gf8_mul_11d = [](uint8_t a, uint8_t b) noexcept -> uint8_t {
            uint8_t p = 0u;
            for (int i = 0; i < 8; ++i) {
                if ((b & 1u) != 0u) p ^= a;
                const bool hi = (a & 0x80u) != 0u;
                a = static_cast<uint8_t>(a << 1u);
                if (hi) a ^= 0x1Du;
                b >>= 1u;
            }
            return p;
        };
        auto gf8_inv_11d = [&](uint8_t a) noexcept -> uint8_t {
            if (a == 0u) return 0u;
            uint8_t r = 1u, base = a, exp = 254u;
            while (exp != 0u) {
                if ((exp & 1u) != 0u) r = gf8_mul_11d(r, base);
                base = gf8_mul_11d(base, base);
                exp >>= 1u;
            }
            return r;
        };
        auto cauchy_g8 = [&](uint32_t K_c, uint32_t r, uint32_t d) noexcept -> uint8_t {
            const uint8_t xr = static_cast<uint8_t>(K_c + r);
            const uint8_t kc = static_cast<uint8_t>(K_c);
            const uint8_t ur = gf8_mul_11d(xr, gf8_inv_11d(kc));
            const uint8_t vd = static_cast<uint8_t>(kc ^ static_cast<uint8_t>(d));
            return gf8_mul_11d(gf8_mul_11d(ur, vd), gf8_inv_11d(static_cast<uint8_t>(xr ^ d)));
        };

        // (1) Innocent-Clean-Shard Witness (`K = 12, R = 8` AND `K = 24, R = 24` w/ `u_B = 6`):
        //     Corrupt Data 0 with `e1` and Parity 1 with `(G[1,0] ^ G[1,1]) * e1` (plus `4 * e1`),
        //     making prefix `{Row 0, Row 1}` 100% proportional to INNOCENT CLEAN Data 1!
        {
            const uint32_t K12 = 12u, R8 = 8u, N20 = K12 + R8;
            const size_t S12 = 256u;
            CheetahOptions o12 = cheetah_options_default(); o12.cpu_isa = isa; o12.engine = CHEETAH_ENGINE_DIRECT;
            CheetahPlan* p12 = nullptr;
            CHECK(cheetah_plan_create(K12, R8, &o12, &p12) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_engine(p12) == CHEETAH_ENGINE_DIRECT);
            size_t enc_b = 0u, cor_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(p12, S12, CHEETAH_OP_ENCODE, 0u, &enc_b) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_scratch_bytes(p12, S12, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_b) == CHEETAH_SUCCESS);
            cheetah::AlignedBuffer ws(std::max<size_t>(64u, std::max(enc_b, cor_b)));
            cheetah::AlignedBuffer gold(static_cast<size_t>(N20) * S12);
            cheetah::AlignedBuffer work(static_cast<size_t>(N20) * S12);
            for (size_t b = 0u; b < static_cast<size_t>(K12) * S12; ++b) {
                gold.data()[b] = static_cast<uint8_t>((b * 131u + 17u) & 0xFFu);
            }
            const void* d_ro[12];
            void* p_rw[8];
            for (uint32_t j = 0u; j < K12; ++j) d_ro[j] = gold.data() + static_cast<size_t>(j) * S12;
            for (uint32_t r = 0u; r < R8; ++r) p_rw[r] = gold.data() + static_cast<size_t>(K12 + r) * S12;
            CHECK(cheetah_plan_encode(p12, S12, d_ro, p_rw, ws.data(), enc_b) == CHEETAH_SUCCESS);

            const uint8_t c_exact_decoy = static_cast<uint8_t>(cauchy_g8(K12, 1u, 0u) ^ cauchy_g8(K12, 1u, 1u));
            for (uint8_t p1_scale : {uint8_t{4u}, c_exact_decoy}) {
                std::memcpy(work.data(), gold.data(), static_cast<size_t>(N20) * S12);
                for (size_t b = 0u; b < S12; ++b) {
                    const uint8_t e1 = static_cast<uint8_t>(1u + ((b * 29u + 7u) % 255u));
                    work.data()[0u * S12 + b] ^= e1;                                // Corrupt Data 0
                    work.data()[(K12 + 1u) * S12 + b] ^= gf8_mul_11d(p1_scale, e1); // Corrupt Parity 1
                }
                void* srw[20];
                for (uint32_t i = 0u; i < N20; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S12;
                uint32_t locs[8]{};
                CheetahErrorReport rep{};
                rep.error_indices = locs;
                rep.max_locations = R8;
                CHECK(cheetah_plan_locate(p12, S12, srw, nullptr, &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 2u && locs[0] == 0u && locs[1] == K12 + 1u);
                // Innocent clean Data 1 MUST remain 100% untouched before and after correction!
                CHECK(std::memcmp(work.data() + 1u * S12, gold.data() + 1u * S12, S12) == 0);
                CHECK(cheetah_plan_correct(p12, S12, srw, nullptr, CHEETAH_CORRECT_ALL, &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 2u && locs[0] == 0u && locs[1] == K12 + 1u);
                CHECK(std::memcmp(work.data(), gold.data(), static_cast<size_t>(N20) * S12) == 0);
            }
            cheetah_plan_destroy(p12);
        }

        // (2) All `66` Equal-Error Pairs (`e_{t0} == e_{t1}`, `Y_0 == 0`) & All `220` Rank-2 3-Shard
        //     XOR Triples (`e_{t2} = e_{t0} ^ e_{t1}`) on `12+6` (`2e = 6 <= R`):
        {
            const uint32_t K12 = 12u, R6 = 6u, N18 = K12 + R6;
            const size_t S12 = 128u;
            CheetahOptions o12 = cheetah_options_default(); o12.cpu_isa = isa; o12.engine = CHEETAH_ENGINE_DIRECT;
            CheetahPlan* p12 = nullptr;
            CHECK(cheetah_plan_create(K12, R6, &o12, &p12) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_engine(p12) == CHEETAH_ENGINE_DIRECT);
            size_t enc_b = 0u, cor_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(p12, S12, CHEETAH_OP_ENCODE, 0u, &enc_b) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_scratch_bytes(p12, S12, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_b) == CHEETAH_SUCCESS);
            cheetah::AlignedBuffer ws(std::max<size_t>(64u, std::max(enc_b, cor_b)));
            cheetah::AlignedBuffer gold(static_cast<size_t>(N18) * S12);
            cheetah::AlignedBuffer work(static_cast<size_t>(N18) * S12);
            for (size_t b = 0u; b < static_cast<size_t>(K12) * S12; ++b) {
                gold.data()[b] = static_cast<uint8_t>((b * 73u + 41u) & 0xFFu);
            }
            const void* d_ro[12];
            void* p_rw[6];
            for (uint32_t j = 0u; j < K12; ++j) d_ro[j] = gold.data() + static_cast<size_t>(j) * S12;
            for (uint32_t r = 0u; r < R6; ++r) p_rw[r] = gold.data() + static_cast<size_t>(K12 + r) * S12;
            CHECK(cheetah_plan_encode(p12, S12, d_ro, p_rw, ws.data(), enc_b) == CHEETAH_SUCCESS);

            // All 66 equal-error pairs
            uint32_t pair_cnt = 0u;
            for (uint32_t t0 = 0u; t0 < K12; ++t0) {
                for (uint32_t t1 = t0 + 1u; t1 < K12; ++t1) {
                    ++pair_cnt;
                    std::memcpy(work.data(), gold.data(), static_cast<size_t>(N18) * S12);
                    for (size_t b = 0u; b < S12; ++b) {
                        const uint8_t ev = static_cast<uint8_t>(1u + ((b * 53u + t0 * 7u + t1) % 255u));
                        work.data()[t0 * S12 + b] ^= ev;
                        work.data()[t1 * S12 + b] ^= ev;
                    }
                    void* srw[18];
                    for (uint32_t i = 0u; i < N18; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S12;
                    uint32_t locs[6]{};
                    CheetahErrorReport rep{locs, 6u, 0u, 0u, 0u};
                    CHECK(cheetah_plan_correct(p12, S12, srw, nullptr, CHEETAH_CORRECT_ALL, &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                    CHECK(rep.num_errors == 2u && locs[0] == t0 && locs[1] == t1);
                    CHECK(std::memcmp(work.data(), gold.data(), static_cast<size_t>(N18) * S12) == 0);
                }
            }
            CHECK(pair_cnt == 66u);

            // All 220 rank-2 3-shard XOR triples (`e_{t2} = e_{t0} ^ e_{t1}` != 0 on every byte)
            uint32_t trip_cnt = 0u;
            for (uint32_t t0 = 0u; t0 < K12; ++t0) {
                for (uint32_t t1 = t0 + 1u; t1 < K12; ++t1) {
                    for (uint32_t t2 = t1 + 1u; t2 < K12; ++t2) {
                        ++trip_cnt;
                        std::memcpy(work.data(), gold.data(), static_cast<size_t>(N18) * S12);
                        for (size_t b = 0u; b < S12; ++b) {
                            const uint8_t e0 = static_cast<uint8_t>(1u + ((b * 17u + t0) % 127u));
                            const uint8_t e1 = static_cast<uint8_t>(128u + ((b * 31u + t1) % 127u));
                            const uint8_t e2 = static_cast<uint8_t>(e0 ^ e1); // Always nonzero (bit 7 == 1)!
                            work.data()[t0 * S12 + b] ^= e0;
                            work.data()[t1 * S12 + b] ^= e1;
                            work.data()[t2 * S12 + b] ^= e2;
                        }
                        void* srw[18];
                        for (uint32_t i = 0u; i < N18; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S12;
                        uint32_t locs[6]{};
                        CheetahErrorReport rep{locs, 6u, 0u, 0u, 0u};
                        CHECK(cheetah_plan_correct(p12, S12, srw, nullptr, CHEETAH_CORRECT_ALL, &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                        CHECK(rep.num_errors == 3u && locs[0] == t0 && locs[1] == t1 && locs[2] == t2);
                        CHECK(std::memcmp(work.data(), gold.data(), static_cast<size_t>(N18) * S12) == 0);
                    }
                }
            }
            CHECK(trip_cnt == 220u);
            cheetah_plan_destroy(p12);
        }

        // (3) `8+6` Rank-Deficient Hiding Cases (Rank-1 & Rank-2 across all 364 3-shard triples
        //     `data + parity`) + `5 <= u_B <= 16` Medium-Error DirectGF8 (`160+64`) Fastpath
        //     (incl. late-dirty `[3968, 4096)` partial-tile & decoy hiding inside `u_B = 8`):
        {
            const uint32_t K8 = 8u, R6 = 6u, N14 = K8 + R6;
            const size_t S8 = 128u;
            CheetahOptions o8 = cheetah_options_default(); o8.cpu_isa = isa; o8.engine = CHEETAH_ENGINE_DIRECT;
            CheetahPlan* p8 = nullptr;
            CHECK(cheetah_plan_create(K8, R6, &o8, &p8) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_engine(p8) == CHEETAH_ENGINE_DIRECT);
            size_t enc_b = 0u, cor_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(p8, S8, CHEETAH_OP_ENCODE, 0u, &enc_b) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_scratch_bytes(p8, S8, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_b) == CHEETAH_SUCCESS);
            cheetah::AlignedBuffer ws(std::max<size_t>(64u, std::max(enc_b, cor_b)));
            cheetah::AlignedBuffer gold(static_cast<size_t>(N14) * S8);
            cheetah::AlignedBuffer work(static_cast<size_t>(N14) * S8);
            for (size_t b = 0u; b < static_cast<size_t>(K8) * S8; ++b) {
                gold.data()[b] = static_cast<uint8_t>((b * 97u + 11u) & 0xFFu);
            }
            const void* d_ro[8];
            void* p_rw[6];
            for (uint32_t j = 0u; j < K8; ++j) d_ro[j] = gold.data() + static_cast<size_t>(j) * S8;
            for (uint32_t r = 0u; r < R6; ++r) p_rw[r] = gold.data() + static_cast<size_t>(K8 + r) * S8;
            CHECK(cheetah_plan_encode(p8, S8, d_ro, p_rw, ws.data(), enc_b) == CHEETAH_SUCCESS);

            uint32_t n_hiding = 0u;
            for (uint32_t i0 = 0u; i0 < N14; ++i0) {
                for (uint32_t i1 = i0 + 1u; i1 < N14; ++i1) {
                    for (uint32_t i2 = i1 + 1u; i2 < N14; ++i2) {
                        ++n_hiding;
                        std::memcpy(work.data(), gold.data(), static_cast<size_t>(N14) * S8);
                        const bool rank1_mode = ((n_hiding & 1u) != 0u);
                        for (size_t b = 0u; b < S8; ++b) {
                            const uint8_t e0 = static_cast<uint8_t>(1u + ((b * 23u + i0) % 120u));
                            const uint8_t e1 = rank1_mode
                                                   ? gf8_mul_11d(3u, e0)
                                                   : static_cast<uint8_t>(128u + ((b * 41u + i1) % 120u));
                            const uint8_t e2 = rank1_mode
                                                   ? gf8_mul_11d(5u, e0)
                                                   : static_cast<uint8_t>(e0 ^ e1);
                            work.data()[i0 * S8 + b] ^= e0;
                            work.data()[i1 * S8 + b] ^= e1;
                            work.data()[i2 * S8 + b] ^= e2;
                        }
                        void* srw[14];
                        for (uint32_t i = 0u; i < N14; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S8;
                        uint32_t locs[6]{};
                        CheetahErrorReport rep{locs, 6u, 0u, 0u, 0u};
                        CHECK(cheetah_plan_correct(p8, S8, srw, nullptr, CHEETAH_CORRECT_ALL, &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                        CHECK(rep.num_errors == 3u && locs[0] == i0 && locs[1] == i1 && locs[2] == i2);
                        CHECK(std::memcmp(work.data(), gold.data(), static_cast<size_t>(N14) * S8) == 0);
                    }
                }
            }
            CHECK(n_hiding == 364u);
            cheetah_plan_destroy(p8);
        }

        // (4) Direct `Tier 1.0 Q_I` Exercise (`160+64`, `s_D = 2` erasures + `12` corruptions across
        //     `3D+9P`, `9D+3P`, `12D+0P`, `0D+12P`, plus rank-2 hiding inside `u_B = 8` where `NW-3`
        //     declines and `Q_I` MUST reject the rank-deficient candidate and fall back to BM!):
        {
            const uint32_t K160 = 160u, R64 = 64u, N224 = K160 + R64;
            const size_t S4K = 4096u;
            CheetahOptions o160 = cheetah_options_default(); o160.cpu_isa = isa; o160.engine = CHEETAH_ENGINE_DIRECT;
            CheetahPlan* p160 = nullptr;
            CHECK(cheetah_plan_create(K160, R64, &o160, &p160) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_engine(p160) == CHEETAH_ENGINE_DIRECT);
            size_t enc_b = 0u, cor_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(p160, S4K, CHEETAH_OP_ENCODE, 0u, &enc_b) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_scratch_bytes(p160, S4K, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_b) == CHEETAH_SUCCESS);
            cheetah::AlignedBuffer ws(std::max<size_t>(64u, std::max(enc_b, cor_b)));
            cheetah::AlignedBuffer gold(static_cast<size_t>(N224) * S4K);
            cheetah::AlignedBuffer work(static_cast<size_t>(N224) * S4K);
            for (size_t b = 0u; b < static_cast<size_t>(K160) * S4K; ++b) {
                gold.data()[b] = static_cast<uint8_t>((b * 137u + 19u) & 0xFFu);
            }
            std::vector<const void*> d_ro(K160);
            std::vector<void*> p_rw(R64);
            for (uint32_t j = 0u; j < K160; ++j) d_ro[j] = gold.data() + static_cast<size_t>(j) * S4K;
            for (uint32_t r = 0u; r < R64; ++r) p_rw[r] = gold.data() + static_cast<size_t>(K160 + r) * S4K;
            CHECK(cheetah_plan_encode(p160, S4K, d_ro.data(), p_rw.data(), ws.data(), enc_b) == CHEETAH_SUCCESS);

            const uint32_t splits[4][2] = {{3u, 9u}, {9u, 3u}, {12u, 0u}, {0u, 12u}};
            for (uint32_t sp = 0u; sp < 4u; ++sp) {
                const uint32_t eD = splits[sp][0], eP = splits[sp][1];
                std::memcpy(work.data(), gold.data(), static_cast<size_t>(N224) * S4K);
                std::vector<uint8_t> erased(N224, 0u);
                erased[5u] = 1u;
                erased[77u] = 1u;
                std::memset(work.data() + 5u * S4K, 0xA5, S4K);
                std::memset(work.data() + 77u * S4K, 0x5A, S4K);
                std::vector<uint32_t> exp_errs;
                // Corrupt only the LAST 128 B `[3968, 4096)` on `sp == 1` to test dirty-packet offset scan!
                const size_t b_start = (sp == 1u) ? 3968u : 0u;
                for (uint32_t i = 0u; i < eD; ++i) {
                    const uint32_t dj = 10u + i * 11u;
                    exp_errs.push_back(dj);
                    for (size_t b = b_start; b < S4K; ++b) {
                        work.data()[static_cast<size_t>(dj) * S4K + b] ^=
                            static_cast<uint8_t>(1u + (((b * 43u + i * 17u + sp) ^ (b >> 5u)) % 255u));
                    }
                }
                for (uint32_t i = 0u; i < eP; ++i) {
                    const uint32_t pr = (sp == 0u) ? (i * 5u + 1u) : (i * 3u + 2u);
                    exp_errs.push_back(K160 + pr);
                    for (size_t b = b_start; b < S4K; ++b) {
                        work.data()[static_cast<size_t>(K160 + pr) * S4K + b] ^=
                            static_cast<uint8_t>(1u + (((b * 61u + i * 29u + sp) ^ (b >> 4u)) % 255u));
                    }
                }
                std::sort(exp_errs.begin(), exp_errs.end());
                std::vector<void*> srw(N224);
                for (uint32_t i = 0u; i < N224; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S4K;
                std::vector<uint32_t> locs(R64, 0u);
                CheetahErrorReport rep{locs.data(), R64, 0u, 0u, 0u};
                CHECK(cheetah_plan_locate(p160, S4K, srw.data(), erased.data(), &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == eD + eP && rep.num_erasures == 2u);
                for (uint32_t i = 0u; i < eD + eP; ++i) CHECK(locs[i] == exp_errs[i]);
                CHECK(cheetah_plan_correct(p160, S4K, srw.data(), erased.data(), CHEETAH_CORRECT_ALL, &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                CHECK(std::memcmp(work.data(), gold.data(), static_cast<size_t>(N224) * S4K) == 0);
            }

            // Rank-5 hiding of 8 data errors (`e_5 = e_0 ^ e_1`, `e_6 = e_2 ^ e_3`, `e_7 = e_0 ^ e_4`):
            // `NW-3` rejects (`rank == 5 > 4`), `Q_I` discovers a rank-5 premature dependency, MUST
            // reject via full-R residual BDD check, and fall back to BM to recover all 8 shards!
            {
                std::memcpy(work.data(), gold.data(), static_cast<size_t>(N224) * S4K);
                std::vector<uint8_t> erased(N224, 0u);
                erased[3u] = 1u;
                erased[99u] = 1u;
                const uint32_t d_slots[8] = {12u, 24u, 36u, 48u, 60u, 72u, 84u, 108u};
                for (size_t b = 0u; b < S4K; ++b) {
                    uint8_t basis[5];
                    for (uint32_t k = 0u; k < 5u; ++k) {
                        basis[k] = static_cast<uint8_t>((1u << k) ^ (((b * (19u + 7u * k) + k) % 7u) << 5u));
                        if (basis[k] == 0u) basis[k] = static_cast<uint8_t>(1u << k);
                    }
                    const uint8_t ev[8] = {
                        basis[0], basis[1], basis[2], basis[3], basis[4],
                        static_cast<uint8_t>(basis[0] ^ basis[1]),
                        static_cast<uint8_t>(basis[2] ^ basis[3]),
                        static_cast<uint8_t>(basis[0] ^ basis[4]),
                    };
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        work.data()[static_cast<size_t>(d_slots[j]) * S4K + b] ^= ev[j];
                    }
                }
                std::vector<void*> srw(N224);
                for (uint32_t i = 0u; i < N224; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S4K;
                std::vector<uint32_t> locs(R64, 0u);
                CheetahErrorReport rep{locs.data(), R64, 0u, 0u, 0u};
                CHECK(cheetah_plan_correct(p160, S4K, srw.data(), erased.data(), CHEETAH_CORRECT_ALL, &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 8u && rep.num_erasures == 2u);
                for (uint32_t j = 0u; j < 8u; ++j) CHECK(locs[j] == d_slots[j]);
                CHECK(std::memcmp(work.data(), gold.data(), static_cast<size_t>(N224) * S4K) == 0);
            }
            cheetah_plan_destroy(p160);
        }
        // (5) `test_q1_cauchy_direct_gf16_260_16`: Explicit `DirectGF16` (`N = 276 > 256`,
        //     `CHEETAH_ENGINE_DIRECT`) Tier-1.0 `Q_I` verification (`s_D = 1` erasure + `5` data
        //     corruptions + `2` parity corruptions = `e = 7 <= e_bdd = 7`, `2e + s = 15 <= 16 = R`):
        auto test_q1_cauchy_direct_gf16_260_16 = [&]() {
            const uint32_t K260 = 260u, R16 = 16u, N276 = K260 + R16;
            const size_t S512 = 512u;
            CheetahOptions o260 = cheetah_options_default();
            o260.cpu_isa = isa;
            o260.engine = CHEETAH_ENGINE_DIRECT;
            CheetahPlan* p260 = nullptr;
            CHECK(cheetah_plan_create(K260, R16, &o260, &p260) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_engine(p260) == CHEETAH_ENGINE_DIRECT);
            size_t enc_b = 0u, cor_b = 0u;
            CHECK(cheetah_plan_scratch_bytes(p260, S512, CHEETAH_OP_ENCODE, 0u, &enc_b) == CHEETAH_SUCCESS);
            CHECK(cheetah_plan_scratch_bytes(p260, S512, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_b) == CHEETAH_SUCCESS);
            cheetah::AlignedBuffer ws(std::max<size_t>(64u, std::max(enc_b, cor_b)));
            cheetah::AlignedBuffer gold(static_cast<size_t>(N276) * S512);
            cheetah::AlignedBuffer work(static_cast<size_t>(N276) * S512);
            for (size_t b = 0u; b < static_cast<size_t>(K260) * S512; ++b) {
                gold.data()[b] = static_cast<uint8_t>(((b * 149u + 37u) ^ (b >> 7u)) & 0xFFu);
            }
            std::vector<const void*> d_ro(K260);
            std::vector<void*> p_rw(R16);
            for (uint32_t j = 0u; j < K260; ++j) d_ro[j] = gold.data() + static_cast<size_t>(j) * S512;
            for (uint32_t r = 0u; r < R16; ++r) p_rw[r] = gold.data() + static_cast<size_t>(K260 + r) * S512;
            CHECK(cheetah_plan_encode(p260, S512, d_ro.data(), p_rw.data(), ws.data(), enc_b) == CHEETAH_SUCCESS);

            std::memcpy(work.data(), gold.data(), static_cast<size_t>(N276) * S512);
            std::vector<uint8_t> erased(N276, 0u);
            erased[13u] = 1u;
            std::memset(work.data() + 13u * S512, 0xCC, S512);
            const uint32_t err_slots[7] = {4u, 57u, 119u, 188u, 251u, K260 + 11u, K260 + 14u};
            for (uint32_t idx = 0u; idx < 7u; ++idx) {
                const uint32_t sl = err_slots[idx];
                for (size_t b = 0u; b < S512; ++b) {
                    work.data()[static_cast<size_t>(sl) * S512 + b] ^=
                        static_cast<uint8_t>(1u + (((b * (31u + 17u * idx) + idx * 53u) ^ (b >> 4u)) % 255u));
                }
            }
            std::vector<void*> srw(N276);
            for (uint32_t i = 0u; i < N276; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S512;
            uint32_t locs[16]{};
            CheetahErrorReport rep{locs, 16u, 0u, 0u, 0u};
            CHECK(cheetah_plan_locate(p260, S512, srw.data(), erased.data(), &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 7u && rep.num_erasures == 1u);
            for (uint32_t i = 0u; i < 7u; ++i) CHECK(locs[i] == err_slots[i]);
            CHECK(cheetah_plan_correct(p260, S512, srw.data(), erased.data(), CHEETAH_CORRECT_ALL, &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
            CHECK(rep.num_errors == 7u && rep.num_erasures == 1u);
            CHECK(std::memcmp(work.data() + 13u * S512, gold.data() + 13u * S512, S512) == 0);
            CHECK(std::memcmp(work.data(), gold.data(), static_cast<size_t>(N276) * S512) == 0);
            cheetah_plan_destroy(p260);
        };
        test_q1_cauchy_direct_gf16_260_16();

        // (6) `test_q1_cauchy_mode2_transactional_dirty_par_rollback` (`TA-C01` + `TA-C04` Atomic Regression):
        //     Exercises BOTH Mode-2 multi-tile (`K = 20, R = 200`, `s_P = 184` erased parity rows -> `16`
        //     surviving parity rows `0..15`, `e_bdd = 8`, `b_tile_cap = 335,488 B`, `S = 339,584 B` = 2 tiles)
        //     AND Mode-1 multi-subtile (`K = 20, R = 16`, `S = 512 B` = 2 x 256 B subtiles) rollback:
        //       * Tile 0 carries `5` data errors `{0, 1, 2, 3, 4}` (`5 > kNw3MaxH = 4`, so `ALGO-06` and `NW-3`
        //         decline, and `Q_I` certifies `tprime_slots = {0..4}`, `r_solve = {0..4}`, `clean_pref_rows = {0..5}`).
        //       * Tile 1 introduces `2` additional data errors `{5, 6}` (`e_total = 7 <= e_bdd = 8`, strictly inside
        //         `2e + s <= R`!) scaled by their exact Schur-complement ratio modulo `G[{0..4}, {0..4}]` so the
        //         only unsolved `clean_pref_row` (`row 5`) vanishes while outside-prefix rows `6, 7, 8, 9` are nonzero.
        //       * Without transactional `verify_q1_cauchy_tile`, `record_dirty_par` stuffs `max_dirty_p = 3` innocent
        //         parity rows `{6, 7, 8}` into `q1_cand.dirty_par` before rejecting on row `9`, causing
        //         `finalize_q1_cauchy_support` to exhaust `e_max = 8` and fail with false `CHEETAH_UNCORRECTABLE`!
        auto test_q1_cauchy_mode2_transactional_dirty_par_rollback = [&]() {
            const uint32_t K20 = 20u;
            // Compute exact Schur-complement scalars sigma_5, sigma_6 of cols 5, 6 on row 5 modulo G[0..4, 0..4]:
            uint8_t aug[5][7]{};
            for (uint32_t r = 0u; r < 5u; ++r) {
                for (uint32_t c = 0u; c < 5u; ++c) aug[r][c] = cauchy_g8(K20, r, c);
                aug[r][5] = cauchy_g8(K20, r, 5u);
                aug[r][6] = cauchy_g8(K20, r, 6u);
            }
            for (uint32_t p = 0u; p < 5u; ++p) {
                uint32_t piv = p;
                while (piv < 5u && aug[piv][p] == 0u) ++piv;
                CHECK(piv < 5u);
                if (piv != p) {
                    for (uint32_t c = 0u; c < 7u; ++c) std::swap(aug[p][c], aug[piv][c]);
                }
                const uint8_t inv_p = gf8_inv_11d(aug[p][p]);
                for (uint32_t c = p; c < 7u; ++c) aug[p][c] = gf8_mul_11d(aug[p][c], inv_p);
                for (uint32_t r = 0u; r < 5u; ++r) {
                    if (r == p || aug[r][p] == 0u) continue;
                    const uint8_t fac = aug[r][p];
                    for (uint32_t c = p; c < 7u; ++c) {
                        aug[r][c] ^= gf8_mul_11d(fac, aug[p][c]);
                    }
                }
            }
            uint8_t sigma5 = cauchy_g8(K20, 5u, 5u);
            uint8_t sigma6 = cauchy_g8(K20, 5u, 6u);
            for (uint32_t c = 0u; c < 5u; ++c) {
                sigma5 ^= gf8_mul_11d(cauchy_g8(K20, 5u, c), aug[c][5]);
                sigma6 ^= gf8_mul_11d(cauchy_g8(K20, 5u, c), aug[c][6]);
            }
            CHECK(sigma5 != 0u && sigma6 != 0u);
            const uint8_t cancel_ratio_6_per_5 = gf8_mul_11d(sigma5, gf8_inv_11d(sigma6));
            CHECK(cancel_ratio_6_per_5 != 0u);

            // (6a) Mode-2 multi-tile (`20+200`, `184` erased parity shards -> `16` surviving, `S = 339,584 B`):
            {
                const uint32_t R200 = 200u, N220 = K20 + R200;
                const size_t b_tile_cap = ((size_t{64u} * 1024u * 1024u / R200) / 64u) * 64u; // 335,488 B
                const size_t S_m2 = b_tile_cap + 4096u;                                        // 339,584 B (2 Mode-2 tiles)
                CheetahOptions o20 = cheetah_options_default();
                o20.cpu_isa = isa;
                o20.engine = CHEETAH_ENGINE_DIRECT;
                CheetahPlan* p20 = nullptr;
                CHECK(cheetah_plan_create(K20, R200, &o20, &p20) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_engine(p20) == CHEETAH_ENGINE_DIRECT);
                size_t enc_b = 0u, cor_b = 0u;
                CHECK(cheetah_plan_scratch_bytes(p20, S_m2, CHEETAH_OP_ENCODE, 0u, &enc_b) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_scratch_bytes(p20, S_m2, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_b) == CHEETAH_SUCCESS);
                cheetah::AlignedBuffer ws(std::max<size_t>(64u, std::max(enc_b, cor_b)));
                cheetah::AlignedBuffer gold(static_cast<size_t>(N220) * S_m2);
                cheetah::AlignedBuffer work(static_cast<size_t>(N220) * S_m2);
                for (size_t b = 0u; b < static_cast<size_t>(K20) * S_m2; ++b) {
                    gold.data()[b] = static_cast<uint8_t>(((b * 131u + 23u) ^ (b >> 8u)) & 0xFFu);
                }
                std::vector<const void*> d_ro(K20);
                std::vector<void*> p_rw(R200);
                for (uint32_t j = 0u; j < K20; ++j) d_ro[j] = gold.data() + static_cast<size_t>(j) * S_m2;
                for (uint32_t r = 0u; r < R200; ++r) p_rw[r] = gold.data() + static_cast<size_t>(K20 + r) * S_m2;
                CHECK(cheetah_plan_encode(p20, S_m2, d_ro.data(), p_rw.data(), ws.data(), enc_b) == CHEETAH_SUCCESS);

                std::memcpy(work.data(), gold.data(), static_cast<size_t>(N220) * S_m2);
                std::vector<uint8_t> erased(N220, 0u);
                for (uint32_t r = 16u; r < R200; ++r) {
                    erased[K20 + r] = 1u;
                    std::memset(work.data() + static_cast<size_t>(K20 + r) * S_m2, 0xEE, S_m2);
                }
                // Tile 0 & Tile 1: 5 independent data errors on {0, 1, 2, 3, 4}
                for (uint32_t j = 0u; j < 5u; ++j) {
                    for (size_t b = 0u; b < S_m2; ++b) {
                        uint8_t ev = static_cast<uint8_t>((1u << j) ^ (((b * (17u + 11u * j) + j) % 7u) << 5u));
                        if (ev == 0u) ev = static_cast<uint8_t>(1u << j);
                        work.data()[static_cast<size_t>(j) * S_m2 + b] ^= ev;
                    }
                }
                // Tile 1 ONLY (`[b_tile_cap, S_m2)`): add Schur-cancelled data errors on {5, 6}!
                for (size_t b = b_tile_cap; b < S_m2; ++b) {
                    const uint8_t e5 = static_cast<uint8_t>(1u + ((b * 47u + 13u) % 255u));
                    const uint8_t e6 = gf8_mul_11d(cancel_ratio_6_per_5, e5);
                    work.data()[5u * S_m2 + b] ^= e5;
                    work.data()[6u * S_m2 + b] ^= e6;
                }

                std::vector<void*> srw(N220);
                for (uint32_t i = 0u; i < N220; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S_m2;
                std::vector<uint32_t> locs(R200, 0u);
                CheetahErrorReport rep{locs.data(), R200, 0u, 0u, 0u};
                CHECK(cheetah_plan_locate(p20, S_m2, srw.data(), erased.data(), &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 7u && rep.num_erasures == 184u);
                for (uint32_t j = 0u; j < 7u; ++j) CHECK(locs[j] == j);
                CHECK(cheetah_plan_correct(p20, S_m2, srw.data(), erased.data(), CHEETAH_CORRECT_ALL, &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 7u && rep.num_erasures == 184u);
                CHECK(std::memcmp(work.data(), gold.data(), static_cast<size_t>(N220) * S_m2) == 0);
                cheetah_plan_destroy(p20);
            }

            // (6b) Mode-1 multi-subtile within-tile rollback (`20+16`, `S = 512 B` = 2 x 256 B subtiles):
            {
                const uint32_t R16 = 16u, N36 = K20 + R16;
                const size_t S512 = 512u;
                CheetahOptions o20 = cheetah_options_default();
                o20.cpu_isa = isa;
                o20.engine = CHEETAH_ENGINE_DIRECT;
                CheetahPlan* p20 = nullptr;
                CHECK(cheetah_plan_create(K20, R16, &o20, &p20) == CHEETAH_SUCCESS);
                size_t enc_b = 0u, cor_b = 0u;
                CHECK(cheetah_plan_scratch_bytes(p20, S512, CHEETAH_OP_ENCODE, 0u, &enc_b) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_scratch_bytes(p20, S512, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_b) == CHEETAH_SUCCESS);
                cheetah::AlignedBuffer ws(std::max<size_t>(64u, std::max(enc_b, cor_b)));
                cheetah::AlignedBuffer gold(static_cast<size_t>(N36) * S512);
                cheetah::AlignedBuffer work(static_cast<size_t>(N36) * S512);
                for (size_t b = 0u; b < static_cast<size_t>(K20) * S512; ++b) {
                    gold.data()[b] = static_cast<uint8_t>((b * 89u + 7u) & 0xFFu);
                }
                const void* d_ro[20];
                void* p_rw[16];
                for (uint32_t j = 0u; j < K20; ++j) d_ro[j] = gold.data() + static_cast<size_t>(j) * S512;
                for (uint32_t r = 0u; r < R16; ++r) p_rw[r] = gold.data() + static_cast<size_t>(K20 + r) * S512;
                CHECK(cheetah_plan_encode(p20, S512, d_ro, p_rw, ws.data(), enc_b) == CHEETAH_SUCCESS);

                std::memcpy(work.data(), gold.data(), static_cast<size_t>(N36) * S512);
                for (uint32_t j = 0u; j < 5u; ++j) {
                    for (size_t b = 0u; b < S512; ++b) {
                        uint8_t ev = static_cast<uint8_t>((1u << j) ^ (((b * (23u + 7u * j) + j) % 7u) << 5u));
                        if (ev == 0u) ev = static_cast<uint8_t>(1u << j);
                        work.data()[static_cast<size_t>(j) * S512 + b] ^= ev;
                    }
                }
                // Subtile 1 `[256, 512)` adds Schur-cancelled data errors on {5, 6}!
                for (size_t b = 256u; b < S512; ++b) {
                    const uint8_t e5 = static_cast<uint8_t>(1u + ((b * 59u + 5u) % 255u));
                    const uint8_t e6 = gf8_mul_11d(cancel_ratio_6_per_5, e5);
                    work.data()[5u * S512 + b] ^= e5;
                    work.data()[6u * S512 + b] ^= e6;
                }
                void* srw[36];
                for (uint32_t i = 0u; i < N36; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S512;
                uint32_t locs[16]{};
                CheetahErrorReport rep{locs, 16u, 0u, 0u, 0u};
                CHECK(cheetah_plan_locate(p20, S512, srw, nullptr, &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 7u && rep.num_erasures == 0u);
                for (uint32_t j = 0u; j < 7u; ++j) CHECK(locs[j] == j);
                CHECK(cheetah_plan_correct(p20, S512, srw, nullptr, CHEETAH_CORRECT_ALL, &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                CHECK(std::memcmp(work.data(), gold.data(), static_cast<size_t>(N36) * S512) == 0);
                cheetah_plan_destroy(p20);
            }
        };
        test_q1_cauchy_mode2_transactional_dirty_par_rollback();

        // (7) `test_max_shard_bytes_locate_correct_scratch_boundary` (`TA-C07` Regression):
        //     Verify `CHEETAH_MAX_SHARD_BYTES` (`SIZE_MAX / 4`) and top-packet rounding window
        //     succeed for `CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT` across GF8, GF16, and GF32,
        //     while `> CHEETAH_MAX_SHARD_BYTES` fails closed with `CHEETAH_INVALID_SIZE`!
        auto test_max_shard_bytes_locate_correct_scratch_boundary = [&]() {
            const size_t kMaxS = std::numeric_limits<size_t>::max() / 4u;
            // GF8 (`sym_bytes == 1`, Direct & LCH): exact `SIZE_MAX / 4` and `[SIZE_MAX/4 - 63 .. SIZE_MAX/4]`
            for (CheetahEngine eng : {CHEETAH_ENGINE_DIRECT, CHEETAH_ENGINE_GF256_LCH}) {
                CheetahOptions o = cheetah_options_default();
                o.cpu_isa = isa;
                o.engine = eng;
                CheetahPlan* pl = nullptr;
                CHECK(cheetah_plan_create(10u, 4u, &o, &pl) == CHEETAH_SUCCESS);
                for (size_t delta : {size_t{0u}, size_t{1u}, size_t{62u}, size_t{63u}}) {
                    size_t ws_b = 0u;
                    CHECK(cheetah_plan_scratch_bytes(pl, kMaxS - delta,
                                                     CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT,
                                                     0u, &ws_b) == CHEETAH_SUCCESS);
                    CHECK(ws_b > 0u);
                }
                size_t bad_b = 123u;
                CHECK(cheetah_plan_scratch_bytes(pl, kMaxS + 1u,
                                                 CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT,
                                                 0u, &bad_b) == CHEETAH_INVALID_SIZE);
                cheetah_plan_destroy(pl);
            }
            // GF16 (`sym_bytes == 2`): largest even `<= SIZE_MAX / 4` (`(SIZE_MAX / 4) & ~1`)
            {
                CheetahOptions o = cheetah_options_default();
                o.cpu_isa = isa;
                o.engine = CHEETAH_ENGINE_PHILCH16;
                CheetahPlan* pl = nullptr;
                CHECK(cheetah_plan_create(260u, 8u, &o, &pl) == CHEETAH_SUCCESS);
                size_t ws_b = 0u;
                CHECK(cheetah_plan_scratch_bytes(pl, kMaxS & ~size_t{1u},
                                                 CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT,
                                                 0u, &ws_b) == CHEETAH_SUCCESS);
                CHECK(ws_b > 0u);
                CHECK(cheetah_plan_scratch_bytes(pl, (kMaxS & ~size_t{1u}) + 2u,
                                                 CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT,
                                                 0u, &ws_b) == CHEETAH_INVALID_SIZE);
                cheetah_plan_destroy(pl);
            }
            // GF32 (`sym_bytes == 4`): largest multiple of 4 `<= SIZE_MAX / 4` (`(SIZE_MAX / 4) & ~3`)
            {
                CheetahOptions o = cheetah_options_default();
                o.cpu_isa = isa;
                o.engine = CHEETAH_ENGINE_PHILCH32;
                CheetahPlan* pl = nullptr;
                CHECK(cheetah_plan_create(66000u, 4u, &o, &pl) == CHEETAH_SUCCESS);
                size_t ws_b = 0u;
                CHECK(cheetah_plan_scratch_bytes(pl, kMaxS & ~size_t{3u},
                                                 CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT,
                                                 0u, &ws_b) == CHEETAH_SUCCESS);
                CHECK(ws_b > 0u);
                CHECK(cheetah_plan_scratch_bytes(pl, (kMaxS & ~size_t{3u}) + 4u,
                                                 CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT,
                                                 0u, &ws_b) == CHEETAH_INVALID_SIZE);
                cheetah_plan_destroy(pl);
            }
        };
        test_max_shard_bytes_locate_correct_scratch_boundary();

        // (8) `test_collab_irs_gf16_strided_poly_mul_raw_flt_arena_isolation` (`CHEETAH-R2-001` Regression):
        //     On `PhiLCH16` (`K = 4,096, R = 60,000`, `S = 128 B` = 64 GF16 lanes) with `s = 54,000` erased
        //     parity shards (`R + s = 114,000 > 65,536`, triggering strided `poly_mul_lch` inside
        //     `ingest_global_collab_column`) and `e = 3,001 > (R - s)/2 = 3,000` multi-lane corrupted data
        //     shards under `CHEETAH_CORRECT_COLLABORATIVE_IRS`, verify `tmp_arena` stays strictly below
        //     `ov2_used_lo` without overwriting `raw_flt.piv[]` and locates/heals all 3,001 errors!
        if (isa == cheetah_detected_isa()) {
            auto test_collab_irs_gf16_strided_poly_mul_raw_flt_arena_isolation = [&]() {
                const uint32_t K_w = 4096u, R_w = 60000u, N_w = K_w + R_w;
                const size_t S_w = 128u;
                CheetahOptions ow = cheetah_options_default();
                ow.cpu_isa = isa;
                CheetahPlan* pw = nullptr;
                CHECK(cheetah_plan_create(K_w, R_w, &ow, &pw) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_engine(pw) == CHEETAH_ENGINE_PHILCH16);
                size_t enc_b = 0u, cor_b = 0u;
                CHECK(cheetah_plan_scratch_bytes(pw, S_w, CHEETAH_OP_ENCODE, 0u, &enc_b) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_scratch_bytes(pw, S_w, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_b) == CHEETAH_SUCCESS);
                cheetah::AlignedBuffer ws(std::max<size_t>(64u, std::max(enc_b, cor_b)));
                cheetah::AlignedBuffer gold(static_cast<size_t>(N_w) * S_w);
                cheetah::AlignedBuffer work(static_cast<size_t>(N_w) * S_w);
                for (size_t b = 0u; b < static_cast<size_t>(K_w) * S_w; ++b) {
                    gold.data()[b] = static_cast<uint8_t>(((b * 131u + 19u) ^ (b >> 8u)) & 0xFFu);
                }
                std::vector<const void*> d_ro(K_w);
                std::vector<void*> p_rw(R_w);
                for (uint32_t j = 0u; j < K_w; ++j) d_ro[j] = gold.data() + static_cast<size_t>(j) * S_w;
                for (uint32_t r = 0u; r < R_w; ++r) p_rw[r] = gold.data() + static_cast<size_t>(K_w + r) * S_w;
                CHECK(cheetah_plan_encode(pw, S_w, d_ro.data(), p_rw.data(), ws.data(), enc_b) == CHEETAH_SUCCESS);

                std::memcpy(work.data(), gold.data(), static_cast<size_t>(N_w) * S_w);
                std::vector<uint8_t> erased(N_w, 0u);
                // Erase 54,000 parity shards (`K_w + 6,000 .. K_w + 59,999`) -> `s = 54,000`, `R - s = 6,000`!
                for (uint32_t r = 6000u; r < R_w; ++r) {
                    erased[K_w + r] = 1u;
                    std::memset(work.data() + static_cast<size_t>(K_w + r) * S_w, 0xDD, S_w);
                }
                // Corrupt 3,001 surviving data shards (`0..3000`, `3,001 > (R - s)/2 = 3,000`) with independent
                // pseudo-random nonzero 16-bit error patterns across all 64 lanes!
                uint64_t rng = 0xC011AB1654000ULL;
                for (uint32_t j = 0u; j < 3001u; ++j) {
                    uint8_t* sh = work.data() + static_cast<size_t>(j) * S_w;
                    for (size_t b = 0u; b < S_w; ++b) {
                        rng ^= rng << 13u;
                        rng ^= rng >> 7u;
                        rng ^= rng << 17u;
                        const uint8_t delta = static_cast<uint8_t>(1u + (rng % 255u));
                        sh[b] ^= delta;
                    }
                }
                std::vector<void*> srw(N_w);
                for (uint32_t i = 0u; i < N_w; ++i) srw[i] = work.data() + static_cast<size_t>(i) * S_w;
                std::vector<uint32_t> locs(3100u, 0u);
                CheetahErrorReport rep{locs.data(), 3100u, 0u, 0u, 0u};
                CHECK(cheetah_plan_correct(pw, S_w, srw.data(), erased.data(),
                                           CHEETAH_CORRECT_DATA_ONLY | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                           &rep, ws.data(), cor_b) == CHEETAH_SUCCESS);
                CHECK(rep.num_errors == 3001u && rep.num_erasures == 54000u);
                for (uint32_t j = 0u; j < 3001u; ++j) CHECK(locs[j] == j);
                CHECK(std::memcmp(work.data(), gold.data(), static_cast<size_t>(K_w) * S_w) == 0);
                cheetah_plan_destroy(pw);
            };
            test_collab_irs_gf16_strided_poly_mul_raw_flt_arena_isolation();
        }

        std::printf("  [PASS] C-19 Tier-1.0 Cauchy Prefix Q_I, SIZE_MAX/4 boundary & Collab-IRS R+s>65536 arena isolation\n");
    }

    std::printf("ALL TRACK-5 EC CANDIDATE TESTS PASSED (%llu checks, isa=%u)\n",
                static_cast<unsigned long long>(g_checks.load()),
                static_cast<unsigned>(isa));
    return 0;
}
