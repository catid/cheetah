/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Cheetah-RS C API Implementation:
      - Architecture-agnostic Reed-Solomon engines with runtime CPU ISA dispatch
        (x86 AVX2+GFNI, x86 AVX2, x86 SSSE3, ARM NEON, portable Scalar C++20)
      - Zero-allocation reusable CheetahPlan execution
      - Thread-safe concurrent calls on const CheetahPlan*
      - Immutable lock-free CheetahPlan handles & banked CheetahThreadPool leases
*/

#include "cheetah.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

#include "core/codec_api.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "core/topology.hpp"
#include "optimal_rs_dispatch.hpp"
#include "portable/portable_factory.hpp"
#include "regime2b/regime2b_tower_lch32.hpp"
#include "core/parity_update.hpp"
#include "core/shard_layout.hpp"
#include "shard_ec/shard_ec.hpp"
#include "scrub/scrub_kernels.hpp"

namespace cheetah_core {

bool IErasureCodec::preflight_encode_slice_zero_null(const void* const* data_shards,
                                                     size_t byte_offset,
                                                     uint8_t* const* parity_out,
                                                     size_t slice_bytes,
                                                     const CodecWorkspace& workspace,
                                                     PinnedThreadPool* pool,
                                                     size_t total_shard_bytes) const noexcept {
    (void)pool;
    size_t pkt = 0u;
    if (!preflight_wire_info(pkt)) {
        return false;
    }
    const ScheduleConfig& sc = config();
    const size_t align = min_shard_alignment();
    const size_t gran = std::max<size_t>(size_t{1u}, shard_size_granularity());
    auto is_aligned = [align](const void* p) noexcept -> bool {
        if (align <= size_t{1u}) return true;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        return ((align & (align - size_t{1u})) == 0u) ? ((addr & (align - size_t{1u})) == 0u)
                                                       : ((addr % align) == 0u);
    };
    auto is_ws_aligned64 = [](const void* p) noexcept -> bool {
        return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
    };
    size_t slice_end = 0u;
    if (!data_shards || !parity_out ||
        (slice_bytes % gran) != 0u ||
        (byte_offset % pkt) != 0u ||
        !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
        return false;
    }
    if (total_shard_bytes != size_t{0u}) {
        if ((total_shard_bytes % gran) != 0u || slice_end > total_shard_bytes) {
            return false;
        }
        if (slice_bytes > size_t{0u} &&
            (slice_bytes % pkt) != 0u && slice_end != total_shard_bytes) {
            return false;
        }
    }
    if (sc.M == 0u || slice_bytes == 0u) {
        return true;
    }
    for (uint32_t j = 0u; j < sc.K; ++j) {
        if (data_shards[j] != nullptr &&
            (!is_aligned(data_shards[j]) || !overlap::span_valid(data_shards[j], slice_end))) {
            return false;
        }
    }
    for (uint32_t r = 0u; r < sc.M; ++r) {
        if (!parity_out[r] || !is_aligned(parity_out[r]) ||
            !overlap::span_valid(parity_out[r], slice_bytes)) {
            return false;
        }
    }
    const size_t req_ws = workspace_bytes(slice_bytes);
    if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
        return false;
    }
    if (req_ws > 0u && (!workspace.data() || !is_ws_aligned64(workspace.data()) ||
                        !overlap::span_valid(workspace.data(), workspace.capacity_bytes()))) {
        return false;
    }
    return true;
}

size_t IErasureCodec::prepared_repair_workspace_bytes(const PreparedRepairPlan& plan,
                                                      size_t shard_bytes) const noexcept {
    if (!plan_matches_this(plan)) {
        return kWorkspaceOverflow;
    }
    if (repair_vtable_ != nullptr && repair_vtable_->workspace_bytes != nullptr) {
        return repair_vtable_->workspace_bytes(this, repair_ctx_, plan, shard_bytes);
    }
    return workspace_bytes(shard_bytes);
}

CHEETAH_NOINLINE void IErasureCodec::clear_prepared_repair_plan(PreparedRepairPlan& plan) noexcept {
    plan = PreparedRepairPlan{};
}

CHEETAH_NOINLINE CodecStatus IErasureCodec::build_fallback_repair_plan(
    const IErasureCodec* self,
    const ScheduleConfig& sc,
    CodecFamily fam,
    const uint8_t* erased_mask,
    DecodeMode mode,
    PreparedRepairPlan& out_plan) {
    if (!erased_mask) {
        clear_prepared_repair_plan(out_plan);
        return CodecStatus::InvalidArguments;
    }
    out_plan.owner_codec = nullptr;
    out_plan.codec_tag = 0u;
    out_plan.payload.reset();
    const uint8_t fb = static_cast<uint8_t>(sc.symbol_bits);
    const uint16_t pkt = static_cast<uint16_t>(sc.symbol_bits == 32u ? 128u : 64u);
    const bool planar = sc.use_planar_layout;
    const CodecStatus st = build_repair_descriptor(
        sc.K, sc.M, fb, pkt, planar, erased_mask, mode, out_plan.desc);
    if (st != CodecStatus::Ok) {
        clear_prepared_repair_plan(out_plan);
        return st;
    }
    out_plan.owner_codec = static_cast<const void*>(self);
    out_plan.codec_tag = static_cast<uint64_t>(fam);
    out_plan.desc.strategy =
        (out_plan.desc.total_erased_count == 0u ||
         (mode == DecodeMode::RecoverDataOnly && out_plan.desc.erased_data_count == 0u))
            ? RepairStrategy::ZeroLoss
            : RepairStrategy::FallbackDecode;
    return CodecStatus::Ok;
}

}  // namespace cheetah_core

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
#include "core/regime0_direct.hpp"
#include "core/regime1_gf256_lch.hpp"
#include "core/regime2b_tower_lch.hpp"
#include "regime2b/regime2b32_kernels_gfni.hpp"
#endif

namespace cheetah_internal {
bool isa_is_available(CheetahCpuIsa isa) noexcept;
CheetahCpuIsa resolve_isa(CheetahCpuIsa requested) noexcept;
}  // namespace cheetah_internal

namespace {

using namespace cheetah_core;

inline bool is_aligned64(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t(63u)) == 0u;
}

// For K <= 64 && R <= 16 (N <= 80), encode and recover stage pointers/masks on stack (0 B workspace prefix!).
// For larger plans, reserve 64B-aligned prefix in scratch so hot call frames stay < 1 KiB.
inline bool checked_staging_prefix_bytes(uint32_t K, uint32_t R, size_t& out) noexcept {
    const size_t N = static_cast<size_t>(K) + static_cast<size_t>(R);
    if (K <= 64u && R <= 16u) {
        out = 0u;
        return true;
    }
    CheckedWorkspaceLayout dec_lay;
    (void)dec_lay.alloc_array<uint8_t*>(N);
    (void)dec_lay.alloc_array<uint8_t>(N);
    CheckedWorkspaceLayout enc_lay;
    (void)enc_lay.alloc_array<const uint8_t*>(K);
    (void)enc_lay.alloc_array<uint8_t*>(R);
    if (dec_lay.overflow || enc_lay.overflow) {
        return false;
    }
    out = std::max(dec_lay.offset, enc_lay.offset);
    return true;
}

constinit std::atomic<const HardwareTopology*> g_cached_online_topo{nullptr};

const HardwareTopology* cached_online_topology_ptr() noexcept {
    if (const auto* existing = g_cached_online_topo.load(std::memory_order_acquire)) {
        return existing;
    }
    std::unique_ptr<HardwareTopology> fresh(
        new (std::nothrow) HardwareTopology(discover_online_topology()));
    if (!fresh) {
        return nullptr;
    }
    const HardwareTopology* expected = nullptr;
    if (g_cached_online_topo.compare_exchange_strong(
            expected, fresh.get(), std::memory_order_release, std::memory_order_acquire)) {
        return fresh.release();
    }
    return expected;
}

inline bool is_native_cheetah_family(CodecFamily f) noexcept {
    return f == CodecFamily::Regime0_AffineGFNI ||
           f == CodecFamily::Regime1_LCH_GF256 ||
           f == CodecFamily::Regime2B_TowerLCH;
}

inline CheetahEngine family_to_engine(CodecFamily f, uint32_t symbol_bits) noexcept {
    switch (f) {
        case CodecFamily::Regime0_AffineGFNI:
            return CHEETAH_ENGINE_DIRECT;
        case CodecFamily::Regime1_LCH_GF256:
            return CHEETAH_ENGINE_GF256_LCH;
        case CodecFamily::Regime2B_TowerLCH:
            return (symbol_bits == 32u) ? CHEETAH_ENGINE_PHILCH32 : CHEETAH_ENGINE_PHILCH16;
        default:
            return CHEETAH_ENGINE_AUTO;
    }
}

inline CheetahResult map_codec_status(CodecStatus st) noexcept {
    switch (st) {
        case CodecStatus::Ok:                return CHEETAH_SUCCESS;
        case CodecStatus::InvalidArguments:  return CHEETAH_INVALID_ARGUMENT;
        case CodecStatus::TooManyErasures:   return CHEETAH_NEED_MORE_DATA;
        case CodecStatus::UnalignedBuffer:   return CHEETAH_BAD_ALIGNMENT;
        case CodecStatus::WorkspaceTooSmall: return CHEETAH_WORKSPACE_TOO_SMALL;
        case CodecStatus::UnsupportedConfig: return CHEETAH_UNSUPPORTED;
        case CodecStatus::InternalError:     return CHEETAH_INTERNAL_ERROR;
    }
    return CHEETAH_INTERNAL_ERROR;
}

struct CompactDispatchResult {
    uint32_t num_threads = 1u;
    uint32_t chunk_bytes = 4096u;
    ParallelStrategy parallel_strategy = ParallelStrategy::SingleThread;
    PinningPolicy pinning_policy = PinningPolicy::PhysicalPackedByCcd;
};

CompactDispatchResult select_native_dispatch(uint32_t N,
                                             uint32_t K,
                                             size_t shard_bytes,
                                             uint32_t max_threads,
                                             uint32_t physical_cores = 64u) noexcept {
    const uint32_t tcap = (max_threads == 0u) ? 1u : max_threads;
    const uint32_t phys_cap = (physical_cores == 0u) ? 1u : physical_cores;
    auto finalize_threads = [&](CompactDispatchResult& res) noexcept {
        if (res.num_threads > tcap) {
            res.num_threads = tcap;
            if (tcap <= phys_cap &&
                (res.pinning_policy == PinningPolicy::SmtPackedByCcd ||
                 res.pinning_policy == PinningPolicy::SmtSpreadAcrossCcds)) {
                res.pinning_policy = PinningPolicy::PhysicalSpreadAcrossCcds;
            }
        }
        if (res.num_threads <= 1u) {
            res.num_threads = 1u;
            res.parallel_strategy = ParallelStrategy::SingleThread;
            res.pinning_policy = PinningPolicy::PhysicalPackedByCcd;
        }
    };

    // 1. Exact native match in compact kOptimalDispatchTable.
    const dispatch::OptimalDispatchEntry* exact = nullptr;
    for (const auto& e : dispatch::kOptimalDispatchTable) {
        if (!is_native_cheetah_family(e.family)) continue;
        if (e.n() != N || e.k() != K || static_cast<size_t>(e.shard_bytes) != shard_bytes) continue;
        if (tcap <= 1u) {
            if (e.num_threads > 1u) continue;
        } else if (!e.is_overall_best()) {
            continue;
        }
        if (!exact || e.combined_score > exact->combined_score) {
            exact = &e;
        }
    }
    if (exact) {
        CompactDispatchResult res{
            .num_threads = exact->num_threads,
            .chunk_bytes = exact->chunk_bytes(),
            .parallel_strategy = exact->parallel_strategy,
            .pinning_policy = exact->pinning_policy
        };
        finalize_threads(res);
        return res;
    }

    // 2. Domain-safe nearest-neighbor log-space match strictly over native families.
    const uint32_t M = N - K;
    const double log_n = dispatch::detail::approx_log2(static_cast<double>(N));
    const double log_m = dispatch::detail::approx_log2(static_cast<double>(M) + 1.0);
    const double rate = static_cast<double>(K) / static_cast<double>(N);
    const double log_s = dispatch::detail::approx_log2(
        static_cast<double>(shard_bytes > 0u ? shard_bytes : 64u));

    const dispatch::OptimalDispatchEntry* best = nullptr;
    double best_dist = 1e30;
    for (int pass = 0; pass < 2 && !best; ++pass) {
        for (const auto& e : dispatch::kOptimalDispatchTable) {
            if (!is_native_cheetah_family(e.family)) continue;
            if (tcap <= 1u) {
                if (e.num_threads > 1u) continue;
            } else if (pass == 0 && !e.is_overall_best()) {
                continue;
            }
            if (!dispatch::detail::is_entry_domain_valid(e, N, K)) continue;
            const double e_log_n = dispatch::detail::approx_log2(static_cast<double>(e.n()));
            const double e_log_m = dispatch::detail::approx_log2(static_cast<double>(e.m()) + 1.0);
            const double e_rate = static_cast<double>(e.k()) / static_cast<double>(e.n());
            const double e_log_s = dispatch::detail::approx_log2(static_cast<double>(e.shard_bytes));
            const double dist = 2.0 * dispatch::detail::abs_d(log_n - e_log_n) +
                                1.5 * dispatch::detail::abs_d(log_m - e_log_m) +
                                4.0 * dispatch::detail::abs_d(rate - e_rate) +
                                0.5 * dispatch::detail::abs_d(log_s - e_log_s);
            if (!best || dist < best_dist - 1e-9 ||
                (dispatch::detail::abs_d(dist - best_dist) <= 1e-9 &&
                 e.combined_score > best->combined_score)) {
                best = &e;
                best_dist = dist;
            }
        }
    }

    if (!best) {
        const auto fb = dispatch::detail::analytic_fallback(N, K, shard_bytes, tcap);
        return CompactDispatchResult{
            .num_threads = fb.schedule.num_threads,
            .chunk_bytes = fb.schedule.chunk_bytes,
            .parallel_strategy = fb.schedule.parallel_strategy,
            .pinning_policy = fb.pinning_policy
        };
    }

    CompactDispatchResult res{
        .num_threads = best->num_threads,
        .chunk_bytes = dispatch::detail::clamp_chunk_64(best->chunk_bytes(), shard_bytes),
        .parallel_strategy = best->parallel_strategy,
        .pinning_policy = best->pinning_policy
    };
    finalize_threads(res);
    return res;
}


inline CheetahResult validate_options(const CheetahOptions* opts, CheetahOptions& out) noexcept {
    if (!opts) {
        out = cheetah_options_default();
        return CHEETAH_SUCCESS;
    }
    using EngInt = std::underlying_type_t<CheetahEngine>;
    using IsaInt = std::underlying_type_t<CheetahCpuIsa>;
    using NtInt = std::underlying_type_t<CheetahNtPolicy>;
    EngInt raw_engine = 0;
    IsaInt raw_isa = 0;
    NtInt raw_nt = 0;
    std::memcpy(&raw_engine, &opts->engine, sizeof(raw_engine));
    std::memcpy(&raw_isa, &opts->cpu_isa, sizeof(raw_isa));
    std::memcpy(&raw_nt, &opts->nt_policy, sizeof(raw_nt));
    if (raw_engine < static_cast<EngInt>(CHEETAH_ENGINE_AUTO) ||
        raw_engine > static_cast<EngInt>(CHEETAH_ENGINE_PHILCH32)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (raw_isa < static_cast<IsaInt>(CHEETAH_ISA_AUTO) ||
        raw_isa > static_cast<IsaInt>(CHEETAH_ISA_WASM_SIMD128)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (raw_nt < static_cast<NtInt>(CHEETAH_NT_AUTO) ||
        raw_nt > static_cast<NtInt>(CHEETAH_NT_ALWAYS)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    out.engine = static_cast<CheetahEngine>(raw_engine);
    out.cpu_isa = static_cast<CheetahCpuIsa>(raw_isa);
    out.num_threads = opts->num_threads;
    out.spin_hold_us = opts->spin_hold_us;
    out.nt_policy = static_cast<CheetahNtPolicy>(raw_nt);
    out.hint_shard_bytes = opts->hint_shard_bytes;
    out.pool = opts->pool;
    return CHEETAH_SUCCESS;
}

inline ScheduleConfig make_portable_r1_config(uint32_t N,
                                              uint32_t K,
                                              StageRadix primary_radix,
                                              ParallelStrategy strategy,
                                              uint32_t num_threads,
                                              uint32_t chunk_bytes) noexcept {
    using cheetah_core::kCantor8;
    ScheduleConfig sc{};
    sc.family = CodecFamily::Regime1_LCH_GF256;
    sc.N = N;
    sc.K = K;
    sc.M = (N >= K) ? (N - K) : 0u;
    sc.symbol_bits = 8u;
    sc.chunk_bytes = chunk_bytes;
    sc.unroll_factor = 2u;
    sc.use_planar_layout = true;
    sc.use_hugepages = true;
    sc.num_threads = std::max<uint32_t>(1u, num_threads);
    sc.parallel_strategy = (sc.num_threads <= 1u) ? ParallelStrategy::SingleThread : strategy;
    uint32_t dim = 1u;
    while ((uint32_t{1} << dim) < std::max<uint32_t>(2u, N) && dim < 8u) ++dim;
    sc.num_stages = static_cast<uint8_t>(dim);
    for (uint32_t s = 0; s < dim && s < sc.stage_radices.size(); ++s) sc.stage_radices[s] = primary_radix;
    sc.basis.field_bits = 8u;
    sc.basis.frobenius_degree = 1u;
    sc.basis.dim = 8u;
    sc.basis.gl8_conjugation = kGF256AffineIdentity;
    sc.basis.is_standard_cantor = true;
    sc.basis.f4_stage_pair_mask = 0x0Fu;
    for (uint32_t j = 0; j < 8u; ++j) sc.basis.basis_vectors[j] = kCantor8[j];
    return sc;
}

inline ScheduleConfig make_portable_r2b_config(uint32_t N,
                                               uint32_t K,
                                               uint8_t tower_alpha,
                                               bool use_planar_layout,
                                               StageRadix primary_radix,
                                               ParallelStrategy strategy,
                                               uint32_t num_threads,
                                               uint32_t chunk_bytes) noexcept {
    using cheetah_core::kCantor8;
    ScheduleConfig sc{};
    sc.family = CodecFamily::Regime2B_TowerLCH;
    sc.N = N;
    sc.K = K;
    sc.M = (N >= K) ? (N - K) : 0u;
    sc.symbol_bits = 16u;
    sc.chunk_bytes = chunk_bytes;
    sc.unroll_factor = 2u;
    sc.use_planar_layout = use_planar_layout;
    sc.use_hugepages = true;
    sc.num_threads = std::max<uint32_t>(1u, num_threads);
    sc.parallel_strategy = (sc.num_threads <= 1u) ? ParallelStrategy::SingleThread : strategy;
    uint32_t dim = 1u;
    while ((uint32_t{1} << dim) < std::max<uint32_t>(2u, N) && dim < 16u) ++dim;
    sc.num_stages = static_cast<uint8_t>(dim);
    for (uint32_t s = 0; s < dim && s < sc.stage_radices.size(); ++s) sc.stage_radices[s] = primary_radix;
    sc.basis.field_bits = 16u;
    sc.basis.frobenius_degree = 1u;
    sc.basis.dim = 16u;
    sc.basis.phi8_invariant_dim = 8u;
    sc.basis.tower_alpha = tower_alpha;
    sc.basis.gl8_conjugation = kGF256AffineIdentity;
    sc.basis.is_standard_cantor = true;
    for (uint32_t j = 0; j < 8u; ++j) {
        sc.basis.basis_vectors[j] = kCantor8[j];
        sc.basis.basis_vectors[8u + j] = static_cast<uint32_t>(kCantor8[j]) << 8;
    }
    return sc;
}

inline CheetahEngine resolve_canonical_auto_engine(uint32_t K, uint32_t R) noexcept {
    const uint32_t N = K + R;
    if (N <= 256u) {
        return (R <= 4u || K <= 4u) ? CHEETAH_ENGINE_DIRECT : CHEETAH_ENGINE_GF256_LCH;
    }
    if (N <= 65536u) {
        return (R <= 2u) ? CHEETAH_ENGINE_DIRECT : CHEETAH_ENGINE_PHILCH16;
    }
    return CHEETAH_ENGINE_PHILCH32;
}

inline uint32_t compute_direct_active_threads(uint32_t K,
                                              uint32_t M,
                                              size_t shard_bytes,
                                              uint32_t max_threads,
                                              uint32_t cores_per_ccd) noexcept {
    if (max_threads <= 1u) return 1u;
    const size_t n_sz =
        std::max<size_t>(size_t{1u}, static_cast<size_t>(K) + static_cast<size_t>(M));
    const size_t total_stripe_bytes =
        (shard_bytes > std::numeric_limits<size_t>::max() / n_sz)
            ? std::numeric_limits<size_t>::max()
            : n_sz * shard_bytes;
    size_t max_useful = std::max<size_t>(size_t{1u}, total_stripe_bytes / (size_t{64u} * 1024u));
    if (total_stripe_bytes < (size_t{768u} * 1024u) && cores_per_ccd > 0u &&
        max_useful > static_cast<size_t>(cores_per_ccd)) {
        max_useful = static_cast<size_t>(cores_per_ccd);
    }
    return static_cast<uint32_t>(
        std::min<size_t>(static_cast<size_t>(max_threads), max_useful));
}

inline uint32_t compute_regime1_active_threads(uint32_t N,
                                               size_t shard_bytes,
                                               uint32_t max_threads,
                                               uint32_t phys_cores,
                                               uint32_t cores_per_ccd) noexcept {
    if (max_threads <= 1u) return 1u;
    const size_t n_sz = std::max<size_t>(size_t{1u}, static_cast<size_t>(N));
    const size_t total_bytes =
        (shard_bytes > std::numeric_limits<size_t>::max() / n_sz)
            ? std::numeric_limits<size_t>::max()
            : n_sz * shard_bytes;
    const size_t min_slice = (shard_bytes <= size_t{4096u}) ? size_t{64u} : size_t{1024u};
    const size_t occ_by_slice = std::max<size_t>(size_t{1u}, shard_bytes / min_slice);
    const size_t occ_by_total = std::max<size_t>(size_t{1u}, total_bytes / (size_t{8u} * 1024u));
    const uint32_t domain_cap =
        (total_bytes <= (size_t{2u} * 1024u * 1024u))
            ? std::max<uint32_t>(1u, cores_per_ccd)
            : std::max<uint32_t>(1u, phys_cores);
    const size_t cap = std::min<size_t>(
        {static_cast<size_t>(max_threads), static_cast<size_t>(domain_cap),
         occ_by_slice, occ_by_total});
    return static_cast<uint32_t>(std::max<size_t>(size_t{1u}, cap));
}

inline CheetahResult validate_counts(uint32_t K, uint32_t R) noexcept {
    if (K == 0u) {
        return CHEETAH_INVALID_COUNTS;
    }
    const uint64_t total = static_cast<uint64_t>(K) + static_cast<uint64_t>(R);
    if (total == 0u || total > CHEETAH_MAX_SHARDS) {
        return CHEETAH_INVALID_COUNTS;
    }
    return CHEETAH_SUCCESS;
}

inline CheetahResult validate_buffer_bounds(size_t buffer_bytes) noexcept {
    constexpr size_t kMaxBufferBytes = std::numeric_limits<size_t>::max() / size_t{4u};
    if (buffer_bytes == 0u || buffer_bytes > kMaxBufferBytes) {
        return CHEETAH_INVALID_SIZE;
    }
    return CHEETAH_SUCCESS;
}

inline CheetahResult validate_buffer_size_for_granularity(size_t buffer_bytes,
                                                          uint8_t granularity) noexcept {
    const CheetahResult rc = validate_buffer_bounds(buffer_bytes);
    if (rc != CHEETAH_SUCCESS) return rc;
    const size_t g = (granularity > 0u) ? static_cast<size_t>(granularity) : size_t{1u};
    if ((buffer_bytes % g) != 0u) {
        return CHEETAH_INVALID_SIZE;
    }
    return CHEETAH_SUCCESS;
}

struct PoolLeaseNode {
    std::atomic<bool> in_use{false};
    std::unique_ptr<PinnedThreadPool> pool;
};

struct NonOwningWorkspaceView {
    CodecWorkspace ws;
    NonOwningWorkspaceView(uint8_t* ptr, size_t len) noexcept {
        ws.storage.ptr = ptr;
        ws.storage.size = len;
    }
    ~NonOwningWorkspaceView() noexcept {
        ws.storage.ptr = nullptr;
        ws.storage.size = 0u;
    }
};

}  // namespace

// ============================================================================
// Lock-Free Reusable CheetahThreadPool & Immutable CheetahPlan (C-30)
// ============================================================================

struct CheetahThreadPool {
    static constexpr uint32_t kMaxBankSlots = 4u;
    uint32_t nominal_threads = 1u;
    uint32_t num_slots = 0u;
    PoolLeaseNode slots[kMaxBankSlots];
};

namespace {

struct PoolLeaseGuard {
    PoolLeaseNode* leased = nullptr;
    PinnedThreadPool* ptr = nullptr;

    explicit PoolLeaseGuard(const CheetahThreadPool* bank_const) noexcept {
        auto* bank = const_cast<CheetahThreadPool*>(bank_const);
        if (!bank || bank->nominal_threads <= 1u || bank->num_slots == 0u ||
            !bank->slots[0].pool || bank->slots[0].pool->is_forked_child()) {
            return;
        }
        for (uint32_t i = 0u; i < bank->num_slots; ++i) {
            PoolLeaseNode& slot = bank->slots[i];
            if (slot.pool && !slot.in_use.exchange(true, std::memory_order_acquire)) {
                leased = &slot;
                ptr = slot.pool.get();
                return;
            }
        }
    }

    ~PoolLeaseGuard() noexcept {
        if (leased) {
            leased->in_use.store(false, std::memory_order_release);
        }
    }

    PoolLeaseGuard(const PoolLeaseGuard&) = delete;
    PoolLeaseGuard& operator=(const PoolLeaseGuard&) = delete;
};

std::unique_ptr<CheetahThreadPool> create_pool_bank(const HardwareTopology& topo,
                                                    const NothrowVec<int>& cpus,
                                                    uint32_t spin_hold_us,
                                                    uint32_t max_slots = 2u) noexcept {
    std::unique_ptr<CheetahThreadPool> bank(new (std::nothrow) CheetahThreadPool());
    if (!bank) {
        return nullptr;
    }
    const size_t team_sz = cpus.size();
    if (team_sz > 1u && ensure_fork_tracking_registered()) {
        const uint32_t hw_cpus = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.num_logical_cpus));
        const uint32_t phys_cores =
            std::max<uint32_t>(1u, static_cast<uint32_t>(std::max(1, topo.num_physical_cores)));
        const uint32_t conc_fit = std::max<uint32_t>(1u, hw_cpus / static_cast<uint32_t>(team_sz));
        const uint32_t cap_slots = std::min<uint32_t>({
            CheetahThreadPool::kMaxBankSlots, std::max<uint32_t>(1u, max_slots), conc_fit});

        // Build pairwise-disjoint CPU slices across concurrent bank slots so independent
        // concurrent operations never pin separate worker teams to the same logical CPUs.
        NothrowVec<int> extra_cpus;
        if (cap_slots > 1u) {
            const uint32_t want_total = std::min<uint32_t>(
                hw_cpus, static_cast<uint32_t>(team_sz) * cap_slots);
            const PinningPolicy extra_pol =
                (want_total > phys_cores) ? PinningPolicy::SmtPackedByCcd
                                          : PinningPolicy::PhysicalSpreadAcrossCcds;
            NothrowVec<int> all_cand;
            if (!topo.try_select_cpus(static_cast<int>(want_total), extra_pol, all_cand) ||
                !extra_cpus.try_reserve(all_cand.size())) {
                return nullptr;
            }
            for (int cid : all_cand) {
                bool used = false;
                for (int s0 : cpus) {
                    if (s0 == cid) { used = true; break; }
                }
                if (!used) {
                    for (int prev : extra_cpus) {
                        if (prev == cid) { used = true; break; }
                    }
                }
                if (!used) {
                    if (!extra_cpus.try_push_back(cid)) {
                        return nullptr;
                    }
                }
            }
        }
        const uint32_t disjoint_slots =
            1u + static_cast<uint32_t>(extra_cpus.size() / team_sz);
        const uint32_t target_slots = std::min<uint32_t>(cap_slots, disjoint_slots);

        for (uint32_t i = 0u; i < target_slots; ++i) {
            const uint32_t slot_spin = (i == 0u) ? spin_hold_us : CHEETAH_SPIN_HOLD_OFF;
            const int* slot_ptr =
                (i == 0u) ? cpus.data() : (extra_cpus.data() + static_cast<size_t>(i - 1u) * team_sz);
            std::unique_ptr<PinnedThreadPool> p = PinnedThreadPool::create_nothrow(
                slot_ptr, team_sz, topo, /*pin_caller_thread=*/false, slot_spin);
            if (!p) {
                return nullptr;
            }
            if (p->num_threads() <= 1u) {
                break;
            }
            if (i == 0u) {
                bank->nominal_threads = p->num_threads();
            }
            bank->slots[bank->num_slots].pool = std::move(p);
            bank->num_slots++;
        }
        if (bank->num_slots == 0u) {
            bank->nominal_threads = 1u;
        }
    } else {
        bank->nominal_threads = 1u;
    }
    return bank;
}

}  // namespace

struct CheetahPlan {
    uint32_t original_count = 0u;
    uint32_t recovery_count = 0u;
    uint32_t total_count = 0u;
    uint32_t num_threads = 1u;
    uint8_t granularity = 1u;
    bool hint_ws_valid = false;
    bool verify_supported = false;
    bool hint_verify_ws_valid = false;
    size_t staging_prefix_bytes = 0u;
    size_t hint_buffer_bytes_cached = 0u;
    size_t hint_req_ws_cached = 0u;
    size_t hint_verify_ws_cached = 0u;
    cheetah_core::overlap::ByteSpan plan_span{};
    cheetah_core::overlap::ByteSpan codec_span{};
    cheetah_core::overlap::ByteSpan cache_span{};
    uintptr_t state_lo = std::numeric_limits<uintptr_t>::max();
    uintptr_t state_hi = 0u;
    CheetahEngine resolved_engine = CHEETAH_ENGINE_DIRECT;
    CheetahCpuIsa resolved_isa = CHEETAH_ISA_SCALAR;
    std::unique_ptr<IErasureCodec> codec;
    NothrowVec<uint8_t> update_col_cache;
    std::unique_ptr<CheetahThreadPool> owned_pool;
    CheetahThreadPool* external_pool = nullptr;

    const CheetahThreadPool* pool_bank() const noexcept {
        return external_pool ? external_pool : owned_pool.get();
    }

    void init_cached_state_spans() noexcept {
        using namespace cheetah_core::overlap;
        plan_span = make_span(this, sizeof(CheetahPlan));
        codec_span = codec ? codec->object_span() : ByteSpan{};
        cache_span = make_span(update_col_cache.data(), update_col_cache.size());
        state_lo = plan_span.lo;
        state_hi = plan_span.lo + plan_span.len;
        if (codec_span.len > 0u) {
            state_lo = std::min(state_lo, codec_span.lo);
            state_hi = std::max(state_hi, codec_span.lo + codec_span.len);
        }
        if (cache_span.len > 0u) {
            state_lo = std::min(state_lo, cache_span.lo);
            state_hi = std::max(state_hi, cache_span.lo + cache_span.len);
        }
        verify_supported =
            (recovery_count > 0u) && (codec != nullptr) && codec->describe_shard_ec().supports_verify;
    }

    bool overlaps_state_slow(cheetah_core::overlap::ByteSpan s) const noexcept {
        using namespace cheetah_core::overlap;
        return spans_overlap(plan_span, s) || spans_overlap(codec_span, s) ||
               spans_overlap(cache_span, s);
    }

    bool overlaps_state_fast(cheetah_core::overlap::ByteSpan s) const noexcept {
        if (s.len == 0u) return false;
        const uintptr_t shi = s.lo + s.len;
        if (shi <= state_lo || s.lo >= state_hi) [[likely]] {
            return false;
        }
        return overlaps_state_slow(s);
    }
};

namespace {

CheetahResult build_plan_internal(uint32_t K,
                                  uint32_t R,
                                  const CheetahOptions& opts,
                                  std::unique_ptr<CheetahPlan>& out_plan) {
    const uint32_t N = K + R;

    const CheetahCpuIsa eff_isa = cheetah_internal::resolve_isa(opts.cpu_isa);
#if !defined(CHEETAH_HAS_AVX512_PORTABLE)
    if (eff_isa == CHEETAH_ISA_AVX512) {
        return CHEETAH_PLATFORM_UNSUPPORTED;
    }
#endif
    if (!cheetah_internal::isa_is_available(eff_isa)) {
        return CHEETAH_PLATFORM_UNSUPPORTED;
    }

    if (opts.engine == CHEETAH_ENGINE_GF256_LCH && N > 256u) {
        return CHEETAH_UNSUPPORTED;
    }
    if ((opts.engine == CHEETAH_ENGINE_DIRECT || opts.engine == CHEETAH_ENGINE_PHILCH16) &&
        N > 65536u) {
        return CHEETAH_UNSUPPORTED;
    }

    std::unique_ptr<CheetahPlan> plan(new (std::nothrow) CheetahPlan());
    if (!plan) return CHEETAH_OUT_OF_MEMORY;
    plan->original_count = K;
    plan->recovery_count = R;
    plan->total_count = N;
    plan->resolved_isa = eff_isa;
    if (!checked_staging_prefix_bytes(K, R, plan->staging_prefix_bytes)) {
        return CHEETAH_INVALID_SIZE;
    }

    const size_t hint_buffer_bytes = static_cast<size_t>(opts.hint_shard_bytes);
    const CheetahEngine canonical_engine =
        (opts.engine == CHEETAH_ENGINE_AUTO)
            ? ((R == 0u) ? ((N <= 256u) ? CHEETAH_ENGINE_DIRECT
                                        : ((N <= 65536u) ? CHEETAH_ENGINE_PHILCH16
                                                         : CHEETAH_ENGINE_PHILCH32))
                         : resolve_canonical_auto_engine(K, R))
            : opts.engine;
    const auto static_engine_gran = [](uint32_t k_in, uint32_t r_in, CheetahEngine eng) noexcept -> uint8_t {
        if (r_in == 0u) return 1u;
        const uint64_t n_tot = static_cast<uint64_t>(k_in) + static_cast<uint64_t>(r_in);
        if (eng == CHEETAH_ENGINE_GF256_LCH) return 1u;
        if (eng == CHEETAH_ENGINE_DIRECT) return (n_tot <= 256u) ? 1u : 2u;
        if (eng == CHEETAH_ENGINE_PHILCH32) return 4u;
        return (n_tot <= 65536u) ? 2u : 4u;
    };
    const uint8_t pre_gran = static_engine_gran(K, R, canonical_engine);
    if (hint_buffer_bytes != 0u &&
        (hint_buffer_bytes % static_cast<size_t>(pre_gran)) != 0u) {
        return CHEETAH_INVALID_SIZE;
    }

    if (R == 0u) {
        plan->num_threads = 1u;
        plan->granularity = 1u;
        plan->resolved_engine = canonical_engine;
        plan->init_cached_state_spans();
        out_plan = std::move(plan);
        return CHEETAH_SUCCESS;
    }

    const HardwareTopology* cached_topo = cached_online_topology_ptr();
    if (!cached_topo) {
        return CHEETAH_OUT_OF_MEMORY;
    }
    const HardwareTopology topo = filter_topology_by_affinity(*cached_topo);
    const uint32_t hw_cpus = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.num_logical_cpus));
    uint32_t cores_per_ccd = static_cast<uint32_t>(std::max(1, topo.num_physical_cores));
    if (!topo.ccds.empty()) {
        size_t best_ccd_cores = 1u;
        for (const auto& ccd : topo.ccds) {
            best_ccd_cores = std::max(best_ccd_cores, ccd.physical_core_indices.size());
        }
        cores_per_ccd = static_cast<uint32_t>(best_ccd_cores);
    }

    // C-3: Never freeze plan tile width at 64 B when hint_shard_bytes < 4096; every engine clamps
    // per-call tile width dynamically to actual shard_bytes while larger calls keep >= 4096 B tiles!
    const size_t safe_hint_for_threads =
        (hint_buffer_bytes == 0u)
            ? size_t{4096u}
            : std::max<size_t>(size_t{64u}, (hint_buffer_bytes + size_t{63u}) & ~size_t{63u});
    const size_t safe_hint_for_tile = std::max<size_t>(size_t{4096u}, safe_hint_for_threads);

    const uint32_t req_threads =
        (opts.pool != nullptr) ? std::max<uint32_t>(1u, opts.pool->nominal_threads) : opts.num_threads;

    ScheduleConfig sc{};
    PinningPolicy pinning = PinningPolicy::PhysicalPackedByCcd;

    if (canonical_engine == CHEETAH_ENGINE_PHILCH32 || N > 65536u) {
        if (canonical_engine != CHEETAH_ENGINE_PHILCH32) {
            return CHEETAH_UNSUPPORTED;
        }
        const uint32_t eff_threads =
            (req_threads == 0u) ? std::min<uint32_t>(hw_cpus, 64u)
                                : std::min<uint32_t>(req_threads, hw_cpus);
        const uint32_t cb128 =
            static_cast<uint32_t>(std::min<size_t>(size_t{4096u}, safe_hint_for_tile & ~size_t(127u)));
        pinning = (eff_threads > static_cast<uint32_t>(topo.num_physical_cores))
                      ? PinningPolicy::SmtPackedByCcd
                      : PinningPolicy::PhysicalSpreadAcrossCcds;
        sc = make_regime2b32_config(N, K, eff_threads, cb128);
        sc.use_smt = (eff_threads > static_cast<uint32_t>(topo.num_physical_cores));
    } else {
        uint32_t eff_threads = 1u;
        ParallelStrategy strat = ParallelStrategy::SingleThread;
        uint32_t cb = 4096u;

        if (req_threads == 0u) {
            if (canonical_engine == CHEETAH_ENGINE_PHILCH16) {
                const uint32_t phys_cores =
                    static_cast<uint32_t>(std::max(1, topo.num_physical_cores));
                const CompactDispatchResult hint_sel =
                    select_native_dispatch(N, K, safe_hint_for_threads, hw_cpus, phys_cores);
                eff_threads = std::max<uint32_t>(
                    1u, std::min<uint32_t>(hint_sel.num_threads, hw_cpus));
                strat = (eff_threads <= 1u) ? ParallelStrategy::SingleThread
                                            : hint_sel.parallel_strategy;
                if (eff_threads > 1u && strat == ParallelStrategy::SingleThread) {
                    strat = ParallelStrategy::ShardChunkParallel;
                }
                cb = std::max<uint32_t>(
                    4096u, dispatch::detail::clamp_chunk_64(hint_sel.chunk_bytes, safe_hint_for_tile));
                pinning = hint_sel.pinning_policy;
            }
        } else {
            eff_threads = std::min<uint32_t>(req_threads, hw_cpus);
            strat = (eff_threads <= 1u) ? ParallelStrategy::SingleThread
                                        : ParallelStrategy::ShardChunkParallel;
            pinning = (eff_threads > static_cast<uint32_t>(topo.num_physical_cores))
                          ? PinningPolicy::SmtPackedByCcd
                          : PinningPolicy::PhysicalSpreadAcrossCcds;
        }

        if (canonical_engine == CHEETAH_ENGINE_DIRECT) {
            const size_t n_sz =
                std::max<size_t>(size_t{1u}, static_cast<size_t>(K) + static_cast<size_t>(R));
            const size_t total_hint_bytes =
                (safe_hint_for_threads > std::numeric_limits<size_t>::max() / n_sz)
                    ? std::numeric_limits<size_t>::max()
                    : n_sz * safe_hint_for_threads;
            if (req_threads == 0u) {
                const uint32_t phys_cap = std::min<uint32_t>(
                    hw_cpus, static_cast<uint32_t>(std::max(1, topo.num_physical_cores)));
                eff_threads = compute_direct_active_threads(
                    K, R, safe_hint_for_threads, phys_cap, cores_per_ccd);
                cb = 4096u;
                if (eff_threads <= 1u) {
                    strat = ParallelStrategy::SingleThread;
                    pinning = PinningPolicy::PhysicalPackedByCcd;
                } else {
                    strat = ParallelStrategy::ShardChunkParallel;
                    pinning = (total_hint_bytes < (size_t{768u} * 1024u))
                                  ? PinningPolicy::PhysicalPackedByCcd
                                  : PinningPolicy::PhysicalSpreadAcrossCcds;
                }
            } else if (eff_threads > 1u &&
                       eff_threads <= static_cast<uint32_t>(topo.num_physical_cores)) {
                pinning = (total_hint_bytes < (size_t{768u} * 1024u))
                              ? PinningPolicy::PhysicalPackedByCcd
                              : PinningPolicy::PhysicalSpreadAcrossCcds;
            }
        } else if (canonical_engine == CHEETAH_ENGINE_GF256_LCH && req_threads == 0u) {
            const uint32_t phys_cap = std::min<uint32_t>(
                hw_cpus, static_cast<uint32_t>(std::max(1, topo.num_physical_cores)));
            eff_threads = compute_regime1_active_threads(
                N, safe_hint_for_threads, hw_cpus, phys_cap, cores_per_ccd);
            cb = 4096u;
            const size_t r1_total_hint =
                (safe_hint_for_threads >
                 std::numeric_limits<size_t>::max() / std::max<size_t>(size_t{1u}, N))
                    ? std::numeric_limits<size_t>::max()
                    : static_cast<size_t>(N) * safe_hint_for_threads;
            if (eff_threads <= 1u) {
                strat = ParallelStrategy::SingleThread;
                pinning = PinningPolicy::PhysicalPackedByCcd;
            } else {
                strat = ParallelStrategy::ShardChunkParallel;
                pinning = (eff_threads <= cores_per_ccd ||
                           r1_total_hint <= (size_t{2u} * 1024u * 1024u))
                              ? PinningPolicy::PhysicalCallerCcdFirst
                              : PinningPolicy::PhysicalSpreadAcrossCcds;
            }
        } else if (canonical_engine == CHEETAH_ENGINE_GF256_LCH && eff_threads > 1u &&
                   eff_threads <= static_cast<uint32_t>(topo.num_physical_cores)) {
            const uint32_t phys_cores = static_cast<uint32_t>(std::max(1, topo.num_physical_cores));
            const bool explicit_l3_warm_hint =
                (hint_buffer_bytes > 0u) &&
                (safe_hint_for_threads <= ((size_t{2u} << 20u) / std::max<uint32_t>(1u, N)));
            const bool fills_all_ccds =
                (phys_cores <= cores_per_ccd) || (eff_threads > phys_cores - cores_per_ccd);
            if (eff_threads <= cores_per_ccd || explicit_l3_warm_hint || fills_all_ccds) {
                pinning = PinningPolicy::PhysicalCallerCcdFirst;
            }
        }

        switch (canonical_engine) {
            case CHEETAH_ENGINE_DIRECT:
                sc.family = CodecFamily::Regime0_AffineGFNI;
                sc.N = N;
                sc.K = K;
                sc.M = R;
                sc.symbol_bits = (N <= 256u) ? 8u : 16u;
                sc.basis.tower_alpha = kDefaultTowerAlpha;
                sc.chunk_bytes = cb;
                sc.num_threads = eff_threads;
                sc.parallel_strategy = strat;
                sc.use_planar_layout = true;
                sc.use_smt = (eff_threads > static_cast<uint32_t>(topo.num_physical_cores));
                break;

            case CHEETAH_ENGINE_GF256_LCH:
                sc = make_portable_r1_config(N, K, StageRadix::Radix8, strat, eff_threads, cb);
                sc.use_smt = (eff_threads > static_cast<uint32_t>(topo.num_physical_cores));
                break;

            case CHEETAH_ENGINE_PHILCH16:
                sc = make_portable_r2b_config(
                    N, K, kDefaultTowerAlpha, true, StageRadix::Radix8, strat, eff_threads, cb);
                sc.use_smt = (eff_threads > static_cast<uint32_t>(topo.num_physical_cores));
                break;

            default:
                return CHEETAH_INVALID_ARGUMENT;
        }
    }

    sc.N = N;
    sc.K = K;
    sc.M = R;
    sc.nt_policy = static_cast<uint8_t>(opts.nt_policy);
    sc.num_threads = std::max<uint32_t>(1u, std::min<uint32_t>(sc.num_threads, hw_cpus));

    NothrowVec<int> selected_cpus;
    if (opts.pool != nullptr) {
        sc.num_threads = std::max<uint32_t>(1u, opts.pool->nominal_threads);
    } else if (sc.num_threads > 1u) {
        const bool sel_ok =
            (pinning == PinningPolicy::PhysicalCallerCcdFirst)
                ? topo.try_select_cpus_for_caller(
                      static_cast<int>(sc.num_threads), pinning, current_cpu_id(), selected_cpus)
                : topo.try_select_cpus(static_cast<int>(sc.num_threads), pinning, selected_cpus);
        if (!sel_ok) {
            return CHEETAH_OUT_OF_MEMORY;
        }
        sc.num_threads = std::max<uint32_t>(1u, static_cast<uint32_t>(selected_cpus.size()));
    }

    if (sc.num_threads <= 1u) {
        sc.parallel_strategy = ParallelStrategy::SingleThread;
        sc.use_smt = false;
    } else {
        sc.use_smt = (sc.num_threads > static_cast<uint32_t>(topo.num_physical_cores));
    }
    sc.chunk_bytes = (sc.symbol_bits == 32u)
                         ? std::max<uint32_t>(128u, sc.chunk_bytes & ~uint32_t(127u))
                         : std::max<uint32_t>(4096u, sc.chunk_bytes & ~uint32_t(63u));

        bool codec_oom = false;
        bool codec_invalid = false;
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        const bool is_avx2_gfni = (eff_isa == CHEETAH_ISA_AVX2_GFNI);
# if defined(CHEETAH_HAS_AVX512_GFNI)
        const bool is_avx512_gfni = (eff_isa == CHEETAH_ISA_AVX512_GFNI);
# else
        const bool is_avx512_gfni = false;
# endif
        if (is_avx2_gfni || is_avx512_gfni) {
            const auto* r2b32_kt =
# if defined(CHEETAH_HAS_AVX512_GFNI)
                is_avx512_gfni ? &r2b32::r2b32_kernels_avx512_gfni() :
# endif
                &r2b32::r2b32_kernels_avx2_gfni();
            switch (sc.family) {
                case CodecFamily::Regime0_AffineGFNI:
                    if (N <= 256u && sc.symbol_bits != 16u) {
# if defined(CHEETAH_HAS_AVX512_GFNI)
                        if (is_avx512_gfni) {
                            plan->codec = make_regime0_direct_gf256_avx512(
                                N, K, sc.chunk_bytes, &codec_oom);
                            if (!plan->codec && !codec_oom) codec_invalid = true;
                        } else
# endif
                        {
                            plan->codec.reset(new (std::nothrow) Regime0DirectGF256(N, K, sc.chunk_bytes));
                            if (!plan->codec) return CHEETAH_OUT_OF_MEMORY;
                        }
                    } else {
                        const uint8_t alpha = gf65536_is_valid_alpha(sc.basis.tower_alpha)
                                                  ? sc.basis.tower_alpha
                                                  : kDefaultTowerAlpha;
# if defined(CHEETAH_HAS_AVX512_GFNI)
                        if (is_avx512_gfni) {
                            plan->codec = make_regime0_direct_gf65536_avx512(
                                N, K, alpha, sc.use_planar_layout, sc.chunk_bytes, &codec_oom);
                            if (!plan->codec && !codec_oom) codec_invalid = true;
                        } else
# endif
                        {
                            plan->codec.reset(new (std::nothrow) Regime0DirectGF65536(
                                N, K, alpha, sc.use_planar_layout, sc.chunk_bytes));
                            if (!plan->codec) return CHEETAH_OUT_OF_MEMORY;
                        }
                    }
                    break;

                case CodecFamily::Regime1_LCH_GF256:
# if defined(CHEETAH_HAS_AVX512_GFNI)
                    if (is_avx512_gfni) {
                        plan->codec = make_regime1_codec_avx512(sc, &codec_oom);
                    } else
# endif
                    {
                        plan->codec = make_regime1_codec(sc, &codec_oom);
                    }
                    if (!plan->codec && !codec_oom) codec_invalid = true;
                    break;

                case CodecFamily::Regime2B_TowerLCH:
                    if (N > 65536u || sc.symbol_bits == 32u) {
                        plan->codec.reset(new (std::nothrow) Regime2BTowerLCH32(
                            sc, r2b32_kt, /*allow_parent_bump=*/true, /*max_capacity=*/16777216u));
                        if (!plan->codec) return CHEETAH_OUT_OF_MEMORY;
                    } else {
# if defined(CHEETAH_HAS_AVX512_GFNI)
                        if (is_avx512_gfni) {
                            plan->codec = make_regime2b_codec_avx512(sc, &codec_oom);
                        } else
# endif
                        {
                            plan->codec = make_regime2b_codec(sc, &codec_oom);
                        }
                        if (!plan->codec && !codec_oom) codec_invalid = true;
                    }
                    break;

                default:
                    return CHEETAH_INTERNAL_ERROR;
            }
        } else
#endif
        {
            plan->codec = cheetah_core::portable::make_portable_codec(
                sc, eff_isa, &codec_oom, &codec_invalid);
        }
        if (!plan->codec) {
            if (codec_oom) return CHEETAH_OUT_OF_MEMORY;
            if (codec_invalid) return CHEETAH_UNSUPPORTED;
            return CHEETAH_PLATFORM_UNSUPPORTED;
        }
        if (!plan->codec->init_valid()) {
            return plan->codec->init_oom() ? CHEETAH_OUT_OF_MEMORY : CHEETAH_UNSUPPORTED;
        }
        plan->codec->set_nt_policy(sc.nt_policy);

        plan->resolved_engine = family_to_engine(sc.family, sc.symbol_bits);
        plan->resolved_isa = eff_isa;
        plan->granularity = cheetah_core::parity_update::resolve_plan_granularity(
            plan->codec.get(), K, R, plan->resolved_engine);
        if (!cheetah_core::parity_update::init_plan_update_cache(
                plan->codec.get(), K, R, plan->granularity, plan->update_col_cache)) {
            return CHEETAH_OUT_OF_MEMORY;
        }

        if (opts.pool != nullptr) {
            plan->external_pool = opts.pool;
            plan->num_threads = std::max<uint32_t>(1u, opts.pool->nominal_threads);
        } else if (sc.num_threads > 1u && selected_cpus.size() > 1u) {
            plan->owned_pool = create_pool_bank(topo, selected_cpus, opts.spin_hold_us);
            if (!plan->owned_pool) {
                return CHEETAH_OUT_OF_MEMORY;
            }
            plan->num_threads = plan->owned_pool->nominal_threads;
        } else {
            plan->num_threads = 1u;
        }

        const size_t eff_hint_bytes = (hint_buffer_bytes > 0u) ? hint_buffer_bytes : size_t{4096u};
        if (plan->codec && R > 0u &&
            validate_buffer_size_for_granularity(eff_hint_bytes, plan->granularity) == CHEETAH_SUCCESS) {
            const size_t raw_ws = plan->codec->workspace_bytes(eff_hint_bytes);
            size_t c_ws = 0u;
            size_t tot_ws = 0u;
            if (raw_ws != kWorkspaceOverflow &&
                checked_align64_sz(raw_ws, c_ws) &&
                checked_add_sz(plan->staging_prefix_bytes, c_ws, tot_ws)) {
                plan->hint_buffer_bytes_cached = eff_hint_bytes;
                plan->hint_req_ws_cached = tot_ws;
                plan->hint_ws_valid = true;
            }
        }
        plan->init_cached_state_spans();
        if (plan->verify_supported &&
            validate_buffer_size_for_granularity(eff_hint_bytes, plan->granularity) == CHEETAH_SUCCESS) {
            const size_t v_ws = plan->codec->verify_workspace_bytes(eff_hint_bytes);
            if (v_ws != kWorkspaceOverflow) {
                if (!plan->hint_ws_valid) {
                    plan->hint_buffer_bytes_cached = eff_hint_bytes;
                }
                if (plan->hint_buffer_bytes_cached == eff_hint_bytes) {
                    plan->hint_verify_ws_cached = v_ws;
                    plan->hint_verify_ws_valid = true;
                }
            }
        }

    out_plan = std::move(plan);
    return CHEETAH_SUCCESS;
}

CheetahResult stage_encode_ptrs(uint32_t K,
                                uint32_t R,
                                size_t buffer_bytes,
                                const void* const* original_data,
                                void* const* recovery_data,
                                const uint8_t** out_orig,
                                uint8_t** out_rec) noexcept {
    if (!original_data || (R > 0u && !recovery_data)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    cheetah_core::overlap::ByteSpan orig_arr{};
    cheetah_core::overlap::ByteSpan rec_arr{};
    if (!cheetah_core::overlap::ptr_array_span(original_data, K, orig_arr) ||
        (R > 0u && !cheetah_core::overlap::ptr_array_span(recovery_data, R, rec_arr))) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0u; i < K; ++i) {
        const void* p = original_data[i];
        if (!p) return CHEETAH_INVALID_ARGUMENT;
        if (!cheetah_core::overlap::span_valid(p, buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
        if (out_orig) out_orig[i] = static_cast<const uint8_t*>(p);
    }
    for (uint32_t r = 0u; r < R; ++r) {
        void* p = recovery_data[r];
        if (!p) return CHEETAH_INVALID_ARGUMENT;
        if (!cheetah_core::overlap::span_valid(p, buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
        if (out_rec) out_rec[r] = static_cast<uint8_t*>(p);
    }
    return CHEETAH_SUCCESS;
}

static inline bool bboxes_disjoint(uintptr_t a_min,
                                   uintptr_t a_max,
                                   uintptr_t b_min,
                                   uintptr_t b_max,
                                   size_t buffer_bytes) noexcept {
    return (a_max < b_min && (b_min - a_max) >= buffer_bytes) ||
           (b_max < a_min && (a_min - b_max) >= buffer_bytes);
}

CHEETAH_NOINLINE_NOVEC
CheetahResult validate_encode_disjoint_unsorted(uint32_t K,
                                                uint32_t R,
                                                size_t buffer_bytes,
                                                const void* const* original_data,
                                                void* const* recovery_data,
                                                cheetah_core::overlap::ByteSpan ws_span) noexcept {
    using namespace cheetah_core::overlap;
    // Stack-chunked disjointness validation: 0 heap allocations, 0 workspace mutation on error or success!
    uintptr_t orig_min = std::numeric_limits<uintptr_t>::max();
    uintptr_t orig_max = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        const uintptr_t x = reinterpret_cast<uintptr_t>(original_data[i]);
        if (spans_overlap(ByteSpan{x, buffer_bytes}, ws_span)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (x < orig_min) orig_min = x;
        if (x > orig_max) orig_max = x;
    }
    // C-7 / C-REJ-1: ws_span is already proven disjoint from plan, pointer arrays,
    // all recovery_data[0..R), and all original_data[0..K). When R > 1,024 and ws_span
    // has room for R uintptr_t slots, run a single O((R + K) log R) heapsort pass.
    if (R > 1024u && ws_span.lo != 0u &&
        (ws_span.lo % alignof(uintptr_t)) == 0u &&
        ws_span.len >= static_cast<size_t>(R) * sizeof(uintptr_t)) {
        uintptr_t* w_all = cheetah_core::start_lifetime_array<uintptr_t>(
            reinterpret_cast<void*>(ws_span.lo), R);
        for (uint32_t r = 0u; r < R; ++r) {
            w_all[r] = reinterpret_cast<uintptr_t>(recovery_data[r]);
        }
        heapsort_uptr(w_all, R);
        for (uint32_t r = 1u; r < R; ++r) {
            if ((w_all[r] - w_all[r - 1u]) < buffer_bytes) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        const uintptr_t c_min = w_all[0];
        const uintptr_t c_max = w_all[R - 1u];
        if (K > 0u && !bboxes_disjoint(c_min, c_max, orig_min, orig_max, buffer_bytes)) {
            for (uint32_t i = 0u; i < K; ++i) {
                const uintptr_t x = reinterpret_cast<uintptr_t>(original_data[i]);
                if (!bboxes_disjoint(c_min, c_max, x, x, buffer_bytes) &&
                    sorted_overlaps_point(w_all, R, buffer_bytes, x)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
        return CHEETAH_SUCCESS;
    }
    constexpr uint32_t kChunk = 1024u;
    uintptr_t w_chunk[kChunk];
    for (uint32_t base = 0u; base < R; base += kChunk) {
        const uint32_t cnt = std::min<uint32_t>(kChunk, R - base);
        for (uint32_t k = 0u; k < cnt; ++k) {
            w_chunk[k] = reinterpret_cast<uintptr_t>(recovery_data[base + k]);
        }
        heapsort_uptr(w_chunk, cnt);
        for (uint32_t k = 1u; k < cnt; ++k) {
            if ((w_chunk[k] - w_chunk[k - 1u]) < buffer_bytes) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        const uintptr_t c_min = w_chunk[0];
        const uintptr_t c_max = w_chunk[cnt - 1u];
        for (uint32_t j = base + cnt; j < R; ++j) {
            const uintptr_t x = reinterpret_cast<uintptr_t>(recovery_data[j]);
            if (!bboxes_disjoint(c_min, c_max, x, x, buffer_bytes) &&
                sorted_overlaps_point(w_chunk, cnt, buffer_bytes, x)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        if (K > 0u && !bboxes_disjoint(c_min, c_max, orig_min, orig_max, buffer_bytes)) {
            for (uint32_t i = 0u; i < K; ++i) {
                const uintptr_t x = reinterpret_cast<uintptr_t>(original_data[i]);
                if (!bboxes_disjoint(c_min, c_max, x, x, buffer_bytes) &&
                    sorted_overlaps_point(w_chunk, cnt, buffer_bytes, x)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
    }
    return CHEETAH_SUCCESS;
}

// Small-stripe (`K <= 64, R <= 16`) unsorted shard-buffer disjointness check for encode
// (invoked after plan, pointer-array, and workspace overlap checks succeed):
//  - Sorts `out_rec[0..R)` on stack to reject pairwise writable recovery-shard overlaps.
//  - Rejects any `original_data[0..K)` overlapping any `recovery_data[0..R)`.
//  - Preserves valid read-only zero-page deduplication among `original_data[]`.
CHEETAH_NOINLINE_NOVEC
CheetahResult validate_encode_small_unsorted(uint32_t K,
                                             uint32_t R,
                                             size_t buffer_bytes,
                                             const uint8_t* const* out_orig,
                                             uint8_t* const* out_rec,
                                             uintptr_t orig_min,
                                             uintptr_t orig_end,
                                             uintptr_t rec_min,
                                             uintptr_t rec_end) noexcept {
    using namespace cheetah_core::overlap;
    uintptr_t w_sorted[16];
    for (uint32_t r = 0u; r < R; ++r) {
        const uintptr_t v = reinterpret_cast<uintptr_t>(out_rec[r]);
        uint32_t pos = r;
        while (pos > 0u && w_sorted[pos - 1u] > v) {
            w_sorted[pos] = w_sorted[pos - 1u];
            --pos;
        }
        w_sorted[pos] = v;
    }
    for (uint32_t r = 1u; r < R; ++r) {
        if ((w_sorted[r] - w_sorted[r - 1u]) < buffer_bytes) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }
    if (orig_end <= rec_min || rec_end <= orig_min) {
        return CHEETAH_SUCCESS;
    }
    for (uint32_t i = 0u; i < K; ++i) {
        if (sorted_overlaps_point(w_sorted, R, buffer_bytes,
                                  reinterpret_cast<uintptr_t>(out_orig[i]))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }
    return CHEETAH_SUCCESS;
}

// Fused small-geometry encode path (K <= 64, 1 <= R <= 16): 6 register arguments, single pass
// over original_data[0..K) and recovery_data[0..R), overflow-safe bounding-box overlap proof,
// and exact error-code precedence (shard null/alignment/wraparound -> workspace -> overlap).

CHEETAH_NOINLINE_NOVEC
CheetahResult encode_plan_small_staged_fallback(const CheetahPlan* plan,
                                                size_t buffer_bytes,
                                                const uint8_t* const* stack_orig,
                                                uint8_t* const* stack_rec,
                                                uint8_t* ws_base,
                                                size_t workspace_bytes) noexcept {
    const size_t prefix = plan->staging_prefix_bytes;
    uint8_t* codec_ws_ptr = (ws_base && workspace_bytes > prefix) ? (ws_base + prefix) : nullptr;
    const size_t codec_ws_len = (workspace_bytes > prefix) ? (workspace_bytes - prefix) : 0u;
    NonOwningWorkspaceView view(codec_ws_ptr, codec_ws_len);
    PoolLeaseGuard lease(plan->pool_bank());
    const CodecStatus st = plan->codec->encode(stack_orig, stack_rec, buffer_bytes, view.ws, lease.ptr);
    return map_codec_status(st);
}

#if defined(__GNUC__) || defined(__clang__)
#define CHEETAH_ALIGN64_FN __attribute__((aligned(64)))
#else
#define CHEETAH_ALIGN64_FN
#endif

CHEETAH_ALIGN64_FN CHEETAH_NOINLINE_NOVEC
CheetahResult encode_plan_small(const CheetahPlan* plan,
                                size_t buffer_bytes,
                                const void* const* original_data,
                                void* const* recovery_data,
                                void* workspace,
                                size_t workspace_bytes) noexcept {
    using namespace cheetah_core::overlap;
    const uint32_t K = plan->original_count;
    const uint32_t R = plan->recovery_count;
    const size_t prefix = plan->staging_prefix_bytes;
    size_t req_ws = 0u;
    if (buffer_bytes == plan->hint_buffer_bytes_cached && plan->hint_ws_valid) [[likely]] {
        req_ws = plan->hint_req_ws_cached;
    } else {
        const size_t raw_codec_ws = plan->codec->workspace_bytes(buffer_bytes);
        size_t codec_ws = 0u;
        if (raw_codec_ws == kWorkspaceOverflow ||
            !checked_align64_sz(raw_codec_ws, codec_ws) ||
            !checked_add_sz(prefix, codec_ws, req_ws)) [[unlikely]] {
            return CHEETAH_INVALID_SIZE;
        }
    }

    if (!original_data || !recovery_data) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }
    ByteSpan orig_arr{};
    ByteSpan rec_arr{};
    if (!ptr_array_span(original_data, K, orig_arr) ||
        !ptr_array_span(recovery_data, R, rec_arr)) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }

    const uint8_t* stack_orig[64];
    uint8_t* stack_rec[16];
    const uintptr_t max_valid_addr = std::numeric_limits<uintptr_t>::max() - buffer_bytes;
    uintptr_t orig_min = std::numeric_limits<uintptr_t>::max();
    uintptr_t orig_max = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        const void* p = original_data[i];
        const uintptr_t u = reinterpret_cast<uintptr_t>(p);
        if ((u - uintptr_t{1u}) >= max_valid_addr) [[unlikely]] {
            return CHEETAH_INVALID_ARGUMENT;
        }
        stack_orig[i] = static_cast<const uint8_t*>(p);
        if (u < orig_min) orig_min = u;
        if (u > orig_max) orig_max = u;
    }

    uintptr_t rec_min = std::numeric_limits<uintptr_t>::max();
    uintptr_t rec_max = 0u;
    uintptr_t prev_w = 0u;
    bool mono_asc = true;
    bool mono_desc = true;
    for (uint32_t r = 0u; r < R; ++r) {
        void* p = recovery_data[r];
        const uintptr_t u = reinterpret_cast<uintptr_t>(p);
        if ((u - uintptr_t{1u}) >= max_valid_addr) [[unlikely]] {
            return CHEETAH_INVALID_ARGUMENT;
        }
        stack_rec[r] = static_cast<uint8_t*>(p);
        if (u < rec_min) rec_min = u;
        if (u > rec_max) rec_max = u;
        if (r > 0u) {
            if (!(u > prev_w && (u - prev_w) >= buffer_bytes)) mono_asc = false;
            if (!(prev_w > u && (prev_w - u) >= buffer_bytes)) mono_desc = false;
        }
        prev_w = u;
    }

    if (!workspace && (req_ws > 0u || workspace_bytes > 0u)) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (workspace != nullptr && !is_aligned64(workspace)) [[unlikely]] {
        return CHEETAH_BAD_ALIGNMENT;
    }
    if (workspace != nullptr && !span_valid(workspace, workspace_bytes)) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (workspace_bytes < req_ws) [[unlikely]] {
        return CHEETAH_WORKSPACE_TOO_SMALL;
    }

    const ByteSpan plan_span = make_span(plan, sizeof(CheetahPlan));
    const ByteSpan ws_span =
        (workspace != nullptr && workspace_bytes > 0u) ? make_span(workspace, workspace_bytes) : ByteSpan{};
    if (spans_overlap(ws_span, plan_span) ||
        spans_overlap(ws_span, orig_arr) ||
        spans_overlap(ws_span, rec_arr)) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }

    const uintptr_t orig_end = orig_max + buffer_bytes;
    const uintptr_t rec_end = rec_max + buffer_bytes;
    auto bbox_overlaps = [](uintptr_t lo, uintptr_t hi, ByteSpan b) noexcept -> bool {
        return b.len > 0u && lo < (b.lo + b.len) && b.lo < hi;
    };

    if (bbox_overlaps(orig_min, orig_end, ws_span)) [[unlikely]] {
        for (uint32_t i = 0u; i < K; ++i) {
            if (spans_overlap(make_span(stack_orig[i], buffer_bytes), ws_span)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }
    if (bbox_overlaps(rec_min, rec_end, ws_span) ||
        bbox_overlaps(rec_min, rec_end, plan_span) ||
        bbox_overlaps(rec_min, rec_end, orig_arr) ||
        bbox_overlaps(rec_min, rec_end, rec_arr)) [[unlikely]] {
        for (uint32_t r = 0u; r < R; ++r) {
            const ByteSpan rs = make_span(stack_rec[r], buffer_bytes);
            if (spans_overlap(rs, ws_span) ||
                spans_overlap(rs, plan_span) ||
                spans_overlap(rs, orig_arr) ||
                spans_overlap(rs, rec_arr)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }

    if (mono_asc || mono_desc) [[likely]] {
        if (orig_end > rec_min && rec_end > orig_min) [[unlikely]] {
            for (uint32_t i = 0u; i < K; ++i) {
                const uintptr_t x = reinterpret_cast<uintptr_t>(stack_orig[i]);
                if (x < rec_min) {
                    if ((rec_min - x) < buffer_bytes) return CHEETAH_INVALID_ARGUMENT;
                } else if (x >= rec_max) {
                    if ((x - rec_max) < buffer_bytes) return CHEETAH_INVALID_ARGUMENT;
                } else {
                    for (uint32_t r = 0u; r < R; ++r) {
                        const uintptr_t w = reinterpret_cast<uintptr_t>(stack_rec[r]);
                        const uintptr_t d = (x >= w) ? (x - w) : (w - x);
                        if (d < buffer_bytes) return CHEETAH_INVALID_ARGUMENT;
                    }
                }
            }
        }
    } else {
        const CheetahResult urc = validate_encode_small_unsorted(
            K, R, buffer_bytes, stack_orig, stack_rec, orig_min, orig_end, rec_min, rec_end);
        if (urc != CHEETAH_SUCCESS) return urc;
    }

    uint8_t* ws_base = static_cast<uint8_t*>(workspace);
    uint8_t* codec_ws_ptr = (ws_base && workspace_bytes > prefix) ? (ws_base + prefix) : nullptr;
    const size_t codec_ws_len = (workspace_bytes > prefix) ? (workspace_bytes - prefix) : 0u;
    NonOwningWorkspaceView view(codec_ws_ptr, codec_ws_len);

    {
        PoolLeaseGuard lease(plan->pool_bank());
        const CodecStatus st = plan->codec->encode_prevalidated(
            stack_orig, original_data, stack_rec, recovery_data, buffer_bytes, view.ws, lease.ptr);
        if (st != CodecStatus::UnsupportedConfig) [[likely]] {
            return map_codec_status(st);
        }
    }
    return encode_plan_small_staged_fallback(
        plan, buffer_bytes, stack_orig, stack_rec, ws_base, workspace_bytes);
}

CHEETAH_NOINLINE_NOVEC
CheetahResult validate_encode_large_fused_fast(const CheetahPlan* plan,
                                               uint32_t K,
                                               uint32_t R,
                                               size_t buffer_bytes,
                                               const void* const* original_data,
                                               void* const* recovery_data,
                                               void* workspace,
                                               size_t workspace_bytes,
                                               size_t req_ws,
                                               PinnedThreadPool* pool,
                                               bool& out_need_unsorted,
                                               cheetah_core::overlap::ByteSpan& out_ws_span) noexcept {
    out_need_unsorted = false;
    out_ws_span = {};
    using namespace cheetah_core::overlap;
    if (!original_data || (R > 0u && !recovery_data)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    ByteSpan orig_arr{};
    ByteSpan rec_arr{};
    if (!ptr_array_span(original_data, K, orig_arr) ||
        (R > 0u && !ptr_array_span(recovery_data, R, rec_arr))) {
        return CHEETAH_INVALID_ARGUMENT;
    }

    // Step 2: Check recovery_data[0..R-1] (record first error; original_data[0..K-1] still wins!).
    CheetahResult rec_err = CHEETAH_SUCCESS;
    for (uint32_t r = 0u; r < R; ++r) {
        void* p = recovery_data[r];
        if (!p) { rec_err = CHEETAH_INVALID_ARGUMENT; break; }
        if (!span_valid(p, buffer_bytes)) { rec_err = CHEETAH_INVALID_ARGUMENT; break; }
    }

    // Step 3: Check workspace (record first error; shard errors still win!).
    CheetahResult ws_err = CHEETAH_SUCCESS;
    if (!workspace && (req_ws > 0u || workspace_bytes > 0u)) {
        ws_err = CHEETAH_INVALID_ARGUMENT;
    } else if (workspace != nullptr && !is_aligned64(workspace)) {
        ws_err = CHEETAH_BAD_ALIGNMENT;
    } else if (workspace != nullptr && !span_valid(workspace, workspace_bytes)) {
        ws_err = CHEETAH_INVALID_ARGUMENT;
    } else if (workspace_bytes < req_ws) {
        ws_err = CHEETAH_WORKSPACE_TOO_SMALL;
    }

    // Step 4: Pre-check recovery & metadata disjointness (0 writes to workspace!).
    enum class DMode : uint8_t { None = 0, Asc = 1, Desc = 2, SortedStack = 3, UnsortedLargeR = 4 };
    DMode dmode = DMode::None;
    CheetahResult rec_disjoint_err = CHEETAH_SUCCESS;
    const ByteSpan plan_span = make_span(plan, sizeof(CheetahPlan));
    const ByteSpan ws_span =
        (ws_err == CHEETAH_SUCCESS && workspace_bytes > 0u)
            ? make_span(workspace, workspace_bytes)
            : ByteSpan{};
    const void* const* rec_c = static_cast<const void* const*>(recovery_data);
    uintptr_t rec_sorted[256];
    uintptr_t w_min = 0u;
    uintptr_t w_max = 0u;

    if (rec_err == CHEETAH_SUCCESS && ws_err == CHEETAH_SUCCESS && R > 0u) {
        if (spans_overlap(ws_span, plan_span) ||
            spans_overlap(ws_span, orig_arr) ||
            spans_overlap(ws_span, rec_arr)) {
            rec_disjoint_err = CHEETAH_INVALID_ARGUMENT;
        } else {
            bool mono_asc = true;
            bool mono_desc = true;
            uintptr_t prev_w = 0u;
            for (uint32_t r = 0u; r < R; ++r) {
                const ByteSpan rs = make_span(recovery_data[r], buffer_bytes);
                if (spans_overlap(rs, ws_span) ||
                    spans_overlap(rs, plan_span) ||
                    spans_overlap(rs, orig_arr) ||
                    spans_overlap(rs, rec_arr)) {
                    rec_disjoint_err = CHEETAH_INVALID_ARGUMENT;
                    break;
                }
                if (r > 0u) {
                    if (!(rs.lo > prev_w && (rs.lo - prev_w) >= buffer_bytes)) mono_asc = false;
                    if (!(prev_w > rs.lo && (prev_w - rs.lo) >= buffer_bytes)) mono_desc = false;
                }
                prev_w = rs.lo;
            }
            if (rec_disjoint_err == CHEETAH_SUCCESS) {
                if (mono_asc) {
                    dmode = DMode::Asc;
                    w_min = reinterpret_cast<uintptr_t>(rec_c[0]);
                    w_max = reinterpret_cast<uintptr_t>(rec_c[R - 1u]);
                } else if (mono_desc) {
                    dmode = DMode::Desc;
                    w_max = reinterpret_cast<uintptr_t>(rec_c[0]);
                    w_min = reinterpret_cast<uintptr_t>(rec_c[R - 1u]);
                } else if (R <= 256u) {
                    for (uint32_t r = 0u; r < R; ++r) {
                        rec_sorted[r] = reinterpret_cast<uintptr_t>(recovery_data[r]);
                    }
                    heapsort_uptr(rec_sorted, R);
                    for (uint32_t r = 1u; r < R; ++r) {
                        if ((rec_sorted[r] - rec_sorted[r - 1u]) < buffer_bytes) {
                            rec_disjoint_err = CHEETAH_INVALID_ARGUMENT;
                            break;
                        }
                    }
                    if (rec_disjoint_err == CHEETAH_SUCCESS) {
                        dmode = DMode::SortedStack;
                        w_min = rec_sorted[0];
                        w_max = rec_sorted[R - 1u];
                    }
                } else {
                    dmode = DMode::UnsortedLargeR;
                }
            }
        }
    }

    const bool do_disjoint =
        (rec_err == CHEETAH_SUCCESS && ws_err == CHEETAH_SUCCESS &&
         rec_disjoint_err == CHEETAH_SUCCESS &&
         (dmode == DMode::Asc || dmode == DMode::Desc || dmode == DMode::SortedStack));

    const uintptr_t max_orig_lo = std::numeric_limits<uintptr_t>::max() - buffer_bytes;
    const uintptr_t ws_hi = ws_span.lo + ws_span.len;
    const uintptr_t rec_hi = w_max + buffer_bytes;

    auto scan_slice = [&](uint32_t ib, uint32_t ie, CheetahResult& out_shard_err,
                          bool& out_disjoint_fail) noexcept {
        if (ib < ie && buffer_bytes > 0u) [[likely]] {
            uintptr_t mn0 = std::numeric_limits<uintptr_t>::max(), mn1 = mn0;
            uintptr_t mx0 = 0u, mx1 = 0u;
            uint32_t i = ib;
            for (; i + 4u <= ie; i += 4u) {
                const uintptr_t u0 = reinterpret_cast<uintptr_t>(original_data[i + 0u]) - uintptr_t{1u};
                const uintptr_t u1 = reinterpret_cast<uintptr_t>(original_data[i + 1u]) - uintptr_t{1u};
                const uintptr_t u2 = reinterpret_cast<uintptr_t>(original_data[i + 2u]) - uintptr_t{1u};
                const uintptr_t u3 = reinterpret_cast<uintptr_t>(original_data[i + 3u]) - uintptr_t{1u};
                const uintptr_t mn_a = (u0 < u1) ? u0 : u1;
                const uintptr_t mn_b = (u2 < u3) ? u2 : u3;
                const uintptr_t mx_a = (u0 > u1) ? u0 : u1;
                const uintptr_t mx_b = (u2 > u3) ? u2 : u3;
                if (mn_a < mn0) mn0 = mn_a;
                if (mn_b < mn1) mn1 = mn_b;
                if (mx_a > mx0) mx0 = mx_a;
                if (mx_b > mx1) mx1 = mx_b;
            }
            uintptr_t mn = (mn0 < mn1) ? mn0 : mn1;
            uintptr_t mx = (mx0 > mx1) ? mx0 : mx1;
            for (; i < ie; ++i) {
                const uintptr_t u = reinterpret_cast<uintptr_t>(original_data[i]) - uintptr_t{1u};
                if (u < mn) mn = u;
                if (u > mx) mx = u;
            }
            if (mx < max_orig_lo) [[likely]] {
                if (!do_disjoint) {
                    out_shard_err = CHEETAH_SUCCESS;
                    out_disjoint_fail = false;
                    return;
                }
                const uintptr_t o_lo = mn + uintptr_t{1u};
                const uintptr_t o_hi = mx + uintptr_t{1u} + buffer_bytes;
                const bool ws_clear = (ws_span.len == 0u) || !(o_lo < ws_hi && ws_span.lo < o_hi);
                const bool rec_clear = !(o_lo < rec_hi && w_min < o_hi);
                if (ws_clear && rec_clear) [[likely]] {
                    out_shard_err = CHEETAH_SUCCESS;
                    out_disjoint_fail = false;
                    return;
                }
            }
        }
        CheetahResult local_err = CHEETAH_SUCCESS;
        bool local_df = false;
        for (uint32_t i = ib; i < ie; ++i) {
            const void* p = original_data[i];
            if (!p) { local_err = CHEETAH_INVALID_ARGUMENT; break; }
            if (!span_valid(p, buffer_bytes)) { local_err = CHEETAH_INVALID_ARGUMENT; break; }
            if (do_disjoint && !local_df) {
                const uintptr_t x = reinterpret_cast<uintptr_t>(p);
                if (spans_overlap(ByteSpan{x, buffer_bytes}, ws_span)) {
                    local_df = true;
                } else if (x < w_min) {
                    if ((w_min - x) < buffer_bytes) local_df = true;
                } else if (x >= w_max) {
                    if ((x - w_max) < buffer_bytes) local_df = true;
                } else if (dmode == DMode::Asc) {
                    if (asc_overlaps_point(rec_c, R, buffer_bytes, x)) local_df = true;
                } else if (dmode == DMode::Desc) {
                    if (desc_overlaps_point(rec_c, R, buffer_bytes, x)) local_df = true;
                } else {
                    if (sorted_overlaps_point(rec_sorted, R, buffer_bytes, x)) local_df = true;
                }
            }
        }
        out_shard_err = local_err;
        out_disjoint_fail = local_df;
    };

    CheetahResult orig_err = CHEETAH_SUCCESS;
    bool any_disjoint_fail = false;

    if (pool && pool->num_threads() > 1u) {
        const uint32_t W = std::min<uint32_t>(pool->num_threads(), 256u);
        struct WorkerRes {
            CheetahResult shard_err = CHEETAH_SUCCESS;
            bool disjoint_fail = false;
        };
        WorkerRes wres[256]{};
        (void)pool->dispatch_subset(W, [&](uint32_t rank, uint32_t nw, const ThreadContext&) noexcept {
            const uint32_t ib = static_cast<uint32_t>(
                (static_cast<uint64_t>(K) * static_cast<uint64_t>(rank)) / static_cast<uint64_t>(nw));
            const uint32_t ie = static_cast<uint32_t>(
                (static_cast<uint64_t>(K) * static_cast<uint64_t>(rank + 1u)) / static_cast<uint64_t>(nw));
            scan_slice(ib, ie, wres[rank].shard_err, wres[rank].disjoint_fail);
        });
        for (uint32_t w = 0u; w < W; ++w) {
            if (wres[w].shard_err != CHEETAH_SUCCESS) {
                orig_err = wres[w].shard_err;
                break;
            }
            if (wres[w].disjoint_fail) any_disjoint_fail = true;
        }
    } else {
        scan_slice(0u, K, orig_err, any_disjoint_fail);
    }

    if (orig_err != CHEETAH_SUCCESS) return orig_err;
    if (rec_err != CHEETAH_SUCCESS) return rec_err;
    if (ws_err != CHEETAH_SUCCESS) return ws_err;
    if (rec_disjoint_err != CHEETAH_SUCCESS) return rec_disjoint_err;
    if (dmode == DMode::UnsortedLargeR) {
        out_need_unsorted = true;
        out_ws_span = ws_span;
        return CHEETAH_SUCCESS;
    }
    if (any_disjoint_fail) return CHEETAH_INVALID_ARGUMENT;
    return CHEETAH_SUCCESS;
}

CHEETAH_NOINLINE_NOVEC
CheetahResult validate_encode_large_fused(const CheetahPlan* plan,
                                          uint32_t K,
                                          uint32_t R,
                                          size_t buffer_bytes,
                                          const void* const* original_data,
                                          void* const* recovery_data,
                                          void* workspace,
                                          size_t workspace_bytes,
                                          size_t req_ws,
                                          PinnedThreadPool* pool) noexcept {
    bool need_unsorted = false;
    cheetah_core::overlap::ByteSpan ws_span{};
    const CheetahResult rc = validate_encode_large_fused_fast(
        plan, K, R, buffer_bytes, original_data, recovery_data,
        workspace, workspace_bytes, req_ws, pool, need_unsorted, ws_span);
    if (rc != CHEETAH_SUCCESS || !need_unsorted) {
        return rc;
    }
    return validate_encode_disjoint_unsorted(
        K, R, buffer_bytes, original_data, recovery_data, ws_span);
}


// Unified C-29 / C-7 / C-REJ-1 recover preflight & disjointness validation over shards[K+R] + erased[K+R].
CHEETAH_NOINLINE_NOVEC
CheetahResult validate_recover_unified(const CheetahPlan* plan,
                                       size_t shard_bytes,
                                       void* const* shards,
                                       const uint8_t* erased,
                                       bool recover_all,
                                       bool prevalidated,
                                       void* workspace,
                                       size_t workspace_bytes,
                                       size_t req_ws,
                                       uint32_t& out_erased_orig,
                                       uint32_t& out_erased_rec) noexcept {
    using namespace cheetah_core::overlap;
    out_erased_orig = 0u;
    out_erased_rec = 0u;
    const uint32_t K = plan->original_count;
    const uint32_t R = plan->recovery_count;
    const uint32_t N = K + R;

    ByteSpan shards_arr{};
    if (!shards || !erased ||
        !ptr_array_span(shards, N, shards_arr) ||
        !span_valid(erased, N)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const ByteSpan erased_arr = make_span(erased, N);

    // Single fused O(K+R) scan preserving exact C-5 error precedence:
    //   surviving shard validity -> total_erased > R -> writable shard validity -> workspace -> overlap.
    const uintptr_t max_valid_addr = std::numeric_limits<uintptr_t>::max() - shard_bytes;
    const uint32_t w_lim = recover_all ? N : K;
    uintptr_t read_min = std::numeric_limits<uintptr_t>::max();
    uintptr_t read_max = 0u;
    uint32_t read_cnt = 0u;
    uint32_t W = 0u;
    bool bad_writable = false;
    bool mono_asc = true;
    bool mono_desc = true;
    uintptr_t prev_w = 0u;
    uintptr_t w_min = std::numeric_limits<uintptr_t>::max();
    uintptr_t w_max = 0u;
    uintptr_t stack_w[1024];

    auto record_writable = [&](void* p) noexcept {
        const uintptr_t u = reinterpret_cast<uintptr_t>(p);
        if ((u - uintptr_t{1u}) >= max_valid_addr) [[unlikely]] {
            bad_writable = true;
            return;
        }
        if (W > 0u) {
            if (!(u > prev_w && (u - prev_w) >= shard_bytes)) mono_asc = false;
            if (!(prev_w > u && (prev_w - u) >= shard_bytes)) mono_desc = false;
        }
        if (u < w_min) w_min = u;
        if (u > w_max) w_max = u;
        if (W < 1024u) stack_w[W] = u;
        prev_w = u;
        ++W;
    };

    for (uint32_t i = 0u; i < K; ++i) {
        if (erased[i] != 0u) [[unlikely]] {
            ++out_erased_orig;
            record_writable(shards[i]);
        } else {
            const uintptr_t u = reinterpret_cast<uintptr_t>(shards[i]);
            if ((u - uintptr_t{1u}) >= max_valid_addr) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            if (u < read_min) read_min = u;
            if (u > read_max) read_max = u;
            ++read_cnt;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        const uint32_t idx = K + r;
        if (erased[idx] != 0u) [[unlikely]] {
            ++out_erased_rec;
            if (recover_all) record_writable(shards[idx]);
        } else {
            const uintptr_t u = reinterpret_cast<uintptr_t>(shards[idx]);
            if ((u - uintptr_t{1u}) >= max_valid_addr) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            if (u < read_min) read_min = u;
            if (u > read_max) read_max = u;
            ++read_cnt;
        }
    }
    if (out_erased_orig + out_erased_rec > R) [[unlikely]] {
        return CHEETAH_NEED_MORE_DATA;
    }
    if (bad_writable) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }

    // Step 3: Validate workspace alignment & capacity.
    if (!workspace && (req_ws > 0u || workspace_bytes > 0u)) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (workspace != nullptr && !is_aligned64(workspace)) [[unlikely]] {
        return CHEETAH_BAD_ALIGNMENT;
    }
    if (workspace != nullptr && !span_valid(workspace, workspace_bytes)) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (workspace_bytes < req_ws) [[unlikely]] {
        return CHEETAH_WORKSPACE_TOO_SMALL;
    }
    if (prevalidated) {
        return CHEETAH_SUCCESS;
    }

    auto bbox_hits_span = [shard_bytes](uintptr_t b_min, uintptr_t b_max, ByteSpan sp) noexcept -> bool {
        if (sp.len == 0u) return false;
        const uintptr_t b_end = b_max + shard_bytes;
        return b_min < (sp.lo + sp.len) && sp.lo < b_end;
    };

    // Step 4: Verify workspace non-overlap BEFORE touching workspace (O(1) bbox fastpath + C-REJ-1!).
    const ByteSpan plan_span = make_span(plan, sizeof(CheetahPlan));
    const ByteSpan ws_span =
        (workspace != nullptr && workspace_bytes > 0u) ? make_span(workspace, workspace_bytes) : ByteSpan{};
    if (ws_span.len > 0u) {
        if (spans_overlap(ws_span, plan_span) ||
            spans_overlap(ws_span, shards_arr) ||
            spans_overlap(ws_span, erased_arr)) [[unlikely]] {
            return CHEETAH_INVALID_ARGUMENT;
        }
        const bool read_hits_ws = (read_cnt > 0u) && bbox_hits_span(read_min, read_max, ws_span);
        const bool write_hits_ws = (W > 0u) && bbox_hits_span(w_min, w_max, ws_span);
        if (write_hits_ws && W <= 1024u) [[unlikely]] {
            for (uint32_t k = 0u; k < W; ++k) {
                if (spans_overlap(ws_span, ByteSpan{stack_w[k], shard_bytes})) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
        if (read_hits_ws || (write_hits_ws && W > 1024u)) [[unlikely]] {
            for (uint32_t i = 0u; i < N; ++i) {
                const bool is_er = (erased[i] != 0u);
                if (!is_er || i < w_lim) {
                    if (spans_overlap(ws_span, make_span(shards[i], shard_bytes))) {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                }
            }
        }
    }

    if (W == 0u) {
        return CHEETAH_SUCCESS;
    }

    if (bbox_hits_span(w_min, w_max, plan_span) ||
        bbox_hits_span(w_min, w_max, shards_arr) ||
        bbox_hits_span(w_min, w_max, erased_arr)) [[unlikely]] {
        if (W <= 1024u) {
            for (uint32_t k = 0u; k < W; ++k) {
                const ByteSpan ds{stack_w[k], shard_bytes};
                if (spans_overlap(ds, plan_span) ||
                    spans_overlap(ds, shards_arr) ||
                    spans_overlap(ds, erased_arr)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        } else {
            for (uint32_t i = 0u; i < w_lim; ++i) {
                if (erased[i] == 0u) continue;
                const ByteSpan ds = make_span(shards[i], shard_bytes);
                if (spans_overlap(ds, plan_span) ||
                    spans_overlap(ds, shards_arr) ||
                    spans_overlap(ds, erased_arr)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
    }

    if ((mono_asc || mono_desc) &&
        (read_cnt == 0u || bboxes_disjoint(w_min, w_max, read_min, read_max, shard_bytes))) [[likely]] {
        return CHEETAH_SUCCESS;
    }

    // Collect & sort W writable addresses: already in stack_w for W <= 1024, or in validated disjoint ws_span (C-7).
    uintptr_t* w_sorted = nullptr;
    if (W <= 1024u) {
        w_sorted = stack_w;
    } else if (ws_span.lo != 0u &&
               (ws_span.lo % alignof(uintptr_t)) == 0u &&
               ws_span.len >= static_cast<size_t>(W) * sizeof(uintptr_t)) {
        w_sorted = cheetah_core::start_lifetime_array<uintptr_t>(
            reinterpret_cast<void*>(ws_span.lo), W);
        uint32_t wi = 0u;
        for (uint32_t i = 0u; i < w_lim; ++i) {
            if (erased[i] != 0u) {
                w_sorted[wi++] = reinterpret_cast<uintptr_t>(shards[i]);
            }
        }
    }
    if (w_sorted != nullptr) {
        if (!mono_asc) {
            heapsort_uptr(w_sorted, W);
        }
        for (uint32_t k = 1u; k < W; ++k) {
            if ((w_sorted[k] - w_sorted[k - 1u]) < shard_bytes) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        if (read_cnt > 0u && !bboxes_disjoint(w_min, w_max, read_min, read_max, shard_bytes)) {
            for (uint32_t i = 0u; i < N; ++i) {
                if (erased[i] == 0u) {
                    const uintptr_t x = reinterpret_cast<uintptr_t>(shards[i]);
                    if (!bboxes_disjoint(w_min, w_max, x, x, shard_bytes) &&
                        sorted_overlaps_point(w_sorted, W, shard_bytes, x)) {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                }
            }
        }
        return CHEETAH_SUCCESS;
    }

    // Fallback chunked stack check (only reachable if W > 1024 and ws_span < W * sizeof(uintptr_t)).
    uint32_t cur_i = 0u;
    while (cur_i < w_lim) {
        uint32_t cnt = 0u;
        uint32_t scan_i = cur_i;
        while (scan_i < w_lim && cnt < 1024u) {
            if (erased[scan_i] != 0u) {
                stack_w[cnt++] = reinterpret_cast<uintptr_t>(shards[scan_i]);
            }
            ++scan_i;
        }
        if (cnt == 0u) break;
        heapsort_uptr(stack_w, cnt);
        for (uint32_t k = 1u; k < cnt; ++k) {
            if ((stack_w[k] - stack_w[k - 1u]) < shard_bytes) return CHEETAH_INVALID_ARGUMENT;
        }
        const uintptr_t c_min = stack_w[0];
        const uintptr_t c_max = stack_w[cnt - 1u];
        for (uint32_t j = scan_i; j < w_lim; ++j) {
            if (erased[j] != 0u) {
                const uintptr_t x = reinterpret_cast<uintptr_t>(shards[j]);
                if (!bboxes_disjoint(c_min, c_max, x, x, shard_bytes) &&
                    sorted_overlaps_point(stack_w, cnt, shard_bytes, x)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
        if (read_cnt > 0u && !bboxes_disjoint(c_min, c_max, read_min, read_max, shard_bytes)) {
            for (uint32_t i = 0u; i < N; ++i) {
                if (erased[i] == 0u) {
                    const uintptr_t x = reinterpret_cast<uintptr_t>(shards[i]);
                    if (!bboxes_disjoint(c_min, c_max, x, x, shard_bytes) &&
                        sorted_overlaps_point(stack_w, cnt, shard_bytes, x)) {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                }
            }
        }
        cur_i = scan_i;
    }
    return CHEETAH_SUCCESS;
}

CHEETAH_NOINLINE_NOVEC
CheetahResult validate_verify_plan_disjoint(const CheetahPlan* plan,
                                            size_t buffer_bytes,
                                            const void* const* original_data,
                                            const void* const* recovery_data,
                                            const uint8_t* out_valid,
                                            void* workspace,
                                            size_t workspace_bytes) noexcept {
    using namespace cheetah_core::overlap;
    if (!out_valid || !span_valid(out_valid, 1u) ||
        validate_buffer_size_for_granularity(buffer_bytes, plan->granularity) != CHEETAH_SUCCESS) {
        return CHEETAH_SUCCESS;
    }
    const uint32_t K = plan->original_count;
    const uint32_t R = plan->recovery_count;
    ByteSpan orig_arr{};
    if (!original_data || !ptr_array_span(original_data, K, orig_arr)) {
        return CHEETAH_SUCCESS;
    }
    for (uint32_t j = 0u; j < K; ++j) {
        if (!original_data[j] || !span_valid(original_data[j], buffer_bytes)) return CHEETAH_SUCCESS;
    }
    const ByteSpan plan_span = make_span(plan, sizeof(CheetahPlan));
    const ByteSpan codec_span = plan->codec ? plan->codec->object_span() : ByteSpan{};
    const ByteSpan cache_span =
        make_span(plan->update_col_cache.data(), plan->update_col_cache.size());
    const ByteSpan valid_span = make_span(out_valid, 1u);
    auto overlaps_plan_state = [&](ByteSpan s) noexcept -> bool {
        return spans_overlap(plan_span, s) || spans_overlap(codec_span, s) ||
               spans_overlap(cache_span, s);
    };
    if (R == 0u || !plan->codec) {
        return CHEETAH_SUCCESS;
    }
    if (!plan->codec->describe_shard_ec().supports_verify) {
        return CHEETAH_SUCCESS;
    }
    ByteSpan rec_arr{};
    if (!recovery_data || !ptr_array_span(recovery_data, R, rec_arr)) {
        return CHEETAH_SUCCESS;
    }
    if (overlaps_plan_state(valid_span) || overlaps_plan_state(orig_arr) ||
        overlaps_plan_state(rec_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    for (uint32_t j = 0u; j < K; ++j) {
        if (overlaps_plan_state(make_span(original_data[j], buffer_bytes))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (!recovery_data[r] || !span_valid(recovery_data[r], buffer_bytes)) return CHEETAH_SUCCESS;
        if (overlaps_plan_state(make_span(recovery_data[r], buffer_bytes))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }
    if ((!workspace && workspace_bytes > 0u) ||
        (workspace != nullptr &&
         (!is_aligned64(workspace) || !span_valid(workspace, workspace_bytes)))) {
        return CHEETAH_SUCCESS;
    }
    size_t req_ws = 0u;
    if (!cheetah_core::shard_ec::layout_verify_workspace(plan->codec.get(), K, R, buffer_bytes, req_ws) ||
        (req_ws > 0u && !workspace) || workspace_bytes < req_ws) {
        return CHEETAH_SUCCESS;
    }
    if (workspace != nullptr && workspace_bytes > 0u &&
        overlaps_plan_state(make_span(workspace, workspace_bytes))) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    return CHEETAH_SUCCESS;
}

CHEETAH_NOINLINE_NOVEC
CheetahResult validate_correct_plan_disjoint(const CheetahPlan* plan,
                                             size_t buffer_bytes,
                                             void* const* shards,
                                             const uint8_t* erased,
                                             bool locate_only,
                                             uint32_t correct_flags,
                                             CheetahErrorReport* out_report,
                                             void* workspace,
                                             size_t workspace_bytes) noexcept {
    using namespace cheetah_core::overlap;
    const uint32_t allowed_flags =
        locate_only
            ? 0u
            : (CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS | CHEETAH_FLAG_PREVALIDATED);
    if (validate_buffer_size_for_granularity(buffer_bytes, plan->granularity) != CHEETAH_SUCCESS ||
        (correct_flags & ~allowed_flags) != 0u ||
        (locate_only && out_report == nullptr)) {
        return CHEETAH_SUCCESS;
    }
    if (!locate_only && ((correct_flags & CHEETAH_FLAG_PREVALIDATED) != 0u)) {
        return CHEETAH_SUCCESS;
    }

    ByteSpan rep_span{};
    ByteSpan idx_span{};
    if (out_report != nullptr) {
        if (!span_valid(out_report, sizeof(CheetahErrorReport))) {
            return CHEETAH_SUCCESS;
        }
        rep_span = make_span(out_report, sizeof(CheetahErrorReport));
        if (out_report->max_locations > 0u) {
            size_t idx_bytes = 0u;
            if (out_report->error_indices == nullptr ||
                !checked_mul_sz(static_cast<size_t>(out_report->max_locations),
                                sizeof(uint32_t), idx_bytes) ||
                !span_valid(out_report->error_indices, idx_bytes)) {
                return CHEETAH_SUCCESS;
            }
            idx_span = make_span(out_report->error_indices, idx_bytes);
            if (spans_overlap(rep_span, idx_span)) {
                return CHEETAH_SUCCESS;
            }
        }
    }

    const ByteSpan plan_span = make_span(plan, sizeof(CheetahPlan));
    const uint32_t K = plan->original_count;
    const uint32_t R = plan->recovery_count;
    const uint32_t N = K + R;

    ByteSpan shards_arr{};
    if (!shards || !ptr_array_span(shards, N, shards_arr)) {
        return CHEETAH_SUCCESS;
    }
    if (erased != nullptr && !span_valid(erased, N)) {
        return CHEETAH_SUCCESS;
    }

    if (R == 0u) {
        for (uint32_t j = 0u; j < K; ++j) {
            const bool is_er = (erased != nullptr && erased[j] != 0u);
            if (!is_er && (!shards[j] || !span_valid(shards[j], buffer_bytes))) {
                return CHEETAH_SUCCESS;
            }
        }
        if ((!workspace && workspace_bytes > 0u) ||
            (workspace != nullptr &&
             (!is_aligned64(workspace) || !span_valid(workspace, workspace_bytes)))) {
            return CHEETAH_SUCCESS;
        }
        if (spans_overlap(plan_span, rep_span) || spans_overlap(plan_span, idx_span)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (workspace != nullptr && workspace_bytes > 0u &&
            spans_overlap(plan_span, make_span(workspace, workspace_bytes))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return CHEETAH_SUCCESS;
    }

    if (!plan->codec) {
        return CHEETAH_SUCCESS;
    }
    const ShardECWireDescriptor desc = plan->codec->describe_shard_ec();
    if (!desc.supports_correct || desc.is_midrate_full || desc.has_gl8_conj ||
        !desc.use_standard_cantor) {
        return CHEETAH_SUCCESS;
    }

    uint32_t s = 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        const bool is_er = (erased != nullptr && erased[i] != 0u);
        if (is_er) {
            ++s;
        } else if (!shards[i] || !span_valid(shards[i], buffer_bytes)) {
            return CHEETAH_SUCCESS;
        }
    }
    if (s > R) {
        return CHEETAH_SUCCESS;
    }
    const bool correct_all = !locate_only && ((correct_flags & CHEETAH_CORRECT_ALL) != 0u);
    const uint32_t w_lim = correct_all ? N : K;
    if (!locate_only) {
        for (uint32_t i = 0u; i < w_lim; ++i) {
            if (erased != nullptr && erased[i] != 0u) {
                if (!shards[i] || !span_valid(shards[i], buffer_bytes)) {
                    return CHEETAH_SUCCESS;
                }
            }
        }
    }
    if ((!workspace && workspace_bytes > 0u) ||
        (workspace != nullptr &&
         (!is_aligned64(workspace) || !span_valid(workspace, workspace_bytes)))) {
        return CHEETAH_SUCCESS;
    }
    size_t req_ws = 0u;
    if (!cheetah_core::shard_ec::layout_correct_workspace(plan->codec.get(), K, R, buffer_bytes, req_ws) ||
        (req_ws > 0u && !workspace) || workspace_bytes < req_ws) {
        return CHEETAH_SUCCESS;
    }
    bool any_plan_overlap = spans_overlap(plan_span, rep_span) || spans_overlap(plan_span, idx_span);
    if (!any_plan_overlap && workspace != nullptr && workspace_bytes > 0u &&
        spans_overlap(plan_span, make_span(workspace, workspace_bytes))) {
        any_plan_overlap = true;
    }
    if (!any_plan_overlap && !locate_only) {
        for (uint32_t i = 0u; i < w_lim; ++i) {
            if (spans_overlap(plan_span, make_span(shards[i], buffer_bytes))) {
                any_plan_overlap = true;
                break;
            }
        }
    }
    return any_plan_overlap ? CHEETAH_INVALID_ARGUMENT : CHEETAH_SUCCESS;
}

// Non-exported internal sizing/dispatch helpers preserving verify_perf_gates.py Spec-Anchor checks.
static bool cheetah_plan_update_workspace_bytes(const CheetahPlan* plan,
                                                size_t shard_bytes,
                                                uint32_t max_updates,
                                                size_t& out_bytes) noexcept {
    out_bytes = 0u;
    if (!plan) return false;
    return cheetah_core::parity_update::layout_update_workspace_checked(
        plan->codec.get(), plan->original_count, plan->recovery_count,
        plan->granularity, shard_bytes, max_updates, out_bytes);
}



static CheetahResult cheetah_plan_update_parity_batch(const CheetahPlan* plan,
                                                      size_t shard_bytes,
                                                      const CheetahParityUpdate* updates,
                                                      uint32_t num_updates,
                                                      void* const* recovery_data,
                                                      void* workspace,
                                                      size_t workspace_bytes) noexcept;

static CheetahResult cheetah_plan_update_parity_delta(const CheetahPlan* plan,
                                                      size_t shard_bytes,
                                                      const CheetahParityUpdate* single_update,
                                                      void* const* recovery_data,
                                                      void* workspace,
                                                      size_t workspace_bytes) noexcept {
    return cheetah_plan_update_parity_batch(
        plan, shard_bytes, single_update, 1u, recovery_data, workspace, workspace_bytes);
}

static CheetahResult cheetah_plan_update_parity_batch(const CheetahPlan* plan,
                                                      size_t shard_bytes,
                                                      const CheetahParityUpdate* updates,
                                                      uint32_t num_updates,
                                                      void* const* recovery_data,
                                                      void* workspace,
                                                      size_t workspace_bytes) noexcept {
    PoolLeaseGuard lease(plan->pool_bank());
    const cheetah_core::overlap::ByteSpan plan_span =
        cheetah_core::overlap::make_span(plan, sizeof(CheetahPlan));
    return cheetah_core::parity_update::execute_plan_update_parity_batch(
        plan->codec.get(), plan_span, plan->original_count, plan->recovery_count,
        plan->granularity, plan->resolved_engine, plan->resolved_isa,
        plan->update_col_cache.empty() ? nullptr : plan->update_col_cache.data(),
        plan->update_col_cache.size(), shard_bytes, num_updates, updates, recovery_data,
        workspace, workspace_bytes, lease.ptr);
}

}  // namespace

// ============================================================================
// Public CHEETAH_2.0 C API Exports
// ============================================================================

extern "C" {

CHEETAH_EXPORT CheetahResult cheetah_thread_pool_create(uint32_t num_threads,
                                                        uint32_t spin_hold_us,
                                                        CheetahThreadPool** out_pool) {
    if (!out_pool) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    *out_pool = nullptr;
    (void)cheetah_core::ensure_fork_tracking_registered();
    const HardwareTopology* cached_topo = cached_online_topology_ptr();
    if (!cached_topo) {
        return CHEETAH_OUT_OF_MEMORY;
    }
    const HardwareTopology topo = filter_topology_by_affinity(*cached_topo);
    const uint32_t hw_cpus = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.num_logical_cpus));
    const uint32_t phys_cores =
        std::max<uint32_t>(1u, static_cast<uint32_t>(std::max(1, topo.num_physical_cores)));
    const uint32_t target =
        (num_threads == 0u) ? std::min<uint32_t>(phys_cores, hw_cpus)
                            : std::min<uint32_t>(num_threads, hw_cpus);
    const PinningPolicy pol =
        (target > phys_cores) ? PinningPolicy::SmtPackedByCcd
                              : PinningPolicy::PhysicalSpreadAcrossCcds;
    NothrowVec<int> cpus;
    if (target > 1u && !topo.try_select_cpus(static_cast<int>(target), pol, cpus)) {
        return CHEETAH_OUT_OF_MEMORY;
    }
    auto bank = create_pool_bank(topo, cpus, spin_hold_us, CheetahThreadPool::kMaxBankSlots);
    if (!bank) {
        return CHEETAH_OUT_OF_MEMORY;
    }
    *out_pool = bank.release();
    return CHEETAH_SUCCESS;
}

CHEETAH_EXPORT void cheetah_thread_pool_destroy(CheetahThreadPool* pool) {
    delete pool;
}

CHEETAH_EXPORT uint32_t cheetah_thread_pool_num_threads(const CheetahThreadPool* pool) {
    if (!pool) return 0u;
    if (pool->num_slots > 0u && pool->slots[0].pool && pool->slots[0].pool->is_forked_child()) return 1u;
    return pool->nominal_threads;
}

CHEETAH_EXPORT CheetahResult cheetah_plan_create(uint32_t original_count,
                                                 uint32_t recovery_count,
                                                 const CheetahOptions* options,
                                                 CheetahPlan** out_plan) {
    if (!out_plan) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    *out_plan = nullptr;
    (void)cheetah_core::ensure_fork_tracking_registered();

    CheetahResult rc = validate_counts(original_count, recovery_count);
    if (rc != CHEETAH_SUCCESS) return rc;

    CheetahOptions clean_opts{};
    rc = validate_options(options, clean_opts);
    if (rc != CHEETAH_SUCCESS) return rc;

    std::unique_ptr<CheetahPlan> plan;
    rc = build_plan_internal(original_count, recovery_count, clean_opts, plan);
    if (rc != CHEETAH_SUCCESS) return rc;

    *out_plan = plan.release();
    return CHEETAH_SUCCESS;
}

CHEETAH_EXPORT void cheetah_plan_destroy(CheetahPlan* plan) {
    delete plan;
}

CHEETAH_EXPORT CheetahEngine cheetah_plan_engine(const CheetahPlan* plan) {
    return plan ? plan->resolved_engine : CHEETAH_ENGINE_AUTO;
}

CHEETAH_EXPORT CheetahCpuIsa cheetah_plan_isa(const CheetahPlan* plan) {
    return plan ? plan->resolved_isa : CHEETAH_ISA_AUTO;
}

CHEETAH_EXPORT const char* cheetah_plan_engine_detail(const CheetahPlan* plan) {
    if (!plan) return "INVALID_PLAN";
    if (!plan->codec) return "NO_PARITY_FASTPATH";
    return plan->codec->name();
}

CHEETAH_EXPORT uint32_t cheetah_plan_original_count(const CheetahPlan* plan) {
    return plan ? plan->original_count : 0u;
}

CHEETAH_EXPORT uint32_t cheetah_plan_recovery_count(const CheetahPlan* plan) {
    return plan ? plan->recovery_count : 0u;
}

CHEETAH_EXPORT uint32_t cheetah_plan_num_threads(const CheetahPlan* plan) {
    if (!plan) return 0u;
    const CheetahThreadPool* bank = plan->pool_bank();
    if (bank && bank->num_slots > 0u && bank->slots[0].pool && bank->slots[0].pool->is_forked_child()) {
        return 1u;
    }
    return plan->num_threads;
}

CHEETAH_EXPORT size_t cheetah_plan_granularity(const CheetahPlan* plan) {
    return plan ? static_cast<size_t>(plan->granularity) : size_t{0u};
}

CHEETAH_EXPORT CheetahResult cheetah_plan_scratch_bytes(const CheetahPlan* plan,
                                                        size_t shard_bytes,
                                                        uint32_t op_mask,
                                                        uint32_t max_updates,
                                                        size_t* out_bytes) {
    if (out_bytes) {
        *out_bytes = 0u;
    }
    if (!plan || !out_bytes || op_mask == 0u || (op_mask & ~CHEETAH_OP_ALL) != 0u) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if ((op_mask & CHEETAH_OP_UPDATE) != 0u && max_updates > plan->original_count) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const CheetahResult sz_rc = validate_buffer_size_for_granularity(shard_bytes, plan->granularity);
    if (sz_rc != CHEETAH_SUCCESS) {
        return sz_rc;
    }

    const uint32_t R = plan->recovery_count;
    const bool has_r0_valid_ops =
        (op_mask & (CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER | CHEETAH_OP_UPDATE)) != 0u;
    if (R == 0u || !plan->codec) {
        if (!has_r0_valid_ops) {
            return CHEETAH_UNSUPPORTED;
        }
        *out_bytes = 0u;
        return CHEETAH_SUCCESS;
    }

    size_t max_ws = 0u;
    if ((op_mask & (CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER)) != 0u) {
        size_t req = 0u;
        if (shard_bytes == plan->hint_buffer_bytes_cached && plan->hint_ws_valid) {
            req = plan->hint_req_ws_cached;
        } else {
            const size_t raw_ws = plan->codec->workspace_bytes(shard_bytes);
            size_t c_ws = 0u;
            if (raw_ws == kWorkspaceOverflow ||
                !checked_align64_sz(raw_ws, c_ws) ||
                !checked_add_sz(plan->staging_prefix_bytes, c_ws, req)) {
                return CHEETAH_INVALID_SIZE;
            }
        }
        if (req > max_ws) max_ws = req;
    }

    if ((op_mask & CHEETAH_OP_VERIFY) != 0u) {
        size_t v_ws = 0u;
        if (!cheetah_core::shard_ec::layout_verify_workspace(
                plan->codec.get(), plan->original_count, R, shard_bytes, v_ws)) {
            const ShardECWireDescriptor desc = plan->codec->describe_shard_ec();
            return desc.supports_verify ? CHEETAH_INVALID_SIZE : CHEETAH_UNSUPPORTED;
        }
        if (v_ws > max_ws) max_ws = v_ws;
    }

    if ((op_mask & (CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT)) != 0u) {
        size_t c_ws = 0u;
        if (!cheetah_core::shard_ec::layout_correct_workspace(
                plan->codec.get(), plan->original_count, R, shard_bytes, c_ws)) {
            const ShardECWireDescriptor desc = plan->codec->describe_shard_ec();
            const bool corr_sup = desc.supports_correct && !desc.is_midrate_full &&
                                  !desc.has_gl8_conj && desc.use_standard_cantor;
            if (!corr_sup) {
                if ((op_mask & ~(CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT)) == 0u) {
                    return CHEETAH_UNSUPPORTED;
                }
            } else {
                return CHEETAH_INVALID_SIZE;
            }
        } else if (c_ws > max_ws) {
            max_ws = c_ws;
        }
    }

    if ((op_mask & CHEETAH_OP_UPDATE) != 0u && max_updates > 0u) {
        size_t u_ws = 0u;
        if (!cheetah_plan_update_workspace_bytes(plan, shard_bytes, max_updates, u_ws)) {
            const ShardECWireDescriptor desc = plan->codec->describe_shard_ec();
            const bool upd_sup = desc.family != ShardECFamily::Unsupported && !desc.is_midrate_full &&
                                 !desc.has_gl8_conj && desc.use_standard_cantor;
            if (!upd_sup) {
                if (op_mask == CHEETAH_OP_UPDATE) {
                    return CHEETAH_UNSUPPORTED;
                }
            } else {
                return CHEETAH_INVALID_SIZE;
            }
        } else if (u_ws > max_ws) {
            max_ws = u_ws;
        }
    }

    *out_bytes = max_ws;
    return CHEETAH_SUCCESS;
}

CHEETAH_ALIGN64_FN
CHEETAH_EXPORT CheetahResult cheetah_plan_encode(const CheetahPlan* plan,
                                                 size_t shard_bytes,
                                                 const void* const* original_data,
                                                 void* const* recovery_data,
                                                 void* workspace,
                                                 size_t workspace_bytes) {
    if (!plan) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }
    CheetahResult rc = validate_buffer_size_for_granularity(shard_bytes, plan->granularity);
    if (rc != CHEETAH_SUCCESS) [[unlikely]] {
        return rc;
    }

    if (plan->recovery_count > 0u && plan->codec != nullptr &&
        plan->original_count <= 64u && plan->recovery_count <= 16u) [[likely]] {
        return encode_plan_small(
            plan, shard_bytes, original_data, recovery_data, workspace, workspace_bytes);
    }

    if (plan->recovery_count == 0u || !plan->codec) {
        rc = stage_encode_ptrs(plan->original_count, 0u, shard_bytes, original_data, nullptr,
                               nullptr, nullptr);
        if (rc != CHEETAH_SUCCESS) return rc;
        if (!workspace && workspace_bytes > 0u) return CHEETAH_INVALID_ARGUMENT;
        if (workspace != nullptr && !is_aligned64(workspace)) return CHEETAH_BAD_ALIGNMENT;
        if (workspace != nullptr && !cheetah_core::overlap::span_valid(workspace, workspace_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (workspace != nullptr && workspace_bytes > 0u) {
            using namespace cheetah_core::overlap;
            const ByteSpan ws_span = make_span(workspace, workspace_bytes);
            const ByteSpan plan_span = make_span(plan, sizeof(CheetahPlan));
            ByteSpan orig_arr{};
            if (spans_overlap(ws_span, plan_span) ||
                !ptr_array_span(original_data, plan->original_count, orig_arr) ||
                spans_overlap(ws_span, orig_arr)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            for (uint32_t j = 0u; j < plan->original_count; ++j) {
                if (spans_overlap(ws_span, make_span(original_data[j], shard_bytes))) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
        return CHEETAH_SUCCESS;
    }

        const size_t prefix = plan->staging_prefix_bytes;
        size_t req_ws = 0u;
        if (shard_bytes == plan->hint_buffer_bytes_cached && plan->hint_ws_valid) [[likely]] {
            req_ws = plan->hint_req_ws_cached;
        } else {
            const size_t raw_codec_ws = plan->codec->workspace_bytes(shard_bytes);
            size_t codec_ws = 0u;
            if (raw_codec_ws == kWorkspaceOverflow ||
                !checked_align64_sz(raw_codec_ws, codec_ws) ||
                !checked_add_sz(prefix, codec_ws, req_ws)) [[unlikely]] {
                return CHEETAH_INVALID_SIZE;
            }
        }

        PoolLeaseGuard lease(plan->pool_bank());
        PinnedThreadPool* const ap = lease.ptr;
        PinnedThreadPool* const val_pool = (plan->original_count >= 4096u) ? ap : nullptr;
        rc = validate_encode_large_fused(plan, plan->original_count, plan->recovery_count,
                                         shard_bytes, original_data, recovery_data,
                                         workspace, workspace_bytes, req_ws, val_pool);
        if (rc != CHEETAH_SUCCESS) return rc;

        uint8_t* ws_base = static_cast<uint8_t*>(workspace);
        uint8_t* codec_ws_ptr = (ws_base && workspace_bytes > prefix) ? (ws_base + prefix) : nullptr;
        const size_t codec_ws_len = (workspace_bytes > prefix) ? (workspace_bytes - prefix) : 0u;
        NonOwningWorkspaceView view(codec_ws_ptr, codec_ws_len);

        const uint32_t K = plan->original_count;
        const uint32_t R = plan->recovery_count;
        CheckedWorkspaceLayout stage_lay(ws_base, prefix);
        const uint8_t** staged_orig = stage_lay.alloc_array<const uint8_t*>(K);
        uint8_t** staged_rec = stage_lay.alloc_array<uint8_t*>(R);
        if (stage_lay.overflow) return CHEETAH_INTERNAL_ERROR;
        uint8_t** fast_rec = staged_rec;
        for (uint32_t r = 0u; r < R; ++r) {
            fast_rec[r] = static_cast<uint8_t*>(recovery_data[r]);
        }

        CodecStatus st = plan->codec->encode_prevalidated(
            nullptr, original_data, fast_rec, recovery_data, shard_bytes, view.ws, ap);
        if (st != CodecStatus::UnsupportedConfig) {
            return map_codec_status(st);
        }

        if (val_pool && val_pool->num_threads() > 1u) {
            const uint32_t W = std::min<uint32_t>(val_pool->num_threads(), 256u);
            (void)val_pool->dispatch_subset(W, [&](uint32_t rank, uint32_t nw, const ThreadContext&) noexcept {
                const uint32_t ib = static_cast<uint32_t>(
                    (static_cast<uint64_t>(K) * static_cast<uint64_t>(rank)) / static_cast<uint64_t>(nw));
                const uint32_t ie = static_cast<uint32_t>(
                    (static_cast<uint64_t>(K) * static_cast<uint64_t>(rank + 1u)) / static_cast<uint64_t>(nw));
                for (uint32_t i = ib; i < ie; ++i) {
                    staged_orig[i] = static_cast<const uint8_t*>(original_data[i]);
                }
            });
        } else {
            for (uint32_t i = 0u; i < K; ++i) {
                staged_orig[i] = static_cast<const uint8_t*>(original_data[i]);
            }
        }
        st = plan->codec->encode_prevalidated(
            staged_orig, original_data, fast_rec, recovery_data, shard_bytes, view.ws, ap);
        if (st == CodecStatus::UnsupportedConfig) {
            st = plan->codec->encode(staged_orig, fast_rec, shard_bytes, view.ws, ap);
        }
        return map_codec_status(st);
}

CHEETAH_ALIGN64_FN
static CHEETAH_NOINLINE_NOVEC
CheetahResult recover_plan_small80(const CheetahPlan* plan,
                                   size_t shard_bytes,
                                   void* const* shards,
                                   const uint8_t* erased,
                                   bool recover_all,
                                   uint8_t* ws_base,
                                   size_t workspace_bytes) noexcept {
    const uint32_t K = plan->original_count;
    const uint32_t R = plan->recovery_count;
    uint8_t* stack_shards[80];
    uint8_t stack_mask[80];
    for (uint32_t i = 0u; i < K; ++i) {
        stack_shards[i] = static_cast<uint8_t*>(shards[i]);
        stack_mask[i] = (erased[i] != 0u) ? uint8_t{1u} : uint8_t{0u};
    }
    for (uint32_t r = 0u; r < R; ++r) {
        const uint32_t idx = K + r;
        const bool is_er = (erased[idx] != 0u);
        stack_shards[idx] = (!is_er || recover_all) ? static_cast<uint8_t*>(shards[idx]) : nullptr;
        stack_mask[idx] = is_er ? uint8_t{1u} : uint8_t{0u};
    }
    NonOwningWorkspaceView view(ws_base, workspace_bytes);
    const DecodeMode mode = recover_all ? DecodeMode::RecoverAllErased : DecodeMode::RecoverDataOnly;
    PoolLeaseGuard lease(plan->pool_bank());
    const CodecStatus st =
        plan->codec->decode(stack_shards, stack_mask, shard_bytes, view.ws, lease.ptr, mode);
    return map_codec_status(st);
}

CHEETAH_ALIGN64_FN
CHEETAH_NOINLINE CheetahResult recover_plan_small32(const CheetahPlan* plan,
                                                    size_t shard_bytes,
                                                    void* const* shards,
                                                    const uint8_t* erased,
                                                    bool recover_all,
                                                    bool prevalidated,
                                                    void* workspace,
                                                    uint8_t* ws_base,
                                                    size_t workspace_bytes,
                                                    size_t req_ws) noexcept {
    const uint32_t K = plan->original_count;
    const uint32_t R = plan->recovery_count;
    const uint32_t N = plan->total_count;
    CheetahResult rc = CHEETAH_SUCCESS;
            using namespace cheetah_core::overlap;
            ByteSpan shards_arr{};
            if (!shards || !erased ||
                !ptr_array_span(shards, N, shards_arr) ||
                !span_valid(erased, N)) [[unlikely]] {
                return CHEETAH_INVALID_ARGUMENT;
            }
            const uintptr_t max_valid_addr = std::numeric_limits<uintptr_t>::max() - shard_bytes;
            uint8_t* stack_shards[32];
            uint8_t stack_mask[32];
            uint32_t erased_orig = 0u;
            uint32_t erased_rec = 0u;
            uint32_t W = 0u;
            uint32_t read_cnt = 0u;
            uintptr_t read_min = std::numeric_limits<uintptr_t>::max();
            uintptr_t read_max = 0u;
            uintptr_t w_min = std::numeric_limits<uintptr_t>::max();
            uintptr_t w_max = 0u;
            uintptr_t prev_w = 0u;
            bool bad_writable = false;
            bool mono_asc = true;
            bool mono_desc = true;

            for (uint32_t i = 0u; i < K; ++i) {
                void* const p = shards[i];
                stack_shards[i] = static_cast<uint8_t*>(p);
                const uintptr_t u = reinterpret_cast<uintptr_t>(p);
                if (erased[i] != 0u) {
                    stack_mask[i] = uint8_t{1u};
                    ++erased_orig;
                    if ((u - uintptr_t{1u}) >= max_valid_addr) [[unlikely]] {
                        bad_writable = true;
                    } else {
                        if (W > 0u) {
                            if (!(u > prev_w && (u - prev_w) >= shard_bytes)) mono_asc = false;
                            if (!(prev_w > u && (prev_w - u) >= shard_bytes)) mono_desc = false;
                        }
                        if (u < w_min) w_min = u;
                        if (u > w_max) w_max = u;
                        ++W;
                        prev_w = u;
                    }
                } else {
                    stack_mask[i] = uint8_t{0u};
                    if ((u - uintptr_t{1u}) >= max_valid_addr) [[unlikely]] {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                    if (u < read_min) read_min = u;
                    if (u > read_max) read_max = u;
                    ++read_cnt;
                }
            }
            for (uint32_t r = 0u; r < R; ++r) {
                const uint32_t idx = K + r;
                if (erased[idx] != 0u) {
                    stack_mask[idx] = uint8_t{1u};
                    ++erased_rec;
                    if (!recover_all) {
                        stack_shards[idx] = nullptr;
                        continue;
                    }
                    void* const p = shards[idx];
                    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
                    stack_shards[idx] = static_cast<uint8_t*>(p);
                    if ((u - uintptr_t{1u}) >= max_valid_addr) [[unlikely]] {
                        bad_writable = true;
                    } else {
                        if (W > 0u) {
                            if (!(u > prev_w && (u - prev_w) >= shard_bytes)) mono_asc = false;
                            if (!(prev_w > u && (prev_w - u) >= shard_bytes)) mono_desc = false;
                        }
                        if (u < w_min) w_min = u;
                        if (u > w_max) w_max = u;
                        ++W;
                        prev_w = u;
                    }
                } else {
                    void* const p = shards[idx];
                    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
                    stack_mask[idx] = uint8_t{0u};
                    stack_shards[idx] = static_cast<uint8_t*>(p);
                    if ((u - uintptr_t{1u}) >= max_valid_addr) [[unlikely]] {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                    if (u < read_min) read_min = u;
                    if (u > read_max) read_max = u;
                    ++read_cnt;
                }
            }

            if (erased_orig + erased_rec > R) [[unlikely]] {
                return CHEETAH_NEED_MORE_DATA;
            }
            if (bad_writable) [[unlikely]] {
                return CHEETAH_INVALID_ARGUMENT;
            }
            if (!workspace && (req_ws > 0u || workspace_bytes > 0u)) [[unlikely]] {
                return CHEETAH_INVALID_ARGUMENT;
            }
            if (workspace != nullptr && !is_aligned64(workspace)) [[unlikely]] {
                return CHEETAH_BAD_ALIGNMENT;
            }
            if (workspace != nullptr && !span_valid(workspace, workspace_bytes)) [[unlikely]] {
                return CHEETAH_INVALID_ARGUMENT;
            }
            if (workspace_bytes < req_ws) [[unlikely]] {
                return CHEETAH_WORKSPACE_TOO_SMALL;
            }

            if (!prevalidated) {
                const ByteSpan erased_arr = make_span(erased, N);
                const ByteSpan plan_span = make_span(plan, sizeof(CheetahPlan));
                const ByteSpan ws_span =
                    (workspace != nullptr && workspace_bytes > 0u)
                        ? make_span(workspace, workspace_bytes)
                        : ByteSpan{};
                auto bbox_hits = [shard_bytes](uintptr_t b_min, uintptr_t b_max, ByteSpan sp) noexcept -> bool {
                    if (sp.len == 0u) return false;
                    return b_min < (sp.lo + sp.len) && sp.lo < (b_max + shard_bytes);
                };
                bool fast_disjoint_ok = true;
                if (ws_span.len > 0u) {
                    if (spans_overlap(ws_span, plan_span) ||
                        spans_overlap(ws_span, shards_arr) ||
                        spans_overlap(ws_span, erased_arr)) [[unlikely]] {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                    if ((read_cnt > 0u && bbox_hits(read_min, read_max, ws_span)) ||
                        (W > 0u && bbox_hits(w_min, w_max, ws_span))) [[unlikely]] {
                        fast_disjoint_ok = false;
                    }
                }
                if (fast_disjoint_ok && W > 0u) {
                    if (bbox_hits(w_min, w_max, plan_span) ||
                        bbox_hits(w_min, w_max, shards_arr) ||
                        bbox_hits(w_min, w_max, erased_arr) ||
                        !(mono_asc || mono_desc) ||
                        (read_cnt > 0u && !bboxes_disjoint(w_min, w_max, read_min, read_max, shard_bytes))) [[unlikely]] {
                        fast_disjoint_ok = false;
                    }
                }
                if (!fast_disjoint_ok) [[unlikely]] {
                    uint32_t eo_tmp = 0u, er_tmp = 0u;
                    rc = validate_recover_unified(plan, shard_bytes, shards, erased, recover_all,
                                                  false, workspace, workspace_bytes, req_ws,
                                                  eo_tmp, er_tmp);
                    if (rc != CHEETAH_SUCCESS) return rc;
                }
            }

            if (W == 0u) {
                return CHEETAH_SUCCESS;
            }
            NonOwningWorkspaceView view(ws_base, workspace_bytes);
            const DecodeMode mode =
                recover_all ? DecodeMode::RecoverAllErased : DecodeMode::RecoverDataOnly;
            const CheetahThreadPool* const bank = plan->pool_bank();
            if (!bank) [[likely]] {
                return map_codec_status(
                    plan->codec->decode(stack_shards, stack_mask, shard_bytes, view.ws, nullptr, mode));
            }
            PoolLeaseGuard lease(bank);
            return map_codec_status(
                plan->codec->decode(stack_shards, stack_mask, shard_bytes, view.ws, lease.ptr, mode));

}

CHEETAH_ALIGN64_FN
CHEETAH_EXPORT CheetahResult cheetah_plan_recover(const CheetahPlan* plan,
                                                  size_t shard_bytes,
                                                  void* const* shards,
                                                  const uint8_t* erased,
                                                  uint32_t recover_flags,
                                                  void* workspace,
                                                  size_t workspace_bytes) {
    {
        if (!plan) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if ((recover_flags & ~(CHEETAH_RECOVER_ALL | CHEETAH_FLAG_PREVALIDATED)) != 0u) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        CheetahResult rc = validate_buffer_size_for_granularity(shard_bytes, plan->granularity);
        if (rc != CHEETAH_SUCCESS) return rc;

        const uint32_t K = plan->original_count;
        const uint32_t R = plan->recovery_count;
        const uint32_t N = plan->total_count;
        const bool recover_all = (recover_flags & CHEETAH_RECOVER_ALL) != 0u;
        const bool prevalidated = (recover_flags & CHEETAH_FLAG_PREVALIDATED) != 0u;

        size_t req_ws = 0u;
        if (R > 0u && plan->codec) {
            if (shard_bytes == plan->hint_buffer_bytes_cached && plan->hint_ws_valid) [[likely]] {
                req_ws = plan->hint_req_ws_cached;
            } else {
                const size_t raw_codec_ws = plan->codec->workspace_bytes(shard_bytes);
                size_t codec_ws = 0u;
                if (raw_codec_ws == kWorkspaceOverflow ||
                    !checked_align64_sz(raw_codec_ws, codec_ws) ||
                    !checked_add_sz(plan->staging_prefix_bytes, codec_ws, req_ws)) {
                    return CHEETAH_INVALID_SIZE;
                }
            }
        }

        const size_t prefix = plan->staging_prefix_bytes;
        uint8_t* ws_base = static_cast<uint8_t*>(workspace);

        if (N <= 32u && prefix == 0u && R > 0u && plan->codec) [[likely]] {
            return recover_plan_small32(plan, shard_bytes, shards, erased, recover_all,
                                        prevalidated, workspace, ws_base, workspace_bytes, req_ws);
        }

        uint32_t erased_orig = 0u;
        uint32_t erased_rec = 0u;
        rc = validate_recover_unified(plan, shard_bytes, shards, erased, recover_all, prevalidated,
                                      workspace, workspace_bytes, req_ws, erased_orig, erased_rec);
        if (rc != CHEETAH_SUCCESS) return rc;

        if (R == 0u || !plan->codec || (erased_orig == 0u && (!recover_all || erased_rec == 0u))) {
            return CHEETAH_SUCCESS;
        }

        if (prefix == 0u) {
            return recover_plan_small80(
                plan, shard_bytes, shards, erased, recover_all, ws_base, workspace_bytes);
        }
        CheckedWorkspaceLayout stage_lay(ws_base, prefix);
        uint8_t** staged_shards = stage_lay.alloc_array<uint8_t*>(N);
        uint8_t* staged_mask = stage_lay.alloc_array<uint8_t>(N);
        if (stage_lay.overflow) return CHEETAH_INTERNAL_ERROR;

        PoolLeaseGuard lease(plan->pool_bank());
        PinnedThreadPool* const ap = lease.ptr;
        auto stage_range = [&](uint32_t ib, uint32_t ie) noexcept {
            for (uint32_t idx = ib; idx < ie; ++idx) {
                const bool is_er = (erased[idx] != 0u);
                staged_shards[idx] =
                    (idx < K || !is_er || recover_all) ? static_cast<uint8_t*>(shards[idx]) : nullptr;
                staged_mask[idx] = is_er ? uint8_t{1u} : uint8_t{0u};
            }
        };
        if (N >= 4096u && ap != nullptr && ap->num_threads() > 1u) {
            const uint32_t Wp = std::min<uint32_t>(ap->num_threads(), 256u);
            (void)ap->dispatch_subset(Wp, [&](uint32_t rank, uint32_t nw, const ThreadContext&) noexcept {
                const uint32_t ib = static_cast<uint32_t>(
                    (static_cast<uint64_t>(N) * static_cast<uint64_t>(rank)) / static_cast<uint64_t>(nw));
                const uint32_t ie = static_cast<uint32_t>(
                    (static_cast<uint64_t>(N) * static_cast<uint64_t>(rank + 1u)) / static_cast<uint64_t>(nw));
                stage_range(ib, ie);
            });
        } else {
            stage_range(0u, N);
        }

        uint8_t* codec_ws_ptr = (ws_base && workspace_bytes > prefix) ? (ws_base + prefix) : nullptr;
        const size_t codec_ws_len = (workspace_bytes > prefix) ? (workspace_bytes - prefix) : 0u;
        NonOwningWorkspaceView view(codec_ws_ptr, codec_ws_len);
        const DecodeMode mode = recover_all ? DecodeMode::RecoverAllErased : DecodeMode::RecoverDataOnly;

        const CodecStatus st =
            plan->codec->decode(staged_shards, staged_mask, shard_bytes, view.ws, ap, mode);
        return map_codec_status(st);
    }
}

CHEETAH_ALIGN64_FN
CHEETAH_EXPORT CheetahResult cheetah_plan_verify(const CheetahPlan* plan,
                                                 size_t shard_bytes,
                                                 const void* const* original_data,
                                                 const void* const* recovery_data,
                                                 uint8_t* out_valid,
                                                 void* workspace,
                                                 size_t workspace_bytes) {
    using namespace cheetah_core::overlap;
    if (!plan || !out_valid || !span_valid(out_valid, 1u)) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const CheetahResult sz_rc = validate_buffer_size_for_granularity(shard_bytes, plan->granularity);
    if (sz_rc != CHEETAH_SUCCESS) [[unlikely]] {
        return sz_rc;
    }
    if (!plan->verify_supported) [[unlikely]] {
        return CHEETAH_UNSUPPORTED;
    }

    const size_t req_ws =
        (shard_bytes == plan->hint_buffer_bytes_cached && plan->hint_verify_ws_valid)
            ? plan->hint_verify_ws_cached
            : plan->codec->verify_workspace_bytes(shard_bytes);
    const bool ws_valid_fast =
        (req_ws != kWorkspaceOverflow) &&
        !(workspace == nullptr && (req_ws > 0u || workspace_bytes > 0u)) &&
        (workspace == nullptr || (is_aligned64(workspace) && span_valid(workspace, workspace_bytes))) &&
        (workspace_bytes >= req_ws);
    if (!ws_valid_fast) [[unlikely]] {
        const CheetahResult plan_chk = validate_verify_plan_disjoint(
            plan, shard_bytes, original_data, recovery_data, out_valid, workspace, workspace_bytes);
        if (plan_chk != CHEETAH_SUCCESS) {
            return plan_chk;
        }
        PoolLeaseGuard lease(plan->pool_bank());
        return cheetah_core::shard_ec::execute_plan_verify(
            plan->codec.get(), plan->original_count, plan->recovery_count,
            plan->resolved_engine, plan->resolved_isa, shard_bytes,
            original_data, recovery_data, out_valid, workspace, workspace_bytes, lease.ptr);
    }

    const uint32_t K = plan->original_count;
    const uint32_t R = plan->recovery_count;
    ByteSpan orig_arr{};
    ByteSpan rec_arr{};
    const ByteSpan valid_span = make_span(out_valid, 1u);
    if (!original_data || !recovery_data ||
        !ptr_array_span(original_data, K, orig_arr) ||
        !ptr_array_span(recovery_data, R, rec_arr) ||
        spans_overlap(valid_span, orig_arr) ||
        spans_overlap(valid_span, rec_arr) ||
        plan->overlaps_state_fast(valid_span) ||
        plan->overlaps_state_fast(orig_arr) ||
        plan->overlaps_state_fast(rec_arr)) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }

    uintptr_t wlo = 0u;
    uintptr_t whi = 0u;
    if (workspace != nullptr && workspace_bytes > 0u) {
        const ByteSpan ws_span = make_span(workspace, workspace_bytes);
        if (spans_overlap(ws_span, orig_arr) ||
            spans_overlap(ws_span, rec_arr) ||
            spans_overlap(ws_span, valid_span) ||
            plan->overlaps_state_fast(ws_span)) [[unlikely]] {
            return CHEETAH_INVALID_ARGUMENT;
        }
        wlo = ws_span.lo;
        whi = ws_span.lo + ws_span.len;
    }

    const uintptr_t max_lo = std::numeric_limits<uintptr_t>::max() - shard_bytes;
    const uintptr_t vlo = valid_span.lo;
    const uintptr_t vhi = valid_span.lo + 1u;
    const uintptr_t slo = plan->state_lo;
    const uintptr_t shi = plan->state_hi;

    bool bbox_ok = false;
    if (shard_bytes > 0u && K > 0u && R > 0u) [[likely]] {
        auto scan_bbox = [](const void* const* arr, uint32_t n,
                            uintptr_t& out_min_u, uintptr_t& out_max_u) noexcept {
            uintptr_t mn0 = std::numeric_limits<uintptr_t>::max(), mn1 = mn0;
            uintptr_t mx0 = 0u, mx1 = 0u;
            uint32_t i = 0u;
            for (; i + 4u <= n; i += 4u) {
                const uintptr_t u0 = reinterpret_cast<uintptr_t>(arr[i + 0u]) - uintptr_t{1u};
                const uintptr_t u1 = reinterpret_cast<uintptr_t>(arr[i + 1u]) - uintptr_t{1u};
                const uintptr_t u2 = reinterpret_cast<uintptr_t>(arr[i + 2u]) - uintptr_t{1u};
                const uintptr_t u3 = reinterpret_cast<uintptr_t>(arr[i + 3u]) - uintptr_t{1u};
                const uintptr_t mn_a = (u0 < u1) ? u0 : u1;
                const uintptr_t mn_b = (u2 < u3) ? u2 : u3;
                const uintptr_t mx_a = (u0 > u1) ? u0 : u1;
                const uintptr_t mx_b = (u2 > u3) ? u2 : u3;
                if (mn_a < mn0) mn0 = mn_a;
                if (mn_b < mn1) mn1 = mn_b;
                if (mx_a > mx0) mx0 = mx_a;
                if (mx_b > mx1) mx1 = mx_b;
            }
            uintptr_t mn = (mn0 < mn1) ? mn0 : mn1;
            uintptr_t mx = (mx0 > mx1) ? mx0 : mx1;
            for (; i < n; ++i) {
                const uintptr_t u = reinterpret_cast<uintptr_t>(arr[i]) - uintptr_t{1u};
                if (u < mn) mn = u;
                if (u > mx) mx = u;
            }
            out_min_u = mn;
            out_max_u = mx;
        };
        uintptr_t omin_u = 0u, omax_u = 0u, rmin_u = 0u, rmax_u = 0u;
        scan_bbox(original_data, K, omin_u, omax_u);
        scan_bbox(recovery_data, R, rmin_u, rmax_u);
        if (omax_u < max_lo && rmax_u < max_lo) [[likely]] {
            const uintptr_t o_lo = omin_u + uintptr_t{1u};
            const uintptr_t o_hi = omax_u + uintptr_t{1u} + shard_bytes;
            const uintptr_t r_lo = rmin_u + uintptr_t{1u};
            const uintptr_t r_hi = rmax_u + uintptr_t{1u} + shard_bytes;
            const bool o_clear =
                !(o_lo < vhi && vlo < o_hi) &&
                !(whi != 0u && o_lo < whi && wlo < o_hi) &&
                !(o_lo < shi && slo < o_hi);
            const bool r_clear =
                !(r_lo < vhi && vlo < r_hi) &&
                !(whi != 0u && r_lo < whi && wlo < r_hi) &&
                !(r_lo < shi && slo < r_hi);
            bbox_ok = (o_clear && r_clear);
        }
    }

    if (!bbox_ok) [[unlikely]] {
    if (whi == 0u) {
        for (uint32_t j = 0u; j < K; ++j) {
            const void* p = original_data[j];
            if (!p) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            const uintptr_t a = reinterpret_cast<uintptr_t>(p);
            if (a > max_lo) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            const uintptr_t b = a + shard_bytes;
            if (a < vhi && vlo < b) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            if (a < shi && slo < b) [[unlikely]] {
                if (plan->overlaps_state_slow(ByteSpan{a, shard_bytes})) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            const void* p = recovery_data[r];
            if (!p) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            const uintptr_t a = reinterpret_cast<uintptr_t>(p);
            if (a > max_lo) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            const uintptr_t b = a + shard_bytes;
            if (a < vhi && vlo < b) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            if (a < shi && slo < b) [[unlikely]] {
                if (plan->overlaps_state_slow(ByteSpan{a, shard_bytes})) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
    } else {
        for (uint32_t j = 0u; j < K; ++j) {
            const void* p = original_data[j];
            if (!p) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            const uintptr_t a = reinterpret_cast<uintptr_t>(p);
            if (a > max_lo) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            const uintptr_t b = a + shard_bytes;
            if ((a < vhi && vlo < b) || (a < whi && wlo < b)) [[unlikely]] {
                return CHEETAH_INVALID_ARGUMENT;
            }
            if (a < shi && slo < b) [[unlikely]] {
                if (plan->overlaps_state_slow(ByteSpan{a, shard_bytes})) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            const void* p = recovery_data[r];
            if (!p) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            const uintptr_t a = reinterpret_cast<uintptr_t>(p);
            if (a > max_lo) [[unlikely]] return CHEETAH_INVALID_ARGUMENT;
            const uintptr_t b = a + shard_bytes;
            if ((a < vhi && vlo < b) || (a < whi && wlo < b)) [[unlikely]] {
                return CHEETAH_INVALID_ARGUMENT;
            }
            if (a < shi && slo < b) [[unlikely]] {
                if (plan->overlaps_state_slow(ByteSpan{a, shard_bytes})) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
    }
    }

    NonOwningWorkspaceView ws_view(static_cast<uint8_t*>(workspace), workspace_bytes);
    bool match = false;
    CodecStatus st = CodecStatus::Ok;
    const CheetahThreadPool* bank = plan->pool_bank();
    if (!bank) [[likely]] {
        st = plan->codec->verify_fused(
            original_data, recovery_data, shard_bytes, ws_view.ws, match, nullptr,
            /*prevalidated=*/true);
    } else {
        PoolLeaseGuard lease(bank);
        st = plan->codec->verify_fused(
            original_data, recovery_data, shard_bytes, ws_view.ws, match, lease.ptr,
            /*prevalidated=*/true);
    }
    if (st != CodecStatus::Ok) [[unlikely]] {
        return map_codec_status(st);
    }
    *out_valid = match ? uint8_t{1u} : uint8_t{0u};
    return CHEETAH_SUCCESS;
}

CHEETAH_ALIGN64_FN
CHEETAH_EXPORT CheetahResult cheetah_plan_locate(const CheetahPlan* plan,
                                                 size_t shard_bytes,
                                                 const void* const* shards,
                                                 const uint8_t* erased,
                                                 CheetahErrorReport* out_report,
                                                 void* workspace,
                                                 size_t workspace_bytes) {
    if (!plan) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    void* const* shards_mut = const_cast<void* const*>(shards);
    const CheetahResult plan_chk = validate_correct_plan_disjoint(
        plan, shard_bytes, shards_mut, erased, /*locate_only=*/true, 0u,
        out_report, workspace, workspace_bytes);
    if (plan_chk != CHEETAH_SUCCESS) {
        return plan_chk;
    }
    PoolLeaseGuard lease(plan->pool_bank());
    return cheetah_core::shard_ec::execute_plan_correct(
        plan->codec.get(), plan->original_count, plan->recovery_count,
        plan->resolved_engine, plan->resolved_isa, shard_bytes,
        shards_mut, erased, /*locate_only=*/true, 0u,
        out_report, workspace, workspace_bytes, lease.ptr);
}

CHEETAH_ALIGN64_FN
CHEETAH_EXPORT CheetahResult cheetah_plan_correct(const CheetahPlan* plan,
                                                  size_t shard_bytes,
                                                  void* const* shards,
                                                  const uint8_t* erased,
                                                  uint32_t correct_flags,
                                                  CheetahErrorReport* out_report,
                                                  void* workspace,
                                                  size_t workspace_bytes) {
    if (!plan) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const CheetahResult plan_chk = validate_correct_plan_disjoint(
        plan, shard_bytes, shards, erased, /*locate_only=*/false, correct_flags,
        out_report, workspace, workspace_bytes);
    if (plan_chk != CHEETAH_SUCCESS) {
        return plan_chk;
    }
    PoolLeaseGuard lease(plan->pool_bank());
    return cheetah_core::shard_ec::execute_plan_correct(
        plan->codec.get(), plan->original_count, plan->recovery_count,
        plan->resolved_engine, plan->resolved_isa, shard_bytes,
        shards, erased, /*locate_only=*/false, correct_flags,
        out_report, workspace, workspace_bytes, lease.ptr);
}

CHEETAH_ALIGN64_FN
CHEETAH_EXPORT CheetahResult cheetah_plan_update_parity(const CheetahPlan* plan,
                                                        size_t shard_bytes,
                                                        const CheetahParityUpdate* updates,
                                                        uint32_t num_updates,
                                                        void* const* recovery_data,
                                                        void* workspace,
                                                        size_t workspace_bytes) {
    if (!plan) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (num_updates == 1u) {
        return cheetah_plan_update_parity_delta(
            plan, shard_bytes, updates, recovery_data, workspace, workspace_bytes);
    }
    return cheetah_plan_update_parity_batch(
        plan, shard_bytes, updates, num_updates, recovery_data, workspace, workspace_bytes);
}

}  // extern "C"

namespace cheetah_internal::scrub {

bool scrub_inspect_plan(const CheetahPlan* plan, PlanScrubView& out) noexcept {
    if (!plan) return false;
    out.K = plan->original_count;
    out.R = plan->recovery_count;
    out.N = plan->total_count;
    out.num_threads = plan->num_threads;
    out.granularity = plan->granularity;
    out.verify_supported = plan->verify_supported;
    out.resolved_engine = plan->resolved_engine;
    out.resolved_isa = plan->resolved_isa;
    out.codec = plan->codec.get();
    return true;
}

bool scrub_plan_overlaps(const CheetahPlan* plan, cheetah_core::overlap::ByteSpan span) noexcept {
    return plan ? plan->overlaps_state_fast(span) : false;
}

cheetah_core::CodecStatus scrub_decode_block(const cheetah_core::IErasureCodec* codec,
                                             uint8_t* const* dec_ptrs,
                                             const uint8_t* mask,
                                             size_t block_bytes,
                                             uint8_t* op_ws,
                                             size_t decode_ws_bytes,
                                             cheetah_core::PinnedThreadPool* pool) noexcept {
    NonOwningWorkspaceView cws(op_ws, decode_ws_bytes);
    return codec->decode(
        dec_ptrs, mask, block_bytes, cws.ws, pool, cheetah_core::DecodeMode::RecoverAllErased);
}

ScrubPoolLease::ScrubPoolLease(const CheetahPlan* plan) noexcept {
    PoolLeaseGuard g(plan ? plan->pool_bank() : nullptr);
    leased_slot = g.leased;
    ptr = g.ptr;
    g.leased = nullptr;
}

ScrubPoolLease::~ScrubPoolLease() noexcept {
    if (leased_slot) {
        static_cast<PoolLeaseNode*>(leased_slot)->in_use.store(false, std::memory_order_release);
    }
}

}  // namespace cheetah_internal::scrub
