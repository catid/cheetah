/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Cheetah-RS C API Implementation:
      - Architecture-agnostic Reed-Solomon engines with runtime CPU ISA dispatch
        (x86 AVX2+GFNI, x86 AVX2, x86 SSSE3, ARM NEON, portable Scalar C++20)
      - Zero-allocation reusable CheetahPlan execution
      - Thread-safe concurrent calls on const CheetahPlan*
      - Thread-safe LRU plan cache for one-shot cheetah_encode / cheetah_decode
*/

#include "cheetah.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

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
bool is_initialized_ok() noexcept;
bool isa_is_available(CheetahCpuIsa isa) noexcept;
CheetahCpuIsa resolve_isa(CheetahCpuIsa requested) noexcept;
}  // namespace cheetah_internal

namespace {

using namespace cheetah_core;

inline bool is_aligned64(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t(63u)) == 0u;
}

// Unified checked staging prefix large enough for BOTH:
//   - encode: align64(K * sizeof(const uint8_t*)) + align64(R * sizeof(uint8_t*))
//   - decode: align64(N * sizeof(uint8_t*)) + align64(N * sizeof(uint8_t))
inline bool checked_staging_prefix_bytes(uint32_t K, uint32_t R, size_t& out) noexcept {
    const size_t N = static_cast<size_t>(K) + static_cast<size_t>(R);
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

inline uint32_t next_pow2_u32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < v && p < (1u << 31u)) p <<= 1u;
    return p;
}

constinit std::atomic<const HardwareTopology*> g_cached_online_topo{nullptr};

const HardwareTopology& cached_online_topology() {
    // Lock-free .bss singleton of UNFILTERED online hardware topology (BUG-04 + CH-P1-03):
    // ZERO .init_array, ZERO __cxa_guard_acquire (fork-safe if a sibling thread is mid-discovery),
    // avoids static-teardown UAF, and keeps cached topology independent of initial caller affinity.
    if (const auto* existing = g_cached_online_topo.load(std::memory_order_acquire)) {
        return *existing;
    }
    auto* fresh = new HardwareTopology(discover_online_topology());
    const HardwareTopology* expected = nullptr;
    if (g_cached_online_topo.compare_exchange_strong(expected, fresh,
                                                     std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
        return *fresh;
    }
    delete fresh;
    return *expected;
}

// Non-owning RAII view over caller-supplied workspace bytes.
// Clears ws.storage.ptr BEFORE CodecWorkspace's AlignedBuffer destructor runs,
// guaranteeing caller memory is NEVER freed or unmapped even on exceptions.
struct NonOwningWorkspaceView {
    CodecWorkspace ws{};

    NonOwningWorkspaceView(uint8_t* ptr, size_t bytes) noexcept {
        ws.storage.ptr = ptr;
        ws.storage.size = bytes;
        ws.storage.capacity = bytes;
        ws.storage.raw_mapping = nullptr;
        ws.storage.raw_mapping_bytes = 0u;
        ws.storage.mmap_backed = false;
        ws.storage.hugepage_advised = false;
    }

    ~NonOwningWorkspaceView() noexcept {
        ws.storage.ptr = nullptr;
        ws.storage.size = 0u;
        ws.storage.capacity = 0u;
    }

    NonOwningWorkspaceView(const NonOwningWorkspaceView&) = delete;
    NonOwningWorkspaceView& operator=(const NonOwningWorkspaceView&) = delete;
};

inline bool is_native_cheetah_family(CodecFamily f) noexcept {
    switch (f) {
        case CodecFamily::Regime0_AffineGFNI:
        case CodecFamily::Regime1_LCH_GF256:
        case CodecFamily::Regime2B_TowerLCH:
            return true;
        default:
            return false;
    }
}

inline CheetahEngine family_to_engine(CodecFamily f) noexcept {
    switch (f) {
        case CodecFamily::Regime0_AffineGFNI:
            return CHEETAH_ENGINE_DIRECT;
        case CodecFamily::Regime1_LCH_GF256:
            return CHEETAH_ENGINE_GF256_LCH;
        case CodecFamily::Regime2B_TowerLCH:
            return CHEETAH_ENGINE_TOWER_LCH;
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

// Silicon-tuned optimal selection strictly over Cheetah's native zero-dependency families.
CHEETAH_NOINLINE_NOVEC
dispatch::DispatchSelection select_native_dispatch(uint32_t N,
                                                   uint32_t K,
                                                   size_t shard_bytes,
                                                   uint32_t max_threads,
                                                   uint32_t physical_cores = 64u) noexcept {
    const uint32_t tcap = (max_threads == 0u) ? 1u : max_threads;
    const uint32_t phys_cap = (physical_cores == 0u) ? 1u : physical_cores;
    auto finalize_threads = [&](dispatch::DispatchSelection& sel) noexcept {
        if (sel.schedule.num_threads > tcap) {
            sel.schedule.num_threads = tcap;
            sel.schedule.use_smt = (tcap > phys_cap);
            if (tcap <= phys_cap &&
                (sel.pinning_policy == PinningPolicy::SmtPackedByCcd ||
                 sel.pinning_policy == PinningPolicy::SmtSpreadAcrossCcds)) {
                sel.pinning_policy = PinningPolicy::PhysicalSpreadAcrossCcds;
            }
        }
        if (sel.schedule.num_threads <= 1u) {
            sel.schedule.num_threads = 1u;
            sel.schedule.parallel_strategy = ParallelStrategy::SingleThread;
            sel.schedule.use_smt = false;
            sel.pinning_policy = PinningPolicy::PhysicalPackedByCcd;
        }
    };

    // 1. Exact native match in kOptimalDispatchTable.
    const dispatch::OptimalDispatchEntry* exact = nullptr;
    for (const auto& e : dispatch::kOptimalDispatchTable) {
        if (!is_native_cheetah_family(e.family)) continue;
        if (e.N != N || e.K != K || static_cast<size_t>(e.shard_bytes) != shard_bytes) continue;
        if (tcap <= 1u) {
            if (e.schedule.num_threads > 1u) continue;
        } else if (!e.is_overall_best) {
            continue;
        }
        if (!exact || e.combined_score > exact->combined_score) {
            exact = &e;
        }
    }
    if (exact) {
        dispatch::DispatchSelection sel{
            .schedule = exact->schedule,
            .pinning_policy = exact->pinning_policy,
            .variant_tag = exact->variant_tag,
            .basis_rank = exact->basis_rank,
            .exact_match = true
        };
        finalize_threads(sel);
        return sel;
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
                if (e.schedule.num_threads > 1u) continue;
            } else if (pass == 0 && !e.is_overall_best) {
                continue;
            }
            if (!dispatch::detail::is_entry_domain_valid(e, N, K)) continue;
            const double e_log_n = dispatch::detail::approx_log2(static_cast<double>(e.N));
            const double e_log_m = dispatch::detail::approx_log2(static_cast<double>(e.M) + 1.0);
            const double e_rate = static_cast<double>(e.K) / static_cast<double>(e.N);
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
        return dispatch::detail::analytic_fallback(N, K, shard_bytes, tcap);
    }

    dispatch::DispatchSelection sel{
        .schedule = best->schedule,
        .pinning_policy = best->pinning_policy,
        .variant_tag = best->variant_tag,
        .basis_rank = best->basis_rank,
        .exact_match = false
    };
    sel.schedule.N = N;
    sel.schedule.K = K;
    sel.schedule.M = M;
    if (sel.schedule.family == CodecFamily::Regime0_AffineGFNI) {
        sel.schedule.symbol_bits = (N <= 256u) ? uint8_t{8} : uint8_t{16};
    } else {
        uint8_t log2_n = 0u;
        uint32_t p = 1u;
        while (p < N && log2_n < 16u) { p <<= 1u; ++log2_n; }
        const StageRadix r0 = (best->schedule.num_stages > 0u)
                                  ? best->schedule.stage_radices[0]
                                  : StageRadix::Radix4_Cantor;
        sel.schedule.num_stages = log2_n;
        for (uint8_t s = 0; s < log2_n; ++s) sel.schedule.stage_radices[s] = r0;
    }
    sel.schedule.chunk_bytes = dispatch::detail::clamp_chunk_64(sel.schedule.chunk_bytes, shard_bytes);
    finalize_threads(sel);
    return sel;
}

inline CheetahResult validate_options(const CheetahOptions* opts, CheetahOptions& out) noexcept {
    if (!opts) {
        out = cheetah_options_default();
        return CHEETAH_SUCCESS;
    }
    if (opts->struct_size != sizeof(CheetahOptions)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (opts->flags != 0u) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    using EngInt = std::underlying_type_t<CheetahEngine>;
    using IsaInt = std::underlying_type_t<CheetahCpuIsa>;
    EngInt raw_engine = 0;
    IsaInt raw_isa = 0;
    std::memcpy(&raw_engine, &opts->engine, sizeof(raw_engine));
    std::memcpy(&raw_isa, &opts->cpu_isa, sizeof(raw_isa));
    if (raw_engine < static_cast<EngInt>(CHEETAH_ENGINE_AUTO) ||
        raw_engine > static_cast<EngInt>(CHEETAH_ENGINE_TOWER_LCH)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (raw_isa < static_cast<IsaInt>(CHEETAH_ISA_AUTO) ||
        raw_isa > static_cast<IsaInt>(CHEETAH_ISA_AVX512)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    out.struct_size = opts->struct_size;
    out.engine = static_cast<CheetahEngine>(raw_engine);
    out.num_threads = opts->num_threads;
    out.flags = opts->flags;
    out.cpu_isa = static_cast<CheetahCpuIsa>(raw_isa);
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
        return (R <= 2u) ? CHEETAH_ENGINE_DIRECT : CHEETAH_ENGINE_TOWER_LCH;
    }
    return CHEETAH_ENGINE_TOWER_LCH;
}

// Legacy Direct active worker formula (HEAD baseline: >= 128 KiB/thread of data
// bytes K * S, single-CCD capped when K * S < 2 MiB) used to preserve +0 B workspace
// on PortableDirectGF256 / PortableDirectGF65536 under AUTO scheduling.
inline uint32_t compute_legacy_direct_active_threads(uint32_t K,
                                                     size_t shard_bytes,
                                                     uint32_t max_threads,
                                                     uint32_t cores_per_ccd) noexcept {
    if (max_threads <= 1u) return 1u;
    const size_t k_sz = std::max<size_t>(size_t{1u}, static_cast<size_t>(K));
    const size_t total_data_bytes =
        (shard_bytes > std::numeric_limits<size_t>::max() / k_sz)
            ? std::numeric_limits<size_t>::max()
            : k_sz * shard_bytes;
    size_t max_useful = std::max<size_t>(size_t{1u}, total_data_bytes / (size_t{128u} * 1024u));
    if (total_data_bytes < (size_t{2u} * 1024u * 1024u) && cores_per_ccd > 0u &&
        max_useful > static_cast<size_t>(cores_per_ccd)) {
        max_useful = static_cast<size_t>(cores_per_ccd);
    }
    return static_cast<uint32_t>(
        std::min<size_t>(static_cast<size_t>(max_threads), max_useful));
}

// Compute active Direct worker count strictly in size_t (>= 64 KiB/thread of total
// stripe bytes (K + M) * S, single-CCD capped only when total_stripe_bytes < 768 KiB).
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

// Compute occupancy-aware Regime1 active worker count strictly in size_t.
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
    // Allow 64 B/thread for S <= 4 KiB and 1024 B/thread for S > 4 KiB with >= 8 KiB
    // of total stripe work per thread; stay CCD-local on L3-warm stripes (<= 2 MiB,
    // covering all S <= 4 KiB Regime1 geometries where cross-CCD wakeup/coherence exceeds
    // 1-CCD compute time) while unlocking all physical cores on > 2 MiB cold-DRAM stripes.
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

}  // namespace

// ============================================================================
// CheetahPlan Internal Representation
// ============================================================================

struct CheetahPlan {
    uint32_t original_count = 0u;
    uint32_t recovery_count = 0u;
    uint32_t total_count = 0u;
    uint32_t num_threads = 1u;
    uint8_t granularity = 1u;
    size_t staging_prefix_bytes = 0u;
    CheetahEngine resolved_engine = CHEETAH_ENGINE_DIRECT;
    CheetahCpuIsa resolved_isa = CHEETAH_ISA_SCALAR;
    std::unique_ptr<IErasureCodec> codec;          // nullptr only when recovery_count == 0
    std::vector<uint8_t> update_col_cache;         // Immutable plan-cached column table (Track 2)
    mutable std::mutex pool_mutex;                 // Guards pool across concurrent calls on const plan
    std::unique_ptr<PinnedThreadPool> pool;        // nullptr when num_threads == 1

    // Fork-safe pool accessor: in a forked child process, worker threads vanished and pool_mutex
    // could have been held by a vanished sibling thread at fork(). Returning nullptr executes
    // statelessly 1T on the caller's workspace without touching pool or pool_mutex.
    PinnedThreadPool* active_pool() const noexcept {
        if (!pool || pool->is_forked_child()) {
            return nullptr;
        }
        return pool.get();
    }
};

namespace {

CheetahResult build_plan_internal(uint32_t K,
                                  uint32_t R,
                                  size_t hint_buffer_bytes,
                                  const CheetahOptions& opts,
                                  std::unique_ptr<CheetahPlan>& out_plan,
                                  bool create_pool = true) {
    const uint32_t N = K + R;

    // Resolve and validate requested CPU ISA before constructing anything.
    const CheetahCpuIsa eff_isa = cheetah_internal::resolve_isa(opts.cpu_isa);
#if !defined(CHEETAH_HAS_AVX512_PORTABLE)
    if (eff_isa == CHEETAH_ISA_AVX512) {
        return CHEETAH_PLATFORM_UNSUPPORTED;
    }
#endif
    if (!cheetah_internal::isa_is_available(eff_isa)) {
        return CHEETAH_PLATFORM_UNSUPPORTED;
    }

    // Validate engine domain before constructing anything.
    if (opts.engine == CHEETAH_ENGINE_GF256_LCH && N > 256u) {
        return CHEETAH_UNSUPPORTED;
    }
    if (opts.engine == CHEETAH_ENGINE_DIRECT && N > 65536u) {
        return CHEETAH_UNSUPPORTED;
    }

    auto plan = std::make_unique<CheetahPlan>();
    plan->original_count = K;
    plan->recovery_count = R;
    plan->total_count = N;
    plan->resolved_isa = eff_isa;
    if (!checked_staging_prefix_bytes(K, R, plan->staging_prefix_bytes)) {
        return CHEETAH_INVALID_SIZE;
    }

    // Fastpath: recovery_count == 0 requires no parity engine or thread pool.
    if (R == 0u) {
        plan->num_threads = 1u;
        plan->granularity = 1u;
        if (opts.engine == CHEETAH_ENGINE_AUTO) {
            plan->resolved_engine = (N <= 256u) ? CHEETAH_ENGINE_DIRECT : CHEETAH_ENGINE_TOWER_LCH;
        } else {
            plan->resolved_engine = opts.engine;
        }
        out_plan = std::move(plan);
        return CHEETAH_SUCCESS;
    }

    const HardwareTopology topo = filter_topology_by_affinity(cached_online_topology());
    const uint32_t hw_cpus = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.num_logical_cpus));
    const uint32_t legacy_cores_per_ccd =
        topo.ccds.empty()
            ? static_cast<uint32_t>(std::max(1, topo.num_physical_cores))
            : static_cast<uint32_t>(std::max<size_t>(1u, topo.ccds[0].physical_core_indices.size()));
    uint32_t cores_per_ccd = static_cast<uint32_t>(std::max(1, topo.num_physical_cores));
    if (!topo.ccds.empty()) {
        size_t best_ccd_cores = 1u;
        for (const auto& ccd : topo.ccds) {
            best_ccd_cores = std::max(best_ccd_cores, ccd.physical_core_indices.size());
        }
        cores_per_ccd = static_cast<uint32_t>(best_ccd_cores);
    }

    // Resolve canonical wire engine strictly as a pure function of (K, R, opts.engine).
    // Wire format NEVER depends on hint_buffer_bytes, num_threads, hw_cpus, or cpu_isa.
    const CheetahEngine canonical_engine =
        (opts.engine == CHEETAH_ENGINE_AUTO) ? resolve_canonical_auto_engine(K, R) : opts.engine;
    const auto static_engine_gran = [](uint32_t k_in, uint32_t r_in, CheetahEngine eng) noexcept -> uint8_t {
        if (r_in == 0u) return 1u;
        const uint64_t n_tot = static_cast<uint64_t>(k_in) + static_cast<uint64_t>(r_in);
        if (eng == CHEETAH_ENGINE_GF256_LCH) return 1u;
        if (eng == CHEETAH_ENGINE_DIRECT) return (n_tot <= 256u) ? 1u : 2u;
        return (n_tot <= 65536u) ? 2u : 4u;
    };
    const uint8_t pre_gran = static_engine_gran(K, R, canonical_engine);
    if (hint_buffer_bytes != 0u &&
        (hint_buffer_bytes % static_cast<size_t>(pre_gran)) != 0u) {
        return CHEETAH_INVALID_SIZE;
    }
    const size_t safe_hint_raw = (hint_buffer_bytes == 0u) ? size_t{4096u} : hint_buffer_bytes;
    const size_t safe_hint =
        (safe_hint_raw <= (std::numeric_limits<size_t>::max() - size_t{63u}))
            ? std::max<size_t>(size_t{64u}, (safe_hint_raw + size_t{63u}) & ~size_t{63u})
            : (safe_hint_raw & ~size_t{63u});

    ScheduleConfig sc{};
    PinningPolicy pinning = PinningPolicy::PhysicalPackedByCcd;
    bool has_legacy_direct_cap = false;
    uint32_t leg_direct_threads = 1u;

    if (N > 65536u) {
        // Large-N (65,537 .. 16,777,216) short-circuit:
        // PhiLCH32 up to 16,777,216 (preserving 4M wire parity for N <= 4,194,304).
        const uint32_t eff_threads =
            (opts.num_threads == 0u)
                ? std::min<uint32_t>(hw_cpus, 64u)
                : std::min<uint32_t>(opts.num_threads, hw_cpus);
        const uint32_t cb128 = (safe_hint <= 128u)
                                   ? 128u
                                   : static_cast<uint32_t>(
                                         std::min<size_t>(size_t{4096u}, safe_hint & ~size_t(127u)));
        pinning = (eff_threads > static_cast<uint32_t>(topo.num_physical_cores))
                      ? PinningPolicy::SmtPackedByCcd
                      : PinningPolicy::PhysicalSpreadAcrossCcds;

        if (canonical_engine == CHEETAH_ENGINE_TOWER_LCH) {
            sc = make_regime2b32_config(N, K, eff_threads, cb128);
            sc.use_smt = (eff_threads > static_cast<uint32_t>(topo.num_physical_cores));
        } else {
            return CHEETAH_UNSUPPORTED;
        }
    } else {
        // Wire-neutral execution schedule selection (NEVER alters canonical wire descriptor!).
        uint32_t eff_threads = 1u;
        ParallelStrategy strat = ParallelStrategy::SingleThread;
        uint32_t cb = dispatch::detail::clamp_chunk_64(4096u, safe_hint);

        if (opts.num_threads == 0u) {
            const uint32_t phys_cores =
                static_cast<uint32_t>(std::max(1, topo.num_physical_cores));
            const dispatch::DispatchSelection hint_sel =
                select_native_dispatch(N, K, safe_hint, hw_cpus, phys_cores);
            eff_threads = std::max<uint32_t>(
                1u, std::min<uint32_t>(hint_sel.schedule.num_threads, hw_cpus));
            strat = (eff_threads <= 1u) ? ParallelStrategy::SingleThread
                                        : hint_sel.schedule.parallel_strategy;
            if (eff_threads > 1u && strat == ParallelStrategy::SingleThread) {
                strat = ParallelStrategy::ShardChunkParallel;
            }
            cb = dispatch::detail::clamp_chunk_64(hint_sel.schedule.chunk_bytes, safe_hint);
            pinning = hint_sel.pinning_policy;
        } else {
            eff_threads = std::min<uint32_t>(opts.num_threads, hw_cpus);
            strat = (eff_threads <= 1u) ? ParallelStrategy::SingleThread
                                        : ParallelStrategy::ShardChunkParallel;
            pinning = (eff_threads > static_cast<uint32_t>(topo.num_physical_cores))
                          ? PinningPolicy::SmtPackedByCcd
                          : PinningPolicy::PhysicalSpreadAcrossCcds;
        }

        // Snapshot of the topology-normalized legacy Regime1 schedule (C-2a +0 B WS clamp).
        bool has_legacy_r1 = false;
        uint32_t leg_r1_threads = 1u;
        uint32_t leg_r1_cb = 4096u;
        uint32_t leg_r1_l2 = 0u;
        uint32_t leg_r1_l3 = 0u;
        bool leg_r1_use_smt = false;
        ParallelStrategy leg_r1_strat = ParallelStrategy::SingleThread;

        // Small-N Direct thread sizing (>= 64 KiB/thread of total stripe bytes (K + R) * S):
        // - For total_hint_bytes < 768 KiB (L3-resident), pack onto 1 CCD.
        // - For total_hint_bytes >= 768 KiB, spread physical cores across CCDs.
        // - For explicit opts.num_threads > 0, keep the requested pool size (preserving O(1)-in-S
        //   workspace_bytes and plan reuse across larger S).
        if (canonical_engine == CHEETAH_ENGINE_DIRECT) {
            const size_t n_sz =
                std::max<size_t>(size_t{1u}, static_cast<size_t>(K) + static_cast<size_t>(R));
            const size_t total_hint_bytes =
                (safe_hint > std::numeric_limits<size_t>::max() / n_sz)
                    ? std::numeric_limits<size_t>::max()
                    : n_sz * safe_hint;
            if (opts.num_threads == 0u) {
                const uint32_t phys_cap = std::min<uint32_t>(
                    hw_cpus, static_cast<uint32_t>(std::max(1, topo.num_physical_cores)));
                // Capture topology-normalized legacy Direct thread count (+0 B WS on Portable Direct).
                const size_t k_sz = std::max<size_t>(size_t{1u}, static_cast<size_t>(K));
                const size_t leg_data_bytes =
                    (safe_hint > std::numeric_limits<size_t>::max() / k_sz)
                        ? std::numeric_limits<size_t>::max()
                        : k_sz * safe_hint;
                uint32_t lt = compute_legacy_direct_active_threads(
                    K, safe_hint, phys_cap, legacy_cores_per_ccd);
                PinningPolicy lpin = PinningPolicy::PhysicalPackedByCcd;
                if (lt <= 1u) {
                    lpin = PinningPolicy::PhysicalPackedByCcd;
                } else if (lt > static_cast<uint32_t>(topo.num_physical_cores)) {
                    lpin = PinningPolicy::SmtPackedByCcd;
                } else if (leg_data_bytes < (size_t{2u} * 1024u * 1024u)) {
                    lpin = PinningPolicy::PhysicalPackedByCcd;
                } else {
                    lpin = PinningPolicy::PhysicalSpreadAcrossCcds;
                }
                lt = std::max<uint32_t>(1u, std::min<uint32_t>(lt, hw_cpus));
                if (lt > 1u) {
                    const std::vector<int> lcpus = topo.select_cpus(static_cast<int>(lt), lpin);
                    lt = std::max<uint32_t>(1u, static_cast<uint32_t>(lcpus.size()));
                }
                has_legacy_direct_cap = true;
                leg_direct_threads = lt;

                eff_threads =
                    compute_direct_active_threads(K, R, safe_hint, phys_cap, cores_per_ccd);
                strat = (eff_threads <= 1u) ? ParallelStrategy::SingleThread
                                            : ParallelStrategy::ShardChunkParallel;
                cb = dispatch::detail::clamp_chunk_64(4096u, safe_hint);
            }
            if (eff_threads <= 1u) {
                strat = ParallelStrategy::SingleThread;
                pinning = PinningPolicy::PhysicalPackedByCcd;
            } else if (eff_threads > static_cast<uint32_t>(topo.num_physical_cores)) {
                pinning = PinningPolicy::SmtPackedByCcd;
            } else if (total_hint_bytes < (size_t{768u} * 1024u)) {
                pinning = PinningPolicy::PhysicalCallerCcdFirst;
            } else {
                pinning = PinningPolicy::PhysicalSpreadAcrossCcds;
            }
        } else if (canonical_engine == CHEETAH_ENGINE_GF256_LCH && opts.num_threads == 0u) {
            // Capture the exact topology-normalized legacy schedule BEFORE applying
            // occupancy-aware Regime1 overrides so Regime1GF256LCH & PortableLCHGF256
            // enforce `new_ws(S') <= legacy_ws(S')` (+0 B WS) across every shard size S'.
            uint32_t lt = std::max<uint32_t>(1u, std::min<uint32_t>(eff_threads, hw_cpus));
            ParallelStrategy ls = strat;
            bool lsmt = (lt > static_cast<uint32_t>(topo.num_physical_cores));
            const std::vector<int> lcpus =
                (lt > 1u) ? topo.select_cpus(static_cast<int>(lt), pinning)
                          : std::vector<int>{};
            if (lt > 1u) {
                lt = std::max<uint32_t>(1u, static_cast<uint32_t>(lcpus.size()));
            }
            if (lt <= 1u) {
                ls = ParallelStrategy::SingleThread;
                lsmt = false;
            }
            const uint32_t lcb = dispatch::detail::clamp_chunk_64(cb, safe_hint);
            has_legacy_r1 = true;
            leg_r1_threads = lt;
            leg_r1_cb = lcb;
            leg_r1_l2 = 0u;
            leg_r1_l3 = 0u;
            leg_r1_use_smt = lsmt;
            leg_r1_strat = ls;

            const uint32_t phys_cap = std::min<uint32_t>(
                hw_cpus, static_cast<uint32_t>(std::max(1, topo.num_physical_cores)));
            eff_threads = compute_regime1_active_threads(
                N, safe_hint, hw_cpus, phys_cap, cores_per_ccd);
            cb = dispatch::detail::clamp_chunk_64(4096u, safe_hint);
            const size_t r1_total_hint =
                (safe_hint > std::numeric_limits<size_t>::max() / std::max<size_t>(size_t{1u}, N))
                    ? std::numeric_limits<size_t>::max()
                    : static_cast<size_t>(N) * safe_hint;
            if (eff_threads <= 1u) {
                strat = ParallelStrategy::SingleThread;
                pinning = PinningPolicy::PhysicalPackedByCcd;
            } else {
                strat = ParallelStrategy::ShardChunkParallel;
                pinning = (eff_threads <= cores_per_ccd || r1_total_hint <= (size_t{2u} * 1024u * 1024u))
                              ? PinningPolicy::PhysicalCallerCcdFirst
                              : PinningPolicy::PhysicalSpreadAcrossCcds;
            }
        } else if (canonical_engine == CHEETAH_ENGINE_GF256_LCH && eff_threads > 1u &&
                   eff_threads <= static_cast<uint32_t>(topo.num_physical_cores)) {
            // Even when opts.num_threads > 0, keep explicitly L3-warm Regime1 stripes
            // (<= 2 MiB), <= 1-CCD pools, or full-machine pools (e.g. T=63/64) caller-CCD-local,
            // without forcing multi-CCD spread pools (e.g. T=16, hint=0) onto 2 packed CCDs.
            const uint32_t phys_cores = static_cast<uint32_t>(std::max(1, topo.num_physical_cores));
            const bool explicit_l3_warm_hint =
                (hint_buffer_bytes > 0u) &&
                (safe_hint <= ((size_t{2u} << 20u) / std::max<uint32_t>(1u, N)));
            const bool fills_all_ccds =
                (phys_cores <= cores_per_ccd) || (eff_threads > phys_cores - cores_per_ccd);
            if (eff_threads <= cores_per_ccd || explicit_l3_warm_hint || fills_all_ccds) {
                pinning = PinningPolicy::PhysicalCallerCcdFirst;
            }
        }

        // Freeze the complete canonical wire descriptor strictly from (K, R, canonical_engine).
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
                if (has_legacy_r1) {
                    sc.has_legacy_schedule = true;
                    sc.legacy_num_threads = leg_r1_threads;
                    sc.legacy_chunk_bytes = leg_r1_cb;
                    sc.legacy_l2_tile_shards = leg_r1_l2;
                    sc.legacy_l3_tile_shards = leg_r1_l3;
                    sc.legacy_use_smt = leg_r1_use_smt;
                    sc.legacy_strategy = leg_r1_strat;
                }
                break;

            case CHEETAH_ENGINE_TOWER_LCH:
                sc = make_portable_r2b_config(
                    N, K, kDefaultTowerAlpha, true, StageRadix::Radix8, strat, eff_threads, cb);
                sc.use_smt = (eff_threads > static_cast<uint32_t>(topo.num_physical_cores));
                break;

            default:
                return CHEETAH_INVALID_ARGUMENT;
        }
    }

    // Normalize invariants before instantiation (identical across all CPU ISAs).
    sc.N = N;
    sc.K = K;
    sc.M = R;
    sc.num_threads = std::max<uint32_t>(1u, std::min<uint32_t>(sc.num_threads, hw_cpus));
    if (create_pool && pinning == PinningPolicy::PhysicalPackedByCcd && sc.num_threads > 1u) {
        pinning = PinningPolicy::PhysicalCallerCcdFirst;
    }
    const std::vector<int> selected_cpus =
        (sc.num_threads > 1u) ? topo.select_cpus(static_cast<int>(sc.num_threads), pinning)
                              : std::vector<int>{};
    if (sc.num_threads > 1u) {
        sc.num_threads = std::max<uint32_t>(1u, static_cast<uint32_t>(selected_cpus.size()));
    }
    if (sc.num_threads <= 1u) {
        sc.parallel_strategy = ParallelStrategy::SingleThread;
        sc.use_smt = false;
        pinning = PinningPolicy::PhysicalPackedByCcd;
    }
    sc.chunk_bytes = dispatch::detail::clamp_chunk_64(sc.chunk_bytes, safe_hint);
    if (sc.family == CodecFamily::Regime0_AffineGFNI) {
        sc.symbol_bits = (N <= 256u) ? uint8_t{8} : uint8_t{16};
        if (N > 256u && !gf65536_is_valid_alpha(sc.basis.tower_alpha)) {
            sc.basis.tower_alpha = kDefaultTowerAlpha;
        }
    }

    try {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        const bool is_avx2_gfni = (eff_isa == CHEETAH_ISA_AVX2_GFNI);
# if defined(CHEETAH_HAS_AVX512_GFNI)
        const bool is_avx512_gfni = (eff_isa == CHEETAH_ISA_AVX512_GFNI);
# else
        const bool is_avx512_gfni = false;
# endif
        if (is_avx2_gfni || is_avx512_gfni) {
            const r2b32::R2B32KernelTable* r2b32_kt = &r2b32::r2b32_kernels_avx2_gfni();
# if defined(CHEETAH_HAS_AVX512_GFNI)
            if (is_avx512_gfni) {
                r2b32_kt = &r2b32::r2b32_kernels_avx512_gfni();
            }
# endif
            switch (sc.family) {
                case CodecFamily::Regime0_AffineGFNI:
                    if (N <= 256u) {
# if defined(CHEETAH_HAS_AVX512_GFNI)
                        if (is_avx512_gfni) {
                            plan->codec = make_regime0_direct_gf256_avx512(N, K, sc.chunk_bytes);
                        } else
# endif
                        {
                            plan->codec = std::make_unique<Regime0DirectGF256>(N, K, sc.chunk_bytes);
                        }
                    } else {
                        const uint8_t alpha = gf65536_is_valid_alpha(sc.basis.tower_alpha)
                                                  ? sc.basis.tower_alpha
                                                  : kDefaultTowerAlpha;
# if defined(CHEETAH_HAS_AVX512_GFNI)
                        if (is_avx512_gfni) {
                            plan->codec = make_regime0_direct_gf65536_avx512(
                                N, K, alpha, sc.use_planar_layout, sc.chunk_bytes);
                        } else
# endif
                        {
                            plan->codec = std::make_unique<Regime0DirectGF65536>(
                                N, K, alpha, sc.use_planar_layout, sc.chunk_bytes);
                        }
                    }
                    break;

                case CodecFamily::Regime1_LCH_GF256:
# if defined(CHEETAH_HAS_AVX512_GFNI)
                    if (is_avx512_gfni) {
                        plan->codec = make_regime1_codec_avx512(sc);
                    } else
# endif
                    {
                        plan->codec = make_regime1_codec(sc);
                    }
                    break;

                case CodecFamily::Regime2B_TowerLCH:
                    if (N > 65536u || sc.symbol_bits == 32u) {
                        plan->codec = std::make_unique<Regime2BTowerLCH32>(
                            sc, r2b32_kt,
                            /*allow_parent_bump=*/true, /*max_capacity=*/16777216u);
                    } else {
# if defined(CHEETAH_HAS_AVX512_GFNI)
                        if (is_avx512_gfni) {
                            plan->codec = make_regime2b_codec_avx512(sc);
                        } else
# endif
                        {
                            plan->codec = make_regime2b_codec(sc);
                        }
                    }
                    break;

                default:
                    return CHEETAH_INTERNAL_ERROR;
            }
        } else
#endif
        {
            ScheduleConfig sc_port = sc;
            if (has_legacy_direct_cap && sc_port.family == CodecFamily::Regime0_AffineGFNI) {
                sc_port.num_threads = std::min<uint32_t>(sc_port.num_threads, leg_direct_threads);
                if (sc_port.num_threads <= 1u) {
                    sc_port.parallel_strategy = ParallelStrategy::SingleThread;
                    sc_port.use_smt = false;
                }
            }
            plan->codec = cheetah_core::portable::make_portable_codec(sc_port, eff_isa);
        }
        if (!plan->codec) {
            return CHEETAH_PLATFORM_UNSUPPORTED;
        }

        plan->resolved_engine = family_to_engine(sc.family);
        plan->resolved_isa = eff_isa;
        plan->granularity = cheetah_core::parity_update::resolve_plan_granularity(
            plan->codec.get(), K, R, plan->resolved_engine);
        cheetah_core::parity_update::init_plan_update_cache(
            plan->codec.get(), K, R, plan->granularity, plan->update_col_cache);
        if (create_pool && sc.num_threads > 1u && selected_cpus.size() > 1u &&
            ensure_fork_tracking_registered()) {
            // Never alter the calling application thread's CPU affinity (pin_caller_thread = false).
            plan->pool = std::make_unique<PinnedThreadPool>(
                selected_cpus, &topo, /*pin_caller_thread=*/false);
            if (plan->pool->num_threads() <= 1u) {
                plan->pool.reset();
                plan->num_threads = 1u;
            } else {
                plan->num_threads = plan->pool->num_threads();
            }
        } else {
            plan->num_threads = create_pool ? 1u : sc.num_threads;
        }
    } catch (const std::bad_alloc&) {
        return CHEETAH_OUT_OF_MEMORY;
    } catch (const std::invalid_argument&) {
        return CHEETAH_UNSUPPORTED;
    } catch (...) {
        return CHEETAH_INTERNAL_ERROR;
    }

    out_plan = std::move(plan);
    return CHEETAH_SUCCESS;
}

// ============================================================================
// Bounded Thread-Safe LRU Cache for One-Shot API (cheetah_encode / decode)
// ============================================================================

struct OneShotKey {
    uint32_t K;
    uint32_t R;
    size_t buffer_bytes;
    CheetahEngine engine;
    CheetahCpuIsa cpu_isa;
    uint32_t num_threads;

    bool operator==(const OneShotKey& o) const noexcept {
        return K == o.K && R == o.R && buffer_bytes == o.buffer_bytes &&
               engine == o.engine && cpu_isa == o.cpu_isa && num_threads == o.num_threads;
    }
};

struct OneShotKeyHash {
    size_t operator()(const OneShotKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.K) * 11400714819323198485ULL;
        h ^= static_cast<size_t>(k.R) * 14029467366897019727ULL + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
        h ^= k.buffer_bytes + 0x9e3779b97f4a7c15ULL + (h << 6u) + (h >> 2u);
        h ^= static_cast<size_t>(k.engine) * 2654435761ULL;
        h ^= static_cast<size_t>(k.cpu_isa) * 2246822519ULL;
        h ^= static_cast<size_t>(k.num_threads) * 40503ULL;
        return h;
    }
};

class OneShotPlanCache {
public:
    static constexpr size_t kMaxEntries = 32u;
    static constexpr size_t kMaxTotalBytes = size_t{16u} * 1024u * 1024u;  // 16 MiB soft cap (F7)

    static size_t estimate_plan_bytes(const CheetahPlan& p) noexcept {
        size_t bytes = sizeof(CheetahPlan) + p.update_col_cache.capacity();
        const size_t k = static_cast<size_t>(p.original_count);
        const size_t r = static_cast<size_t>(p.recovery_count);
        const size_t n = static_cast<size_t>(p.total_count);
        if (p.resolved_engine == CHEETAH_ENGINE_DIRECT) {
            const size_t elem = (n <= 256u) ? size_t{1u} : size_t{2u};
            if (r > 0u && k <= kMaxTotalBytes / (r * elem)) {
                bytes += k * r * elem;
            } else if (r > 0u) {
                bytes += kMaxTotalBytes;
            }
        } else {
            // Conservative retained-memory upper bounds including fixed codec/twiddle/basis tables
            // (CH-P2-01: Tower16 retains >= 1,180 KiB per plan even at small N).
            const size_t n_pow2 = static_cast<size_t>(next_pow2_u32(p.total_count));
            const size_t base_overhead =
                (n <= 256u) ? (size_t{64u} * 1024u)
                            : ((n <= 65536u) ? (size_t{1280u} * 1024u) : (size_t{2048u} * 1024u));
            const size_t per_slot =
                (n <= 256u) ? size_t{16u} : ((n <= 65536u) ? size_t{32u} : size_t{64u});
            bytes += base_overhead;
            if (n_pow2 <= (kMaxTotalBytes - std::min(bytes, kMaxTotalBytes)) / per_slot) {
                bytes += n_pow2 * per_slot;
            } else {
                bytes = kMaxTotalBytes + 1u;
            }
        }
        return bytes;
    }

    CheetahResult get_or_create(uint32_t K,
                                uint32_t R,
                                size_t buffer_bytes,
                                const CheetahOptions& opts,
                                std::shared_ptr<const CheetahPlan>& out) {
        const OneShotKey key{K, R, buffer_bytes, opts.engine, opts.cpu_isa, opts.num_threads};
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = map_.find(key);
            if (it != map_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second);
                out = it->second->plan;
                return CHEETAH_SUCCESS;
            }
        }

        // Build outside the cache lock so slow plan construction never blocks other threads.
        std::unique_ptr<CheetahPlan> fresh;
        const CheetahResult rc = build_plan_internal(K, R, buffer_bytes, opts, fresh);
        if (rc != CHEETAH_SUCCESS) {
            return rc;
        }
        const size_t entry_bytes = estimate_plan_bytes(*fresh);
        std::shared_ptr<const CheetahPlan> shared(std::move(fresh));
        if (entry_bytes > kMaxTotalBytes) {
            out = std::move(shared);
            return CHEETAH_SUCCESS;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = map_.find(key);
            if (it != map_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second);
                out = it->second->plan;
                return CHEETAH_SUCCESS;
            }
            lru_.push_front(CacheNode{key, shared, entry_bytes});
            struct ListRollback {
                ListType& list;
                bool committed = false;
                ~ListRollback() noexcept {
                    if (!committed) {
                        list.pop_front();
                    }
                }
            } rb{lru_};
            map_.emplace(key, lru_.begin());
            rb.committed = true;
            total_bytes_ += entry_bytes;

            while (lru_.size() > 1u &&
                   (lru_.size() > kMaxEntries || total_bytes_ > kMaxTotalBytes)) {
                const CacheNode& victim = lru_.back();
                total_bytes_ = (total_bytes_ >= victim.bytes) ? (total_bytes_ - victim.bytes) : 0u;
                map_.erase(victim.key);
                lru_.pop_back();
            }
            out = std::move(shared);
        }
        return CHEETAH_SUCCESS;
    }

    OneShotPlanCache(uint32_t owner_pid, uint64_t owner_fork_epoch)
        : owner_pid_(owner_pid), owner_fork_epoch_(owner_fork_epoch) {}

    bool is_owned_by(uint32_t pid, uint64_t fork_epoch) const noexcept {
        return owner_pid_ == pid && owner_fork_epoch_ == fork_epoch;
    }

    bool is_owned_by_epoch(uint64_t fork_epoch) const noexcept {
        return owner_fork_epoch_ == fork_epoch;
    }

private:
    struct CacheNode {
        OneShotKey key;
        std::shared_ptr<const CheetahPlan> plan;
        size_t bytes = 0u;
    };
    using ListType = std::list<CacheNode>;
    const uint32_t owner_pid_ = 0u;
    const uint64_t owner_fork_epoch_ = 0ull;
    std::mutex mu_;
    ListType lru_;
    std::unordered_map<OneShotKey, ListType::iterator, OneShotKeyHash> map_;
    size_t total_bytes_ = 0u;
};

constinit std::atomic<OneShotPlanCache*> g_oneshot_singleton{nullptr};

CheetahResult get_or_create_oneshot_plan(uint32_t K,
                                         uint32_t R,
                                         size_t buffer_bytes,
                                         const CheetahOptions& opts,
                                         std::shared_ptr<const CheetahPlan>& out) {
    // Lock-free kernel-verified fork-epoch process ownership (CH-P1-01/02/03, CH-R6-P1-01):
    // Zero hot-path syscalls on Linux 4.14+ (MADV_WIPEONFORK + acquire/release epoch proof),
    // automatic PID+epoch fallback on non-Linux / pre-4.14, zero atfork locks, zero .init_array.
    auto build_uncached = [&]() -> CheetahResult {
        std::unique_ptr<CheetahPlan> uncached;
        const CheetahResult rc = build_plan_internal(K, R, buffer_bytes, opts, uncached);
        if (rc == CHEETAH_SUCCESS) {
            out = std::shared_ptr<const CheetahPlan>(std::move(uncached));
        }
        return rc;
    };
    if (!ensure_fork_tracking_registered()) {
        return build_uncached();
    }
#if !defined(_WIN32)
    const std::atomic<uint32_t>* wipe_marker =
        cheetah_core::detail::g_wipe_marker.load(std::memory_order_acquire);
    const bool use_wipe_fastpath = (wipe_marker != nullptr);
#endif

    auto cache_owned_here = [&](const OneShotPlanCache* c,
                                uint64_t& cur_epoch,
                                uint32_t& cur_pid) noexcept -> bool {
        if (!c) {
            return false;
        }
#if defined(_WIN32)
        cur_pid = current_process_id();
        cur_epoch = cheetah_core::detail::g_fork_epoch.load(std::memory_order_acquire);
        return c->is_owned_by(cur_pid, cur_epoch);
#else
        if (use_wipe_fastpath) {
            if (wipe_marker->load(std::memory_order_acquire) !=
                cheetah_core::detail::kWipeMarkerArmed) {
                return false;
            }
            cur_epoch = cheetah_core::detail::g_fork_epoch.load(std::memory_order_acquire);
            return c->is_owned_by_epoch(cur_epoch);
        }
        cur_pid = current_process_id();
        const uint64_t pid_st =
            cheetah_core::detail::g_fork_epoch_pid.load(std::memory_order_acquire);
        cur_epoch = cheetah_core::detail::g_fork_epoch.load(std::memory_order_acquire);
        return pid_st == (static_cast<uint64_t>(cur_pid) << 1u) &&
               c->is_owned_by(cur_pid, cur_epoch);
#endif
    };

    uint64_t cur_epoch = 0ull;
    uint32_t cur_pid = 0u;
    OneShotPlanCache* cache = g_oneshot_singleton.load(std::memory_order_acquire);
    while (!cache_owned_here(cache, cur_epoch, cur_pid)) {
#if !defined(_WIN32)
        if (use_wipe_fastpath) {
            if (wipe_marker->load(std::memory_order_acquire) !=
                cheetah_core::detail::kWipeMarkerArmed) {
                if (!ensure_fork_tracking_registered()) {
                    return build_uncached();
                }
            }
        } else {
            const uint32_t chk_pid = current_process_id();
            if (cheetah_core::detail::g_fork_epoch_pid.load(std::memory_order_acquire) !=
                (static_cast<uint64_t>(chk_pid) << 1u)) {
                if (!ensure_fork_tracking_registered()) {
                    return build_uncached();
                }
            }
        }
#endif
        cur_epoch = cheetah_core::detail::g_fork_epoch.load(std::memory_order_acquire);
        cur_pid = current_process_id();
        auto* fresh = new OneShotPlanCache(cur_pid, cur_epoch);
        if (g_oneshot_singleton.compare_exchange_strong(cache, fresh,
                                                        std::memory_order_acq_rel,
                                                        std::memory_order_acquire)) {
            // Intentionally abandon inherited foreign-process `cache` (if non-null) without touching
            // its std::mutex or internal heap nodes, which may have been mid-mutation across fork().
            cache = fresh;
            break;
        }
        delete fresh;
    }
    return cache->get_or_create(K, R, buffer_bytes, opts, out);
}

// Keep hot-path validation/staging scalar so GCC never emits auto-vectorized YMM spills.
// Stages caller void* pointer arrays element-by-element into uint8_t* arrays (zero strict-aliasing UB)
// and rejects near-UINTPTR_MAX span wraparound.
CHEETAH_NOINLINE_NOVEC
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

// Zero-alloc runtime overlap check for encode:
//  - Rejects `workspace` overlapping plan, pointer arrays, or any original/recovery shard.
//  - Rejects writable `recovery_data[0..R)` overlapping each other, plan, pointer arrays,
//    or any readable `original_data[0..K)`.
//  - Preserves valid read-only zero-page deduplication among `original_data[]`.
CHEETAH_NOINLINE_NOVEC
CheetahResult validate_encode_disjoint(const CheetahPlan* plan,
                                       uint32_t K,
                                       uint32_t R,
                                       size_t buffer_bytes,
                                       const void* const* original_data,
                                       void* const* recovery_data,
                                       void* workspace,
                                       size_t workspace_bytes) noexcept {
    using namespace cheetah_core::overlap;
    const ByteSpan plan_span = make_span(plan, sizeof(CheetahPlan));
    const ByteSpan ws_span =
        (workspace && workspace_bytes > 0u) ? make_span(workspace, workspace_bytes) : ByteSpan{};
    ByteSpan orig_arr{};
    ByteSpan rec_arr{};
    if (!ptr_array_span(original_data, K, orig_arr) ||
        !ptr_array_span(recovery_data, R, rec_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (spans_overlap(ws_span, plan_span) ||
        spans_overlap(ws_span, orig_arr) ||
        spans_overlap(ws_span, rec_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }

    // Check writable recovery shards against metadata/workspace AND test monotonicity in one pass.
    bool mono_asc = true;
    bool mono_desc = true;
    uintptr_t prev_w = 0u;
    for (uint32_t r = 0u; r < R; ++r) {
        const ByteSpan rs = make_span(recovery_data[r], buffer_bytes);
        if (spans_overlap(rs, ws_span) ||
            spans_overlap(rs, plan_span) ||
            spans_overlap(rs, orig_arr) ||
            spans_overlap(rs, rec_arr)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (r > 0u) {
            if (!(rs.lo > prev_w && (rs.lo - prev_w) >= buffer_bytes)) mono_asc = false;
            if (!(prev_w > rs.lo && (prev_w - rs.lo) >= buffer_bytes)) mono_desc = false;
        }
        prev_w = rs.lo;
    }

    const void* const* rec_c = static_cast<const void* const*>(recovery_data);
    if (mono_asc) {
        const uintptr_t w_min = reinterpret_cast<uintptr_t>(rec_c[0]);
        const uintptr_t w_max = reinterpret_cast<uintptr_t>(rec_c[R - 1u]);
        for (uint32_t i = 0u; i < K; ++i) {
            const uintptr_t x = reinterpret_cast<uintptr_t>(original_data[i]);
            if (spans_overlap(ByteSpan{x, buffer_bytes}, ws_span)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            if (x < w_min) {
                if ((w_min - x) < buffer_bytes) return CHEETAH_INVALID_ARGUMENT;
            } else if (x >= w_max) {
                if ((x - w_max) < buffer_bytes) return CHEETAH_INVALID_ARGUMENT;
            } else if (asc_overlaps_point(rec_c, R, buffer_bytes, x)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        return CHEETAH_SUCCESS;
    }
    if (mono_desc) {
        const uintptr_t w_max = reinterpret_cast<uintptr_t>(rec_c[0]);
        const uintptr_t w_min = reinterpret_cast<uintptr_t>(rec_c[R - 1u]);
        for (uint32_t i = 0u; i < K; ++i) {
            const uintptr_t x = reinterpret_cast<uintptr_t>(original_data[i]);
            if (spans_overlap(ByteSpan{x, buffer_bytes}, ws_span)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            if (x < w_min) {
                if ((w_min - x) < buffer_bytes) return CHEETAH_INVALID_ARGUMENT;
            } else if (x >= w_max) {
                if ((x - w_max) < buffer_bytes) return CHEETAH_INVALID_ARGUMENT;
            } else if (desc_overlaps_point(rec_c, R, buffer_bytes, x)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        return CHEETAH_SUCCESS;
    }

    return validate_encode_disjoint_unsorted(
        K, R, buffer_bytes, original_data, recovery_data, ws_span);
}

// Cold fallback for unsorted R <= 16 recovery pointers (kept out-of-line so the hot
// small-encode validator has zero stack arrays and zero stack-protector overhead).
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
                                                const void* const* original_data,
                                                void* const* recovery_data,
                                                uint8_t* ws_base,
                                                size_t workspace_bytes) noexcept {
    const uint32_t K = plan->original_count;
    const uint32_t R = plan->recovery_count;
    const size_t prefix = plan->staging_prefix_bytes;
    CheckedWorkspaceLayout stage_lay(ws_base, prefix);
    const uint8_t** staged_orig = stage_lay.alloc_array<const uint8_t*>(K);
    uint8_t** staged_rec = stage_lay.alloc_array<uint8_t*>(R);
    if (stage_lay.overflow) [[unlikely]] {
        return CHEETAH_INTERNAL_ERROR;
    }
    for (uint32_t i = 0u; i < K; ++i) {
        staged_orig[i] = static_cast<const uint8_t*>(original_data[i]);
    }
    for (uint32_t r = 0u; r < R; ++r) {
        staged_rec[r] = static_cast<uint8_t*>(recovery_data[r]);
    }
    uint8_t* codec_ws_ptr = (workspace_bytes > prefix) ? (ws_base + prefix) : nullptr;
    const size_t codec_ws_len = workspace_bytes - prefix;
    NonOwningWorkspaceView view(codec_ws_ptr, codec_ws_len);
    try {
        CodecStatus st = CodecStatus::Ok;
        if (PinnedThreadPool* ap = plan->active_pool()) {
            std::lock_guard<std::mutex> lk(plan->pool_mutex);
            st = plan->codec->encode(staged_orig, staged_rec, buffer_bytes, view.ws, ap);
        } else {
            st = plan->codec->encode(staged_orig, staged_rec, buffer_bytes, view.ws, nullptr);
        }
        return map_codec_status(st);
    } catch (const std::bad_alloc&) {
        return CHEETAH_OUT_OF_MEMORY;
    } catch (...) {
        return CHEETAH_INTERNAL_ERROR;
    }
}

CHEETAH_NOINLINE_NOVEC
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
    const size_t raw_codec_ws = plan->codec->workspace_bytes(buffer_bytes);
    size_t codec_ws = 0u;
    size_t req_ws = 0u;
    if (!checked_align64_sz(raw_codec_ws, codec_ws) ||
        !checked_add_sz(prefix, codec_ws, req_ws) || req_ws == 0u) [[unlikely]] {
        return CHEETAH_INVALID_SIZE;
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

    if (!workspace) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (!is_aligned64(workspace)) [[unlikely]] {
        return CHEETAH_BAD_ALIGNMENT;
    }
    if (!span_valid(workspace, workspace_bytes)) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (workspace_bytes < req_ws) [[unlikely]] {
        return CHEETAH_WORKSPACE_TOO_SMALL;
    }

    const ByteSpan plan_span = make_span(plan, sizeof(CheetahPlan));
    const ByteSpan ws_span = make_span(workspace, workspace_bytes);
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
    uint8_t* codec_ws_ptr = (workspace_bytes > prefix) ? (ws_base + prefix) : nullptr;
    const size_t codec_ws_len = workspace_bytes - prefix;
    NonOwningWorkspaceView view(codec_ws_ptr, codec_ws_len);

    try {
        CodecStatus st = CodecStatus::Ok;
        if (PinnedThreadPool* ap = plan->active_pool()) {
            std::lock_guard<std::mutex> lk(plan->pool_mutex);
            st = plan->codec->encode_prevalidated(stack_orig, original_data, stack_rec,
                                                  recovery_data, buffer_bytes, view.ws, ap);
        } else {
            st = plan->codec->encode_prevalidated(stack_orig, original_data, stack_rec,
                                                  recovery_data, buffer_bytes, view.ws, nullptr);
        }
        if (st != CodecStatus::UnsupportedConfig) [[likely]] {
            return map_codec_status(st);
        }
    } catch (const std::bad_alloc&) {
        return CHEETAH_OUT_OF_MEMORY;
    } catch (...) {
        return CHEETAH_INTERNAL_ERROR;
    }
    return encode_plan_small_staged_fallback(
        plan, buffer_bytes, original_data, recovery_data, ws_base, workspace_bytes);
}

CHEETAH_NOINLINE_NOVEC
CheetahResult stage_decode_ptrs(uint32_t K,
                                uint32_t R,
                                size_t buffer_bytes,
                                const void* const* original_data,
                                const void* const* recovery_data,
                                void* const* recovered_original,
                                void* const* recovered_recovery,
                                bool recover_all,
                                uint8_t** out_shards,
                                uint8_t* out_mask,
                                uint32_t& out_lost_orig,
                                uint32_t& out_lost_rec) noexcept {
    if (!original_data || (R > 0u && !recovery_data)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    cheetah_core::overlap::ByteSpan orig_arr{};
    cheetah_core::overlap::ByteSpan rec_arr{};
    if (!cheetah_core::overlap::ptr_array_span(original_data, K, orig_arr) ||
        (R > 0u && !cheetah_core::overlap::ptr_array_span(recovery_data, R, rec_arr))) {
        return CHEETAH_INVALID_ARGUMENT;
    }

    uint32_t lost_orig = 0u;
    uint32_t lost_rec = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        const void* p = original_data[i];
        if (!p) {
            ++lost_orig;
        } else {
            if (!cheetah_core::overlap::span_valid(p, buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        const void* p = recovery_data[r];
        if (!p) {
            ++lost_rec;
        } else {
            if (!cheetah_core::overlap::span_valid(p, buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
        }
    }
    out_lost_orig = lost_orig;
    out_lost_rec = lost_rec;

    if (lost_orig + lost_rec > R) {
        return CHEETAH_NEED_MORE_DATA;
    }
    if (lost_orig > 0u) {
        cheetah_core::overlap::ByteSpan out_orig_arr{};
        if (!recovered_original ||
            !cheetah_core::overlap::ptr_array_span(recovered_original, K, out_orig_arr)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }
    if (recover_all && lost_rec > 0u) {
        cheetah_core::overlap::ByteSpan out_rec_arr{};
        if (!recovered_recovery ||
            !cheetah_core::overlap::ptr_array_span(recovered_recovery, R, out_rec_arr)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }

    for (uint32_t i = 0u; i < K; ++i) {
        if (original_data[i]) {
            if (out_shards) {
                out_shards[i] = const_cast<uint8_t*>(static_cast<const uint8_t*>(original_data[i]));
                out_mask[i] = 0u;
            }
        } else {
            void* dst = recovered_original[i];
            if (!dst) return CHEETAH_INVALID_ARGUMENT;
            if (!cheetah_core::overlap::span_valid(dst, buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
            if (out_shards) {
                out_shards[i] = static_cast<uint8_t*>(dst);
                out_mask[i] = 1u;
            }
        }
    }

    for (uint32_t r = 0u; r < R; ++r) {
        const uint32_t idx = K + r;
        if (recovery_data[r]) {
            if (out_shards) {
                out_shards[idx] = const_cast<uint8_t*>(static_cast<const uint8_t*>(recovery_data[r]));
                out_mask[idx] = 0u;
            }
        } else if (recover_all) {
            void* dst = recovered_recovery[r];
            if (!dst) return CHEETAH_INVALID_ARGUMENT;
            if (!cheetah_core::overlap::span_valid(dst, buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
            if (out_shards) {
                out_shards[idx] = static_cast<uint8_t*>(dst);
                out_mask[idx] = 1u;
            }
        } else if (out_shards) {
            out_shards[idx] = nullptr;
            out_mask[idx] = 1u;
        }
    }

    return CHEETAH_SUCCESS;
}

// Large-K (K >= 4096) fused single-pass parallel/serial encode validation + disjointness check.
// Strictly preserves exact deterministic lowest-index error precedence:
//   1. pointer-array validity (original_data / recovery_data)
//   2. original_data[0..K-1] lowest-index NULL / BAD_ALIGNMENT / span_valid
//   3. recovery_data[0..R-1] lowest-index NULL / BAD_ALIGNMENT / span_valid
//   4. workspace NULL / BAD_ALIGNMENT / span_valid / WORKSPACE_TOO_SMALL
//   5. disjointness (ws/plan/ptr_arrays/recovery/original) with ZERO workspace mutation on error!
// Caller holds `plan->pool_mutex` when `pool != nullptr`.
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
    if (!workspace) {
        ws_err = CHEETAH_INVALID_ARGUMENT;
    } else if (!is_aligned64(workspace)) {
        ws_err = CHEETAH_BAD_ALIGNMENT;
    } else if (!span_valid(workspace, workspace_bytes)) {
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

    auto scan_slice = [&](uint32_t ib, uint32_t ie, CheetahResult& out_shard_err,
                          bool& out_disjoint_fail) noexcept {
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
        pool->dispatch_subset(W, [&](uint32_t rank, uint32_t nw, const ThreadContext&) noexcept {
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
        return validate_encode_disjoint_unsorted(
            K, R, buffer_bytes, original_data, recovery_data, ws_span);
    }
    if (any_disjoint_fail) return CHEETAH_INVALID_ARGUMENT;
    return CHEETAH_SUCCESS;
}

struct DecodeRunStats {
    uint32_t count = 0u;
    uintptr_t min_addr = std::numeric_limits<uintptr_t>::max();
    uintptr_t max_addr = 0u;
    uintptr_t prev = 0u;
    bool mono_asc = true;
    bool mono_desc = true;

    void push_writable(uintptr_t u, size_t buffer_bytes) noexcept {
        if (count == 0u) {
            min_addr = u;
            max_addr = u;
        } else {
            if (u < min_addr) min_addr = u;
            if (u > max_addr) max_addr = u;
            if (!(u > prev && (u - prev) >= buffer_bytes)) mono_asc = false;
            if (!(prev > u && (prev - u) >= buffer_bytes)) mono_desc = false;
        }
        prev = u;
        ++count;
    }

    void push_readable(uintptr_t u) noexcept {
        if (count == 0u) {
            min_addr = u;
            max_addr = u;
        } else {
            if (u < min_addr) min_addr = u;
            if (u > max_addr) max_addr = u;
            if (u < prev) mono_asc = false;
            if (u > prev) mono_desc = false;
        }
        prev = u;
        ++count;
    }

    bool is_sorted() const noexcept { return count <= 1u || mono_asc || mono_desc; }
    bool is_desc_only() const noexcept { return count > 1u && mono_desc && !mono_asc; }
};

struct MaskedRunCursor {
    const void* const* mask_arr;
    const void* const* val_arr;
    uint32_t len;
    bool want_null;
    bool reverse;
    uint32_t pos;

    MaskedRunCursor(const void* const* mask,
                    const void* const* val,
                    uint32_t n,
                    bool nulls,
                    bool rev) noexcept
        : mask_arr(mask), val_arr(val), len(n), want_null(nulls), reverse(rev), pos(rev ? n : 0u) {}

    bool next(uintptr_t& out) noexcept {
        if (!reverse) {
            while (pos < len) {
                const uint32_t idx = pos++;
                if ((mask_arr[idx] == nullptr) == want_null) {
                    out = reinterpret_cast<uintptr_t>(val_arr[idx]);
                    return true;
                }
            }
            return false;
        }
        while (pos > 0u) {
            const uint32_t idx = --pos;
            if ((mask_arr[idx] == nullptr) == want_null) {
                out = reinterpret_cast<uintptr_t>(val_arr[idx]);
                return true;
            }
        }
        return false;
    }
};

static inline bool sorted_runs_disjoint(MaskedRunCursor a,
                                        MaskedRunCursor b,
                                        size_t buffer_bytes) noexcept {
    uintptr_t va = 0u;
    uintptr_t vb = 0u;
    bool has_a = a.next(va);
    bool has_b = b.next(vb);
    while (has_a && has_b) {
        if (va <= vb) {
            if ((vb - va) < buffer_bytes) return false;
            has_a = a.next(va);
        } else {
            if ((va - vb) < buffer_bytes) return false;
            has_b = b.next(vb);
        }
    }
    return true;
}

CHEETAH_NOINLINE_NOVEC
CheetahResult validate_decode_unsorted_writable_leaf(uint32_t K,
                                                     uint32_t R,
                                                     size_t buffer_bytes,
                                                     const void* const* original_data,
                                                     const void* const* recovery_data,
                                                     void* const* recovered_original,
                                                     void* const* recovered_recovery,
                                                     bool recover_all,
                                                     uint32_t total_w,
                                                     const DecodeRunStats& r0,
                                                     const DecodeRunStats& r1) noexcept {
    using namespace cheetah_core::overlap;
    constexpr uint32_t kChunk = 1024u;
    uintptr_t w_chunk[kChunk];
    uint32_t cur_phase = 0u;
    uint32_t cur_idx = 0u;

    auto next_writable = [&](uint32_t& phase, uint32_t& idx, uintptr_t& out_addr) noexcept -> bool {
        while (phase == 0u) {
            if (idx < K) {
                const uint32_t i = idx++;
                if (!original_data[i]) {
                    out_addr = reinterpret_cast<uintptr_t>(recovered_original[i]);
                    return true;
                }
            } else {
                phase = 1u;
                idx = 0u;
            }
        }
        if (recover_all) {
            while (idx < R) {
                const uint32_t r = idx++;
                if (!recovery_data[r]) {
                    out_addr = reinterpret_cast<uintptr_t>(recovered_recovery[r]);
                    return true;
                }
            }
        }
        return false;
    };

    uint32_t processed = 0u;
    while (processed < total_w) {
        uint32_t cnt = 0u;
        bool mono_asc = true;
        uintptr_t addr = 0u;
        while (cnt < kChunk && next_writable(cur_phase, cur_idx, addr)) {
            if (cnt > 0u && !(addr > w_chunk[cnt - 1u] && (addr - w_chunk[cnt - 1u]) >= buffer_bytes)) {
                mono_asc = false;
            }
            w_chunk[cnt++] = addr;
        }
        if (cnt == 0u) break;
        processed += cnt;

        if (!mono_asc) {
            heapsort_uptr(w_chunk, cnt);
            for (uint32_t k = 1u; k < cnt; ++k) {
                if ((w_chunk[k] - w_chunk[k - 1u]) < buffer_bytes) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
        const uintptr_t c_min = w_chunk[0];
        const uintptr_t c_max = w_chunk[cnt - 1u];

        if (processed < total_w) {
            uint32_t scan_phase = cur_phase;
            uint32_t scan_idx = cur_idx;
            uintptr_t rem_addr = 0u;
            while (next_writable(scan_phase, scan_idx, rem_addr)) {
                if (!bboxes_disjoint(c_min, c_max, rem_addr, rem_addr, buffer_bytes) &&
                    sorted_overlaps_point(w_chunk, cnt, buffer_bytes, rem_addr)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }

        if (r0.count > 0u && !bboxes_disjoint(c_min, c_max, r0.min_addr, r0.max_addr, buffer_bytes)) {
            for (uint32_t i = 0u; i < K; ++i) {
                if (const void* p = original_data[i]) {
                    const uintptr_t x = reinterpret_cast<uintptr_t>(p);
                    if (!bboxes_disjoint(c_min, c_max, x, x, buffer_bytes) &&
                        sorted_overlaps_point(w_chunk, cnt, buffer_bytes, x)) {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                }
            }
        }
        if (r1.count > 0u && !bboxes_disjoint(c_min, c_max, r1.min_addr, r1.max_addr, buffer_bytes)) {
            for (uint32_t r = 0u; r < R; ++r) {
                if (const void* p = recovery_data[r]) {
                    const uintptr_t x = reinterpret_cast<uintptr_t>(p);
                    if (!bboxes_disjoint(c_min, c_max, x, x, buffer_bytes) &&
                        sorted_overlaps_point(w_chunk, cnt, buffer_bytes, x)) {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                }
            }
        }
    }
    return CHEETAH_SUCCESS;
}

// Cold helper: check a sorted writable run (ascending via `w_cur`) against an unsorted
// readable run `r_arr[0..r_len)` (non-null entries) using 1,024-entry (8 KiB) stack chunks + bbox pruning.
CHEETAH_NOINLINE_NOVEC
bool sorted_writable_vs_unsorted_readable_disjoint(MaskedRunCursor w_cur,
                                                   const void* const* r_arr,
                                                   uint32_t r_len,
                                                   const DecodeRunStats& r_stats,
                                                   size_t buffer_bytes) noexcept {
    using namespace cheetah_core::overlap;
    constexpr uint32_t kChunk = 1024u;
    uintptr_t w_chunk[kChunk];
    for (;;) {
        uint32_t cnt = 0u;
        uintptr_t addr = 0u;
        while (cnt < kChunk && w_cur.next(addr)) {
            w_chunk[cnt++] = addr;
        }
        if (cnt == 0u) break;
        const uintptr_t c_min = w_chunk[0];
        const uintptr_t c_max = w_chunk[cnt - 1u];
        if (bboxes_disjoint(c_min, c_max, r_stats.min_addr, r_stats.max_addr, buffer_bytes)) {
            continue;
        }
        for (uint32_t i = 0u; i < r_len; ++i) {
            if (const void* p = r_arr[i]) {
                const uintptr_t x = reinterpret_cast<uintptr_t>(p);
                if (!bboxes_disjoint(c_min, c_max, x, x, buffer_bytes) &&
                    sorted_overlaps_point(w_chunk, cnt, buffer_bytes, x)) {
                    return false;
                }
            }
        }
    }
    return true;
}

// Large-W runtime overlap check (W > 64): 0 heap allocations, 0 workspace writes on error or success!
//  - Fast-path A (O(K+R)): monotonic writable runs with disjoint bounding box vs surviving inputs.
//  - Fast-path B (O(K+R)): linear two-pointer merges across up to 2 sorted writable x 2 sorted readable runs.
//  - Cold fallback: bounding-box-pruned 1,024-entry (8 KiB) stack-chunked check for genuinely unsorted inputs
//    (exact O((W+K+R) log W) single-pass for W <= 1,024; chunked O(W(W+K+R)/1024) above 1,024 with 0 workspace writes).
CHEETAH_NOINLINE_NOVEC
CheetahResult validate_decode_disjoint_large(uint32_t K,
                                             uint32_t R,
                                             size_t buffer_bytes,
                                             const void* const* original_data,
                                             const void* const* recovery_data,
                                             void* const* recovered_original,
                                             void* const* recovered_recovery,
                                             bool recover_all,
                                             cheetah_core::overlap::ByteSpan ws_span,
                                             cheetah_core::overlap::ByteSpan plan_span,
                                             cheetah_core::overlap::ByteSpan orig_arr,
                                             cheetah_core::overlap::ByteSpan rec_arr,
                                             cheetah_core::overlap::ByteSpan out_orig_arr,
                                             cheetah_core::overlap::ByteSpan out_rec_arr) noexcept {
    using namespace cheetah_core::overlap;
    auto check_writable_meta = [&](uintptr_t u) noexcept -> bool {
        const ByteSpan s{u, buffer_bytes};
        return !(spans_overlap(s, ws_span) ||
                 spans_overlap(s, plan_span) ||
                 spans_overlap(s, orig_arr) ||
                 spans_overlap(s, rec_arr) ||
                 spans_overlap(s, out_orig_arr) ||
                 spans_overlap(s, out_rec_arr));
    };

    // Pass 1 (O(K + R)): validate ALL writable destinations against metadata/workspace AND
    // ALL surviving readable inputs against workspace, while capturing run monotonicity & bboxes.
    DecodeRunStats w0{}, w1{}, r0{}, r1{};
    for (uint32_t i = 0u; i < K; ++i) {
        if (const void* p = original_data[i]) {
            const uintptr_t u = reinterpret_cast<uintptr_t>(p);
            if (spans_overlap(ByteSpan{u, buffer_bytes}, ws_span)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            r0.push_readable(u);
        } else {
            const uintptr_t u = reinterpret_cast<uintptr_t>(recovered_original[i]);
            if (!check_writable_meta(u)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            w0.push_writable(u, buffer_bytes);
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (const void* p = recovery_data[r]) {
            const uintptr_t u = reinterpret_cast<uintptr_t>(p);
            if (spans_overlap(ByteSpan{u, buffer_bytes}, ws_span)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            r1.push_readable(u);
        } else if (recover_all) {
            const uintptr_t u = reinterpret_cast<uintptr_t>(recovered_recovery[r]);
            if (!check_writable_meta(u)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            w1.push_writable(u, buffer_bytes);
        }
    }
    const uint32_t total_w = w0.count + w1.count;
    if (total_w == 0u) {
        return CHEETAH_SUCCESS;
    }

    // Fast-paths A & B: when both writable runs are monotonic (individually pairwise disjoint!).
    if (w0.is_sorted() && w1.is_sorted()) {
        const void* const* out_orig_c = static_cast<const void* const*>(recovered_original);
        const void* const* out_rec_c = static_cast<const void* const*>(recovered_recovery);

        // Step 1: prove W0 and W1 pairwise disjoint (only when both non-empty and bboxes overlap).
        if (w0.count > 0u && w1.count > 0u &&
            !bboxes_disjoint(w0.min_addr, w0.max_addr, w1.min_addr, w1.max_addr, buffer_bytes)) {
            if (!sorted_runs_disjoint(
                    MaskedRunCursor(original_data, out_orig_c, K, true, w0.is_desc_only()),
                    MaskedRunCursor(recovery_data, out_rec_c, R, true, w1.is_desc_only()),
                    buffer_bytes)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }

        // Step 2: prove each non-empty W_run disjoint from each non-empty R_run.
        auto check_w_vs_r = [&](const DecodeRunStats& ws_st,
                                const void* const* w_mask,
                                const void* const* w_val,
                                uint32_t w_len,
                                const DecodeRunStats& rs_st,
                                const void* const* r_arr,
                                uint32_t r_len) noexcept -> bool {
            if (ws_st.count == 0u || rs_st.count == 0u) return true;
            // Fast-path A: O(1) overflow-free bounding-box disjointness.
            if (bboxes_disjoint(ws_st.min_addr, ws_st.max_addr,
                                rs_st.min_addr, rs_st.max_addr, buffer_bytes)) {
                return true;
            }
            const MaskedRunCursor w_cur(w_mask, w_val, w_len, true, ws_st.is_desc_only());
            // Fast-path B: O(K + R) linear two-pointer merge for sorted (interleaved) runs.
            if (rs_st.is_sorted()) {
                return sorted_runs_disjoint(
                    w_cur,
                    MaskedRunCursor(r_arr, r_arr, r_len, false, rs_st.is_desc_only()),
                    buffer_bytes);
            }
            // Sorted W vs unsorted R with overlapping bounding box: pruned chunk check.
            return sorted_writable_vs_unsorted_readable_disjoint(
                w_cur, r_arr, r_len, rs_st, buffer_bytes);
        };

        if (!check_w_vs_r(w0, original_data, out_orig_c, K, r0, original_data, K) ||
            !check_w_vs_r(w0, original_data, out_orig_c, K, r1, recovery_data, R) ||
            !check_w_vs_r(w1, recovery_data, out_rec_c, R, r0, original_data, K) ||
            !check_w_vs_r(w1, recovery_data, out_rec_c, R, r1, recovery_data, R)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return CHEETAH_SUCCESS;
    }

    return validate_decode_unsorted_writable_leaf(
        K, R, buffer_bytes, original_data, recovery_data,
        recovered_original, recovered_recovery, recover_all, total_w, r0, r1);
}

// Zero-alloc runtime overlap check for decode_ex (runs BEFORE writing workspace or shards).
CHEETAH_NOINLINE_NOVEC
CheetahResult validate_decode_disjoint(const CheetahPlan* plan,
                                       uint32_t K,
                                       uint32_t R,
                                       size_t buffer_bytes,
                                       const void* const* original_data,
                                       const void* const* recovery_data,
                                       void* const* recovered_original,
                                       void* const* recovered_recovery,
                                       bool recover_all,
                                       uint32_t lost_orig,
                                       uint32_t lost_rec,
                                       void* workspace,
                                       size_t workspace_bytes) noexcept {
    using namespace cheetah_core::overlap;
    const ByteSpan plan_span = make_span(plan, sizeof(CheetahPlan));
    const ByteSpan ws_span =
        (workspace && workspace_bytes > 0u) ? make_span(workspace, workspace_bytes) : ByteSpan{};
    ByteSpan orig_arr{};
    ByteSpan rec_arr{};
    ByteSpan out_orig_arr{};
    ByteSpan out_rec_arr{};
    if (!ptr_array_span(original_data, K, orig_arr) ||
        !ptr_array_span(recovery_data, R, rec_arr) ||
        (lost_orig > 0u && !ptr_array_span(recovered_original, K, out_orig_arr)) ||
        (recover_all && lost_rec > 0u && !ptr_array_span(recovered_recovery, R, out_rec_arr))) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (spans_overlap(ws_span, plan_span) ||
        spans_overlap(ws_span, orig_arr) ||
        spans_overlap(ws_span, rec_arr) ||
        spans_overlap(ws_span, out_orig_arr) ||
        spans_overlap(ws_span, out_rec_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }

    const uint32_t W = lost_orig + (recover_all ? lost_rec : 0u);
    if (W == 0u) {
        for (uint32_t i = 0u; i < K; ++i) {
            if (original_data[i] && spans_overlap(make_span(original_data[i], buffer_bytes), ws_span)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (recovery_data[r] && spans_overlap(make_span(recovery_data[r], buffer_bytes), ws_span)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        return CHEETAH_SUCCESS;
    }
    if (W > 64u) {
        return validate_decode_disjoint_large(
            K, R, buffer_bytes, original_data, recovery_data, recovered_original,
            recovered_recovery, recover_all,
            ws_span, plan_span, orig_arr, rec_arr, out_orig_arr, out_rec_arr);
    }

    auto check_writable_meta = [&](const void* p) noexcept -> bool {
        const ByteSpan s = make_span(p, buffer_bytes);
        return !(spans_overlap(s, ws_span) ||
                 spans_overlap(s, plan_span) ||
                 spans_overlap(s, orig_arr) ||
                 spans_overlap(s, rec_arr) ||
                 spans_overlap(s, out_orig_arr) ||
                 spans_overlap(s, out_rec_arr));
    };

    // Fast small-W path (W <= 64): tiny 512B stack array, single pass collect+meta check,
    // insertion sort if unsorted, and single-pass ws+dst bounding-box check over survivors.
    uintptr_t w[64];
    uint32_t wi = 0u;
    bool mono_asc = true;
    for (uint32_t i = 0u; i < K; ++i) {
        if (!original_data[i]) {
            void* dst = recovered_original[i];
            if (!check_writable_meta(dst)) return CHEETAH_INVALID_ARGUMENT;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
            if (wi > 0u && !(addr > w[wi - 1u] && (addr - w[wi - 1u]) >= buffer_bytes)) {
                mono_asc = false;
            }
            w[wi++] = addr;
        }
    }
    if (recover_all) {
        for (uint32_t r = 0u; r < R; ++r) {
            if (!recovery_data[r]) {
                void* dst = recovered_recovery[r];
                if (!check_writable_meta(dst)) return CHEETAH_INVALID_ARGUMENT;
                const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
                if (wi > 0u && !(addr > w[wi - 1u] && (addr - w[wi - 1u]) >= buffer_bytes)) {
                    mono_asc = false;
                }
                w[wi++] = addr;
            }
        }
    }

    if (wi == 0u) {
        return CHEETAH_SUCCESS;
    }
    if (!mono_asc) {
        for (uint32_t a = 1u; a < wi; ++a) {
            const uintptr_t key = w[a];
            uint32_t b = a;
            while (b > 0u && w[b - 1u] > key) {
                w[b] = w[b - 1u];
                --b;
            }
            w[b] = key;
        }
        for (uint32_t k = 1u; k < wi; ++k) {
            if ((w[k] - w[k - 1u]) < buffer_bytes) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }

    const uintptr_t w_min = w[0];
    const uintptr_t w_max = w[wi - 1u];
    for (uint32_t i = 0u; i < K; ++i) {
        if (const void* p = original_data[i]) {
            const uintptr_t x = reinterpret_cast<uintptr_t>(p);
            if (spans_overlap(ByteSpan{x, buffer_bytes}, ws_span)) return CHEETAH_INVALID_ARGUMENT;
            if (x < w_min) {
                if ((w_min - x) < buffer_bytes) return CHEETAH_INVALID_ARGUMENT;
            } else if (x >= w_max) {
                if ((x - w_max) < buffer_bytes) return CHEETAH_INVALID_ARGUMENT;
            } else if (sorted_overlaps_point(w, wi, buffer_bytes, x)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (const void* p = recovery_data[r]) {
            const uintptr_t x = reinterpret_cast<uintptr_t>(p);
            if (spans_overlap(ByteSpan{x, buffer_bytes}, ws_span)) return CHEETAH_INVALID_ARGUMENT;
            if (x < w_min) {
                if ((w_min - x) < buffer_bytes) return CHEETAH_INVALID_ARGUMENT;
            } else if (x >= w_max) {
                if ((x - w_max) < buffer_bytes) return CHEETAH_INVALID_ARGUMENT;
            } else if (sorted_overlaps_point(w, wi, buffer_bytes, x)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }
    return CHEETAH_SUCCESS;
}

// Reject workspace overlapping the live CheetahPlan in cheetah_plan_verify() while strictly
// preserving Step 2-7 error precedence (hot path: single O(1) range check).
CHEETAH_NOINLINE_NOVEC
CheetahResult validate_verify_plan_disjoint(const CheetahPlan* plan,
                                            size_t buffer_bytes,
                                            const void* const* original_data,
                                            const void* const* recovery_data,
                                            void* workspace,
                                            size_t workspace_bytes) noexcept {
    using namespace cheetah_core::overlap;
    if (validate_buffer_size_for_granularity(buffer_bytes, plan->granularity) != CHEETAH_SUCCESS ||
        plan->recovery_count == 0u || !plan->codec ||
        workspace == nullptr || workspace_bytes == 0u ||
        !is_aligned64(workspace) || !span_valid(workspace, workspace_bytes)) {
        return CHEETAH_SUCCESS;
    }
    const ByteSpan plan_span = make_span(plan, sizeof(CheetahPlan));
    const ByteSpan ws_span = make_span(workspace, workspace_bytes);
    if (!spans_overlap(plan_span, ws_span)) {
        return CHEETAH_SUCCESS;
    }
    // Cold path: workspace overlaps `plan`. Defer if any earlier Step 5/6/7 error takes
    // precedence (execute_plan_verify rejects those before touching workspace or plan).
    if (!plan->codec->describe_shard_ec().supports_verify) {
        return CHEETAH_SUCCESS;
    }
    const uint32_t K = plan->original_count;
    const uint32_t R = plan->recovery_count;
    ByteSpan orig_arr{};
    ByteSpan rec_arr{};
    if (!original_data || !recovery_data ||
        !ptr_array_span(original_data, K, orig_arr) ||
        !ptr_array_span(recovery_data, R, rec_arr)) {
        return CHEETAH_SUCCESS;
    }
    for (uint32_t j = 0u; j < K; ++j) {
        if (!original_data[j] ||
            !span_valid(original_data[j], buffer_bytes)) {
            return CHEETAH_SUCCESS;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (!recovery_data[r] ||
            !span_valid(recovery_data[r], buffer_bytes)) {
            return CHEETAH_SUCCESS;
        }
    }
    const size_t req_ws = plan->codec->verify_workspace_bytes(buffer_bytes);
    if (req_ws == kWorkspaceOverflow || workspace_bytes < req_ws) {
        return CHEETAH_SUCCESS;
    }
    return CHEETAH_INVALID_ARGUMENT;
}

// Reject writable shard buffers, workspace, out_report, or error_indices overlapping the
// live CheetahPlan in cheetah_plan_correct() while strictly preserving Step 2-7 error
// precedence (incl. Step 6 shard alignment and Step 7 workspace sizing).
CHEETAH_NOINLINE_NOVEC
CheetahResult validate_correct_plan_disjoint(const CheetahPlan* plan,
                                             size_t buffer_bytes,
                                             void* const* original_data,
                                             void* const* recovery_data,
                                             void* const* recovered_original,
                                             void* const* recovered_recovery,
                                             uint32_t correct_flags,
                                             CheetahErrorReport* out_report,
                                             void* workspace,
                                             size_t workspace_bytes) noexcept {
    using namespace cheetah_core::overlap;
    if (validate_buffer_size_for_granularity(buffer_bytes, plan->granularity) != CHEETAH_SUCCESS ||
        (correct_flags & ~uint32_t{3u}) != 0u) {
        return CHEETAH_SUCCESS;
    }

    ByteSpan rep_span{};
    ByteSpan idx_span{};
    if (out_report != nullptr) {
        if (!span_valid(out_report, sizeof(CheetahErrorReport)) ||
            out_report->struct_size != static_cast<uint32_t>(sizeof(CheetahErrorReport))) {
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

    if (R == 0u) {
        ByteSpan orig_arr{};
        if (!original_data || !ptr_array_span(original_data, K, orig_arr)) {
            return CHEETAH_SUCCESS;
        }
        for (uint32_t j = 0u; j < K; ++j) {
            if (original_data[j] != nullptr &&
                !span_valid(original_data[j], buffer_bytes)) {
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

    ByteSpan orig_arr{};
    ByteSpan rec_arr{};
    if (!original_data || !recovery_data ||
        !ptr_array_span(original_data, K, orig_arr) ||
        !ptr_array_span(recovery_data, R, rec_arr)) {
        return CHEETAH_SUCCESS;
    }
    uint32_t s_D = 0u;
    uint32_t s_P = 0u;
    for (uint32_t j = 0u; j < K; ++j) {
        if (original_data[j] == nullptr) {
            ++s_D;
        } else if (!span_valid(original_data[j], buffer_bytes)) {
            return CHEETAH_SUCCESS;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (recovery_data[r] == nullptr) {
            ++s_P;
        } else if (!span_valid(recovery_data[r], buffer_bytes)) {
            return CHEETAH_SUCCESS;
        }
    }

    // When s > R, execute_plan_correct writes ONLY `out_report` (never shards/workspace/indices).
    // Guard `plan` against `out_report` / `error_indices` BEFORE `write_report_failure`.
    if (s_D + s_P > R) {
        if (spans_overlap(plan_span, rep_span) || spans_overlap(plan_span, idx_span)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return CHEETAH_SUCCESS;
    }

    // When s <= R, execute_plan_correct writes ZERO bytes until ALL Step-6 destination checks
    // and Step-7 workspace checks pass. Validate Step-6 destinations first so BAD_ALIGNMENT
    // on erased destinations always takes precedence over plan-overlap diagnostics.
    const bool locate_only = (correct_flags & CHEETAH_CORRECT_LOCATE_ONLY) != 0u;
    const bool correct_all = (correct_flags & CHEETAH_CORRECT_ALL) != 0u;
    if (!locate_only) {
        if (s_D > 0u) {
            ByteSpan out_orig_arr{};
            if (!recovered_original || !ptr_array_span(recovered_original, K, out_orig_arr)) {
                return CHEETAH_SUCCESS;
            }
            for (uint32_t j = 0u; j < K; ++j) {
                if (original_data[j] == nullptr) {
                    if (!recovered_original[j] ||
                        !span_valid(recovered_original[j], buffer_bytes)) {
                        return CHEETAH_SUCCESS;
                    }
                }
            }
        }
        if (correct_all && s_P > 0u) {
            ByteSpan out_rec_arr{};
            if (!recovered_recovery || !ptr_array_span(recovered_recovery, R, out_rec_arr)) {
                return CHEETAH_SUCCESS;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                if (recovery_data[r] == nullptr) {
                    if (!recovered_recovery[r] ||
                        !span_valid(recovered_recovery[r], buffer_bytes)) {
                        return CHEETAH_SUCCESS;
                    }
                }
            }
        }
    }

    bool any_plan_overlap =
        spans_overlap(plan_span, rep_span) || spans_overlap(plan_span, idx_span);
    if (!any_plan_overlap && workspace != nullptr && workspace_bytes > 0u &&
        is_aligned64(workspace) && span_valid(workspace, workspace_bytes) &&
        spans_overlap(plan_span, make_span(workspace, workspace_bytes))) {
        any_plan_overlap = true;
    }
    if (!any_plan_overlap && !locate_only) {
        for (uint32_t j = 0u; j < K; ++j) {
            const void* p = original_data[j] ? original_data[j] : recovered_original[j];
            if (spans_overlap(plan_span, make_span(p, buffer_bytes))) {
                any_plan_overlap = true;
                break;
            }
        }
        if (!any_plan_overlap && correct_all) {
            for (uint32_t r = 0u; r < R; ++r) {
                const void* p = recovery_data[r] ? recovery_data[r] : recovered_recovery[r];
                if (spans_overlap(plan_span, make_span(p, buffer_bytes))) {
                    any_plan_overlap = true;
                    break;
                }
            }
        }
    }
    if (!any_plan_overlap) {
        return CHEETAH_SUCCESS;
    }

    // Cold path: a writable range overlaps `plan`. Preserve Step-7 workspace precedence
    // (INVALID_SIZE / NULL / BAD_ALIGNMENT / WORKSPACE_TOO_SMALL) before returning INVALID_ARGUMENT
    // (execute_plan_correct rejects those before writing a single byte!).
    size_t req_ws = 0u;
    if (!cheetah_core::shard_ec::layout_correct_workspace(plan->codec.get(), K, R, buffer_bytes,
                                                   req_ws) ||
        !workspace || !is_aligned64(workspace) ||
        !span_valid(workspace, workspace_bytes) ||
        workspace_bytes < req_ws) {
        return CHEETAH_SUCCESS;
    }
    return CHEETAH_INVALID_ARGUMENT;
}

}  // namespace

// ============================================================================
// Public C API Exports
// ============================================================================

extern "C" {

CHEETAH_EXPORT uint32_t cheetah_encode_work_count(uint32_t original_count,
                                                  uint32_t recovery_count) {
    if (validate_counts(original_count, recovery_count) != CHEETAH_SUCCESS ||
        recovery_count == 0u) {
        return 0u;
    }
    const uint32_t p2r = next_pow2_u32(recovery_count);
    const uint32_t p2n = next_pow2_u32(original_count + recovery_count);
    return std::min<uint32_t>(p2n, p2r * 2u);
}

CHEETAH_EXPORT uint32_t cheetah_decode_work_count(uint32_t original_count,
                                                  uint32_t recovery_count) {
    if (validate_counts(original_count, recovery_count) != CHEETAH_SUCCESS ||
        recovery_count == 0u) {
        return 0u;
    }
    return next_pow2_u32(original_count + recovery_count);
}

CHEETAH_EXPORT size_t cheetah_workspace_bytes(uint32_t original_count,
                                              uint32_t recovery_count,
                                              size_t buffer_bytes,
                                              const CheetahOptions* opts) {
    try {
        if (!cheetah_internal::is_initialized_ok()) {
            return 0u;
        }
        if (validate_counts(original_count, recovery_count) != CHEETAH_SUCCESS ||
            validate_buffer_bounds(buffer_bytes) != CHEETAH_SUCCESS) {
            return 0u;
        }
        CheetahOptions clean_opts{};
        if (validate_options(opts, clean_opts) != CHEETAH_SUCCESS) {
            return 0u;
        }
        const CheetahEngine canon_eng =
            (clean_opts.engine == CHEETAH_ENGINE_AUTO)
                ? ((recovery_count == 0u) ? CHEETAH_ENGINE_DIRECT
                                          : resolve_canonical_auto_engine(original_count, recovery_count))
                : clean_opts.engine;
        const uint64_t n_ws = static_cast<uint64_t>(original_count) + static_cast<uint64_t>(recovery_count);
        const uint8_t req_gran =
            (recovery_count == 0u || canon_eng == CHEETAH_ENGINE_GF256_LCH)
                ? uint8_t{1u}
                : ((canon_eng == CHEETAH_ENGINE_DIRECT)
                       ? ((n_ws <= 256u) ? uint8_t{1u} : uint8_t{2u})
                       : ((n_ws <= 65536u) ? uint8_t{2u} : uint8_t{4u}));
        if ((buffer_bytes % static_cast<size_t>(req_gran)) != 0u) {
            return 0u;
        }
        const size_t cache_hint =
            std::max<size_t>(size_t{64u}, (buffer_bytes + size_t{63u}) & ~size_t{63u});
        const CheetahOptions def = cheetah_options_default();
        if (clean_opts.engine == def.engine &&
            clean_opts.cpu_isa == def.cpu_isa &&
            clean_opts.num_threads == def.num_threads &&
            clean_opts.flags == def.flags) {
            std::shared_ptr<const CheetahPlan> plan;
            if (get_or_create_oneshot_plan(original_count, recovery_count, cache_hint,
                                           clean_opts, plan) != CHEETAH_SUCCESS) {
                return 0u;
            }
            return cheetah_plan_workspace_bytes(plan.get(), buffer_bytes);
        }
        // Non-default options (including num_threads != 1): compute workspace without
        // spawning OS worker threads or polluting the 1T one-shot plan cache.
        std::unique_ptr<CheetahPlan> tmp_plan;
        if (build_plan_internal(original_count, recovery_count, buffer_bytes,
                                clean_opts, tmp_plan, /*create_pool=*/false) != CHEETAH_SUCCESS) {
            return 0u;
        }
        return cheetah_plan_workspace_bytes(tmp_plan.get(), buffer_bytes);
    } catch (...) {
        return 0u;
    }
}

CHEETAH_EXPORT CheetahResult cheetah_plan_create(uint32_t original_count,
                                                 uint32_t recovery_count,
                                                 size_t buffer_bytes,
                                                 const CheetahOptions* opts,
                                                 CheetahPlan** out_plan) {
    try {
        if (!out_plan) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        *out_plan = nullptr;

        if (!cheetah_internal::is_initialized_ok()) {
            return CHEETAH_NOT_INITIALIZED;
        }
        CheetahResult rc = validate_counts(original_count, recovery_count);
        if (rc != CHEETAH_SUCCESS) return rc;

        rc = validate_buffer_bounds(buffer_bytes);
        if (rc != CHEETAH_SUCCESS) return rc;

        CheetahOptions clean_opts{};
        rc = validate_options(opts, clean_opts);
        if (rc != CHEETAH_SUCCESS) return rc;

        const uint32_t total_n = original_count + recovery_count;
        if ((clean_opts.engine == CHEETAH_ENGINE_GF256_LCH && total_n > 256u) ||
            (clean_opts.engine == CHEETAH_ENGINE_DIRECT && total_n > 65536u)) {
            return CHEETAH_UNSUPPORTED;
        }
        const CheetahEngine canon_eng =
            (clean_opts.engine == CHEETAH_ENGINE_AUTO)
                ? ((recovery_count == 0u) ? CHEETAH_ENGINE_DIRECT
                                          : resolve_canonical_auto_engine(original_count, recovery_count))
                : clean_opts.engine;
        const uint64_t n_ws = static_cast<uint64_t>(original_count) + static_cast<uint64_t>(recovery_count);
        const uint8_t req_gran =
            (recovery_count == 0u || canon_eng == CHEETAH_ENGINE_GF256_LCH)
                ? uint8_t{1u}
                : ((canon_eng == CHEETAH_ENGINE_DIRECT)
                       ? ((n_ws <= 256u) ? uint8_t{1u} : uint8_t{2u})
                       : ((n_ws <= 65536u) ? uint8_t{2u} : uint8_t{4u}));
        rc = validate_buffer_size_for_granularity(buffer_bytes, req_gran);
        if (rc != CHEETAH_SUCCESS) return rc;

        std::unique_ptr<CheetahPlan> plan;
        rc = build_plan_internal(original_count, recovery_count, buffer_bytes, clean_opts, plan);
        if (rc != CHEETAH_SUCCESS) return rc;

        *out_plan = plan.release();
        return CHEETAH_SUCCESS;
    } catch (const std::bad_alloc&) {
        return CHEETAH_OUT_OF_MEMORY;
    } catch (...) {
        return CHEETAH_INTERNAL_ERROR;
    }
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
    if (!plan->codec) return "NOOP_ZERO_RECOVERY";
    return plan->codec->name();
}

CHEETAH_EXPORT uint32_t cheetah_plan_original_count(const CheetahPlan* plan) {
    return plan ? plan->original_count : 0u;
}

CHEETAH_EXPORT uint32_t cheetah_plan_recovery_count(const CheetahPlan* plan) {
    return plan ? plan->recovery_count : 0u;
}

CHEETAH_EXPORT uint32_t cheetah_plan_num_threads(const CheetahPlan* plan) {
    return plan ? plan->num_threads : 0u;
}

CHEETAH_EXPORT size_t cheetah_plan_workspace_bytes(const CheetahPlan* plan,
                                                   size_t buffer_bytes) {
    try {
        if (!plan ||
            validate_buffer_size_for_granularity(buffer_bytes, plan->granularity) != CHEETAH_SUCCESS) {
            return 0u;
        }
        if (plan->recovery_count == 0u || !plan->codec) {
            return 0u;
        }
        const size_t prefix = plan->staging_prefix_bytes;
        const size_t raw_codec_ws = plan->codec->workspace_bytes(buffer_bytes);
        size_t codec_ws = 0u;
        size_t total = 0u;
        if (!checked_align64_sz(raw_codec_ws, codec_ws) ||
            !checked_add_sz(prefix, codec_ws, total)) {
            return 0u;
        }
        return total;
    } catch (...) {
        return 0u;
    }
}

CHEETAH_EXPORT CheetahResult cheetah_plan_encode(const CheetahPlan* plan,
                                                 size_t buffer_bytes,
                                                 const void* const* original_data,
                                                 void* const* recovery_data,
                                                 void* workspace,
                                                 size_t workspace_bytes) {
    if (!cheetah_internal::is_initialized_ok()) [[unlikely]] {
        return CHEETAH_NOT_INITIALIZED;
    }
    if (!plan) [[unlikely]] {
        return CHEETAH_INVALID_ARGUMENT;
    }
    CheetahResult rc = validate_buffer_size_for_granularity(buffer_bytes, plan->granularity);
    if (rc != CHEETAH_SUCCESS) [[unlikely]] return rc;

    // Small-geometry fused fastpath (K <= 64, 1 <= R <= 16): tail-call with 6 register args!
    if (plan->recovery_count > 0u && plan->codec &&
        plan->original_count <= 64u && plan->recovery_count <= 16u) [[likely]] {
        return encode_plan_small(plan, buffer_bytes, original_data, recovery_data,
                                 workspace, workspace_bytes);
    }

    try {
        if (plan->recovery_count == 0u || !plan->codec) {
            rc = stage_encode_ptrs(plan->original_count, 0u, buffer_bytes, original_data, nullptr,
                                   nullptr, nullptr);
            if (rc != CHEETAH_SUCCESS) return rc;
            if (!workspace && workspace_bytes > 0u) return CHEETAH_INVALID_ARGUMENT;
            if (workspace != nullptr && !is_aligned64(workspace)) return CHEETAH_BAD_ALIGNMENT;
            if (workspace != nullptr && !cheetah_core::overlap::span_valid(workspace, workspace_bytes)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            return CHEETAH_SUCCESS;
        }

        const size_t prefix = plan->staging_prefix_bytes;
        const size_t raw_codec_ws = plan->codec->workspace_bytes(buffer_bytes);
        size_t codec_ws = 0u;
        size_t req_ws = 0u;
        if (!checked_align64_sz(raw_codec_ws, codec_ws) ||
            !checked_add_sz(prefix, codec_ws, req_ws) || req_ws == 0u) [[unlikely]] {
            return CHEETAH_INVALID_SIZE;
        }

        // Large-K (K >= 4096): fuse pointer validation + disjointness into ONE parallel scan
        // and bypass the O(K) staging copy whenever the codec supports `encode_prevalidated`!
        if (plan->original_count >= 4096u) {
            PinnedThreadPool* const ap = plan->active_pool();
            std::unique_lock<std::mutex> lk;
            if (ap) {
                lk = std::unique_lock<std::mutex>(plan->pool_mutex);
            }
            rc = validate_encode_large_fused(plan, plan->original_count, plan->recovery_count,
                                             buffer_bytes, original_data, recovery_data,
                                             workspace, workspace_bytes, req_ws, ap);
            if (rc != CHEETAH_SUCCESS) return rc;

            uint8_t* ws_base = static_cast<uint8_t*>(workspace);
            uint8_t* codec_ws_ptr = (workspace_bytes > prefix) ? (ws_base + prefix) : nullptr;
            const size_t codec_ws_len = workspace_bytes - prefix;
            NonOwningWorkspaceView view(codec_ws_ptr, codec_ws_len);

            CodecStatus st = plan->codec->encode_prevalidated(
                nullptr, original_data, nullptr, recovery_data, buffer_bytes, view.ws, ap);
            if (st != CodecStatus::UnsupportedConfig) {
                return map_codec_status(st);
            }

            // Fallback for codecs without direct `void*` prevalidated encode: stage in parallel!
            CheckedWorkspaceLayout stage_lay(ws_base, prefix);
            const uint8_t** staged_orig = stage_lay.alloc_array<const uint8_t*>(plan->original_count);
            uint8_t** staged_rec = stage_lay.alloc_array<uint8_t*>(plan->recovery_count);
            if (stage_lay.overflow) {
                return CHEETAH_INTERNAL_ERROR;
            }
            const uint32_t K = plan->original_count;
            if (ap && ap->num_threads() > 1u) {
                const uint32_t W = std::min<uint32_t>(ap->num_threads(), 256u);
                ap->dispatch_subset(W, [&](uint32_t rank, uint32_t nw, const ThreadContext&) noexcept {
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
            for (uint32_t r = 0u; r < plan->recovery_count; ++r) {
                staged_rec[r] = static_cast<uint8_t*>(recovery_data[r]);
            }
            st = plan->codec->encode(staged_orig, staged_rec, buffer_bytes, view.ws, ap);
            return map_codec_status(st);
        }

        // Preserve strict shard-pointer / alignment precedence before workspace validation.
        // For small K, R <= 64, stage directly into hot stack arrays in pass 1 (0 bytes written
        // to workspace before disjointness succeeds, and 0 redundant copy loop after!).
        rc = stage_encode_ptrs(plan->original_count, plan->recovery_count, buffer_bytes,
                               original_data, recovery_data, nullptr, nullptr);
        if (rc != CHEETAH_SUCCESS) return rc;

        if (!workspace) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (!is_aligned64(workspace)) {
            return CHEETAH_BAD_ALIGNMENT;
        }
        if (!cheetah_core::overlap::span_valid(workspace, workspace_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (workspace_bytes < req_ws) {
            return CHEETAH_WORKSPACE_TOO_SMALL;
        }

        // Validate zero overlap BEFORE writing a single byte into workspace or parity!
        rc = validate_encode_disjoint(plan, plan->original_count, plan->recovery_count,
                                      buffer_bytes, original_data, recovery_data,
                                      workspace, workspace_bytes);
        if (rc != CHEETAH_SUCCESS) return rc;

        uint8_t* ws_base = static_cast<uint8_t*>(workspace);
        CheckedWorkspaceLayout stage_lay(ws_base, prefix);
        const uint8_t** staged_orig = stage_lay.alloc_array<const uint8_t*>(plan->original_count);
        uint8_t** staged_rec = stage_lay.alloc_array<uint8_t*>(plan->recovery_count);
        if (stage_lay.overflow) {
            return CHEETAH_INTERNAL_ERROR;
        }
        for (uint32_t i = 0u; i < plan->original_count; ++i) {
            staged_orig[i] = static_cast<const uint8_t*>(original_data[i]);
        }
        for (uint32_t r = 0u; r < plan->recovery_count; ++r) {
            staged_rec[r] = static_cast<uint8_t*>(recovery_data[r]);
        }

        uint8_t* codec_ws_ptr = (workspace_bytes > prefix) ? (ws_base + prefix) : nullptr;
        const size_t codec_ws_len = workspace_bytes - prefix;
        NonOwningWorkspaceView view(codec_ws_ptr, codec_ws_len);

        CodecStatus st = CodecStatus::Ok;
        if (PinnedThreadPool* ap = plan->active_pool()) {
            std::lock_guard<std::mutex> lk(plan->pool_mutex);
            st = plan->codec->encode_prevalidated(staged_orig, original_data, staged_rec,
                                                  recovery_data, buffer_bytes, view.ws, ap);
            if (st == CodecStatus::UnsupportedConfig) {
                st = plan->codec->encode(staged_orig, staged_rec, buffer_bytes, view.ws, ap);
            }
        } else {
            st = plan->codec->encode_prevalidated(staged_orig, original_data, staged_rec,
                                                  recovery_data, buffer_bytes, view.ws, nullptr);
            if (st == CodecStatus::UnsupportedConfig) {
                st = plan->codec->encode(staged_orig, staged_rec, buffer_bytes, view.ws, nullptr);
            }
        }
        return map_codec_status(st);
    } catch (const std::bad_alloc&) {
        return CHEETAH_OUT_OF_MEMORY;
    } catch (...) {
        return CHEETAH_INTERNAL_ERROR;
    }
}

static CheetahResult plan_decode_ex_impl(const CheetahPlan* plan,
                                         size_t buffer_bytes,
                                         const void* const* original_data,
                                         const void* const* recovery_data,
                                         void* const* recovered_original,
                                         void* const* recovered_recovery,
                                         uint32_t decode_flags,
                                         void* workspace,
                                         size_t workspace_bytes) {
    try {
        if (!cheetah_internal::is_initialized_ok()) {
            return CHEETAH_NOT_INITIALIZED;
        }
        if (!plan) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (decode_flags != CHEETAH_DECODE_DATA_ONLY && decode_flags != CHEETAH_DECODE_ALL) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        CheetahResult rc = validate_buffer_size_for_granularity(buffer_bytes, plan->granularity);
        if (rc != CHEETAH_SUCCESS) return rc;

        const uint32_t K = plan->original_count;
        const uint32_t R = plan->recovery_count;
        const uint32_t N = plan->total_count;
        const bool recover_all = (decode_flags == CHEETAH_DECODE_ALL);

        // Fastpath: recovery_count == 0 (verify all originals exist and workspace valid).
        if (R == 0u || !plan->codec) {
            cheetah_core::overlap::ByteSpan orig_arr{};
            if (!original_data || !cheetah_core::overlap::ptr_array_span(original_data, K, orig_arr)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            for (uint32_t i = 0u; i < K; ++i) {
                if (!original_data[i]) return CHEETAH_NEED_MORE_DATA;
                if (!cheetah_core::overlap::span_valid(original_data[i], buffer_bytes)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
            if (!workspace && workspace_bytes > 0u) return CHEETAH_INVALID_ARGUMENT;
            if (workspace != nullptr && !is_aligned64(workspace)) return CHEETAH_BAD_ALIGNMENT;
            if (workspace != nullptr && !cheetah_core::overlap::span_valid(workspace, workspace_bytes)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            return CHEETAH_SUCCESS;
        }

        // Validate shard pointers, 64B alignment, s > R (NEED_MORE_DATA), and
        // required recovery destinations BEFORE workspace validation (matching encode & correct!).
        // For N <= 64, stage directly into hot stack arrays (0 workspace writes before disjointness!).
        uint32_t lost_orig = 0u;
        uint32_t lost_rec = 0u;
        rc = stage_decode_ptrs(K, R, buffer_bytes, original_data, recovery_data,
                               recovered_original, recovered_recovery, recover_all,
                               nullptr, nullptr, lost_orig, lost_rec);
        if (rc != CHEETAH_SUCCESS) return rc;

        size_t prefix = 0u;
        if (!checked_staging_prefix_bytes(K, R, prefix)) {
            return CHEETAH_INVALID_SIZE;
        }
        const size_t raw_codec_ws = plan->codec->workspace_bytes(buffer_bytes);
        size_t codec_ws = 0u;
        size_t req_ws = 0u;
        if (!checked_align64_sz(raw_codec_ws, codec_ws) ||
            !checked_add_sz(prefix, codec_ws, req_ws) || req_ws == 0u) {
            return CHEETAH_INVALID_SIZE;
        }
        if (!workspace) return CHEETAH_INVALID_ARGUMENT;
        if (!is_aligned64(workspace)) return CHEETAH_BAD_ALIGNMENT;
        if (!cheetah_core::overlap::span_valid(workspace, workspace_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (workspace_bytes < req_ws) return CHEETAH_WORKSPACE_TOO_SMALL;

        // Validate zero overlap BEFORE writing a single byte into workspace or outputs!
        rc = validate_decode_disjoint(plan, K, R, buffer_bytes,
                                      original_data, recovery_data,
                                      recovered_original, recovered_recovery,
                                      recover_all, lost_orig, lost_rec,
                                      workspace, workspace_bytes);
        if (rc != CHEETAH_SUCCESS) return rc;

        if (lost_orig == 0u && (!recover_all || lost_rec == 0u)) {
            return CHEETAH_SUCCESS;
        }

        uint8_t* ws_base = static_cast<uint8_t*>(workspace);
        CheckedWorkspaceLayout stage_lay(ws_base, prefix);
        uint8_t** staged_shards = stage_lay.alloc_array<uint8_t*>(N);
        uint8_t* staged_mask = stage_lay.alloc_array<uint8_t>(N);
        if (stage_lay.overflow) {
            return CHEETAH_INTERNAL_ERROR;
        }
        for (uint32_t i = 0u; i < K; ++i) {
            if (original_data[i]) {
                staged_shards[i] = const_cast<uint8_t*>(static_cast<const uint8_t*>(original_data[i]));
                staged_mask[i] = 0u;
            } else {
                staged_shards[i] = static_cast<uint8_t*>(recovered_original[i]);
                staged_mask[i] = 1u;
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            const uint32_t idx = K + r;
            if (recovery_data[r]) {
                staged_shards[idx] = const_cast<uint8_t*>(static_cast<const uint8_t*>(recovery_data[r]));
                staged_mask[idx] = 0u;
            } else if (recover_all) {
                staged_shards[idx] = static_cast<uint8_t*>(recovered_recovery[r]);
                staged_mask[idx] = 1u;
            } else {
                staged_shards[idx] = nullptr;
                staged_mask[idx] = 1u;
            }
        }

        uint8_t* codec_ws_ptr = (workspace_bytes > prefix) ? (ws_base + prefix) : nullptr;
        NonOwningWorkspaceView view(codec_ws_ptr, workspace_bytes - prefix);
        const DecodeMode mode = recover_all ? DecodeMode::RecoverAllErased : DecodeMode::RecoverDataOnly;

        CodecStatus st = CodecStatus::Ok;
        if (PinnedThreadPool* ap = plan->active_pool()) {
            std::lock_guard<std::mutex> lk(plan->pool_mutex);
            st = plan->codec->decode(staged_shards, staged_mask, buffer_bytes, view.ws,
                                     ap, mode);
        } else {
            st = plan->codec->decode(staged_shards, staged_mask, buffer_bytes, view.ws,
                                     nullptr, mode);
        }
        return map_codec_status(st);
    } catch (const std::bad_alloc&) {
        return CHEETAH_OUT_OF_MEMORY;
    } catch (...) {
        return CHEETAH_INTERNAL_ERROR;
    }
}

CHEETAH_EXPORT CheetahResult cheetah_plan_decode_ex(const CheetahPlan* plan,
                                                    size_t buffer_bytes,
                                                    const void* const* original_data,
                                                    const void* const* recovery_data,
                                                    void* const* recovered_original,
                                                    void* const* recovered_recovery,
                                                    uint32_t decode_flags,
                                                    void* workspace,
                                                    size_t workspace_bytes) {
    return plan_decode_ex_impl(plan, buffer_bytes, original_data, recovery_data,
                               recovered_original, recovered_recovery, decode_flags,
                               workspace, workspace_bytes);
}

CHEETAH_EXPORT CheetahResult cheetah_plan_decode(const CheetahPlan* plan,
                                                 size_t buffer_bytes,
                                                 const void* const* original_data,
                                                 const void* const* recovery_data,
                                                 void* const* recovered_original,
                                                 void* workspace,
                                                 size_t workspace_bytes) {
    return plan_decode_ex_impl(plan, buffer_bytes, original_data, recovery_data,
                               recovered_original, nullptr, CHEETAH_DECODE_DATA_ONLY,
                               workspace, workspace_bytes);
}

CHEETAH_EXPORT size_t cheetah_plan_verify_workspace_bytes(const CheetahPlan* plan,
                                                          size_t buffer_bytes) {
    try {
        if (!plan) return 0u;
        size_t req = 0u;
        if (!cheetah_core::shard_ec::layout_verify_workspace(
                plan->codec.get(), plan->original_count, plan->recovery_count, buffer_bytes, req)) {
            return 0u;
        }
        return req;
    } catch (...) {
        return 0u;
    }
}

CHEETAH_EXPORT CheetahResult cheetah_plan_verify(const CheetahPlan* plan,
                                                 size_t buffer_bytes,
                                                 const void* const* original_data,
                                                 const void* const* recovery_data,
                                                 void* workspace,
                                                 size_t workspace_bytes) {
    try {
        if (!cheetah_internal::is_initialized_ok()) {
            return CHEETAH_NOT_INITIALIZED;
        }
        if (!plan) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        // Reject workspace overlapping the live CheetahPlan (preserving Step 2-7 precedence).
        const CheetahResult plan_chk = validate_verify_plan_disjoint(
            plan, buffer_bytes, original_data, recovery_data, workspace, workspace_bytes);
        if (plan_chk != CHEETAH_SUCCESS) {
            return plan_chk;
        }
        if (PinnedThreadPool* ap = plan->active_pool()) {
            std::lock_guard<std::mutex> lk(plan->pool_mutex);
            return cheetah_core::shard_ec::execute_plan_verify(
                plan->codec.get(), plan->original_count, plan->recovery_count,
                plan->resolved_engine, plan->resolved_isa, buffer_bytes,
                original_data, recovery_data, workspace, workspace_bytes, ap);
        }
        return cheetah_core::shard_ec::execute_plan_verify(
            plan->codec.get(), plan->original_count, plan->recovery_count,
            plan->resolved_engine, plan->resolved_isa, buffer_bytes,
            original_data, recovery_data, workspace, workspace_bytes, nullptr);
    } catch (const std::bad_alloc&) {
        return CHEETAH_OUT_OF_MEMORY;
    } catch (...) {
        return CHEETAH_INTERNAL_ERROR;
    }
}

CHEETAH_EXPORT size_t cheetah_plan_correct_workspace_bytes(const CheetahPlan* plan,
                                                           size_t buffer_bytes) {
    try {
        if (!plan) return 0u;
        size_t req = 0u;
        if (!cheetah_core::shard_ec::layout_correct_workspace(
                plan->codec.get(), plan->original_count, plan->recovery_count, buffer_bytes, req)) {
            return 0u;
        }
        return req;
    } catch (...) {
        return 0u;
    }
}

namespace {

CHEETAH_NOINLINE
CheetahResult preflight_plan_correct_leaf(const CheetahPlan* plan,
                                          size_t buffer_bytes,
                                          void* const* original_data,
                                          void* const* recovery_data,
                                          void* const* recovered_original,
                                          void* const* recovered_recovery,
                                          uint32_t correct_flags,
                                          CheetahErrorReport* out_report,
                                          void* workspace,
                                          size_t workspace_bytes,
                                          PinnedThreadPool*& out_pool) noexcept {
    out_pool = nullptr;
    if (!cheetah_internal::is_initialized_ok()) {
        return CHEETAH_NOT_INITIALIZED;
    }
    if (!plan) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const CheetahResult plan_chk = validate_correct_plan_disjoint(
        plan, buffer_bytes, original_data, recovery_data, recovered_original,
        recovered_recovery, correct_flags, out_report, workspace, workspace_bytes);
    if (plan_chk != CHEETAH_SUCCESS) {
        return plan_chk;
    }
    out_pool = plan->active_pool();
    return CHEETAH_SUCCESS;
}

static inline CheetahResult plan_correct_impl(const CheetahPlan* plan,
                                              size_t buffer_bytes,
                                              void* const* original_data,
                                              void* const* recovery_data,
                                              void* const* recovered_original,
                                              void* const* recovered_recovery,
                                              uint32_t correct_flags,
                                              CheetahErrorReport* out_report,
                                              void* workspace,
                                              size_t workspace_bytes) {
    try {
        PinnedThreadPool* ap = nullptr;
        const CheetahResult prc = preflight_plan_correct_leaf(
            plan, buffer_bytes, original_data, recovery_data, recovered_original,
            recovered_recovery, correct_flags, out_report, workspace, workspace_bytes, ap);
        if (prc != CHEETAH_SUCCESS) {
            return prc;
        }
        if (ap != nullptr) {
            std::lock_guard<std::mutex> lk(plan->pool_mutex);
            return cheetah_core::shard_ec::execute_plan_correct(
                plan->codec.get(), plan->original_count, plan->recovery_count,
                plan->resolved_engine, plan->resolved_isa, buffer_bytes,
                original_data, recovery_data, recovered_original, recovered_recovery,
                correct_flags, out_report, workspace, workspace_bytes, ap);
        }
        return cheetah_core::shard_ec::execute_plan_correct(
            plan->codec.get(), plan->original_count, plan->recovery_count,
            plan->resolved_engine, plan->resolved_isa, buffer_bytes,
            original_data, recovery_data, recovered_original, recovered_recovery,
            correct_flags, out_report, workspace, workspace_bytes, nullptr);
    } catch (const std::bad_alloc&) {
        return CHEETAH_OUT_OF_MEMORY;
    } catch (...) {
        return CHEETAH_INTERNAL_ERROR;
    }
}

}  // namespace

CHEETAH_EXPORT CheetahResult cheetah_plan_locate(const CheetahPlan* plan,
                                                 size_t buffer_bytes,
                                                 const void* const* original_data,
                                                 const void* const* recovery_data,
                                                 CheetahErrorReport* out_report,
                                                 void* workspace,
                                                 size_t workspace_bytes) {
    return plan_correct_impl(
        plan, buffer_bytes,
        const_cast<void* const*>(original_data),
        const_cast<void* const*>(recovery_data),
        nullptr, nullptr, CHEETAH_CORRECT_LOCATE_ONLY,
        out_report, workspace, workspace_bytes);
}

CHEETAH_EXPORT CheetahResult cheetah_plan_correct(const CheetahPlan* plan,
                                                  size_t buffer_bytes,
                                                  void* const* original_data,
                                                  void* const* recovery_data,
                                                  void* const* recovered_original,
                                                  void* const* recovered_recovery,
                                                  uint32_t correct_flags,
                                                  CheetahErrorReport* out_report,
                                                  void* workspace,
                                                  size_t workspace_bytes) {
    return plan_correct_impl(
        plan, buffer_bytes, original_data, recovery_data,
        recovered_original, recovered_recovery, correct_flags,
        out_report, workspace, workspace_bytes);
}

CHEETAH_EXPORT CheetahResult cheetah_encode(size_t buffer_bytes,
                                            uint32_t original_count,
                                            uint32_t recovery_count,
                                            const void* const* original_data,
                                            void* const* recovery_data,
                                            void* workspace,
                                            size_t workspace_bytes) {
    try {
        if (!cheetah_internal::is_initialized_ok()) {
            return CHEETAH_NOT_INITIALIZED;
        }
        CheetahResult rc = validate_counts(original_count, recovery_count);
        if (rc != CHEETAH_SUCCESS) return rc;
        const CheetahEngine canon_eng =
            (recovery_count == 0u) ? CHEETAH_ENGINE_DIRECT
                                   : resolve_canonical_auto_engine(original_count, recovery_count);
        const uint64_t n_tot = static_cast<uint64_t>(original_count) + static_cast<uint64_t>(recovery_count);
        const uint8_t req_gran =
            (recovery_count == 0u || canon_eng == CHEETAH_ENGINE_GF256_LCH)
                ? uint8_t{1u}
                : ((canon_eng == CHEETAH_ENGINE_DIRECT)
                       ? ((n_tot <= 256u) ? uint8_t{1u} : uint8_t{2u})
                       : ((n_tot <= 65536u) ? uint8_t{2u} : uint8_t{4u}));
        rc = validate_buffer_size_for_granularity(buffer_bytes, req_gran);
        if (rc != CHEETAH_SUCCESS) return rc;

        const CheetahOptions opts = cheetah_options_default();
        const size_t cache_hint =
            std::max<size_t>(size_t{64u}, (buffer_bytes + size_t{63u}) & ~size_t{63u});
        std::shared_ptr<const CheetahPlan> plan;
        rc = get_or_create_oneshot_plan(original_count, recovery_count, cache_hint, opts, plan);
        if (rc != CHEETAH_SUCCESS) return rc;

        return cheetah_plan_encode(plan.get(), buffer_bytes, original_data, recovery_data,
                                   workspace, workspace_bytes);
    } catch (const std::bad_alloc&) {
        return CHEETAH_OUT_OF_MEMORY;
    } catch (...) {
        return CHEETAH_INTERNAL_ERROR;
    }
}

CHEETAH_EXPORT CheetahResult cheetah_decode(size_t buffer_bytes,
                                            uint32_t original_count,
                                            uint32_t recovery_count,
                                            const void* const* original_data,
                                            const void* const* recovery_data,
                                            void* const* recovered_original,
                                            void* workspace,
                                            size_t workspace_bytes) {
    try {
        if (!cheetah_internal::is_initialized_ok()) {
            return CHEETAH_NOT_INITIALIZED;
        }
        CheetahResult rc = validate_counts(original_count, recovery_count);
        if (rc != CHEETAH_SUCCESS) return rc;
        const CheetahEngine canon_eng =
            (recovery_count == 0u) ? CHEETAH_ENGINE_DIRECT
                                   : resolve_canonical_auto_engine(original_count, recovery_count);
        const uint64_t n_tot = static_cast<uint64_t>(original_count) + static_cast<uint64_t>(recovery_count);
        const uint8_t req_gran =
            (recovery_count == 0u || canon_eng == CHEETAH_ENGINE_GF256_LCH)
                ? uint8_t{1u}
                : ((canon_eng == CHEETAH_ENGINE_DIRECT)
                       ? ((n_tot <= 256u) ? uint8_t{1u} : uint8_t{2u})
                       : ((n_tot <= 65536u) ? uint8_t{2u} : uint8_t{4u}));
        rc = validate_buffer_size_for_granularity(buffer_bytes, req_gran);
        if (rc != CHEETAH_SUCCESS) return rc;

        const CheetahOptions opts = cheetah_options_default();
        const size_t cache_hint =
            std::max<size_t>(size_t{64u}, (buffer_bytes + size_t{63u}) & ~size_t{63u});
        std::shared_ptr<const CheetahPlan> plan;
        rc = get_or_create_oneshot_plan(original_count, recovery_count, cache_hint, opts, plan);
        if (rc != CHEETAH_SUCCESS) return rc;

        return cheetah_plan_decode(plan.get(), buffer_bytes, original_data, recovery_data,
                                   recovered_original, workspace, workspace_bytes);
    } catch (const std::bad_alloc&) {
        return CHEETAH_OUT_OF_MEMORY;
    } catch (...) {
        return CHEETAH_INTERNAL_ERROR;
    }
}


CHEETAH_EXPORT size_t cheetah_plan_granularity(const CheetahPlan* plan) {
    return plan ? static_cast<size_t>(plan->granularity) : 0u;
}

CHEETAH_EXPORT size_t cheetah_plan_update_workspace_bytes(const CheetahPlan* plan,
                                                          size_t buffer_bytes,
                                                          uint32_t num_updates) {
    if (!plan) return 0u;
    return cheetah_core::parity_update::layout_update_workspace(
        plan->codec.get(), plan->original_count, plan->recovery_count,
        plan->granularity, buffer_bytes, num_updates);
}

CHEETAH_EXPORT CheetahResult cheetah_plan_update_parity(const CheetahPlan* plan,
                                                        size_t buffer_bytes,
                                                        uint32_t original_index,
                                                        const void* old_data,
                                                        const void* new_data,
                                                        void* const* recovery_data,
                                                        void* workspace,
                                                        size_t workspace_bytes) {
    if (!cheetah_internal::is_initialized_ok()) {
        return CHEETAH_NOT_INITIALIZED;
    }
    if (!plan) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    PinnedThreadPool* const ap = plan->active_pool();
    return cheetah_core::parity_update::execute_plan_update_parity(
        plan->codec.get(), cheetah_core::overlap::make_span(plan, sizeof(CheetahPlan)),
        plan->original_count, plan->recovery_count, plan->granularity,
        plan->resolved_engine, plan->resolved_isa,
        plan->update_col_cache.data(), plan->update_col_cache.size(),
        buffer_bytes, original_index, old_data, new_data, recovery_data,
        workspace, workspace_bytes, ap, ap ? &plan->pool_mutex : nullptr);
}

CHEETAH_EXPORT CheetahResult cheetah_plan_update_parity_delta(const CheetahPlan* plan,
                                                              size_t buffer_bytes,
                                                              uint32_t original_index,
                                                              const void* delta,
                                                              void* const* recovery_data,
                                                              void* workspace,
                                                              size_t workspace_bytes) {
    if (!cheetah_internal::is_initialized_ok()) {
        return CHEETAH_NOT_INITIALIZED;
    }
    if (!plan) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    PinnedThreadPool* const ap = plan->active_pool();
    return cheetah_core::parity_update::execute_plan_update_parity_delta(
        plan->codec.get(), cheetah_core::overlap::make_span(plan, sizeof(CheetahPlan)),
        plan->original_count, plan->recovery_count, plan->granularity,
        plan->resolved_engine, plan->resolved_isa,
        plan->update_col_cache.data(), plan->update_col_cache.size(),
        buffer_bytes, original_index, delta, recovery_data,
        workspace, workspace_bytes, ap, ap ? &plan->pool_mutex : nullptr);
}

CHEETAH_EXPORT CheetahResult cheetah_plan_update_parity_batch(const CheetahPlan* plan,
                                                              size_t buffer_bytes,
                                                              uint32_t num_updates,
                                                              const CheetahParityUpdate* updates,
                                                              void* const* recovery_data,
                                                              void* workspace,
                                                              size_t workspace_bytes) {
    if (!cheetah_internal::is_initialized_ok()) {
        return CHEETAH_NOT_INITIALIZED;
    }
    if (!plan) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    PinnedThreadPool* const ap = plan->active_pool();
    return cheetah_core::parity_update::execute_plan_update_parity_batch(
        plan->codec.get(), cheetah_core::overlap::make_span(plan, sizeof(CheetahPlan)),
        plan->original_count, plan->recovery_count, plan->granularity,
        plan->resolved_engine, plan->resolved_isa,
        plan->update_col_cache.data(), plan->update_col_cache.size(),
        buffer_bytes, num_updates, updates, recovery_data,
        workspace, workspace_bytes, ap, ap ? &plan->pool_mutex : nullptr);
}

}
