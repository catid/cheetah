#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/codec_api.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"

namespace cheetah_core {

// ============================================================================
// Regime 2B (> 2^8): Pre-Folded Subfield-Collapsed Quadratic Tower LCH-AFFT
//   GF(2^16) = GF(2^8)[u] / (u^2 + u + alpha), Tr(alpha) = 1
//
// Features:
//   - Canonical PhiLCH16 unified phi_8-invariant Cantor basis (8 pure-GF(2^8)
//     plane-decoupled subfield stages + <= 8 L1d-resident GF(2^16) tower stages)
//     AND full support for arbitrary ordered F_2-bases, all 128 valid alphas,
//     arbitrary affine_shift gamma, and optional invertible GL_8(F_2) conjugation
//     (directly supporting all 80 Level-1 bases in algebraic_search.hpp).
//   - Zero-shuffle 64B ALTMAP fastpath (`use_planar_layout == true`: [32B lo | 32B hi])
//     and in-lane 64B deinterleave/interleave (`use_planar_layout == false`).
//   - Spill-free VEX AVX2 + GFNI kernels (strictly ymm0..ymm15, zero AVX-512):
//     * Pure-GF(2^8) Subfield Radix-8 (3 stages/pass), 2-plane Radix-4,
//       Stage-Decoupled Depth-1 F_4 Radix-4, and Radix-2.
//     * Pre-folded 3-vgf2p8mulb GF(2^16) Tower Radix-2 (all 15 TwiddleKind loci),
//       2-stage fused Cantor Radix-4, and Stage-Decoupled Depth-1 F_4 Radix-4.
//   - Full 3-profile systematic RS (`HighRate -> LowRate -> MidRateFull`,
//     N = 1..65,536, incl. full-domain mid-rate such as (65536, 40000, 25536)),
//     O(N_par log N_par) active-parent FWHT locator, IT2026 Alg 4 & Alg 5,
//     general-basis formal derivative, cache-oblivious L1d/L2 sub-FFT fusion,
//     prefetch/unroll/NT-store tuning, and 1..128T PinnedThreadPool dispatch.
// ============================================================================

enum class LCHProfile : uint8_t {
    Auto = 0,
    HighRate = 1,
    LowRate = 2,
    MidRateFull = 3
};

// Build a canonical PhiLCH16 ScheduleConfig (unified phi_8-invariant Cantor basis:
// v[0..7] = cb8, v[8..15] = u * cb8, affine_shift = 0, 8 pure-GF(2^8) subfield stages).
ScheduleConfig make_default_regime2b_config(
    uint32_t N,
    uint32_t K,
    uint8_t tower_alpha = kDefaultTowerAlpha,
    bool use_planar_layout = true,
    StageRadix primary_radix = StageRadix::Radix8,
    ParallelStrategy strategy = ParallelStrategy::ShardChunkParallel,
    uint32_t num_threads = 1,
    uint32_t chunk_bytes = 4096);

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
namespace avx512_backend {
#endif

class Regime2BTowerLCH final : public IErasureCodec {
public:
    explicit Regime2BTowerLCH(const ScheduleConfig& config,
                              bool use_nt_stores = false,
                              LCHProfile force_profile = LCHProfile::Auto);
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((visibility("hidden")))
#endif
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((visibility("hidden")))
#endif
    ~Regime2BTowerLCH() override;

    Regime2BTowerLCH(const Regime2BTowerLCH&) = delete;
    Regime2BTowerLCH& operator=(const Regime2BTowerLCH&) = delete;

    const char* name() const noexcept override { return "Regime2B_TowerLCH_GF65536"; }
    overlap::ByteSpan object_span() const noexcept override {
        return overlap::make_span(this, sizeof(*this));
    }
    CodecFamily family() const noexcept override { return CodecFamily::Regime2B_TowerLCH; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }
    bool preflight_wire_info(size_t& out_pkt) const noexcept override {
        if (cfg_.M == 0u) { out_pkt = 0u; return false; }
        out_pkt = 64u;
        return true;
    }

    size_t workspace_bytes(size_t shard_bytes) const noexcept override;
    size_t verify_workspace_bytes(size_t shard_bytes) const noexcept override;

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool = nullptr) const override;

    CodecStatus encode_prevalidated(const uint8_t* const* data_u8,
                                    const void* const* data_vp,
                                    uint8_t* const* par_u8,
                                    void* const* par_vp,
                                    size_t shard_bytes,
                                    CodecWorkspace& workspace,
                                    PinnedThreadPool* pool = nullptr) const override;

    CodecStatus decode(uint8_t* const* shards,
                       const uint8_t* erased_mask,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool = nullptr,
                       DecodeMode mode = DecodeMode::RecoverAllErased) const override;

    ShardECWireDescriptor describe_shard_ec() const noexcept override;

    CodecStatus verify_fused(const void* const* original_data,
                             const void* const* recovery_data,
                             size_t shard_bytes,
                             CodecWorkspace& workspace,
                             bool& out_match,
                             PinnedThreadPool* pool = nullptr,
                             bool prevalidated = false) const override;

    CodecStatus encode_slice_zero_null(const void* const* data_shards,
                                       size_t byte_offset,
                                       uint8_t* const* parity_out,
                                       size_t slice_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool = nullptr) const override;

    bool lch_block_fft(uint8_t* slab,
                       uint32_t block_idx,
                       size_t stride,
                       bool inverse,
                       PinnedThreadPool* pool = nullptr) const noexcept override;

    bool lch_subblock_fft(uint8_t* slab,
                          uint32_t sub_size,
                          uint32_t shift,
                          size_t stride,
                          bool inverse) const noexcept override;

    bool lch_formal_deriv(uint8_t* slab,
                          size_t stride,
                          PinnedThreadPool* pool = nullptr) const noexcept override;

    // Reusable opaque decode plan for zero-allocation steady-state decode (mirroring
    // UpstreamLeopard2Codec::DecodePlanHandle for apples-to-apples planned decode).
    struct DecodePlanHandle {
        struct Impl;
        std::unique_ptr<Impl> impl;
        DecodePlanHandle();
        ~DecodePlanHandle();
        DecodePlanHandle(DecodePlanHandle&&) noexcept;
        DecodePlanHandle& operator=(DecodePlanHandle&&) noexcept;
    };

    // Build a reusable immutable decode plan for a fixed erasure mask (0 allocs on execute).
    DecodePlanHandle create_decode_plan(const uint8_t* erased_mask) const;

    // Execute a prebuilt decode plan with 0 dynamic allocations and 0 per-call FWHT/locator work.
    CodecStatus decode_with_plan(const DecodePlanHandle& plan,
                                 uint8_t* const* shards,
                                 const uint8_t* erased_mask,
                                 size_t shard_bytes,
                                 CodecWorkspace& workspace,
                                 PinnedThreadPool* pool = nullptr,
                                 DecodeMode mode = DecodeMode::RecoverAllErased) const;

    // Evaluation points ordered [data_0..data_{K-1}, parity_0..parity_{M-1}] in GF(2^16).
    // When is_unshortened() is true and gl8_conjugation == identity, encode()/decode() match
    // ReferenceRSCodecGF65536(N, K, alpha, systematic_eval_points()) bit-for-bit!
    std::vector<uint16_t> systematic_eval_points() const;

    bool init_valid() const noexcept override;
    bool init_oom() const noexcept override { return oom_; }
    LCHProfile profile() const noexcept;
    bool is_unshortened() const noexcept;
    uint32_t parent_size() const noexcept;
    uint32_t block_size() const noexcept;
    uint32_t subfield_stage_count() const noexcept;
    bool use_nt_stores() const noexcept;

private:
    struct Impl;
    ScheduleConfig cfg_{};
    bool oom_ = false;
    std::unique_ptr<Impl> impl_;
};

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
}  // namespace avx512_backend
#endif

// Factory hook matching src/optimizer/level2_systems_hc.cpp (`make_regime2b_codec(sc)`).
std::unique_ptr<IErasureCodec> make_regime2b_codec(const ScheduleConfig& config, bool* out_oom = nullptr);

#if defined(CHEETAH_HAS_AVX512_GFNI)
std::unique_ptr<IErasureCodec> make_regime2b_codec_avx512(const ScheduleConfig& config, bool* out_oom = nullptr);
#endif

}  // namespace cheetah_core
