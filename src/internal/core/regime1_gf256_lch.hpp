#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/codec_api.hpp"
#include "core/gf256.hpp"

namespace cheetah_core {

// ============================================================================
// Regime 1 (N = 1..256): Native GF(2^8) (0x11D) Pruned/Truncated LCH-AFFT
//
// Features:
//   - Base field GF(2^8) = F_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) (0x11D),
//     accelerated via x86 VEX/EVEX GFNI vgf2p8affineqb (and Pascal-conjugated vgf2p8mulb).
//   - Arbitrary non-power-of-two N <= 256 and K (1 <= K <= N <= 256) with
//     full 3-profile systematic RS (`HighRate` / `M == 1` RAID-5 fastpath /
//     `LowRate` / `MidRateFull`, including `(256, 150, 106)`).
//   - Canonical Cantor-8 default basis (all 4 stage pairs F_4-decoupled,
//     all_unit_deriv == true) AND arbitrary ordered F_2/F_4 basis (v_0..v_7),
//     arbitrary affine_shift gamma in GF(2^8), and optional invertible
//     GL_8(F_2) ingress/egress vgf2p8affineqb conjugation.
//   - Spill-free VEX AVX2 + GFNI kernels (strictly ymm0..ymm15, zero EVEX,
//     zero inner-loop YMM stack spills):
//     * Radix-2 (specialized tw==0, tw==1, general; unroll {1,2,4}; prefetch)
//     * 2-stage fused Cantor Radix-4 (specialized tw02==0 vs general)
//     * Stage-Decoupled Depth-1 F_4 Radix-4 (hoisted twiddles + odd-alignment peel)
//     * 3-stage fused spill-free Radix-8 (3 stages in 1 memory pass!)
//   - L1d recursive sub-FFT fusion, chunk_bytes, NT stores, cached topology,
//     zero-allocation encode()/decode() via CodecWorkspace metadata prefix,
//     and workspace-adaptive 1..128T PinnedThreadPool dispatch
//     (SingleThread, ShardChunkParallel, ButterflyParallel, Hybrid2DCCD).
// ============================================================================

enum class Regime1Profile : uint8_t {
    Auto = 0,
    HighRate = 1,
    LowRate = 2,
    MidRateFull = 3
};

// Overflow-free check whether an N-shard Regime1 stripe fits comfortably in one 32 MiB CCD L3
// (~2 MiB working set budget per stripe).
inline bool fits_single_ccd_l3(uint32_t N, size_t shard_bytes) noexcept {
    return shard_bytes <= ((size_t{2u} << 20u) / std::max<uint32_t>(1u, N));
}

// Build a canonical Cantor-8 ScheduleConfig for Regime 1 (N = 1..256, GF(2^8)).
ScheduleConfig make_default_regime1_config(
    uint32_t N,
    uint32_t K,
    StageRadix primary_radix = StageRadix::Radix8,
    ParallelStrategy strategy = ParallelStrategy::ShardChunkParallel,
    uint32_t num_threads = 1,
    uint32_t chunk_bytes = 4096);

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
namespace avx512_backend {
#endif

class Regime1GF256LCH final : public IErasureCodec {
public:
    explicit Regime1GF256LCH(const ScheduleConfig& config,
                             bool use_nt_stores = false,
                             Regime1Profile force_profile = Regime1Profile::Auto);
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((visibility("hidden")))
#endif
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((visibility("hidden")))
#endif
    ~Regime1GF256LCH() override;

    Regime1GF256LCH(const Regime1GF256LCH&) = delete;
    Regime1GF256LCH& operator=(const Regime1GF256LCH&) = delete;

    const char* name() const noexcept override { return "Regime1_LCH_GF256"; }
    overlap::ByteSpan object_span() const noexcept override {
        return overlap::make_span(this, sizeof(*this));
    }
    CodecFamily family() const noexcept override { return CodecFamily::Regime1_LCH_GF256; }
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
    bool lch_block_scaled_ifft(uint8_t* dst_slab,
                               const uint8_t* syn_buf,
                               size_t syn_row_stride,
                               uint32_t R,
                               const uint8_t* lam_par,
                               size_t dst_stride) const noexcept override;
    bool lch_block_fft_emit(const uint8_t* src_slab,
                            uint32_t src_rows,
                            uint32_t block_idx,
                            size_t stride,
                            uint8_t* const* dst_ptrs,
                            const uint8_t* dst_scales,
                            uint64_t xor_mask) const noexcept override;
    bool lch_formal_deriv(uint8_t* slab,
                          size_t stride,
                          PinnedThreadPool* pool = nullptr) const noexcept override;

    // Evaluation points ordered [data_0..data_{K-1}, parity_0..parity_{M-1}] in GF(2^8).
    // When is_unshortened() is true and gl8_conjugation == identity, encode()/decode() match
    // ReferenceRSCodecGF256(N, K, systematic_eval_points()) bit-for-bit!
    std::vector<uint8_t> systematic_eval_points() const;

    Regime1Profile profile() const noexcept;
    bool is_unshortened() const noexcept;
    uint32_t parent_size() const noexcept;
    uint32_t block_size() const noexcept;
    uint32_t f4_pair_mask() const noexcept;
    bool use_nt_stores() const noexcept;
    bool init_valid() const noexcept override;
    bool init_oom() const noexcept override { return oom_; }
    bool query_aligned_spillover_u(uint32_t& out_u, bool avx512_only) const noexcept override;
    uint32_t aligned_spillover_u() const noexcept;
    bool set_aligned_spillover_u(uint32_t u) noexcept;
    void set_force_cauchy_spillover(bool force_cauchy) noexcept;

private:
    struct Impl;
    ScheduleConfig cfg_{};
    bool oom_ = false;
    std::unique_ptr<Impl> impl_;
};

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
}  // namespace avx512_backend
#endif

// Factory hook matching src/optimizer/level2_systems_hc.cpp (`make_regime1_codec(sc)`).
std::unique_ptr<IErasureCodec> make_regime1_codec(const ScheduleConfig& config, bool* out_oom = nullptr);
std::unique_ptr<IErasureCodec> make_regime1_codec_with_spill(
    const ScheduleConfig& config,
    bool force_cauchy_spillover,
    uint32_t aligned_u_override = 0u);
bool query_regime1_aligned_spillover_u(const IErasureCodec* codec, uint32_t& out_u) noexcept;

#if defined(CHEETAH_HAS_AVX512_GFNI)
std::unique_ptr<IErasureCodec> make_regime1_codec_avx512(const ScheduleConfig& config, bool* out_oom = nullptr);
std::unique_ptr<IErasureCodec> make_regime1_codec_avx512_with_spill(
    const ScheduleConfig& config,
    bool force_cauchy_spillover,
    uint32_t aligned_u_override = 0u);
bool query_regime1_avx512_aligned_spillover_u(const IErasureCodec* codec, uint32_t& out_u) noexcept;
#endif

}  // namespace cheetah_core
