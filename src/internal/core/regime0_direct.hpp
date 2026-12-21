#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/codec_api.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "core/nothrow_vec.hpp"

namespace cheetah_core {

// ============================================================================
// Regime 0: Fast Direct Erasure Coding Kernels (AVX2 + VEX GFNI)
//
// Specialized paths:
//   - N == 1 or R == 0 (M == 0): zero-copy no-op / aligned AVX2 memcpy helper
//   - R == 1 (M == 1): pure RAID-5 _mm256_xor_si256 multi-stream reduction
//   - R == 2 (M == 2, N <= 256): fused single-stream RAID-6 (P = XOR, Q = GFNI)
//   - General Regime 0: register-blocked Direct Cauchy / Vandermonde GFNI kernel
//     keeping 8-10 YMM accumulators live in registers while streaming each
//     source shard once from L1/L2 (zero inner-loop YMM spills).
// ============================================================================

// Aligned / unaligned AVX2 shard copy fastpath (64B-unrolled, zero spills).
void regime0_copy_shard_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept;

// Pure AVX2 RAID-5 multi-stream XOR reduction: dst[0..bytes) = XOR_{j=0..num_src-1} srcs[j].
void regime0_raid5_xor_avx2(uint8_t* dst,
                            const uint8_t* const* srcs,
                            uint32_t num_src,
                            size_t bytes) noexcept;

// Fused single-stream RAID-6 (P, Q) reduction over GF(2^8) (0x11D):
//   dst_p = XOR_j srcs[j],  dst_q = XOR_j gf256_mul(coefs_q[j], srcs[j]).
void regime0_raid6_pq_gfni(uint8_t* dst_p,
                           uint8_t* dst_q,
                           const uint8_t* const* srcs,
                           const uint8_t* coefs_q,
                           uint32_t num_src,
                           size_t bytes) noexcept;

// Register-blocked GF(2^8) GFNI matrix-vector multiply over shards:
//   dsts[r] = XOR_{j=0..num_src-1} gf256_mul(mat[r * num_src + j], srcs[j])
//   for r in [0, num_dst). Keeps 10 YMM accumulators live per tile (zero spills).
void regime0_matmul_gf256_gfni(uint8_t* const* dsts,
                               uint32_t num_dst,
                               const uint8_t* const* srcs,
                               uint32_t num_src,
                               const uint8_t* row_major_mat,
                               size_t bytes,
                               size_t chunk_bytes = 4096) noexcept;

// Register-blocked GF(2^16) planar quadratic-tower GFNI matrix-vector multiply:
//   Pre-folds each w = mat[r * num_src + j] into (k0, k1, k2) (3 vgf2p8mulb)
//   and keeps 8-10 planar YMM accumulators live per tile (zero spills).
//   bytes must be a multiple of 64.
//   If planar_altmap == true: each 64B block is [32 lo bytes | 32 hi bytes] (zero shuffle).
//   If planar_altmap == false: each 64B block is 32 interleaved uint16_t symbols.
void regime0_matmul_gf65536_gfni(uint8_t* const* dsts,
                                 uint32_t num_dst,
                                 const uint8_t* const* srcs,
                                 uint32_t num_src,
                                 const uint16_t* row_major_mat,
                                 uint8_t alpha,
                                 size_t bytes,
                                 bool planar_altmap = true,
                                 size_t chunk_bytes = 4096) noexcept;

// ============================================================================
// Systematic Regime 0 Codecs implementing IErasureCodec
// ============================================================================

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
namespace avx512_backend {
#endif

class Regime0DirectGF256 final : public IErasureCodec {
public:
    // Any 1 <= K <= N <= 256.
    //   M == 0: no-op fastpath
    //   M == 1: pure RAID-5 XOR
    //   M == 2: fused RAID-6 (P = XOR, Q = g^j * D_j)
    //   M >= 3: systematic MDS Cauchy matrix C[r, j] = 1 / ((K + r) ^ j)
    //           (or custom Lagrange matrix when eval_points is provided).
    Regime0DirectGF256(uint32_t N,
                       uint32_t K,
                       uint32_t chunk_bytes = 4096,
                       std::vector<uint8_t> custom_eval_points = {});

    const char* name() const noexcept override { return "Regime0DirectGF256"; }
    bool init_valid() const noexcept override { return valid_; }
    bool init_oom() const noexcept override { return oom_; }
    overlap::ByteSpan object_span() const noexcept override {
        return overlap::make_span(this, sizeof(*this));
    }
    CodecFamily family() const noexcept override { return CodecFamily::Regime0_AffineGFNI; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }
    void set_nt_policy(uint8_t policy) noexcept override { cfg_.nt_policy = policy; }
    size_t min_shard_alignment() const noexcept override { return 1u; }
    size_t shard_size_granularity() const noexcept override { return 1u; }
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

    const NothrowVec<uint8_t>& parity_matrix() const noexcept { return parity_mat_; }

private:
    friend struct Regime0RepairAccess;
    friend struct Regime0TestAccess;
    CodecStatus exec_repair_main(uint8_t* const* shards,
                                 const uint8_t* erased_mask,
                                 size_t shard_bytes,
                                 CodecWorkspace& workspace,
                                 PinnedThreadPool* pool,
                                 DecodeMode mode) const;
    CodecStatus exec_repair_r6(uint8_t* const* shards,
                               const uint8_t* erased_mask,
                               size_t shard_bytes,
                               CodecWorkspace& workspace,
                               PinnedThreadPool* pool,
                               DecodeMode mode,
                               const void* ws_s_ptr,
                               uint32_t ed) const;
    CodecStatus exec_repair_gen(uint8_t* const* shards,
                                size_t shard_bytes,
                                PinnedThreadPool* pool,
                                DecodeMode mode,
                                const void* ws_s_ptr,
                                uint32_t ed,
                                uint32_t sd,
                                uint32_t ep,
                                uint32_t sp) const;
    CodecStatus exec_repair_gen_merged(uint8_t* const* shards,
                                       size_t shard_bytes,
                                       PinnedThreadPool* pool,
                                       const void* ws_s_ptr,
                                       uint32_t ed,
                                       uint32_t sd,
                                       uint32_t ep_regen,
                                       bool use_nt) const;
    CodecStatus build_repair_gen_merged_mat(uint8_t* merged_mat,
                                            const void* ws_s_ptr,
                                            uint32_t ed,
                                            uint32_t sd,
                                            uint32_t ep_regen,
                                            bool& out_row0_ones,
                                            bool& out_col0_ones) const;
    CodecStatus exec_repair_gen_schur(uint8_t* const* shards,
                                      size_t shard_bytes,
                                      PinnedThreadPool* pool,
                                      const void* ws_s_ptr,
                                      uint32_t ed,
                                      uint32_t sd,
                                      bool use_nt) const;
    void exec_repair_gen_schur_2p(uint8_t* const* shards,
                                  size_t shard_bytes,
                                  PinnedThreadPool* pool,
                                  const void* ws_s_ptr,
                                  uint32_t ed,
                                  uint32_t sd,
                                  uint32_t active_t,
                                  bool syn_row0_ones,
                                  bool syn_col0_ones,
                                  bool use_nt) const;
    void exec_repair_gen_par(uint8_t* const* shards,
                             size_t shard_bytes,
                             PinnedThreadPool* pool,
                             const void* ws_s_ptr,
                             uint32_t ep,
                             bool use_nt) const;
    ScheduleConfig cfg_{};
    bool valid_ = true;
    bool oom_ = false;
    bool is_raid5_fastpath_ = false;
    bool is_raid6_fastpath_ = false;
    bool row0_ones_ = false;
    bool col0_ones_ = false;
    bool is_norm_cauchy_ = false;
    bool has_col_parity_mat_ = false;
    size_t ws_prefix_bytes_ = 0u;
    size_t ws_max_ed_ = 0u;
    size_t ws_base_tile_ = 4096u;
    size_t hw_l3_bytes_per_ccd_ = size_t{32u} * 1024u * 1024u;
    NothrowVec<uint8_t> raid6_q_coefs_;  // Length K: g^j = exp[j]
    NothrowVec<uint8_t> parity_mat_;     // M x K row-major systematic parity matrix
    alignas(64) uint8_t col_parity_mat_[8u * 32u]{};  // Prepacked column-major parity matrix (M <= 8, K <= 32)
};

class Regime0DirectGF65536 final : public IErasureCodec {
public:
    // Any 1 <= K <= N <= 65536 (intended for Regime 0 small N or small M).
    // Uses systematic Cauchy matrix C[r, j] = 1 / ((K + r) ^ j) over
    // GF(2^16) = GF(2^8)[u] / (u^2 + u + alpha) (100% MDS for all N <= 65536).
    // planar_altmap = true treats each 64B chunk directly as [32 lo | 32 hi]
    // (zero shuffle overhead, matching Leopard ALTMAP); false converts
    // interleaved 16-bit symbols on load/store.
    Regime0DirectGF65536(uint32_t N,
                         uint32_t K,
                         uint8_t alpha = kDefaultTowerAlpha,
                         bool planar_altmap = true,
                         uint32_t chunk_bytes = 4096,
                         std::vector<uint16_t> custom_eval_points = {});

    const char* name() const noexcept override { return "Regime0DirectGF65536"; }
    bool init_valid() const noexcept override { return valid_; }
    bool init_oom() const noexcept override { return oom_; }
    overlap::ByteSpan object_span() const noexcept override {
        return overlap::make_span(this, sizeof(*this));
    }
    CodecFamily family() const noexcept override { return CodecFamily::Regime0_AffineGFNI; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }
    void set_nt_policy(uint8_t policy) noexcept override { cfg_.nt_policy = policy; }
    size_t min_shard_alignment() const noexcept override { return 1u; }
    size_t shard_size_granularity() const noexcept override { return 2u; }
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

    uint8_t alpha() const noexcept { return alpha_; }
    bool planar_altmap() const noexcept { return planar_altmap_; }
    const NothrowVec<uint16_t>& parity_matrix() const noexcept { return parity_mat_; }

private:
    friend struct Regime0RepairAccess;
    friend struct Regime0TestAccess;
    CodecStatus exec_repair_main(uint8_t* const* shards,
                                 const uint8_t* erased_mask,
                                 size_t shard_bytes,
                                 CodecWorkspace& workspace,
                                 PinnedThreadPool* pool,
                                 DecodeMode mode) const;
    CodecStatus exec_repair_gen(uint8_t* const* shards,
                                size_t shard_bytes,
                                PinnedThreadPool* pool,
                                DecodeMode mode,
                                const void* ws_s_ptr,
                                uint32_t ed,
                                uint32_t sd,
                                uint32_t ep,
                                uint32_t sp) const;
    CodecStatus exec_repair_gen_schur(uint8_t* const* shards,
                                      size_t shard_bytes,
                                      PinnedThreadPool* pool,
                                      const void* ws_s_ptr,
                                      uint32_t ed,
                                      uint32_t sd,
                                      bool use_nt) const;
    void exec_repair_gen_schur_2p(uint8_t* const* shards,
                                  size_t shard_bytes,
                                  PinnedThreadPool* pool,
                                  const void* ws_s_ptr,
                                  uint32_t ed,
                                  uint32_t sd,
                                  uint32_t active_t,
                                  bool syn_row0_ones,
                                  bool syn_col0_ones,
                                  bool use_nt) const;
    void exec_repair_gen_par(uint8_t* const* shards,
                             size_t shard_bytes,
                             PinnedThreadPool* pool,
                             const void* ws_s_ptr,
                             uint32_t ep,
                             bool use_nt) const;
    ScheduleConfig cfg_{};
    uint8_t alpha_ = kDefaultTowerAlpha;
    bool planar_altmap_ = true;
    bool valid_ = true;
    bool oom_ = false;
    bool is_raid5_fastpath_ = false;
    bool row0_ones_ = false;
    bool col0_ones_ = false;
    bool is_norm_cauchy_ = false;
    size_t hw_l3_bytes_per_ccd_ = size_t{32u} * 1024u * 1024u;
    NothrowVec<uint16_t> parity_mat_;  // M x K row-major systematic parity matrix
};

#if defined(CHEETAH_INSTANTIATE_AVX512_GFNI)
}  // namespace avx512_backend
#endif

#if defined(CHEETAH_HAS_AVX512_GFNI)
std::unique_ptr<IErasureCodec> make_regime0_direct_gf256_avx512(
    uint32_t N,
    uint32_t K,
    uint32_t chunk_bytes = 4096,
    bool* out_oom = nullptr);

std::unique_ptr<IErasureCodec> make_regime0_direct_gf65536_avx512(
    uint32_t N,
    uint32_t K,
    uint8_t alpha = kDefaultTowerAlpha,
    bool planar_altmap = true,
    uint32_t chunk_bytes = 4096,
    bool* out_oom = nullptr);
#endif

}  // namespace cheetah_core
