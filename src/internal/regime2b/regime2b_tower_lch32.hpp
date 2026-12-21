#pragma once

// PhiLCH32: Double-Subfield-Collapsed GF(2^32) Tower-LCH Erasure Codec
//   - Capacity up to N = 16,777,216 (2^24) shards
//   - Iterated quadratic tower GF(2^8) < GF(2^16) < GF(2^32) (alpha=0x20, beta=0x2000)
//   - Double Subfield Collapse: top 8 stages pure GF(2^8), middle 8 stages pure GF(2^16),
//     bottom <= 8 L1d-resident stages pre-folded Karatsuba GF(2^32) + per-block dynamic collapse
//   - Universal F_4-Endomorphism Radix-4 + Subfield Radix-8
//   - ZERO MidRateFull: HighRate & Dual LowRate + Spillover Block-0 Interpolation
//     (static Cauchy matrix gated by min(R,K)*d <= 131,072 or static-locator mini-LCH <= 32 MiB)
//   - Zero-log-table Monic LCH Subproduct Tree + pure-XOR Formal Derivative + Montgomery Batch Inv
//   - Closed-form 1-pass streaming Barycentric fastpath (1 <= E_d <= 4, zero-spillover)
//   - Single-Block Coset Parity fastpath (HighRate, R == T, 0 parity losses, 1 dirty block)
//   - Baseline-ISA orchestrator accepting R2B32KernelTable* -> 100% bit-exact across all 5 CPU ISAs

#include <cstddef>
#include <cstdint>
#include <memory>

#include "core/codec_api.hpp"
#include "core/gf65536_tower.hpp"
#include "regime2b/r2b32_kernel_table.hpp"

namespace cheetah_core {

enum class PhiLCH32Profile : uint8_t {
    HighRate = 1,
    LowRate = 2,
};

enum class PhiLCH32SpilloverMode : uint8_t {
    None = 0,
    Cauchy = 1,
    MiniLCH = 2,
};

ScheduleConfig make_regime2b32_config(uint32_t N,
                                      uint32_t K,
                                      uint32_t num_threads = 1u,
                                      uint32_t chunk_bytes = 4096u) noexcept;

class Regime2BTowerLCH32 final : public IErasureCodec {
public:
    explicit Regime2BTowerLCH32(const ScheduleConfig& config,
                                const r2b32::R2B32KernelTable* kernels,
                                bool allow_parent_bump = true,
                                uint32_t max_capacity = 16777216u);
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((visibility("hidden")))
#endif
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((visibility("hidden")))
#endif
    ~Regime2BTowerLCH32() override;

    Regime2BTowerLCH32(const Regime2BTowerLCH32&) = delete;
    Regime2BTowerLCH32& operator=(const Regime2BTowerLCH32&) = delete;

    const char* name() const noexcept override { return "Regime2B_PhiLCH32_GF2p32"; }
    overlap::ByteSpan object_span() const noexcept override {
        return overlap::make_span(this, sizeof(*this));
    }
    CodecFamily family() const noexcept override { return CodecFamily::Regime2B_TowerLCH; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }
    size_t min_shard_alignment() const noexcept override { return 1u; }
    size_t shard_size_granularity() const noexcept override { return 4u; }
    bool preflight_wire_info(size_t& out_pkt) const noexcept override {
        if (!impl_ || cfg_.M == 0u) { out_pkt = 0u; return false; }
        out_pkt = 128u;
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

    // Diagnostic / oracle-alignment accessors
    bool init_valid() const noexcept override;
    bool init_oom() const noexcept override { return oom_; }
    PhiLCH32Profile profile() const noexcept;
    PhiLCH32SpilloverMode spillover_mode() const noexcept;
    bool has_spillover() const noexcept;
    uint32_t parent_size() const noexcept;
    uint32_t block_size() const noexcept;
    uint32_t eval_point(uint32_t user_slot) const noexcept;
    uint64_t detected_l3_bytes_per_ccd() const noexcept;
    bool will_use_l2_staging(size_t shard_bytes,
                             const CodecWorkspace& workspace,
                             PinnedThreadPool* pool = nullptr) const noexcept;
    bool will_use_direct_nt(size_t shard_bytes,
                            const CodecWorkspace& workspace,
                            PinnedThreadPool* pool = nullptr) const noexcept;
    const char* selected_sec_isa_name() const noexcept;

    // Internal C-3b private-transform-buffer HighRate encode helper (callable by unit tests
    // and PGO Driver B with a caller-supplied 64B-aligned private scratch buffer of
    // >= 16,384 + 2*T*stride bytes without requiring a 16.7M-shard fixture).
    CodecStatus encode_private_reduce_with_scratch(const uint8_t* const* data_shards,
                                                   uint8_t* const* parity_shards,
                                                   size_t shard_bytes,
                                                   CodecWorkspace& workspace,
                                                   uint8_t* private_scratch,
                                                   size_t private_scratch_bytes,
                                                   PinnedThreadPool* pool) const noexcept;

private:
    struct Impl;
    ScheduleConfig cfg_{};
    bool oom_ = false;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cheetah_core
