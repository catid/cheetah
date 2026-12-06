#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "fafft/codec_api.hpp"
#include "fafft/gf256.hpp"
#include "fafft/gf65536_tower.hpp"

namespace fafft {

// ============================================================================
// Regime 2A: High-Throughput C++20 AVX2+GFNI Frobenius-Folded ARS + FAFFT
//
// Strictly VEX AVX2 (ymm0..ymm15) + VEX GFNI (vgf2p8mulb / vgf2p8affineqb).
// Zero EVEX / AVX-512, zero hot-loop YMM stack spills, zero hot-path mallocs.
//
// Variant tag contract (synchronized with src/optimizer/level2_systems_hc.cpp):
//   variant_tag == 1 : Variant 3A  (FAFFT_Direct, N <= 32,896, 2B symbols)
//   variant_tag == 2 : Variant 3B  (FAFFT_PureGF8_Rem, N <= 32,896, 2B symbols)
//   variant_tag == 3 : Variant 3B  (FAFFT_PureGF8_Eval, N <= 32,896, 2B symbols)
//   variant_tag == 4 : Variant 4B  (Deg4_Rem,  N <= 65,536, 4B symbols)
//   variant_tag == 5 : Variant 4B  (Deg4_Eval, N <= 65,536, 4B symbols)
//   variant_tag == 6 : Variant 4C  (Deg4_4M_Rem,  N <= 4,194,304, 4B symbols)
//   variant_tag == 7 : Variant 4C  (Deg4_4M_Eval, N <= 4,194,304, 4B symbols)
// ============================================================================

inline constexpr uint8_t kRegime2AVariant3A_Direct = 1;
inline constexpr uint8_t kRegime2AVariant3B_Rem = 2;
inline constexpr uint8_t kRegime2AVariant3B_Eval = 3;
inline constexpr uint8_t kRegime2AVariant4B_Rem = 4;
inline constexpr uint8_t kRegime2AVariant4B_Eval = 5;
inline constexpr uint8_t kRegime2AVariant4C_Rem = 6;
inline constexpr uint8_t kRegime2AVariant4C_Eval = 7;

namespace r2a {
struct R2AKernelTable;
}

enum class Regime2ARateProfile : uint8_t {
    Auto = 0,
    HighRate,
    LowRate,
    MidRateFull,
};

struct Regime2AOptions {
    Regime2ARateProfile profile = Regime2ARateProfile::Auto;
    uint8_t fusion_depth = 3;       // L1d/L2 multi-stage recursive fusion depth (1..8)
    bool use_nt_stores = false;     // Optional non-temporal stores on large egress writes
    const r2a::R2AKernelTable* kernels = nullptr;  // Runtime-dispatched ISA kernel table
};

// ============================================================================
// 1. Variant 3B: Pure-GF(2^8) Monomial-Scaled Cantor FAFFT (N = 2..32,896)
//    - variant_tag = 2 (Remainder-Encoded MDS, 0 leaf muls)
//    - variant_tag = 3 (Point-Evaluated GF(2^16), bit-exact vs ReferenceFrobeniusARSCodec)
//    - Ordinary Frobenius orbit capacity is 32,640 (255 nonzero cosets x 128 orbits).
//      In Eval mode (or non-promoted Rem shapes) N <= 32,640 is strictly Hasse-free with
//      exact s_8(x)-punctured locator; in Rem mode (variant_tag = 2), high-rate block-aligned
//      shapes where Mode A would otherwise fall back to MidRateFull (e.g. K=24,480, R=8,160
//      with bm=64, promoting 96 parity slots onto Hasse points) also auto-promote into Hasse mode.
//    - N in (32,640, 32,896] (and auto-promoted Rem shapes): exact two-level Multiplicity-2 Hasse
//      derivative P'(beta) = Q_0'(beta) ^ Q_1(beta) + H^[0..3] full-parent recovery
// ============================================================================
class Regime2AVariant3BCodec final : public IErasureCodec {
public:
    explicit Regime2AVariant3BCodec(const ScheduleConfig& sc,
                                    bool point_evaluated = false,
                                    Regime2AOptions opts = {});
    ~Regime2AVariant3BCodec() override;

    const char* name() const noexcept override;
    CodecFamily family() const noexcept override { return CodecFamily::Regime2A_FrobeniusARS; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }
    size_t min_shard_alignment() const noexcept override { return 64; }
    size_t shard_size_granularity() const noexcept override { return 64; }
    size_t workspace_bytes(size_t shard_bytes) const noexcept override;

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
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

    struct DecodePlan {
        struct Data;
        std::shared_ptr<const Data> data;
        explicit operator bool() const noexcept { return data != nullptr; }
    };

    DecodePlan create_decode_plan(const uint8_t* erased_mask) const;

    CodecStatus decode_with_plan(const DecodePlan& plan,
                                 uint8_t* const* shards,
                                 const uint8_t* erased_mask,
                                 size_t shard_bytes,
                                 CodecWorkspace& workspace,
                                 PinnedThreadPool* pool = nullptr,
                                 DecodeMode mode = DecodeMode::RecoverAllErased) const;

    // Diagnostic / oracle-alignment accessors
    bool is_point_evaluated() const noexcept;
    uint8_t alpha() const noexcept;
    uint16_t num_hasse_points() const noexcept;
    int zero_coset() const noexcept;
    Regime2ARateProfile active_profile() const noexcept;
    const std::vector<uint16_t>& eval_points() const noexcept;

private:
    struct Impl;
    ScheduleConfig cfg_{};
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// 2. Variant 3A: Unified phi_8-Invariant Direct FAFFT + Multiplicity-2 Hasse
//    - variant_tag = 1, N = 2..32,896 (full coverage up to N_max = 32,896)
//    - Variable-stage 1-mul Frobenius fold/unfold + planar GF(2^16) Tower LCH
//    - O(N log R) Hybrid Alg-5 + Hasse and O(N log N) Full-Parent Hybrid Hasse
//    - Bit-exact vs ReferenceFrobeniusARSCodec when use_planar_layout == false
// ============================================================================
class Regime2AVariant3ACodec final : public IErasureCodec {
public:
    explicit Regime2AVariant3ACodec(const ScheduleConfig& sc, Regime2AOptions opts = {});
    ~Regime2AVariant3ACodec() override;

    const char* name() const noexcept override { return "Regime2A_Variant3A_DirectFAFFT"; }
    CodecFamily family() const noexcept override { return CodecFamily::Regime2A_FrobeniusARS; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }
    size_t min_shard_alignment() const noexcept override { return 64; }
    size_t shard_size_granularity() const noexcept override { return 64; }
    size_t workspace_bytes(size_t shard_bytes) const noexcept override;

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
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

    struct DecodePlan {
        struct Data;
        std::shared_ptr<const Data> data;
        explicit operator bool() const noexcept { return data != nullptr; }
    };

    DecodePlan create_decode_plan(const uint8_t* erased_mask) const;

    CodecStatus decode_with_plan(const DecodePlan& plan,
                                 uint8_t* const* shards,
                                 const uint8_t* erased_mask,
                                 size_t shard_bytes,
                                 CodecWorkspace& workspace,
                                 PinnedThreadPool* pool = nullptr,
                                 DecodeMode mode = DecodeMode::RecoverAllErased) const;

    uint8_t alpha() const noexcept;
    uint16_t num_hasse_points() const noexcept;
    Regime2ARateProfile active_profile() const noexcept;
    const std::vector<uint16_t>& eval_points() const noexcept;

private:
    struct Impl;
    ScheduleConfig cfg_{};
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// 3. Variant 4B: Degree-4 GF(2^32)/GF(2^8) Pure-GF(2^8) FAFFT (N = 2..65,536)
//    - variant_tag = 4 (Deg4 Remainder-Encoded MDS, 0 leaf muls)
//    - variant_tag = 5 (Deg4 Point-Evaluated GF(2^32))
//    - 4-byte symbols per shard (128B 4-plane AVX2 fastpath, 64B granularity)
//    - M_2 = 1 (N <= 16,384): direct A(y~) + x*B(y~), zero outer Taylor
//    - M_2 in {2, 3, 4} (N <= 65,536): outer a_2 LCH (incl. F_4-pruned {1,w,w^2}
//      at N = 49,152) + zero-mul AVX2 Taylor + fast per-coset Deg-4 locator
// ============================================================================
class Regime2AVariant4BCodec final : public IErasureCodec {
public:
    explicit Regime2AVariant4BCodec(const ScheduleConfig& sc,
                                    bool point_evaluated = false,
                                    Regime2AOptions opts = {});
    ~Regime2AVariant4BCodec() override;

    const char* name() const noexcept override;
    CodecFamily family() const noexcept override { return CodecFamily::Regime2A_FrobeniusDeg4; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }
    size_t min_shard_alignment() const noexcept override { return 64; }
    size_t shard_size_granularity() const noexcept override { return 64; }
    size_t workspace_bytes(size_t shard_bytes) const noexcept override;

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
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

    struct DecodePlan {
        struct Data;
        std::shared_ptr<const Data> data;
        explicit operator bool() const noexcept { return data != nullptr; }
    };

    DecodePlan create_decode_plan(const uint8_t* erased_mask) const;

    CodecStatus decode_with_plan(const DecodePlan& plan,
                                 uint8_t* const* shards,
                                 const uint8_t* erased_mask,
                                 size_t shard_bytes,
                                 CodecWorkspace& workspace,
                                 PinnedThreadPool* pool = nullptr,
                                 DecodeMode mode = DecodeMode::RecoverAllErased) const;

    bool is_point_evaluated() const noexcept;
    uint8_t alpha() const noexcept;
    uint16_t beta() const noexcept;
    uint32_t num_a2_blocks() const noexcept;
    Regime2ARateProfile active_profile() const noexcept;
    const std::vector<uint32_t>& eval_points_gf32() const noexcept;

private:
    struct Impl;
    ScheduleConfig cfg_{};
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// 4. Variant 4C: Extended Degree-4 GF(2^32)/GF(2^8) Pure-GF(2^8) FAFFT
//    (N = 2..4,194,304 = 2^22, 4-byte symbols)
//    - variant_tag = 6 (Deg4_4M Remainder-Encoded MDS, 0 leaf muls)
//    - variant_tag = 7 (Deg4_4M Point-Evaluated GF(2^32))
//    - 255 nonzero a_2 cosets (N <= 4,177,920) + a_2 = 0 Multiplicity-2 Hasse
//      extension (up to 16,384 Hasse shards, N <= 4,194,304)
//    - Pruned coset-factored pure-GF(2^8) binary subproduct-tree locator
// ============================================================================
class Regime2AVariant4CCodec final : public IErasureCodec {
public:
    explicit Regime2AVariant4CCodec(const ScheduleConfig& sc,
                                    bool point_evaluated = false,
                                    Regime2AOptions opts = {});
    ~Regime2AVariant4CCodec() override;

    const char* name() const noexcept override;
    CodecFamily family() const noexcept override { return CodecFamily::Regime2A_FrobeniusDeg4; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }
    size_t min_shard_alignment() const noexcept override { return 64; }
    size_t shard_size_granularity() const noexcept override { return 64; }
    size_t workspace_bytes(size_t shard_bytes) const noexcept override;

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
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

    struct DecodePlan {
        struct Data;
        std::shared_ptr<const Data> data;
        explicit operator bool() const noexcept { return data != nullptr; }
    };

    DecodePlan create_decode_plan(const uint8_t* erased_mask) const;

    CodecStatus decode_with_plan(const DecodePlan& plan,
                                 uint8_t* const* shards,
                                 const uint8_t* erased_mask,
                                 size_t shard_bytes,
                                 CodecWorkspace& workspace,
                                 PinnedThreadPool* pool = nullptr,
                                 DecodeMode mode = DecodeMode::RecoverAllErased) const;

    bool is_point_evaluated() const noexcept;
    uint8_t alpha() const noexcept;
    uint16_t beta() const noexcept;
    uint32_t num_a2_blocks() const noexcept;
    uint32_t num_hasse_points() const noexcept;
    Regime2ARateProfile active_profile() const noexcept;

private:
    struct Impl;
    ScheduleConfig cfg_{};
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// Factory Function (exact signature required by Level-2 Systems Optimizer)
// ============================================================================
std::unique_ptr<IErasureCodec> make_regime2a_codec(const ScheduleConfig& sc,
                                                   uint8_t variant_tag = kRegime2AVariant3B_Rem);

std::unique_ptr<IErasureCodec> make_regime2a_codec_with_kernels(
    const ScheduleConfig& sc,
    uint8_t variant_tag,
    const r2a::R2AKernelTable* kernels);

}  // namespace fafft
