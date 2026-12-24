#pragma once

/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Internal Baseline-Safe Dispatch & Bridge Contracts for Cheetah Sub-Block Scrub (CHEETAH_2.1).
      - Zero non-baseline instructions in this header.
      - Direct enum-switched leaf calls (`0` indirect function-pointer sites for static stack audit).
      - 100% bit-exact 4-lane 128-bit AES-MMO witness tags across VAES, AES-NI, ARM64-AES, and Scalar.
*/

#include <cstddef>
#include <cstdint>

#include "cheetah/scrub.h"
#include "cheetah_compiler.hpp"
#include "core/codec_api.hpp"
#include "core/topology.hpp"

namespace cheetah_internal::scrub {

enum class WitnessIsa : uint32_t {
    Scalar   = 0u,
    Aesni    = 1u,
    Vaes     = 2u,
    Arm64Aes = 3u
};

/* Shared 128-bit round constants (fractional hex digits of pi / sqrt(2..5), little-endian bytes). */
alignas(64) inline constexpr uint8_t kWitnessRk[4][16] = {
    {0x24u, 0x3fu, 0x6au, 0x88u, 0x85u, 0xa3u, 0x08u, 0xd3u,
     0x13u, 0x19u, 0x8au, 0x2eu, 0x03u, 0x70u, 0x73u, 0x44u},
    {0xa4u, 0x09u, 0x38u, 0x22u, 0x29u, 0x9fu, 0x31u, 0xd0u,
     0x08u, 0x2eu, 0xfau, 0x98u, 0xecu, 0x4eu, 0x6cu, 0x89u},
    {0x45u, 0x28u, 0x21u, 0xe6u, 0x38u, 0xd0u, 0x13u, 0x77u,
     0xbeu, 0x54u, 0x66u, 0xcfu, 0x34u, 0xe9u, 0x0cu, 0x6cu},
    {0xc0u, 0xacu, 0x29u, 0xb7u, 0xc9u, 0x7cu, 0x50u, 0xddu,
     0x3fu, 0x84u, 0xd5u, 0xb5u, 0xb5u, 0x47u, 0x09u, 0x17u}
};

CHEETAH_FORCE_INLINE constexpr void witness_domain_words(uint64_t stripe_id,
                                                         size_t block_idx,
                                                         uint32_t shard_idx,
                                                         size_t block_bytes,
                                                         uint32_t lane,
                                                         uint64_t& out_lo,
                                                         uint64_t& out_hi) noexcept {
    out_lo = stripe_id ^
             (static_cast<uint64_t>(shard_idx) * 0x9E3779B97F4A7C15ULL) ^
             (static_cast<uint64_t>(lane) * 0xD1B54A32D192ED03ULL);
    out_hi = static_cast<uint64_t>(block_idx) ^
             (static_cast<uint64_t>(block_bytes) << 32u) ^
             (static_cast<uint64_t>(lane ^ 5u) * 0x94D049BB133111EBULL);
}

/* Plan inspection & thread-pool chunk bridge implemented in `src/cheetah.cpp`. */
struct PlanScrubView {
    uint32_t K = 0u;
    uint32_t R = 0u;
    uint32_t N = 0u;
    uint32_t num_threads = 1u;
    uint8_t  granularity = 1u;
    bool     verify_supported = false;
    CheetahEngine resolved_engine = CHEETAH_ENGINE_DIRECT;
    CheetahCpuIsa resolved_isa = CHEETAH_ISA_SCALAR;
    const cheetah_core::IErasureCodec* codec = nullptr;
};

bool scrub_inspect_plan(const CheetahPlan* plan, PlanScrubView& out) noexcept;
bool scrub_plan_overlaps(const CheetahPlan* plan, cheetah_core::overlap::ByteSpan span) noexcept;
cheetah_core::CodecStatus scrub_decode_block(const cheetah_core::IErasureCodec* codec,
                                             uint8_t* const* dec_ptrs,
                                             const uint8_t* mask,
                                             size_t block_bytes,
                                             uint8_t* op_ws,
                                             size_t decode_ws_bytes,
                                             cheetah_core::PinnedThreadPool* pool) noexcept;

struct ScrubPoolLease {
    void* leased_slot = nullptr;
    cheetah_core::PinnedThreadPool* ptr = nullptr;

    explicit ScrubPoolLease(const CheetahPlan* plan) noexcept;
    ~ScrubPoolLease() noexcept;
    ScrubPoolLease(const ScrubPoolLease&) = delete;
    ScrubPoolLease& operator=(const ScrubPoolLease&) = delete;
};

/* Runtime capability selector (capped by plan's resolved_isa) + whitebox per-ISA entry points. */
WitnessIsa detect_best_witness_isa(CheetahCpuIsa plan_isa = CHEETAH_ISA_AUTO) noexcept;
bool witness_isa_is_available(WitnessIsa isa) noexcept;

void compute_witness_blocks_for_isa(WitnessIsa isa,
                                    uint64_t stripe_id,
                                    uint32_t shard_idx,
                                    const uint8_t* shard_base,
                                    size_t block_lo,
                                    size_t block_count,
                                    size_t block_bytes,
                                    CheetahWitness128* out_tags) noexcept;

void compute_witness_single_block_for_isa(WitnessIsa isa,
                                          uint64_t stripe_id,
                                          uint32_t shard_idx,
                                          const uint8_t* single_block_ptr,
                                          size_t block_idx,
                                          size_t block_bytes,
                                          CheetahWitness128* out_tag) noexcept;

}  // namespace cheetah_internal::scrub

extern "C" {

/* `data_base` points directly to block `block_lo` (`block_count * block_bytes` contiguous bytes). */
void cheetah_scrub_witness_blocks_scalar(uint64_t stripe_id,
                                         uint32_t shard_idx,
                                         const uint8_t* data_base,
                                         size_t block_lo,
                                         size_t block_count,
                                         size_t block_bytes,
                                         CheetahWitness128* out_tags) noexcept;

#if defined(CHEETAH_HAS_X86_AESNI) && (defined(__x86_64__) || defined(_M_X64))
void cheetah_scrub_witness_blocks_aesni(uint64_t stripe_id,
                                        uint32_t shard_idx,
                                        const uint8_t* data_base,
                                        size_t block_lo,
                                        size_t block_count,
                                        size_t block_bytes,
                                        CheetahWitness128* out_tags) noexcept;
#endif

#if defined(CHEETAH_HAS_X86_VAES) && (defined(__x86_64__) || defined(_M_X64))
void cheetah_scrub_witness_blocks_vaes(uint64_t stripe_id,
                                       uint32_t shard_idx,
                                       const uint8_t* data_base,
                                       size_t block_lo,
                                       size_t block_count,
                                       size_t block_bytes,
                                       CheetahWitness128* out_tags) noexcept;
#endif

#if defined(CHEETAH_HAS_ARM64_AES) && (defined(__aarch64__) || defined(_M_ARM64))
void cheetah_scrub_witness_blocks_arm64_aes(uint64_t stripe_id,
                                            uint32_t shard_idx,
                                            const uint8_t* data_base,
                                            size_t block_lo,
                                            size_t block_count,
                                            size_t block_bytes,
                                            CheetahWitness128* out_tags) noexcept;
#endif

}  // extern "C"
