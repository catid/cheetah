#pragma once

// Baseline-ISA Shard-Level Verification & Errors-and-Erasures Orchestrator (v1.1+).
//   - Zero non-baseline SIMD instructions (all vector work dispatched via ShardECKernelTable
//     and live IErasureCodec virtual hooks).
//   - Zero hot-path heap allocations (100% caller-owned 64B-aligned CheckedWorkspaceLayout).
//   - Single-owner concurrency: caller (src/cheetah.cpp) holds plan->pool_mutex once around
//     execute_plan_verify / execute_plan_correct whenever pool != nullptr.

#include <cstddef>
#include <cstdint>

#include "cheetah.h"
#include "core/codec_api.hpp"

namespace cheetah_core::shard_ec {

// Unified checked sizing for cheetah_plan_verify_workspace_bytes():
//   Returns true and sets `out_bytes` (which MAY be 0 for valid 0-byte XOR-only codecs!)
//   on valid inputs; returns false on invalid size, R == 0, unsupported, or overflow.
bool layout_verify_workspace(const IErasureCodec* codec,
                             uint32_t K,
                             uint32_t R,
                             size_t buffer_bytes,
                             size_t& out_bytes) noexcept;

// Unified checked sizing for cheetah_plan_correct_workspace_bytes():
//   Returns true and sets `out_bytes` (> 0) on valid supported plans;
//   returns false on invalid size, R == 0, or target-width overflow.
bool layout_correct_workspace(const IErasureCodec* codec,
                              uint32_t K,
                              uint32_t R,
                              size_t buffer_bytes,
                              size_t& out_bytes) noexcept;

// Execute cheetah_plan_verify() with strict 7-step validation precedence.
// Delegates directly to the plan's live `IErasureCodec::verify_fused()`.
// Not noexcept: exceptions from virtual codec hooks propagate to src/cheetah.cpp's try/catch.
CheetahResult execute_plan_verify(const IErasureCodec* codec,
                                  uint32_t K,
                                  uint32_t R,
                                  CheetahEngine resolved_engine,
                                  CheetahCpuIsa resolved_isa,
                                  size_t buffer_bytes,
                                  const void* const* original_data,
                                  const void* const* recovery_data,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  PinnedThreadPool* pool);

// Execute cheetah_plan_correct() / cheetah_plan_locate() with strict 7-step validation
// precedence, atomic 2-phase tiled Verify-Then-Commit, and 0 hot-path heap allocations.
// Not noexcept: exceptions from virtual codec hooks propagate to src/cheetah.cpp's try/catch.
CheetahResult execute_plan_correct(const IErasureCodec* codec,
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
                                   PinnedThreadPool* pool);

// Strictly internal incremental parity-delta updater (O(R * buffer_bytes) instead of O(K * R * buffer_bytes)).
// Updates `recovery_data[r] ^= G[r, shard_index] * (old_data ^ new_data)` for all `r in [0..R)`
// bit-exactly across all standard-Cantor, non-GL8-conjugated wire descriptors
// (`desc.supports_correct && !desc.is_midrate_full && !desc.has_gl8_conj && desc.use_standard_cantor`
// across R0 Direct, R1 LCH, R2A PhiLCH16, and R2B PhiLCH32 on all 6 ISAs), with 0 heap allocations
// and 0 public ABI changes. Deterministically returns `CHEETAH_UNSUPPORTED` with 0 output mutation
// for excluded descriptors (e.g. `MidRateFull` or `GL8`-conjugated codes).
CheetahResult update_parity_delta(const IErasureCodec* codec,
                                  uint32_t K,
                                  uint32_t R,
                                  CheetahCpuIsa resolved_isa,
                                  uint32_t shard_index,
                                  size_t buffer_bytes,
                                  const void* old_data,
                                  const void* new_data,
                                  void* const* recovery_data,
                                  PinnedThreadPool* pool = nullptr) noexcept;

}  // namespace cheetah_core::shard_ec
