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
#include "fafft/codec_api.hpp"

namespace fafft::shard_ec {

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
//   returns false on invalid size, R == 0, explicit FAFFT*, or target-width overflow.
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

}  // namespace fafft::shard_ec
