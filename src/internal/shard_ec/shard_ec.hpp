#pragma once

// Baseline-Only Shard-EC Integrity Verification & Errors-and-Erasures Orchestrator (CHEETAH_2.0).
//   - Zero non-baseline SIMD instructions (all vector work dispatched via ShardECKernelTable
//     and live IErasureCodec virtual hooks).
//   - Zero hot-path heap allocations (100% caller-owned 64B-aligned CheckedWorkspaceLayout).

#include <cstddef>
#include <cstdint>

#include "cheetah.h"
#include "core/codec_api.hpp"

namespace cheetah_core::shard_ec {

bool layout_verify_workspace(const IErasureCodec* codec,
                             uint32_t K,
                             uint32_t R,
                             size_t buffer_bytes,
                             size_t& out_bytes) noexcept;

bool layout_correct_workspace(const IErasureCodec* codec,
                              uint32_t K,
                              uint32_t R,
                              size_t buffer_bytes,
                              size_t& out_bytes) noexcept;

CheetahResult execute_plan_verify(const IErasureCodec* codec,
                                  uint32_t K,
                                  uint32_t R,
                                  CheetahEngine resolved_engine,
                                  CheetahCpuIsa resolved_isa,
                                  size_t buffer_bytes,
                                  const void* const* original_data,
                                  const void* const* recovery_data,
                                  uint8_t* out_valid,
                                  void* workspace,
                                  size_t workspace_bytes,
                                  PinnedThreadPool* pool);

CheetahResult execute_plan_correct(const IErasureCodec* codec,
                                   uint32_t K,
                                   uint32_t R,
                                   CheetahEngine resolved_engine,
                                   CheetahCpuIsa resolved_isa,
                                   size_t buffer_bytes,
                                   void* const* shards,
                                   const uint8_t* erased,
                                   bool locate_only,
                                   uint32_t correct_flags,
                                   CheetahErrorReport* out_report,
                                   void* workspace,
                                   size_t workspace_bytes,
                                   PinnedThreadPool* pool);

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
