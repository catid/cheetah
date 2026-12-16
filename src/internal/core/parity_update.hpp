#pragma once

// Internal CHEETAH_1.1 Incremental Parity Update Contract (Track 2 seam).
//   - Compiled strictly at baseline ISA in `src/internal/shard_ec/parity_update.cpp`.
//   - Zero hot-path heap allocations; `0 B` required workspace whenever `R <= 64 && num_updates <= 4`.

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "cheetah.h"
#include "core/codec_api.hpp"

namespace cheetah_core::parity_update {

uint8_t resolve_plan_granularity(const IErasureCodec* codec,
                                 uint32_t K,
                                 uint32_t R,
                                 CheetahEngine resolved_engine) noexcept;

void init_plan_update_cache(const IErasureCodec* codec,
                            uint32_t K,
                            uint32_t R,
                            uint8_t granularity,
                            std::vector<uint8_t>& out_cache);

size_t layout_update_workspace(const IErasureCodec* codec,
                               uint32_t K,
                               uint32_t R,
                               uint8_t granularity,
                               size_t buffer_bytes,
                               uint32_t num_updates) noexcept;

CheetahResult execute_plan_update_parity(const IErasureCodec* codec,
                                         overlap::ByteSpan plan_span,
                                         uint32_t K,
                                         uint32_t R,
                                         uint8_t granularity,
                                         CheetahEngine resolved_engine,
                                         CheetahCpuIsa resolved_isa,
                                         const uint8_t* col_cache,
                                         size_t col_cache_bytes,
                                         size_t buffer_bytes,
                                         uint32_t original_index,
                                         const void* old_data,
                                         const void* new_data,
                                         void* const* recovery_data,
                                         void* workspace,
                                         size_t workspace_bytes,
                                         PinnedThreadPool* pool,
                                         std::mutex* pool_mutex) noexcept;

CheetahResult execute_plan_update_parity_delta(const IErasureCodec* codec,
                                               overlap::ByteSpan plan_span,
                                               uint32_t K,
                                               uint32_t R,
                                               uint8_t granularity,
                                               CheetahEngine resolved_engine,
                                               CheetahCpuIsa resolved_isa,
                                               const uint8_t* col_cache,
                                               size_t col_cache_bytes,
                                               size_t buffer_bytes,
                                               uint32_t original_index,
                                               const void* delta,
                                               void* const* recovery_data,
                                               void* workspace,
                                               size_t workspace_bytes,
                                               PinnedThreadPool* pool,
                                               std::mutex* pool_mutex) noexcept;

CheetahResult execute_plan_update_parity_batch(const IErasureCodec* codec,
                                               overlap::ByteSpan plan_span,
                                               uint32_t K,
                                               uint32_t R,
                                               uint8_t granularity,
                                               CheetahEngine resolved_engine,
                                               CheetahCpuIsa resolved_isa,
                                               const uint8_t* col_cache,
                                               size_t col_cache_bytes,
                                               size_t buffer_bytes,
                                               uint32_t num_updates,
                                               const CheetahParityUpdate* updates,
                                               void* const* recovery_data,
                                               void* workspace,
                                               size_t workspace_bytes,
                                               PinnedThreadPool* pool,
                                               std::mutex* pool_mutex) noexcept;

}  // namespace cheetah_core::parity_update
