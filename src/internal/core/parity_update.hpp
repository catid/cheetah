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
#include "core/update_layout.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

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


namespace detail_pu_leaf {
overlap::ByteSpan pu_codec_object_span(const IErasureCodec* codec) noexcept;
ShardECWireDescriptor pu_codec_describe(const IErasureCodec* codec) noexcept;
uint32_t pu_codec_symbol_bits(const IErasureCodec* codec) noexcept;
void pu_kt_mem_xor(const shard_ec::ShardECKernelTable& kt, uint8_t* dst, const uint8_t* src, size_t len) noexcept;
void pu_kt_mem_xor3(const shard_ec::ShardECKernelTable& kt, uint8_t* dst, const uint8_t* a, const uint8_t* b, size_t len) noexcept;
void pu_kt_mem_xor_acc2(const shard_ec::ShardECKernelTable& kt, uint8_t* dst, const uint8_t* a, const uint8_t* b, size_t len) noexcept;
uint32_t pu_kt_or_reduce(const shard_ec::ShardECKernelTable& kt, const uint8_t* buf, size_t len) noexcept;
void pu_kt_scale1_acc(const ShardECWireDescriptor& desc, const shard_ec::ShardECKernelTable& kt,
                      uint8_t* dst, const uint8_t* src, size_t len, uint32_t c) noexcept;
void pu_kt_scale4_acc(const ShardECWireDescriptor& desc, const shard_ec::ShardECKernelTable& kt,
                      uint8_t* const dsts[4], const uint32_t cs[4], const uint8_t* src, size_t len) noexcept;
void pu_gf8_mac_rmw_4out(uint32_t isa_tier, const shard_ec::ShardECKernelTable& kt,
                         uint8_t* const dsts[4], uint32_t num_dst,
                         const uint8_t* const* srcs, uint32_t num_src,
                         const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept;
void pu_gf8_mac_rmw_1src_8out(uint32_t isa_tier, const shard_ec::ShardECKernelTable& kt,
                              uint8_t* const dsts[8], uint32_t num_dst,
                              const uint8_t* src, const uint8_t* src_xor,
                              const uint8_t* coeffs, bool row0_is_ones, size_t len) noexcept;
#if defined(CHEETAH_HAS_X86_SIMD) && defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
void pu_gf8_mac_rmw_2src_8out(uint8_t* const dsts[8], uint32_t num_dst,
                              const uint8_t* a0, const uint8_t* b0,
                              const uint8_t* a1, const uint8_t* b1,
                              const uint8_t* coeffs0, const uint8_t* coeffs1,
                              bool row0_is_ones, size_t len) noexcept;
#endif
void pu_kt_mac_rmw_4out_wide(const ShardECWireDescriptor& desc,
                             const shard_ec::ShardECKernelTable& kt,
                             uint8_t* const dsts[4],
                             uint32_t num_dst,
                             const uint8_t* const* srcs,
                             uint32_t num_src,
                             const uint32_t* row_major_mat,
                             size_t len) noexcept;
bool pu_try_guarded_cantor_gf16(const ShardECWireDescriptor& desc,
                                const shard_ec::ShardECKernelTable& kt,
                                const UpdateWorkspaceView& ws_view,
                                const uint8_t* col_cache,
                                size_t col_cache_bytes,
                                const PinnedThreadPool* pool,
                                uint32_t R,
                                uint32_t num_updates,
                                const CheetahParityUpdate* updates,
                                void* const* recovery_data,
                                size_t slice_bytes) noexcept;
void pu_kt_compact64_gf16(const shard_ec::ShardECKernelTable& kt,
                          const shard_ec::PuCompact64Plan* plan,
                          const shard_ec::PuUpdatePairPtrs* pairs,
                          uint32_t num_updates,
                          void* const* recovery_data,
                          size_t slice_bytes,
                          void* ws_scratch) noexcept;
void pu_kt_rational32_gf16(const shard_ec::ShardECKernelTable& kt,
                           const shard_ec::PuRational32Plan* plan,
                           const shard_ec::PuUpdatePairPtrs* pairs,
                           void* const* recovery_data,
                           size_t slice_bytes,
                           void* ws_scratch) noexcept;
}  // namespace detail_pu_leaf

}  // namespace cheetah_core::parity_update
