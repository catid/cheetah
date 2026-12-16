#include "core/parity_update.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

#include "core/shard_layout.hpp"
#include "shard_ec/shard_ec.hpp"

namespace cheetah_core::parity_update {

namespace {

inline bool valid_update_buffer_size(size_t buffer_bytes, uint8_t granularity) noexcept {
    constexpr size_t kMaxBufferBytes = std::numeric_limits<size_t>::max() / size_t{4u};
    const size_t g = (granularity > 0u) ? static_cast<size_t>(granularity) : size_t{1u};
    return buffer_bytes > 0u && buffer_bytes <= kMaxBufferBytes && (buffer_bytes % g) == 0u;
}

inline bool is_aligned64_u(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
}

}  // namespace

uint8_t resolve_plan_granularity(const IErasureCodec* codec,
                                 uint32_t K,
                                 uint32_t R,
                                 CheetahEngine resolved_engine) noexcept {
    if (R == 0u) return 1u;
    if (codec) {
        const ShardECWireDescriptor desc = codec->describe_shard_ec();
        if (desc.sym_bytes == 1u || desc.sym_bytes == 2u || desc.sym_bytes == 4u) {
            return desc.sym_bytes;
        }
        const uint32_t bits = codec->config().symbol_bits;
        if (bits == 8u) return 1u;
        if (bits == 16u) return 2u;
        if (bits == 32u) return 4u;
    }
    const uint64_t N = static_cast<uint64_t>(K) + static_cast<uint64_t>(R);
    if (resolved_engine == CHEETAH_ENGINE_GF256_LCH) return 1u;
    if (resolved_engine == CHEETAH_ENGINE_DIRECT) return (N <= 256u) ? 1u : 2u;
    return (N <= 65536u) ? 2u : 4u;
}

void init_plan_update_cache(const IErasureCodec* /*codec*/,
                            uint32_t /*K*/,
                            uint32_t /*R*/,
                            uint8_t /*granularity*/,
                            std::vector<uint8_t>& out_cache) {
    out_cache.clear();
}

size_t layout_update_workspace(const IErasureCodec* /*codec*/,
                               uint32_t K,
                               uint32_t R,
                               uint8_t granularity,
                               size_t buffer_bytes,
                               uint32_t num_updates) noexcept {
    if (!valid_update_buffer_size(buffer_bytes, granularity)) return 0u;
    if (R == 0u || num_updates == 0u || num_updates > K) return 0u;
    if (R <= 64u && num_updates <= 4u) return 0u;
    const size_t panel = 65536u;
    size_t overlap_ws = 0u;
    if (!checked_mul_sz(static_cast<size_t>(R), size_t{2u} * sizeof(uintptr_t), overlap_ws)) {
        return 0u;
    }
    size_t aligned_ov = 0u;
    size_t total = 0u;
    if (!checked_align64_sz(overlap_ws, aligned_ov) || !checked_add_sz(panel, aligned_ov, total)) {
        return 0u;
    }
    return total;
}

CheetahResult execute_plan_update_parity_batch(const IErasureCodec* codec,
                                               overlap::ByteSpan plan_span,
                                               uint32_t K,
                                               uint32_t R,
                                               uint8_t granularity,
                                               CheetahEngine /*resolved_engine*/,
                                               CheetahCpuIsa resolved_isa,
                                               const uint8_t* /*col_cache*/,
                                               size_t /*col_cache_bytes*/,
                                               size_t buffer_bytes,
                                               uint32_t num_updates,
                                               const CheetahParityUpdate* updates,
                                               void* const* recovery_data,
                                               void* workspace,
                                               size_t workspace_bytes,
                                               PinnedThreadPool* pool,
                                               std::mutex* pool_mutex) noexcept {
    using namespace cheetah_core::overlap;
    if (!valid_update_buffer_size(buffer_bytes, granularity)) {
        return CHEETAH_INVALID_SIZE;
    }
    if (num_updates > K) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (num_updates == 0u) {
        return CHEETAH_SUCCESS;
    }
    size_t upd_arr_bytes = 0u;
    if (!updates ||
        !checked_mul_sz(static_cast<size_t>(num_updates), sizeof(CheetahParityUpdate), upd_arr_bytes) ||
        !span_valid(updates, upd_arr_bytes)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const ByteSpan upd_arr = make_span(updates, upd_arr_bytes);

    for (uint32_t u = 0u; u < num_updates; ++u) {
        const CheetahParityUpdate& d = updates[u];
        if (d.struct_size != sizeof(CheetahParityUpdate) || d.flags != 0u || d.reserved != 0u) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (d.original_index >= K || (u > 0u && d.original_index <= updates[u - 1u].original_index)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE)) {
            if (!d.old_data || !d.new_data || d.delta != nullptr ||
                !span_valid(d.old_data, buffer_bytes) || !span_valid(d.new_data, buffer_bytes)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        } else if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_DELTA)) {
            if (!d.delta || d.old_data != nullptr || d.new_data != nullptr ||
                !span_valid(d.delta, buffer_bytes)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        } else {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }

    if (R == 0u) {
        return CHEETAH_SUCCESS;
    }
    if (!codec || !recovery_data) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    ByteSpan rec_arr{};
    if (!ptr_array_span(recovery_data, R, rec_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (!recovery_data[r] || !span_valid(recovery_data[r], buffer_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }

    const size_t req_ws = layout_update_workspace(codec, K, R, granularity, buffer_bytes, num_updates);
    if (req_ws > 0u) {
        if (!workspace || workspace_bytes < req_ws) return CHEETAH_WORKSPACE_TOO_SMALL;
        if (!is_aligned64_u(workspace)) return CHEETAH_BAD_ALIGNMENT;
        if (!span_valid(workspace, workspace_bytes)) return CHEETAH_INVALID_ARGUMENT;
    } else if (workspace != nullptr && workspace_bytes > 0u) {
        if (!is_aligned64_u(workspace)) return CHEETAH_BAD_ALIGNMENT;
        if (!span_valid(workspace, workspace_bytes)) return CHEETAH_INVALID_ARGUMENT;
    }

    const ByteSpan ws_span = (workspace && req_ws > 0u) ? make_span(workspace, workspace_bytes) : ByteSpan{};
    if (spans_overlap(ws_span, plan_span) || spans_overlap(ws_span, rec_arr) || spans_overlap(ws_span, upd_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        const ByteSpan rs = make_span(recovery_data[r], buffer_bytes);
        if (spans_overlap(rs, plan_span) || spans_overlap(rs, rec_arr) ||
            spans_overlap(rs, upd_arr) || spans_overlap(rs, ws_span)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        for (uint32_t r2 = r + 1u; r2 < R; ++r2) {
            if (spans_overlap(rs, make_span(recovery_data[r2], buffer_bytes))) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        for (uint32_t u = 0u; u < num_updates; ++u) {
            const CheetahParityUpdate& d = updates[u];
            if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE)) {
                if (spans_overlap(rs, make_span(d.old_data, buffer_bytes)) ||
                    spans_overlap(rs, make_span(d.new_data, buffer_bytes))) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            } else {
                if (spans_overlap(rs, make_span(d.delta, buffer_bytes))) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
    }

    alignas(64) static constexpr uint8_t kZero64[4096]{};
    const bool use_pool = (pool != nullptr && pool_mutex != nullptr &&
                           static_cast<uint64_t>(R) * num_updates * buffer_bytes >= 262144ULL);
    std::unique_lock<std::mutex> lk;
    if (use_pool) lk = std::unique_lock<std::mutex>(*pool_mutex);
    PinnedThreadPool* eff_pool = use_pool ? pool : nullptr;

    for (uint32_t u = 0u; u < num_updates; ++u) {
        const CheetahParityUpdate& d = updates[u];
        if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE)) {
            if (d.old_data == d.new_data) continue;
            const CheetahResult rc = shard_ec::update_parity_delta(
                codec, K, R, resolved_isa, d.original_index, buffer_bytes,
                d.old_data, d.new_data, recovery_data, eff_pool);
            if (rc != CHEETAH_SUCCESS) return rc;
        } else {
            if (buffer_bytes <= sizeof(kZero64)) {
                const CheetahResult rc = shard_ec::update_parity_delta(
                    codec, K, R, resolved_isa, d.original_index, buffer_bytes,
                    kZero64, d.delta, recovery_data, eff_pool);
                if (rc != CHEETAH_SUCCESS) return rc;
            } else {
                return CHEETAH_UNSUPPORTED;
            }
        }
    }
    return CHEETAH_SUCCESS;
}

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
                                         std::mutex* pool_mutex) noexcept {
    CheetahParityUpdate u{};
    u.struct_size = sizeof(CheetahParityUpdate);
    u.original_index = original_index;
    u.kind = static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE);
    u.old_data = old_data;
    u.new_data = new_data;
    u.delta = nullptr;
    return execute_plan_update_parity_batch(
        codec, plan_span, K, R, granularity, resolved_engine, resolved_isa,
        col_cache, col_cache_bytes, buffer_bytes, 1u, &u,
        recovery_data, workspace, workspace_bytes, pool, pool_mutex);
}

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
                                               std::mutex* pool_mutex) noexcept {
    CheetahParityUpdate u{};
    u.struct_size = sizeof(CheetahParityUpdate);
    u.original_index = original_index;
    u.kind = static_cast<uint32_t>(CHEETAH_UPDATE_DELTA);
    u.old_data = nullptr;
    u.new_data = nullptr;
    u.delta = delta;
    return execute_plan_update_parity_batch(
        codec, plan_span, K, R, granularity, resolved_engine, resolved_isa,
        col_cache, col_cache_bytes, buffer_bytes, 1u, &u,
        recovery_data, workspace, workspace_bytes, pool, pool_mutex);
}

}  // namespace cheetah_core::parity_update
