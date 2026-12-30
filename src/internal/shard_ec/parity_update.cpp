#include <cassert>
#include "core/parity_update.hpp"

// CHEETAH_1.1 Pillar 2: O(R * S) Incremental Parity Update Engine (Baseline-ISA TU)
//   - Zero <bit> includes (zero -O0 weak COMDAT symbols) and zero hot-path heap allocations.
//   - Zero caller workspace whenever R <= 64 && num_updates <= 4 on valid (plan, buffer_bytes).
//   - 1-pass ternary-XOR RAID-5 fastpath, Row-0 == 1 pure-XOR fastpath, GF(2^8) 4-row fused
//     single-RMW-pass batch loop, and GF(2^16)/GF(2^32) L2-panel batch MAC across arbitrary
//     S % granularity == 0 and 1B pointer alignment.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "cheetah_compiler.hpp"
#include "core/generator_column.hpp"
#include "core/shard_layout.hpp"
#include "core/update_layout.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

namespace cheetah_core::parity_update {

namespace {

CHEETAH_NOINLINE_NOVEC
CheetahResult check_nonmono_stack(uint32_t rc,
                                  size_t bb,
                                  void* const* rp,
                                  uint32_t nu,
                                  const CheetahParityUpdate* up) noexcept {
    using namespace overlap;
    auto bbox_overlaps = [](uintptr_t lo, uintptr_t hi, ByteSpan b) noexcept -> bool {
        return b.len > 0u && lo < (b.lo + b.len) && b.lo < hi;
    };
    constexpr uint32_t kRecChunk = 1024u;
    uintptr_t rec_addrs_small[kRecChunk];
    for (uint32_t base = 0u; base < rc; base += kRecChunk) {
        const uint32_t cnt = std::min<uint32_t>(kRecChunk, rc - base);
        for (uint32_t k = 0u; k < cnt; ++k) {
            rec_addrs_small[k] = reinterpret_cast<uintptr_t>(rp[base + k]);
        }
        heapsort_uptr(rec_addrs_small, cnt);
        for (uint32_t k = 1u; k < cnt; ++k) {
            if ((rec_addrs_small[k] - rec_addrs_small[k - 1u]) < bb) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        const uintptr_t c_min = rec_addrs_small[0];
        const uintptr_t c_max = rec_addrs_small[cnt - 1u];
        for (uint32_t j = base + cnt; j < rc; ++j) {
            const uintptr_t x = reinterpret_cast<uintptr_t>(rp[j]);
            if (bbox_overlaps(c_min, c_max + bb, ByteSpan{x, bb}) &&
                sorted_overlaps_point(rec_addrs_small, cnt, bb, x)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        for (uint32_t u = 0u; u < nu; ++u) {
            const CheetahParityUpdate& d = up[u];
            if ((d.old_data != nullptr)) {
                const uintptr_t x0 = reinterpret_cast<uintptr_t>(d.old_data);
                const uintptr_t x1 = reinterpret_cast<uintptr_t>(d.new_data);
                if ((bbox_overlaps(c_min, c_max + bb, ByteSpan{x0, bb}) &&
                     sorted_overlaps_point(rec_addrs_small, cnt, bb, x0)) ||
                    (bbox_overlaps(c_min, c_max + bb, ByteSpan{x1, bb}) &&
                     sorted_overlaps_point(rec_addrs_small, cnt, bb, x1))) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            } else {
                const uintptr_t xd = reinterpret_cast<uintptr_t>(d.new_data);
                if (bbox_overlaps(c_min, c_max + bb, ByteSpan{xd, bb}) &&
                    sorted_overlaps_point(rec_addrs_small, cnt, bb, xd)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
    }
    return CHEETAH_SUCCESS;
}

inline bool is_aligned64_u(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
}

inline constexpr uint64_t sat_mul_u64(uint64_t a, uint64_t b) noexcept {
    return (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a)
               ? std::numeric_limits<uint64_t>::max()
               : (a * b);
}

inline uint32_t update_thread_cap(uint64_t work_bytes,
                                  PinnedThreadPool* pool,
                                  size_t num_tiles) noexcept {
    constexpr uint64_t kMinParallelBytes = 98304ULL;
    constexpr uint64_t kBytesPerThread = 24576ULL;
    if (pool == nullptr || pool->num_threads() <= 1u ||
        work_bytes < kMinParallelBytes || num_tiles <= 1u) {
        return 1u;
    }
    const uint32_t pool_t = pool->num_threads();
    const uint32_t active_ccds = std::max<uint32_t>(1u, pool->num_active_ccds());
    const uint32_t ccd0_raw = pool->ccd0_team_size();
    const uint32_t per_ccd =
        (active_ccds == 1u)
            ? pool_t
            : ((ccd0_raw > 1u)
                   ? ccd0_raw
                   : static_cast<uint32_t>(std::max<uint64_t>(
                         uint64_t{1u},
                         (static_cast<uint64_t>(pool_t) + active_ccds - 1ULL) / active_ccds)));

    uint64_t ccd_cap = pool_t;
    if (work_bytes < uint64_t{2u} * 1024u * 1024u) {
        ccd_cap = per_ccd;
    } else if (work_bytes < uint64_t{4u} * 1024u * 1024u) {
        ccd_cap = uint64_t{2u} * per_ccd;
    } else if (work_bytes < uint64_t{8u} * 1024u * 1024u) {
        ccd_cap = uint64_t{4u} * per_ccd;
    }
    const uint64_t by_work = std::max<uint64_t>(1ULL, work_bytes / kBytesPerThread);
    const uint64_t by_tiles = static_cast<uint64_t>(num_tiles);
    const uint64_t raw = std::min<uint64_t>({static_cast<uint64_t>(pool_t), ccd_cap, by_work, by_tiles});
    return static_cast<uint32_t>(std::max<uint64_t>(1ULL, raw));
}

inline void dispatch_scale1_acc(const ShardECWireDescriptor& desc,
                                const shard_ec::ShardECKernelTable& kt,
                                uint8_t* dst,
                                const uint8_t* src,
                                size_t len,
                                uint32_t c) noexcept {
    detail_pu_leaf::pu_kt_scale1_acc(desc, kt, dst, src, len, c);
}

inline void dispatch_scale4_acc(const ShardECWireDescriptor& desc,
                                const shard_ec::ShardECKernelTable& kt,
                                uint8_t* const dsts[4],
                                const uint32_t cs[4],
                                const uint8_t* src,
                                size_t len) noexcept {
    detail_pu_leaf::pu_kt_scale4_acc(desc, kt, dsts, cs, src, len);
}

// Fail-atomic argument, descriptor, aliasing/overlap, and workspace validator.
// Separated into a CHEETAH_NOINLINE leaf so its cold validation frame never adds to worker frames.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CHEETAH_NOINLINE CheetahResult validate_and_carve_update_batch(
    const IErasureCodec* codec,
    overlap::ByteSpan plan_span,
    uint32_t K,
    uint32_t R,
    uint8_t granularity,
    const uint8_t* col_cache,
    size_t col_cache_bytes,
    size_t buffer_bytes,
    uint32_t num_updates,
    const CheetahParityUpdate* updates,
    void* const* recovery_data,
    void* workspace,
    size_t workspace_bytes,
    UpdateWorkspaceView& out_ws_view) noexcept {
    using namespace cheetah_core::overlap;

    if (!valid_update_buffer_size(buffer_bytes, granularity)) {
        return CHEETAH_INVALID_SIZE;
    }
    if (num_updates > K) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (num_updates == 0u) {
        if (updates != nullptr && !span_valid(updates, 0u)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (R > 0u) {
            if (!codec || !recovery_data) return CHEETAH_INVALID_ARGUMENT;
            ByteSpan rec_arr0{};
            if (!ptr_array_span(recovery_data, R, rec_arr0)) return CHEETAH_INVALID_ARGUMENT;
            for (uint32_t r = 0u; r < R; ++r) {
                if (!recovery_data[r] || !span_valid(recovery_data[r], buffer_bytes)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
        if (!workspace && workspace_bytes > 0u) return CHEETAH_INVALID_ARGUMENT;
        if (workspace != nullptr && !is_aligned64_u(workspace)) return CHEETAH_BAD_ALIGNMENT;
        if (workspace != nullptr && !span_valid(workspace, workspace_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        out_ws_view = UpdateWorkspaceView{};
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
        if (d.original_index >= K || !d.new_data || !span_valid(d.new_data, buffer_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (d.old_data != nullptr && !span_valid(d.old_data, buffer_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }

    if (R == 0u) {
        if (!workspace && workspace_bytes > 0u) return CHEETAH_INVALID_ARGUMENT;
        if (workspace != nullptr && !is_aligned64_u(workspace)) return CHEETAH_BAD_ALIGNMENT;
        if (workspace != nullptr && !span_valid(workspace, workspace_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (workspace != nullptr && workspace_bytes > 0u) {
            const ByteSpan ws0 = make_span(workspace, workspace_bytes);
            if (spans_overlap(ws0, plan_span) || spans_overlap(ws0, upd_arr)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            for (uint32_t u = 0u; u < num_updates; ++u) {
                const CheetahParityUpdate& d = updates[u];
                if ((d.old_data != nullptr)) {
                    if (spans_overlap(ws0, make_span(d.old_data, buffer_bytes)) ||
                        spans_overlap(ws0, make_span(d.new_data, buffer_bytes))) {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                } else {
                    if (spans_overlap(ws0, make_span(d.new_data, buffer_bytes))) {
                        return CHEETAH_INVALID_ARGUMENT;
                    }
                }
            }
        }
        out_ws_view = UpdateWorkspaceView{};
        return CHEETAH_SUCCESS;
    }
    if (!codec || !recovery_data) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    ByteSpan rec_arr{};
    if (!ptr_array_span(recovery_data, R, rec_arr)) {
        return CHEETAH_INVALID_ARGUMENT;
    }

    const ByteSpan codec_span = detail_pu_leaf::pu_codec_object_span(codec);
    const ByteSpan cache_span =
        (col_cache && col_cache_bytes > 0u) ? make_span(col_cache, col_cache_bytes) : ByteSpan{};

    uintptr_t rec_min = std::numeric_limits<uintptr_t>::max();
    uintptr_t rec_max = 0u;
    uintptr_t prev_w = 0u;
    bool mono_asc = true;
    bool mono_desc = true;

    for (uint32_t r = 0u; r < R; ++r) {
        const void* p = recovery_data[r];
        if (!p || !span_valid(p, buffer_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        if (addr < rec_min) rec_min = addr;
        if (addr > rec_max) rec_max = addr;
        if (r > 0u) {
            if (!(addr > prev_w && (addr - prev_w) >= buffer_bytes)) mono_asc = false;
            if (!(prev_w > addr && (prev_w - addr) >= buffer_bytes)) mono_desc = false;
        }
        prev_w = addr;
    }

    const uintptr_t rec_end = rec_max + buffer_bytes;
    auto bbox_overlaps = [](uintptr_t lo, uintptr_t hi, ByteSpan b) noexcept -> bool {
        return b.len > 0u && lo < (b.lo + b.len) && b.lo < hi;
    };

    if (bbox_overlaps(rec_min, rec_end, plan_span) ||
        bbox_overlaps(rec_min, rec_end, codec_span) ||
        bbox_overlaps(rec_min, rec_end, cache_span) ||
        bbox_overlaps(rec_min, rec_end, rec_arr) ||
        bbox_overlaps(rec_min, rec_end, upd_arr)) {
        for (uint32_t r = 0u; r < R; ++r) {
            const ByteSpan rs = make_span(recovery_data[r], buffer_bytes);
            if (spans_overlap(rs, plan_span) || spans_overlap(rs, codec_span) ||
                spans_overlap(rs, cache_span) || spans_overlap(rs, rec_arr) ||
                spans_overlap(rs, upd_arr)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
    }



    auto check_inputs_against_sorted = [&](auto&& overlaps_fn) noexcept -> bool {
        for (uint32_t u = 0u; u < num_updates; ++u) {
            const CheetahParityUpdate& d = updates[u];
            if ((d.old_data != nullptr)) {
                if (overlaps_fn(reinterpret_cast<uintptr_t>(d.old_data)) ||
                    overlaps_fn(reinterpret_cast<uintptr_t>(d.new_data))) {
                    return true;
                }
            } else {
                if (overlaps_fn(reinterpret_cast<uintptr_t>(d.new_data))) {
                    return true;
                }
            }
        }
        return false;
    };

    if (mono_asc) {
        if (check_inputs_against_sorted([&](uintptr_t x) noexcept {
                return asc_overlaps_point(recovery_data, R, buffer_bytes, x);
            })) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    } else if (mono_desc) {
        if (check_inputs_against_sorted([&](uintptr_t x) noexcept {
                return desc_overlaps_point(recovery_data, R, buffer_bytes, x);
            })) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }

    UpdateWorkspaceView size_view{};
    if (!build_update_workspace_layout(K, R, granularity, buffer_bytes, num_updates,
                                       nullptr, 0u, size_view)) {
        return CHEETAH_INVALID_SIZE;
    }
    const size_t req_ws = size_view.total_bytes;

    CheetahResult ws_rc = CHEETAH_SUCCESS;
    if (!workspace && workspace_bytes > 0u) {
        ws_rc = CHEETAH_INVALID_ARGUMENT;
    } else if (workspace != nullptr && !is_aligned64_u(workspace)) {
        ws_rc = CHEETAH_BAD_ALIGNMENT;
    } else if (workspace != nullptr && !span_valid(workspace, workspace_bytes)) {
        ws_rc = CHEETAH_INVALID_ARGUMENT;
    } else if (req_ws > 0u && (!workspace || workspace_bytes < req_ws)) {
        ws_rc = CHEETAH_WORKSPACE_TOO_SMALL;
    }

    const ByteSpan ws_span =
        (ws_rc == CHEETAH_SUCCESS && workspace != nullptr && (req_ws > 0u || workspace_bytes > 0u))
            ? make_span(workspace, workspace_bytes)
            : ByteSpan{};

    if (ws_rc == CHEETAH_SUCCESS && ws_span.len > 0u) {
        if (spans_overlap(ws_span, plan_span) || spans_overlap(ws_span, codec_span) ||
            spans_overlap(ws_span, cache_span) || spans_overlap(ws_span, rec_arr) ||
            spans_overlap(ws_span, upd_arr)) {
            ws_rc = CHEETAH_INVALID_ARGUMENT;
        } else if (bbox_overlaps(rec_min, rec_end, ws_span)) {
            for (uint32_t r = 0u; r < R; ++r) {
                if (spans_overlap(make_span(recovery_data[r], buffer_bytes), ws_span)) {
                    ws_rc = CHEETAH_INVALID_ARGUMENT;
                    break;
                }
            }
        }
        if (ws_rc == CHEETAH_SUCCESS) {
            for (uint32_t u = 0u; u < num_updates; ++u) {
                const CheetahParityUpdate& d = updates[u];
                if ((d.old_data != nullptr)) {
                    if (spans_overlap(ws_span, make_span(d.old_data, buffer_bytes)) ||
                        spans_overlap(ws_span, make_span(d.new_data, buffer_bytes))) {
                        ws_rc = CHEETAH_INVALID_ARGUMENT;
                        break;
                    }
                } else {
                    if (spans_overlap(ws_span, make_span(d.new_data, buffer_bytes))) {
                        ws_rc = CHEETAH_INVALID_ARGUMENT;
                        break;
                    }
                }
            }
        }
    }

    // Non-monotone parity overlap preflight (CH-P1-05, CH-P2-02):
    // Runs strictly read-only via 1,024-entry (8 KiB) stack chunks (single-pass O((R+U) log R) for
    // R <= 1,024; chunked O(R(R+U)/1024) for R > 1,024) BEFORE writing a single byte to caller
    // workspace, guaranteeing F-05 untouched-workspace-on-error across all R <= 65,535.
    if (!mono_asc && !mono_desc) {
        const CheetahResult ov_rc =
            check_nonmono_stack(R, buffer_bytes, recovery_data, num_updates, updates);
        if (ov_rc != CHEETAH_SUCCESS) {
            return ov_rc;
        }
    }

    if (ws_rc != CHEETAH_SUCCESS) {
        return ws_rc;
    }
    if (req_ws > 0u) {
        if (!build_update_workspace_layout(K, R, granularity, buffer_bytes, num_updates,
                                           static_cast<uint8_t*>(workspace), workspace_bytes,
                                           out_ws_view)) {
            return CHEETAH_WORKSPACE_TOO_SMALL;
        }
    }
    if (req_ws == 0u) {
        out_ws_view = size_view;
    }

    return CHEETAH_SUCCESS;
}

// Evaluates G[r_lo..r_lo+r_cnt, active_indices[0..u_cnt)] for the zero-workspace tier (R <= 64 && U <= 4).
// Pure ind==0 leaf so PuGeneratorModel + PuPanelStepperState never sit on active worker/kernel frames!
CHEETAH_NOINLINE void eval_small_panel_rows(const ShardECWireDescriptor& desc,
                                            const uint32_t* active_indices,
                                            uint32_t u_cnt,
                                            uint32_t r_lo,
                                            uint32_t r_cnt,
                                            const uint8_t* col_cache,
                                            size_t col_cache_bytes,
                                            uint32_t* out_coeffs) noexcept {
    if (desc.field_bits == 8u && col_cache != nullptr &&
        col_cache_bytes == static_cast<size_t>(desc.K) * desc.R) {
        for (uint32_t u = 0u; u < u_cnt; ++u) {
            const uint8_t* col = col_cache + static_cast<size_t>(active_indices[u]) * desc.R;
            for (uint32_t rl = 0u; rl < r_cnt; ++rl) {
                out_coeffs[static_cast<size_t>(rl) * u_cnt + u] = col[r_lo + rl];
            }
        }
        return;
    }
    if (desc.field_bits == 16u && col_cache != nullptr &&
        col_cache_bytes == static_cast<size_t>(desc.K) * desc.R * 2u) {
        for (uint32_t u = 0u; u < u_cnt; ++u) {
            const uint8_t* col = col_cache + static_cast<size_t>(active_indices[u]) * desc.R * 2u;
            for (uint32_t rl = 0u; rl < r_cnt; ++rl) {
                uint16_t v = 0u;
                std::memcpy(&v, col + static_cast<size_t>(r_lo + rl) * 2u, 2u);
                out_coeffs[static_cast<size_t>(rl) * u_cnt + u] = v;
            }
        }
        return;
    }
    detail_gen::PuGeneratorModel model{};
    model.init(desc);
    detail_gen::PuPanelStepperState st{};
    st.prepare(model, active_indices, u_cnt);
    st.fill_panel(model, r_lo, r_cnt, col_cache, col_cache_bytes, out_coeffs);
}

// 1-pass RAID-5 (R == 1, G[0, i] == 1) executor: 0 temp delta buffer!
CHEETAH_NOINLINE void execute_raid5_updates(const shard_ec::ShardECKernelTable& kt,
                                            size_t buffer_bytes,
                                            const CheetahParityUpdate* updates,
                                            uint32_t num_updates,
                                            uint8_t* rec0,
                                            PinnedThreadPool* pool,
                                            uint32_t nt) noexcept {
    const size_t num_tiles =
        (buffer_bytes / kUpdateTileBytes) + ((buffer_bytes % kUpdateTileBytes) != 0u ? 1u : 0u);

    auto run_range = [&](size_t t_lo, size_t t_hi) noexcept {
        if (t_lo >= t_hi) return;
        const size_t off_lo = t_lo * kUpdateTileBytes;
        const size_t off_hi = std::min<size_t>(buffer_bytes, t_hi * kUpdateTileBytes);
        for (size_t off = off_lo; off < off_hi; off += kUpdateTileBytes) {
            const size_t take = std::min<size_t>(kUpdateTileBytes, off_hi - off);
            uint8_t* dst = rec0 + off;
            const uint8_t* pending = nullptr;
            for (uint32_t u = 0u; u < num_updates; ++u) {
                const CheetahParityUpdate& d = updates[u];
                if ((d.old_data != nullptr)) {
                    if (d.old_data == d.new_data) continue;
                    const uint8_t* p0 = static_cast<const uint8_t*>(d.old_data) + off;
                    const uint8_t* p1 = static_cast<const uint8_t*>(d.new_data) + off;
                    if (pending == nullptr) {
                        detail_pu_leaf::pu_kt_mem_xor_acc2(kt, dst, p0, p1, take);
                    } else {
                        detail_pu_leaf::pu_kt_mem_xor_acc2(kt, dst, pending, p0, take);
                        pending = p1;
                    }
                } else {
                    const uint8_t* pd = static_cast<const uint8_t*>(d.new_data) + off;
                    if (pending == nullptr) {
                        pending = pd;
                    } else {
                        detail_pu_leaf::pu_kt_mem_xor_acc2(kt, dst, pending, pd, take);
                        pending = nullptr;
                    }
                }
            }
            if (pending != nullptr) {
                detail_pu_leaf::pu_kt_mem_xor(kt, dst, pending, take);
            }
        }
    };

    if (pool != nullptr && nt > 1u && num_tiles > 1u) {
        (void)pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
            const size_t t_lo = mul_div_size_safe(num_tiles, tid, nthr);
            const size_t t_hi = mul_div_size_safe(num_tiles, tid + 1u, nthr);
            run_range(t_lo, t_hi);
        });
    } else {
        run_range(0u, num_tiles);
    }
}

struct PuPanelExecCtx {
    const ShardECWireDescriptor* desc;
    const shard_ec::ShardECKernelTable* kt;
    const CheetahParityUpdate* base_updates;
    const uint32_t* src_map;
    const uint32_t* coeff_panel;
    void* const* recovery_data;
    size_t bulk_bytes;
    uint32_t u_cnt;
    uint32_t r_lo;
    uint32_t r_cnt;
    uint32_t isa_tier;
    bool row0_is_ones;
};

// Cold equal-8B-head REPLACE helper for 1-source GF(2^8) 4 KiB tiles.
CHEETAH_NOINLINE void execute_1src_gf8_replace_equal_head_tile(const PuPanelExecCtx* c,
                                                               const uint8_t* base_a,
                                                               const uint8_t* base_b,
                                                               size_t pos,
                                                               size_t tile4k) noexcept {
    constexpr size_t kSub = 1024u;
    alignas(64) uint8_t stack_delta[kSub];
    for (size_t sub_off = 0u; sub_off < tile4k; sub_off += kSub) {
        const size_t sub = std::min<size_t>(kSub, tile4k - sub_off);
        const size_t cur = pos + sub_off;
        detail_pu_leaf::pu_kt_mem_xor3(*c->kt, stack_delta, base_a + cur, base_b + cur, sub);
        if (detail_pu_leaf::pu_kt_or_reduce(*c->kt, stack_delta, sub) == 0u) {
            continue;
        }
        for (uint32_t rl = 0u; rl < c->r_cnt; rl += 8u) {
            const uint32_t r_take = std::min<uint32_t>(8u, c->r_cnt - rl);
            const uint32_t r = c->r_lo + rl;
            uint8_t* dsts8[8] = {};
            uint8_t coeffs8[8] = {};
            for (uint32_t k = 0u; k < r_take; ++k) {
                dsts8[k] = static_cast<uint8_t*>(c->recovery_data[r + k]) + cur;
                coeffs8[k] = static_cast<uint8_t>(c->coeff_panel[rl + k]);
            }
            const bool r0_ones = (c->row0_is_ones && c->r_lo == 0u && rl == 0u);
            detail_pu_leaf::pu_gf8_mac_rmw_1src_8out(
                c->isa_tier, *c->kt, dsts8, r_take, stack_delta, nullptr, coeffs8, r0_ones, sub);
        }
    }
}

CHEETAH_NOINLINE void execute_1nz_gf8_8out_subtile(const PuPanelExecCtx* c,
                                                   uint32_t u0,
                                                   const uint8_t* nz_ptr,
                                                   size_t off,
                                                   size_t sub_len) noexcept {
    for (uint32_t rl = 0u; rl < c->r_cnt; rl += 8u) {
        const uint32_t r_take = std::min<uint32_t>(8u, c->r_cnt - rl);
        const uint32_t r = c->r_lo + rl;
        uint8_t* dsts8[8] = {};
        uint8_t coeffs8[8] = {};
        for (uint32_t k = 0u; k < r_take; ++k) {
            dsts8[k] = static_cast<uint8_t*>(c->recovery_data[r + k]) + off;
            coeffs8[k] = static_cast<uint8_t>(
                c->coeff_panel[static_cast<size_t>(rl + k) * c->u_cnt + u0]);
        }
        const bool r0_ones = (c->row0_is_ones && c->r_lo == 0u && rl == 0u);
        detail_pu_leaf::pu_gf8_mac_rmw_1src_8out(
            c->isa_tier, *c->kt, dsts8, r_take, nz_ptr, nullptr, coeffs8, r0_ones, sub_len);
    }
}

// Standalone zero-stack-delta fused 2..4-source GF(2^8) AVX-512+GFNI executor.
// Fuses pairs of REPLACE/DELTA sources across up to 6 parity rows per RMW pass with zero stack_delta slab.
#if defined(CHEETAH_HAS_X86_SIMD) && defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CHEETAH_NOINLINE bool try_execute_bulk_panel_2to4src_gf8(const PuPanelExecCtx* c,
                                                         size_t t_lo,
                                                         size_t t_hi) noexcept {
    if (t_lo >= t_hi || c->bulk_bytes == 0u || c->r_cnt == 0u ||
        c->u_cnt < 2u || c->u_cnt > 4u ||
        c->desc->field_bits != 8u || c->isa_tier != 6u) {
        return false;
    }
    const size_t off_begin = t_lo * kUpdateTileBytes;
    const size_t off_end = std::min<size_t>(c->bulk_bytes, t_hi * kUpdateTileBytes);
    const size_t worker_bytes = (off_end > off_begin) ? (off_end - off_begin) : size_t{0u};
    const bool mt_large_multirow =
        (worker_bytes < c->bulk_bytes) && (c->r_cnt > 4u) && (c->bulk_bytes >= size_t{262144u});
    if (mt_large_multirow ||
        (c->r_cnt > 4u &&
         (static_cast<size_t>(c->r_cnt) + 2u * static_cast<size_t>(c->u_cnt)) * worker_bytes >
             size_t{1048576u})) {
        return false;
    }

    const uint8_t* a[4] = {};
    const uint8_t* b[4] = {};
    for (uint32_t u = 0u; u < c->u_cnt; ++u) {
        const CheetahParityUpdate& d = c->base_updates[c->src_map[u]];
        const bool rep = ((d.old_data != nullptr));
        a[u] = static_cast<const uint8_t*>(rep ? d.old_data : d.new_data);
        b[u] = rep ? static_cast<const uint8_t*>(d.new_data) : nullptr;
    }

    const size_t max_coalesce =
        (c->u_cnt > 2u || (worker_bytes <= size_t{65536u} && c->bulk_bytes > size_t{131072u}))
            ? kUpdateTileBytes
            : size_t{32768u};
    for (size_t pos = off_begin; pos < off_end;) {
        const size_t span = std::min<size_t>(max_coalesce, off_end - pos);
        const uint8_t* a_off[4] = {
            a[0] + pos,
            a[1] + pos,
            (c->u_cnt >= 3u) ? (a[2] + pos) : nullptr,
            (c->u_cnt >= 4u) ? (a[3] + pos) : nullptr,
        };
        const uint8_t* b_off[4] = {
            b[0] ? (b[0] + pos) : nullptr,
            b[1] ? (b[1] + pos) : nullptr,
            (c->u_cnt >= 3u && b[2]) ? (b[2] + pos) : nullptr,
            (c->u_cnt >= 4u && b[3]) ? (b[3] + pos) : nullptr,
        };
        for (uint32_t rl = 0u; rl < c->r_cnt; rl += 8u) {
            const uint32_t r_take = std::min<uint32_t>(8u, c->r_cnt - rl);
            const uint32_t r = c->r_lo + rl;
            uint8_t* dsts8[8] = {};
            const bool r0_ones = (c->row0_is_ones && c->r_lo == 0u && rl == 0u);
            if (c->u_cnt == 2u) {
                uint8_t coeffs0[8] = {};
                uint8_t coeffs1[8] = {};
                for (uint32_t k = 0u; k < r_take; ++k) {
                    dsts8[k] = static_cast<uint8_t*>(c->recovery_data[r + k]) + pos;
                    const uint32_t* c_row = c->coeff_panel + static_cast<size_t>(rl + k) * 2u;
                    coeffs0[k] = static_cast<uint8_t>(c_row[0]);
                    coeffs1[k] = static_cast<uint8_t>(c_row[1]);
                }
                detail_pu_leaf::pu_gf8_mac_rmw_2src_8out(
                    dsts8, r_take, a_off[0], b_off[0], a_off[1], b_off[1],
                    coeffs0, coeffs1, r0_ones, span);
            } else {
                uint8_t coeffs_rm[8 * 4] = {};
                for (uint32_t k = 0u; k < r_take; ++k) {
                    dsts8[k] = static_cast<uint8_t*>(c->recovery_data[r + k]) + pos;
                    const uint32_t* c_row = c->coeff_panel + static_cast<size_t>(rl + k) * c->u_cnt;
                    for (uint32_t s = 0u; s < c->u_cnt; ++s) {
                        coeffs_rm[k * 4u + s] = static_cast<uint8_t>(c_row[s]);
                    }
                }
                detail_pu_leaf::pu_gf8_mac_rmw_4src_8out(
                    dsts8, r_take, a_off, b_off, c->u_cnt, coeffs_rm, 4u, r0_ones, span);
            }
        }
        pos += span;
    }
    return true;
}
#else
inline bool try_execute_bulk_panel_2to4src_gf8(const PuPanelExecCtx*, size_t, size_t) noexcept {
    return false;
}
#endif

// Standalone zero-stack-delta fused 1-source GF(2^8) AVX2_GFNI / AVX-512 / AVX-512+GFNI executor.
// Kept separate from `execute_bulk_panel_tiles_t` so multi-source (`U >= 2` / `U = 32`) panel tiles
// keep tight register allocation while `U = 1` runs with a minimal stack frame.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CHEETAH_NOINLINE bool try_execute_bulk_panel_1src_gf8(const PuPanelExecCtx* c,
                                                      size_t t_lo,
                                                      size_t t_hi) noexcept {
    if (t_lo >= t_hi || c->bulk_bytes == 0u || c->r_cnt == 0u || c->u_cnt != 1u ||
        c->desc->field_bits != 8u ||
        !(c->isa_tier == 3u || c->isa_tier == 4u || c->isa_tier == 6u || c->isa_tier == 7u)) {
        return false;
    }
    const size_t off_begin = t_lo * kUpdateTileBytes;
    const size_t off_end = std::min<size_t>(c->bulk_bytes, t_hi * kUpdateTileBytes);
    const size_t worker_bytes = (off_end > off_begin) ? (off_end - off_begin) : size_t{0u};
    const bool mt_large_multirow =
        (worker_bytes < c->bulk_bytes) && (c->r_cnt > 4u) && (c->bulk_bytes >= size_t{262144u});
    const CheetahParityUpdate& d0 = c->base_updates[c->src_map[0]];
    const bool is_rep = ((d0.old_data != nullptr));
    if (mt_large_multirow && !is_rep && c->isa_tier != 3u) {
        return false;
    }

    const uint8_t* base_a = static_cast<const uint8_t*>(is_rep ? d0.old_data : d0.new_data);
    const uint8_t* base_b = is_rep ? static_cast<const uint8_t*>(d0.new_data) : nullptr;
    if (!is_rep && c->isa_tier != 3u && c->r_cnt > 4u &&
        (static_cast<size_t>(c->r_cnt) + 1u) * worker_bytes > size_t{786432u}) {
        for (size_t pos = off_begin; pos < off_end; pos += kUpdateTileBytes) {
            const size_t tile4k = std::min<size_t>(kUpdateTileBytes, off_end - pos);
            if (detail_pu_leaf::pu_kt_or_reduce(*c->kt, base_a + pos, tile4k) == 0u) {
                continue;
            }
            for (uint32_t rl = 0u; rl < c->r_cnt; rl += 8u) {
                const uint32_t r_take = std::min<uint32_t>(8u, c->r_cnt - rl);
                const uint32_t r = c->r_lo + rl;
                uint8_t* dsts8[8] = {};
                uint8_t coeffs8[8] = {};
                for (uint32_t k = 0u; k < r_take; ++k) {
                    dsts8[k] = static_cast<uint8_t*>(c->recovery_data[r + k]) + pos;
                    coeffs8[k] = static_cast<uint8_t>(c->coeff_panel[rl + k]);
                }
                const bool r0_ones = (c->row0_is_ones && c->r_lo == 0u && rl == 0u);
                detail_pu_leaf::pu_gf8_mac_rmw_1src_8out(
                    c->isa_tier, *c->kt, dsts8, r_take, base_a + pos, nullptr, coeffs8, r0_ones, tile4k);
            }
        }
        return true;
    }

    const size_t max_coalesce =
        (c->isa_tier == 3u &&
         (static_cast<size_t>(c->r_cnt) + (is_rep ? 2u : 1u)) * worker_bytes > size_t{786432u})
            ? kUpdateTileBytes
            : size_t{32768u};
    size_t pos = off_begin;
    while (pos < off_end) {
        const size_t tile4k = std::min<size_t>(kUpdateTileBytes, off_end - pos);
        bool head_nz = false;
        if (tile4k >= sizeof(uint64_t)) {
            uint64_t ha = 0u, hb = 0u;
            std::memcpy(&ha, base_a + pos, sizeof(ha));
            if (is_rep) std::memcpy(&hb, base_b + pos, sizeof(hb));
            head_nz = ((ha ^ hb) != 0u);
        } else if (tile4k > 0u) {
            head_nz = (((base_a[pos]) ^ (is_rep ? base_b[pos] : uint8_t{0u})) != 0u);
        }
        if (!head_nz) {
            if (is_rep) {
                execute_1src_gf8_replace_equal_head_tile(c, base_a, base_b, pos, tile4k);
                pos += tile4k;
                continue;
            } else if (detail_pu_leaf::pu_kt_or_reduce(*c->kt, base_a + pos, tile4k) == 0u) {
                pos += tile4k;
                continue;
            }
        }
        size_t span = tile4k;
        while (span < max_coalesce && (pos + span) < off_end) {
            const size_t nxt = std::min<size_t>(kUpdateTileBytes, off_end - (pos + span));
            if (nxt < sizeof(uint64_t)) break;
            uint64_t ha = 0u, hb = 0u;
            std::memcpy(&ha, base_a + pos + span, sizeof(ha));
            if (is_rep) std::memcpy(&hb, base_b + pos + span, sizeof(hb));
            if ((ha ^ hb) == 0u) break;
            span += nxt;
        }
        for (uint32_t rl = 0u; rl < c->r_cnt; rl += 8u) {
            const uint32_t r_take = std::min<uint32_t>(8u, c->r_cnt - rl);
            const uint32_t r = c->r_lo + rl;
            uint8_t* dsts8[8] = {};
            uint8_t coeffs8[8] = {};
            for (uint32_t k = 0u; k < r_take; ++k) {
                dsts8[k] = static_cast<uint8_t*>(c->recovery_data[r + k]) + pos;
                coeffs8[k] = static_cast<uint8_t>(c->coeff_panel[rl + k]);
            }
            const bool r0_ones = (c->row0_is_ones && c->r_lo == 0u && rl == 0u);
            detail_pu_leaf::pu_gf8_mac_rmw_1src_8out(
                c->isa_tier, *c->kt, dsts8, r_take,
                base_a + pos, is_rep ? (base_b + pos) : nullptr,
                coeffs8, r0_ones, span);
        }
        pos += span;
    }
    return true;
}

// Correlated binary low-rank subtile factorization `X = A * B` (`rank <= 8`) over GF(2)
// for compute-bound non-GFNI backends (`NEON`, `NEON+SHA3`, `SVE2`, `WASM SIMD128`, non-GFNI
// `AVX2`/`AVX512`/`SSSE3`/`Scalar`) when `r_cnt >= 32 && u_cnt >= 16 && sub_len >= 4096`.
//   - Hard-disabled on `AVX2_GFNI` and `AVX512_GFNI`, where direct `vgf2p8affineqb` panel MACs
//     are already DRAM/L2-RMW bandwidth bound (~35 GB/s RMW).
//   - Stage 1 inspects only the 64 B tile head on stack (< 150 ns fast bailout on encrypted/random
//     writes with 0 workspace writes).
//   - Stage 2 extracts and verifies an exact GF(2) row basis `B[0..rank)` across all 4,096 B
//     inside `thread_delta_slab[0..8]` (`9 <= 16 <= u_cnt` slots, 0 heap allocs, < 900 B stack,
//     0 output mutations before full-4096B verification completes — safe on late-diverging tiles).
CHEETAH_NOINLINE bool try_execute_lowrank_binary_subtile(const PuPanelExecCtx* c,
                                                         size_t off,
                                                         size_t sub_len,
                                                         uint8_t* thread_delta_slab) noexcept {
    constexpr uint32_t kMaxLowRank = 8u;
    if (c->u_cnt < 16u || c->u_cnt > kUpdateMaxPanelU ||
        c->r_cnt < 32u || sub_len < kUpdateTileBytes || thread_delta_slab == nullptr) {
        return false;
    }

    // Stage 1: 64 B head GF(2) echelon pre-filter (0 thread_delta_slab writes).
    uint64_t head_basis[kMaxLowRank][8];
    uint8_t  head_piv_word[kMaxLowRank];
    uint64_t head_piv_mask[kMaxLowRank];
    uint32_t head_rank = 0u;

    for (uint32_t u = 0u; u < c->u_cnt; ++u) {
        const CheetahParityUpdate& d = c->base_updates[c->src_map[u]];
        uint64_t h[8];
        if ((d.old_data != nullptr)) {
            uint64_t ho[8];
            uint64_t hn[8];
            std::memcpy(ho, static_cast<const uint8_t*>(d.old_data) + off, 64u);
            std::memcpy(hn, static_cast<const uint8_t*>(d.new_data) + off, 64u);
            for (uint32_t w = 0u; w < 8u; ++w) h[w] = ho[w] ^ hn[w];
        } else {
            std::memcpy(h, static_cast<const uint8_t*>(d.new_data) + off, 64u);
        }
        for (uint32_t b = 0u; b < head_rank; ++b) {
            if ((h[head_piv_word[b]] & head_piv_mask[b]) != 0ULL) {
                for (uint32_t w = 0u; w < 8u; ++w) h[w] ^= head_basis[b][w];
            }
        }
        uint32_t nz_w = 8u;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (h[w] != 0ULL) {
                nz_w = w;
                break;
            }
        }
        if (nz_w < 8u) {
            if (head_rank >= kMaxLowRank) {
                return false;
            }
            for (uint32_t w = 0u; w < 8u; ++w) head_basis[head_rank][w] = h[w];
            head_piv_word[head_rank] = static_cast<uint8_t>(nz_w);
            head_piv_mask[head_rank] = h[nz_w] & (~h[nz_w] + 1ULL);
            ++head_rank;
        }
    }

    // Stage 2: Full-subtile GF(2) basis extraction into `thread_delta_slab[0..7]` using slot `8`
    // as staging scratch (`9 <= 16 <= u_cnt` slots guaranteed by `build_update_workspace_layout`).
    uint8_t* const cur_vec = thread_delta_slab + static_cast<size_t>(kMaxLowRank) * kUpdateTileBytes;
    uint16_t piv_byte[kMaxLowRank]{};
    uint8_t  piv_mask[kMaxLowRank]{};
    uint8_t  a_mask[kUpdateMaxPanelU]{};
    uint32_t rank = 0u;

    for (uint32_t u = 0u; u < c->u_cnt; ++u) {
        const CheetahParityUpdate& d = c->base_updates[c->src_map[u]];
        if ((d.old_data != nullptr)) {
            detail_pu_leaf::pu_kt_mem_xor3(
                *c->kt, cur_vec,
                static_cast<const uint8_t*>(d.old_data) + off,
                static_cast<const uint8_t*>(d.new_data) + off,
                sub_len);
        } else {
            std::memcpy(cur_vec, static_cast<const uint8_t*>(d.new_data) + off, sub_len);
        }

        uint8_t mask_u = 0u;
        for (uint32_t b = 0u; b < rank; ++b) {
            if ((cur_vec[piv_byte[b]] & piv_mask[b]) != 0u) {
                mask_u = static_cast<uint8_t>(mask_u | static_cast<uint8_t>(1u << b));
                detail_pu_leaf::pu_kt_mem_xor(
                    *c->kt, cur_vec,
                    thread_delta_slab + static_cast<size_t>(b) * kUpdateTileBytes,
                    sub_len);
            }
        }

        if (detail_pu_leaf::pu_kt_or_reduce(*c->kt, cur_vec, sub_len) != 0u) {
            if (rank >= kMaxLowRank) {
                return false;  // Late-diverging subtile exceeded rank cap: 0 output bytes touched!
            }
            size_t pbyte = 0u;
            while (pbyte + sizeof(uint64_t) <= sub_len) {
                uint64_t w64 = 0ULL;
                std::memcpy(&w64, cur_vec + pbyte, sizeof(w64));
                if (w64 != 0ULL) break;
                pbyte += sizeof(uint64_t);
            }
            while (pbyte < sub_len && cur_vec[pbyte] == 0u) {
                ++pbyte;
            }
            if (pbyte >= sub_len) {
                return false;
            }
            const uint8_t bv = cur_vec[pbyte];
            piv_byte[rank] = static_cast<uint16_t>(pbyte);
            piv_mask[rank] = static_cast<uint8_t>(bv & static_cast<uint8_t>(~bv + 1u));
            std::memcpy(thread_delta_slab + static_cast<size_t>(rank) * kUpdateTileBytes,
                        cur_vec, sub_len);
            mask_u = static_cast<uint8_t>(mask_u | static_cast<uint8_t>(1u << rank));
            ++rank;
        }
        a_mask[u] = mask_u;
    }

    if (rank == 0u) {
        return true;  // All `u_cnt` deltas are identically zero across `[off, off + sub_len)`.
    }

    // Stage 3: Single-pass compressed `rank <= 8` basis MAC into `recovery_data`.
    const uint8_t* b_ptrs[kMaxLowRank];
    for (uint32_t b = 0u; b < rank; ++b) {
        b_ptrs[b] = thread_delta_slab + static_cast<size_t>(b) * kUpdateTileBytes;
    }

    if (c->desc->field_bits == 8u) {
        for (uint32_t rl = 0u; rl < c->r_cnt; rl += 4u) {
            const uint32_t r_take = std::min<uint32_t>(4u, c->r_cnt - rl);
            const uint32_t r = c->r_lo + rl;
            uint8_t* dsts[4] = {nullptr, nullptr, nullptr, nullptr};
            uint8_t c_mat[4u * kMaxLowRank]{};
            for (uint32_t k = 0u; k < r_take; ++k) {
                dsts[k] = static_cast<uint8_t*>(c->recovery_data[r + k]) + off;
                const uint32_t* c_row = c->coeff_panel + static_cast<size_t>(rl + k) * c->u_cnt;
                uint8_t* m_row = c_mat + k * rank;
                for (uint32_t b = 0u; b < rank; ++b) {
                    uint8_t acc = 0u;
                    const uint8_t bit = static_cast<uint8_t>(1u << b);
                    for (uint32_t u = 0u; u < c->u_cnt; ++u) {
                        if ((a_mask[u] & bit) != 0u) {
                            acc ^= static_cast<uint8_t>(c_row[u]);
                        }
                    }
                    m_row[b] = acc;
                }
            }
            bool r0_ones = (c->row0_is_ones && c->r_lo == 0u && rl == 0u);
            if (r0_ones) {
                for (uint32_t b = 0u; b < rank; ++b) {
                    if (c_mat[b] != 1u) {
                        r0_ones = false;
                        break;
                    }
                }
            }
            detail_pu_leaf::pu_gf8_mac_rmw_4out(
                c->isa_tier, *c->kt, dsts, r_take, b_ptrs, rank, c_mat, r0_ones, sub_len);
        }
        return true;
    }

    uint32_t rl = 0u;
    for (; rl + 4u <= c->r_cnt; rl += 4u) {
        const uint32_t r = c->r_lo + rl;
        uint8_t* dsts[4] = {
            static_cast<uint8_t*>(c->recovery_data[r + 0u]) + off,
            static_cast<uint8_t*>(c->recovery_data[r + 1u]) + off,
            static_cast<uint8_t*>(c->recovery_data[r + 2u]) + off,
            static_cast<uint8_t*>(c->recovery_data[r + 3u]) + off,
        };
        const uint32_t* c_row0 = c->coeff_panel + static_cast<size_t>(rl + 0u) * c->u_cnt;
        const uint32_t* c_row1 = c->coeff_panel + static_cast<size_t>(rl + 1u) * c->u_cnt;
        const uint32_t* c_row2 = c->coeff_panel + static_cast<size_t>(rl + 2u) * c->u_cnt;
        const uint32_t* c_row3 = c->coeff_panel + static_cast<size_t>(rl + 3u) * c->u_cnt;
        for (uint32_t b = 0u; b < rank; ++b) {
            uint32_t cs[4] = {0u, 0u, 0u, 0u};
            const uint8_t bit = static_cast<uint8_t>(1u << b);
            for (uint32_t u = 0u; u < c->u_cnt; ++u) {
                if ((a_mask[u] & bit) != 0u) {
                    cs[0] ^= c_row0[u];
                    cs[1] ^= c_row1[u];
                    cs[2] ^= c_row2[u];
                    cs[3] ^= c_row3[u];
                }
            }
            if ((cs[0] | cs[1] | cs[2] | cs[3]) != 0u) {
                dispatch_scale4_acc(*c->desc, *c->kt, dsts, cs, b_ptrs[b], sub_len);
            }
        }
    }
    if (rl < c->r_cnt) {
        const uint32_t r_take = c->r_cnt - rl;
        const uint32_t r = c->r_lo + rl;
        uint8_t* dsts[4] = {nullptr, nullptr, nullptr, nullptr};
        uint32_t c_mat32[4u * kMaxLowRank]{};
        for (uint32_t k = 0u; k < r_take; ++k) {
            dsts[k] = static_cast<uint8_t*>(c->recovery_data[r + k]) + off;
            const uint32_t* c_row = c->coeff_panel + static_cast<size_t>(rl + k) * c->u_cnt;
            uint32_t* m_row = c_mat32 + k * rank;
            for (uint32_t b = 0u; b < rank; ++b) {
                uint32_t acc = 0u;
                const uint8_t bit = static_cast<uint8_t>(1u << b);
                for (uint32_t u = 0u; u < c->u_cnt; ++u) {
                    if ((a_mask[u] & bit) != 0u) {
                        acc ^= c_row[u];
                    }
                }
                m_row[b] = acc;
            }
        }
        detail_pu_leaf::pu_kt_mac_rmw_4out_wide(
            *c->desc, *c->kt, dsts, r_take, b_ptrs, rank, c_mat32, sub_len);
    }
    return true;
}

// Single-RMW-pass 4-row fused bulk tile executor over [t_lo * 4096, min(bulk_bytes, t_hi * 4096)).
//   - HasThreadSlab == false (zero-workspace tier, u_cnt <= 4): uses a 4,096 B 64B-aligned
//     stack tile buffer subdivided across active REPLACE sources (call-chain stack <= 12,288 B).
//   - HasThreadSlab == true (wide tier, u_cnt <= 32): EmptySlab on stack; uses thread_delta_slab.
template <bool HasThreadSlab>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CHEETAH_NOINLINE void execute_bulk_panel_tiles_t(const PuPanelExecCtx* c,
                                                 size_t t_lo,
                                                 size_t t_hi,
                                                 uint8_t* thread_delta_slab) noexcept {
    if (t_lo >= t_hi || c->bulk_bytes == 0u || c->r_cnt == 0u || c->u_cnt == 0u) return;

    struct EmptySlab {};
    constexpr size_t kStackDeltaBytes = kUpdateTileBytes;
    alignas(64) std::conditional_t<HasThreadSlab, EmptySlab, uint8_t[kStackDeltaBytes]> stack_delta;
    size_t sub_step = kUpdateTileBytes;
    if constexpr (!HasThreadSlab) {
        (void)thread_delta_slab;
        uint32_t n_replace = 0u;
        for (uint32_t u = 0u; u < c->u_cnt; ++u) {
            const CheetahParityUpdate& d = c->base_updates[c->src_map[u]];
            if ((d.old_data != nullptr)) {
                ++n_replace;
            }
        }
        if (n_replace == 2u) {
            sub_step = 2048u;
        } else if (n_replace > 2u) {
            sub_step = 1024u;
        }
    }

    const size_t off_begin = t_lo * kUpdateTileBytes;
    const size_t off_end = std::min<size_t>(c->bulk_bytes, t_hi * kUpdateTileBytes);

    for (size_t off = off_begin; off < off_end; off += sub_step) {
        const size_t sub_len = std::min<size_t>(sub_step, off_end - off);
        if constexpr (HasThreadSlab) {
            const bool has_gfni =
                (c->isa_tier == static_cast<uint32_t>(CHEETAH_ISA_AVX2_GFNI) ||
                 c->isa_tier == static_cast<uint32_t>(CHEETAH_ISA_AVX512_GFNI));
            if (!has_gfni && c->r_cnt >= 32u && c->u_cnt >= 16u &&
                sub_len >= kUpdateTileBytes &&
                try_execute_lowrank_binary_subtile(c, off, sub_len, thread_delta_slab)) {
                continue;
            }
        }
        uint32_t rep_slot = 0u;

        for (uint32_t ub = 0u; ub < c->u_cnt; ub += 8u) {
            const uint32_t u_lim = std::min<uint32_t>(c->u_cnt, ub + 8u);
            const uint8_t* nz_ptrs[8];
            uint32_t nz_u[8];
            uint32_t nz_cnt = 0u;

            for (uint32_t u = ub; u < u_lim; ++u) {
                const CheetahParityUpdate& d = c->base_updates[c->src_map[u]];
                const uint8_t* dp = nullptr;
                if ((d.old_data != nullptr)) {
                    uint8_t* buf = nullptr;
                    if constexpr (HasThreadSlab) {
                        buf = thread_delta_slab + static_cast<size_t>(rep_slot) * kUpdateTileBytes;
                    } else {
                        buf = stack_delta + static_cast<size_t>(rep_slot) * sub_step;
                    }
                    ++rep_slot;
                    detail_pu_leaf::pu_kt_mem_xor3(
                        *c->kt, buf,
                        static_cast<const uint8_t*>(d.old_data) + off,
                        static_cast<const uint8_t*>(d.new_data) + off,
                        sub_len);
                    dp = buf;
                } else {
                    dp = static_cast<const uint8_t*>(d.new_data) + off;
                }
                if (c->u_cnt == 1u) {
                    bool head_nz = false;
                    if (sub_len >= sizeof(uint64_t)) {
                        uint64_t h64 = 0u;
                        std::memcpy(&h64, dp, sizeof(h64));
                        head_nz = (h64 != 0u);
                    } else if (sub_len > 0u) {
                        head_nz = (dp[0] != 0u);
                    }
                    if (!head_nz && detail_pu_leaf::pu_kt_or_reduce(*c->kt, dp, sub_len) == 0u) {
                        continue;
                    }
                }
                nz_ptrs[nz_cnt] = dp;
                nz_u[nz_cnt] = u;
                ++nz_cnt;
            }

            if (nz_cnt == 0u) continue;

            if (c->desc->field_bits == 8u) {
                if constexpr (HasThreadSlab) {
                    if (nz_cnt == 1u &&
                        (c->isa_tier == 4u || c->isa_tier == 6u || c->isa_tier == 7u)) {
                        const size_t worker_bytes =
                            (off_end > off_begin) ? (off_end - off_begin) : size_t{0u};
                        const bool mt_large_multirow =
                            (worker_bytes < c->bulk_bytes) && (c->r_cnt > 4u) &&
                            (c->bulk_bytes >= size_t{262144u});
                        if (!mt_large_multirow &&
                            (c->r_cnt <= 4u ||
                             (static_cast<size_t>(c->r_cnt + 1u) * worker_bytes <= size_t{786432u}))) {
                            execute_1nz_gf8_8out_subtile(c, nz_u[0], nz_ptrs[0], off, sub_len);
                            continue;
                        }
                    }
                }
                for (uint32_t rl = 0u; rl < c->r_cnt; rl += 4u) {
                    const uint32_t r_take = std::min<uint32_t>(4u, c->r_cnt - rl);
                    const uint32_t r = c->r_lo + rl;
                    uint8_t* dsts[4] = {nullptr, nullptr, nullptr, nullptr};
                    uint8_t c_mat[4u * 8u];
                    for (uint32_t k = 0u; k < r_take; ++k) {
                        dsts[k] = static_cast<uint8_t*>(c->recovery_data[r + k]) + off;
                        const uint32_t* c_row =
                            c->coeff_panel + static_cast<size_t>(rl + k) * c->u_cnt;
                        uint8_t* m_row = c_mat + k * nz_cnt;
                        for (uint32_t idx = 0u; idx < nz_cnt; ++idx) {
                            m_row[idx] = static_cast<uint8_t>(c_row[nz_u[idx]]);
                        }
                    }
                    const bool r0_ones = (c->row0_is_ones && c->r_lo == 0u && rl == 0u);
                    detail_pu_leaf::pu_gf8_mac_rmw_4out(
                        c->isa_tier, *c->kt, dsts, r_take, nz_ptrs, nz_cnt, c_mat, r0_ones, sub_len);
                }
                continue;
            }

            uint32_t rl = 0u;
            if (c->row0_is_ones && c->r_lo == 0u) {
                uint8_t* dst0 = static_cast<uint8_t*>(c->recovery_data[0]) + off;
                uint32_t idx = 0u;
                for (; idx + 2u <= nz_cnt; idx += 2u) {
                    detail_pu_leaf::pu_kt_mem_xor_acc2(
                        *c->kt, dst0, nz_ptrs[idx], nz_ptrs[idx + 1u], sub_len);
                }
                if (idx < nz_cnt) {
                    detail_pu_leaf::pu_kt_mem_xor(*c->kt, dst0, nz_ptrs[idx], sub_len);
                }
                rl = 1u;
            }

            for (; rl + 4u <= c->r_cnt; rl += 4u) {
                const uint32_t r = c->r_lo + rl;
                uint8_t* dsts[4] = {
                    static_cast<uint8_t*>(c->recovery_data[r + 0u]) + off,
                    static_cast<uint8_t*>(c->recovery_data[r + 1u]) + off,
                    static_cast<uint8_t*>(c->recovery_data[r + 2u]) + off,
                    static_cast<uint8_t*>(c->recovery_data[r + 3u]) + off,
                };
                const uint32_t* c_row0 = c->coeff_panel + static_cast<size_t>(rl + 0u) * c->u_cnt;
                const uint32_t* c_row1 = c->coeff_panel + static_cast<size_t>(rl + 1u) * c->u_cnt;
                const uint32_t* c_row2 = c->coeff_panel + static_cast<size_t>(rl + 2u) * c->u_cnt;
                const uint32_t* c_row3 = c->coeff_panel + static_cast<size_t>(rl + 3u) * c->u_cnt;
                for (uint32_t idx = 0u; idx < nz_cnt; ++idx) {
                    const uint32_t u = nz_u[idx];
                    const uint32_t cs[4] = {c_row0[u], c_row1[u], c_row2[u], c_row3[u]};
                    dispatch_scale4_acc(*c->desc, *c->kt, dsts, cs, nz_ptrs[idx], sub_len);
                }
            }

            if (rl < c->r_cnt) {
                const uint32_t r_take = c->r_cnt - rl;
                const uint32_t r = c->r_lo + rl;
                uint8_t* dsts[4] = {nullptr, nullptr, nullptr, nullptr};
                uint32_t c_mat32[4u * 8u];
                for (uint32_t k = 0u; k < r_take; ++k) {
                    dsts[k] = static_cast<uint8_t*>(c->recovery_data[r + k]) + off;
                    const uint32_t* c_row =
                        c->coeff_panel + static_cast<size_t>(rl + k) * c->u_cnt;
                    uint32_t* m_row = c_mat32 + k * nz_cnt;
                    for (uint32_t idx = 0u; idx < nz_cnt; ++idx) {
                        m_row[idx] = c_row[nz_u[idx]];
                    }
                }
                detail_pu_leaf::pu_kt_mac_rmw_4out_wide(
                    *c->desc, *c->kt, dsts, r_take, nz_ptrs, nz_cnt, c_mat32, sub_len);
            }
        }
    }
}

// Caller-owned terminal packet pass on [L.bulk_bytes, L.total_bytes) (0 bytes touched past S!).
// Stages 1 update delta packet (128 B) at a time so total frame stays <= 768 B.
CHEETAH_NOINLINE void execute_terminal_tail_panel(const PuPanelExecCtx* c,
                                                  const ShardTailLayout& L) noexcept {
    if (L.tail_bytes == 0u || c->r_cnt == 0u || c->u_cnt == 0u) return;

    const size_t pkt_len = L.packet_bytes;  // 64 (GF8/GF16) or 128 (GF32)
    alignas(64) uint8_t staged_delta[128];
    alignas(64) uint8_t out_pkts[4][128];
    uint8_t* const out_ptrs[4] = {out_pkts[0], out_pkts[1], out_pkts[2], out_pkts[3]};

    for (uint32_t u = 0u; u < c->u_cnt; ++u) {
        const CheetahParityUpdate& d = c->base_updates[c->src_map[u]];
        if ((d.old_data != nullptr)) {
            const uint8_t* o_tail = static_cast<const uint8_t*>(d.old_data) + L.bulk_bytes;
            const uint8_t* n_tail = static_cast<const uint8_t*>(d.new_data) + L.bulk_bytes;
            stage_tail_in(staged_delta, o_tail, L);
            stage_tail_in(out_pkts[0], n_tail, L);
            for (size_t b = 0u; b < pkt_len; ++b) {
                staged_delta[b] ^= out_pkts[0][b];
            }
        } else {
            const uint8_t* d_tail = static_cast<const uint8_t*>(d.new_data) + L.bulk_bytes;
            stage_tail_in(staged_delta, d_tail, L);
        }

        uint32_t rl = 0u;
        if (c->row0_is_ones && c->r_lo == 0u) {
            uint8_t* dst0_tail = static_cast<uint8_t*>(c->recovery_data[0]) + L.bulk_bytes;
            xor_tail_out(dst0_tail, staged_delta, L);
            rl = 1u;
        }

        for (; rl + 4u <= c->r_cnt; rl += 4u) {
            std::memset(out_pkts, 0, sizeof(out_pkts));
            const uint32_t cs[4] = {
                c->coeff_panel[static_cast<size_t>(rl + 0u) * c->u_cnt + u],
                c->coeff_panel[static_cast<size_t>(rl + 1u) * c->u_cnt + u],
                c->coeff_panel[static_cast<size_t>(rl + 2u) * c->u_cnt + u],
                c->coeff_panel[static_cast<size_t>(rl + 3u) * c->u_cnt + u],
            };
            dispatch_scale4_acc(*c->desc, *c->kt, out_ptrs, cs, staged_delta, pkt_len);
            const uint32_t r = c->r_lo + rl;
            for (uint32_t k = 0u; k < 4u; ++k) {
                xor_tail_out(static_cast<uint8_t*>(c->recovery_data[r + k]) + L.bulk_bytes,
                             out_pkts[k], L);
            }
        }

        for (; rl < c->r_cnt; ++rl) {
            std::memset(out_pkts[0], 0, pkt_len);
            const uint32_t coef = c->coeff_panel[static_cast<size_t>(rl) * c->u_cnt + u];
            dispatch_scale1_acc(*c->desc, *c->kt, out_pkts[0], staged_delta, pkt_len, coef);
            xor_tail_out(static_cast<uint8_t*>(c->recovery_data[c->r_lo + rl]) + L.bulk_bytes,
                         out_pkts[0], L);
        }
    }
}

struct PuTierRunArgs {
    const ShardECWireDescriptor* desc;
    const shard_ec::ShardECKernelTable* kt;
    const ShardTailLayout* L;
    const uint8_t* col_cache;
    size_t col_cache_bytes;
    const CheetahParityUpdate* updates;
    void* const* recovery_data;
    const UpdateWorkspaceView* ws_view;
    PinnedThreadPool* pool;
    size_t num_bulk_tiles;
    uint32_t R;
    uint32_t num_updates;
    uint32_t eff_nt;
    uint32_t cantor_nt;
    uint32_t isa_tier;
};

CHEETAH_NOINLINE void execute_small_tier_updates(const PuTierRunArgs* a) noexcept {
    uint32_t active_src_u[kUpdateZeroWsMaxU]{};
    uint32_t active_idx[kUpdateZeroWsMaxU]{};
    uint32_t u_cnt = 0u;
    for (uint32_t u = 0u; u < a->num_updates; ++u) {
        const CheetahParityUpdate& d = a->updates[u];
        if ((d.old_data != nullptr) && d.old_data == d.new_data) {
            continue;
        }
        active_src_u[u_cnt] = u;
        active_idx[u_cnt] = d.original_index;
        ++u_cnt;
    }
    if (u_cnt == 0u) return;

    // Evaluate all R <= 64 rows once upfront (64 * 4 * 4 = 1,024 B on caller stack, 0 worker stack,
    // 1 single thread-pool barrier even when 16 < R <= 64!).
    uint32_t all_coeffs[kUpdateZeroWsMaxR * kUpdateZeroWsMaxU];
    eval_small_panel_rows(*a->desc, active_idx, u_cnt, 0u, a->R,
                          a->col_cache, a->col_cache_bytes, all_coeffs);

    bool row0_all_ones = true;
    for (uint32_t u = 0u; u < u_cnt; ++u) {
        if (all_coeffs[u] != 1u) {
            row0_all_ones = false;
            break;
        }
    }

    constexpr uint32_t kSmallPanelRows = 16u;
    auto run_small_tiles = [&](size_t t_lo, size_t t_hi) noexcept {
        if (t_lo >= t_hi) return;
        for (uint32_t r_lo = 0u; r_lo < a->R; r_lo += kSmallPanelRows) {
            const uint32_t r_cnt = std::min<uint32_t>(kSmallPanelRows, a->R - r_lo);
            const uint32_t* sub_coeffs = all_coeffs + static_cast<size_t>(r_lo) * u_cnt;
            const PuPanelExecCtx pctx{
                a->desc, a->kt, a->updates, active_src_u, sub_coeffs, a->recovery_data,
                a->L->bulk_bytes, u_cnt, r_lo, r_cnt, a->isa_tier,
                (r_lo == 0u) && row0_all_ones
            };
            if (!(u_cnt == 1u && try_execute_bulk_panel_1src_gf8(&pctx, t_lo, t_hi)) &&
                !(u_cnt >= 2u && try_execute_bulk_panel_2to4src_gf8(&pctx, t_lo, t_hi))) {
                execute_bulk_panel_tiles_t<false>(&pctx, t_lo, t_hi, nullptr);
            }
        }
    };

    if (a->L->bulk_bytes > 0u) {
        if (a->eff_nt > 1u && a->pool != nullptr && a->num_bulk_tiles > 1u) {
            (void)a->pool->dispatch_subset(
                a->eff_nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                    const size_t t_lo = mul_div_size_safe(a->num_bulk_tiles, tid, nthr);
                    const size_t t_hi = mul_div_size_safe(a->num_bulk_tiles, tid + 1u, nthr);
                    const size_t n_wt = (t_hi > t_lo) ? (t_hi - t_lo) : size_t{0u};
                    const bool rec_64k_al =
                        (a->R >= 2u) &&
                        (((reinterpret_cast<uintptr_t>(a->recovery_data[0]) ^
                           reinterpret_cast<uintptr_t>(a->recovery_data[1])) & uintptr_t{0xFFC0u}) == 0u);
                    if (rec_64k_al && tid > 0u && n_wt >= size_t{16u}) {
                        const size_t t_mid = t_lo + ((static_cast<size_t>(tid) * 5u) % n_wt);
                        run_small_tiles(t_mid, t_hi);
                        run_small_tiles(t_lo, t_mid);
                    } else {
                        run_small_tiles(t_lo, t_hi);
                    }
                });
        } else {
            run_small_tiles(0u, a->num_bulk_tiles);
        }
    }

    if (a->L->tail_bytes > 0u) {
        const PuPanelExecCtx pctx_tail{
            a->desc, a->kt, a->updates, active_src_u, all_coeffs, a->recovery_data,
            a->L->bulk_bytes, u_cnt, 0u, a->R, a->isa_tier, row0_all_ones
        };
        execute_terminal_tail_panel(&pctx_tail, *a->L);
    }
}

CHEETAH_NOINLINE void init_wide_stepper_chunk(detail_gen::PuPanelStepperState* st,
                                              const ShardECWireDescriptor& desc,
                                              const uint32_t* chunk_idx,
                                              uint32_t u_cnt) noexcept {
    detail_gen::PuGeneratorModel model{};
    model.init(desc);
    st->prepare(model, chunk_idx, u_cnt);
}

CHEETAH_NOINLINE void fill_wide_stepper_panel(detail_gen::PuPanelStepperState* st,
                                              const ShardECWireDescriptor& desc,
                                              uint32_t r_lo,
                                              uint32_t r_cnt,
                                              const uint8_t* col_cache,
                                              size_t col_cache_bytes,
                                              uint32_t* coeff_panel) noexcept {
    detail_gen::PuGeneratorModel model{};
    model.init(desc);
    st->fill_panel(model, r_lo, r_cnt, col_cache, col_cache_bytes, coeff_panel);
}

CHEETAH_NOINLINE bool try_wide_cantor_gf16(const PuTierRunArgs* a) noexcept {
    return detail_pu_leaf::pu_try_guarded_cantor_gf16(
        *a->desc, *a->kt, *a->ws_view, a->col_cache, a->col_cache_bytes,
        (a->cantor_nt > 1u) ? a->pool : nullptr, a->cantor_nt,
        a->R, a->num_updates, a->updates, a->recovery_data, a->L->bulk_bytes);
}

CHEETAH_NOINLINE void execute_wide_tier_updates(const PuTierRunArgs* a) noexcept {
    bool bulk_done_by_cantor = false;
    if (a->isa_tier == static_cast<uint32_t>(CHEETAH_ISA_AVX512_GFNI) &&
        a->desc->family == ShardECFamily::PhiLCH16 &&
        a->L->bulk_bytes >= 64u &&
        a->R >= 64u &&
        (a->R & (a->R - 1u)) == 0u) {
        if (try_wide_cantor_gf16(a)) {
            if (a->L->tail_bytes == 0u) {
                return;
            }
            bulk_done_by_cantor = true;
        }
    }
    auto* stepper_state =
        ::new (static_cast<void*>(a->ws_view->coset_scratch)) detail_gen::PuPanelStepperState();

    const size_t per_thread_slab_stride =
        static_cast<size_t>(a->ws_view->u_chunk) * kUpdateTileBytes;
    uint32_t u_scan = 0u;
    while (u_scan < a->num_updates) {
        uint32_t chunk_src_u[kUpdateMaxPanelU]{};
        uint32_t chunk_idx[kUpdateMaxPanelU]{};
        uint32_t u_cnt = 0u;
        const uint32_t chunk_cap = a->ws_view->u_chunk;
        while (u_scan < a->num_updates && u_cnt < chunk_cap) {
            const uint32_t cur_u = u_scan++;
            const CheetahParityUpdate& d = a->updates[cur_u];
            if ((d.old_data != nullptr) &&
                d.old_data == d.new_data) {
                continue;
            }
            chunk_src_u[u_cnt] = cur_u;
            chunk_idx[u_cnt] = d.original_index;
            ++u_cnt;
        }
        if (u_cnt == 0u) break;

        init_wide_stepper_chunk(stepper_state, *a->desc, chunk_idx, u_cnt);

        const uint32_t panel_cap =
            (a->R <= 4u)
                ? a->R
                : std::min<uint32_t>(
                      a->R, std::max<uint32_t>(
                                4u, static_cast<uint32_t>(kUpdateCoeffPanelWords / u_cnt) &
                                        ~uint32_t{3u}));

        for (uint32_t r_lo = 0u; r_lo < a->R; r_lo += panel_cap) {
            const uint32_t r_cnt = std::min<uint32_t>(panel_cap, a->R - r_lo);
            fill_wide_stepper_panel(stepper_state, *a->desc, r_lo, r_cnt,
                                    a->col_cache, a->col_cache_bytes, a->ws_view->coeff_panel);

            bool row0_ones = (r_lo == 0u);
            if (row0_ones) {
                for (uint32_t u = 0u; u < u_cnt; ++u) {
                    if (a->ws_view->coeff_panel[u] != 1u) {
                        row0_ones = false;
                        break;
                    }
                }
            }

            const PuPanelExecCtx pctx{
                a->desc, a->kt, a->updates, chunk_src_u, a->ws_view->coeff_panel,
                a->recovery_data, a->L->bulk_bytes, u_cnt, r_lo, r_cnt, a->isa_tier, row0_ones
            };

            if (!bulk_done_by_cantor && a->L->bulk_bytes > 0u) {
                if (a->eff_nt > 1u && a->pool != nullptr && a->num_bulk_tiles > 1u) {
                    (void)a->pool->dispatch_subset(
                        a->eff_nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                            const size_t t_lo = mul_div_size_safe(a->num_bulk_tiles, tid, nthr);
                            const size_t t_hi = mul_div_size_safe(a->num_bulk_tiles, tid + 1u, nthr);
                            uint8_t* t_slab = a->ws_view->delta_tile_slab +
                                              static_cast<size_t>(tid) * per_thread_slab_stride;
                            execute_bulk_panel_tiles_t<true>(&pctx, t_lo, t_hi, t_slab);
                        });
                } else {
                    execute_bulk_panel_tiles_t<true>(&pctx, 0u, a->num_bulk_tiles,
                                                    a->ws_view->delta_tile_slab);
                }
            }

            if (a->L->tail_bytes > 0u) {
                execute_terminal_tail_panel(&pctx, *a->L);
            }
        }
    }
}

struct PuBatchEntryArgs {
    const IErasureCodec* codec;
    const uint8_t* col_cache;
    size_t col_cache_bytes;
    size_t buffer_bytes;
    const CheetahParityUpdate* updates;
    void* const* recovery_data;
    PinnedThreadPool* pool;
    uint32_t R;
    uint32_t num_updates;
    CheetahCpuIsa resolved_isa;
    uint8_t granularity;
};

// Stably sort `<= 64` 8-bit descriptor indices by `(updates[ord].original_index, ord)` so
// duplicate-index updates execute in exact caller order with 0 extra descriptor copies.
inline void sort_parity_update_indices_64(const CheetahParityUpdate* updates,
                                          uint8_t* ord,
                                          uint32_t n) noexcept {
    for (uint32_t i = 1u; i < n; ++i) {
        const uint8_t cur = ord[i];
        const uint32_t cur_orig = updates[cur].original_index;
        uint32_t j = i;
        while (j > 0u) {
            const uint8_t prev = ord[j - 1u];
            const uint32_t prev_orig = updates[prev].original_index;
            if (prev_orig < cur_orig || (prev_orig == cur_orig && prev < cur)) {
                break;
            }
            ord[j] = prev;
            --j;
        }
        ord[j] = cur;
    }
}

inline void heapsort_parity_updates(CheetahParityUpdate* arr, uint32_t n) noexcept {
    if (n <= 1u) return;
    auto sift_down = [&](uint32_t start, uint32_t end) noexcept {
        uint32_t root = start;
        while (true) {
            const uint32_t child = 2u * root + 1u;
            if (child >= end) break;
            uint32_t swap_idx = root;
            if (arr[swap_idx].original_index < arr[child].original_index) {
                swap_idx = child;
            }
            if (child + 1u < end && arr[swap_idx].original_index < arr[child + 1u].original_index) {
                swap_idx = child + 1u;
            }
            if (swap_idx == root) break;
            const CheetahParityUpdate tmp = arr[root];
            arr[root] = arr[swap_idx];
            arr[swap_idx] = tmp;
            root = swap_idx;
        }
    };
    for (uint32_t i = n / 2u; i > 0u; --i) {
        sift_down(i - 1u, n);
    }
    for (uint32_t end = n - 1u; end > 0u; --end) {
        const CheetahParityUpdate tmp = arr[0];
        arr[0] = arr[end];
        arr[end] = tmp;
        sift_down(0u, end);
    }
}

CHEETAH_NOINLINE void exec_sorted_unique_wave(const PuBatchEntryArgs* e,
                                              const ShardECWireDescriptor& desc,
                                              const shard_ec::ShardECKernelTable& kt,
                                              const ShardTailLayout& L,
                                              size_t num_bulk_tiles,
                                              UpdateWorkspaceView& ws_view,
                                              const CheetahParityUpdate* wave_updates,
                                              uint32_t wave_count,
                                              uint32_t active_wave) noexcept {
    if (wave_count == 0u || active_wave == 0u) return;
    const uint64_t total_work =
        sat_mul_u64(sat_mul_u64(static_cast<uint64_t>(e->R), active_wave), e->buffer_bytes);

    if (e->R == 1u && desc.is_raid5) {
        const size_t r5_tiles =
            (e->buffer_bytes / kUpdateTileBytes) +
            ((e->buffer_bytes % kUpdateTileBytes) != 0u ? 1u : 0u);
        const uint32_t r5_nt = update_thread_cap(total_work, e->pool, r5_tiles);
        execute_raid5_updates(kt, e->buffer_bytes, wave_updates, wave_count,
                              static_cast<uint8_t*>(e->recovery_data[0]),
                              (r5_nt > 1u) ? e->pool : nullptr, r5_nt);
        return;
    }

    const bool use_small_stack_tier =
        (e->R <= kUpdateZeroWsMaxR && active_wave <= kUpdateZeroWsMaxU);
    uint32_t nt = update_thread_cap(total_work, e->pool, num_bulk_tiles);
    if (!use_small_stack_tier) {
        nt = std::min<uint32_t>(nt, ws_view.slab_threads);
    }
    uint32_t cantor_nt = 1u;
    if (!use_small_stack_tier &&
        e->resolved_isa == CHEETAH_ISA_AVX512_GFNI &&
        desc.family == ShardECFamily::PhiLCH16 &&
        L.bulk_bytes >= 128u &&
        e->R >= 64u &&
        (e->R & (e->R - 1u)) == 0u) {
        cantor_nt = update_thread_cap(total_work, e->pool, L.bulk_bytes >> 6u);
    }
    const bool use_pool = (nt > 1u || cantor_nt > 1u);

    const PuTierRunArgs targs{
        &desc, &kt, &L, e->col_cache, e->col_cache_bytes, wave_updates, e->recovery_data,
        &ws_view, use_pool ? e->pool : nullptr, num_bulk_tiles, e->R, wave_count,
        nt, cantor_nt, static_cast<uint32_t>(e->resolved_isa)
    };

    if (use_small_stack_tier) {
        execute_small_tier_updates(&targs);
    } else {
        execute_wide_tier_updates(&targs);
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CHEETAH_NOINLINE CheetahResult exec_update_batch_entry(const PuBatchEntryArgs* e,
                                                       UpdateWorkspaceView& ws_view) noexcept {

    const ShardECWireDescriptor desc = detail_pu_leaf::pu_codec_describe(e->codec);
    if (desc.family == ShardECFamily::Unsupported || desc.is_midrate_full ||
        desc.has_gl8_conj || !desc.use_standard_cantor) {
        return CHEETAH_UNSUPPORTED;
    }

    uint32_t active_total = 0u;
    bool strictly_asc = true;
    for (uint32_t u = 0u; u < e->num_updates; ++u) {
        const CheetahParityUpdate& d = e->updates[u];
        if (u > 0u && d.original_index <= e->updates[u - 1u].original_index) {
            strictly_asc = false;
        }
        if ((d.old_data != nullptr) && d.old_data == d.new_data) {
            continue;
        }
        ++active_total;
    }
    if (active_total == 0u) {
        return CHEETAH_SUCCESS;
    }

    const shard_ec::ShardECKernelTable& kt =
        shard_ec::get_shard_ec_kernels(static_cast<uint32_t>(e->resolved_isa));
    const uint8_t pkt_bytes =
        (desc.packet_bytes >= 64u) ? static_cast<uint8_t>(desc.packet_bytes) : uint8_t{64u};
    ShardTailLayout L =
        make_shard_tail_layout(e->buffer_bytes, e->granularity, pkt_bytes, desc.planar_altmap);
    if (desc.field_bits == 8u) {
        L.bulk_bytes = e->buffer_bytes;
        L.tail_bytes = 0u;
    }
    const size_t num_bulk_tiles =
        (L.bulk_bytes / kUpdateTileBytes) + ((L.bulk_bytes % kUpdateTileBytes) != 0u ? 1u : 0u);

    if (strictly_asc) [[likely]] {
        exec_sorted_unique_wave(
            e, desc, kt, L, num_bulk_tiles, ws_view, e->updates, e->num_updates, active_total);
        return CHEETAH_SUCCESS;
    }

    if (e->num_updates <= 64u) {
        uint8_t ord[64];
        uint32_t rem = 0u;
        for (uint32_t u = 0u; u < e->num_updates; ++u) {
            const CheetahParityUpdate& d = e->updates[u];
            if ((d.old_data != nullptr) && d.old_data == d.new_data) {
                continue;
            }
            ord[rem++] = static_cast<uint8_t>(u);
        }
        assert(rem == active_total);
        sort_parity_update_indices_64(e->updates, ord, rem);
        uint8_t run_pos[64];
        uint8_t run_end[64];
        uint8_t active_runs[64];
        uint32_t n_runs = 0u;
        for (uint32_t i = 0u; i < rem;) {
            const uint32_t orig_idx = e->updates[ord[i]].original_index;
            uint32_t j = i + 1u;
            while (j < rem && e->updates[ord[j]].original_index == orig_idx) {
                ++j;
            }
            run_pos[n_runs] = static_cast<uint8_t>(i);
            run_end[n_runs] = static_cast<uint8_t>(j);
            active_runs[n_runs] = static_cast<uint8_t>(n_runs);
            ++n_runs;
            i = j;
        }
        CheetahParityUpdate wave_buf[64];
        uint32_t n_active = n_runs;
        while (n_active > 0u) {
            uint32_t w_cnt = 0u;
            uint32_t next_active = 0u;
            for (uint32_t r = 0u; r < n_active; ++r) {
                const uint8_t rid = active_runs[r];
                const uint8_t p = run_pos[rid];
                wave_buf[w_cnt++] = e->updates[ord[p]];
                if (static_cast<uint8_t>(p + 1u) < run_end[rid]) {
                    run_pos[rid] = static_cast<uint8_t>(p + 1u);
                    active_runs[next_active++] = rid;
                }
            }
            exec_sorted_unique_wave(
                e, desc, kt, L, num_bulk_tiles, ws_view, wave_buf, w_cnt, w_cnt);
            n_active = next_active;
        }
        return CHEETAH_SUCCESS;
    }

    CheetahParityUpdate* sorted_buf = ws_view.sorted_updates_a;
    CheetahParityUpdate* wave_buf = ws_view.sorted_updates_b;
    UpdateDupRun* runs = ws_view.dup_runs;
    if (!sorted_buf || !wave_buf || !runs) {
        return CHEETAH_INTERNAL_ERROR;
    }

    uint32_t rem = 0u;
    for (uint32_t u = 0u; u < e->num_updates; ++u) {
        const CheetahParityUpdate& d = e->updates[u];
        if ((d.old_data != nullptr) && d.old_data == d.new_data) {
            continue;
        }
        sorted_buf[rem++] = d;
    }
    heapsort_parity_updates(sorted_buf, rem);

    // Emit Wave 0 and record active duplicate-index runs in a single O(U) scan
    // so total descriptor copies across ALL waves equals `rem <= U` (strictly O(U)!).
    uint32_t w0_cnt = 0u;
    uint32_t n_runs = 0u;
    uint32_t idx_scan = 0u;
    while (idx_scan < rem) {
        const uint32_t orig_idx = sorted_buf[idx_scan].original_index;
        wave_buf[w0_cnt++] = sorted_buf[idx_scan];
        uint32_t run_end = idx_scan + 1u;
        while (run_end < rem && sorted_buf[run_end].original_index == orig_idx) {
            ++run_end;
        }
        if (run_end > idx_scan + 1u) {
            runs[n_runs++] = UpdateDupRun{idx_scan + 1u, run_end};
        }
        idx_scan = run_end;
    }
    if (w0_cnt > 0u) {
        exec_sorted_unique_wave(e, desc, kt, L, num_bulk_tiles, ws_view, wave_buf, w0_cnt, w0_cnt);
    }
    while (n_runs > 0u) {
        uint32_t w_cnt = 0u;
        uint32_t nxt_runs = 0u;
        for (uint32_t r = 0u; r < n_runs; ++r) {
            UpdateDupRun dr = runs[r];
            wave_buf[w_cnt++] = sorted_buf[dr.cur++];
            if (dr.cur < dr.end) {
                runs[nxt_runs++] = dr;
            }
        }
        exec_sorted_unique_wave(e, desc, kt, L, num_bulk_tiles, ws_view, wave_buf, w_cnt, w_cnt);
        n_runs = nxt_runs;
    }
    return CHEETAH_SUCCESS;
}

}  // namespace

uint8_t resolve_plan_granularity(const IErasureCodec* codec,
                                 uint32_t K,
                                 uint32_t R,
                                 CheetahEngine resolved_engine) noexcept {
    if (R == 0u) return 1u;
    if (codec) {
        const ShardECWireDescriptor desc = detail_pu_leaf::pu_codec_describe(codec);
        if (desc.sym_bytes == 1u || desc.sym_bytes == 2u || desc.sym_bytes == 4u) {
            return desc.sym_bytes;
        }
        const uint32_t bits = detail_pu_leaf::pu_codec_symbol_bits(codec);
        if (bits == 8u) return 1u;
        if (bits == 16u) return 2u;
        if (bits == 32u) return 4u;
    }
    const uint64_t N = static_cast<uint64_t>(K) + static_cast<uint64_t>(R);
    if (resolved_engine == CHEETAH_ENGINE_GF256_LCH) return 1u;
    if (resolved_engine == CHEETAH_ENGINE_DIRECT) return (N <= 256u) ? 1u : 2u;
    if (resolved_engine == CHEETAH_ENGINE_PHILCH32) return 4u;
    return (N <= 65536u) ? 2u : 4u;
}

bool layout_update_workspace_checked(const IErasureCodec* codec,
                                     uint32_t K,
                                     uint32_t R,
                                     uint8_t granularity,
                                     size_t buffer_bytes,
                                     uint32_t num_updates,
                                     size_t& out_bytes) noexcept {
    out_bytes = 0u;
    if (K == 0u || !valid_update_buffer_size(buffer_bytes, granularity) || num_updates > K) {
        return false;
    }
    if (R == 0u || num_updates == 0u) {
        return true;
    }
    if (!codec) {
        return false;
    }
    const ShardECWireDescriptor desc = detail_pu_leaf::pu_codec_describe(codec);
    if (desc.family == ShardECFamily::Unsupported || desc.is_midrate_full ||
        desc.has_gl8_conj || !desc.use_standard_cantor) {
        return false;
    }
    UpdateWorkspaceView view{};
    if (!build_update_workspace_layout(K, R, granularity, buffer_bytes, num_updates,
                                       nullptr, 0u, view)) {
        return false;
    }
    out_bytes = view.total_bytes;
    return true;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((aligned(64)))
#endif
CheetahResult execute_plan_update_parity_batch(const IErasureCodec* codec,
                                               overlap::ByteSpan plan_span,
                                               uint32_t K,
                                               uint32_t R,
                                               uint8_t granularity,
                                               CheetahEngine /*resolved_engine*/,
                                               CheetahCpuIsa resolved_isa,
                                               const uint8_t* col_cache,
                                               size_t col_cache_bytes,
                                               size_t buffer_bytes,
                                               uint32_t num_updates,
                                               const CheetahParityUpdate* updates,
                                               void* const* recovery_data,
                                               void* workspace,
                                               size_t workspace_bytes,
                                               PinnedThreadPool* pool) noexcept {
    UpdateWorkspaceView ws_view{};
    const CheetahResult vrc = validate_and_carve_update_batch(
        codec, plan_span, K, R, granularity, col_cache, col_cache_bytes,
        buffer_bytes, num_updates, updates, recovery_data,
        workspace, workspace_bytes, ws_view);
    if (vrc != CHEETAH_SUCCESS || num_updates == 0u || R == 0u) {
        return vrc;
    }
    const PuBatchEntryArgs e{
        codec, col_cache, col_cache_bytes, buffer_bytes, updates, recovery_data,
        pool, R, num_updates, resolved_isa, granularity
    };
    return exec_update_batch_entry(&e, ws_view);
}

}  // namespace cheetah_core::parity_update
