#include "core/parity_update.hpp"

// CHEETAH_1.1 Pillar 2: O(R * S) Incremental Parity Update Engine (Baseline-ISA TU)
//   - Zero <bit> includes (zero -O0 weak COMDAT symbols) and zero hot-path heap allocations.
//   - Zero caller workspace whenever R <= 64 && num_updates <= 4 on valid (plan, buffer_bytes).
//   - 1-pass ternary-XOR RAID-5 fastpath, Row-0 == 1 pure-XOR fastpath, and 8-ISA single-RMW-pass
//     4-row fused batch loop across arbitrary S % granularity == 0 and 1B pointer alignment.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>

#include "cheetah_compiler.hpp"
#include "core/generator_column.hpp"
#include "core/shard_layout.hpp"
#include "core/update_layout.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

namespace cheetah_core::parity_update {

namespace {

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
    constexpr uint64_t kMinParallelBytes = 262144ULL;
    constexpr uint64_t kBytesPerThread = 65536ULL;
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
    if (c == 0u || len == 0u) return;
    if (c == 1u) {
        kt.mem_xor(dst, src, len);
        return;
    }
    if (desc.field_bits == 8u) {
        kt.scale_gf8(dst, src, len, static_cast<uint8_t>(c), /*xor_acc=*/true);
    } else if (desc.field_bits == 16u) {
        kt.scale_gf16(dst, src, len, static_cast<uint16_t>(c), desc.tower_alpha,
                      desc.planar_altmap, /*xor_acc=*/true);
    } else {
        kt.scale_gf32(dst, src, len, c, desc.tower_alpha, desc.tower_beta, /*xor_acc=*/true);
    }
}

inline void dispatch_scale4_acc(const ShardECWireDescriptor& desc,
                                const shard_ec::ShardECKernelTable& kt,
                                uint8_t* const dsts[4],
                                const uint32_t cs[4],
                                const uint8_t* src,
                                size_t len) noexcept {
    if ((cs[0] | cs[1] | cs[2] | cs[3]) == 0u || len == 0u) return;
    if (desc.field_bits == 8u) {
        const uint8_t c8[4] = {
            static_cast<uint8_t>(cs[0]),
            static_cast<uint8_t>(cs[1]),
            static_cast<uint8_t>(cs[2]),
            static_cast<uint8_t>(cs[3]),
        };
        kt.scale4_gf8(dsts, c8, 4u, src, len, /*xor_acc=*/true);
    } else if (desc.field_bits == 16u) {
        const uint16_t c16[4] = {
            static_cast<uint16_t>(cs[0]),
            static_cast<uint16_t>(cs[1]),
            static_cast<uint16_t>(cs[2]),
            static_cast<uint16_t>(cs[3]),
        };
        kt.scale4_gf16(dsts, c16, 4u, src, len, desc.tower_alpha, desc.planar_altmap,
                       /*xor_acc=*/true);
    } else {
        kt.scale4_gf32(dsts, cs, 4u, src, len, desc.tower_alpha, desc.tower_beta,
                       /*xor_acc=*/true);
    }
}

// Fail-atomic argument, descriptor, aliasing/overlap, and workspace validator.
// Separated into a CHEETAH_NOINLINE leaf so its 2 KiB stack array never adds to worker frames.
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

    const ByteSpan codec_span = codec->object_span();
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
            if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE)) {
                if (overlaps_fn(reinterpret_cast<uintptr_t>(d.old_data)) ||
                    overlaps_fn(reinterpret_cast<uintptr_t>(d.new_data))) {
                    return true;
                }
            } else {
                if (overlaps_fn(reinterpret_cast<uintptr_t>(d.delta))) {
                    return true;
                }
            }
        }
        return false;
    };

    bool rec_disjoint_verified = false;
    if (mono_asc) {
        if (check_inputs_against_sorted([&](uintptr_t x) noexcept {
                return asc_overlaps_point(recovery_data, R, buffer_bytes, x);
            })) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        rec_disjoint_verified = true;
    } else if (mono_desc) {
        if (check_inputs_against_sorted([&](uintptr_t x) noexcept {
                return desc_overlaps_point(recovery_data, R, buffer_bytes, x);
            })) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        rec_disjoint_verified = true;
    } else if (R <= 256u) {
        uintptr_t rec_addrs_small[256];
        for (uint32_t r = 0u; r < R; ++r) {
            rec_addrs_small[r] = reinterpret_cast<uintptr_t>(recovery_data[r]);
        }
        heapsort_uptr(rec_addrs_small, R);
        for (uint32_t r = 1u; r < R; ++r) {
            if ((rec_addrs_small[r] - rec_addrs_small[r - 1u]) < buffer_bytes) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        if (check_inputs_against_sorted([&](uintptr_t x) noexcept {
                return sorted_overlaps_point(rec_addrs_small, R, buffer_bytes, x);
            })) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        rec_disjoint_verified = true;
    }

    UpdateWorkspaceView size_view{};
    if (!build_update_workspace_layout(K, R, granularity, buffer_bytes, num_updates,
                                       nullptr, 0u, size_view)) {
        return CHEETAH_INVALID_SIZE;
    }
    const size_t req_ws = size_view.total_bytes;

    // Step 4 precedence: CHEETAH_WORKSPACE_TOO_SMALL before CHEETAH_BAD_ALIGNMENT when req_ws > 0.
    // When req_ws == 0, (NULL, any workspace_bytes) and (any_ptr, 0) are accepted untouched.
    if (req_ws > 0u) {
        if (!workspace || workspace_bytes < req_ws) return CHEETAH_WORKSPACE_TOO_SMALL;
        if (!is_aligned64_u(workspace)) return CHEETAH_BAD_ALIGNMENT;
        if (!span_valid(workspace, workspace_bytes)) return CHEETAH_INVALID_ARGUMENT;
    } else if (workspace != nullptr && workspace_bytes > 0u) {
        if (!is_aligned64_u(workspace)) return CHEETAH_BAD_ALIGNMENT;
        if (!span_valid(workspace, workspace_bytes)) return CHEETAH_INVALID_ARGUMENT;
    }

    const ByteSpan ws_span =
        (workspace != nullptr && (req_ws > 0u || workspace_bytes > 0u))
            ? make_span(workspace, workspace_bytes)
            : ByteSpan{};

    if (ws_span.len > 0u) {
        if (spans_overlap(ws_span, plan_span) || spans_overlap(ws_span, codec_span) ||
            spans_overlap(ws_span, cache_span) || spans_overlap(ws_span, rec_arr) ||
            spans_overlap(ws_span, upd_arr)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (bbox_overlaps(rec_min, rec_end, ws_span)) {
            for (uint32_t r = 0u; r < R; ++r) {
                if (spans_overlap(make_span(recovery_data[r], buffer_bytes), ws_span)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
        for (uint32_t u = 0u; u < num_updates; ++u) {
            const CheetahParityUpdate& d = updates[u];
            if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE)) {
                if (spans_overlap(ws_span, make_span(d.old_data, buffer_bytes)) ||
                    spans_overlap(ws_span, make_span(d.new_data, buffer_bytes))) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            } else {
                if (spans_overlap(ws_span, make_span(d.delta, buffer_bytes))) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
    }

    if (req_ws > 0u) {
        if (!build_update_workspace_layout(K, R, granularity, buffer_bytes, num_updates,
                                           static_cast<uint8_t*>(workspace), workspace_bytes,
                                           out_ws_view)) {
            return CHEETAH_WORKSPACE_TOO_SMALL;
        }
    } else {
        out_ws_view = size_view;
    }

    if (!rec_disjoint_verified) {
        uintptr_t* addrs = out_ws_view.overlap_addrs;
        if (!addrs) return CHEETAH_INTERNAL_ERROR;
        for (uint32_t r = 0u; r < R; ++r) {
            addrs[r] = reinterpret_cast<uintptr_t>(recovery_data[r]);
        }
        heapsort_uptr(addrs, R);
        for (uint32_t r = 1u; r < R; ++r) {
            if ((addrs[r] - addrs[r - 1u]) < buffer_bytes) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        if (check_inputs_against_sorted([&](uintptr_t x) noexcept {
                return sorted_overlaps_point(addrs, R, buffer_bytes, x);
            })) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }

    return CHEETAH_SUCCESS;
}

// Evaluates G[0..R, active_indices[0..u_cnt)] for the zero-workspace tier (R <= 64 && U <= 4).
CHEETAH_NOINLINE void eval_small_panel_coeffs(const detail_gen::PuGeneratorModel& model,
                                              const uint32_t* active_indices,
                                              uint32_t u_cnt,
                                              const uint8_t* col_cache,
                                              size_t col_cache_bytes,
                                              uint32_t* out_coeffs) noexcept {
    if (model.f.bits == 8u && col_cache != nullptr &&
        col_cache_bytes == static_cast<size_t>(model.K) * model.R) {
        for (uint32_t u = 0u; u < u_cnt; ++u) {
            const uint8_t* col = col_cache + static_cast<size_t>(active_indices[u]) * model.R;
            for (uint32_t r = 0u; r < model.R; ++r) {
                out_coeffs[static_cast<size_t>(r) * u_cnt + u] = col[r];
            }
        }
        return;
    }
    if (model.f.bits == 16u && col_cache != nullptr &&
        col_cache_bytes == size_t{2u} * model.K * model.R) {
        for (uint32_t u = 0u; u < u_cnt; ++u) {
            const uint8_t* col =
                col_cache + static_cast<size_t>(active_indices[u]) * model.R * 2u;
            for (uint32_t r = 0u; r < model.R; ++r) {
                uint16_t v = 0u;
                std::memcpy(&v, col + static_cast<size_t>(r) * 2u, 2u);
                out_coeffs[static_cast<size_t>(r) * u_cnt + u] = v;
            }
        }
        return;
    }
    detail_gen::PuPanelStepperState st{};
    st.prepare(model, active_indices, u_cnt);
    st.fill_panel(model, 0u, model.R, col_cache, col_cache_bytes, out_coeffs);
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
            for (uint32_t u = 0u; u < num_updates; ++u) {
                const CheetahParityUpdate& d = updates[u];
                if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE)) {
                    if (d.old_data == d.new_data) continue;
                    kt.mem_xor_acc2(dst,
                                    static_cast<const uint8_t*>(d.old_data) + off,
                                    static_cast<const uint8_t*>(d.new_data) + off,
                                    take);
                } else {
                    kt.mem_xor(dst, static_cast<const uint8_t*>(d.delta) + off, take);
                }
            }
        }
    };

    if (pool != nullptr && nt > 1u && num_tiles > 1u) {
        pool->dispatch_subset(nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
            const size_t t_lo = mul_div_size_safe(num_tiles, tid, nthr);
            const size_t t_hi = mul_div_size_safe(num_tiles, tid + 1u, nthr);
            run_range(t_lo, t_hi);
        });
    } else {
        run_range(0u, num_tiles);
    }
}

// Single-RMW-pass 4-row fused bulk tile executor over [t_lo * 4096, min(bulk_bytes, t_hi * 4096)).
//   - If thread_delta_slab == nullptr (zero-workspace tier, u_cnt <= 4): uses one fixed 4,096 B
//     stack buffer subdivided into 4096 / 2048 / 1024 B sub-tiles (0 heap/workspace bytes!).
//   - If thread_delta_slab != nullptr (wide tier, u_cnt <= 32): uses thread_delta_slab[u * 4096].
CHEETAH_NOINLINE void execute_bulk_panel_tiles(const ShardECWireDescriptor& desc,
                                               const shard_ec::ShardECKernelTable& kt,
                                               size_t bulk_bytes,
                                               size_t t_lo,
                                               size_t t_hi,
                                               const CheetahParityUpdate* active_upds,
                                               uint32_t u_cnt,
                                               uint32_t r_lo,
                                               uint32_t r_cnt,
                                               const uint32_t* coeff_panel,
                                               bool row0_is_ones,
                                               void* const* recovery_data,
                                               uint8_t* thread_delta_slab) noexcept {
    if (t_lo >= t_hi || bulk_bytes == 0u || r_cnt == 0u || u_cnt == 0u) return;

    alignas(64) uint8_t stack_delta[kUpdateTileBytes];
    uint32_t n_replace = 0u;
    for (uint32_t u = 0u; u < u_cnt; ++u) {
        if (active_upds[u].kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE)) {
            ++n_replace;
        }
    }

    size_t sub_step = kUpdateTileBytes;
    if (thread_delta_slab == nullptr) {
        if (n_replace == 2u) {
            sub_step = 2048u;
        } else if (n_replace >= 3u) {
            sub_step = 1024u;
        }
    }

    const size_t off_begin = t_lo * kUpdateTileBytes;
    const size_t off_end = std::min<size_t>(bulk_bytes, t_hi * kUpdateTileBytes);

    for (size_t off = off_begin; off < off_end; off += sub_step) {
        const size_t sub_len = std::min<size_t>(sub_step, off_end - off);
        uint32_t rep_slot = 0u;
        uint32_t nz_cnt = 0u;
        const uint8_t* nz_ptrs[kUpdateMaxPanelU]{};
        uint32_t nz_u[kUpdateMaxPanelU]{};

        for (uint32_t u = 0u; u < u_cnt; ++u) {
            const CheetahParityUpdate& d = active_upds[u];
            const uint8_t* dp = nullptr;
            if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE)) {
                uint8_t* buf = (thread_delta_slab != nullptr)
                                   ? (thread_delta_slab + static_cast<size_t>(rep_slot) * kUpdateTileBytes)
                                   : (stack_delta + static_cast<size_t>(rep_slot) * sub_step);
                ++rep_slot;
                kt.mem_xor3(buf,
                            static_cast<const uint8_t*>(d.old_data) + off,
                            static_cast<const uint8_t*>(d.new_data) + off,
                            sub_len);
                dp = buf;
            } else {
                dp = static_cast<const uint8_t*>(d.delta) + off;
            }
            if (u_cnt == 1u && kt.or_reduce(dp, sub_len) == 0u) {
                continue;
            }
            nz_ptrs[nz_cnt] = dp;
            nz_u[nz_cnt] = u;
            ++nz_cnt;
        }

        if (nz_cnt == 0u) continue;

        uint32_t rl = 0u;
        if (row0_is_ones && r_lo == 0u) {
            uint8_t* dst0 = static_cast<uint8_t*>(recovery_data[0]) + off;
            for (uint32_t idx = 0u; idx < nz_cnt; ++idx) {
                kt.mem_xor(dst0, nz_ptrs[idx], sub_len);
            }
            rl = 1u;
        }

        // Single-RMW-pass 4-row fused inner loop: recovery[r..r+3][off..off+sub_len) stays hot in L1D!
        for (; rl + 4u <= r_cnt; rl += 4u) {
            const uint32_t r = r_lo + rl;
            uint8_t* dsts[4] = {
                static_cast<uint8_t*>(recovery_data[r + 0u]) + off,
                static_cast<uint8_t*>(recovery_data[r + 1u]) + off,
                static_cast<uint8_t*>(recovery_data[r + 2u]) + off,
                static_cast<uint8_t*>(recovery_data[r + 3u]) + off,
            };
            const uint32_t* c_row0 = coeff_panel + static_cast<size_t>(rl + 0u) * u_cnt;
            const uint32_t* c_row1 = coeff_panel + static_cast<size_t>(rl + 1u) * u_cnt;
            const uint32_t* c_row2 = coeff_panel + static_cast<size_t>(rl + 2u) * u_cnt;
            const uint32_t* c_row3 = coeff_panel + static_cast<size_t>(rl + 3u) * u_cnt;
            for (uint32_t idx = 0u; idx < nz_cnt; ++idx) {
                const uint32_t u = nz_u[idx];
                const uint32_t cs[4] = {c_row0[u], c_row1[u], c_row2[u], c_row3[u]};
                dispatch_scale4_acc(desc, kt, dsts, cs, nz_ptrs[idx], sub_len);
            }
        }

        // 1..3 epilogue parity rows.
        for (; rl < r_cnt; ++rl) {
            uint8_t* dst = static_cast<uint8_t*>(recovery_data[r_lo + rl]) + off;
            const uint32_t* c_row = coeff_panel + static_cast<size_t>(rl) * u_cnt;
            for (uint32_t idx = 0u; idx < nz_cnt; ++idx) {
                const uint32_t u = nz_u[idx];
                dispatch_scale1_acc(desc, kt, dst, nz_ptrs[idx], sub_len, c_row[u]);
            }
        }
    }
}

// Caller-owned terminal packet pass on [L.bulk_bytes, L.total_bytes) (0 bytes touched past S!).
CHEETAH_NOINLINE void execute_terminal_tail_panel(const ShardECWireDescriptor& desc,
                                                  const shard_ec::ShardECKernelTable& kt,
                                                  const ShardTailLayout& L,
                                                  const CheetahParityUpdate* active_upds,
                                                  uint32_t u_cnt,
                                                  uint32_t r_lo,
                                                  uint32_t r_cnt,
                                                  const uint32_t* coeff_panel,
                                                  bool row0_is_ones,
                                                  void* const* recovery_data) noexcept {
    if (L.tail_bytes == 0u || r_cnt == 0u || u_cnt == 0u) return;

    const size_t pkt_len = L.packet_bytes;  // 64 (GF8/GF16) or 128 (GF32)
    alignas(64) uint8_t staged_deltas[kUpdateMaxPanelU][128];
    alignas(64) uint8_t out_pkts[4][128];
    uint8_t raw_delta[128];

    for (uint32_t u = 0u; u < u_cnt; ++u) {
        const CheetahParityUpdate& d = active_upds[u];
        if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE)) {
            const uint8_t* o_tail = static_cast<const uint8_t*>(d.old_data) + L.bulk_bytes;
            const uint8_t* n_tail = static_cast<const uint8_t*>(d.new_data) + L.bulk_bytes;
            for (uint32_t b = 0u; b < L.tail_bytes; ++b) {
                raw_delta[b] = static_cast<uint8_t>(o_tail[b] ^ n_tail[b]);
            }
            stage_tail_in(staged_deltas[u], raw_delta, L);
        } else {
            const uint8_t* d_tail = static_cast<const uint8_t*>(d.delta) + L.bulk_bytes;
            stage_tail_in(staged_deltas[u], d_tail, L);
        }
    }

    uint32_t rl = 0u;
    if (row0_is_ones && r_lo == 0u) {
        uint8_t* dst0_tail = static_cast<uint8_t*>(recovery_data[0]) + L.bulk_bytes;
        for (uint32_t u = 0u; u < u_cnt; ++u) {
            xor_tail_out(dst0_tail, staged_deltas[u], L);
        }
        rl = 1u;
    }

    uint8_t* const out_ptrs[4] = {out_pkts[0], out_pkts[1], out_pkts[2], out_pkts[3]};

    for (; rl + 4u <= r_cnt; rl += 4u) {
        std::memset(out_pkts, 0, sizeof(out_pkts));
        const uint32_t* c_row0 = coeff_panel + static_cast<size_t>(rl + 0u) * u_cnt;
        const uint32_t* c_row1 = coeff_panel + static_cast<size_t>(rl + 1u) * u_cnt;
        const uint32_t* c_row2 = coeff_panel + static_cast<size_t>(rl + 2u) * u_cnt;
        const uint32_t* c_row3 = coeff_panel + static_cast<size_t>(rl + 3u) * u_cnt;
        for (uint32_t u = 0u; u < u_cnt; ++u) {
            const uint32_t cs[4] = {c_row0[u], c_row1[u], c_row2[u], c_row3[u]};
            dispatch_scale4_acc(desc, kt, out_ptrs, cs, staged_deltas[u], pkt_len);
        }
        const uint32_t r = r_lo + rl;
        for (uint32_t k = 0u; k < 4u; ++k) {
            xor_tail_out(static_cast<uint8_t*>(recovery_data[r + k]) + L.bulk_bytes,
                         out_pkts[k], L);
        }
    }

    for (; rl < r_cnt; ++rl) {
        std::memset(out_pkts[0], 0, pkt_len);
        const uint32_t* c_row = coeff_panel + static_cast<size_t>(rl) * u_cnt;
        for (uint32_t u = 0u; u < u_cnt; ++u) {
            dispatch_scale1_acc(desc, kt, out_pkts[0], staged_deltas[u], pkt_len, c_row[u]);
        }
        xor_tail_out(static_cast<uint8_t*>(recovery_data[r_lo + rl]) + L.bulk_bytes,
                     out_pkts[0], L);
    }
}

CHEETAH_NOINLINE void execute_wide_tier_updates(const ShardECWireDescriptor& desc,
                                                const detail_gen::PuGeneratorModel& model,
                                                const shard_ec::ShardECKernelTable& kt,
                                                const ShardTailLayout& L,
                                                size_t num_bulk_tiles,
                                                uint32_t R,
                                                const uint8_t* col_cache,
                                                size_t col_cache_bytes,
                                                uint32_t num_updates,
                                                const CheetahParityUpdate* updates,
                                                void* const* recovery_data,
                                                const UpdateWorkspaceView& ws_view,
                                                PinnedThreadPool* pool,
                                                uint32_t eff_nt) noexcept {
    auto* stepper_state =
        ::new (static_cast<void*>(ws_view.coset_scratch)) detail_gen::PuPanelStepperState();

    const size_t per_thread_slab_stride = static_cast<size_t>(ws_view.u_chunk) * kUpdateTileBytes;
    uint32_t u_scan = 0u;
    while (u_scan < num_updates) {
        CheetahParityUpdate chunk_upds[kUpdateMaxPanelU]{};
        uint32_t chunk_idx[kUpdateMaxPanelU]{};
        uint32_t u_cnt = 0u;
        const uint32_t chunk_cap = ws_view.u_chunk;
        while (u_scan < num_updates && u_cnt < chunk_cap) {
            const CheetahParityUpdate& d = updates[u_scan++];
            if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE) &&
                d.old_data == d.new_data) {
                continue;
            }
            chunk_upds[u_cnt] = d;
            chunk_idx[u_cnt] = d.original_index;
            ++u_cnt;
        }
        if (u_cnt == 0u) break;

        stepper_state->prepare(model, chunk_idx, u_cnt);

        const uint32_t panel_cap =
            (R <= 4u) ? R
                      : std::min<uint32_t>(
                            R, std::max<uint32_t>(
                                   4u, static_cast<uint32_t>(kUpdateCoeffPanelWords / u_cnt) &
                                           ~uint32_t{3u}));

        for (uint32_t r_lo = 0u; r_lo < R; r_lo += panel_cap) {
            const uint32_t r_cnt = std::min<uint32_t>(panel_cap, R - r_lo);
            stepper_state->fill_panel(model, r_lo, r_cnt, col_cache, col_cache_bytes,
                                      ws_view.coeff_panel);

            bool row0_ones = (r_lo == 0u);
            if (row0_ones) {
                for (uint32_t u = 0u; u < u_cnt; ++u) {
                    if (ws_view.coeff_panel[u] != 1u) {
                        row0_ones = false;
                        break;
                    }
                }
            }

            if (L.bulk_bytes > 0u) {
                if (eff_nt > 1u && pool != nullptr && num_bulk_tiles > 1u) {
                    pool->dispatch_subset(
                        eff_nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                            const size_t t_lo = mul_div_size_safe(num_bulk_tiles, tid, nthr);
                            const size_t t_hi = mul_div_size_safe(num_bulk_tiles, tid + 1u, nthr);
                            uint8_t* t_slab =
                                ws_view.delta_tile_slab + static_cast<size_t>(tid) * per_thread_slab_stride;
                            execute_bulk_panel_tiles(desc, kt, L.bulk_bytes, t_lo, t_hi,
                                                     chunk_upds, u_cnt, r_lo, r_cnt,
                                                     ws_view.coeff_panel, row0_ones,
                                                     recovery_data, t_slab);
                        });
                } else {
                    execute_bulk_panel_tiles(desc, kt, L.bulk_bytes, 0u, num_bulk_tiles,
                                             chunk_upds, u_cnt, r_lo, r_cnt,
                                             ws_view.coeff_panel, row0_ones,
                                             recovery_data, ws_view.delta_tile_slab);
                }
            }

            if (L.tail_bytes > 0u) {
                execute_terminal_tail_panel(desc, kt, L, chunk_upds, u_cnt, r_lo, r_cnt,
                                            ws_view.coeff_panel, row0_ones, recovery_data);
            }
        }
    }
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

void init_plan_update_cache(const IErasureCodec* codec,
                            uint32_t K,
                            uint32_t R,
                            uint8_t granularity,
                            std::vector<uint8_t>& out_cache) {
    populate_plan_col_cache(codec, K, R, granularity, out_cache);
}

size_t layout_update_workspace(const IErasureCodec* /*codec*/,
                               uint32_t K,
                               uint32_t R,
                               uint8_t granularity,
                               size_t buffer_bytes,
                               uint32_t num_updates) noexcept {
    UpdateWorkspaceView view{};
    if (!build_update_workspace_layout(K, R, granularity, buffer_bytes, num_updates,
                                       nullptr, 0u, view)) {
        return 0u;
    }
    return view.total_bytes;
}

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
                                               PinnedThreadPool* pool,
                                               std::mutex* pool_mutex) noexcept {
    UpdateWorkspaceView ws_view{};
    const CheetahResult vrc = validate_and_carve_update_batch(
        codec, plan_span, K, R, granularity, col_cache, col_cache_bytes,
        buffer_bytes, num_updates, updates, recovery_data,
        workspace, workspace_bytes, ws_view);
    if (vrc != CHEETAH_SUCCESS || num_updates == 0u || R == 0u) {
        return vrc;
    }

    const ShardECWireDescriptor desc = codec->describe_shard_ec();
    if (desc.family == ShardECFamily::Unsupported || desc.is_midrate_full ||
        desc.has_gl8_conj || !desc.use_standard_cantor) {
        return CHEETAH_UNSUPPORTED;
    }

    // Count non-trivial updates (skipping pointer-identical old_data == new_data after validation!).
    uint32_t active_total = 0u;
    for (uint32_t u = 0u; u < num_updates; ++u) {
        const CheetahParityUpdate& d = updates[u];
        if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE) && d.old_data == d.new_data) {
            continue;
        }
        ++active_total;
    }
    if (active_total == 0u) {
        return CHEETAH_SUCCESS;
    }

    const shard_ec::ShardECKernelTable& kt =
        shard_ec::get_shard_ec_kernels(static_cast<uint32_t>(resolved_isa));

    const uint64_t total_work =
        sat_mul_u64(sat_mul_u64(static_cast<uint64_t>(R), active_total), buffer_bytes);

    // 1. RAID-5 (R == 1, G[0, i] == 1) 1-pass ternary XOR fastpath (0 temp delta buffer!).
    if (R == 1u && desc.is_raid5) {
        const size_t r5_tiles =
            (buffer_bytes / kUpdateTileBytes) + ((buffer_bytes % kUpdateTileBytes) != 0u ? 1u : 0u);
        const uint32_t r5_nt = update_thread_cap(total_work, pool, r5_tiles);
        std::unique_lock<std::mutex> lk;
        if (r5_nt > 1u && pool_mutex != nullptr) {
            lk = std::unique_lock<std::mutex>(*pool_mutex);
        }
        execute_raid5_updates(kt, buffer_bytes, updates, num_updates,
                              static_cast<uint8_t*>(recovery_data[0]),
                              (r5_nt > 1u) ? pool : nullptr, r5_nt);
        return CHEETAH_SUCCESS;
    }

    const uint8_t pkt_bytes =
        (desc.packet_bytes >= 64u) ? static_cast<uint8_t>(desc.packet_bytes) : uint8_t{64u};
    const ShardTailLayout L =
        make_shard_tail_layout(buffer_bytes, granularity, pkt_bytes, desc.planar_altmap);
    const size_t num_bulk_tiles =
        (L.bulk_bytes / kUpdateTileBytes) + ((L.bulk_bytes % kUpdateTileBytes) != 0u ? 1u : 0u);

    detail_gen::PuGeneratorModel model{};
    model.init(desc);

    const bool use_small_stack_tier = (R <= kUpdateZeroWsMaxR && active_total <= kUpdateZeroWsMaxU);
    uint32_t nt = update_thread_cap(total_work, pool, num_bulk_tiles);
    if (!use_small_stack_tier) {
        nt = std::min<uint32_t>(nt, ws_view.slab_threads);
    }
    std::unique_lock<std::mutex> lk;
    if (nt > 1u && pool_mutex != nullptr) {
        lk = std::unique_lock<std::mutex>(*pool_mutex);
    }

    // 2. Zero-Workspace Common Tier (R <= 64 && active_total <= 4): 100% stack-resident!
    if (use_small_stack_tier) {
        CheetahParityUpdate active_small[kUpdateZeroWsMaxU]{};
        uint32_t active_idx[kUpdateZeroWsMaxU]{};
        uint32_t u_cnt = 0u;
        for (uint32_t u = 0u; u < num_updates; ++u) {
            const CheetahParityUpdate& d = updates[u];
            if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE) &&
                d.old_data == d.new_data) {
                continue;
            }
            active_small[u_cnt] = d;
            active_idx[u_cnt] = d.original_index;
            ++u_cnt;
        }

        uint32_t small_coeffs[kUpdateZeroWsMaxR * kUpdateZeroWsMaxU]{};
        eval_small_panel_coeffs(model, active_idx, u_cnt, col_cache, col_cache_bytes, small_coeffs);

        bool row0_ones = true;
        for (uint32_t u = 0u; u < u_cnt; ++u) {
            if (small_coeffs[u] != 1u) {
                row0_ones = false;
                break;
            }
        }

        if (L.bulk_bytes > 0u) {
            if (nt > 1u && pool != nullptr && num_bulk_tiles > 1u) {
                pool->dispatch_subset(
                    nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                        const size_t t_lo = mul_div_size_safe(num_bulk_tiles, tid, nthr);
                        const size_t t_hi = mul_div_size_safe(num_bulk_tiles, tid + 1u, nthr);
                        execute_bulk_panel_tiles(desc, kt, L.bulk_bytes, t_lo, t_hi,
                                                 active_small, u_cnt, 0u, R, small_coeffs,
                                                 row0_ones, recovery_data, nullptr);
                    });
            } else {
                execute_bulk_panel_tiles(desc, kt, L.bulk_bytes, 0u, num_bulk_tiles,
                                         active_small, u_cnt, 0u, R, small_coeffs,
                                         row0_ones, recovery_data, nullptr);
            }
        }

        if (L.tail_bytes > 0u) {
            execute_terminal_tail_panel(desc, kt, L, active_small, u_cnt, 0u, R,
                                        small_coeffs, row0_ones, recovery_data);
        }
        return CHEETAH_SUCCESS;
    }

    // 3. General / Extreme-Scale Tier (R > 64 || active_total > 4, up to N = 16,777,216)
    execute_wide_tier_updates(desc, model, kt, L, num_bulk_tiles, R, col_cache, col_cache_bytes,
                              num_updates, updates, recovery_data, ws_view, pool, nt);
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
