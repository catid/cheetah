// Baseline C++20 TU for Path A (Rational-32) and Path B (Compact-64) guarded Cantor GF(2^16)
// incremental parity update plan builders and slice-parallel MT dispatch.
// Kept separate from `shard_ec.cpp` and `parity_update.cpp` so `generator_column.hpp` and
// Cantor LCH plan builders never consume GCC `-O3` `--param inline-unit-growth` budget on
// unrelated GF256_LCH / small-tier parity-update hot paths.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>

#include "core/codec_api.hpp"
#include "core/parity_update.hpp"
#include "core/generator_column.hpp"
#include "core/topology.hpp"
#include "core/update_layout.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

namespace cheetah_core::parity_update::detail_pu_leaf {

namespace {

CHEETAH_NOINLINE void pu_lch_transform_u16(uint16_t* v,
                                           uint32_t n,
                                           uint32_t lg,
                                           uint32_t base,
                                           bool inverse,
                                           const detail_gen::PuGeneratorModel& m) noexcept {
    for (uint32_t a = 0u; a < lg; ++a) {
        const uint32_t j = inverse ? a : (lg - 1u - a);
        const uint32_t h = uint32_t{1u} << j;
        for (uint32_t b = 0u; b < n; b += 2u * h) {
            const uint32_t w =
                detail_gen::pu_eval_cantor_s_k(m.f, j, m.alpha_parity(base + b));
            for (uint32_t i = 0u; i < h; ++i) {
                uint16_t x = v[b + i];
                uint16_t y = v[b + i + h];
                if (inverse) y = static_cast<uint16_t>(y ^ x);
                x = static_cast<uint16_t>(x ^ m.f.mul(w, y));
                if (!inverse) y = static_cast<uint16_t>(y ^ x);
                v[b + i] = x;
                v[b + i + h] = y;
            }
        }
    }
}

// Pure ind==0 plan-builder leaves so PuGeneratorModel never sits on active indirect-call frames!
CHEETAH_NOINLINE int pu_build_compact64_plan_leaf(
    const ShardECWireDescriptor& desc,
    const CheetahParityUpdate* updates,
    uint32_t total_updates,
    uint32_t& cursor,
    uint32_t& out_run_cnt,
    shard_ec::PuCompact64Plan* plan,
    shard_ec::PuUpdatePairPtrs* pairs) noexcept {
    const CheetahParityUpdate* run_ptrs[64];
    uint32_t num_updates = 0u;
    uint32_t origin = 0u;
    while (cursor < total_updates) {
        const CheetahParityUpdate& d = updates[cursor];
        if (d.old_data != nullptr && d.old_data == d.new_data) {
            ++cursor;
            continue;
        }
        const uint32_t orig = d.original_index & ~uint32_t{63u};
        if (num_updates == 0u) {
            origin = orig;
        } else if (orig != origin || num_updates >= 64u) {
            break;
        }
        run_ptrs[num_updates++] = &d;
        ++cursor;
    }
    out_run_cnt = num_updates;
    if (num_updates == 0u) return 0;
    detail_gen::PuGeneratorModel m{};
    m.init(desc);
    std::memset(plan, 0, sizeof(*plan));
    for (uint32_t h = 1u, lg_h = 0u; h < 64u; h <<= 1u, ++lg_h) {
        for (uint32_t b = 0u; b < 64u; b += 2u * h) {
            plan->inv[b + h] = static_cast<uint16_t>(
                detail_gen::pu_eval_cantor_s_k(m.f, lg_h, m.alpha_data(origin + b)));
        }
    }
    const uint32_t y0 = m.alpha_data(origin);
    const uint32_t t_num = detail_gen::pu_eval_cantor_s_k(m.f, m.t_dim, y0);
    const uint32_t s_den = detail_gen::pu_eval_cantor_s_k(m.f, 6u, y0 ^ m.alpha_parity(0u));
    if (s_den == 0u) return -1;
    plan->scale0 = static_cast<uint16_t>(m.f.div(t_num, s_den));

    for (uint32_t h = 32u, lg_h = 5u; h > 0u; h >>= 1u, --lg_h) {
        for (uint32_t j = 0u; j < 64u; j += 2u * h) {
            const uint32_t z = detail_gen::pu_eval_cantor_s_k(m.f, lg_h, m.alpha_parity(j));
            plan->tw_idx[j + h] = static_cast<uint8_t>(z & 0xFFu);
        }
    }
    for (uint32_t j = 0u; j < num_updates; ++j) {
        const CheetahParityUpdate& u = *run_ptrs[j];
        pairs[j].old_ptr = static_cast<const uint8_t*>(u.old_data);
        pairs[j].new_ptr = static_cast<const uint8_t*>(u.new_data);
        pairs[j].rel_idx = u.original_index - origin;
        pairs[j].pad0    = 0u;
    }
    return 1;
}

CHEETAH_NOINLINE bool pu_scan_rational32_chunk_leaf(
    const CheetahParityUpdate* updates,
    uint32_t total_updates,
    uint32_t& cursor,
    uint32_t& out_begin,
    uint32_t& out_end,
    uint32_t& out_cnt) noexcept {
    out_begin = cursor;
    uint32_t cnt = 0u;
    while (cursor < total_updates && cnt < 32u) {
        const CheetahParityUpdate& d = updates[cursor++];
        if (d.old_data != nullptr && d.old_data == d.new_data) {
            continue;
        }
        ++cnt;
    }
    out_end = cursor;
    out_cnt = cnt;
    return cnt > 0u;
}

CHEETAH_NOINLINE bool pu_build_rational32_plan_leaf(
    const ShardECWireDescriptor& desc,
    const CheetahParityUpdate* updates,
    uint32_t chunk_begin,
    uint32_t chunk_end,
    uint32_t num_active,
    uint32_t r_base,
    uint32_t r_count,
    shard_ec::PuRational32Plan* plan,
    shard_ec::PuUpdatePairPtrs* pairs) noexcept {
    const CheetahParityUpdate* chunk_ptrs[32];
    uint32_t k = 0u;
    for (uint32_t idx = chunk_begin; idx < chunk_end && k < 32u; ++idx) {
        const CheetahParityUpdate& d = updates[idx];
        if (d.old_data != nullptr && d.old_data == d.new_data) continue;
        chunk_ptrs[k++] = &d;
    }
    if (num_active == 0u || num_active > 32u || r_count == 0u || r_count > 1024u ||
        (r_count & 31u) != 0u) {
        return false;
    }
    detail_gen::PuGeneratorModel m{};
    m.init(desc);
    std::memset(plan, 0, sizeof(*plan));
    plan->num_rows   = static_cast<uint16_t>(r_count);
    plan->num_active = static_cast<uint8_t>(num_active);

    const uint32_t y_dummy = m.alpha_data(0u);
    uint32_t y_poles[32];
    for (uint32_t j = 0u; j < 32u; ++j) {
        y_poles[j] = (j < num_active) ? m.alpha_data(chunk_ptrs[j]->original_index) : y_dummy;
    }

    uint16_t D[32];
    uint16_t c[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        uint32_t prod = 1u;
        const uint32_t xp = m.alpha_parity(i);
        for (uint32_t j = 0u; j < 32u; ++j) {
            prod = m.f.mul(prod, xp ^ y_poles[j]);
        }
        D[i] = static_cast<uint16_t>(prod);
    }

    for (uint32_t j = 0u; j < num_active; ++j) {
        const CheetahParityUpdate& u = *chunk_ptrs[j];
        const uint32_t y = y_poles[j];
        const uint32_t t_num = detail_gen::pu_eval_cantor_s_k(m.f, m.t_dim, y);
        for (uint32_t i = 0u; i < 32u; ++i) {
            c[i] = static_cast<uint16_t>(m.f.mul(D[i], m.f.div(t_num, m.alpha_parity(i) ^ y)));
        }
        pu_lch_transform_u16(c, 32u, 5u, 0u, true, m);
        std::memcpy(plan->w_col_major + j * 32u, c, sizeof(c));

        pairs[j].old_ptr = static_cast<const uint8_t*>(u.old_data);
        pairs[j].new_ptr = static_cast<const uint8_t*>(u.new_data);
        pairs[j].rel_idx = u.original_index;
        pairs[j].pad0    = 0u;
    }
    pu_lch_transform_u16(D, 32u, 5u, 0u, true, m);

    for (uint32_t b = 0u; b < r_count; b += 32u) {
        std::memcpy(c, D, sizeof(D));
        pu_lch_transform_u16(c, 32u, 5u, r_base + b, false, m);
        const uint32_t shift =
            detail_gen::pu_eval_cantor_s_k(m.f, 5u, m.alpha_parity(r_base + b));
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint32_t den = static_cast<uint32_t>(c[j]) ^ shift;
            if (den == 0u) return false;
            plan->sc[b + j] = static_cast<uint16_t>(m.f.inv(den));
        }
        for (uint32_t h = 16u, lg_h = 4u; h > 0u; h >>= 1u, --lg_h) {
            for (uint32_t j = 0u; j < 32u; j += 2u * h) {
                const uint32_t z =
                    detail_gen::pu_eval_cantor_s_k(m.f, lg_h, m.alpha_parity(r_base + b + j));
                plan->tw_idx[b + j + h] = static_cast<uint8_t>(z & 0xFFu);
            }
        }
    }

    const uint32_t n_grp = (r_count + 255u) >> 8u;
    for (uint32_t g = 0u; g < n_grp; ++g) {
        uint8_t max_lev = 0u;
        const uint32_t ap_g = m.alpha_parity(r_base + g * 256u);
        for (uint32_t lev = 0u; lev < 5u; ++lev) {
            const uint32_t x = detail_gen::pu_eval_cantor_s_k(m.f, lev, ap_g) & 0xFF00u;
            if (x != 0u) {
                max_lev = static_cast<uint8_t>(lev + 1u);
                plan->hi[g][lev] = static_cast<uint16_t>(x);
            } else {
                plan->hi[g][lev] = 0u;
            }
        }
        plan->levels[g] = max_lev;
    }
    return true;
}

inline constexpr size_t kPuCompact64SharedBytes = 8960u;
inline constexpr size_t kPuCompact64WorkerBytes = 8192u;
inline constexpr size_t kPuCompact64MinPanelBytes = 65536u;

inline constexpr size_t kPuRat32SharedBytes = 272960u;
inline constexpr size_t kPuRat32WorkerBytes = 98304u;

inline size_t mul_div_cantor(size_t total, uint32_t num, uint32_t den) noexcept {
    if (den == 0u) return 0u;
    const size_t q = total / den;
    const size_t r = total % den;
    return q * num + (r * num) / den;
}

}  // namespace

CHEETAH_NOINLINE bool pu_try_guarded_cantor_gf16(
    const ShardECWireDescriptor& desc,
    const shard_ec::ShardECKernelTable& kt,
    const UpdateWorkspaceView& ws_view,
    const uint8_t* col_cache,
    size_t col_cache_bytes,
    PinnedThreadPool* pool,
    uint32_t max_threads,
    uint32_t R,
    uint32_t num_updates,
    const CheetahParityUpdate* updates,
    void* const* recovery_data,
    size_t slice_bytes) noexcept {
    auto is_aligned64 = [](const void* p) noexcept -> bool {
        return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
    };
    if (ws_view.zero_workspace_tier || slice_bytes < 64u || (slice_bytes & 63u) != 0u) {
        return false;
    }
    if (col_cache != nullptr && col_cache_bytes > 0u) return false;
    if (desc.family != ShardECFamily::PhiLCH16 ||
        desc.T != R ||
        !desc.is_highrate ||
        desc.has_spillover ||
        desc.is_midrate_full ||
        desc.gamma != 0u ||
        !desc.use_standard_cantor ||
        desc.has_gl8_conj ||
        desc.field_bits != 16u ||
        desc.tower_alpha != 0x20u ||
        !desc.planar_altmap ||
        desc.sym_bytes != 2u ||
        desc.packet_bytes != 64u ||
        R < 64u ||
        (R & (R - 1u)) != 0u) {
        return false;
    }
    if (ws_view.coset_scratch == nullptr || !is_aligned64(ws_view.coset_scratch)) {
        return false;
    }

    uint32_t active_cnt = 0u;
    uint32_t coset_runs = 0u;
    uint32_t prev_origin = 0xFFFFFFFFu;
    for (uint32_t u = 0u; u < num_updates; ++u) {
        const CheetahParityUpdate& d = updates[u];
        if (d.old_data != nullptr && d.old_data == d.new_data) continue;
        const uint32_t origin = d.original_index & ~uint32_t{63u};
        if (origin != prev_origin) {
            ++coset_runs;
            prev_origin = origin;
        }
        ++active_cnt;
    }
    if (active_cnt == 0u) return true;

    const size_t slab_avail =
        (ws_view.delta_tile_slab != nullptr && is_aligned64(ws_view.delta_tile_slab))
            ? (static_cast<size_t>(ws_view.u_chunk) * ws_view.slab_threads * kUpdateTileBytes)
            : size_t{0u};
    const uint32_t eff_cap = (pool != nullptr && max_threads > 1u)
                                 ? std::min<uint32_t>(max_threads, pool->num_threads())
                                 : 1u;

    // Path B (Compact-64): R == 64 with localized coset density >= 6 updates/coset.
    if (R == 64u && kt.pu_compact64_gf16 != nullptr && active_cnt >= 6u * coset_runs) {
        if (ws_view.coeff_panel == nullptr || !is_aligned64(ws_view.coeff_panel) ||
            (kUpdateCoeffPanelWords * sizeof(uint32_t)) < kPuCompact64MinPanelBytes) {
            return false;
        }
        uint8_t* panel_u8 = reinterpret_cast<uint8_t*>(ws_view.coeff_panel);
        constexpr size_t kPanelWorkerSlots =
            (kPuCompact64MinPanelBytes - kPuCompact64SharedBytes) / kPuCompact64WorkerBytes;
        const size_t slab_worker_slots = slab_avail / kPuCompact64WorkerBytes;
        const size_t total_worker_slots = kPanelWorkerSlots + slab_worker_slots;
        if (total_worker_slots == 0u) return false;

        const size_t num_pkts = slice_bytes >> 6u;
        uint32_t cmp_nt = 1u;
        if (eff_cap > 1u && num_pkts >= 6u) {
            const size_t by_pkts = num_pkts / 3u;
            cmp_nt = static_cast<uint32_t>(std::min<size_t>(
                {static_cast<size_t>(eff_cap), total_worker_slots, by_pkts}));
            if (cmp_nt == 0u) cmp_nt = 1u;
        }

        auto get_cmp_worker_ptr = [&](uint32_t tid) noexcept -> void* {
            if (tid < kPanelWorkerSlots) {
                return panel_u8 + kPuCompact64SharedBytes +
                       static_cast<size_t>(tid) * kPuCompact64WorkerBytes;
            }
            return ws_view.delta_tile_slab +
                   static_cast<size_t>(tid - kPanelWorkerSlots) * kPuCompact64WorkerBytes;
        };

        constexpr size_t kCmpPairsOff = (sizeof(shard_ec::PuCompact64Plan) + 63u) & ~size_t{63u};
        static_assert(kCmpPairsOff + 64u * sizeof(shard_ec::PuUpdatePairPtrs) <=
                          kUpdateCosetScratchBytes,
                      "Compact-64 plan + pairs must fit inside 8 KiB coset_scratch");
        auto* plan = ::new (static_cast<void*>(ws_view.coset_scratch)) shard_ec::PuCompact64Plan;
        auto* pairs = start_lifetime_array<shard_ec::PuUpdatePairPtrs>(
            static_cast<void*>(ws_view.coset_scratch + kCmpPairsOff), 64u);

        uint32_t cursor = 0u;
        while (cursor < num_updates) {
            uint32_t run_cnt = 0u;
            const int brc = pu_build_compact64_plan_leaf(
                desc, updates, num_updates, cursor, run_cnt, plan, pairs);
            if (brc < 0) return false;
            if (brc == 0) break;
            // Pre-expand shared GF(2^16) & GF(256) twiddles once on 1T.
            pu_kt_compact64_gf16(kt, plan, nullptr, 0u, nullptr, 0u, 0u, panel_u8, nullptr);

            if (cmp_nt > 1u && pool != nullptr) {
                (void)pool->dispatch_subset(
                    cmp_nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                        const size_t p_lo = mul_div_cantor(num_pkts, tid, nthr);
                        const size_t p_hi = mul_div_cantor(num_pkts, tid + 1u, nthr);
                        if (p_lo < p_hi) {
                            pu_kt_compact64_gf16(kt, plan, pairs, run_cnt, recovery_data,
                                                 p_lo * 64u, (p_hi - p_lo) * 64u,
                                                 panel_u8, get_cmp_worker_ptr(tid));
                        }
                    });
            } else {
                pu_kt_compact64_gf16(kt, plan, pairs, run_cnt, recovery_data,
                                     0u, slice_bytes, panel_u8, get_cmp_worker_ptr(0u));
            }
        }
        return true;
    }

    // Path A (Rational-32): scattered or wide R >= 64 (power of two) with >= 5 active updates.
    if (kt.pu_rational32_gf16 == nullptr || active_cnt < 5u) return false;
    if (R == 64u && active_cnt < 16u) return false;
    if (slab_avail < kPuRat32SharedBytes + kPuRat32WorkerBytes) {
        return false;
    }

    const size_t max_rat_workers = (slab_avail - kPuRat32SharedBytes) / kPuRat32WorkerBytes;
    const size_t unit_bytes = (slice_bytes >= 4096u) ? size_t{1024u} : size_t{64u};
    const size_t num_units = slice_bytes / unit_bytes;
    uint32_t rat_nt = 1u;
    if (eff_cap > 1u && num_units >= 2u) {
        rat_nt = static_cast<uint32_t>(
            std::min<size_t>({static_cast<size_t>(eff_cap), max_rat_workers, num_units}));
        if (rat_nt == 0u) rat_nt = 1u;
    }

    constexpr size_t kRatPairsOff = (sizeof(shard_ec::PuRational32Plan) + 63u) & ~size_t{63u};
    static_assert(kRatPairsOff + 32u * sizeof(shard_ec::PuUpdatePairPtrs) <=
                      kUpdateCosetScratchBytes,
                  "Rational-32 plan + pairs must fit inside 8 KiB coset_scratch");
    auto* plan = ::new (static_cast<void*>(ws_view.coset_scratch)) shard_ec::PuRational32Plan;
    auto* pairs = start_lifetime_array<shard_ec::PuUpdatePairPtrs>(
        static_cast<void*>(ws_view.coset_scratch + kRatPairsOff), 32u);

    uint8_t* rat_shared = ws_view.delta_tile_slab;
    uint8_t* rat_workers_base = ws_view.delta_tile_slab + kPuRat32SharedBytes;

    uint32_t cursor = 0u;
    while (cursor < num_updates) {
        uint32_t chunk_begin = 0u;
        uint32_t chunk_end = 0u;
        uint32_t chunk_cnt = 0u;
        if (!pu_scan_rational32_chunk_leaf(
                updates, num_updates, cursor, chunk_begin, chunk_end, chunk_cnt)) {
            break;
        }

        for (uint32_t r_base = 0u; r_base < R; r_base += 1024u) {
            const uint32_t r_count = std::min<uint32_t>(1024u, R - r_base);
            if (!pu_build_rational32_plan_leaf(
                    desc, updates, chunk_begin, chunk_end, chunk_cnt, r_base, r_count, plan, pairs)) {
                return false;
            }
            // Pre-expand shared Rational-32 tables once on 1T.
            pu_kt_rational32_gf16(kt, plan, nullptr, nullptr, 0u, 0u, rat_shared, nullptr);

            void* const* rec_window = recovery_data + r_base;
            if (rat_nt > 1u && pool != nullptr) {
                (void)pool->dispatch_subset(
                    rat_nt, [&](uint32_t tid, uint32_t nthr, const ThreadContext&) noexcept {
                        const size_t u_lo = mul_div_cantor(num_units, tid, nthr);
                        const size_t u_hi = mul_div_cantor(num_units, tid + 1u, nthr);
                        const size_t off_lo = u_lo * unit_bytes;
                        const size_t off_hi =
                            (tid + 1u == nthr) ? slice_bytes : (u_hi * unit_bytes);
                        if (off_lo < off_hi) {
                            void* w_ptr = rat_workers_base +
                                          static_cast<size_t>(tid) * kPuRat32WorkerBytes;
                            pu_kt_rational32_gf16(
                                kt, plan, pairs, rec_window,
                                off_lo, off_hi - off_lo,
                                rat_shared, w_ptr);
                        }
                    });
            } else {
                pu_kt_rational32_gf16(kt, plan, pairs, rec_window,
                                      0u, slice_bytes, rat_shared, rat_workers_base);
            }
        }
    }
    return true;
}

}  // namespace cheetah_core::parity_update::detail_pu_leaf

namespace cheetah_core::parity_update {

bool init_plan_update_cache(const IErasureCodec* codec,
                            uint32_t K,
                            uint32_t R,
                            uint8_t granularity,
                            NothrowVec<uint8_t>& out_cache) noexcept {
    return populate_plan_col_cache(codec, K, R, granularity, out_cache);
}

}  // namespace cheetah_core::parity_update
