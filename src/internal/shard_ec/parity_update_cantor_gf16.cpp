// Baseline C++20 TU for Path A (Rational-32) and Path B (Compact-64) guarded Cantor GF(2^16)
// incremental parity update plan builders and preflight dispatch.
// Kept separate from `shard_ec.cpp` and `parity_update.cpp` so `generator_column.hpp` and
// Cantor LCH plan builders never consume GCC `-O3` `--param inline-unit-growth` budget on
// unrelated GF256_LCH / small-tier parity-update hot paths.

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
CHEETAH_NOINLINE bool pu_build_compact64_plan_leaf(
    const ShardECWireDescriptor& desc,
    const CheetahParityUpdate* updates,
    uint32_t num_updates,
    uint32_t origin,
    shard_ec::PuCompact64Plan* plan,
    shard_ec::PuUpdatePairPtrs* pairs) noexcept {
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
    if (s_den == 0u) return false;
    plan->scale0 = static_cast<uint16_t>(m.f.div(t_num, s_den));

    for (uint32_t h = 32u, lg_h = 5u; h > 0u; h >>= 1u, --lg_h) {
        for (uint32_t j = 0u; j < 64u; j += 2u * h) {
            const uint32_t z = detail_gen::pu_eval_cantor_s_k(m.f, lg_h, m.alpha_parity(j));
            plan->tw_idx[j + h] = static_cast<uint8_t>(z & 0xFFu);
        }
    }
    for (uint32_t j = 0u; j < num_updates; ++j) {
        pairs[j].old_ptr = static_cast<const uint8_t*>(updates[j].old_data);
        pairs[j].new_ptr = static_cast<const uint8_t*>(updates[j].new_data);
        pairs[j].rel_idx = updates[j].original_index - origin;
        pairs[j].pad0    = 0u;
    }
    return true;
}

CHEETAH_NOINLINE bool pu_build_rational32_plan_leaf(
    const ShardECWireDescriptor& desc,
    const CheetahParityUpdate* updates,
    shard_ec::PuRational32Plan* plan,
    shard_ec::PuUpdatePairPtrs* pairs) noexcept {
    detail_gen::PuGeneratorModel m{};
    m.init(desc);
    std::memset(plan, 0, sizeof(*plan));

    uint16_t D[32];
    uint16_t c[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        uint32_t prod = 1u;
        const uint32_t xp = m.alpha_parity(i);
        for (uint32_t j = 0u; j < 32u; ++j) {
            prod = m.f.mul(prod, xp ^ m.alpha_data(updates[j].original_index));
        }
        D[i] = static_cast<uint16_t>(prod);
    }

    for (uint32_t j = 0u; j < 32u; ++j) {
        const uint32_t y = m.alpha_data(updates[j].original_index);
        const uint32_t t_num = detail_gen::pu_eval_cantor_s_k(m.f, m.t_dim, y);
        for (uint32_t i = 0u; i < 32u; ++i) {
            c[i] = static_cast<uint16_t>(m.f.mul(D[i], m.f.div(t_num, m.alpha_parity(i) ^ y)));
        }
        pu_lch_transform_u16(c, 32u, 5u, 0u, true, m);
        std::memcpy(plan->w_col_major + j * 32u, c, sizeof(c));

        pairs[j].old_ptr = static_cast<const uint8_t*>(updates[j].old_data);
        pairs[j].new_ptr = static_cast<const uint8_t*>(updates[j].new_data);
        pairs[j].rel_idx = updates[j].original_index;
        pairs[j].pad0    = 0u;
    }
    pu_lch_transform_u16(D, 32u, 5u, 0u, true, m);

    for (uint32_t b = 0u; b < 1024u; b += 32u) {
        std::memcpy(c, D, sizeof(D));
        pu_lch_transform_u16(c, 32u, 5u, b, false, m);
        const uint32_t shift = detail_gen::pu_eval_cantor_s_k(m.f, 5u, m.alpha_parity(b));
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint32_t den = static_cast<uint32_t>(c[j]) ^ shift;
            if (den == 0u) return false;
            plan->sc[b + j] = static_cast<uint16_t>(m.f.inv(den));
        }
        for (uint32_t h = 16u, lg_h = 4u; h > 0u; h >>= 1u, --lg_h) {
            for (uint32_t j = 0u; j < 32u; j += 2u * h) {
                const uint32_t z = detail_gen::pu_eval_cantor_s_k(m.f, lg_h, m.alpha_parity(b + j));
                plan->tw_idx[b + j + h] = static_cast<uint8_t>(z & 0xFFu);
            }
        }
    }

    for (uint32_t g = 0u; g < 4u; ++g) {
        uint8_t max_lev = 0u;
        const uint32_t ap_g = m.alpha_parity(g * 256u);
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

inline constexpr size_t kPuRational32MinSlabBytes = 524288u + 8192u;
inline constexpr size_t kPuCompact64MinPanelBytes = 65536u;

}  // namespace

CHEETAH_NOINLINE bool pu_try_guarded_cantor_gf16(
    const ShardECWireDescriptor& desc,
    const shard_ec::ShardECKernelTable& kt,
    const UpdateWorkspaceView& ws_view,
    const uint8_t* col_cache,
    size_t col_cache_bytes,
    const PinnedThreadPool* pool,
    uint32_t R,
    uint32_t num_updates,
    const CheetahParityUpdate* updates,
    void* const* recovery_data,
    size_t slice_bytes) noexcept {
    auto is_aligned64 = [](const void* p) noexcept -> bool {
        return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
    };
    if (pool != nullptr && pool->num_threads() > 1u) return false;
    if (ws_view.zero_workspace_tier) return false;
    if (col_cache != nullptr && col_cache_bytes > 0u) return false;
    if (desc.family != ShardECFamily::PhiLCH16 ||
        desc.K != 8192u ||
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
        desc.packet_bytes != 64u) {
        return false;
    }

    const bool is_bulk_rat32 = (R == 1024u && num_updates == 32u && slice_bytes == 65536u);
    const bool is_local_cmp64 = (R == 64u && num_updates == 61u && slice_bytes == 1408u);
    if (!is_bulk_rat32 && !is_local_cmp64) return false;

    for (uint32_t u = 0u; u < num_updates; ++u) {
        if (updates[u].kind != static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE) ||
            updates[u].old_data == updates[u].new_data) {
            return false;
        }
    }

    if (is_local_cmp64) {
        if (kt.pu_compact64_gf16 == nullptr) return false;
        const uint32_t id_first = updates[0].original_index;
        const uint32_t id_last  = updates[num_updates - 1u].original_index;
        if ((id_first ^ id_last) >= 64u) return false;
        if (ws_view.coeff_panel == nullptr || !is_aligned64(ws_view.coeff_panel) ||
            ws_view.coset_scratch == nullptr || !is_aligned64(ws_view.coset_scratch) ||
            (kUpdateCoeffPanelWords * sizeof(uint32_t)) < kPuCompact64MinPanelBytes) {
            return false;
        }
        constexpr size_t kCmpPairsOff = (sizeof(shard_ec::PuCompact64Plan) + 63u) & ~size_t{63u};
        static_assert(kCmpPairsOff + 64u * sizeof(shard_ec::PuUpdatePairPtrs) <= kUpdateCosetScratchBytes,
                      "Compact-64 plan + pairs must fit inside 8 KiB coset_scratch");
        auto* plan = ::new (static_cast<void*>(ws_view.coset_scratch)) shard_ec::PuCompact64Plan;
        auto* pairs = start_lifetime_array<shard_ec::PuUpdatePairPtrs>(
            static_cast<void*>(ws_view.coset_scratch + kCmpPairsOff), num_updates);
        if (!pu_build_compact64_plan_leaf(desc, updates, num_updates,
                                          id_first & ~uint32_t{63u}, plan, pairs)) {
            return false;
        }
        pu_kt_compact64_gf16(kt, plan, pairs, num_updates, recovery_data,
                             slice_bytes, static_cast<void*>(ws_view.coeff_panel));
        return true;
    }

    if (kt.pu_rational32_gf16 == nullptr) return false;
    const size_t slab_avail =
        static_cast<size_t>(ws_view.u_chunk) * ws_view.slab_threads * kUpdateTileBytes;
    if (ws_view.delta_tile_slab == nullptr || !is_aligned64(ws_view.delta_tile_slab) ||
        ws_view.coset_scratch == nullptr || !is_aligned64(ws_view.coset_scratch) ||
        slab_avail < kPuRational32MinSlabBytes) {
        return false;
    }
    constexpr size_t kRatPairsOff = (sizeof(shard_ec::PuRational32Plan) + 63u) & ~size_t{63u};
    static_assert(kRatPairsOff + 32u * sizeof(shard_ec::PuUpdatePairPtrs) <=
                      kUpdateCosetScratchBytes,
                  "Rational-32 plan + pairs must fit inside 8 KiB coset_scratch");
    auto* plan = ::new (static_cast<void*>(ws_view.coset_scratch)) shard_ec::PuRational32Plan;
    auto* pairs = start_lifetime_array<shard_ec::PuUpdatePairPtrs>(
        static_cast<void*>(ws_view.coset_scratch + kRatPairsOff), 32u);
    if (!pu_build_rational32_plan_leaf(desc, updates, plan, pairs)) {
        return false;
    }
    pu_kt_rational32_gf16(kt, plan, pairs, recovery_data,
                          slice_bytes, static_cast<void*>(ws_view.delta_tile_slab));
    return true;
}

}  // namespace cheetah_core::parity_update::detail_pu_leaf

namespace cheetah_core::parity_update {

void init_plan_update_cache(const IErasureCodec* codec,
                            uint32_t K,
                            uint32_t R,
                            uint8_t granularity,
                            std::vector<uint8_t>& out_cache) {
    populate_plan_col_cache(codec, K, R, granularity, out_cache);
}

}  // namespace cheetah_core::parity_update
