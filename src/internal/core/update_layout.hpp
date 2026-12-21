#pragma once

// CHEETAH_1.1 Pillar 2: Overflow-Checked Workspace Layout for Incremental Parity Updates
//   - Zero `<bit>` includes (zero `-O0` weak COMDAT symbols).
//   - Guarantees `0 B` required caller workspace whenever `R <= 64 && num_updates <= 4`
//     on valid `(plan, buffer_bytes)` (and on `R == 0` or `num_updates == 0`).
//   - For wide stripes / batches (`R > 64 || num_updates > 4`, up to `N = 16,777,216`):
//       1) `overlap_addrs`: `2 * R * sizeof(uintptr_t)` when `R > 64`
//       2) `coeff_panel`:   `64 KiB` (`16,384` `uint32_t`s) L2-resident coefficient panel
//       3) `delta_tile_slab`: `slab_threads * min(num_updates, 32) * 4,096 B`
//       4) `coset_scratch`: `8,192 B` (`64 B`-aligned) rolling dyadic-coset & batch-inv state

#include <cstddef>
#include <cstdint>
#include <limits>

#include "core/codec_api.hpp"

namespace cheetah_core::parity_update {

inline constexpr uint32_t kUpdateZeroWsMaxR = 64u;
inline constexpr uint32_t kUpdateZeroWsMaxU = 4u;
inline constexpr uint32_t kUpdateMaxPanelU = 32u;
inline constexpr size_t   kUpdateTileBytes = 4096u;
inline constexpr size_t   kUpdateCoeffPanelWords = 16384u;  // 64 KiB (16,384 x uint32_t)
inline constexpr size_t   kUpdateCosetScratchBytes = 8192u; // 8 KiB (64B-aligned)

inline constexpr bool valid_update_buffer_size(size_t buffer_bytes,
                                               uint8_t granularity) noexcept {
    constexpr size_t kMaxBufferBytes = std::numeric_limits<size_t>::max() / size_t{4u};
    const size_t g = (granularity > 0u) ? static_cast<size_t>(granularity) : size_t{1u};
    return buffer_bytes > 0u && buffer_bytes <= kMaxBufferBytes && (buffer_bytes % g) == 0u;
}

struct UpdateWorkspaceView {
    size_t     total_bytes = 0u;
    bool       zero_workspace_tier = true;
    uint32_t   u_chunk = 0u;
    uint32_t   panel_rows = 0u;
    uint32_t   slab_threads = 1u;
    uintptr_t* overlap_addrs = nullptr;
    uint32_t*  coeff_panel = nullptr;
    uint8_t*   delta_tile_slab = nullptr;
    uint8_t*   coset_scratch = nullptr;
    uint8_t*   sorted_updates_a = nullptr;
    uint8_t*   sorted_updates_b = nullptr;
};

// Single-source-of-truth sizing (`ws_base == nullptr`) and carving (`ws_base != nullptr`).
// Returns `false` iff parameters are invalid or workspace arithmetic overflows / is under-sized.
inline bool build_update_workspace_layout(uint32_t K,
                                          uint32_t R,
                                          uint8_t granularity,
                                          size_t buffer_bytes,
                                          uint32_t num_updates,
                                          uint8_t* ws_base,
                                          size_t ws_cap,
                                          UpdateWorkspaceView& out) noexcept {
    out = UpdateWorkspaceView{};
    if (!valid_update_buffer_size(buffer_bytes, granularity) || num_updates > K) {
        return false;
    }
    if (R == 0u || num_updates == 0u) {
        out.zero_workspace_tier = true;
        out.total_bytes = 0u;
        return true;
    }
    if (R <= kUpdateZeroWsMaxR && num_updates <= kUpdateZeroWsMaxU) {
        out.zero_workspace_tier = true;
        out.u_chunk = num_updates;
        out.panel_rows = R;
        out.slab_threads = 1u;
        out.total_bytes = 0u;
        return true;
    }

    out.zero_workspace_tier = false;
    const uint32_t u_chunk = (num_updates < kUpdateMaxPanelU) ? num_updates : kUpdateMaxPanelU;
    uint32_t panel_rows = static_cast<uint32_t>(kUpdateCoeffPanelWords / u_chunk);
    if (panel_rows > 4u) {
        panel_rows &= ~uint32_t{3u};
    }
    if (panel_rows < 4u) {
        panel_rows = 4u;
    }
    if (panel_rows > R) {
        panel_rows = R;
    }

    const size_t tiles_est =
        (buffer_bytes / kUpdateTileBytes) + ((buffer_bytes % kUpdateTileBytes) != 0u ? 1u : 0u);
    const size_t t_clamped = (tiles_est < size_t{1u})
                                 ? size_t{1u}
                                 : ((tiles_est > size_t{64u}) ? size_t{64u} : tiles_est);
    const uint32_t slab_threads = static_cast<uint32_t>(t_clamped);

    out.u_chunk = u_chunk;
    out.panel_rows = panel_rows;
    out.slab_threads = slab_threads;

    CheckedWorkspaceLayout lay(ws_base, ws_cap);
    if (R > kUpdateZeroWsMaxR) {
        size_t ov_cnt = 0u;
        if (!checked_mul_sz(static_cast<size_t>(R), size_t{2u}, ov_cnt)) {
            return false;
        }
        out.overlap_addrs = lay.alloc_array<uintptr_t>(ov_cnt);
    }
    out.coeff_panel = lay.alloc_array<uint32_t>(kUpdateCoeffPanelWords);

    size_t per_thread_slab = 0u;
    size_t total_slab = 0u;
    if (!checked_mul_sz(static_cast<size_t>(u_chunk), kUpdateTileBytes, per_thread_slab) ||
        !checked_mul_sz(static_cast<size_t>(slab_threads), per_thread_slab, total_slab)) {
        return false;
    }
    out.delta_tile_slab = lay.alloc_bytes(total_slab);
    out.coset_scratch = lay.alloc_bytes(kUpdateCosetScratchBytes);
    if (num_updates > 64u) {
        size_t upd_sort_bytes = 0u;
        if (!checked_mul_sz(static_cast<size_t>(num_updates), size_t{24u}, upd_sort_bytes)) {
            return false;
        }
        out.sorted_updates_a = lay.alloc_bytes(upd_sort_bytes);
        out.sorted_updates_b = lay.alloc_bytes(upd_sort_bytes);
    }

    if (lay.overflow) {
        return false;
    }
    out.total_bytes = lay.total_bytes();
    return out.total_bytes != kWorkspaceOverflow;
}

}  // namespace cheetah_core::parity_update
