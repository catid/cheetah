#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cheetah_core {

struct ShardTailLayout {
    size_t   total_bytes = 0u;
    size_t   bulk_bytes  = 0u;
    uint32_t tail_bytes  = 0u;
    uint8_t  granularity = 1u;    // 1 (GF8 / R=0), 2 (GF16), or 4 (GF32)
    uint8_t  packet_bytes = 64u;  // 64 (GF8/GF16/R=0) or 128 (GF32)
    bool     planar_altmap = true;
};

inline constexpr ShardTailLayout make_shard_tail_layout(size_t total_bytes,
                                                        uint8_t granularity,
                                                        uint8_t packet_bytes,
                                                        bool planar_altmap = true) noexcept {
    const size_t pkt = (packet_bytes >= 64u) ? static_cast<size_t>(packet_bytes) : size_t{64u};
    const size_t bulk = (total_bytes / pkt) * pkt;
    return ShardTailLayout{
        .total_bytes = total_bytes,
        .bulk_bytes = bulk,
        .tail_bytes = static_cast<uint32_t>(total_bytes - bulk),
        .granularity = (granularity > 0u) ? granularity : uint8_t{1u},
        .packet_bytes = static_cast<uint8_t>(pkt),
        .planar_altmap = planar_altmap,
    };
}

// Stage external wire tail `src_tail[0..L.tail_bytes)` into canonical zero-padded SIMD packet
// `dst_pkt[0..L.packet_bytes)`. If `src_tail == nullptr`, zeroes `dst_pkt`.
inline void stage_tail_in(uint8_t* dst_pkt,
                          const uint8_t* src_tail,
                          const ShardTailLayout& L) noexcept {
    std::memset(dst_pkt, 0, L.packet_bytes);
    if (!src_tail || L.tail_bytes == 0u) return;

    if (L.granularity == 1u || !L.planar_altmap) {
        std::memcpy(dst_pkt, src_tail, L.tail_bytes);
        return;
    }
    if (L.granularity == 2u) {
        // GF(2^16) compact split-plane [h B lo | h B hi] -> [32 B lo | 32 B hi]
        const size_t h = static_cast<size_t>(L.tail_bytes) >> 1u;
        std::memcpy(dst_pkt, src_tail, h);
        std::memcpy(dst_pkt + 32u, src_tail + h, h);
        return;
    }
    // GF(2^32) prefix-preserving 128B + 64B + compact 4-plane layout:
    //   tail <= 64 (h = tail / 4 in 1..16): [h b0 | h b1 | h b2 | h b3] -> dst_pkt[32*p + 0..h)
    //   tail > 64  (h = (tail - 64) / 4 in 1..15): [16 b0..b3][h b0..b3] -> dst_pkt[32*p + 0..16+h)
    if (L.tail_bytes <= 64u) {
        const size_t h = static_cast<size_t>(L.tail_bytes) >> 2u;
        for (size_t p = 0u; p < 4u; ++p) {
            std::memcpy(dst_pkt + p * 32u, src_tail + p * h, h);
        }
    } else {
        const size_t h = static_cast<size_t>(L.tail_bytes - 64u) >> 2u;
        for (size_t p = 0u; p < 4u; ++p) {
            std::memcpy(dst_pkt + p * 32u, src_tail + p * 16u, 16u);
            std::memcpy(dst_pkt + p * 32u + 16u, src_tail + 64u + p * h, h);
        }
    }
}

// Scatter canonical SIMD packet `src_pkt[0..L.packet_bytes)` back to external wire tail
// `dst_tail[0..L.tail_bytes)` (touching strictly `L.tail_bytes` bytes!).
inline void commit_tail_out(uint8_t* dst_tail,
                            const uint8_t* src_pkt,
                            const ShardTailLayout& L) noexcept {
    if (!dst_tail || !src_pkt || L.tail_bytes == 0u) return;

    if (L.granularity == 1u || !L.planar_altmap) {
        std::memcpy(dst_tail, src_pkt, L.tail_bytes);
        return;
    }
    if (L.granularity == 2u) {
        const size_t h = static_cast<size_t>(L.tail_bytes) >> 1u;
        std::memcpy(dst_tail, src_pkt, h);
        std::memcpy(dst_tail + h, src_pkt + 32u, h);
        return;
    }
    if (L.tail_bytes <= 64u) {
        const size_t h = static_cast<size_t>(L.tail_bytes) >> 2u;
        for (size_t p = 0u; p < 4u; ++p) {
            std::memcpy(dst_tail + p * h, src_pkt + p * 32u, h);
        }
    } else {
        const size_t h = static_cast<size_t>(L.tail_bytes - 64u) >> 2u;
        for (size_t p = 0u; p < 4u; ++p) {
            std::memcpy(dst_tail + p * 16u, src_pkt + p * 32u, 16u);
            std::memcpy(dst_tail + 64u + p * h, src_pkt + p * 32u + 16u, h);
        }
    }
}

// In-place XOR canonical SIMD packet `src_pkt[0..L.packet_bytes)` into external wire tail
// `dst_tail[0..L.tail_bytes)` (touching strictly `L.tail_bytes` bytes!).
inline void xor_tail_out(uint8_t* dst_tail,
                         const uint8_t* src_pkt,
                         const ShardTailLayout& L) noexcept {
    if (!dst_tail || !src_pkt || L.tail_bytes == 0u) return;

    auto xor_bytes = [](uint8_t* d, const uint8_t* s, size_t n) noexcept {
        for (size_t i = 0u; i < n; ++i) d[i] ^= s[i];
    };

    if (L.granularity == 1u || !L.planar_altmap) {
        xor_bytes(dst_tail, src_pkt, L.tail_bytes);
        return;
    }
    if (L.granularity == 2u) {
        const size_t h = static_cast<size_t>(L.tail_bytes) >> 1u;
        xor_bytes(dst_tail, src_pkt, h);
        xor_bytes(dst_tail + h, src_pkt + 32u, h);
        return;
    }
    if (L.tail_bytes <= 64u) {
        const size_t h = static_cast<size_t>(L.tail_bytes) >> 2u;
        for (size_t p = 0u; p < 4u; ++p) {
            xor_bytes(dst_tail + p * h, src_pkt + p * 32u, h);
        }
    } else {
        const size_t h = static_cast<size_t>(L.tail_bytes - 64u) >> 2u;
        for (size_t p = 0u; p < 4u; ++p) {
            xor_bytes(dst_tail + p * 16u, src_pkt + p * 32u, 16u);
            xor_bytes(dst_tail + 64u + p * h, src_pkt + p * 32u + 16u, h);
        }
    }
}

// Quarter-plane 64B helpers for GF(2^32) tail_bytes <= 64 ([16 b0 | 16 b1 | 16 b2 | 16 b3]).
inline void stage_tail_in_gf32_q64(uint8_t* dst_pkt64,
                                   const uint8_t* src_tail,
                                   uint32_t tail_bytes,
                                   bool planar_altmap = true) noexcept {
    std::memset(dst_pkt64, 0, 64u);
    if (!src_tail || tail_bytes == 0u) return;
    if (!planar_altmap || tail_bytes == 64u) {
        std::memcpy(dst_pkt64, src_tail, tail_bytes);
        return;
    }
    const size_t h = static_cast<size_t>(tail_bytes) >> 2u;
    for (size_t p = 0u; p < 4u; ++p) {
        std::memcpy(dst_pkt64 + p * 16u, src_tail + p * h, h);
    }
}

inline void commit_tail_out_gf32_q64(uint8_t* dst_tail,
                                     const uint8_t* src_pkt64,
                                     uint32_t tail_bytes,
                                     bool planar_altmap = true) noexcept {
    if (!dst_tail || !src_pkt64 || tail_bytes == 0u) return;
    if (!planar_altmap || tail_bytes == 64u) {
        std::memcpy(dst_tail, src_pkt64, tail_bytes);
        return;
    }
    const size_t h = static_cast<size_t>(tail_bytes) >> 2u;
    for (size_t p = 0u; p < 4u; ++p) {
        std::memcpy(dst_tail + p * h, src_pkt64 + p * 16u, h);
    }
}

}  // namespace cheetah_core
