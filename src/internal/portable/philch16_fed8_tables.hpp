#pragma once

// Zero-setup (100% consteval .rodata) GF(2^16) -> GF(2^8) Monic Subfield-Projection
// root locator for standard-Cantor PhiLCH16 (`alpha == 0x20`, `5 <= deg <= 32`,
// `n_par in {256, 512, 1024, 2048, 4096}`).
//
// Evaluates the monic low-byte projection `A_lo(y)` across all 256 elements of
// GF(2^8) / 0x11D via Fedorenko normal-basis cyclotomic-orbit Four-Russians SIMD
// (`2 * r <= deg`) hybridized with direct nibble-multiply singletons (`2 * r > deg`,
// zero-multiply XOR when `c == 1`), reusing `kSplitNibbleTbl` / `kNibblePairTbl`.
//
// Pure-POD, zero STL headers, zero dynamic setup, zero heap allocations, zero spills.
// Included inside `portable_kernels_template.hpp`'s anonymous namespace for SIMD tiers.

#if !defined(CHEETAH_PK_IMPL_SCALAR)

struct Philch16CosetTw {
    uint8_t k0;
    uint8_t k1;
    uint8_t k2;
    uint8_t pad;
};

struct Philch16Fed8Tables {
    static constexpr uint8_t kLeaders[8] = {1u, 3u, 5u, 7u, 9u, 11u, 13u, 15u};
    static constexpr uint8_t kSingletons[15] = {
        3u, 5u, 7u, 9u, 11u, 13u, 15u, 17u, 19u, 21u, 23u, 25u, 27u, 29u, 31u};

    alignas(64) uint8_t orbit_post[8][256]{};
    alignas(64) uint8_t single_pow[15][256]{};
    uint8_t r_cantor[256]{};
    uint8_t basis[8]{};
    uint8_t powers[8][8]{};
    Philch16CosetTw coset_tw[16][6]{};

    static constexpr uint8_t ce_mul8(uint8_t a, uint8_t b) noexcept {
        uint8_t p = 0u;
        for (int i = 0; i < 8; ++i) {
            if (((b >> i) & 1u) != 0u) p = static_cast<uint8_t>(p ^ a);
            a = static_cast<uint8_t>((a << 1u) ^ ((a & 0x80u) != 0u ? 0x1Du : 0u));
        }
        return p;
    }

    static constexpr uint8_t ce_cb8(int c) noexcept {
        constexpr uint8_t beta[8] = {1u, 215u, 78u, 10u, 197u, 72u, 9u, 250u};
        uint8_t x = 0u;
        for (int i = 0; i < 8; ++i) {
            if (((c >> i) & 1) != 0) x = static_cast<uint8_t>(x ^ beta[i]);
        }
        return x;
    }

    static constexpr uint16_t ce_mul16(uint16_t a, uint16_t b) noexcept {
        const uint8_t al = static_cast<uint8_t>(a & 0xFFu);
        const uint8_t ah = static_cast<uint8_t>(a >> 8u);
        const uint8_t bl = static_cast<uint8_t>(b & 0xFFu);
        const uint8_t bh = static_cast<uint8_t>(b >> 8u);
        const uint8_t t = ce_mul8(al, bl);
        const uint8_t h = ce_mul8(ah, bh);
        return static_cast<uint16_t>(
            static_cast<uint8_t>(t ^ ce_mul8(h, 0x20u)) |
            (static_cast<uint16_t>(static_cast<uint8_t>(ce_mul8(al ^ ah, bl ^ bh) ^ t)) << 8u));
    }

    static constexpr int ce_ctz_nz(int m) noexcept {
        int k = 0;
        while (((m >> k) & 1) == 0) ++k;
        return k;
    }

    consteval Philch16Fed8Tables() {
        uint8_t exp_tbl[512]{};
        uint8_t log_tbl[256]{};
        int x = 1;
        for (int i = 0; i < 255; ++i) {
            exp_tbl[i] = static_cast<uint8_t>(x);
            exp_tbl[i + 255] = static_cast<uint8_t>(x);
            log_tbl[x] = static_cast<uint8_t>(i);
            x = (x << 1) ^ ((x & 128) != 0 ? 0x11D : 0);
        }
        exp_tbl[510] = 1u;

        for (int c = 0; c < 256; ++c) {
            r_cantor[ce_cb8(c)] = static_cast<uint8_t>(c);
        }

        for (int k = 0; k < 16; ++k) {
            uint16_t pw = static_cast<uint16_t>(ce_cb8(k)) << 8u;
            for (int i = 0; i < 6; ++i) {
                if (i > 0) pw = ce_mul16(pw, pw);
                const uint8_t c0 = static_cast<uint8_t>(pw & 0xFFu);
                const uint8_t c1 = static_cast<uint8_t>(pw >> 8u);
                coset_tw[k][i] = Philch16CosetTw{
                    c0, ce_mul8(0x20u, c1), static_cast<uint8_t>(c0 ^ c1), 0u};
            }
        }

        uint8_t norm_coord[256]{};
        for (int g = 2; g < 256; ++g) {
            uint8_t b[8]{};
            uint8_t u = static_cast<uint8_t>(g);
            for (int i = 0; i < 8; ++i) {
                b[i] = u;
                u = ce_mul8(u, u);
            }
            uint8_t span[256]{};
            bool ok = true;
            for (int m = 1; m < 256; ++m) {
                const int lsb = ce_ctz_nz(m);
                span[m] = static_cast<uint8_t>(span[m & (m - 1)] ^ b[lsb]);
                if (span[m] == 0u) {
                    ok = false;
                    break;
                }
            }
            if (ok && span[255] == 1u) {
                for (int i = 0; i < 8; ++i) basis[i] = b[i];
                for (int m = 0; m < 256; ++m) {
                    norm_coord[span[m]] = static_cast<uint8_t>(m);
                }
                break;
            }
        }

        for (int oi = 0; oi < 8; ++oi) {
            int e = kLeaders[oi];
            for (int t = 0; t < 8; ++t) {
                powers[oi][t] = static_cast<uint8_t>(e);
                e = (e * 2) % 255;
            }
            orbit_post[oi][0] = 0u;
            for (int y = 1; y < 256; ++y) {
                const uint8_t yr =
                    exp_tbl[(static_cast<int>(kLeaders[oi]) * log_tbl[y]) % 255];
                orbit_post[oi][y] = norm_coord[yr];
            }
        }

        for (int si = 0; si < 15; ++si) {
            const int e = kSingletons[si];
            single_pow[si][0] = 0u;
            for (int y = 1; y < 256; ++y) {
                single_pow[si][y] = exp_tbl[(e * log_tbl[y]) % 255];
            }
        }
    }
};

alignas(64) static constexpr Philch16Fed8Tables kPhilch16Fed8{};

CHEETAH_FORCE_INLINE uint32_t fed8_ctz32(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}

CHEETAH_FORCE_INLINE uint32_t fed8_ctz64(uint64_t x) noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#elif defined(_MSC_VER)
    const uint32_t lo = static_cast<uint32_t>(x);
    if (lo != 0u) return fed8_ctz32(lo);
    return 32u + fed8_ctz32(static_cast<uint32_t>(x >> 32u));
#else
    return static_cast<uint32_t>(__builtin_ctzll(x));
#endif
}

CHEETAH_FORCE_INLINE void fed8_build_lut16(
    uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3, uint8_t out[16]) noexcept {
    out[0] = 0u;
    out[1] = b0;
    out[2] = b1;
    out[3] = static_cast<uint8_t>(b0 ^ b1);
    const uint8_t b02 = static_cast<uint8_t>(b0 ^ b2);
    const uint8_t b12 = static_cast<uint8_t>(b1 ^ b2);
    out[4] = b2;
    out[5] = b02;
    out[6] = b12;
    out[7] = static_cast<uint8_t>(b02 ^ b1);
    out[8] = b3;
    out[9] = static_cast<uint8_t>(b3 ^ b0);
    out[10] = static_cast<uint8_t>(b3 ^ b1);
    out[11] = static_cast<uint8_t>(b3 ^ out[3]);
    out[12] = static_cast<uint8_t>(b3 ^ b2);
    out[13] = static_cast<uint8_t>(b3 ^ b02);
    out[14] = static_cast<uint8_t>(b3 ^ b12);
    out[15] = static_cast<uint8_t>(b3 ^ out[7]);
}

CHEETAH_FORCE_INLINE uint16_t fed8_mul16_tw(uint16_t x, const Philch16CosetTw& tw) noexcept {
    const uint8_t xl = static_cast<uint8_t>(x & 0xFFu);
    const uint8_t xh = static_cast<uint8_t>(x >> 8u);
    const uint8_t p0 = pk_gf256_mul(xl, tw.k0);
    const uint8_t p1 = pk_gf256_mul(xh, tw.k1);
    const uint8_t p2 = pk_gf256_mul(static_cast<uint8_t>(xl ^ xh), tw.k2);
    return static_cast<uint16_t>(
        static_cast<uint8_t>(p0 ^ p1) |
        (static_cast<uint16_t>(static_cast<uint8_t>(p0 ^ p2)) << 8u));
}

struct Philch16ActiveOrbit {
    alignas(16) uint8_t lut_lo[16];
    alignas(16) uint8_t lut_hi[16];
    uint8_t oi;
};

CHEETAH_NOINLINE uint32_t philch16_eval_all256_fed8(
    const uint8_t* p, uint32_t deg, uint8_t* out_roots) noexcept {
    Philch16ActiveOrbit active_orbits[8];
    uint32_t n_orbits = 0u;
    for (uint32_t oi = 0u; oi < 8u; ++oi) {
        const uint32_t r = kPhilch16Fed8.kLeaders[oi];
        if (2u * r > deg) break;
        uint8_t v[8]{};
        uint8_t xor_c = 0u;
        bool any_nz = false;
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t e = kPhilch16Fed8.powers[oi][t];
            if (e <= deg) {
                const uint8_t c = p[e];
                if (c == 0u) continue;
                any_nz = true;
                xor_c = static_cast<uint8_t>(xor_c ^ c);
                if (c == 1u) {
                    for (uint32_t k = 0u; k < 7u; ++k) {
                        v[k] = static_cast<uint8_t>(v[k] ^ kPhilch16Fed8.basis[(k + t) & 7u]);
                    }
                } else {
                    for (uint32_t k = 0u; k < 7u; ++k) {
                        v[k] = static_cast<uint8_t>(
                            v[k] ^ pk_gf256_mul(c, kPhilch16Fed8.basis[(k + t) & 7u]));
                    }
                }
            }
        }
        if (!any_nz) continue;
        v[7] = static_cast<uint8_t>(
            xor_c ^ v[0] ^ v[1] ^ v[2] ^ v[3] ^ v[4] ^ v[5] ^ v[6]);
        Philch16ActiveOrbit& slot = active_orbits[n_orbits++];
        slot.oi = static_cast<uint8_t>(oi);
        fed8_build_lut16(v[0], v[1], v[2], v[3], slot.lut_lo);
        fed8_build_lut16(v[4], v[5], v[6], v[7], slot.lut_hi);
    }

#if defined(CHEETAH_PK_IMPL_AVX512)
    const __m512i c0_v = _mm512_set1_epi8(static_cast<char>(p[0]));
    __m512i blk0 = c0_v, blk1 = c0_v, blk2 = c0_v, blk3 = c0_v;
    const __m512i mask0f = _mm512_set1_epi8(0x0F);

    auto accum_step = [&](__m512i& acc, const uint8_t* ptr, __m512i t_lo, __m512i t_hi) noexcept {
        const __m512i idx = _mm512_load_si512(ptr);
        const __m512i lo = _mm512_and_si512(idx, mask0f);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(idx, 4), mask0f);
        acc = _mm512_ternarylogic_epi32(
            acc, _mm512_shuffle_epi8(t_lo, lo), _mm512_shuffle_epi8(t_hi, hi), 0x96);
    };

    for (uint32_t k = 0u; k < n_orbits; ++k) {
        const __m512i lut_lo = _mm512_broadcast_i32x4(
            _mm_load_si128(reinterpret_cast<const __m128i*>(active_orbits[k].lut_lo)));
        const __m512i lut_hi = _mm512_broadcast_i32x4(
            _mm_load_si128(reinterpret_cast<const __m128i*>(active_orbits[k].lut_hi)));
        const uint8_t* post = kPhilch16Fed8.orbit_post[active_orbits[k].oi];
        accum_step(blk0, post + 0u, lut_lo, lut_hi);
        accum_step(blk1, post + 64u, lut_lo, lut_hi);
        accum_step(blk2, post + 128u, lut_lo, lut_hi);
        accum_step(blk3, post + 192u, lut_lo, lut_hi);
    }

    for (uint32_t si = 0u; si < 15u; ++si) {
        const uint32_t e = kPhilch16Fed8.kSingletons[si];
        if (e > deg) break;
        if (2u * e <= deg) continue;
        const uint8_t c = p[e];
        if (c == 0u) continue;
        const uint8_t* ypow = kPhilch16Fed8.single_pow[si];
        if (c == 1u) {
            blk0 = _mm512_xor_si512(blk0, _mm512_load_si512(ypow + 0u));
            blk1 = _mm512_xor_si512(blk1, _mm512_load_si512(ypow + 64u));
            blk2 = _mm512_xor_si512(blk2, _mm512_load_si512(ypow + 128u));
            blk3 = _mm512_xor_si512(blk3, _mm512_load_si512(ypow + 192u));
        } else {
            const __m512i l_tbl = _mm512_broadcast_i32x4(
                _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[c].lo)));
            const __m512i h_tbl = _mm512_broadcast_i32x4(
                _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[c].hi)));
            accum_step(blk0, ypow + 0u, l_tbl, h_tbl);
            accum_step(blk1, ypow + 64u, l_tbl, h_tbl);
            accum_step(blk2, ypow + 128u, l_tbl, h_tbl);
            accum_step(blk3, ypow + 192u, l_tbl, h_tbl);
        }
    }

    uint32_t cnt = 0u;
    const __m512i z = _mm512_setzero_si512();
    auto extract_z = [&](__m512i v, uint32_t base) noexcept {
        uint64_t m = _mm512_cmpeq_epi8_mask(v, z);
        while (m != 0u) {
            out_roots[cnt++] = static_cast<uint8_t>(base + fed8_ctz64(m));
            m &= (m - 1u);
        }
    };
    extract_z(blk0, 0u);
    extract_z(blk1, 64u);
    extract_z(blk2, 128u);
    extract_z(blk3, 192u);
    return cnt;

#elif defined(CHEETAH_PK_IMPL_AVX2)
    // Two 128-point passes of 4 YMM accumulators (<= 10 YMMs live, 0 YMM spills).
    uint32_t cnt = 0u;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i c0_v = _mm256_set1_epi8(static_cast<char>(p[0]));
    const __m256i z = _mm256_setzero_si256();

    auto accum_step = [&](__m256i& acc, const uint8_t* ptr, __m256i t_lo, __m256i t_hi) noexcept {
        const __m256i idx = _mm256_load_si256(reinterpret_cast<const __m256i*>(ptr));
        const __m256i lo = _mm256_and_si256(idx, mask0f);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(idx, 4), mask0f);
        acc = _mm256_xor_si256(
            acc, _mm256_xor_si256(_mm256_shuffle_epi8(t_lo, lo), _mm256_shuffle_epi8(t_hi, hi)));
    };

    for (uint32_t half = 0u; half < 2u; ++half) {
        const size_t base = static_cast<size_t>(half) * 128u;
        __m256i blk0 = c0_v, blk1 = c0_v, blk2 = c0_v, blk3 = c0_v;

        for (uint32_t k = 0u; k < n_orbits; ++k) {
            const __m256i lut_lo = _mm256_broadcastsi128_si256(
                _mm_load_si128(reinterpret_cast<const __m128i*>(active_orbits[k].lut_lo)));
            const __m256i lut_hi = _mm256_broadcastsi128_si256(
                _mm_load_si128(reinterpret_cast<const __m128i*>(active_orbits[k].lut_hi)));
            const uint8_t* post = kPhilch16Fed8.orbit_post[active_orbits[k].oi] + base;
            accum_step(blk0, post + 0u, lut_lo, lut_hi);
            accum_step(blk1, post + 32u, lut_lo, lut_hi);
            accum_step(blk2, post + 64u, lut_lo, lut_hi);
            accum_step(blk3, post + 96u, lut_lo, lut_hi);
        }

        for (uint32_t si = 0u; si < 15u; ++si) {
            const uint32_t e = kPhilch16Fed8.kSingletons[si];
            if (e > deg) break;
            if (2u * e <= deg) continue;
            const uint8_t c = p[e];
            if (c == 0u) continue;
            const uint8_t* ypow = kPhilch16Fed8.single_pow[si] + base;
            if (c == 1u) {
                blk0 = _mm256_xor_si256(blk0, _mm256_load_si256(reinterpret_cast<const __m256i*>(ypow + 0u)));
                blk1 = _mm256_xor_si256(blk1, _mm256_load_si256(reinterpret_cast<const __m256i*>(ypow + 32u)));
                blk2 = _mm256_xor_si256(blk2, _mm256_load_si256(reinterpret_cast<const __m256i*>(ypow + 64u)));
                blk3 = _mm256_xor_si256(blk3, _mm256_load_si256(reinterpret_cast<const __m256i*>(ypow + 96u)));
            } else {
                const __m256i l_tbl = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[c].lo)));
                const __m256i h_tbl = _mm256_broadcastsi128_si256(
                    _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[c].hi)));
                accum_step(blk0, ypow + 0u, l_tbl, h_tbl);
                accum_step(blk1, ypow + 32u, l_tbl, h_tbl);
                accum_step(blk2, ypow + 64u, l_tbl, h_tbl);
                accum_step(blk3, ypow + 96u, l_tbl, h_tbl);
            }
        }

        auto extract_z = [&](__m256i v, uint32_t off) noexcept {
            uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, z)));
            while (m != 0u) {
                out_roots[cnt++] = static_cast<uint8_t>(off + fed8_ctz32(m));
                m &= (m - 1u);
            }
        };
        const uint32_t b32 = static_cast<uint32_t>(base);
        extract_z(blk0, b32 + 0u);
        extract_z(blk1, b32 + 32u);
        extract_z(blk2, b32 + 64u);
        extract_z(blk3, b32 + 96u);
    }
    return cnt;

#elif defined(CHEETAH_PK_IMPL_SSSE3)
    // Four 64-point passes of 4 XMM accumulators (<= 10 XMMs live, 0 XMM spills).
    uint32_t cnt = 0u;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i c0_v = _mm_set1_epi8(static_cast<char>(p[0]));
    const __m128i z = _mm_setzero_si128();

    auto accum_step = [&](__m128i& acc, const uint8_t* ptr, __m128i t_lo, __m128i t_hi) noexcept {
        const __m128i idx = _mm_load_si128(reinterpret_cast<const __m128i*>(ptr));
        const __m128i lo = _mm_and_si128(idx, mask0f);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(idx, 4), mask0f);
        acc = _mm_xor_si128(
            acc, _mm_xor_si128(_mm_shuffle_epi8(t_lo, lo), _mm_shuffle_epi8(t_hi, hi)));
    };

    for (uint32_t q = 0u; q < 4u; ++q) {
        const size_t base = static_cast<size_t>(q) * 64u;
        __m128i blk0 = c0_v, blk1 = c0_v, blk2 = c0_v, blk3 = c0_v;

        for (uint32_t k = 0u; k < n_orbits; ++k) {
            const __m128i lut_lo =
                _mm_load_si128(reinterpret_cast<const __m128i*>(active_orbits[k].lut_lo));
            const __m128i lut_hi =
                _mm_load_si128(reinterpret_cast<const __m128i*>(active_orbits[k].lut_hi));
            const uint8_t* post = kPhilch16Fed8.orbit_post[active_orbits[k].oi] + base;
            accum_step(blk0, post + 0u, lut_lo, lut_hi);
            accum_step(blk1, post + 16u, lut_lo, lut_hi);
            accum_step(blk2, post + 32u, lut_lo, lut_hi);
            accum_step(blk3, post + 48u, lut_lo, lut_hi);
        }

        for (uint32_t si = 0u; si < 15u; ++si) {
            const uint32_t e = kPhilch16Fed8.kSingletons[si];
            if (e > deg) break;
            if (2u * e <= deg) continue;
            const uint8_t c = p[e];
            if (c == 0u) continue;
            const uint8_t* ypow = kPhilch16Fed8.single_pow[si] + base;
            if (c == 1u) {
                blk0 = _mm_xor_si128(blk0, _mm_load_si128(reinterpret_cast<const __m128i*>(ypow + 0u)));
                blk1 = _mm_xor_si128(blk1, _mm_load_si128(reinterpret_cast<const __m128i*>(ypow + 16u)));
                blk2 = _mm_xor_si128(blk2, _mm_load_si128(reinterpret_cast<const __m128i*>(ypow + 32u)));
                blk3 = _mm_xor_si128(blk3, _mm_load_si128(reinterpret_cast<const __m128i*>(ypow + 48u)));
            } else {
                const __m128i l_tbl =
                    _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[c].lo));
                const __m128i h_tbl =
                    _mm_load_si128(reinterpret_cast<const __m128i*>(kNibblePairTbl.entry[c].hi));
                accum_step(blk0, ypow + 0u, l_tbl, h_tbl);
                accum_step(blk1, ypow + 16u, l_tbl, h_tbl);
                accum_step(blk2, ypow + 32u, l_tbl, h_tbl);
                accum_step(blk3, ypow + 48u, l_tbl, h_tbl);
            }
        }

        auto extract_z = [&](__m128i v, uint32_t off) noexcept {
            uint32_t m = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, z)));
            while (m != 0u) {
                out_roots[cnt++] = static_cast<uint8_t>(off + fed8_ctz32(m));
                m &= (m - 1u);
            }
        };
        const uint32_t b32 = static_cast<uint32_t>(base);
        extract_z(blk0, b32 + 0u);
        extract_z(blk1, b32 + 16u);
        extract_z(blk2, b32 + 32u);
        extract_z(blk3, b32 + 48u);
    }
    return cnt;

#elif defined(CHEETAH_PK_IMPL_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
    // Process 256 points in two 128-point halves using 8 named Q-registers
    // (blk0..blk7) so AArch64 keeps 100% of accumulators, LUTs, and indices in
    // registers with 0 stack array materialization, 0 Q-register spills, and
    // strict ARMv8.0-A NEON opcodes across all ARM64 tiers.
    const uint8x16_t c0_v = vdupq_n_u8(p[0]);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t z = vdupq_n_u8(0u);
    uint32_t cnt = 0u;

    auto accum_neon = [&](uint8x16_t& acc, const uint8_t* ptr,
                          uint8x16_t t_lo, uint8x16_t t_hi) noexcept {
        const uint8x16_t idx = vld1q_u8(ptr);
        acc = veorq_u8(
            acc,
            veorq_u8(vqtbl1q_u8(t_lo, vandq_u8(idx, mask0f)),
                     vqtbl1q_u8(t_hi, vshrq_n_u8(idx, 4))));
    };

    for (uint32_t h = 0u; h < 2u; ++h) {
        const size_t base = static_cast<size_t>(h) * 128u;
        uint8x16_t blk0 = c0_v, blk1 = c0_v, blk2 = c0_v, blk3 = c0_v;
        uint8x16_t blk4 = c0_v, blk5 = c0_v, blk6 = c0_v, blk7 = c0_v;

        for (uint32_t k = 0u; k < n_orbits; ++k) {
            const uint8x16_t lut_lo = vld1q_u8(active_orbits[k].lut_lo);
            const uint8x16_t lut_hi = vld1q_u8(active_orbits[k].lut_hi);
            const uint8_t* post = kPhilch16Fed8.orbit_post[active_orbits[k].oi] + base;
            accum_neon(blk0, post +   0u, lut_lo, lut_hi);
            accum_neon(blk1, post +  16u, lut_lo, lut_hi);
            accum_neon(blk2, post +  32u, lut_lo, lut_hi);
            accum_neon(blk3, post +  48u, lut_lo, lut_hi);
            accum_neon(blk4, post +  64u, lut_lo, lut_hi);
            accum_neon(blk5, post +  80u, lut_lo, lut_hi);
            accum_neon(blk6, post +  96u, lut_lo, lut_hi);
            accum_neon(blk7, post + 112u, lut_lo, lut_hi);
        }

        for (uint32_t si = 0u; si < 15u; ++si) {
            const uint32_t e = kPhilch16Fed8.kSingletons[si];
            if (e > deg) break;
            if (2u * e <= deg) continue;
            const uint8_t c = p[e];
            if (c == 0u) continue;
            const uint8_t* ypow = kPhilch16Fed8.single_pow[si] + base;
            if (c == 1u) {
                blk0 = veorq_u8(blk0, vld1q_u8(ypow +   0u));
                blk1 = veorq_u8(blk1, vld1q_u8(ypow +  16u));
                blk2 = veorq_u8(blk2, vld1q_u8(ypow +  32u));
                blk3 = veorq_u8(blk3, vld1q_u8(ypow +  48u));
                blk4 = veorq_u8(blk4, vld1q_u8(ypow +  64u));
                blk5 = veorq_u8(blk5, vld1q_u8(ypow +  80u));
                blk6 = veorq_u8(blk6, vld1q_u8(ypow +  96u));
                blk7 = veorq_u8(blk7, vld1q_u8(ypow + 112u));
            } else {
                const uint8x16_t l_tbl = vld1q_u8(kNibblePairTbl.entry[c].lo);
                const uint8x16_t h_tbl = vld1q_u8(kNibblePairTbl.entry[c].hi);
                accum_neon(blk0, ypow +   0u, l_tbl, h_tbl);
                accum_neon(blk1, ypow +  16u, l_tbl, h_tbl);
                accum_neon(blk2, ypow +  32u, l_tbl, h_tbl);
                accum_neon(blk3, ypow +  48u, l_tbl, h_tbl);
                accum_neon(blk4, ypow +  64u, l_tbl, h_tbl);
                accum_neon(blk5, ypow +  80u, l_tbl, h_tbl);
                accum_neon(blk6, ypow +  96u, l_tbl, h_tbl);
                accum_neon(blk7, ypow + 112u, l_tbl, h_tbl);
            }
        }

        auto extract_z = [&](uint8x16_t v, uint32_t off) noexcept {
            if (vminvq_u8(v) == 0u) {
                const uint8x16_t zcmp = vceqq_u8(v, z);
                const uint8x8_t narrowed = vshrn_n_u16(vreinterpretq_u16_u8(zcmp), 4);
                uint64_t m64 = vget_lane_u64(vreinterpret_u64_u8(narrowed), 0);
                while (m64 != 0u) {
                    const uint32_t lane = fed8_ctz64(m64) >> 2u;
                    out_roots[cnt++] = static_cast<uint8_t>(off + lane);
                    m64 &= ~(uint64_t{0xFu} << (lane * 4u));
                }
            }
        };
        const uint32_t b32 = static_cast<uint32_t>(base);
        extract_z(blk0, b32 +   0u);
        extract_z(blk1, b32 +  16u);
        extract_z(blk2, b32 +  32u);
        extract_z(blk3, b32 +  48u);
        extract_z(blk4, b32 +  64u);
        extract_z(blk5, b32 +  80u);
        extract_z(blk6, b32 +  96u);
        extract_z(blk7, b32 + 112u);
    }
    return cnt;

#elif defined(CHEETAH_PK_IMPL_WASM_SIMD128)
    // Process 256 points in four 64-point quadrants using 4 named v128 registers
    // (blk0..blk3) so V8 on 16-XMM x86-64 hosts experiences 0 register spills
    // and 0 linear-memory stack traffic.
    const v128_t c0_v = wasm_i8x16_splat(static_cast<int8_t>(p[0]));
    const v128_t mask0f = wasm_i8x16_splat(0x0F);
    const v128_t z = wasm_i8x16_splat(0);
    uint32_t cnt = 0u;

    auto accum_wasm = [&](v128_t& acc, const uint8_t* ptr,
                          v128_t t_lo, v128_t t_hi) noexcept {
        const v128_t idx = wasm_v128_load(ptr);
        acc = wasm_v128_xor(
            acc,
            wasm_v128_xor(wasm_simd128_swizzle(t_lo, wasm_v128_and(idx, mask0f)),
                          wasm_simd128_swizzle(t_hi, wasm_u8x16_shr(idx, 4))));
    };

    for (uint32_t q = 0u; q < 4u; ++q) {
        const size_t base = static_cast<size_t>(q) * 64u;
        v128_t blk0 = c0_v, blk1 = c0_v, blk2 = c0_v, blk3 = c0_v;

        for (uint32_t k = 0u; k < n_orbits; ++k) {
            const v128_t lut_lo = wasm_v128_load(active_orbits[k].lut_lo);
            const v128_t lut_hi = wasm_v128_load(active_orbits[k].lut_hi);
            const uint8_t* post = kPhilch16Fed8.orbit_post[active_orbits[k].oi] + base;
            accum_wasm(blk0, post +  0u, lut_lo, lut_hi);
            accum_wasm(blk1, post + 16u, lut_lo, lut_hi);
            accum_wasm(blk2, post + 32u, lut_lo, lut_hi);
            accum_wasm(blk3, post + 48u, lut_lo, lut_hi);
        }

        for (uint32_t si = 0u; si < 15u; ++si) {
            const uint32_t e = kPhilch16Fed8.kSingletons[si];
            if (e > deg) break;
            if (2u * e <= deg) continue;
            const uint8_t c = p[e];
            if (c == 0u) continue;
            const uint8_t* ypow = kPhilch16Fed8.single_pow[si] + base;
            if (c == 1u) {
                blk0 = wasm_v128_xor(blk0, wasm_v128_load(ypow +  0u));
                blk1 = wasm_v128_xor(blk1, wasm_v128_load(ypow + 16u));
                blk2 = wasm_v128_xor(blk2, wasm_v128_load(ypow + 32u));
                blk3 = wasm_v128_xor(blk3, wasm_v128_load(ypow + 48u));
            } else {
                const v128_t l_tbl = wasm_v128_load(kNibblePairTbl.entry[c].lo);
                const v128_t h_tbl = wasm_v128_load(kNibblePairTbl.entry[c].hi);
                accum_wasm(blk0, ypow +  0u, l_tbl, h_tbl);
                accum_wasm(blk1, ypow + 16u, l_tbl, h_tbl);
                accum_wasm(blk2, ypow + 32u, l_tbl, h_tbl);
                accum_wasm(blk3, ypow + 48u, l_tbl, h_tbl);
            }
        }

        auto extract_z = [&](v128_t v, uint32_t off) noexcept {
            uint32_t mask = static_cast<uint32_t>(wasm_i8x16_bitmask(wasm_i8x16_eq(v, z)));
            while (mask != 0u) {
                out_roots[cnt++] = static_cast<uint8_t>(off + fed8_ctz32(mask));
                mask &= (mask - 1u);
            }
        };
        const uint32_t b32 = static_cast<uint32_t>(base);
        extract_z(blk0, b32 +  0u);
        extract_z(blk1, b32 + 16u);
        extract_z(blk2, b32 + 32u);
        extract_z(blk3, b32 + 48u);
    }
    return cnt;

#else
    // 32-bit ARMv7 fallback
    uint8_t vals[256];
    std::memset(vals, p[0], 256u);
    for (uint32_t k = 0u; k < n_orbits; ++k) {
        const uint8_t* llo = active_orbits[k].lut_lo;
        const uint8_t* lhi = active_orbits[k].lut_hi;
        const uint8_t* post = kPhilch16Fed8.orbit_post[active_orbits[k].oi];
        for (uint32_t y = 0u; y < 256u; ++y) {
            const uint8_t idx = post[y];
            vals[y] = static_cast<uint8_t>(vals[y] ^ llo[idx & 0x0Fu] ^ lhi[idx >> 4u]);
        }
    }
    for (uint32_t si = 0u; si < 15u; ++si) {
        const uint32_t e = kPhilch16Fed8.kSingletons[si];
        if (e > deg) break;
        if (2u * e <= deg) continue;
        const uint8_t c = p[e];
        if (c == 0u) continue;
        const uint8_t* ypow = kPhilch16Fed8.single_pow[si];
        if (c == 1u) {
            for (uint32_t y = 0u; y < 256u; ++y) vals[y] ^= ypow[y];
        } else {
            const uint8_t* llo = kNibblePairTbl.entry[c].lo;
            const uint8_t* lhi = kNibblePairTbl.entry[c].hi;
            for (uint32_t y = 0u; y < 256u; ++y) {
                const uint8_t idx = ypow[y];
                vals[y] = static_cast<uint8_t>(vals[y] ^ llo[idx & 0x0Fu] ^ lhi[idx >> 4u]);
            }
        }
    }
    uint32_t cnt = 0u;
    for (uint32_t y = 0u; y < 256u; ++y) {
        if (vals[y] == 0u) out_roots[cnt++] = static_cast<uint8_t>(y);
    }
    return cnt;
#endif
}

CHEETAH_NOINLINE uint32_t philch16_locate_roots_fed8(
    const uint16_t* p_monic,
    uint32_t deg,
    uint32_t n_par,
    uint32_t* out_coords) noexcept {
    if (deg < 5u || deg > 32u || n_par < 256u || n_par > 4096u || (n_par & 255u) != 0u) {
        return ~uint32_t{0u};
    }
    // Non-GFNI crossover gate: for 16-coset (n_par == 4096) low-degree (deg < 11),
    // defer to Coordinate-Bit Subspace-GCD.
    if (n_par > 2048u && deg < 11u) {
        return ~uint32_t{0u};
    }

    const uint32_t n_cosets = n_par >> 8u;
    uint32_t total = 0u;

    for (uint32_t k = 0u; k < n_cosets; ++k) {
        uint16_t a[33];
        std::memcpy(a, p_monic, static_cast<size_t>(deg + 1u) * sizeof(uint16_t));
        if (k != 0u) {
            for (uint32_t i = 0u; (uint32_t{1u} << i) <= deg; ++i) {
                const uint32_t bit = uint32_t{1u} << i;
                const Philch16CosetTw& tw = kPhilch16Fed8.coset_tw[k][i];
                for (uint32_t j = bit; j < deg; ++j) {
                    if ((j & bit) != 0u && a[j] != 0u) {
                        a[j ^ bit] = static_cast<uint16_t>(a[j ^ bit] ^ fed8_mul16_tw(a[j], tw));
                    }
                }
                if ((deg & bit) != 0u) {
                    // a[deg] == 1 always throughout the binary Taylor shift.
                    const uint16_t c16 = static_cast<uint16_t>(
                        tw.k0 | (static_cast<uint16_t>(static_cast<uint8_t>(tw.k0 ^ tw.k2)) << 8u));
                    a[deg ^ bit] = static_cast<uint16_t>(a[deg ^ bit] ^ c16);
                }
            }
        }

        uint8_t b[33];
        for (uint32_t j = 0u; j < deg; ++j) {
            b[j] = static_cast<uint8_t>(a[j] & 0xFFu);
        }
        b[deg] = 1u;

        uint8_t hits_y[33];
        const uint32_t n_hits = philch16_eval_all256_fed8(b, deg, hits_y);

        for (uint32_t idx = 0u; idx < n_hits; ++idx) {
            const uint8_t y = hits_y[idx];
            uint8_t v = static_cast<uint8_t>(a[deg - 1u] >> 8u);
            for (int j = static_cast<int>(deg) - 2; j >= 0; --j) {
                v = static_cast<uint8_t>(
                    pk_gf256_mul(y, v) ^ static_cast<uint8_t>(a[j] >> 8u));
            }
            if (v == 0u) {
                if (total >= deg) return deg + 1u;
                out_coords[total++] = (k << 8u) | kPhilch16Fed8.r_cantor[y];
            }
        }
    }
    return total;
}

#endif  // !defined(CHEETAH_PK_IMPL_SCALAR)
