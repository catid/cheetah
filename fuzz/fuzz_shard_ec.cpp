// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// libFuzzer target: Shard-Level Errors-and-Erasures Correction (ShardEC) Fuzzer.
// Stresses cheetah_plan_verify(), cheetah_plan_locate(), and cheetah_plan_correct()
// across:
//   - GF(2^8), GF(2^16), and GF(2^32) (N > 65536, incl. 64B [16B x 4] tails)
//   - All generator families: Direct (RAID-5, RAID-6, Cauchy M>=3 GF8/GF16),
//     LCH HighRate / LowRate / HighRate Spillover / LowRate Spillover
//   - Mode-1 single-tile & multi-tile stripes AND Mode-2 multi-tile stripes
//     (S > floor_pkt(64 MiB / R), incl. 2-tile and 3-tile replay)
//   - e=1, s=0, R>=3 (ALGO-06 fastpath), e>=2, mixed erasures + errors (2e+s<=R),
//     adversarial uncorrectable (2e+s>R), and split-tile cross-shard corruptions
//   - Strict invariants:
//       (a) 100% exact bit recovery whenever 2e + s <= R (and read-only parity
//           preservation under CHEETAH_CORRECT_DATA_ONLY)
//       (b) Strict BUG-17 zero-partial-write atomicity: whenever correct()
//           returns ANY error status, EVERY caller shard and recovered_* buffer
//           remains 100% byte-for-byte identical to its pre-call contents.

#include <fuzzer/FuzzedDataProvider.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cheetah.h"

namespace {

[[noreturn]] void fuzz_fail(const char* expr, int line) noexcept {
    std::fprintf(stderr, "fuzz_shard_ec invariant violation at line %d: %s\n", line, expr);
    std::fflush(stderr);
    std::abort();
}

#define FUZZ_CHECK(cond)                \
    do {                                \
        if (!(cond)) {                  \
            fuzz_fail(#cond, __LINE__); \
        }                               \
    } while (false)

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    size_t bytes = 0u;

    AlignedBuf() = default;
    explicit AlignedBuf(size_t n) : bytes(n) {
        if (n > 0u) {
            ptr = static_cast<uint8_t*>(cheetah_alloc_aligned(n));
            FUZZ_CHECK(ptr != nullptr);
            FUZZ_CHECK((reinterpret_cast<uintptr_t>(ptr) & uintptr_t{63u}) == 0u);
        }
    }
    ~AlignedBuf() noexcept {
        cheetah_free_aligned(ptr);
    }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0u;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            cheetah_free_aligned(ptr);
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0u;
        }
        return *this;
    }
};

struct PlanGuard {
    CheetahPlan* ptr = nullptr;
    ~PlanGuard() noexcept {
        cheetah_plan_destroy(ptr);
    }
    PlanGuard() = default;
    PlanGuard(const PlanGuard&) = delete;
    PlanGuard& operator=(const PlanGuard&) = delete;
};

inline uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

// Random-access deterministic 64-bit word generator for (seed, shard_idx, word_idx).
inline uint64_t orig_word(uint64_t seed, uint32_t shard_idx, size_t word_idx) noexcept {
    return splitmix64_mix(seed ^
                          (static_cast<uint64_t>(shard_idx) * 0xD6E8FEB86659FD93ULL) ^
                          (static_cast<uint64_t>(word_idx) * 0xA5A3564E27F8862DULL));
}

void fill_orig_slice(uint8_t* dst,
                     uint64_t seed,
                     uint32_t shard_idx,
                     size_t byte_off,
                     size_t len) noexcept {
    // byte_off and len are always multiples of 8 (multiples of 64 in practice).
    size_t pos = 0u;
    size_t widx = byte_off >> 3u;
    while (pos + 8u <= len) {
        const uint64_t v = orig_word(seed, shard_idx, widx++);
        std::memcpy(dst + pos, &v, 8u);
        pos += 8u;
    }
    if (pos < len) {
        const uint64_t v = orig_word(seed, shard_idx, widx);
        std::memcpy(dst + pos, &v, len - pos);
    }
}

uint32_t next_pow2_u32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < v && p < (1u << 31u)) p <<= 1u;
    return p;
}

struct CorruptionOp {
    uint32_t slot;   // [0..K-1] original, [K..K+R-1] parity
    size_t   off;    // byte offset in [0, S)
    uint32_t len;    // bytes XORed (1..64, within [0, S))
    uint8_t  delta;  // base non-zero XOR byte (byte k gets delta ^ (uint8_t)k, forced non-zero at k==0)
};

void apply_op_to_slice(uint8_t* dst, size_t slice_off, size_t slice_len, const CorruptionOp& op) noexcept {
    const size_t op_lo = op.off;
    const size_t op_hi = op.off + op.len;
    const size_t sl_hi = slice_off + slice_len;
    if (op_hi <= slice_off || op_lo >= sl_hi) return;
    const size_t lo = std::max(op_lo, slice_off);
    const size_t hi = std::min(op_hi, sl_hi);
    for (size_t p = lo; p < hi; ++p) {
        const uint8_t d = (p == op_lo) ? op.delta
                                       : static_cast<uint8_t>(op.delta ^ static_cast<uint8_t>(p - op_lo));
        dst[p - slice_off] ^= d;
    }
}

void verify_all_byte(const uint8_t* p, size_t n, uint8_t expected) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        FUZZ_CHECK(p[i] == expected);
    }
}

void verify_orig_bytes(const uint8_t* actual,
                       size_t S,
                       uint64_t seed,
                       uint32_t shard_idx,
                       const std::vector<CorruptionOp>& ops,
                       bool with_corruptions) noexcept {
    alignas(64) uint8_t chunk[4096];
    for (size_t off = 0u; off < S; off += sizeof(chunk)) {
        const size_t len = std::min(sizeof(chunk), S - off);
        fill_orig_slice(chunk, seed, shard_idx, off, len);
        if (with_corruptions) {
            for (const CorruptionOp& op : ops) {
                if (op.slot == shard_idx) {
                    apply_op_to_slice(chunk, off, len, op);
                }
            }
        }
        FUZZ_CHECK(std::memcmp(actual + off, chunk, len) == 0);
    }
}

void verify_parity_bytes(const uint8_t* actual,
                         const uint8_t* clean_parity,
                         size_t S,
                         uint32_t slot,
                         const std::vector<CorruptionOp>& ops,
                         bool with_corruptions) noexcept {
    if (!with_corruptions) {
        FUZZ_CHECK(std::memcmp(actual, clean_parity, S) == 0);
        return;
    }
    bool slot_has_op = false;
    for (const CorruptionOp& op : ops) {
        if (op.slot == slot) {
            slot_has_op = true;
            break;
        }
    }
    if (!slot_has_op) {
        FUZZ_CHECK(std::memcmp(actual, clean_parity, S) == 0);
        return;
    }
    alignas(64) uint8_t chunk[4096];
    for (size_t off = 0u; off < S; off += sizeof(chunk)) {
        const size_t len = std::min(sizeof(chunk), S - off);
        std::memcpy(chunk, clean_parity + off, len);
        for (const CorruptionOp& op : ops) {
            if (op.slot == slot) {
                apply_op_to_slice(chunk, off, len, op);
            }
        }
        FUZZ_CHECK(std::memcmp(actual + off, chunk, len) == 0);
    }
}

std::vector<CheetahCpuIsa> g_supported_isas;

bool init_shard_ec_fuzzer() noexcept {
    constexpr std::array<CheetahCpuIsa, 9> kCandidateIsas = {
        CHEETAH_ISA_SCALAR,
        CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_AVX2,
        CHEETAH_ISA_AVX512,
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_NEON,
        CHEETAH_ISA_NEON_SHA3,
        CHEETAH_ISA_SVE2,
    };
    for (CheetahCpuIsa isa : kCandidateIsas) {
        CheetahOptions opts = cheetah_options_default();
        opts.cpu_isa = isa;
        opts.hint_shard_bytes = 64u;
        PlanGuard pg;
        const CheetahResult rc = cheetah_plan_create(4u, 2u, &opts, &pg.ptr);
        if (rc == CHEETAH_SUCCESS) {
            FUZZ_CHECK(pg.ptr != nullptr);
            FUZZ_CHECK(cheetah_plan_isa(pg.ptr) == isa);
            g_supported_isas.push_back(isa);
        } else {
            FUZZ_CHECK(pg.ptr == nullptr);
            FUZZ_CHECK(rc == CHEETAH_PLATFORM_UNSUPPORTED);
        }
    }
    FUZZ_CHECK(!g_supported_isas.empty() && g_supported_isas[0] == CHEETAH_ISA_SCALAR);

    // Deterministic one-time RAID-5 (K=2, R=1, S=64, DIRECT) regression:
    //   - e=1 (single shard flipped): guaranteed CHEETAH_UNCORRECTABLE + zero partial writes.
    //   - e=2 with cancelling XOR deltas on slots 0 & 1: valid RAID-5 codeword (verify & locate
    //     legitimately return CHEETAH_SUCCESS with num_errors == 0).
    {
        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_DIRECT;
        opts.hint_shard_bytes = 64u;
        PlanGuard pg;
        FUZZ_CHECK(cheetah_plan_create(2u, 1u, &opts, &pg.ptr) == CHEETAH_SUCCESS);
        size_t enc_ws = 0u, ver_ws = 0u, cor_ws = 0u;
        FUZZ_CHECK(cheetah_plan_scratch_bytes(pg.ptr, 64u, CHEETAH_OP_ENCODE, 0u, &enc_ws) == CHEETAH_SUCCESS);
        FUZZ_CHECK(cheetah_plan_scratch_bytes(pg.ptr, 64u, CHEETAH_OP_VERIFY, 0u, &ver_ws) == CHEETAH_SUCCESS);
        FUZZ_CHECK(cheetah_plan_scratch_bytes(pg.ptr, 64u, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_ws) ==
                   CHEETAH_SUCCESS);
        AlignedBuf ws(std::max<size_t>({enc_ws, ver_ws, cor_ws}));
        AlignedBuf d0(64u), d1(64u), p0(64u);
        fill_orig_slice(d0.ptr, 0x1234ULL, 0u, 0u, 64u);
        fill_orig_slice(d1.ptr, 0x1234ULL, 1u, 0u, 64u);
        const void* oc[2] = {d0.ptr, d1.ptr};
        void* rm[1] = {p0.ptr};
        const void* rc_arr[1] = {p0.ptr};
        const void* shards_ro[3] = {d0.ptr, d1.ptr, p0.ptr};
        void* shards_rw[3] = {d0.ptr, d1.ptr, p0.ptr};
        FUZZ_CHECK(cheetah_plan_encode(pg.ptr, 64u, oc, rm, ws.ptr, enc_ws) == CHEETAH_SUCCESS);

        // e=1 -> guaranteed UNCORRECTABLE + zero partial writes
        d0.ptr[0] ^= 0x01u;
        uint8_t snap_d0[64], snap_d1[64], snap_p0[64];
        std::memcpy(snap_d0, d0.ptr, 64u);
        std::memcpy(snap_d1, d1.ptr, 64u);
        std::memcpy(snap_p0, p0.ptr, 64u);
        uint32_t idx_buf[2] = {0xBEEFCAFEu, 0xBEEFCAFEu};
        CheetahErrorReport rep{};
        rep.max_locations = 2u;
        rep.error_indices = idx_buf;
        uint8_t valid = 1u;
        FUZZ_CHECK(cheetah_plan_verify(pg.ptr, 64u, oc, rc_arr, &valid, ws.ptr, ver_ws) ==
                   CHEETAH_SUCCESS && valid == 0u);
        FUZZ_CHECK(cheetah_plan_locate(pg.ptr, 64u, shards_ro, nullptr, &rep, ws.ptr, cor_ws) ==
                   CHEETAH_UNCORRECTABLE);
        FUZZ_CHECK(cheetah_plan_correct(pg.ptr, 64u, shards_rw, nullptr,
                                        CHEETAH_CORRECT_ALL, &rep, ws.ptr, cor_ws) ==
                   CHEETAH_UNCORRECTABLE);
        FUZZ_CHECK(rep.num_errors == 0u && rep.num_erasures == 0u && rep.flags_out == 0u);
        FUZZ_CHECK(idx_buf[0] == 0xBEEFCAFEu && idx_buf[1] == 0xBEEFCAFEu);
        FUZZ_CHECK(std::memcmp(d0.ptr, snap_d0, 64u) == 0 &&
                   std::memcmp(d1.ptr, snap_d1, 64u) == 0 &&
                   std::memcmp(p0.ptr, snap_p0, 64u) == 0);

        // e=2 cancelling XOR deltas on slots 0 & 1 -> valid codeword (SUCCESS, num_errors == 0)
        d1.ptr[0] ^= 0x01u;
        valid = 0u;
        FUZZ_CHECK(cheetah_plan_verify(pg.ptr, 64u, oc, rc_arr, &valid, ws.ptr, ver_ws) == CHEETAH_SUCCESS &&
                   valid == 1u);
        FUZZ_CHECK(cheetah_plan_locate(pg.ptr, 64u, shards_ro, nullptr, &rep, ws.ptr, cor_ws) ==
                   CHEETAH_SUCCESS);
        FUZZ_CHECK(rep.num_errors == 0u && rep.num_erasures == 0u);
        FUZZ_CHECK(cheetah_plan_correct(pg.ptr, 64u, shards_rw, nullptr,
                                        CHEETAH_CORRECT_ALL, &rep, ws.ptr, cor_ws) ==
                   CHEETAH_SUCCESS);
        FUZZ_CHECK(rep.num_errors == 0u && rep.num_erasures == 0u);
    }
    return true;
}

struct ECCase {
    uint32_t K = 4u;
    uint32_t R = 3u;
    size_t S = 64u;
    size_t tile_boundary = 0u;  // Non-zero when stripe spans >= 2 execution tiles
    CheetahEngine engine = CHEETAH_ENGINE_AUTO;
    bool large_slab = false;
    bool is_mode2 = false;
};

ECCase pick_ec_case(FuzzedDataProvider& fdp) noexcept {
    ECCase c{};
    constexpr std::array<size_t, 7> kSmallS = {64u, 128u, 192u, 256u, 320u, 512u, 1024u};
    const uint8_t roll = fdp.ConsumeIntegralInRange<uint8_t>(0u, 99u);

    if (roll < 24u) {
        // Bucket 0: Direct GF8 (RAID-5 R=1, RAID-6 R=2, Cauchy M>=3 / ALGO-06)
        c.engine = fdp.ConsumeBool() ? CHEETAH_ENGINE_DIRECT : CHEETAH_ENGINE_AUTO;
        c.K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 28u);
        c.R = fdp.ConsumeIntegralInRange<uint32_t>(1u, 12u);
        c.S = kSmallS[fdp.ConsumeIntegralInRange<size_t>(0u, kSmallS.size() - 1u)];
    } else if (roll < 36u) {
        // Bucket 1: Direct GF16 (N > 256)
        c.engine = CHEETAH_ENGINE_DIRECT;
        c.K = fdp.ConsumeIntegralInRange<uint32_t>(255u, 280u);
        c.R = fdp.ConsumeIntegralInRange<uint32_t>(1u, 8u);
        if (c.K + c.R <= 256u) c.K = 257u - c.R;
        c.S = kSmallS[fdp.ConsumeIntegralInRange<size_t>(0u, 4u)];
    } else if (roll < 60u) {
        // Bucket 2: GF8 LCH (HighRate, LowRate, HR Spillover, LR Spillover)
        c.engine = CHEETAH_ENGINE_GF256_LCH;
        const uint8_t sub = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
        if (sub == 0u) {
            c.R = fdp.ConsumeIntegralInRange<uint32_t>(1u, 20u);
            const uint32_t blk = next_pow2_u32(c.R);
            const uint32_t max_k = std::min<uint32_t>(48u, 256u - blk);
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(std::min(c.R, max_k), max_k);
        } else if (sub == 1u) {
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 16u);
            const uint32_t blk = next_pow2_u32(c.K);
            const uint32_t max_r = std::min<uint32_t>(48u, 256u - blk);
            c.R = fdp.ConsumeIntegralInRange<uint32_t>(std::min(c.K + 1u, max_r), max_r);
        } else if (sub == 2u) {
            // GF8 HighRate Spillover
            constexpr std::array<uint32_t, 7> kSp = {3u, 5u, 6u, 9u, 12u, 20u, 56u};
            c.R = kSp[fdp.ConsumeIntegralInRange<size_t>(0u, kSp.size() - 1u)];
            const uint32_t blk = next_pow2_u32(c.R);
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(256u - blk + 1u, 256u - c.R);
        } else {
            // GF8 LowRate Spillover
            constexpr std::array<uint32_t, 7> kSp = {3u, 5u, 6u, 9u, 12u, 20u, 56u};
            c.K = kSp[fdp.ConsumeIntegralInRange<size_t>(0u, kSp.size() - 1u)];
            const uint32_t blk = next_pow2_u32(c.K);
            c.R = fdp.ConsumeIntegralInRange<uint32_t>(256u - blk + 1u, 256u - c.K);
        }
        c.S = kSmallS[fdp.ConsumeIntegralInRange<size_t>(0u, 5u)];
    } else if (roll < 90u) {
        // Bucket 3: GF16 Tower-LCH (HighRate & LowRate, small N and N > 256)
        c.engine = CHEETAH_ENGINE_PHILCH16;
        const uint8_t sub = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
        if (sub == 0u) {
            c.R = fdp.ConsumeIntegralInRange<uint32_t>(1u, 16u);
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(c.R, 40u);
            c.S = kSmallS[fdp.ConsumeIntegralInRange<size_t>(0u, kSmallS.size() - 1u)];
        } else if (sub == 1u) {
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(1u, 14u);
            c.R = fdp.ConsumeIntegralInRange<uint32_t>(c.K + 1u, 40u);
            c.S = kSmallS[fdp.ConsumeIntegralInRange<size_t>(0u, kSmallS.size() - 1u)];
        } else {
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(252u, 280u);
            c.R = fdp.ConsumeIntegralInRange<uint32_t>(3u, 16u);
            if (c.K + c.R <= 256u) c.K = 257u - c.R;
            c.S = kSmallS[fdp.ConsumeIntegralInRange<size_t>(0u, 4u)];
        }
    } else if (roll < 98u) {
        // Bucket 4 (8%): Mode-1 Multi-Tile stripes (b_slice_min = clamp(4MiB/R, 4096, b_tile_cap))
        c.large_slab = true;
        const uint8_t sub = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
        if (sub == 0u) {
            // R = 3 (ALGO-06!) Mode-1 2-tile stripe: b_slice_min = 1,398,080 B
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(2u, 6u);
            c.R = 3u;
            c.engine = static_cast<CheetahEngine>(fdp.ConsumeIntegralInRange<uint32_t>(1u, 3u));
            c.tile_boundary = 1398080u;
            c.S = c.tile_boundary + (fdp.ConsumeBool() ? 64u : 256u);
        } else if (sub == 1u) {
            // R = 64 Mode-1 2..3-tile stripe: b_slice_min = 65,536 B
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(4u, 24u);
            c.R = 64u;
            c.engine = fdp.ConsumeBool() ? CHEETAH_ENGINE_GF256_LCH : CHEETAH_ENGINE_PHILCH16;
            c.tile_boundary = 65536u;
            c.S = (fdp.ConsumeBool() ? 1u : 2u) * c.tile_boundary + 64u;
        } else if (sub == 2u) {
            // R = 256 Mode-1 2..3-tile stripe: b_slice_min = 16,384 B
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(4u, 16u);
            c.R = 256u;
            c.engine = CHEETAH_ENGINE_PHILCH16;
            c.tile_boundary = 16384u;
            c.S = (fdp.ConsumeBool() ? 1u : 2u) * c.tile_boundary + 64u;
        } else {
            // R = 1024 Mode-1 2..3-tile stripe: b_slice_min = 4,096 B
            c.K = fdp.ConsumeIntegralInRange<uint32_t>(2u, 8u);
            c.R = 1024u;
            c.engine = CHEETAH_ENGINE_PHILCH16;
            c.tile_boundary = 4096u;
            c.S = (fdp.ConsumeBool() ? 1u : 2u) * c.tile_boundary + 64u;
        }
    } else {
        // Bucket 5 (2%): Sparse Heavy Paths — GF32 PhiLCH32 (N > 65536) OR Mode-2 Multi-Tile!
        c.large_slab = true;
        if (fdp.ConsumeBool()) {
            // 5a: GF32 PhiLCH32 (N > 65536) incl. 64B [16B x 4] tail sizes {64, 192, 320}
            constexpr std::array<uint32_t, 6> kR32 = {1u, 2u, 3u, 4u, 5u, 6u};
            c.R = kR32[fdp.ConsumeIntegralInRange<size_t>(0u, kR32.size() - 1u)];
            c.K = 65537u - c.R + fdp.ConsumeIntegralInRange<uint32_t>(0u, 3u);
            c.engine = CHEETAH_ENGINE_PHILCH32;
            constexpr std::array<size_t, 4> kS32 = {64u, 128u, 192u, 320u};
            c.S = kS32[fdp.ConsumeIntegralInRange<size_t>(0u, kS32.size() - 1u)];
        } else {
            // 5b: Mode-2 Multi-Tile (S > floor_64(64 MiB / R)) — stresses BUG-17 & ALGO-06 fallback!
            c.is_mode2 = true;
            const uint8_t m2 = fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u);
            if (m2 == 0u) {
                // R = 3 (ALGO-06 Mode-2 2-tile!): b_tile_cap = 22,369,600 B
                c.K = 3u;
                c.R = 3u;
                c.engine = static_cast<CheetahEngine>(fdp.ConsumeIntegralInRange<uint32_t>(1u, 3u));
                c.tile_boundary = 22369600u;
                c.S = c.tile_boundary + 64u;
            } else if (m2 == 1u) {
                // R = 4 Mode-2 2-tile: b_tile_cap = 16,777,216 B
                c.K = 3u;
                c.R = 4u;
                c.engine = static_cast<CheetahEngine>(fdp.ConsumeIntegralInRange<uint32_t>(1u, 3u));
                c.tile_boundary = 16777216u;
                c.S = c.tile_boundary + 64u;
            } else if (m2 == 2u) {
                // R = 16 Mode-2 2- or 3-tile: b_tile_cap = 4,194,304 B (3 tiles exercises replay!)
                c.K = 4u;
                c.R = 16u;
                c.engine = fdp.ConsumeBool() ? CHEETAH_ENGINE_GF256_LCH : CHEETAH_ENGINE_PHILCH16;
                c.tile_boundary = 4194304u;
                c.S = (fdp.ConsumeBool() ? 1u : 2u) * c.tile_boundary + 64u;
            } else {
                // R = 64 Mode-2 2- or 3-tile: b_tile_cap = 1,048,576 B
                c.K = 6u;
                c.R = 64u;
                c.engine = fdp.ConsumeBool() ? CHEETAH_ENGINE_GF256_LCH : CHEETAH_ENGINE_PHILCH16;
                c.tile_boundary = 1048576u;
                c.S = (fdp.ConsumeBool() ? 1u : 2u) * c.tile_boundary + 64u;
            }
        }
    }
    return c;
}

void push_corrupt_in_range(FuzzedDataProvider& fdp,
                           uint32_t slot,
                           size_t lo,
                           size_t hi,
                           std::vector<CorruptionOp>& ops) noexcept {
    FUZZ_CHECK(lo < hi);
    const size_t off = fdp.ConsumeIntegralInRange<size_t>(lo, hi - 1u);
    const size_t max_len = std::min<size_t>(64u, hi - off);
    const uint32_t len = static_cast<uint32_t>(fdp.ConsumeIntegralInRange<size_t>(1u, max_len));
    const uint8_t delta = fdp.ConsumeIntegralInRange<uint8_t>(1u, 255u);
    ops.push_back({slot, off, len, delta});
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    static const bool s_initialized = init_shard_ec_fuzzer();
    FUZZ_CHECK(s_initialized);

    FuzzedDataProvider fdp(data, size);
    const ECCase tc = pick_ec_case(fdp);
    const uint32_t K = tc.K;
    const uint32_t R = tc.R;
    const uint32_t N = K + R;
    const size_t S = tc.S;
    const uint64_t seed = fdp.ConsumeIntegral<uint64_t>();

    CheetahOptions opts = cheetah_options_default();
    opts.engine = tc.engine;
    if ((tc.is_mode2 || (tc.large_slab && fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u) != 0u)) &&
        g_supported_isas.size() > 1u) {
        // Prefer host SIMD backends for large multi-tile / GF32 / Mode-2 stripes so
        // blitz exec/s stays high (Scalar still executes on 100% of small/medium and 25% of large Mode-1/GF32).
        opts.cpu_isa = g_supported_isas[fdp.ConsumeIntegralInRange<size_t>(
            1u, g_supported_isas.size() - 1u)];
    } else {
        opts.cpu_isa = g_supported_isas[fdp.ConsumeIntegralInRange<size_t>(
            0u, g_supported_isas.size() - 1u)];
    }
    opts.num_threads = (!tc.large_slab && fdp.ConsumeIntegralInRange<uint8_t>(0u, 9u) == 0u)
                           ? fdp.ConsumeIntegralInRange<uint32_t>(2u, 4u)
                           : 1u;

    opts.hint_shard_bytes = (S <= 0xFFFFFFFFu) ? static_cast<uint32_t>(S) : 0u;
    PlanGuard pg;
    FUZZ_CHECK(cheetah_plan_create(K, R, &opts, &pg.ptr) == CHEETAH_SUCCESS);
    const CheetahPlan* plan = pg.ptr;

    size_t enc_ws = 0u, ver_ws = 0u, cor_ws = 0u;
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ENCODE, 0u, &enc_ws) == CHEETAH_SUCCESS);
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_VERIFY, 0u, &ver_ws) == CHEETAH_SUCCESS);
    FUZZ_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_ws) ==
               CHEETAH_SUCCESS);
    FUZZ_CHECK(cor_ws > 0u);
    AlignedBuf ws(std::max<size_t>({enc_ws, ver_ws, cor_ws}));

    // Allocate original & parity shards (individual buffers for small N for ASan redzones;
    // contiguous slabs for large N / Mode-2 to stay lean on RSS and allocation time).
    std::vector<AlignedBuf> orig_ind;
    std::vector<AlignedBuf> rec_ind;
    std::vector<AlignedBuf> clean_rec_ind;
    AlignedBuf orig_slab;
    AlignedBuf rec_slab;
    AlignedBuf clean_rec_slab;

    std::vector<uint8_t*> orig_ptrs(K, nullptr);
    std::vector<uint8_t*> rec_ptrs(R, nullptr);
    std::vector<const uint8_t*> clean_rec_ptrs(R, nullptr);

    if (!tc.large_slab) {
        orig_ind.reserve(K);
        rec_ind.reserve(R);
        clean_rec_ind.reserve(R);
        for (uint32_t i = 0u; i < K; ++i) {
            orig_ind.emplace_back(S);
            fill_orig_slice(orig_ind.back().ptr, seed, i, 0u, S);
            orig_ptrs[i] = orig_ind.back().ptr;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            rec_ind.emplace_back(S);
            clean_rec_ind.emplace_back(S);
            rec_ptrs[r] = rec_ind.back().ptr;
            clean_rec_ptrs[r] = clean_rec_ind.back().ptr;
        }
    } else {
        orig_slab = AlignedBuf(static_cast<size_t>(K) * S);
        rec_slab = AlignedBuf(static_cast<size_t>(R) * S);
        clean_rec_slab = AlignedBuf(static_cast<size_t>(R) * S);
        for (uint32_t i = 0u; i < K; ++i) {
            orig_ptrs[i] = orig_slab.ptr + static_cast<size_t>(i) * S;
            fill_orig_slice(orig_ptrs[i], seed, i, 0u, S);
        }
        for (uint32_t r = 0u; r < R; ++r) {
            rec_ptrs[r] = rec_slab.ptr + static_cast<size_t>(r) * S;
            clean_rec_ptrs[r] = clean_rec_slab.ptr + static_cast<size_t>(r) * S;
        }
    }

    // Encode valid reference codeword.
    {
        std::vector<const void*> oc(K);
        std::vector<void*> rm(R);
        for (uint32_t i = 0u; i < K; ++i) oc[i] = orig_ptrs[i];
        for (uint32_t r = 0u; r < R; ++r) rm[r] = rec_ptrs[r];
        FUZZ_CHECK(cheetah_plan_encode(plan, S, oc.data(), rm.data(), ws.ptr, enc_ws) ==
                   CHEETAH_SUCCESS);
    }

    // Snapshot clean parities.
    if (!tc.large_slab) {
        for (uint32_t r = 0u; r < R; ++r) {
            std::memcpy(clean_rec_ind[r].ptr, rec_ptrs[r], S);
        }
    } else {
        std::memcpy(clean_rec_slab.ptr, rec_slab.ptr, clean_rec_slab.bytes);
    }

    // Select attack mode (0..5).
    const uint8_t attack_mode = fdp.ConsumeIntegralInRange<uint8_t>(0u, 5u);

    std::vector<uint8_t> is_erased(N, 0u);
    std::vector<uint32_t> corrupted_slots;
    std::vector<CorruptionOp> ops;

    auto pick_free_slot = [&](bool prefer_orig_or_any) -> uint32_t {
        const uint32_t start = prefer_orig_or_any
                                   ? fdp.ConsumeIntegralInRange<uint32_t>(0u, K - 1u)
                                   : fdp.ConsumeIntegralInRange<uint32_t>(0u, N - 1u);
        for (uint32_t step = 0u; step < N; ++step) {
            const uint32_t cand = (start + step) % N;
            if (!is_erased[cand] &&
                std::find(corrupted_slots.begin(), corrupted_slots.end(), cand) ==
                    corrupted_slots.end()) {
                return cand;
            }
        }
        return N;
    };

    auto add_erasure = [&](uint32_t slot) {
        if (slot < N && !is_erased[slot]) is_erased[slot] = 1u;
    };

    uint32_t s_total = 0u;
    const uint32_t s_cap = tc.is_mode2 ? std::min<uint32_t>(R, 2u) : std::min<uint32_t>(R, 12u);
    bool guaranteed_correctable = false;
    bool guaranteed_uncorrectable_split = false;

    if (attack_mode == 0u) {
        // Clean intact or pure erasures (e=0, 0 <= s <= s_cap)
        const uint32_t s_pick = fdp.ConsumeIntegralInRange<uint32_t>(0u, s_cap);
        for (uint32_t t = 0u; t < s_pick; ++t) {
            const uint32_t slot = pick_free_slot(false);
            if (slot < N) {
                add_erasure(slot);
                ++s_total;
            }
        }
        guaranteed_correctable = true;
    } else if (attack_mode == 1u && R >= 2u) {
        // ALGO-06 focus: e=1, s=0 (especially R>=3, plus RAID-6 R=2!)
        const uint32_t slot = pick_free_slot(false);
        if (slot < N) {
            corrupted_slots.push_back(slot);
            if (tc.tile_boundary > 0u && tc.tile_boundary < S) {
                const uint8_t which = fdp.ConsumeIntegralInRange<uint8_t>(0u, 2u);
                if (which == 0u) {
                    // Corrupt strictly inside tile 0
                    push_corrupt_in_range(fdp, slot, 0u, tc.tile_boundary, ops);
                } else if (which == 1u) {
                    // Corrupt strictly inside tile 1 (forces tile 0 clean, tile 1 dirty!)
                    push_corrupt_in_range(fdp, slot, tc.tile_boundary, S, ops);
                } else {
                    // Same shard corrupted in disjoint ranges across BOTH tile 0 and tile 1
                    push_corrupt_in_range(fdp, slot, 0u, tc.tile_boundary, ops);
                    push_corrupt_in_range(fdp, slot, tc.tile_boundary, S, ops);
                }
            } else {
                push_corrupt_in_range(fdp, slot, 0u, S, ops);
            }
        }
        guaranteed_correctable = true;
    } else if (attack_mode == 2u && R >= 4u) {
        // Multi-error e >= 2, s = 0, 2e <= R (including split-tile same-union-support!)
        const uint32_t max_e = std::min<uint32_t>(R / 2u, tc.large_slab ? 4u : 6u);
        const uint32_t e_pick = fdp.ConsumeIntegralInRange<uint32_t>(2u, std::max<uint32_t>(2u, max_e));
        for (uint32_t t = 0u; t < e_pick; ++t) {
            const uint32_t slot = pick_free_slot(false);
            if (slot >= N) break;
            corrupted_slots.push_back(slot);
            if (tc.tile_boundary > 0u && tc.tile_boundary < S) {
                // Alternate corrupting tile 0 vs tile 1 to stress cross-tile support union!
                if ((t & 1u) == 0u) {
                    push_corrupt_in_range(fdp, slot, 0u, tc.tile_boundary, ops);
                } else {
                    push_corrupt_in_range(fdp, slot, tc.tile_boundary, S, ops);
                }
            } else {
                push_corrupt_in_range(fdp, slot, 0u, S, ops);
            }
        }
        guaranteed_correctable = (2u * static_cast<uint32_t>(corrupted_slots.size()) <= R);
    } else if (attack_mode == 3u && R >= 2u) {
        // Mixed erasures + unknown errors: s >= 1, e >= 1, 2e + s <= R!
        const uint32_t max_e = std::min<uint32_t>((R - 1u) / 2u, tc.large_slab ? 3u : 5u);
        const uint32_t e_pick = (max_e > 0u) ? fdp.ConsumeIntegralInRange<uint32_t>(1u, max_e) : 0u;
        const uint32_t rem_s = std::min<uint32_t>(s_cap, R - 2u * e_pick);
        const uint32_t s_pick = (rem_s > 0u) ? fdp.ConsumeIntegralInRange<uint32_t>(1u, rem_s) : 0u;
        for (uint32_t t = 0u; t < s_pick; ++t) {
            // Include non-prefix parity erasure (slot K == parity 0) frequently!
            const uint32_t slot = (t == 0u && fdp.ConsumeBool()) ? K : pick_free_slot(false);
            if (slot < N && !is_erased[slot]) {
                add_erasure(slot);
                ++s_total;
            }
        }
        for (uint32_t t = 0u; t < e_pick; ++t) {
            const uint32_t slot = pick_free_slot(false);
            if (slot >= N) break;
            corrupted_slots.push_back(slot);
            push_corrupt_in_range(fdp, slot, 0u, S, ops);
        }
        guaranteed_correctable = (2u * static_cast<uint32_t>(corrupted_slots.size()) + s_total <= R);
    } else if (attack_mode == 5u && tc.tile_boundary > 0u && tc.tile_boundary < S && N >= 2u) {
        // Adversarial Split-Tile Corruption across Multi-Tile Stripes (Mode-1 & Mode-2!):
        // Corrupt distinct shards across Tile 0, Tile 1, and (when S > 2 * tile_boundary) Tile 2.
        const bool has_3_tiles = (S > 2u * tc.tile_boundary);
        const uint32_t want_e = (R <= 3u)
                                    ? (has_3_tiles && N >= 3u && fdp.ConsumeBool() ? 3u : 2u)
                                    : (fdp.ConsumeBool() ? (has_3_tiles ? 3u : 2u)
                                                         : std::min<uint32_t>(N, R / 2u + 1u));
        const uint32_t capped_e = std::min<uint32_t>(want_e, tc.is_mode2 ? 4u : 8u);
        for (uint32_t t = 0u; t < capped_e; ++t) {
            const uint32_t slot = pick_free_slot(false);
            if (slot >= N) break;
            corrupted_slots.push_back(slot);
            if (has_3_tiles) {
                const uint32_t tile_sel = t % 3u;
                if (tile_sel == 0u) {
                    push_corrupt_in_range(fdp, slot, 0u, tc.tile_boundary, ops);
                } else if (tile_sel == 1u) {
                    push_corrupt_in_range(fdp, slot, tc.tile_boundary, 2u * tc.tile_boundary, ops);
                } else {
                    push_corrupt_in_range(fdp, slot, 2u * tc.tile_boundary, S, ops);
                }
            } else if ((t & 1u) == 0u) {
                push_corrupt_in_range(fdp, slot, 0u, tc.tile_boundary, ops);
            } else {
                push_corrupt_in_range(fdp, slot, tc.tile_boundary, S, ops);
            }
        }
        const uint32_t e_cnt = static_cast<uint32_t>(corrupted_slots.size());
        guaranteed_correctable = (2u * e_cnt <= R);
        if (R >= 2u && R <= 3u && (e_cnt == 2u || (has_3_tiles && e_cnt == 3u))) {
            // e_max == 1, yet each tile has a unique single-shard error on a distinct slot
            // ({a} on Tile 0, {b} on Tile 1, optionally {c} on Tile 2): guaranteed UNCORRECTABLE!
            guaranteed_uncorrectable_split = true;
        }
    } else {
        // Mode 4 (and fallback): Adversarial Uncorrectable 2e + s > R (incl. s > R or R==1, e>=1)!
        if (fdp.ConsumeIntegralInRange<uint8_t>(0u, 4u) == 0u && !tc.is_mode2 && N > R && R <= 16u) {
            // s = R + 1 erasures -> CHEETAH_NEED_MORE_DATA
            for (uint32_t t = 0u; t < R + 1u && t < N; ++t) {
                const uint32_t slot = pick_free_slot(false);
                if (slot < N) {
                    add_erasure(slot);
                    ++s_total;
                }
            }
        } else {
            // Choose s <= s_cap, then e > (R - s) / 2 so 2e + s > R!
            const uint32_t s_pick = (s_cap > 0u && fdp.ConsumeBool())
                                        ? fdp.ConsumeIntegralInRange<uint32_t>(0u, std::min<uint32_t>(s_cap, R))
                                        : 0u;
            for (uint32_t t = 0u; t < s_pick; ++t) {
                const uint32_t slot = pick_free_slot(false);
                if (slot < N) {
                    add_erasure(slot);
                    ++s_total;
                }
            }
            const uint32_t e_over = (R >= s_total) ? ((R - s_total) / 2u + 1u) : 1u;
            const uint32_t max_avail = N - s_total;
            const uint32_t e_pick = std::min<uint32_t>({e_over + fdp.ConsumeIntegralInRange<uint32_t>(0u, 2u),
                                                        max_avail, tc.large_slab ? 6u : 16u});
            for (uint32_t t = 0u; t < e_pick; ++t) {
                const uint32_t slot = pick_free_slot(false);
                if (slot >= N) break;
                corrupted_slots.push_back(slot);
                if (tc.tile_boundary > 0u && tc.tile_boundary < S && fdp.ConsumeBool()) {
                    const size_t lo = ((t & 1u) == 0u) ? 0u : tc.tile_boundary;
                    const size_t hi = ((t & 1u) == 0u) ? tc.tile_boundary : S;
                    push_corrupt_in_range(fdp, slot, lo, hi, ops);
                } else {
                    push_corrupt_in_range(fdp, slot, 0u, S, ops);
                }
            }
            guaranteed_correctable =
                (s_total <= R) && (2u * static_cast<uint32_t>(corrupted_slots.size()) + s_total <= R);
        }
    }

    std::sort(corrupted_slots.begin(), corrupted_slots.end());

    // Apply all CorruptionOps to surviving shards!
    for (const CorruptionOp& op : ops) {
        FUZZ_CHECK(!is_erased[op.slot]);
        uint8_t* dst = (op.slot < K) ? orig_ptrs[op.slot] : rec_ptrs[op.slot - K];
        apply_op_to_slice(dst, 0u, S, op);
    }

    // Build unified shards[N] pointer arrays & poisoned recovery destination buffers for erased shards.
    std::vector<const void*> in_orig_c(K, nullptr);
    std::vector<const void*> in_rec_c(R, nullptr);
    std::vector<const void*> shards_ro(N, nullptr);
    std::vector<void*> shards_rw(N, nullptr);
    std::vector<AlignedBuf> out_orig_bufs;
    std::vector<AlignedBuf> out_rec_bufs;
    std::vector<void*> out_orig_ptrs(K, nullptr);
    std::vector<void*> out_rec_ptrs(R, nullptr);

    for (uint32_t i = 0u; i < K; ++i) {
        if (!is_erased[i]) {
            in_orig_c[i] = orig_ptrs[i];
            shards_ro[i] = orig_ptrs[i];
            shards_rw[i] = orig_ptrs[i];
        } else {
            out_orig_bufs.emplace_back(S);
            std::memset(out_orig_bufs.back().ptr, 0xA5, S);
            out_orig_ptrs[i] = out_orig_bufs.back().ptr;
            shards_rw[i] = out_orig_ptrs[i];
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (!is_erased[K + r]) {
            in_rec_c[r] = rec_ptrs[r];
            shards_ro[K + r] = rec_ptrs[r];
            shards_rw[K + r] = rec_ptrs[r];
        } else {
            out_rec_bufs.emplace_back(S);
            std::memset(out_rec_bufs.back().ptr, 0x5A, S);
            out_rec_ptrs[r] = out_rec_bufs.back().ptr;
            shards_rw[K + r] = out_rec_ptrs[r];
        }
    }

    // Helper verifying ZERO bytes mutated across every shard & recovery destination!
    auto assert_zero_partial_writes = [&]() {
        for (uint32_t i = 0u; i < K; ++i) {
            if (!is_erased[i]) {
                verify_orig_bytes(orig_ptrs[i], S, seed, i, ops, /*with_corruptions=*/true);
            } else {
                verify_all_byte(static_cast<const uint8_t*>(out_orig_ptrs[i]), S, 0xA5u);
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (!is_erased[K + r]) {
                verify_parity_bytes(rec_ptrs[r], clean_rec_ptrs[r], S, K + r, ops,
                                    /*with_corruptions=*/true);
            } else {
                verify_all_byte(static_cast<const uint8_t*>(out_rec_ptrs[r]), S, 0x5Au);
            }
        }
    };

    // 1. Verify intact stripe status via cheetah_plan_verify() when s == 0.
    if (s_total == 0u) {
        uint8_t valid = 2u;
        const CheetahResult vrc =
            cheetah_plan_verify(plan, S, in_orig_c.data(), in_rec_c.data(), &valid, ws.ptr, ver_ws);
        FUZZ_CHECK(vrc == CHEETAH_SUCCESS && (valid == 0u || valid == 1u));
        if (corrupted_slots.empty()) {
            FUZZ_CHECK(valid == 1u);
        } else if (corrupted_slots.size() <= R) {
            // MDS property: 1 <= e <= R non-zero shard errors ALWAYS produce a non-zero syndrome!
            FUZZ_CHECK(valid == 0u);
        }
    }

    // 2. Test cheetah_plan_locate() first (read-only: MUST NEVER mutate any shard!).
    const uint32_t max_loc = std::min<uint32_t>(N, 32u);
    std::vector<uint32_t> loc_idx(max_loc, 0xBEEFCAFEu);
    CheetahErrorReport loc_rep{};
    loc_rep.max_locations = max_loc;
    loc_rep.error_indices = max_loc > 0u ? loc_idx.data() : nullptr;

    const uint8_t* erased_arg = (s_total == 0u && fdp.ConsumeBool()) ? nullptr : is_erased.data();
    const CheetahResult lrc = cheetah_plan_locate(
        plan, S, shards_ro.data(), erased_arg, &loc_rep, ws.ptr, cor_ws);
    // locate() is strictly read-only: ZERO bytes may be mutated on ANY caller buffer!
    assert_zero_partial_writes();

    // Occasional cross-ISA differential parity check against SCALAR on locate()!
    if (!tc.large_slab && opts.cpu_isa != CHEETAH_ISA_SCALAR &&
        fdp.ConsumeIntegralInRange<uint8_t>(0u, 3u) == 0u) {
        CheetahOptions sopts = cheetah_options_default();
        sopts.engine = tc.engine;
        sopts.cpu_isa = CHEETAH_ISA_SCALAR;
        sopts.hint_shard_bytes = opts.hint_shard_bytes;
        PlanGuard spg;
        FUZZ_CHECK(cheetah_plan_create(K, R, &sopts, &spg.ptr) == CHEETAH_SUCCESS);
        size_t s_cor_ws = 0u;
        FUZZ_CHECK(cheetah_plan_scratch_bytes(spg.ptr, S, CHEETAH_OP_LOCATE, 0u, &s_cor_ws) ==
                   CHEETAH_SUCCESS);
        AlignedBuf sws(s_cor_ws);
        std::vector<uint32_t> sloc_idx(max_loc, 0xBEEFCAFEu);
        CheetahErrorReport sloc_rep{};
        sloc_rep.max_locations = max_loc;
        sloc_rep.error_indices = max_loc > 0u ? sloc_idx.data() : nullptr;
        const CheetahResult slrc = cheetah_plan_locate(
            spg.ptr, S, shards_ro.data(), erased_arg, &sloc_rep, sws.ptr, s_cor_ws);
        FUZZ_CHECK(slrc == lrc);
        FUZZ_CHECK(sloc_rep.num_errors == loc_rep.num_errors);
        FUZZ_CHECK(sloc_rep.num_erasures == loc_rep.num_erasures);
        FUZZ_CHECK(sloc_rep.flags_out == loc_rep.flags_out);
        if (slrc == CHEETAH_SUCCESS) {
            const uint32_t nchk = std::min<uint32_t>(max_loc, sloc_rep.num_errors);
            for (uint32_t i = 0u; i < nchk; ++i) {
                FUZZ_CHECK(sloc_idx[i] == loc_idx[i]);
            }
        }
    }

    const bool guaranteed_uncorrectable_mds =
        (s_total <= R) && (((R - s_total) & 1u) != 0u) &&
        (2u * static_cast<uint32_t>(corrupted_slots.size()) + s_total == R + 1u);

    if (s_total > R) {
        FUZZ_CHECK(lrc == CHEETAH_NEED_MORE_DATA);
        FUZZ_CHECK(loc_rep.num_errors == 0u && loc_rep.num_erasures == s_total &&
                   loc_rep.flags_out == 0u);
        for (uint32_t v : loc_idx) FUZZ_CHECK(v == 0xBEEFCAFEu);
    } else if (guaranteed_correctable) {
        FUZZ_CHECK(lrc == CHEETAH_SUCCESS);
        FUZZ_CHECK(loc_rep.num_erasures == s_total);
        FUZZ_CHECK(loc_rep.num_errors == static_cast<uint32_t>(corrupted_slots.size()));
        const uint32_t chk = std::min<uint32_t>(max_loc, loc_rep.num_errors);
        for (uint32_t i = 0u; i < chk; ++i) {
            FUZZ_CHECK(loc_idx[i] == corrupted_slots[i]);
        }
    } else if (guaranteed_uncorrectable_split || guaranteed_uncorrectable_mds) {
        FUZZ_CHECK(lrc == CHEETAH_UNCORRECTABLE);
        FUZZ_CHECK(loc_rep.num_errors == 0u && loc_rep.num_erasures == s_total &&
                   loc_rep.flags_out == 0u);
        for (uint32_t v : loc_idx) FUZZ_CHECK(v == 0xBEEFCAFEu);
    } else {
        FUZZ_CHECK(lrc == CHEETAH_UNCORRECTABLE || lrc == CHEETAH_SUCCESS);
        if (lrc != CHEETAH_SUCCESS) {
            FUZZ_CHECK(loc_rep.num_errors == 0u && loc_rep.num_erasures == s_total &&
                       loc_rep.flags_out == 0u);
            for (uint32_t v : loc_idx) FUZZ_CHECK(v == 0xBEEFCAFEu);
        }
    }

    // 3. Test cheetah_plan_correct() (DATA_ONLY or ALL)
    const uint32_t correct_flags = fdp.ConsumeBool() ? CHEETAH_CORRECT_ALL : CHEETAH_CORRECT_DATA_ONLY;
    std::vector<uint32_t> cor_idx(max_loc, 0xCAFEBABEu);
    CheetahErrorReport cor_rep{};
    cor_rep.max_locations = max_loc;
    cor_rep.error_indices = max_loc > 0u ? cor_idx.data() : nullptr;

    const CheetahResult crc = cheetah_plan_correct(
        plan, S, shards_rw.data(), erased_arg,
        correct_flags, &cor_rep, ws.ptr, cor_ws);

    // Consistency between locate() and correct() on the exact same input stripe!
    FUZZ_CHECK(crc == lrc);

    if (crc != CHEETAH_SUCCESS) {
        // STRICT BUG-17 ZERO-PARTIAL-WRITE ATOMICITY CHECK!
        if (s_total > R) {
            FUZZ_CHECK(crc == CHEETAH_NEED_MORE_DATA);
        } else {
            FUZZ_CHECK(crc == CHEETAH_UNCORRECTABLE);
        }
        FUZZ_CHECK(cor_rep.num_errors == 0u);
        FUZZ_CHECK(cor_rep.num_erasures == s_total);
        FUZZ_CHECK(cor_rep.flags_out == 0u);
        for (uint32_t v : cor_idx) FUZZ_CHECK(v == 0xCAFEBABEu);
        assert_zero_partial_writes();
        return 0;
    }

    // crc == CHEETAH_SUCCESS: report MUST match locate() deterministically!
    FUZZ_CHECK(cor_rep.num_erasures == s_total);
    FUZZ_CHECK(cor_rep.num_errors <= (R - s_total) / 2u);
    FUZZ_CHECK(cor_rep.num_errors == loc_rep.num_errors);
    FUZZ_CHECK(cor_rep.flags_out == loc_rep.flags_out);
    {
        const uint32_t chk = std::min<uint32_t>(max_loc, cor_rep.num_errors);
        for (uint32_t i = 0u; i < chk; ++i) {
            FUZZ_CHECK(cor_idx[i] == loc_idx[i]);
        }
        for (uint32_t i = chk; i < max_loc; ++i) {
            FUZZ_CHECK(cor_idx[i] == 0xCAFEBABEu);
        }
    }

    if (guaranteed_correctable) {
        // (a) 100% EXACT BIT RECOVERY VERIFICATION!
        FUZZ_CHECK(cor_rep.num_errors == static_cast<uint32_t>(corrupted_slots.size()));
        const uint32_t chk = std::min<uint32_t>(max_loc, cor_rep.num_errors);
        for (uint32_t i = 0u; i < chk; ++i) {
            FUZZ_CHECK(cor_idx[i] == corrupted_slots[i]);
        }
        for (uint32_t i = 0u; i < K; ++i) {
            const uint8_t* p = is_erased[i] ? static_cast<const uint8_t*>(out_orig_ptrs[i])
                                            : orig_ptrs[i];
            verify_orig_bytes(p, S, seed, i, ops, /*with_corruptions=*/false);
        }
        if ((correct_flags & CHEETAH_CORRECT_ALL) != 0u) {
            for (uint32_t r = 0u; r < R; ++r) {
                const uint8_t* p = is_erased[K + r] ? static_cast<const uint8_t*>(out_rec_ptrs[r])
                                                    : rec_ptrs[r];
                verify_parity_bytes(p, clean_rec_ptrs[r], S, K + r, ops,
                                    /*with_corruptions=*/false);
            }
        }
    } else if ((correct_flags & CHEETAH_CORRECT_ALL) != 0u) {
        // Rare bounded-distance miscorrection into another valid codeword when 2e + s > R:
        // resulting full stripe MUST still be a valid codeword!
        std::vector<const void*> final_o(K);
        std::vector<const void*> final_r(R);
        for (uint32_t i = 0u; i < K; ++i) {
            final_o[i] = is_erased[i] ? out_orig_ptrs[i] : orig_ptrs[i];
        }
        for (uint32_t r = 0u; r < R; ++r) {
            final_r[r] = is_erased[K + r] ? out_rec_ptrs[r] : rec_ptrs[r];
        }
        uint8_t valid = 0u;
        FUZZ_CHECK(cheetah_plan_verify(plan, S, final_o.data(), final_r.data(), &valid, ws.ptr, ver_ws) ==
                   CHEETAH_SUCCESS && valid == 1u);
    }

    // Strict CHEETAH_CORRECT_DATA_ONLY contract: surviving parities MUST remain strictly read-only,
    // and erased parity output buffers MUST remain completely untouched!
    if ((correct_flags & CHEETAH_CORRECT_ALL) == 0u) {
        for (uint32_t r = 0u; r < R; ++r) {
            if (!is_erased[K + r]) {
                verify_parity_bytes(rec_ptrs[r], clean_rec_ptrs[r], S, K + r, ops,
                                    /*with_corruptions=*/true);
            } else {
                verify_all_byte(static_cast<const uint8_t*>(out_rec_ptrs[r]), S, 0x5Au);
            }
        }
    }

    return 0;
}
