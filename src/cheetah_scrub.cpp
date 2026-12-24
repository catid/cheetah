/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Cheetah-RS Zero-Allocation Sub-Block Silent Bit-Rot Witness & Beyond-floor(R/2) Scrub
    Orchestrator (`CHEETAH_2.1`, strict baseline ISA tier):
      - 0 non-baseline SIMD instructions (compiled with baseline flags on all platforms).
      - 0 hot-path heap allocations (100% caller-owned 64B-aligned workspace).
      - Direct enum-switched leaf dispatch (0 indirect function-pointer sites in this TU).
      - Portable FIPS-197 Rijndael AESENC round oracle bit-for-bit identical to AES-NI, VAES, and
        ARMv8 FEAT_AES.
*/

#if !defined(CHEETAH_SWIFTPM_BUILD) && !defined(_M_ARM64EC) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
# if defined(_MSC_VER) && !defined(__clang__)
#  if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__SSE4_2__)
#   error "src/cheetah_scrub.cpp must be compiled at baseline x86-64 SSE2 without /arch:AVX*"
#  endif
# else
#  if defined(__SSE3__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__SSE4_2__) || \
      defined(__SSE4A__) || defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__) || \
      defined(__GFNI__) || defined(__BMI__) || defined(__BMI2__) || defined(__POPCNT__) || \
      defined(__LZCNT__) || defined(__FMA__) || defined(__F16C__) || defined(__AES__) || \
      defined(__PCLMUL__) || defined(__ADX__) || defined(__MOVBE__)
#   error "src/cheetah_scrub.cpp must be compiled at strict baseline x86-64 SSE2 to prevent SIGILL"
#  endif
# endif
#endif

#include "cheetah/scrub.h"
#include "core/codec_api.hpp"
#include "core/cpu_caps.hpp"
#include "scrub/scrub_kernels.hpp"
#include "shard_ec/shard_ec.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

using cheetah_core::checked_add_sz;
using cheetah_core::checked_align64_sz;
using cheetah_core::checked_mul_sz;
using cheetah_core::CodecStatus;
using cheetah_core::IErasureCodec;
using cheetah_core::kWorkspaceOverflow;
using cheetah_core::overlap::ByteSpan;
using cheetah_core::overlap::heapsort_uptr;
using cheetah_core::overlap::make_span;
using cheetah_core::overlap::ptr_array_span;
using cheetah_core::overlap::span_valid;
using cheetah_core::overlap::spans_overlap;
using cheetah_internal::scrub::kWitnessRk;
using cheetah_internal::scrub::PlanScrubView;
using cheetah_internal::scrub::ScrubPoolLease;
using cheetah_internal::scrub::scrub_decode_block;
using cheetah_internal::scrub::scrub_inspect_plan;
using cheetah_internal::scrub::scrub_plan_overlaps;
using cheetah_internal::scrub::witness_domain_words;
using cheetah_internal::scrub::WitnessIsa;

inline constexpr uint32_t kKnownScrubFlags = static_cast<uint32_t>(
    CHEETAH_SCRUB_VERIFY_ONLY | CHEETAH_SCRUB_DATA_ONLY |
    CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION);

/* Baseline-safe SWAR bit operations (0 <bit> COMDATs, 0 POPCNT/TZCNT/BMI leaks). */
inline constexpr uint32_t swar_popcount64(uint64_t x) noexcept {
    x -= (x >> 1u) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2u) & 0x3333333333333333ULL);
    x = (x + (x >> 4u)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<uint32_t>((x * 0x0101010101010101ULL) >> 56u);
}

inline constexpr uint32_t swar_ctz64(uint64_t x) noexcept {
    /* Precondition: x != 0 */
    const uint64_t lsb = x & (uint64_t{0u} - x);
    return swar_popcount64(lsb - 1u);
}

/* Standard FIPS-197 Rijndael S-Box (256 bytes .rodata). */
alignas(64) constexpr uint8_t kAesSbox[256] = {
    0x63u,0x7cu,0x77u,0x7bu,0xf2u,0x6bu,0x6fu,0xc5u,0x30u,0x01u,0x67u,0x2bu,0xfeu,0xd7u,0xabu,0x76u,
    0xcau,0x82u,0xc9u,0x7du,0xfau,0x59u,0x47u,0xf0u,0xadu,0xd4u,0xa2u,0xafu,0x9cu,0xa4u,0x72u,0xc0u,
    0xb7u,0xfdu,0x93u,0x26u,0x36u,0x3fu,0xf7u,0xccu,0x34u,0xa5u,0xe5u,0xf1u,0x71u,0xd8u,0x31u,0x15u,
    0x04u,0xc7u,0x23u,0xc3u,0x18u,0x96u,0x05u,0x9au,0x07u,0x12u,0x80u,0xe2u,0xebu,0x27u,0xb2u,0x75u,
    0x09u,0x83u,0x2cu,0x1au,0x1bu,0x6eu,0x5au,0xa0u,0x52u,0x3bu,0xd6u,0xb3u,0x29u,0xe3u,0x2fu,0x84u,
    0x53u,0xd1u,0x00u,0xedu,0x20u,0xfcu,0xb1u,0x5bu,0x6au,0xcbu,0xbeu,0x39u,0x4au,0x4cu,0x58u,0xcfu,
    0xd0u,0xefu,0xaau,0xfbu,0x43u,0x4du,0x33u,0x85u,0x45u,0xf9u,0x02u,0x7fu,0x50u,0x3cu,0x9fu,0xa8u,
    0x51u,0xa3u,0x40u,0x8fu,0x92u,0x9du,0x38u,0xf5u,0xbcu,0xb6u,0xdau,0x21u,0x10u,0xffu,0xf3u,0xd2u,
    0xcdu,0x0cu,0x13u,0xecu,0x5fu,0x97u,0x44u,0x17u,0xc4u,0xa7u,0x7eu,0x3du,0x64u,0x5du,0x19u,0x73u,
    0x60u,0x81u,0x4fu,0xdcu,0x22u,0x2au,0x90u,0x88u,0x46u,0xeeu,0xb8u,0x14u,0xdeu,0x5eu,0x0bu,0xdbu,
    0xe0u,0x32u,0x3au,0x0au,0x49u,0x06u,0x24u,0x5cu,0xc2u,0xd3u,0xacu,0x62u,0x91u,0x95u,0xe4u,0x79u,
    0xe7u,0xc8u,0x37u,0x6du,0x8du,0xd5u,0x4eu,0xa9u,0x6cu,0x56u,0xf4u,0xeau,0x65u,0x7au,0xaeu,0x08u,
    0xbau,0x78u,0x25u,0x2eu,0x1cu,0xa6u,0xb4u,0xc6u,0xe8u,0xddu,0x74u,0x1fu,0x4bu,0xbdu,0x8bu,0x8au,
    0x70u,0x3eu,0xb5u,0x66u,0x48u,0x03u,0xf6u,0x0eu,0x61u,0x35u,0x57u,0xb9u,0x86u,0xc1u,0x1du,0x9eu,
    0xe1u,0xf8u,0x98u,0x11u,0x69u,0xd9u,0x8eu,0x94u,0x9bu,0x1eu,0x87u,0xe9u,0xceu,0x55u,0x28u,0xdfu,
    0x8cu,0xa1u,0x89u,0x0du,0xbfu,0xe6u,0x42u,0x68u,0x41u,0x99u,0x2du,0x0fu,0xb0u,0x54u,0xbbu,0x16u
};

inline constexpr uint8_t aes_xtime(uint8_t x) noexcept {
    return static_cast<uint8_t>((x << 1u) ^ (((x >> 7u) & 1u) * 0x1bu));
}

inline void aesenc_scalar_128(uint8_t state[16], const uint8_t rk[16]) noexcept {
    const uint8_t s0  = kAesSbox[state[0]];
    const uint8_t s1  = kAesSbox[state[5]];
    const uint8_t s2  = kAesSbox[state[10]];
    const uint8_t s3  = kAesSbox[state[15]];
    const uint8_t s4  = kAesSbox[state[4]];
    const uint8_t s5  = kAesSbox[state[9]];
    const uint8_t s6  = kAesSbox[state[14]];
    const uint8_t s7  = kAesSbox[state[3]];
    const uint8_t s8  = kAesSbox[state[8]];
    const uint8_t s9  = kAesSbox[state[13]];
    const uint8_t s10 = kAesSbox[state[2]];
    const uint8_t s11 = kAesSbox[state[7]];
    const uint8_t s12 = kAesSbox[state[12]];
    const uint8_t s13 = kAesSbox[state[1]];
    const uint8_t s14 = kAesSbox[state[6]];
    const uint8_t s15 = kAesSbox[state[11]];

    const uint8_t sr[16] = {s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, s15};
    uint8_t out[16];
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint8_t t0 = sr[4u * c + 0u];
        const uint8_t t1 = sr[4u * c + 1u];
        const uint8_t t2 = sr[4u * c + 2u];
        const uint8_t t3 = sr[4u * c + 3u];
        const uint8_t u  = static_cast<uint8_t>(t0 ^ t1 ^ t2 ^ t3);
        out[4u * c + 0u] = static_cast<uint8_t>(t0 ^ u ^ aes_xtime(static_cast<uint8_t>(t0 ^ t1)) ^ rk[4u * c + 0u]);
        out[4u * c + 1u] = static_cast<uint8_t>(t1 ^ u ^ aes_xtime(static_cast<uint8_t>(t1 ^ t2)) ^ rk[4u * c + 1u]);
        out[4u * c + 2u] = static_cast<uint8_t>(t2 ^ u ^ aes_xtime(static_cast<uint8_t>(t2 ^ t3)) ^ rk[4u * c + 2u]);
        out[4u * c + 3u] = static_cast<uint8_t>(t3 ^ u ^ aes_xtime(static_cast<uint8_t>(t3 ^ t0)) ^ rk[4u * c + 3u]);
    }
    std::memcpy(state, out, 16u);
}

inline void pack_u64x2_le(uint64_t lo, uint64_t hi, uint8_t dst[16]) noexcept {
    for (unsigned k = 0u; k < 8u; ++k) {
        dst[k]      = static_cast<uint8_t>(lo >> (k * 8u));
        dst[8u + k] = static_cast<uint8_t>(hi >> (k * 8u));
    }
}

inline void xor128_bytes(uint8_t dst[16], const uint8_t src[16]) noexcept {
    for (unsigned k = 0u; k < 16u; ++k) {
        dst[k] = static_cast<uint8_t>(dst[k] ^ src[k]);
    }
}

inline bool is_aligned_to(const void* p, size_t align) noexcept {
    if (align <= size_t{1u}) return true;
    const uintptr_t u = reinterpret_cast<uintptr_t>(p);
    return ((align & (align - size_t{1u})) == 0u) ? ((u & (align - size_t{1u})) == 0u)
                                                   : ((u % align) == 0u);
}

inline bool is_aligned64(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
}

inline bool is_power_of_two_sz(size_t x) noexcept {
    return x != 0u && ((x & (x - size_t{1u})) == 0u);
}

inline CheetahResult normalize_and_validate_block_sizes(const PlanScrubView& pv,
                                                        size_t shard_bytes,
                                                        size_t raw_block_bytes,
                                                        size_t& out_block_bytes,
                                                        size_t& out_num_blocks) noexcept {
#if SIZE_MAX > 0xFFFFFFFFu
    constexpr size_t kMaxBuf   = static_cast<size_t>(uint64_t{1u} << 40u);
    constexpr size_t kMaxBlock = static_cast<size_t>(uint64_t{1u} << 31u);
#else
    constexpr size_t kMaxBuf   = size_t{1u} << 30u;
    constexpr size_t kMaxBlock = size_t{1u} << 30u;
#endif
    if (shard_bytes == 0u || shard_bytes > kMaxBuf) {
        return CHEETAH_INVALID_SIZE;
    }
    const size_t gran = (pv.granularity > 0u) ? static_cast<size_t>(pv.granularity) : size_t{1u};
    if ((shard_bytes % gran) != 0u) {
        return CHEETAH_INVALID_SIZE;
    }
    const size_t blk = (raw_block_bytes == 0u) ? CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES : raw_block_bytes;
    if (blk < CHEETAH_SCRUB_MIN_BLOCK_BYTES || blk > kMaxBlock || !is_power_of_two_sz(blk) ||
        blk > shard_bytes || (shard_bytes % blk) != 0u || (blk % gran) != 0u) {
        return CHEETAH_INVALID_SIZE;
    }
    out_block_bytes = blk;
    out_num_blocks  = shard_bytes / blk;
    return CHEETAH_SUCCESS;
}

/* Per-LBA 32-byte witness culprit record populated in Step A1 (`0` re-hashes in Step A2!):
     - When `N <= 256`: `words[0..3]` is an exact 256-bit bad-shard bitmask.
     - When `N > 256`: `u32[0]` is `n_bad`, and `u32[1..7]` caches up to 7 bad shard indices. */
struct alignas(32) BlockDirtyRecord {
    uint64_t words[4];
};
static_assert(sizeof(BlockDirtyRecord) == 32u, "BlockDirtyRecord must be 32 bytes");

struct ScrubWorkspaceLayout {
    size_t decode_ws_bytes = 0u;
    size_t verify_ws_bytes = 0u;
    size_t locate_ws_bytes = 0u;
    size_t max_op_ws_bytes = 0u;
    bool   locate_supported = false;

    size_t off_global_suspect = 0u; /* N * sizeof(std::atomic<uint8_t>), 64B-aligned */
    size_t off_block_state    = 0u; /* num_blocks * sizeof(uint8_t), 64B-aligned */
    size_t off_block_dirty    = 0u; /* num_blocks * sizeof(BlockDirtyRecord), 64B-aligned */
    size_t off_dirty_lbas     = 0u; /* num_blocks * sizeof(size_t), 64B-aligned */
    size_t off_uptr_scratch   = 0u; /* N * sizeof(uintptr_t), 64B-aligned */
    size_t off_workers_base   = 0u;

    /* Per-worker sub-offsets inside `worker_stride`: */
    size_t w_off_ptrs0        = 0u; /* N * sizeof(void*) */
    size_t w_off_ptrs1        = 0u; /* N * sizeof(void*) */
    size_t w_off_mask         = 0u; /* N * sizeof(uint8_t) */
    size_t w_off_err_idx      = 0u; /* R * sizeof(uint32_t) */
    size_t w_off_temp_blocks  = 0u; /* R * block_bytes, 64B-aligned */
    size_t w_off_codec_ws     = 0u; /* max(decode_ws, verify_ws, locate_ws), 64B-aligned */
    size_t worker_stride      = 0u;

    uint32_t max_workers      = 1u;
    uint32_t heal_workers     = 1u;
    size_t   total_bytes      = 0u;
};

bool compute_scrub_workspace_layout(const PlanScrubView& pv,
                                    size_t block_bytes,
                                    size_t num_blocks,
                                    uint32_t scrub_flags,
                                    ScrubWorkspaceLayout& L) noexcept {
    static_assert(sizeof(std::atomic<uint8_t>) == sizeof(uint8_t),
                  "std::atomic<uint8_t> must be lock-free 1-byte layout");
    L = ScrubWorkspaceLayout{};
    if (!pv.codec || pv.R == 0u || !pv.verify_supported) {
        return false;
    }

    const size_t raw_dec = pv.codec->workspace_bytes(block_bytes);
    if (raw_dec == kWorkspaceOverflow || !checked_align64_sz(raw_dec, L.decode_ws_bytes)) {
        return false;
    }
    if (!cheetah_core::shard_ec::layout_verify_workspace(
            pv.codec, pv.K, pv.R, block_bytes, L.verify_ws_bytes)) {
        return false;
    }
    size_t full_shard_bytes = 0u, full_verify_ws = L.verify_ws_bytes;
    if (checked_mul_sz(block_bytes, num_blocks, full_shard_bytes)) {
        size_t fv = 0u;
        if (cheetah_core::shard_ec::layout_verify_workspace(
                pv.codec, pv.K, pv.R, full_shard_bytes, fv)) {
            full_verify_ws = std::max(full_verify_ws, fv);
        }
    }
    size_t loc_ws = 0u;
    if (cheetah_core::shard_ec::layout_correct_workspace(
            pv.codec, pv.K, pv.R, block_bytes, loc_ws)) {
        L.locate_supported = true;
        L.locate_ws_bytes = loc_ws;
    }

    const size_t max_op_ws = std::max({L.decode_ws_bytes, L.verify_ws_bytes, full_verify_ws, L.locate_ws_bytes});
    L.max_op_ws_bytes = max_op_ws;

    size_t cur = 0u, sz = 0u, al = 0u;
    L.off_global_suspect = cur;
    if (!checked_align64_sz(static_cast<size_t>(pv.N), al) || !checked_add_sz(cur, al, cur)) return false;

    L.off_block_state = cur;
    if (!checked_align64_sz(num_blocks, al) || !checked_add_sz(cur, al, cur)) return false;

    L.off_block_dirty = cur;
    if (!checked_mul_sz(num_blocks, sizeof(BlockDirtyRecord), sz) ||
        !checked_align64_sz(sz, al) || !checked_add_sz(cur, al, cur)) {
        return false;
    }

    L.off_dirty_lbas = cur;
    if (!checked_mul_sz(num_blocks, sizeof(size_t), sz) ||
        !checked_align64_sz(sz, al) || !checked_add_sz(cur, al, cur)) {
        return false;
    }

    L.off_uptr_scratch = cur;
    if (!checked_mul_sz(static_cast<size_t>(pv.N), sizeof(uintptr_t), sz) ||
        !checked_align64_sz(sz, al) || !checked_add_sz(cur, al, cur)) {
        return false;
    }
    L.off_workers_base = cur;

    /* Per-worker frame layout (all 64B-aligned so SIMD sub-workspaces are 64B-aligned). */
    size_t wcur = 0u;
    size_t n_ptrs_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(pv.N), sizeof(void*), n_ptrs_bytes)) return false;

    L.w_off_ptrs0 = wcur;
    if (!checked_align64_sz(n_ptrs_bytes, al) || !checked_add_sz(wcur, al, wcur)) return false;

    L.w_off_ptrs1 = wcur;
    if (!checked_align64_sz(n_ptrs_bytes, al) || !checked_add_sz(wcur, al, wcur)) return false;

    L.w_off_mask = wcur;
    if (!checked_align64_sz(static_cast<size_t>(pv.N), al) || !checked_add_sz(wcur, al, wcur)) return false;

    L.w_off_err_idx = wcur;
    size_t err_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(pv.R), sizeof(uint32_t), err_bytes) ||
        !checked_align64_sz(err_bytes, al) || !checked_add_sz(wcur, al, wcur)) {
        return false;
    }

    L.w_off_temp_blocks = wcur;
    size_t tmp_blk_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(pv.R), block_bytes, tmp_blk_bytes) ||
        !checked_align64_sz(tmp_blk_bytes, al) || !checked_add_sz(wcur, al, wcur)) {
        return false;
    }

    L.w_off_codec_ws = wcur;
    if (!checked_align64_sz(max_op_ws, al) || !checked_add_sz(wcur, al, wcur)) return false;
    L.worker_stride = wcur;

    const uint32_t eff_w = static_cast<uint32_t>(
        std::min<size_t>(std::max<size_t>(1u, pv.num_threads), std::max<size_t>(1u, num_blocks)));
    L.max_workers = eff_w;

    /* For sub-32 KiB LBA blocks (e.g. 4 KiB NVMe sectors) when healing in place, allocate up to
       `min(eff_w, 16)` independent per-worker decode/verify frames so dirty LBAs heal in parallel
       across cores (`< 512 KiB` at 8T, 4 KiB, R=4). Under `CHEETAH_SCRUB_VERIFY_ONLY` or large
       `>= 32 KiB` blocks (which parallelize inside `blk_pool`), keep 1 frame to minimize RAM. */
    const bool verify_only = (scrub_flags & CHEETAH_SCRUB_VERIFY_ONLY) != 0u;
    const uint32_t heal_w = (!verify_only && block_bytes < size_t{32768u})
                                ? std::min<uint32_t>(eff_w, 16u)
                                : 1u;
    L.heal_workers = heal_w;

    size_t all_workers_bytes = 0u;
    if (!checked_mul_sz(L.worker_stride, static_cast<size_t>(heal_w), all_workers_bytes) ||
        !checked_add_sz(L.off_workers_base, all_workers_bytes, L.total_bytes)) {
        return false;
    }
    return true;
}

}  // namespace

extern "C" void cheetah_scrub_witness_blocks_scalar(uint64_t stripe_id,
                                                    uint32_t shard_idx,
                                                    const uint8_t* data_base,
                                                    size_t block_lo,
                                                    size_t block_count,
                                                    size_t block_bytes,
                                                    CheetahWitness128* out_tags) noexcept {
    for (size_t i = 0u; i < block_count; ++i) {
        const size_t b = block_lo + i;
        const uint8_t* ptr = data_base + i * block_bytes;

        uint8_t acc[4][16];
        for (uint32_t l = 0u; l < 4u; ++l) {
            uint64_t dlo = 0u, dhi = 0u;
            witness_domain_words(stripe_id, b, shard_idx, block_bytes, l, dlo, dhi);
            pack_u64x2_le(dlo, dhi, acc[l]);
            aesenc_scalar_128(acc[l], kWitnessRk[0]);
            aesenc_scalar_128(acc[l], kWitnessRk[1]);
        }

        for (size_t off = 0u; off < block_bytes; off += 64u) {
            for (uint32_t l = 0u; l < 4u; ++l) {
                const uint8_t* m = ptr + off + 16u * l;
                xor128_bytes(acc[l], m);
                aesenc_scalar_128(acc[l], kWitnessRk[1]);
                aesenc_scalar_128(acc[l], kWitnessRk[2]);
                xor128_bytes(acc[l], m);
            }
        }

        uint8_t t0[16], t1[16], t2[16], t3[16];
        std::memcpy(t0, acc[0], 16u); aesenc_scalar_128(t0, kWitnessRk[2]);
        std::memcpy(t1, acc[1], 16u); aesenc_scalar_128(t1, kWitnessRk[3]);
        std::memcpy(t2, acc[2], 16u); aesenc_scalar_128(t2, kWitnessRk[3]);
        std::memcpy(t3, acc[3], 16u); aesenc_scalar_128(t3, kWitnessRk[0]);

        uint8_t f01[16], f23[16];
        for (unsigned k = 0u; k < 16u; ++k) {
            f01[k] = static_cast<uint8_t>(t0[k] ^ t1[k]);
            f23[k] = static_cast<uint8_t>(t2[k] ^ t3[k]);
        }

        uint8_t tag[16];
        std::memcpy(tag, f01, 16u);
        aesenc_scalar_128(tag, kWitnessRk[1]);
        xor128_bytes(tag, f23);
        aesenc_scalar_128(tag, kWitnessRk[2]);
        for (unsigned k = 0u; k < 16u; ++k) {
            out_tags[i].bytes[k] = static_cast<uint8_t>(tag[k] ^ f01[k] ^ f23[k]);
        }
    }
}

namespace cheetah_internal::scrub {

bool witness_isa_is_available(WitnessIsa isa) noexcept {
    switch (isa) {
        case WitnessIsa::Scalar:
            return true;
        case WitnessIsa::Aesni:
#if defined(CHEETAH_HAS_X86_AESNI) && (defined(__x86_64__) || defined(_M_X64))
            return cheetah_internal::x86_has_aesni();
#else
            return false;
#endif
        case WitnessIsa::Vaes:
#if defined(CHEETAH_HAS_X86_VAES) && (defined(__x86_64__) || defined(_M_X64))
            return cheetah_internal::x86_has_vaes();
#else
            return false;
#endif
        case WitnessIsa::Arm64Aes:
#if defined(CHEETAH_HAS_ARM64_AES) && (defined(__aarch64__) || defined(_M_ARM64))
            return cheetah_internal::arm64_has_aes();
#else
            return false;
#endif
    }
    return false;
}

WitnessIsa detect_best_witness_isa(CheetahCpuIsa plan_isa) noexcept {
    if (plan_isa == CHEETAH_ISA_SCALAR || plan_isa == CHEETAH_ISA_WASM_SIMD128) {
        return WitnessIsa::Scalar;
    }
#if defined(CHEETAH_HAS_X86_VAES) && (defined(__x86_64__) || defined(_M_X64))
    const bool allow_vaes = (plan_isa == CHEETAH_ISA_AUTO ||
                             plan_isa == CHEETAH_ISA_AVX512 ||
                             plan_isa == CHEETAH_ISA_AVX512_GFNI);
    if (allow_vaes && cheetah_internal::x86_has_vaes()) {
        return WitnessIsa::Vaes;
    }
#endif
#if defined(CHEETAH_HAS_X86_AESNI) && (defined(__x86_64__) || defined(_M_X64))
    const bool allow_aesni = (plan_isa == CHEETAH_ISA_AUTO ||
                              plan_isa == CHEETAH_ISA_SSSE3 ||
                              plan_isa == CHEETAH_ISA_AVX2 ||
                              plan_isa == CHEETAH_ISA_AVX2_GFNI ||
                              plan_isa == CHEETAH_ISA_AVX512 ||
                              plan_isa == CHEETAH_ISA_AVX512_GFNI);
    if (allow_aesni && cheetah_internal::x86_has_aesni()) {
        return WitnessIsa::Aesni;
    }
#endif
#if defined(CHEETAH_HAS_ARM64_AES) && (defined(__aarch64__) || defined(_M_ARM64))
    const bool allow_arm_aes = (plan_isa == CHEETAH_ISA_AUTO ||
                                plan_isa == CHEETAH_ISA_NEON ||
                                plan_isa == CHEETAH_ISA_NEON_SHA3 ||
                                plan_isa == CHEETAH_ISA_SVE2);
    if (allow_arm_aes && cheetah_internal::arm64_has_aes()) {
        return WitnessIsa::Arm64Aes;
    }
#endif
    return WitnessIsa::Scalar;
}

static inline void dispatch_witness_blocks_raw(WitnessIsa isa,
                                               uint64_t stripe_id,
                                               uint32_t shard_idx,
                                               const uint8_t* data_base,
                                               size_t block_lo,
                                               size_t block_count,
                                               size_t block_bytes,
                                               CheetahWitness128* out_tags) noexcept {
    if (block_count == 0u) return;
    switch (isa) {
#if defined(CHEETAH_HAS_X86_VAES) && (defined(__x86_64__) || defined(_M_X64))
        case WitnessIsa::Vaes:
            cheetah_scrub_witness_blocks_vaes(
                stripe_id, shard_idx, data_base, block_lo, block_count, block_bytes, out_tags);
            return;
#endif
#if defined(CHEETAH_HAS_X86_AESNI) && (defined(__x86_64__) || defined(_M_X64))
        case WitnessIsa::Aesni:
            cheetah_scrub_witness_blocks_aesni(
                stripe_id, shard_idx, data_base, block_lo, block_count, block_bytes, out_tags);
            return;
#endif
#if defined(CHEETAH_HAS_ARM64_AES) && (defined(__aarch64__) || defined(_M_ARM64))
        case WitnessIsa::Arm64Aes:
            cheetah_scrub_witness_blocks_arm64_aes(
                stripe_id, shard_idx, data_base, block_lo, block_count, block_bytes, out_tags);
            return;
#endif
        default:
            cheetah_scrub_witness_blocks_scalar(
                stripe_id, shard_idx, data_base, block_lo, block_count, block_bytes, out_tags);
            return;
    }
}

void compute_witness_blocks_for_isa(WitnessIsa isa,
                                    uint64_t stripe_id,
                                    uint32_t shard_idx,
                                    const uint8_t* shard_base,
                                    size_t block_lo,
                                    size_t block_count,
                                    size_t block_bytes,
                                    CheetahWitness128* out_tags) noexcept {
    if (block_count == 0u) return;
    dispatch_witness_blocks_raw(
        isa, stripe_id, shard_idx, shard_base + block_lo * block_bytes,
        block_lo, block_count, block_bytes, out_tags);
}

void compute_witness_single_block_for_isa(WitnessIsa isa,
                                          uint64_t stripe_id,
                                          uint32_t shard_idx,
                                          const uint8_t* single_block_ptr,
                                          size_t block_idx,
                                          size_t block_bytes,
                                          CheetahWitness128* out_tag) noexcept {
    dispatch_witness_blocks_raw(
        isa, stripe_id, shard_idx, single_block_ptr, block_idx, 1u, block_bytes, out_tag);
}

}  // namespace cheetah_internal::scrub

extern "C" {

CHEETAH_EXPORT CheetahResult cheetah_plan_scrub_scratch_bytes(const CheetahPlan* plan,
                                                              size_t shard_bytes,
                                                              size_t block_bytes,
                                                              uint32_t scrub_flags,
                                                              size_t* out_bytes) {
    if (!out_bytes) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    *out_bytes = 0u;
    if (!plan || (scrub_flags & ~kKnownScrubFlags) != 0u) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    PlanScrubView pv{};
    if (!scrub_inspect_plan(plan, pv)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (pv.R == 0u || !pv.codec || !pv.verify_supported) {
        return CHEETAH_UNSUPPORTED;
    }
    size_t blk = 0u, num_blocks = 0u;
    const CheetahResult sz_rc =
        normalize_and_validate_block_sizes(pv, shard_bytes, block_bytes, blk, num_blocks);
    if (sz_rc != CHEETAH_SUCCESS) {
        return sz_rc;
    }
    ScrubWorkspaceLayout L{};
    if (!compute_scrub_workspace_layout(pv, blk, num_blocks, scrub_flags, L)) {
        return CHEETAH_INVALID_SIZE;
    }
    *out_bytes = L.total_bytes;
    return CHEETAH_SUCCESS;
}

CHEETAH_EXPORT CheetahResult cheetah_plan_witness_generate(const CheetahPlan* plan,
                                                           uint64_t stripe_id,
                                                           size_t shard_bytes,
                                                           size_t block_bytes,
                                                           const void* const* shards,
                                                           CheetahWitness128* out_tags,
                                                           void* workspace,
                                                           size_t workspace_bytes) {
    if (!plan || !shards || !out_tags) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (!workspace && workspace_bytes > 0u) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (workspace && !is_aligned64(workspace)) {
        return CHEETAH_BAD_ALIGNMENT;
    }
    if (workspace && !span_valid(workspace, workspace_bytes)) {
        return CHEETAH_INVALID_ARGUMENT;
    }

    PlanScrubView pv{};
    if (!scrub_inspect_plan(plan, pv)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (pv.R == 0u || !pv.codec || !pv.verify_supported) {
        return CHEETAH_UNSUPPORTED;
    }
    size_t blk = 0u, num_blocks = 0u;
    const CheetahResult sz_rc =
        normalize_and_validate_block_sizes(pv, shard_bytes, block_bytes, blk, num_blocks);
    if (sz_rc != CHEETAH_SUCCESS) {
        return sz_rc;
    }

    ByteSpan shards_tbl_span{};
    if (!ptr_array_span(shards, pv.N, shards_tbl_span)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    size_t total_tags = 0u, tags_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(pv.N), num_blocks, total_tags) ||
        !checked_mul_sz(total_tags, sizeof(CheetahWitness128), tags_bytes) ||
        !span_valid(out_tags, tags_bytes)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const ByteSpan tags_span = make_span(out_tags, tags_bytes);
    const bool has_ws = (workspace != nullptr && workspace_bytes > 0u);
    const ByteSpan ws_span = has_ws ? make_span(workspace, workspace_bytes) : ByteSpan{};

    if (scrub_plan_overlaps(plan, tags_span) ||
        scrub_plan_overlaps(plan, shards_tbl_span) ||
        spans_overlap(tags_span, shards_tbl_span) ||
        (has_ws && (scrub_plan_overlaps(plan, ws_span) ||
                    spans_overlap(tags_span, ws_span) ||
                    spans_overlap(shards_tbl_span, ws_span)))) {
        return CHEETAH_INVALID_ARGUMENT;
    }

    const size_t align = pv.codec->min_shard_alignment();
    for (uint32_t j = 0u; j < pv.N; ++j) {
        const void* p = shards[j];
        if (!p || !span_valid(p, shard_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (!is_aligned_to(p, align)) {
            return CHEETAH_BAD_ALIGNMENT;
        }
        const ByteSpan sp = make_span(p, shard_bytes);
        if (spans_overlap(sp, tags_span) || (has_ws && spans_overlap(sp, ws_span))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }

    const WitnessIsa wisa = cheetah_internal::scrub::detect_best_witness_isa(pv.resolved_isa);
    struct GenCtx {
        WitnessIsa isa;
        uint64_t stripe_id;
        uint32_t N;
        size_t num_blocks;
        size_t block_bytes;
        const void* const* shards;
        CheetahWitness128* out_tags;
    } ctx{wisa, stripe_id, pv.N, num_blocks, blk, shards, out_tags};

    const uint32_t max_w = static_cast<uint32_t>(
        std::min<size_t>(std::max<size_t>(1u, pv.num_threads), num_blocks));
    auto gen_chunk = [&ctx](uint32_t, size_t lo, size_t hi) noexcept {
        if (lo >= hi) return;
        const size_t cnt = hi - lo;
        for (uint32_t j = 0u; j < ctx.N; ++j) {
            cheetah_internal::scrub::compute_witness_blocks_for_isa(
                ctx.isa, ctx.stripe_id, j,
                static_cast<const uint8_t*>(ctx.shards[j]),
                lo, cnt, ctx.block_bytes,
                ctx.out_tags + static_cast<size_t>(j) * ctx.num_blocks + lo);
        }
    };
    ScrubPoolLease lease(plan);
    if (lease.ptr && max_w > 1u && num_blocks > 1u) {
        if (!lease.ptr->dispatch_subset_chunks(num_blocks, max_w, gen_chunk)) {
            return CHEETAH_INTERNAL_ERROR;
        }
        return CHEETAH_SUCCESS;
    }
    gen_chunk(0u, 0u, num_blocks);
    return CHEETAH_SUCCESS;
}

CHEETAH_EXPORT CheetahResult cheetah_plan_scrub_extents(const CheetahPlan* plan,
                                                        uint64_t stripe_id,
                                                        size_t shard_bytes,
                                                        size_t block_bytes,
                                                        void* const* shards_inout,
                                                        CheetahWitness128* tags_inout,
                                                        uint32_t scrub_flags,
                                                        CheetahScrubReport* out_report,
                                                        void* workspace,
                                                        size_t workspace_bytes) {
    if (!plan || !shards_inout || (scrub_flags & ~kKnownScrubFlags) != 0u) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (!workspace && workspace_bytes > 0u) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (workspace && !is_aligned64(workspace)) {
        return CHEETAH_BAD_ALIGNMENT;
    }
    if (workspace && !span_valid(workspace, workspace_bytes)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (out_report && !span_valid(out_report, sizeof(CheetahScrubReport))) {
        return CHEETAH_INVALID_ARGUMENT;
    }

    PlanScrubView pv{};
    if (!scrub_inspect_plan(plan, pv)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    if (pv.R == 0u || !pv.codec || !pv.verify_supported) {
        return CHEETAH_UNSUPPORTED;
    }

    size_t blk = 0u, num_blocks = 0u;
    const CheetahResult sz_rc =
        normalize_and_validate_block_sizes(pv, shard_bytes, block_bytes, blk, num_blocks);
    if (sz_rc != CHEETAH_SUCCESS) {
        return sz_rc;
    }

    ScrubWorkspaceLayout L{};
    if (!compute_scrub_workspace_layout(pv, blk, num_blocks, scrub_flags, L)) {
        return CHEETAH_INVALID_SIZE;
    }
    if (!tags_inout && !L.locate_supported) {
        return CHEETAH_UNSUPPORTED;
    }
    if (!workspace || workspace_bytes < L.total_bytes) {
        return workspace ? CHEETAH_WORKSPACE_TOO_SMALL : CHEETAH_INVALID_ARGUMENT;
    }

    ByteSpan shards_tbl_span{};
    if (!ptr_array_span(shards_inout, pv.N, shards_tbl_span)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    ByteSpan tags_span{};
    if (tags_inout) {
        size_t total_tags = 0u, tags_bytes = 0u;
        if (!checked_mul_sz(static_cast<size_t>(pv.N), num_blocks, total_tags) ||
            !checked_mul_sz(total_tags, sizeof(CheetahWitness128), tags_bytes) ||
            !span_valid(tags_inout, tags_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        tags_span = make_span(tags_inout, tags_bytes);
    }
    const ByteSpan ws_span = make_span(workspace, workspace_bytes);
    const ByteSpan rep_span = out_report ? make_span(out_report, sizeof(CheetahScrubReport)) : ByteSpan{};

    if (scrub_plan_overlaps(plan, ws_span) ||
        scrub_plan_overlaps(plan, shards_tbl_span) ||
        scrub_plan_overlaps(plan, tags_span) ||
        scrub_plan_overlaps(plan, rep_span) ||
        spans_overlap(ws_span, shards_tbl_span) ||
        spans_overlap(ws_span, tags_span) ||
        spans_overlap(ws_span, rep_span) ||
        spans_overlap(shards_tbl_span, tags_span) ||
        spans_overlap(shards_tbl_span, rep_span) ||
        spans_overlap(tags_span, rep_span)) {
        return CHEETAH_INVALID_ARGUMENT;
    }

    uint8_t* ws_bytes = static_cast<uint8_t*>(workspace);
    uintptr_t* uptr_arr = reinterpret_cast<uintptr_t*>(ws_bytes + L.off_uptr_scratch);
    const size_t align = pv.codec->min_shard_alignment();
    for (uint32_t j = 0u; j < pv.N; ++j) {
        void* p = shards_inout[j];
        if (!p || !span_valid(p, shard_bytes)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (!is_aligned_to(p, align)) {
            return CHEETAH_BAD_ALIGNMENT;
        }
        const ByteSpan sp = make_span(p, shard_bytes);
        if (scrub_plan_overlaps(plan, sp) ||
            spans_overlap(sp, ws_span) ||
            spans_overlap(sp, shards_tbl_span) ||
            spans_overlap(sp, tags_span) ||
            spans_overlap(sp, rep_span)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        uptr_arr[j] = sp.lo;
    }
    /* Exact O(N log N) zero-alloc pairwise-disjoint check across all N shards. */
    heapsort_uptr(uptr_arr, pv.N);
    for (uint32_t j = 1u; j < pv.N; ++j) {
        if ((uptr_arr[j] - uptr_arr[j - 1u]) < shard_bytes) {
            return CHEETAH_INVALID_ARGUMENT;
        }
    }

    /* All inputs validated: initialize global suspect array and block state in caller workspace. */
    auto* suspect_atoms = reinterpret_cast<std::atomic<uint8_t>*>(ws_bytes + L.off_global_suspect);
    for (uint32_t j = 0u; j < pv.N; ++j) {
        suspect_atoms[j].store(uint8_t{0u}, std::memory_order_relaxed);
    }
    uint8_t* block_state = ws_bytes + L.off_block_state;
    auto* block_dirty    = reinterpret_cast<BlockDirtyRecord*>(ws_bytes + L.off_block_dirty);
    size_t* dirty_lbas   = reinterpret_cast<size_t*>(ws_bytes + L.off_dirty_lbas);

    size_t out_clean = 0u, out_healed = 0u, out_tags = 0u, out_uncorr = 0u;
    uint64_t out_rewritten = 0u;

    const bool verify_only   = (scrub_flags & CHEETAH_SCRUB_VERIFY_ONLY) != 0u;
    const bool data_only     = (scrub_flags & CHEETAH_SCRUB_DATA_ONLY) != 0u;
    const bool allow_r_promo = (scrub_flags & CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION) != 0u;
    const WitnessIsa wisa    = cheetah_internal::scrub::detect_best_witness_isa(pv.resolved_isa);

    /* Helper: verify a contiguous clean sub-block span [span_lo, span_hi) in ONE SIMD/MT call
       whenever workspace covers `(span_hi - span_lo) * blk`, falling back cleanly if dirty. */
    auto try_verify_span = [&](size_t span_lo,
                               size_t span_hi,
                               const void** ptrs_scratch,
                               uint8_t* op_ws_ptr,
                               cheetah_core::PinnedThreadPool* pool_ptr,
                               bool& out_called,
                               bool& out_valid) noexcept -> CheetahResult {
        out_called = false;
        out_valid  = false;
        const size_t cnt = span_hi - span_lo;
        const size_t span_bytes = cnt * blk;
        size_t req_vws = L.verify_ws_bytes;
        if (cnt > 1u) {
            if (!cheetah_core::shard_ec::layout_verify_workspace(
                    pv.codec, pv.K, pv.R, span_bytes, req_vws) ||
                req_vws > L.max_op_ws_bytes) {
                return CHEETAH_SUCCESS;
            }
        }
        const size_t byte_off = span_lo * blk;
        for (uint32_t j = 0u; j < pv.N; ++j) {
            ptrs_scratch[j] = static_cast<const uint8_t*>(shards_inout[j]) + byte_off;
        }
        uint8_t valid = 0u;
        cheetah_core::PinnedThreadPool* eff_pool = (span_bytes >= 32768u) ? pool_ptr : nullptr;
        const CheetahResult vrc = cheetah_core::shard_ec::execute_plan_verify(
            pv.codec, pv.K, pv.R, pv.resolved_engine, pv.resolved_isa,
            span_bytes, ptrs_scratch, ptrs_scratch + pv.K, &valid, op_ws_ptr, req_vws, eff_pool);
        if (vrc != CHEETAH_SUCCESS) {
            return CHEETAH_INTERNAL_ERROR;
        }
        out_called = true;
        out_valid  = (valid != 0u);
        return CHEETAH_SUCCESS;
    };

    if (tags_inout != nullptr) {
        /* ====================================================================
         * MODE A: 128-Bit Sub-Block Witness Mode (Heals up to e_data + e_tag <= R)
         *   Step A1: Multi-core leaf witness tag scan across [0, num_blocks), caching exact
         *            per-LBA culprit bitmasks/lists (`0` redundant witness re-hashes in Step A2).
         *   Step A2: Contiguous-span multi-core parity verification across clean LBA runs +
         *            parallel multi-core verified sub-block erasure healing across dirty LBAs.
         * ==================================================================== */
        struct ModeAScanCtx {
            WitnessIsa wisa;
            uint64_t stripe_id;
            uint32_t N;
            size_t num_blocks;
            size_t block_bytes;
            void* const* shards;
            const CheetahWitness128* tags;
            std::atomic<uint8_t>* suspect_atoms;
            uint8_t* block_state;
            BlockDirtyRecord* block_dirty;
        } actx{wisa, stripe_id, pv.N, num_blocks, blk, shards_inout, tags_inout,
               suspect_atoms, block_state, block_dirty};

        auto mode_a_witness_scan = [&actx](uint32_t, size_t lo, size_t hi) noexcept {
            if (lo >= hi) return;
            const size_t slice_cnt = hi - lo;
            std::memset(actx.block_state + lo, 0, slice_cnt);
            std::memset(actx.block_dirty + lo, 0, slice_cnt * sizeof(BlockDirtyRecord));

            CheetahWitness128 batch[4];
            const bool use_bitmask = (actx.N <= 256u);
            for (uint32_t j = 0u; j < actx.N; ++j) {
                const uint8_t* sbase = static_cast<const uint8_t*>(actx.shards[j]);
                const CheetahWitness128* tbase = actx.tags + static_cast<size_t>(j) * actx.num_blocks;
                bool shard_bad = false;
                size_t b = lo;
                while (b < hi) {
                    const size_t rem = hi - b;
                    const size_t cnt = (rem < 4u) ? rem : 4u;
                    cheetah_internal::scrub::compute_witness_blocks_for_isa(
                        actx.wisa, actx.stripe_id, j, sbase, b, cnt, actx.block_bytes, batch);
                    for (size_t k = 0u; k < cnt; ++k) {
                        if (std::memcmp(batch[k].bytes, tbase[b + k].bytes, 16u) != 0) {
                            const size_t bi = b + k;
                            actx.block_state[bi] = uint8_t{1u};
                            shard_bad = true;
                            if (use_bitmask) {
                                actx.block_dirty[bi].words[j >> 6u] |= (uint64_t{1u} << (j & 63u));
                            } else {
                                auto* u32 = reinterpret_cast<uint32_t*>(actx.block_dirty[bi].words);
                                const uint32_t c = u32[0];
                                if (c < 7u) {
                                    u32[1u + c] = j;
                                }
                                u32[0] = c + 1u;
                            }
                        }
                    }
                    b += cnt;
                }
                if (shard_bad) {
                    actx.suspect_atoms[j].store(uint8_t{1u}, std::memory_order_relaxed);
                }
            }
        };

        ScrubPoolLease lease_a(plan);
        const bool disp_ok = (lease_a.ptr && L.max_workers > 1u && num_blocks > 1u)
                                 ? lease_a.ptr->dispatch_subset_chunks(num_blocks, L.max_workers, mode_a_witness_scan)
                                 : (mode_a_witness_scan(0u, 0u, num_blocks), true);
        if (!disp_ok) {
            return CHEETAH_INTERNAL_ERROR;
        }

        uint8_t* wbase0 = ws_bytes + L.off_workers_base;
        auto** ptrs0_main = reinterpret_cast<const void**>(wbase0 + L.w_off_ptrs0);
        uint8_t* op_ws_main = wbase0 + L.w_off_codec_ws;
        cheetah_core::PinnedThreadPool* blk_pool = (blk >= 32768u) ? lease_a.ptr : nullptr;

        /* Step A2a: Verify clean contiguous LBA spans in bulk and collect dirty LBA indices. */
        size_t n_dirty = 0u;
        size_t b = 0u;
        while (b < num_blocks) {
            if (block_state[b] != 0u) {
                dirty_lbas[n_dirty++] = b;
                ++b;
                continue;
            }
            size_t run_hi = b + 1u;
            while (run_hi < num_blocks && block_state[run_hi] == 0u) {
                ++run_hi;
            }
            bool called = false, span_valid_ok = false;
            if (try_verify_span(b, run_hi, ptrs0_main, op_ws_main, lease_a.ptr, called, span_valid_ok) !=
                CHEETAH_SUCCESS) {
                return CHEETAH_INTERNAL_ERROR;
            }
            if (called && span_valid_ok) {
                out_clean += (run_hi - b);
                b = run_hi;
                continue;
            }
            /* Witness-consistent torn/lost write inside [b, run_hi): isolate dirty LBAs. */
            for (size_t sb = b; sb < run_hi; ++sb) {
                bool scalled = false, svalid = false;
                if (try_verify_span(sb, sb + 1u, ptrs0_main, op_ws_main, blk_pool, scalled, svalid) !=
                    CHEETAH_SUCCESS) {
                    return CHEETAH_INTERNAL_ERROR;
                }
                if (svalid) ++out_clean;
                else ++out_uncorr;
            }
            b = run_hi;
        }

        /* Step A2b: Parallel verified sub-block erasure healing across dirty LBAs. */
        if (n_dirty > 0u) {
            std::atomic<size_t>   at_healed{0u};
            std::atomic<size_t>   at_tags{0u};
            std::atomic<size_t>   at_uncorr{0u};
            std::atomic<uint64_t> at_rewritten{0u};
            std::atomic<uint8_t>  at_internal_err{0u};

            struct ModeAHealCtx {
                const PlanScrubView* pv;
                const ScrubWorkspaceLayout* L;
                uint8_t* ws_bytes;
                const BlockDirtyRecord* block_dirty;
                const size_t* dirty_lbas;
                void* const* shards_inout;
                CheetahWitness128* tags_inout;
                cheetah_core::PinnedThreadPool* blk_pool;
                uint64_t stripe_id;
                size_t num_blocks;
                size_t blk;
                WitnessIsa wisa;
                bool verify_only;
                bool data_only;
                bool allow_r_promo;
                std::atomic<size_t>* at_healed;
                std::atomic<size_t>* at_tags;
                std::atomic<size_t>* at_uncorr;
                std::atomic<uint64_t>* at_rewritten;
                std::atomic<uint8_t>* at_internal_err;
            } hctx{&pv, &L, ws_bytes, block_dirty, dirty_lbas, shards_inout, tags_inout,
                   blk_pool, stripe_id, num_blocks, blk, wisa, verify_only, data_only,
                   allow_r_promo, &at_healed, &at_tags, &at_uncorr, &at_rewritten, &at_internal_err};

            auto mode_a_heal_chunk = [&hctx](uint32_t tid, size_t d_lo, size_t d_hi) noexcept {
                if (d_lo >= d_hi) return;
                const PlanScrubView& hpv = *hctx.pv;
                const ScrubWorkspaceLayout& hL = *hctx.L;
                uint8_t* wf      = hctx.ws_bytes + hL.off_workers_base +
                                   static_cast<size_t>(tid) * hL.worker_stride;
                auto** ptrs0     = reinterpret_cast<const void**>(wf + hL.w_off_ptrs0);
                auto** dec_ptrs  = reinterpret_cast<uint8_t**>(wf + hL.w_off_ptrs1);
                uint8_t* mask    = wf + hL.w_off_mask;
                uint32_t* bad_js = reinterpret_cast<uint32_t*>(wf + hL.w_off_err_idx);
                uint8_t* tmp_blk = wf + hL.w_off_temp_blocks;
                uint8_t* op_ws   = wf + hL.w_off_codec_ws;

                const size_t blk_sz = hctx.blk;
                const size_t nblk   = hctx.num_blocks;
                const bool use_bm   = (hpv.N <= 256u);

                size_t loc_healed = 0u, loc_tags = 0u, loc_uncorr = 0u;
                uint64_t loc_rewritten = 0u;

                for (size_t di = d_lo; di < d_hi; ++di) {
                    const size_t lb = hctx.dirty_lbas[di];
                    const size_t byte_off = lb * blk_sz;
                    const BlockDirtyRecord& rec = hctx.block_dirty[lb];

                    uint32_t n_bad = 0u;
                    if (use_bm) {
                        const uint64_t w0 = rec.words[0];
                        const uint64_t w1 = rec.words[1];
                        const uint64_t w2 = rec.words[2];
                        const uint64_t w3 = rec.words[3];
                        n_bad = swar_popcount64(w0) + swar_popcount64(w1) +
                                swar_popcount64(w2) + swar_popcount64(w3);
                        if (n_bad == 0u || n_bad > hpv.R) {
                            ++loc_uncorr;
                            continue;
                        }
                        std::memset(mask, 0, hpv.N);
                        uint32_t idx = 0u;
                        for (uint32_t wi = 0u; wi < 4u; ++wi) {
                            uint64_t w = rec.words[wi];
                            const uint32_t base_j = wi << 6u;
                            while (w != 0u) {
                                const uint32_t bit = swar_ctz64(w);
                                const uint32_t j = base_j + bit;
                                mask[j] = uint8_t{1u};
                                bad_js[idx++] = j;
                                w &= (w - 1u);
                            }
                        }
                    } else {
                        const auto* u32 = reinterpret_cast<const uint32_t*>(rec.words);
                        n_bad = u32[0];
                        if (n_bad == 0u || n_bad > hpv.R) {
                            ++loc_uncorr;
                            continue;
                        }
                        std::memset(mask, 0, hpv.N);
                        if (n_bad <= 7u) {
                            for (uint32_t k = 0u; k < n_bad; ++k) {
                                const uint32_t j = u32[1u + k];
                                bad_js[k] = j;
                                mask[j] = uint8_t{1u};
                            }
                        } else {
                            /* Wide-stripe N > 256 with 8 <= n_bad <= R: rescan LBA `lb`. */
                            uint32_t idx = 0u;
                            bool over = false;
                            for (uint32_t j = 0u; j < hpv.N; ++j) {
                                CheetahWitness128 actual{};
                                cheetah_internal::scrub::compute_witness_blocks_for_isa(
                                    hctx.wisa, hctx.stripe_id, j,
                                    static_cast<const uint8_t*>(hctx.shards_inout[j]),
                                    lb, 1u, blk_sz, &actual);
                                const CheetahWitness128& stored =
                                    hctx.tags_inout[static_cast<size_t>(j) * nblk + lb];
                                if (std::memcmp(actual.bytes, stored.bytes, 16u) != 0) {
                                    if (idx < hpv.R) {
                                        mask[j] = uint8_t{1u};
                                        bad_js[idx++] = j;
                                    } else {
                                        over = true;
                                        break;
                                    }
                                }
                            }
                            if (over || idx == 0u) {
                                ++loc_uncorr;
                                continue;
                            }
                            n_bad = idx;
                        }
                    }

                    for (uint32_t j = 0u; j < hpv.N; ++j) {
                        ptrs0[j] = static_cast<const uint8_t*>(hctx.shards_inout[j]) + byte_off;
                    }

                    uint8_t valid = 0u;
                    const CheetahResult vrc = cheetah_core::shard_ec::execute_plan_verify(
                        hpv.codec, hpv.K, hpv.R, hpv.resolved_engine, hpv.resolved_isa,
                        blk_sz, ptrs0, ptrs0 + hpv.K, &valid, op_ws, hL.verify_ws_bytes, hctx.blk_pool);
                    if (vrc != CHEETAH_SUCCESS) {
                        hctx.at_internal_err->store(uint8_t{1u}, std::memory_order_relaxed);
                        return;
                    }

                    if (valid != 0u) {
                        /* Theorem 9.2: Pure witness-tag rot (`0 B` shard data rewrite!). */
                        for (uint32_t k = 0u; k < n_bad; ++k) {
                            const uint32_t j = bad_js[k];
                            if (hctx.data_only && j >= hpv.K) continue;
                            ++loc_tags;
                            if (!hctx.verify_only) {
                                cheetah_internal::scrub::compute_witness_blocks_for_isa(
                                    hctx.wisa, hctx.stripe_id, j,
                                    static_cast<const uint8_t*>(hctx.shards_inout[j]),
                                    lb, 1u, blk_sz,
                                    &hctx.tags_inout[static_cast<size_t>(j) * nblk + lb]);
                                loc_rewritten += sizeof(CheetahWitness128);
                            }
                        }
                        continue;
                    }

                    uint32_t slot_idx = 0u;
                    for (uint32_t j = 0u; j < hpv.N; ++j) {
                        if (mask[j] != 0u) {
                            dec_ptrs[j] = tmp_blk + static_cast<size_t>(slot_idx++) * blk_sz;
                        } else {
                            dec_ptrs[j] = static_cast<uint8_t*>(hctx.shards_inout[j]) + byte_off;
                        }
                    }

                    /* Always stage all erased slots (`RecoverAllErased`) so post-decode parity
                       verification inspects every parity equation even under `DATA_ONLY`. */
                    const CodecStatus dst = scrub_decode_block(
                        hpv.codec, dec_ptrs, mask, blk_sz, op_ws, hL.decode_ws_bytes, hctx.blk_pool);
                    if (dst != CodecStatus::Ok) {
                        ++loc_uncorr;
                        continue;
                    }

                    if (n_bad < hpv.R) {
                        /* CH-BUG-01: Verify against the `R - n_bad >= 1` spare MDS parity equations
                           before committing a single shard or witness-tag write! */
                        uint8_t post_valid = 0u;
                        const CheetahResult pv_rc = cheetah_core::shard_ec::execute_plan_verify(
                            hpv.codec, hpv.K, hpv.R, hpv.resolved_engine, hpv.resolved_isa,
                            blk_sz,
                            reinterpret_cast<const void* const*>(dec_ptrs),
                            reinterpret_cast<const void* const*>(dec_ptrs + hpv.K),
                            &post_valid, op_ws, hL.verify_ws_bytes, hctx.blk_pool);
                        if (pv_rc != CHEETAH_SUCCESS || post_valid == 0u) {
                            ++loc_uncorr;
                            continue;
                        }
                    } else if (!hctx.allow_r_promo) {
                        /* CH-BUG-01 + CH-ALG-02: At `n_bad == R` (`0` spare parity equations),
                           under Theorem 9.1 (`|E_data| + |E_tag| <= R`), `E_data` and `E_tag` are
                           disjoint, so every flagged shard `j` must authenticate via either intact
                           data (`orig_sub == rec_sub`) or its intact 128-bit stored witness tag
                           (`witness(rec_sub) == stored_tag`). */
                        bool auth_ok = true;
                        for (uint32_t k = 0u; k < n_bad; ++k) {
                            const uint32_t j = bad_js[k];
                            const uint8_t* orig_sub =
                                static_cast<const uint8_t*>(hctx.shards_inout[j]) + byte_off;
                            const uint8_t* rec_sub = tmp_blk + static_cast<size_t>(k) * blk_sz;
                            if (std::memcmp(orig_sub, rec_sub, blk_sz) != 0) {
                                CheetahWitness128 cand_tag{};
                                cheetah_internal::scrub::compute_witness_single_block_for_isa(
                                    hctx.wisa, hctx.stripe_id, j, rec_sub, lb, blk_sz, &cand_tag);
                                const CheetahWitness128& stored_tag =
                                    hctx.tags_inout[static_cast<size_t>(j) * nblk + lb];
                                if (std::memcmp(cand_tag.bytes, stored_tag.bytes, 16u) != 0) {
                                    auth_ok = false;
                                    break;
                                }
                            }
                        }
                        if (!auth_ok) {
                            ++loc_uncorr;
                            continue;
                        }
                    }

                    /* Verified / authenticated recovery: rewrite only differing data sectors and
                       only witness tags that actually differ from `witness(rec_sub)` (CH-BUG-09). */
                    bool any_data_diff = false;
                    for (uint32_t k = 0u; k < n_bad; ++k) {
                        const uint32_t j = bad_js[k];
                        if (hctx.data_only && j >= hpv.K) continue;
                        uint8_t* orig_sub = static_cast<uint8_t*>(hctx.shards_inout[j]) + byte_off;
                        const uint8_t* rec_sub = tmp_blk + static_cast<size_t>(k) * blk_sz;
                        if (std::memcmp(orig_sub, rec_sub, blk_sz) != 0) {
                            any_data_diff = true;
                            if (!hctx.verify_only) {
                                std::memcpy(orig_sub, rec_sub, blk_sz);
                                loc_rewritten += blk_sz;
                            }
                        }
                        CheetahWitness128 new_tag{};
                        cheetah_internal::scrub::compute_witness_single_block_for_isa(
                            hctx.wisa, hctx.stripe_id, j, rec_sub, lb, blk_sz, &new_tag);
                        CheetahWitness128& stored_tag =
                            hctx.tags_inout[static_cast<size_t>(j) * nblk + lb];
                        if (std::memcmp(new_tag.bytes, stored_tag.bytes, 16u) != 0) {
                            ++loc_tags;
                            if (!hctx.verify_only) {
                                stored_tag = new_tag;
                                loc_rewritten += sizeof(CheetahWitness128);
                            }
                        }
                    }
                    if (any_data_diff) {
                        ++loc_healed;
                    }
                }

                if (loc_healed)    hctx.at_healed->fetch_add(loc_healed, std::memory_order_relaxed);
                if (loc_tags)      hctx.at_tags->fetch_add(loc_tags, std::memory_order_relaxed);
                if (loc_uncorr)    hctx.at_uncorr->fetch_add(loc_uncorr, std::memory_order_relaxed);
                if (loc_rewritten) hctx.at_rewritten->fetch_add(loc_rewritten, std::memory_order_relaxed);
            };

            const uint32_t eff_heal_w = static_cast<uint32_t>(
                std::min<size_t>(static_cast<size_t>(L.heal_workers), n_dirty));
            const bool heal_disp_ok =
                (lease_a.ptr && eff_heal_w > 1u)
                    ? lease_a.ptr->dispatch_subset_chunks(n_dirty, eff_heal_w, mode_a_heal_chunk)
                    : (mode_a_heal_chunk(0u, 0u, n_dirty), true);
            if (!heal_disp_ok || at_internal_err.load(std::memory_order_relaxed) != 0u) {
                return CHEETAH_INTERNAL_ERROR;
            }

            out_healed    += at_healed.load(std::memory_order_relaxed);
            out_tags      += at_tags.load(std::memory_order_relaxed);
            out_uncorr    += at_uncorr.load(std::memory_order_relaxed);
            out_rewritten += at_rewritten.load(std::memory_order_relaxed);
        }
    } else {
        /* ====================================================================
         * MODE B: 0.000%-Tag Sub-LBA Cauchy-Schwarz / BDD + Cross-LBA Promotion
         *   Step B0: Stack-bounded iterative binary-halving span verification marks dirty LBAs
         *            in O(1 + e * log2(num_blocks)) SIMD/MT calls (0 recursion!).
         *   Step B1: Sub-LBA locate/heal on dirty LBAs (<= floor(R/2)).
         *   Step B2: Cross-LBA Suspect-to-Erasure Promotion on multi-hit LBAs (`1 <= s <= R - 1`
         *            parity-verified by default; `s <= R` under `ALLOW_UNVERIFIED_R_PROMOTION`).
         * ==================================================================== */
        std::memset(block_state, 0, num_blocks);
        ScrubPoolLease lease_b(plan);
        uint8_t* wbase    = ws_bytes + L.off_workers_base;
        auto** ptrs0      = reinterpret_cast<void**>(wbase + L.w_off_ptrs0);
        auto** cptrs0     = reinterpret_cast<const void**>(wbase + L.w_off_ptrs0);
        auto** dec_ptrs   = reinterpret_cast<uint8_t**>(wbase + L.w_off_ptrs1);
        uint8_t* mask     = wbase + L.w_off_mask;
        uint32_t* err_ix  = reinterpret_cast<uint32_t*>(wbase + L.w_off_err_idx);
        uint8_t* tmp_blk  = wbase + L.w_off_temp_blocks;
        uint8_t* op_ws    = wbase + L.w_off_codec_ws;
        cheetah_core::PinnedThreadPool* blk_pool = (blk >= 32768u) ? lease_b.ptr : nullptr;

        struct SpanRange { size_t lo; size_t hi; };
        SpanRange stk[64];
        uint32_t sp = 0u;
        stk[sp++] = SpanRange{0u, num_blocks};
        size_t dirty_count = 0u;

        while (sp > 0u) {
            const SpanRange r = stk[--sp];
            const size_t cnt = r.hi - r.lo;
            if (cnt == 0u) continue;
            bool called = false, v_ok = false;
            if (try_verify_span(r.lo, r.hi, cptrs0, op_ws, lease_b.ptr, called, v_ok) !=
                CHEETAH_SUCCESS) {
                return CHEETAH_INTERNAL_ERROR;
            }
            if (called && v_ok) {
                out_clean += cnt;
                continue;
            }
            if (cnt == 1u) {
                block_state[r.lo] = uint8_t{1u};
                ++dirty_count;
                continue;
            }
            if (sp + 2u <= 64u) {
                const size_t mid = r.lo + (cnt >> 1u);
                stk[sp++] = SpanRange{mid, r.hi};
                stk[sp++] = SpanRange{r.lo, mid};
            } else {
                for (size_t sb = r.lo; sb < r.hi; ++sb) {
                    bool sc = false, sv = false;
                    if (try_verify_span(sb, sb + 1u, cptrs0, op_ws, blk_pool, sc, sv) !=
                        CHEETAH_SUCCESS) {
                        return CHEETAH_INTERNAL_ERROR;
                    }
                    if (sv) {
                        ++out_clean;
                    } else {
                        block_state[sb] = uint8_t{1u};
                        ++dirty_count;
                    }
                }
            }
        }

        size_t n_pending = 0u;
        if (dirty_count > 0u) {
            for (size_t b = 0u; b < num_blocks; ++b) {
                if (block_state[b] == 0u) continue;
                const size_t byte_off = b * blk;
                for (uint32_t j = 0u; j < pv.N; ++j) {
                    ptrs0[j] = static_cast<uint8_t*>(shards_inout[j]) + byte_off;
                }

                CheetahErrorReport rep{};
                rep.error_indices = err_ix;
                rep.max_locations = pv.R;
                const CheetahResult lrc = cheetah_core::shard_ec::execute_plan_correct(
                    pv.codec, pv.K, pv.R, pv.resolved_engine, pv.resolved_isa,
                    blk, ptrs0, /*erased=*/nullptr, /*locate_only=*/true, 0u,
                    &rep, op_ws, L.locate_ws_bytes, blk_pool);

                if (lrc == CHEETAH_SUCCESS && rep.num_errors >= 1u &&
                    rep.num_errors <= (pv.R / 2u)) {
                    std::memset(mask, 0, pv.N);
                    for (uint32_t k = 0u; k < rep.num_errors; ++k) {
                        const uint32_t j = err_ix[k];
                        mask[j] = uint8_t{1u};
                        suspect_atoms[j].store(uint8_t{1u}, std::memory_order_relaxed);
                    }
                    uint32_t slot = 0u;
                    for (uint32_t j = 0u; j < pv.N; ++j) {
                        if (mask[j] != 0u) {
                            dec_ptrs[j] = tmp_blk + static_cast<size_t>(slot++) * blk;
                        } else {
                            dec_ptrs[j] = static_cast<uint8_t*>(ptrs0[j]);
                        }
                    }
                    const CodecStatus dst = scrub_decode_block(
                        pv.codec, dec_ptrs, mask, blk, op_ws, L.decode_ws_bytes, blk_pool);
                    if (dst == CodecStatus::Ok) {
                        uint8_t post_valid = 0u;
                        const CheetahResult pv_rc = cheetah_core::shard_ec::execute_plan_verify(
                            pv.codec, pv.K, pv.R, pv.resolved_engine, pv.resolved_isa,
                            blk,
                            reinterpret_cast<const void* const*>(dec_ptrs),
                            reinterpret_cast<const void* const*>(dec_ptrs + pv.K),
                            &post_valid, op_ws, L.verify_ws_bytes, blk_pool);
                        if (pv_rc == CHEETAH_SUCCESS && post_valid != 0u) {
                            bool wrote_any = false;
                            slot = 0u;
                            for (uint32_t j = 0u; j < pv.N; ++j) {
                                if (mask[j] != 0u) {
                                    const uint8_t* rec_sub = tmp_blk + static_cast<size_t>(slot++) * blk;
                                    if (!(data_only && j >= pv.K)) {
                                        wrote_any = true;
                                        if (!verify_only) {
                                            std::memcpy(ptrs0[j], rec_sub, blk);
                                            out_rewritten += blk;
                                        }
                                    }
                                }
                            }
                            block_state[b] = uint8_t{0u};
                            /* CH-BUG-04: Never increment `out_clean` on parity-rotten LBAs skipped
                               under `CHEETAH_SCRUB_DATA_ONLY`! */
                            if (wrote_any) ++out_healed;
                            continue;
                        }
                    }
                }

                block_state[b] = uint8_t{2u};
                ++n_pending;
            }
        }

        if (n_pending > 0u) {
            uint32_t s_tot = 0u;
            for (uint32_t j = 0u; j < pv.N; ++j) {
                const uint8_t sj = suspect_atoms[j].load(std::memory_order_relaxed);
                mask[j] = sj;
                if (sj != 0u) ++s_tot;
            }
            /* CH-BUG-02: Require >= 1 spare parity equation (`s_tot < pv.R`) by default so
               `execute_plan_verify` is never tautological; allow `s_tot == pv.R` only on opt-in. */
            const uint32_t max_promo_s = allow_r_promo ? pv.R : (pv.R - 1u);
            if (s_tot == 0u || s_tot > max_promo_s) {
                out_uncorr += n_pending;
            } else {
                for (size_t b = 0u; b < num_blocks; ++b) {
                    if (block_state[b] != 2u) continue;
                    const size_t byte_off = b * blk;
                    uint32_t slot = 0u;
                    for (uint32_t j = 0u; j < pv.N; ++j) {
                        if (mask[j] != 0u) {
                            dec_ptrs[j] = tmp_blk + static_cast<size_t>(slot++) * blk;
                        } else {
                            dec_ptrs[j] = static_cast<uint8_t*>(shards_inout[j]) + byte_off;
                        }
                    }
                    const CodecStatus dst = scrub_decode_block(
                        pv.codec, dec_ptrs, mask, blk, op_ws, L.decode_ws_bytes, blk_pool);
                    if (dst != CodecStatus::Ok) {
                        ++out_uncorr;
                        continue;
                    }
                    uint8_t post_valid = 0u;
                    const CheetahResult pv_rc = cheetah_core::shard_ec::execute_plan_verify(
                        pv.codec, pv.K, pv.R, pv.resolved_engine, pv.resolved_isa,
                        blk,
                        reinterpret_cast<const void* const*>(dec_ptrs),
                        reinterpret_cast<const void* const*>(dec_ptrs + pv.K),
                        &post_valid, op_ws, L.verify_ws_bytes, blk_pool);
                    if (pv_rc != CHEETAH_SUCCESS || post_valid == 0u) {
                        ++out_uncorr;
                        continue;
                    }
                    bool any_diff = false;
                    slot = 0u;
                    for (uint32_t j = 0u; j < pv.N; ++j) {
                        if (mask[j] != 0u) {
                            const uint8_t* rec_sub = tmp_blk + static_cast<size_t>(slot++) * blk;
                            uint8_t* orig_sub = static_cast<uint8_t*>(shards_inout[j]) + byte_off;
                            if (!(data_only && j >= pv.K) &&
                                std::memcmp(orig_sub, rec_sub, blk) != 0) {
                                any_diff = true;
                                if (!verify_only) {
                                    std::memcpy(orig_sub, rec_sub, blk);
                                    out_rewritten += blk;
                                }
                            }
                        }
                    }
                    if (any_diff) ++out_healed;
                }
            }
        }
    }

    uint64_t culprit_lo = 0u;
    uint32_t culprit_cnt = 0u;
    for (uint32_t j = 0u; j < pv.N; ++j) {
        if (suspect_atoms[j].load(std::memory_order_relaxed) != 0u) {
            ++culprit_cnt;
            if (j < 64u) {
                culprit_lo |= (uint64_t{1u} << j);
            }
        }
    }

    const size_t uncorr_total = out_uncorr;
    if (out_report) {
        std::memset(out_report, 0, sizeof(*out_report));
        out_report->blocks_total          = num_blocks;
        out_report->blocks_verified_clean = out_clean;
        out_report->blocks_healed         = out_healed;
        out_report->tags_regenerated      = out_tags;
        out_report->uncorrectable_blocks  = uncorr_total;
        out_report->bytes_rewritten       = out_rewritten;
        out_report->culprit_shard_mask_lo = culprit_lo;
        out_report->culprit_shard_count   = culprit_cnt;
        out_report->witness_mode          = (tags_inout != nullptr) ? 1u : 0u;
    }

    return (uncorr_total == 0u) ? CHEETAH_SUCCESS : CHEETAH_UNCORRECTABLE;
}

}  // extern "C"
