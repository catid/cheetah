/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Cheetah-RS Sub-Block Silent Bit-Rot Witness & Beyond-floor(R/2) Scrub API (CHEETAH_2.1):
      - Domain-separated 4-lane 128-bit AES-MMO sub-block witness tags (16 B per 4 KiB LBA =
        0.390625% overhead, native NVMe 4096+16 B DIF/metadata sector fit, bit-exact across
        x86-64 AVX-512+VAES, x86-64 AES-NI, ARMv8-A FEAT_AES, and portable C++20 Scalar).
      - Sharp Singleton sub-block witness healing up to e_data + e_tag <= R (2x classical
        floor(R/2) bounded-distance radius) with 0 B data rewrite on tag-only bit-rot, 0 B tag
        rewrite on data-only rot with intact witness tags, and fail-closed post-decode parity /
        128-bit stored-witness authentication before any mutation.
      - Zero-tag (0.000% overhead) Sub-LBA Cauchy-Schwarz / BDD + Cross-LBA Suspect-to-Erasure
        Promotion fastpath when `tags_inout == NULL`.
      - 100% zero hot-path heap allocations (caller-owned 64B-aligned workspace).
*/

#ifndef CHEETAH_SCRUB_H
#define CHEETAH_SCRUB_H

#include "../cheetah.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES ((size_t)4096u)
#define CHEETAH_SCRUB_MIN_BLOCK_BYTES     ((size_t)64u)
#define CHEETAH_SCRUB_MAX_BLOCK_BYTES     ((size_t)1u << (sizeof(size_t) > 4u ? 31u : 30u))

/* Scrub execution flags (`scrub_flags` in `cheetah_plan_scrub_scratch_bytes` / `cheetah_plan_scrub_extents`): */
enum {
    /* Default: heal corrupted data + parity sub-blocks in place and regenerate corrupted witness tags. */
    CHEETAH_SCRUB_DEFAULT                     = 0u,
    /* Read-only scrub audit: detect & report healable / uncorrectable sub-blocks without modifying
       any bytes in `shards_inout` or `tags_inout`. */
    CHEETAH_SCRUB_VERIFY_ONLY                 = (1u << 0u),
    /* Heal corrupted data sub-blocks [0..K-1] (and corrupted data tags when `tags_inout != NULL`)
       only; skip rewriting parity sub-blocks and parity tags on [K..K+R-1]. */
    CHEETAH_SCRUB_DATA_ONLY                   = (1u << 1u),
    /* Opt-in stationary-drive R-erasure promotion without a spare parity check:
       - Mode B (`tags_inout == NULL`): permits Pass-2 Cross-LBA suspect promotion at `|S| == R`
         (where decoding from `K` remaining shards leaves `0` spare parity equations, assuming all
         corruptions on multi-hit LBAs lie within the stationary suspect set `S`). Without this flag,
         Mode B Pass 2 requires `1 <= |S| <= R - 1` (`>= 1` spare parity check).
       - Mode A (`tags_inout != NULL`): permits healing at `n_bad == R` even when a flagged shard
         suffered simultaneous data AND witness-tag corruption (`|E_data| + |E_tag| > R`,
         `|E_data U E_tag| == R`). Without this flag, `n_bad == R` requires every flagged shard to
         be authenticated either by intact data (tag-only rot) or by its intact 128-bit stored
         witness tag matching the reconstructed sub-block. */
    CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION = (1u << 2u)
};

/* 16-byte (128-bit) domain-separated sub-block witness tag.
   Storage layout in `out_tags` / `tags_inout` is shard-major contiguous per drive:
     tag_for(shard_idx, block_idx) == tags[shard_idx * (shard_bytes / block_bytes) + block_idx]
   matching per-drive NVMe metadata extents (`num_blocks * 16 B` per shard). */
typedef struct CheetahWitness128 {
    uint8_t bytes[16];
} CheetahWitness128;

/* Detailed telemetry emitted by `cheetah_plan_scrub_extents` (optional; pass NULL if unneeded).
   Bucket accounting:
     - `blocks_verified_clean` counts strictly sub-blocks with 0 shard errors across [0, N) and
       0 tag errors across [0, N) (never incremented on parity-only or tag-only rot).
     - `blocks_healed` counts sub-blocks where >= 1 in-scope shard sub-block ([0, K) under
       `CHEETAH_SCRUB_DATA_ONLY`, [0, N) otherwise) differed from the verified codeword and was
       healed (or verified healable under `CHEETAH_SCRUB_VERIFY_ONLY`).
     - Pure tag-only rot (`0` shard bytes corrupted, `tags_regenerated > 0`) and parity-only rot
       intentionally skipped under `CHEETAH_SCRUB_DATA_ONLY` leave both `blocks_verified_clean` and
       `blocks_healed` unchanged, so `blocks_verified_clean + blocks_healed + uncorrectable_blocks <= blocks_total`
       (with equality whenever no LBA had pure tag-only rot or `DATA_ONLY`-skipped parity-only rot). */
typedef struct CheetahScrubReport {
    size_t   blocks_total;          /* Total sub-block stripes = shard_bytes / block_bytes */
    size_t   blocks_verified_clean; /* Sub-blocks with 0 shard errors across [0, N) and 0 tag errors */
    size_t   blocks_healed;         /* Sub-blocks with >= 1 in-scope shard byte healed (or healable under VERIFY_ONLY) */
    size_t   tags_regenerated;      /* In-scope witness tags regenerated (or needing regeneration under VERIFY_ONLY) */
    size_t   uncorrectable_blocks;  /* Sub-blocks exceeding radius or failing post-decode verification (0 writes) */
    uint64_t bytes_rewritten;       /* Exact shard + tag bytes dirtied (0 under CHEETAH_SCRUB_VERIFY_ONLY) */
    uint64_t culprit_shard_mask_lo; /* Bitmask of shards j in [0, min(N, 64)) exhibiting data or tag rot */
    uint32_t culprit_shard_count;   /* Exact count of distinct shards in [0, N) exhibiting data or tag rot */
    uint32_t witness_mode;          /* 1 = 128-bit witness mode (`tags_inout != NULL`), 0 = 0%-tag Cross-LBA mode */
} CheetahScrubReport;

#if defined(__cplusplus)
static_assert(sizeof(CheetahWitness128) == 16u, "CheetahWitness128 ABI size must be 16 bytes");
static_assert(sizeof(CheetahScrubReport) ==
                  ((sizeof(size_t) == 8u) ? 64u : ((alignof(uint64_t) == 8u) ? 48u : 44u)),
              "CheetahScrubReport ABI layout mismatch");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(CheetahWitness128) == 16u, "CheetahWitness128 ABI size must be 16 bytes");
_Static_assert(sizeof(CheetahScrubReport) ==
                   ((sizeof(size_t) == 8u) ? 64u : ((_Alignof(uint64_t) == 8u) ? 48u : 44u)),
               "CheetahScrubReport ABI layout mismatch");
#endif

/* Query exact 64B-aligned workspace byte requirement for `cheetah_plan_scrub_extents`.
   - Zeroes `*out_bytes = 0` on any error return when `out_bytes != NULL`.
   - `block_bytes == 0` selects `CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES` (4096 B).
   - `block_bytes` must be a power of two in `[64, CHEETAH_SCRUB_MAX_BLOCK_BYTES]`, divide
     `shard_bytes`, and be a multiple of `cheetah_plan_granularity(plan)`.
   - Returns an upper bound valid for BOTH `tags_inout != NULL` (128-bit witness mode) and
     `tags_inout == NULL` (0%-tag Cross-LBA mode, when the plan engine supports locate). */
CHEETAH_EXPORT CheetahResult cheetah_plan_scrub_scratch_bytes(const CheetahPlan* plan,
                                                              size_t shard_bytes,
                                                              size_t block_bytes,
                                                              uint32_t scrub_flags,
                                                              size_t* out_bytes);

/* Generate 128-bit domain-separated sub-block witness tags across all N = K + R shards.
   - Zero workspace required (`workspace == NULL` and `workspace_bytes == 0` is the recommended
     zero-scratch fastpath; non-NULL `workspace` is validated for 64B alignment and non-overlap).
   - `shards`: required array of N = K + R non-NULL read-only shard pointers (`[0..K-1]` data,
     `[K..K+R-1]` parity), each of `shard_bytes`.
   - `out_tags`: required writable buffer of `N * (shard_bytes / block_bytes)` tags. */
CHEETAH_EXPORT CheetahResult cheetah_plan_witness_generate(const CheetahPlan* plan,
                                                           uint64_t stripe_id,
                                                           size_t shard_bytes,
                                                           size_t block_bytes,
                                                           const void* const* shards,
                                                           CheetahWitness128* out_tags,
                                                           void* workspace,
                                                           size_t workspace_bytes);

/* Scrub and heal silently corrupted shards at sub-block granularity:
   - Mode A (`tags_inout != NULL`, 128-bit witness mode):
     Verifies 128-bit witness tags across all sub-blocks, short-circuits pure tag-only rot with
     `0 B` shard data rewrite via `cheetah_plan_verify`, and promotes up to `R` mismatched shards
     per sub-block (`e_data + e_tag <= R`) to sub-block erasures. Every decoded sub-block is
     verified before any shard or tag mutation (via the `R - n_bad >= 1` spare MDS parity checks
     when `n_bad < R`, and via 128-bit stored-witness / intact-data authentication on all `R`
     flagged slots when `n_bad == R` unless `CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION` is set),
     guaranteeing `0` false writes even under witness-consistent torn/lost writes elsewhere in the
     stripe and `0 B` tag rewrites when stored witness tags on data-corrupted shards are intact.
   - Mode B (`tags_inout == NULL`, 0.000%-metadata tagless mode):
     Pass 1 runs Sub-LBA bounded-distance localization (`e_b <= floor(R / 2)` unknown errors per
     LBA; as with any tagless MDS syndrome decoder, beyond-radius `e_b > floor(R / 2)` corruptions
     on a single LBA that fall within distance `floor(R / 2)` of another codeword—such as identical
     bit-flips at the same offset on 2 data shards at `R = 2`—resolve to that nearest codeword).
     Pass 2 runs Cross-LBA Suspect-to-Erasure Promotion across stripe-wide suspect set `S` when
     `1 <= |S| <= R - 1` by default (`>= 1` spare parity check verifies every promoted LBA, leaving
     out-of-`S` corruptions untouched with `0` false writes), or up to `|S| <= R` when
     `CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION` is set.
   - Returns `CHEETAH_SUCCESS` iff `uncorrectable_blocks == 0`, or `CHEETAH_UNCORRECTABLE` if >= 1
     sub-block could not be verified-healed (all healable sub-blocks are still healed unless
     `CHEETAH_SCRUB_VERIFY_ONLY` is set). */
CHEETAH_EXPORT CheetahResult cheetah_plan_scrub_extents(const CheetahPlan* plan,
                                                        uint64_t stripe_id,
                                                        size_t shard_bytes,
                                                        size_t block_bytes,
                                                        void* const* shards_inout,
                                                        CheetahWitness128* tags_inout,
                                                        uint32_t scrub_flags,
                                                        CheetahScrubReport* out_report,
                                                        void* workspace,
                                                        size_t workspace_bytes);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* CHEETAH_SCRUB_H */
