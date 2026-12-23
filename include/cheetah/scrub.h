/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Cheetah-RS Sub-Block Silent Bit-Rot Witness & Beyond-floor(R/2) Scrub API (CHEETAH_2.1):
      - Domain-separated 4-lane 128-bit AES-MMO sub-block witness tags (16 B per 4 KiB LBA =
        0.390625% overhead, native NVMe 4096+16 B DIF/metadata sector fit, bit-exact across
        x86-64 AVX-512+VAES, x86-64 AES-NI, ARMv8-A FEAT_AES, and portable C++20 Scalar).
      - Sharp Singleton sub-block witness healing up to e_data + e_tag <= R (2x classical
        floor(R/2) bounded-distance radius) with 0 B data rewrite on tag-only bit-rot.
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

/* Scrub execution flags (`scrub_flags` in `cheetah_plan_scrub_scratch_bytes` / `cheetah_plan_scrub_extents`): */
enum {
    /* Default: heal corrupted data + parity sub-blocks in place and regenerate stale witness tags. */
    CHEETAH_SCRUB_DEFAULT     = 0u,
    /* Read-only scrub audit: detect & report healable / uncorrectable sub-blocks without modifying
       any bytes in `shards_inout` or `tags_inout`. */
    CHEETAH_SCRUB_VERIFY_ONLY = (1u << 0u),
    /* Heal corrupted data sub-blocks [0..K-1] only (skip parity sub-block rewrites on [K..K+R-1]
       when `tags_inout == NULL`; when `tags_inout != NULL`, full stripe + tags are kept consistent
       unless `CHEETAH_SCRUB_DATA_ONLY` is set, in which case only data sub-blocks and data tags
       are rewritten). */
    CHEETAH_SCRUB_DATA_ONLY   = (1u << 1u)
};

/* 16-byte (128-bit) domain-separated sub-block witness tag.
   Storage layout in `out_tags` / `tags_inout` is shard-major contiguous per drive:
     tag_for(shard_idx, block_idx) == tags[shard_idx * (shard_bytes / block_bytes) + block_idx]
   matching per-drive NVMe metadata extents (`num_blocks * 16 B` per shard). */
typedef struct CheetahWitness128 {
    uint8_t bytes[16];
} CheetahWitness128;

/* Detailed telemetry emitted by `cheetah_plan_scrub_extents` (optional; pass NULL if unneeded). */
typedef struct CheetahScrubReport {
    size_t   blocks_total;          /* Total sub-block stripes = shard_bytes / block_bytes */
    size_t   blocks_verified_clean; /* Sub-blocks with 0 data errors and 0 tag errors */
    size_t   blocks_healed;         /* Sub-blocks with >= 1 corrupted shard byte healed (or healable under VERIFY_ONLY) */
    size_t   tags_regenerated;      /* Witness tags regenerated (or needing regeneration under VERIFY_ONLY) */
    size_t   uncorrectable_blocks;  /* Sub-blocks exceeding Singleton witness / cross-LBA radius */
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
   - `block_bytes == 0` selects `CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES` (4096 B).
   - `block_bytes` must be a power of two >= 64, divide `shard_bytes`, and be a multiple of
     `cheetah_plan_granularity(plan)`.
   - Returns an upper bound valid for BOTH `tags_inout != NULL` (128-bit witness mode) and
     `tags_inout == NULL` (0%-tag Cross-LBA mode, when the plan engine supports locate). */
CHEETAH_EXPORT CheetahResult cheetah_plan_scrub_scratch_bytes(const CheetahPlan* plan,
                                                              size_t shard_bytes,
                                                              size_t block_bytes,
                                                              uint32_t scrub_flags,
                                                              size_t* out_bytes);

/* Generate 128-bit domain-separated sub-block witness tags across all N = K + R shards.
   - Zero workspace required (`workspace == NULL` and `workspace_bytes == 0` is always valid).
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

/* Scrub and heal up to `e <= R` (`2x floor(R/2)`) silently corrupted shards at sub-block granularity:
   - When `tags_inout != NULL`: verifies 128-bit witness tags on every sub-block, short-circuits
     tag-only rot with `0 B` data rewrite via `cheetah_plan_verify`, and promotes up to `R`
     mismatched shards per sub-block (`e_data + e_tag <= R`) to exact sub-block erasures.
   - When `tags_inout == NULL`: runs 0.000%-tag Sub-LBA Cauchy-Schwarz / BDD localization in
     Pass 1 and Cross-LBA Suspect-to-Erasure Promotion (`s <= R`, parity-verified) in Pass 2.
   - Returns `CHEETAH_SUCCESS` iff every sub-block is clean or verified-healed (`uncorrectable_blocks == 0`),
     or `CHEETAH_UNCORRECTABLE` if >= 1 sub-block exceeded the recovery radius (all healable
     sub-blocks are still healed unless `CHEETAH_SCRUB_VERIFY_ONLY` is set, and uncorrectable
     sub-blocks are left strictly untouched with `0` false writes). */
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
