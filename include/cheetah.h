/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.
    * Neither the name of Cheetah-RS nor the names of its contributors may be
      used to endorse or promote products derived from this software without
      specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
    AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
    ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
    LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
    CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
    SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
    INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
    CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
    ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
    POSSIBILITY OF SUCH DAMAGE.
*/

#ifndef CHEETAH_RS_H
#define CHEETAH_RS_H

/*
    Cheetah-RS: High-Throughput AVX2+GFNI MDS Reed-Solomon Erasure Coding

    Features:
      - Exact MDS erasure recovery for 1 <= original_count,
        original_count + recovery_count <= 65,536 shards.
      - Strictly VEX AVX2 + VEX GFNI (zero AVX-512 / EVEX assumptions).
      - Unified engine dispatch combining:
          * Direct GFNI Matrix / RAID-5 / RAID-6 fastpaths (small N or low parity)
          * Native GF(2^8) Pruned LCH-AFFT (N <= 256)
          * Subfield-Collapsed Quadratic Tower LCH over GF(2^16) (N <= 65,536)
          * Frobenius-Folded Additive FFT (FAFFT + LCH) over GF(2^16)/GF(2^8)
            and Degree-4 GF(2^32)/GF(2^8) (N <= 65,536)
      - Zero dynamic heap allocations on hot encode/decode paths via reusable
        CheetahPlan + caller-owned 64-byte aligned workspace.
      - Optional CCD-aware multi-threaded execution.

    Shard buffer requirements:
      - `buffer_bytes` must be > 0 and a multiple of CHEETAH_GRANULARITY (64).
      - Every shard pointer and the workspace pointer must be aligned to
        CHEETAH_ALIGNMENT (64) bytes. Use cheetah_alloc_aligned() /
        cheetah_free_aligned() or std::aligned_alloc / posix_memalign.
*/

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
# if defined(CHEETAH_BUILDING_DLL)
#  define CHEETAH_EXPORT __declspec(dllexport)
# elif defined(CHEETAH_USING_DLL)
#  define CHEETAH_EXPORT __declspec(dllimport)
# else
#  define CHEETAH_EXPORT
# endif
#elif defined(__GNUC__) && __GNUC__ >= 4
# define CHEETAH_EXPORT __attribute__((visibility("default")))
#else
# define CHEETAH_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CHEETAH_VERSION_MAJOR 1u
#define CHEETAH_VERSION_MINOR 0u
#define CHEETAH_VERSION_PATCH 0u
#define CHEETAH_API_VERSION   1u

#define CHEETAH_MAX_SHARDS    65536u
#define CHEETAH_ALIGNMENT     64u
#define CHEETAH_GRANULARITY   64u

/* Result codes returned by all Cheetah API functions. */
typedef enum CheetahResult {
    CHEETAH_SUCCESS              =  0,
    CHEETAH_NEED_MORE_DATA       = -1, /* More than recovery_count shards are missing. */
    CHEETAH_INVALID_ARGUMENT     = -2, /* NULL pointer or invalid option value. */
    CHEETAH_INVALID_COUNTS       = -3, /* original_count == 0 or original + recovery > 65536. */
    CHEETAH_INVALID_SIZE         = -4, /* buffer_bytes == 0 or not a multiple of 64. */
    CHEETAH_BAD_ALIGNMENT        = -5, /* Shard or workspace pointer not 64-byte aligned. */
    CHEETAH_WORKSPACE_TOO_SMALL  = -6, /* Caller workspace smaller than required bytes. */
    CHEETAH_UNSUPPORTED          = -7, /* Forced engine cannot serve (original_count, recovery_count). */
    CHEETAH_PLATFORM_UNSUPPORTED = -8, /* Host CPU or OS lacks VEX AVX2 + GFNI support. */
    CHEETAH_NOT_INITIALIZED      = -9, /* cheetah_init() has not succeeded yet. */
    CHEETAH_OUT_OF_MEMORY        = -10,
    CHEETAH_INTERNAL_ERROR       = -11
} CheetahResult;

/* Reed-Solomon engine selection. */
typedef enum CheetahEngine {
    CHEETAH_ENGINE_AUTO         = 0, /* Hardware-tuned automatic selection (recommended). */
    CHEETAH_ENGINE_DIRECT       = 1, /* Direct GFNI Cauchy matrix / RAID-5 / RAID-6 fastpaths. */
    CHEETAH_ENGINE_GF256_LCH    = 2, /* Native GF(2^8) pruned LCH-AFFT (N <= 256). */
    CHEETAH_ENGINE_TOWER_LCH    = 3, /* GF(2^16) Subfield-Collapsed Quadratic Tower LCH (N <= 65536). */
    CHEETAH_ENGINE_FAFFT        = 4, /* Pure-GF(2^8) FAFFT+LCH (3B for N <= 32896; Deg-4 for N <= 65536). */
    CHEETAH_ENGINE_FAFFT_DIRECT = 5, /* Direct Frobenius-Folded FAFFT (Variant 3A, N <= 32896). */
    CHEETAH_ENGINE_FAFFT_DEG4   = 6  /* Degree-4 GF(2^32)/GF(2^8) FAFFT (Variant 4B, N <= 65536). */
} CheetahEngine;

/* Flags for cheetah_plan_decode_ex(). */
#define CHEETAH_DECODE_DATA_ONLY 0u /* Recover lost original shards only (erased parity may be NULL). */
#define CHEETAH_DECODE_ALL       1u /* Recover both lost original shards and lost recovery shards. */

/* Configuration options for plan creation and workspace queries. */
typedef struct CheetahOptions {
    uint32_t      struct_size; /* Must be sizeof(CheetahOptions). */
    CheetahEngine engine;      /* Engine policy (default: CHEETAH_ENGINE_AUTO). */
    uint32_t      num_threads; /* 0 = auto-tuned, 1 = single-threaded, >1 = N pinned threads. */
    uint32_t      flags;       /* Reserved; must be 0. */
} CheetahOptions;

/* Opaque reusable codec plan (thread-safe across concurrent calls with disjoint workspaces). */
typedef struct CheetahPlan CheetahPlan;

/* ============================================================================
   Initialization, CPU Support, Diagnostics, and Aligned Allocation Helpers
   ============================================================================ */

/*
    Initialize Cheetah and verify CPU/OS support for VEX AVX2 + VEX GFNI.
    Thread-safe and idempotent. Must succeed before calling encode/decode/plan APIs.
    Safe to call on CPUs without AVX2/GFNI: returns CHEETAH_PLATFORM_UNSUPPORTED.
*/
CHEETAH_EXPORT CheetahResult cheetah_init(void);

/*
    Returns 1 if the host CPU and OS support VEX AVX2 + GFNI, or 0 otherwise.
    Safe to call before cheetah_init() and on pre-AVX2 CPUs.
*/
CHEETAH_EXPORT int cheetah_is_supported(void);

/* Return default-initialized CheetahOptions (engine = AUTO, num_threads = 1). */
CHEETAH_EXPORT CheetahOptions cheetah_options_default(void);

/* Human-readable constant strings for status codes and engines. */
CHEETAH_EXPORT const char* cheetah_result_string(CheetahResult result);
CHEETAH_EXPORT const char* cheetah_engine_name(CheetahEngine engine);

/* Required pointer alignment (64) and shard byte-size granularity (64). */
CHEETAH_EXPORT size_t cheetah_alignment(void);
CHEETAH_EXPORT size_t cheetah_granularity(void);

/*
    Convenience 64-byte aligned heap allocator/deallocator for C callers.
    cheetah_alloc_aligned(0) returns NULL; cheetah_free_aligned(NULL) is a no-op.
*/
CHEETAH_EXPORT void* cheetah_alloc_aligned(size_t bytes);
CHEETAH_EXPORT void  cheetah_free_aligned(void* ptr);

/* ============================================================================
   One-Shot Leopard-Style Convenience API (Single-Threaded, Auto Engine)
   ============================================================================ */

/*
    Leopard-style work-slot count estimates for (original_count, recovery_count).
    For exact workspace byte sizing at a given buffer_bytes, prefer
    cheetah_workspace_bytes() or cheetah_plan_workspace_bytes().
*/
CHEETAH_EXPORT uint32_t cheetah_encode_work_count(uint32_t original_count,
                                                  uint32_t recovery_count);
CHEETAH_EXPORT uint32_t cheetah_decode_work_count(uint32_t original_count,
                                                  uint32_t recovery_count);

/*
    Exact minimum workspace size in bytes required for (original_count, recovery_count,
    buffer_bytes) under `opts` (pass NULL for one-shot defaults: AUTO engine, 1 thread).
    Returns 0 if parameters are invalid or unsupported.
*/
CHEETAH_EXPORT size_t cheetah_workspace_bytes(uint32_t original_count,
                                              uint32_t recovery_count,
                                              size_t buffer_bytes,
                                              const CheetahOptions* opts);

/*
    One-shot systematic encode (single-threaded, CHEETAH_ENGINE_AUTO).
      original_data[0..original_count-1]: readable 64B-aligned original shards.
      recovery_data[0..recovery_count-1]: writable 64B-aligned parity output shards.
      workspace: 64B-aligned scratch of size >= cheetah_workspace_bytes(..., NULL).
*/
CHEETAH_EXPORT CheetahResult cheetah_encode(size_t buffer_bytes,
                                            uint32_t original_count,
                                            uint32_t recovery_count,
                                            const void* const* original_data,
                                            void* const* recovery_data,
                                            void* workspace,
                                            size_t workspace_bytes);

/*
    One-shot systematic erasure decode (single-threaded, CHEETAH_ENGINE_AUTO).
      original_data[0..original_count-1]: surviving original shard pointer, or NULL if lost.
      recovery_data[0..recovery_count-1]: surviving recovery shard pointer, or NULL if lost.
      recovered_original[0..original_count-1]: writable 64B-aligned output buffer for every
          index i where original_data[i] == NULL (ignored where original_data[i] != NULL).
      workspace: 64B-aligned scratch of size >= cheetah_workspace_bytes(..., NULL).
*/
CHEETAH_EXPORT CheetahResult cheetah_decode(size_t buffer_bytes,
                                            uint32_t original_count,
                                            uint32_t recovery_count,
                                            const void* const* original_data,
                                            const void* const* recovery_data,
                                            void* const* recovered_original,
                                            void* workspace,
                                            size_t workspace_bytes);

/* ============================================================================
   Zero-Overhead Reusable Plan API (Zero Hot-Path Heap Allocations)
   ============================================================================ */

/*
    Create a reusable plan tuned for (original_count, recovery_count, buffer_bytes)
    and optional `opts` (NULL => CHEETAH_ENGINE_AUTO, 1 thread).
    The resulting plan may also execute at other valid multiples-of-64 buffer sizes
    provided the caller supplies >= cheetah_plan_workspace_bytes(plan, actual_bytes).
*/
CHEETAH_EXPORT CheetahResult cheetah_plan_create(uint32_t original_count,
                                                 uint32_t recovery_count,
                                                 size_t buffer_bytes,
                                                 const CheetahOptions* opts,
                                                 CheetahPlan** out_plan);

/* Destroy a plan created by cheetah_plan_create(). NULL is a safe no-op. */
CHEETAH_EXPORT void cheetah_plan_destroy(CheetahPlan* plan);

/* Inspect resolved plan configuration. */
CHEETAH_EXPORT CheetahEngine cheetah_plan_engine(const CheetahPlan* plan);
CHEETAH_EXPORT const char*   cheetah_plan_engine_detail(const CheetahPlan* plan);
CHEETAH_EXPORT uint32_t      cheetah_plan_original_count(const CheetahPlan* plan);
CHEETAH_EXPORT uint32_t      cheetah_plan_recovery_count(const CheetahPlan* plan);
CHEETAH_EXPORT uint32_t      cheetah_plan_num_threads(const CheetahPlan* plan);

/* Exact minimum workspace bytes needed for cheetah_plan_encode / decode at `buffer_bytes`. */
CHEETAH_EXPORT size_t cheetah_plan_workspace_bytes(const CheetahPlan* plan,
                                                   size_t buffer_bytes);

/*
    Zero-allocation systematic encode using a prebuilt plan.
    Thread-safe across concurrent callers with disjoint `workspace` buffers.
*/
CHEETAH_EXPORT CheetahResult cheetah_plan_encode(const CheetahPlan* plan,
                                                 size_t buffer_bytes,
                                                 const void* const* original_data,
                                                 void* const* recovery_data,
                                                 void* workspace,
                                                 size_t workspace_bytes);

/*
    Zero-allocation systematic decode recovering all lost original shards.
      original_data[i] == NULL => lost original shard written to recovered_original[i].
      recovery_data[j] == NULL => lost recovery shard (no output buffer required).
*/
CHEETAH_EXPORT CheetahResult cheetah_plan_decode(const CheetahPlan* plan,
                                                 size_t buffer_bytes,
                                                 const void* const* original_data,
                                                 const void* const* recovery_data,
                                                 void* const* recovered_original,
                                                 void* workspace,
                                                 size_t workspace_bytes);

/*
    Extended zero-allocation decode supporting CHEETAH_DECODE_DATA_ONLY or CHEETAH_DECODE_ALL.
    When CHEETAH_DECODE_ALL is specified, recovered_recovery[j] must provide a writable
    64B-aligned output buffer for every index j where recovery_data[j] == NULL.
*/
CHEETAH_EXPORT CheetahResult cheetah_plan_decode_ex(const CheetahPlan* plan,
                                                    size_t buffer_bytes,
                                                    const void* const* original_data,
                                                    const void* const* recovery_data,
                                                    void* const* recovered_original,
                                                    void* const* recovered_recovery,
                                                    uint32_t decode_flags,
                                                    void* workspace,
                                                    size_t workspace_bytes);

#ifdef __cplusplus
}
#endif

#endif /* CHEETAH_RS_H */
