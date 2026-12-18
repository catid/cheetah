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
    Cheetah-RS: High-Throughput MDS Reed-Solomon Erasure Coding

    Features:
      - Exact MDS erasure recovery for 1 <= original_count,
        original_count + recovery_count <= 16,777,216 shards.
      - Unified engine suite combining:
          * Direct Cauchy Matrix / RAID-5 / RAID-6 fastpaths (small N or low parity, N <= 65,536)
          * Native GF(2^8) Pruned LCH-AFFT (N <= 256)
          * Subfield-Collapsed Quadratic Tower LCH over GF(2^16) (N <= 65,536)
            and Double-Subfield-Collapsed PhiLCH32 over GF(2^32) (N <= 16,777,216)
      - Runtime CPU feature detection with bit-exact cross-ISA wire format:
          * x86-64 AVX-512F/BW/VL + GFNI, x86-64 AVX2 + GFNI,
            x86-64 AVX-512F/BW/VL (no GFNI), x86-64 AVX2 (no GFNI), x86-64 SSSE3,
            ARM64/ARM32 NEON (Raspberry Pi, Apple Silicon, Graviton),
            and portable scalar C++20 fallback on all architectures.
      - Zero dynamic heap allocations on hot encode/decode paths via reusable
        CheetahPlan + caller-owned 64-byte aligned workspace.
      - Optional topology-aware multi-threaded execution.

    Shard buffer & aliasing requirements (v1.1 / 2.2+):
      - `buffer_bytes` must be > 0, <= SIZE_MAX / 4, and a multiple of the resolved
        plan's field symbol byte quantum `cheetah_plan_granularity(plan)` (`1` for
        R == 0 and GF(2^8) engines, `2` for GF(2^16) engines, `4` for GF(2^32) engines;
        `CHEETAH_GRANULARITY` = 64 remains the universal all-field SIMD packet quantum).
      - Caller data, parity, and delta shard pointers may have arbitrary 1-byte alignment
        (64-byte alignment remains recommended for large-buffer non-temporal streaming).
      - Non-empty `workspace` pointers MUST be aligned to `CHEETAH_ALIGNMENT` (64) bytes.
        Use cheetah_alloc_aligned() / cheetah_free_aligned() or std::aligned_alloc.
      - Non-overlap contract: within any Cheetah call (encode, decode, verify,
        locate, or correct), all writable byte ranges — including writable output
        or in-place repaired shard buffers, `workspace`, `out_report`, and
        `out_report->error_indices` — must be mutually non-overlapping and must
        not overlap the `CheetahPlan`, any caller pointer array, or any readable
        input shard buffer (including read-only parity shards under
        CHEETAH_CORRECT_DATA_ONLY). Read-only input shards may share backing
        storage (e.g., zero-page deduplication in encode/decode/verify/locate or
        unmodified intact shards in correct). Across concurrent calls on a shared
        const CheetahPlan*, each call must use a disjoint `workspace`, report, and
        writable output buffers.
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

#define CHEETAH_VERSION_MAJOR 2u
#define CHEETAH_VERSION_MINOR 2u
#define CHEETAH_VERSION_PATCH 0u
#define CHEETAH_API_VERSION   2u
#define CHEETAH_HAS_SHARD_EC  1u

#define CHEETAH_MAX_SHARDS    16777216u
#define CHEETAH_ALIGNMENT     64u
#define CHEETAH_GRANULARITY   64u

/* Fixed-width 32-bit ABI enum contract (immune to C -fshort-enums and cross-compiler
   signedness/width divergence):
     - C++: enum with explicit int32_t / uint32_t underlying type (fixed 4 bytes even under
       -fshort-enums, preserving strong enum typing and -Wswitch ergonomics).
     - C99/C11: explicit int32_t / uint32_t typedefs paired with anonymous enum constants
       (fixed 4 bytes in structs, parameters, and return values even under -fshort-enums). */

/* Result codes returned by all Cheetah API functions. */
#ifdef __cplusplus
typedef enum CheetahResult : int32_t {
#else
typedef int32_t CheetahResult;
enum {
#endif
    CHEETAH_SUCCESS              =  0,
    CHEETAH_NEED_MORE_DATA       = -1, /* More than recovery_count shards are missing. */
    CHEETAH_INVALID_ARGUMENT     = -2, /* NULL pointer or invalid option value. */
    CHEETAH_INVALID_COUNTS       = -3, /* original_count == 0 or original + recovery > 16777216. */
    CHEETAH_INVALID_SIZE         = -4, /* buffer_bytes == 0, > SIZE_MAX/4, or not a multiple of plan granularity. */
    CHEETAH_BAD_ALIGNMENT        = -5, /* Required workspace pointer not 64-byte aligned. */
    CHEETAH_WORKSPACE_TOO_SMALL  = -6, /* Caller workspace smaller than required bytes. */
    CHEETAH_UNSUPPORTED          = -7, /* Forced engine cannot serve (original_count, recovery_count). */
    CHEETAH_PLATFORM_UNSUPPORTED = -8, /* Explicitly requested cpu_isa is unavailable on host CPU. */
    CHEETAH_NOT_INITIALIZED      = -9, /* cheetah_init() has not succeeded yet. */
    CHEETAH_OUT_OF_MEMORY        = -10,
    CHEETAH_INTERNAL_ERROR       = -11,
    CHEETAH_DATA_CORRUPTED       = -12, /* Intact-stripe verify detected parity mismatch. */
    CHEETAH_UNCORRECTABLE        = -13  /* Errors + erasures exceed RS correction radius or cannot be uniquely corrected. */
#ifdef __cplusplus
} CheetahResult;
#else
};
#endif

/* Reed-Solomon engine selection.
   Wire parity is a 100% deterministic function of (original_count, recovery_count,
   resolved_engine) and the frozen packet layout, guaranteed bit-identical across all CPUs,
   ISAs (AVX-512+GFNI, AVX2+GFNI, AVX-512, AVX2, SSSE3, NEON, Scalar), thread counts, and
   buffer sizes, and supports full encode, decode, verify, locate, correct, and
   recovery_count == 0.
   Distinct explicit engines (DIRECT, GF256_LCH, TOWER_LCH) use distinct generator matrices
   and are not wire-interchangeable with one another. CHEETAH_ENGINE_AUTO resolves
   deterministically from (original_count, recovery_count) alone, so AUTO parity is a pure
   deterministic function of (original_count, recovery_count).
   Note: cheetah_engine_name(CHEETAH_ENGINE_TOWER_LCH) retains its legacy string
   "TOWER_LCH_GF65536" for backward compatibility even when serving N > 65,536 via PhiLCH32
   over GF(2^32); use cheetah_plan_engine_detail() to inspect the resolved field and profile. */
#ifdef __cplusplus
typedef enum CheetahEngine : uint32_t {
#else
typedef uint32_t CheetahEngine;
enum {
#endif
    CHEETAH_ENGINE_AUTO      = 0, /* Canonical wire-invariant auto engine strictly from (K, R) (N <= 16777216). */
    CHEETAH_ENGINE_DIRECT    = 1, /* Direct Cauchy matrix / RAID-5 / RAID-6 fastpaths (N <= 65536). */
    CHEETAH_ENGINE_GF256_LCH = 2, /* Native GF(2^8) pruned LCH-AFFT (N <= 256). */
    CHEETAH_ENGINE_TOWER_LCH = 3  /* Tower LCH: GF(2^16) (N <= 65536) / PhiLCH32 GF(2^32) (N <= 16777216). */
#ifdef __cplusplus
} CheetahEngine;
#else
};
#endif

/* Hardware SIMD backend selection (all ISAs share a 100% bit-exact wire format). */
#ifdef __cplusplus
typedef enum CheetahCpuIsa : uint32_t {
#else
typedef uint32_t CheetahCpuIsa;
enum {
#endif
    CHEETAH_ISA_AUTO        = 0, /* Runtime-detected fastest ISA on host CPU (recommended). */
    CHEETAH_ISA_SCALAR      = 1, /* Portable scalar C++20 backend (available on all CPUs). */
    CHEETAH_ISA_SSSE3       = 2, /* x86-64 SSSE3 128-bit split-nibble LUT backend. */
    CHEETAH_ISA_AVX2        = 3, /* x86-64 AVX2 256-bit split-nibble LUT backend (no GFNI required). */
    CHEETAH_ISA_AVX2_GFNI   = 4, /* x86-64 VEX AVX2 + VEX GFNI backend (256-bit, zero AVX-512). */
    CHEETAH_ISA_NEON        = 5, /* ARM64 / ARM32 NEON 128-bit split-nibble LUT backend. */
    CHEETAH_ISA_AVX512_GFNI = 6, /* x86-64 AVX-512F/BW/VL + GFNI backend (512-bit ZMM, 32 regs). */
    CHEETAH_ISA_AVX512      = 7  /* x86-64 AVX-512F/BW/VL split-nibble LUT backend (512-bit ZMM, no GFNI). */
#ifdef __cplusplus
} CheetahCpuIsa;
#else
};
#endif

/* Flags for cheetah_plan_decode_ex(). */
#define CHEETAH_DECODE_DATA_ONLY    0u /* Recover lost original shards only (erased parity may be NULL). */
#define CHEETAH_DECODE_ALL          1u /* Recover both lost original shards and lost recovery shards. */

/* Shard-level errors-and-erasures correction flags for cheetah_plan_correct(). */
#define CHEETAH_CORRECT_DATA_ONLY   0u /* Repair corrupted + recover erased original shards only (parities read-only). */
#define CHEETAH_CORRECT_ALL         1u /* Repair corrupted + recover erased original and recovery shards. */
#define CHEETAH_CORRECT_LOCATE_ONLY 2u /* Detect & report error_indices without mutating any shard or recovered_* buffer. */
#define CHEETAH_REPORT_TRUNCATED    1u /* CheetahErrorReport.flags_out bit 0: set iff num_errors > max_locations. */

/* Output report for cheetah_plan_locate() and cheetah_plan_correct().
   Caller must initialize `struct_size = sizeof(CheetahErrorReport)` (24 B on ILP32, 32 B on LP64),
   `max_locations`, and `error_indices` (required non-NULL when `max_locations > 0`; ignored and
   may be NULL or non-NULL when `max_locations == 0`). */
typedef struct CheetahErrorReport {
    uint32_t  struct_size;    /* IN:  must equal sizeof(CheetahErrorReport). */
    uint32_t  max_locations;  /* IN:  capacity of error_indices[]; may be 0 (error_indices ignored). */
    uint32_t* error_indices;  /* IN/OUT: buffer of >= max_locations uint32_t (required non-NULL when max_locations > 0; ignored when 0).
                                         On CHEETAH_SUCCESS, receives min(num_errors, max_locations) sorted ascending
                                         indices in [0, K+R): [0..K-1] original, [K..K+R-1] recovery. */
    uint32_t  num_errors;     /* OUT: total unknown corrupted shard count found (full count even when truncated). */
    uint32_t  num_erasures;   /* OUT: total known NULL erasure count s = s_D + s_P observed. */
    uint32_t  flags_out;      /* OUT: bit 0 = CHEETAH_REPORT_TRUNCATED iff num_errors > max_locations; others 0. */
} CheetahErrorReport;

/* Incremental parity update descriptor kind for cheetah_plan_update_parity_batch() (CHEETAH_1.1). */
#ifdef __cplusplus
typedef enum CheetahUpdateKind : uint32_t {
#else
typedef uint32_t CheetahUpdateKind;
enum {
#endif
    CHEETAH_UPDATE_REPLACE = 0, /* delta := old_data XOR new_data (`delta` field MUST be NULL). */
    CHEETAH_UPDATE_DELTA   = 1  /* caller supplies precomputed `delta` (`old_data` and `new_data` MUST be NULL). */
#ifdef __cplusplus
} CheetahUpdateKind;
#else
};
#endif

/* Tagged zero-padding descriptor for cheetah_plan_update_parity_batch() (CHEETAH_1.1).
   Exact ABI layout: 48 bytes on 64-bit (LP64/LLP64), 32 bytes on 32-bit (ILP32), 0 implicit padding bytes.
   Batch arrays MUST be sorted in strictly ascending `original_index` order (O(U) duplicate check). */
typedef struct CheetahParityUpdate {
    size_t      struct_size;    /* IN: must equal sizeof(CheetahParityUpdate) (48B 64-bit / 32B 32-bit). */
    uint32_t    original_index; /* IN: data shard index in [0, original_count); strictly ascending across batch. */
    uint32_t    kind;           /* IN: CheetahUpdateKind (CHEETAH_UPDATE_REPLACE or CHEETAH_UPDATE_DELTA). */
    uint32_t    flags;          /* IN: reserved; must be 0. */
    uint32_t    reserved;       /* IN: reserved; must be 0 (explicit 8-byte pointer alignment). */
    const void* old_data;       /* IN: buffer_bytes old shard when kind == CHEETAH_UPDATE_REPLACE, else NULL. */
    const void* new_data;       /* IN: buffer_bytes new shard when kind == CHEETAH_UPDATE_REPLACE, else NULL. */
    const void* delta;          /* IN: buffer_bytes XOR delta when kind == CHEETAH_UPDATE_DELTA,   else NULL. */
} CheetahParityUpdate;

/* Configuration options for plan creation and workspace queries. */
typedef struct CheetahOptions {
    uint32_t      struct_size; /* Must be sizeof(CheetahOptions) (20 bytes). */
    CheetahEngine engine;      /* Engine policy (default: CHEETAH_ENGINE_AUTO; wire parity is deterministic in (K, R, resolved_engine)). */
    uint32_t      num_threads; /* 0 = auto-tuned, 1 = 1T, >1 = N worker threads (wire-neutral execution hint). */
    uint32_t      flags;       /* Reserved; must be 0. */
    CheetahCpuIsa cpu_isa;     /* Backend ISA override (default: CHEETAH_ISA_AUTO). */
} CheetahOptions;

#if defined(__cplusplus) || (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L)
# ifdef __cplusplus
#  define CHEETAH_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
# else
#  define CHEETAH_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
# endif

CHEETAH_STATIC_ASSERT(sizeof(CheetahResult) == 4u,
                      "CheetahResult ABI width must be exactly 4 bytes");
CHEETAH_STATIC_ASSERT(sizeof(CheetahEngine) == 4u,
                      "CheetahEngine ABI width must be exactly 4 bytes");
CHEETAH_STATIC_ASSERT(sizeof(CheetahCpuIsa) == 4u,
                      "CheetahCpuIsa ABI width must be exactly 4 bytes");
CHEETAH_STATIC_ASSERT(sizeof(CheetahOptions) == 20u,
                      "CheetahOptions ABI size must be exactly 20 bytes");
CHEETAH_STATIC_ASSERT(offsetof(CheetahOptions, struct_size) == 0u,
                      "CheetahOptions.struct_size ABI offset must be 0");
CHEETAH_STATIC_ASSERT(offsetof(CheetahOptions, engine) == 4u,
                      "CheetahOptions.engine ABI offset must be 4");
CHEETAH_STATIC_ASSERT(offsetof(CheetahOptions, num_threads) == 8u,
                      "CheetahOptions.num_threads ABI offset must be 8");
CHEETAH_STATIC_ASSERT(offsetof(CheetahOptions, flags) == 12u,
                      "CheetahOptions.flags ABI offset must be 12");
CHEETAH_STATIC_ASSERT(offsetof(CheetahOptions, cpu_isa) == 16u,
                      "CheetahOptions.cpu_isa ABI offset must be 16");
CHEETAH_STATIC_ASSERT(sizeof(CheetahErrorReport) == (sizeof(void*) == 4u ? 24u : 32u),
                      "CheetahErrorReport ABI size must be 24B on ILP32 or 32B on LP64/LLP64");
CHEETAH_STATIC_ASSERT(sizeof(CheetahUpdateKind) == 4u,
                      "CheetahUpdateKind ABI width must be exactly 4 bytes");
CHEETAH_STATIC_ASSERT(sizeof(CheetahParityUpdate) == (sizeof(void*) == 4u ? 32u : 48u),
                      "CheetahParityUpdate ABI size must be 32B on ILP32 or 48B on LP64/LLP64");
CHEETAH_STATIC_ASSERT(offsetof(CheetahParityUpdate, struct_size) == 0u,
                      "CheetahParityUpdate.struct_size ABI offset must be 0");
CHEETAH_STATIC_ASSERT(offsetof(CheetahParityUpdate, original_index) == (sizeof(void*) == 4u ? 4u : 8u),
                      "CheetahParityUpdate.original_index ABI offset mismatch");
CHEETAH_STATIC_ASSERT(offsetof(CheetahParityUpdate, kind) == (sizeof(void*) == 4u ? 8u : 12u),
                      "CheetahParityUpdate.kind ABI offset mismatch");
CHEETAH_STATIC_ASSERT(offsetof(CheetahParityUpdate, flags) == (sizeof(void*) == 4u ? 12u : 16u),
                      "CheetahParityUpdate.flags ABI offset mismatch");
CHEETAH_STATIC_ASSERT(offsetof(CheetahParityUpdate, reserved) == (sizeof(void*) == 4u ? 16u : 20u),
                      "CheetahParityUpdate.reserved ABI offset mismatch");
CHEETAH_STATIC_ASSERT(offsetof(CheetahParityUpdate, old_data) == (sizeof(void*) == 4u ? 20u : 24u),
                      "CheetahParityUpdate.old_data ABI offset mismatch");
CHEETAH_STATIC_ASSERT(offsetof(CheetahParityUpdate, new_data) == (sizeof(void*) == 4u ? 24u : 32u),
                      "CheetahParityUpdate.new_data ABI offset mismatch");
CHEETAH_STATIC_ASSERT(offsetof(CheetahParityUpdate, delta) == (sizeof(void*) == 4u ? 28u : 40u),
                      "CheetahParityUpdate.delta ABI offset mismatch");

# undef CHEETAH_STATIC_ASSERT
#endif

/* Opaque reusable codec plan (thread-safe across concurrent calls with disjoint workspaces). */
typedef struct CheetahPlan CheetahPlan;

/* ============================================================================
   Initialization, CPU Support, Diagnostics, and Aligned Allocation Helpers
   ============================================================================ */

/*
    Initialize Cheetah and perform runtime CPU feature detection.
    Thread-safe and idempotent. Must succeed before calling encode/decode/plan APIs.
    Succeeds on all supported CPUs (automatically selecting AVX-512+GFNI,
    AVX2+GFNI, AVX-512, AVX2, SSSE3, ARM NEON, or portable scalar).
*/
CHEETAH_EXPORT CheetahResult cheetah_init(void);

/*
    Returns 1 if Cheetah can execute on this host CPU (always 1, since portable
    scalar fallback is always available). Safe to call before cheetah_init().
*/
CHEETAH_EXPORT int cheetah_is_supported(void);

/*
    Returns the fastest SIMD/scalar backend supported by both this binary and
    the live host CPU/OS (never returns CHEETAH_ISA_AUTO). Safe to call before
    cheetah_init() and on pre-AVX2/non-x86 CPUs.
*/
CHEETAH_EXPORT CheetahCpuIsa cheetah_detected_isa(void);

/* Return default-initialized CheetahOptions (engine = AUTO, num_threads = 1, cpu_isa = AUTO). */
CHEETAH_EXPORT CheetahOptions cheetah_options_default(void);

/* Human-readable constant strings for status codes, engines, and CPU ISAs. */
CHEETAH_EXPORT const char* cheetah_result_string(CheetahResult result);
CHEETAH_EXPORT const char* cheetah_engine_name(CheetahEngine engine);
CHEETAH_EXPORT const char* cheetah_isa_name(CheetahCpuIsa isa);

/* Required 64-byte workspace/SIMD alignment (64) and legacy v1.0 64B constant (for per-plan 1/2/4B quantum use cheetah_plan_granularity()). */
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
      buffer_bytes: > 0 and multiple of resolved codec granularity (1, 2, or 4 B; see cheetah_plan_granularity()).
      original_data[0..original_count-1]: readable original shards (any byte alignment; 64B recommended).
      recovery_data[0..recovery_count-1]: writable parity output shards (any byte alignment; 64B recommended).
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
      recovered_original[0..original_count-1]: writable output buffer (any byte alignment;
          64B recommended) for every index i where original_data[i] == NULL
          (ignored where original_data[i] != NULL).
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
    The resulting plan may also execute at any positive `actual_bytes` that is a multiple
    of `cheetah_plan_granularity(plan)` (1, 2, or 4 B), provided the caller supplies
    >= cheetah_plan_workspace_bytes(plan, actual_bytes).
*/
CHEETAH_EXPORT CheetahResult cheetah_plan_create(uint32_t original_count,
                                                 uint32_t recovery_count,
                                                 size_t buffer_bytes,
                                                 const CheetahOptions* opts,
                                                 CheetahPlan** out_plan);

/* Destroy a plan created by cheetah_plan_create(). NULL is a safe no-op. */
CHEETAH_EXPORT void cheetah_plan_destroy(CheetahPlan* plan);

/* Inspect resolved plan configuration.
   CHEETAH_ENGINE_AUTO resolves deterministically from (original_count, recovery_count) alone
   with a frozen canonical wire descriptor across all CPU ISAs, thread counts, and buffer sizes. */
CHEETAH_EXPORT CheetahEngine cheetah_plan_engine(const CheetahPlan* plan);
CHEETAH_EXPORT CheetahCpuIsa cheetah_plan_isa(const CheetahPlan* plan);
CHEETAH_EXPORT const char*   cheetah_plan_engine_detail(const CheetahPlan* plan);
CHEETAH_EXPORT uint32_t      cheetah_plan_original_count(const CheetahPlan* plan);
CHEETAH_EXPORT uint32_t      cheetah_plan_recovery_count(const CheetahPlan* plan);
CHEETAH_EXPORT uint32_t      cheetah_plan_num_threads(const CheetahPlan* plan);

/* Exact minimum workspace bytes needed for cheetah_plan_encode / decode at `buffer_bytes`. */
CHEETAH_EXPORT size_t cheetah_plan_workspace_bytes(const CheetahPlan* plan,
                                                   size_t buffer_bytes);

/*
    Zero-allocation systematic encode using a prebuilt plan.
    Thread-safe across concurrent callers with disjoint `workspace` and output buffers.
    All writable recovery_data[] output buffers and `workspace` must be mutually
    non-overlapping and disjoint from original_data[] inputs, pointer arrays, and `plan`
    (read-only original_data[] inputs may share backing storage, e.g. zero-page dedup).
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
    All writable recovered_original[] buffers (for lost indices) and `workspace` must be
    mutually non-overlapping and disjoint from surviving original_data[] / recovery_data[]
    shards, pointer arrays, and `plan` (and disjoint across concurrent calls; read-only
    surviving input shards may share backing storage, e.g. zero-page dedup).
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
    output buffer (any byte alignment; 64B recommended) for every index j where recovery_data[j] == NULL.
    All writable output buffers and `workspace` must be mutually non-overlapping and
    disjoint from surviving input shards, pointer arrays, and `plan` (and disjoint across
    concurrent calls; read-only surviving input shards may share backing storage).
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

/* ============================================================================
   Shard-Level Integrity Verification & Errors-and-Erasures Correction (v1.1+)
   ============================================================================ */

/*
    Minimum workspace size in bytes required for cheetah_plan_verify() at `buffer_bytes`.
    Returns 0 if `plan` is NULL, `buffer_bytes` is invalid, `recovery_count == 0`, sizing
    overflows, OR the plan is a valid 0-byte XOR-only verifier (e.g., R == 1 RAID-5 where
    workspace == NULL, workspace_bytes == 0 succeeds).
*/
CHEETAH_EXPORT size_t cheetah_plan_verify_workspace_bytes(const CheetahPlan* plan,
                                                          size_t buffer_bytes);

/*
    Fast fused intact-stripe parity verification (zero external R * tile syndrome buffer,
    zero hot-path heap allocations, 100% supported across all engines).
    All original_data[0..K-1] and recovery_data[0..R-1] entries must be non-NULL (any byte
    alignment; 64B recommended), `workspace` (when non-NULL / non-empty) must be 64-byte
    aligned and disjoint from all input shard buffers, pointer arrays, and the plan.
    Returns:
      - CHEETAH_SUCCESS        iff every computed parity byte matches recovery_data[]
      - CHEETAH_DATA_CORRUPTED iff any parity mismatch is detected (with early tile exit)
      - CHEETAH_UNSUPPORTED    if recovery_count == 0
      - Standard argument / size / alignment / workspace error codes otherwise.
*/
CHEETAH_EXPORT CheetahResult cheetah_plan_verify(const CheetahPlan* plan,
                                                 size_t buffer_bytes,
                                                 const void* const* original_data,
                                                 const void* const* recovery_data,
                                                 void* workspace,
                                                 size_t workspace_bytes);

/*
    Minimum workspace size in bytes required for cheetah_plan_locate() and
    cheetah_plan_correct() at `buffer_bytes`.
    Returns 0 if `plan` is NULL, `buffer_bytes` is invalid, `recovery_count == 0`,
    or target-width sizing overflows.
*/
CHEETAH_EXPORT size_t cheetah_plan_correct_workspace_bytes(const CheetahPlan* plan,
                                                           size_t buffer_bytes);

/*
    Pure read-only shard-level error location across intact or partially erased stripes
    (equivalent to cheetah_plan_correct() with CHEETAH_CORRECT_LOCATE_ONLY and zero
    const_cast for read-only / mmap'd buffers).
    Supported on DIRECT, GF256_LCH, TOWER_LCH, and AUTO (up to N = 16,777,216).
    Detects up to e corrupted unknown shards alongside s NULL erasures whenever
    2*e + s <= recovery_count (bounded-distance RS decoding).
    Never mutates any input shard buffer; `workspace`, `out_report`, and `error_indices`
    must be mutually disjoint and disjoint from all input shards, pointer arrays, and the plan.
*/
CHEETAH_EXPORT CheetahResult cheetah_plan_locate(const CheetahPlan* plan,
                                                 size_t buffer_bytes,
                                                 const void* const* original_data,
                                                 const void* const* recovery_data,
                                                 CheetahErrorReport* out_report,
                                                 void* workspace,
                                                 size_t workspace_bytes);

/*
    Atomic shard-level errors-and-erasures self-healing (Verify-Then-Commit):
      - `original_data[i] == NULL` => known erasure recovered into `recovered_original[i]`
      - `original_data[i] != NULL` => surviving shard; repaired in-place iff corrupted
      - `recovery_data[r] == NULL` => known erasure recovered into `recovered_recovery[r]`
                                      when `(correct_flags & CHEETAH_CORRECT_ALL)`
      - `recovery_data[r] != NULL` => surviving parity; repaired in-place iff corrupted
                                      and `(correct_flags & CHEETAH_CORRECT_ALL)`
                                      (strictly read-only under CHEETAH_CORRECT_DATA_ONLY!)
      - `correct_flags`: CHEETAH_CORRECT_DATA_ONLY (0), CHEETAH_CORRECT_ALL (1),
                         CHEETAH_CORRECT_LOCATE_ONLY (2), or (ALL | LOCATE_ONLY) (3;
                         LOCATE_ONLY takes precedence and recovered_* may be NULL).
      - `out_report`: optional (may be NULL). On preflight / argument / size / alignment /
                      workspace / unsupported errors, `out_report` and `error_indices[]`
                      are NEVER touched. On CHEETAH_NEED_MORE_DATA or CHEETAH_UNCORRECTABLE,
                      `num_errors = 0, num_erasures = s, flags_out = 0` is written and
                      `error_indices[]` is untouched.
      - Unread destination slots: entries of `recovered_original[]` / `recovered_recovery[]`
                      are read ONLY when `!(correct_flags & CHEETAH_CORRECT_LOCATE_ONLY)`,
                      `s <= recovery_count`, and the corresponding shard is erased (and
                      `(correct_flags & CHEETAH_CORRECT_ALL)` for parity). When
                      `s > recovery_count` (including `recovery_count == 0` with erased
                      originals), under `CHEETAH_CORRECT_LOCATE_ONLY`, or at surviving shard
                      indices, destination entries are intentionally never dereferenced (they
                      may be NULL, uninitialized, or unmapped); runtime overlap checks on
                      `s > recovery_count` therefore guard `plan`, `workspace`, surviving
                      shards, and any supplied active `recovered_*` pointer arrays themselves
                      without dereferencing unread destination entries.
    Atomicity: if CHEETAH_UNCORRECTABLE or any error is returned, ZERO bytes are written to
    any caller shard or recovered_* buffer (provided the Disjointness contract below holds so
    `out_report` does not alias caller buffers on CHEETAH_NEED_MORE_DATA / UNCORRECTABLE).
    Disjointness: all writable shard buffers, recovered_* buffers, out_report,
    error_indices, and workspace must be mutually non-overlapping and disjoint from
    every readable shard buffer (including read-only parity under DATA_ONLY), pointer
    array, and plan; inputs must remain stable for the duration of the call.
*/
CHEETAH_EXPORT CheetahResult cheetah_plan_correct(const CheetahPlan* plan,
                                                  size_t buffer_bytes,
                                                  void* const* original_data,
                                                  void* const* recovery_data,
                                                  void* const* recovered_original,
                                                  void* const* recovered_recovery,
                                                  uint32_t correct_flags,
                                                  CheetahErrorReport* out_report,
                                                  void* workspace,
                                                  size_t workspace_bytes);


/* ============================================================================
   CHEETAH_1.1 Additive Extensions: Field Granularity & Incremental Parity Updates
   ============================================================================ */

/*
    Returns the minimum shard byte-size quantum `g` in {1, 2, 4} for `plan`:
      - 1 for recovery_count == 0 and all GF(2^8) plans (N <= 256)
      - 2 for all GF(2^16) plans (257 <= N <= 65,536)
      - 4 for all GF(2^32) plans (65,537 <= N <= 16,777,216)
      - 0 if `plan == NULL`.
*/
CHEETAH_EXPORT size_t cheetah_plan_granularity(const CheetahPlan* plan);

/*
    Returns the 64-byte aligned workspace bytes required to execute `num_updates`
    simultaneous parity updates at `buffer_bytes`.
    Returns 0 on invalid arguments, recovery_count == 0, num_updates == 0, OR when
    the plan executes with zero caller workspace (guaranteed 0 whenever
    recovery_count <= 64 && num_updates <= 4 on valid (plan, buffer_bytes)).
*/
CHEETAH_EXPORT size_t cheetah_plan_update_workspace_bytes(const CheetahPlan* plan,
                                                          size_t buffer_bytes,
                                                          uint32_t num_updates);

/*
    Incremental single-shard replacement parity update in O(R * buffer_bytes):
      For r in [0, R): recovery_data[r] ^= G[r, original_index] * (old_data XOR new_data).
    All writable recovery_data[0..R-1] buffers and `workspace` must be mutually disjoint
    and disjoint from `old_data`, `new_data`, pointer arrays, and `plan`.
*/
CHEETAH_EXPORT CheetahResult cheetah_plan_update_parity(const CheetahPlan* plan,
                                                        size_t buffer_bytes,
                                                        uint32_t original_index,
                                                        const void* old_data,
                                                        const void* new_data,
                                                        void* const* recovery_data,
                                                        void* workspace,
                                                        size_t workspace_bytes);

/*
    Incremental single-shard precomputed-delta parity update in O(R * buffer_bytes):
      For r in [0, R): recovery_data[r] ^= G[r, original_index] * delta.
*/
CHEETAH_EXPORT CheetahResult cheetah_plan_update_parity_delta(const CheetahPlan* plan,
                                                              size_t buffer_bytes,
                                                              uint32_t original_index,
                                                              const void* delta,
                                                              void* const* recovery_data,
                                                              void* workspace,
                                                              size_t workspace_bytes);

/*
    Fused multi-shard batch parity update across `num_updates` strictly ascending
    `original_index` descriptors (`CHEETAH_UPDATE_REPLACE` and/or `CHEETAH_UPDATE_DELTA`):
      For r in [0, R): recovery_data[r] ^= sum_{u=0}^{num_updates-1} G[r, i_u] * Delta_u.
*/
CHEETAH_EXPORT CheetahResult cheetah_plan_update_parity_batch(const CheetahPlan* plan,
                                                              size_t buffer_bytes,
                                                              uint32_t num_updates,
                                                              const CheetahParityUpdate* updates,
                                                              void* const* recovery_data,
                                                              void* workspace,
                                                              size_t workspace_bytes);

#ifdef __cplusplus
}
#endif

#endif /* CHEETAH_RS_H */
