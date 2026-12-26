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
    Cheetah-RS: High-Throughput MDS Reed-Solomon Erasure Coding (CHEETAH_2.0 / CHEETAH_2.1)
      - 30 versioned C11 ABI exports: 27 core exports in <cheetah.h> (CHEETAH_2.0) +
        3 sub-block 128-bit witness scrub exports in <cheetah/scrub.h> (CHEETAH_2.1).

    Features:
      - Exact MDS erasure recovery for 1 <= original_count,
        original_count + recovery_count <= 16,777,216 shards.
      - Unified engine suite combining:
          * Direct Cauchy Matrix / RAID-5 / RAID-6 fastpaths (N <= 65,536)
          * Native GF(2^8) Pruned LCH-AFFT (N <= 256)
          * Subfield-Collapsed PhiLCH16 over GF(2^16) (N <= 65,536)
          * Double-Subfield-Collapsed PhiLCH32 over GF(2^32) (N <= 16,777,216)
      - Lock-free lazy runtime CPU feature detection with bit-exact cross-ISA wire format:
          * x86-64 AVX-512F/BW/VL/DQ + GFNI, x86-64 AVX2 + GFNI,
            x86-64 AVX-512F/BW/VL/DQ (no GFNI), x86-64 AVX2 (no GFNI), x86-64 SSSE3,
            ARMv9 SVE2 + SHA3, ARMv8.2-A NEON + SHA3, ARMv8.0-A / ARM32 NEON,
            and portable scalar C++20 fallback on all architectures.
      - Zero dynamic heap allocations on hot paths via immutable lock-free
        CheetahPlan + caller-owned 64-byte aligned scratch workspace.
      - Optional shared or plan-managed topology-aware worker thread pool.

    Shard buffer & aliasing requirements:
      - shard_bytes must be > 0, <= SIZE_MAX / 4, and a multiple of
        cheetah_plan_granularity(plan) (1 for R == 0 and GF(2^8) plans,
        2 for GF(2^16) plans, 4 for GF(2^32) plans).
      - Caller data, parity, and delta shard pointers may have arbitrary 1-byte
        alignment (64-byte alignment is recommended for large-buffer non-temporal
        streaming stores).
      - Non-NULL workspace pointers MUST be aligned to CHEETAH_ALIGNMENT (64)
        bytes. Whenever cheetah_plan_scratch_bytes() reports *out_bytes == 0
        for an operation, workspace == NULL with workspace_bytes == 0 is valid.
      - Non-overlap contract: within any Cheetah call, all writable byte ranges —
        including writable output or in-place repaired shard buffers, workspace,
        out_valid, out_report, and out_report->error_indices — must be
        mutually non-overlapping and disjoint from plan, caller pointer/mask
        arrays, and every readable input shard buffer (read-only input shards may
        share backing storage, e.g. zero-page deduplication). Across concurrent
        calls on a shared const CheetahPlan*, each call must supply disjoint
        writable outputs and scratch workspace.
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

#define CHEETAH_VERSION_MAJOR 3u
#define CHEETAH_VERSION_MINOR 1u
#define CHEETAH_VERSION_PATCH 0u
#define CHEETAH_API_VERSION   2u
#define CHEETAH_HAS_SHARD_EC  1u

#define CHEETAH_MAX_SHARDS    16777216u
#define CHEETAH_ALIGNMENT     64u

/* Pass in CheetahOptions.spin_hold_us or cheetah_thread_pool_create() to disable
   worker idle spinning (0 us). Passing 0 uses the default 1,500 us spin hold. */
#define CHEETAH_SPIN_HOLD_OFF 0xFFFFFFFFu

/* Fixed-width 32-bit ABI enum contract (immune to C -fshort-enums). */
#if defined(__cplusplus) || defined(__swift__)
typedef enum CheetahResult : int32_t {
#else
typedef int32_t CheetahResult;
enum {
#endif
    CHEETAH_SUCCESS              =   0,
    CHEETAH_NEED_MORE_DATA       =  -1, /* More than recovery_count shards are erased. */
    CHEETAH_INVALID_ARGUMENT     =  -2, /* NULL pointer, overlapping buffers, or invalid option/flag. */
    CHEETAH_INVALID_COUNTS       =  -3, /* original_count == 0 or original + recovery > 16777216. */
    CHEETAH_INVALID_SIZE         =  -4, /* shard_bytes == 0, > SIZE_MAX/4, or not a multiple of plan granularity. */
    CHEETAH_BAD_ALIGNMENT        =  -5, /* Non-NULL workspace pointer not 64-byte aligned. */
    CHEETAH_WORKSPACE_TOO_SMALL  =  -6, /* Caller workspace smaller than required scratch bytes. */
    CHEETAH_UNSUPPORTED          =  -7, /* Requested engine or operation is unsupported for (K, R). */
    CHEETAH_PLATFORM_UNSUPPORTED =  -8, /* Explicitly requested cpu_isa is unavailable on host CPU. */
    CHEETAH_OUT_OF_MEMORY        =  -9, /* Dynamic allocation failed during plan or pool creation. */
    CHEETAH_INTERNAL_ERROR       = -10, /* Unexpected internal invariant failure. */
    CHEETAH_UNCORRECTABLE        = -11  /* Errors + erasures exceed correction radius or fail verification. */
#if defined(__cplusplus) || defined(__swift__)
} CheetahResult;
#else
};
#endif

/* Reed-Solomon engine selection (WIRE-FORMAT SELECTOR).
   WARNING — WIRE INCOMPATIBILITY OF EXPLICIT ENGINES:
     Unlike cpu_isa, num_threads, spin_hold_us, nt_policy, and hint_shard_bytes (which are
     purely local execution knobs), CheetahEngine selects the mathematical generator matrix:
       - Explicit engines (DIRECT, GF256_LCH, PHILCH16, PHILCH32) use DISTINCT generator matrices
         whenever R >= 3, or R == 2 with K >= 2 (only R == 0, R == 1 RAID-5 XOR, and degenerate
         K == 1, R == 2 coincide). Encoding with one explicit engine and decoding with a different
         resolved engine produces incompatible parity.
       - In GF(2^16) and GF(2^32) planar layouts, packet-tail plane packing depends on
         shard_bytes % packet_bytes, so cooperating peers MUST agree on both resolved engine and
         exact shard_bytes.
   FROZEN CANONICAL CHEETAH_ENGINE_AUTO MAPPING (K = original_count, R = recovery_count, N = K + R):
     CHEETAH_ENGINE_AUTO is permanently frozen across CHEETAH_2.x releases as a pure deterministic
     function of (K, R) independent of CPU ISA, thread count, or shard_bytes:
       - 1 <= N <= 256:
           * R == 0                         -> CHEETAH_ENGINE_DIRECT    (granularity = 1 B)
           * 1 <= R <= 4 or 1 <= K <= 4     -> CHEETAH_ENGINE_DIRECT    (granularity = 1 B)
           * R >= 5 and K >= 5              -> CHEETAH_ENGINE_GF256_LCH (granularity = 1 B)
       - 257 <= N <= 65,536:
           * R == 0                         -> CHEETAH_ENGINE_PHILCH16  (granularity = 1 B)
           * 1 <= R <= 2                    -> CHEETAH_ENGINE_DIRECT    (granularity = 2 B)
           * R >= 3                         -> CHEETAH_ENGINE_PHILCH16  (granularity = 2 B)
       - 65,537 <= N <= 16,777,216:
           * R == 0                         -> CHEETAH_ENGINE_PHILCH32  (granularity = 1 B)
           * R >= 1                         -> CHEETAH_ENGINE_PHILCH32  (granularity = 4 B)
     Long-lived archives and independently upgraded storage manifests SHOULD persist the resolved
     concrete engine returned by cheetah_plan_engine(plan) alongside (K, R, shard_bytes). */
#if defined(__cplusplus) || defined(__swift__)
typedef enum CheetahEngine : uint32_t {
#else
typedef uint32_t CheetahEngine;
enum {
#endif
    CHEETAH_ENGINE_AUTO      = 0, /* Canonical wire-invariant auto engine strictly from (K, R) (N <= 16777216). */
    CHEETAH_ENGINE_DIRECT    = 1, /* Direct Cauchy matrix / RAID-5 / RAID-6 fastpaths (N <= 65536). */
    CHEETAH_ENGINE_GF256_LCH = 2, /* Native GF(2^8) pruned LCH-AFFT (N <= 256). */
    CHEETAH_ENGINE_PHILCH16  = 3, /* Subfield-Collapsed Quadratic Tower LCH over GF(2^16) (N <= 65536). */
    CHEETAH_ENGINE_PHILCH32  = 4  /* Double-Subfield-Collapsed PhiLCH32 over GF(2^32) (N <= 16777216). */
#if defined(__cplusplus) || defined(__swift__)
} CheetahEngine;
#else
};
#endif

/* Hardware SIMD backend selection (all ISAs produce 100% bit-identical wire output). */
#if defined(__cplusplus) || defined(__swift__)
typedef enum CheetahCpuIsa : uint32_t {
#else
typedef uint32_t CheetahCpuIsa;
enum {
#endif
    CHEETAH_ISA_AUTO        = 0, /* Runtime-detected fastest ISA on host CPU (recommended). */
    CHEETAH_ISA_SCALAR      = 1, /* Portable scalar C++20 backend (available on all CPUs). */
    CHEETAH_ISA_SSSE3       = 2, /* x86-64 SSSE3 128-bit split-nibble LUT backend. */
    CHEETAH_ISA_AVX2        = 3, /* x86-64 AVX2 256-bit split-nibble LUT backend (no GFNI). */
    CHEETAH_ISA_AVX2_GFNI   = 4, /* x86-64 VEX AVX2 + VEX GFNI backend (256-bit, zero AVX-512). */
    CHEETAH_ISA_NEON        = 5, /* Baseline ARMv8.0-A / ARM32 NEON 128-bit split-nibble LUT backend. */
    CHEETAH_ISA_AVX512_GFNI = 6, /* x86-64 AVX-512F/BW/VL/DQ + GFNI backend (512-bit ZMM, 32 regs). */
    CHEETAH_ISA_AVX512      = 7, /* x86-64 AVX-512F/BW/VL/DQ split-nibble LUT backend (no GFNI). */
    CHEETAH_ISA_NEON_SHA3   = 8, /* ARMv8.2-A NEON + FEAT_SHA3 (EOR3 / BCAX) 128-bit backend. */
    CHEETAH_ISA_SVE2        = 9, /* ARMv9 SVE2 + FEAT_SHA3 VLA backend (128-bit .. 2048-bit). */
    CHEETAH_ISA_WASM_SIMD128 = 10 /* WebAssembly SIMD128 128-bit i8x16.swizzle split-nibble LUT backend. */
#if defined(__cplusplus) || defined(__swift__)
} CheetahCpuIsa;
#else
};
#endif

/* Non-temporal streaming store policy for large output slabs. */
#if defined(__cplusplus) || defined(__swift__)
typedef enum CheetahNtPolicy : uint32_t {
#else
typedef uint32_t CheetahNtPolicy;
enum {
#endif
    CHEETAH_NT_AUTO   = 0, /* Topology & LLC footprint heuristic (default). */
    CHEETAH_NT_OFF    = 1, /* Keep output lines cache-temporal (best when caller reads/hashes output immediately). */
    CHEETAH_NT_ALWAYS = 2  /* Force non-temporal streaming stores on 64B-aligned output slabs. */
#if defined(__cplusplus) || defined(__swift__)
} CheetahNtPolicy;
#else
};
#endif

/* Operation bitmask for cheetah_plan_scratch_bytes(). */
#define CHEETAH_OP_ENCODE   (1u << 0)
#define CHEETAH_OP_RECOVER  (1u << 1)
#define CHEETAH_OP_VERIFY   (1u << 2)
#define CHEETAH_OP_LOCATE   (1u << 3)
#define CHEETAH_OP_CORRECT  (1u << 4)
#define CHEETAH_OP_UPDATE   (1u << 5)
#define CHEETAH_OP_ALL      0x3Fu

/* Flags for cheetah_plan_recover(). */
#define CHEETAH_RECOVER_DATA_ONLY         0u        /* Recover erased original data shards [0..K-1] only. */
#define CHEETAH_RECOVER_ALL               1u        /* Recover all erased original and recovery shards [0..K+R-1]. */
/* Opt-in trusted-caller fastpath for cheetah_plan_recover() and cheetah_plan_correct():
   Skips the O(N log N) pairwise shard-pointer overlap check while still validating NULL pointers,
   64-byte workspace alignment/capacity, and s <= R. SAFETY: Caller MUST guarantee that all
   writable output / in-place healed shard spans and workspace are mutually non-overlapping and
   disjoint from all readable input shard buffers; violating this causes undefined aliasing corruption. */
#define CHEETAH_FLAG_PREVALIDATED         (1u << 7)

/* Flags for cheetah_plan_correct() and CheetahErrorReport.flags_out. */
#define CHEETAH_CORRECT_DATA_ONLY         0u /* Repair corrupted + recover erased original shards only (parities read-only). */
#define CHEETAH_CORRECT_ALL               1u /* Repair corrupted + recover erased original and recovery shards. */
#define CHEETAH_CORRECT_COLLABORATIVE_IRS 4u /* Opt-in multi-column collaborative irs-BM scrubbing up to e <= R - s - 1 random corruptions. */
#define CHEETAH_REPORT_TRUNCATED          1u /* CheetahErrorReport.flags_out bit 0: set iff num_errors > max_locations. */

/* Opaque lock-free reusable codec plan and optional shared worker thread pool. */
typedef struct CheetahPlan CheetahPlan;
typedef struct CheetahThreadPool CheetahThreadPool;

/* Output report for cheetah_plan_locate() and cheetah_plan_correct().
   Zero struct_size boilerplate: initialize error_indices and max_locations (may be NULL / 0). */
typedef struct CheetahErrorReport {
    uint32_t* error_indices; /* IN/OUT: buffer of >= max_locations uint32_t (required non-NULL when max_locations > 0). */
    uint32_t  max_locations; /* IN:     capacity of error_indices[]; may be 0. */
    uint32_t  num_errors;    /* OUT:    total unknown corrupted shard count found (full count even when truncated). */
    uint32_t  num_erasures;  /* OUT:    total known erased shard count s = s_D + s_P observed. */
    uint32_t  flags_out;     /* OUT:    bit 0 = CHEETAH_REPORT_TRUNCATED iff num_errors > max_locations; others 0. */
} CheetahErrorReport;

/* Compact 24-byte (64-bit) / 12-byte (32-bit) descriptor for cheetah_plan_update_parity():
     - old_data != NULL: replacement update (delta := old_data XOR new_data; both shard_bytes).
     - old_data == NULL: precomputed delta update (delta := new_data; shard_bytes). */
typedef struct CheetahParityUpdate {
    const void* old_data;       /* IN: old shard_bytes buffer for replacement, or NULL when new_data is precomputed XOR delta. */
    const void* new_data;       /* IN: required non-NULL shard_bytes buffer (new shard when old_data != NULL, else XOR delta). */
    uint32_t    original_index; /* IN: data shard index in [0, original_count). */
} CheetahParityUpdate;

/* Plan creation options (pass NULL to cheetah_plan_create() for defaults, or start from cheetah_options_default();
   note that zero-initializing `{0}` sets num_threads = 0 [auto-threaded], whereas cheetah_options_default() sets 1 [1T]).
   IMPORTANT (num_threads == 0 & hint_shard_bytes == 0):
     When pool == NULL and num_threads == 0, cheetah_plan_create() sizes and permanently caps the
     plan-owned worker pool against hint_shard_bytes, substituting 4096 B (4 KiB) when hint_shard_bytes == 0.
     To scale across larger shards with auto-threading, either set hint_shard_bytes to the maximum expected
     shard size or share an explicit CheetahThreadPool across plans via options->pool. */
typedef struct CheetahOptions {
    CheetahEngine      engine;           /* Wire-format engine policy (default: CHEETAH_ENGINE_AUTO; explicit engines are non-interchangeable for R >= 2). */
    CheetahCpuIsa      cpu_isa;          /* Local backend ISA override (default: CHEETAH_ISA_AUTO; 100% wire-invariant). */
    uint32_t           num_threads;      /* 1 = 1T (default), 0 = auto-tuned for hint_shard_bytes (4 KiB if 0), >1 = N threads (ignored when pool != NULL). */
    uint32_t           spin_hold_us;     /* 0 = default 1500 us, CHEETAH_SPIN_HOLD_OFF = 0 us (when pool == NULL). */
    CheetahNtPolicy    nt_policy;        /* Non-temporal store policy (default: CHEETAH_NT_AUTO). */
    uint32_t           hint_shard_bytes; /* Expected shard size hint (0 = dynamic per-call scratch, 4 KiB assumed for num_threads == 0 pool sizing). */
    CheetahThreadPool* pool;             /* Optional non-owned shared worker pool (NULL = plan-managed; must outlive plan). */
} CheetahOptions;

#if defined(__cplusplus) || (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L)
# ifdef __cplusplus
#  define CHEETAH_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
# else
#  define CHEETAH_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
# endif

CHEETAH_STATIC_ASSERT(sizeof(CheetahResult) == 4u, "CheetahResult ABI width must be 4 bytes");
CHEETAH_STATIC_ASSERT(sizeof(CheetahEngine) == 4u, "CheetahEngine ABI width must be 4 bytes");
CHEETAH_STATIC_ASSERT(sizeof(CheetahCpuIsa) == 4u, "CheetahCpuIsa ABI width must be 4 bytes");
CHEETAH_STATIC_ASSERT(sizeof(CheetahNtPolicy) == 4u, "CheetahNtPolicy ABI width must be 4 bytes");
CHEETAH_STATIC_ASSERT(sizeof(CheetahOptions) == (sizeof(void*) == 4u ? 28u : 32u),
                      "CheetahOptions ABI size must be 28B on ILP32 or 32B on LP64/LLP64");
CHEETAH_STATIC_ASSERT(offsetof(CheetahOptions, pool) == 24u,
                      "CheetahOptions.pool ABI offset must be 24");
CHEETAH_STATIC_ASSERT(sizeof(CheetahErrorReport) == (sizeof(void*) == 4u ? 20u : 24u),
                      "CheetahErrorReport ABI size must be 20B on ILP32 or 24B on LP64/LLP64");
CHEETAH_STATIC_ASSERT(sizeof(CheetahParityUpdate) == (sizeof(void*) == 4u ? 12u : 24u),
                      "CheetahParityUpdate ABI size must be 12B on ILP32 or 24B on LP64/LLP64");

# undef CHEETAH_STATIC_ASSERT
#endif

/* ============================================================================
   Runtime ISA Queries, Option Defaults, Aligned Allocation & Shared Thread Pool
   ============================================================================ */

CHEETAH_EXPORT CheetahCpuIsa cheetah_detected_isa(void);
CHEETAH_EXPORT CheetahOptions cheetah_options_default(void);
CHEETAH_EXPORT const char* cheetah_result_string(CheetahResult result);
CHEETAH_EXPORT const char* cheetah_engine_name(CheetahEngine engine);
CHEETAH_EXPORT const char* cheetah_isa_name(CheetahCpuIsa isa);
CHEETAH_EXPORT size_t cheetah_alignment(void);
CHEETAH_EXPORT void*  cheetah_alloc_aligned(size_t bytes);
CHEETAH_EXPORT void   cheetah_free_aligned(void* ptr);

CHEETAH_EXPORT CheetahResult cheetah_thread_pool_create(uint32_t num_threads,
                                                        uint32_t spin_hold_us,
                                                        CheetahThreadPool** out_pool);
CHEETAH_EXPORT void          cheetah_thread_pool_destroy(CheetahThreadPool* pool);
CHEETAH_EXPORT uint32_t      cheetah_thread_pool_num_threads(const CheetahThreadPool* pool);

/* ============================================================================
   Lock-Free Reusable Plan Lifecycle, Inspection & Unified Scratch Sizing
   ============================================================================ */

/* Create an immutable, thread-safe reusable plan for K = original_count (>= 1)
   data shards and R = recovery_count (>= 0, K + R <= CHEETAH_MAX_SHARDS) parity shards.
   - options:  optional pointer to CheetahOptions (pass NULL for cheetah_options_default()).
   - out_plan: required non-NULL output pointer; set to NULL on any error return. */
CHEETAH_EXPORT CheetahResult cheetah_plan_create(uint32_t original_count,
                                                 uint32_t recovery_count,
                                                 const CheetahOptions* options,
                                                 CheetahPlan** out_plan);

/* Destroy a plan created by cheetah_plan_create() (NULL-safe no-op). */
CHEETAH_EXPORT void cheetah_plan_destroy(CheetahPlan* plan);

CHEETAH_EXPORT CheetahEngine cheetah_plan_engine(const CheetahPlan* plan);
CHEETAH_EXPORT CheetahCpuIsa cheetah_plan_isa(const CheetahPlan* plan);
CHEETAH_EXPORT const char*   cheetah_plan_engine_detail(const CheetahPlan* plan);
CHEETAH_EXPORT uint32_t      cheetah_plan_original_count(const CheetahPlan* plan);
CHEETAH_EXPORT uint32_t      cheetah_plan_recovery_count(const CheetahPlan* plan);
CHEETAH_EXPORT uint32_t      cheetah_plan_num_threads(const CheetahPlan* plan);
/* Required byte-size divisor for shard_bytes (1 for GF(2^8), 2 for GF(2^16), 4 for GF(2^32)). */
CHEETAH_EXPORT size_t        cheetah_plan_granularity(const CheetahPlan* plan);

/* Compute the exact 64-byte-aligned workspace capacity (in bytes) required for any
   combination of operations in op_mask (non-zero bitwise OR of CHEETAH_OP_*) at shard_bytes.
   - shard_bytes: > 0, <= SIZE_MAX/4, and divisible by cheetah_plan_granularity(plan).
   - max_updates: maximum num_updates batch size when CHEETAH_OP_UPDATE is in op_mask
                  (must satisfy max_updates <= original_count; ignored otherwise).
   - out_bytes:   required non-NULL output pointer; set to 0 on error (may legitimately be 0
                  on success for 0-workspace operations such as RAID-5/Direct verify or R == 0 encode/recover/update). */
CHEETAH_EXPORT CheetahResult cheetah_plan_scratch_bytes(const CheetahPlan* plan,
                                                        size_t shard_bytes,
                                                        uint32_t op_mask,
                                                        uint32_t max_updates,
                                                        size_t* out_bytes);

/* ============================================================================
   Zero-Allocation Erasure Coding, Verification, Error Correction & Updates
   ----------------------------------------------------------------------------
   Common Execution & Atomicity Contracts (all 6 operations below):
   - Concurrency:  `plan` is immutable and lock-free across concurrent threads when each
                   concurrent call supplies its own disjoint `workspace` buffer.
   - Shard size:   `shard_bytes` must be > 0 and a multiple of cheetah_plan_granularity(plan)
                   (shard pointers themselves require only 1-byte alignment).
   - Scratch:      `workspace` must be CHEETAH_ALIGNMENT (64-byte) aligned with capacity
                   >= cheetah_plan_scratch_bytes(...) for the operation, and disjoint from
                   `plan`, pointer/descriptor arrays, and shard buffers (`workspace` may be
                   NULL iff `workspace_bytes == 0`).
   - Atomicity:    All destination shard buffers are pairwise-disjoint; on any error return
                   (`rc != CHEETAH_SUCCESS`), destination shard bytes are left unmodified.
   ============================================================================ */

/* Systematic Reed-Solomon encode:
   - original_data: required array of K non-NULL read-only pointers (each shard_bytes).
   - recovery_data: array of R non-NULL writable destination pointers (each shard_bytes;
                    may be NULL iff recovery_count == 0). */
CHEETAH_EXPORT CheetahResult cheetah_plan_encode(const CheetahPlan* plan,
                                                 size_t shard_bytes,
                                                 const void* const* original_data,
                                                 void* const* recovery_data,
                                                 void* workspace,
                                                 size_t workspace_bytes);

/* Erasure recovery in-place across N = K + R shards:
   - shards:        required array of N pointers ([0..K-1] data, [K..K+R-1] parity).
                    Surviving slots (`erased[i] == 0`) are read-only inputs (must be non-NULL).
                    Erased slots (`erased[i] != 0`) are writable outputs of shard_bytes; under
                    CHEETAH_RECOVER_DATA_ONLY, erased parity slots `shards[K..K+R-1]` are not
                    written and may be NULL.
   - erased:        required array of N bytes (`0` = surviving, any non-zero byte = erased);
                    total erased count s must satisfy s <= R (else CHEETAH_NEED_MORE_DATA).
   - recover_flags: CHEETAH_RECOVER_DATA_ONLY (0) or CHEETAH_RECOVER_ALL (1), optionally ORed
                    with CHEETAH_FLAG_PREVALIDATED. */
CHEETAH_EXPORT CheetahResult cheetah_plan_recover(const CheetahPlan* plan,
                                                  size_t shard_bytes,
                                                  void* const* shards,
                                                  const uint8_t* erased,
                                                  uint32_t recover_flags,
                                                  void* workspace,
                                                  size_t workspace_bytes);

/* Intact-stripe parity verification (read-only on all shards):
   - original_data: required array of K non-NULL read-only data pointers (each shard_bytes).
   - recovery_data: required array of R non-NULL read-only parity pointers (requires R >= 1;
                    returns CHEETAH_UNSUPPORTED when recovery_count == 0).
   - out_valid:     required non-NULL 1-byte output; on CHEETAH_SUCCESS, written to `1` when
                    all R parity shards match or `0` on parity mismatch. Left unmodified on
                    any error return (`rc != CHEETAH_SUCCESS`). */
CHEETAH_EXPORT CheetahResult cheetah_plan_verify(const CheetahPlan* plan,
                                                 size_t shard_bytes,
                                                 const void* const* original_data,
                                                 const void* const* recovery_data,
                                                 uint8_t* out_valid,
                                                 void* workspace,
                                                 size_t workspace_bytes);

/* Read-only bounded-distance errors-and-erasures locator (`2*e + s <= R`):
   Let `s` be the number of caller-declared erased shards (`erased != NULL && erased[i] != 0`;
   `s = 0` when `erased == NULL`) and `e` be the number of unknown corrupted non-erased shards
   (`erased == NULL || erased[i] == 0` whose bytes differ from the encoded codeword).
   Whenever `2*e + s <= R` (with valid arguments and workspace), `cheetah_plan_locate` is
   guaranteed to return `CHEETAH_SUCCESS` and uniquely locate all `e` corrupted shard indices.
   - shards:     required array of N = K + R read-only pointers; surviving slots must be
                 non-NULL (erased slots `erased[i] != 0` are ignored and may be NULL).
   - erased:     optional array of N bytes (`0` = present, non-zero = known erasure; pass
                 NULL when 0 erasures are present).
   - out_report: required non-NULL CheetahErrorReport receiving sorted corrupted shard indices
                 in [0, N), full `num_errors`, `num_erasures`, and CHEETAH_REPORT_TRUNCATED
                 if `num_errors > max_locations`. Returns CHEETAH_UNCORRECTABLE whenever no
                 codeword lies within the bounded-distance radius `2*e + s <= R` (if actual
                 corruptions exceed `floor((R - s)/2)` and land within radius of another valid
                 codeword, bounded-distance RS decoding resolves to that valid codeword). */
CHEETAH_EXPORT CheetahResult cheetah_plan_locate(const CheetahPlan* plan,
                                                 size_t shard_bytes,
                                                 const void* const* shards,
                                                 const uint8_t* erased,
                                                 CheetahErrorReport* out_report,
                                                 void* workspace,
                                                 size_t workspace_bytes);

/* In-place errors-and-erasures self-healing across N = K + R shards:
   Let `s` be the number of caller-declared erased shards (`erased != NULL && erased[i] != 0`;
   `s = 0` when `erased == NULL`) and `e` be the number of unknown corrupted non-erased shards.
   Whenever `2*e + s <= R` (with valid arguments and workspace), `cheetah_plan_correct` is
   guaranteed to return `CHEETAH_SUCCESS` and reconstruct the exact codeword bytes on every
   healed shard (`[0, K)` under `CHEETAH_CORRECT_DATA_ONLY`; `[0, N)` under `CHEETAH_CORRECT_ALL`).
   - shards:        required array of N pointers. Under CHEETAH_CORRECT_DATA_ONLY, surviving
                    shards are read, corrupted/erased data shards in [0, K) are healed in place
                    (must be writable), and erased parity slots in [K, N) may be NULL. Under
                    CHEETAH_CORRECT_ALL, all corrupted/erased shards in [0, N) are healed.
   - erased:        optional array of N bytes (`0` = present, non-zero = known erasure; NULL => all 0).
   - correct_flags: CHEETAH_CORRECT_DATA_ONLY (0) or CHEETAH_CORRECT_ALL (1), optionally ORed with:
                      * CHEETAH_CORRECT_COLLABORATIVE_IRS: opt-in multi-column interleaved RS
                        solver beyond bounded distance (`floor((R - s)/2) < e <= R - s - 1`) for
                        random multi-byte shard corruptions; requires full simultaneous key-equation
                        column rank and full-stripe syndrome verification before committing any write
                        (returns CHEETAH_UNCORRECTABLE with 0 shard mutations whenever ambiguous).
                        Without this flag, decoding enforces bounded-distance `2*e + s <= R`
                        (guaranteed exact recovery whenever `2*e + s <= R`, and returning
                        CHEETAH_UNCORRECTABLE whenever no codeword lies within distance
                        `floor((R - s)/2)` of the surviving stripe; as with any MDS RS code,
                        beyond-radius corruptions that fall within decoding radius of another valid
                        codeword can miscorrect to that codeword).
                      * CHEETAH_FLAG_PREVALIDATED: trusted-caller span prevalidation fastpath.
   - out_report:    optional CheetahErrorReport (may be NULL). */
CHEETAH_EXPORT CheetahResult cheetah_plan_correct(const CheetahPlan* plan,
                                                  size_t shard_bytes,
                                                  void* const* shards,
                                                  const uint8_t* erased,
                                                  uint32_t correct_flags,
                                                  CheetahErrorReport* out_report,
                                                  void* workspace,
                                                  size_t workspace_bytes);

/* Incremental parity update for 0 <= num_updates <= original_count data mutations:
   - updates:       array of num_updates CheetahParityUpdate descriptors (may be NULL iff
                    num_updates == 0). Unordered and duplicate `original_index` entries are
                    supported and compose linearly in array order (`old_data != NULL` applies
                    `old_data XOR new_data`; `old_data == NULL` applies precomputed delta
                    `new_data`).
   - recovery_data: array of R non-NULL read-modify-write parity pointers (each shard_bytes,
                    disjoint from all update source buffers and workspace; may be NULL iff R == 0). */
CHEETAH_EXPORT CheetahResult cheetah_plan_update_parity(const CheetahPlan* plan,
                                                        size_t shard_bytes,
                                                        const CheetahParityUpdate* updates,
                                                        uint32_t num_updates,
                                                        void* const* recovery_data,
                                                        void* workspace,
                                                        size_t workspace_bytes);

#ifdef __cplusplus
}
#endif

#endif /* CHEETAH_RS_H */
