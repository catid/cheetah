/* Pure C11 API compilation, -fshort-enums ABI, and contract test for CHEETAH_2.0. */

#include "cheetah.h"
#include "cheetah/scrub.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CHEETAH_VERSION_MAJOR == 3u, "CHEETAH_VERSION_MAJOR must be 3");
_Static_assert(CHEETAH_VERSION_MINOR == 1u, "CHEETAH_VERSION_MINOR must be 1");
_Static_assert(CHEETAH_VERSION_PATCH == 0u, "CHEETAH_VERSION_PATCH must be 0");
_Static_assert(CHEETAH_API_VERSION == 2u, "CHEETAH_API_VERSION must be 2");
_Static_assert(CHEETAH_HAS_SHARD_EC == 1u, "CHEETAH_HAS_SHARD_EC must be 1");
_Static_assert(CHEETAH_ALIGNMENT == 64u, "CHEETAH_ALIGNMENT must be 64");

/* Fixed 4-byte ABI width & exact struct layouts even under -fshort-enums. */
_Static_assert(sizeof(CheetahResult) == 4u, "CheetahResult must be 4 bytes");
_Static_assert(sizeof(CheetahEngine) == 4u, "CheetahEngine must be 4 bytes");
_Static_assert(sizeof(CheetahCpuIsa) == 4u, "CheetahCpuIsa must be 4 bytes");
_Static_assert(sizeof(CheetahNtPolicy) == 4u, "CheetahNtPolicy must be 4 bytes");

_Static_assert(CHEETAH_ENGINE_PHILCH16 == 3, "CHEETAH_ENGINE_PHILCH16 must be 3");
_Static_assert(CHEETAH_ENGINE_PHILCH32 == 4, "CHEETAH_ENGINE_PHILCH32 must be 4");
_Static_assert(CHEETAH_ISA_AVX512 == 7, "CHEETAH_ISA_AVX512 must be 7");
_Static_assert(CHEETAH_ISA_NEON_SHA3 == 8, "CHEETAH_ISA_NEON_SHA3 must be 8");
_Static_assert(CHEETAH_ISA_SVE2 == 9, "CHEETAH_ISA_SVE2 must be 9");

_Static_assert(sizeof(CheetahOptions) == (sizeof(void*) == 4u ? 28u : 32u),
               "CheetahOptions ABI size must be 28B on ILP32 or 32B on LP64/LLP64");
_Static_assert(offsetof(CheetahOptions, engine) == 0u, "engine offset");
_Static_assert(offsetof(CheetahOptions, cpu_isa) == 4u, "cpu_isa offset");
_Static_assert(offsetof(CheetahOptions, num_threads) == 8u, "num_threads offset");
_Static_assert(offsetof(CheetahOptions, spin_hold_us) == 12u, "spin_hold_us offset");
_Static_assert(offsetof(CheetahOptions, nt_policy) == 16u, "nt_policy offset");
_Static_assert(offsetof(CheetahOptions, hint_shard_bytes) == 20u, "hint_shard_bytes offset");
_Static_assert(offsetof(CheetahOptions, pool) == 24u, "pool offset");

_Static_assert(sizeof(CheetahErrorReport) == (sizeof(void*) == 4u ? 20u : 24u),
               "CheetahErrorReport ABI size must be 20B on ILP32 or 24B on LP64/LLP64");
_Static_assert(offsetof(CheetahErrorReport, error_indices) == 0u, "error_indices offset");
_Static_assert(offsetof(CheetahErrorReport, max_locations) == sizeof(void*), "max_locations offset");
_Static_assert(offsetof(CheetahErrorReport, num_errors) == sizeof(void*) + 4u, "num_errors offset");
_Static_assert(offsetof(CheetahErrorReport, num_erasures) == sizeof(void*) + 8u, "num_erasures offset");
_Static_assert(offsetof(CheetahErrorReport, flags_out) == sizeof(void*) + 12u, "flags_out offset");
_Static_assert(CHEETAH_OP_ALL == 0x3Fu, "CHEETAH_OP_ALL must be 0x3F");
_Static_assert(CHEETAH_FLAG_PREVALIDATED == 0x80u, "CHEETAH_FLAG_PREVALIDATED must be 0x80");

_Static_assert(sizeof(CheetahParityUpdate) == (sizeof(void*) == 4u ? 12u : 24u),
               "CheetahParityUpdate ABI size must be 12B on ILP32 or 24B on LP64/LLP64");
_Static_assert(offsetof(CheetahParityUpdate, old_data) == 0u, "old_data offset");
_Static_assert(offsetof(CheetahParityUpdate, new_data) == sizeof(void*), "new_data offset");
_Static_assert(offsetof(CheetahParityUpdate, original_index) == 2u * sizeof(void*), "original_index offset");

#define C11_CHECK(cond)                                                              \
    do {                                                                             \
        if (!(cond)) {                                                               \
            fprintf(stderr, "C11 FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            return 1;                                                                \
        }                                                                            \
    } while (0)

static void fill_shard(uint8_t* dst, size_t len, uint32_t seed) {
    uint32_t x = seed ^ 0x9E3779B9u;
    for (size_t i = 0u; i < len; ++i) {
        x ^= x << 13u;
        x ^= x >> 17u;
        x ^= x << 5u;
        dst[i] = (uint8_t)(x & 0xFFu);
    }
}

static CheetahErrorReport make_sentinel_report(uint32_t* indices, uint32_t max_locs) {
    CheetahErrorReport rep;
    rep.error_indices = indices;
    rep.max_locations = max_locs;
    rep.num_errors = 0xCAFEBABEu;
    rep.num_erasures = 0x12345678u;
    rep.flags_out = 0xA5A5A5A5u;
    return rep;
}

static int test_c11_shard_ec(void) {
    /* 1. DIRECT 10+1 (RAID-5): verify (out_valid=1/0), 1-err UNCORRECTABLE + 0 partial writes, 1-erasure recover */
    {
        const uint32_t K = 10u;
        const uint32_t R = 1u;
        const size_t S = 256u;
        uint8_t* orig[10];
        uint8_t* rec[1];
        uint8_t* out0;
        const void* c_orig[10];
        const void* c_rec[1];
        const void* shards_ro[11];
        void* shards_rw[11];
        void* m_rec[1];

        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_DIRECT;
        CheetahPlan* plan = NULL;
        C11_CHECK(cheetah_plan_create(K, R, &opts, &plan) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_engine(plan) == CHEETAH_ENGINE_DIRECT);

        size_t enc_ws_b = 99u, rec_ws_b = 99u, ver_ws_b = 99u, cor_ws_b = 0u;
        C11_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ENCODE, 0u, &enc_ws_b) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_RECOVER, 0u, &rec_ws_b) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_VERIFY, 0u, &ver_ws_b) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &cor_ws_b) ==
                  CHEETAH_SUCCESS);
        /* Direct N <= 256 plans require 0 bytes of scratch for verify (and 64 B for 10+1 encode/recover, 0 B staging prefix)! */
        C11_CHECK(ver_ws_b == 0u && enc_ws_b > 0u && rec_ws_b == enc_ws_b && cor_ws_b > 0u);
        size_t max_ws_b = cor_ws_b > enc_ws_b ? cor_ws_b : enc_ws_b;
        void* ws = cheetah_alloc_aligned(max_ws_b);
        C11_CHECK(ws != NULL);

        for (uint32_t i = 0u; i < K; ++i) {
            orig[i] = (uint8_t*)cheetah_alloc_aligned(S);
            C11_CHECK(orig[i] != NULL);
            fill_shard(orig[i], S, 100u + i);
            c_orig[i] = orig[i];
            shards_ro[i] = orig[i];
            shards_rw[i] = orig[i];
        }
        rec[0] = (uint8_t*)cheetah_alloc_aligned(S);
        out0 = (uint8_t*)cheetah_alloc_aligned(S);
        C11_CHECK(rec[0] != NULL && out0 != NULL);
        c_rec[0] = rec[0];
        m_rec[0] = rec[0];
        shards_ro[K] = rec[0];
        shards_rw[K] = rec[0];

        C11_CHECK(cheetah_plan_encode(plan, S, c_orig, m_rec, ws, enc_ws_b) == CHEETAH_SUCCESS);

        uint8_t valid = 0u;
        /* Zero-scratch verify (workspace == NULL, workspace_bytes == 0) */
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, &valid, NULL, 0u) == CHEETAH_SUCCESS);
        C11_CHECK(valid == 1u);

        /* Flip 1 bit -> verify succeeds with valid == 0; locate & correct return UNCORRECTABLE with 0 writes */
        orig[3][19] ^= 0x40u;
        uint8_t snap3[256];
        memcpy(snap3, orig[3], S);
        valid = 1u;
        /* Zero-scratch verify (workspace == NULL, workspace_bytes == 0) */
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, &valid, NULL, 0u) == CHEETAH_SUCCESS);
        C11_CHECK(valid == 0u);

        uint32_t locs[4] = {0xDEADu, 0xDEADu, 0xDEADu, 0xDEADu};
        CheetahErrorReport rep = make_sentinel_report(locs, 4u);
        C11_CHECK(cheetah_plan_locate(plan, S, shards_ro, NULL, &rep, ws, cor_ws_b) == CHEETAH_UNCORRECTABLE);
        C11_CHECK(rep.num_errors == 0u && rep.num_erasures == 0u && rep.flags_out == 0u);
        C11_CHECK(locs[0] == 0xDEADu);

        rep = make_sentinel_report(locs, 4u);
        C11_CHECK(cheetah_plan_correct(plan, S, shards_rw, NULL, CHEETAH_CORRECT_ALL, &rep, ws, cor_ws_b) ==
                  CHEETAH_UNCORRECTABLE);
        C11_CHECK(memcmp(orig[3], snap3, S) == 0);

        /* Restore shard 3, erase shard 3, recover with caller workspace */
        orig[3][19] ^= 0x40u;
        uint8_t erased[11];
        memset(erased, 0, sizeof(erased));
        erased[3] = 1u;
        memset(out0, 0xAA, S);
        shards_rw[3] = out0;
        C11_CHECK(cheetah_plan_recover(plan, S, shards_rw, erased, CHEETAH_RECOVER_DATA_ONLY, ws, rec_ws_b) ==
                  CHEETAH_SUCCESS);
        C11_CHECK(memcmp(out0, orig[3], S) == 0);

        cheetah_free_aligned(out0);
        cheetah_free_aligned(rec[0]);
        for (uint32_t i = 0u; i < K; ++i) cheetah_free_aligned(orig[i]);
        cheetah_free_aligned(ws);
        cheetah_plan_destroy(plan);
    }

    /* 2. AUTO 10+6 (GF256_LCH): bounded-distance e=3 + collaborative IRS e=5 (2e > R!) */
    {
        const uint32_t K = 10u;
        const uint32_t R = 6u;
        const uint32_t N = 16u;
        const size_t S = 256u;
        uint8_t* buf[16];
        uint8_t* ref[16];
        const void* c_orig[10];
        void* m_rec[6];
        const void* shards_ro[16];
        void* shards_rw[16];

        CheetahPlan* plan = NULL;
        C11_CHECK(cheetah_plan_create(K, R, NULL, &plan) == CHEETAH_SUCCESS);
        /* C-16: AUTO 10+6 must resolve strictly to CHEETAH_ENGINE_GF256_LCH */
        C11_CHECK(cheetah_plan_engine(plan) == CHEETAH_ENGINE_GF256_LCH);
        size_t all_ws = 0u;
        C11_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ALL, K, &all_ws) == CHEETAH_SUCCESS);
        void* ws = (all_ws > 0u) ? cheetah_alloc_aligned(all_ws) : NULL;
        C11_CHECK(ws != NULL || all_ws == 0u);

        for (uint32_t i = 0u; i < N; ++i) {
            buf[i] = (uint8_t*)cheetah_alloc_aligned(S);
            ref[i] = (uint8_t*)cheetah_alloc_aligned(S);
            C11_CHECK(buf[i] != NULL && ref[i] != NULL);
            if (i < K) {
                fill_shard(buf[i], S, 300u + i);
                c_orig[i] = buf[i];
            } else {
                m_rec[i - K] = buf[i];
            }
            shards_ro[i] = buf[i];
            shards_rw[i] = buf[i];
        }
        C11_CHECK(cheetah_plan_encode(plan, S, c_orig, m_rec, ws, all_ws) == CHEETAH_SUCCESS);
        for (uint32_t i = 0u; i < N; ++i) memcpy(ref[i], buf[i], S);

        /* Corrupt 3 shards (2e = 6 <= R): locate + correct ALL */
        const uint32_t bad3[3] = {1u, 7u, 13u};
        for (int t = 0; t < 3; ++t) {
            for (size_t b = 0u; b < S; ++b) buf[bad3[t]][b] ^= (uint8_t)(0x31u + t * 17 + b);
        }
        uint32_t locs[8];
        CheetahErrorReport rep = make_sentinel_report(locs, 8u);
        C11_CHECK(cheetah_plan_locate(plan, S, shards_ro, NULL, &rep, ws, all_ws) == CHEETAH_SUCCESS);
        C11_CHECK(rep.num_errors == 3u && rep.num_erasures == 0u);
        C11_CHECK(locs[0] == 1u && locs[1] == 7u && locs[2] == 13u);

        rep = make_sentinel_report(locs, 8u);
        C11_CHECK(cheetah_plan_correct(plan, S, shards_rw, NULL, CHEETAH_CORRECT_ALL, &rep, ws, all_ws) ==
                  CHEETAH_SUCCESS);
        for (uint32_t i = 0u; i < N; ++i) C11_CHECK(memcmp(buf[i], ref[i], S) == 0);

        /* Corrupt 5 shards (e = 5 = R - 1 > R/2): standard correct returns UNCORRECTABLE
           with 0 buffer mutations, while CHEETAH_CORRECT_COLLABORATIVE_IRS recovers all 5! */
        const uint32_t bad5[5] = {0u, 2u, 5u, 9u, 14u};
        uint8_t snap5[16][256];
        for (int t = 0; t < 5; ++t) {
            fill_shard(buf[bad5[t]], S, 9000u + (uint32_t)t * 77u);
        }
        for (uint32_t i = 0u; i < N; ++i) memcpy(snap5[i], buf[i], S);
        rep = make_sentinel_report(locs, 8u);
        C11_CHECK(cheetah_plan_correct(plan, S, shards_rw, NULL, CHEETAH_CORRECT_ALL, &rep, ws, all_ws) ==
                  CHEETAH_UNCORRECTABLE);
        for (uint32_t i = 0u; i < N; ++i) C11_CHECK(memcmp(buf[i], snap5[i], S) == 0);

        rep = make_sentinel_report(locs, 8u);
        C11_CHECK(cheetah_plan_correct(plan, S, shards_rw, NULL,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                       &rep, ws, all_ws) == CHEETAH_SUCCESS);
        C11_CHECK(rep.num_errors == 5u);
        for (uint32_t i = 0u; i < N; ++i) C11_CHECK(memcmp(buf[i], ref[i], S) == 0);

        /* C-18 collaborative failure atomicity: rank-deficient single-lane 5-error corruption
           (only byte 7 corrupted across 5 shards -> 1 nonzero column, rank < 5) and 6-error
           over-radius corruption must both return CHEETAH_UNCORRECTABLE with 0 shard mutations! */
        for (int t = 0; t < 5; ++t) {
            buf[bad5[t]][7] ^= (uint8_t)(0x55u + (uint32_t)t * 19u);
        }
        for (uint32_t i = 0u; i < N; ++i) memcpy(snap5[i], buf[i], S);
        rep = make_sentinel_report(locs, 8u);
        C11_CHECK(cheetah_plan_correct(plan, S, shards_rw, NULL,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                       &rep, ws, all_ws) == CHEETAH_UNCORRECTABLE);
        for (uint32_t i = 0u; i < N; ++i) C11_CHECK(memcmp(buf[i], snap5[i], S) == 0);
        for (uint32_t i = 0u; i < N; ++i) memcpy(buf[i], ref[i], S);

        const uint32_t bad6[6] = {0u, 1u, 3u, 6u, 11u, 15u};
        for (int t = 0; t < 6; ++t) {
            fill_shard(buf[bad6[t]], S, 9500u + (uint32_t)t * 53u);
        }
        for (uint32_t i = 0u; i < N; ++i) memcpy(snap5[i], buf[i], S);
        rep = make_sentinel_report(locs, 8u);
        C11_CHECK(cheetah_plan_correct(plan, S, shards_rw, NULL,
                                       CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS,
                                       &rep, ws, all_ws) == CHEETAH_UNCORRECTABLE);
        for (uint32_t i = 0u; i < N; ++i) C11_CHECK(memcmp(buf[i], snap5[i], S) == 0);

        for (uint32_t i = 0u; i < N; ++i) {
            cheetah_free_aligned(buf[i]);
            cheetah_free_aligned(ref[i]);
        }
        cheetah_free_aligned(ws);
        cheetah_plan_destroy(plan);
    }

    return 0;
}

static int test_c11_arbitrary_granularity_and_misaligned_shards(void) {
    /* 1. GF(2^8) 6+3 at S = 923 B with +3 B unaligned shard pointers */
    {
        CheetahPlan* p8 = NULL;
        C11_CHECK(cheetah_plan_create(6u, 3u, NULL, &p8) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_granularity(p8) == 1u);
        const size_t S = 923u;
        size_t ws_b = 0u;
        C11_CHECK(cheetah_plan_scratch_bytes(p8, S, CHEETAH_OP_ALL, 6u, &ws_b) == CHEETAH_SUCCESS);
        void* ws = (ws_b > 0u) ? cheetah_alloc_aligned(ws_b) : NULL;
        C11_CHECK(ws != NULL || ws_b == 0u);

        uint8_t* raw[9];
        const void* oc[6];
        void* rm[3];
        const void* rc[3];
        void* shards[9];
        for (uint32_t i = 0u; i < 9u; ++i) {
            raw[i] = (uint8_t*)cheetah_alloc_aligned(S + 16u);
            C11_CHECK(raw[i] != NULL);
            uint8_t* p = raw[i] + 3u;
            if (i < 6u) {
                fill_shard(p, S, 500u + i);
                oc[i] = p;
            } else {
                rm[i - 6u] = p;
                rc[i - 6u] = p;
            }
            shards[i] = p;
        }
        C11_CHECK(cheetah_plan_encode(p8, S, oc, rm, ws, ws_b) == CHEETAH_SUCCESS);
        uint8_t valid = 0u;
        C11_CHECK(cheetah_plan_verify(p8, S, oc, rc, &valid, ws, ws_b) == CHEETAH_SUCCESS && valid == 1u);

        uint8_t* out_raw = (uint8_t*)cheetah_alloc_aligned(S + 16u);
        C11_CHECK(out_raw != NULL);
        uint8_t* out_p = out_raw + 7u;
        uint8_t erased[9] = {0, 0, 1, 0, 0, 0, 0, 1, 0};
        shards[2] = out_p;
        shards[7] = NULL;
        C11_CHECK(cheetah_plan_recover(p8, S, shards, erased, CHEETAH_RECOVER_DATA_ONLY, ws, ws_b) ==
                  CHEETAH_SUCCESS);
        C11_CHECK(memcmp(out_p, raw[2] + 3u, S) == 0);

        cheetah_free_aligned(out_raw);
        for (uint32_t i = 0u; i < 9u; ++i) cheetah_free_aligned(raw[i]);
        cheetah_free_aligned(ws);
        cheetah_plan_destroy(p8);
    }

    /* 2. GF(2^16) PHILCH16 260+8: granularity == 2, S = 63 rejected, S = 66 accepted */
    {
        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_PHILCH16;
        CheetahPlan* p16 = NULL;
        C11_CHECK(cheetah_plan_create(260u, 8u, &opts, &p16) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_engine(p16) == CHEETAH_ENGINE_PHILCH16);
        C11_CHECK(cheetah_plan_granularity(p16) == 2u);
        size_t ws_b = 0u;
        C11_CHECK(cheetah_plan_scratch_bytes(p16, 63u, CHEETAH_OP_ENCODE, 0u, &ws_b) == CHEETAH_INVALID_SIZE);
        C11_CHECK(cheetah_plan_scratch_bytes(p16, 66u, CHEETAH_OP_ENCODE, 0u, &ws_b) == CHEETAH_SUCCESS && ws_b > 0u);
        cheetah_plan_destroy(p16);
    }

    /* 3. GF(2^32) PHILCH32 65537+2: granularity == 4, S = 66 rejected, S = 68 accepted */
    {
        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_PHILCH32;
        CheetahPlan* p32 = NULL;
        C11_CHECK(cheetah_plan_create(65537u, 2u, &opts, &p32) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_engine(p32) == CHEETAH_ENGINE_PHILCH32);
        C11_CHECK(cheetah_plan_granularity(p32) == 4u);
        size_t ws_b = 0u;
        C11_CHECK(cheetah_plan_scratch_bytes(p32, 66u, CHEETAH_OP_ENCODE, 0u, &ws_b) == CHEETAH_INVALID_SIZE);
        C11_CHECK(cheetah_plan_scratch_bytes(p32, 68u, CHEETAH_OP_ENCODE, 0u, &ws_b) == CHEETAH_SUCCESS && ws_b > 0u);
        cheetah_plan_destroy(p32);
    }

    return 0;
}

static int test_c11_adversarial_misuse(void) {
    C11_CHECK(cheetah_alignment() == 64u);
    C11_CHECK(cheetah_alloc_aligned(0u) == NULL);
    cheetah_free_aligned(NULL);
    cheetah_plan_destroy(NULL);
    cheetah_thread_pool_destroy(NULL);
    C11_CHECK(cheetah_thread_pool_num_threads(NULL) == 0u);
    C11_CHECK(cheetah_thread_pool_create(2u, 0u, NULL) == CHEETAH_INVALID_ARGUMENT);

    CheetahPlan* p = NULL;
    C11_CHECK(cheetah_plan_create(0u, 2u, NULL, &p) == CHEETAH_INVALID_COUNTS && p == NULL);
    C11_CHECK(cheetah_plan_create(4u, 2u, NULL, NULL) == CHEETAH_INVALID_ARGUMENT);

    /* Padding-byte poison immunity under -fshort-enums */
    CheetahOptions poisoned;
    memset(&poisoned, 0xA5, sizeof(poisoned));
    poisoned.engine = CHEETAH_ENGINE_AUTO;
    poisoned.cpu_isa = CHEETAH_ISA_AUTO;
    poisoned.num_threads = 1u;
    poisoned.spin_hold_us = CHEETAH_SPIN_HOLD_OFF;
    poisoned.nt_policy = CHEETAH_NT_AUTO;
    poisoned.hint_shard_bytes = 64u;
    poisoned.pool = NULL;
    C11_CHECK(cheetah_plan_create(4u, 2u, &poisoned, &p) == CHEETAH_SUCCESS && p != NULL);

    uint8_t* raw = (uint8_t*)cheetah_alloc_aligned(4096u);
    C11_CHECK(raw != NULL);
    const void* oc[4] = {raw, raw + 64, raw + 128, raw + 192};
    void* rm[2] = {raw + 256, raw + 320};
    /* Misaligned workspace (+8) rejected */
    C11_CHECK(cheetah_plan_encode(p, 64u, oc, rm, raw + 512 + 8, 1024u) == CHEETAH_BAD_ALIGNMENT);
    /* Output overlapping input rejected */
    rm[0] = raw + 64;
    C11_CHECK(cheetah_plan_encode(p, 64u, oc, rm, raw + 512, 1024u) == CHEETAH_INVALID_ARGUMENT);

    cheetah_free_aligned(raw);
    cheetah_plan_destroy(p);
    return 0;
}

int main(void) {
    const CheetahCpuIsa host_isa = cheetah_detected_isa();
    C11_CHECK(cheetah_isa_name(host_isa) != NULL);
    C11_CHECK(cheetah_engine_name(CHEETAH_ENGINE_PHILCH16) != NULL);
    C11_CHECK(cheetah_engine_name(CHEETAH_ENGINE_PHILCH32) != NULL);
    C11_CHECK(cheetah_result_string(CHEETAH_SUCCESS) != NULL);

    /* Shared external CheetahThreadPool across multiple plans */
    CheetahThreadPool* shared_pool = NULL;
    C11_CHECK(cheetah_thread_pool_create(2u, CHEETAH_SPIN_HOLD_OFF, &shared_pool) == CHEETAH_SUCCESS);
#if defined(__wasm__)
    const uint32_t expected_threads = 1u;
# if defined(CHEETAH_HAS_WASM_SIMD128)
    C11_CHECK(host_isa == CHEETAH_ISA_WASM_SIMD128);
    C11_CHECK(strcmp(cheetah_isa_name(host_isa), "WASM_SIMD128") == 0);
# else
    C11_CHECK(host_isa == CHEETAH_ISA_SCALAR);
# endif
#else
    const uint32_t expected_threads = 2u;
#endif
    C11_CHECK(cheetah_thread_pool_num_threads(shared_pool) == expected_threads);

    const uint32_t K = 12u;
    const uint32_t R = 4u;
    const size_t S = 1024u;

    CheetahOptions opts = cheetah_options_default();
    opts.cpu_isa = host_isa;
    opts.pool = shared_pool;
    opts.hint_shard_bytes = (uint32_t)S;

    CheetahPlan* plan = NULL;
    CheetahPlan* plan2 = NULL;
    C11_CHECK(cheetah_plan_create(K, R, &opts, &plan) == CHEETAH_SUCCESS);
    C11_CHECK(cheetah_plan_create(8u, 2u, &opts, &plan2) == CHEETAH_SUCCESS);
    C11_CHECK(cheetah_plan_isa(plan) == host_isa);
    C11_CHECK(cheetah_plan_num_threads(plan) == expected_threads);
    C11_CHECK(cheetah_plan_num_threads(plan2) == expected_threads);
    C11_CHECK(cheetah_plan_engine_detail(plan) != NULL);

    size_t ws_bytes = 0u;
    C11_CHECK(cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, &ws_bytes) ==
              CHEETAH_SUCCESS);
    void* ws = (ws_bytes > 0u) ? cheetah_alloc_aligned(ws_bytes) : NULL;
    C11_CHECK(ws != NULL || ws_bytes == 0u);

    uint8_t* orig[12];
    uint8_t* rec[4];
    uint8_t* out[16];
    const void* orig_ptrs[12];
    void* rec_ptrs[4];
    void* shards[16];
    uint8_t erased[16];
    memset(erased, 0, sizeof(erased));

    for (uint32_t i = 0u; i < K; ++i) {
        orig[i] = (uint8_t*)cheetah_alloc_aligned(S);
        out[i] = (uint8_t*)cheetah_alloc_aligned(S);
        C11_CHECK(orig[i] != NULL && out[i] != NULL);
        fill_shard(orig[i], S, i + 1u);
        orig_ptrs[i] = orig[i];
        shards[i] = orig[i];
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rec[r] = (uint8_t*)cheetah_alloc_aligned(S);
        out[K + r] = (uint8_t*)cheetah_alloc_aligned(S);
        C11_CHECK(rec[r] != NULL && out[K + r] != NULL);
        rec_ptrs[r] = rec[r];
        shards[K + r] = rec[r];
    }

    C11_CHECK(cheetah_plan_encode(plan, S, orig_ptrs, rec_ptrs, ws, ws_bytes) == CHEETAH_SUCCESS);

    /* Erase 3 data shards + 1 parity shard and recover ALL (plus PREVALIDATED flag) */
    const uint32_t lost_all[4] = {1u, 6u, 11u, K + 2u};
    for (int k = 0; k < 4; ++k) {
        const uint32_t idx = lost_all[k];
        erased[idx] = 1u;
        memset(out[idx], 0xCC, S);
        shards[idx] = out[idx];
    }
    C11_CHECK(cheetah_plan_recover(plan, S, shards, erased,
                                   CHEETAH_RECOVER_ALL | CHEETAH_FLAG_PREVALIDATED,
                                   ws, ws_bytes) == CHEETAH_SUCCESS);
    for (int k = 0; k < 4; ++k) {
        const uint32_t idx = lost_all[k];
        const uint8_t* expected = (idx < K) ? orig[idx] : rec[idx - K];
        C11_CHECK(memcmp(out[idx], expected, S) == 0);
    }

    cheetah_free_aligned(ws);
    cheetah_plan_destroy(plan2);
    cheetah_plan_destroy(plan);
    cheetah_thread_pool_destroy(shared_pool);
    for (uint32_t i = 0u; i < K; ++i) {
        cheetah_free_aligned(orig[i]);
        cheetah_free_aligned(out[i]);
    }
    for (uint32_t r = 0u; r < R; ++r) {
        cheetah_free_aligned(rec[r]);
        cheetah_free_aligned(out[K + r]);
    }

    if (test_c11_shard_ec() != 0) return 1;
    if (test_c11_arbitrary_granularity_and_misaligned_shards() != 0) return 1;
    if (test_c11_adversarial_misuse() != 0) return 1;

    /* Unsorted + duplicate-index mixed REPLACE / DELTA cheetah_plan_update_parity */
    {
        CheetahPlan* uplan = NULL;
        C11_CHECK(cheetah_plan_create(8u, 4u, NULL, &uplan) == CHEETAH_SUCCESS);
        size_t uws_b = 99u, ews_b = 0u;
        C11_CHECK(cheetah_plan_scratch_bytes(uplan, 256u, CHEETAH_OP_UPDATE, 4u, &uws_b) == CHEETAH_SUCCESS);
        C11_CHECK(uws_b == 0u);
        C11_CHECK(cheetah_plan_scratch_bytes(uplan, 256u, CHEETAH_OP_ENCODE, 0u, &ews_b) == CHEETAH_SUCCESS);
        void* ews = (ews_b > 0u) ? cheetah_alloc_aligned(ews_b) : NULL;
        C11_CHECK(ews != NULL || ews_b == 0u);

        uint8_t* ud[8];
        uint8_t* up[4];
        uint8_t* up_ref[4];
        const void* ud_c[8];
        void* up_m[4];
        void* up_ref_m[4];
        uint8_t* old1 = (uint8_t*)cheetah_alloc_aligned(256u);
        uint8_t* new1 = (uint8_t*)cheetah_alloc_aligned(256u);
        uint8_t* old6 = (uint8_t*)cheetah_alloc_aligned(256u);
        uint8_t* new6 = (uint8_t*)cheetah_alloc_aligned(256u);
        uint8_t* dlt1 = (uint8_t*)cheetah_alloc_aligned(256u);
        uint8_t* dlt4 = (uint8_t*)cheetah_alloc_aligned(256u);
        C11_CHECK(old1 != NULL && new1 != NULL && old6 != NULL && new6 != NULL && dlt1 != NULL && dlt4 != NULL);
        for (uint32_t i = 0u; i < 8u; ++i) {
            ud[i] = (uint8_t*)cheetah_alloc_aligned(256u);
            C11_CHECK(ud[i] != NULL);
            fill_shard(ud[i], 256u, 100u + i);
            ud_c[i] = ud[i];
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            up[r] = (uint8_t*)cheetah_alloc_aligned(256u);
            up_ref[r] = (uint8_t*)cheetah_alloc_aligned(256u);
            C11_CHECK(up[r] != NULL && up_ref[r] != NULL);
            up_m[r] = up[r];
            up_ref_m[r] = up_ref[r];
        }
        C11_CHECK(cheetah_plan_encode(uplan, 256u, ud_c, up_m, ews, ews_b) ==
                  CHEETAH_SUCCESS);

        /* Build unsorted batch [index=6 REPLACE, index=1 REPLACE, index=4 DELTA, index=1 DELTA (duplicate!)] */
        memcpy(old6, ud[6], 256u);
        fill_shard(new6, 256u, 666u);
        memcpy(ud[6], new6, 256u);

        memcpy(old1, ud[1], 256u);
        fill_shard(new1, 256u, 777u);
        memcpy(ud[1], new1, 256u);

        fill_shard(dlt4, 256u, 888u);
        for (size_t b = 0u; b < 256u; ++b) ud[4][b] ^= dlt4[b];

        fill_shard(dlt1, 256u, 999u);
        for (size_t b = 0u; b < 256u; ++b) ud[1][b] ^= dlt1[b];

        CheetahParityUpdate batch[4];
        batch[0].old_data = old6; batch[0].new_data = new6; batch[0].original_index = 6u;
        batch[1].old_data = old1; batch[1].new_data = new1; batch[1].original_index = 1u;
        batch[2].old_data = NULL; batch[2].new_data = dlt4; batch[2].original_index = 4u;
        batch[3].old_data = NULL; batch[3].new_data = dlt1; batch[3].original_index = 1u;

        C11_CHECK(cheetah_plan_update_parity(uplan, 256u, batch, 4u, up_m, NULL, 0u) ==
                  CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_encode(uplan, 256u, ud_c, up_ref_m, ews, ews_b) ==
                  CHEETAH_SUCCESS);
        for (uint32_t r = 0u; r < 4u; ++r) {
            C11_CHECK(memcmp(up[r], up_ref[r], 256u) == 0);
        }

        cheetah_free_aligned(ews);
        cheetah_free_aligned(old1); cheetah_free_aligned(new1);
        cheetah_free_aligned(old6); cheetah_free_aligned(new6);
        cheetah_free_aligned(dlt1); cheetah_free_aligned(dlt4);
        for (uint32_t i = 0u; i < 8u; ++i) cheetah_free_aligned(ud[i]);
        for (uint32_t r = 0u; r < 4u; ++r) {
            cheetah_free_aligned(up[r]);
            cheetah_free_aligned(up_ref[r]);
        }
        cheetah_plan_destroy(uplan);
    }

    /* CHEETAH_2.1 sub-block witness & scrub pure-C11 contract smoke check */
    {
        CheetahOptions sopts = cheetah_options_default();
        CheetahPlan* splan = NULL;
        size_t sws_bytes = 0u;
        C11_CHECK(cheetah_plan_create(4u, 2u, &sopts, &splan) == CHEETAH_SUCCESS && splan != NULL);
        C11_CHECK(cheetah_plan_scrub_scratch_bytes(splan, 4096u, 0u, CHEETAH_SCRUB_DEFAULT, &sws_bytes) == CHEETAH_SUCCESS);
        C11_CHECK(sws_bytes > 0u && (sws_bytes % 64u) == 0u);
        cheetah_plan_destroy(splan);
    }

    printf("cheetah_c11_api_test: PASS (ISA=%s, v%u.%u.%u, ABI=%u)\n",
           cheetah_isa_name(host_isa),
           CHEETAH_VERSION_MAJOR, CHEETAH_VERSION_MINOR, CHEETAH_VERSION_PATCH,
           CHEETAH_API_VERSION);
    return 0;
}
