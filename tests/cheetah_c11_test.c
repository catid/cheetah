/* Pure C11 API compilation and smoke test for include/cheetah.h (including v1.1 Shard-EC). */

#include "cheetah.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CHEETAH_VERSION_MAJOR == 2u, "CHEETAH_VERSION_MAJOR must be 2");
_Static_assert(CHEETAH_VERSION_MINOR == 2u, "CHEETAH_VERSION_MINOR must be 2");
_Static_assert(sizeof(CheetahUpdateKind) == 4u, "CheetahUpdateKind must be 4 bytes");
_Static_assert(sizeof(CheetahParityUpdate) == (sizeof(void*) == 4u ? 32u : 48u),
               "CheetahParityUpdate ABI size must be 32B on ILP32 or 48B on LP64/LLP64");
_Static_assert(offsetof(CheetahParityUpdate, struct_size) == 0u, "struct_size offset");
_Static_assert(offsetof(CheetahParityUpdate, original_index) == sizeof(size_t), "original_index offset");
_Static_assert(offsetof(CheetahParityUpdate, kind) == sizeof(size_t) + 4u, "kind offset");
_Static_assert(offsetof(CheetahParityUpdate, flags) == sizeof(size_t) + 8u, "flags offset");
_Static_assert(offsetof(CheetahParityUpdate, reserved) == sizeof(size_t) + 12u, "reserved offset");
_Static_assert(offsetof(CheetahParityUpdate, old_data) == sizeof(size_t) + 16u, "old_data offset");
_Static_assert(offsetof(CheetahParityUpdate, new_data) == sizeof(size_t) + 16u + sizeof(void*), "new_data offset");
_Static_assert(offsetof(CheetahParityUpdate, delta) == sizeof(size_t) + 16u + 2u * sizeof(void*), "delta offset");
_Static_assert(CHEETAH_API_VERSION == 2u, "CHEETAH_API_VERSION must be 2");
_Static_assert(CHEETAH_HAS_SHARD_EC == 1u, "CHEETAH_HAS_SHARD_EC must be 1");
_Static_assert(CHEETAH_DATA_CORRUPTED == -12, "CHEETAH_DATA_CORRUPTED must be -12");
_Static_assert(CHEETAH_UNCORRECTABLE == -13, "CHEETAH_UNCORRECTABLE must be -13");
_Static_assert(CHEETAH_CORRECT_DATA_ONLY == 0u, "CHEETAH_CORRECT_DATA_ONLY must be 0");
_Static_assert(CHEETAH_CORRECT_ALL == 1u, "CHEETAH_CORRECT_ALL must be 1");
_Static_assert(CHEETAH_CORRECT_LOCATE_ONLY == 2u, "CHEETAH_CORRECT_LOCATE_ONLY must be 2");
_Static_assert(CHEETAH_REPORT_TRUNCATED == 1u, "CHEETAH_REPORT_TRUNCATED must be 1");
_Static_assert(CHEETAH_ISA_AVX512 == 7, "CHEETAH_ISA_AVX512 must be 7");
/* BUG-03: Fixed 4-byte ABI width & exact offsets even when compiled with -fshort-enums. */
_Static_assert(sizeof(CheetahResult) == 4u, "CheetahResult must be exactly 4 bytes");
_Static_assert(sizeof(CheetahEngine) == 4u, "CheetahEngine must be exactly 4 bytes");
_Static_assert(sizeof(CheetahCpuIsa) == 4u, "CheetahCpuIsa must be exactly 4 bytes");
_Static_assert(sizeof(CheetahOptions) == 20u, "CheetahOptions must be exactly 20 bytes");
_Static_assert(offsetof(CheetahOptions, struct_size) == 0u, "struct_size offset must be 0");
_Static_assert(offsetof(CheetahOptions, engine) == 4u, "engine offset must be 4");
_Static_assert(offsetof(CheetahOptions, num_threads) == 8u, "num_threads offset must be 8");
_Static_assert(offsetof(CheetahOptions, flags) == 12u, "flags offset must be 12");
_Static_assert(offsetof(CheetahOptions, cpu_isa) == 16u, "cpu_isa offset must be 16");
_Static_assert(sizeof(CheetahErrorReport) == (sizeof(void*) == 4u ? 24u : 32u),
               "CheetahErrorReport ABI size must be 24B on ILP32 or 32B on LP64/LLP64");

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
    rep.struct_size = (uint32_t)sizeof(CheetahErrorReport);
    rep.max_locations = max_locs;
    rep.error_indices = indices;
    rep.num_errors = 0xCAFEBABEu;
    rep.num_erasures = 0x12345678u;
    rep.flags_out = 0xA5A5A5A5u;
    return rep;
}

static int test_c11_shard_ec(void) {
    /* 1. DIRECT 10+1 (RAID-5): verify, 1-err UNCORRECTABLE, 1-erasure recovery */
    {
        const uint32_t K = 10u;
        const uint32_t R = 1u;
        const size_t S = 256u;
        uint8_t* orig[10];
        uint8_t* rec[1];
        uint8_t* out_d[10];
        const void* c_orig[10];
        const void* c_rec[1];
        void* m_orig[10];
        void* m_rec[1];
        void* o_orig[10];
        uint32_t err_idx[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};

        for (uint32_t i = 0u; i < K; ++i) {
            orig[i] = (uint8_t*)cheetah_alloc_aligned(S);
            out_d[i] = (uint8_t*)cheetah_alloc_aligned(S);
            C11_CHECK(orig[i] != NULL && out_d[i] != NULL);
            fill_shard(orig[i], S, 0x101u + i);
            memset(out_d[i], 0x5A, S);
            c_orig[i] = orig[i];
            m_orig[i] = orig[i];
            o_orig[i] = out_d[i];
        }
        rec[0] = (uint8_t*)cheetah_alloc_aligned(S);
        C11_CHECK(rec[0] != NULL);
        memset(rec[0], 0, S);
        c_rec[0] = rec[0];
        m_rec[0] = rec[0];

        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_DIRECT;
        CheetahPlan* plan = NULL;
        C11_CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);

        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        void* enc_ws = enc_wsb > 0u ? cheetah_alloc_aligned(enc_wsb) : NULL;
        C11_CHECK(cheetah_plan_encode(plan, S, c_orig, m_rec, enc_ws, enc_wsb) == CHEETAH_SUCCESS);

        const size_t ver_wsb = cheetah_plan_verify_workspace_bytes(plan, S);
        void* ver_ws = ver_wsb > 0u ? cheetah_alloc_aligned(ver_wsb) : NULL;
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, ver_ws, ver_wsb) == CHEETAH_SUCCESS);

        const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
        C11_CHECK(cor_wsb > 0u);
        void* cor_ws = cheetah_alloc_aligned(cor_wsb);
        C11_CHECK(cor_ws != NULL);

        /* Clean locate */
        CheetahErrorReport rep = make_sentinel_report(err_idx, 4u);
        C11_CHECK(cheetah_plan_locate(plan, S, c_orig, c_rec, &rep, cor_ws, cor_wsb) == CHEETAH_SUCCESS);
        C11_CHECK(rep.num_errors == 0u && rep.num_erasures == 0u && rep.flags_out == 0u);
        C11_CHECK(err_idx[0] == 0xDEADBEEFu);

        /* Corrupt 1 byte -> verify DATA_CORRUPTED, locate/correct UNCORRECTABLE (sentinels preserved!) */
        orig[3][77] ^= 0x80u;
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, ver_ws, ver_wsb) == CHEETAH_DATA_CORRUPTED);
        rep = make_sentinel_report(err_idx, 4u);
        C11_CHECK(cheetah_plan_locate(plan, S, c_orig, c_rec, &rep, cor_ws, cor_wsb) == CHEETAH_UNCORRECTABLE);
        C11_CHECK(rep.num_errors == 0u && rep.num_erasures == 0u && rep.flags_out == 0u);
        C11_CHECK(err_idx[0] == 0xDEADBEEFu);
        orig[3][77] ^= 0x80u;

        /* 1 known erasure -> exact RAID-5 recovery via cheetah_plan_correct */
        m_orig[4] = NULL;
        rep = make_sentinel_report(err_idx, 4u);
        C11_CHECK(cheetah_plan_correct(plan, S, m_orig, m_rec, o_orig, NULL,
                                       CHEETAH_CORRECT_DATA_ONLY, &rep, cor_ws, cor_wsb) == CHEETAH_SUCCESS);
        C11_CHECK(rep.num_errors == 0u && rep.num_erasures == 1u && rep.flags_out == 0u);
        C11_CHECK(memcmp(orig[4], out_d[4], S) == 0);

        cheetah_free_aligned(cor_ws);
        cheetah_free_aligned(ver_ws);
        cheetah_free_aligned(enc_ws);
        cheetah_plan_destroy(plan);
        for (uint32_t i = 0u; i < K; ++i) {
            cheetah_free_aligned(orig[i]);
            cheetah_free_aligned(out_d[i]);
        }
        cheetah_free_aligned(rec[0]);
    }

    /* 2. DIRECT 10+2 (RAID-6): verify, 1-error locate+correct, bad struct_size sentinel preservation */
    {
        const uint32_t K = 10u;
        const uint32_t R = 2u;
        const size_t S = 256u;
        uint8_t* orig[10];
        uint8_t* rec[2];
        const void* c_orig[10];
        const void* c_rec[2];
        void* m_orig[10];
        void* m_rec[2];
        uint32_t err_idx[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};

        for (uint32_t i = 0u; i < K; ++i) {
            orig[i] = (uint8_t*)cheetah_alloc_aligned(S);
            C11_CHECK(orig[i] != NULL);
            fill_shard(orig[i], S, 0x202u + i);
            c_orig[i] = orig[i];
            m_orig[i] = orig[i];
        }
        for (uint32_t r = 0u; r < R; ++r) {
            rec[r] = (uint8_t*)cheetah_alloc_aligned(S);
            C11_CHECK(rec[r] != NULL);
            c_rec[r] = rec[r];
            m_rec[r] = rec[r];
        }

        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_DIRECT;
        CheetahPlan* plan = NULL;
        C11_CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);

        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t ver_wsb = cheetah_plan_verify_workspace_bytes(plan, S);
        const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
        void* enc_ws = enc_wsb > 0u ? cheetah_alloc_aligned(enc_wsb) : NULL;
        void* ver_ws = ver_wsb > 0u ? cheetah_alloc_aligned(ver_wsb) : NULL;
        void* cor_ws = cheetah_alloc_aligned(cor_wsb);
        C11_CHECK(cor_ws != NULL);

        C11_CHECK(cheetah_plan_encode(plan, S, c_orig, m_rec, enc_ws, enc_wsb) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, ver_ws, ver_wsb) == CHEETAH_SUCCESS);

        /* Bad struct_size -> INVALID_ARGUMENT leaving ALL report fields & sentinels untouched! */
        CheetahErrorReport bad_rep = make_sentinel_report(err_idx, 4u);
        bad_rep.struct_size = 0u;
        C11_CHECK(cheetah_plan_locate(plan, S, c_orig, c_rec, &bad_rep, cor_ws, cor_wsb) == CHEETAH_INVALID_ARGUMENT);
        C11_CHECK(bad_rep.num_errors == 0xCAFEBABEu && bad_rep.num_erasures == 0x12345678u &&
                  bad_rep.flags_out == 0xA5A5A5A5u && err_idx[0] == 0xDEADBEEFu);

        /* Corrupt data shard 7 and self-heal */
        const uint8_t orig_byte = orig[7][199];
        orig[7][199] ^= 0x3Du;
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, ver_ws, ver_wsb) == CHEETAH_DATA_CORRUPTED);
        CheetahErrorReport rep = make_sentinel_report(err_idx, 4u);
        C11_CHECK(cheetah_plan_locate(plan, S, c_orig, c_rec, &rep, cor_ws, cor_wsb) == CHEETAH_SUCCESS);
        C11_CHECK(rep.num_errors == 1u && rep.num_erasures == 0u && rep.flags_out == 0u);
        C11_CHECK(err_idx[0] == 7u && err_idx[1] == 0xDEADBEEFu);
        C11_CHECK(orig[7][199] == (uint8_t)(orig_byte ^ 0x3Du)); /* locate must NOT mutate! */

        rep = make_sentinel_report(err_idx, 4u);
        C11_CHECK(cheetah_plan_correct(plan, S, m_orig, m_rec, NULL, NULL,
                                       CHEETAH_CORRECT_ALL, &rep, cor_ws, cor_wsb) == CHEETAH_SUCCESS);
        C11_CHECK(rep.num_errors == 1u && err_idx[0] == 7u && orig[7][199] == orig_byte);
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, ver_ws, ver_wsb) == CHEETAH_SUCCESS);

        cheetah_free_aligned(cor_ws);
        cheetah_free_aligned(ver_ws);
        cheetah_free_aligned(enc_ws);
        cheetah_plan_destroy(plan);
        for (uint32_t i = 0u; i < K; ++i) cheetah_free_aligned(orig[i]);
        for (uint32_t r = 0u; r < R; ++r) cheetah_free_aligned(rec[r]);
    }

    /* 3. DIRECT 10+4 (Cauchy): 2-error truncation + sentinel preservation + mixed 2e+s=4 */
    {
        const uint32_t K = 10u;
        const uint32_t R = 4u;
        const size_t S = 256u;
        uint8_t* orig[10];
        uint8_t* rec[4];
        uint8_t* out_d[10];
        uint8_t* out_p[4];
        const void* c_orig[10];
        const void* c_rec[4];
        void* m_orig[10];
        void* m_rec[4];
        void* o_orig[10];
        void* o_rec[4];
        uint32_t err_idx[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};

        for (uint32_t i = 0u; i < K; ++i) {
            orig[i] = (uint8_t*)cheetah_alloc_aligned(S);
            out_d[i] = (uint8_t*)cheetah_alloc_aligned(S);
            C11_CHECK(orig[i] != NULL && out_d[i] != NULL);
            fill_shard(orig[i], S, 0x404u + i);
            c_orig[i] = orig[i];
            m_orig[i] = orig[i];
            o_orig[i] = out_d[i];
        }
        for (uint32_t r = 0u; r < R; ++r) {
            rec[r] = (uint8_t*)cheetah_alloc_aligned(S);
            out_p[r] = (uint8_t*)cheetah_alloc_aligned(S);
            C11_CHECK(rec[r] != NULL && out_p[r] != NULL);
            c_rec[r] = rec[r];
            m_rec[r] = rec[r];
            o_rec[r] = out_p[r];
        }

        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_DIRECT;
        CheetahPlan* plan = NULL;
        C11_CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);

        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t ver_wsb = cheetah_plan_verify_workspace_bytes(plan, S);
        const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
        C11_CHECK(ver_wsb == 0u);
        void* enc_ws = cheetah_alloc_aligned(enc_wsb);
        void* ver_ws = NULL;
        void* cor_ws = cheetah_alloc_aligned(cor_wsb);
        C11_CHECK(enc_ws != NULL && cor_ws != NULL);

        C11_CHECK(cheetah_plan_encode(plan, S, c_orig, m_rec, enc_ws, enc_wsb) == CHEETAH_SUCCESS);

        /* Corrupt orig[2] and rec[1] (indices 2 and 11), ask for max_locations = 1 (truncation!) */
        const uint8_t b_d2 = orig[2][13];
        const uint8_t b_p1 = rec[1][211];
        orig[2][13] ^= 0x55u;
        rec[1][211] ^= 0xAAu;

        CheetahErrorReport rep = make_sentinel_report(err_idx, 1u);
        C11_CHECK(cheetah_plan_correct(plan, S, m_orig, m_rec, o_orig, o_rec,
                                       CHEETAH_CORRECT_ALL, &rep, cor_ws, cor_wsb) == CHEETAH_SUCCESS);
        C11_CHECK(rep.num_errors == 2u && rep.num_erasures == 0u &&
                  rep.flags_out == CHEETAH_REPORT_TRUNCATED);
        C11_CHECK(err_idx[0] == 2u && err_idx[1] == 0xDEADBEEFu);
        C11_CHECK(orig[2][13] == b_d2 && rec[1][211] == b_p1);
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, ver_ws, ver_wsb) == CHEETAH_SUCCESS);

        /* Mixed: 1 unknown error (orig[8]) + 2 known erasures (orig[0], rec[3]): 2*1 + 2 = 4 <= R */
        const uint8_t b_d8 = orig[8][64];
        orig[8][64] ^= 0x7Eu;
        m_orig[0] = NULL;
        m_rec[3] = NULL;
        memset(out_d[0], 0xEE, S);
        memset(out_p[3], 0xEE, S);
        err_idx[0] = err_idx[1] = 0xDEADBEEFu;
        rep = make_sentinel_report(err_idx, 4u);
        C11_CHECK(cheetah_plan_correct(plan, S, m_orig, m_rec, o_orig, o_rec,
                                       CHEETAH_CORRECT_ALL, &rep, cor_ws, cor_wsb) == CHEETAH_SUCCESS);
        C11_CHECK(rep.num_errors == 1u && rep.num_erasures == 2u && rep.flags_out == 0u);
        C11_CHECK(err_idx[0] == 8u && err_idx[1] == 0xDEADBEEFu);
        C11_CHECK(orig[8][64] == b_d8);
        C11_CHECK(memcmp(orig[0], out_d[0], S) == 0);
        C11_CHECK(memcmp(rec[3], out_p[3], S) == 0);

        cheetah_free_aligned(cor_ws);
        cheetah_free_aligned(ver_ws);
        cheetah_free_aligned(enc_ws);
        cheetah_plan_destroy(plan);
        for (uint32_t i = 0u; i < K; ++i) {
            cheetah_free_aligned(orig[i]);
            cheetah_free_aligned(out_d[i]);
        }
        for (uint32_t r = 0u; r < R; ++r) {
            cheetah_free_aligned(rec[r]);
            cheetah_free_aligned(out_p[r]);
        }
    }

    /* 4. Regime 1 (200+50): verify, 8 errors + 4 erasures, truncation + sentinel preservation */
    {
        const uint32_t K = 200u;
        const uint32_t R = 50u;
        const size_t S = 256u;
        uint8_t* orig_slab = (uint8_t*)cheetah_alloc_aligned((size_t)K * S);
        uint8_t* gt_orig = (uint8_t*)cheetah_alloc_aligned((size_t)K * S);
        uint8_t* rec_slab = (uint8_t*)cheetah_alloc_aligned((size_t)R * S);
        uint8_t* gt_rec = (uint8_t*)cheetah_alloc_aligned((size_t)R * S);
        uint8_t* out_d_slab = (uint8_t*)cheetah_alloc_aligned((size_t)K * S);
        uint8_t* out_p_slab = (uint8_t*)cheetah_alloc_aligned((size_t)R * S);
        const void* c_orig[200];
        const void* c_rec[50];
        void* m_orig[200];
        void* m_rec[50];
        void* o_orig[200];
        void* o_rec[50];
        C11_CHECK(orig_slab && gt_orig && rec_slab && gt_rec && out_d_slab && out_p_slab);

        for (uint32_t i = 0u; i < K; ++i) {
            fill_shard(orig_slab + (size_t)i * S, S, 0x20050u + i);
            c_orig[i] = orig_slab + (size_t)i * S;
            m_orig[i] = orig_slab + (size_t)i * S;
            o_orig[i] = out_d_slab + (size_t)i * S;
        }
        memcpy(gt_orig, orig_slab, (size_t)K * S);
        for (uint32_t r = 0u; r < R; ++r) {
            c_rec[r] = rec_slab + (size_t)r * S;
            m_rec[r] = rec_slab + (size_t)r * S;
            o_rec[r] = out_p_slab + (size_t)r * S;
        }

        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_GF256_LCH;
        CheetahPlan* plan = NULL;
        C11_CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);

        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t ver_wsb = cheetah_plan_verify_workspace_bytes(plan, S);
        const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
        void* enc_ws = cheetah_alloc_aligned(enc_wsb);
        void* ver_ws = cheetah_alloc_aligned(ver_wsb);
        void* cor_ws = cheetah_alloc_aligned(cor_wsb);
        C11_CHECK(enc_ws && ver_ws && cor_ws);

        C11_CHECK(cheetah_plan_encode(plan, S, c_orig, m_rec, enc_ws, enc_wsb) == CHEETAH_SUCCESS);
        memcpy(gt_rec, rec_slab, (size_t)R * S);
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, ver_ws, ver_wsb) == CHEETAH_SUCCESS);

        /* Corrupt 5 data + 3 parities, erase 2 data + 2 parities (2*8 + 4 = 20 <= 50) */
        const uint32_t err_d[5] = {0u, 17u, 63u, 128u, 199u};
        const uint32_t err_p[3] = {0u, 23u, 49u};
        for (int i = 0; i < 5; ++i) {
            orig_slab[(size_t)err_d[i] * S + (size_t)(i * 37 + 3)] ^= (uint8_t)(0x11u + (uint32_t)i);
        }
        for (int i = 0; i < 3; ++i) {
            rec_slab[(size_t)err_p[i] * S + (size_t)(i * 51 + 9)] ^= (uint8_t)(0x41u + (uint32_t)i);
        }
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, ver_ws, ver_wsb) == CHEETAH_DATA_CORRUPTED);

        m_orig[5] = NULL;
        m_orig[194] = NULL;
        m_rec[10] = NULL;
        m_rec[40] = NULL;
        c_orig[5] = NULL;
        c_orig[194] = NULL;
        c_rec[10] = NULL;
        c_rec[40] = NULL;

        /* Truncated locate (max_locations = 3) preserves sentinel slots [3..7] */
        uint32_t err_idx[8];
        for (int i = 0; i < 8; ++i) err_idx[i] = 0xDEADBEEFu;
        CheetahErrorReport rep = make_sentinel_report(err_idx, 3u);
        C11_CHECK(cheetah_plan_locate(plan, S, c_orig, c_rec, &rep, cor_ws, cor_wsb) == CHEETAH_SUCCESS);
        C11_CHECK(rep.num_errors == 8u && rep.num_erasures == 4u &&
                  rep.flags_out == CHEETAH_REPORT_TRUNCATED);
        C11_CHECK(err_idx[0] == 0u && err_idx[1] == 17u && err_idx[2] == 63u);
        for (int i = 3; i < 8; ++i) C11_CHECK(err_idx[i] == 0xDEADBEEFu);

        /* Full correct(ALL) restores all 8 corrupted + 4 erased shards bit-exact */
        rep = make_sentinel_report(err_idx, 8u);
        C11_CHECK(cheetah_plan_correct(plan, S, m_orig, m_rec, o_orig, o_rec,
                                       CHEETAH_CORRECT_ALL, &rep, cor_ws, cor_wsb) == CHEETAH_SUCCESS);
        C11_CHECK(rep.num_errors == 8u && rep.num_erasures == 4u && rep.flags_out == 0u);
        const uint32_t exp[8] = {0u, 17u, 63u, 128u, 199u, 200u, 223u, 249u};
        for (int i = 0; i < 8; ++i) C11_CHECK(err_idx[i] == exp[i]);
        C11_CHECK(memcmp(orig_slab, gt_orig, (size_t)K * S) == 0);
        C11_CHECK(memcmp(rec_slab, gt_rec, (size_t)R * S) == 0);
        C11_CHECK(memcmp(out_d_slab + 5u * S, gt_orig + 5u * S, S) == 0);
        C11_CHECK(memcmp(out_d_slab + 194u * S, gt_orig + 194u * S, S) == 0);
        C11_CHECK(memcmp(out_p_slab + 10u * S, gt_rec + 10u * S, S) == 0);
        C11_CHECK(memcmp(out_p_slab + 40u * S, gt_rec + 40u * S, S) == 0);

        cheetah_free_aligned(cor_ws);
        cheetah_free_aligned(ver_ws);
        cheetah_free_aligned(enc_ws);
        cheetah_plan_destroy(plan);
        cheetah_free_aligned(orig_slab);
        cheetah_free_aligned(gt_orig);
        cheetah_free_aligned(rec_slab);
        cheetah_free_aligned(gt_rec);
        cheetah_free_aligned(out_d_slab);
        cheetah_free_aligned(out_p_slab);
    }

    /* 5. Removed/out-of-range raw engine enum values (4, 5, 6) return CHEETAH_INVALID_ARGUMENT */
    {
        const int bad_engines[3] = {4, 5, 6};
        for (int bi = 0; bi < 3; ++bi) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = (CheetahEngine)bad_engines[bi];
            CheetahPlan* plan = NULL;
            C11_CHECK(cheetah_plan_create(100u, 20u, 256u, &opts, &plan) == CHEETAH_INVALID_ARGUMENT);
            C11_CHECK(plan == NULL);
            C11_CHECK(strcmp(cheetah_engine_name(opts.engine), "UNKNOWN_ENGINE") == 0);
        }
        C11_CHECK(strcmp(cheetah_engine_name(CHEETAH_ENGINE_TOWER_LCH), "TOWER_LCH_GF65536") == 0);
        C11_CHECK(strcmp(cheetah_engine_name((CheetahEngine)-1), "UNKNOWN_ENGINE") == 0);
        C11_CHECK(strcmp(cheetah_isa_name(CHEETAH_ISA_AVX512_GFNI), "AVX512_GFNI") == 0);
        C11_CHECK(strcmp(cheetah_isa_name(CHEETAH_ISA_AVX512), "AVX512") == 0);
        C11_CHECK(strcmp(cheetah_isa_name((CheetahCpuIsa)8), "UNKNOWN_ISA") == 0);
        C11_CHECK(strcmp(cheetah_isa_name((CheetahCpuIsa)-1), "UNKNOWN_ISA") == 0);
        C11_CHECK(strcmp(cheetah_result_string((CheetahResult)-99), "CHEETAH_UNKNOWN_RESULT") == 0);
    }

    /* 6. BUG-03 (-fshort-enums poisoned-padding ABI test) + XFER-05 (CHEETAH_ISA_AVX512 = 7) */
    {
        CheetahOptions poisoned;
        memset(&poisoned, 0xA5, sizeof(poisoned));
        poisoned.struct_size = (uint32_t)sizeof(CheetahOptions);
        poisoned.engine = CHEETAH_ENGINE_DIRECT;
        poisoned.num_threads = 1u;
        poisoned.flags = 0u;
        poisoned.cpu_isa = CHEETAH_ISA_SCALAR;

        CheetahPlan* plan = NULL;
        C11_CHECK(cheetah_plan_create(8u, 4u, 64u, &poisoned, &plan) == CHEETAH_SUCCESS);
        C11_CHECK(plan != NULL);
        C11_CHECK(cheetah_plan_engine(plan) == CHEETAH_ENGINE_DIRECT);
        C11_CHECK(cheetah_plan_isa(plan) == CHEETAH_ISA_SCALAR);
        cheetah_plan_destroy(plan);
        plan = NULL;

        memset(&poisoned, 0xFF, sizeof(poisoned));
        poisoned.struct_size = (uint32_t)sizeof(CheetahOptions);
        poisoned.engine = CHEETAH_ENGINE_TOWER_LCH;
        poisoned.num_threads = 1u;
        poisoned.flags = 0u;
        poisoned.cpu_isa = CHEETAH_ISA_AUTO;
        C11_CHECK(cheetah_plan_create(16u, 4u, 64u, &poisoned, &plan) == CHEETAH_SUCCESS);
        C11_CHECK(plan != NULL && cheetah_plan_engine(plan) == CHEETAH_ENGINE_TOWER_LCH);
        cheetah_plan_destroy(plan);
        plan = NULL;

        /* XFER-05: CHEETAH_ISA_AVX512 = 7 must be accepted by option validation (returns
           CHEETAH_SUCCESS when compiled & host-supported, or CHEETAH_PLATFORM_UNSUPPORTED,
           NEVER CHEETAH_INVALID_ARGUMENT). Out-of-range ISA 8 must return INVALID_ARGUMENT. */
        memset(&poisoned, 0x5A, sizeof(poisoned));
        poisoned.struct_size = (uint32_t)sizeof(CheetahOptions);
        poisoned.engine = CHEETAH_ENGINE_AUTO;
        poisoned.num_threads = 1u;
        poisoned.flags = 0u;
        poisoned.cpu_isa = CHEETAH_ISA_AVX512;
        const CheetahResult avx512_rc = cheetah_plan_create(8u, 4u, 64u, &poisoned, &plan);
        C11_CHECK(avx512_rc == CHEETAH_SUCCESS || avx512_rc == CHEETAH_PLATFORM_UNSUPPORTED);
        if (avx512_rc == CHEETAH_SUCCESS) {
            C11_CHECK(plan != NULL && cheetah_plan_isa(plan) == CHEETAH_ISA_AVX512);
            cheetah_plan_destroy(plan);
            plan = NULL;
        } else {
            C11_CHECK(plan == NULL);
        }

        poisoned.cpu_isa = (CheetahCpuIsa)8;
        C11_CHECK(cheetah_plan_create(8u, 4u, 64u, &poisoned, &plan) == CHEETAH_INVALID_ARGUMENT);
        C11_CHECK(plan == NULL);
    }

    return 0;
}

static int test_c11_adversarial_misuse(void) {
    /* 1. DIRECT 10+4 (0B verify WS): (NULL, 4096) -> INVALID_ARGUMENT, (void*)1 -> BAD_ALIGNMENT,
          decode_ex s > R with (NULL, 0) -> NEED_MORE_DATA, workspace overlapping out_report,
          and near-UINTPTR_MAX pointer rejection. */
    {
        const uint32_t K = 10u;
        const uint32_t R = 4u;
        const size_t S = 128u;
        uint8_t* orig_slab = (uint8_t*)cheetah_alloc_aligned((size_t)K * S);
        uint8_t* rec_slab = (uint8_t*)cheetah_alloc_aligned((size_t)R * S);
        const void* c_orig[10];
        const void* c_rec[4];
        void* m_orig[10];
        void* m_rec[4];
        C11_CHECK(orig_slab != NULL && rec_slab != NULL);

        for (uint32_t i = 0u; i < K; ++i) {
            fill_shard(orig_slab + (size_t)i * S, S, 0xC110u + i);
            c_orig[i] = orig_slab + (size_t)i * S;
            m_orig[i] = orig_slab + (size_t)i * S;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            c_rec[r] = rec_slab + (size_t)r * S;
            m_rec[r] = rec_slab + (size_t)r * S;
        }

        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_DIRECT;
        CheetahPlan* plan = NULL;
        C11_CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);

        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
        C11_CHECK(cheetah_plan_verify_workspace_bytes(plan, S) == 0u);
        void* enc_ws = cheetah_alloc_aligned(enc_wsb);
        void* cor_ws = cheetah_alloc_aligned(cor_wsb);
        C11_CHECK(enc_ws != NULL && cor_ws != NULL);

        C11_CHECK(cheetah_plan_encode(plan, S, c_orig, m_rec, enc_ws, enc_wsb) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, NULL, 0u) == CHEETAH_SUCCESS);

        /* (NULL, 4096) and misaligned (void*)1 on 0B-verify-WS */
        void* mis_ws = (void*)(uintptr_t)1u;
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, NULL, 4096u) == CHEETAH_INVALID_ARGUMENT);
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, mis_ws, 0u) == CHEETAH_BAD_ALIGNMENT);
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, mis_ws, 4096u) == CHEETAH_BAD_ALIGNMENT);

        /* decode_ex s > R with (NULL, 0) workspace -> NEED_MORE_DATA */
        const void* many_er[10];
        for (uint32_t i = 0u; i < K; ++i) many_er[i] = (i <= R) ? NULL : c_orig[i];
        C11_CHECK(cheetah_plan_decode_ex(plan, S, many_er, c_rec, NULL, NULL,
                                         CHEETAH_DECODE_DATA_ONLY, NULL, 0u) == CHEETAH_NEED_MORE_DATA);

        /* workspace overlapping out_report (typed struct carved in aligned block) */
        struct C11WsRepArena {
            uint8_t head[64];
            CheetahErrorReport rep;
            uint8_t tail[32768];
        };
        struct C11WsRepArena* arena = (struct C11WsRepArena*)cheetah_alloc_aligned(sizeof(struct C11WsRepArena));
        C11_CHECK(arena != NULL);
        C11_CHECK(sizeof(struct C11WsRepArena) >= cor_wsb);
        uint32_t err_idx[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
        arena->rep = make_sentinel_report(err_idx, 4u);
        C11_CHECK(cheetah_plan_locate(plan, S, c_orig, c_rec, &arena->rep,
                                      (void*)arena, sizeof(struct C11WsRepArena)) == CHEETAH_INVALID_ARGUMENT);
        C11_CHECK(arena->rep.num_errors == 0xCAFEBABEu && arena->rep.num_erasures == 0x12345678u &&
                  arena->rep.flags_out == 0xA5A5A5A5u && err_idx[0] == 0xDEADBEEFu);
        C11_CHECK(cheetah_plan_correct(plan, S, m_orig, m_rec, NULL, NULL, CHEETAH_CORRECT_ALL,
                                       &arena->rep, (void*)arena, sizeof(struct C11WsRepArena)) ==
                  CHEETAH_INVALID_ARGUMENT);
        C11_CHECK(arena->rep.num_errors == 0xCAFEBABEu && err_idx[0] == 0xDEADBEEFu);
        cheetah_free_aligned(arena);

        /* Near-UINTPTR_MAX fake 64B-aligned pointer rejection across workspace, shard, error_indices */
        void* near_max = (void*)(~(uintptr_t)63u);
        C11_CHECK(cheetah_plan_encode(plan, S, c_orig, m_rec, near_max, 4096u) == CHEETAH_INVALID_ARGUMENT);
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig, c_rec, near_max, 4096u) == CHEETAH_INVALID_ARGUMENT);
        const void* c_orig_nm[10];
        for (uint32_t i = 0u; i < K; ++i) c_orig_nm[i] = c_orig[i];
        c_orig_nm[0] = near_max;
        C11_CHECK(cheetah_plan_verify(plan, S, c_orig_nm, c_rec, NULL, 0u) == CHEETAH_INVALID_ARGUMENT);
        CheetahErrorReport nm_rep = make_sentinel_report((uint32_t*)near_max, 16u);
        C11_CHECK(cheetah_plan_locate(plan, S, c_orig, c_rec, &nm_rep, cor_ws, cor_wsb) == CHEETAH_INVALID_ARGUMENT);
        C11_CHECK(nm_rep.num_errors == 0xCAFEBABEu && nm_rep.num_erasures == 0x12345678u &&
                  nm_rep.flags_out == 0xA5A5A5A5u);

        cheetah_free_aligned(cor_ws);
        cheetah_free_aligned(enc_ws);
        cheetah_plan_destroy(plan);
        cheetah_free_aligned(orig_slab);
        cheetah_free_aligned(rec_slab);
    }

    /* 2. R == 0 plan: (NULL, 4096) -> INVALID_ARGUMENT, (void*)1 -> BAD_ALIGNMENT */
    {
        const uint32_t K = 8u;
        const size_t S = 64u;
        uint8_t* orig_slab = (uint8_t*)cheetah_alloc_aligned((size_t)K * S);
        const void* c_orig[8];
        C11_CHECK(orig_slab != NULL);
        for (uint32_t i = 0u; i < K; ++i) {
            fill_shard(orig_slab + (size_t)i * S, S, 0xA010u + i);
            c_orig[i] = orig_slab + (size_t)i * S;
        }
        CheetahOptions opts = cheetah_options_default();
        CheetahPlan* plan0 = NULL;
        C11_CHECK(cheetah_plan_create(K, 0u, S, &opts, &plan0) == CHEETAH_SUCCESS);
        void* mis_ws = (void*)(uintptr_t)1u;
        C11_CHECK(cheetah_plan_encode(plan0, S, c_orig, NULL, NULL, 4096u) == CHEETAH_INVALID_ARGUMENT);
        C11_CHECK(cheetah_plan_encode(plan0, S, c_orig, NULL, mis_ws, 64u) == CHEETAH_BAD_ALIGNMENT);
        C11_CHECK(cheetah_plan_decode(plan0, S, c_orig, NULL, NULL, NULL, 4096u) == CHEETAH_INVALID_ARGUMENT);
        C11_CHECK(cheetah_plan_decode(plan0, S, c_orig, NULL, NULL, mis_ws, 64u) == CHEETAH_BAD_ALIGNMENT);
        cheetah_plan_destroy(plan0);
        cheetah_free_aligned(orig_slab);
    }

    /* 3. Aliased writable shards in correct (K=4, R=4, S=64: orig[0] == orig[1] == shared, flip 0xFF) */
    {
        const uint32_t K = 4u;
        const uint32_t R = 4u;
        const size_t S = 64u;
        uint8_t* shared = (uint8_t*)cheetah_alloc_aligned(S);
        uint8_t* o2 = (uint8_t*)cheetah_alloc_aligned(S);
        uint8_t* o3 = (uint8_t*)cheetah_alloc_aligned(S);
        uint8_t* rec_slab = (uint8_t*)cheetah_alloc_aligned((size_t)R * S);
        C11_CHECK(shared && o2 && o3 && rec_slab);
        memset(shared, 0, S);
        memset(o2, 0, S);
        memset(o3, 0, S);
        memset(rec_slab, 0, (size_t)R * S);

        const void* c_orig[4] = {shared, shared, o2, o3};
        void* m_orig[4] = {shared, shared, o2, o3};
        void* m_rec[4] = {rec_slab, rec_slab + S, rec_slab + 2u * S, rec_slab + 3u * S};

        CheetahOptions opts = cheetah_options_default();
        opts.engine = CHEETAH_ENGINE_DIRECT;
        CheetahPlan* plan = NULL;
        C11_CHECK(cheetah_plan_create(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
        const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
        const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
        void* enc_ws = cheetah_alloc_aligned(enc_wsb);
        void* cor_ws = cheetah_alloc_aligned(cor_wsb);
        C11_CHECK(enc_ws && cor_ws);

        C11_CHECK(cheetah_plan_encode(plan, S, c_orig, m_rec, enc_ws, enc_wsb) == CHEETAH_SUCCESS);
        shared[0] = 0xFFu;

        uint32_t err_idx[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
        CheetahErrorReport rep = make_sentinel_report(err_idx, 4u);
        C11_CHECK(cheetah_plan_correct(plan, S, m_orig, m_rec, NULL, NULL,
                                       CHEETAH_CORRECT_ALL, &rep, cor_ws, cor_wsb) == CHEETAH_INVALID_ARGUMENT);
        C11_CHECK(shared[0] == 0xFFu);
        C11_CHECK(rep.num_errors == 0xCAFEBABEu && rep.num_erasures == 0x12345678u &&
                  rep.flags_out == 0xA5A5A5A5u && err_idx[0] == 0xDEADBEEFu);

        cheetah_free_aligned(cor_ws);
        cheetah_free_aligned(enc_ws);
        cheetah_plan_destroy(plan);
        cheetah_free_aligned(shared);
        cheetah_free_aligned(o2);
        cheetah_free_aligned(o3);
        cheetah_free_aligned(rec_slab);
    }

    return 0;
}


static int check_canary16(const uint8_t* p, uint8_t expected) {
    for (size_t i = 0u; i < 16u; ++i) {
        if (p[i] != expected) {
            return 0;
        }
    }
    return 1;
}

static int test_c11_v11_arbitrary_s_and_unaligned(void) {
    /* 1. Granularity & alignment contract across NULL, R==0, GF8, GF16, GF32 */
    C11_CHECK(cheetah_plan_granularity(NULL) == 0u);
    C11_CHECK(cheetah_alignment() == 64u);
    C11_CHECK(CHEETAH_ALIGNMENT == 64u);
    C11_CHECK(cheetah_granularity() == 64u);
    C11_CHECK(CHEETAH_GRANULARITY == 64u);

    {
        const uint32_t r0_ks[3] = {8u, 300u, 65537u};
        for (size_t idx = 0u; idx < 3u; ++idx) {
            CheetahPlan* p0 = NULL;
            C11_CHECK(cheetah_plan_create(r0_ks[idx], 0u, 17u, NULL, &p0) == CHEETAH_SUCCESS);
            C11_CHECK(cheetah_plan_granularity(p0) == 1u);
            C11_CHECK(cheetah_plan_workspace_bytes(p0, 1u) == 0u);
            C11_CHECK(cheetah_plan_verify_workspace_bytes(p0, 923u) == 0u);
            cheetah_plan_destroy(p0);
        }
    }

    {
        CheetahPlan* p16 = NULL;
        C11_CHECK(cheetah_plan_create(300u, 8u, 128u, NULL, &p16) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_granularity(p16) == 2u);
        C11_CHECK(cheetah_plan_workspace_bytes(p16, 923u) == 0u);
        C11_CHECK(cheetah_plan_workspace_bytes(p16, 922u) > 0u);
        cheetah_plan_destroy(p16);

        CheetahPlan* p32 = NULL;
        C11_CHECK(cheetah_plan_create(65537u, 2u, 128u, NULL, &p32) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_granularity(p32) == 4u);
        C11_CHECK(cheetah_plan_workspace_bytes(p32, 66u) == 0u);
        C11_CHECK(cheetah_plan_workspace_bytes(p32, 68u) > 0u);
        cheetah_plan_destroy(p32);
    }

    /* 2. Pure-C11 Solana Agave 32+32 roundtrip across odd/arbitrary S on +1..+63 B unaligned shards */
    {
        const uint32_t K = 32u;
        const uint32_t R = 32u;
        const size_t sizes[6] = {1u, 63u, 65u, 923u, 987u, 1228u};
        CheetahPlan* plan = NULL;
        C11_CHECK(cheetah_plan_create(K, R, 1228u, NULL, &plan) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_granularity(plan) == 1u);

        for (size_t si = 0u; si < 6u; ++si) {
            const size_t S = sizes[si];
            const size_t stride = S + 128u;
            uint8_t* slab = (uint8_t*)cheetah_alloc_aligned((size_t)(K + 4u * R + K + 4u) * stride);
            C11_CHECK(slab != NULL);

            uint8_t* orig[32];
            uint8_t* par[32];
            uint8_t* par_oneshot[32];
            uint8_t* par_ref[32];
            uint8_t* dec_d_buf[32];
            uint8_t* dec_p_buf[32];
            size_t cursor = 0u;

            for (uint32_t i = 0u; i < K; ++i) {
                const size_t mis = ((size_t)i * 13u + 1u + si * 7u) & 63u;
                uint8_t* base = slab + cursor * stride;
                ++cursor;
                orig[i] = base + 16u + mis;
                memset(orig[i] - 16u, 0xA5, 16u);
                fill_shard(orig[i], S, 0x1000u + (uint32_t)si * 97u + i);
                memset(orig[i] + S, 0x5A, 16u);

                base = slab + cursor * stride;
                ++cursor;
                dec_d_buf[i] = base + 16u + ((mis + 3u) & 63u);
                memset(dec_d_buf[i] - 16u, 0xC3, 16u);
                memset(dec_d_buf[i], 0xEE, S);
                memset(dec_d_buf[i] + S, 0x3C, 16u);
            }
            for (uint32_t r = 0u; r < R; ++r) {
                const size_t mis = ((size_t)r * 19u + 3u + si * 11u) & 63u;
                uint8_t* base = slab + cursor * stride;
                ++cursor;
                par[r] = base + 16u + mis;
                memset(par[r] - 16u, 0xA5, 16u);
                memset(par[r], 0x00, S);
                memset(par[r] + S, 0x5A, 16u);

                base = slab + cursor * stride;
                ++cursor;
                par_oneshot[r] = base + 16u + ((mis + 7u) & 63u);

                base = slab + cursor * stride;
                ++cursor;
                par_ref[r] = base + 16u + ((mis + 17u) & 63u);

                base = slab + cursor * stride;
                ++cursor;
                dec_p_buf[r] = base + 16u + ((mis + 29u) & 63u);
                memset(dec_p_buf[r] - 16u, 0xC3, 16u);
                memset(dec_p_buf[r], 0xDD, S);
                memset(dec_p_buf[r] + S, 0x3C, 16u);
            }

            const size_t ws_b = cheetah_plan_workspace_bytes(plan, S);
            uint8_t* ws_raw = (uint8_t*)cheetah_alloc_aligned(ws_b + 64u);
            C11_CHECK(ws_raw != NULL);
            if (ws_b > 0u) {
                /* Workspace MUST still enforce 64 B alignment even when shards are 1 B aligned! */
                C11_CHECK(cheetah_plan_encode(plan, S, (const void* const*)orig, (void* const*)par,
                                              ws_raw + 1u, ws_b) == CHEETAH_BAD_ALIGNMENT);
            }

            C11_CHECK(cheetah_plan_encode(plan, S, (const void* const*)orig, (void* const*)par,
                                          ws_raw, ws_b) == CHEETAH_SUCCESS);

            const size_t ows_b = cheetah_workspace_bytes(K, R, S, NULL);
            void* ows = (ows_b > 0u) ? cheetah_alloc_aligned(ows_b) : NULL;
            C11_CHECK(cheetah_encode(S, K, R, (const void* const*)orig, (void* const*)par_oneshot,
                                     ows, ows_b) == CHEETAH_SUCCESS);
            cheetah_free_aligned(ows);

            for (uint32_t i = 0u; i < K; ++i) {
                C11_CHECK(check_canary16(orig[i] - 16u, 0xA5u));
                C11_CHECK(check_canary16(orig[i] + S, 0x5Au));
            }
            for (uint32_t r = 0u; r < R; ++r) {
                C11_CHECK(check_canary16(par[r] - 16u, 0xA5u));
                C11_CHECK(check_canary16(par[r] + S, 0x5Au));
                C11_CHECK(memcmp(par[r], par_oneshot[r], S) == 0);
            }

            /* Verify intact + last-byte S-1 corruption detection */
            const size_t vws_b = cheetah_plan_verify_workspace_bytes(plan, S);
            void* vws = (vws_b > 0u) ? cheetah_alloc_aligned(vws_b) : NULL;
            C11_CHECK(cheetah_plan_verify(plan, S, (const void* const*)orig,
                                          (const void* const*)par, vws, vws_b) == CHEETAH_SUCCESS);
            orig[K - 1u][S - 1u] ^= 0x81u;
            C11_CHECK(cheetah_plan_verify(plan, S, (const void* const*)orig,
                                          (const void* const*)par, vws, vws_b) == CHEETAH_DATA_CORRUPTED);
            orig[K - 1u][S - 1u] ^= 0x81u;
            C11_CHECK(cheetah_plan_verify(plan, S, (const void* const*)orig,
                                          (const void* const*)par, vws, vws_b) == CHEETAH_SUCCESS);
            cheetah_free_aligned(vws);

            /* Decode 32 mixed data + parity erasures on unaligned outputs */
            const void* avail_d[32];
            const void* avail_p[32];
            void* out_d[32];
            void* out_p[32];
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t ed = i * 2u;
                const uint32_t sd = i * 2u + 1u;
                avail_d[ed] = NULL;
                out_d[ed] = dec_d_buf[ed];
                avail_d[sd] = orig[sd];
                out_d[sd] = NULL;

                const uint32_t ep = i * 2u + 1u;
                const uint32_t sp = i * 2u;
                avail_p[ep] = NULL;
                out_p[ep] = dec_p_buf[ep];
                avail_p[sp] = par[sp];
                out_p[sp] = NULL;
            }
            C11_CHECK(cheetah_plan_decode_ex(plan, S, avail_d, avail_p, out_d, out_p,
                                             CHEETAH_DECODE_ALL, ws_raw, ws_b) == CHEETAH_SUCCESS);
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint32_t ed = i * 2u;
                const uint32_t ep = i * 2u + 1u;
                C11_CHECK(check_canary16(dec_d_buf[ed] - 16u, 0xC3u));
                C11_CHECK(check_canary16(dec_d_buf[ed] + S, 0x3Cu));
                C11_CHECK(memcmp(dec_d_buf[ed], orig[ed], S) == 0);
                C11_CHECK(check_canary16(dec_p_buf[ep] - 16u, 0xC3u));
                C11_CHECK(check_canary16(dec_p_buf[ep] + S, 0x3Cu));
                C11_CHECK(memcmp(dec_p_buf[ep], par[ep], S) == 0);
            }

            /* Locate + Correct 2 terminal-byte corruptions (shard 0 & parity 31 at byte S - 1) */
            const size_t cws_b = cheetah_plan_correct_workspace_bytes(plan, S);
            void* cws = cheetah_alloc_aligned(cws_b);
            C11_CHECK(cws != NULL);
            orig[0][S - 1u] ^= 0x37u;
            par[31][S - 1u] ^= 0x9Du;

            uint32_t err_locs[8];
            CheetahErrorReport rep;
            memset(&rep, 0, sizeof(rep));
            rep.struct_size = (uint32_t)sizeof(rep);
            rep.max_locations = 8u;
            rep.error_indices = err_locs;
            C11_CHECK(cheetah_plan_locate(plan, S, (const void* const*)orig,
                                                 (const void* const*)par, &rep, cws, cws_b) == CHEETAH_SUCCESS);
            C11_CHECK(rep.num_errors == 2u && rep.num_erasures == 0u);
            C11_CHECK(err_locs[0] == 0u && err_locs[1] == 63u);

            memset(&rep, 0, sizeof(rep));
            rep.struct_size = (uint32_t)sizeof(rep);
            rep.max_locations = 8u;
            rep.error_indices = err_locs;
            C11_CHECK(cheetah_plan_correct(plan, S, (void* const*)orig, (void* const*)par,
                                           NULL, NULL, CHEETAH_CORRECT_ALL, &rep,
                                           cws, cws_b) == CHEETAH_SUCCESS);
            C11_CHECK(rep.num_errors == 2u);
            C11_CHECK(cheetah_plan_verify(plan, S, (const void* const*)orig,
                                          (const void* const*)par, NULL, 0u) == CHEETAH_SUCCESS ||
                      vws_b > 0u);
            for (uint32_t r = 0u; r < R; ++r) {
                C11_CHECK(memcmp(par[r], par_oneshot[r], S) == 0);
                C11_CHECK(check_canary16(par[r] - 16u, 0xA5u));
                C11_CHECK(check_canary16(par[r] + S, 0x5Au));
            }
            C11_CHECK(check_canary16(orig[0] - 16u, 0xA5u));
            C11_CHECK(check_canary16(orig[0] + S, 0x5Au));
            cheetah_free_aligned(cws);

            /* Incremental update_parity, update_parity_delta, and update_parity_batch on unaligned S */
            uint8_t* old_s = slab + cursor * stride + 19u;
            uint8_t* new_s = slab + (cursor + 1u) * stride + 41u;
            uint8_t* dlt_s = slab + (cursor + 2u) * stride + 63u;
            uint8_t* dlt2_s = slab + (cursor + 3u) * stride + 5u;

            memcpy(old_s, orig[7], S);
            fill_shard(new_s, S, 0x7711u + (uint32_t)si);
            memcpy(orig[7], new_s, S);
            C11_CHECK(cheetah_plan_update_parity(plan, S, 7u, old_s, new_s,
                                                 (void* const*)par, NULL, 0u) == CHEETAH_SUCCESS);

            fill_shard(dlt_s, S, 0x8822u + (uint32_t)si);
            for (size_t b = 0u; b < S; ++b) {
                orig[19][b] ^= dlt_s[b];
            }
            C11_CHECK(cheetah_plan_update_parity_delta(plan, S, 19u, dlt_s,
                                                       (void* const*)par, NULL, 0u) == CHEETAH_SUCCESS);

            memcpy(old_s, orig[3], S);
            fill_shard(new_s, S, 0x9933u + (uint32_t)si);
            memcpy(orig[3], new_s, S);
            fill_shard(dlt2_s, S, 0xAA44u + (uint32_t)si);
            for (size_t b = 0u; b < S; ++b) {
                orig[31][b] ^= dlt2_s[b];
            }
            CheetahParityUpdate batch[2];
            memset(batch, 0, sizeof(batch));
            batch[0].struct_size = sizeof(CheetahParityUpdate);
            batch[0].original_index = 3u;
            batch[0].kind = CHEETAH_UPDATE_REPLACE;
            batch[0].old_data = old_s;
            batch[0].new_data = new_s;
            batch[1].struct_size = sizeof(CheetahParityUpdate);
            batch[1].original_index = 31u;
            batch[1].kind = CHEETAH_UPDATE_DELTA;
            batch[1].delta = dlt2_s;
            C11_CHECK(cheetah_plan_update_parity_batch(plan, S, 2u, batch,
                                                       (void* const*)par, NULL, 0u) == CHEETAH_SUCCESS);

            C11_CHECK(cheetah_plan_encode(plan, S, (const void* const*)orig,
                                          (void* const*)par_ref, ws_raw, ws_b) == CHEETAH_SUCCESS);
            for (uint32_t r = 0u; r < R; ++r) {
                C11_CHECK(memcmp(par[r], par_ref[r], S) == 0);
                C11_CHECK(check_canary16(par[r] - 16u, 0xA5u));
                C11_CHECK(check_canary16(par[r] + S, 0x5Au));
            }

            cheetah_free_aligned(ws_raw);
            cheetah_free_aligned(slab);
        }

        cheetah_plan_destroy(plan);
    }

    return 0;
}

int main(void) {
    /* Pre-init checks (Step 1) + result strings work safely before cheetah_init(). */
    C11_CHECK(strcmp(cheetah_result_string(CHEETAH_DATA_CORRUPTED), "CHEETAH_DATA_CORRUPTED") == 0);
    C11_CHECK(strcmp(cheetah_result_string(CHEETAH_UNCORRECTABLE), "CHEETAH_UNCORRECTABLE") == 0);
    C11_CHECK(cheetah_plan_verify(NULL, 64u, NULL, NULL, NULL, 0u) == CHEETAH_NOT_INITIALIZED);
    C11_CHECK(cheetah_plan_locate(NULL, 64u, NULL, NULL, NULL, NULL, 0u) == CHEETAH_NOT_INITIALIZED);
    C11_CHECK(cheetah_plan_correct(NULL, 64u, NULL, NULL, NULL, NULL, 0u, NULL, NULL, 0u) ==
              CHEETAH_NOT_INITIALIZED);

    if (!cheetah_is_supported()) {
        fprintf(stderr, "cheetah_is_supported returned 0 unexpectedly\n");
        return 1;
    }
    if (cheetah_init() != CHEETAH_SUCCESS) {
        fprintf(stderr, "cheetah_init failed\n");
        return 1;
    }
    const CheetahCpuIsa host_isa = cheetah_detected_isa();
    if (host_isa == CHEETAH_ISA_AUTO || cheetah_isa_name(host_isa) == NULL) {
        fprintf(stderr, "cheetah_detected_isa invalid\n");
        return 1;
    }

    const uint32_t K = 12u;
    const uint32_t R = 4u;
    const size_t S = 256u;

    uint8_t* orig[12];
    uint8_t* rec[4];
    uint8_t* out[12];
    const void* orig_ptrs[12];
    void* rec_ptrs[4];
    const void* dec_orig[12];
    const void* dec_rec[4];
    void* out_ptrs[12];

    for (uint32_t i = 0u; i < K; ++i) {
        orig[i] = (uint8_t*)cheetah_alloc_aligned(S);
        out[i] = (uint8_t*)cheetah_alloc_aligned(S);
        for (size_t b = 0u; b < S; ++b) {
            orig[i][b] = (uint8_t)((i * 53u + b * 7u + 11u) & 0xFFu);
        }
        memset(out[i], 0xCC, S);
        orig_ptrs[i] = orig[i];
        dec_orig[i] = orig[i];
        out_ptrs[i] = out[i];
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rec[r] = (uint8_t*)cheetah_alloc_aligned(S);
        memset(rec[r], 0, S);
        rec_ptrs[r] = rec[r];
        dec_rec[r] = rec[r];
    }

    CheetahOptions opts = cheetah_options_default();
    CheetahPlan* plan = NULL;
    if (cheetah_plan_create(K, R, S, &opts, &plan) != CHEETAH_SUCCESS) {
        fprintf(stderr, "cheetah_plan_create failed\n");
        return 1;
    }
    if (cheetah_plan_isa(plan) != host_isa) {
        fprintf(stderr, "cheetah_plan_isa mismatch\n");
        return 1;
    }

    const size_t ws_bytes = cheetah_plan_workspace_bytes(plan, S);
    void* ws = cheetah_alloc_aligned(ws_bytes);

    if (cheetah_plan_encode(plan, S, orig_ptrs, rec_ptrs, ws, ws_bytes) != CHEETAH_SUCCESS) {
        fprintf(stderr, "cheetah_plan_encode failed\n");
        return 1;
    }

    /* Erase 3 data shards and 1 parity shard. */
    dec_orig[1] = NULL;
    dec_orig[6] = NULL;
    dec_orig[11] = NULL;
    dec_rec[2] = NULL;

    if (cheetah_plan_decode(plan, S, dec_orig, dec_rec, out_ptrs, ws, ws_bytes) != CHEETAH_SUCCESS) {
        fprintf(stderr, "cheetah_plan_decode failed\n");
        return 1;
    }

    const uint32_t lost[3] = {1u, 6u, 11u};
    for (int k = 0; k < 3; ++k) {
        const uint32_t idx = lost[k];
        if (memcmp(orig[idx], out[idx], S) != 0) {
            fprintf(stderr, "C11 recovery mismatch on shard %u\n", idx);
            return 1;
        }
    }

    cheetah_free_aligned(ws);
    cheetah_plan_destroy(plan);
    for (uint32_t i = 0u; i < K; ++i) {
        cheetah_free_aligned(orig[i]);
        cheetah_free_aligned(out[i]);
    }
    for (uint32_t r = 0u; r < R; ++r) {
        cheetah_free_aligned(rec[r]);
    }

    if (test_c11_shard_ec() != 0) {
        return 1;
    }
    if (test_c11_adversarial_misuse() != 0) {
        return 1;
    }
    if (test_c11_v11_arbitrary_s_and_unaligned() != 0) {
        return 1;
    }
    {
        CheetahPlan* uplan = NULL;
        C11_CHECK(cheetah_plan_create(8u, 4u, 256u, NULL, &uplan) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_granularity(uplan) == 1u);
        const size_t uws_bytes = cheetah_plan_update_workspace_bytes(uplan, 256u, 2u);
        C11_CHECK(uws_bytes == 0u);
        uint8_t* ud[8];
        uint8_t* up[4];
        uint8_t* up_ref[4];
        uint8_t* old_s = (uint8_t*)cheetah_alloc_aligned(256u);
        uint8_t* new_s = (uint8_t*)cheetah_alloc_aligned(256u);
        uint8_t* dlt_s = (uint8_t*)cheetah_alloc_aligned(256u);
        for (uint32_t i = 0u; i < 8u; ++i) {
            ud[i] = (uint8_t*)cheetah_alloc_aligned(256u);
            fill_shard(ud[i], 256u, 100u + i);
        }
        for (uint32_t r = 0u; r < 4u; ++r) {
            up[r] = (uint8_t*)cheetah_alloc_aligned(256u);
            up_ref[r] = (uint8_t*)cheetah_alloc_aligned(256u);
        }
        const size_t ews_b = cheetah_plan_workspace_bytes(uplan, 256u);
        void* ews = (ews_b > 0u) ? cheetah_alloc_aligned(ews_b) : NULL;
        C11_CHECK(cheetah_plan_encode(uplan, 256u, (const void* const*)ud, (void* const*)up, ews, ews_b) == CHEETAH_SUCCESS);
        memcpy(old_s, ud[2], 256u);
        fill_shard(new_s, 256u, 777u);
        memcpy(ud[2], new_s, 256u);
        C11_CHECK(cheetah_plan_update_parity(uplan, 256u, 2u, old_s, new_s, (void* const*)up, NULL, 0u) == CHEETAH_SUCCESS);
        fill_shard(dlt_s, 256u, 888u);
        for (size_t b = 0u; b < 256u; ++b) ud[5][b] ^= dlt_s[b];
        C11_CHECK(cheetah_plan_update_parity_delta(uplan, 256u, 5u, dlt_s, (void* const*)up, NULL, 0u) == CHEETAH_SUCCESS);
        memcpy(old_s, ud[1], 256u);
        fill_shard(new_s, 256u, 999u);
        memcpy(ud[1], new_s, 256u);
        for (size_t b = 0u; b < 256u; ++b) ud[6][b] ^= dlt_s[b];
        CheetahParityUpdate batch[2];
        memset(batch, 0, sizeof(batch));
        batch[0].struct_size = sizeof(CheetahParityUpdate);
        batch[0].original_index = 1u;
        batch[0].kind = CHEETAH_UPDATE_REPLACE;
        batch[0].old_data = old_s;
        batch[0].new_data = new_s;
        batch[1].struct_size = sizeof(CheetahParityUpdate);
        batch[1].original_index = 6u;
        batch[1].kind = CHEETAH_UPDATE_DELTA;
        batch[1].delta = dlt_s;
        C11_CHECK(cheetah_plan_update_parity_batch(uplan, 256u, 2u, batch, (void* const*)up, NULL, 0u) == CHEETAH_SUCCESS);
        C11_CHECK(cheetah_plan_encode(uplan, 256u, (const void* const*)ud, (void* const*)up_ref, ews, ews_b) == CHEETAH_SUCCESS);
        for (uint32_t r = 0u; r < 4u; ++r) {
            C11_CHECK(memcmp(up[r], up_ref[r], 256u) == 0);
        }
        cheetah_free_aligned(ews);
        cheetah_free_aligned(old_s);
        cheetah_free_aligned(new_s);
        cheetah_free_aligned(dlt_s);
        for (uint32_t i = 0u; i < 8u; ++i) cheetah_free_aligned(ud[i]);
        for (uint32_t r = 0u; r < 4u; ++r) { cheetah_free_aligned(up[r]); cheetah_free_aligned(up_ref[r]); }
        cheetah_plan_destroy(uplan);
    }

    printf("cheetah_c11_api_test: PASS (ISA=%s, v%u.%u.%u, ShardEC=%u)\n",
           cheetah_isa_name(host_isa),
           CHEETAH_VERSION_MAJOR, CHEETAH_VERSION_MINOR, CHEETAH_VERSION_PATCH,
           CHEETAH_HAS_SHARD_EC);
    return 0;
}
