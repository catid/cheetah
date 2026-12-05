/* Pure C11 API compilation and smoke test for include/cheetah.h. */

#include "cheetah.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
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

    printf("cheetah_c11_api_test: PASS (ISA=%s)\n", cheetah_isa_name(host_isa));
    return 0;
}
