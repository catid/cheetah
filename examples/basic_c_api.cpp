// Basic CHEETAH_2.0 C API example using include/cheetah.h.
// Demonstrates cheetah_plan_create(), cheetah_plan_scratch_bytes(),
// cheetah_plan_encode(), cheetah_plan_verify(), and cheetah_plan_recover().

#include "cheetah.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main() {
    const uint32_t original_count = 32;
    const uint32_t recovery_count = 8;
    const uint32_t total_count = original_count + recovery_count;
    const size_t shard_bytes = 4096;

    CheetahPlan* plan = nullptr;
    CheetahResult rc = cheetah_plan_create(original_count, recovery_count, nullptr, &plan);
    if (rc != CHEETAH_SUCCESS || !plan) {
        std::fprintf(stderr, "cheetah_plan_create failed: %s\n", cheetah_result_string(rc));
        return 1;
    }

    size_t scratch_bytes = 0u;
    rc = cheetah_plan_scratch_bytes(
        plan, shard_bytes, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER | CHEETAH_OP_VERIFY, 0u, &scratch_bytes);
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "cheetah_plan_scratch_bytes failed: %s\n", cheetah_result_string(rc));
        cheetah_plan_destroy(plan);
        return 1;
    }

    std::vector<uint8_t*> orig_bufs(original_count, nullptr);
    std::vector<uint8_t*> rec_bufs(recovery_count, nullptr);
    std::vector<uint8_t*> out_bufs(original_count, nullptr);
    std::vector<const void*> orig_ptrs(original_count, nullptr);
    std::vector<void*> rec_ptrs(recovery_count, nullptr);
    std::vector<const void*> rec_const_ptrs(recovery_count, nullptr);
    void* workspace = (scratch_bytes > 0u) ? cheetah_alloc_aligned(scratch_bytes) : nullptr;

    auto cleanup = [&]() {
        cheetah_free_aligned(workspace);
        for (uint8_t* p : orig_bufs) cheetah_free_aligned(p);
        for (uint8_t* p : rec_bufs) cheetah_free_aligned(p);
        for (uint8_t* p : out_bufs) cheetah_free_aligned(p);
        cheetah_plan_destroy(plan);
    };

    if (scratch_bytes > 0u && !workspace) {
        std::fprintf(stderr, "cheetah_alloc_aligned failed for scratch (%zu B)\n", scratch_bytes);
        cleanup();
        return 1;
    }

    for (uint32_t i = 0; i < original_count; ++i) {
        orig_bufs[i] = static_cast<uint8_t*>(cheetah_alloc_aligned(shard_bytes));
        out_bufs[i] = static_cast<uint8_t*>(cheetah_alloc_aligned(shard_bytes));
        if (!orig_bufs[i] || !out_bufs[i]) {
            cleanup();
            return 1;
        }
        for (size_t b = 0; b < shard_bytes; ++b) {
            orig_bufs[i][b] = static_cast<uint8_t>((i * 37u + b * 13u + 7u) & 0xFFu);
        }
        std::memset(out_bufs[i], 0, shard_bytes);
        orig_ptrs[i] = orig_bufs[i];
    }
    for (uint32_t r = 0; r < recovery_count; ++r) {
        rec_bufs[r] = static_cast<uint8_t*>(cheetah_alloc_aligned(shard_bytes));
        if (!rec_bufs[r]) {
            cleanup();
            return 1;
        }
        std::memset(rec_bufs[r], 0, shard_bytes);
        rec_ptrs[r] = rec_bufs[r];
        rec_const_ptrs[r] = rec_bufs[r];
    }

    // 1. Encode parity shards.
    rc = cheetah_plan_encode(plan, shard_bytes, orig_ptrs.data(), rec_ptrs.data(),
                             workspace, scratch_bytes);
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "cheetah_plan_encode failed: %s\n", cheetah_result_string(rc));
        cleanup();
        return 1;
    }

    // 2. Intact-stripe parity verification.
    uint8_t valid = 0u;
    rc = cheetah_plan_verify(plan, shard_bytes, orig_ptrs.data(), rec_const_ptrs.data(),
                             &valid, workspace, scratch_bytes);
    if (rc != CHEETAH_SUCCESS || !valid) {
        std::fprintf(stderr, "cheetah_plan_verify failed: %s (valid=%u)\n",
                     cheetah_result_string(rc), valid);
        cleanup();
        return 1;
    }

    // 3. Simulate losing 6 original shards and 2 recovery shards via unified shards + erased mask.
    std::vector<void*> shards(total_count, nullptr);
    std::vector<uint8_t> erased(total_count, 0u);
    for (uint32_t i = 0; i < original_count; ++i) shards[i] = orig_bufs[i];
    for (uint32_t r = 0; r < recovery_count; ++r) shards[original_count + r] = rec_bufs[r];

    const uint32_t lost_orig_indices[] = {0, 5, 11, 17, 23, 31};
    for (uint32_t idx : lost_orig_indices) {
        erased[idx] = 1u;
        shards[idx] = out_bufs[idx];
    }
    erased[original_count + 1u] = 1u;
    shards[original_count + 1u] = nullptr;
    erased[original_count + 6u] = 1u;
    shards[original_count + 6u] = nullptr;

    rc = cheetah_plan_recover(plan, shard_bytes, shards.data(), erased.data(),
                              CHEETAH_RECOVER_DATA_ONLY, workspace, scratch_bytes);
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "cheetah_plan_recover failed: %s\n", cheetah_result_string(rc));
        cleanup();
        return 1;
    }

    for (uint32_t idx : lost_orig_indices) {
        if (std::memcmp(orig_bufs[idx], out_bufs[idx], shard_bytes) != 0) {
            std::fprintf(stderr, "Mismatch on recovered shard %" PRIu32 "!\n", idx);
            cleanup();
            return 1;
        }
    }

    std::printf("basic_c_api: encoded (%" PRIu32 "+%" PRIu32 ") x %zu B [%s], recovered all 6 lost data shards cleanly!\n",
                original_count, recovery_count, shard_bytes,
                cheetah_isa_name(cheetah_detected_isa()));
    cleanup();
    return 0;
}
