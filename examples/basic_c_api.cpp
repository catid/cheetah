// Basic Leopard-style C API example using include/cheetah.h.
// Demonstrates cheetah_init(), cheetah_workspace_bytes(), cheetah_encode(), and cheetah_decode().

#include "cheetah.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main() {
    const CheetahResult init_rc = cheetah_init();
    if (init_rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "cheetah_init failed: %s\n", cheetah_result_string(init_rc));
        return 1;
    }

    const uint32_t original_count = 32;
    const uint32_t recovery_count = 8;
    const size_t buffer_bytes = 4096;  // Multiple of 64 bytes

    // Allocate 64-byte aligned original, recovery, and output buffers.
    std::vector<uint8_t*> orig_bufs(original_count);
    std::vector<uint8_t*> rec_bufs(recovery_count);
    std::vector<uint8_t*> out_bufs(original_count);
    std::vector<const void*> orig_ptrs(original_count);
    std::vector<void*> rec_ptrs(recovery_count);

    for (uint32_t i = 0; i < original_count; ++i) {
        orig_bufs[i] = static_cast<uint8_t*>(cheetah_alloc_aligned(buffer_bytes));
        out_bufs[i] = static_cast<uint8_t*>(cheetah_alloc_aligned(buffer_bytes));
        for (size_t b = 0; b < buffer_bytes; ++b) {
            orig_bufs[i][b] = static_cast<uint8_t>((i * 37u + b * 13u + 7u) & 0xFFu);
        }
        std::memset(out_bufs[i], 0, buffer_bytes);
        orig_ptrs[i] = orig_bufs[i];
    }
    for (uint32_t r = 0; r < recovery_count; ++r) {
        rec_bufs[r] = static_cast<uint8_t*>(cheetah_alloc_aligned(buffer_bytes));
        std::memset(rec_bufs[r], 0, buffer_bytes);
        rec_ptrs[r] = rec_bufs[r];
    }

    // Allocate reusable 64-byte aligned workspace.
    const size_t ws_bytes =
        cheetah_workspace_bytes(original_count, recovery_count, buffer_bytes, nullptr);
    void* workspace = cheetah_alloc_aligned(ws_bytes);

    // 1. Encode: generate 8 recovery shards from 32 original shards.
    CheetahResult rc = cheetah_encode(buffer_bytes, original_count, recovery_count,
                                      orig_ptrs.data(), rec_ptrs.data(), workspace, ws_bytes);
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "cheetah_encode failed: %s\n", cheetah_result_string(rc));
        return 1;
    }

    // 2. Simulate losing 6 original shards and 2 recovery shards (total 8 <= recovery_count).
    std::vector<const void*> dec_orig = orig_ptrs;
    std::vector<const void*> dec_rec(recovery_count);
    for (uint32_t r = 0; r < recovery_count; ++r) dec_rec[r] = rec_bufs[r];
    std::vector<void*> recovered_ptrs(original_count, nullptr);

    const uint32_t lost_orig_indices[] = {0, 5, 11, 17, 23, 31};
    for (uint32_t idx : lost_orig_indices) {
        dec_orig[idx] = nullptr;
        recovered_ptrs[idx] = out_bufs[idx];
    }
    dec_rec[1] = nullptr;
    dec_rec[6] = nullptr;

    // 3. Decode: recover all 6 missing original shards.
    rc = cheetah_decode(buffer_bytes, original_count, recovery_count, dec_orig.data(),
                        dec_rec.data(), recovered_ptrs.data(), workspace, ws_bytes);
    if (rc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "cheetah_decode failed: %s\n", cheetah_result_string(rc));
        return 1;
    }

    // 4. Verify bit-exact recovery.
    for (uint32_t idx : lost_orig_indices) {
        if (std::memcmp(orig_bufs[idx], out_bufs[idx], buffer_bytes) != 0) {
            std::fprintf(stderr, "Mismatch on recovered shard %u!\n", idx);
            return 1;
        }
    }

    std::printf("basic_c_api: encoded (%u+%u) x %zu B, recovered 6 lost data + 2 lost parity cleanly.\n",
                original_count, recovery_count, buffer_bytes);

    cheetah_free_aligned(workspace);
    for (uint8_t* p : orig_bufs) cheetah_free_aligned(p);
    for (uint8_t* p : rec_bufs) cheetah_free_aligned(p);
    for (uint8_t* p : out_bufs) cheetah_free_aligned(p);
    return 0;
}
