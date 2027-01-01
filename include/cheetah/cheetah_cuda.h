#ifndef CHEETAH_CUDA_H
#define CHEETAH_CUDA_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct cheetah_cuda_plan cheetah_cuda_plan;
enum cheetah_cuda_kernel {
    CHEETAH_CUDA_SHARED, CHEETAH_CUDA_CONSTANT, CHEETAH_CUDA_BITSLICE,
    CHEETAH_CUDA_FUSED, CHEETAH_CUDA_SPLIT, CHEETAH_CUDA_TMA
};
/* Keep the creation device current. Use one stream at a time per plan.
 * 0 success, 1 uncorrectable, -1 invalid arguments, -2 resource/runtime error.
 * Stripe is (k+r) contiguous device shards, data first. Use 16-byte aligned
 * buffers. k,r >= 1, k+r <= 65536. Use even shard sizes above 256 shards. */
int cheetah_cuda_create(cheetah_cuda_plan **out, unsigned k, unsigned r,
                        unsigned bytes, int kernel);
void cheetah_cuda_destroy(cheetah_cuda_plan *plan);
/* Asynchronous. stream is a cudaStream_t or NULL. Synchronize before
 * consuming results, switching streams or destroying a plan. Provide a
 * disjoint device mismatch word (zero if valid) and optional r*bytes residual. */
int cheetah_cuda_encode(cheetah_cuda_plan *plan, void *stripe, void *stream);
int cheetah_cuda_verify(cheetah_cuda_plan *plan, const void *stripe,
                        unsigned *mismatch, void *residual, void *stream);
/* Synchronous. Pass a host list of distinct erased shard indices, NULL if
 * count is zero. Recover supports count <= r. Locate/correct require
 * count + 2*errors <= min(64,r). Supply space for 32 host indices. */
int cheetah_cuda_recover(cheetah_cuda_plan *plan, void *stripe,
                         const unsigned *erased, unsigned count, void *stream);
int cheetah_cuda_locate(cheetah_cuda_plan *plan, const void *stripe,
                        const unsigned *erased, unsigned count,
                        unsigned *errors, unsigned *found, void *stream);
int cheetah_cuda_correct(cheetah_cuda_plan *plan, void *stripe,
                         const unsigned *erased, unsigned count,
                         unsigned *errors, unsigned *found, void *stream);
#ifdef __cplusplus
}
#endif
#endif
