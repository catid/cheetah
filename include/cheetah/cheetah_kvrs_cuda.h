#ifndef CHEETAH_KVRS_CUDA_H
#define CHEETAH_KVRS_CUDA_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct cheetah_kvrs_cuda_plan cheetah_kvrs_cuda_plan;
/* RS(64,32), cost 64. One current-device plan per host thread.
 * Host buffers, synchronous. 0 success, -1 bad arguments, -2 runtime failure.
 * Capacity 1..8192. Each frame uses 64 rows of width 1..16 as in CPU KVRS.
 * accepted[f] is 1 iff a root passes CRC-32 (IEEE, little-endian bytes 28..31).
 * Only accepted messages are copied to messages + 32*f. */
int cheetah_kvrs_cuda_create(cheetah_kvrs_cuda_plan **out, int capacity);
void cheetah_kvrs_cuda_destroy(cheetah_kvrs_cuda_plan *plan);
int cheetah_kvrs_cuda_decode(cheetah_kvrs_cuda_plan *plan, int batch, const uint16_t *symbols,
    const double *probabilities, int width, uint8_t *messages, uint8_t *accepted);
#ifdef __cplusplus
}
#endif
#endif
