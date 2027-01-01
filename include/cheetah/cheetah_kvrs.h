#ifndef CHEETAH_KVRS_H
#define CHEETAH_KVRS_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct cheetah_kvrs_plan cheetah_kvrs_plan;
typedef int (*cheetah_kvrs_verify)(const uint16_t *word, int n, void *context);
/* Synchronous host calls. 0 success, 1 no accepted word, -1 invalid argument,
 * -2 resource or arithmetic failure. Use 5 <= k <= n-5, n <= 512. The larger
 * side plus the smaller side rounded up to a power of two must fit the field.
 * Symbols are bytes for n <= 256, otherwise 16-bit tower elements. */
int cheetah_kvrs_create(cheetah_kvrs_plan **out, int n, int k);
void cheetah_kvrs_destroy(cheetah_kvrs_plan *plan);
int cheetah_kvrs_encode(const cheetah_kvrs_plan *plan, const uint16_t *data, uint16_t *word);
/* Row-major n by width (1..16) distinct hypotheses. Highest probability
 * first, positive row mass <= 1. Cost k..8192. A positive verifier return
 * accepts a candidate. Only then is the n-symbol output replaced. */
int cheetah_kvrs_decode(const cheetah_kvrs_plan *plan, const uint16_t *symbols,
    const double *probabilities, int width, int cost, cheetah_kvrs_verify verify,
    void *context, uint16_t *word);
#ifdef __cplusplus
}
#endif
#endif
