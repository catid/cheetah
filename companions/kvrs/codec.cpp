#include <cheetah/cheetah_kvrs.h>
#include "matrix.hpp"
using namespace cheetah_soft_rs;
struct cheetah_kvrs_plan : RS { using RS::RS; };

int cheetah_kvrs_create(cheetah_kvrs_plan **out, int n, int k) try {
    if (!out || n < 10 || n > 512 || k < 5 || k > n - 5) return -1;
    int span = 1;
    while (span < std::min(k, n-k)) span *= 2;
    if (n <= 256 && std::max(k,n-k) + span > 256) return -1;
    *out = new cheetah_kvrs_plan(n,k);
    return 0;
} catch (...) { return -2; }

void cheetah_kvrs_destroy(cheetah_kvrs_plan *plan) { delete plan; }

int cheetah_kvrs_encode(const cheetah_kvrs_plan *plan, const F *data, F *word) try {
    if (!plan || !data || !word) return -1;
    for (int i = 0; i < plan->k; ++i) if (data[i] >= plan->size) return -1;
    auto result = plan->encode(Poly(data,data+plan->k));
    std::copy(result.begin(),result.end(),word);
    return 0;
} catch (...) { return -2; }

int cheetah_kvrs_decode(const cheetah_kvrs_plan *plan, const F *s, const double *p,
    int width, int cost, cheetah_kvrs_verify verify, void *ctx, F *word) try {
    if (!plan || !s || !p || !word || !verify || width < 1 || width > 16 ||
        cost < plan->k || cost > 8192) return -1;
    auto result = plan->decode(matrix(*plan,s,p,width),cost);
    for (const auto &w : result.words) {
        if (verify(w.data(),plan->n,ctx) <= 0) continue;
        std::copy(w.begin(),w.end(),word);
        return 0;
    }
    return 1;
} catch (const std::invalid_argument &) { return -1; }
  catch (...) { return -2; }
