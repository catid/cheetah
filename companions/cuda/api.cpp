#include <cheetah/cheetah_cuda.h>
#include "cheetah_cuda.hpp"
#include <algorithm>
#include <stdexcept>

using namespace cheetah_cuda;
struct cheetah_cuda_plan {
    unsigned parity;
    Plan impl;
};

namespace {
template<class F> int invoke(F fn) noexcept {
    try { return fn(); }
    catch (const std::invalid_argument &) { return -1; }
    catch (...) { return -2; }
}
std::vector<unsigned> indices(const unsigned *p, unsigned n) {
    return n ? std::vector<unsigned>(p,p+n) : std::vector<unsigned>{};
}
int report(const Result &r, unsigned *errors, unsigned *found) {
    if (!r.decodable || r.errors.size() > 32) return 1;
    std::copy(r.errors.begin(),r.errors.end(),errors);
    *found = static_cast<unsigned>(r.errors.size());
    return 0;
}
}

int cheetah_cuda_create(cheetah_cuda_plan **out, unsigned k, unsigned r,
                        unsigned bytes, int kernel) {
    if (!out || kernel < 0 || kernel > CHEETAH_CUDA_TMA) return -1;
    return invoke([&] {
        *out = new cheetah_cuda_plan{r,Plan(k,r,bytes,static_cast<Kernel>(kernel))};
        return 0;
    });
}
void cheetah_cuda_destroy(cheetah_cuda_plan *p) { delete p; }

int cheetah_cuda_encode(cheetah_cuda_plan *p, void *stripe, void *s) {
    if (!p || !stripe) return -1;
    return invoke([&] { p->impl.encode(stripe,static_cast<cudaStream_t>(s)); return 0; });
}
int cheetah_cuda_verify(cheetah_cuda_plan *p, const void *stripe, unsigned *flag,
                        void *residual, void *s) {
    if (!p || !stripe) return -1;
    return invoke([&] {
        p->impl.verify(stripe,flag,residual,static_cast<cudaStream_t>(s));
        return 0;
    });
}
int cheetah_cuda_recover(cheetah_cuda_plan *p, void *stripe, const unsigned *e,
                         unsigned n, void *s) {
    if (!p || !stripe || n > p->parity || (n && !e)) return -1;
    return invoke([&] {
        return p->impl.recover(stripe,indices(e,n),static_cast<cudaStream_t>(s)) ? 0 : 1;
    });
}
int cheetah_cuda_locate(cheetah_cuda_plan *p, const void *stripe, const unsigned *e,
                        unsigned n, unsigned *errors, unsigned *found, void *s) {
    if (!p || !stripe || n > p->parity || (n && !e) || !errors || !found) return -1;
    return invoke([&] {
        return report(p->impl.locate(stripe,indices(e,n),static_cast<cudaStream_t>(s)),errors,found);
    });
}
int cheetah_cuda_correct(cheetah_cuda_plan *p, void *stripe, const unsigned *e,
                         unsigned n, unsigned *errors, unsigned *found, void *s) {
    if (!p || !stripe || n > p->parity || (n && !e) || !errors || !found) return -1;
    return invoke([&] {
        return report(p->impl.correct(stripe,indices(e,n),static_cast<cudaStream_t>(s)),errors,found);
    });
}
