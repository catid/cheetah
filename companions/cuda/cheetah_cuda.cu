#include "cheetah_cuda.hpp"
#include "model.hpp"
#include "encode.cuh"
#include "strip.cuh"
#include "locate.cuh"
#include "repair.cuh"
#include <type_traits>

namespace cheetah_cuda {
using namespace detail;
struct Plan::Impl : Model {
    Kernel mode;
    Buffer<U> scratch;
    Buffer<F> fac, weights;
    Buffer<Locator> locator;
    Impl(U k, U r, U bytes, Kernel kernel) : Model(k, r, bytes, kernel>=Kernel::fused), mode(kernel) {
        if (mode < Kernel::shared || mode > Kernel::tma)
            throw std::invalid_argument("invalid kernel");
        scratch.alloc(4 * r);
        fac.alloc(2 * r);
        locator.alloc(1);
        weights.alloc(2 * std::min(r, 64u) * r);
    }
    template <bool wide, class Fn> void select(Fn fn) {
        switch (mode) {
        case Kernel::shared:
            fn(std::bool_constant<wide>{}, std::integral_constant<Kernel, Kernel::shared>{});
            break;
        case Kernel::split: case Kernel::fused: case Kernel::tma:
        case Kernel::constant:
            fn(std::bool_constant<wide>{}, std::integral_constant<Kernel, Kernel::constant>{});
            break;
        case Kernel::bitslice:
            fn(std::bool_constant<wide>{}, std::integral_constant<Kernel, Kernel::bitslice>{});
            break;
        }
    }
    template <class Fn> void dispatch(Fn fn) {
        if (c.wide)
            select<true>(fn);
        else
            select<false>(fn);
        check(cudaGetLastError());
    }
    void run(const byte* src, byte* dst, U* mismatch, cudaStream_t stream) {
        if (!src || !dst || (c.bytes % 64 == 0 && ((uintptr_t(src) | uintptr_t(dst)) & 15)))
            throw std::invalid_argument("stripe and residual need 16-byte alignment");
        if (mismatch)
            check(cudaMemsetAsync(mismatch, 0, sizeof(U), stream));
        if(mode>=Kernel::fused && c.twiddle && c.r==64){
            if(c.wide) strips<true>(c,src,dst,mismatch,stream,mode);
            else strips<false>(c,src,dst,mismatch,stream,mode);
            check(cudaGetLastError());
            return;
        }
        dispatch([&](auto wide, auto kernel) {
            encode_rows<wide.value, kernel.value>(c, src, dst, work.ptr, mismatch, stream);
        });
    }
    // Solve for data differences, derive missing parity differences, and
    // require every other check row to vanish before any caller write.
    U solve(const std::vector<U>& targets, cudaStream_t stream) {
        U r = c.r;
        U d = std::lower_bound(targets.begin(), targets.end(), c.k) - targets.begin();
        std::vector<U> list(3 * r, ~0u);
        std::copy(targets.begin(), targets.end(), list.begin());
        for (U i = d; i < targets.size(); ++i)
            list[2 * r + targets[i] - c.k] = i;
        for (U j = 0, n = 0; j < r && n < d; ++j)
            if (list[2 * r + j] == ~0u)
                list[r + n++] = j;
        U* ptr = scratch.ptr;
        check(cudaMemcpyAsync(ptr, list.data(), list.size() * sizeof(U), cudaMemcpyHostToDevice, stream));
        Repair a{d, ptr, ptr + r, ptr + 2 * r, fac.ptr, d <= 64 && !(c.bytes % 64) ? weights.ptr : nullptr};
        if (d)
            factors<<<(2 * d + 3) / 4, 128, 0, stream>>>(c, a);
        if (d && a.weights)
            prepare_weights<<<((d + r) * d + 127) / 128, 128, 0, stream>>>(c, a);
        check(cudaMemsetAsync(dirty.ptr, 0, sizeof(U), stream));
        dispatch([&](auto wide, auto kernel) {
            apply_rows<false, wide.value, kernel.value>(c, a, syndrome.ptr, delta.ptr, dirty.ptr, stream);
            apply_rows<true, wide.value, kernel.value>(c, a, syndrome.ptr, delta.ptr, dirty.ptr, stream);
        });
        U bad;
        check(cudaMemcpyAsync(&bad, dirty.ptr, sizeof(U), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        return bad;
    }
    Result decode(const byte* src, byte* dst, std::vector<U> erased, bool find, cudaStream_t stream) {
        U limit = find ? std::min(64u, c.r) : c.r;
        if (erased.size() > limit)
            return {false, {}};
        U s = static_cast<U>(erased.size());
        std::sort(erased.begin(), erased.end());
        if (!erased.empty() && (erased.back() >= c.k + c.r ||
                                std::adjacent_find(erased.begin(), erased.end()) != erased.end()))
            throw std::invalid_argument("duplicate or out-of-range erasure");
        run(src, syndrome.ptr, dirty.ptr, stream);
        U* known = scratch.ptr + 3 * c.r;
        if (find && s)
            check(cudaMemcpyAsync(known, erased.data(), s * sizeof(U), cudaMemcpyHostToDevice, stream));
        std::vector<U> errors, targets;
        for (;;) {
            if (find) {
                // If one symbol misses some faults, validation provides a new
                // witness. Always decode that symbol of the ORIGINAL residual.
                detail::moments<<<limit, 32, 0, stream>>>(c, syndrome.ptr, dirty.ptr, locator.ptr);
                key_equation<<<1, 32, 0, stream>>>(c, locator.ptr, known, s, dirty.ptr);
                roots<<<ngroups, 256, 0, stream>>>(c, locator.ptr, groups.ptr, slots.ptr);
                check(cudaGetLastError());
                Locator p{};
                check(cudaMemcpyAsync(&p, locator.ptr, offsetof(Locator, monic), cudaMemcpyDeviceToHost,
                                      stream));
                check(cudaStreamSynchronize(stream));
                if (p.degree > 32 || p.found != p.degree)
                    return {false, {}};
                size_t old = errors.size();
                for (U i = 0; i < p.found; ++i) {
                    U id = p.roots[i];
                    if (std::binary_search(erased.begin(), erased.end(), id))
                        return {false, {}};
                    if (std::find(errors.begin(), errors.end(), id) == errors.end())
                        errors.push_back(id);
                }
                if (2 * errors.size() + s > limit || (!targets.empty() && errors.size() == old))
                    return {false, {}};
                std::sort(errors.begin(), errors.end());
            }
            targets = erased;
            targets.insert(targets.end(), errors.begin(), errors.end());
            std::sort(targets.begin(), targets.end());
            if (!solve(targets, stream))
                break;
            if (!find || targets.empty() || 2 * errors.size() + s + 2 > limit)
                return {false, {}};
        }
        if (dst && !targets.empty()) {
            commit<<<dim3((c.bytes - 1) / 256 + 1, targets.size()), 256, 0, stream>>>(dst, delta.ptr,
                                                                                      scratch.ptr, c.bytes);
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
        }
        return {true, errors};
    }
};
Plan::Plan(U k, U r, U bytes, Kernel kernel) : p(new Impl(k, r, bytes, kernel)) {}
Plan::~Plan() = default;
void Plan::encode(void* stripe, cudaStream_t stream) {
    auto* src = static_cast<byte*>(stripe);
    if (!src)
        throw std::invalid_argument("null stripe");
    p->run(src, src + size_t(p->c.k) * p->c.bytes, nullptr, stream);
}
void Plan::verify(const void* stripe, U* mismatch, void* residual, cudaStream_t stream) {
    if (!mismatch || (uintptr_t(mismatch) & 3))
        throw std::invalid_argument("invalid mismatch word");
    auto overlaps = [](const void* a, size_t n, const void* b, size_t m) {
        uintptr_t x = uintptr_t(a), y = uintptr_t(b);
        return x <= y ? y - x < n : x - y < m;
    };
    size_t total = size_t(p->c.k + p->c.r) * p->c.bytes, parity = size_t(p->c.r) * p->c.bytes;
    if (overlaps(stripe, total, mismatch, sizeof(U)) ||
        (residual &&
         (overlaps(stripe, total, residual, parity) || overlaps(residual, parity, mismatch, sizeof(U)))))
        throw std::invalid_argument("verify buffers overlap");
    p->run(static_cast<const byte*>(stripe), residual ? static_cast<byte*>(residual) : p->syndrome.ptr,
           mismatch, stream);
}
bool Plan::recover(void* stripe, const std::vector<U>& erased, cudaStream_t stream) {
    auto* src = static_cast<byte*>(stripe);
    return p->decode(src, src, erased, false, stream).decodable;
}
Result Plan::locate(const void* stripe, const std::vector<U>& erased, cudaStream_t stream) {
    return p->decode(static_cast<const byte*>(stripe), nullptr, erased, true, stream);
}
Result Plan::correct(void* stripe, const std::vector<U>& erased, cudaStream_t stream) {
    auto* src = static_cast<byte*>(stripe);
    return p->decode(src, src, erased, true, stream);
}
} // namespace cheetah_cuda
