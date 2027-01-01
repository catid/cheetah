#pragma once
#include "field.cuh"
namespace cheetah_cuda::detail {
struct Repair {
    U d;             // number of missing data shards
    U* ids;          // sorted targets, data first
    U* rows;         // d independent surviving parity equations
    U* destinations; // parity row -> target index, or ~0u if it must validate
    F* factors;
    F* weights;
    D F inverse(Code c, U i, U j) const {
        F x = c.point[ids[i]], y = c.point[c.k + rows[j]];
        return c.f.div(c.f.mul(factors[i], factors[d + j]), x ^ y);
    }
};

// Small repairs reuse the same matrix for every packet. Materialize it
// once, parallel over coefficients, instead of chaining logs per thread.
__global__ void prepare_weights(Code c, Repair a) {
    U k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (a.d + c.r) * a.d)
        return;
    U i = k / a.d, t = k % a.d;
    a.weights[k] = i < a.d ? a.inverse(c, i, t) : c.entry(i - a.d, a.ids[t]);
}

// Cauchy inverse. Each side contributes prod(opposite differences) /
// (scale * prod(nonzero same-side differences)). Sum logs across a warp.
__global__ void factors(Code c, Repair a) {
    U idx = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (idx >= 2 * a.d)
        return;
    bool data = idx < a.d;
    U slot = data ? a.ids[idx] : c.k + a.rows[idx - a.d];
    F x = c.point[slot];
    long long sum = 0;
    for (U j = lane; j < a.d; j += 32) {
        F dx = x ^ c.point[a.ids[j]], dy = x ^ c.point[c.k + a.rows[j]];
        // log[0] is zero by construction, omitting the diagonal.
        sum += int(c.f.log[dy]) - int(c.f.log[dx]);
    }
    for (U mask = 16; mask; mask >>= 1)
        sum += __shfl_xor_sync(~0u, sum, mask);
    if (!lane) {
        int v = ((data ? sum : -sum) - c.f.log[c.scale[slot]]) % 65535;
        a.factors[idx] = c.f.exp[65535 + v];
    }
}

template <bool validate, bool wide, Kernel mode>
__global__ void apply(Code c, Repair a, const byte* syn, byte* delta, U* dirty) {
    __shared__ Lut lut[mode == Kernel::shared ? 256 : 1];
    init_lut<mode>(lut);
    U j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j >= c.bytes / 16)
        return;
    uint4 v = {};
    if constexpr (validate)
        v = get<wide>(syn + size_t(i) * c.bytes, j);
    for (U t = 0; t < a.d; ++t) {
        F w = a.weights  ? a.weights[((validate ? a.d : 0) + i) * a.d + t]
              : validate ? c.entry(i, a.ids[t])
                         : a.inverse(c, i, t);
        const byte* src = validate ? delta + size_t(t) * c.bytes : syn + size_t(a.rows[t]) * c.bytes;
        v = add(v, times<wide, mode>(get<wide>(src, j), w, lut));
    }
    U target = validate ? a.destinations[i] : i;
    if (target != ~0u)
        put<wide>(delta + size_t(target) * c.bytes, j, v);
    else
        flag<wide>(dirty, j, v);
}
template <bool validate>
__global__ void apply_scalar(Code c, Repair a, const byte* syn, byte* delta, U* dirty) {
    U j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j >= c.symbols())
        return;
    F v = validate ? c.read(syn + size_t(i) * c.bytes, j) : 0;
    for (U t = 0; t < a.d; ++t) {
        F w = validate ? c.entry(i, a.ids[t]) : a.inverse(c, i, t);
        const byte* src = validate ? delta + size_t(t) * c.bytes : syn + size_t(a.rows[t]) * c.bytes;
        v ^= c.f.mul(c.read(src, j), w);
    }
    U target = validate ? a.destinations[i] : i;
    if (target != ~0u)
        c.write(delta + size_t(target) * c.bytes, j, v);
    else if (v)
        atomicMax(dirty, j + 1);
}
template <bool validate, bool wide, Kernel mode>
void apply_rows(Code c, Repair a, const byte* syn, byte* delta, U* dirty, cudaStream_t stream) {
    U count = validate ? c.r : a.d;
    if (!count)
        return;
    if (c.bytes % 64)
        apply_scalar<validate>
            <<<dim3((c.bytes - 1) / 128 + 1, count), 128, 0, stream>>>(c, a, syn, delta, dirty);
    else
        apply<validate, wide, mode>
            <<<dim3((c.bytes - 1) / 2048 + 1, count), 128, 0, stream>>>(c, a, syn, delta, dirty);
}
__global__ void commit(byte* stripe, const byte* delta, const U* ids, U bytes) {
    U j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j < bytes)
        stripe[size_t(ids[i]) * bytes + j] ^= delta[size_t(i) * bytes + j];
}
} // namespace cheetah_cuda::detail
