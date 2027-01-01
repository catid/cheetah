#pragma once
#include "field.cuh"

namespace cheetah_cuda::detail {
template <bool wide> D void emit(Code c, byte* dst, const byte* parity, U* mismatch, U row, U j, uint4 v) {
    size_t off = size_t(row) * c.bytes;
    if (mismatch) {
        v = add(v, get<wide>(parity + off, j));
        flag<wide>(mismatch, j, v);
    }
    put<wide>(dst + off, j, v);
}

// The general path covers Direct, both spill directions, and compact tails.
__global__ void scalar_rows(Code c, const byte* src, byte* dst, U* mismatch) {
    U j = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (j >= c.symbols())
        return;
    F v = 0;
    for (U i = 0; i < c.k; ++i)
        v ^= c.f.mul(c.entry(row, i), c.read(src + size_t(i) * c.bytes, j));
    if (mismatch) {
        v ^= c.read(src + size_t(c.k + row) * c.bytes, j);
        if (v)
            atomicMax(mismatch, j + 1);
    }
    c.write(dst + size_t(row) * c.bytes, j, v);
}

template <bool wide, Kernel mode, int rows>
__global__ void dense(Code c, const byte* src, byte* dst, U* mismatch) {
    __shared__ Lut lut[mode == Kernel::shared ? 256 : 1];
    init_lut<mode>(lut);
    U j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * rows;
    if (j >= c.bytes / 16)
        return;
    uint4 acc[rows] = {};
    for (U i = blockIdx.z; i < c.k; i += gridDim.z) {
        uint4 a = get<wide>(src + size_t(i) * c.bytes, j);
#pragma unroll
        for (int b = 0; b < rows; ++b)
            if (r + b < c.r) {
                F w = c.entry(r + b, i);
                acc[b] = add(acc[b], w == 1 ? a : times<wide, mode>(a, w, lut));
            }
    }
#pragma unroll
    for (int b = 0; b < rows; ++b)
        if (r + b < c.r)
            emit<wide>(c, dst, src + size_t(c.k) * c.bytes, mismatch, blockIdx.z * c.r + r + b, j, acc[b]);
}

template <bool wide>
__global__ void finish_dense(Code c, const byte* work, const byte* parity, byte* dst, U* mismatch) {
    U j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (j >= c.bytes / 16)
        return;
    uint4 v = {};
    for (U i = 0; i < c.partitions; ++i)
        v = add(v, get<wide>(work + size_t(i * c.r + r) * c.bytes, j));
    emit<wide>(c, dst, parity, mismatch, r, j, v);
}

template <bool wide, Kernel mode, bool inverse> D void butterfly(uint4& a, uint4& b, F w, const Lut* lut) {
    if constexpr (inverse)
        b = add(b, a);
    if (w)
        a = add(a, times<wide, mode>(b, w, lut));
    if constexpr (!inverse)
        b = add(b, a);
}

// A tile works on 64 consecutive rows or on 64 rows spaced 64 apart.
// The latter takes care of the upper six stages of a 4096-point transform.
// Sum independent cosets on the first forward load, before evaluation at zero.
template <bool wide, bool inverse, int shift> D uint4 input(Code c, const byte* src, U row, U j) {
    uint4 v = get<wide>(src + size_t(row) * c.bytes, j);
    if constexpr (!inverse)
        if ((1u << (shift + 6)) == c.r) {
            for (U i = c.r; i < c.k; i += c.r)
                v = add(v, get<wide>(src + size_t(i + row) * c.bytes, j));
        }
    return v;
}
template <bool wide, bool inverse, int shift>
D void output(Code c, byte* dst, const byte* parity, U* mismatch, U row, U j, uint4 v) {
    if constexpr (!inverse && shift == 0)
        emit<wide>(c, dst, parity, mismatch, row, j, v);
    else
        put<wide>(dst + size_t(row) * c.bytes, j, v);
}
D F tw(Code c, U coord, U stage) {
    return c.twiddle[(32768u >> stage) + (coord >> (stage + 1))];
}

template <bool wide, Kernel mode, bool inverse, int shift>
__global__ void shared_tile(Code c, const byte* src, byte* dst, const byte* parity, U* mismatch, U group) {
    __shared__ Lut lut[mode == Kernel::shared ? 256 : 1];
    __shared__ uint4 v[64][8];
    init_lut<mode>(lut);
    U lane = threadIdx.x % 8, pair = threadIdx.x / 8, j = blockIdx.x * 8 + lane;
    U base = (blockIdx.y >> shift) << (shift + 6) | (blockIdx.y & ((1 << shift) - 1));
    U a = base + (pair << shift), b = a + (32 << shift);
    uint4 left = {}, right = {};
    // For large 64-point stripes, combine three independently interpolated
    // cosets in registers before writing any intermediate coefficients.
    for (U it = 0; it < group; ++it) {
        U offset = it * gridDim.y * 64;
        if (it)
            __syncthreads();
        v[pair][lane] = input<wide, inverse, shift>(c, src, a + offset, j);
        v[pair + 32][lane] = input<wide, inverse, shift>(c, src, b + offset, j);
#pragma unroll
        for (int n = 0; n < 6; ++n) {
            constexpr U origin = inverse ? 1 : 0;
            U s = inverse ? n : 5 - n, step = 1u << s;
            U lo = pair + (pair & ~(step - 1)), hi = lo + step;
            F w = tw(c, origin * c.r + offset + base + (lo << shift), shift + s);
            __syncthreads();
            uint4 x = v[lo][lane], y = v[hi][lane];
            butterfly<wide, mode, inverse>(x, y, w, lut);
            v[lo][lane] = x;
            v[hi][lane] = y;
        }
        __syncthreads();
        left = add(left, v[pair][lane]);
        right = add(right, v[pair + 32][lane]);
    }
    output<wide, inverse, shift>(c, dst, parity, mismatch, a, j, left);
    output<wide, inverse, shift>(c, dst, parity, mismatch, b, j, right);
}

// H2 uses a warp for 64 rows by 64 bytes. Each lane owns eight uint4
// values. Three stages use register pairs and three exchange across lanes.
D uint4 exchange(uint4 x, U delta) {
    return {__shfl_xor_sync(~0u, x.x, delta), __shfl_xor_sync(~0u, x.y, delta),
            __shfl_xor_sync(~0u, x.z, delta), __shfl_xor_sync(~0u, x.w, delta)};
}
template <bool wide, bool inverse, int shift>
__global__ void register_tile(Code c, const byte* src, byte* dst, const byte* parity, U* mismatch) {
    U lane = threadIdx.x % 32, group = lane / 4, j = (blockIdx.x * 4 + threadIdx.x / 32) * 4 + lane % 4;
    if (j >= c.bytes / 16)
        return;
    U base = (blockIdx.y >> shift) << (shift + 6) | (blockIdx.y & ((1 << shift) - 1));
    uint4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        v[i] = input<wide, inverse, shift>(c, src, base + ((group * 8 + i) << shift), j);
#pragma unroll
    for (int n = 0; n < 6; ++n) {
        int s = inverse ? n : 5 - n;
        U coord = (inverse ? c.r : 0) + base + ((group * 8) << shift);
        if (s < 3) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (!(i & (1 << s))) {
                    F w = tw(c, coord + (i << shift), shift + s);
                    butterfly<wide, Kernel::bitslice, inverse>(v[i], v[i + (1 << s)], w, nullptr);
                }
        } else {
            F w = tw(c, coord, shift + s);
            U delta = 1u << (s - 1);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint4 other = exchange(v[i], delta);
                bool high = lane & delta;
                uint4 a = high ? other : v[i], b = high ? v[i] : other;
                butterfly<wide, Kernel::bitslice, inverse>(a, b, w, nullptr);
                v[i] = high ? b : a;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        output<wide, inverse, shift>(c, dst, parity, mismatch, base + ((group * 8 + i) << shift), j, v[i]);
}

template <bool wide, Kernel mode, bool inverse, int shift>
void launch_tile(Code c, const byte* src, byte* dst, const byte* parity, U* mismatch, cudaStream_t stream,
                 U group = 1) {
    U tiles = (inverse ? c.k : c.r) / 64 / group;
    if constexpr (mode == Kernel::bitslice)
        register_tile<wide, inverse, shift>
            <<<dim3((c.bytes - 1) / 256 + 1, tiles), 128, 0, stream>>>(c, src, dst, parity, mismatch);
    else
        shared_tile<wide, mode, inverse, shift>
            <<<dim3(c.bytes / 128, tiles), 256, 0, stream>>>(c, src, dst, parity, mismatch, group);
}
template <bool wide, Kernel mode>
void encode_rows(Code c, const byte* src, byte* dst, byte* work, U* mismatch, cudaStream_t stream) {
    const byte* parity = src + size_t(c.k) * c.bytes;
    if (c.twiddle) {
        U group = mode != Kernel::bitslice && c.r == 64 && !(c.k % 192) &&
                          size_t(c.k) * c.bytes >= 16 * 1024 * 1024
                      ? 3
                      : 1;
        launch_tile<wide, mode, true, 0>(c, src, work, nullptr, nullptr, stream, group);
        c.k /= group;
        if (c.r == 4096) {
            launch_tile<wide, mode, true, 6>(c, work, work, nullptr, nullptr, stream);
            launch_tile<wide, mode, false, 6>(c, work, work, nullptr, nullptr, stream);
        }
        launch_tile<wide, mode, false, 0>(c, work, dst, parity, mismatch, stream);
    } else if (c.bytes % 64 == 0) {
        dense<wide, mode, 4>
            <<<dim3((c.bytes - 1) / 2048 + 1, (c.r + 3) / 4, c.partitions), 128, 0, stream>>>(
                c, src, work ? work : dst, work ? nullptr : mismatch);
        if (work)
            finish_dense<wide>
                <<<dim3((c.bytes - 1) / 2048 + 1, c.r), 128, 0, stream>>>(c, work, parity, dst, mismatch);
    } else {
        scalar_rows<<<dim3((c.bytes - 1) / 128 + 1, c.r), 128, 0, stream>>>(c, src, dst, mismatch);
    }
}
} // namespace cheetah_cuda::detail
