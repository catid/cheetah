#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <cstdint>

namespace cheetah_cuda::detail {
using byte = unsigned char;
using F = unsigned short;
using U = unsigned;
#define D __device__ __forceinline__
inline void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> struct Buffer {
    T* ptr = nullptr;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (ptr)
            cudaFree(ptr);
    }
    T* alloc(size_t n) {
        check(cudaMalloc(&ptr, n * sizeof(T)));
        return ptr;
    }
    T* upload(const std::vector<T>& v) {
        alloc(v.size());
        check(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return ptr;
    }
};

constexpr U gf8(U x, U y) {
    U z = 0;
    for (int i = 0; i < 8; ++i) {
        if (y & 1)
            z ^= x;
        x = (x << 1) ^ ((x & 128) ? 0x11d : 0);
        y >>= 1;
    }
    return z;
}
constexpr F product(F x, F y) {
    U a = x & 255, b = x >> 8, c = y & 255, d = y >> 8;
    return (gf8(a, c) ^ gf8(32, gf8(b, d))) | ((gf8(a, d) ^ gf8(b, c ^ d)) << 8);
}
inline F point(U coord) {
    constexpr byte basis[8] = {1, 0xd7, 0x4e, 0x0a, 0xc5, 0x48, 9, 0xfa};
    F p = 0;
    for (U j = 0; j < 16; ++j)
        if (coord & (1u << j))
            p ^= F(basis[j % 8]) << (j & 8);
    return p;
}

// Scalar setup and locator arithmetic. The first 256 elements form the
// identical byte subfield, so both widths can use the same log/exp tables.
struct Field {
    const F *log, *exp;
    __host__ __device__ F mul(F x, F y) const { return x && y ? exp[U(log[x]) + log[y]] : 0; }
    __host__ __device__ F inv(F x) const { return exp[65535 - log[x]]; }
    __host__ __device__ F div(F x, F y) const { return x ? exp[65535 + log[x] - log[y]] : 0; }
};
struct Tables {
    std::vector<F> log, exp;
    Field f;
    Tables() : log(65536), exp(131071), f{log.data(), exp.data()} {
        auto power = [](F x, U e) {
            F v = 1;
            for (; e; e >>= 1, x = product(x, x))
                if (e & 1)
                    v = product(v, x);
            return v;
        };
        F g = 256;
        while (power(g, 65535 / 3) == 1 || power(g, 65535 / 5) == 1 || power(g, 65535 / 17) == 1 ||
               power(g, 65535 / 257) == 1)
            ++g;
        F x = 1;
        for (U i = 0; i < 65535; ++i) {
            log[x] = i;
            exp[i] = exp[i + 65535] = x;
            x = product(x, g);
        }
        exp[131070] = 1;
    }
};
inline const Tables& tables() {
    static const Tables t;
    return t;
}

struct Code {
    U k, r, bytes;
    bool wide;
    Field f;
    const F *point, *scale, *twiddle, *moments, *gen;
    U partitions;
    D F entry(U row, U col) const {
        if (gen)
            return gen[row * k + col];
        if (r == 1)
            return 1;

        return f.div(f.mul(scale[col], scale[k + row]), point[col] ^ point[k + row]);
    }
    D U symbols() const { return bytes >> wide; }
    D F read(const byte* data, U j) const {
        if (!wide)
            return data[j];
        U base = (j / 32) * 64, width = min(32u, (bytes - base) / 2);
        return data[base + j % 32] | (U(data[base + width + j % 32]) << 8);
    }
    D void write(byte* data, U j, F x) const {
        if (!wide) {
            data[j] = x;
            return;
        }
        U base = (j / 32) * 64, width = min(32u, (bytes - base) / 2);
        data[base + j % 32] = x;
        data[base + width + j % 32] = x >> 8;
    }
};

// Three small shuffle tables decompose an input byte into 3+3+2 bits.
// __byte_perm applies one packed 3-bit lookup to four independent bytes.
struct Lut {
    uint2 a, b;
    U c;
};
struct LutBank {
    Lut v[256];
    constexpr LutBank() : v{} {
        for (U m = 0; m < 256; ++m) {
            for (U j = 0; j < 4; ++j) {
                v[m].a.x |= gf8(m, j) << (j * 8);
                v[m].a.y |= gf8(m, j + 4) << (j * 8);
                v[m].b.x |= gf8(m, j * 8) << (j * 8);
                v[m].b.y |= gf8(m, (j + 4) * 8) << (j * 8);
                v[m].c |= gf8(m, j * 64) << (j * 8);
            }
        }
    }
};
__constant__ LutBank bank;
D U shuffle_mul(U x, Lut t) {
    U v = __byte_perm(x, 0, 0x3120);
    U a = (v & 0x0707) | ((v >> 12) & 0x7070);
    U b = ((v >> 3) & 0x0707) | ((v >> 15) & 0x7070);
    U c = ((v >> 6) & 0x0303) | ((v >> 18) & 0x3030);
    return __byte_perm(t.a.x, t.a.y, a) ^ __byte_perm(t.b.x, t.b.y, b) ^ __byte_perm(t.c, 0, c);
}

// H2. Slice one bit at a time across four bytes. The mask replicates each
// selected bit over its byte lane. Advance the scalar in the 0x11d basis.
D U slice_mul(U x, U y) {
    U z = 0;
#pragma unroll
    for (int bit = 0; bit < 8; ++bit) {
        U mask = ((x >> bit) & 0x01010101u) * 255u;
        U w = y * 0x01010101u;
        asm("lop3.b32 %0,%1,%2,%3,0x78;" : "=r"(z) : "r"(z), "r"(mask), "r"(w));
        y = (y << 1) ^ ((0u - (y >> 7)) & 0x11du);
    }
    return z;
}
D uint4 add(uint4 a, uint4 b) {
    return {a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w};
}
template <Kernel mode> struct ByteMul {
    Lut t;
    U m;
    D ByteMul(const Lut* l, U x) : m(x) {
        if constexpr (mode == Kernel::shared)
            t = l[x];
        if constexpr (mode == Kernel::constant)
            t = bank.v[x];
    }
    D U operator()(U x) const {
        if constexpr (mode == Kernel::bitslice)
            return slice_mul(x, m);
        else
            return shuffle_mul(x, t);
    }
};
template <bool wide, Kernel mode> D uint4 times(uint4 x, F w, const Lut* lut) {
    U a = w & 255, b = w >> 8;
    ByteMul<mode> m(lut, a);
    if constexpr (wide) {
        if (b) {
            // t=lo*a, lo'=t+hi*(0x20*b), hi'=t+(lo+hi)*(a+b)
            U ab = slice_mul(b, 32) & 255;
            ByteMul<mode> n(lut, ab), q(lut, a ^ b);
            U t = m(x.x), u = m(x.y);
            return {t ^ n(x.z), u ^ n(x.w), t ^ q(x.x ^ x.z), u ^ q(x.y ^ x.w)};
        }
    }
    return {m(x.x), m(x.y), m(x.z), m(x.w)};
}
template <bool wide> D uint4 get(const byte* row, U j) {
    if constexpr (wide) {
        const uint2* p = reinterpret_cast<const uint2*>(row) + (j / 4) * 8 + j % 4;
        uint2 a = p[0], b = p[4];
        return {a.x, a.y, b.x, b.y};
    } else
        return reinterpret_cast<const uint4*>(row)[j];
}
template <bool wide> D void put(byte* row, U j, uint4 v) {
    if constexpr (wide) {
        uint2* p = reinterpret_cast<uint2*>(row) + (j / 4) * 8 + j % 4;
        p[0] = {v.x, v.y};
        p[4] = {v.z, v.w};
    } else
        reinterpret_cast<uint4*>(row)[j] = v;
}
template <Kernel mode> D void init_lut(Lut* lut) {
    if constexpr (mode == Kernel::shared) {
        for (U i = threadIdx.x; i < 256; i += blockDim.x)
            lut[i] = bank.v[i];
        __syncthreads();
    }
}
// A nonzero flag also identifies a dirty symbol for the next key equation.
template <bool wide> D void flag(U* dirty, U j, uint4 v) {
    U bits = v.x | v.y | v.z | v.w;
    U group = __ballot_sync(__activemask(), bits != 0);
    if (bits && (threadIdx.x % 32) == __ffs(group) - 1) {
        U word;
        if constexpr (wide)
            word = (v.x | v.z) ? 0 : 1;
        else
            word = v.x ? 0 : v.y ? 1 : v.z ? 2 : 3;
        U x = word == 0 ? v.x : word == 1 ? v.y : word == 2 ? v.z : v.w;
        if constexpr (wide)
            x |= word ? v.w : v.z;
        atomicMax(dirty, j * (wide ? 8 : 16) + word * 4 + 1 + (__ffs(x) - 1) / 8);
    }
}
} // namespace cheetah_cuda::detail
