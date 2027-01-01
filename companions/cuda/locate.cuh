#pragma once
#include "field.cuh"
namespace cheetah_cuda::detail {
struct Locator {
    U degree, found, roots[32];
    F monic[33], seq[64];
};
__global__ void moments(Code c, const byte* residual, const U* dirty, Locator* p) {
    U j = *dirty;
    if (!j)
        return;
    U t = blockIdx.x, lane = threadIdx.x;
    U v = 0;
    for (U r = lane; r < c.r; r += 32) {
        F y = c.read(residual + size_t(r) * c.bytes, j - 1);
        v ^= c.f.mul(c.moments[t * c.r + r], y);
    }
    for (U d = 16; d; d >>= 1)
        v ^= __shfl_xor_sync(~0u, v, d);
    if (!lane)
        p->seq[t] = v;
}

// Short dependency chains matter more than throughput in the key equation.
// Compute ac, bd, (a+b)(c+d) together, without global log-table lookups.
D F mul_reg(F x, F y) {
    U u = (x & 255) ^ ((x >> 8) & 255), v = (y & 255) ^ (y >> 8);
    U a = U(x) | (u << 16), b = U(y) | (v << 16), z = 0;
#pragma unroll
    for (U k = 0; k < 8; ++k) {
        U mask = ((a >> k) & 0x01010101u) * 255u;
        z ^= b & mask;
        b = ((b & 0x7f7f7f7fu) << 1) ^ (((b >> 7) & 0x01010101u) * 29u);
    }
    U ac = z & 255, bd = (z >> 8) & 255;
    return (ac ^ (slice_mul(bd, 32) & 255)) | (((z >> 16) ^ ac) << 8);
}

// One warp of inversionless Berlekamp-Massey coefficients. Keep the recurrence length even
// when C[L] vanishes (a root at field point zero).
__global__ void key_equation(Code c, Locator* p, const U* erased, U s, const U* dirty) {
    U lane = threadIdx.x;
    if (!lane) {
        p->found = 0;
        p->degree = 0;
    }
    if (!*dirty)
        return;
    __shared__ F seq[64], C[33], B[33];
    U n = min(64u, c.r);
    C[lane] = B[lane] = lane == 0;
    if (!lane)
        C[32] = B[32] = 0;
    if (lane < n)
        seq[lane] = p->seq[lane];
    if (lane + 32 < n)
        seq[lane + 32] = p->seq[lane + 32];
    __syncwarp();
    for (U i = 0; i < s; ++i) {
        --n;
        F a = c.point[erased[i]];
        F u = lane < n ? seq[lane + 1] ^ mul_reg(seq[lane], a) : 0;
        F v = lane + 32 < n ? seq[lane + 33] ^ mul_reg(seq[lane + 32], a) : 0;
        __syncwarp();
        seq[lane] = u;
        seq[lane + 32] = v;
        __syncwarp();
    }
    // A single exponential satisfies S[j+1] = root*S[j] for every j.
    // Checking the whole sequence avoids accepting a prefix collision.
    if (n >= 2 && seq[0]) {
        F root = c.f.div(seq[1], seq[0]);
        bool good = lane + 1 >= n || seq[lane + 1] == mul_reg(root, seq[lane]);
        if (lane + 33 < n)
            good &= seq[lane + 33] == mul_reg(root, seq[lane + 32]);
        if (__all_sync(~0u, good)) {
            if (!lane) {
                p->degree = 1;
                p->monic[0] = root;
                p->monic[1] = 1;
            }
            return;
        }
    }
    F last = 1;
    U length = 0, shift = 1;
    for (U t = 0; t < n; ++t) {
        U d = lane <= length ? mul_reg(C[lane], seq[t - lane]) : 0;
        if (length == 32 && !lane)
            d ^= mul_reg(C[32], seq[t - 32]);
        for (U mask = 16; mask; mask >>= 1)
            d ^= __shfl_xor_sync(~0u, d, mask);
        if (!d) {
            ++shift;
            continue;
        }
        bool advance = 2 * length <= t;
        U i = lane + 1;
        F old = C[i], change = i >= shift ? mul_reg(d, B[i - shift]) : 0;
        F leading = C[0];
        __syncwarp();
        C[i] = mul_reg(last, old) ^ change;
        if (!lane)
            C[0] = mul_reg(last, leading);
        if (advance) {
            B[i] = old;
            if (!lane)
                B[0] = leading;
            length = t + 1 - length;
            last = d;
            shift = 1;
        } else
            ++shift;
        __syncwarp();
        if (length > n / 2) {
            if (!lane)
                p->degree = ~0u;
            return;
        }
    }
    if (lane < length)
        p->monic[lane] = c.f.div(C[length - lane], C[0]);
    if (!lane) {
        p->monic[length] = 1;
        p->degree = length;
    }
}

// Translate monic P by the high-plane constant b. In characteristic two
// binomial(j,i) is odd exactly when (j & i)==i. For each y in GF(256)
// evaluate both byte projections of P(b+y) in parallel with packed LOP3.
__global__ void roots(Code c, Locator* p, const U* groups, const U* slots) {
    U l = p->degree;
    if (!l || l > 32)
        return;
    U i = threadIdx.x, b = groups[blockIdx.x];
    if (l == 1) {
        if (!i && !blockIdx.x) {
            U slot = slots[p->monic[0]];
            if (slot != ~0u) {
                p->roots[0] = slot;
                p->found = 1;
            }
        }
        return;
    }
    __shared__ U coef[33];
    if (i <= l)
        coef[i] = p->monic[i];
    __syncthreads();
    // Factor the binary Taylor shift into one shear per set-bit position.
    if (b)
        for (U step = 1; step <= l; step *= 2) {
            if (!(i & step) && i + step <= l)
                coef[i] ^= mul_reg(coef[i + step], b);
            b = mul_reg(b, b);
            __syncthreads();
        }
    U slot = slots[groups[blockIdx.x] + i];
    if (slot == ~0u)
        return;
    U v = 1;
    Lut table = bank.v[i];
    for (int j = int(l) - 1; j >= 0; --j)
        v = shuffle_mul(v, table) ^ coef[j];
    if (v == 0) {
        U idx = atomicAdd(&p->found, 1u);
        if (idx < 32)
            p->roots[idx] = slot;
    }
}
} // namespace cheetah_cuda::detail
