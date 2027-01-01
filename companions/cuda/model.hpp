#pragma once
#include "field.cuh"
namespace cheetah_cuda::detail {
inline F subspace(Field f, F x, U size) {
    for (; size > 1; size >>= 1)
        x ^= f.mul(x, x);
    return x;
}
// Product over a Cantor interval with the zero factor omitted. On a
// complete coset the derivative at any root is one.
inline F interval(Field f, F x, U lo, U end) {
    F v = 1;
    while (lo < end) {
        U len = 1;
        while (len * 2 <= end - lo && !(lo & (2 * len - 1)))
            len *= 2;
        F term = subspace(f, x ^ point(lo), len);
        if (term)
            v = f.mul(v, term);
        lo += len;
    }
    return v;
}
struct Model {
    Code c{};
    Buffer<F> logs, exps, points, scales, twiddles, moments, gen;
    Buffer<byte> work, syndrome, delta;
    Buffer<U> dirty;
    Buffer<U> groups, slots;
    U ngroups = 0;

    Model(U k, U r, U bytes, bool strip) {
        if (!k || !r || k > 65535 || r > 65536 - k || !bytes || (k + r > 256 && (bytes & 1)))
            throw std::invalid_argument("invalid stripe dimensions");
        const bool wide = k + r > 256, direct = wide ? r <= 2 : std::min(k, r) <= 4;
        const U cap = wide ? 65536 : 256;
        const bool high = r <= k;
        const U small = std::min(k, r), large = std::max(k, r);
        U t = 1;
        while (t < small)
            t *= 2;
        const bool spill = large > cap - t;
        const auto& tbl = tables();
        Field f = tbl.f;
        std::vector<F> x(k + r), a(k + r);
        // Express even the Direct variants as G[row,col] = scale[col] *
        // scale[k+row] / (point[col] + point[k+row]). For RAID6 map the
        // projective Q point to 1 using an unused power h of the generator.
        bool raid6 = !wide && r == 2;
        F h = 1;
        for (U i = 0; i < k && raid6; ++i)
            h = f.mul(h, 2);
        F q = 1;
        for (U i = 0; i < k + r; ++i) {
            bool data = i < k;
            U j = data ? i : i - k;
            if (raid6) {
                x[i] = data ? f.div(q, q ^ h) : j;
                a[i] = data ? x[i] : (j ? h : 1);
                q = f.mul(q, 2);
            } else if (direct) {
                x[i] = i;
                a[i] = data ? (k ^ i) : f.div(i, k);
            } else {
                bool bulk = data == high;
                U coord = !bulk ? j : (j < cap - t ? t + j : small + j - (cap - t));
                x[i] = point(coord);
                F gap = spill ? interval(f, x[i], small, t) : 1;
                a[i] = !bulk ? gap : f.div(coord < t ? 1 : subspace(f, x[i], t), gap);
            }
        }
        // For moment t, sum residual_j * y_j^t / (a_j P'(y_j)),
        // P(X)=product_j (X+y_j). This annihilates the systematic code.
        U nm = std::min(r, 64u);
        std::vector<F> m(size_t(nm) * r);
        for (U j = 0; j < r; ++j) {
            F y = x[k + j], d = 1;
            if (direct) {
                for (U i = 0; i < r; ++i)
                    if (i != j)
                        d = f.mul(d, y ^ x[k + i]);
            } else if (high)
                d = interval(f, y, 0, r);
            else {
                d = interval(f, y, t, std::min(cap, t + r));
                if (spill)
                    d = f.mul(d, interval(f, y, k, k + r - (cap - t)));
            }
            F v = f.inv(f.mul(a[k + j], d));
            for (U i = 0; i < nm; ++i) {
                m[i * r + j] = v;
                v = f.mul(v, y);
            }
        }
        c = {k,
             r,
             bytes,
             wide,
             {logs.upload(tbl.log), exps.upload(tbl.exp)},
             points.upload(x),
             scales.upload(a),
             nullptr,
             moments.upload(m),
             nullptr,
             1};
        if (!direct && high && !spill && !(k % r) && (r == 64 || r == 4096) && !(bytes % 128)) {
            std::vector<F> w(65536);
            for (U s = 0; s < 12; ++s)
                for (U j = 0; j < (k + r) >> (s + 1); ++j)
                    w[(32768u >> s) + j] = subspace(f, point(j << (s + 1)), 1 << s);
            c.twiddle = twiddles.upload(w);
            if(!strip || r!=64) work.alloc(size_t(k) * bytes);
        } else if (size_t(k) * r <= 1048576) {
            std::vector<F> coeff(size_t(k) * r);
            for (U j = 0; j < r; ++j)
                for (U i = 0; i < k; ++i)
                    coeff[j * k + i] = f.div(f.mul(a[i], a[k + j]), x[i] ^ x[k + j]);
            c.gen = gen.upload(coeff);
            // A short dense stripe otherwise launches too few CTAs. Partition
            // the input columns, then merge partial parity by plain XOR.
            if (!(bytes % 64) && k >= 16 && size_t(r) * bytes <= 1048576) {
                c.partitions = std::min(32u, (k + 3) / 4);
                work.alloc(size_t(c.partitions) * r * bytes);
            }
        }
        std::vector<U> map(65536, ~0u), bases;
        for (U i = 0; i < k + r; ++i)
            map[x[i]] = i;
        for (U b = 0; b < 65536; b += 256)
            for (U j = 0; j < 256; ++j)
                if (map[b + j] != ~0u) {
                    bases.push_back(b);
                    break;
                }
        ngroups = bases.size();
        groups.upload(bases);
        slots.upload(map);
        dirty.alloc(1);
        syndrome.alloc(size_t(r) * bytes);
        delta.alloc(size_t(r) * bytes);
    }
};
} // namespace cheetah_cuda::detail
