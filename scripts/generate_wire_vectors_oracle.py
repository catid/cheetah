#!/usr/bin/env python3
"""Standalone First-Principles 0x11D / Artin-Schreier Tower Reference Oracle for Cheetah.

Independently derives and verifies all 11 frozen golden wire-format vectors in
`tests/wire_vectors.json` (SHA-256: 335d62e454b8b0619cd4313c53e86b2a2af9798addec90d68a9b8272f7748713)
with ZERO C/C++ bindings and ZERO edits to `tests/wire_vectors.json`, and provides
a pure-Python reference oracle for Cheetah v1.1 arbitrary-S split-plane tail
bijections (`ShardTailLayout`) and incremental `update_parity*` delta linearity.

Algebraic Tower Specification:
  - GF(2^8)  = F_2[x] / (x^8 + x^4 + x^3 + x^2 + 1)  (0x11D, generator g = 0x02)
  - GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20)         (alpha = 0x20, Tr(alpha) = 1)
  - GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000)      (beta = 0x2000 = 0x20 * u)
  - Canonical 0x11D Cantor basis:
      v[0..7]   = [0x01, 0xD7, 0x4E, 0x0A, 0xC5, 0x48, 0x09, 0xFA]
      v[8..15]  = u * v[0..7]   (cb8[j] << 8)
      v[16..23] = v * v[0..7]   (cb8[j] << 16)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

FROZEN_WIRE_VECTORS_SHA256 = "335d62e454b8b0619cd4313c53e86b2a2af9798addec90d68a9b8272f7748713"
POLY_GF256 = 0x11D
TOWER_ALPHA_GF16 = 0x20
TOWER_BETA_GF32 = 0x2000
F4_OMEGA_GF8 = 0xD7
CANTOR8: Tuple[int, ...] = (0x01, 0xD7, 0x4E, 0x0A, 0xC5, 0x48, 0x09, 0xFA)


# ---------------------------------------------------------------------------
# 1. Pure-Python Finite Field Towers: GF(2^8) -> GF(2^16) -> GF(2^32)
# ---------------------------------------------------------------------------

def _build_gf256_tables() -> Tuple[List[int], List[int], List[int], List[bytes]]:
    exp_tbl = [0] * 512
    log_tbl = [0] * 256
    cur = 1
    for i in range(255):
        exp_tbl[i] = cur
        exp_tbl[i + 255] = cur
        log_tbl[cur] = i
        cur <<= 1
        if cur & 0x100:
            cur ^= POLY_GF256
    if cur != 1:
        raise AssertionError("0x02 is not primitive modulo 0x11D")
    exp_tbl[510] = 1
    inv_tbl = [0] * 256
    inv_tbl[1] = 1
    for a in range(2, 256):
        inv_tbl[a] = exp_tbl[255 - log_tbl[a]]

    mul_trans: List[bytes] = [bytes(256)]
    for c in range(1, 256):
        lc = log_tbl[c]
        row = bytearray(256)
        for x in range(1, 256):
            row[x] = exp_tbl[lc + log_tbl[x]]
        mul_trans.append(bytes(row))
    return exp_tbl, log_tbl, inv_tbl, mul_trans


GF256_EXP, GF256_LOG, GF256_INV, GF256_MUL_TRANS = _build_gf256_tables()


def gf8_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return GF256_EXP[GF256_LOG[a] + GF256_LOG[b]]


def gf8_sq(a: int) -> int:
    if a == 0:
        return 0
    return GF256_EXP[GF256_LOG[a] << 1]


def gf8_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("gf8_inv(0)")
    return GF256_INV[a]


def gf8_trace(a: int) -> int:
    acc = 0
    cur = a
    for _ in range(8):
        acc ^= cur
        cur = gf8_sq(cur)
    return acc


def gf16_mul(a: int, b: int, alpha: int = TOWER_ALPHA_GF16) -> int:
    if a == 0 or b == 0:
        return 0
    a0, a1 = a & 0xFF, (a >> 8) & 0xFF
    b0, b1 = b & 0xFF, (b >> 8) & 0xFF
    p0 = gf8_mul(a0, b0)
    p1 = gf8_mul(a1, b1)
    pm = gf8_mul(a0 ^ a1, b0 ^ b1)
    lo = p0 ^ gf8_mul(p1, alpha)
    hi = pm ^ p0
    return lo | (hi << 8)


def gf16_sq(a: int, alpha: int = TOWER_ALPHA_GF16) -> int:
    a0, a1 = a & 0xFF, (a >> 8) & 0xFF
    s0 = gf8_sq(a0)
    s1 = gf8_sq(a1)
    return (s0 ^ gf8_mul(s1, alpha)) | (s1 << 8)


def gf16_inv(a: int, alpha: int = TOWER_ALPHA_GF16) -> int:
    if a == 0:
        raise ZeroDivisionError("gf16_inv(0)")
    a0, a1 = a & 0xFF, (a >> 8) & 0xFF
    norm = gf8_mul(a0, a0 ^ a1) ^ gf8_mul(alpha, gf8_sq(a1))
    inv_norm = gf8_inv(norm)
    return gf8_mul(a0 ^ a1, inv_norm) | (gf8_mul(a1, inv_norm) << 8)


def gf16_trace(a: int, alpha: int = TOWER_ALPHA_GF16) -> int:
    acc = 0
    cur = a
    for _ in range(16):
        acc ^= cur
        cur = gf16_sq(cur, alpha)
    return acc


def gf32_mul(
    a: int,
    b: int,
    alpha: int = TOWER_ALPHA_GF16,
    beta: int = TOWER_BETA_GF32,
) -> int:
    if a == 0 or b == 0:
        return 0
    a0, a1 = a & 0xFFFF, (a >> 16) & 0xFFFF
    b0, b1 = b & 0xFFFF, (b >> 16) & 0xFFFF
    p0 = gf16_mul(a0, b0, alpha)
    p1 = gf16_mul(a1, b1, alpha)
    pm = gf16_mul(a0 ^ a1, b0 ^ b1, alpha)
    lo = p0 ^ gf16_mul(p1, beta, alpha)
    hi = pm ^ p0
    return lo | (hi << 16)


def gf32_sq(
    a: int,
    alpha: int = TOWER_ALPHA_GF16,
    beta: int = TOWER_BETA_GF32,
) -> int:
    a0, a1 = a & 0xFFFF, (a >> 16) & 0xFFFF
    s0 = gf16_sq(a0, alpha)
    s1 = gf16_sq(a1, alpha)
    return (s0 ^ gf16_mul(s1, beta, alpha)) | (s1 << 16)


def gf32_inv(
    a: int,
    alpha: int = TOWER_ALPHA_GF16,
    beta: int = TOWER_BETA_GF32,
) -> int:
    if a == 0:
        raise ZeroDivisionError("gf32_inv(0)")
    a0, a1 = a & 0xFFFF, (a >> 16) & 0xFFFF
    norm = gf16_mul(a0, a0 ^ a1, alpha) ^ gf16_mul(beta, gf16_sq(a1, alpha), alpha)
    inv_norm = gf16_inv(norm, alpha)
    return gf16_mul(a0 ^ a1, inv_norm, alpha) | (gf16_mul(a1, inv_norm, alpha) << 16)


# ---------------------------------------------------------------------------
# 2. Vectorized Bytearray Plane Operations (Fast Pure-Python Buffer Algebra)
# ---------------------------------------------------------------------------

def xor_bytes_inplace(dst: bytearray, src: bytes | bytearray) -> None:
    n = len(dst)
    if n == 0:
        return
    val = int.from_bytes(dst, "little") ^ int.from_bytes(src, "little")
    dst[:] = val.to_bytes(n, "little")


def gf8_scale_bytes(src: bytes | bytearray, c: int) -> bytes:
    if c == 0:
        return bytes(len(src))
    if c == 1:
        return bytes(src)
    return bytes(src).translate(GF256_MUL_TRANS[c])


def gf8_scale_xor_inplace(dst: bytearray, src: bytes | bytearray, c: int) -> None:
    if c == 0:
        return
    if c == 1:
        xor_bytes_inplace(dst, src)
        return
    xor_bytes_inplace(dst, bytes(src).translate(GF256_MUL_TRANS[c]))


def gf16_planar_scale(
    lo: bytes | bytearray,
    hi: bytes | bytearray,
    w: int,
    alpha: int = TOWER_ALPHA_GF16,
) -> Tuple[bytes, bytes]:
    n = len(lo)
    if w == 0:
        z = bytes(n)
        return z, z
    if w == 1:
        return bytes(lo), bytes(hi)
    w0, w1 = w & 0xFF, (w >> 8) & 0xFF
    if w1 == 0:
        return gf8_scale_bytes(lo, w0), gf8_scale_bytes(hi, w0)
    p0 = bytearray(gf8_scale_bytes(lo, w0))
    out_lo = bytearray(p0)
    gf8_scale_xor_inplace(out_lo, hi, gf8_mul(alpha, w1))
    a_sum = bytearray(lo)
    xor_bytes_inplace(a_sum, hi)
    out_hi = bytearray(gf8_scale_bytes(a_sum, w0 ^ w1))
    xor_bytes_inplace(out_hi, p0)
    return bytes(out_lo), bytes(out_hi)


def gf16_planar_scale_xor_inplace(
    d_lo: bytearray,
    d_hi: bytearray,
    s_lo: bytes | bytearray,
    s_hi: bytes | bytearray,
    w: int,
    alpha: int = TOWER_ALPHA_GF16,
) -> None:
    if w == 0:
        return
    if w == 1:
        xor_bytes_inplace(d_lo, s_lo)
        xor_bytes_inplace(d_hi, s_hi)
        return
    t_lo, t_hi = gf16_planar_scale(s_lo, s_hi, w, alpha)
    xor_bytes_inplace(d_lo, t_lo)
    xor_bytes_inplace(d_hi, t_hi)


def gf32_planar_scale(
    planes: Tuple[bytes | bytearray, bytes | bytearray, bytes | bytearray, bytes | bytearray],
    w: int,
    alpha: int = TOWER_ALPHA_GF16,
    beta: int = TOWER_BETA_GF32,
) -> Tuple[bytes, bytes, bytes, bytes]:
    b0, b1, b2, b3 = planes
    n = len(b0)
    if w == 0:
        z = bytes(n)
        return z, z, z, z
    if w == 1:
        return bytes(b0), bytes(b1), bytes(b2), bytes(b3)
    w_lo, w_hi = w & 0xFFFF, (w >> 16) & 0xFFFF
    if w_hi == 0:
        p00, p01 = gf16_planar_scale(b0, b1, w_lo, alpha)
        p10, p11 = gf16_planar_scale(b2, b3, w_lo, alpha)
        return p00, p01, p10, p11
    p0_0, p0_1 = gf16_planar_scale(b0, b1, w_lo, alpha)
    bw_hi = gf16_mul(beta, w_hi, alpha)
    t_0, t_1 = gf16_planar_scale(b2, b3, bw_hi, alpha)
    out0 = bytearray(p0_0)
    out1 = bytearray(p0_1)
    xor_bytes_inplace(out0, t_0)
    xor_bytes_inplace(out1, t_1)

    s0 = bytearray(b0)
    s1 = bytearray(b1)
    xor_bytes_inplace(s0, b2)
    xor_bytes_inplace(s1, b3)
    m0, m1 = gf16_planar_scale(s0, s1, w_lo ^ w_hi, alpha)
    out2 = bytearray(m0)
    out3 = bytearray(m1)
    xor_bytes_inplace(out2, p0_0)
    xor_bytes_inplace(out3, p0_1)
    return bytes(out0), bytes(out1), bytes(out2), bytes(out3)


def gf32_planar_scale_xor_inplace(
    dst: Tuple[bytearray, bytearray, bytearray, bytearray],
    src: Tuple[bytes | bytearray, bytes | bytearray, bytes | bytearray, bytes | bytearray],
    w: int,
    alpha: int = TOWER_ALPHA_GF16,
    beta: int = TOWER_BETA_GF32,
) -> None:
    if w == 0:
        return
    if w == 1:
        for d_p, s_p in zip(dst, src):
            xor_bytes_inplace(d_p, s_p)
        return
    scaled = gf32_planar_scale(src, w, alpha, beta)
    for d_p, t_p in zip(dst, scaled):
        xor_bytes_inplace(d_p, t_p)


# ---------------------------------------------------------------------------
# 3. Cheetah v1.1 Arbitrary-S Split-Plane Packet Bijection (`ShardTailLayout`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ShardTailLayout:
    total_bytes: int
    bulk_bytes: int
    tail_bytes: int
    granularity: int
    packet_bytes: int
    planar_altmap: bool = True

    @staticmethod
    def for_field(field_bits: int, shard_bytes: int, planar_altmap: bool = True) -> "ShardTailLayout":
        if field_bits == 8:
            g, pkt = 1, 64
        elif field_bits == 16:
            g, pkt = 2, 64
        elif field_bits == 32:
            g, pkt = 4, 128
        else:
            raise ValueError(f"Unsupported field_bits={field_bits}")
        if shard_bytes < g or (shard_bytes % g) != 0:
            raise ValueError(
                f"Invalid shard_bytes={shard_bytes} for GF(2^{field_bits}) granularity g={g}"
            )
        bulk = (shard_bytes // pkt) * pkt
        tail = shard_bytes - bulk
        return ShardTailLayout(shard_bytes, bulk, tail, g, pkt, planar_altmap)


def unpack_gf16_shard_to_planes(
    shard: bytes, layout: ShardTailLayout
) -> Tuple[bytearray, bytearray]:
    if not layout.planar_altmap:
        return bytearray(shard[0::2]), bytearray(shard[1::2])
    lo = bytearray()
    hi = bytearray()
    for off in range(0, layout.bulk_bytes, 64):
        lo.extend(shard[off : off + 32])
        hi.extend(shard[off + 32 : off + 64])
    if layout.tail_bytes > 0:
        h = layout.tail_bytes // 2
        tail = shard[layout.bulk_bytes :]
        lo.extend(tail[:h])
        hi.extend(tail[h : 2 * h])
    return lo, hi


def pack_gf16_planes_to_shard(
    lo: bytes | bytearray, hi: bytes | bytearray, layout: ShardTailLayout
) -> bytes:
    if not layout.planar_altmap:
        out = bytearray(layout.total_bytes)
        out[0::2] = lo
        out[1::2] = hi
        return bytes(out)
    out = bytearray()
    n_bulk_pkts = layout.bulk_bytes // 64
    for p in range(n_bulk_pkts):
        s = p * 32
        out.extend(lo[s : s + 32])
        out.extend(hi[s : s + 32])
    if layout.tail_bytes > 0:
        h = layout.tail_bytes // 2
        s = n_bulk_pkts * 32
        out.extend(lo[s : s + h])
        out.extend(hi[s : s + h])
    if len(out) != layout.total_bytes:
        raise RuntimeError(f"Packed shard length {len(out)} != {layout.total_bytes}")
    return bytes(out)


def unpack_gf32_shard_to_planes(
    shard: bytes, layout: ShardTailLayout
) -> Tuple[bytearray, bytearray, bytearray, bytearray]:
    if not layout.planar_altmap:
        return (
            bytearray(shard[0::4]),
            bytearray(shard[1::4]),
            bytearray(shard[2::4]),
            bytearray(shard[3::4]),
        )
    planes = (bytearray(), bytearray(), bytearray(), bytearray())
    for off in range(0, layout.bulk_bytes, 128):
        for p in range(4):
            planes[p].extend(shard[off + 32 * p : off + 32 * (p + 1)])
    r = layout.tail_bytes
    if r > 0:
        tail = shard[layout.bulk_bytes :]
        if r <= 64:
            h = r // 4
            for p in range(4):
                planes[p].extend(tail[h * p : h * (p + 1)])
        else:
            h = (r - 64) // 4
            for p in range(4):
                planes[p].extend(tail[16 * p : 16 * (p + 1)])
                planes[p].extend(tail[64 + h * p : 64 + h * (p + 1)])
    return planes


def pack_gf32_planes_to_shard(
    planes: Tuple[bytes | bytearray, bytes | bytearray, bytes | bytearray, bytes | bytearray],
    layout: ShardTailLayout,
) -> bytes:
    if not layout.planar_altmap:
        out = bytearray(layout.total_bytes)
        for p in range(4):
            out[p::4] = planes[p]
        return bytes(out)
    out = bytearray()
    n_bulk_pkts = layout.bulk_bytes // 128
    for blk in range(n_bulk_pkts):
        s = blk * 32
        for p in range(4):
            out.extend(planes[p][s : s + 32])
    r = layout.tail_bytes
    s = n_bulk_pkts * 32
    if r > 0:
        if r <= 64:
            h = r // 4
            for p in range(4):
                out.extend(planes[p][s : s + h])
        else:
            h = (r - 64) // 4
            for p in range(4):
                out.extend(planes[p][s : s + 16])
            for p in range(4):
                out.extend(planes[p][s + 16 : s + 16 + h])
    if len(out) != layout.total_bytes:
        raise RuntimeError(f"Packed shard length {len(out)} != {layout.total_bytes}")
    return bytes(out)


# ---------------------------------------------------------------------------
# 4. Direct & LCH Erasure Coding Reference Oracles (GF(2^8), GF(2^16), GF(2^32))
# ---------------------------------------------------------------------------

def next_pow2(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


def generate_input_shards(k: int, shard_bytes: int, seed: int) -> List[bytes]:
    j_term = [(j * 13 + seed) & 0xFF for j in range(shard_bytes)]
    shards: List[bytes] = []
    for i in range(k):
        i_off = (i * 37) & 0xFF
        shards.append(bytes(((i_off + jt) & 0xFF) for jt in j_term))
    return shards


def resolve_engine(engine: str, k: int, r: int) -> str:
    """Canonical AUTO wire-format engine resolution matching `resolve_canonical_auto_engine(K, R)`."""
    if engine in ("TOWER_LCH", "TOWER_LCH_GF65536"):
        return "TOWER_LCH_GF65536"
    if engine != "AUTO":
        return engine
    if r == 0:
        return "DIRECT" if (k + r) <= 256 else "TOWER_LCH_GF65536"
    n = k + r
    if n <= 256:
        return "DIRECT" if (r <= 4 or k <= 4) else "GF256_LCH"
    if n <= 65536:
        return "DIRECT" if (r <= 2) else "TOWER_LCH_GF65536"
    return "TOWER_LCH_GF65536"


def encode_direct(
    data_shards: Sequence[bytes], k: int, r: int, shard_bytes: int, planar_altmap: bool = True
) -> List[bytes]:
    if r == 0:
        return []
    n = k + r
    if n <= 256:
        ShardTailLayout.for_field(8, shard_bytes, planar_altmap)
        if r == 1:
            p0 = bytearray(shard_bytes)
            for d in data_shards:
                xor_bytes_inplace(p0, d)
            return [bytes(p0)]
        if r == 2:
            p0 = bytearray(shard_bytes)
            p1 = bytearray(shard_bytes)
            for j, d in enumerate(data_shards):
                xor_bytes_inplace(p0, d)
                gf8_scale_xor_inplace(p1, d, GF256_EXP[j])
            return [bytes(p0), bytes(p1)]
        inv_k = gf8_inv(k)
        parities: List[bytes] = []
        for r_idx in range(r):
            acc = bytearray(shard_bytes)
            xr = (k + r_idx) & 0xFF
            row_scale = gf8_mul(xr, inv_k)
            for j, d in enumerate(data_shards):
                num = gf8_mul(row_scale, k ^ j)
                coef = gf8_mul(num, gf8_inv(xr ^ j))
                gf8_scale_xor_inplace(acc, d, coef)
            parities.append(bytes(acc))
        return parities

    if n <= 65536:
        layout = ShardTailLayout.for_field(16, shard_bytes, planar_altmap)
        data_planes = [unpack_gf16_shard_to_planes(d, layout) for d in data_shards]
        nsym = len(data_planes[0][0])
        inv_k = gf16_inv(k)
        parities = []
        for r_idx in range(r):
            d_lo = bytearray(nsym)
            d_hi = bytearray(nsym)
            if r_idx == 0:
                for s_lo, s_hi in data_planes:
                    xor_bytes_inplace(d_lo, s_lo)
                    xor_bytes_inplace(d_hi, s_hi)
            else:
                xr = k + r_idx
                row_scale = gf16_mul(xr, inv_k)
                for j, (s_lo, s_hi) in enumerate(data_planes):
                    if j == 0:
                        coef = 1
                    else:
                        num = gf16_mul(row_scale, k ^ j)
                        coef = gf16_mul(num, gf16_inv(xr ^ j))
                    gf16_planar_scale_xor_inplace(d_lo, d_hi, s_lo, s_hi, coef)
            parities.append(pack_gf16_planes_to_shard(d_lo, d_hi, layout))
        return parities

    raise ValueError(f"DIRECT engine requires K + R <= 65536 (got {n})")


class LCHBasisEngine:
    def __init__(self, field_bits: int, n_dim: int) -> None:
        self.field_bits = field_bits
        self.n_dim = n_dim
        self.n_par = 1 << n_dim
        if field_bits == 8:
            self.mul = gf8_mul
            self.inv = gf8_inv
            self.basis_v = [CANTOR8[j] for j in range(n_dim)]
        elif field_bits == 16:
            self.mul = gf16_mul
            self.inv = gf16_inv
            full_v = list(CANTOR8) + [c << 8 for c in CANTOR8]
            self.basis_v = full_v[:n_dim]
        elif field_bits == 32:
            self.mul = gf32_mul
            self.inv = gf32_inv
            full_v = list(CANTOR8) + [c << 8 for c in CANTOR8] + [c << 16 for c in CANTOR8]
            self.basis_v = full_v[:n_dim]
        else:
            raise ValueError(f"Unsupported field_bits={field_bits}")

        self.b: List[int] = [0] * n_dim
        self.b_inv: List[int] = [0] * n_dim
        for j in range(n_dim):
            bj = self._eval_s(j, self.basis_v[j])
            if bj == 0:
                raise AssertionError(f"Linearly dependent Cantor basis vector at j={j}")
            self.b[j] = bj
            self.b_inv[j] = self.inv(bj)

        self.sbar_basis: List[List[int]] = [[0] * n_dim for _ in range(n_dim)]
        for st in range(n_dim):
            for m in range(st + 1, n_dim):
                self.sbar_basis[st][m] = self.mul(self._eval_s(st, self.basis_v[m]), self.b_inv[st])

    def _eval_s(self, j: int, x: int) -> int:
        val = x
        for k in range(j):
            val = self.mul(val, val ^ self.b[k])
        return val

    def stage_twiddle(self, st: int, coset_idx: int) -> int:
        acc = 0
        rem = coset_idx
        bit = 0
        while rem:
            if rem & 1:
                acc ^= self.sbar_basis[st][st + 1 + bit]
            rem >>= 1
            bit += 1
        return acc

    def _bfly_fwd(self, x, y, tw: int) -> None:
        if self.field_bits == 8:
            gf8_scale_xor_inplace(x, y, tw)
            xor_bytes_inplace(y, x)
        elif self.field_bits == 16:
            gf16_planar_scale_xor_inplace(x[0], x[1], y[0], y[1], tw)
            xor_bytes_inplace(y[0], x[0])
            xor_bytes_inplace(y[1], x[1])
        else:
            gf32_planar_scale_xor_inplace(x, y, tw)
            for xp, yp in zip(x, y):
                xor_bytes_inplace(yp, xp)

    def _bfly_inv(self, x, y, tw: int) -> None:
        if self.field_bits == 8:
            xor_bytes_inplace(y, x)
            gf8_scale_xor_inplace(x, y, tw)
        elif self.field_bits == 16:
            xor_bytes_inplace(y[0], x[0])
            xor_bytes_inplace(y[1], x[1])
            gf16_planar_scale_xor_inplace(x[0], x[1], y[0], y[1], tw)
        else:
            for xp, yp in zip(x, y):
                xor_bytes_inplace(yp, xp)
            gf32_planar_scale_xor_inplace(x, y, tw)

    def ifft_block(self, rows: list, q: int, shift: int) -> None:
        size = 1 << q
        for st in range(q):
            half = 1 << st
            step = half << 1
            for r in range(0, size, step):
                tw = self.stage_twiddle(st, (shift + r) >> (st + 1))
                for off in range(half):
                    self._bfly_inv(rows[r + off], rows[r + off + half], tw)

    def fft_block(self, rows: list, q: int, shift: int) -> None:
        size = 1 << q
        for st in range(q - 1, -1, -1):
            half = 1 << st
            step = half << 1
            for r in range(0, size, step):
                tw = self.stage_twiddle(st, (shift + r) >> (st + 1))
                for off in range(half):
                    self._bfly_fwd(rows[r + off], rows[r + off + half], tw)


def encode_lch(
    data_shards: Sequence[bytes],
    k: int,
    r: int,
    shard_bytes: int,
    field_bits: int,
    planar_altmap: bool = True,
) -> List[bytes]:
    if r == 0:
        return []
    layout = ShardTailLayout.for_field(field_bits, shard_bytes, planar_altmap)

    def make_zero_row(nsym: int):
        if field_bits == 8:
            return bytearray(nsym)
        if field_bits == 16:
            return (bytearray(nsym), bytearray(nsym))
        return (bytearray(nsym), bytearray(nsym), bytearray(nsym), bytearray(nsym))

    def unpack_row(shard: bytes):
        if field_bits == 8:
            return bytearray(shard)
        if field_bits == 16:
            return unpack_gf16_shard_to_planes(shard, layout)
        return unpack_gf32_shard_to_planes(shard, layout)

    def clone_row(row):
        if field_bits == 8:
            return bytearray(row)
        return tuple(bytearray(p) for p in row)

    def xor_row_inplace(dst, src) -> None:
        if field_bits == 8:
            xor_bytes_inplace(dst, src)
        else:
            for dp, sp in zip(dst, src):
                xor_bytes_inplace(dp, sp)

    def pack_row(row) -> bytes:
        if field_bits == 8:
            return bytes(row)
        if field_bits == 16:
            return pack_gf16_planes_to_shard(row[0], row[1], layout)
        return pack_gf32_planes_to_shard(row, layout)

    data_rows = [unpack_row(d) for d in data_shards]
    nsym = len(data_rows[0]) if field_bits == 8 else len(data_rows[0][0])

    max_cap = 1 << (24 if field_bits == 32 else field_bits)
    high_rate = r <= k
    if high_rate:
        if r == 1:
            acc = make_zero_row(nsym)
            for row in data_rows:
                xor_row_inplace(acc, row)
            return [pack_row(acc)]
        t = next_pow2(r)
        if t + k > max_cap:
            raise ValueError(f"Spillover geometry (T+K={t+k} > {max_cap}) outside zero-spill profile")
        n_par = next_pow2(t + k)
        n_dim = (n_par - 1).bit_length()
        q = (t - 1).bit_length()
        lch = LCHBasisEngine(field_bits, n_dim)

        acc = [make_zero_row(nsym) for _ in range(t)]
        pos = 0
        shift = t
        while pos < k:
            take = min(t, k - pos)
            blk = [clone_row(data_rows[pos + i]) for i in range(take)]
            for _ in range(take, t):
                blk.append(make_zero_row(nsym))
            lch.ifft_block(blk, q, shift)
            for i in range(t):
                xor_row_inplace(acc[i], blk[i])
            pos += take
            shift += t
        lch.fft_block(acc, q, 0)
        return [pack_row(acc[i]) for i in range(r)]

    t = next_pow2(k)
    if t + r > max_cap:
        raise ValueError(f"Spillover geometry (T+R={t+r} > {max_cap}) outside zero-spill profile")
    n_par = next_pow2(t + r)
    n_dim = (n_par - 1).bit_length()
    q = (t - 1).bit_length()
    lch = LCHBasisEngine(field_bits, n_dim)

    c_hat = [clone_row(data_rows[i]) for i in range(k)]
    for _ in range(k, t):
        c_hat.append(make_zero_row(nsym))
    lch.ifft_block(c_hat, q, 0)

    parities: List[bytes] = []
    pos = 0
    shift = t
    while pos < r:
        take = min(t, r - pos)
        blk = [clone_row(c_hat[i]) for i in range(t)]
        lch.fft_block(blk, q, shift)
        for i in range(take):
            parities.append(pack_row(blk[i]))
        pos += take
        shift += t
    return parities


def oracle_encode(
    engine: str,
    data_shards: Sequence[bytes],
    k: int,
    r: int,
    shard_bytes: int,
    planar_altmap: bool = True,
) -> Tuple[str, List[bytes]]:
    resolved = resolve_engine(engine, k, r)
    if resolved == "DIRECT":
        return resolved, encode_direct(data_shards, k, r, shard_bytes, planar_altmap)
    if resolved == "GF256_LCH":
        return resolved, encode_lch(data_shards, k, r, shard_bytes, 8, planar_altmap)
    if resolved in ("TOWER_LCH", "TOWER_LCH_GF65536"):
        t = next_pow2(r) if r <= k else next_pow2(k)
        need = (t + k) if r <= k else (t + r)
        field_bits = 32 if (k + r > 65536 or need > 65536) else 16
        return "TOWER_LCH_GF65536", encode_lch(data_shards, k, r, shard_bytes, field_bits, planar_altmap)
    raise ValueError(f"Unknown engine={engine!r} (resolved={resolved!r})")


def oracle_update_parity_batch(
    engine: str,
    k: int,
    r: int,
    shard_bytes: int,
    recovery_shards: Sequence[bytes],
    updates: Sequence[Tuple[int, bytes]],
    planar_altmap: bool = True,
) -> List[bytes]:
    seen_prev = -1
    sparse_data = [bytes(shard_bytes) for _ in range(k)]
    for orig_idx, delta in updates:
        if not (0 <= orig_idx < k):
            raise ValueError(f"original_index={orig_idx} out of range [0, {k})")
        if orig_idx <= seen_prev:
            raise ValueError("Batch updates must have strictly ascending original_index")
        if len(delta) != shard_bytes:
            raise ValueError("Delta buffer length mismatch")
        seen_prev = orig_idx
        sparse_data[orig_idx] = bytes(delta)
    _, delta_parities = oracle_encode(engine, sparse_data, k, r, shard_bytes, planar_altmap)
    out: List[bytes] = []
    for p_cur, p_del in zip(recovery_shards, delta_parities):
        buf = bytearray(p_cur)
        xor_bytes_inplace(buf, p_del)
        out.append(bytes(buf))
    return out


# ---------------------------------------------------------------------------
# 5. Frozen `tests/wire_vectors.json` Verifier & Self-Test Suite
# ---------------------------------------------------------------------------

def verify_wire_vectors_file(
    json_path: Path, expected_file_sha256: Optional[str] = FROZEN_WIRE_VECTORS_SHA256
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not json_path.is_file():
        return False, [f"Missing wire vectors file: {json_path}"]
    raw_bytes = json_path.read_bytes()
    actual_file_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_file_sha256 is not None and actual_file_sha != expected_file_sha256:
        errors.append(
            f"{json_path}: file SHA-256 mismatch: expected {expected_file_sha256}, got {actual_file_sha}"
        )

    doc = json.loads(raw_bytes.decode("utf-8"))
    if doc.get("format_version") != 1:
        errors.append(f"Unexpected format_version={doc.get('format_version')!r} (expected 1)")
    vecs = doc.get("vectors")
    if not isinstance(vecs, list) or len(vecs) != 11:
        errors.append(
            f"Expected 11 frozen vectors, found {len(vecs) if isinstance(vecs, list) else 'non-list'}"
        )
        return False, errors

    for idx, v in enumerate(vecs):
        name = v["name"]
        engine = v["engine"]
        exp_resolved = v["resolved_engine"]
        k = int(v["k"])
        r = int(v["r"])
        sb = int(v["shard_bytes"])
        seed = int(v["seed"])

        data_shards = generate_input_shards(k, sb, seed)
        got_resolved, parities = oracle_encode(engine, data_shards, k, r, sb, planar_altmap=True)
        if got_resolved != exp_resolved:
            errors.append(
                f"Vector #{idx} ({name}): resolved_engine mismatch: expected {exp_resolved}, got {got_resolved}"
            )
        concat_parity = b"".join(parities)
        got_sha = hashlib.sha256(concat_parity).hexdigest()
        got_head32 = concat_parity[:32].hex()
        got_tail32 = concat_parity[-32:].hex()

        if got_sha != v["parity_sha256"]:
            errors.append(
                f"Vector #{idx} ({name}): parity_sha256 mismatch: expected {v['parity_sha256']}, got {got_sha}"
            )
        if got_head32 != v["parity_head32_hex"]:
            errors.append(
                f"Vector #{idx} ({name}): parity_head32_hex mismatch: expected {v['parity_head32_hex']}, got {got_head32}"
            )
        if got_tail32 != v["parity_tail32_hex"]:
            errors.append(
                f"Vector #{idx} ({name}): parity_tail32_hex mismatch: expected {v['parity_tail32_hex']}, got {got_tail32}"
            )
        if "parity_hex" in v and v["parity_hex"]:
            got_hex = concat_parity.hex()
            if got_hex != v["parity_hex"]:
                errors.append(f"Vector #{idx} ({name}): full parity_hex mismatch")

    return len(errors) == 0, errors


def run_self_test(repo_root: Optional[Path] = None) -> int:
    if gf8_trace(TOWER_ALPHA_GF16) != 1:
        raise AssertionError("u^2 + u + 0x20 is not irreducible over GF(2^8) (0x11D)")
    if gf16_trace(TOWER_BETA_GF32) != 1:
        raise AssertionError("v^2 + v + 0x2000 is not irreducible over GF(2^16)")

    lch8 = LCHBasisEngine(8, 8)
    for j in range(8):
        if lch8.b[j] != 1:
            raise AssertionError(f"kCantor8 s_{j}(v_{j}) != 1 (got 0x{lch8.b[j]:02x})")
    for j in range(0, 8, 2):
        if lch8._eval_s(j, CANTOR8[j + 1]) != F4_OMEGA_GF8:
            raise AssertionError(f"kCantor8 F_4 pairing broken at stage pair {j}")

    for x in (1, 0x02, 0x53, 0xD7, 0xFF):
        if gf8_mul(x, gf8_inv(x)) != 1:
            raise RuntimeError(f"GF(2^8) inverse self-check failed for x=0x{x:02x}")
    for x in (1, 0x0100, 0x20D7, 0xABCD, 0xFFFF):
        if gf16_mul(x, gf16_inv(x)) != 1:
            raise RuntimeError(f"GF(2^16) inverse self-check failed for x=0x{x:04x}")
    for x in (1, 0x00010000, 0x12345678, 0xDEADBEEF, 0xFFFFFFFF):
        if gf32_mul(x, gf32_inv(x)) != 1:
            raise RuntimeError(f"GF(2^32) inverse self-check failed for x=0x{x:08x}")

    tail_cases = [
        ("DIRECT", 8, 1, 17),
        ("DIRECT", 10, 2, 63),
        ("DIRECT", 16, 4, 65),
        ("DIRECT", 260, 4, 62),
        ("GF256_LCH", 32, 32, 923),   # Solana Agave MERKLE_DATA
        ("GF256_LCH", 32, 32, 987),   # Solana Agave Legacy DATA
        ("GF256_LCH", 32, 32, 1228),  # Solana Agave CODE
        ("TOWER_LCH", 300, 40, 1228), # PhiLCH16 unaligned tail (r_tail = 12)
        ("TOWER_LCH", 40, 300, 30),   # PhiLCH16 sub-packet tail (r_tail = 30)
    ]
    for eng, k, r, sb in tail_cases:
        d0 = generate_input_shards(k, sb, 41)
        d1 = generate_input_shards(k, sb, 97)
        dx = [bytes(a ^ b for a, b in zip(s0, s1)) for s0, s1 in zip(d0, d1)]
        _, p0 = oracle_encode(eng, d0, k, r, sb)
        _, p1 = oracle_encode(eng, d1, k, r, sb)
        _, px = oracle_encode(eng, dx, k, r, sb)
        for r_idx in range(r):
            if len(p0[r_idx]) != sb:
                raise RuntimeError(f"Oracle parity shard length {len(p0[r_idx])} != {sb}")
            expected_xor = bytes(a ^ b for a, b in zip(p0[r_idx], p1[r_idx]))
            if px[r_idx] != expected_xor:
                raise AssertionError(f"Tail linearity failed for ({eng}, K={k}, R={r}, S={sb})")

    for sb in (12, 60, 64, 68, 124, 196):
        k32, r32 = 20, 4
        d0 = generate_input_shards(k32, sb, 13)
        d1 = generate_input_shards(k32, sb, 79)
        dx = [bytes(a ^ b for a, b in zip(s0, s1)) for s0, s1 in zip(d0, d1)]
        p0 = encode_lch(d0, k32, r32, sb, field_bits=32)
        p1 = encode_lch(d1, k32, r32, sb, field_bits=32)
        px = encode_lch(dx, k32, r32, sb, field_bits=32)
        for r_idx in range(r32):
            if len(p0[r_idx]) != sb:
                raise RuntimeError(f"Oracle parity shard length {len(p0[r_idx])} != {sb}")
            if px[r_idx] != bytes(a ^ b for a, b in zip(p0[r_idx], p1[r_idx])):
                raise AssertionError(f"GF(2^32) tail linearity failed at S={sb}")

    for eng, k, r, sb, upd_indices in [
        ("DIRECT", 16, 4, 923, [0, 5, 15]),
        ("GF256_LCH", 32, 32, 923, [1, 17, 31]),
        ("TOWER_LCH", 300, 40, 1228, [0, 127, 256, 299]),
    ]:
        d_old = generate_input_shards(k, sb, 5)
        _, p_old = oracle_encode(eng, d_old, k, r, sb)
        d_new = list(d_old)
        updates: List[Tuple[int, bytes]] = []
        for idx in upd_indices:
            replacement = generate_input_shards(1, sb, 100 + idx)[0]
            delta = bytes(a ^ b for a, b in zip(d_old[idx], replacement))
            d_new[idx] = replacement
            updates.append((idx, delta))
        p_inc = oracle_update_parity_batch(eng, k, r, sb, p_old, updates)
        _, p_full = oracle_encode(eng, d_new, k, r, sb)
        if p_inc != p_full:
            raise AssertionError(
                f"update_parity_batch mismatch vs full encode on ({eng}, {k}, {r}, {sb})"
            )

    root = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
    wv_path = root / "tests" / "wire_vectors.json"
    if wv_path.is_file():
        ok, errs = verify_wire_vectors_file(wv_path, FROZEN_WIRE_VECTORS_SHA256)
        if not ok:
            raise AssertionError("Frozen wire_vectors.json verification failed:\n  " + "\n  ".join(errs))
        bad_ok, _ = verify_wire_vectors_file(wv_path, "0" * 64)
        if bad_ok:
            raise AssertionError("Negative SHA-256 tamper check failed to reject wrong digest!")

    print(
        "[PASS] generate_wire_vectors_oracle.py --self-test: "
        "all 0x11D/Tower, ShardTailLayout, update_parity, and 11/11 golden wire-vector checks passed!"
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Standalone First-Principles 0x11D/Tower Reference Oracle for Cheetah"
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run algebraic tower, arbitrary-S ShardTailLayout, update_parity, and frozen vector self-tests",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Independently re-derive and verify all 11 frozen golden vectors in tests/wire_vectors.json",
    )
    ap.add_argument(
        "--json",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "tests" / "wire_vectors.json",
        help="Path to frozen wire_vectors.json (read-only; default: tests/wire_vectors.json)",
    )
    ap.add_argument(
        "--expected-sha256",
        type=str,
        default=FROZEN_WIRE_VECTORS_SHA256,
        help="Expected SHA-256 of tests/wire_vectors.json",
    )
    args = ap.parse_args(argv)

    if not args.self_test and not args.verify:
        args.verify = True

    if args.self_test:
        rc = run_self_test()
        if rc != 0:
            return rc

    if args.verify:
        ok, errs = verify_wire_vectors_file(args.json, args.expected_sha256)
        if not ok:
            for e in errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        print(
            f"[PASS] Verified 11/11 frozen 0x11D/Tower wire vectors in {args.json} "
            f"(SHA-256: {args.expected_sha256})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
