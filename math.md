# Mathematical & Algorithmic Foundations of Cheetah-RS

This document explains how **Cheetah-RS** works from first principles. It assumes no prior background in finite-field arithmetic, additive FFTs, or algebraic coding theory: every mathematical object, identity, and algorithm is derived step by step, paired with diagrams, linked to the original research literature, and mapped directly to Cheetah's source code.

> **Why is Cheetah fast on every CPU?**  
> Cheetah's speed comes from **CPU-agnostic finite-field algebra and cache-hierarchy blocking**, not from a single hardware instruction. By building $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$ as Artin–Schreier quadratic towers over $`\mathbb{F}_{2^8}`$ and pairing them with **Subfield-Collapsed Lin–Chung–Han Additive FFTs (`PhiLCH16` & `PhiLCH32`)**, Cheetah collapses the upper stages of large-codeword Reed–Solomon transforms—all the way up to **$`N \le 16{,}777{,}216`$ ($`2^{24}`$) shards**—into pure-$`\mathbb{F}_{2^8}`$ and pure-$`\mathbb{F}_{2^{16}}`$ arithmetic while confining full-$`\mathbb{F}_{2^{32}}`$ work to at most $`m - 16 \le 8`$ cache-resident bottom stages. Every hardware backend (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARM NEON`, and portable `Scalar` C++20) executes the exact same algebra and produces a 100% bit-exact, pure-$`(K, R)`$ wire-invariant format.

---

## Table of Contents

1. [Reed–Solomon Erasure Coding from Scratch](#1-reedsolomon-erasure-coding-from-scratch)
2. [Binary Finite Fields & Artin–Schreier Towers](#2-binary-finite-fields--artinschreier-towers)
3. [Additive FFTs & the Lin–Chung–Han (LCH) Novel Basis](#3-additive-ffts--the-linchunghan-lch-novel-basis)
4. [Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`)](#4-subfield-collapsed-tower-lch-philch16--philch32)
5. [Shard-Level Errors-and-Erasures: GRS Duals, Syndrome-Only Equivalence & Fast Syndrome Extraction](#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction)
6. [Native-Packet Projection, Adaptive Key-Equation Solvers & 2-Phase Syndrome-Domain Repair](#6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair)
7. [Pure-`(K, R)` Wire-Invariant Dispatch, Code-to-Math Map & References](#7-pure-k-r-wire-invariant-dispatch-code-to-math-map--references)

---

## 1. Reed–Solomon Erasure Coding from Scratch

### 1.1 The Erasure Coding Problem

Suppose we want to protect $`K`$ equal-sized data shards $`D_0, D_1, \dots, D_{K-1}`$ (each of length $`S`$ bytes) against the loss ("erasure") of up to $`R`$ shards. An $`(N, K)`$ **erasure code** with $`N = K + R`$ generates $`R`$ recovery (parity) shards $`P_0, \dots, P_{R-1}`$ so that **any** $`K`$ surviving shards out of the $`N`$ total shards suffice to reconstruct all lost shards bit-for-bit.

A code achieving this optimal storage-versus-fault-tolerance bound (zero storage overhead beyond the $`R`$ tolerated losses) is called **Maximum Distance Separable (MDS)**.

Because every byte-lane (or 2-byte / 4-byte symbol-lane) across the $`S`$-byte buffers is processed independently in lockstep, the entire problem reduces to coding a single vector of $`K`$ field symbols $`(d_0, \dots, d_{K-1}) \in \mathbb{F}^K`$ into $`N`$ symbols $`(c_0, \dots, c_{N-1}) \in \mathbb{F}^N`$ over a finite field $`\mathbb{F}`$.

### 1.2 Polynomial Evaluation & MDS Recovery

Irving Reed and Gustave Solomon ([Reed & Solomon, 1960](#ref-rs1960)) solved this using the polynomial root bound over any finite field $`\mathbb{F}`$ of size $`\lvert\mathbb{F}\rvert \ge N`$ (a nonzero polynomial of degree $`\lt K`$ has at most $`K - 1`$ roots in $`\mathbb{F}`$).

Fix $`N`$ **distinct** evaluation points $`\omega_0, \omega_1, \dots, \omega_{N-1} \in \mathbb{F}`$. A polynomial $`f(x) \in \mathbb{F}[x]`$ of degree strictly less than $`K`$ ($`\deg f \lt K`$) has $`K`$ coefficients and is uniquely determined by its values at **any** $`K`$ distinct points.

**1. Systematic Encoding:** Partition the $`N`$ coordinates into $`K`$ data indices $`\mathcal{I}_{\text{data}} = \{i_0, \dots, i_{K-1}\}`$ and $`R`$ parity indices $`\mathcal{I}_{\text{par}} = \{j_0, \dots, j_{R-1}\}`$. Given data symbols $`d_0, \dots, d_{K-1} \in \mathbb{F}`$, there exists a **unique** polynomial $`f(x) \in \mathbb{F}[x]_{\lt K}`$ satisfying:

```math
f(\omega_{i_k}) = d_k \qquad \text{for } k = 0, \dots, K - 1.
```

The $`R`$ parity shards are simply the evaluations of that same polynomial at the $`R`$ parity coordinates:

```math
p_r = f(\omega_{j_r}) \qquad \text{for } r = 0, \dots, R - 1.
```

Because the original data shards appear unmodified in the codeword, the code is **systematic**.

**2. Arbitrary Erasure Decoding (MDS Guarantee):** Suppose up to $`R`$ shards are lost, leaving a surviving index set $`\mathcal{S} \subseteq \{0, \dots, N-1\}`$ with $`\lvert\mathcal{S}\rvert \ge K`$. Pick any $`K`$-element subset $`\mathcal{S}_K \subseteq \mathcal{S}`$. By Lagrange interpolation (equivalently, the Chinese Remainder Theorem over $`\mathbb{F}[x]`$ modulo $`\prod_{i \in \mathcal{S}_K}(x - \omega_i)`$), the unique degree-$`\lt K`$ polynomial matching the surviving shards is:

```math
f(x) = \sum_{i \in \mathcal{S}_K} c_i \prod_{\substack{j \in \mathcal{S}_K \\ j \neq i}} \frac{x - \omega_j}{\omega_i - \omega_j}.
```

Evaluating $`f(\omega_e)`$ for every erased index $`e \notin \mathcal{S}`$ recovers every missing shard identically. No two distinct degree-$`\lt K`$ polynomials can agree at $`K`$ points (otherwise their nonzero difference would have $`\ge K`$ roots despite degree $`\lt K`$), proving the code is **exact MDS**.

### 1.3 Why Naive $`O(K R)`$ Matrix Coding Hits a Wall

In classical Cauchy or Vandermonde Reed–Solomon implementations (Cheetah's `CHEETAH_ENGINE_DIRECT` fastpath for small $`N`$ or small $`R`$), systematic encoding computes each parity shard as a linear combination of all $`K`$ data shards:

```math
p_r = \sum_{i=0}^{K-1} G_{r, i} \, d_i, \qquad G_{r, i} = \frac{1}{x_r \oplus y_i} \quad (\text{Cauchy matrix, } x_r \neq y_i).
```

- **Encode cost:** $`O(K \cdot R)`$ field multiplications per symbol lane.
- **Decode cost:** $`O(E^3)`$ scalar matrix inversion (tiny, amortized over $`S`$ bytes) plus $`O(K \cdot E)`$ vector multiplications for $`E \le R`$ erasures.

When $`K`$ and $`R`$ are small (e.g., $`10 + 4`$ or $`K = 4094, R = 2`$, or the XOR-only RAID-5 $`R = 1`$ and specialized RAID-6 $`R = 2`$ fastpaths inside `CHEETAH_ENGINE_DIRECT`), $`O(K R)`$ is blazingly fast—it reads each data shard once and touches no transform scratch memory. But when $`K`$ and $`R`$ grow to thousands of shards (e.g., $`K = 24{,}576, R = 8{,}192`$), direct Cauchy matrix encoding requires $`K \cdot R = 201{,}326{,}592 \approx 2.01 \times 10^8`$ field multiplies per 2-byte symbol lane—hundreds of times more arithmetic than an $`O(N \log R)`$ transform (which performs roughly $`N \log_2 R \approx 4.3 \times 10^5`$ butterfly ops per lane).

#### Row-0 & Column-0 All-Ones Normalized Cauchy Matrix & Hoisted-Nibble Matmul

On the direct-matrix path (`CHEETAH_ENGINE_DIRECT`), Cheetah eliminates an entire row and an entire column of finite-field multiplications without sacrificing the MDS property. For canonical systematic coding over $`\mathbb{F}_{2^8}`$ ($`N \le 256, R \ge 3`$; note $`R = 1`$ uses RAID-5 XOR and $`R = 2`$ uses RAID-6) and over $`\mathbb{F}_{2^{16}}`$ ($`256 \lt N \le 65{,}536, R \ge 2`$; note $`R = 1`$ uses RAID-5 XOR), Cheetah replaces the raw Cauchy matrix $`C_{r, j} = ((K + r) \oplus j)^{-1}`$ with the **Row-0 & Column-0 Normalized Cauchy Matrix**:

```math
C'_{r, j} = \frac{(K + r)(K \oplus j)}{K\left((K + r) \oplus j\right)}, \qquad r \in [0, R),\quad j \in [0, K).
```

*(When internal non-canonical evaluation points are configured on the internal direct codec, Cheetah retains the unnormalized Cauchy form; the public C API `CheetahOptions` always uses canonical points.)*

**Exact MDS Proof & Zero-Multiply Structure:**
1. **Row 0 is pure RAID-5 XOR:** Setting $`r = 0`$ gives $`C'_{0, j} = \frac{K(K \oplus j)}{K(K \oplus j)} = 1`$ for every $`j \in [0, K)`$—computing recovery shard $`P_0`$ costs **zero multiplications**!
2. **Column 0 is pure XOR:** Setting $`j = 0`$ gives $`C'_{r, 0} = \frac{(K + r) K}{K(K + r)} = 1`$ for every $`r \in [0, R)`$—accumulating data shard $`D_0`$ across all $`R`$ parity shards costs **zero multiplications**!
3. **Exact MDS Preservation:** Writing $`C' = D_R \cdot C \cdot D_C`$ where $`D_R = \mathrm{diag}((K + r) / K)`$ and $`D_C = \mathrm{diag}(K \oplus j)`$, every diagonal entry of $`D_R`$ is nonzero (since $`0 \lt K \le K + r \lt \lvert \mathbb{F} \rvert`$) and every diagonal entry of $`D_C`$ is nonzero (since $`j \in [0, K) \implies K \oplus j \neq 0`$). Because $`C`$ is a Cauchy matrix over disjoint sets $`\{K, \dots, K + R - 1\}`$ and $`\{0, \dots, K - 1\}`$, every square submatrix of $`C'`$ satisfies $`\det(C'_{\mathcal{R}, \mathcal{J}}) = \det(D_{R, \mathcal{R}}) \det(C_{\mathcal{R}, \mathcal{J}}) \det(D_{C, \mathcal{J}}) \neq 0`$. ■

This normalization eliminates $`K + R - 1`$ multiplications per lane (**`-32.5%`** on $`10 + 4`$, **`-29.7%`** on $`16 + 4`$, **`-40.0%`** on $`10 + 3`$), and applies identically across all 6 CPU ISAs (`regime0_direct.cpp`, `regime0_direct_avx512.cpp`, and `portable_codecs.cpp`). In batched source loops (processing 32 sources per batch for large $`K`$), the specialized 3-output and 4-output kernels (`gf256_matmul_{3,4}out_row0_xor_gfni`) govern both the column-0 preload and the loop start index with a single batch-local predicate `preload_src0 = (col0_is_ones && first_batch)` so subsequent batches ($`j \ge 32`$) and general decode inverse matrices (`col0_is_ones = false`) never skip source 0.

On non-GFNI SIMD backends (`AVX2`, `SSSE3`, `ARM NEON`), `gf8_matmul_4out` (`vec_ops_{avx2,ssse3,neon}.hpp`) pairs this normalization with **hoisted nibble unpacking**: each source vector $`x`$ is loaded once, split once into low and high 4-bit nibbles ($`\mathrm{lo} = x \mathbin{\&} \mathtt{0x0F}`$, $`\mathrm{hi} = (x \gg 4) \mathbin{\&} \mathtt{0x0F}`$), and reused across up to 4 output accumulators (`acc0 ^= x` with zero table lookups when `row0_is_ones`), cutting source loads and nibble-unpack instructions by **$`4\times`$**. Inside portable quadratic-tower kernels (`portable_kernels_template.hpp`), Cheetah further uses the **linear-XOR nibble identity** $`\mathrm{lo}(a \oplus b) = \mathrm{lo}(a) \oplus \mathrm{lo}(b)`$, $`\mathrm{hi}(a \oplus b) = \mathrm{hi}(a) \oplus \mathrm{hi}(b)`$ to form the Karatsuba middle term $`(a_0 \oplus a_1) K_2`$ with zero extra shift/mask instructions.

Breaking past the $`O(K R)`$ wall requires evaluating and interpolating polynomials of degree $`\lt K`$ in **$`O(N \log R)`$** or **$`O(N \log K)`$** operations via fast polynomial transforms over binary finite fields.

---

## 2. Binary Finite Fields & Artin–Schreier Towers

Computer memory is organized in bits and bytes, so erasure codes work over **characteristic-2** finite fields $`\mathbb{F}_{2^m}`$. In characteristic 2:

- Addition and subtraction are **identical** and equal to bitwise XOR: $`a + b = a - b = a \oplus b`$, and $`a + a = 0`$.
- The **Freshman's Dream** holds exactly: $`(a + b)^{2^k} = a^{2^k} + b^{2^k}`$ for every integer $`k \ge 0`$.
- Consequently, the **Frobenius map** $`\phi_k(x) := x^{2^k}`$ is a field automorphism (linear over $`\mathbb{F}_2`$, and preserving products).

### 2.1 Base Field $`\mathbb{F}_{2^8}`$ (`0x11B`)

Cheetah builds all larger fields atop the standard 8-bit finite field (the AES polynomial):

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x + 1) \qquad (\text{hex } \mathtt{0x11B}).
```

Each element $`a \in \mathbb{F}_{2^8}`$ is one byte $`\sum_{i=0}^{7} a_i x^i \leftrightarrow \sum_{i=0}^{7} a_i 2^i`$. Multiplication is polynomial multiplication modulo `0x11B` (performed in 1 instruction via `vgf2p8mulb` over 512-bit ZMMs on `AVX-512+GFNI` or 256-bit YMMs on `AVX2+GFNI`, or via an 8 KiB split-nibble `pshufb`/`vpshufb`/`vqtbl1q_u8`/`vtbl2_u8` lookup table on `AVX2`/`SSSE3`/`NEON`, or via a byte lookup table on `Scalar`).

Two algebraic structures inside $`\mathbb{F}_{2^8}`$ play central roles throughout Cheetah:

**1. Absolute Trace:** The trace map $`\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2} : \mathbb{F}_{2^8} \to \mathbb{F}_2`$ is defined by:

```math
\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(a) := \sum_{r=0}^{7} a^{2^r} = a + a^2 + a^4 + a^8 + a^{16} + a^{32} + a^{64} + a^{128} \in \{0, 1\}.
```

Because $`\mathrm{Tr}(a)^2 + \mathrm{Tr}(a) = a^{256} + a = 0`$, the trace always lands in $`\mathbb{F}_2 = \{0, 1\}`$, is $`\mathbb{F}_2`$-linear ($`\mathrm{Tr}(a \oplus b) = \mathrm{Tr}(a) \oplus \mathrm{Tr}(b)`$), and partitions $`\mathbb{F}_{2^8}`$ into two exact halves of 128 elements each:

- $`H_0 := \{z \in \mathbb{F}_{2^8} : \mathrm{Tr}(z) = 0\}`$ (a 7-dimensional $`\mathbb{F}_2`$-subspace, equal to the image $`\{x^2 + x : x \in \mathbb{F}_{2^8}\}`$).
- $`H_1 := \{z \in \mathbb{F}_{2^8} : \mathrm{Tr}(z) = 1\} = \alpha + H_0`$ for any trace-1 element $`\alpha`$.

The smallest nonzero trace-1 element in `0x11B` is $`\alpha = x^5 = \mathtt{0x20}`$ (`kDefaultTowerAlpha`).

**2. Quadratic Subfield $`\mathbb{F}_4 \subset \mathbb{F}_{2^8}`$:** Since $`2 \mid 8`$, $`\mathbb{F}_{2^8}`$ contains a unique subfield of 4 elements satisfying $`z^4 = z`$ (equivalently $`z^2 + z + 1 = 0`$ for the two non-trivial elements):

```math
\mathbb{F}_4 = \{0,\; 1,\; \omega,\; \omega^2\} = \{\mathtt{0x00},\; \mathtt{0x01},\; \mathtt{0xBC},\; \mathtt{0xBD}\}, \qquad \omega^2 + \omega + 1 = 0,\quad \omega^3 = 1.
```

### 2.2 Quadratic Artin–Schreier Tower $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)`$

For $`N \gt 256`$ shards, 8-bit symbols no longer provide enough distinct evaluation points ($`\lvert\mathbb{F}_{2^8}\rvert = 256`$). Rather than constructing $`\mathbb{F}_{2^{16}}`$ with an opaque degree-16 irreducible polynomial over $`\mathbb{F}_2`$ (where every multiplication would need monolithic 16-bit tables), Cheetah constructs $`\mathbb{F}_{2^{16}}`$ as a **degree-2 Artin–Schreier extension** over $`\mathbb{F}_{2^8}`$:

```math
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u] / (u^2 + u + \alpha), \qquad \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = 1 \quad (\text{default } \alpha = \mathtt{0x20}).
```

**Proof of Irreducibility:** Suppose $`u^2 + u + \alpha = 0`$ had a root $`r \in \mathbb{F}_{2^8}`$. Applying the $`\mathbb{F}_2`$-linear trace to both sides yields:

```math
\mathrm{Tr}(r^2 + r) + \mathrm{Tr}(\alpha) = 0 \implies \mathrm{Tr}(r^2) + \mathrm{Tr}(r) + 1 = 0.
```

Because $`\mathrm{Tr}(r^2) = \mathrm{Tr}(r)`$ in $`\mathbb{F}_{2^8}`$ (summing $`r^{2^1} + \dots + r^{2^8}`$ cyclically permutes the exact same 8 terms), $`\mathrm{Tr}(r^2 + r) = 0`$, giving the contradiction $`1 = 0`$. Therefore $`u^2 + u + \alpha`$ has no root in $`\mathbb{F}_{2^8}`$ and is irreducible for **every** trace-1 element $`\alpha`$ (all 128 choices).

Every element $`a \in \mathbb{F}_{2^{16}}`$ is represented uniquely as two $`\mathbb{F}_{2^8}`$ bytes (packed in scalar form as `a0 | (a1 << 8)`):

```math
a = a_0 + a_1 u \qquad (a_0, a_1 \in \mathbb{F}_{2^8}).
```

In vector memory, Cheetah uses a **64-byte planar layout** (`[32B lo | 32B hi]`): 32 low bytes $`a_0`$ followed by 32 high bytes $`a_1`$, completely eliminating byte-deinterleaving shuffles inside transforms.

```mermaid
flowchart BT
    F2["F_2 = {0, 1}  (bits / XOR)"]
    F4["F_4 = {0, 1, 0xBC, 0xBD}  (w^2 + w + 1 = 0)"]
    F8["GF(2^8) = F_2[x] / (x^8 + x^4 + x^3 + x + 1)  (0x11B, 1 byte)"]
    F16["GF(2^16) = GF(2^8)[u] / (u^2 + u + alpha),  alpha = 0x20, Tr(alpha) = 1  (2 bytes: a0 + a1*u)"]
    F32["GF(2^32) = GF(2^16)[v] / (v^2 + v + beta),  beta = 0x2000 = alpha*u  (4 bytes: a0 + a1*u + a2*v + a3*uv)"]
    F2 -->|"deg 2"| F4
    F4 -->|"deg 4"| F8
    F8 -->|"deg-2 Artin-Schreier; Gal aut phi_8(u) = u + 1 (1 XOR)"| F16
    F16 -->|"deg-2 Artin-Schreier; Gal aut phi_16(v) = v + 1 (2 XORs)"| F32
```

This Artin–Schreier form gives extraordinarily cheap algebraic operations:

**1. 1-XOR Frobenius Automorphism $`\phi_8(a) := a^{2^8}`$:** Squaring $`u^2 = u + \alpha`$ repeatedly gives $`u^4 = u^2 + \alpha^2 = u + \alpha + \alpha^2`$, and by induction:

```math
u^{2^8} = u + \sum_{r=0}^{7} \alpha^{2^r} = u + \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = u + 1.
```

Since $`a_0^{2^8} = a_0`$ and $`a_1^{2^8} = a_1`$ for all $`a_0, a_1 \in \mathbb{F}_{2^8}`$, the Frobenius conjugate of **any** element costs **one single XOR**:

```math
\phi_8(a_0 + a_1 u) = a_0 + a_1(u + 1) = (a_0 \oplus a_1) + a_1 u.
```

**2. Relative Trace, Norm, Squaring, and Multiplicative Inverse:**

```math
\mathrm{Tr}_{16/8}(a) = a \oplus \phi_8(a) = a_1 \in \mathbb{F}_{2^8},
```

```math
N_{16/8}(a) = a \cdot \phi_8(a) = a_0(a_0 \oplus a_1) \oplus \alpha \, a_1^2 \in \mathbb{F}_{2^8},
```

```math
a^2 = (a_0^2 \oplus \alpha \, a_1^2) + a_1^2 u, \qquad a^{-1} = \frac{\phi_8(a)}{N_{16/8}(a)} = \left((a_0 \oplus a_1) N^{-1}\right) + \left(a_1 N^{-1}\right) u.
```

Notice that inverting a 16-bit element reduces to inverting a single 8-bit norm in $`\mathbb{F}_{2^8}`$!

**3. Pre-Folded 3-Multiply Karatsuba Constant Multiplication:** Direct expansion of $`(a_0 + a_1 u)(w_0 + w_1 u) \bmod (u^2 + u + \alpha)`$ gives:

```math
c_0 = a_0 w_0 \oplus \alpha a_1 w_1, \qquad c_1 = a_0 w_1 \oplus a_1 w_0 \oplus a_1 w_1.
```

For any **constant** twiddle $`w = w_0 + w_1 u`$, precompute three $`\mathbb{F}_{2^8}`$ constants once during plan setup:

```math
K_0 := w_0, \qquad K_1 := \alpha \cdot w_1, \qquad K_2 := w_0 \oplus w_1.
```

Then for any input $`a = a_0 + a_1 u`$:

```math
p_0 = a_0 K_0, \qquad p_1 = a_1 K_1, \qquad p_2 = (a_0 \oplus a_1) K_2,
```

```math
c_0 = p_0 \oplus p_1, \qquad c_1 = p_0 \oplus p_2.
```

*Verification:*
- $`c_0 = a_0 w_0 \oplus a_1 (\alpha w_1)`$ matches directly.
- $`c_1 = a_0 w_0 \oplus (a_0 \oplus a_1)(w_0 \oplus w_1) = a_0 w_0 \oplus a_0 w_0 \oplus a_0 w_1 \oplus a_1 w_0 \oplus a_1 w_1 = a_0 w_1 \oplus a_1 w_0 \oplus a_1 w_1`$. ■

This drops every general 16-bit multiply from 4 (or 5 with $`\alpha`$) $`\mathbb{F}_{2^8}`$ multiplies down to **3 $`\mathbb{F}_{2^8}`$ multiplies + 3 XORs**!

**4. All 15 Sparse `TwiddleKind` Classes:** Because $`\mathrm{Tr}(\alpha) = 1`$ implies $`\alpha \notin \{0, 1\}`$, we have $`\alpha^{-1} \neq 1`$, so $`w_1 = 1`$ and $`K_1 = \alpha w_1 = 1`$ are mutually exclusive. Every element $`w \in \mathbb{F}_{2^{16}}`$ falls into one of **15 exact classes** (`TwiddleKind` in `src/internal/core/gf65536_tower.hpp`), saving multiplies whenever any of $`K_0, K_1, K_2 \in \{0, 1\}`$:

| `TwiddleKind` | Locus in $`\mathbb{F}_{2^{16}}`$ | Count | $`\mathbb{F}_{2^8}`$ Muls / 2B | Extra XORs / 2B | Exact Output $`(c_0, c_1)`$ |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Zero` | $`w_0 = 0,\; w_1 = 0`$ | 1 | 0 | 0 | $`(0,\; 0)`$ |
| `One` | $`w_0 = 1,\; w_1 = 0`$ | 1 | 0 | 0 | $`(a_0,\; a_1)`$ |
| `Subfield` | $`w_1 = 0,\; w_0 \notin \{0, 1\}`$ | 254 | **2** | **0** | $`(a_0 K_0,\; a_1 K_0)`$ — **planes decoupled** |
| `ImaginaryUnitW1` | $`w_0 = 0,\; w_1 = 1`$ | 1 | 1 | 1 | $`(a_1 K_1,\; a_0 \oplus a_1)`$ |
| `ImaginaryUnitK1` | $`w_0 = 0,\; w_1 = \alpha^{-1}`$ | 1 | 1 | 1 | $`(a_1,\; (a_0 \oplus a_1) K_2)`$ |
| `Imaginary` | $`w_0 = 0`$, other $`w_1`$ | 253 | 2 | 1 | $`(a_1 K_1,\; (a_0 \oplus a_1) K_2)`$ |
| `DiagonalUnit` | $`w_0 = w_1 = 1`$ | 1 | 1 | 1 | $`(a_0 \oplus a_1 K_1,\; a_0)`$ |
| `DiagonalUnitK1` | $`w_0 = w_1 = \alpha^{-1}`$ | 1 | 1 | 1 | $`(a_0 K_0 \oplus a_1,\; a_0 K_0)`$ |
| `Diagonal` | $`w_0 = w_1`$, other | 253 | 2 | 1 | $`(p_0 \oplus a_1 K_1,\; p_0)`$ |
| `UnitK0K1` | $`K_0 = 1,\; K_1 = 1`$ | 1 | 1 | 2 | $`s = a_0 \oplus a_1;\; (s,\; a_0 \oplus s K_2)`$ |
| `UnitK1K2` | $`K_1 = 1,\; K_2 = 1`$ | 1 | 1 | 2 | $`p_0 = a_0 K_0,\; c_0 = p_0 \oplus a_1;\; (c_0,\; c_0 \oplus a_0)`$ |
| `UnitK0` | $`K_0 = 1`$, general | 253 | 2 | 3 | $`s = a_0 \oplus a_1;\; (a_0 \oplus a_1 K_1,\; a_0 \oplus s K_2)`$ |
| `UnitK1` | $`K_1 = 1`$, general | 252 | 2 | 3 | $`s = a_0 \oplus a_1,\; p_0 = a_0 K_0;\; (p_0 \oplus a_1,\; p_0 \oplus s K_2)`$ |
| `UnitK2` | $`K_2 = 1`$, general | 253 | 2 | 3 | $`s = a_0 \oplus a_1,\; p_0 = a_0 K_0;\; (p_0 \oplus a_1 K_1,\; p_0 \oplus s)`$ |
| `General` | All other $`w`$ | 64,010 | 3 | 3 | $`s = a_0 \oplus a_1;\; (p_0 \oplus p_1,\; p_0 \oplus p_2)`$ |
| **Total** | | **65,536** | | | |

Notice the crucial row **`Subfield`**: multiplying 2 bytes by an $`\mathbb{F}_{2^8}`$ scalar costs **1.0 $`\mathbb{F}_{2^8}`$ multiply per byte and 0 overhead XORs**, with zero interaction between the low and high byte planes—identical in cost to pure 8-bit coding!

<a id="sec-2-3"></a>
### 2.3 Degree-4 Iterated Quadratic Tower $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta)`$

To scale past $`N = 65{,}536`$ shards up to $`N = 16{,}777{,}216`$ ($`2^{24}`$), Cheetah stacks a second Artin–Schreier extension atop $`\mathbb{F}_{2^{16}}`$:

```math
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v] / (v^2 + v + \beta), \qquad \mathrm{Tr}_{\mathbb{F}_{2^{16}}/\mathbb{F}_2}(\beta) = \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\mathrm{hi}(\beta)) = 1.
```

To make the $`\mathbb{F}_{2^8}`$-Frobenius $`\phi_8(x) = x^{2^8}`$ maximally simple, we choose $`\beta = b_0 + \alpha u`$ such that:

```math
\delta(\beta) := \sum_{r=0}^{7} \beta^{2^r} = u \quad (\mathtt{0x0100}).
```

For Cheetah's default $`\alpha = \mathtt{0x20}`$, **`b_0 = 0x00`** satisfies $`\delta(\mathtt{0x2000}) = u`$ identically, giving the purely imaginary canonical generator:

```math
\beta = \alpha u = \mathtt{0x2000}.
```

Its Frobenius automorphisms are completely explicit:

```math
\phi_8(v) = v^{2^8} = v + \delta(\beta) = v + u, \qquad \phi_{16}(v) = \phi_8^2(v) = (v + u) + (u + 1) = v + 1, \qquad \phi_8^4(x) = x.
```

Writing any 4-byte element as $`x = a_0 + a_1 u + a_2 v + a_3 u v`$ ($`a_i \in \mathbb{F}_{2^8}`$) and noting $`\phi_8(uv) = (u+1)(v+u) = uv + v + \alpha`$:

```math
\phi_8(a_0, a_1, a_2, a_3) = (a_0 \oplus a_1 \oplus \alpha a_3,\; a_1 \oplus a_2,\; a_2 \oplus a_3,\; a_3),
```

```math
\phi_{16}(a_0, a_1, a_2, a_3) = (a_0 \oplus a_2,\; a_1 \oplus a_3,\; a_2,\; a_3).
```

On the 24-dimensional subspace $`W_{24} = \{a_3 = 0\}`$ used by Cheetah's `PhiLCH32` (`CHEETAH_ENGINE_TOWER_LCH` for $`N \gt 65{,}536`$), **both $`\phi_8`$ and $`\phi_{16}`$ cost zero multiplications**:

```math
\phi_8(a_0 + a_1 u + a_2 v) = (a_0 \oplus a_1) + (a_1 \oplus a_2) u + a_2 v, \qquad s_{16}(x) = x^{2^{16}} + x = a_2 \in \mathbb{F}_{2^8}.
```

---

## 3. Additive FFTs & the Lin–Chung–Han (LCH) Novel Basis

### 3.1 Why Classical Multiplicative FFTs Break in Binary Fields

A classical Cooley–Tukey radix-2 FFT evaluates a polynomial on a multiplicative subgroup of size $`2^m`$, which requires $`2^m`$ to divide the size of the multiplicative group $`\lvert\mathbb{F}^*\rvert`$.

In a binary field $`\mathbb{F}_{2^m}`$, however, the multiplicative group has **odd** order:

```math
\lvert\mathbb{F}_{2^8}^*\rvert = 2^8 - 1 = 255 = 3 \cdot 5 \cdot 17, \qquad \lvert\mathbb{F}_{2^{16}}^*\rvert = 2^{16} - 1 = 65{,}535 = 3 \cdot 5 \cdot 17 \cdot 257.
```

There is **no** multiplicative subgroup of size 2, 4, 8, or any power of 2!

In contrast, the **additive** group $`(\mathbb{F}_{2^m}, \oplus)`$ is an $`m`$-dimensional vector space over $`\mathbb{F}_2`$ of size $`2^m`$. Every $`j`$-dimensional $`\mathbb{F}_2`$-subspace $`V_j \subset \mathbb{F}_{2^m}`$ has exact power-of-two size $`\lvert V_j \rvert = 2^j`$. Building a divide-and-conquer FFT over nested additive subspaces $`V_0 \subset V_1 \subset \dots \subset V_m`$ was pioneered by [Cantor (1989)](#ref-cantor1989) and [Gao & Mateer (2010)](#ref-gm2010), and brought to its modern, ultra-clean Reed–Solomon form by [Lin, Chung, & Han (2014)](#ref-lch2014) and [Lin, Al-Naffouri, Han, & Chung (2016)](#ref-lch2016).

### 3.2 Subspace Vanishing Polynomials, Cantor Bases & the LCH Novel Basis

Pick an ordered $`\mathbb{F}_2`$-basis $`(v_0, v_1, \dots, v_{m-1})`$ of $`\mathbb{F}_{2^m}`$ and an optional affine shift $`\gamma \in \mathbb{F}_{2^m}`$. Define the nested subspaces and indexed evaluation points:

```math
V_0 = \{0\}, \qquad V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1}) \quad (\lvert V_j \rvert = 2^j),
```

```math
\omega_c := \gamma \oplus \bigoplus_{j=0}^{m-1} c_j v_j \qquad \text{for } c = \sum_{j=0}^{m-1} c_j 2^j \in [0, 2^m).
```

For each $`j \in \{0, \dots, m\}`$, define the **monic subspace vanishing polynomial**:

```math
s_j(x) := \prod_{u \in V_j} (x - u), \qquad \deg s_j = 2^j.
```

Because $`V_j`$ is an $`\mathbb{F}_2`$-subspace, $`s_j(x)`$ is **$`\mathbb{F}_2`$-linear** ($`s_j(x \oplus y) = s_j(x) \oplus s_j(y)`$) and satisfies the exact quadratic recurrence:

```math
s_0(x) = x, \qquad b_j := s_j(v_j) \neq 0, \qquad s_{j+1}(x) = s_j(x)\left(s_j(x) + b_j\right).
```

**Proof of the recurrence:** $`V_{j+1} = V_j \sqcup (v_j + V_j)`$. For $`u \in V_j`$, $`s_j(u) = 0`$; for $`u \in v_j + V_j`$, $`s_j(u) = s_j(v_j) \oplus s_j(u \oplus v_j) = b_j`$. Thus $`s_j(x)(s_j(x) + b_j)`$ is monic of degree $`2^{j+1}`$ and vanishes at every element of $`V_{j+1}`$, so it equals $`s_{j+1}(x)`$ identically. ■

Differentiating $`s_{j+1}(x) = s_j(x)^2 + b_j s_j(x)`$ in characteristic 2 (where $`\frac{d}{dx}(s_j(x)^2) = 2 s_j(x) s_j'(x) = 0`$) gives a **constant** formal derivative:

```math
c_j := s_j'(x) = \prod_{k=0}^{j-1} b_k \in \mathbb{F}_{2^m}^* \qquad (c_0 = 1,\;\; c_{j+1} = b_j c_j).
```

**Cantor Basis Specialization ([Cantor, 1989](#ref-cantor1989)):** If we choose $`v_0 = 1`$ and solve the Artin–Schreier chain:

```math
v_k^2 + v_k = v_{k-1} \qquad (k = 1, \dots, m-1),
```

then by induction $`s_j(x) = s_{j-1}(x)^2 + s_{j-1}(x)`$ and **$`b_j = 1`$, $`c_j = 1`$ for every stage $`j`$**! In Cheetah's base field `0x11B`, the canonical 8-bit Cantor basis is:

```math
\mathrm{cb}_8 = [\,\mathtt{0x01},\; \mathtt{0xBC},\; \mathtt{0x5C},\; \mathtt{0x0C},\; \mathtt{0xAE},\; \mathtt{0x5A},\; \mathtt{0x0E},\; \mathtt{0x84}\,].
```

Notice that $`v_0 = 1`$, $`v_1 = \omega = \mathtt{0xBC} \in \mathbb{F}_4`$, $`\mathrm{span}(v_0, \dots, v_6) = H_0`$ (all 128 trace-0 elements), and $`\mathrm{Tr}(v_7) = \mathrm{Tr}(\mathtt{0x84}) = 1`$.

**The LCH Novel Polynomial Basis ([Lin–Chung–Han, 2014](#ref-lch2014)):** Define the normalized subspace polynomials $`\bar{s}_j(x) := s_j(x) / b_j`$ (so $`\bar{s}_j(v_j) = 1`$, and $`\bar{s}_j = s_j`$ in a Cantor basis). For every integer $`k = \sum_{j=0}^{m-1} k_j 2^j \in [0, 2^m)`$, the $`k`$-th **novel basis polynomial** is:

```math
\bar{X}_k(x) := \prod_{j : k_j = 1} \bar{s}_j(x), \qquad \deg \bar{X}_k = k.
```

Because $`\{\bar{X}_k\}_{k=0}^{2^m - 1}`$ has one polynomial of each degree $`0, 1, \dots, 2^m - 1`$, it is a basis for $`\mathbb{F}_{2^m}[x]_{\lt 2^m}`$—and crucially, **no basis-conversion Taylor preprocessing is needed** during Reed–Solomon encoding/decoding because we keep polynomials directly in the novel basis!

### 3.3 LCH Butterflies: Radix-2, Cantor Radix-4, Depth-1 $`\mathbb{F}_4`$ Radix-4, and Radix-8

Consider evaluating $`P(x) = \sum_{k=0}^{2^{j+1}-1} a_k \bar{X}_k(x)`$ on an affine coset $`\omega_c + V_{j+1}`$, split into two half-cosets $`\omega_c + V_j`$ and $`\omega_c + v_j + V_j`$. Write:

```math
P(x) = P_{\text{lo}}(x) + \bar{s}_j(x) \, P_{\text{hi}}(x), \qquad \deg P_{\text{lo}}, \deg P_{\text{hi}} \lt 2^j.
```

Because $`\bar{s}_j`$ vanishes on $`V_j`$ and satisfies $`\bar{s}_j(v_j) = 1`$, $`\bar{s}_j(x)`$ is **constant** on each half-coset! Letting $`w := M_j(c) := \bar{s}_j(\omega_c)`$:

- On the left half $`\omega_c + V_j`$: $`\bar{s}_j(x) = w`$, so $`P(x) = P_{\text{lo}}(x) \oplus w \cdot P_{\text{hi}}(x)`$.
- On the right half $`\omega_c + v_j + V_j`$: $`\bar{s}_j(x) = w \oplus 1`$, so $`P(x) = P_{\text{lo}}(x) \oplus (w \oplus 1) P_{\text{hi}}(x) = (P_{\text{lo}}(x) \oplus w P_{\text{hi}}(x)) \oplus P_{\text{hi}}(x)`$.

This yields the **1-multiply LCH Radix-2 butterfly** (forward and exact inverse):

```text
  Forward Radix-2 (twiddle w = M_j(c)):        Inverse Radix-2 (twiddle w = M_j(c)):

    x ──────────(+)───────┬──► x'                x' ──┬──────────(+)──► x
                 ▲        │                           │           ▲
                 │ * w    ▼                           ▼           │ * w
    y ───┬──────►●───────(+)─► y'                y' ──(+)────┬───►●
         └───────────────┘                                   └────────► y

    x' = x ^ (w * y)                             y  = x' ^ y'
    y' = x' ^ y                                  x  = x' ^ (w * y)
```

**Radix-2 Butterfly:** 1 field multiply + 2 XORs per butterfly ($`w = 0 \implies 0`$ muls, 1 XOR; $`w = 1 \implies 0`$ muls, 1 XOR + swap).

**Standard Cantor Radix-4:** Fuses two consecutive stages $`(2j+1, 2j)`$ with top twiddle $`w_{\text{hi}} = M_{2j+1}(c)`$ and bottom twiddles $`w_0 = M_{2j}(c)`$, $`w_1 = w_0 \oplus \omega`$ ($`\omega = \bar{s}_{2j}(v_{2j+1}) \in \{\mathtt{0xBC}, \mathtt{0xBD}\}`$). Cost: **4 field multiplies**, 8 XORs, multiplicative depth 2, halving memory passes vs Radix-2.

**Stage-Decoupled Depth-1 $`\mathbb{F}_4`$-Endomorphism Radix-4 (`Radix4_DecoupledF4`):** Whenever $`\omega = \bar{s}_{2j}(v_{2j+1}) \in \mathbb{F}_4 \setminus \{0, 1\}`$ (true for every stage pair in a Cantor basis!) and $`b_{2j} = b_{2j+1} = 1`$, let $`\mu_0 := \bar{s}_{2j}(\omega_c)`$, $`k_2 := \mu_0^2 + \mu_0`$, and $`k_3 := \mu_0 k_2`$. The 4-point forward transform factors **algebraically** as:

```math
\mathbf{Y} = \mathrm{DFT}_{\mathbb{F}_4}(\omega) \cdot S(\mu_0) \cdot \mathbf{a},
```

```math
S(\mu_0) = \begin{pmatrix} 1 & \mu_0 & k_2 & k_3 \\ 0 & 1 & 0 & k_2 \\ 0 & 0 & 1 & \mu_0 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \qquad
\mathrm{DFT}_{\mathbb{F}_4}(\omega) = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & \omega & 1 & \omega \\ 1 & \omega^2 & 1 & \omega^2 \end{pmatrix}.
```

*Exact Involution Property:* Because $`S(\mu_0)`$ is upper-triangular with ones on the diagonal and $`(S^2)_{0,3} = k_3 \oplus \mu_0 k_2 \oplus k_2 \mu_0 \oplus k_3 = 0`$ in characteristic 2, **$`S(\mu_0)^2 = I_4`$**, so $`S(\mu_0)^{-1} = S(\mu_0)`$! Thus the exact inverse is $`\mathbf{a} = S(\mu_0) \cdot \mathrm{DFT}_{\mathbb{F}_4}(\omega)^{-1} \cdot \mathbf{Y}`$.

*Honest Multiply-vs-Depth Tradeoff:*
- At the **$`\mu_0 = 0`$ coset**, $`S(0) = I_4`$ (0 muls!), so the entire 4-point butterfly reduces to $`\mathrm{DFT}_{\mathbb{F}_4}(\omega)`$: **only 1 fixed $`\mathbb{F}_4`$ subfield multiply** ($`\omega \cdot (a_1 \oplus a_3)`$) + 5 XORs.
- On **general non-subfield tower cosets ($`\mu_0 \neq 0`$)**, $`S(\mu_0)`$ executes **5 parallel general-coefficient field multiplies** (**general-coefficient multiplicative depth 1**), followed by 1 fixed $`\mathbb{F}_4`$ subfield multiply by $`\omega`$ inside $`\mathrm{DFT}_{\mathbb{F}_4}(\omega)`$ (**total GFNI instruction dependency depth 2**)—costing **17 $`\mathbb{F}_{2^8}`$ multiplies** in $`\mathbb{F}_{2^{16}}`$ versus **12 $`\mathbb{F}_{2^8}`$ multiplies** (4 tower products) for Standard Cantor Radix-4! Accordingly, Cheetah dispatches `Radix4_DecoupledF4` strictly when `(f4_omega[st] != 0) && (mu0 == 0 || is_subfield)` (capturing the 1-mul $`\mu_0 = 0`$ coset and pure-subfield blocks), and dispatches zero-spill `Radix4_Cantor` on all general non-subfield tower stages (`regime2b_tower_lch.cpp`, `regime2b_kernels_gfni.cpp`).

**Fused Radix-8 (`Radix8`):** Fuses **3 consecutive stages** (8 points, 12 multiplies, 24 XORs) inside a single register-resident loop—cutting cache/memory traffic by **$`3\times`$** versus Radix-2! In pure $`\mathbb{F}_{2^8}`$, all 8 data vectors fit comfortably in 16 vector registers with zero register spills.

### 3.4 Zero-Multiply Formal Derivative in the Novel Basis

Because $`\bar{s}_j'(x) = \delta_j := c_j / b_j`$ is a nonzero constant in characteristic 2, differentiating any polynomial $`P(x) = \sum_{k=0}^{2^m - 1} a_k \bar{X}_k(x)`$ applies the product rule to each factor $`\bar{s}_j(x)`$:

```math
P'(x) = \sum_{k=0}^{2^m - 1} \left(\bigoplus_{\substack{j : k_j = 0 \\ k \oplus 2^j \lt 2^m}} \delta_j \cdot a_{k \oplus 2^j}\right) \bar{X}_k(x).
```

For **any Cantor basis**, $`\delta_j = 1`$ for all $`j`$, so the formal derivative costs **ZERO multiplications** (pure XOR accumulation)!

### 3.5 Two-Profile Zero-`MidRateFull` Layout, Spillover Block-0 Interpolation & Unified Alg 4 / Alg 5

Earlier LCH codecs fell back to a slow full-parent $`O(N \log N)`$ path (`MidRateFull`) whenever a non-power-of-two rate near field capacity $`C = 2^m`$ satisfied both $`\mathrm{nextpow2}(R) + K \gt C`$ and $`\mathrm{nextpow2}(K) + R \gt C`$ (for example, $`200 + 50`$ in $`\mathbb{F}_{2^8}`$, $`43{,}690 + 21{,}846`$ or $`62{,}914 + 2{,}622`$ in $`\mathbb{F}_{2^{16}}`$, or $`11{,}184{,}810 + 5{,}592{,}406`$ in $`\mathbb{F}_{2^{32}}`$).

Cheetah eliminates `MidRateFull` completely across **all three** LCH engines—**`Regime1`** ($`\mathbb{F}_{2^8}`$, $`C = 256`$), **`PhiLCH16`** ($`\mathbb{F}_{2^{16}}`$, $`C = 65{,}536`$), and **`PhiLCH32`** ($`\mathbb{F}_{2^{32}}`$, effective capacity $`C = 2^{22}`$ for $`N \le 2^{22}`$ and $`C = 2^{24}`$ for $`2^{22} \lt N \le 2^{24}`$)—and across all 6 CPU ISAs! Every valid $`(K, R)`$ with $`K + R \le C`$ maps cleanly to **one of two block-structured profiles** (`HighRate` or `LowRate`), each with an optional **Spillover Block-0** sub-mode whenever shards overflow the bulk blocks:

```text
  1. HighRate (R <= K, T = nextpow2(R), N_par = min(C, nextpow2(T + K)), B = N_par / T >= 2):
     bulk_k = min(K, N_par - T),  spill = K - bulk_k,  d = T - R  (always spill <= d!)

     (a) Zero-Spillover (spill == 0, deg P < N_par - T):
         |<---- Block 0 (size T) ---->|<----- Blocks 1..B-1 (bulk data) ----->|<- zero ->|
         [ Parity 0..R-1 | punctured  ][           Data 0..K-1                ][shortened]

     (b) Spillover Block-0 (spill > 0, N_par == C, ZERO punctured slots, deg P < N_par - R):
         |<----------- Block 0 (size T) ----------->|<--- Blocks 1..B-1 (bulk data) ---->|
         [ Parity 0..R-1 | Spill Data | shortened 0 ][      Bulk Data 0..bulk_k-1        ]

  2. Dual LowRate (K < R, T = nextpow2(K), N_par = min(C, nextpow2(T + R)), B = N_par / T >= 2):
     bulk_r = min(R, N_par - T),  spill = R - bulk_r,  d = T - K  (always spill <= d!)

     (a) Zero-Spillover (spill == 0, deg P < T):
         |<---- Block 0 (size T) ---->|<---- Blocks 1..B-1 (bulk parity) ---->|<- punc ->|
         [  Data 0..K-1  | shortened  ][           Parity 0..R-1              ][punctured]

     (b) Spillover Block-0 (spill > 0, N_par == C, deg P < K):
         |<----------- Block 0 (size T) ----------->|<--- Blocks 1..B-1 (bulk parity) -->|
         [  Data 0..K-1  | Spill Par  |  punctured  ][     Bulk Parity 0..bulk_r-1       ]
```

**Feasibility Invariant:** Whenever $`\text{spill} \gt 0`$, we must have $`N_{\text{par}} = C`$. In HighRate, $`K + R \le C \implies \text{spill} = K - (C - T) = (K + R - C) + (T - R) \le d`$. Dually in LowRate, $`\text{spill} = R - (C - T) = (K + R - C) + (T - K) \le d`$. Therefore the overflow shards **always** fit inside the $`d`$ spare slots of Block 0!

#### Systematic Encode (Zero-Spillover & Spillover Block-0 Interpolation)

**1. Zero-Spillover HighRate ($`O(N \log R)`$ payload transforms):** Since $`\deg P \lt N_{\text{par}} - T`$, the top $`T`$ novel-basis coefficients vanish identically, giving the block-sum conservation identity:

```math
\bigoplus_{b=0}^{B-1} \mathrm{IFFT}_b(\text{block}_b) = 0 \implies \mathrm{IFFT}_0(\text{parity}) = \bigoplus_{b=1}^{B-1} \mathrm{IFFT}_b(\text{data}_b).
```

One output-pruned size-$`T`$ $`\mathrm{FFT}_0`$ emits all $`R`$ parity shards.

**2. Spillover HighRate ($`O(N \log R)`$ payload transforms + Static Block-0 Solver):** Write $`t := \log_2 T`$ and $`n := \log_2 N_{\text{par}}`$ so that $`\lvert V_t \rvert = 2^t = T`$ and $`\lvert V_n \rvert = 2^n = N_{\text{par}}`$. Because $`\deg P \lt N_{\text{par}} - R = (B - 1)T + d`$, the block-sum polynomial no longer vanishes—instead, the residual $`\Delta(x) := P|_{\gamma \oplus V_t}(x) \oplus h_0(x)`$ has exact degree **$`\deg \Delta \lt d`$**!
- Step 1: Accumulate bulk data blocks identically to Zero-Spillover: $`h_{\text{acc}} = \bigoplus_{b=1}^{B-1} \mathrm{IFFT}_b(\text{bulk\_data}_b)`$, then compute $`h_0 = \mathrm{FFT}_0(h_{\text{acc}})`$ on all $`T`$ points of Block 0.
- Step 2: Form the $`d`$ discrepancies on $`[R, T)`$: $`\delta_j = h_0[R + j] \oplus (\text{data}[\text{bulk\_k} + j] \text{ if } j \lt \text{spill else } 0)`$ for $`j \in [0, d)`$.
- Step 3: Interpolate the unique degree-$`\lt d`$ polynomial $`\Delta(x)`$ from $`\{\omega_R, \dots, \omega_{T-1}\}`$ onto $`\{\omega_0, \dots, \omega_{R-1}\}`$ using one of two precomputed static solvers selected at plan setup:

*Static `Cauchy`* (selected whenever $`d \le 32`$ and $`R \cdot d \le 131{,}072`$): multiply $`\delta`$ by the precomputed $`R \times d`$ Lagrange interpolation matrix (note $`d = 1 \implies C_{i, 0} \equiv 1`$, pure XOR!):

```math
P(\omega_i) = h_0[i] \;\oplus\; \bigoplus_{j=0}^{d-1} C_{i, j}\,\delta_j, \qquad C_{i, j} = \frac{\prod_{l=0}^{d-1}(\omega_i \oplus \omega_{R+l})}{(\omega_i \oplus \omega_{R+j})\prod_{l \neq j}(\omega_{R+j} \oplus \omega_{R+l})}.
```

*Static Size-$`T`$ `MiniLCH`* (otherwise): using a static Block-0 locator $`\Lambda_{\text{mini}}(x) = \prod_{i=0}^{R-1}(x - \omega_i)`$ precomputed once at plan setup (`mini_lam_surv[0..d-1]` and `mini_inv_lam_d[0..R-1]`), weight $`W[R + j] = \delta_j \cdot \Lambda_{\text{mini}}(\omega_{R+j})`$ ($`W[0..R-1] = 0`$), run $`w_c = \mathrm{IFFT}_0(W)`$, pure-XOR formal derivative $`w'_c`$, and $`e_v = \mathrm{FFT}_0(w'_c)`$, giving $`P(\omega_i) = h_0[i] \oplus e_v[i] \cdot \Lambda'_{\text{mini}}(\omega_i)^{-1}`$.

**3. Zero-Spillover & Spillover Dual LowRate ($`O(N \log K)`$ payload transforms):**
- When $`\text{spill} = 0`$: pad Block 0 with shortened zeros on $`[K, T)`$, run one input-pruned $`\mathrm{IFFT}_0`$, and evaluate $`\mathrm{FFT}_b`$ across bulk parity blocks $`b = 1, \dots, B - 1`$.
- When $`\text{spill} \gt 0`$: first interpolate the unique degree-$`\lt K`$ polynomial $`P`$ from $`[0, K)`$ onto the $`d = T - K`$ slots $`[K, T)`$ via static `Cauchy` ($`d \le 32`$ and $`K \cdot d \le 131{,}072`$) or static size-$`T`$ `MiniLCH`; emit the $`\text{spill}`$ spillover parities directly from $`b_0[K \dots K + \text{spill} - 1]`$; then run $`\text{coeffs} = \mathrm{IFFT}_0(b_0)`$ and evaluate $`\mathrm{FFT}_b(\text{coeffs})`$ on bulk parity blocks $`b \ge 1`$.

#### Theorem — Unified Zero-Virtual-Padding Algorithm 5 (HighRate) & Dual Algorithm 4 (LowRate)

Earlier implementations of [Chen et al. (2026)](#ref-it2026) Algorithm 5 padded the erasure set with virtual erasures up to exact size $`T`$ so $`\deg \Lambda = T`$. Cheetah's unified formulation eliminates **all** virtual padding while handling Zero-Spillover, Spillover Block-0, and `CHEETAH_DECODE_ALL` in a single proof.

**Theorem (Unified Zero-Virtual-Padding Alg 5 — HighRate):** Let $`t := \log_2 T`$, $`n := \log_2 N_{\text{par}}`$, and let $`\mathcal{E} \subset [0, N_{\text{par}})`$ index the exact parent erasure points in $`W := \gamma \oplus V_n`$ ($`\lvert V_n \rvert = 2^n = N_{\text{par}}`$) with **no virtual erasures**:
- Zero-Spillover: $`\mathcal{E} = \mathcal{E}_{\text{par}} \cup [R, T) \cup \mathcal{E}_{\text{bulk}}`$, so $`\lvert\mathcal{E}\rvert = e_{\text{actual}} + (T - R) \le T`$.
- Spillover: $`\mathcal{E} = \mathcal{E}_{\text{par}} \cup \mathcal{E}_{\text{spill}} \cup \mathcal{E}_{\text{bulk}}`$, so $`\lvert\mathcal{E}\rvert = e_{\text{actual}} \le R \le T`$.

Define $`\Lambda(x) := \prod_{e \in \mathcal{E}}(x - \omega_e)`$ ($`\deg \Lambda = \lvert\mathcal{E}\rvert`$). Let $`\tilde{f}_b`$ equal $`P`$ on surviving points of block $`b \ge 1`$ and $`0`$ on erased/shortened points; accumulate $`h_{\text{later}} = \bigoplus_{b=1}^{B-1}\mathrm{IFFT}_b(\tilde{f}_b)`$ and evaluate $`h_0 = \mathrm{FFT}_0(h_{\text{later}})`$. Let $`F(x)`$ be the unique polynomial of degree $`\lt N_{\text{par}} - T`$ matching $`\tilde{f}_b`$ on blocks $`1 \dots B - 1`$ and $`h_0`$ on Block 0, and set $`R(x) := P(x) \oplus F(x)`$.

**1. Exact Quotient Bound (Zero Virtual Padding):** By construction, $`R(\omega_c) = 0`$ at every surviving point outside Block 0, while $`\Lambda(\omega_c) = 0`$ at every erased point. Hence $`Z(x) := R(x)\Lambda(x)`$ vanishes on **all** of $`W \setminus (\gamma \oplus V_t)`$ ($`\lvert V_t \rvert = 2^t = T`$), so $`U(x) := s_n(x \oplus \gamma) / s_t(x \oplus \gamma)`$ (degree $`N_{\text{par}} - T`$) divides $`Z(x)`$: write $`Z(x) = U(x) Q(x)`$. Counting degrees in **both** modes:
- Zero-Spillover: $`\deg R \lt N_{\text{par}} - T`$ and $`\deg \Lambda \le T \implies \deg Q = \deg R + \deg \Lambda - (N_{\text{par}} - T) \lt T`$.
- Spillover: $`\deg R \lt N_{\text{par}} - R`$ and $`\deg \Lambda \le R \implies \deg Q = \deg R + \deg \Lambda - (N_{\text{par}} - T) \lt (N_{\text{par}} - R) + R - (N_{\text{par}} - T) = T`$.

Thus **$`\deg Q \lt T`$ identically without any virtual padding!**

**2. Block-0 Recovery of $`Z_0(x) := U_0 \cdot Q(x)`$:** Because $`s_n(x \oplus \gamma) = U(x) s_t(x \oplus \gamma)`$ and $`s_n'(x) = c_n`$, $`s_t'(x) = c_t`$, evaluating $`U(x)`$ on Block 0 ($`\gamma \oplus V_t`$, where $`s_t(x \oplus \gamma) = 0`$) gives the nonzero constant $`U_0 = c_n / c_t`$. Therefore $`z_{\text{eval0}}(\omega_i) := (f_0[i] \oplus h_0[i])\Lambda(\omega_i)`$ (zero on $`\mathcal{E}`$ and with $`f_0[i] = 0`$ on shortened zeros $`[R + \text{spill}, T)`$) equals $`Z_0(\omega_i)`$ at all $`T`$ points of Block 0, and `z = IFFT_0(z_eval0)` recovers $`Z_0(x)`$ identically!

**3. Bulk Recovery ($`b \ge 1`$):** At any erased bulk coordinate $`\omega_c = \gamma \oplus (\omega_c \oplus \omega_0)`$ in block $`b \ge 1`$, $`s_t(x \oplus \gamma)`$ equals the nonzero constant $`s_t(\omega_{bT} \oplus \omega_0)`$ (strictly using the **subspace** point $`\omega_{bT} \oplus \omega_0`$ so arbitrary affine shifts $`\gamma \neq 0`$ work identically!). Differentiating $`U(x) s_t(x \oplus \gamma) = s_n(x \oplus \gamma)`$ at $`\omega_c`$ (where $`U(\omega_c) = 0`$) yields $`U'(\omega_c) = c_n / s_t(\omega_{bT} \oplus \omega_0)`$. Differentiating $`R(x)\Lambda(x) = U(x) Q(x)`$ at $`\omega_c`$ (where $`\Lambda(\omega_c) = U(\omega_c) = 0`$) gives $`R(\omega_c)\Lambda'(\omega_c) = U'(\omega_c) Q(\omega_c) = (c_t / s_t(\omega_{bT} \oplus \omega_0)) Z_0(\omega_c)`$, whence:

```math
P(\omega_c) = \frac{c_t}{s_t(\omega_{bT} \oplus \omega_0)} \cdot \frac{\mathrm{FFT}_b(z)(\omega_c)}{\Lambda'(\omega_c)} \qquad (\omega_c \in \mathcal{E}_{\text{bulk}}).
```

**4. Block-0 Recovery (Erased Spillover Data & Erased Parities, Zero Re-Encode Pass):** At any erased Block-0 coordinate $`\omega_i \in (\gamma \oplus V_t) \cap \mathcal{E}`$, we have $`\Lambda(\omega_i) = 0 \implies Q(\omega_i) = 0`$, which kills the $`U'(\omega_i) Q(\omega_i)`$ product-rule term identically! Differentiating $`R(x)\Lambda(x) = U(x) Q(x)`$ at $`\omega_i`$ therefore yields $`R(\omega_i)\Lambda'(\omega_i) = U_0 Q'(\omega_i) = Z_0'(\omega_i)`$:

```math
P(\omega_i) = \frac{\mathrm{FFT}_0(z')(\omega_i)}{\Lambda'(\omega_i)} \oplus h_0(\omega_i) \qquad (\omega_i \in (\gamma \oplus V_t) \cap \mathcal{E}).
```

Under `CHEETAH_DECODE_DATA_ONLY` with no erased spillover data, `z'` and $`\mathrm{FFT}_0(z')`$ are skipped completely! When all bulk data shards are erased (`!acc_init`, e.g. full-data burst loss), $`h_0 \equiv 0`$, so Cheetah skips the forward $`\mathrm{FFT}_0(h_{\text{later}})`$ completely (**`-33%`** total transform work). ■

**Unified Dual LowRate Alg 4 + Clean-Block Fastpath + Zero-Re-Encode `CHEETAH_DECODE_ALL`:**
- **Clean-Block Fastpath:** Before computing any locator, if **any** full bulk parity block $`b^* \ge 1`$ has zero erasures, `coeffs = IFFT_{b^*}(par_{b^*})` recovers the entire polynomial $`P`$ directly: $`\mathrm{FFT}_0(\text{coeffs})`$ restores all lost data and spillover parities, and $`\mathrm{FFT}_b(\text{coeffs})`$ on dirty parity blocks restores all lost bulk parities with **zero FWHT and zero locator scaling**.
- **General Unified Alg 4:** Mark $`\mathcal{E}`$ as erased data $`[0, K)`$, erased bulk parities $`[T, T + \text{bulk\_r})`$, and (under Spillover) erased spillover parities $`[K, K + \text{spill})`$ plus punctured $`[K + \text{spill}, T)`$ (or under Zero-Spillover, punctured $`[T + R, N_{\text{par}})`$). In both modes $`\deg(P \cdot \Lambda) \lt N_{\text{par}}`$:
  - Zero-Spillover: $`\deg P \lt T`$ and $`\lvert\mathcal{E}\rvert \le N_{\text{par}} - T`$.
  - Spillover: $`\deg P \lt K`$ and $`\lvert\mathcal{E}\rvert \le N_{\text{par}} - K`$.
  Accumulating $`g = \frac{d}{dx}\mathrm{IFFT}_0(y_0) \oplus \bigoplus_{b \ge 1} \frac{c_t}{s_t(\omega_{bT} \oplus \omega_0)} \mathrm{IFFT}_b(y_b)`$ recovers every erased data shard via $`P(\omega_e) = \mathrm{FFT}_0(g)(\omega_e) / \Lambda'(\omega_e)`$. Under `CHEETAH_DECODE_ALL`, evaluating $`\mathrm{FFT}_0(g)`$ across all $`T`$ Block-0 coordinates recovers erased spillover parities **and** punctured Block-0 slots simultaneously, so `coeffs = IFFT_0(b_0)` followed by $`\mathrm{FFT}_b(\text{coeffs})`$ on dirty parity blocks restores all lost bulk parities with **zero re-run of Cauchy or MiniLCH**!

#### 1-Erasure Pure-XOR Fastpath (`has_zero_punctured`)

Whenever the parent domain contains **zero permanently punctured coordinates** (`has_zero_punctured`: in HighRate, `has_spillover || (R == T)`; in LowRate, `has_spillover ? (K + R == N_par) : (T + R == N_par)`), every non-shard coordinate in $`W = \gamma \oplus V_n`$ ($`n = \log_2 N_{\text{par}}`$) is a shortened zero and $`\deg P \lt N_{\text{par}} - 1`$. Because the leading novel-basis coefficient $`a_{N_{\text{par}} - 1} = \bigoplus_{c=0}^{N_{\text{par}} - 1} P(\omega_c)`$ vanishes identically:

```math
\bigoplus_{j=0}^{K-1} D_j \;\oplus\; \bigoplus_{r=0}^{R-1} P_r = 0.
```

Hence any single lost shard (data **or** parity) is recovered immediately via pure XOR (`raid5_xor_batch_avx2`) with **zero field multiplications, zero FWHT, and zero FFTs**!

<a id="sec-3-6"></a>
### 3.6 Fast $`O(N_{\text{par}} \log N_{\text{par}})`$ FWHT Erasure Locator

Naively evaluating $`\Lambda(\omega_i) = \prod_{e \in \mathcal{E}} (\omega_i \oplus \omega_e)`$ and $`\Lambda'(\omega_e) = \prod_{e' \in \mathcal{E} \setminus \{e\}} (\omega_e \oplus \omega_{e'})`$ for all $`i \in [0, N_{\text{par}})`$ takes $`O(N_{\text{par}} \cdot E)`$ operations—which at $`N_{\text{par}} = 65{,}536, E = 16{,}384`$ would be $`10^9`$ scalar operations!

Using discrete logarithms in the cyclic multiplicative group $`\mathbb{F}_{2^m}^*`$ (of order $`q - 1 = 2^m - 1`$), products become sums modulo $`2^m - 1`$:

```math
\log \Lambda(\omega_i) \equiv \sum_{e \in \mathcal{E}} \log(\omega_i \oplus \omega_e) \pmod{2^m - 1}.
```

Because $`\omega_i \oplus \omega_e = \omega_{i \oplus e} \oplus \gamma`$ (for $`\gamma = 0`$, simply $`\omega_{i \oplus e}`$), this sum is an exact **XOR-convolution** on $`\mathbb{F}_2^n`$ ($`N_{\text{par}} = 2^n`$) between the erasure indicator vector $`\mathbf{1}_{\mathcal{E}}[e] \in \{0, 1\}`$ and the subspace logarithm kernel $`L[d] = \log(\omega_d \oplus \omega_0)`$ ($`L[0] := 0`$)!

A length-$`2^n`$ **Fast Walsh–Hadamard Transform (FWHT)** over the ring $`\mathbb{Z} / (2^m - 1)\mathbb{Z}`$ diagonalizes XOR-convolution in $`O(N_{\text{par}} \log N_{\text{par}})`$ integer additions/subtractions, using the exact modular inverse of $`2^n`$:

```math
2^n \cdot 2^{m - n} = 2^m \equiv 1 \pmod{2^m - 1} \implies (2^n)^{-1} \equiv 2^{m - n} \pmod{2^m - 1}.
```

Therefore $`\Lambda(\omega_i)`$ for all surviving $`i`$ **and** $`\Lambda'(\omega_e)`$ for all erased $`e`$ emerge simultaneously from **one** forward FWHT of $`\mathbf{1}_{\mathcal{E}}`$, one pointwise product modulo $`2^m - 1`$ against the pre-transformed kernel $`\widehat{L}`$, and one inverse FWHT scaled by $`2^{m-n} \bmod (2^m - 1)`$!

**4-Branch Coset-Partitioned Locator & Tang–Han–Chen Polynomial Bridge (Native GFNI `PhiLCH16`, `v2.0.0`):** While native and portable `Regime 1` run full-parent FWHTs, portable `PhiLCH16` takes a direct-sum fastpath for $`E \le 16`$ or $`N_{\text{par}} \le 16`$ (`portable_codecs.cpp:3677`) before falling back to full-parent FWHT, and `PhiLCH32` builds its general locator via a monic subproduct tree (Section 4.4), native GFNI **`PhiLCH16`** (`eval_locator_logs_impl` in `src/internal/regime2b/regime2b_tower_lch.cpp:779–1182`, for $`N_{\text{par}} \ge 64`$) runs a single-pass AVX2 size-32 coset occupancy scan (`scan_erased_cosets32_avx2`) and dispatches across four exact branches according to the **parent-mask** erasure count $`E`$ and coset density:

1. **Branch A — Size-32 Dense-Coset Closed-Form + Signed Residual:** Counting every size-32 coset with $`\gt 16`$ erasures (`full32_cnt`), whenever $`\text{full32\_cnt} \gt 0`$, the total signed residual $`\text{res}_{\text{tot}} \le 32`$, and residual work stays within the FWHT budget, evaluates the $`s_5 / c_5`$ coset kernel (`coset32_phi_log`, or a length-$`N_{\text{par}}/32`$ FWHT via `coset32_phi_walsh` when $`\text{full32\_cnt} \gt 8`$) plus $`\le 32`$ signed XOR-log residual updates (`pos_e`/`neg_e`), skipping untouched bulk cosets in `HighRate` mode.
2. **Branch B — Direct Vectorized XOR-Log Sum:** For tiny parent-mask erasure counts ($`E \le 12 \dots 24`$, depending on `HighRate` vs full mode and $`T`$/$`N_{\text{par}}`$), accumulates `subspace_log[i ^ e]` directly via AVX2 (`add_subspace_log_xor_avx2`).
3. **Branch C — Tang–Han–Chen $`O(N_{\text{par}} \log B)`$ Coset-Partitioned Polynomial Bridge ([Tang, Han & Chen, 2026](#ref-thc2026)):** Active when $`E \le 512`$, $`B = 2^{\tau} := \max(16, \mathrm{next\_pow2}(E)) \le \min(512, N_{\text{par}}/64)`$, and $`64 B`$ bytes of caller scratch are supplied whenever $`B \gt 64`$:
   - Evaluates $`\Lambda`$ on Coset 0 (`[0, B)`) via a size-$`B`$ L1-hot FWHT if all erasures lie in Coset 0 and $`E \gt 16`$, or direct AVX2 XOR-log sum otherwise;
   - Interpolates $`\hat{\Lambda}(X) = \Lambda(X) \oplus \mathbf{1}_{E=B}\,s_{\tau}(X \oplus \gamma)`$ ($`\deg \lt B`$) via size-$`B`$ LCH-IFFT;
   - Computes the exact novel-basis formal derivative $`\Lambda'(X)`$ (in the unit-derivative basis, coefficient $`r`$ XORs `poly[r | (1 << j)]` across every clear bit $`j \lt \tau`$, plus $`c[\tau]`$ in coefficient $`0`$ when $`E = B`$);
   - Evaluates $`\Lambda`$ on needed cosets (`Block 0` cosets only in `HighRate` mode, or all $`N_{\text{par}}/B`$ cosets) and $`\Lambda'`$ **strictly on dirty cosets** via 32-coset-wide planar VEX GFNI LCH-FFT batches (`lch_eval_cosets32_gfni`).
4. **Branch D — Vectorized L1-Blocked Mod-65535 FWHT Fallback:** General $`O(N_{\text{par}} \log N_{\text{par}})`$ AVX2 mod-65535 FWHT (`fwht_mod_65535_from_u8_avx2`, fusing `dist = 1..16` with empty-tile pruning).

### 3.7 Zero-FWHT Fastpaths & Sparse-Block `tw ^ 1` Subtree-Skipping FFT

Cheetah layers three exact algebraic accelerations onto its LCH engines (`Regime1`, `PhiLCH16`, and `PhiLCH32`):

#### 1. Wider Zero-FWHT Barycentric & Dual-Lagrange Streaming ($`1 \le E_d \le 16`$ in `PhiLCH16`, $`1 \le E_d \le 12`$ in `Regime1`, Dual-Lagrange + Barycentric in `PhiLCH32`)

When $`e_d`$ data shards are erased ($`1 \le e_d \le 16`$ in `PhiLCH16`, $`1 \le e_d \le 12`$ in `Regime1`, or $`1 \le e_d \le 4`$ zero-spillover in `PhiLCH32` when recovering data only or with zero parity losses) and $`\ge e_d`$ parity shards survive, let $`\mathcal{C}_{\text{lost}} = \{c_0, \dots, c_{e_d - 1}\}`$ be the lost data coordinates and pick $`e_d`$ surviving parity coordinates $`\mathcal{C}_{\text{psurv}} = \{p_0, \dots, p_{e_d - 1}\}`$. Across **all 4 layout modes** (HighRate/LowRate $`\times`$ Zero-Spillover/Spillover), define the exact static message domain $`\mathcal{B}`$ (`[T, N_par)` for HighRate Zero-Spillover, `[R, N_par)` for HighRate Spillover, `[0, T)` for LowRate Zero-Spillover, and `[0, K)` for LowRate Spillover). Precomputing the static weight logs $`W[c] = \sum_{j \in \mathcal{B} \setminus \{c\}} \log(\omega_c \oplus \omega_j) \pmod{q - 1}`$ once at plan setup (where $`q = 2^8`$ or $`2^{16}`$), the exact Lagrange weight $`\ell_{m, s}`$ from any surviving shard $`c_s`$ to any lost data shard $`c_m`$ requires only $`O(e_d)`$ modular additions (zero runtime FWHT!):

```math
\log N_m = W[c_m] + \sum_{u=0}^{e_d - 1} \log(\omega_{c_m} \oplus \omega_{p_u}) - \sum_{d \neq m} \log(\omega_{c_m} \oplus \omega_{c_d}) \pmod{q - 1},
```

```math
\log D_s = W[c_s] + \sum_{u : p_u \neq c_s} \log(\omega_{c_s} \oplus \omega_{p_u}) - \sum_{d=0}^{e_d - 1} \log(\omega_{c_s} \oplus \omega_{c_d}) \pmod{q - 1},
```

```math
\ell_{m, s} = \exp\left(\log N_m - \log D_s - \log(\omega_{c_m} \oplus \omega_{c_s}) \bmod (q - 1)\right).
```

To sustain **$`1.0\times`$ DRAM read traffic** even up to $`e_d = 12`$ in `Regime 1` and $`e_d = 16`$ in `PhiLCH16`, Cheetah precomputes `log_N[0..e_d-1]` (on the stack in `PhiLCH16` one-shot decode) and `log_D[0..K-1]` into caller-owned workspace (`metadata_scratch_bytes()`), then streams L1d-hot shard strips in **8-source batches** stepping through lost data targets in 4-output SIMD groups `[g_start, g_end)` (`bary_accum_{1..4}_gfni` in `PhiLCH16` and `bary_accum_{1..4}_gf8_gfni` in `Regime1`). Strip sizes adapt to $`e_d`$ to preserve L1d residency: **`PhiLCH16`** uses `8 KiB` ($`e_d = 1`$), `4 KiB` ($`2 \le e_d \le 4`$), and `2 KiB` ($`e_d \gt 4`$), while byte-native **`Regime 1`** uses `4 KiB` ($`e_d \le 4`$) and `2 KiB` ($`e_d \gt 4`$). In **`PhiLCH16`**, planned decoding (`should_use_direct_bary`) gates on `use_planar && !has_gl8_conj && (e_d * K <= num_blocks * T * max(1, log2(T)))`, while one-shot decoding (`should_use_direct_bary_oneshot`) adds a bytes-per-effective-worker (`bpt`) guard when $`\text{bpt} \lt 256`$: $`4 \, e_d \, K \le \text{num\_blocks} \cdot T \cdot \max(1, \log_2 T) \cdot (1 + \lfloor \text{bpt} / 64 \rfloor)`$ so single-threaded $`O(e_d K)`$ twiddle setup yields to the remaining decode cascade (single-block coset recovery, LowRate clean-block recovery, or Alg 4 / Alg 5 + 4-branch locator) on small/many-thread shards (under `CHEETAH_DECODE_ALL`, any lost parity shards are restored via a masked parity re-encode). Separately, **`PhiLCH32`** (`regime2b_tower_lch32.cpp:7464–7491`, using direct 32-bit batched inversion rather than log tables, `:6150`) dispatches a **HighRate Dual-Lagrange Constant-Weight** fastpath (`decode_dual_lagrange`, $`1 \le E_{\text{total}} \le \min(4, M)`$ total erasures on HighRate Spillover or zero-spillover $`M = T`$, gated on spillover/rate/recover-all criteria) ahead of its zero-spillover `1..4` data-loss barycentric fastpath (`decode_barycentric`).

#### 2. Single-Block Coset Parity Recovery (Zero FWHT, 100% Encode Speed)

In `HighRate` Zero-Spillover mode, when `R == T` (no punctured parity slots), `R >= 2`, **zero** parity shards are erased, and **all** lost data shards lie inside a single bulk block $`b^* \ge 1`$, the exact block-sum identity $`\bigoplus_{b=0}^{B-1} \mathrm{IFFT}_b(\text{block}_b) = 0`$ gives:

```math
\mathrm{IFFT}_{b^*}(\text{block}_{b^*}) = \mathrm{IFFT}_0(\text{parity}) \;\oplus\; \bigoplus_{\substack{b \ge 1 \\ b \neq b^*}} \mathrm{IFFT}_b(\text{block}_b).
```

One output-pruned $`\mathrm{FFT}_{b^*}`$ recovers every lost shard in block $`b^*`$ with **zero locator evaluation, zero formal derivative, and identical cost to encoding** (available in `Regime1`, `PhiLCH16`, and `PhiLCH32`).

#### 3. Sparse-Block $`\mathrm{tw} \oplus 1`$ Subtree-Skipping FFT

During Alg 5 Step 4 (or Alg 4 sparse parity evaluation), a dirty block of size $`T`$ often contains only a handful of erased targets (e.g., $`k = 1`$ erasure at coordinate $`T - 1`$, where simple prefix pruning `[0, max_erased]` still evaluates the entire block!).

Observe that the forward LCH Radix-2 butterfly satisfies:

```math
x' = x \oplus w \cdot y, \qquad y' = x' \oplus y = x \oplus (w \oplus 1) \cdot y.
```

Both halves have **identical** form—the right half simply replaces the raw field twiddle $`w`$ by **$`w \oplus 1`$** (applied to the raw field element *before* preparing `TowerTwiddle`, preserving exact $`\gamma \neq 0`$ support)! Given a sorted slice of target indices `[tb, te)` inside the current size-$`2^q`$ subtree (`fft_sparse_rec` / `fft_sparse_from_src` in `regime1_gf256_lch.cpp` and `regime2b_tower_lch.cpp`):

- **Left-only (`has_lo && !has_hi`):** Execute the existing half-butterfly (`r2_fwd_lo_only` with twiddle $`w`$) writing into `[off, off + half)` and recurse left.
- **Right-only (`!has_lo && has_hi`):** Compute $`w_1 = w \oplus 1`$, execute the **exact same** half-butterfly (`r2_fwd_lo_only` with twiddle $`w_1`$; skipped when $`w_1 = 0`$, pure XOR when $`w_1 = 1`$) compacting contiguously into `[off, off + half)`, and recurse right with `shift + half`!
- **Both halves (`has_lo && has_hi`):** Execute a full butterfly and recurse on both halves (handing off to fused Radix-4/Radix-8 once a subtree becomes dense).

Because right-only pruning compacts results into physical slot `off`, sparse recursion emits directly at the leaves (`cq == 0`): bulk leaves scale `z_coeffs` by $`c_t / (s_t(\omega_{bT} \oplus \omega_0) \Lambda'(\omega_c))`$, while Block-0 leaves scale `z'_coeffs` by $`1 / \Lambda'(\omega_i)`$ and XOR into the pre-seeded $`h_0`$ output buffer. For a single erasure at **any** coordinate (even $`T - 1`$!), sparse recursion executes exactly:

```math
\sum_{r=0}^{\log_2 T - 1} 2^r = \mathbf{T - 1 \text{ half-butterflies}} \quad \text{vs.} \quad T \log_2 T \text{ full-FFT half-butterflies}
```

—a **`12.0x`** reduction in half-butterflies at $`T = 4{,}096`$ and **`14.0x`** at $`T = 16{,}384`$, with zero bitmask allocations and zero new SIMD kernels!

---

## 4. Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`)

![Cheetah v2.0.0 Architecture](docs/charts/cheetah_architecture.png)

Let $`m := \log_2(N_{\text{par}}) \in [9, 16]`$ be the active parent dimension ($`N_{\text{par}} = 2^m`$). Standard 16-bit LCH-FFT treats $`\mathbb{F}_{2^{16}}`$ as a monolithic 16-bit field: all $`m`$ transform stages multiply by arbitrary 16-bit twiddles (`General`: 3 $`\mathbb{F}_{2^8}`$ multiplies per 2-byte symbol multiplied, i.e., **1.50** $`\mathbb{F}_{2^8}`$ multiplies per multiplied byte, or **0.75** $`\mathbb{F}_{2^8}`$ multiplies per payload byte per Radix-2 stage).

Cheetah's **`PhiLCH16`** engine (`CHEETAH_ENGINE_TOWER_LCH`) exploits the quadratic tower $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)`$ via a carefully ordered basis that collapses **8 full transform stages** down to pure $`\mathbb{F}_{2^8}`$ arithmetic.

### 4.1 Subfield-Stage Maximization Theorem

**Theorem.** Let $`\mathrm{cb}_8 = (e_0, e_1, \dots, e_7)`$ be the Cantor basis of $`\mathbb{F}_{2^8}`$, and define the ordered $`\mathbb{F}_2`$-basis of $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)`$ ($`\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = 1`$) by:

```math
v_j := e_j \quad (0 \le j \le 7), \qquad v_{8+j} := u \cdot e_j \quad (0 \le j \le 7).
```

Then for **all 128 valid choices of $`\alpha`$**:

**1. Every subspace $`V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1})`$ ($`0 \le j \le 16`$) is $`\phi_8`$-invariant:**
- For $`j \le 8`$: $`V_j \subseteq \mathbb{F}_{2^8}`$, so $`\phi_8`$ fixes every element pointwise.
- For $`j = 8 + r`$ ($`r \ge 1`$): $`\phi_8(u e_k) = (u + 1) e_k = u e_k \oplus e_k \in V_{8+r}`$ because $`e_k \in \mathbb{F}_{2^8} = V_8 \subseteq V_{8+r}`$.

**2. All vanishing polynomials lie in $`\mathbb{F}_{2^8}[x]`$, with $`b_j = c_j = 1`$ everywhere:**
Since $`\phi_8(V_j) = V_j`$, applying $`\phi_8`$ to the coefficients of $`s_j(x) = \prod_{z \in V_j}(x - z)`$ merely permutes the factors, so $`s_j(x) \in \mathbb{F}_{2^8}[x]`$. In particular, $`V_8 = \mathbb{F}_{2^8}`$ implies:

```math
s_8(x) = \prod_{z \in \mathbb{F}_{2^8}} (x - z) = x^{256} + x,
```

which evaluates on any $`x = a_0 + a_1 u \in \mathbb{F}_{2^{16}}`$ to its imaginary coordinate:

```math
s_8(a_0 + a_1 u) = \phi_8(a_0 + a_1 u) \oplus (a_0 + a_1 u) = a_1 \in \mathbb{F}_{2^8}!
```

Moreover, for every $`r \in \{0, \dots, 7\}`$, the monic degree-$`2^{8+r}`$ polynomial $`s_r(s_8(x))`$ vanishes on every $`z = a_0 + a_1 u \in V_{8+r} = V_8 + u V_r`$ (since $`s_8(z) = a_1 \in V_r \implies s_r(a_1) = 0`$), so $`s_{8+r}(x) = s_r(s_8(x))`$ identically! Evaluating at $`v_{8+r} = u e_r`$ yields $`b_{8+r} = s_r(s_8(u e_r)) = s_r(e_r) = 1`$, hence $`b_j = c_j = 1`$ for all $`j = 0, \dots, 15`$.

**3. All outer stages $`j \in \{8, \dots, 15\}`$ collapse to pure $`\mathbb{F}_{2^8}`$:**
For every $`j = 8 + r`$ ($`0 \le r \le 7`$), $`s_{8+r}(a_0 + a_1 u) = s_r(s_8(a_0 + a_1 u)) = s_r(a_1) \in \mathbb{F}_{2^8}`$. Thus **every twiddle $`M_j(c)`$ in stages $`8 \dots 15`$ has `TwiddleKind::Subfield` ($`w_1 = 0`$)**!

**4. All middle stages $`j \in [m - 8, 7]`$ ALSO collapse to pure $`\mathbb{F}_{2^8}`$:**
Inside an active parent $`V_m`$ ($`9 \le m \le 16`$, $`N_{\text{par}} = 2^m`$) with $`\gamma = 0`$, every evaluation point $`x = a_0 + a_1 u \in V_m`$ has $`a_1 \in \mathrm{span}(e_0, \dots, e_{m-9}) = V_{m-8}`$. Because $`s_j(x) \in \mathbb{F}_{2^8}[x]`$ is $`\mathbb{F}_2`$-linear and commutes with $`\phi_8`$, and $`V_{m-8} \subseteq V_j`$ for all $`j \ge m - 8`$, the imaginary part of $`s_j(a_0 + a_1 u)`$ vanishes identically:

```math
\mathrm{Im}\left(s_j(a_0 + a_1 u)\right) = \phi_8\left(s_j(a_0 + a_1 u)\right) \oplus s_j(a_0 + a_1 u) = s_j\left(\phi_8(a_0 + a_1 u) \oplus (a_0 + a_1 u)\right) = s_j(a_1) = 0.
```

Hence $`s_j(a_0 + a_1 u) \in \mathbb{F}_{2^8}`$ for **every** $`j \in [m - 8, 7]`$ as well! ■

### 4.2 Exact Stage Breakdown & Multiply Savings

Counting both pure-$`\mathbb{F}_{2^8}`$ stage bands for any active parent $`N_{\text{par}} = 2^m`$ ($`9 \le m \le 16`$):

```math
\underbrace{(m - 8)}_{\text{outer } j \in [8, m-1]} \;+\; \underbrace{\left(8 - (m - 8)\right)}_{\text{middle } j \in [m-8, 7]} \;=\; \mathbf{8 \text{ pure-}\mathbb{F}_{2^8}\text{ stages}} \qquad \text{and only } \mathbf{(m - 8)\text{ full }\mathbb{F}_{2^{16}}\text{ stages!}}
```

```mermaid
flowchart LR
    In["64B Planar Input (32B lo | 32B hi)"] --> OutS["Outer Stages j = m-1..8 (m-8 stages): Pure GF(2^8), Decoupled Radix-8 (0.50 mul/B)"]
    OutS --> MidS["Middle Stages j = 7..m-8 (16-m stages): Pure GF(2^8), Decoupled Radix-8 (0.50 mul/B)"]
    MidS --> InnS["Inner Stages j = m-9..0 (m-8 stages): GF(2^16) Tower 3-Mul Radix-4/2 (0.75 mul/B)"]
    InnS --> Out["64B Planar Output (Zero Shuffles)"]
```

In a full $`m`$-stage transform over 2-byte symbols (measured in $`\mathbb{F}_{2^8}`$ multiplies per byte of payload):

- **Generic 16-bit LCH (no tower alignment):** $`m`$ stages $`\times 0.75`$ $`\mathbb{F}_{2^8}`$ muls/byte/stage $`= \mathbf{0.75\,m}`$ (or $`1.00\,m`$ with 4-mul non-Karatsuba 16-bit multiply!).
- **`PhiLCH16`:** 8 stages $`\times 0.50 + (m - 8)`$ stages $`\times 0.75 = \mathbf{0.75\,m - 2.0}`$ $`\mathbb{F}_{2^8}`$ muls/byte—a flat saving of **2.0 $`\mathbb{F}_{2^8}`$ multiplies per payload byte** (a relative per-transform reduction of $`2.0 / (0.75\,m) = 8 / (3m)`$: **`29.6%`** at $`m = 9`$, **`26.7%`** at $`m = 10`$, and **`16.7%`** at $`m = 16`$ vs generic 3-mul Tower-LCH, and **`37.5%`–`47.2%`** vs classic 4-mul 16-bit LCH!) while enabling **Radix-8** 3-stage fusion on all 8 decoupled $`\mathbb{F}_{2^8}`$ stages!

For example, at $`N_{\text{par}} = 1{,}024`$ ($`m = 10`$), **8 out of 10 stages** run in pure $`\mathbb{F}_{2^8}`$ with completely independent Plane 0 and Plane 1—only **2 stages** ever touch full $`\mathbb{F}_{2^{16}}`$ arithmetic!

### 4.3 `PhiLCH32`: Scaling to $`N = 16{,}777{,}216 = 2^{24}`$ Shards via Symmetric `8 + 8 + 8` Double Subfield Collapse

For massive archival stripes exceeding $`65{,}536`$ shards ($`65{,}536 \lt N \le 16{,}777{,}216 = 2^{24}`$), Cheetah's **`PhiLCH32`** engine (`CHEETAH_ENGINE_TOWER_LCH` / `Regime2BTowerLCH32` in `src/internal/regime2b/regime2b_tower_lch32.cpp`) lifts the exact same Frobenius-aligned Cantor strategy one rung higher in the iterated quadratic Artin–Schreier tower:

```math
\mathbb{F}_{2^8} \;\subset\; \mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha) \;\subset\; \mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta),
```

with canonical parameters $`\alpha = \mathtt{0x20}`$ and $`\beta = \alpha u = \mathtt{0x2000}`$ ([Section 2.3](#sec-2-3)). Each 4-byte symbol $`x = a_0 + a_1 u + a_2 v + a_3 u v`$ is stored in **128-byte planar SIMD packets** (`[32B b0 | 32B b1 | 32B b2 | 32B b3]`, with 64-byte wire tail padding/unpadding preserving `CHEETAH_GRANULARITY = 64`), and general $`\mathbb{F}_{2^{32}}`$ constant multiplication uses two nested levels of pre-folded 3-mul Karatsuba ($`3 \times 3 = 9`$ $`\mathbb{F}_{2^8}`$ multiplies per 4-byte symbol, or $`9 / 8 = 1.125`$ muls/byte/stage; because $`\beta = \alpha u`$, pre-folding $`Z_1 = \beta W_1`$ uses only two 256-byte LUTs `alpha_mul_tbl` and `alpha_sq_mul_tbl`).

**Canonical 24-Dimensional 2-Level Frobenius-Aligned Cantor Basis:** Over the 24-dimensional subspace $`W_{24} = \{a_0 + a_1 u + a_2 v : a_0, a_1, a_2 \in \mathbb{F}_{2^8}\} \subset \mathbb{F}_{2^{32}}`$, Cheetah defines the ordered basis ($`\mathrm{cb}_8 = [\mathtt{0x01}, \mathtt{0xBC}, \mathtt{0x5C}, \mathtt{0x0C}, \mathtt{0xAE}, \mathtt{0x5A}, \mathtt{0x0E}, \mathtt{0x84}]`$):

```math
v_j = \mathrm{cb}_8[j], \qquad v_{8+j} = \mathrm{cb}_8[j]\,u, \qquad v_{16+j} = \mathrm{cb}_8[j]\,v \qquad (j = 0, \dots, 7).
```

Because $`s_8(x) = \phi_8(x) \oplus x`$ and $`s_{16}(x) = \phi_{16}(x) \oplus x`$ act on $`W_{24}`$ as pure coordinate shifts:

```math
s_8(a_0 + a_1 u + a_2 v) = a_1 + a_2 u \in \mathbb{F}_{2^{16}}, \qquad s_{16}(a_0 + a_1 u + a_2 v) = a_2 \in \mathbb{F}_{2^8},
```

the Cantor chain repeats verbatim across all three 8-bit tiers:
- **Universal Cantor Normalization:** $`b_j = s_j(v_j) = 1`$ for **every** $`j \in [0, 23]`$ and $`c_j = s_j'(x) = 1`$ for **every** $`j \in [0, 24]`$ (`all_unit_deriv = true`)—giving a **100% pure-XOR zero-multiply formal derivative even at $`N = 16{,}777{,}216`$!**
- **Universal $`\mathbb{F}_4`$ Pairing:** Every adjacent stage pair ($`j = 0, \dots, 22`$) satisfies $`\bar{s}_j(v_{j+1}) \in \{\mathtt{0xBC}, \mathtt{0xBD}\} = \mathbb{F}_4 \setminus \{0, 1\}`$.

**Theorem (Double Subfield Collapse for Every $`m \in [17, 24]`$ at Canonical $`\gamma = 0`$):** Inside any active parent $`V_m \subseteq W_{24}`$ ($`17 \le m \le 24`$, $`N_{\text{par}} = 2^m`$) with $`\gamma = 0`$, every point $`x = a_0 + a_1 u + a_2 v \in V_m`$ has $`a_2 \in V_{m-16} \subseteq \mathbb{F}_{2^8}`$. Using $`s_r \in \mathbb{F}_{2^8}[x]`$ ($`\mathbb{F}_2`$-linear and commuting with both $`\phi_8`$ and $`\phi_{16}`$):
1. **Top 8 stages ($`j \in [m - 8, m - 1]`$) — 100% Pure $`\mathbb{F}_{2^8}`$:** For $`j \in [16, m - 1]`$, $`s_j(x) = s_{j-16}(a_2) \in \mathbb{F}_{2^8}`$; for $`j \in [m - 8, 15]`$, $`s_j(x) = s_{j-8}(a_1 + a_2 u)`$ has imaginary part $`s_{j-8}(a_2) = 0`$ because $`a_2 \in V_{m-16} \subseteq V_{j-8}`$. Total: **always 8 pure-$`\mathbb{F}_{2^8}`$ stages** (4 decoupled 1-byte lanes, `Radix-8`, **$`0.50\;\mathbb{F}_{2^8}`$ muls/byte/stage**).
2. **Middle 8 stages ($`j \in [m - 16, m - 9]`$) — 100% Pure $`\mathbb{F}_{2^{16}}`$:** For $`j \in [8, m - 9]`$, $`s_j(x) = s_{j-8}(a_1 + a_2 u) \in \mathbb{F}_{2^{16}}`$; for $`j \in [m - 16, 7]`$, $`\phi_{16}(s_j(x)) \oplus s_j(x) = s_j(a_2) = 0`$ because $`a_2 \in V_{m-16} \subseteq V_j`$, so $`s_j(x) \in \mathbb{F}_{2^{16}}`$. Total: **always 8 pure-$`\mathbb{F}_{2^{16}}`$ stages** (2 decoupled 2-byte lanes, 3-mul Karatsuba, **$`0.75\;\mathbb{F}_{2^8}`$ muls/byte/stage**).
3. **Bottom $`m - 16`$ stages ($`j \in [0, m - 17]`$) — Cache-Local $`\mathbb{F}_{2^{32}}`$:** Only **$`m - 16 \le 8`$** stages ever execute full 9-mul $`\mathbb{F}_{2^{32}}`$ butterflies (**$`1.125\;\mathbb{F}_{2^8}`$ muls/byte/stage**)—and because each 128 B planar pass covers at most $`2^{m-16} \le 256`$ rows ($`256 \times 128\text{ B} = 32\text{ KiB}`$ active butterfly data per slice), the full-$`\mathbb{F}_{2^{32}}`$ stages fit inside a 32–48 KiB L1d cache on typical desktop/server CPUs, while dynamic per-block tier checks (`stage_tier_in_block`) collapse low-shift blocks even further into $`\mathbb{F}_{2^{16}}`$ or $`\mathbb{F}_{2^8}`$! ■

```mermaid
flowchart LR
    In["128B Planar Packet (4 x 32B planes)"] --> S8["Top 8 Stages j = m-1..m-8: Pure GF(2^8), 4x Decoupled Radix-8 (0.50 mul/B)"]
    S8 --> S16["Middle 8 Stages j = m-9..m-16: Pure GF(2^16), 2x Decoupled 3-Mul (0.75 mul/B)"]
    S16 --> S32["Bottom (m-16 <= 8) Stages j = m-17..0: <= 32 KiB/slice GF(2^32) 9-Mul (1.125 mul/B)"]
    S32 --> Out["128B Planar Output (64B wire granularity)"]
```

At full $`N_{\text{par}} = 2^{24}`$ ($`m = 24`$), this produces the exact **symmetric `8 + 8 + 8` stage collapse** (`st = 16..23` pure $`\mathbb{F}_{2^8}`$, `st = 8..15` pure $`\mathbb{F}_{2^{16}}`$, `st = 0..7` $`\le 32\text{ KiB}`$/slice L1d-sized $`\mathbb{F}_{2^{32}}`$), costing:

```math
8 \times 0.50 + 8 \times 0.75 + (m - 16) \times 1.125 = \mathbf{1.125\,m - 8.0\;\mathbb{F}_{2^8}\text{ muls/byte}}
```

—a flat saving of **8.0 $`\mathbb{F}_{2^8}`$ multiplies per payload byte** versus generic 32-bit LCH (`1.125 m`): **`19.0`** vs `27.0` muls/B (**`-29.6%`**) at $`2^{24}`$, and **`11.125`** vs `19.125` muls/B (**`-41.8%`**) at $`2^{17}`$!

### 4.4 `3 KiB` Split Point LUT, `4M`-Compatible `effective_cap` & Zero-Log-Table Subproduct-Tree Locator

Three architectural components make `PhiLCH32` practical at $`16{,}777{,}216`$ shards without gigabyte tables or hot-path heap allocations:

**1. L1d-Resident `3 KiB` 3×8-Bit Evaluation Point LUT:** Instead of storing $`2^{24}`$ 32-bit points (`64 MiB`), `PhiLCH32` stores three 256-entry tables spanning `basis_v[0..7]`, `basis_v[8..15]`, and `basis_v[16..23]` ($`3 \times 256 \times 4\text{ B} = \mathbf{3\text{ KiB}}`$ in L1d, with $`\mathrm{pt}_0[0] = \gamma`$, $`\mathrm{pt}_1[0] = \mathrm{pt}_2[0] = 0`$):

```math
\omega_{\text{idx}} = \mathrm{pt}_0[\text{idx} \mathbin{\&} \mathtt{0xFF}] \;\oplus\; \mathrm{pt}_1[(\text{idx} \gg 8) \mathbin{\&} \mathtt{0xFF}] \;\oplus\; \mathrm{pt}_2[(\text{idx} \gg 16) \mathbin{\&} \mathtt{0xFF}].
```

Subspace shifts $`\omega_{\text{idx}} \oplus \omega_0`$ simply XOR out $`\gamma`$.

**2. `4M` Wire-Compatible `effective_cap`:** To keep all $`N \le 4{,}194{,}304`$ codewords 100% bit-exact with Cheetah's original `4M` wire format while expanding the ceiling to $`16{,}777{,}216`$, `Regime2BTowerLCH32` caps parent-bump capacity at:

```math
\text{eff\_cap}(N) = \begin{cases} 2^{22} = 4{,}194{,}304 & \text{if } N \le 4{,}194{,}304, \\ 2^{24} = 16{,}777{,}216 & \text{if } 4{,}194{,}304 \lt N \le 16{,}777{,}216. \end{cases}
```

**3. Zero-Log-Table Monic LCH Subproduct Tree + Montgomery Batch Inversion:** An explicit discrete-log table over $`\mathbb{F}_{2^{32}}^*`$ would consume **16 GiB** of RAM! Instead, `PhiLCH32` constructs $`\Lambda(x) = \prod_{e \in \mathcal{E}}(x - \omega_e)`$ directly in the novel LCH basis from caller-owned workspace via a **binary subproduct tree** (`lch_mul_monic_polys`, $`O(E \log^2 E)`$ scalar ops, SIMD-accelerated via planar LCH-FFT for sizes $`\ge 64`$):
- **Dyadic-Coset Aligned Splits (`choose_aligned_split`, `lch_mul_poly_by_coset`):** Whenever an erasure interval forms an aligned power-of-two coset of size $`2^k`$, its monic vanishing polynomial collapses immediately to the 2-term polynomial $`s_k(x) \oplus s_k(\omega_{\text{base}})`$, multiplying an accumulated locator in a single FFT + scalar tier-scale + IFFT!
- **Pure-XOR Derivative + Montgomery Batch Inversion (`montgomery_batch_inv`):** After evaluating $`\Lambda`$ on survivors and $`\Lambda'`$ (via pure-XOR formal derivative) on erasures, `PhiLCH32` inverts all $`E`$ denominator values $`\Lambda'(\omega_e)`$ in one pass using **32-lane SIMD Montgomery Batch Inversion**: it multiplies all aligned 32-lane SIMD blocks across the batch together to pay only **1** recursive quadratic-norm inversion ($`\mathbb{F}_{2^{32}} \to \mathbb{F}_{2^{16}} \to \mathbb{F}_{2^8}`$) for the entire aligned batch (plus $`3(B - 1)`$ vectorized multiplies over $`B`$ SIMD blocks, with separate tail handling for the final partial block)!

### 4.5 Why $`\mathbb{F}_{2^{32}}`$ Binary Towers Outperform $`\mathbb{F}_{2^{24}}`$ Degree-3 Cubic Extensions on GFNI Hardware ($`16 \nmid 24`$)

At first glance, a 24-bit (3-byte) field $`\mathbb{F}_{2^{24}}`$ might appear more compact than 32-bit $`\mathbb{F}_{2^{32}}`$ for covering up to $`2^{24}`$ shards. On modern SIMD/GFNI hardware, however, the finite-field subfield lattice strictly favors $`\mathbb{F}_{2^{32}}`$:

1. **Subfield Lattice Obstruction ($`16 \nmid 24`$):** A binary field $`\mathbb{F}_{2^d}`$ contains $`\mathbb{F}_{2^k}`$ as a subfield if and only if $`k \mid d`$. Because $`16 \nmid 24`$ (and $`8 \nmid 12`$), **$`\mathbb{F}_{2^{24}}`$ has NO intermediate $`\mathbb{F}_{2^{16}}`$ subfield!** Above $`\mathbb{F}_{2^8}`$, $`\mathbb{F}_{2^{24}}/\mathbb{F}_{2^8}`$ is an indivisible **degree-3 (cubic)** extension—most cleanly constructed as a degree-3 cubic extension $`\mathbb{F}_{2^8}[w]/(w^3 + \zeta)`$ (since $`3 \mid (2^8 - 1) = 255`$ and $`\zeta \notin (\mathbb{F}_{2^8}^*)^3`$).
2. **Loss of Middle 8-Stage Collapse & Practical GFNI Multiply Cost:** While a trace-aligned basis over $`\mathbb{F}_{2^{24}}`$ can collapse the top 8 stages (`st = 16..23`) into pure $`\mathbb{F}_{2^8}`$ via $`\mathrm{Tr}_{\mathbb{F}_{2^{24}}/\mathbb{F}_{2^8}}(x) = x + x^{256} + x^{65536}`$, the absence of $`\mathbb{F}_{2^{16}}`$ forces **all 16 remaining stages (`st = 0..15`)**—including the huge, cache-spilling outer-half stages `st = 8..15`—to execute full cubic $`\mathbb{F}_{2^{24}}`$ arithmetic! Comparing full 24-stage Radix-2 $`\mathbb{F}_{2^8}`$ byte-lane multiply counts per payload byte (where one butterfly scales one $`B`$-byte symbol per $`2B`$-byte butterfly pair, and each 256-bit `vgf2p8mulb` executes 32 byte-lane products in parallel):
   - **Cubic $`\mathbb{F}_{2^{24}}`$ (direct $`3 \times 3`$):** 9 byte-lane products / 6B = $`1.50`$ muls/B/stage $`\implies 8(0.50) + 16(1.50) = \mathbf{28.0}`$ $`\mathbb{F}_{2^8}`$ byte-lane products/B ($`28/32 = 0.875`$ 256-bit `vgf2p8mulb` vector instructions/B).
   - **Cubic $`\mathbb{F}_{2^{24}}`$ (6-mul Karatsuba + 2 $`\zeta`$-reductions):** 8 byte-lane products / 6B = $`1.333`$ muls/B/stage $`\implies 8(0.50) + 16(1.333) = \mathbf{25.33}`$ $`\mathbb{F}_{2^8}`$ byte-lane products/B ($`0.792`$ vector instructions/B).
   - **Cubic $`\mathbb{F}_{2^{24}}`$ (5-point Toom-5 / evaluation-interpolation over $`\mathbb{F}_{2^8}`$):** achieves $`5 / 6 = 0.833`$ idealized bilinear byte-lane products/B/stage ($`8(0.50) + 16(0.833) = 17.33`$ idealized bilinear byte-lane products/B), but **before** accounting for the mandatory non-binary linear evaluation, interpolation, and $`w^3 + \zeta`$ reduction maps—whose constant-by-vector scaling multiplies and register pressure across all 16 outer/inner stages erode that theoretical bilinear bound on GFNI hardware.
   - **`PhiLCH32` ($`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$):** symmetric `8 + 8 + 8` collapse $`\implies 8(0.50) + 8(0.75) + 8(1.125) = \mathbf{19.0}`$ **actual** $`\mathbb{F}_{2^8}`$ byte-lane products per byte ($`19/32 = 0.594`$ 256-bit `vgf2p8mulb` vector instructions/B before twiddle-specific `0`/`1` shortcuts—including all tower reductions via pre-folded constants, zero evaluation/interpolation maps, and only 8 inner stages touching full 32-bit arithmetic within $`\le 32\text{ KiB}`$/slice)!
3. **Power-of-Two Memory Alignment & Recursive Quadratic Inversion:** Because $`3 \nmid 32`$ and $`3 \nmid 64`$, 3-byte symbols break 32-byte AVX2 registers and 64-byte cache-line granularity (`CHEETAH_GRANULARITY = 64`), requiring 96B/192B planar packets and 3-plane register pressure. By contrast, 4-byte $`\mathbb{F}_{2^{32}}`$ symbols map cleanly onto power-of-two 64B wire shards and 128B planar packets, preserve universal $`\mathbb{F}_4`$-endomorphism pairing across all 23 stage pairs, and invert cleanly via two quadratic norms ($`\mathbb{F}_{2^{32}} \to \mathbb{F}_{2^{16}} \to \mathbb{F}_{2^8}`$).


### 4.6 Cache-Hierarchy Blocking, Non-Temporal Egress & Portable ARM64 `PMULL.P8` Arithmetic (`v2.0.0`)

Beyond subfield-collapsed algebra, Cheetah `v2.0.0` aligns every stage of `Regime 1`, `PhiLCH16`, `PhiLCH32`, and the portable SIMD backends with modern CPU cache hierarchies:

1. **Multi-Stage Strided L2 Staging Tiles (`PhiLCH32`):** When cooperative `Regime2BTowerLCH32` runs on an eligible team (`ts >= 3 && ts != 4`, `plan_staged_top_windows` in `regime2b_tower_lch32.cpp:3130–3200`) with at least `16 KiB` of staging capacity, an aligned active range, `top_q >= 6`, active slab bytes $`\ge \max(32\text{ MiB},\; L_{3,\text{team}} / 2)`$, and unstaged execution that would otherwise incur $`\ge 2`$ full-slab passes, the planner partitions the upper $`g_{\text{total}} = \text{top\_q} - q_{\text{bot}} \ge 4`$ stages into $`1 \dots 4`$ strided L2 staging windows (`StageWindow`). Each window gathers strided block rows into a compact L2-resident staging buffer, executes fused top-stage butterflies inside cache, and scatters results back—eliminating repeated DRAM slab traversals without imposing staging overhead on small L3-resident stripes.
2. **Non-Temporal Egress & L1-Staged 64 B NT Bursts:**
   - **Explicit L1-Staged 64 B NT Bursts (`Regime 1` & `PhiLCH16`):** Native `Regime 1` (`regime1_kernels_gfni.cpp`, `regime1_kernels_avx512_gfni.cpp`) and `PhiLCH16` (`regime2b_kernels_gfni.cpp`, `regime2b_kernels_avx512_gfni.cpp`) accumulate final butterfly outputs in L1-resident staging slices (`kStageB = 512 B`) and flush full 64-byte aligned cache lines via streaming `VMOVNTDQ` (single 64 B ZMM stores on `AVX-512+GFNI` or paired 32 B YMM stores on `AVX2+GFNI`), keeping `sfence` strictly once per parallel slice to eliminate DRAM Read-For-Ownership (RFO) traffic. Automatic activation (for $`S \ge 256\text{ B}`$, unless explicitly forced) uses **strict L3 exceedance** $`S \gt \lfloor L_{3,\text{active}} / N \rfloor`$ ($`N \cdot S \gt L_{3,\text{active}}`$, keeping exact-L3 stripes like `3072+1024 @ 64 KiB = 256 MiB` warm in L3) in **`PhiLCH16`** (`regime2b_tower_lch.cpp:1390`), and $`S \ge \lceil L_{3,\text{active}} / N \rceil`$ ($`N \cdot S \ge L_{3,\text{active}}`$) in **`Regime 1`** (`regime1_gf256_lch.cpp:846`).
   - **Direct 128 B Streaming & Staged Egress (`PhiLCH32`):** Native `PhiLCH32` activates automatic NT when $`S \ge 256\text{ B}`$ and $`S \ge \lceil L_{3,\text{active}} / N \rceil`$ (`regime2b_tower_lch32.cpp:7185–7194`), streaming two ZMM registers (`AVX-512+GFNI`) or four YMM registers (`AVX2+GFNI`) directly to 128-byte destinations (64-byte/32-byte alignment verified in the kernel, with 64-byte alignment guaranteed by the public API); its cooperative staged executor separately gates slab and egress NT stores against $`L_{3,\text{team}}`$ (`should_use_slab_nt`, $`\ge L_{3,\text{team}}`$) and $`L_{3,\text{team}} / 2`$ (`should_use_egress_nt`, $`\ge L_{3,\text{team}} / 2`$) with `sfence` at staged phase boundaries (`regime2b_tower_lch32.cpp:4220`).
   - **512-Bit `AVX-512+GFNI` Realization (`v2.1.0`):** Five isolated pure-POD leaf translation units (`*_kernels_avx512_gfni.cpp`, compiled with `-mavx512f -mavx512bw -mavx512vl -mgfni`) pair 32 architectural ZMM registers, 3-input `VPTERNLOGD` XOR chains, 2-packet `vshufi64x2` planar transposes (preserving the exact canonical 64 B `[32B lo | 32B hi]` and 128 B `[32B b0..b3]` wire packets with zero wire-format changes), 64-lane fused ZMM FWHT, and `vptestmb`/`vpcompressd` lane scanning while leaving all 7 lower-tier SIMD leaves (`SSSE3`, `AVX2`, and 5 VEX `AVX2+GFNI` files) 100% untouched via direct-call dual instantiation (`regime{0,1,2b}_*_avx512.cpp` compiled at strict baseline SSE2).
3. **Portable Multi-ISA Acceleration — Register-Fused Radix-4 & ARM64 Baseline `PMULL.P8` Deferred `0x11B` Reduction:**
   - Across `AVX2`, `SSSE3`, and AArch64 `NEON`, Cheetah executes 4-row register-fused `gf8_r4` and batched `tower_r2` / `tower_r4` butterflies with cache- and thread-aware tile sizing and zero vector register spills (on 32-bit `ARMv7` NEON, `gf8_r4` runs four radix-2 operations in 256-byte strips, `vec_ops_neon.hpp:864`).
   - On **ARM64 NEON** (`src/internal/portable/vec_ops_neon.hpp`), Cheetah implements polynomial multiplication over $`\mathbb{F}_{2^8}`$, $`\mathbb{F}_{2^{16}}`$, and $`\mathbb{F}_{2^{32}}`$ using mandatory baseline ARMv8-A 8-bit **`PMULL.8H`** (`vmull_p8` / `vmull_high_p8` — **zero `+crypto` / `PMULL.1Q` extensions required!**) paired with **deferred `0x11B` reduction** (accumulating unreduced 15-bit products across lanes in matrix and Shard-EC kernels before a single shared reduction pass) and **compile-time `+sha3`-guarded `EOR3`** (falling back cleanly to two `VEOR` instructions when `+sha3` is absent, with precomputed $`\alpha^2`$ tables on `+sha3` / Apple Silicon targets).

---

## 5. Shard-Level Errors-and-Erasures: GRS Duals, Syndrome-Only Equivalence & Fast Syndrome Extraction

Sections 1–4 constructed systematic MDS **erasure** codes (`cheetah_plan_encode` / `cheetah_plan_decode_ex`), where the caller already knows which shard indices are missing (`NULL`). In storage scrubbing, silent bit-rot self-healing, network corruption, and archival verification, corrupted shards arrive with **unknown** locations alongside known erasures. Cheetah provides three zero-allocation primitives directly over its canonical wire formats—with **zero parity bytes changed**:

- **`cheetah_plan_verify`**: fused single-pass codeword-membership scrub across **every** Cheetah engine (`AUTO`, `DIRECT`, `GF256_LCH`, and `TOWER_LCH`).
- **`cheetah_plan_locate`**: read-only on caller shard buffers (`const void* const*`), writing `CheetahErrorReport` and up to `max_locations` sorted corrupted shard indices in $`[0, K + R)`$ (flagging `CHEETAH_REPORT_TRUNCATED` if `num_errors > max_locations`) without mutating any caller shard byte.
- **`cheetah_plan_correct`**: atomic Verify-Then-Commit self-healer for $`e`$ unknown corrupted shards and $`s`$ known erasures across **100% of Cheetah's canonical `CHEETAH_ENGINE_AUTO` wire formats** ($`N = 2 \dots 16{,}777{,}216`$).

### 5.1 Bounded-Distance MDS Decoding Contract ($`d_{\min} = R + 1`$)

Because every Cheetah code is Maximum Distance Separable (MDS) of length $`N = K + R`$ and dimension $`K`$, the Singleton bound holds with equality: every pair of distinct codewords differs in at least

```math
d_{\min} = N - K + 1 = R + 1
```

shard positions. Suppose a valid codeword $`\mathbf{c} = (D_0, \dots, D_{K-1}, P_0, \dots, P_{R-1})`$ is transmitted, $`s = s_D + s_P`$ shards at known indices $`\mathcal{S}_{\text{er}}`$ are erased (`NULL`), and $`e_{\text{true}}`$ unknown surviving shards at indices $`\mathcal{E}_{\text{true}} \subseteq [0, N) \setminus \mathcal{S}_{\text{er}}`$ suffer arbitrary byte corruption $`\mathbf{\Delta}_{\text{true}}`$ (each $`i \in \mathcal{E}_{\text{true}}`$ nonzero on at least one symbol lane).

**Theorem 5.1 (Bounded-Distance Uniqueness & Outside-Radius Behavior).**
1. **Exactness Inside Radius ($`2 e_{\text{true}} + s \le R`$, $`R \ge 1`$):** Puncturing the code to the $`N - s`$ surviving coordinates produces an MDS code of minimum distance $`d'_{\min} = d_{\min} - s = R - s + 1`$. Because the **closed** Hamming balls of radius $`e_{\max} := \lfloor (R - s) / 2 \rfloor`$ around distinct punctured codewords are pairwise disjoint ($`2 e_{\max} \le R - s \lt d'_{\min}`$, including $`e_{\max} = 0`$), there exists a **unique** codeword within radius $`e_{\max}`$ of the received surviving stripe—namely $`\mathbf{c}`$ itself. Bounded-distance decoding therefore recovers $`\mathbf{c}`$ bit-for-bit across all $`S`$ bytes and reports $`\mathcal{E}_{\text{true}}`$ deterministically (with `error_indices[]` capped at `max_locations` and `CHEETAH_REPORT_TRUNCATED` flagged if truncated).
2. **Boundary Statuses & Honest Outside-Radius Semantics ($`s \gt R`$, $`R = 0`$, or $`2 e_{\text{true}} + s \gt R`$):**
   - If $`s \gt R`$ (including $`R = 0`$ with an erased original shard), `locate`/`correct` immediately returns `CHEETAH_NEED_MORE_DATA`; an intact $`R = 0`$ plan returns `CHEETAH_UNSUPPORTED`.
   - When $`R \gt 0`$, $`s \le R`$, and $`2 e_{\text{true}} + s \gt R`$, the received surviving stripe either lies outside every closed radius-$`e_{\max}`$ codeword ball—in which case `cheetah_plan_correct` returns `CHEETAH_UNCORRECTABLE` with **zero caller shard or recovery-destination bytes modified** (while `CheetahErrorReport`, if supplied, records diagnostic failure metadata on `NEED_MORE_DATA` and `UNCORRECTABLE`)—or happens to lie within distance $`\le e_{\max}`$ of a *different* valid codeword, in which case any bounded-distance decoder converges to that nearer codeword.
   - *Concrete `1 + 2` Counterexample:* For the $`(3, 1)`$ repetition code $`\mathcal{C} = \{(x, x, x)\}`$ ($`K = 1, R = 2, d_{\min} = 3`$) starting from $`\mathbf{c} = (0, 0, 0)`$: receiving $`(1, 1, \text{erased})`$ ($`e_{\text{true}} = 2, s = 1, 2e_{\text{true}} + s = 5 \gt 2`$) sits at distance $`0`$ from valid codeword $`(1, 1, 1)`$ and recovers $`(1, 1, 1)`$ with `num_errors = 0`; receiving $`(1, 1, 0)`$ ($`e_{\text{true}} = 2, s = 0`$) sits at distance $`1 \le e_{\max} = 1`$ from $`(1, 1, 1)`$ and reports `error_indices = [2]`, repairing shard 2 to `1`. ■

### 5.2 Theorem 5.2 — Syndrome-Only Equivalence ($`H_P \, \mathrm{Syn} = H \, E`$)

A linear $`(N, K)`$ code over $`\mathbb{F}`$ is **Generalized Reed–Solomon** $`\mathrm{GRS}_K(\boldsymbol{\alpha}, \mathbf{g})`$ if every codeword satisfies $`c_i = g_i f(\alpha_i)`$ for some $`\deg f \lt K`$, distinct evaluation points $`\alpha_0, \dots, \alpha_{N-1} \in \mathbb{F}`$, and nonzero column multipliers $`g_i \in \mathbb{F}^*`$. Its dual parity-check matrix $`H \in \mathbb{F}^{R \times N}`$ is itself a GRS code $`\mathrm{GRS}_R(\boldsymbol{\alpha}, \mathbf{v})`$ with entries

```math
H_{t, i} = v_i \, \alpha_i^t \qquad (0 \le t \lt R, \; 0 \le i \lt N), \qquad v_i = \frac{1}{g_i \, W'(\alpha_i)}, \qquad W(x) := \prod_{j=0}^{N-1} (x - \alpha_j).
```

Let the received stripe (with known-erased `NULL` shards treated as zero) be $`(\tilde{D}, \tilde{P}) = (D \oplus E_D, P \oplus E_P)`$, where $`\mathbf{E}_{\text{comb}} = (E_D, E_P)`$ is the combined error-plus-erasure mask (so $`\mathbf{E}_{\text{comb}}[j] = D_j`$ or $`P_r`$ at erased slots $`\mathcal{S}_{\text{er}}`$, $`\mathbf{E}_{\text{comb}}[j] = \Delta_{\text{true}}[j]`$ at unknown corrupted slots $`\mathcal{E}_{\text{true}}`$, and $`0`$ elsewhere). Define the raw systematic residual (**syndrome buffer**) by one systematic encode pass:

```math
\mathrm{Syn}[r] := \mathrm{encode}(\tilde{D})[r] \oplus \tilde{P}[r] = \left(\bigoplus_{j=0}^{K-1} G_{r, j} \, E_D[j]\right) \oplus E_P[r] \qquad (0 \le r \lt R).
```

**Theorem 5.2 (Syndrome-Only Equivalence).** *For every systematic linear code over a characteristic-2 field with parity-check matrix $`H = [H_D \mid H_P]`$ and systematic generator $`[I_K \mid G_{\text{sys}}^\top]^\top`$, the full-stripe algebraic syndrome $`H \cdot \mathbf{E}_{\text{comb}}`$ depends strictly on the $`R`$ parity rows of $`\mathrm{Syn}`$:*

```math
H_P \cdot \mathrm{Syn} = H \cdot \mathbf{E}_{\text{comb}}.
```

*In particular, whenever $`H`$ is an affine GRS parity-check matrix $`H_{t, i} = v_i \alpha_i^t`$ ($`0 \le t \lt R`$), evaluating the $`t`$-th row gives the moment expansion*

```math
S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \, \alpha_{K+r}^t \, \mathrm{Syn}[r] \qquad (0 \le t \lt R).
```

*(Projective $`R = 2`$ RAID-6 uses $`H_P = I_2`$ with an $`\infty`$ column: when $`s = 0`$, it is solved directly by Tier 0 rather than affine GRS moments; when $`s \gt 0`$, $`e_{\max} = \lfloor(2 - s)/2\rfloor = 0`$ bypasses the error locator completely.)*

*Proof.* Every systematic codeword $`(D, G_{\text{sys}} D)`$ lies in $`\ker H`$, so $`H_D D \oplus H_P G_{\text{sys}} D = 0`$ for all $`D \in \mathbb{F}^K`$. In characteristic 2 this gives $`H_D = H_P G_{\text{sys}}`$. Multiplying $`\mathrm{Syn} = G_{\text{sys}} E_D \oplus E_P`$ on the left by $`H_P`$ yields

```math
H_P \cdot \mathrm{Syn} = H_P G_{\text{sys}} E_D \oplus H_P E_P = H_D E_D \oplus H_P E_P = H \cdot \mathbf{E}_{\text{comb}}.
```

For an affine GRS parity-check matrix, evaluating row $`t`$ of $`H_P`$ yields $`S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \alpha_{K+r}^t \mathrm{Syn}[r]`$. ■

**Algorithmic Consequence:** Computing all $`R`$ GRS syndromes $`(S_0, \dots, S_{R-1})`$ never re-reads the $`K`$ data shards after generating $`\mathrm{Syn}`$; moreover, when $`\mathrm{Syn} \equiv 0`$ on an intact stripe ($`s = 0`$), the stripe is immediately certified valid in one pass.

### 5.3 Exact GRS Wire Descriptors Across All Engines ($`N = 2 \dots 2^{24}`$)

Every `CHEETAH_ENGINE_AUTO` engine—as well as explicit `DIRECT`, `GF256_LCH`, and `TOWER_LCH`—is an exact GRS code (or projective $`R = 2`$ extension thereof) over its native field. The Shard-EC orchestrator (`src/internal/shard_ec/shard_ec.cpp`) queries an immutable `ShardECWireDescriptor` directly from the resolved `IErasureCodec` (`src/internal/core/codec_api.hpp`), guaranteeing 100% consistency across all 6 CPU ISAs:

| Resolved Engine (`AUTO` / Explicit) | Evaluation Points $`\alpha_i`$ | Dual Weights $`v_i`$ | Systematic Generator $`G_{r, d}`$ |
| :--- | :--- | :--- | :--- |
| **`DIRECT` `GF(2^8)` / `GF(2^16)` (`R = 1`)** | RAID-5 ($`H = [1, \dots, 1]`$) | $`v_i = 1`$ | $`G_{0, d} = 1`$ |
| **`DIRECT` `GF(2^8)` (`R = 2`, RAID-6)** | $`\alpha_j = g^j`$ ($`g = \mathtt{0x03}`$), $`\alpha_K = 0`$, $`\alpha_{K+1} = \infty`$ | Projective $`H = \begin{pmatrix} 1 & \cdots & 1 & 1 & 0 \\ 1 & \cdots & g^{K-1} & 0 & 1 \end{pmatrix}`$ | $`G_{0, d} = 1`$, $`G_{1, d} = \mathtt{0x03}^d`$ |
| **`DIRECT` `GF(2^8)` (`R >= 3`) & `GF(2^16)` (`R >= 2`)** | $`\alpha_j = j`$ ($`j \lt K`$), $`\alpha_{K+r} = K + r`$ | $`v_j = \dfrac{K \oplus j}{B(j)}`$, $`v_{K+r} = \dfrac{K}{(K+r)\, B'(K+r)}`$ ($`B(z) = \prod_{u=0}^{R-1}(z \oplus (K+u))`$) | $`C'_{r, d} = \dfrac{(K+r)(K \oplus d)}{K((K+r) \oplus d)}`$ |
| **`Regime 1` (`GF(2^8)`), `PhiLCH16` (`GF(2^{16})`), `PhiLCH32` (`GF(2^{32})`)** | $`\alpha_i = \omega_{\text{coord}(i)}`$ (Cantor $`\gamma = 0`$; `0` sits at parity slot `0` in HR, data slot `0` in LR) | $`v_i = Z_{\text{punc}}(\alpha_i) := \prod_{u \in \mathcal{I}_{\text{punc}}} (\alpha_i \oplus \omega_u)`$ (**$`v_i \equiv 1`$** whenever $`\mathcal{I}_{\text{punc}} = \emptyset`$!) | Exact $`O(1)`$ / $`O(\log^2 T)`$ formulas below |


#### Exact $`O(1)`$ Spillover MiniLCH Identities & $`O(\log^2 T)`$ Dyadic-Coset Interval Products

In every Zero-`MidRateFull` LCH profile (`Regime 1`, `PhiLCH16`, `PhiLCH32` with parent domain $`N_{\text{par}} = 2^q`$, block size $`T = 2^t`$, and `eff_cap` $`2^{22}`$ vs $`2^{24}`$ preserved identically on `PhiLCH32`), let $`\mathcal{B} := \mathcal{I}_{\text{data}} \cup \mathcal{I}_{\text{short}}`$ denote the $`D_{\text{par}}`$ interpolation coordinates of the systematic message polynomial and $`A_{\mathcal{B}}(x) := \prod_{c \in \mathcal{B}}(x - \omega_c)`$. By Lagrange interpolation, every systematic generator entry is

```math
G_{r, d} = \frac{A_{\mathcal{B}}(\alpha_{K+r})}{A'_{\mathcal{B}}(\alpha_d) \, (\alpha_{K+r} \oplus \alpha_d)}.
```

Because Cheetah's normalized Cantor basis ($`\omega_0 = 0, \omega_1 = 1`$) yields additive subspace vanishing polynomials $`s_t(x) = \prod_{u=0}^{T-1}(x - \omega_u)`$ with unit linear term $`c_t = 1`$, we have $`s_t'(x) \equiv 1`$ identically (whereas an unnormalized subspace such as $`\{0, a\}`$ has constant derivative $`a`$). Consequently, $`A_{\mathcal{B}}(x)`$ collapses cleanly across all profiles:

**1. Zero-Spillover (HighRate & LowRate, all 3 fields — zero lookup tables):**
- In **HighRate Zero-Spillover**, $`A_{\mathcal{B}}(x) = s_q(x) / s_t(x)`$. At any Block-0 parity point $`\alpha_{K+r} \in V_t`$, L'Hôpital's rule gives the *value* $`A_{\mathcal{B}}(\alpha_{K+r}) = s_q'(\alpha_{K+r}) / s_t'(\alpha_{K+r}) = 1`$. At any bulk data root $`\alpha_d \notin V_t`$, differentiating $`A_{\mathcal{B}}(x) s_t(x) = s_q(x)`$ gives $`A'_{\mathcal{B}}(\alpha_d) s_t(\alpha_d) = s_q'(\alpha_d) = 1 \implies A'_{\mathcal{B}}(\alpha_d) = 1 / s_t(\alpha_d) = 1 / s_t(\omega_{bT})`$.
- Dually in **LowRate Zero-Spillover**, $`A_{\mathcal{B}}(x) = s_t(x)`$, giving $`A_{\mathcal{B}}(\alpha_{K+r}) = s_t(\omega_{bT})`$ and $`A'_{\mathcal{B}}(\alpha_d) = s_t'(\alpha_d) = 1`$.

Substituting into Lagrange's formula gives the exact closed-form generator entry (evaluated standalone by `g_entry` in $`t = \log_2 T`$ square-and-XOR steps for $`s_t(\omega_{bT})`$, or $`O(1)`$ per entry when hoisted per block):

```math
G_{r, d} = \frac{s_t(\omega_{b T})}{\alpha_{K+r} \oplus \alpha_d}, \qquad b = \begin{cases} \lfloor \text{coord}(d) / T \rfloor & \text{(HighRate)}, \\ \lfloor \text{coord}(K+r) / T \rfloor & \text{(LowRate)}. \end{cases}
```

**2. HighRate Spillover ($`Q_d(x) := \prod_{u=R}^{T-1}(x - \omega_u)`$, $`d_{\text{gap}} = T - R`$):** In Block 0, the parity coordinates $`[0, R)`$ and spillover data coordinates $`[R, T)`$ partition the entire $`T`$-element subspace $`V_t`$:

```math
\Lambda_{\text{mini}}(x) \cdot Q_d(x) = s_t(x), \qquad \Lambda_{\text{mini}}(x) := \prod_{r=0}^{R-1}(x - \omega_r).
```

Differentiating both sides using $`s_t'(x) \equiv 1`$ gives $`\Lambda'_{\text{mini}}(x) Q_d(x) \oplus \Lambda_{\text{mini}}(x) Q'_d(x) \equiv 1`$. Evaluating at $`x = \omega_r`$ (where $`\Lambda_{\text{mini}}(\omega_r) = 0`$) and at $`x = \omega_{R+j}`$ (where $`Q_d(\omega_{R+j}) = 0`$) directly reuses the plan's precomputed MiniLCH erasure tables in **$`O(1)`$ time with zero extra RAM** whenever `use_minilch` is enabled with populated tables (falling back to the dyadic-coset evaluator below when Static `Cauchy` is active):

```math
Q_d(\omega_r) = \frac{1}{\Lambda'_{\text{mini}}(\omega_r)} \equiv \texttt{spill\_mini\_inv\_lam\_d}[r], \qquad \frac{1}{Q'_d(\omega_{R+j})} = \Lambda_{\text{mini}}(\omega_{R+j}) \equiv \texttt{spill\_mini\_lam\_surv}[j].
```

Dually, in **LowRate Spillover** ($`Q_d(x) := \prod_{u=K}^{T-1}(x - \omega_u)`$ over spillover parities), $`Q_d(\omega_d) \equiv \texttt{spill\_mini\_lam\_surv}[d]`$ and $`1 / Q'_d(\omega_{K+j}) \equiv \texttt{spill\_mini\_inv\_lam\_d}[j]`$ whenever `use_minilch` tables are populated.

**3. $`O(\log^2 T)`$ Dyadic-Coset Interval Products:** Whenever $`Q_d(\alpha)`$ (for bulk data targets $`d`$) or the punctured dual weight $`Z_{\text{punc}}(\alpha) = \prod_{u \in \mathcal{I}_{\text{punc}}}(\alpha \oplus \omega_u)`$ must be evaluated outside Block 0, any non-empty contiguous coordinate interval $`[L, U) \subseteq [0, 2^q)`$ decomposes greedily into at most $`\max(1,\, 2 \log_2(U - L)) \le 48`$ aligned power-of-two cosets $`[c_i, c_i + 2^{k_i})`$ (each aligned to $`2^{k_i}`$). On every such coset, the additive subspace polynomial satisfies $`\prod_{u = c_i}^{c_i + 2^{k_i} - 1}(\alpha \oplus \omega_u) = s_{k_i}(\alpha \oplus \omega_{c_i})`$, so

```math
\prod_{u=L}^{U-1}(\alpha \oplus \omega_u) = \prod_{i} s_{k_i}(\alpha \oplus \omega_{c_i})
```

evaluates in **$`O(\log^2 N)`$ field operations** (at most `48` cosets and $`\le 506`$ squaring steps on $`N \le 2^{24}`$) using zero dense tables! When $`\mathcal{I}_{\text{punc}} \neq \emptyset`$, the parity weights $`v_{K+r}`$ are computed lazily on demand and cached inside Overlay 2 across solver calls (for `GF(2^{16})`, cached when $`R \le 32{,}768`$), costing **zero plan RAM and zero setup work on clean stripes**.

### 5.4 $`O(M \log M \log\log M)`$ Zero-Multiply Cantor-to-Monomial Syndrome Extraction

For $`R \gt 32`$ on any LCH engine (`Regime 1`, `PhiLCH16`, `PhiLCH32`), computing $`S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \alpha_{K+r}^t y_r`$ directly via Horner evaluation would cost $`O(R^2)`$ multiplies (trillions of ops at $`R = 2^{23}`$). Instead, Cheetah extracts all $`R`$ monomial syndromes in **$`O(M \log M)`$ field multiplies plus $`O(M \log M \log\log M)`$ pure XORs**, where $`M = 2^m`$ is $`T`$ (HighRate) or $`N_{\text{par}}`$ (LowRate):

**Step 1 — Cantor LCH `IFFT` of Length $`M`$:** Place $`w_r := v_{K+r} y_r`$ at index $`\text{coord}(K + r)`$ (zeros elsewhere) and apply an in-place $`M`$-point Cantor `IFFT` to obtain the unique novel-basis polynomial $`U(X) = \sum_{k=0}^{M-1} \hat{u}_k \bar{X}_k`$ interpolating $`U(\omega_c) = w_c`$ on $`V_m`$. Stages with half-block size $`\ge 64\text{ B}`$ execute through Cheetah's 5-ISA vector scalers (`scale_gf8`, `scale_gf16`, `scale_gf32_interleaved`) in parallel across the thread pool.

**Step 2 — Zero-Multiply Pure-XOR `cantor_to_monomial` (`c2m_blocked_inplace`) with 2-Span Contiguous SIMD Decomposition:** Because every Cantor basis polynomial $`\bar{X}_k`$ is a monic $`\mathbb{F}_2`$-linear combination of monomials, converting $`U(X)`$ from the novel basis $`\{\bar{X}_k\}`$ to standard monomial coefficients $`u_0, \dots, u_{M-1}`$ (and its inverse `monomial_to_cantor`) requires **zero field multiplications**—only XORs! Splitting $`m`$ at the largest power of two $`L = 2^{\lfloor \log_2(m - 1) \rfloor} \lt m`$ (with $`D = 2^L`$) yields the exact per-element XOR recurrence

```math
a(m) = a(L) + a(m - L) + \frac{m - L}{2}, \qquad a(1) = 0,
```

which evaluates to $`a(m) = \frac{1}{4} m \log_2 m`$ whenever $`m`$ is a power of two (total **$`O(M \log M \log\log M)`$ pure XORs**; e.g., $`201{,}326{,}592`$ XORs at $`M = 2^{23}`$).

At every recursion level of width $`2 \cdot \text{half}`$ with $`D = 2^L \ge 2`$, define $`q := \text{half} / D`$ and $`\text{shift} := \text{half} - q`$. Because $`D \ge 2 \implies \text{shift} \ge q`$, each of the two ordered Taylor shift XOR calls (`m2c_blocked_inplace` / `c2m_blocked_inplace`) operates on mutually disjoint contiguous source and destination spans (with the second expansion call reading values updated by the first):

```math
[\text{half}, \; \text{half} + q) \cap [\text{half} + \text{shift}, \; 2\cdot\text{half}) = \emptyset, \qquad [q, \; \text{half}) \cap [\text{half}, \; \text{half} + \text{shift}) = \emptyset.
```

Every Taylor expand/unexpand stage therefore executes as two ordered contiguous XOR sweeps (dispatched to vector `kt->mem_xor` on aligned spans—endian-independent, zero scatter/gather!), and each $`D`$-strided recursive sub-problem operates directly on contiguous $`D \cdot \text{sym\_bytes}`$-byte super-blocks dispatched across the thread pool above the parallel size gate.

**Step 3 — Reverse-Order $`s_m(X)`$ Laurent Division ($`0`$ Multiplies!):** By the partial-fraction expansion of $`U(X) / s_m(X)`$ over $`V_m`$ (using $`s_m'(\omega_c) \equiv 1`$):

```math
\frac{U(X)}{s_m(X)} = \sum_{c=0}^{M-1} \frac{U(\omega_c)}{X - \omega_c} = \sum_{t=0}^{\infty} \left(\bigoplus_{c=0}^{M-1} U(\omega_c) \, \omega_c^t\right) X^{-1 - t} = \sum_{t=0}^{\infty} S_t \, X^{-1 - t}.
```

Multiplying through by the additive polynomial $`s_m(X) = X^M \oplus \bigoplus_{0 \le j \lt m, \, \sigma_{m, j} = 1} X^{2^j}`$ (whose nonzero coefficients $`\sigma_{m, j}`$ are strictly in $`\{0, 1\}`$!) and equating coefficients of $`X^{M - 1 - t}`$ gives the **exact reverse-order recurrence** reading reversed monomial coefficients from `syn_slot0` into a separate `out_S` syndrome buffer:

```math
S_t = u_{M - 1 - t} \;\oplus\; \bigoplus_{\substack{0 \le j \lt m \\ \sigma_{m, j} = 1 \\ t \ge M - 2^j}} S_{t - (M - 2^j)} \qquad (t = 0, \dots, R - 1),
```

requiring **zero field multiplications**—and **zero XORs** for all $`t \lt M - 1`$ whenever $`m \in \{1, 2, 4, 8, 16\}`$ (since $`s_m(X) = X^{2^m} + X`$ has no intermediate terms)!

---

## 6. Native-Packet Projection, Adaptive Key-Equation Solvers & 2-Phase Syndrome-Domain Repair

### 6.1 Packet-Aware Wire Tiling, Native-Packet Projection & Adversarial Immunity

#### Packet-Aware Wire Tiling Contract

Cheetah stores symbols in SIMD-aligned native wire packets of width $`P_{\text{pkt}}`$:

- **`GF(2^8)`** (`DirectGF8`, `Regime 1`): $`P_{\text{pkt}} = 64\text{ B}`$ ($`64`$ contiguous symbols per packet).
- **`GF(2^{16})`** (`DirectGF16`, `PhiLCH16` planar `[32B lo | 32B hi]`): $`P_{\text{pkt}} = 64\text{ B}`$ ($`32`$ symbols per packet).
- **`GF(2^{32})`** (`PhiLCH32`): $`P_{\text{pkt}} = 128\text{ B}`$ planar (`[32B b0 | 32B b1 | 32B b2 | 32B b3]`, $`32`$ symbols per packet), with a $`64\text{ B}`$ quarter-lane tail (`[16B b0 | 16B b1 | 16B b2 | 16B b3]`, $`16`$ symbols) permitted **strictly** on the final slice $`[S - 64, S)`$ when $`S \bmod 128 = 64`$.

`TilePartition` enforces three invariants on every scheduled `(abs_off, slice_bytes)` over a stripe of size $`S`$: (1) $`\text{abs\_off} \equiv 0 \pmod{P_{\text{pkt}}}`$, (2) every non-terminal slice has $`\text{slice\_bytes} \equiv 0 \pmod{P_{\text{pkt}}}`$, and (3) only the terminal slice ($`\text{abs\_off} + \text{slice\_bytes} = S`$) may have $`\text{slice\_bytes} \bmod 128 = 64`$ on 32-bit engines (`encode_slice_zero_null` consumes these pre-validated slices directly without taking a separate `total_shard_bytes` parameter). In Mode 1, `exec_tile = min(S, b_slice_min)` is **never** floored down when $`S \lt b_{\text{slice\_min}}`$, ensuring small 32-bit tail stripes ($`S \in \{64, 192, \dots, 4032\}`$) remain one legal terminal slice $`[0, S)`$ with `num_exec_tiles = 1`.

#### Native-Packet SplitMix64 Projection (Acceleration Heuristic)

Because every symbol lane $`\ell`$ across an $`S`$-byte stripe has its unknown corrupted shard indices contained inside the same stripe-wide union $`\mathcal{E}_{\text{true}} \subseteq [0, N) \setminus \mathcal{S}_{\text{er}}`$, solving $`S / \text{sym\_bytes}`$ independent key equations would be wasteful. Instead, Cheetah compresses the $`R \times B_{\text{tile}}`$ syndrome tile into $`P_0`$ scalar columns ($`P_0 = 4`$ in $`\mathbb{F}_{2^8}`$, $`P_0 = 2`$ in $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$) directly in native wire-packet order (`kProjSalt = 0x5EED1234`):

```math
y^{(p)}_r = \bigoplus_{c} \mu(c, p) \bigoplus_{\ell=0}^{L_c - 1} \lambda(\ell, p) \, \mathrm{Syn}[r, c, \ell] \qquad (0 \le p \lt P_0, \; 0 \le r \lt R),
```

where per-lane weights $`\lambda(\ell, p) \in \mathbb{F}^*`$ and aperiodic per-packet weights $`\mu(c, p) \in \mathbb{F}^*`$ (seeded from absolute packet index $`c`$, defeating fixed-period traps such as period-255 flips in $`\mathbb{F}_{2^8}`$) are generated via SplitMix64 (mapping `0 -> 1`). Weight buffers are filled in SIMD via `scale_gf{8,16,32}` on pre-packed $`\lambda`$-packets; on GFNI hosts, `project_dot_gf32_col_128_gfni` uses 9 byte-plane YMM accumulators folding $`\alpha`$ and $`\beta`$ once in the scalar epilogue (`9` vs `12` `vgf2p8mulb`, 0 spills). On $`\mathbb{F}_{2^{16}}`$ / $`\mathbb{F}_{2^{32}}`$, whenever projection runs on a dirty tile, both projection columns $`p = 0, 1`$ are computed eagerly together, while the **second solve ($`p = 1`$)** is deferred lazily—running before Verify-Only if $`s = 0`$ and $`p = 0`$ found zero errors, or after Verify-Only if a nonzero residual remains! (In Mode 2, later dirty tiles verify against the already-discovered global support first and skip projection completely whenever that support already clears the tile.)

> **Honest Correctness Basis:** SplitMix64 projection is strictly a **fast, deterministic, reproducible acceleration heuristic**. Cheetah makes no cryptographic or uniform random-oracle claim for projection alone; **100% deterministic correctness** comes exclusively from Theorem 6.1 below.

#### Theorem 6.1 — Zero-Silent-Miscorrection Inside Radius & Seed-Aware Adversarial Immunity

**Theorem 6.1.** *Let $`\mathbf{E}_{\text{comb}} = (\mathbf{E}_D, \mathbf{E}_P)`$ be the true combined error-plus-erasure mask (Section 5.2), whose surviving-slot unknown-corruption support on lane $`\ell`$ is $`\mathcal{E}_{\text{unk}}(\ell) := \mathrm{supp}(\mathbf{E}_{\text{comb}}[:, \ell]) \setminus \mathcal{S}_{\text{er}} \subseteq \mathcal{E}_{\text{true}}`$ ($`|\mathcal{E}_{\text{true}}| = e_{\text{true}}`$). Suppose candidate error support $`\hat{\mathcal{E}} \subseteq [0, N) \setminus \mathcal{S}_{\text{er}}`$ with $`|\hat{\mathcal{E}}| \le e_{\max} = \lfloor(R - s)/2\rfloor`$ is tested across all $`R \times S`$ bytes by the Verify-Only residual scan (Section 6.4), producing candidate combined masks $`\hat{\mathbf{E}}`$ with $`\mathrm{supp}(\hat{\mathbf{E}}) \subseteq \hat{\mathcal{E}} \cup \mathcal{S}_{\text{er}}`$ and full-stripe residual $`\mathrm{Res} := G_{\text{sys}} \hat{\mathbf{E}}_D \oplus \hat{\mathbf{E}}_P \oplus \mathrm{Syn}`$.*
1. **Zero Residual Inside Radius ($`2 e_{\text{true}} + s \le R`$):** *If $`\mathrm{Res} \equiv 0`$, then $`\hat{\mathbf{E}} \equiv \mathbf{E}_{\text{comb}}`$ bit-for-bit across all $`S`$ bytes (recovering both unknown corruptions and known erasures identically) with probability 1.*
2. **Nonzero Residual & Guaranteed Convergence ($`2 e_{\text{true}} + s \le R`$):** *Every linear projection column $`y^{(p)}`$ of an in-radius stripe has surviving-slot unknown-corruption support contained in $`\mathcal{E}_{\text{true}}`$ (of weight $`\le e_{\text{true}} \le e_{\max}`$), so solving the initial projection columns produces $`\hat{\mathcal{E}}_0 \subseteq \mathcal{E}_{\text{true}}`$. Whenever $`\mathrm{Res} \not\equiv 0`$ (e.g., because a seed-aware adversary crafted corruptions lying in the exact nullspace of all $`P_0`$ projections), extracting the exact single-lane column $`\mathrm{Syn}[:, \ell^*]`$ at the deterministic minimum nonzero lane $`\ell^* = \min\{\ell : \exists r,\; \mathrm{Res}[r, \ell] \neq 0\}`$ recovers $`\mathcal{E}_{\text{unk}}(\ell^*) \subseteq \mathcal{E}_{\text{true}}`$ containing at least one new index $`i^* \in \mathcal{E}_{\text{true}} \setminus \hat{\mathcal{E}}`$. Unioning it preserves $`\hat{\mathcal{E}} \subseteq \mathcal{E}_{\text{true}}`$ and strictly enlarges $`|\hat{\mathcal{E}}|`$, converging in at most $`e_{\text{true}} - |\hat{\mathcal{E}}_0|`$ fallback iterations. (Outside radius, any candidate exceeding $`e_{\max}`$ or failing validation aborts atomically with `CHEETAH_UNCORRECTABLE`.)*

*Proof.*
1. For every symbol lane $`\ell`$, $`\mathrm{Res}[:, \ell] = 0`$ implies $`G_{\text{sys}}(\mathbf{E}_{\text{comb}, D}[:, \ell] \oplus \hat{\mathbf{E}}_D[:, \ell]) = \mathbf{E}_{\text{comb}, P}[:, \ell] \oplus \hat{\mathbf{E}}_P[:, \ell]`$, so $`\mathbf{E}_{\text{comb}}[:, \ell] \oplus \hat{\mathbf{E}}[:, \ell]`$ is a valid codeword. Its support is contained in $`\mathcal{E}_{\text{true}} \cup \hat{\mathcal{E}} \cup \mathcal{S}_{\text{er}}`$, whose cardinality is at most $`e_{\text{true}} + e_{\max} + s \le R \lt d_{\min} = R + 1`$. Because the only codeword of weight $`\le R`$ is the zero codeword, $`\hat{\mathbf{E}}[:, \ell] = \mathbf{E}_{\text{comb}}[:, \ell]`$ identically for every lane $`\ell`$.
2. By Theorem 5.1, solving any linear combination of syndrome lanes (including $`y^{(p)}`$ or a single exact lane $`\mathrm{Syn}[:, \ell^*]`$) whose surviving-slot unknown-corruption support lies in $`\mathcal{E}_{\text{true}}`$ ($`2|\mathcal{E}_{\text{true}}| + s \le R`$) uniquely recovers that column's exact surviving-slot unknown-corruption support—a subset of $`\mathcal{E}_{\text{true}}`$. Hence $`\hat{\mathcal{E}}_0 \subseteq \mathcal{E}_{\text{true}}`$ initially and $`\hat{\mathcal{E}} \subseteq \mathcal{E}_{\text{true}}`$ inductively across retries. If $`\mathrm{Res}[:, \ell^*] \neq 0`$, then $`\mathcal{E}_{\text{unk}}(\ell^*)`$ MUST contain at least one index $`i^* \in \mathcal{E}_{\text{true}} \setminus \hat{\mathcal{E}}`$ (otherwise $`\mathrm{supp}(\mathbf{E}_{\text{comb}}[:, \ell^*]) \subseteq \hat{\mathcal{E}} \cup \mathcal{S}_{\text{er}}`$, so the unique in-radius solution on support $`\hat{\mathcal{E}} \cup \mathcal{S}_{\text{er}}`$ would match $`\mathbf{E}_{\text{comb}}[:, \ell^*]`$ and yield $`\mathrm{Res}[:, \ell^*] = 0`$). Solving $`\mathrm{Syn}[:, \ell^*]`$ directly (zero projection cancellation!) recovers $`\mathcal{E}_{\text{unk}}(\ell^*) \ni i^*`$, strictly increasing $`|\hat{\mathcal{E}}|`$ by at least 1 while remaining inside $`\mathcal{E}_{\text{true}}`$, so termination occurs in at most $`e_{\text{true}} - |\hat{\mathcal{E}}_0|`$ iterations. ■

To guarantee **`1T == 64T` determinism** even on shards exceeding $`4\text{ GiB}`$, Verify-Only tracks the minimum failing lane inside each tile ($`B_{\text{tile}} \le 64\text{ MiB} \implies \text{local\_lane} \lt 2^{26} \lt 2^{32}`$) via a 4-step atomic minimum-key protocol:
1. Initialize `std::atomic<uint64_t> tile_min_key{UINT64_MAX}`.
2. Each worker packs `local_key = (uint64_t(local_lane) << 32) | uint32_t(r)` and runs a relaxed-load / release-CAS atomic min-update loop.
3. Join / synchronize all workers at the tile boundary.
4. Load `best = tile_min_key.load(acquire)` and reconstruct the full 64-bit global lane `abs_lane = tile_base_lane + size_t(best >> 32)`.

### 6.2 Unified Shifted Forney Key Equation & Adaptive Multi-Tier Solver Cascade

Given a projected (or exact fallback) syndrome column $`S(z) = \sum_{t=0}^{R-1} S_t z^t`$ and known erasure indices $`\mathcal{S}_{\text{er}}`$ ($`|\mathcal{S}_{\text{er}}| = s`$) on any affine GRS engine (all non-Tier-0 shapes), Cheetah handles whichever slot $`i_0`$ carries evaluation point $`\alpha_{i_0} = 0`$ (slot `K` in HighRate LCH; slot `0` in LowRate LCH and `DIRECT` Cauchy) uniformly with zero special cases via the **shifted Forney key equation** ([Forney, 1965](#ref-forney1965)):

**1. Unit-Constant Balanced Binary Product Tree for $`\Gamma(z)`$ & Strided $`y = x^2`$ Polynomial Multiplication (`v2.0.0`):** Every factor and intermediate product in $`\Gamma(z) := \prod_{j \in \mathcal{S}_{\text{er}},\, \alpha_j \neq 0}(1 \oplus \alpha_j z)`$ has guaranteed constant term $`1`$. Writing each pair as $`(1 + z A(z))(1 + z B(z)) = 1 + z(A(z) \oplus B(z)) \oplus z^2 A(z) B(z)`$ (`build_gamma_product_tree`, using LCH-FFT when $`R \gt 256 \land s \gt 32`$ and schoolbook for small operands) strips the leading $`1`$ before multiplying across the $`O(s \log^2 s)`$ product tree. Separately, whenever an FFT polynomial product exceeds single-transform capacity (`cap < full_len <= 2 * cap`) and 5 temporary FFT slots are available (`poly_mul_lch` in `shard_ec.cpp:1685–1755`), Cheetah splits both operands into even and odd coefficients $`a(x) = a_0(x^2) + x a_1(x^2)`$, $`b(x) = b_0(x^2) + x b_1(x^2)`$ (setting $`y = x^2`$, [Chen et al., 2026](#ref-chen2026)) and evaluates $`c_{\text{even}}(y) = a_0 b_0 \oplus y \cdot a_1 b_1`$ and $`c_{\text{odd}}(y) = a_0 b_1 \oplus a_1 b_0`$ ($\deg_y \lt \text{cap}$) using **4 forward + 2 inverse** size-`cap` LCH transforms (versus 10 in $`2 \times 2`$ blocked chunk-pair products).

**2. Shifted Modified Syndrome $`T(z)`$:** Compute $`\Xi(z) := \Gamma(z) S(z) \bmod z^R`$ and discard the lowest $`s`$ coefficients to form

```math
T(z) := \sum_{t=0}^{R' - 1} \Xi_{s + t} \, z^t, \qquad R' := R - s.
```

Then the unknown error locator $`\Lambda(z) = \prod_{i \in \mathcal{E},\, \alpha_i \neq 0}(1 \oplus \alpha_i z)`$ satisfies the standard key equation $`\Lambda(z) T(z) \equiv \Omega_T(z) \pmod{z^{R'}}`$ with $`\deg \Omega_T \lt L := \max(\deg \Lambda, \deg \Omega_T + 1) \le e_{\max} = \lfloor R'/2 \rfloor`$. Forming the monic forward locator

```math
\tilde{\Lambda}(X) := X^L \, \Lambda(1 / X)
```

automatically carries $`X = 0`$ as a simple root whenever the zero-point slot $`i_0`$ ($`\alpha_{i_0} = 0`$) lies in $`\mathcal{E}`$ (since $`\deg \Lambda = L - 1`$), unifying $`i_0 \in \mathcal{S}_{\text{er}}`$, $`i_0 \in \mathcal{E}`$, and $`i_0 \notin \mathcal{S}_{\text{er}} \cup \mathcal{E}`$!

Cheetah solves $`(T_0, \dots, T_{R'-1}) \mapsto (L, \tilde{\Lambda})`$ through a **4-Tier Solver Cascade** (`shard_ec.cpp`), gated upfront on $`e_{\max} \gt 0`$ (so $`s = R - 1`$ skips 100% of projection and key-equation solving while Verify-Only checks the remaining parity equation):

**Tier 0 — Engine-Specific $`R = 1, 2`$ Fastpaths:**
- `R = 1` (RAID-5): $`s = 0`$ with mismatch immediately returns `CHEETAH_UNCORRECTABLE`; $`s = 1`$ performs pure XOR recovery.
- `R = 2, s = 0` (RAID-6): $`O(1)`$ discrete-log ratio $`d = \log_{\mathtt{0x03}}(\mathrm{Syn}[1] / \mathrm{Syn}[0])`$ (or parity-only if one row is zero), certified across all $`S`$ bytes.
- `R = 2, s = 0` (`Direct GF(2^{16})`): $`O(1)`$ Möbius inversion of $`C'_{1, d} / C'_{0, d} = \frac{(K + 1)(K \oplus d)}{K((K + 1) \oplus d)}`$ directly yields $`d`$, certified across all $`S`$ bytes.

**Tier 1 — Closed-Form $`e \le 2`$ ($`O(1)`$ Candidate Coefficients + $`\Theta(R')`$ Recurrence Verification, $`R' \ge 2`$):**

*Case $`e = 1`$:* $`T_0 \neq 0, T_{1 \dots R'-1} = 0 \implies \tilde{\Lambda}(X) = X`$; or $`T_0, T_1 \neq 0`$ with $`T_t = (T_1 / T_0) T_{t-1}`$ for all $`t \in [2, R') \implies \tilde{\Lambda}(X) = X \oplus (T_1 / T_0)`$.

*Case $`e = 2`$ ($`R' \ge 4`$):* Single unified Hankel determinant $`\Delta_2 := T_0 T_2 \oplus T_1^2 \neq 0`$ gives

```math
\Lambda_1 = \frac{T_0 T_3 \oplus T_1 T_2}{\Delta_2}, \qquad \Lambda_2 = \frac{T_1 T_3 \oplus T_2^2}{\Delta_2},
```

verified in $`\Theta(R')`$ across all $`t \in [2, R')`$—uniformly covering both the $`\alpha_i = 0`$ slot AND identical-error-value cancellation $`A = B \implies T_0 = 0`$ (where $`\Delta_2 = T_1^2 \neq 0`$)!

**Tier 1.5 — Incremental Adaptive Prefix Berlekamp–Massey (`64 -> 256 -> 1024`) + Zero-Padded Overlap-Save Additive Cantor FFT Tail Check (`v2.0.0`):**
- Instead of running a fixed 1,024-step BM loop upfront, `adaptive_prefix_berlekamp_massey` (`shard_ec.cpp:2412–2454`) runs resumable `PolyArena`-backed scalar Berlekamp–Massey ([Berlekamp, 1968](#ref-berlekamp1968); [Massey, 1969](#ref-massey1969)) through **`4×` checkpoints $`P \in \{64, 256, 1024\}`$** (each capped at $`R'`$). At each intermediate checkpoint ($`P \lt R'`$), if $`0 \lt 2L \lt P`$ (exiting early for $`e \le 31, 127, 511`$ respectively) and $`L \le \lfloor R'/2 \rfloor`$, Cheetah verifies the remaining tail $`T[P \dots R' - 1]`$; on any mismatch, BM resumes incrementally from `i_cur` to the next checkpoint. When $`P = R'`$, $`0 \lt L \le \lfloor R'/2 \rfloor`$ (permitting $`2L = R'`$) solves directly without a separate tail check.
- **Tail Verification (`verify_key_eq_tail`, `shard_ec.cpp:2311–2407`):** Verifies $`[z^t]\big(C(z) \cdot T(z)\big) \equiv 0`$ across all $`t \in [P, R')`$ with $`\text{lag} := \max(L, \deg(C))`$, $`\text{tail\_fmas} := \deg(C) \cdot (R' - P)`$, and $`\text{blk\_sz} := \min(\text{max\_cap},\; \mathrm{next\_pow2}(\max(64, 4 \cdot \text{lag})))`$:
  - Takes the zero-memory scalar recurrence scan whenever the field is $`\mathbb{F}_{2^8}`$ (`f.bits == 8`, always scalar), or $`\text{tail\_fmas} \le 131{,}072`$ on $`\mathbb{F}_{2^{16}} / \mathbb{F}_{2^{32}}`$, or $`\text{blk\_sz} \le \text{lag} + \deg(C)`$ (insufficient FFT capacity).
  - Otherwise, runs **zero-padded overlap-save additive Cantor FFT** verification with segment capacity $`\text{seg\_cap} = \text{blk\_sz} - \deg(C)`$ and step $`\text{seg\_cap} - \text{lag}`$: chunk-parallel workers verify disjoint chunks in stack-local `es_local[8192]` buffers (with `fft.buf[0]` holding the transformed $`C`$) whenever a multi-threaded pool is active (`pool && pool->num_threads() > 1`), $`\text{blk\_sz} \cdot \text{sb} \le 8192\text{ B}`$, and there are $`\ge 4`$ chunks (`shard_ec.cpp:2383–2400`), while single-threaded calls and larger `blk_sz` run strictly in `fft.buf[0..1]` (with internal FFT parallelism when threaded).
  - *Why strict zero-padding is essential for additive Cantor FFT:* Unlike cyclic multiplicative FFTs (which reduce modulo $`X^{\text{blk\_sz}} - 1`$, confining wraparound strictly to indices $`[0, \text{lag})`$ ), an additive Cantor FFT of length $`\text{blk\_sz}`$ computes the polynomial product modulo $`s_m(X) = X^{\text{blk\_sz}} \oplus \bigoplus \sigma_{m,j} X^{2^j}`$, whose intermediate powers $`X^{2^j}`$ can fold wraparound terms into $`[\text{lag}, \text{seg\_cap})`$ if $`\deg(\text{seg}) + \deg(C) \ge \text{blk\_sz}`$. Choosing $`\text{seg\_cap} = \text{blk\_sz} - \deg(C)`$ guarantees $`\deg(\text{seg}) + \deg(C) \le \text{blk\_sz} - 1`$ (**zero modular wraparound!**).
- By Massey's LFSR uniqueness theorem, zero tail discrepancy across $`[P, R')`$ certifies that $`(L, C)`$ is exact—costing $`O(\deg(C)(R' - P))`$ on the scalar tail path or $`O(R' \log L)`$ field multiplies plus $`O(R' \log L \log\log L)`$ basis-conversion XORs on the FFT tail path. (For $`R' \le 1024`$, scalar BM solves all $`e \le \lfloor R'/2 \rfloor`$ directly.)

**Tier 1.75 — Adaptive Prefix-Half-GCD (`4096 -> 16384 -> ...`, $`R' \ge 12{,}288`$, `v2.0.0`):**
- When `use_fft` is active and Tier 1.5 does not terminate (`shard_ec.cpp:3228–3247`), Cheetah probes Half-GCD on **`4×` geometrically growing prefixes $`P \in \{4096, 16384, 65536, \dots\}`$ while $`P \le \lfloor R'/3 \rfloor`$** (hence eligible whenever $`R' \ge 12{,}288`$). If $`0 \lt 2L \lt P`$, $`L \le \lfloor R'/2 \rfloor`$, and `verify_key_eq_tail` passes on $`[P, R')`$, medium-large error counts ($`512 \le e \ll R'/2`$) finish in $`O(e \log^2 e + R' \log e)`$ rather than $`O(R' \log^2 R')`$; otherwise execution escalates cleanly to full Tier 2 Half-GCD.

**Tier 2 — Explicit-Stack Iterative Half-GCD ($`R' \gt 1024`$):**

*Explicit-Stack Architecture:* Implements iterative Half-GCD ([von zur Gathen & Gerhard, 2013](#ref-vzgg2013), Alg. 11.4) over an explicit fixed-capacity stack (`kMaxHgcdFrames = 24` slots covering the $`\le \lceil \log_2(2^{24}/64) \rceil + 1 = 19`$ maximum active depth; zero recursion, zero heap allocations) with a degree-64 Euclidean leaf (`kHgcdLeafDeg = 64`).

*Characteristic-2 Frobenius Newton-Reciprocal Division:* Fast polynomial division doubles the reciprocal via

```math
g_{2k}(x) = \big(\mathrm{rev}(b) \bmod x^{2k}\big) \cdot g_k(x)^2 \bmod x^{2k},
```

requiring only **one** polynomial multiplication per doubling step (since squaring $`g_k(x)^2 = \sum g_{k,i}^2 x^{2i}`$ is $`O(k)`$ in characteristic 2!), followed by the half-width remainder $`a_{0 \dots \deg b - 1} \oplus (q \cdot b)_{0 \dots \deg b - 1}`$.

*Complexity & Workspace:* Single-transform LCH polynomial multiplication ($`\text{full\_len} \le \text{cap}`$) runs strictly in-place in 2 buffers (`fft.buf[0..1]`), the `cap < full_len <= 2 * cap` strided $`y = x^2`$ path acquires 5 temporary slots (`TempFftSlots`), and products exceeding `2 * cap` fall back to chunk-pair blocking—yielding total Tier-2 complexity **$`O(R' \log^2 R')`$ field multiplies + $`O(R' \log^2 R' \log\log R')`$ pure XORs** inside the fixed Overlay-2 workspace budget (`max(2, p0) * align64(M_syn * sb) + 20 * align64(R * sb) + 5 * align64(fft_sz * sb)`).

### 6.3 Tiered Deterministic `noexcept` Root Finders

Once $`\tilde{\Lambda}(X)`$ of degree $`L \le e_{\max}`$ is found, Cheetah extracts all $`L`$ roots deterministically with zero heap allocations and zero exceptions:

**1. $`L = 1`$:** $`O(1)`$ direct inverse map `slot_of_alpha(r_1)` via 3-LUT Cantor inverse (`cb8_inv`, rejecting `(r_1 >> 24) != 0` in `PhiLCH32`).

**2. $`L = 2`$:** $`O(1)`$ recursive Artin–Schreier quadratic solver for $`X^2 + b X + c = 0`$ ($`X = b t`$, $`t^2 + t = c / b^2 =: \tau`$). Solving $`t^2 + t = \tau`$ in $`\mathbb{F}_{2^{2k}} = \mathbb{F}_{2^k}[u]/(u^2 + u + \gamma)`$ decomposes cleanly into two half-width solves:

```math
t_1^2 + t_1 = \tau_1, \qquad t_0^2 + t_0 = \tau_0 \oplus \gamma t_1^2 \quad (\text{flip } t_1 \leftarrow t_1 \oplus 1 \text{ if } \mathrm{Tr}(\tau_0 \oplus \gamma t_1^2) = 1),
```

requiring 1, 2, or 4 `GF(2^8)` 256-byte LUT lookups over $`\mathbb{F}_{2^8}`$, $`\mathbb{F}_{2^{16}}`$, or $`\mathbb{F}_{2^{32}}`$.

**3. $`L \ge 3`$:**
- **Small $`N \le 256`$:** Direct Horner Chien evaluation across surviving points.
- **Small/Medium $`L \le 64`$ at Large $`N`$ — 100% Deterministic `noexcept` Cantor–Zassenhaus ([Cantor & Zassenhaus, 1981](#ref-cz1981)):** Uses $`O(d)`$ characteristic-2 Frobenius squaring to run the exact splitting + square-free test $`p(X) \mid (X^{2^b} + X)`$ and compute trace polynomials $`\mathrm{Tr}(c X) \bmod f(X)`$. Runs up to 32 deterministic SplitMix64 trials, followed by a **provably terminating basis escape** over $`c = 2^0, 2^1, \dots, 2^{b-1}`$: because the binary trace pairing $`(c, \delta) \mapsto \mathrm{Tr}_{\mathbb{F}_{2^b}/\mathbb{F}_2}(c \delta)`$ is non-degenerate, for any two distinct roots $`\alpha \neq \beta`$ at least one basis vector $`c = 2^k`$ satisfies $`\mathrm{Tr}(c \alpha) \neq \mathrm{Tr}(c \beta)`$ and is mathematically guaranteed to split $`f`$ in $`\le b`$ trials.
- **Large $`L \gt 64`$ — Parallel Input-Pruned LCH-FFT:** Evaluates $`\tilde{\Lambda}(X)`$ in parallel across $`q = \text{next\_pow2}(L + 1)`$-sized cosets of the parent domain $`V_{\log_2 N_{\text{par}}}`$ in $`O(N_{\text{par}} \log L)`$ field multiplies (plus $`O(L \log L \log\log L)`$ basis-conversion XORs). For forced `DirectGF16` (where user slots are integers $`[0, N)`$ while Cantor maps high bytes via `cb8_fwd`), evaluation starts from the full `65,536`-element field domain $`V_{16}`$ and prunes cosets by testing exact `cb8_fwd[hb] <= ((N - 1) >> 8)` across every high byte `hb` in the coset—skipping empty cosets (up to $`128\times`$ fewer FFTs) without missing non-contiguous high-byte slots for $`N \gt 512`$.

**4. Strict Validation:** Every root must map to a distinct surviving user index in $`[0, N) \setminus \mathcal{S}_{\text{er}}`$; otherwise `CHEETAH_UNCORRECTABLE` is returned with zero caller shard or recovery-destination buffer mutations (recording failure metadata in `CheetahErrorReport` if supplied).

### 6.4 Dual Memory Policy, Verify-Then-Commit Atomicity & 3 Syndrome-Domain Repair Paths

#### Fused Zero-Buffer Verification (`cheetah_plan_verify`)

Every codec implements `verify_fused` with **zero external $`R \times v_{\text{tile}}`$ syndrome matrix**; native and portable LCH codecs share the monotone tile cap (`src/internal/core/codec_api.hpp`), while `Direct` backends use dedicated small chunk tiles (e.g., `8,192 B` on native `DirectGF16`, `4,096 B` on portable Direct):

```math
v_{\text{tile\_cap}}(R, P_{\text{pkt}}, \text{slab\_rows}) := \max\!\left(P_{\text{pkt}},\; \left\lfloor \frac{\max\!\left(\lfloor 16\text{ MiB} / R \rfloor,\; \min\!\left(4096,\; \lfloor 256\text{ MiB} / \max(1, 2 \cdot \text{slab\_rows}) \rfloor\right)\right)}{P_{\text{pkt}}} \right\rfloor P_{\text{pkt}}\right).
```

Computed parity rows are XOR-compared and OR-reduced against `recovery_data[]` via `xor_cmp_or_reduce` (SIMD registers on GFNI/AVX2/NEON; scalar XOR+OR on Scalar)—directly against the in-place transform workspace slab (or small stack post-transform tile) on LCH paths, and after materializing L1-resident stack parity tiles on both native and portable `DirectGF8` / `DirectGF16` (`regime0_direct.cpp`, `portable_codecs.cpp`; `K = R = 1` compares `original_data[0]` directly with zero staging). For pointer addressing, native and portable `DirectGF8` stage shifted source pointers on the stack, while native `DirectGF16` stages shifted pointers on the stack for $`K \le 1024`$ and allocates a $`K`$-pointer workspace table using an `8,192 B` stack parity tile when $`K \gt 1024, R \gt 1`$. Stack-resident codecs—all `DirectGF8` shapes, `DirectGF16` ($`K \le 1024`$), all `PortableDirect*` codecs, and every `R = 1` RAID-5 engine across all 6 ISAs—report **`0 B`** verify workspace and accept `(NULL, 0)`.

#### Dual Memory Policy (`TilePartition`) & Single Overflow-Checked Workspace Layout

To avoid multi-gigabyte syndrome blowups on `4M`/`16M` stripes while preserving single-pass speed on small/medium stripes, `cheetah_plan_correct` and `cheetah_plan_locate` partition the $`S`$-byte stripe through one shared `TilePartition` sized against a target of `cap_syn = 64 MiB` (subject to the 1-packet floor $`P_{\text{pkt}}`$, so $`R \cdot B_{\text{tile}}`$ can exceed `64 MiB` when $`R \cdot P_{\text{pkt}} \gt 64\text{ MiB}`$, e.g., balanced $`2^{24}`$):

```math
b_{\text{tile\_cap}}(R) := \max\!\left(P_{\text{pkt}},\; \left\lfloor \frac{\lfloor 64\text{ MiB} / R \rfloor}{P_{\text{pkt}}} \right\rfloor P_{\text{pkt}}\right), \qquad B_{\text{tile}}(R, S) := \min(S, b_{\text{tile\_cap}}(R)).
```

- **Mode 1 (1-Pass, $`S \le b_{\text{tile\_cap}}(R)`$):** Computes `Syn` in scaled slices $`b_{\text{slice\_min}} = \mathrm{align\_down}_{P_{\text{pkt}}}\!\big(\mathrm{clamp}(4\text{ MiB}/R,\; \min(4096, b_{\text{tile\_cap}}),\; b_{\text{tile\_cap}})\big)`$ (skipping clean zero tiles and cost-model-gating speculative zero-write `verify_fused` on intact $`s = 0`$ stripes so clean scrubs run at $`1.0\times`$ `verify` speed!), solves once, runs full-stripe Verify-Only, and commits directly into caller buffers.
- **Mode 2 (Bounded-Workspace Packet-Tiled, $`S \gt b_{\text{tile\_cap}}(R)`$):** Pass 1 certifies and unions the global support $`\hat{\mathcal{E}}_{\text{global}}`$ across super-tiles of size $`B_{\text{tile}}`$ (skipping clean tiles completely, aborting atomically if $`2|\hat{\mathcal{E}}_{\text{global}}| + s \gt R`$); Pass 2 replays only dirty tiles via the infallible pre-validated `encode_slice_zero_null` contract (zero-filling clean erased slices with zero data reads).

One unified overflow-checked bump allocator (`build_shard_ec_layout`) performs both sizing and 64B-aligned carving into **Region A (Persistent)** (`syn_buf`, `dirty_tile_bits`, `syn_ptrs`, `support_slot0..3`, `proj_cols`, `support_tables`, `hr_blk_offsets`, `hr_blk_items`—never clobbered by Mode-2 Pass 2) and **Region B (Mutually-Exclusive Overlays)** `max(Overlay 1 Tile Encode [live codec->workspace_bytes(B_tile)], Overlay 2 Solver, Overlay 3a Support Setup, Overlay 3b Sub-Tiled Repair)`, with total `correct`/`locate` workspace $`\max(\text{Region A} + \text{Region B},\; \text{verify\_ws}(S))`$ (`shard_ec.cpp:4483–4488`) so speculative zero-write `verify_fused` never exceeds the caller workspace.

#### Three 2-Phase Syndrome-Domain Repair Paths

Let $`\mathcal{U}_D \subseteq [0, K)`$ ($`|\mathcal{U}_D| = m_D`$) index dirty data shards and $`\mathcal{U}_P \subseteq [0, R)`$ ($`|\mathcal{U}_P| = m_P`$) index dirty parity rows, so the global dirty shard set is $`\mathcal{U} = \mathcal{U}_D \cup \{K + r : r \in \mathcal{U}_P\} = \hat{\mathcal{E}} \cup \mathcal{S}_{\text{er}}`$ ($`m = m_D + m_P \le R`$) and the clean parity row set is $`\mathcal{V}_P = [0, R) \setminus \mathcal{U}_P`$ ($`|\mathcal{V}_P| = R - m_P`$). Every repair path executes a mutation-free **Verify-Only Scan** before any byte is written, and streams directly into caller buffers during **Commit** inside bounded sub-tiles (`r_tile_a = min(B_tile, max(P_pkt, 4096))`; `r_tile_bc = min(B_tile, align_down_pkt(clamp(16 MiB / (2T), 256, 65536)))`):

**Path A — Direct Submatrix Inverse on `Syn` (unconditionally capped at `kPathAMaxTargets = 16` on all LCH engines; plus `DIRECT`):**
- Factors $`M^{-1}`$ ($`M_{a, b} = G_{r_a, d_b}`$) once per distinct support into persistent `Region A.support_tables` (using specialized $`m_D = 0, 1`$ fastpaths, Gauss–Jordan for $`m_D \in \{2, 3, 4\}`$, and an exact $`O(m_D^2)`$ characteristic-2 normalized Cauchy inverse `cauchy_invert_direct` on normalized `DIRECT` when $`m_D \gt 4`$).
- When $`m_D + m_P = R`$ (zero clean check equations), Verify-Only immediately returns `kNoBadLane` (eliminating 50% of matrix passes on full-erasure Path A!).
- Otherwise, Verify-Only computes clean check rows on-the-fly—using 64-row Montgomery `batch_inv` batches on LCH engines—or from a persistent Mode-2 check-row cache storing columns selected by `u_data` in unused `support_tables` tail or `hr_blk_items`, parallelized across rows (large $`R`$) or packet-aligned byte chunks (small $`R`$).

**Path B — High-Rate Syndrome-Domain Alg 5 + Zero-Tail Degree Theorem ($`m_D \gt 16, R \le K`$):**
Define the Path B locator polynomial $`\Lambda_{\text{B}}(X)`$ (matching Section 3.5's zero-virtual-padding locator) as $`\Lambda_{\text{B}}(X) := \Lambda_{\mathcal{U}}(X) Q_d(X)`$ on **Zero-Spillover** (degree $`m + T - R`$, where $`\Lambda_{\mathcal{U}}(X) = \prod_{u \in \mathcal{U}}(X \oplus \alpha_u)`$ and $`Q_d(X) = \prod_{c=R}^{T-1}(X \oplus \omega_c)`$) and $`\Lambda_{\text{B}}(X) := \Lambda_{\mathcal{U}}(X)`$ on **Spillover** (degree $`m`$). Let $`\lambda_{\text{par}}[r] := \Lambda_{\text{B}}(\omega_r)`$ for $`r \in [0, R)`$ (automatically zero **weight** on dirty parities $`r \in \mathcal{U}_P`$, while the raw `Syn[r]` values remain untouched—and may cancel to zero if data-error and parity-error contributions coincide on row $`r`$—and are used during Commit).

**Theorem 6.2 (High-Rate Zero-Tail Degree Theorem).** *For both Zero-Spillover and Spillover HighRate LCH profiles (including corrupted spillover data), let $`z := \mathrm{IFFT}_0(\mathrm{Syn}_{\text{sub}} \cdot \lambda_{\text{par}}) \in \mathbb{F}^T`$ (with length-$`T`$ input equal to $`\mathrm{Syn}[r] \cdot \lambda_{\text{par}}[r]`$ on $`r \in [0, R)`$—automatically zero on dirty parities $`r \in \mathcal{U}_P`$ since $`\lambda_{\text{par}}[r] = 0`$—and zero on $`[R, T)`$). Then $`\mathrm{Syn}_{\text{sub}}`$ is consistent with some error vector supported on $`\mathcal{U}`$ if and only if the top $`R - m`$ novel-basis coefficients vanish:*

```math
z\big[T - (R - m) \dots T - 1\big] \equiv 0 \iff \mathrm{Res}[r] \equiv 0 \quad \forall r \in \mathcal{V}_P.
```

*Proof.* Fitting $`m_D`$ dirty data unknowns against $`|\mathcal{V}_P| = R - m_P`$ clean parity equations leaves $`(R - m_P) - m_D = R - m`$ independent linear parity checks.
- *($`\implies`$, consistency implies zero tail):* Suppose $`\mathrm{Syn}|_{\mathcal{V}_P} = G_{\mathcal{V}_P, \mathcal{U}_D} \mathbf{E}_D`$ for some error vector $`\mathbf{E}_D`$ supported on $`\mathcal{U}_D`$, and let $`P_{\text{err}}(X)`$ be the systematic codeword polynomial encoding $`(\mathbf{E}_D, G_{\text{sys}} \mathbf{E}_D)`$. Because $`P_{\text{err}}(\omega_c) = 0`$ on every clean or shortened bulk coordinate while $`\Lambda_{\text{B}}(\omega_c) = 0`$ on every dirty bulk coordinate, the bulk vanishing quotient $`U(X) := s_n(X) / s_t(X)`$ (degree $`N_{\text{par}} - T`$) divides $`P_{\text{err}}(X) \Lambda_{\text{B}}(X)`$: write $`P_{\text{err}}(X) \Lambda_{\text{B}}(X) = U(X) Q(X)`$. Counting degrees in both profiles—Zero-Spillover ($`\deg P_{\text{err}} \lt N_{\text{par}} - T`$, $`\deg \Lambda_{\text{B}} = m + T - R`$) and Spillover ($`\deg P_{\text{err}} \lt N_{\text{par}} - R`$, $`\deg \Lambda_{\text{B}} = m`$)—yields $`\deg Q \lt T - (R - m)`$. On Block 0 ($`V_t`$), $`U(\omega_i) \equiv 1`$, so $`Q(\omega_i) = P_{\text{err}}(\omega_i)\Lambda_{\text{B}}(\omega_i)`$, which equals $`\mathrm{Syn}[r]\cdot\lambda_{\text{par}}[r]`$ on $`\mathcal{V}_P`$ and vanishes on $`\mathcal{U}_P \cup [R, T)`$. Hence $`z(X) \equiv Q(X)`$ and $`z[T - (R - m) \dots T - 1] \equiv 0`$.
- *($`\Longleftarrow`$, zero tail implies consistency):* Any polynomial $`z(X)`$ of degree $`\lt T - (R - m) = m_D + m_P + (T - R)`$ vanishing at all $`m_P + (T - R)`$ distinct points of $`\mathcal{U}_P \cup [R, T)`$ lies in a subspace of exact dimension $`m_D`$. Since $`\lambda_{\text{par}}[r] \neq 0`$ on every $`r \in \mathcal{V}_P`$, the linear map $`\mathrm{Syn}|_{\mathcal{V}_P} \mapsto z`$ is injective; therefore the kernel of the $`(R - m)`$-coefficient tail check inside $`\mathbb{F}^{\mathcal{V}_P}`$ has dimension at most $`m_D`$. Because the MDS submatrix image $`\mathrm{im}(G_{\mathcal{V}_P, \mathcal{U}_D})`$ already lies inside this kernel and has full column rank $`m_D \le R - m_P`$, the two subspaces coincide identically, forcing $`\mathrm{Res}[r] \equiv 0`$ for all $`r \in \mathcal{V}_P`$. ■

When $`m = R`$ (empty tail), Verify-Only returns immediately with `out_slab1_ready = false` (zero IFFTs) and Commit computes $`z`$ directly; for $`m \lt R`$, Verify-Only runs **only one $`T`$-point `IFFT_0` per processed sub-tile** (zero dirty-block `FFT_b` calls!), and in Mode 1 when $`m \lt R`$, there is a single sub-tile, **and** exactly one dirty execution tile (`dirty_tile_count == 1`), Commit directly **reuses Slab 1 $`z`$** to emit dirty bulk data via sparse-block `FFT_b(z)` (using CSR dirty-block metadata in `Region A.hr_blk_offsets` / `hr_blk_items`) and dirty spillover/parity masks via formal derivative $`z'`$ + `FFT_0(z')` in Slab 2!

**Path C — Low-Rate Clean-Block Shortcut & 2-Slab Streaming Alg 4 ($`m_D \gt 16, K \lt R`$):**
- **Clean-Block Shortcut:** If any full bulk parity block $`b^* \ge 1`$ contains zero dirty parities ($`\mathcal{U}_P \cap \text{blk}(b^*) = \emptyset`$), recover $`\mathrm{coeffs} = \mathrm{IFFT}_{b^*}(\mathrm{Syn}_{b^*})`$ in **Slab 2** and $`b_0 = \mathrm{FFT}_0(\mathrm{coeffs})`$ in **Slab 1** (`shard_ec.cpp:6559, 6580`) in $`O(K \log K)`$. Verify clean data $`b_0[j] = 0`$ ($`j \notin \mathcal{U}_D`$), degree/shortening (`b0[K..T-1] == 0` Zero-Spillover or `coeffs[K..T-1] == 0` Spillover), clean Block-0 spillover parities $`b_0[K + s] = \mathrm{Syn}[\text{bulk\_r} + s]`$, and bulk blocks `blk != b*`—accumulating the minimum `bad_lane` across **both** Block 0 and all bulk blocks!
- **General 2-Slab Streaming Alg 4 Fallback:** When every full bulk parity block contains a dirty parity, run strictly in 2 reusable $`T \times r_{\text{tile\_bc}}`$ slabs:
  1. Explicitly zero all $`T`$ coordinates of Block-0 Slab 1 before loading clean spillover parities $`y_0[K + s] = \mathrm{Syn}[\text{bulk\_r} + s] \cdot \lambda_{\text{par}}[\text{bulk\_r} + s]`$.
  2. Accumulate $`g = \mathrm{deriv}\!\big(\mathrm{IFFT}_0(y_0)\big) \;\oplus\; \bigoplus_{\text{blk} \ge 1} s_t(\omega_{\text{blk}\cdot T})^{-1} \, \mathrm{IFFT}_{\text{blk}}(y_{\text{blk}})`$ (matching Section 3.5: formal derivative applies **only** to Block 0, while each bulk block $`\text{blk} \ge 1`$ is scaled by $`s_t(\omega_{\text{blk}\cdot T})^{-1}`$ with no derivative!), run `ev0 = FFT_0(g)` in-place in Slab 1, extract $`b_0[d] = \text{ev}_0[d] \cdot \texttt{inv\_lam\_d}[d]`$ ($`d \in \mathcal{U}_D`$), and extrapolate Block-0 spillover slots $`b_0[K \dots T - 1]`$ on LowRate Spillover.
  3. **Live-$`b_0`$ Ordering Before In-Place `IFFT_0`:** While $`b_0`$ is still live in Slab 1, Verify-Only checks clean Block-0 spillover parities $`b_0[K + s] = \mathrm{Syn}[\text{bulk\_r} + s]`$, and Commit emits dirty data masks $`b_0[d]`$ AND dirty Block-0 spillover parity masks **`Syn[bulk_r + s] ^ b0[K + s]`** (since $`\mathrm{Syn}[r] = b_0[K + s] \oplus E_P[r]`$). Only **after** Block-0 emission does Slab 1 overwrite in-place with $`\mathrm{coeffs} = \mathrm{IFFT}_0(b_0)`$ and stream bulk blocks `blk = 1 .. num_blocks - 1` into Slab 2, verifying `ev == Syn` on clean parities or emitting `Syn ^ ev` directly into caller parity buffers!

---

## 7. Pure-`(K, R)` Wire-Invariant Dispatch, Code-to-Math Map & References

### 7.1 Pure-`(K, R)` Wire-Invariant `CHEETAH_ENGINE_AUTO` Canonical Wire Map

Cheetah strictly decouples **wire-format selection** (`resolve_canonical_auto_engine(K, R)` in `src/cheetah.cpp`) from **runtime execution scheduling** (`select_native_dispatch`):

- **Wire format is a 100% pure function of $`(K, R)`$ (and explicit engine override) alone**—completely independent of CPU architecture, SIMD ISA (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARM NEON`, `Scalar`), thread count, cache topology, or shard buffer size! Any stripe encoded under `CHEETAH_ENGINE_AUTO` (or any explicit engine) on one machine decodes bit-identically on every other machine.
- **Runtime scheduling tunes only wire-neutral execution parameters**: active worker count (including single-CCD packing for Direct stripes $`\lt 2\text{ MiB}`$), L2/L3 tile size (L2-targeted with `512B` `1T` L3-fallback floor and `256B` `ShardChunkParallel` floor on `PhiLCH16`, shrinking to `64B` only when $`S`$ or per-thread slice requires it; L2 tiling on `Regime1`), stage radices, and non-temporal stores.

| Parameter Domain (`CHEETAH_ENGINE_AUTO`) | Canonical Engine | Exact Frozen Wire Format |
| :--- | :--- | :--- |
| $`R = 0`$ ($`1 \le K \le 16{,}777{,}216`$) | `NOOP_ZERO_RECOVERY` | Zero workspace and zero parity arithmetic (`resolved_engine = DIRECT` if $`N \le 256`$ else `TOWER_LCH`; encode/decode still validate non-null original pointers, decode returns `CHEETAH_NEED_MORE_DATA` if any original is `NULL`; all engines accept $`R = 0`$). |
| $`N \le 256`$ and $`R \ge 1`$ and ($`R \le 4`$ or $`K \le 4`$) | `CHEETAH_ENGINE_DIRECT` | $`\mathbb{F}_{2^8}`$ (`0x11B`): RAID-5 ($`R = 1`$), RAID-6 ($`R = 2`$), Row-0/Col-0 Normalized Cauchy ($`R \ge 3`$). |
| $`N \le 256`$ and $`R \gt 4`$ and $`K \gt 4`$ | `CHEETAH_ENGINE_GF256_LCH` | `Regime1`, Cantor-8, $`\gamma = 0`$, `gl8 = Id`, Two-Profile Zero-`MidRateFull` (+ Spillover Block-0). |
| $`256 \lt N \le 65{,}536`$ and $`1 \le R \le 2`$ | `CHEETAH_ENGINE_DIRECT` | $`\mathbb{F}_{2^{16}}`$ ($`\alpha = \mathtt{0x20}`$, planar): RAID-5 ($`R = 1`$), Row-0/Col-0 Normalized Cauchy ($`R = 2`$). |
| $`256 \lt N \le 65{,}536`$ and $`R \gt 2`$ | `CHEETAH_ENGINE_TOWER_LCH` | `PhiLCH16`, $`\alpha = \mathtt{0x20}`$, Cantor-16, $`\gamma = 0`$, planar, Two-Profile Zero-`MidRateFull`. |
| $`65{,}536 \lt N \le 16{,}777{,}216`$ and $`R \ge 1`$ | `CHEETAH_ENGINE_TOWER_LCH` | `PhiLCH32`, $`\alpha = \mathtt{0x20}`$, $`\beta = \mathtt{0x2000}`$, Cantor-24, $`\gamma = 0`$, planar, `eff_cap` ($`2^{22}`$ / $`2^{24}`$), Zero-`MidRateFull`. |

*(Count validation runs first: `K == 0` or `K + R > 16,777,216` returns `CHEETAH_INVALID_COUNTS`. Explicit engine overrides remain available within their exact algebraic domains: `DIRECT` up to $`65{,}536`$, `GF256_LCH` up to $`256`$, and `TOWER_LCH` up to $`16{,}777{,}216`$, returning `CHEETAH_UNSUPPORTED` when valid counts exceed the selected engine's domain ceiling.)*

### 7.2 Where Each Mathematical Component Lives in Cheetah

| Concept in This Document | Cheetah Implementation File(s) |
| :--- | :--- |
| $`\mathbb{F}_{2^8}`$ (`0x11B`), trace, $`\mathbb{F}_4 = \{0, 1, \mathtt{0xBC}, \mathtt{0xBD}\}`$, $`\mathrm{GL}_8(\mathbb{F}_2)`$ affine maps | [`src/internal/core/gf256.hpp`](src/internal/core/gf256.hpp) |
| $`\mathbb{F}_{2^{16}}`$ & $`\mathbb{F}_{2^{32}}`$ Artin–Schreier towers, 1-XOR $`\phi_8`$, norm/inv, Karatsuba & all 15 `TwiddleKind` classes | [`src/internal/core/gf65536_tower.hpp`](src/internal/core/gf65536_tower.hpp) |
| Direct Normalized Cauchy Matrix (Row-0/Col-0 all-ones) + RAID-5 / RAID-6 fastpaths (`CHEETAH_ENGINE_DIRECT`) | [`src/internal/regime0/regime0_direct.cpp`](src/internal/regime0/regime0_direct.cpp), [`regime0_direct_avx512.cpp`](src/internal/regime0/regime0_direct_avx512.cpp), [`regime0_kernels_gfni.cpp`](src/internal/regime0/regime0_kernels_gfni.cpp), [`regime0_kernels_avx512_gfni.cpp`](src/internal/regime0/regime0_kernels_avx512_gfni.cpp) |
| Native $`\mathbb{F}_{2^8}`$ Zero-`MidRateFull` LCH-FFT ($`N \le 256`$, Spillover Block-0, $`E_d \le 12`$ barycentric, sparse `tw ^ 1` FFT, L1-staged 64 B NT bursts at $`N \cdot S \ge L_{3,\text{active}}`$) | [`src/internal/regime1/regime1_gf256_lch.cpp`](src/internal/regime1/regime1_gf256_lch.cpp), [`regime1_gf256_lch_avx512.cpp`](src/internal/regime1/regime1_gf256_lch_avx512.cpp), [`regime1_kernels_gfni.cpp`](src/internal/regime1/regime1_kernels_gfni.cpp), [`regime1_kernels_avx512_gfni.cpp`](src/internal/regime1/regime1_kernels_avx512_gfni.cpp) |
| Subfield-Collapsed Tower-LCH (`PhiLCH16`, $`N \le 65{,}536`$): 8-stage $`\mathbb{F}_{2^8}`$ collapse, Zero-`MidRateFull`, 4-branch coset-partitioned locator (Tang–Han–Chen bridge), $`E_d \le 16`$ barycentric, L1-staged 64 B NT bursts ($`N \cdot S \gt L_{3,\text{active}}`$) | [`src/internal/regime2b/regime2b_tower_lch.cpp`](src/internal/regime2b/regime2b_tower_lch.cpp), [`regime2b_tower_lch_avx512.cpp`](src/internal/regime2b/regime2b_tower_lch_avx512.cpp), [`regime2b_kernels_gfni.cpp`](src/internal/regime2b/regime2b_kernels_gfni.cpp), [`regime2b_kernels_avx512_gfni.cpp`](src/internal/regime2b/regime2b_kernels_avx512_gfni.cpp) |
| Double-Subfield-Collapsed Tower-LCH (`PhiLCH32`, $`N \le 16{,}777{,}216`$): `8+8+(m-16)` collapse (`8+8+8` at $`2^{24}`$), L2 strided staging, direct 128 B / staged NT egress ($`N \cdot S \ge L_{3,\text{active}}`$), `3 KiB` point LUT, Subproduct Tree + Montgomery Batch Inv | [`src/internal/regime2b/regime2b_tower_lch32.hpp`](src/internal/regime2b/regime2b_tower_lch32.hpp), [`regime2b_tower_lch32.cpp`](src/internal/regime2b/regime2b_tower_lch32.cpp), [`regime2b32_kernels_gfni.cpp`](src/internal/regime2b/regime2b32_kernels_gfni.cpp), [`regime2b32_kernels_avx512_gfni.cpp`](src/internal/regime2b/regime2b32_kernels_avx512_gfni.cpp), [`r2b32_kernel_table.hpp`](src/internal/regime2b/r2b32_kernel_table.hpp) |
| Portable 4-ISA backends (`AVX2`, `SSSE3`, `ARM64 NEON` baseline `PMULL.P8` + `+sha3`-guarded `EOR3`, `Scalar`, alongside native `AVX-512+GFNI` and `AVX2+GFNI` for 6 ISAs total) + register-fused R4 & hoisted-nibble `gf8_matmul_4out` | [`src/internal/portable/portable_codecs.cpp`](src/internal/portable/portable_codecs.cpp), [`portable_kernels_template.hpp`](src/internal/portable/portable_kernels_template.hpp), [`vec_ops_*.hpp`](src/internal/portable/) |
| Pure-`(K, R)` canonical wire dispatch, runtime CPU detection & public C API | [`include/cheetah.h`](include/cheetah.h), [`src/cheetah.cpp`](src/cheetah.cpp), [`src/cheetah_cpu.cpp`](src/cheetah_cpu.cpp) |
| Shard-EC orchestrator (GRS duals, 2-span `m2c`/`c2m`, Adaptive Prefix-BM / Tier 1.75 Prefix-HGCD / Half-GCD, unit-constant `(1+zA)(1+zB)` tree, strided `y=x^2` `poly_mul`, basis-escape CZ, Mode 1/2, Path A/B/C) | [`src/internal/shard_ec/shard_ec.hpp`](src/internal/shard_ec/shard_ec.hpp), [`src/internal/shard_ec/shard_ec.cpp`](src/internal/shard_ec/shard_ec.cpp) |
| Shard-EC 6-ISA leaf kernels (`xor_and_or_reduce`, `first_nonzero_lane_gf{8,16,32}`, 512-bit/256-bit GFNI 9-plane `project_dot_gf32_col_128_gfni`, `scale_gf32_interleaved`) | [`src/internal/shard_ec/shard_ec_kernels.hpp`](src/internal/shard_ec/shard_ec_kernels.hpp), [`src/internal/shard_ec/shard_ec_kernels_gfni.cpp`](src/internal/shard_ec/shard_ec_kernels_gfni.cpp), [`src/internal/shard_ec/shard_ec_kernels_avx512_gfni.cpp`](src/internal/shard_ec/shard_ec_kernels_avx512_gfni.cpp), [`src/internal/portable/portable_kernels_template.hpp`](src/internal/portable/portable_kernels_template.hpp) |
| Shard-EC public C11/C++20 API (`verify`, `locate`, `correct`) & `IErasureCodec` `verify_fused`/`encode_slice_zero_null` hooks | [`include/cheetah.h`](include/cheetah.h), [`include/cheetah.hpp`](include/cheetah.hpp), [`src/internal/core/codec_api.hpp`](src/internal/core/codec_api.hpp), [`src/cheetah.cpp`](src/cheetah.cpp) |

---

### 7.3 Primary Literature & References

- <a id="ref-lch2014"></a>**LCH Novel Polynomial Basis (FOCS 2014):**  
  Sian-Jheng Lin, Wei-Ho Chung, and Yunghsiang S. Han, *"Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes,"* IEEE 55th Annual Symposium on Foundations of Computer Science (**FOCS 2014**), pp. 316–325, 2014.  
  [arXiv:1404.3458](https://arxiv.org/abs/1404.3458)

- <a id="ref-lch2016"></a>**LCH-FFT & Reed–Solomon Erasure Codes (IEEE TIT 2016):**  
  Sian-Jheng Lin, Tareq Y. Al-Naffouri, Yunghsiang S. Han, and Wei-Ho Chung, *"Novel Polynomial Basis With Fast Fourier Transform and Its Application to Reed–Solomon Erasure Codes,"* IEEE Transactions on Information Theory, vol. 62, no. 11, pp. 6284–6299, 2016.  
  [DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)

- <a id="ref-it2026"></a>**Fast High-Rate & Low-Rate LCH Erasure Decoding (Algorithms 4 & 5, IEEE TIT 2026):**  
  Chao Chen, Sian-Jheng Lin, Nianqi Tang, Yunghsiang S. Han, Suihua Cai, Leilei Yu, Zhongwei Li, Baoming Bai, and Bo Bai, *"Two Fast Erasure Decoding Algorithms for Reed–Solomon Codes Based on LCH-FFT,"* IEEE Transactions on Information Theory, vol. 72, no. 6, pp. 3784–3798, 2026.  
  [DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)

- <a id="ref-thc2026"></a>**Coset-Partitioned Vanishing Polynomials via FWHT (2026):**\
  Nianqi Tang, Yunghsiang S. Han, and Chao Chen, *"Computing Vanishing Polynomials with Fast Walsh-Hadamard Transforms,"* 2026.\
  [arXiv:2611.39008](https://arxiv.org/abs/2611.39008)

- <a id="ref-chen2026"></a>**Strided Characteristic-2 Additive FFT Polynomial Multiplication (IACR ePrint 2026/1588):**\
  Ming-Shing Chen, Tun-You Chien, Chun-Ming Chiu, Cesare Huang, Han-Hsuan Lin, Chun-Tao Peng, and Bo-Yin Yang, *"Strided Frobenius Additive FFT and its Application to HQC,"* IACR Cryptology ePrint Archive, Paper 2026/1588, 2026.\
  [ePrint 2026/1588](https://eprint.iacr.org/2026/1588)

- <a id="ref-cantor1989"></a>**Cantor Basis & Additive Polynomial Factorization:**  
  David G. Cantor, *"On Arithmetical Algorithms over Finite Fields,"* Journal of Combinatorial Theory, Series A, vol. 50, no. 2, pp. 285–300, 1989.  
  [DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)

- <a id="ref-gm2010"></a>**Additive Fast Fourier Transforms over Binary Fields:**  
  Shuhong Gao and Todd Mateer, *"Additive Fast Fourier Transforms Over Finite Fields,"* IEEE Transactions on Information Theory, vol. 56, no. 12, pp. 6265–6272, 2010.  
  [DOI: 10.1109/TIT.2010.2079016](https://doi.org/10.1109/TIT.2010.2079016)

- <a id="ref-rs1960"></a>**Original Reed–Solomon Codes:**  
  Irving S. Reed and Gustave Solomon, *"Polynomial Codes over Certain Finite Fields,"* Journal of the Society for Industrial and Applied Mathematics (J. SIAM), vol. 8, no. 2, pp. 300–304, 1960.  
  [DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)

- <a id="ref-leopard"></a>**Leopard-RS (API Heritage & Reference Benchmarks):**  
  Christopher A. Taylor (`catid`), *Leopard-RS: Fast $`O(N \log N)`$ Reed–Solomon Erasure Correction*, [github.com/catid/leopard](https://github.com/catid/leopard).
- <a id="ref-forney1965"></a>**Erasures-and-Errors Key Equation & BCH Decoding:**\
  G. David Forney, Jr., *"On Decoding BCH Codes,"* IEEE Transactions on Information Theory, vol. 11, no. 4, pp. 549–557, 1965.\
  [DOI: 10.1109/TIT.1965.1053825](https://doi.org/10.1109/TIT.1965.1053825)

- <a id="ref-berlekamp1968"></a>**Berlekamp Key-Equation Algorithm:**\
  Elwyn R. Berlekamp, *Algebraic Coding Theory*, McGraw-Hill, New York, 1968.

- <a id="ref-massey1969"></a>**Shift-Register Synthesis & LFSR Uniqueness:**\
  James L. Massey, *"Shift-Register Synthesis and BCH Decoding,"* IEEE Transactions on Information Theory, vol. 15, no. 1, pp. 122–127, 1969.\
  [DOI: 10.1109/TIT.1969.1054260](https://doi.org/10.1109/TIT.1969.1054260)

- <a id="ref-cz1981"></a>**Probabilistic & Trace-Splitting Polynomial Root Finding:**\
  David G. Cantor and Hans Zassenhaus, *"A New Algorithm for Factoring Polynomials over Finite Fields,"* Mathematics of Computation, vol. 36, no. 154, pp. 587–592, 1981.\
  [DOI: 10.1090/S0025-5718-1981-0606517-5](https://doi.org/10.1090/S0025-5718-1981-0606517-5)

- <a id="ref-vzgg2013"></a>**Half-GCD & Fast Polynomial Arithmetic:**\
  Joachim von zur Gathen and Jürgen Gerhard, *Modern Computer Algebra* (3rd ed.), Chapter 11 (Algorithm 11.4, Fast Euclidean Algorithm), Cambridge University Press, 2013.\
  [DOI: 10.1017/CBO9781139856065](https://doi.org/10.1017/CBO9781139856065)
