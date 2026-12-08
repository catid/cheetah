# Mathematical & Algorithmic Foundations of Cheetah-RS

This document explains how **Cheetah-RS** works from first principles. It assumes no prior background in finite-field arithmetic, additive FFTs, or algebraic coding theory: every mathematical object, identity, and algorithm is derived step by step, paired with diagrams, linked to the original research literature, and mapped directly to Cheetah's source code.

> **Why is Cheetah fast on every CPU?**  
> Cheetah's speed comes from **CPU-agnostic finite-field algebra and cache-hierarchy blocking**, not from a single hardware instruction. By building GF(2<sup>16</sup>) and GF(2<sup>32</sup>) as Artin–Schreier quadratic towers over GF(2<sup>8</sup>) and pairing them with **Subfield-Collapsed Lin–Chung–Han Additive FFTs (`PhiLCH16` & `PhiLCH32`)**, Cheetah collapses the upper stages of large-codeword Reed–Solomon transforms—all the way up to **<i>N</i> ≤ 16,777,216 (2<sup>24</sup>) shards**—into pure-GF(2<sup>8</sup>) and pure-GF(2<sup>16</sup>) arithmetic while confining full-GF(2<sup>32</sup>) work to at most <i>m</i> − 16 ≤ 8 cache-resident bottom stages. Every hardware backend (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARM NEON`, and portable `Scalar` C++20) executes the exact same algebra and produces a 100% bit-exact, pure-(<i>K</i>, <i>R</i>) wire-invariant format.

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

Suppose we want to protect <i>K</i> equal-sized data shards <i>D</i><sub>0</sub>, <i>D</i><sub>1</sub>, …, <i>D</i><sub><i>K</i>−1</sub> (each of length <i>S</i> bytes) against the loss ("erasure") of up to <i>R</i> shards. An (<i>N</i>, <i>K</i>) **erasure code** with <i>N</i> = <i>K</i> + <i>R</i> generates <i>R</i> recovery (parity) shards <i>P</i><sub>0</sub>, …, <i>P</i><sub><i>R</i>−1</sub> so that **any** <i>K</i> surviving shards out of the <i>N</i> total shards suffice to reconstruct all lost shards bit-for-bit.

A code achieving this optimal storage-versus-fault-tolerance bound (zero storage overhead beyond the <i>R</i> tolerated losses) is called **Maximum Distance Separable (MDS)**.

Because every byte-lane (or 2-byte / 4-byte symbol-lane) across the <i>S</i>-byte buffers is processed independently in lockstep, the entire problem reduces to coding a single vector of <i>K</i> field symbols $`(d_0, \dots, d_{K-1}) \in \mathbb{F}^K`$ into <i>N</i> symbols $`(c_0, \dots, c_{N-1}) \in \mathbb{F}^N`$ over a finite field $`\mathbb{F}`$.

### 1.2 Polynomial Evaluation & MDS Recovery

Irving Reed and Gustave Solomon ([Reed & Solomon, 1960](#ref-rs1960)) solved this using the polynomial root bound over any finite field $`\mathbb{F}`$ of size $`\lvert\mathbb{F}\rvert \ge N`$ (a nonzero polynomial of degree &lt; <i>K</i> has at most <i>K</i> − 1 roots in $`\mathbb{F}`$).

Fix <i>N</i> **distinct** evaluation points $`\omega_0, \omega_1, \dots, \omega_{N-1} \in \mathbb{F}`$. A polynomial $`f(x) \in \mathbb{F}[x]`$ of degree strictly less than <i>K</i> (deg <i>f</i> &lt; <i>K</i>) has <i>K</i> coefficients and is uniquely determined by its values at **any** <i>K</i> distinct points.

**1. Systematic Encoding:** Partition the <i>N</i> coordinates into <i>K</i> data indices $`\mathcal{I}_{\text{data}} = \{i_0, \dots, i_{K-1}\}`$ and <i>R</i> parity indices $`\mathcal{I}_{\text{par}} = \{j_0, \dots, j_{R-1}\}`$. Given data symbols $`d_0, \dots, d_{K-1} \in \mathbb{F}`$, there exists a **unique** polynomial $`f(x) \in \mathbb{F}[x]_{\lt K}`$ satisfying:

```math
f(\omega_{i_k}) = d_k \qquad \text{for } k = 0, \dots, K - 1.
```

The <i>R</i> parity shards are simply the evaluations of that same polynomial at the <i>R</i> parity coordinates:

```math
p_r = f(\omega_{j_r}) \qquad \text{for } r = 0, \dots, R - 1.
```

Because the original data shards appear unmodified in the codeword, the code is **systematic**.

**2. Arbitrary Erasure Decoding (MDS Guarantee):** Suppose up to <i>R</i> shards are lost, leaving a surviving index set $`\mathcal{S} \subseteq \{0, \dots, N-1\}`$ with $`\lvert\mathcal{S}\rvert \ge K`$. Pick any <i>K</i>-element subset $`\mathcal{S}_K \subseteq \mathcal{S}`$. By Lagrange interpolation (equivalently, the Chinese Remainder Theorem over $`\mathbb{F}[x]`$ modulo $`\prod_{i \in \mathcal{S}_K}(x - \omega_i)`$), the unique degree-&lt; <i>K</i> polynomial matching the surviving shards is:

```math
f(x) = \sum_{i \in \mathcal{S}_K} c_i \prod_{\substack{j \in \mathcal{S}_K \\ j \neq i}} \frac{x - \omega_j}{\omega_i - \omega_j}.
```

Evaluating <i>f</i>(<i>ω</i><sub><i>e</i></sub>) for every erased index $`e \notin \mathcal{S}`$ recovers every missing shard identically. No two distinct degree-&lt; <i>K</i> polynomials can agree at <i>K</i> points (otherwise their nonzero difference would have ≥ <i>K</i> roots despite degree &lt; <i>K</i>), proving the code is **exact MDS**.

### 1.3 Why Naive $`O(K R)`$ Matrix Coding Hits a Wall

In classical Cauchy or Vandermonde Reed–Solomon implementations (Cheetah's `CHEETAH_ENGINE_DIRECT` fastpath for small <i>N</i> or small <i>R</i>), systematic encoding computes each parity shard as a linear combination of all <i>K</i> data shards:

```math
p_r = \sum_{i=0}^{K-1} G_{r, i} \, d_i, \qquad G_{r, i} = \frac{1}{x_r \oplus y_i} \quad (\text{Cauchy matrix, } x_r \neq y_i).
```

- **Encode cost:** <i>O</i>(<i>K</i> · <i>R</i>) field multiplications per symbol lane.
- **Decode cost:** <i>O</i>(<i>E</i><sup>3</sup>) scalar matrix inversion (tiny, amortized over <i>S</i> bytes) plus <i>O</i>(<i>K</i> · <i>E</i>) vector multiplications for <i>E</i> ≤ <i>R</i> erasures.

When <i>K</i> and <i>R</i> are small (e.g., 10 + 4 or <i>K</i> = 4094, <i>R</i> = 2, or the XOR-only RAID-5 <i>R</i> = 1 and specialized RAID-6 <i>R</i> = 2 fastpaths inside `CHEETAH_ENGINE_DIRECT`), <i>O</i>(<i>K</i> <i>R</i>) is blazingly fast—it reads each data shard once and touches no transform scratch memory. But when <i>K</i> and <i>R</i> grow to thousands of shards (e.g., <i>K</i> = 24,576, <i>R</i> = 8,192), direct Cauchy matrix encoding requires <i>K</i> · <i>R</i> = 201,326,592 ≈ 2.01 × 10<sup>8</sup> field multiplies per 2-byte symbol lane—hundreds of times more arithmetic than an <i>O</i>(<i>N</i> log <i>R</i>) transform (which performs roughly <i>N</i> log<sub>2</sub> <i>R</i> ≈ 4.3 × 10<sup>5</sup> butterfly ops per lane).

#### Row-0 & Column-0 All-Ones Normalized Cauchy Matrix & Hoisted-Nibble Matmul

On the direct-matrix path (`CHEETAH_ENGINE_DIRECT`), Cheetah eliminates an entire row and an entire column of finite-field multiplications without sacrificing the MDS property. For canonical systematic coding over GF(2<sup>8</sup>) (<i>N</i> ≤ 256, <i>R</i> ≥ 3; note <i>R</i> = 1 uses RAID-5 XOR and <i>R</i> = 2 uses RAID-6) and over GF(2<sup>16</sup>) (256 &lt; <i>N</i> ≤ 65,536, <i>R</i> ≥ 2; note <i>R</i> = 1 uses RAID-5 XOR), Cheetah replaces the raw Cauchy matrix <i>C</i><sub><i>r</i>, <i>j</i></sub> = ((<i>K</i> + <i>r</i>) ⊕ <i>j</i>)<sup>−1</sup> with the **Row-0 & Column-0 Normalized Cauchy Matrix**:

```math
C'_{r, j} = \frac{(K + r)(K \oplus j)}{K\left((K + r) \oplus j\right)}, \qquad r \in [0, R),\quad j \in [0, K).
```

*(When internal non-canonical evaluation points are configured on the internal direct codec, Cheetah retains the unnormalized Cauchy form; the public C API `CheetahOptions` always uses canonical points.)*

**Exact MDS Proof & Zero-Multiply Structure:**
1. **Row 0 is pure RAID-5 XOR:** Setting <i>r</i> = 0 gives $`C'_{0, j} = \frac{K(K \oplus j)}{K(K \oplus j)} = 1`$ for every <i>j</i> ∈ [0, <i>K</i>)—computing recovery shard <i>P</i><sub>0</sub> costs **zero multiplications**!
2. **Column 0 is pure XOR:** Setting <i>j</i> = 0 gives $`C'_{r, 0} = \frac{(K + r) K}{K(K + r)} = 1`$ for every <i>r</i> ∈ [0, <i>R</i>)—accumulating data shard <i>D</i><sub>0</sub> across all <i>R</i> parity shards costs **zero multiplications**!
3. **Exact MDS Preservation:** Writing <i>C</i>′ = <i>D</i><sub><i>R</i></sub> · <i>C</i> · <i>D</i><sub><i>C</i></sub> where <i>D</i><sub><i>R</i></sub> = diag((<i>K</i> + <i>r</i>) / <i>K</i>) and <i>D</i><sub><i>C</i></sub> = diag(<i>K</i> ⊕ <i>j</i>), every diagonal entry of <i>D</i><sub><i>R</i></sub> is nonzero (since $`0 \lt K \le K + r \lt \lvert \mathbb{F} \rvert`$) and every diagonal entry of <i>D</i><sub><i>C</i></sub> is nonzero (since <i>j</i> ∈ [0, <i>K</i>) ⇒ <i>K</i> ⊕ <i>j</i> ≠ 0). Because <i>C</i> is a Cauchy matrix over disjoint sets {<i>K</i>, …, <i>K</i> + <i>R</i> − 1} and {0, …, <i>K</i> − 1}, every square submatrix of <i>C</i>′ satisfies $`\det(C'_{\mathcal{R}, \mathcal{J}}) = \det(D_{R, \mathcal{R}}) \det(C_{\mathcal{R}, \mathcal{J}}) \det(D_{C, \mathcal{J}}) \neq 0`$. ■

This normalization eliminates <i>K</i> + <i>R</i> − 1 multiplications per lane (**`-32.5%`** on 10 + 4, **`-29.7%`** on 16 + 4, **`-40.0%`** on 10 + 3), and applies identically across all 6 CPU ISAs (`regime0_direct.cpp`, `regime0_direct_avx512.cpp`, and `portable_codecs.cpp`). In batched source loops (processing 32 sources per batch for large <i>K</i>), the specialized 3-output and 4-output kernels (`gf256_matmul_{3,4}out_row0_xor_gfni`) govern both the column-0 preload and the loop start index with a single batch-local predicate `preload_src0 = (col0_is_ones && first_batch)` so subsequent batches (<i>j</i> ≥ 32) and general decode inverse matrices (`col0_is_ones = false`) never skip source 0.

On non-GFNI SIMD backends (`AVX2`, `SSSE3`, `ARM NEON`), `gf8_matmul_4out` (`vec_ops_{avx2,ssse3,neon}.hpp`) pairs this normalization with **hoisted nibble unpacking**: each source vector <i>x</i> is loaded once, split once into low and high 4-bit nibbles (`lo = x & 0x0F`, `hi = (x >> 4) & 0x0F`), and reused across up to 4 output accumulators (`acc0 ^= x` with zero table lookups when `row0_is_ones`), cutting source loads and nibble-unpack instructions by **4×**. Inside portable quadratic-tower kernels (`portable_kernels_template.hpp`), Cheetah further uses the **linear-XOR nibble identity** lo(<i>a</i> ⊕ <i>b</i>) = lo(<i>a</i>) ⊕ lo(<i>b</i>), hi(<i>a</i> ⊕ <i>b</i>) = hi(<i>a</i>) ⊕ hi(<i>b</i>) to form the Karatsuba middle term (<i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>) <i>K</i><sub>2</sub> with zero extra shift/mask instructions.

Breaking past the <i>O</i>(<i>K</i> <i>R</i>) wall requires evaluating and interpolating polynomials of degree &lt; <i>K</i> in **<i>O</i>(<i>N</i> log <i>R</i>)** or **<i>O</i>(<i>N</i> log <i>K</i>)** operations via fast polynomial transforms over binary finite fields.

---

## 2. Binary Finite Fields & Artin–Schreier Towers

Computer memory is organized in bits and bytes, so erasure codes work over **characteristic-2** finite fields GF(2<sup><i>m</i></sup>). In characteristic 2:

- Addition and subtraction are **identical** and equal to bitwise XOR: <i>a</i> + <i>b</i> = <i>a</i> − <i>b</i> = <i>a</i> ⊕ <i>b</i>, and <i>a</i> + <i>a</i> = 0.
- The **Freshman's Dream** holds exactly: (<i>a</i> + <i>b</i>)<sup>2<sup><i>k</i></sup></sup> = <i>a</i><sup>2<sup><i>k</i></sup></sup> + <i>b</i><sup>2<sup><i>k</i></sup></sup> for every integer <i>k</i> ≥ 0.
- Consequently, the **Frobenius map** <i>φ</i><sub><i>k</i></sub>(<i>x</i>) := <i>x</i><sup>2<sup><i>k</i></sup></sup> is a field automorphism (linear over GF(2), and preserving products).

### 2.1 Base Field $`\mathbb{F}_{2^8}`$ (`0x11B`)

Cheetah builds all larger fields atop the standard 8-bit finite field (the AES polynomial):

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x + 1) \qquad (\text{hex } \mathtt{0x11B}).
```

Each element <i>a</i> ∈ GF(2<sup>8</sup>) is one byte $`\sum_{i=0}^{7} a_i x^i \leftrightarrow \sum_{i=0}^{7} a_i 2^i`$. Multiplication is polynomial multiplication modulo `0x11B` (performed in 1 instruction via `vgf2p8mulb` over 512-bit ZMMs on `AVX-512+GFNI` or 256-bit YMMs on `AVX2+GFNI`, or via an 8 KiB split-nibble `pshufb`/`vpshufb`/`vqtbl1q_u8`/`vtbl2_u8` lookup table on `AVX2`/`SSSE3`/`NEON`, or via a byte lookup table on `Scalar`).

Two algebraic structures inside GF(2<sup>8</sup>) play central roles throughout Cheetah:

**1. Absolute Trace:** The trace map $`\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2} : \mathbb{F}_{2^8} \to \mathbb{F}_2`$ is defined by:

```math
\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(a) := \sum_{r=0}^{7} a^{2^r} = a + a^2 + a^4 + a^8 + a^{16} + a^{32} + a^{64} + a^{128} \in \{0, 1\}.
```

Because Tr(<i>a</i>)<sup>2</sup> + Tr(<i>a</i>) = <i>a</i><sup>256</sup> + <i>a</i> = 0, the trace always lands in GF(2) = {0, 1}, is GF(2)-linear (Tr(<i>a</i> ⊕ <i>b</i>) = Tr(<i>a</i>) ⊕ Tr(<i>b</i>)), and partitions GF(2<sup>8</sup>) into two exact halves of 128 elements each:

- <i>H</i><sub>0</sub> := {<i>z</i> ∈ GF(2<sup>8</sup>) : Tr(<i>z</i>) = 0} (a 7-dimensional GF(2)-subspace, equal to the image {<i>x</i><sup>2</sup> + <i>x</i> : <i>x</i> ∈ GF(2<sup>8</sup>)}).
- <i>H</i><sub>1</sub> := {<i>z</i> ∈ GF(2<sup>8</sup>) : Tr(<i>z</i>) = 1} = <i>α</i> + <i>H</i><sub>0</sub> for any trace-1 element <i>α</i>.

The smallest nonzero trace-1 element in `0x11B` is <i>α</i> = <i>x</i><sup>5</sup> = <code>0x20</code> (`kDefaultTowerAlpha`).

**2. Quadratic Subfield GF(4) ⊂ GF(2<sup>8</sup>):** Since 2 ∣ 8, GF(2<sup>8</sup>) contains a unique subfield of 4 elements satisfying <i>z</i><sup>4</sup> = <i>z</i> (equivalently <i>z</i><sup>2</sup> + <i>z</i> + 1 = 0 for the two non-trivial elements):

```math
\mathbb{F}_4 = \{0,\; 1,\; \omega,\; \omega^2\} = \{\mathtt{0x00},\; \mathtt{0x01},\; \mathtt{0xBC},\; \mathtt{0xBD}\}, \qquad \omega^2 + \omega + 1 = 0,\quad \omega^3 = 1.
```

### 2.2 Quadratic Artin–Schreier Tower $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)`$

For <i>N</i> &gt; 256 shards, 8-bit symbols no longer provide enough distinct evaluation points (|GF(2<sup>8</sup>)| = 256). Rather than constructing GF(2<sup>16</sup>) with an opaque degree-16 irreducible polynomial over GF(2) (where every multiplication would need monolithic 16-bit tables), Cheetah constructs GF(2<sup>16</sup>) as a **degree-2 Artin–Schreier extension** over GF(2<sup>8</sup>):

```math
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u] / (u^2 + u + \alpha), \qquad \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = 1 \quad (\text{default } \alpha = \mathtt{0x20}).
```

**Proof of Irreducibility:** Suppose <i>u</i><sup>2</sup> + <i>u</i> + <i>α</i> = 0 had a root <i>r</i> ∈ GF(2<sup>8</sup>). Applying the GF(2)-linear trace to both sides yields:

```math
\mathrm{Tr}(r^2 + r) + \mathrm{Tr}(\alpha) = 0 \implies \mathrm{Tr}(r^2) + \mathrm{Tr}(r) + 1 = 0.
```

Because Tr(<i>r</i><sup>2</sup>) = Tr(<i>r</i>) in GF(2<sup>8</sup>) (summing <i>r</i><sup>2<sup>1</sup></sup> + … + <i>r</i><sup>2<sup>8</sup></sup> cyclically permutes the exact same 8 terms), Tr(<i>r</i><sup>2</sup> + <i>r</i>) = 0, giving the contradiction 1 = 0. Therefore <i>u</i><sup>2</sup> + <i>u</i> + <i>α</i> has no root in GF(2<sup>8</sup>) and is irreducible for **every** trace-1 element <i>α</i> (all 128 choices).

Every element <i>a</i> ∈ GF(2<sup>16</sup>) is represented uniquely as two GF(2<sup>8</sup>) bytes (packed in scalar form as `a0 | (a1 << 8)`):

```math
a = a_0 + a_1 u \qquad (a_0, a_1 \in \mathbb{F}_{2^8}).
```

In vector memory, Cheetah uses a **64-byte planar layout** (`[32B lo | 32B hi]`): 32 low bytes <i>a</i><sub>0</sub> followed by 32 high bytes <i>a</i><sub>1</sub>, completely eliminating byte-deinterleaving shuffles inside transforms.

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

**1. 1-XOR Frobenius Automorphism <i>φ</i><sub>8</sub>(<i>a</i>) := <i>a</i><sup>2<sup>8</sup></sup>:** Squaring <i>u</i><sup>2</sup> = <i>u</i> + <i>α</i> repeatedly gives <i>u</i><sup>4</sup> = <i>u</i><sup>2</sup> + <i>α</i><sup>2</sup> = <i>u</i> + <i>α</i> + <i>α</i><sup>2</sup>, and by induction:

```math
u^{2^8} = u + \sum_{r=0}^{7} \alpha^{2^r} = u + \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = u + 1.
```

Since <i>a</i><sub>0</sub><sup>2<sup>8</sup></sup> = <i>a</i><sub>0</sub> and <i>a</i><sub>1</sub><sup>2<sup>8</sup></sup> = <i>a</i><sub>1</sub> for all <i>a</i><sub>0</sub>, <i>a</i><sub>1</sub> ∈ GF(2<sup>8</sup>), the Frobenius conjugate of **any** element costs **one single XOR**:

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

Notice that inverting a 16-bit element reduces to inverting a single 8-bit norm in GF(2<sup>8</sup>)!

**3. Pre-Folded 3-Multiply Karatsuba Constant Multiplication:** Direct expansion of (<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i>)(<i>w</i><sub>0</sub> + <i>w</i><sub>1</sub> <i>u</i>) mod (<i>u</i><sup>2</sup> + <i>u</i> + <i>α</i>) gives:

```math
c_0 = a_0 w_0 \oplus \alpha a_1 w_1, \qquad c_1 = a_0 w_1 \oplus a_1 w_0 \oplus a_1 w_1.
```

For any **constant** twiddle <i>w</i> = <i>w</i><sub>0</sub> + <i>w</i><sub>1</sub> <i>u</i>, precompute three GF(2<sup>8</sup>) constants once during plan setup:

```math
K_0 := w_0, \qquad K_1 := \alpha \cdot w_1, \qquad K_2 := w_0 \oplus w_1.
```

Then for any input <i>a</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i>:

```math
p_0 = a_0 K_0, \qquad p_1 = a_1 K_1, \qquad p_2 = (a_0 \oplus a_1) K_2,
```

```math
c_0 = p_0 \oplus p_1, \qquad c_1 = p_0 \oplus p_2.
```

*Verification:*
- <i>c</i><sub>0</sub> = <i>a</i><sub>0</sub> <i>w</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub> (<i>α</i> <i>w</i><sub>1</sub>) matches directly.
- <i>c</i><sub>1</sub> = <i>a</i><sub>0</sub> <i>w</i><sub>0</sub> ⊕ (<i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>)(<i>w</i><sub>0</sub> ⊕ <i>w</i><sub>1</sub>) = <i>a</i><sub>0</sub> <i>w</i><sub>0</sub> ⊕ <i>a</i><sub>0</sub> <i>w</i><sub>0</sub> ⊕ <i>a</i><sub>0</sub> <i>w</i><sub>1</sub> ⊕ <i>a</i><sub>1</sub> <i>w</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub> <i>w</i><sub>1</sub> = <i>a</i><sub>0</sub> <i>w</i><sub>1</sub> ⊕ <i>a</i><sub>1</sub> <i>w</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub> <i>w</i><sub>1</sub>. ■

This drops every general 16-bit multiply from 4 (or 5 with <i>α</i>) GF(2<sup>8</sup>) multiplies down to **3 GF(2<sup>8</sup>) multiplies + 3 XORs**!

**4. All 15 Sparse `TwiddleKind` Classes:** Because Tr(<i>α</i>) = 1 implies <i>α</i> ∉ {0, 1}, we have <i>α</i><sup>−1</sup> ≠ 1, so <i>w</i><sub>1</sub> = 1 and <i>K</i><sub>1</sub> = <i>α</i> <i>w</i><sub>1</sub> = 1 are mutually exclusive. Every element <i>w</i> ∈ GF(2<sup>16</sup>) falls into one of **15 exact classes** (`TwiddleKind` in `src/internal/core/gf65536_tower.hpp`), saving multiplies whenever any of <i>K</i><sub>0</sub>, <i>K</i><sub>1</sub>, <i>K</i><sub>2</sub> ∈ {0, 1}:

| `TwiddleKind` | Locus in GF(2<sup>16</sup>) | Count | GF(2<sup>8</sup>) Muls / 2B | Extra XORs / 2B | Exact Output (<i>c</i><sub>0</sub>, <i>c</i><sub>1</sub>) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Zero` | <i>w</i><sub>0</sub> = 0, <i>w</i><sub>1</sub> = 0 | 1 | 0 | 0 | (0, 0) |
| `One` | <i>w</i><sub>0</sub> = 1, <i>w</i><sub>1</sub> = 0 | 1 | 0 | 0 | (<i>a</i><sub>0</sub>, <i>a</i><sub>1</sub>) |
| `Subfield` | <i>w</i><sub>1</sub> = 0, <i>w</i><sub>0</sub> ∉ {0, 1} | 254 | **2** | **0** | (<i>a</i><sub>0</sub> <i>K</i><sub>0</sub>, <i>a</i><sub>1</sub> <i>K</i><sub>0</sub>) — **planes decoupled** |
| `ImaginaryUnitW1` | <i>w</i><sub>0</sub> = 0, <i>w</i><sub>1</sub> = 1 | 1 | 1 | 1 | (<i>a</i><sub>1</sub> <i>K</i><sub>1</sub>, <i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>) |
| `ImaginaryUnitK1` | <i>w</i><sub>0</sub> = 0, <i>w</i><sub>1</sub> = <i>α</i><sup>−1</sup> | 1 | 1 | 1 | (<i>a</i><sub>1</sub>, (<i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>) <i>K</i><sub>2</sub>) |
| `Imaginary` | <i>w</i><sub>0</sub> = 0, other <i>w</i><sub>1</sub> | 253 | 2 | 1 | (<i>a</i><sub>1</sub> <i>K</i><sub>1</sub>, (<i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>) <i>K</i><sub>2</sub>) |
| `DiagonalUnit` | <i>w</i><sub>0</sub> = <i>w</i><sub>1</sub> = 1 | 1 | 1 | 1 | (<i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub> <i>K</i><sub>1</sub>, <i>a</i><sub>0</sub>) |
| `DiagonalUnitK1` | <i>w</i><sub>0</sub> = <i>w</i><sub>1</sub> = <i>α</i><sup>−1</sup> | 1 | 1 | 1 | (<i>a</i><sub>0</sub> <i>K</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>, <i>a</i><sub>0</sub> <i>K</i><sub>0</sub>) |
| `Diagonal` | <i>w</i><sub>0</sub> = <i>w</i><sub>1</sub>, other | 253 | 2 | 1 | (<i>p</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub> <i>K</i><sub>1</sub>, <i>p</i><sub>0</sub>) |
| `UnitK0K1` | <i>K</i><sub>0</sub> = 1, <i>K</i><sub>1</sub> = 1 | 1 | 1 | 2 | <i>s</i> = <i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>; (<i>s</i>, <i>a</i><sub>0</sub> ⊕ <i>s</i> <i>K</i><sub>2</sub>) |
| `UnitK1K2` | <i>K</i><sub>1</sub> = 1, <i>K</i><sub>2</sub> = 1 | 1 | 1 | 2 | <i>p</i><sub>0</sub> = <i>a</i><sub>0</sub> <i>K</i><sub>0</sub>, <i>c</i><sub>0</sub> = <i>p</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>; (<i>c</i><sub>0</sub>, <i>c</i><sub>0</sub> ⊕ <i>a</i><sub>0</sub>) |
| `UnitK0` | <i>K</i><sub>0</sub> = 1, general | 253 | 2 | 3 | <i>s</i> = <i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>; (<i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub> <i>K</i><sub>1</sub>, <i>a</i><sub>0</sub> ⊕ <i>s</i> <i>K</i><sub>2</sub>) |
| `UnitK1` | <i>K</i><sub>1</sub> = 1, general | 252 | 2 | 3 | <i>s</i> = <i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>, <i>p</i><sub>0</sub> = <i>a</i><sub>0</sub> <i>K</i><sub>0</sub>; (<i>p</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>, <i>p</i><sub>0</sub> ⊕ <i>s</i> <i>K</i><sub>2</sub>) |
| `UnitK2` | <i>K</i><sub>2</sub> = 1, general | 253 | 2 | 3 | <i>s</i> = <i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>, <i>p</i><sub>0</sub> = <i>a</i><sub>0</sub> <i>K</i><sub>0</sub>; (<i>p</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub> <i>K</i><sub>1</sub>, <i>p</i><sub>0</sub> ⊕ <i>s</i>) |
| `General` | All other <i>w</i> | 64,010 | 3 | 3 | <i>s</i> = <i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>; (<i>p</i><sub>0</sub> ⊕ <i>p</i><sub>1</sub>, <i>p</i><sub>0</sub> ⊕ <i>p</i><sub>2</sub>) |
| **Total** | | **65,536** | | | |

Notice the crucial row **`Subfield`**: multiplying 2 bytes by an GF(2<sup>8</sup>) scalar costs **1.0 GF(2<sup>8</sup>) multiply per byte and 0 overhead XORs**, with zero interaction between the low and high byte planes—identical in cost to pure 8-bit coding!

<a id="sec-2-3"></a>
### 2.3 Degree-4 Iterated Quadratic Tower $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta)`$

To scale past <i>N</i> = 65,536 shards up to <i>N</i> = 16,777,216 (2<sup>24</sup>), Cheetah stacks a second Artin–Schreier extension atop GF(2<sup>16</sup>):

```math
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v] / (v^2 + v + \beta), \qquad \mathrm{Tr}_{\mathbb{F}_{2^{16}}/\mathbb{F}_2}(\beta) = \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\mathrm{hi}(\beta)) = 1.
```

To make the GF(2<sup>8</sup>)-Frobenius <i>φ</i><sub>8</sub>(<i>x</i>) = <i>x</i><sup>2<sup>8</sup></sup> maximally simple, we choose <i>β</i> = <i>b</i><sub>0</sub> + <i>α</i> <i>u</i> such that:

```math
\delta(\beta) := \sum_{r=0}^{7} \beta^{2^r} = u \quad (\mathtt{0x0100}).
```

For Cheetah's default <i>α</i> = <code>0x20</code>, **`b_0 = 0x00`** satisfies <i>δ</i>(<code>0x2000</code>) = <i>u</i> identically, giving the purely imaginary canonical generator:

```math
\beta = \alpha u = \mathtt{0x2000}.
```

Its Frobenius automorphisms are completely explicit:

```math
\phi_8(v) = v^{2^8} = v + \delta(\beta) = v + u, \qquad \phi_{16}(v) = \phi_8^2(v) = (v + u) + (u + 1) = v + 1, \qquad \phi_8^4(x) = x.
```

Writing any 4-byte element as <i>x</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> + <i>a</i><sub>3</sub> <i>u</i> <i>v</i> (<i>a</i><sub><i>i</i></sub> ∈ GF(2<sup>8</sup>)) and noting <i>φ</i><sub>8</sub>(<i>u</i><i>v</i>) = (<i>u</i> + 1)(<i>v</i> + <i>u</i>) = <i>u</i><i>v</i> + <i>v</i> + <i>α</i>:

```math
\phi_8(a_0, a_1, a_2, a_3) = (a_0 \oplus a_1 \oplus \alpha a_3,\; a_1 \oplus a_2,\; a_2 \oplus a_3,\; a_3),
```

```math
\phi_{16}(a_0, a_1, a_2, a_3) = (a_0 \oplus a_2,\; a_1 \oplus a_3,\; a_2,\; a_3).
```

On the 24-dimensional subspace <i>W</i><sub>24</sub> = {<i>a</i><sub>3</sub> = 0} used by Cheetah's `PhiLCH32` (`CHEETAH_ENGINE_TOWER_LCH` for <i>N</i> &gt; 65,536), **both <i>φ</i><sub>8</sub> and <i>φ</i><sub>16</sub> cost zero multiplications**:

```math
\phi_8(a_0 + a_1 u + a_2 v) = (a_0 \oplus a_1) + (a_1 \oplus a_2) u + a_2 v, \qquad s_{16}(x) = x^{2^{16}} + x = a_2 \in \mathbb{F}_{2^8}.
```

---

## 3. Additive FFTs & the Lin–Chung–Han (LCH) Novel Basis

### 3.1 Why Classical Multiplicative FFTs Break in Binary Fields

A classical Cooley–Tukey radix-2 FFT evaluates a polynomial on a multiplicative subgroup of size 2<sup><i>m</i></sup>, which requires 2<sup><i>m</i></sup> to divide the size of the multiplicative group $`\lvert\mathbb{F}^*\rvert`$.

In a binary field GF(2<sup><i>m</i></sup>), however, the multiplicative group has **odd** order:

```math
\lvert\mathbb{F}_{2^8}^*\rvert = 2^8 - 1 = 255 = 3 \cdot 5 \cdot 17, \qquad \lvert\mathbb{F}_{2^{16}}^*\rvert = 2^{16} - 1 = 65{,}535 = 3 \cdot 5 \cdot 17 \cdot 257.
```

There is **no** multiplicative subgroup of size 2, 4, 8, or any power of 2!

In contrast, the **additive** group (GF(2<sup><i>m</i></sup>), ⊕) is an <i>m</i>-dimensional vector space over GF(2) of size 2<sup><i>m</i></sup>. Every <i>j</i>-dimensional GF(2)-subspace <i>V</i><sub><i>j</i></sub> ⊂ GF(2<sup><i>m</i></sup>) has exact power-of-two size | <i>V</i><sub><i>j</i></sub> | = 2<sup><i>j</i></sup>. Building a divide-and-conquer FFT over nested additive subspaces <i>V</i><sub>0</sub> ⊂ <i>V</i><sub>1</sub> ⊂ … ⊂ <i>V</i><sub><i>m</i></sub> was pioneered by [Cantor (1989)](#ref-cantor1989) and [Gao & Mateer (2010)](#ref-gm2010), and brought to its modern, ultra-clean Reed–Solomon form by [Lin, Chung, & Han (2014)](#ref-lch2014) and [Lin, Al-Naffouri, Han, & Chung (2016)](#ref-lch2016).

### 3.2 Subspace Vanishing Polynomials, Cantor Bases & the LCH Novel Basis

Pick an ordered GF(2)-basis (<i>v</i><sub>0</sub>, <i>v</i><sub>1</sub>, …, <i>v</i><sub><i>m</i>−1</sub>) of GF(2<sup><i>m</i></sup>) and an optional affine shift <i>γ</i> ∈ GF(2<sup><i>m</i></sup>). Define the nested subspaces and indexed evaluation points:

```math
V_0 = \{0\}, \qquad V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1}) \quad (\lvert V_j \rvert = 2^j),
```

```math
\omega_c := \gamma \oplus \bigoplus_{j=0}^{m-1} c_j v_j \qquad \text{for } c = \sum_{j=0}^{m-1} c_j 2^j \in [0, 2^m).
```

For each <i>j</i> ∈ {0, …, <i>m</i>}, define the **monic subspace vanishing polynomial**:

```math
s_j(x) := \prod_{u \in V_j} (x - u), \qquad \deg s_j = 2^j.
```

Because <i>V</i><sub><i>j</i></sub> is an GF(2)-subspace, <i>s</i><sub><i>j</i></sub>(<i>x</i>) is **GF(2)-linear** (<i>s</i><sub><i>j</i></sub>(<i>x</i> ⊕ <i>y</i>) = <i>s</i><sub><i>j</i></sub>(<i>x</i>) ⊕ <i>s</i><sub><i>j</i></sub>(<i>y</i>)) and satisfies the exact quadratic recurrence:

```math
s_0(x) = x, \qquad b_j := s_j(v_j) \neq 0, \qquad s_{j+1}(x) = s_j(x)\left(s_j(x) + b_j\right).
```

**Proof of the recurrence:** $`V_{j+1} = V_j \sqcup (v_j + V_j)`$. For <i>u</i> ∈ <i>V</i><sub><i>j</i></sub>, <i>s</i><sub><i>j</i></sub>(<i>u</i>) = 0; for <i>u</i> ∈ <i>v</i><sub><i>j</i></sub> + <i>V</i><sub><i>j</i></sub>, <i>s</i><sub><i>j</i></sub>(<i>u</i>) = <i>s</i><sub><i>j</i></sub>(<i>v</i><sub><i>j</i></sub>) ⊕ <i>s</i><sub><i>j</i></sub>(<i>u</i> ⊕ <i>v</i><sub><i>j</i></sub>) = <i>b</i><sub><i>j</i></sub>. Thus <i>s</i><sub><i>j</i></sub>(<i>x</i>)(<i>s</i><sub><i>j</i></sub>(<i>x</i>) + <i>b</i><sub><i>j</i></sub>) is monic of degree 2<sup><i>j</i>+1</sup> and vanishes at every element of <i>V</i><sub><i>j</i>+1</sub>, so it equals <i>s</i><sub><i>j</i>+1</sub>(<i>x</i>) identically. ■

Differentiating <i>s</i><sub><i>j</i>+1</sub>(<i>x</i>) = <i>s</i><sub><i>j</i></sub>(<i>x</i>)<sup>2</sup> + <i>b</i><sub><i>j</i></sub> <i>s</i><sub><i>j</i></sub>(<i>x</i>) in characteristic 2 (where $`\frac{d}{dx}(s_j(x)^2) = 2 s_j(x) s_j'(x) = 0`$) gives a **constant** formal derivative:

```math
c_j := s_j'(x) = \prod_{k=0}^{j-1} b_k \in \mathbb{F}_{2^m}^* \qquad (c_0 = 1,\;\; c_{j+1} = b_j c_j).
```

**Cantor Basis Specialization ([Cantor, 1989](#ref-cantor1989)):** If we choose <i>v</i><sub>0</sub> = 1 and solve the Artin–Schreier chain:

```math
v_k^2 + v_k = v_{k-1} \qquad (k = 1, \dots, m-1),
```

then by induction <i>s</i><sub><i>j</i></sub>(<i>x</i>) = <i>s</i><sub><i>j</i>−1</sub>(<i>x</i>)<sup>2</sup> + <i>s</i><sub><i>j</i>−1</sub>(<i>x</i>) and **<i>b</i><sub><i>j</i></sub> = 1, <i>c</i><sub><i>j</i></sub> = 1 for every stage <i>j</i>**! In Cheetah's base field `0x11B`, the canonical 8-bit Cantor basis is:

```math
\mathrm{cb}_8 = [\,\mathtt{0x01},\; \mathtt{0xBC},\; \mathtt{0x5C},\; \mathtt{0x0C},\; \mathtt{0xAE},\; \mathtt{0x5A},\; \mathtt{0x0E},\; \mathtt{0x84}\,].
```

Notice that <i>v</i><sub>0</sub> = 1, <i>v</i><sub>1</sub> = <i>ω</i> = <code>0xBC</code> ∈ GF(4), span(<i>v</i><sub>0</sub>, …, <i>v</i><sub>6</sub>) = <i>H</i><sub>0</sub> (all 128 trace-0 elements), and Tr(<i>v</i><sub>7</sub>) = Tr(<code>0x84</code>) = 1.

**The LCH Novel Polynomial Basis ([Lin–Chung–Han, 2014](#ref-lch2014)):** Define the normalized subspace polynomials $`\bar{s}_j(x) := s_j(x) / b_j`$ (so $`\bar{s}_j(v_j) = 1`$, and $`\bar{s}_j = s_j`$ in a Cantor basis). For every integer $`k = \sum_{j=0}^{m-1} k_j 2^j \in [0, 2^m)`$, the <i>k</i>-th **novel basis polynomial** is:

```math
\bar{X}_k(x) := \prod_{j : k_j = 1} \bar{s}_j(x), \qquad \deg \bar{X}_k = k.
```

Because $`\{\bar{X}_k\}_{k=0}^{2^m - 1}`$ has one polynomial of each degree 0, 1, …, 2<sup><i>m</i></sup> − 1, it is a basis for GF(2<sup><i>m</i></sup>)[<i>x</i>]<sub>&lt; 2<sup><i>m</i></sup></sub>—and crucially, **no basis-conversion Taylor preprocessing is needed** during Reed–Solomon encoding/decoding because we keep polynomials directly in the novel basis!

### 3.3 LCH Butterflies: Radix-2, Cantor Radix-4, Depth-1 $`\mathbb{F}_4`$ Radix-4, and Radix-8

Consider evaluating $`P(x) = \sum_{k=0}^{2^{j+1}-1} a_k \bar{X}_k(x)`$ on an affine coset <i>ω</i><sub><i>c</i></sub> + <i>V</i><sub><i>j</i>+1</sub>, split into two half-cosets <i>ω</i><sub><i>c</i></sub> + <i>V</i><sub><i>j</i></sub> and <i>ω</i><sub><i>c</i></sub> + <i>v</i><sub><i>j</i></sub> + <i>V</i><sub><i>j</i></sub>. Write:

```math
P(x) = P_{\text{lo}}(x) + \bar{s}_j(x) \, P_{\text{hi}}(x), \qquad \deg P_{\text{lo}}, \deg P_{\text{hi}} \lt 2^j.
```

Because $`\bar{s}_j`$ vanishes on <i>V</i><sub><i>j</i></sub> and satisfies $`\bar{s}_j(v_j) = 1`$, $`\bar{s}_j(x)`$ is **constant** on each half-coset! Letting $`w := M_j(c) := \bar{s}_j(\omega_c)`$:

- On the left half <i>ω</i><sub><i>c</i></sub> + <i>V</i><sub><i>j</i></sub>: $`\bar{s}_j(x) = w`$, so <i>P</i>(<i>x</i>) = <i>P</i><sub>lo</sub>(<i>x</i>) ⊕ <i>w</i> · <i>P</i><sub>hi</sub>(<i>x</i>).
- On the right half <i>ω</i><sub><i>c</i></sub> + <i>v</i><sub><i>j</i></sub> + <i>V</i><sub><i>j</i></sub>: $`\bar{s}_j(x) = w \oplus 1`$, so <i>P</i>(<i>x</i>) = <i>P</i><sub>lo</sub>(<i>x</i>) ⊕ (<i>w</i> ⊕ 1) <i>P</i><sub>hi</sub>(<i>x</i>) = (<i>P</i><sub>lo</sub>(<i>x</i>) ⊕ <i>w</i> <i>P</i><sub>hi</sub>(<i>x</i>)) ⊕ <i>P</i><sub>hi</sub>(<i>x</i>).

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

**Radix-2 Butterfly:** 1 field multiply + 2 XORs per butterfly (<i>w</i> = 0 ⇒ 0 muls, 1 XOR; <i>w</i> = 1 ⇒ 0 muls, 1 XOR + swap).

**Standard Cantor Radix-4:** Fuses two consecutive stages (2<i>j</i> + 1, 2<i>j</i>) with top twiddle <i>w</i><sub>hi</sub> = <i>M</i><sub>2<i>j</i>+1</sub>(<i>c</i>) and bottom twiddles <i>w</i><sub>0</sub> = <i>M</i><sub>2<i>j</i></sub>(<i>c</i>), <i>w</i><sub>1</sub> = <i>w</i><sub>0</sub> ⊕ <i>ω</i> ($`\omega = \bar{s}_{2j}(v_{2j+1}) \in \{\mathtt{0xBC}, \mathtt{0xBD}\}`$). Cost: **4 field multiplies**, 8 XORs, multiplicative depth 2, halving memory passes vs Radix-2.

**Stage-Decoupled Depth-1 GF(4)-Endomorphism Radix-4 (`Radix4_DecoupledF4`):** Whenever $`\omega = \bar{s}_{2j}(v_{2j+1}) \in \mathbb{F}_4 \setminus \{0, 1\}`$ (true for every stage pair in a Cantor basis!) and <i>b</i><sub>2<i>j</i></sub> = <i>b</i><sub>2<i>j</i>+1</sub> = 1, let $`\mu_0 := \bar{s}_{2j}(\omega_c)`$, <i>k</i><sub>2</sub> := <i>μ</i><sub>0</sub><sup>2</sup> + <i>μ</i><sub>0</sub>, and <i>k</i><sub>3</sub> := <i>μ</i><sub>0</sub> <i>k</i><sub>2</sub>. The 4-point forward transform factors **algebraically** as:

```math
\mathbf{Y} = \mathrm{DFT}_{\mathbb{F}_4}(\omega) \cdot S(\mu_0) \cdot \mathbf{a},
```

```math
S(\mu_0) = \begin{pmatrix} 1 & \mu_0 & k_2 & k_3 \\ 0 & 1 & 0 & k_2 \\ 0 & 0 & 1 & \mu_0 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \qquad
\mathrm{DFT}_{\mathbb{F}_4}(\omega) = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & \omega & 1 & \omega \\ 1 & \omega^2 & 1 & \omega^2 \end{pmatrix}.
```

*Exact Involution Property:* Because <i>S</i>(<i>μ</i><sub>0</sub>) is upper-triangular with ones on the diagonal and (<i>S</i><sup>2</sup>)<sub>0,3</sub> = <i>k</i><sub>3</sub> ⊕ <i>μ</i><sub>0</sub> <i>k</i><sub>2</sub> ⊕ <i>k</i><sub>2</sub> <i>μ</i><sub>0</sub> ⊕ <i>k</i><sub>3</sub> = 0 in characteristic 2, **<i>S</i>(<i>μ</i><sub>0</sub>)<sup>2</sup> = <i>I</i><sub>4</sub>**, so <i>S</i>(<i>μ</i><sub>0</sub>)<sup>−1</sup> = <i>S</i>(<i>μ</i><sub>0</sub>)! Thus the exact inverse is $`\mathbf{a} = S(\mu_0) \cdot \mathrm{DFT}_{\mathbb{F}_4}(\omega)^{-1} \cdot \mathbf{Y}`$.

*Honest Multiply-vs-Depth Tradeoff:*
- At the **<i>μ</i><sub>0</sub> = 0 coset**, <i>S</i>(0) = <i>I</i><sub>4</sub> (0 muls!), so the entire 4-point butterfly reduces to DFT<sub>GF(4)</sub>(<i>ω</i>): **only 1 fixed GF(4) subfield multiply** (<i>ω</i> · (<i>a</i><sub>1</sub> ⊕ <i>a</i><sub>3</sub>)) + 5 XORs.
- On **general non-subfield tower cosets (<i>μ</i><sub>0</sub> ≠ 0)**, <i>S</i>(<i>μ</i><sub>0</sub>) executes **5 parallel general-coefficient field multiplies** (**general-coefficient multiplicative depth 1**), followed by 1 fixed GF(4) subfield multiply by <i>ω</i> inside DFT<sub>GF(4)</sub>(<i>ω</i>) (**total GFNI instruction dependency depth 2**)—costing **17 GF(2<sup>8</sup>) multiplies** in GF(2<sup>16</sup>) versus **12 GF(2<sup>8</sup>) multiplies** (4 tower products) for Standard Cantor Radix-4! Accordingly, Cheetah dispatches `Radix4_DecoupledF4` strictly when `(f4_omega[st] != 0) && (mu0 == 0 || is_subfield)` (capturing the 1-mul <i>μ</i><sub>0</sub> = 0 coset and pure-subfield blocks), and dispatches zero-spill `Radix4_Cantor` on all general non-subfield tower stages (`regime2b_tower_lch.cpp`, `regime2b_kernels_gfni.cpp`).

**Fused Radix-8 (`Radix8`):** Fuses **3 consecutive stages** (8 points, 12 multiplies, 24 XORs) inside a single register-resident loop—cutting cache/memory traffic by **3×** versus Radix-2! In pure GF(2<sup>8</sup>), all 8 data vectors fit comfortably in 16 vector registers with zero register spills.

### 3.4 Zero-Multiply Formal Derivative in the Novel Basis

Because $`\bar{s}_j'(x) = \delta_j := c_j / b_j`$ is a nonzero constant in characteristic 2, differentiating any polynomial $`P(x) = \sum_{k=0}^{2^m - 1} a_k \bar{X}_k(x)`$ applies the product rule to each factor $`\bar{s}_j(x)`$:

```math
P'(x) = \sum_{k=0}^{2^m - 1} \left(\bigoplus_{\substack{j : k_j = 0 \\ k \oplus 2^j \lt 2^m}} \delta_j \cdot a_{k \oplus 2^j}\right) \bar{X}_k(x).
```

For **any Cantor basis**, <i>δ</i><sub><i>j</i></sub> = 1 for all <i>j</i>, so the formal derivative costs **ZERO multiplications** (pure XOR accumulation)!

### 3.5 Two-Profile Zero-`MidRateFull` Layout, Spillover Block-0 Interpolation & Unified Alg 4 / Alg 5

Earlier LCH codecs fell back to a slow full-parent <i>O</i>(<i>N</i> log <i>N</i>) path (`MidRateFull`) whenever a non-power-of-two rate near field capacity <i>C</i> = 2<sup><i>m</i></sup> satisfied both nextpow2(<i>R</i>) + <i>K</i> &gt; <i>C</i> and nextpow2(<i>K</i>) + <i>R</i> &gt; <i>C</i> (for example, 200 + 50 in GF(2<sup>8</sup>), 43,690 + 21,846 or 62,914 + 2,622 in GF(2<sup>16</sup>), or 11,184,810 + 5,592,406 in GF(2<sup>32</sup>)).

Cheetah eliminates `MidRateFull` completely across **all three** LCH engines—**`Regime1`** (GF(2<sup>8</sup>), <i>C</i> = 256), **`PhiLCH16`** (GF(2<sup>16</sup>), <i>C</i> = 65,536), and **`PhiLCH32`** (GF(2<sup>32</sup>), effective capacity <i>C</i> = 2<sup>22</sup> for <i>N</i> ≤ 2<sup>22</sup> and <i>C</i> = 2<sup>24</sup> for 2<sup>22</sup> &lt; <i>N</i> ≤ 2<sup>24</sup>)—and across all 6 CPU ISAs! Every valid (<i>K</i>, <i>R</i>) with <i>K</i> + <i>R</i> ≤ <i>C</i> maps cleanly to **one of two block-structured profiles** (`HighRate` or `LowRate`), each with an optional **Spillover Block-0** sub-mode whenever shards overflow the bulk blocks:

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

**Feasibility Invariant:** Whenever spill &gt; 0, we must have <i>N</i><sub>par</sub> = <i>C</i>. In HighRate, <i>K</i> + <i>R</i> ≤ <i>C</i> ⇒ spill = <i>K</i> − (<i>C</i> − <i>T</i>) = (<i>K</i> + <i>R</i> − <i>C</i>) + (<i>T</i> − <i>R</i>) ≤ <i>d</i>. Dually in LowRate, spill = <i>R</i> − (<i>C</i> − <i>T</i>) = (<i>K</i> + <i>R</i> − <i>C</i>) + (<i>T</i> − <i>K</i>) ≤ <i>d</i>. Therefore the overflow shards **always** fit inside the <i>d</i> spare slots of Block 0!

#### Systematic Encode (Zero-Spillover & Spillover Block-0 Interpolation)

**1. Zero-Spillover HighRate (<i>O</i>(<i>N</i> log <i>R</i>) payload transforms):** Since deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>T</i>, the top <i>T</i> novel-basis coefficients vanish identically, giving the block-sum conservation identity:

```math
\bigoplus_{b=0}^{B-1} \mathrm{IFFT}_b(\text{block}_b) = 0 \implies \mathrm{IFFT}_0(\text{parity}) = \bigoplus_{b=1}^{B-1} \mathrm{IFFT}_b(\text{data}_b).
```

One output-pruned size-<i>T</i> FFT<sub>0</sub> emits all <i>R</i> parity shards.

**2. Spillover HighRate (<i>O</i>(<i>N</i> log <i>R</i>) payload transforms + Static Block-0 Solver):** Write <i>t</i> := log<sub>2</sub> <i>T</i> and <i>n</i> := log<sub>2</sub> <i>N</i><sub>par</sub> so that | <i>V</i><sub><i>t</i></sub> | = 2<sup><i>t</i></sup> = <i>T</i> and | <i>V</i><sub><i>n</i></sub> | = 2<sup><i>n</i></sup> = <i>N</i><sub>par</sub>. Because deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>R</i> = (<i>B</i> − 1)<i>T</i> + <i>d</i>, the block-sum polynomial no longer vanishes—instead, the residual Δ(<i>x</i>) := <i>P</i>|<sub><i>γ</i> ⊕ <i>V</i><sub><i>t</i></sub></sub>(<i>x</i>) ⊕ <i>h</i><sub>0</sub>(<i>x</i>) has exact degree **deg Δ &lt; <i>d</i>**!
- Step 1: Accumulate bulk data blocks identically to Zero-Spillover: $`h_{\text{acc}} = \bigoplus_{b=1}^{B-1} \mathrm{IFFT}_b(\text{bulk\_data}_b)`$, then compute <i>h</i><sub>0</sub> = FFT<sub>0</sub>(<i>h</i><sub>acc</sub>) on all <i>T</i> points of Block 0.
- Step 2: Form the <i>d</i> discrepancies on [<i>R</i>, <i>T</i>): <i>δ</i><sub><i>j</i></sub> = <i>h</i><sub>0</sub>[<i>R</i> + <i>j</i>] ⊕ (data[bulk&#95;k + <i>j</i>] if <i>j</i> &lt; spill else 0) for <i>j</i> ∈ [0, <i>d</i>).
- Step 3: Interpolate the unique degree-&lt; <i>d</i> polynomial Δ(<i>x</i>) from {<i>ω</i><sub><i>R</i></sub>, …, <i>ω</i><sub><i>T</i>−1</sub>} onto {<i>ω</i><sub>0</sub>, …, <i>ω</i><sub><i>R</i>−1</sub>} using one of two precomputed static solvers selected at plan setup:

*Static `Cauchy`* (selected whenever <i>d</i> ≤ 32 and <i>R</i> · <i>d</i> ≤ 131,072): multiply <i>δ</i> by the precomputed <i>R</i> × <i>d</i> Lagrange interpolation matrix (note <i>d</i> = 1 ⇒ <i>C</i><sub><i>i</i>, 0</sub> ≡ 1, pure XOR!):

```math
P(\omega_i) = h_0[i] \;\oplus\; \bigoplus_{j=0}^{d-1} C_{i, j}\,\delta_j, \qquad C_{i, j} = \frac{\prod_{l=0}^{d-1}(\omega_i \oplus \omega_{R+l})}{(\omega_i \oplus \omega_{R+j})\prod_{l \neq j}(\omega_{R+j} \oplus \omega_{R+l})}.
```

*Static Size-<i>T</i> `MiniLCH`* (otherwise): using a static Block-0 locator $`\Lambda_{\text{mini}}(x) = \prod_{i=0}^{R-1}(x - \omega_i)`$ precomputed once at plan setup (`mini_lam_surv[0..d-1]` and `mini_inv_lam_d[0..R-1]`), weight <i>W</i>[<i>R</i> + <i>j</i>] = <i>δ</i><sub><i>j</i></sub> · Λ<sub>mini</sub>(<i>ω</i><sub><i>R</i>+<i>j</i></sub>) (<i>W</i>[0..<i>R</i> − 1] = 0), run <i>w</i><sub><i>c</i></sub> = IFFT<sub>0</sub>(<i>W</i>), pure-XOR formal derivative <i>w</i>′<sub><i>c</i></sub>, and <i>e</i><sub><i>v</i></sub> = FFT<sub>0</sub>(<i>w</i>′<sub><i>c</i></sub>), giving <i>P</i>(<i>ω</i><sub><i>i</i></sub>) = <i>h</i><sub>0</sub>[<i>i</i>] ⊕ <i>e</i><sub><i>v</i></sub>[<i>i</i>] · Λ′<sub>mini</sub>(<i>ω</i><sub><i>i</i></sub>)<sup>−1</sup>.

**3. Zero-Spillover & Spillover Dual LowRate (<i>O</i>(<i>N</i> log <i>K</i>) payload transforms):**
- When spill = 0: pad Block 0 with shortened zeros on [<i>K</i>, <i>T</i>), run one input-pruned IFFT<sub>0</sub>, and evaluate FFT<sub><i>b</i></sub> across bulk parity blocks <i>b</i> = 1, …, <i>B</i> − 1.
- When spill &gt; 0: first interpolate the unique degree-&lt; <i>K</i> polynomial <i>P</i> from [0, <i>K</i>) onto the <i>d</i> = <i>T</i> − <i>K</i> slots [<i>K</i>, <i>T</i>) via static `Cauchy` (<i>d</i> ≤ 32 and <i>K</i> · <i>d</i> ≤ 131,072) or static size-<i>T</i> `MiniLCH`; emit the spill spillover parities directly from <i>b</i><sub>0</sub>[<i>K</i> … <i>K</i> + spill − 1]; then run coeffs = IFFT<sub>0</sub>(<i>b</i><sub>0</sub>) and evaluate FFT<sub><i>b</i></sub>(coeffs) on bulk parity blocks <i>b</i> ≥ 1.

#### Theorem — Unified Zero-Virtual-Padding Algorithm 5 (HighRate) & Dual Algorithm 4 (LowRate)

Earlier implementations of [Chen et al. (2026)](#ref-it2026) Algorithm 5 padded the erasure set with virtual erasures up to exact size <i>T</i> so deg Λ = <i>T</i>. Cheetah's unified formulation eliminates **all** virtual padding while handling Zero-Spillover, Spillover Block-0, and `CHEETAH_DECODE_ALL` in a single proof.

**Theorem (Unified Zero-Virtual-Padding Alg 5 — HighRate):** Let <i>t</i> := log<sub>2</sub> <i>T</i>, <i>n</i> := log<sub>2</sub> <i>N</i><sub>par</sub>, and let $`\mathcal{E} \subset [0, N_{\text{par}})`$ index the exact parent erasure points in <i>W</i> := <i>γ</i> ⊕ <i>V</i><sub><i>n</i></sub> (| <i>V</i><sub><i>n</i></sub> | = 2<sup><i>n</i></sup> = <i>N</i><sub>par</sub>) with **no virtual erasures**:
- Zero-Spillover: $`\mathcal{E} = \mathcal{E}_{\text{par}} \cup [R, T) \cup \mathcal{E}_{\text{bulk}}`$, so $`\lvert\mathcal{E}\rvert = e_{\text{actual}} + (T - R) \le T`$.
- Spillover: $`\mathcal{E} = \mathcal{E}_{\text{par}} \cup \mathcal{E}_{\text{spill}} \cup \mathcal{E}_{\text{bulk}}`$, so $`\lvert\mathcal{E}\rvert = e_{\text{actual}} \le R \le T`$.

Define $`\Lambda(x) := \prod_{e \in \mathcal{E}}(x - \omega_e)`$ ($`\deg \Lambda = \lvert\mathcal{E}\rvert`$). Let $`\tilde{f}_b`$ equal <i>P</i> on surviving points of block <i>b</i> ≥ 1 and 0 on erased/shortened points; accumulate $`h_{\text{later}} = \bigoplus_{b=1}^{B-1}\mathrm{IFFT}_b(\tilde{f}_b)`$ and evaluate <i>h</i><sub>0</sub> = FFT<sub>0</sub>(<i>h</i><sub>later</sub>). Let <i>F</i>(<i>x</i>) be the unique polynomial of degree &lt; <i>N</i><sub>par</sub> − <i>T</i> matching $`\tilde{f}_b`$ on blocks 1 … <i>B</i> − 1 and <i>h</i><sub>0</sub> on Block 0, and set <i>R</i>(<i>x</i>) := <i>P</i>(<i>x</i>) ⊕ <i>F</i>(<i>x</i>).

**1. Exact Quotient Bound (Zero Virtual Padding):** By construction, <i>R</i>(<i>ω</i><sub><i>c</i></sub>) = 0 at every surviving point outside Block 0, while Λ(<i>ω</i><sub><i>c</i></sub>) = 0 at every erased point. Hence <i>Z</i>(<i>x</i>) := <i>R</i>(<i>x</i>)Λ(<i>x</i>) vanishes on **all** of <i>W</i> ∖ (<i>γ</i> ⊕ <i>V</i><sub><i>t</i></sub>) (| <i>V</i><sub><i>t</i></sub> | = 2<sup><i>t</i></sup> = <i>T</i>), so <i>U</i>(<i>x</i>) := <i>s</i><sub><i>n</i></sub>(<i>x</i> ⊕ <i>γ</i>) / <i>s</i><sub><i>t</i></sub>(<i>x</i> ⊕ <i>γ</i>) (degree <i>N</i><sub>par</sub> − <i>T</i>) divides <i>Z</i>(<i>x</i>): write <i>Z</i>(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>). Counting degrees in **both** modes:
- Zero-Spillover: deg <i>R</i> &lt; <i>N</i><sub>par</sub> − <i>T</i> and deg Λ ≤ <i>T</i> ⇒ deg <i>Q</i> = deg <i>R</i> + deg Λ − (<i>N</i><sub>par</sub> − <i>T</i>) &lt; <i>T</i>.
- Spillover: deg <i>R</i> &lt; <i>N</i><sub>par</sub> − <i>R</i> and deg Λ ≤ <i>R</i> ⇒ deg <i>Q</i> = deg <i>R</i> + deg Λ − (<i>N</i><sub>par</sub> − <i>T</i>) &lt; (<i>N</i><sub>par</sub> − <i>R</i>) + <i>R</i> − (<i>N</i><sub>par</sub> − <i>T</i>) = <i>T</i>.

Thus **deg <i>Q</i> &lt; <i>T</i> identically without any virtual padding!**

**2. Block-0 Recovery of <i>Z</i><sub>0</sub>(<i>x</i>) := <i>U</i><sub>0</sub> · <i>Q</i>(<i>x</i>):** Because <i>s</i><sub><i>n</i></sub>(<i>x</i> ⊕ <i>γ</i>) = <i>U</i>(<i>x</i>) <i>s</i><sub><i>t</i></sub>(<i>x</i> ⊕ <i>γ</i>) and <i>s</i><sub><i>n</i></sub>′(<i>x</i>) = <i>c</i><sub><i>n</i></sub>, <i>s</i><sub><i>t</i></sub>′(<i>x</i>) = <i>c</i><sub><i>t</i></sub>, evaluating <i>U</i>(<i>x</i>) on Block 0 (<i>γ</i> ⊕ <i>V</i><sub><i>t</i></sub>, where <i>s</i><sub><i>t</i></sub>(<i>x</i> ⊕ <i>γ</i>) = 0) gives the nonzero constant <i>U</i><sub>0</sub> = <i>c</i><sub><i>n</i></sub> / <i>c</i><sub><i>t</i></sub>. Therefore <i>z</i><sub>eval0</sub>(<i>ω</i><sub><i>i</i></sub>) := (<i>f</i><sub>0</sub>[<i>i</i>] ⊕ <i>h</i><sub>0</sub>[<i>i</i>])Λ(<i>ω</i><sub><i>i</i></sub>) (zero on $`\mathcal{E}`$ and with <i>f</i><sub>0</sub>[<i>i</i>] = 0 on shortened zeros [<i>R</i> + spill, <i>T</i>)) equals <i>Z</i><sub>0</sub>(<i>ω</i><sub><i>i</i></sub>) at all <i>T</i> points of Block 0, and `z = IFFT_0(z_eval0)` recovers <i>Z</i><sub>0</sub>(<i>x</i>) identically!

**3. Bulk Recovery (<i>b</i> ≥ 1):** At any erased bulk coordinate <i>ω</i><sub><i>c</i></sub> = <i>γ</i> ⊕ (<i>ω</i><sub><i>c</i></sub> ⊕ <i>ω</i><sub>0</sub>) in block <i>b</i> ≥ 1, <i>s</i><sub><i>t</i></sub>(<i>x</i> ⊕ <i>γ</i>) equals the nonzero constant <i>s</i><sub><i>t</i></sub>(<i>ω</i><sub><i>b</i><i>T</i></sub> ⊕ <i>ω</i><sub>0</sub>) (strictly using the **subspace** point <i>ω</i><sub><i>b</i><i>T</i></sub> ⊕ <i>ω</i><sub>0</sub> so arbitrary affine shifts <i>γ</i> ≠ 0 work identically!). Differentiating <i>U</i>(<i>x</i>) <i>s</i><sub><i>t</i></sub>(<i>x</i> ⊕ <i>γ</i>) = <i>s</i><sub><i>n</i></sub>(<i>x</i> ⊕ <i>γ</i>) at <i>ω</i><sub><i>c</i></sub> (where <i>U</i>(<i>ω</i><sub><i>c</i></sub>) = 0) yields <i>U</i>′(<i>ω</i><sub><i>c</i></sub>) = <i>c</i><sub><i>n</i></sub> / <i>s</i><sub><i>t</i></sub>(<i>ω</i><sub><i>b</i><i>T</i></sub> ⊕ <i>ω</i><sub>0</sub>). Differentiating <i>R</i>(<i>x</i>)Λ(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>) at <i>ω</i><sub><i>c</i></sub> (where Λ(<i>ω</i><sub><i>c</i></sub>) = <i>U</i>(<i>ω</i><sub><i>c</i></sub>) = 0) gives <i>R</i>(<i>ω</i><sub><i>c</i></sub>)Λ′(<i>ω</i><sub><i>c</i></sub>) = <i>U</i>′(<i>ω</i><sub><i>c</i></sub>) <i>Q</i>(<i>ω</i><sub><i>c</i></sub>) = (<i>c</i><sub><i>t</i></sub> / <i>s</i><sub><i>t</i></sub>(<i>ω</i><sub><i>b</i><i>T</i></sub> ⊕ <i>ω</i><sub>0</sub>)) <i>Z</i><sub>0</sub>(<i>ω</i><sub><i>c</i></sub>), whence:

```math
P(\omega_c) = \frac{c_t}{s_t(\omega_{bT} \oplus \omega_0)} \cdot \frac{\mathrm{FFT}_b(z)(\omega_c)}{\Lambda'(\omega_c)} \qquad (\omega_c \in \mathcal{E}_{\text{bulk}}).
```

**4. Block-0 Recovery (Erased Spillover Data & Erased Parities, Zero Re-Encode Pass):** At any erased Block-0 coordinate $`\omega_i \in (\gamma \oplus V_t) \cap \mathcal{E}`$, we have Λ(<i>ω</i><sub><i>i</i></sub>) = 0 ⇒ <i>Q</i>(<i>ω</i><sub><i>i</i></sub>) = 0, which kills the <i>U</i>′(<i>ω</i><sub><i>i</i></sub>) <i>Q</i>(<i>ω</i><sub><i>i</i></sub>) product-rule term identically! Differentiating <i>R</i>(<i>x</i>)Λ(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>) at <i>ω</i><sub><i>i</i></sub> therefore yields <i>R</i>(<i>ω</i><sub><i>i</i></sub>)Λ′(<i>ω</i><sub><i>i</i></sub>) = <i>U</i><sub>0</sub> <i>Q</i>′(<i>ω</i><sub><i>i</i></sub>) = <i>Z</i><sub>0</sub>′(<i>ω</i><sub><i>i</i></sub>):

```math
P(\omega_i) = \frac{\mathrm{FFT}_0(z')(\omega_i)}{\Lambda'(\omega_i)} \oplus h_0(\omega_i) \qquad (\omega_i \in (\gamma \oplus V_t) \cap \mathcal{E}).
```

Under `CHEETAH_DECODE_DATA_ONLY` with no erased spillover data, `z'` and FFT<sub>0</sub>(<i>z</i>′) are skipped completely! When all bulk data shards are erased (`!acc_init`, e.g. full-data burst loss), <i>h</i><sub>0</sub> ≡ 0, so Cheetah skips the forward FFT<sub>0</sub>(<i>h</i><sub>later</sub>) completely (**`-33%`** total transform work). ■

**Unified Dual LowRate Alg 4 + Clean-Block Fastpath + Zero-Re-Encode `CHEETAH_DECODE_ALL`:**
- **Clean-Block Fastpath:** Before computing any locator, if **any** full bulk parity block <i>b</i><sup>&#42;</sup> ≥ 1 has zero erasures, `coeffs = IFFT_{b^*}(par_{b^*})` recovers the entire polynomial <i>P</i> directly: FFT<sub>0</sub>(coeffs) restores all lost data and spillover parities, and FFT<sub><i>b</i></sub>(coeffs) on dirty parity blocks restores all lost bulk parities with **zero FWHT and zero locator scaling**.
- **General Unified Alg 4:** Mark $`\mathcal{E}`$ as erased data [0, <i>K</i>), erased bulk parities [<i>T</i>, <i>T</i> + bulk&#95;r), and (under Spillover) erased spillover parities [<i>K</i>, <i>K</i> + spill) plus punctured [<i>K</i> + spill, <i>T</i>) (or under Zero-Spillover, punctured [<i>T</i> + <i>R</i>, <i>N</i><sub>par</sub>)). In both modes deg(<i>P</i> · Λ) &lt; <i>N</i><sub>par</sub>:
  - Zero-Spillover: deg <i>P</i> &lt; <i>T</i> and $`\lvert\mathcal{E}\rvert \le N_{\text{par}} - T`$.
  - Spillover: deg <i>P</i> &lt; <i>K</i> and $`\lvert\mathcal{E}\rvert \le N_{\text{par}} - K`$.
  Accumulating $`g = \frac{d}{dx}\mathrm{IFFT}_0(y_0) \oplus \bigoplus_{b \ge 1} \frac{c_t}{s_t(\omega_{bT} \oplus \omega_0)} \mathrm{IFFT}_b(y_b)`$ recovers every erased data shard via <i>P</i>(<i>ω</i><sub><i>e</i></sub>) = FFT<sub>0</sub>(<i>g</i>)(<i>ω</i><sub><i>e</i></sub>) / Λ′(<i>ω</i><sub><i>e</i></sub>). Under `CHEETAH_DECODE_ALL`, evaluating FFT<sub>0</sub>(<i>g</i>) across all <i>T</i> Block-0 coordinates recovers erased spillover parities **and** punctured Block-0 slots simultaneously, so `coeffs = IFFT_0(b_0)` followed by FFT<sub><i>b</i></sub>(coeffs) on dirty parity blocks restores all lost bulk parities with **zero re-run of Cauchy or MiniLCH**!

#### 1-Erasure Pure-XOR Fastpath (`has_zero_punctured`)

Whenever the parent domain contains **zero permanently punctured coordinates** (`has_zero_punctured`: in HighRate, `has_spillover || (R == T)`; in LowRate, `has_spillover ? (K + R == N_par) : (T + R == N_par)`), every non-shard coordinate in <i>W</i> = <i>γ</i> ⊕ <i>V</i><sub><i>n</i></sub> (<i>n</i> = log<sub>2</sub> <i>N</i><sub>par</sub>) is a shortened zero and deg <i>P</i> &lt; <i>N</i><sub>par</sub> − 1. Because the leading novel-basis coefficient $`a_{N_{\text{par}} - 1} = \bigoplus_{c=0}^{N_{\text{par}} - 1} P(\omega_c)`$ vanishes identically:

```math
\bigoplus_{j=0}^{K-1} D_j \;\oplus\; \bigoplus_{r=0}^{R-1} P_r = 0.
```

Hence any single lost shard (data **or** parity) is recovered immediately via pure XOR (`raid5_xor_batch_avx2`) with **zero field multiplications, zero FWHT, and zero FFTs**!

<a id="sec-3-6"></a>
### 3.6 Fast $`O(N_{\text{par}} \log N_{\text{par}})`$ FWHT Erasure Locator

Naively evaluating $`\Lambda(\omega_i) = \prod_{e \in \mathcal{E}} (\omega_i \oplus \omega_e)`$ and $`\Lambda'(\omega_e) = \prod_{e' \in \mathcal{E} \setminus \{e\}} (\omega_e \oplus \omega_{e'})`$ for all <i>i</i> ∈ [0, <i>N</i><sub>par</sub>) takes <i>O</i>(<i>N</i><sub>par</sub> · <i>E</i>) operations—which at <i>N</i><sub>par</sub> = 65,536, <i>E</i> = 16,384 would be 10<sup>9</sup> scalar operations!

Using discrete logarithms in the cyclic multiplicative group GF(2<sup><i>m</i></sup>)<sup>×</sup> (of order <i>q</i> − 1 = 2<sup><i>m</i></sup> − 1), products become sums modulo 2<sup><i>m</i></sup> − 1:

```math
\log \Lambda(\omega_i) \equiv \sum_{e \in \mathcal{E}} \log(\omega_i \oplus \omega_e) \pmod{2^m - 1}.
```

Because <i>ω</i><sub><i>i</i></sub> ⊕ <i>ω</i><sub><i>e</i></sub> = <i>ω</i><sub><i>i</i> ⊕ <i>e</i></sub> ⊕ <i>γ</i> (for <i>γ</i> = 0, simply <i>ω</i><sub><i>i</i> ⊕ <i>e</i></sub>), this sum is an exact **XOR-convolution** on GF(2)<sup><i>n</i></sup> (<i>N</i><sub>par</sub> = 2<sup><i>n</i></sup>) between the erasure indicator vector $`\mathbf{1}_{\mathcal{E}}[e] \in \{0, 1\}`$ and the subspace logarithm kernel <i>L</i>[<i>d</i>] = log(<i>ω</i><sub><i>d</i></sub> ⊕ <i>ω</i><sub>0</sub>) (<i>L</i>[0] := 0)!

A length-2<sup><i>n</i></sup> **Fast Walsh–Hadamard Transform (FWHT)** over the ring ℤ / (2<sup><i>m</i></sup> − 1)ℤ diagonalizes XOR-convolution in <i>O</i>(<i>N</i><sub>par</sub> log <i>N</i><sub>par</sub>) integer additions/subtractions, using the exact modular inverse of 2<sup><i>n</i></sup>:

```math
2^n \cdot 2^{m - n} = 2^m \equiv 1 \pmod{2^m - 1} \implies (2^n)^{-1} \equiv 2^{m - n} \pmod{2^m - 1}.
```

Therefore Λ(<i>ω</i><sub><i>i</i></sub>) for all surviving <i>i</i> **and** Λ′(<i>ω</i><sub><i>e</i></sub>) for all erased <i>e</i> emerge simultaneously from **one** forward FWHT of $`\mathbf{1}_{\mathcal{E}}`$, one pointwise product modulo 2<sup><i>m</i></sup> − 1 against the pre-transformed kernel $`\widehat{L}`$, and one inverse FWHT scaled by 2<sup><i>m</i>−<i>n</i></sup> mod (2<sup><i>m</i></sup> − 1)!

**4-Branch Coset-Partitioned Locator & Tang–Han–Chen Polynomial Bridge (Native GFNI `PhiLCH16`, `v2.0.0`):** While native and portable `Regime 1` run full-parent FWHTs, portable `PhiLCH16` takes a direct-sum fastpath for <i>E</i> ≤ 16 or <i>N</i><sub>par</sub> ≤ 16 (`portable_codecs.cpp:3677`) before falling back to full-parent FWHT, and `PhiLCH32` builds its general locator via a monic subproduct tree (Section 4.4), native GFNI **`PhiLCH16`** (`eval_locator_logs_impl` in `src/internal/regime2b/regime2b_tower_lch.cpp:779–1182`, for <i>N</i><sub>par</sub> ≥ 64) runs a single-pass AVX2 size-32 coset occupancy scan (`scan_erased_cosets32_avx2`) and dispatches across four exact branches according to the **parent-mask** erasure count <i>E</i> and coset density:

1. **Branch A — Size-32 Dense-Coset Closed-Form + Signed Residual:** Counting every size-32 coset with &gt; 16 erasures (`full32_cnt`), whenever full32&#95;cnt &gt; 0, the total signed residual res<sub>tot</sub> ≤ 32, and residual work stays within the FWHT budget, evaluates the <i>s</i><sub>5</sub> / <i>c</i><sub>5</sub> coset kernel (`coset32_phi_log`, or a length-<i>N</i><sub>par</sub>/32 FWHT via `coset32_phi_walsh` when full32&#95;cnt &gt; 8) plus ≤ 32 signed XOR-log residual updates (`pos_e`/`neg_e`), skipping untouched bulk cosets in `HighRate` mode.
2. **Branch B — Direct Vectorized XOR-Log Sum:** For tiny parent-mask erasure counts (<i>E</i> ≤ 12 … 24, depending on `HighRate` vs full mode and <i>T</i>/<i>N</i><sub>par</sub>), accumulates `subspace_log[i ^ e]` directly via AVX2 (`add_subspace_log_xor_avx2`).
3. **Branch C — Tang–Han–Chen <i>O</i>(<i>N</i><sub>par</sub> log <i>B</i>) Coset-Partitioned Polynomial Bridge ([Tang, Han & Chen, 2026](#ref-thc2026)):** Active when <i>E</i> ≤ 512, <i>B</i> = 2<sup><i>τ</i></sup> := max(16, next&#95;pow2(<i>E</i>)) ≤ min(512, <i>N</i><sub>par</sub>/64), and 64 <i>B</i> bytes of caller scratch are supplied whenever <i>B</i> &gt; 64:
   - Evaluates Λ on Coset 0 (`[0, B)`) via a size-<i>B</i> L1-hot FWHT if all erasures lie in Coset 0 and <i>E</i> &gt; 16, or direct AVX2 XOR-log sum otherwise;
   - Interpolates $`\hat{\Lambda}(X) = \Lambda(X) \oplus \mathbf{1}_{E=B}\,s_{\tau}(X \oplus \gamma)`$ (deg &lt; <i>B</i>) via size-<i>B</i> LCH-IFFT;
   - Computes the exact novel-basis formal derivative Λ′(<i>X</i>) (in the unit-derivative basis, coefficient <i>r</i> XORs `poly[r | (1 << j)]` across every clear bit <i>j</i> &lt; <i>τ</i>, plus <i>c</i>[<i>τ</i>] in coefficient 0 when <i>E</i> = <i>B</i>);
   - Evaluates Λ on needed cosets (`Block 0` cosets only in `HighRate` mode, or all <i>N</i><sub>par</sub>/<i>B</i> cosets) and Λ′ **strictly on dirty cosets** via 32-coset-wide planar VEX GFNI LCH-FFT batches (`lch_eval_cosets32_gfni`).
4. **Branch D — Vectorized L1-Blocked Mod-65535 FWHT Fallback:** General <i>O</i>(<i>N</i><sub>par</sub> log <i>N</i><sub>par</sub>) AVX2 mod-65535 FWHT (`fwht_mod_65535_from_u8_avx2`, fusing `dist = 1..16` with empty-tile pruning).

### 3.7 Zero-FWHT Fastpaths & Sparse-Block `tw ^ 1` Subtree-Skipping FFT

Cheetah layers three exact algebraic accelerations onto its LCH engines (`Regime1`, `PhiLCH16`, and `PhiLCH32`):

#### 1. Wider Zero-FWHT Barycentric & Dual-Lagrange Streaming ($`1 \le E_d \le 16`$ in `PhiLCH16`, $`1 \le E_d \le 12`$ in `Regime1`, Dual-Lagrange + Barycentric in `PhiLCH32`)

When <i>e</i><sub><i>d</i></sub> data shards are erased (1 ≤ <i>e</i><sub><i>d</i></sub> ≤ 16 in `PhiLCH16`, 1 ≤ <i>e</i><sub><i>d</i></sub> ≤ 12 in `Regime1`, or 1 ≤ <i>e</i><sub><i>d</i></sub> ≤ 4 zero-spillover in `PhiLCH32` when recovering data only or with zero parity losses) and ≥ <i>e</i><sub><i>d</i></sub> parity shards survive, let $`\mathcal{C}_{\text{lost}} = \{c_0, \dots, c_{e_d - 1}\}`$ be the lost data coordinates and pick <i>e</i><sub><i>d</i></sub> surviving parity coordinates $`\mathcal{C}_{\text{psurv}} = \{p_0, \dots, p_{e_d - 1}\}`$. Across **all 4 layout modes** (HighRate/LowRate × Zero-Spillover/Spillover), define the exact static message domain $`\mathcal{B}`$ (`[T, N_par)` for HighRate Zero-Spillover, `[R, N_par)` for HighRate Spillover, `[0, T)` for LowRate Zero-Spillover, and `[0, K)` for LowRate Spillover). Precomputing the static weight logs $`W[c] = \sum_{j \in \mathcal{B} \setminus \{c\}} \log(\omega_c \oplus \omega_j) \pmod{q - 1}`$ once at plan setup (where <i>q</i> = 2<sup>8</sup> or 2<sup>16</sup>), the exact Lagrange weight <i>ℓ</i><sub><i>m</i>, <i>s</i></sub> from any surviving shard <i>c</i><sub><i>s</i></sub> to any lost data shard <i>c</i><sub><i>m</i></sub> requires only <i>O</i>(<i>e</i><sub><i>d</i></sub>) modular additions (zero runtime FWHT!):

```math
\log N_m = W[c_m] + \sum_{u=0}^{e_d - 1} \log(\omega_{c_m} \oplus \omega_{p_u}) - \sum_{d \neq m} \log(\omega_{c_m} \oplus \omega_{c_d}) \pmod{q - 1},
```

```math
\log D_s = W[c_s] + \sum_{u : p_u \neq c_s} \log(\omega_{c_s} \oplus \omega_{p_u}) - \sum_{d=0}^{e_d - 1} \log(\omega_{c_s} \oplus \omega_{c_d}) \pmod{q - 1},
```

```math
\ell_{m, s} = \exp\left(\log N_m - \log D_s - \log(\omega_{c_m} \oplus \omega_{c_s}) \bmod (q - 1)\right).
```

To sustain **1.0× DRAM read traffic** even up to <i>e</i><sub><i>d</i></sub> = 12 in `Regime 1` and <i>e</i><sub><i>d</i></sub> = 16 in `PhiLCH16`, Cheetah precomputes `log_N[0..e_d-1]` (on the stack in `PhiLCH16` one-shot decode) and `log_D[0..K-1]` into caller-owned workspace (`metadata_scratch_bytes()`), then streams L1d-hot shard strips in **8-source batches** stepping through lost data targets in 4-output SIMD groups `[g_start, g_end)` (`bary_accum_{1..4}_gfni` in `PhiLCH16` and `bary_accum_{1..4}_gf8_gfni` in `Regime1`). Strip sizes adapt to <i>e</i><sub><i>d</i></sub> to preserve L1d residency: **`PhiLCH16`** uses `8 KiB` (<i>e</i><sub><i>d</i></sub> = 1), `4 KiB` (2 ≤ <i>e</i><sub><i>d</i></sub> ≤ 4), and `2 KiB` (<i>e</i><sub><i>d</i></sub> &gt; 4), while byte-native **`Regime 1`** uses `4 KiB` (<i>e</i><sub><i>d</i></sub> ≤ 4) and `2 KiB` (<i>e</i><sub><i>d</i></sub> &gt; 4). In **`PhiLCH16`**, planned decoding (`should_use_direct_bary`) gates on `use_planar && !has_gl8_conj && (e_d * K <= num_blocks * T * max(1, log2(T)))`, while one-shot decoding (`should_use_direct_bary_oneshot`) adds a bytes-per-effective-worker (`bpt`) guard when bpt &lt; 256: 4 <i>e</i><sub><i>d</i></sub> <i>K</i> ≤ num&#95;blocks · <i>T</i> · max(1, log<sub>2</sub> <i>T</i>) · (1 + ⌊bpt / 64⌋) so single-threaded <i>O</i>(<i>e</i><sub><i>d</i></sub> <i>K</i>) twiddle setup yields to the remaining decode cascade (single-block coset recovery, LowRate clean-block recovery, or Alg 4 / Alg 5 + 4-branch locator) on small/many-thread shards (under `CHEETAH_DECODE_ALL`, any lost parity shards are restored via a masked parity re-encode). Separately, **`PhiLCH32`** (`regime2b_tower_lch32.cpp:7464–7491`, using direct 32-bit batched inversion rather than log tables, `:6150`) dispatches a **HighRate Dual-Lagrange Constant-Weight** fastpath (`decode_dual_lagrange`, 1 ≤ <i>E</i><sub>total</sub> ≤ min(4, <i>M</i>) total erasures on HighRate Spillover or zero-spillover <i>M</i> = <i>T</i>, gated on spillover/rate/recover-all criteria) ahead of its zero-spillover `1..4` data-loss barycentric fastpath (`decode_barycentric`).

#### 2. Single-Block Coset Parity Recovery (Zero FWHT, 100% Encode Speed)

In `HighRate` Zero-Spillover mode, when `R == T` (no punctured parity slots), `R >= 2`, **zero** parity shards are erased, and **all** lost data shards lie inside a single bulk block <i>b</i><sup>&#42;</sup> ≥ 1, the exact block-sum identity $`\bigoplus_{b=0}^{B-1} \mathrm{IFFT}_b(\text{block}_b) = 0`$ gives:

```math
\mathrm{IFFT}_{b^*}(\text{block}_{b^*}) = \mathrm{IFFT}_0(\text{parity}) \;\oplus\; \bigoplus_{\substack{b \ge 1 \\ b \neq b^*}} \mathrm{IFFT}_b(\text{block}_b).
```

One output-pruned FFT<sub><i>b</i><sup>&#42;</sup></sub> recovers every lost shard in block <i>b</i><sup>&#42;</sup> with **zero locator evaluation, zero formal derivative, and identical cost to encoding** (available in `Regime1`, `PhiLCH16`, and `PhiLCH32`).

#### 3. Sparse-Block $`\mathrm{tw} \oplus 1`$ Subtree-Skipping FFT

During Alg 5 Step 4 (or Alg 4 sparse parity evaluation), a dirty block of size <i>T</i> often contains only a handful of erased targets (e.g., <i>k</i> = 1 erasure at coordinate <i>T</i> − 1, where simple prefix pruning `[0, max_erased]` still evaluates the entire block!).

Observe that the forward LCH Radix-2 butterfly satisfies:

```math
x' = x \oplus w \cdot y, \qquad y' = x' \oplus y = x \oplus (w \oplus 1) \cdot y.
```

Both halves have **identical** form—the right half simply replaces the raw field twiddle <i>w</i> by **<i>w</i> ⊕ 1** (applied to the raw field element *before* preparing `TowerTwiddle`, preserving exact <i>γ</i> ≠ 0 support)! Given a sorted slice of target indices `[tb, te)` inside the current size-2<sup><i>q</i></sup> subtree (`fft_sparse_rec` / `fft_sparse_from_src` in `regime1_gf256_lch.cpp` and `regime2b_tower_lch.cpp`):

- **Left-only (`has_lo && !has_hi`):** Execute the existing half-butterfly (`r2_fwd_lo_only` with twiddle <i>w</i>) writing into `[off, off + half)` and recurse left.
- **Right-only (`!has_lo && has_hi`):** Compute <i>w</i><sub>1</sub> = <i>w</i> ⊕ 1, execute the **exact same** half-butterfly (`r2_fwd_lo_only` with twiddle <i>w</i><sub>1</sub>; skipped when <i>w</i><sub>1</sub> = 0, pure XOR when <i>w</i><sub>1</sub> = 1) compacting contiguously into `[off, off + half)`, and recurse right with `shift + half`!
- **Both halves (`has_lo && has_hi`):** Execute a full butterfly and recurse on both halves (handing off to fused Radix-4/Radix-8 once a subtree becomes dense).

Because right-only pruning compacts results into physical slot `off`, sparse recursion emits directly at the leaves (`cq == 0`): bulk leaves scale `z_coeffs` by <i>c</i><sub><i>t</i></sub> / (<i>s</i><sub><i>t</i></sub>(<i>ω</i><sub><i>b</i><i>T</i></sub> ⊕ <i>ω</i><sub>0</sub>) Λ′(<i>ω</i><sub><i>c</i></sub>)), while Block-0 leaves scale `z'_coeffs` by 1 / Λ′(<i>ω</i><sub><i>i</i></sub>) and XOR into the pre-seeded <i>h</i><sub>0</sub> output buffer. For a single erasure at **any** coordinate (even <i>T</i> − 1!), sparse recursion executes exactly:

```math
\sum_{r=0}^{\log_2 T - 1} 2^r = \mathbf{T - 1 \text{ half-butterflies}} \quad \text{vs.} \quad T \log_2 T \text{ full-FFT half-butterflies}
```

—a **`12.0x`** reduction in half-butterflies at <i>T</i> = 4,096 and **`14.0x`** at <i>T</i> = 16,384, with zero bitmask allocations and zero new SIMD kernels!

---

## 4. Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`)

![Cheetah v2.0.0 Architecture](docs/charts/cheetah_architecture.png)

Let <i>m</i> := log<sub>2</sub>(<i>N</i><sub>par</sub>) ∈ [9, 16] be the active parent dimension (<i>N</i><sub>par</sub> = 2<sup><i>m</i></sup>). Standard 16-bit LCH-FFT treats GF(2<sup>16</sup>) as a monolithic 16-bit field: all <i>m</i> transform stages multiply by arbitrary 16-bit twiddles (`General`: 3 GF(2<sup>8</sup>) multiplies per 2-byte symbol multiplied, i.e., **1.50** GF(2<sup>8</sup>) multiplies per multiplied byte, or **0.75** GF(2<sup>8</sup>) multiplies per payload byte per Radix-2 stage).

Cheetah's **`PhiLCH16`** engine (`CHEETAH_ENGINE_TOWER_LCH`) exploits the quadratic tower GF(2<sup>16</sup>) = GF(2<sup>8</sup>)[<i>u</i>]/(<i>u</i><sup>2</sup> + <i>u</i> + <i>α</i>) via a carefully ordered basis that collapses **8 full transform stages** down to pure GF(2<sup>8</sup>) arithmetic.

### 4.1 Subfield-Stage Maximization Theorem

**Theorem.** Let cb<sub>8</sub> = (<i>e</i><sub>0</sub>, <i>e</i><sub>1</sub>, …, <i>e</i><sub>7</sub>) be the Cantor basis of GF(2<sup>8</sup>), and define the ordered GF(2)-basis of GF(2<sup>16</sup>) = GF(2<sup>8</sup>)[<i>u</i>]/(<i>u</i><sup>2</sup> + <i>u</i> + <i>α</i>) ($`\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = 1`$) by:

```math
v_j := e_j \quad (0 \le j \le 7), \qquad v_{8+j} := u \cdot e_j \quad (0 \le j \le 7).
```

Then for **all 128 valid choices of <i>α</i>**:

**1. Every subspace <i>V</i><sub><i>j</i></sub> = span<sub>GF(2)</sub>(<i>v</i><sub>0</sub>, …, <i>v</i><sub><i>j</i>−1</sub>) (0 ≤ <i>j</i> ≤ 16) is <i>φ</i><sub>8</sub>-invariant:**
- For <i>j</i> ≤ 8: <i>V</i><sub><i>j</i></sub> ⊆ GF(2<sup>8</sup>), so <i>φ</i><sub>8</sub> fixes every element pointwise.
- For <i>j</i> = 8 + <i>r</i> (<i>r</i> ≥ 1): <i>φ</i><sub>8</sub>(<i>u</i> <i>e</i><sub><i>k</i></sub>) = (<i>u</i> + 1) <i>e</i><sub><i>k</i></sub> = <i>u</i> <i>e</i><sub><i>k</i></sub> ⊕ <i>e</i><sub><i>k</i></sub> ∈ <i>V</i><sub>8+<i>r</i></sub> because <i>e</i><sub><i>k</i></sub> ∈ GF(2<sup>8</sup>) = <i>V</i><sub>8</sub> ⊆ <i>V</i><sub>8+<i>r</i></sub>.

**2. All vanishing polynomials lie in GF(2<sup>8</sup>)[<i>x</i>], with <i>b</i><sub><i>j</i></sub> = <i>c</i><sub><i>j</i></sub> = 1 everywhere:**
Since <i>φ</i><sub>8</sub>(<i>V</i><sub><i>j</i></sub>) = <i>V</i><sub><i>j</i></sub>, applying <i>φ</i><sub>8</sub> to the coefficients of $`s_j(x) = \prod_{z \in V_j}(x - z)`$ merely permutes the factors, so <i>s</i><sub><i>j</i></sub>(<i>x</i>) ∈ GF(2<sup>8</sup>)[<i>x</i>]. In particular, <i>V</i><sub>8</sub> = GF(2<sup>8</sup>) implies:

```math
s_8(x) = \prod_{z \in \mathbb{F}_{2^8}} (x - z) = x^{256} + x,
```

which evaluates on any <i>x</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> ∈ GF(2<sup>16</sup>) to its imaginary coordinate:

```math
s_8(a_0 + a_1 u) = \phi_8(a_0 + a_1 u) \oplus (a_0 + a_1 u) = a_1 \in \mathbb{F}_{2^8}!
```

Moreover, for every <i>r</i> ∈ {0, …, 7}, the monic degree-2<sup>8+<i>r</i></sup> polynomial <i>s</i><sub><i>r</i></sub>(<i>s</i><sub>8</sub>(<i>x</i>)) vanishes on every <i>z</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> ∈ <i>V</i><sub>8+<i>r</i></sub> = <i>V</i><sub>8</sub> + <i>u</i> <i>V</i><sub><i>r</i></sub> (since <i>s</i><sub>8</sub>(<i>z</i>) = <i>a</i><sub>1</sub> ∈ <i>V</i><sub><i>r</i></sub> ⇒ <i>s</i><sub><i>r</i></sub>(<i>a</i><sub>1</sub>) = 0), so <i>s</i><sub>8+<i>r</i></sub>(<i>x</i>) = <i>s</i><sub><i>r</i></sub>(<i>s</i><sub>8</sub>(<i>x</i>)) identically! Evaluating at <i>v</i><sub>8+<i>r</i></sub> = <i>u</i> <i>e</i><sub><i>r</i></sub> yields <i>b</i><sub>8+<i>r</i></sub> = <i>s</i><sub><i>r</i></sub>(<i>s</i><sub>8</sub>(<i>u</i> <i>e</i><sub><i>r</i></sub>)) = <i>s</i><sub><i>r</i></sub>(<i>e</i><sub><i>r</i></sub>) = 1, hence <i>b</i><sub><i>j</i></sub> = <i>c</i><sub><i>j</i></sub> = 1 for all <i>j</i> = 0, …, 15.

**3. All outer stages <i>j</i> ∈ {8, …, 15} collapse to pure GF(2<sup>8</sup>):**
For every <i>j</i> = 8 + <i>r</i> (0 ≤ <i>r</i> ≤ 7), <i>s</i><sub>8+<i>r</i></sub>(<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i>) = <i>s</i><sub><i>r</i></sub>(<i>s</i><sub>8</sub>(<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i>)) = <i>s</i><sub><i>r</i></sub>(<i>a</i><sub>1</sub>) ∈ GF(2<sup>8</sup>). Thus **every twiddle <i>M</i><sub><i>j</i></sub>(<i>c</i>) in stages 8 … 15 has `TwiddleKind::Subfield` (<i>w</i><sub>1</sub> = 0)**!

**4. All middle stages <i>j</i> ∈ [<i>m</i> − 8, 7] ALSO collapse to pure GF(2<sup>8</sup>):**
Inside an active parent <i>V</i><sub><i>m</i></sub> (9 ≤ <i>m</i> ≤ 16, <i>N</i><sub>par</sub> = 2<sup><i>m</i></sup>) with <i>γ</i> = 0, every evaluation point <i>x</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> ∈ <i>V</i><sub><i>m</i></sub> has <i>a</i><sub>1</sub> ∈ span(<i>e</i><sub>0</sub>, …, <i>e</i><sub><i>m</i>−9</sub>) = <i>V</i><sub><i>m</i>−8</sub>. Because <i>s</i><sub><i>j</i></sub>(<i>x</i>) ∈ GF(2<sup>8</sup>)[<i>x</i>] is GF(2)-linear and commutes with <i>φ</i><sub>8</sub>, and <i>V</i><sub><i>m</i>−8</sub> ⊆ <i>V</i><sub><i>j</i></sub> for all <i>j</i> ≥ <i>m</i> − 8, the imaginary part of <i>s</i><sub><i>j</i></sub>(<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i>) vanishes identically:

```math
\mathrm{Im}\left(s_j(a_0 + a_1 u)\right) = \phi_8\left(s_j(a_0 + a_1 u)\right) \oplus s_j(a_0 + a_1 u) = s_j\left(\phi_8(a_0 + a_1 u) \oplus (a_0 + a_1 u)\right) = s_j(a_1) = 0.
```

Hence <i>s</i><sub><i>j</i></sub>(<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i>) ∈ GF(2<sup>8</sup>) for **every** <i>j</i> ∈ [<i>m</i> − 8, 7] as well! ■

### 4.2 Exact Stage Breakdown & Multiply Savings

Counting both pure-GF(2<sup>8</sup>) stage bands for any active parent <i>N</i><sub>par</sub> = 2<sup><i>m</i></sup> (9 ≤ <i>m</i> ≤ 16):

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

In a full <i>m</i>-stage transform over 2-byte symbols (measured in GF(2<sup>8</sup>) multiplies per byte of payload):

- **Generic 16-bit LCH (no tower alignment):** <i>m</i> stages × 0.75 GF(2<sup>8</sup>) muls/byte/stage $`= \mathbf{0.75\,m}`$ (or 1.00 <i>m</i> with 4-mul non-Karatsuba 16-bit multiply!).
- **`PhiLCH16`:** 8 stages × 0.50 + (<i>m</i> − 8) stages $`\times 0.75 = \mathbf{0.75\,m - 2.0}`$ GF(2<sup>8</sup>) muls/byte—a flat saving of **2.0 GF(2<sup>8</sup>) multiplies per payload byte** (a relative per-transform reduction of 2.0 / (0.75 <i>m</i>) = 8 / (3<i>m</i>): **`29.6%`** at <i>m</i> = 9, **`26.7%`** at <i>m</i> = 10, and **`16.7%`** at <i>m</i> = 16 vs generic 3-mul Tower-LCH, and **`37.5%`–`47.2%`** vs classic 4-mul 16-bit LCH!) while enabling **Radix-8** 3-stage fusion on all 8 decoupled GF(2<sup>8</sup>) stages!

For example, at <i>N</i><sub>par</sub> = 1,024 (<i>m</i> = 10), **8 out of 10 stages** run in pure GF(2<sup>8</sup>) with completely independent Plane 0 and Plane 1—only **2 stages** ever touch full GF(2<sup>16</sup>) arithmetic!

### 4.3 `PhiLCH32`: Scaling to $`N = 16{,}777{,}216 = 2^{24}`$ Shards via Symmetric `8 + 8 + 8` Double Subfield Collapse

For massive archival stripes exceeding 65,536 shards (65,536 &lt; <i>N</i> ≤ 16,777,216 = 2<sup>24</sup>), Cheetah's **`PhiLCH32`** engine (`CHEETAH_ENGINE_TOWER_LCH` / `Regime2BTowerLCH32` in `src/internal/regime2b/regime2b_tower_lch32.cpp`) lifts the exact same Frobenius-aligned Cantor strategy one rung higher in the iterated quadratic Artin–Schreier tower:

```math
\mathbb{F}_{2^8} \;\subset\; \mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha) \;\subset\; \mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta),
```

with canonical parameters <i>α</i> = <code>0x20</code> and <i>β</i> = <i>α</i> <i>u</i> = <code>0x2000</code> ([Section 2.3](#sec-2-3)). Each 4-byte symbol <i>x</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> + <i>a</i><sub>3</sub> <i>u</i> <i>v</i> is stored in **128-byte planar SIMD packets** (`[32B b0 | 32B b1 | 32B b2 | 32B b3]`, with 64-byte wire tail padding/unpadding preserving `CHEETAH_GRANULARITY = 64`), and general GF(2<sup>32</sup>) constant multiplication uses two nested levels of pre-folded 3-mul Karatsuba (3 × 3 = 9 GF(2<sup>8</sup>) multiplies per 4-byte symbol, or 9 / 8 = 1.125 muls/byte/stage; because <i>β</i> = <i>α</i> <i>u</i>, pre-folding <i>Z</i><sub>1</sub> = <i>β</i> <i>W</i><sub>1</sub> uses only two 256-byte LUTs `alpha_mul_tbl` and `alpha_sq_mul_tbl`).

**Canonical 24-Dimensional 2-Level Frobenius-Aligned Cantor Basis:** Over the 24-dimensional subspace <i>W</i><sub>24</sub> = {<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> : <i>a</i><sub>0</sub>, <i>a</i><sub>1</sub>, <i>a</i><sub>2</sub> ∈ GF(2<sup>8</sup>)} ⊂ GF(2<sup>32</sup>), Cheetah defines the ordered basis (cb<sub>8</sub> = [<code>0x01</code>, <code>0xBC</code>, <code>0x5C</code>, <code>0x0C</code>, <code>0xAE</code>, <code>0x5A</code>, <code>0x0E</code>, <code>0x84</code>]):

```math
v_j = \mathrm{cb}_8[j], \qquad v_{8+j} = \mathrm{cb}_8[j]\,u, \qquad v_{16+j} = \mathrm{cb}_8[j]\,v \qquad (j = 0, \dots, 7).
```

Because <i>s</i><sub>8</sub>(<i>x</i>) = <i>φ</i><sub>8</sub>(<i>x</i>) ⊕ <i>x</i> and <i>s</i><sub>16</sub>(<i>x</i>) = <i>φ</i><sub>16</sub>(<i>x</i>) ⊕ <i>x</i> act on <i>W</i><sub>24</sub> as pure coordinate shifts:

```math
s_8(a_0 + a_1 u + a_2 v) = a_1 + a_2 u \in \mathbb{F}_{2^{16}}, \qquad s_{16}(a_0 + a_1 u + a_2 v) = a_2 \in \mathbb{F}_{2^8},
```

the Cantor chain repeats verbatim across all three 8-bit tiers:
- **Universal Cantor Normalization:** <i>b</i><sub><i>j</i></sub> = <i>s</i><sub><i>j</i></sub>(<i>v</i><sub><i>j</i></sub>) = 1 for **every** <i>j</i> ∈ [0, 23] and <i>c</i><sub><i>j</i></sub> = <i>s</i><sub><i>j</i></sub>′(<i>x</i>) = 1 for **every** <i>j</i> ∈ [0, 24] (`all_unit_deriv = true`)—giving a **100% pure-XOR zero-multiply formal derivative even at <i>N</i> = 16,777,216!**
- **Universal GF(4) Pairing:** Every adjacent stage pair (<i>j</i> = 0, …, 22) satisfies $`\bar{s}_j(v_{j+1}) \in \{\mathtt{0xBC}, \mathtt{0xBD}\} = \mathbb{F}_4 \setminus \{0, 1\}`$.

**Theorem (Double Subfield Collapse for Every <i>m</i> ∈ [17, 24] at Canonical <i>γ</i> = 0):** Inside any active parent <i>V</i><sub><i>m</i></sub> ⊆ <i>W</i><sub>24</sub> (17 ≤ <i>m</i> ≤ 24, <i>N</i><sub>par</sub> = 2<sup><i>m</i></sup>) with <i>γ</i> = 0, every point <i>x</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> ∈ <i>V</i><sub><i>m</i></sub> has <i>a</i><sub>2</sub> ∈ <i>V</i><sub><i>m</i>−16</sub> ⊆ GF(2<sup>8</sup>). Using <i>s</i><sub><i>r</i></sub> ∈ GF(2<sup>8</sup>)[<i>x</i>] (GF(2)-linear and commuting with both <i>φ</i><sub>8</sub> and <i>φ</i><sub>16</sub>):
1. **Top 8 stages (<i>j</i> ∈ [<i>m</i> − 8, <i>m</i> − 1]) — 100% Pure GF(2<sup>8</sup>):** For <i>j</i> ∈ [16, <i>m</i> − 1], <i>s</i><sub><i>j</i></sub>(<i>x</i>) = <i>s</i><sub><i>j</i>−16</sub>(<i>a</i><sub>2</sub>) ∈ GF(2<sup>8</sup>); for <i>j</i> ∈ [<i>m</i> − 8, 15], <i>s</i><sub><i>j</i></sub>(<i>x</i>) = <i>s</i><sub><i>j</i>−8</sub>(<i>a</i><sub>1</sub> + <i>a</i><sub>2</sub> <i>u</i>) has imaginary part <i>s</i><sub><i>j</i>−8</sub>(<i>a</i><sub>2</sub>) = 0 because <i>a</i><sub>2</sub> ∈ <i>V</i><sub><i>m</i>−16</sub> ⊆ <i>V</i><sub><i>j</i>−8</sub>. Total: **always 8 pure-GF(2<sup>8</sup>) stages** (4 decoupled 1-byte lanes, `Radix-8`, **0.50 GF(2<sup>8</sup>) muls/byte/stage**).
2. **Middle 8 stages (<i>j</i> ∈ [<i>m</i> − 16, <i>m</i> − 9]) — 100% Pure GF(2<sup>16</sup>):** For <i>j</i> ∈ [8, <i>m</i> − 9], <i>s</i><sub><i>j</i></sub>(<i>x</i>) = <i>s</i><sub><i>j</i>−8</sub>(<i>a</i><sub>1</sub> + <i>a</i><sub>2</sub> <i>u</i>) ∈ GF(2<sup>16</sup>); for <i>j</i> ∈ [<i>m</i> − 16, 7], <i>φ</i><sub>16</sub>(<i>s</i><sub><i>j</i></sub>(<i>x</i>)) ⊕ <i>s</i><sub><i>j</i></sub>(<i>x</i>) = <i>s</i><sub><i>j</i></sub>(<i>a</i><sub>2</sub>) = 0 because <i>a</i><sub>2</sub> ∈ <i>V</i><sub><i>m</i>−16</sub> ⊆ <i>V</i><sub><i>j</i></sub>, so <i>s</i><sub><i>j</i></sub>(<i>x</i>) ∈ GF(2<sup>16</sup>). Total: **always 8 pure-GF(2<sup>16</sup>) stages** (2 decoupled 2-byte lanes, 3-mul Karatsuba, **0.75 GF(2<sup>8</sup>) muls/byte/stage**).
3. **Bottom <i>m</i> − 16 stages (<i>j</i> ∈ [0, <i>m</i> − 17]) — Cache-Local GF(2<sup>32</sup>):** Only **<i>m</i> − 16 ≤ 8** stages ever execute full 9-mul GF(2<sup>32</sup>) butterflies (**1.125 GF(2<sup>8</sup>) muls/byte/stage**)—and because each 128 B planar pass covers at most 2<sup><i>m</i>−16</sup> ≤ 256 rows (256 × 128 B = 32 KiB active butterfly data per slice), the full-GF(2<sup>32</sup>) stages fit inside a 32–48 KiB L1d cache on typical desktop/server CPUs, while dynamic per-block tier checks (`stage_tier_in_block`) collapse low-shift blocks even further into GF(2<sup>16</sup>) or GF(2<sup>8</sup>)! ■

```mermaid
flowchart LR
    In["128B Planar Packet (4 x 32B planes)"] --> S8["Top 8 Stages j = m-1..m-8: Pure GF(2^8), 4x Decoupled Radix-8 (0.50 mul/B)"]
    S8 --> S16["Middle 8 Stages j = m-9..m-16: Pure GF(2^16), 2x Decoupled 3-Mul (0.75 mul/B)"]
    S16 --> S32["Bottom (m-16 <= 8) Stages j = m-17..0: <= 32 KiB/slice GF(2^32) 9-Mul (1.125 mul/B)"]
    S32 --> Out["128B Planar Output (64B wire granularity)"]
```

At full <i>N</i><sub>par</sub> = 2<sup>24</sup> (<i>m</i> = 24), this produces the exact **symmetric `8 + 8 + 8` stage collapse** (`st = 16..23` pure GF(2<sup>8</sup>), `st = 8..15` pure GF(2<sup>16</sup>), `st = 0..7` ≤ 32 KiB/slice L1d-sized GF(2<sup>32</sup>)), costing:

```math
8 \times 0.50 + 8 \times 0.75 + (m - 16) \times 1.125 = \mathbf{1.125\,m - 8.0\;\mathbb{F}_{2^8}\text{ muls/byte}}
```

—a flat saving of **8.0 GF(2<sup>8</sup>) multiplies per payload byte** versus generic 32-bit LCH (`1.125 m`): **`19.0`** vs `27.0` muls/B (**`-29.6%`**) at 2<sup>24</sup>, and **`11.125`** vs `19.125` muls/B (**`-41.8%`**) at 2<sup>17</sup>!

### 4.4 `3 KiB` Split Point LUT, `4M`-Compatible `effective_cap` & Zero-Log-Table Subproduct-Tree Locator

Three architectural components make `PhiLCH32` practical at 16,777,216 shards without gigabyte tables or hot-path heap allocations:

**1. L1d-Resident `3 KiB` 3×8-Bit Evaluation Point LUT:** Instead of storing 2<sup>24</sup> 32-bit points (`64 MiB`), `PhiLCH32` stores three 256-entry tables spanning `basis_v[0..7]`, `basis_v[8..15]`, and `basis_v[16..23]` ($`3 \times 256 \times 4\text{ B} = \mathbf{3\text{ KiB}}`$ in L1d, with pt<sub>0</sub>[0] = <i>γ</i>, pt<sub>1</sub>[0] = pt<sub>2</sub>[0] = 0):

```math
\omega_{\text{idx}} = \mathrm{pt}_0[\text{idx} \mathbin{\&} \mathtt{0xFF}] \;\oplus\; \mathrm{pt}_1[(\text{idx} \gg 8) \mathbin{\&} \mathtt{0xFF}] \;\oplus\; \mathrm{pt}_2[(\text{idx} \gg 16) \mathbin{\&} \mathtt{0xFF}].
```

Subspace shifts <i>ω</i><sub>idx</sub> ⊕ <i>ω</i><sub>0</sub> simply XOR out <i>γ</i>.

**2. `4M` Wire-Compatible `effective_cap`:** To keep all <i>N</i> ≤ 4,194,304 codewords 100% bit-exact with Cheetah's original `4M` wire format while expanding the ceiling to 16,777,216, `Regime2BTowerLCH32` caps parent-bump capacity at:

```math
\text{eff\_cap}(N) = \begin{cases} 2^{22} = 4{,}194{,}304 & \text{if } N \le 4{,}194{,}304, \\ 2^{24} = 16{,}777{,}216 & \text{if } 4{,}194{,}304 \lt N \le 16{,}777{,}216. \end{cases}
```

**3. Zero-Log-Table Monic LCH Subproduct Tree + Montgomery Batch Inversion:** An explicit discrete-log table over GF(2<sup>32</sup>)<sup>×</sup> would consume **16 GiB** of RAM! Instead, `PhiLCH32` constructs $`\Lambda(x) = \prod_{e \in \mathcal{E}}(x - \omega_e)`$ directly in the novel LCH basis from caller-owned workspace via a **binary subproduct tree** (`lch_mul_monic_polys`, <i>O</i>(<i>E</i> log<sup>2</sup> <i>E</i>) scalar ops, SIMD-accelerated via planar LCH-FFT for sizes ≥ 64):
- **Dyadic-Coset Aligned Splits (`choose_aligned_split`, `lch_mul_poly_by_coset`):** Whenever an erasure interval forms an aligned power-of-two coset of size 2<sup><i>k</i></sup>, its monic vanishing polynomial collapses immediately to the 2-term polynomial <i>s</i><sub><i>k</i></sub>(<i>x</i>) ⊕ <i>s</i><sub><i>k</i></sub>(<i>ω</i><sub>base</sub>), multiplying an accumulated locator in a single FFT + scalar tier-scale + IFFT!
- **Pure-XOR Derivative + Montgomery Batch Inversion (`montgomery_batch_inv`):** After evaluating Λ on survivors and Λ′ (via pure-XOR formal derivative) on erasures, `PhiLCH32` inverts all <i>E</i> denominator values Λ′(<i>ω</i><sub><i>e</i></sub>) in one pass using **32-lane SIMD Montgomery Batch Inversion**: it multiplies all aligned 32-lane SIMD blocks across the batch together to pay only **1** recursive quadratic-norm inversion (GF(2<sup>32</sup>) → GF(2<sup>16</sup>) → GF(2<sup>8</sup>)) for the entire aligned batch (plus 3(<i>B</i> − 1) vectorized multiplies over <i>B</i> SIMD blocks, with separate tail handling for the final partial block)!

### 4.5 Why $`\mathbb{F}_{2^{32}}`$ Binary Towers Outperform $`\mathbb{F}_{2^{24}}`$ Degree-3 Cubic Extensions on GFNI Hardware ($`16 \nmid 24`$)

At first glance, a 24-bit (3-byte) field GF(2<sup>24</sup>) might appear more compact than 32-bit GF(2<sup>32</sup>) for covering up to 2<sup>24</sup> shards. On modern SIMD/GFNI hardware, however, the finite-field subfield lattice strictly favors GF(2<sup>32</sup>):

1. **Subfield Lattice Obstruction (16 ∤ 24):** A binary field GF(2<sup><i>d</i></sup>) contains GF(2<sup><i>k</i></sup>) as a subfield if and only if <i>k</i> ∣ <i>d</i>. Because 16 ∤ 24 (and 8 ∤ 12), **GF(2<sup>24</sup>) has NO intermediate GF(2<sup>16</sup>) subfield!** Above GF(2<sup>8</sup>), GF(2<sup>24</sup>)/GF(2<sup>8</sup>) is an indivisible **degree-3 (cubic)** extension—most cleanly constructed as a degree-3 cubic extension GF(2<sup>8</sup>)[<i>w</i>]/(<i>w</i><sup>3</sup> + <i>ζ</i>) (since 3 ∣ (2<sup>8</sup> − 1) = 255 and <i>ζ</i> ∉ (GF(2<sup>8</sup>)<sup>×</sup>)<sup>3</sup>).
2. **Loss of Middle 8-Stage Collapse & Practical GFNI Multiply Cost:** While a trace-aligned basis over GF(2<sup>24</sup>) can collapse the top 8 stages (`st = 16..23`) into pure GF(2<sup>8</sup>) via $`\mathrm{Tr}_{\mathbb{F}_{2^{24}}/\mathbb{F}_{2^8}}(x) = x + x^{256} + x^{65536}`$, the absence of GF(2<sup>16</sup>) forces **all 16 remaining stages (`st = 0..15`)**—including the huge, cache-spilling outer-half stages `st = 8..15`—to execute full cubic GF(2<sup>24</sup>) arithmetic! Comparing full 24-stage Radix-2 GF(2<sup>8</sup>) byte-lane multiply counts per payload byte (where one butterfly scales one <i>B</i>-byte symbol per 2<i>B</i>-byte butterfly pair, and each 256-bit `vgf2p8mulb` executes 32 byte-lane products in parallel):
   - **Cubic GF(2<sup>24</sup>) (direct 3 × 3):** 9 byte-lane products / 6B = 1.50 muls/B/stage $`\implies 8(0.50) + 16(1.50) = \mathbf{28.0}`$ GF(2<sup>8</sup>) byte-lane products/B (28/32 = 0.875 256-bit `vgf2p8mulb` vector instructions/B).
   - **Cubic GF(2<sup>24</sup>) (6-mul Karatsuba + 2 <i>ζ</i>-reductions):** 8 byte-lane products / 6B = 1.333 muls/B/stage $`\implies 8(0.50) + 16(1.333) = \mathbf{25.33}`$ GF(2<sup>8</sup>) byte-lane products/B (0.792 vector instructions/B).
   - **Cubic GF(2<sup>24</sup>) (5-point Toom-5 / evaluation-interpolation over GF(2<sup>8</sup>)):** achieves 5 / 6 = 0.833 idealized bilinear byte-lane products/B/stage (8(0.50) + 16(0.833) = 17.33 idealized bilinear byte-lane products/B), but **before** accounting for the mandatory non-binary linear evaluation, interpolation, and <i>w</i><sup>3</sup> + <i>ζ</i> reduction maps—whose constant-by-vector scaling multiplies and register pressure across all 16 outer/inner stages erode that theoretical bilinear bound on GFNI hardware.
   - **`PhiLCH32` (GF(2<sup>8</sup>) ⊂ GF(2<sup>16</sup>) ⊂ GF(2<sup>32</sup>)):** symmetric `8 + 8 + 8` collapse $`\implies 8(0.50) + 8(0.75) + 8(1.125) = \mathbf{19.0}`$ **actual** GF(2<sup>8</sup>) byte-lane products per byte (19/32 = 0.594 256-bit `vgf2p8mulb` vector instructions/B before twiddle-specific `0`/`1` shortcuts—including all tower reductions via pre-folded constants, zero evaluation/interpolation maps, and only 8 inner stages touching full 32-bit arithmetic within ≤ 32 KiB/slice)!
3. **Power-of-Two Memory Alignment & Recursive Quadratic Inversion:** Because 3 ∤ 32 and 3 ∤ 64, 3-byte symbols break 32-byte AVX2 registers and 64-byte cache-line granularity (`CHEETAH_GRANULARITY = 64`), requiring 96B/192B planar packets and 3-plane register pressure. By contrast, 4-byte GF(2<sup>32</sup>) symbols map cleanly onto power-of-two 64B wire shards and 128B planar packets, preserve universal GF(4)-endomorphism pairing across all 23 stage pairs, and invert cleanly via two quadratic norms (GF(2<sup>32</sup>) → GF(2<sup>16</sup>) → GF(2<sup>8</sup>)).


### 4.6 Cache-Hierarchy Blocking, Non-Temporal Egress & Portable ARM64 `PMULL.P8` Arithmetic (`v2.0.0`)

Beyond subfield-collapsed algebra, Cheetah `v2.0.0` aligns every stage of `Regime 1`, `PhiLCH16`, `PhiLCH32`, and the portable SIMD backends with modern CPU cache hierarchies:

1. **Multi-Stage Strided L2 Staging Tiles (`PhiLCH32`):** When cooperative `Regime2BTowerLCH32` runs on an eligible team (`ts >= 3 && ts != 4`, `plan_staged_top_windows` in `regime2b_tower_lch32.cpp:3130–3200`) with at least `16 KiB` of staging capacity, an aligned active range, `top_q >= 6`, active slab bytes ≥ max(32 MiB, <i>L</i><sub>3,team</sub> / 2), and unstaged execution that would otherwise incur ≥ 2 full-slab passes, the planner partitions the upper <i>g</i><sub>total</sub> = top&#95;q − <i>q</i><sub>bot</sub> ≥ 4 stages into 1 … 4 strided L2 staging windows (`StageWindow`). Each window gathers strided block rows into a compact L2-resident staging buffer, executes fused top-stage butterflies inside cache, and scatters results back—eliminating repeated DRAM slab traversals without imposing staging overhead on small L3-resident stripes.
2. **Non-Temporal Egress & L1-Staged 64 B NT Bursts:**
   - **Explicit L1-Staged 64 B NT Bursts (`Regime 1` & `PhiLCH16`):** Native `Regime 1` (`regime1_kernels_gfni.cpp`, `regime1_kernels_avx512_gfni.cpp`) and `PhiLCH16` (`regime2b_kernels_gfni.cpp`, `regime2b_kernels_avx512_gfni.cpp`) accumulate final butterfly outputs in L1-resident staging slices (`kStageB = 512 B`) and flush full 64-byte aligned cache lines via streaming `VMOVNTDQ` (single 64 B ZMM stores on `AVX-512+GFNI` or paired 32 B YMM stores on `AVX2+GFNI`), keeping `sfence` strictly once per parallel slice to eliminate DRAM Read-For-Ownership (RFO) traffic. Automatic activation (for <i>S</i> ≥ 256 B, unless explicitly forced) uses **strict L3 exceedance** <i>S</i> &gt; ⌊<i>L</i><sub>3,active</sub> / <i>N</i>⌋ (<i>N</i> · <i>S</i> &gt; <i>L</i><sub>3,active</sub>, keeping exact-L3 stripes like `3072+1024 @ 64 KiB = 256 MiB` warm in L3) in **`PhiLCH16`** (`regime2b_tower_lch.cpp:1390`), and <i>S</i> ≥ ⌈<i>L</i><sub>3,active</sub> / <i>N</i>⌉ (<i>N</i> · <i>S</i> ≥ <i>L</i><sub>3,active</sub>) in **`Regime 1`** (`regime1_gf256_lch.cpp:846`).
   - **Direct 128 B Streaming & Staged Egress (`PhiLCH32`):** Native `PhiLCH32` activates automatic NT when <i>S</i> ≥ 256 B and <i>S</i> ≥ ⌈<i>L</i><sub>3,active</sub> / <i>N</i>⌉ (`regime2b_tower_lch32.cpp:7185–7194`), streaming two ZMM registers (`AVX-512+GFNI`) or four YMM registers (`AVX2+GFNI`) directly to 128-byte destinations (64-byte/32-byte alignment verified in the kernel, with 64-byte alignment guaranteed by the public API); its cooperative staged executor separately gates slab and egress NT stores against <i>L</i><sub>3,team</sub> (`should_use_slab_nt`, ≥ <i>L</i><sub>3,team</sub>) and <i>L</i><sub>3,team</sub> / 2 (`should_use_egress_nt`, ≥ <i>L</i><sub>3,team</sub> / 2) with `sfence` at staged phase boundaries (`regime2b_tower_lch32.cpp:4220`).
   - **512-Bit `AVX-512+GFNI` Realization (`v2.1.0`):** Five isolated pure-POD leaf translation units (`*_kernels_avx512_gfni.cpp`, compiled with `-mavx512f -mavx512bw -mavx512vl -mgfni`) pair 32 architectural ZMM registers, 3-input `VPTERNLOGD` XOR chains, 2-packet `vshufi64x2` planar transposes (preserving the exact canonical 64 B `[32B lo | 32B hi]` and 128 B `[32B b0..b3]` wire packets with zero wire-format changes), 64-lane fused ZMM FWHT, and `vptestmb`/`vpcompressd` lane scanning while leaving all 7 lower-tier SIMD leaves (`SSSE3`, `AVX2`, and 5 VEX `AVX2+GFNI` files) 100% untouched via direct-call dual instantiation (`regime{0,1,2b}_*_avx512.cpp` compiled at strict baseline SSE2).
3. **Portable Multi-ISA Acceleration — Register-Fused Radix-4 & ARM64 Baseline `PMULL.P8` Deferred `0x11B` Reduction:**
   - Across `AVX2`, `SSSE3`, and AArch64 `NEON`, Cheetah executes 4-row register-fused `gf8_r4` and batched `tower_r2` / `tower_r4` butterflies with cache- and thread-aware tile sizing and zero vector register spills (on 32-bit `ARMv7` NEON, `gf8_r4` runs four radix-2 operations in 256-byte strips, `vec_ops_neon.hpp:864`).
   - On **ARM64 NEON** (`src/internal/portable/vec_ops_neon.hpp`), Cheetah implements polynomial multiplication over GF(2<sup>8</sup>), GF(2<sup>16</sup>), and GF(2<sup>32</sup>) using mandatory baseline ARMv8-A 8-bit **`PMULL.8H`** (`vmull_p8` / `vmull_high_p8` — **zero `+crypto` / `PMULL.1Q` extensions required!**) paired with **deferred `0x11B` reduction** (accumulating unreduced 15-bit products across lanes in matrix and Shard-EC kernels before a single shared reduction pass) and **compile-time `+sha3`-guarded `EOR3`** (falling back cleanly to two `VEOR` instructions when `+sha3` is absent, with precomputed <i>α</i><sup>2</sup> tables on `+sha3` / Apple Silicon targets).

---

## 5. Shard-Level Errors-and-Erasures: GRS Duals, Syndrome-Only Equivalence & Fast Syndrome Extraction

Sections 1–4 constructed systematic MDS **erasure** codes (`cheetah_plan_encode` / `cheetah_plan_decode_ex`), where the caller already knows which shard indices are missing (`NULL`). In storage scrubbing, silent bit-rot self-healing, network corruption, and archival verification, corrupted shards arrive with **unknown** locations alongside known erasures. Cheetah provides three zero-allocation primitives directly over its canonical wire formats—with **zero parity bytes changed**:

- **`cheetah_plan_verify`**: fused single-pass codeword-membership scrub across **every** Cheetah engine (`AUTO`, `DIRECT`, `GF256_LCH`, and `TOWER_LCH`).
- **`cheetah_plan_locate`**: read-only on caller shard buffers (`const void* const*`), writing `CheetahErrorReport` and up to `max_locations` sorted corrupted shard indices in [0, <i>K</i> + <i>R</i>) (flagging `CHEETAH_REPORT_TRUNCATED` if `num_errors > max_locations`) without mutating any caller shard byte.
- **`cheetah_plan_correct`**: atomic Verify-Then-Commit self-healer for <i>e</i> unknown corrupted shards and <i>s</i> known erasures across **100% of Cheetah's canonical `CHEETAH_ENGINE_AUTO` wire formats** (<i>N</i> = 2 … 16,777,216).

### 5.1 Bounded-Distance MDS Decoding Contract ($`d_{\min} = R + 1`$)

Because every Cheetah code is Maximum Distance Separable (MDS) of length <i>N</i> = <i>K</i> + <i>R</i> and dimension <i>K</i>, the Singleton bound holds with equality: every pair of distinct codewords differs in at least

```math
d_{\min} = N - K + 1 = R + 1
```

shard positions. Suppose a valid codeword $`\mathbf{c} = (D_0, \dots, D_{K-1}, P_0, \dots, P_{R-1})`$ is transmitted, <i>s</i> = <i>s</i><sub><i>D</i></sub> + <i>s</i><sub><i>P</i></sub> shards at known indices $`\mathcal{S}_{\text{er}}`$ are erased (`NULL`), and <i>e</i><sub>true</sub> unknown surviving shards at indices $`\mathcal{E}_{\text{true}} \subseteq [0, N) \setminus \mathcal{S}_{\text{er}}`$ suffer arbitrary byte corruption $`\mathbf{\Delta}_{\text{true}}`$ (each $`i \in \mathcal{E}_{\text{true}}`$ nonzero on at least one symbol lane).

**Theorem 5.1 (Bounded-Distance Uniqueness & Outside-Radius Behavior).**
1. **Exactness Inside Radius (2 <i>e</i><sub>true</sub> + <i>s</i> ≤ <i>R</i>, <i>R</i> ≥ 1):** Puncturing the code to the <i>N</i> − <i>s</i> surviving coordinates produces an MDS code of minimum distance <i>d</i>′<sub>min</sub> = <i>d</i><sub>min</sub> − <i>s</i> = <i>R</i> − <i>s</i> + 1. Because the **closed** Hamming balls of radius <i>e</i><sub>max</sub> := ⌊(<i>R</i> − <i>s</i>) / 2⌋ around distinct punctured codewords are pairwise disjoint (2 <i>e</i><sub>max</sub> ≤ <i>R</i> − <i>s</i> &lt; <i>d</i>′<sub>min</sub>, including <i>e</i><sub>max</sub> = 0), there exists a **unique** codeword within radius <i>e</i><sub>max</sub> of the received surviving stripe—namely $`\mathbf{c}`$ itself. Bounded-distance decoding therefore recovers $`\mathbf{c}`$ bit-for-bit across all <i>S</i> bytes and reports $`\mathcal{E}_{\text{true}}`$ deterministically (with `error_indices[]` capped at `max_locations` and `CHEETAH_REPORT_TRUNCATED` flagged if truncated).
2. **Boundary Statuses & Honest Outside-Radius Semantics (<i>s</i> &gt; <i>R</i>, <i>R</i> = 0, or 2 <i>e</i><sub>true</sub> + <i>s</i> &gt; <i>R</i>):**
   - If <i>s</i> &gt; <i>R</i> (including <i>R</i> = 0 with an erased original shard), `locate`/`correct` immediately returns `CHEETAH_NEED_MORE_DATA`; an intact <i>R</i> = 0 plan returns `CHEETAH_UNSUPPORTED`.
   - When <i>R</i> &gt; 0, <i>s</i> ≤ <i>R</i>, and 2 <i>e</i><sub>true</sub> + <i>s</i> &gt; <i>R</i>, the received surviving stripe either lies outside every closed radius-<i>e</i><sub>max</sub> codeword ball—in which case `cheetah_plan_correct` returns `CHEETAH_UNCORRECTABLE` with **zero caller shard or recovery-destination bytes modified** (while `CheetahErrorReport`, if supplied, records diagnostic failure metadata on `NEED_MORE_DATA` and `UNCORRECTABLE`)—or happens to lie within distance ≤ <i>e</i><sub>max</sub> of a *different* valid codeword, in which case any bounded-distance decoder converges to that nearer codeword.
   - *Concrete `1 + 2` Counterexample:* For the (3, 1) repetition code $`\mathcal{C} = \{(x, x, x)\}`$ (<i>K</i> = 1, <i>R</i> = 2, <i>d</i><sub>min</sub> = 3) starting from $`\mathbf{c} = (0, 0, 0)`$: receiving (1, 1, erased) (<i>e</i><sub>true</sub> = 2, <i>s</i> = 1, 2<i>e</i><sub>true</sub> + <i>s</i> = 5 &gt; 2) sits at distance 0 from valid codeword (1, 1, 1) and recovers (1, 1, 1) with `num_errors = 0`; receiving (1, 1, 0) (<i>e</i><sub>true</sub> = 2, <i>s</i> = 0) sits at distance 1 ≤ <i>e</i><sub>max</sub> = 1 from (1, 1, 1) and reports `error_indices = [2]`, repairing shard 2 to `1`. ■

### 5.2 Theorem 5.2 — Syndrome-Only Equivalence ($`H_P \, \mathrm{Syn} = H \, E`$)

A linear (<i>N</i>, <i>K</i>) code over $`\mathbb{F}`$ is **Generalized Reed–Solomon** $`\mathrm{GRS}_K(\boldsymbol{\alpha}, \mathbf{g})`$ if every codeword satisfies <i>c</i><sub><i>i</i></sub> = <i>g</i><sub><i>i</i></sub> <i>f</i>(<i>α</i><sub><i>i</i></sub>) for some deg <i>f</i> &lt; <i>K</i>, distinct evaluation points $`\alpha_0, \dots, \alpha_{N-1} \in \mathbb{F}`$, and nonzero column multipliers $`g_i \in \mathbb{F}^*`$. Its dual parity-check matrix $`H \in \mathbb{F}^{R \times N}`$ is itself a GRS code $`\mathrm{GRS}_R(\boldsymbol{\alpha}, \mathbf{v})`$ with entries

```math
H_{t, i} = v_i \, \alpha_i^t \qquad (0 \le t \lt R, \; 0 \le i \lt N), \qquad v_i = \frac{1}{g_i \, W'(\alpha_i)}, \qquad W(x) := \prod_{j=0}^{N-1} (x - \alpha_j).
```

Let the received stripe (with known-erased `NULL` shards treated as zero) be $`(\tilde{D}, \tilde{P}) = (D \oplus E_D, P \oplus E_P)`$, where $`\mathbf{E}_{\text{comb}} = (E_D, E_P)`$ is the combined error-plus-erasure mask (so $`\mathbf{E}_{\text{comb}}[j] = D_j`$ or <i>P</i><sub><i>r</i></sub> at erased slots $`\mathcal{S}_{\text{er}}`$, $`\mathbf{E}_{\text{comb}}[j] = \Delta_{\text{true}}[j]`$ at unknown corrupted slots $`\mathcal{E}_{\text{true}}`$, and 0 elsewhere). Define the raw systematic residual (**syndrome buffer**) by one systematic encode pass:

```math
\mathrm{Syn}[r] := \mathrm{encode}(\tilde{D})[r] \oplus \tilde{P}[r] = \left(\bigoplus_{j=0}^{K-1} G_{r, j} \, E_D[j]\right) \oplus E_P[r] \qquad (0 \le r \lt R).
```

**Theorem 5.2 (Syndrome-Only Equivalence).** *For every systematic linear code over a characteristic-2 field with parity-check matrix <i>H</i> = [<i>H</i><sub><i>D</i></sub> ∣ <i>H</i><sub><i>P</i></sub>] and systematic generator $`[I_K \mid G_{\text{sys}}^\top]^\top`$, the full-stripe algebraic syndrome $`H \cdot \mathbf{E}_{\text{comb}}`$ depends strictly on the <i>R</i> parity rows of Syn:*

```math
H_P \cdot \mathrm{Syn} = H \cdot \mathbf{E}_{\text{comb}}.
```

*In particular, whenever <i>H</i> is an affine GRS parity-check matrix <i>H</i><sub><i>t</i>, <i>i</i></sub> = <i>v</i><sub><i>i</i></sub> <i>α</i><sub><i>i</i></sub><sup><i>t</i></sup> (0 ≤ <i>t</i> &lt; <i>R</i>), evaluating the <i>t</i>-th row gives the moment expansion*

```math
S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \, \alpha_{K+r}^t \, \mathrm{Syn}[r] \qquad (0 \le t \lt R).
```

*(Projective <i>R</i> = 2 RAID-6 uses <i>H</i><sub><i>P</i></sub> = <i>I</i><sub>2</sub> with an ∞ column: when <i>s</i> = 0, it is solved directly by Tier 0 rather than affine GRS moments; when <i>s</i> &gt; 0, <i>e</i><sub>max</sub> = ⌊(2 − <i>s</i>)/2⌋ = 0 bypasses the error locator completely.)*

*Proof.* Every systematic codeword (<i>D</i>, <i>G</i><sub>sys</sub> <i>D</i>) lies in ker <i>H</i>, so <i>H</i><sub><i>D</i></sub> <i>D</i> ⊕ <i>H</i><sub><i>P</i></sub> <i>G</i><sub>sys</sub> <i>D</i> = 0 for all $`D \in \mathbb{F}^K`$. In characteristic 2 this gives <i>H</i><sub><i>D</i></sub> = <i>H</i><sub><i>P</i></sub> <i>G</i><sub>sys</sub>. Multiplying Syn = <i>G</i><sub>sys</sub> <i>E</i><sub><i>D</i></sub> ⊕ <i>E</i><sub><i>P</i></sub> on the left by <i>H</i><sub><i>P</i></sub> yields

```math
H_P \cdot \mathrm{Syn} = H_P G_{\text{sys}} E_D \oplus H_P E_P = H_D E_D \oplus H_P E_P = H \cdot \mathbf{E}_{\text{comb}}.
```

For an affine GRS parity-check matrix, evaluating row <i>t</i> of <i>H</i><sub><i>P</i></sub> yields $`S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \alpha_{K+r}^t \mathrm{Syn}[r]`$. ■

**Algorithmic Consequence:** Computing all <i>R</i> GRS syndromes (<i>S</i><sub>0</sub>, …, <i>S</i><sub><i>R</i>−1</sub>) never re-reads the <i>K</i> data shards after generating Syn; moreover, when Syn ≡ 0 on an intact stripe (<i>s</i> = 0), the stripe is immediately certified valid in one pass.

### 5.3 Exact GRS Wire Descriptors Across All Engines ($`N = 2 \dots 2^{24}`$)

Every `CHEETAH_ENGINE_AUTO` engine—as well as explicit `DIRECT`, `GF256_LCH`, and `TOWER_LCH`—is an exact GRS code (or projective <i>R</i> = 2 extension thereof) over its native field. The Shard-EC orchestrator (`src/internal/shard_ec/shard_ec.cpp`) queries an immutable `ShardECWireDescriptor` directly from the resolved `IErasureCodec` (`src/internal/core/codec_api.hpp`), guaranteeing 100% consistency across all 6 CPU ISAs:

| Resolved Engine (`AUTO` / Explicit) | Evaluation Points <i>α</i><sub><i>i</i></sub> | Dual Weights <i>v</i><sub><i>i</i></sub> | Systematic Generator <i>G</i><sub><i>r</i>, <i>d</i></sub> |
| :--- | :--- | :--- | :--- |
| **`DIRECT` `GF(2^8)` / `GF(2^16)` (`R = 1`)** | RAID-5 (<i>H</i> = [1, …, 1]) | <i>v</i><sub><i>i</i></sub> = 1 | <i>G</i><sub>0, <i>d</i></sub> = 1 |
| **`DIRECT` `GF(2^8)` (`R = 2`, RAID-6)** | <i>α</i><sub><i>j</i></sub> = <i>g</i><sup><i>j</i></sup> (<i>g</i> = <code>0x03</code>), <i>α</i><sub><i>K</i></sub> = 0, <i>α</i><sub><i>K</i>+1</sub> = ∞ | Projective <i>H</i> with rows [1, …, 1, 1, 0] and [1, …, <i>g</i><sup><i>K</i>−1</sup>, 0, 1] | <i>G</i><sub>0, <i>d</i></sub> = 1, <i>G</i><sub>1, <i>d</i></sub> = <code>0x03</code><sup><i>d</i></sup> |
| **`DIRECT` `GF(2^8)` (`R >= 3`) & `GF(2^16)` (`R >= 2`)** | <i>α</i><sub><i>j</i></sub> = <i>j</i> (<i>j</i> &lt; <i>K</i>), <i>α</i><sub><i>K</i>+<i>r</i></sub> = <i>K</i> + <i>r</i> | $`v_j = \dfrac{K \oplus j}{B(j)}`$, $`v_{K+r} = \dfrac{K}{(K+r)\, B'(K+r)}`$ ($`B(z) = \prod_{u=0}^{R-1}(z \oplus (K+u))`$) | $`C'_{r, d} = \dfrac{(K+r)(K \oplus d)}{K((K+r) \oplus d)}`$ |
| **`Regime 1` (`GF(2^8)`), `PhiLCH16` (`GF(2^{16})`), `PhiLCH32` (`GF(2^{32})`)** | <i>α</i><sub><i>i</i></sub> = <i>ω</i><sub>coord(<i>i</i>)</sub> (Cantor <i>γ</i> = 0; `0` sits at parity slot `0` in HR, data slot `0` in LR) | $`v_i = Z_{\text{punc}}(\alpha_i) := \prod_{u \in \mathcal{I}_{\text{punc}}} (\alpha_i \oplus \omega_u)`$ (**<i>v</i><sub><i>i</i></sub> ≡ 1** whenever $`\mathcal{I}_{\text{punc}} = \emptyset`$!) | Exact <i>O</i>(1) / <i>O</i>(log<sup>2</sup> <i>T</i>) formulas below |


#### Exact $`O(1)`$ Spillover MiniLCH Identities & $`O(\log^2 T)`$ Dyadic-Coset Interval Products

In every Zero-`MidRateFull` LCH profile (`Regime 1`, `PhiLCH16`, `PhiLCH32` with parent domain <i>N</i><sub>par</sub> = 2<sup><i>q</i></sup>, block size <i>T</i> = 2<sup><i>t</i></sup>, and `eff_cap` 2<sup>22</sup> vs 2<sup>24</sup> preserved identically on `PhiLCH32`), let $`\mathcal{B} := \mathcal{I}_{\text{data}} \cup \mathcal{I}_{\text{short}}`$ denote the <i>D</i><sub>par</sub> interpolation coordinates of the systematic message polynomial and $`A_{\mathcal{B}}(x) := \prod_{c \in \mathcal{B}}(x - \omega_c)`$. By Lagrange interpolation, every systematic generator entry is

```math
G_{r, d} = \frac{A_{\mathcal{B}}(\alpha_{K+r})}{A'_{\mathcal{B}}(\alpha_d) \, (\alpha_{K+r} \oplus \alpha_d)}.
```

Because Cheetah's normalized Cantor basis (<i>ω</i><sub>0</sub> = 0, <i>ω</i><sub>1</sub> = 1) yields additive subspace vanishing polynomials $`s_t(x) = \prod_{u=0}^{T-1}(x - \omega_u)`$ with unit linear term <i>c</i><sub><i>t</i></sub> = 1, we have <i>s</i><sub><i>t</i></sub>′(<i>x</i>) ≡ 1 identically (whereas an unnormalized subspace such as {0, <i>a</i>} has constant derivative <i>a</i>). Consequently, $`A_{\mathcal{B}}(x)`$ collapses cleanly across all profiles:

**1. Zero-Spillover (HighRate & LowRate, all 3 fields — zero lookup tables):**
- In **HighRate Zero-Spillover**, $`A_{\mathcal{B}}(x) = s_q(x) / s_t(x)`$. At any Block-0 parity point <i>α</i><sub><i>K</i>+<i>r</i></sub> ∈ <i>V</i><sub><i>t</i></sub>, L'Hôpital's rule gives the *value* $`A_{\mathcal{B}}(\alpha_{K+r}) = s_q'(\alpha_{K+r}) / s_t'(\alpha_{K+r}) = 1`$. At any bulk data root <i>α</i><sub><i>d</i></sub> ∉ <i>V</i><sub><i>t</i></sub>, differentiating $`A_{\mathcal{B}}(x) s_t(x) = s_q(x)`$ gives $`A'_{\mathcal{B}}(\alpha_d) s_t(\alpha_d) = s_q'(\alpha_d) = 1 \implies A'_{\mathcal{B}}(\alpha_d) = 1 / s_t(\alpha_d) = 1 / s_t(\omega_{bT})`$.
- Dually in **LowRate Zero-Spillover**, $`A_{\mathcal{B}}(x) = s_t(x)`$, giving $`A_{\mathcal{B}}(\alpha_{K+r}) = s_t(\omega_{bT})`$ and $`A'_{\mathcal{B}}(\alpha_d) = s_t'(\alpha_d) = 1`$.

Substituting into Lagrange's formula gives the exact closed-form generator entry (evaluated standalone by `g_entry` in <i>t</i> = log<sub>2</sub> <i>T</i> square-and-XOR steps for <i>s</i><sub><i>t</i></sub>(<i>ω</i><sub><i>b</i><i>T</i></sub>), or <i>O</i>(1) per entry when hoisted per block):

```math
G_{r, d} = \frac{s_t(\omega_{b T})}{\alpha_{K+r} \oplus \alpha_d}, \qquad b = \begin{cases} \lfloor \text{coord}(d) / T \rfloor & \text{(HighRate)}, \\ \lfloor \text{coord}(K+r) / T \rfloor & \text{(LowRate)}. \end{cases}
```

**2. HighRate Spillover ($`Q_d(x) := \prod_{u=R}^{T-1}(x - \omega_u)`$, <i>d</i><sub>gap</sub> = <i>T</i> − <i>R</i>):** In Block 0, the parity coordinates [0, <i>R</i>) and spillover data coordinates [<i>R</i>, <i>T</i>) partition the entire <i>T</i>-element subspace <i>V</i><sub><i>t</i></sub>:

```math
\Lambda_{\text{mini}}(x) \cdot Q_d(x) = s_t(x), \qquad \Lambda_{\text{mini}}(x) := \prod_{r=0}^{R-1}(x - \omega_r).
```

Differentiating both sides using <i>s</i><sub><i>t</i></sub>′(<i>x</i>) ≡ 1 gives Λ′<sub>mini</sub>(<i>x</i>) <i>Q</i><sub><i>d</i></sub>(<i>x</i>) ⊕ Λ<sub>mini</sub>(<i>x</i>) <i>Q</i>′<sub><i>d</i></sub>(<i>x</i>) ≡ 1. Evaluating at <i>x</i> = <i>ω</i><sub><i>r</i></sub> (where Λ<sub>mini</sub>(<i>ω</i><sub><i>r</i></sub>) = 0) and at <i>x</i> = <i>ω</i><sub><i>R</i>+<i>j</i></sub> (where <i>Q</i><sub><i>d</i></sub>(<i>ω</i><sub><i>R</i>+<i>j</i></sub>) = 0) directly reuses the plan's precomputed MiniLCH erasure tables in **<i>O</i>(1) time with zero extra RAM** whenever `use_minilch` is enabled with populated tables (falling back to the dyadic-coset evaluator below when Static `Cauchy` is active):

```math
Q_d(\omega_r) = \frac{1}{\Lambda'_{\text{mini}}(\omega_r)} \equiv \texttt{spill\_mini\_inv\_lam\_d}[r], \qquad \frac{1}{Q'_d(\omega_{R+j})} = \Lambda_{\text{mini}}(\omega_{R+j}) \equiv \texttt{spill\_mini\_lam\_surv}[j].
```

Dually, in **LowRate Spillover** ($`Q_d(x) := \prod_{u=K}^{T-1}(x - \omega_u)`$ over spillover parities), <i>Q</i><sub><i>d</i></sub>(<i>ω</i><sub><i>d</i></sub>) ≡ <code>spill_mini_lam_surv</code>[<i>d</i>] and 1 / <i>Q</i>′<sub><i>d</i></sub>(<i>ω</i><sub><i>K</i>+<i>j</i></sub>) ≡ <code>spill_mini_inv_lam_d</code>[<i>j</i>] whenever `use_minilch` tables are populated.

**3. <i>O</i>(log<sup>2</sup> <i>T</i>) Dyadic-Coset Interval Products:** Whenever <i>Q</i><sub><i>d</i></sub>(<i>α</i>) (for bulk data targets <i>d</i>) or the punctured dual weight $`Z_{\text{punc}}(\alpha) = \prod_{u \in \mathcal{I}_{\text{punc}}}(\alpha \oplus \omega_u)`$ must be evaluated outside Block 0, any non-empty contiguous coordinate interval [<i>L</i>, <i>U</i>) ⊆ [0, 2<sup><i>q</i></sup>) decomposes greedily into at most max(1, 2 log<sub>2</sub>(<i>U</i> − <i>L</i>)) ≤ 48 aligned power-of-two cosets [<i>c</i><sub><i>i</i></sub>, <i>c</i><sub><i>i</i></sub> + 2<sup><i>k</i><sub><i>i</i></sub></sup>) (each aligned to 2<sup><i>k</i><sub><i>i</i></sub></sup>). On every such coset, the additive subspace polynomial satisfies $`\prod_{u = c_i}^{c_i + 2^{k_i} - 1}(\alpha \oplus \omega_u) = s_{k_i}(\alpha \oplus \omega_{c_i})`$, so

```math
\prod_{u=L}^{U-1}(\alpha \oplus \omega_u) = \prod_{i} s_{k_i}(\alpha \oplus \omega_{c_i})
```

evaluates in **<i>O</i>(log<sup>2</sup> <i>N</i>) field operations** (at most `48` cosets and ≤ 506 squaring steps on <i>N</i> ≤ 2<sup>24</sup>) using zero dense tables! When $`\mathcal{I}_{\text{punc}} \neq \emptyset`$, the parity weights <i>v</i><sub><i>K</i>+<i>r</i></sub> are computed lazily on demand and cached inside Overlay 2 across solver calls (for `GF(2^{16})`, cached when <i>R</i> ≤ 32,768), costing **zero plan RAM and zero setup work on clean stripes**.

### 5.4 $`O(M \log M \log\log M)`$ Zero-Multiply Cantor-to-Monomial Syndrome Extraction

For <i>R</i> &gt; 32 on any LCH engine (`Regime 1`, `PhiLCH16`, `PhiLCH32`), computing $`S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \alpha_{K+r}^t y_r`$ directly via Horner evaluation would cost <i>O</i>(<i>R</i><sup>2</sup>) multiplies (trillions of ops at <i>R</i> = 2<sup>23</sup>). Instead, Cheetah extracts all <i>R</i> monomial syndromes in **<i>O</i>(<i>M</i> log <i>M</i>) field multiplies plus <i>O</i>(<i>M</i> log <i>M</i> loglog <i>M</i>) pure XORs**, where <i>M</i> = 2<sup><i>m</i></sup> is <i>T</i> (HighRate) or <i>N</i><sub>par</sub> (LowRate):

**Step 1 — Cantor LCH `IFFT` of Length <i>M</i>:** Place <i>w</i><sub><i>r</i></sub> := <i>v</i><sub><i>K</i>+<i>r</i></sub> <i>y</i><sub><i>r</i></sub> at index coord(<i>K</i> + <i>r</i>) (zeros elsewhere) and apply an in-place <i>M</i>-point Cantor `IFFT` to obtain the unique novel-basis polynomial $`U(X) = \sum_{k=0}^{M-1} \hat{u}_k \bar{X}_k`$ interpolating <i>U</i>(<i>ω</i><sub><i>c</i></sub>) = <i>w</i><sub><i>c</i></sub> on <i>V</i><sub><i>m</i></sub>. Stages with half-block size ≥ 64 B execute through Cheetah's 5-ISA vector scalers (`scale_gf8`, `scale_gf16`, `scale_gf32_interleaved`) in parallel across the thread pool.

**Step 2 — Zero-Multiply Pure-XOR `cantor_to_monomial` (`c2m_blocked_inplace`) with 2-Span Contiguous SIMD Decomposition:** Because every Cantor basis polynomial $`\bar{X}_k`$ is a monic GF(2)-linear combination of monomials, converting <i>U</i>(<i>X</i>) from the novel basis $`\{\bar{X}_k\}`$ to standard monomial coefficients <i>u</i><sub>0</sub>, …, <i>u</i><sub><i>M</i>−1</sub> (and its inverse `monomial_to_cantor`) requires **zero field multiplications**—only XORs! Splitting <i>m</i> at the largest power of two <i>L</i> = 2<sup>⌊log<sub>2</sub>(<i>m</i> − 1)⌋</sup> &lt; <i>m</i> (with <i>D</i> = 2<sup><i>L</i></sup>) yields the exact per-element XOR recurrence

```math
a(m) = a(L) + a(m - L) + \frac{m - L}{2}, \qquad a(1) = 0,
```

which evaluates to $`a(m) = \frac{1}{4} m \log_2 m`$ whenever <i>m</i> is a power of two (total **<i>O</i>(<i>M</i> log <i>M</i> loglog <i>M</i>) pure XORs**; e.g., 201,326,592 XORs at <i>M</i> = 2<sup>23</sup>).

At every recursion level of width 2 · half with <i>D</i> = 2<sup><i>L</i></sup> ≥ 2, define <i>q</i> := half / <i>D</i> and shift := half − <i>q</i>. Because <i>D</i> ≥ 2 ⇒ shift ≥ <i>q</i>, each of the two ordered Taylor shift XOR calls (`m2c_blocked_inplace` / `c2m_blocked_inplace`) operates on mutually disjoint contiguous source and destination spans (with the second expansion call reading values updated by the first):

```math
[\text{half}, \; \text{half} + q) \cap [\text{half} + \text{shift}, \; 2\cdot\text{half}) = \emptyset, \qquad [q, \; \text{half}) \cap [\text{half}, \; \text{half} + \text{shift}) = \emptyset.
```

Every Taylor expand/unexpand stage therefore executes as two ordered contiguous XOR sweeps (dispatched to vector `kt->mem_xor` on aligned spans—endian-independent, zero scatter/gather!), and each <i>D</i>-strided recursive sub-problem operates directly on contiguous <i>D</i> · sym&#95;bytes-byte super-blocks dispatched across the thread pool above the parallel size gate.

**Step 3 — Reverse-Order <i>s</i><sub><i>m</i></sub>(<i>X</i>) Laurent Division (0 Multiplies!):** By the partial-fraction expansion of <i>U</i>(<i>X</i>) / <i>s</i><sub><i>m</i></sub>(<i>X</i>) over <i>V</i><sub><i>m</i></sub> (using <i>s</i><sub><i>m</i></sub>′(<i>ω</i><sub><i>c</i></sub>) ≡ 1):

```math
\frac{U(X)}{s_m(X)} = \sum_{c=0}^{M-1} \frac{U(\omega_c)}{X - \omega_c} = \sum_{t=0}^{\infty} \left(\bigoplus_{c=0}^{M-1} U(\omega_c) \, \omega_c^t\right) X^{-1 - t} = \sum_{t=0}^{\infty} S_t \, X^{-1 - t}.
```

Multiplying through by the additive polynomial $`s_m(X) = X^M \oplus \bigoplus_{0 \le j \lt m, \, \sigma_{m, j} = 1} X^{2^j}`$ (whose nonzero coefficients <i>σ</i><sub><i>m</i>, <i>j</i></sub> are strictly in {0, 1}!) and equating coefficients of <i>X</i><sup><i>M</i> − 1 − <i>t</i></sup> gives the **exact reverse-order recurrence** reading reversed monomial coefficients from `syn_slot0` into a separate `out_S` syndrome buffer:

```math
S_t = u_{M - 1 - t} \;\oplus\; \bigoplus_{\substack{0 \le j \lt m \\ \sigma_{m, j} = 1 \\ t \ge M - 2^j}} S_{t - (M - 2^j)} \qquad (t = 0, \dots, R - 1),
```

requiring **zero field multiplications**—and **zero XORs** for all <i>t</i> &lt; <i>M</i> − 1 whenever <i>m</i> ∈ {1, 2, 4, 8, 16} (since <i>s</i><sub><i>m</i></sub>(<i>X</i>) = <i>X</i><sup>2<sup><i>m</i></sup></sup> + <i>X</i> has no intermediate terms)!

---

## 6. Native-Packet Projection, Adaptive Key-Equation Solvers & 2-Phase Syndrome-Domain Repair

### 6.1 Packet-Aware Wire Tiling, Native-Packet Projection & Adversarial Immunity

#### Packet-Aware Wire Tiling Contract

Cheetah stores symbols in SIMD-aligned native wire packets of width <i>P</i><sub>pkt</sub>:

- **`GF(2^8)`** (`DirectGF8`, `Regime 1`): <i>P</i><sub>pkt</sub> = 64 B (64 contiguous symbols per packet).
- **`GF(2^{16})`** (`DirectGF16`, `PhiLCH16` planar `[32B lo | 32B hi]`): <i>P</i><sub>pkt</sub> = 64 B (32 symbols per packet).
- **`GF(2^{32})`** (`PhiLCH32`): <i>P</i><sub>pkt</sub> = 128 B planar (`[32B b0 | 32B b1 | 32B b2 | 32B b3]`, 32 symbols per packet), with a 64 B quarter-lane tail (`[16B b0 | 16B b1 | 16B b2 | 16B b3]`, 16 symbols) permitted **strictly** on the final slice [<i>S</i> − 64, <i>S</i>) when <i>S</i> mod 128 = 64.

`TilePartition` enforces three invariants on every scheduled `(abs_off, slice_bytes)` over a stripe of size <i>S</i>: (1) abs&#95;off ≡ 0 (mod <i>P</i><sub>pkt</sub>), (2) every non-terminal slice has slice&#95;bytes ≡ 0 (mod <i>P</i><sub>pkt</sub>), and (3) only the terminal slice (abs&#95;off + slice&#95;bytes = <i>S</i>) may have slice&#95;bytes mod 128 = 64 on 32-bit engines (`encode_slice_zero_null` consumes these pre-validated slices directly without taking a separate `total_shard_bytes` parameter). In Mode 1, `exec_tile = min(S, b_slice_min)` is **never** floored down when <i>S</i> &lt; <i>b</i><sub>slice&#95;min</sub>, ensuring small 32-bit tail stripes (<i>S</i> ∈ {64, 192, …, 4032}) remain one legal terminal slice [0, <i>S</i>) with `num_exec_tiles = 1`.

#### Native-Packet SplitMix64 Projection (Acceleration Heuristic)

Because every symbol lane <i>ℓ</i> across an <i>S</i>-byte stripe has its unknown corrupted shard indices contained inside the same stripe-wide union $`\mathcal{E}_{\text{true}} \subseteq [0, N) \setminus \mathcal{S}_{\text{er}}`$, solving <i>S</i> / sym&#95;bytes independent key equations would be wasteful. Instead, Cheetah compresses the <i>R</i> × <i>B</i><sub>tile</sub> syndrome tile into <i>P</i><sub>0</sub> scalar columns (<i>P</i><sub>0</sub> = 4 in GF(2<sup>8</sup>), <i>P</i><sub>0</sub> = 2 in GF(2<sup>16</sup>) and GF(2<sup>32</sup>)) directly in native wire-packet order (`kProjSalt = 0x5EED1234`):

```math
y^{(p)}_r = \bigoplus_{c} \mu(c, p) \bigoplus_{\ell=0}^{L_c - 1} \lambda(\ell, p) \, \mathrm{Syn}[r, c, \ell] \qquad (0 \le p \lt P_0, \; 0 \le r \lt R),
```

where per-lane weights $`\lambda(\ell, p) \in \mathbb{F}^*`$ and aperiodic per-packet weights $`\mu(c, p) \in \mathbb{F}^*`$ (seeded from absolute packet index <i>c</i>, defeating fixed-period traps such as period-255 flips in GF(2<sup>8</sup>)) are generated via SplitMix64 (mapping `0 -> 1`). Weight buffers are filled in SIMD via `scale_gf{8,16,32}` on pre-packed <i>λ</i>-packets; on GFNI hosts, `project_dot_gf32_col_128_gfni` uses 9 byte-plane YMM accumulators folding <i>α</i> and <i>β</i> once in the scalar epilogue (`9` vs `12` `vgf2p8mulb`, 0 spills). On GF(2<sup>16</sup>) / GF(2<sup>32</sup>), whenever projection runs on a dirty tile, both projection columns <i>p</i> = 0, 1 are computed eagerly together, while the **second solve (<i>p</i> = 1)** is deferred lazily—running before Verify-Only if <i>s</i> = 0 and <i>p</i> = 0 found zero errors, or after Verify-Only if a nonzero residual remains! (In Mode 2, later dirty tiles verify against the already-discovered global support first and skip projection completely whenever that support already clears the tile.)

> **Honest Correctness Basis:** SplitMix64 projection is strictly a **fast, deterministic, reproducible acceleration heuristic**. Cheetah makes no cryptographic or uniform random-oracle claim for projection alone; **100% deterministic correctness** comes exclusively from Theorem 6.1 below.

#### Theorem 6.1 — Zero-Silent-Miscorrection Inside Radius & Seed-Aware Adversarial Immunity

**Theorem 6.1.** *Let $`\mathbf{E}_{\text{comb}} = (\mathbf{E}_D, \mathbf{E}_P)`$ be the true combined error-plus-erasure mask (Section 5.2), whose surviving-slot unknown-corruption support on lane <i>ℓ</i> is $`\mathcal{E}_{\text{unk}}(\ell) := \mathrm{supp}(\mathbf{E}_{\text{comb}}[:, \ell]) \setminus \mathcal{S}_{\text{er}} \subseteq \mathcal{E}_{\text{true}}`$ ($`|\mathcal{E}_{\text{true}}| = e_{\text{true}}`$). Suppose candidate error support $`\hat{\mathcal{E}} \subseteq [0, N) \setminus \mathcal{S}_{\text{er}}`$ with $`|\hat{\mathcal{E}}| \le e_{\max} = \lfloor(R - s)/2\rfloor`$ is tested across all <i>R</i> × <i>S</i> bytes by the Verify-Only residual scan (Section 6.4), producing candidate combined masks $`\hat{\mathbf{E}}`$ with $`\mathrm{supp}(\hat{\mathbf{E}}) \subseteq \hat{\mathcal{E}} \cup \mathcal{S}_{\text{er}}`$ and full-stripe residual $`\mathrm{Res} := G_{\text{sys}} \hat{\mathbf{E}}_D \oplus \hat{\mathbf{E}}_P \oplus \mathrm{Syn}`$.*
1. **Zero Residual Inside Radius (2 <i>e</i><sub>true</sub> + <i>s</i> ≤ <i>R</i>):** *If Res ≡ 0, then $`\hat{\mathbf{E}} \equiv \mathbf{E}_{\text{comb}}`$ bit-for-bit across all <i>S</i> bytes (recovering both unknown corruptions and known erasures identically) with probability 1.*
2. **Nonzero Residual & Guaranteed Convergence (2 <i>e</i><sub>true</sub> + <i>s</i> ≤ <i>R</i>):** *Every linear projection column <i>y</i><sup>(<i>p</i>)</sup> of an in-radius stripe has surviving-slot unknown-corruption support contained in $`\mathcal{E}_{\text{true}}`$ (of weight ≤ <i>e</i><sub>true</sub> ≤ <i>e</i><sub>max</sub>), so solving the initial projection columns produces $`\hat{\mathcal{E}}_0 \subseteq \mathcal{E}_{\text{true}}`$. Whenever Res ≢ 0 (e.g., because a seed-aware adversary crafted corruptions lying in the exact nullspace of all <i>P</i><sub>0</sub> projections), extracting the exact single-lane column Syn[:, <i>ℓ</i><sup>&#42;</sup>] at the deterministic minimum nonzero lane $`\ell^* = \min\{\ell : \exists r,\; \mathrm{Res}[r, \ell] \neq 0\}`$ recovers $`\mathcal{E}_{\text{unk}}(\ell^*) \subseteq \mathcal{E}_{\text{true}}`$ containing at least one new index $`i^* \in \mathcal{E}_{\text{true}} \setminus \hat{\mathcal{E}}`$. Unioning it preserves $`\hat{\mathcal{E}} \subseteq \mathcal{E}_{\text{true}}`$ and strictly enlarges $`|\hat{\mathcal{E}}|`$, converging in at most $`e_{\text{true}} - |\hat{\mathcal{E}}_0|`$ fallback iterations. (Outside radius, any candidate exceeding <i>e</i><sub>max</sub> or failing validation aborts atomically with `CHEETAH_UNCORRECTABLE`.)*

*Proof.*
1. For every symbol lane <i>ℓ</i>, Res[:, <i>ℓ</i>] = 0 implies $`G_{\text{sys}}(\mathbf{E}_{\text{comb}, D}[:, \ell] \oplus \hat{\mathbf{E}}_D[:, \ell]) = \mathbf{E}_{\text{comb}, P}[:, \ell] \oplus \hat{\mathbf{E}}_P[:, \ell]`$, so $`\mathbf{E}_{\text{comb}}[:, \ell] \oplus \hat{\mathbf{E}}[:, \ell]`$ is a valid codeword. Its support is contained in $`\mathcal{E}_{\text{true}} \cup \hat{\mathcal{E}} \cup \mathcal{S}_{\text{er}}`$, whose cardinality is at most <i>e</i><sub>true</sub> + <i>e</i><sub>max</sub> + <i>s</i> ≤ <i>R</i> &lt; <i>d</i><sub>min</sub> = <i>R</i> + 1. Because the only codeword of weight ≤ <i>R</i> is the zero codeword, $`\hat{\mathbf{E}}[:, \ell] = \mathbf{E}_{\text{comb}}[:, \ell]`$ identically for every lane <i>ℓ</i>.
2. By Theorem 5.1, solving any linear combination of syndrome lanes (including <i>y</i><sup>(<i>p</i>)</sup> or a single exact lane Syn[:, <i>ℓ</i><sup>&#42;</sup>]) whose surviving-slot unknown-corruption support lies in $`\mathcal{E}_{\text{true}}`$ ($`2|\mathcal{E}_{\text{true}}| + s \le R`$) uniquely recovers that column's exact surviving-slot unknown-corruption support—a subset of $`\mathcal{E}_{\text{true}}`$. Hence $`\hat{\mathcal{E}}_0 \subseteq \mathcal{E}_{\text{true}}`$ initially and $`\hat{\mathcal{E}} \subseteq \mathcal{E}_{\text{true}}`$ inductively across retries. If Res[:, <i>ℓ</i><sup>&#42;</sup>] ≠ 0, then $`\mathcal{E}_{\text{unk}}(\ell^*)`$ MUST contain at least one index $`i^* \in \mathcal{E}_{\text{true}} \setminus \hat{\mathcal{E}}`$ (otherwise $`\mathrm{supp}(\mathbf{E}_{\text{comb}}[:, \ell^*]) \subseteq \hat{\mathcal{E}} \cup \mathcal{S}_{\text{er}}`$, so the unique in-radius solution on support $`\hat{\mathcal{E}} \cup \mathcal{S}_{\text{er}}`$ would match $`\mathbf{E}_{\text{comb}}[:, \ell^*]`$ and yield Res[:, <i>ℓ</i><sup>&#42;</sup>] = 0). Solving Syn[:, <i>ℓ</i><sup>&#42;</sup>] directly (zero projection cancellation!) recovers $`\mathcal{E}_{\text{unk}}(\ell^*) \ni i^*`$, strictly increasing $`|\hat{\mathcal{E}}|`$ by at least 1 while remaining inside $`\mathcal{E}_{\text{true}}`$, so termination occurs in at most $`e_{\text{true}} - |\hat{\mathcal{E}}_0|`$ iterations. ■

To guarantee **`1T == 64T` determinism** even on shards exceeding 4 GiB, Verify-Only tracks the minimum failing lane inside each tile (<i>B</i><sub>tile</sub> ≤ 64 MiB ⇒ local&#95;lane &lt; 2<sup>26</sup> &lt; 2<sup>32</sup>) via a 4-step atomic minimum-key protocol:
1. Initialize `std::atomic<uint64_t> tile_min_key{UINT64_MAX}`.
2. Each worker packs `local_key = (uint64_t(local_lane) << 32) | uint32_t(r)` and runs a relaxed-load / release-CAS atomic min-update loop.
3. Join / synchronize all workers at the tile boundary.
4. Load `best = tile_min_key.load(acquire)` and reconstruct the full 64-bit global lane `abs_lane = tile_base_lane + size_t(best >> 32)`.

### 6.2 Unified Shifted Forney Key Equation & Adaptive Multi-Tier Solver Cascade

Given a projected (or exact fallback) syndrome column $`S(z) = \sum_{t=0}^{R-1} S_t z^t`$ and known erasure indices $`\mathcal{S}_{\text{er}}`$ ($`|\mathcal{S}_{\text{er}}| = s`$) on any affine GRS engine (all non-Tier-0 shapes), Cheetah handles whichever slot <i>i</i><sub>0</sub> carries evaluation point <i>α</i><sub><i>i</i><sub>0</sub></sub> = 0 (slot `K` in HighRate LCH; slot `0` in LowRate LCH and `DIRECT` Cauchy) uniformly with zero special cases via the **shifted Forney key equation** ([Forney, 1965](#ref-forney1965)):

**1. Unit-Constant Balanced Binary Product Tree for Γ(<i>z</i>) & Strided <i>y</i> = <i>x</i><sup>2</sup> Polynomial Multiplication (`v2.0.0`):** Every factor and intermediate product in $`\Gamma(z) := \prod_{j \in \mathcal{S}_{\text{er}},\, \alpha_j \neq 0}(1 \oplus \alpha_j z)`$ has guaranteed constant term 1. Writing each pair as (1 + <i>z</i> <i>A</i>(<i>z</i>))(1 + <i>z</i> <i>B</i>(<i>z</i>)) = 1 + <i>z</i>(<i>A</i>(<i>z</i>) ⊕ <i>B</i>(<i>z</i>)) ⊕ <i>z</i><sup>2</sup> <i>A</i>(<i>z</i>) <i>B</i>(<i>z</i>) (`build_gamma_product_tree`, using LCH-FFT when <i>R</i> &gt; 256 ∧ <i>s</i> &gt; 32 and schoolbook for small operands) strips the leading 1 before multiplying across the <i>O</i>(<i>s</i> log<sup>2</sup> <i>s</i>) product tree. Separately, whenever an FFT polynomial product exceeds single-transform capacity (`cap < full_len <= 2 * cap`) and 5 temporary FFT slots are available (`poly_mul_lch` in `shard_ec.cpp:1685–1755`), Cheetah splits both operands into even and odd coefficients <i>a</i>(<i>x</i>) = <i>a</i><sub>0</sub>(<i>x</i><sup>2</sup>) + <i>x</i> <i>a</i><sub>1</sub>(<i>x</i><sup>2</sup>), <i>b</i>(<i>x</i>) = <i>b</i><sub>0</sub>(<i>x</i><sup>2</sup>) + <i>x</i> <i>b</i><sub>1</sub>(<i>x</i><sup>2</sup>) (setting <i>y</i> = <i>x</i><sup>2</sup>, [Chen et al., 2026](#ref-chen2026)) and evaluates <i>c</i><sub>even</sub>(<i>y</i>) = <i>a</i><sub>0</sub> <i>b</i><sub>0</sub> ⊕ <i>y</i> · <i>a</i><sub>1</sub> <i>b</i><sub>1</sub> and <i>c</i><sub>odd</sub>(<i>y</i>) = <i>a</i><sub>0</sub> <i>b</i><sub>1</sub> ⊕ <i>a</i><sub>1</sub> <i>b</i><sub>0</sub> (deg<sub><i>y</i></sub> &lt; `cap`) using **4 forward + 2 inverse** size-`cap` LCH transforms (versus 10 in 2 × 2 blocked chunk-pair products).

**2. Shifted Modified Syndrome <i>T</i>(<i>z</i>):** Compute Ξ(<i>z</i>) := Γ(<i>z</i>) <i>S</i>(<i>z</i>) mod <i>z</i><sup><i>R</i></sup> and discard the lowest <i>s</i> coefficients to form

```math
T(z) := \sum_{t=0}^{R' - 1} \Xi_{s + t} \, z^t, \qquad R' := R - s.
```

Then the unknown error locator $`\Lambda(z) = \prod_{i \in \mathcal{E},\, \alpha_i \neq 0}(1 \oplus \alpha_i z)`$ satisfies the standard key equation Λ(<i>z</i>) <i>T</i>(<i>z</i>) ≡ Ω<sub><i>T</i></sub>(<i>z</i>) (mod <i>z</i><sup><i>R</i>′</sup>) with deg Ω<sub><i>T</i></sub> &lt; <i>L</i> := max(deg Λ, deg Ω<sub><i>T</i></sub> + 1) ≤ <i>e</i><sub>max</sub> = ⌊<i>R</i>′/2⌋. Forming the monic forward locator

```math
\tilde{\Lambda}(X) := X^L \, \Lambda(1 / X)
```

automatically carries <i>X</i> = 0 as a simple root whenever the zero-point slot <i>i</i><sub>0</sub> (<i>α</i><sub><i>i</i><sub>0</sub></sub> = 0) lies in $`\mathcal{E}`$ (since deg Λ = <i>L</i> − 1), unifying $`i_0 \in \mathcal{S}_{\text{er}}`$, $`i_0 \in \mathcal{E}`$, and $`i_0 \notin \mathcal{S}_{\text{er}} \cup \mathcal{E}`$!

Cheetah solves $`(T_0, \dots, T_{R'-1}) \mapsto (L, \tilde{\Lambda})`$ through a **4-Tier Solver Cascade** (`shard_ec.cpp`), gated upfront on <i>e</i><sub>max</sub> &gt; 0 (so <i>s</i> = <i>R</i> − 1 skips 100% of projection and key-equation solving while Verify-Only checks the remaining parity equation):

**Tier 0 — Engine-Specific <i>R</i> = 1, 2 Fastpaths:**
- `R = 1` (RAID-5): <i>s</i> = 0 with mismatch immediately returns `CHEETAH_UNCORRECTABLE`; <i>s</i> = 1 performs pure XOR recovery.
- `R = 2, s = 0` (RAID-6): <i>O</i>(1) discrete-log ratio <i>d</i> = log<sub><code>0x03</code></sub>(Syn[1] / Syn[0]) (or parity-only if one row is zero), certified across all <i>S</i> bytes.
- `R = 2, s = 0` (`Direct GF(2^{16})`): <i>O</i>(1) Möbius inversion of $`C'_{1, d} / C'_{0, d} = \frac{(K + 1)(K \oplus d)}{K((K + 1) \oplus d)}`$ directly yields <i>d</i>, certified across all <i>S</i> bytes.

**Tier 1 — Closed-Form <i>e</i> ≤ 2 (<i>O</i>(1) Candidate Coefficients + Θ(<i>R</i>′) Recurrence Verification, <i>R</i>′ ≥ 2):**

*Case <i>e</i> = 1:* $`T_0 \neq 0, T_{1 \dots R'-1} = 0 \implies \tilde{\Lambda}(X) = X`$; or <i>T</i><sub>0</sub>, <i>T</i><sub>1</sub> ≠ 0 with <i>T</i><sub><i>t</i></sub> = (<i>T</i><sub>1</sub> / <i>T</i><sub>0</sub>) <i>T</i><sub><i>t</i>−1</sub> for all $`t \in [2, R') \implies \tilde{\Lambda}(X) = X \oplus (T_1 / T_0)`$.

*Case <i>e</i> = 2 (<i>R</i>′ ≥ 4):* Single unified Hankel determinant Δ<sub>2</sub> := <i>T</i><sub>0</sub> <i>T</i><sub>2</sub> ⊕ <i>T</i><sub>1</sub><sup>2</sup> ≠ 0 gives

```math
\Lambda_1 = \frac{T_0 T_3 \oplus T_1 T_2}{\Delta_2}, \qquad \Lambda_2 = \frac{T_1 T_3 \oplus T_2^2}{\Delta_2},
```

verified in Θ(<i>R</i>′) across all <i>t</i> ∈ [2, <i>R</i>′)—uniformly covering both the <i>α</i><sub><i>i</i></sub> = 0 slot AND identical-error-value cancellation <i>A</i> = <i>B</i> ⇒ <i>T</i><sub>0</sub> = 0 (where Δ<sub>2</sub> = <i>T</i><sub>1</sub><sup>2</sup> ≠ 0)!

**Tier 1.5 — Incremental Adaptive Prefix Berlekamp–Massey (`64 -> 256 -> 1024`) + Zero-Padded Overlap-Save Additive Cantor FFT Tail Check (`v2.0.0`):**
- Instead of running a fixed 1,024-step BM loop upfront, `adaptive_prefix_berlekamp_massey` (`shard_ec.cpp:2412–2454`) runs resumable `PolyArena`-backed scalar Berlekamp–Massey ([Berlekamp, 1968](#ref-berlekamp1968); [Massey, 1969](#ref-massey1969)) through **`4×` checkpoints <i>P</i> ∈ {64, 256, 1024}** (each capped at <i>R</i>′). At each intermediate checkpoint (<i>P</i> &lt; <i>R</i>′), if 0 &lt; 2<i>L</i> &lt; <i>P</i> (exiting early for <i>e</i> ≤ 31, 127, 511 respectively) and <i>L</i> ≤ ⌊<i>R</i>′/2⌋, Cheetah verifies the remaining tail <i>T</i>[<i>P</i> … <i>R</i>′ − 1]; on any mismatch, BM resumes incrementally from `i_cur` to the next checkpoint. When <i>P</i> = <i>R</i>′, 0 &lt; <i>L</i> ≤ ⌊<i>R</i>′/2⌋ (permitting 2<i>L</i> = <i>R</i>′) solves directly without a separate tail check.
- **Tail Verification (`verify_key_eq_tail`, `shard_ec.cpp:2311–2407`):** Verifies $`[z^t]\big(C(z) \cdot T(z)\big) \equiv 0`$ across all <i>t</i> ∈ [<i>P</i>, <i>R</i>′) with lag := max(<i>L</i>, deg(<i>C</i>)), tail&#95;fmas := deg(<i>C</i>) · (<i>R</i>′ − <i>P</i>), and blk&#95;sz := min(max&#95;cap, next&#95;pow2(max(64, 4 · lag))):
  - Takes the zero-memory scalar recurrence scan whenever the field is GF(2<sup>8</sup>) (`f.bits == 8`, always scalar), or tail&#95;fmas ≤ 131,072 on GF(2<sup>16</sup>) / GF(2<sup>32</sup>), or blk&#95;sz ≤ lag + deg(<i>C</i>) (insufficient FFT capacity).
  - Otherwise, runs **zero-padded overlap-save additive Cantor FFT** verification with segment capacity seg&#95;cap = blk&#95;sz − deg(<i>C</i>) and step seg&#95;cap − lag: chunk-parallel workers verify disjoint chunks in stack-local `es_local[8192]` buffers (with `fft.buf[0]` holding the transformed <i>C</i>) whenever a multi-threaded pool is active (`pool && pool->num_threads() > 1`), blk&#95;sz · sb ≤ 8192 B, and there are ≥ 4 chunks (`shard_ec.cpp:2383–2400`), while single-threaded calls and larger `blk_sz` run strictly in `fft.buf[0..1]` (with internal FFT parallelism when threaded).
  - *Why strict zero-padding is essential for additive Cantor FFT:* Unlike cyclic multiplicative FFTs (which reduce modulo <i>X</i><sup>blk&#95;sz</sup> − 1, confining wraparound strictly to indices [0, lag) ), an additive Cantor FFT of length blk&#95;sz computes the polynomial product modulo $`s_m(X) = X^{\text{blk\_sz}} \oplus \bigoplus \sigma_{m,j} X^{2^j}`$, whose intermediate powers <i>X</i><sup>2<sup><i>j</i></sup></sup> can fold wraparound terms into [lag, seg&#95;cap) if deg(seg) + deg(<i>C</i>) ≥ blk&#95;sz. Choosing seg&#95;cap = blk&#95;sz − deg(<i>C</i>) guarantees deg(seg) + deg(<i>C</i>) ≤ blk&#95;sz − 1 (**zero modular wraparound!**).
- By Massey's LFSR uniqueness theorem, zero tail discrepancy across [<i>P</i>, <i>R</i>′) certifies that (<i>L</i>, <i>C</i>) is exact—costing <i>O</i>(deg(<i>C</i>)(<i>R</i>′ − <i>P</i>)) on the scalar tail path or <i>O</i>(<i>R</i>′ log <i>L</i>) field multiplies plus <i>O</i>(<i>R</i>′ log <i>L</i> loglog <i>L</i>) basis-conversion XORs on the FFT tail path. (For <i>R</i>′ ≤ 1024, scalar BM solves all <i>e</i> ≤ ⌊<i>R</i>′/2⌋ directly.)

**Tier 1.75 — Adaptive Prefix-Half-GCD (`4096 -> 16384 -> ...`, <i>R</i>′ ≥ 12,288, `v2.0.0`):**
- When `use_fft` is active and Tier 1.5 does not terminate (`shard_ec.cpp:3228–3247`), Cheetah probes Half-GCD on **`4×` geometrically growing prefixes <i>P</i> ∈ {4096, 16384, 65536, …} while <i>P</i> ≤ ⌊<i>R</i>′/3⌋** (hence eligible whenever <i>R</i>′ ≥ 12,288). If 0 &lt; 2<i>L</i> &lt; <i>P</i>, <i>L</i> ≤ ⌊<i>R</i>′/2⌋, and `verify_key_eq_tail` passes on [<i>P</i>, <i>R</i>′), medium-large error counts (512 ≤ <i>e</i> ≪ <i>R</i>′/2) finish in <i>O</i>(<i>e</i> log<sup>2</sup> <i>e</i> + <i>R</i>′ log <i>e</i>) rather than <i>O</i>(<i>R</i>′ log<sup>2</sup> <i>R</i>′); otherwise execution escalates cleanly to full Tier 2 Half-GCD.

**Tier 2 — Explicit-Stack Iterative Half-GCD (<i>R</i>′ &gt; 1024):**

*Explicit-Stack Architecture:* Implements iterative Half-GCD ([von zur Gathen & Gerhard, 2013](#ref-vzgg2013), Alg. 11.4) over an explicit fixed-capacity stack (`kMaxHgcdFrames = 24` slots covering the ≤ ⌈log<sub>2</sub>(2<sup>24</sup>/64)⌉ + 1 = 19 maximum active depth; zero recursion, zero heap allocations) with a degree-64 Euclidean leaf (`kHgcdLeafDeg = 64`).

*Characteristic-2 Frobenius Newton-Reciprocal Division:* Fast polynomial division doubles the reciprocal via

```math
g_{2k}(x) = \big(\mathrm{rev}(b) \bmod x^{2k}\big) \cdot g_k(x)^2 \bmod x^{2k},
```

requiring only **one** polynomial multiplication per doubling step (since squaring $`g_k(x)^2 = \sum g_{k,i}^2 x^{2i}`$ is <i>O</i>(<i>k</i>) in characteristic 2!), followed by the half-width remainder <i>a</i><sub>0 … deg <i>b</i> − 1</sub> ⊕ (<i>q</i> · <i>b</i>)<sub>0 … deg <i>b</i> − 1</sub>.

*Complexity & Workspace:* Single-transform LCH polynomial multiplication (full&#95;len ≤ cap) runs strictly in-place in 2 buffers (`fft.buf[0..1]`), the `cap < full_len <= 2 * cap` strided <i>y</i> = <i>x</i><sup>2</sup> path acquires 5 temporary slots (`TempFftSlots`), and products exceeding `2 * cap` fall back to chunk-pair blocking—yielding total Tier-2 complexity **<i>O</i>(<i>R</i>′ log<sup>2</sup> <i>R</i>′) field multiplies + <i>O</i>(<i>R</i>′ log<sup>2</sup> <i>R</i>′ loglog <i>R</i>′) pure XORs** inside the fixed Overlay-2 workspace budget (`max(2, p0) * align64(M_syn * sb) + 20 * align64(R * sb) + 5 * align64(fft_sz * sb)`).

### 6.3 Tiered Deterministic `noexcept` Root Finders

Once $`\tilde{\Lambda}(X)`$ of degree <i>L</i> ≤ <i>e</i><sub>max</sub> is found, Cheetah extracts all <i>L</i> roots deterministically with zero heap allocations and zero exceptions:

**1. <i>L</i> = 1:** <i>O</i>(1) direct inverse map `slot_of_alpha(r_1)` via 3-LUT Cantor inverse (`cb8_inv`, rejecting `(r_1 >> 24) != 0` in `PhiLCH32`).

**2. <i>L</i> = 2:** <i>O</i>(1) recursive Artin–Schreier quadratic solver for <i>X</i><sup>2</sup> + <i>b</i> <i>X</i> + <i>c</i> = 0 (<i>X</i> = <i>b</i> <i>t</i>, <i>t</i><sup>2</sup> + <i>t</i> = <i>c</i> / <i>b</i><sup>2</sup> = : <i>τ</i>). Solving <i>t</i><sup>2</sup> + <i>t</i> = <i>τ</i> in GF(2<sup>2<i>k</i></sup>) = GF(2<sup><i>k</i></sup>)[<i>u</i>]/(<i>u</i><sup>2</sup> + <i>u</i> + <i>γ</i>) decomposes cleanly into two half-width solves:

```math
t_1^2 + t_1 = \tau_1, \qquad t_0^2 + t_0 = \tau_0 \oplus \gamma t_1^2 \quad (\text{flip } t_1 \leftarrow t_1 \oplus 1 \text{ if } \mathrm{Tr}(\tau_0 \oplus \gamma t_1^2) = 1),
```

requiring 1, 2, or 4 `GF(2^8)` 256-byte LUT lookups over GF(2<sup>8</sup>), GF(2<sup>16</sup>), or GF(2<sup>32</sup>).

**3. <i>L</i> ≥ 3:**
- **Small <i>N</i> ≤ 256:** Direct Horner Chien evaluation across surviving points.
- **Small/Medium <i>L</i> ≤ 64 at Large <i>N</i> — 100% Deterministic `noexcept` Cantor–Zassenhaus ([Cantor & Zassenhaus, 1981](#ref-cz1981)):** Uses <i>O</i>(<i>d</i>) characteristic-2 Frobenius squaring to run the exact splitting + square-free test <i>p</i>(<i>X</i>) ∣ (<i>X</i><sup>2<sup><i>b</i></sup></sup> + <i>X</i>) and compute trace polynomials Tr(<i>c</i> <i>X</i>) mod <i>f</i>(<i>X</i>). Runs up to 32 deterministic SplitMix64 trials, followed by a **provably terminating basis escape** over <i>c</i> = 2<sup>0</sup>, 2<sup>1</sup>, …, 2<sup><i>b</i>−1</sup>: because the binary trace pairing $`(c, \delta) \mapsto \mathrm{Tr}_{\mathbb{F}_{2^b}/\mathbb{F}_2}(c \delta)`$ is non-degenerate, for any two distinct roots <i>α</i> ≠ <i>β</i> at least one basis vector <i>c</i> = 2<sup><i>k</i></sup> satisfies Tr(<i>c</i> <i>α</i>) ≠ Tr(<i>c</i> <i>β</i>) and is mathematically guaranteed to split <i>f</i> in ≤ <i>b</i> trials.
- **Large <i>L</i> &gt; 64 — Parallel Input-Pruned LCH-FFT:** Evaluates $`\tilde{\Lambda}(X)`$ in parallel across <i>q</i> = next&#95;pow2(<i>L</i> + 1)-sized cosets of the parent domain $`V_{\log_2 N_{\text{par}}}`$ in <i>O</i>(<i>N</i><sub>par</sub> log <i>L</i>) field multiplies (plus <i>O</i>(<i>L</i> log <i>L</i> loglog <i>L</i>) basis-conversion XORs). For forced `DirectGF16` (where user slots are integers [0, <i>N</i>) while Cantor maps high bytes via `cb8_fwd`), evaluation starts from the full `65,536`-element field domain <i>V</i><sub>16</sub> and prunes cosets by testing exact `cb8_fwd[hb] <= ((N - 1) >> 8)` across every high byte `hb` in the coset—skipping empty cosets (up to 128× fewer FFTs) without missing non-contiguous high-byte slots for <i>N</i> &gt; 512.

**4. Strict Validation:** Every root must map to a distinct surviving user index in $`[0, N) \setminus \mathcal{S}_{\text{er}}`$; otherwise `CHEETAH_UNCORRECTABLE` is returned with zero caller shard or recovery-destination buffer mutations (recording failure metadata in `CheetahErrorReport` if supplied).

### 6.4 Dual Memory Policy, Verify-Then-Commit Atomicity & 3 Syndrome-Domain Repair Paths

#### Fused Zero-Buffer Verification (`cheetah_plan_verify`)

Every codec implements `verify_fused` with **zero external <i>R</i> × <i>v</i><sub>tile</sub> syndrome matrix**; native and portable LCH codecs share the monotone tile cap (`src/internal/core/codec_api.hpp`), while `Direct` backends use dedicated small chunk tiles (e.g., `8,192 B` on native `DirectGF16`, `4,096 B` on portable Direct):

```math
v_{\text{tile\_cap}}(R, P_{\text{pkt}}, \text{slab\_rows}) := \max\!\left(P_{\text{pkt}},\; \left\lfloor \frac{\max\!\left(\lfloor 16\text{ MiB} / R \rfloor,\; \min\!\left(4096,\; \lfloor 256\text{ MiB} / \max(1, 2 \cdot \text{slab\_rows}) \rfloor\right)\right)}{P_{\text{pkt}}} \right\rfloor P_{\text{pkt}}\right).
```

Computed parity rows are XOR-compared and OR-reduced against `recovery_data[]` via `xor_cmp_or_reduce` (SIMD registers on GFNI/AVX2/NEON; scalar XOR+OR on Scalar)—directly against the in-place transform workspace slab (or small stack post-transform tile) on LCH paths, and after materializing L1-resident stack parity tiles on both native and portable `DirectGF8` / `DirectGF16` (`regime0_direct.cpp`, `portable_codecs.cpp`; `K = R = 1` compares `original_data[0]` directly with zero staging). For pointer addressing, native and portable `DirectGF8` stage shifted source pointers on the stack, while native `DirectGF16` stages shifted pointers on the stack for <i>K</i> ≤ 1024 and allocates a <i>K</i>-pointer workspace table using an `8,192 B` stack parity tile when <i>K</i> &gt; 1024, <i>R</i> &gt; 1. Stack-resident codecs—all `DirectGF8` shapes, `DirectGF16` (<i>K</i> ≤ 1024), all `PortableDirect*` codecs, and every `R = 1` RAID-5 engine across all 6 ISAs—report **`0 B`** verify workspace and accept `(NULL, 0)`.

#### Dual Memory Policy (`TilePartition`) & Single Overflow-Checked Workspace Layout

To avoid multi-gigabyte syndrome blowups on `4M`/`16M` stripes while preserving single-pass speed on small/medium stripes, `cheetah_plan_correct` and `cheetah_plan_locate` partition the <i>S</i>-byte stripe through one shared `TilePartition` sized against a target of `cap_syn = 64 MiB` (subject to the 1-packet floor <i>P</i><sub>pkt</sub>, so <i>R</i> · <i>B</i><sub>tile</sub> can exceed `64 MiB` when <i>R</i> · <i>P</i><sub>pkt</sub> &gt; 64 MiB, e.g., balanced 2<sup>24</sup>):

```math
b_{\text{tile\_cap}}(R) := \max\!\left(P_{\text{pkt}},\; \left\lfloor \frac{\lfloor 64\text{ MiB} / R \rfloor}{P_{\text{pkt}}} \right\rfloor P_{\text{pkt}}\right), \qquad B_{\text{tile}}(R, S) := \min(S, b_{\text{tile\_cap}}(R)).
```

- **Mode 1 (1-Pass, <i>S</i> ≤ <i>b</i><sub>tile&#95;cap</sub>(<i>R</i>)):** Computes `Syn` in scaled slices $`b_{\text{slice\_min}} = \mathrm{align\_down}_{P_{\text{pkt}}}\!\big(\mathrm{clamp}(4\text{ MiB}/R,\; \min(4096, b_{\text{tile\_cap}}),\; b_{\text{tile\_cap}})\big)`$ (skipping clean zero tiles and cost-model-gating speculative zero-write `verify_fused` on intact <i>s</i> = 0 stripes so clean scrubs run at 1.0× `verify` speed!), solves once, runs full-stripe Verify-Only, and commits directly into caller buffers.
- **Mode 2 (Bounded-Workspace Packet-Tiled, <i>S</i> &gt; <i>b</i><sub>tile&#95;cap</sub>(<i>R</i>)):** Pass 1 certifies and unions the global support $`\hat{\mathcal{E}}_{\text{global}}`$ across super-tiles of size <i>B</i><sub>tile</sub> (skipping clean tiles completely, aborting atomically if $`2|\hat{\mathcal{E}}_{\text{global}}| + s \gt R`$); Pass 2 replays only dirty tiles via the infallible pre-validated `encode_slice_zero_null` contract (zero-filling clean erased slices with zero data reads).

One unified overflow-checked bump allocator (`build_shard_ec_layout`) performs both sizing and 64B-aligned carving into **Region A (Persistent)** (`syn_buf`, `dirty_tile_bits`, `syn_ptrs`, `support_slot0..3`, `proj_cols`, `support_tables`, `hr_blk_offsets`, `hr_blk_items`—never clobbered by Mode-2 Pass 2) and **Region B (Mutually-Exclusive Overlays)** `max(Overlay 1 Tile Encode [live codec->workspace_bytes(B_tile)], Overlay 2 Solver, Overlay 3a Support Setup, Overlay 3b Sub-Tiled Repair)`, with total `correct`/`locate` workspace max(Region A + Region B, verify&#95;ws(<i>S</i>)) (`shard_ec.cpp:4483–4488`) so speculative zero-write `verify_fused` never exceeds the caller workspace.

#### Three 2-Phase Syndrome-Domain Repair Paths

Let $`\mathcal{U}_D \subseteq [0, K)`$ ($`|\mathcal{U}_D| = m_D`$) index dirty data shards and $`\mathcal{U}_P \subseteq [0, R)`$ ($`|\mathcal{U}_P| = m_P`$) index dirty parity rows, so the global dirty shard set is $`\mathcal{U} = \mathcal{U}_D \cup \{K + r : r \in \mathcal{U}_P\} = \hat{\mathcal{E}} \cup \mathcal{S}_{\text{er}}`$ (<i>m</i> = <i>m</i><sub><i>D</i></sub> + <i>m</i><sub><i>P</i></sub> ≤ <i>R</i>) and the clean parity row set is $`\mathcal{V}_P = [0, R) \setminus \mathcal{U}_P`$ ($`|\mathcal{V}_P| = R - m_P`$). Every repair path executes a mutation-free **Verify-Only Scan** before any byte is written, and streams directly into caller buffers during **Commit** inside bounded sub-tiles (`r_tile_a = min(B_tile, max(P_pkt, 4096))`; `r_tile_bc = min(B_tile, align_down_pkt(clamp(16 MiB / (2T), 256, 65536)))`):

**Path A — Direct Submatrix Inverse on `Syn` (unconditionally capped at `kPathAMaxTargets = 16` on all LCH engines; plus `DIRECT`):**
- Factors <i>M</i><sup>−1</sup> (<i>M</i><sub><i>a</i>, <i>b</i></sub> = <i>G</i><sub><i>r</i><sub><i>a</i></sub>, <i>d</i><sub><i>b</i></sub></sub>) once per distinct support into persistent `Region A.support_tables` (using specialized <i>m</i><sub><i>D</i></sub> = 0, 1 fastpaths, Gauss–Jordan for <i>m</i><sub><i>D</i></sub> ∈ {2, 3, 4}, and an exact <i>O</i>(<i>m</i><sub><i>D</i></sub><sup>2</sup>) characteristic-2 normalized Cauchy inverse `cauchy_invert_direct` on normalized `DIRECT` when <i>m</i><sub><i>D</i></sub> &gt; 4).
- When <i>m</i><sub><i>D</i></sub> + <i>m</i><sub><i>P</i></sub> = <i>R</i> (zero clean check equations), Verify-Only immediately returns `kNoBadLane` (eliminating 50% of matrix passes on full-erasure Path A!).
- Otherwise, Verify-Only computes clean check rows on-the-fly—using 64-row Montgomery `batch_inv` batches on LCH engines—or from a persistent Mode-2 check-row cache storing columns selected by `u_data` in unused `support_tables` tail or `hr_blk_items`, parallelized across rows (large <i>R</i>) or packet-aligned byte chunks (small <i>R</i>).

**Path B — High-Rate Syndrome-Domain Alg 5 + Zero-Tail Degree Theorem (<i>m</i><sub><i>D</i></sub> &gt; 16, <i>R</i> ≤ <i>K</i>):**
Define the Path B locator polynomial Λ<sub>B</sub>(<i>X</i>) (matching Section 3.5's zero-virtual-padding locator) as $`\Lambda_{\text{B}}(X) := \Lambda_{\mathcal{U}}(X) Q_d(X)`$ on **Zero-Spillover** (degree <i>m</i> + <i>T</i> − <i>R</i>, where $`\Lambda_{\mathcal{U}}(X) = \prod_{u \in \mathcal{U}}(X \oplus \alpha_u)`$ and $`Q_d(X) = \prod_{c=R}^{T-1}(X \oplus \omega_c)`$) and $`\Lambda_{\text{B}}(X) := \Lambda_{\mathcal{U}}(X)`$ on **Spillover** (degree <i>m</i>). Let <i>λ</i><sub>par</sub>[<i>r</i>] := Λ<sub>B</sub>(<i>ω</i><sub><i>r</i></sub>) for <i>r</i> ∈ [0, <i>R</i>) (automatically zero **weight** on dirty parities $`r \in \mathcal{U}_P`$, while the raw `Syn[r]` values remain untouched—and may cancel to zero if data-error and parity-error contributions coincide on row <i>r</i>—and are used during Commit).

**Theorem 6.2 (High-Rate Zero-Tail Degree Theorem).** *For both Zero-Spillover and Spillover HighRate LCH profiles (including corrupted spillover data), let $`z := \mathrm{IFFT}_0(\mathrm{Syn}_{\text{sub}} \cdot \lambda_{\text{par}}) \in \mathbb{F}^T`$ (with length-<i>T</i> input equal to Syn[<i>r</i>] · <i>λ</i><sub>par</sub>[<i>r</i>] on <i>r</i> ∈ [0, <i>R</i>)—automatically zero on dirty parities $`r \in \mathcal{U}_P`$ since <i>λ</i><sub>par</sub>[<i>r</i>] = 0—and zero on [<i>R</i>, <i>T</i>)). Then Syn<sub>sub</sub> is consistent with some error vector supported on $`\mathcal{U}`$ if and only if the top <i>R</i> − <i>m</i> novel-basis coefficients vanish:*

```math
z\big[T - (R - m) \dots T - 1\big] \equiv 0 \iff \mathrm{Res}[r] \equiv 0 \quad \forall r \in \mathcal{V}_P.
```

*Proof.* Fitting <i>m</i><sub><i>D</i></sub> dirty data unknowns against $`|\mathcal{V}_P| = R - m_P`$ clean parity equations leaves (<i>R</i> − <i>m</i><sub><i>P</i></sub>) − <i>m</i><sub><i>D</i></sub> = <i>R</i> − <i>m</i> independent linear parity checks.
- *(⇒, consistency implies zero tail):* Suppose $`\mathrm{Syn}|_{\mathcal{V}_P} = G_{\mathcal{V}_P, \mathcal{U}_D} \mathbf{E}_D`$ for some error vector $`\mathbf{E}_D`$ supported on $`\mathcal{U}_D`$, and let <i>P</i><sub>err</sub>(<i>X</i>) be the systematic codeword polynomial encoding $`(\mathbf{E}_D, G_{\text{sys}} \mathbf{E}_D)`$. Because <i>P</i><sub>err</sub>(<i>ω</i><sub><i>c</i></sub>) = 0 on every clean or shortened bulk coordinate while Λ<sub>B</sub>(<i>ω</i><sub><i>c</i></sub>) = 0 on every dirty bulk coordinate, the bulk vanishing quotient <i>U</i>(<i>X</i>) := <i>s</i><sub><i>n</i></sub>(<i>X</i>) / <i>s</i><sub><i>t</i></sub>(<i>X</i>) (degree <i>N</i><sub>par</sub> − <i>T</i>) divides <i>P</i><sub>err</sub>(<i>X</i>) Λ<sub>B</sub>(<i>X</i>): write <i>P</i><sub>err</sub>(<i>X</i>) Λ<sub>B</sub>(<i>X</i>) = <i>U</i>(<i>X</i>) <i>Q</i>(<i>X</i>). Counting degrees in both profiles—Zero-Spillover (deg <i>P</i><sub>err</sub> &lt; <i>N</i><sub>par</sub> − <i>T</i>, deg Λ<sub>B</sub> = <i>m</i> + <i>T</i> − <i>R</i>) and Spillover (deg <i>P</i><sub>err</sub> &lt; <i>N</i><sub>par</sub> − <i>R</i>, deg Λ<sub>B</sub> = <i>m</i>)—yields deg <i>Q</i> &lt; <i>T</i> − (<i>R</i> − <i>m</i>). On Block 0 (<i>V</i><sub><i>t</i></sub>), <i>U</i>(<i>ω</i><sub><i>i</i></sub>) ≡ 1, so <i>Q</i>(<i>ω</i><sub><i>i</i></sub>) = <i>P</i><sub>err</sub>(<i>ω</i><sub><i>i</i></sub>)Λ<sub>B</sub>(<i>ω</i><sub><i>i</i></sub>), which equals Syn[<i>r</i>] · <i>λ</i><sub>par</sub>[<i>r</i>] on $`\mathcal{V}_P`$ and vanishes on $`\mathcal{U}_P \cup [R, T)`$. Hence <i>z</i>(<i>X</i>) ≡ <i>Q</i>(<i>X</i>) and <i>z</i>[<i>T</i> − (<i>R</i> − <i>m</i>) … <i>T</i> − 1] ≡ 0.
- *(⇐, zero tail implies consistency):* Any polynomial <i>z</i>(<i>X</i>) of degree &lt; <i>T</i> − (<i>R</i> − <i>m</i>) = <i>m</i><sub><i>D</i></sub> + <i>m</i><sub><i>P</i></sub> + (<i>T</i> − <i>R</i>) vanishing at all <i>m</i><sub><i>P</i></sub> + (<i>T</i> − <i>R</i>) distinct points of $`\mathcal{U}_P \cup [R, T)`$ lies in a subspace of exact dimension <i>m</i><sub><i>D</i></sub>. Since <i>λ</i><sub>par</sub>[<i>r</i>] ≠ 0 on every $`r \in \mathcal{V}_P`$, the linear map $`\mathrm{Syn}|_{\mathcal{V}_P} \mapsto z`$ is injective; therefore the kernel of the (<i>R</i> − <i>m</i>)-coefficient tail check inside $`\mathbb{F}^{\mathcal{V}_P}`$ has dimension at most <i>m</i><sub><i>D</i></sub>. Because the MDS submatrix image $`\mathrm{im}(G_{\mathcal{V}_P, \mathcal{U}_D})`$ already lies inside this kernel and has full column rank <i>m</i><sub><i>D</i></sub> ≤ <i>R</i> − <i>m</i><sub><i>P</i></sub>, the two subspaces coincide identically, forcing Res[<i>r</i>] ≡ 0 for all $`r \in \mathcal{V}_P`$. ■

When <i>m</i> = <i>R</i> (empty tail), Verify-Only returns immediately with `out_slab1_ready = false` (zero IFFTs) and Commit computes <i>z</i> directly; for <i>m</i> &lt; <i>R</i>, Verify-Only runs **only one <i>T</i>-point `IFFT_0` per processed sub-tile** (zero dirty-block `FFT_b` calls!), and in Mode 1 when <i>m</i> &lt; <i>R</i>, there is a single sub-tile, **and** exactly one dirty execution tile (`dirty_tile_count == 1`), Commit directly **reuses Slab 1 <i>z</i>** to emit dirty bulk data via sparse-block `FFT_b(z)` (using CSR dirty-block metadata in `Region A.hr_blk_offsets` / `hr_blk_items`) and dirty spillover/parity masks via formal derivative <i>z</i>′ + `FFT_0(z')` in Slab 2!

**Path C — Low-Rate Clean-Block Shortcut & 2-Slab Streaming Alg 4 (<i>m</i><sub><i>D</i></sub> &gt; 16, <i>K</i> &lt; <i>R</i>):**
- **Clean-Block Shortcut:** If any full bulk parity block <i>b</i><sup>&#42;</sup> ≥ 1 contains zero dirty parities ($`\mathcal{U}_P \cap \text{blk}(b^*) = \emptyset`$), recover coeffs = IFFT<sub><i>b</i><sup>&#42;</sup></sub>(Syn<sub><i>b</i><sup>&#42;</sup></sub>) in **Slab 2** and <i>b</i><sub>0</sub> = FFT<sub>0</sub>(coeffs) in **Slab 1** (`shard_ec.cpp:6559, 6580`) in <i>O</i>(<i>K</i> log <i>K</i>). Verify clean data <i>b</i><sub>0</sub>[<i>j</i>] = 0 ($`j \notin \mathcal{U}_D`$), degree/shortening (`b0[K..T-1] == 0` Zero-Spillover or `coeffs[K..T-1] == 0` Spillover), clean Block-0 spillover parities <i>b</i><sub>0</sub>[<i>K</i> + <i>s</i>] = Syn[bulk&#95;r + <i>s</i>], and bulk blocks `blk != b*`—accumulating the minimum `bad_lane` across **both** Block 0 and all bulk blocks!
- **General 2-Slab Streaming Alg 4 Fallback:** When every full bulk parity block contains a dirty parity, run strictly in 2 reusable <i>T</i> × <i>r</i><sub>tile&#95;bc</sub> slabs:
  1. Explicitly zero all <i>T</i> coordinates of Block-0 Slab 1 before loading clean spillover parities <i>y</i><sub>0</sub>[<i>K</i> + <i>s</i>] = Syn[bulk&#95;r + <i>s</i>] · <i>λ</i><sub>par</sub>[bulk&#95;r + <i>s</i>].
  2. Accumulate $`g = \mathrm{deriv}\!\big(\mathrm{IFFT}_0(y_0)\big) \;\oplus\; \bigoplus_{\text{blk} \ge 1} s_t(\omega_{\text{blk}\cdot T})^{-1} \, \mathrm{IFFT}_{\text{blk}}(y_{\text{blk}})`$ (matching Section 3.5: formal derivative applies **only** to Block 0, while each bulk block blk ≥ 1 is scaled by <i>s</i><sub><i>t</i></sub>(<i>ω</i><sub>blk · <i>T</i></sub>)<sup>−1</sup> with no derivative!), run `ev0 = FFT_0(g)` in-place in Slab 1, extract <i>b</i><sub>0</sub>[<i>d</i>] = ev<sub>0</sub>[<i>d</i>] · <code>inv_lam_d</code>[<i>d</i>] ($`d \in \mathcal{U}_D`$), and extrapolate Block-0 spillover slots <i>b</i><sub>0</sub>[<i>K</i> … <i>T</i> − 1] on LowRate Spillover.
  3. **Live-<i>b</i><sub>0</sub> Ordering Before In-Place `IFFT_0`:** While <i>b</i><sub>0</sub> is still live in Slab 1, Verify-Only checks clean Block-0 spillover parities <i>b</i><sub>0</sub>[<i>K</i> + <i>s</i>] = Syn[bulk&#95;r + <i>s</i>], and Commit emits dirty data masks <i>b</i><sub>0</sub>[<i>d</i>] AND dirty Block-0 spillover parity masks **`Syn[bulk_r + s] ^ b0[K + s]`** (since Syn[<i>r</i>] = <i>b</i><sub>0</sub>[<i>K</i> + <i>s</i>] ⊕ <i>E</i><sub><i>P</i></sub>[<i>r</i>]). Only **after** Block-0 emission does Slab 1 overwrite in-place with coeffs = IFFT<sub>0</sub>(<i>b</i><sub>0</sub>) and stream bulk blocks `blk = 1 .. num_blocks - 1` into Slab 2, verifying `ev == Syn` on clean parities or emitting `Syn ^ ev` directly into caller parity buffers!

---

## 7. Pure-`(K, R)` Wire-Invariant Dispatch, Code-to-Math Map & References

### 7.1 Pure-`(K, R)` Wire-Invariant `CHEETAH_ENGINE_AUTO` Canonical Wire Map

Cheetah strictly decouples **wire-format selection** (`resolve_canonical_auto_engine(K, R)` in `src/cheetah.cpp`) from **runtime execution scheduling** (`select_native_dispatch`):

- **Wire format is a 100% pure function of (<i>K</i>, <i>R</i>) (and explicit engine override) alone**—completely independent of CPU architecture, SIMD ISA (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARM NEON`, `Scalar`), thread count, cache topology, or shard buffer size! Any stripe encoded under `CHEETAH_ENGINE_AUTO` (or any explicit engine) on one machine decodes bit-identically on every other machine.
- **Runtime scheduling tunes only wire-neutral execution parameters**: active worker count (including single-CCD packing for Direct stripes &lt; 2 MiB), L2/L3 tile size (L2-targeted with `512B` `1T` L3-fallback floor and `256B` `ShardChunkParallel` floor on `PhiLCH16`, shrinking to `64B` only when <i>S</i> or per-thread slice requires it; L2 tiling on `Regime1`), stage radices, and non-temporal stores.

| Parameter Domain (`CHEETAH_ENGINE_AUTO`) | Canonical Engine | Exact Frozen Wire Format |
| :--- | :--- | :--- |
| <i>R</i> = 0 (1 ≤ <i>K</i> ≤ 16,777,216) | `NOOP_ZERO_RECOVERY` | Zero workspace and zero parity arithmetic (`resolved_engine = DIRECT` if <i>N</i> ≤ 256 else `TOWER_LCH`; encode/decode still validate non-null original pointers, decode returns `CHEETAH_NEED_MORE_DATA` if any original is `NULL`; all engines accept <i>R</i> = 0). |
| <i>N</i> ≤ 256 and <i>R</i> ≥ 1 and (<i>R</i> ≤ 4 or <i>K</i> ≤ 4) | `CHEETAH_ENGINE_DIRECT` | GF(2<sup>8</sup>) (`0x11B`): RAID-5 (<i>R</i> = 1), RAID-6 (<i>R</i> = 2), Row-0/Col-0 Normalized Cauchy (<i>R</i> ≥ 3). |
| <i>N</i> ≤ 256 and <i>R</i> &gt; 4 and <i>K</i> &gt; 4 | `CHEETAH_ENGINE_GF256_LCH` | `Regime1`, Cantor-8, <i>γ</i> = 0, `gl8 = Id`, Two-Profile Zero-`MidRateFull` (+ Spillover Block-0). |
| 256 &lt; <i>N</i> ≤ 65,536 and 1 ≤ <i>R</i> ≤ 2 | `CHEETAH_ENGINE_DIRECT` | GF(2<sup>16</sup>) (<i>α</i> = <code>0x20</code>, planar): RAID-5 (<i>R</i> = 1), Row-0/Col-0 Normalized Cauchy (<i>R</i> = 2). |
| 256 &lt; <i>N</i> ≤ 65,536 and <i>R</i> &gt; 2 | `CHEETAH_ENGINE_TOWER_LCH` | `PhiLCH16`, <i>α</i> = <code>0x20</code>, Cantor-16, <i>γ</i> = 0, planar, Two-Profile Zero-`MidRateFull`. |
| 65,536 &lt; <i>N</i> ≤ 16,777,216 and <i>R</i> ≥ 1 | `CHEETAH_ENGINE_TOWER_LCH` | `PhiLCH32`, <i>α</i> = <code>0x20</code>, <i>β</i> = <code>0x2000</code>, Cantor-24, <i>γ</i> = 0, planar, `eff_cap` (2<sup>22</sup> / 2<sup>24</sup>), Zero-`MidRateFull`. |

*(Count validation runs first: `K == 0` or `K + R > 16,777,216` returns `CHEETAH_INVALID_COUNTS`. Explicit engine overrides remain available within their exact algebraic domains: `DIRECT` up to 65,536, `GF256_LCH` up to 256, and `TOWER_LCH` up to 16,777,216, returning `CHEETAH_UNSUPPORTED` when valid counts exceed the selected engine's domain ceiling.)*

### 7.2 Where Each Mathematical Component Lives in Cheetah

| Concept in This Document | Cheetah Implementation File(s) |
| :--- | :--- |
| GF(2<sup>8</sup>) (`0x11B`), trace, GF(4) = {0, 1, <code>0xBC</code>, <code>0xBD</code>}, GL<sub>8</sub>(GF(2)) affine maps | [`src/internal/core/gf256.hpp`](src/internal/core/gf256.hpp) |
| GF(2<sup>16</sup>) & GF(2<sup>32</sup>) Artin–Schreier towers, 1-XOR <i>φ</i><sub>8</sub>, norm/inv, Karatsuba & all 15 `TwiddleKind` classes | [`src/internal/core/gf65536_tower.hpp`](src/internal/core/gf65536_tower.hpp) |
| Direct Normalized Cauchy Matrix (Row-0/Col-0 all-ones) + RAID-5 / RAID-6 fastpaths (`CHEETAH_ENGINE_DIRECT`) | [`src/internal/regime0/regime0_direct.cpp`](src/internal/regime0/regime0_direct.cpp), [`regime0_direct_avx512.cpp`](src/internal/regime0/regime0_direct_avx512.cpp), [`regime0_kernels_gfni.cpp`](src/internal/regime0/regime0_kernels_gfni.cpp), [`regime0_kernels_avx512_gfni.cpp`](src/internal/regime0/regime0_kernels_avx512_gfni.cpp) |
| Native GF(2<sup>8</sup>) Zero-`MidRateFull` LCH-FFT (<i>N</i> ≤ 256, Spillover Block-0, <i>E</i><sub><i>d</i></sub> ≤ 12 barycentric, sparse `tw ^ 1` FFT, L1-staged 64 B NT bursts at <i>N</i> · <i>S</i> ≥ <i>L</i><sub>3,active</sub>) | [`src/internal/regime1/regime1_gf256_lch.cpp`](src/internal/regime1/regime1_gf256_lch.cpp), [`regime1_gf256_lch_avx512.cpp`](src/internal/regime1/regime1_gf256_lch_avx512.cpp), [`regime1_kernels_gfni.cpp`](src/internal/regime1/regime1_kernels_gfni.cpp), [`regime1_kernels_avx512_gfni.cpp`](src/internal/regime1/regime1_kernels_avx512_gfni.cpp) |
| Subfield-Collapsed Tower-LCH (`PhiLCH16`, <i>N</i> ≤ 65,536): 8-stage GF(2<sup>8</sup>) collapse, Zero-`MidRateFull`, 4-branch coset-partitioned locator (Tang–Han–Chen bridge), <i>E</i><sub><i>d</i></sub> ≤ 16 barycentric, L1-staged 64 B NT bursts (<i>N</i> · <i>S</i> &gt; <i>L</i><sub>3,active</sub>) | [`src/internal/regime2b/regime2b_tower_lch.cpp`](src/internal/regime2b/regime2b_tower_lch.cpp), [`regime2b_tower_lch_avx512.cpp`](src/internal/regime2b/regime2b_tower_lch_avx512.cpp), [`regime2b_kernels_gfni.cpp`](src/internal/regime2b/regime2b_kernels_gfni.cpp), [`regime2b_kernels_avx512_gfni.cpp`](src/internal/regime2b/regime2b_kernels_avx512_gfni.cpp) |
| Double-Subfield-Collapsed Tower-LCH (`PhiLCH32`, <i>N</i> ≤ 16,777,216): `8+8+(m-16)` collapse (`8+8+8` at 2<sup>24</sup>), L2 strided staging, direct 128 B / staged NT egress (<i>N</i> · <i>S</i> ≥ <i>L</i><sub>3,active</sub>), `3 KiB` point LUT, Subproduct Tree + Montgomery Batch Inv | [`src/internal/regime2b/regime2b_tower_lch32.hpp`](src/internal/regime2b/regime2b_tower_lch32.hpp), [`regime2b_tower_lch32.cpp`](src/internal/regime2b/regime2b_tower_lch32.cpp), [`regime2b32_kernels_gfni.cpp`](src/internal/regime2b/regime2b32_kernels_gfni.cpp), [`regime2b32_kernels_avx512_gfni.cpp`](src/internal/regime2b/regime2b32_kernels_avx512_gfni.cpp), [`r2b32_kernel_table.hpp`](src/internal/regime2b/r2b32_kernel_table.hpp) |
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
  Christopher A. Taylor (`catid`), *Leopard-RS: Fast <i>O</i>(<i>N</i> log <i>N</i>) Reed–Solomon Erasure Correction*, [github.com/catid/leopard](https://github.com/catid/leopard).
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
