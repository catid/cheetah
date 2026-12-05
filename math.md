# Mathematical & Algorithmic Foundations of Cheetah-RS

This document explains how **Cheetah-RS** works from first principles. It assumes no prior background in finite-field arithmetic, additive FFTs, or algebraic coding theory: every mathematical object, identity, and algorithm is derived step by step, paired with diagrams, linked to the original research literature, and mapped directly to Cheetah's source code.

> **Why is Cheetah fast on every CPU?**  
> Cheetah's speed comes from **CPU-agnostic finite-field algebra and cache-hierarchy blocking**, not from a single hardware instruction. By building $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$ as Artin–Schreier quadratic towers over $`\mathbb{F}_{2^8}`$ and pairing them with the **Lin–Chung–Han Additive FFT (LCH-FFT)** and **Frobenius-Folded Additive FFT (FAFFT)**, Cheetah collapses large-codeword Reed–Solomon transforms ($`N \le 65{,}536`$ shards) into pure-$`\mathbb{F}_{2^8}`$ arithmetic and cache-resident sub-transforms. Every hardware backend (`AVX2+GFNI`, `AVX2`, `SSSE3`, `ARM NEON`, and portable `Scalar` C++20) executes the exact same algebra and produces a 100% bit-exact wire format.

---

## Table of Contents

1. [Reed–Solomon Erasure Coding from Scratch](#1-reedsolomon-erasure-coding-from-scratch)
2. [Binary Finite Fields & Artin–Schreier Towers](#2-binary-finite-fields--artinschreier-towers)
3. [Additive FFTs & the Lin–Chung–Han (LCH) Novel Basis](#3-additive-ffts--the-linchunghan-lch-novel-basis)
4. [Algorithm 1: Subfield-Collapsed Tower-LCH (`PhiLCH16`)](#4-algorithm-1-subfield-collapsed-tower-lch-philch16)
5. [Algorithm 2: Frobenius-Folded Additive FFT + LCH (`FAFFT`)](#5-algorithm-2-frobenius-folded-additive-fft--lch-fafft)
6. [Code-to-Math Map & References](#6-code-to-math-map--references)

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

When $`K`$ and $`R`$ are small (e.g., $`10 + 4`$ or $`K = 4092, R = 4`$, or the XOR-only RAID-5 $`R = 1`$ and specialized RAID-6 $`R = 2`$ fastpaths inside `CHEETAH_ENGINE_DIRECT`), $`O(K R)`$ is blazingly fast—it reads each data shard once and touches no transform scratch memory. But when $`K`$ and $`R`$ grow to thousands of shards (e.g., $`K = 24{,}576, R = 8{,}192`$), direct Cauchy matrix encoding requires $`K \cdot R = 201{,}326{,}592 \approx 2.01 \times 10^8`$ field multiplies per 2-byte symbol lane—hundreds of times more arithmetic than an $`O(N \log R)`$ transform (which performs roughly $`N \log_2 R \approx 4.3 \times 10^5`$ butterfly ops per lane).

Breaking past the $`O(K R)`$ wall requires evaluating and interpolating degree-$`K`$ polynomials in **$`O(N \log R)`$** or **$`O(N \log K)`$** operations via fast polynomial transforms over binary finite fields.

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

Each element $`a \in \mathbb{F}_{2^8}`$ is one byte $`\sum_{i=0}^{7} a_i x^i \leftrightarrow \sum_{i=0}^{7} a_i 2^i`$. Multiplication is polynomial multiplication modulo `0x11B` (performed in 1 instruction via `vgf2p8mulb` on AVX2+GFNI, or via an 8 KiB split-nibble `pshufb`/`vpshufb`/`vqtbl1q_u8`/`vtbl2_u8` lookup table on AVX2/SSSE3/NEON, or via a byte lookup table on Scalar).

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

**4. All 15 Sparse `TwiddleKind` Classes:** Because $`\mathrm{Tr}(\alpha) = 1`$ implies $`\alpha \notin \{0, 1\}`$, we have $`\alpha^{-1} \neq 1`$, so $`w_1 = 1`$ and $`K_1 = \alpha w_1 = 1`$ are mutually exclusive. Every element $`w \in \mathbb{F}_{2^{16}}`$ falls into one of **15 exact classes** (`TwiddleKind` in `src/internal/fafft/gf65536_tower.hpp`), saving multiplies whenever any of $`K_0, K_1, K_2 \in \{0, 1\}`$:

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

To reach $`N = 65{,}536`$ shards inside pure-$`\mathbb{F}_{2^8}`$ FAFFT (and scale past $`65{,}536`$ in general), Cheetah stacks a second Artin–Schreier extension atop $`\mathbb{F}_{2^{16}}`$:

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

On the 24-dimensional subspace $`W_{24} = \{a_3 = 0\}`$ used by Cheetah's Degree-4 FAFFT (`CHEETAH_ENGINE_FAFFT_DEG4`), **both $`\phi_8`$ and $`\phi_{16}`$ cost zero multiplications**:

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
- On **general cosets ($`\mu_0 \neq 0`$)**, $`S(\mu_0)`$ executes **5 parallel general-coefficient field multiplies** (**general-coefficient multiplicative depth 1**), followed by 1 fixed $`\mathbb{F}_4`$ subfield multiply by $`\omega`$ inside $`\mathrm{DFT}_{\mathbb{F}_4}(\omega)`$ (**total GFNI instruction dependency depth 2**), versus **4 full field multiplies** (depth 2) for Standard Cantor Radix-4. In Cheetah's scheduler (`choose_stage_step` in `src/internal/regime2b/regime2b_tower_lch.cpp`), when a schedule selects `StageRadix::Radix4_DecoupledF4` on an $`\mathbb{F}_4`$-compatible pair (`f4_omega[q - 2] != 0`), it executes the decoupled-$`\mathbb{F}_4`$ kernel on both $`\mu_0 = 0`$ and $`\mu_0 \neq 0`$ cosets (taking the 1-mul fastpath when $`\mu_0 = 0`$), whereas default throughput-oriented schedules select `Radix8` / `Radix4_Cantor`.

**Fused Radix-8 (`Radix8`):** Fuses **3 consecutive stages** (8 points, 12 multiplies, 24 XORs) inside a single register-resident loop—cutting cache/memory traffic by **$`3\times`$** versus Radix-2! In pure $`\mathbb{F}_{2^8}`$, all 8 data vectors fit comfortably in 16 vector registers with zero register spills.

### 3.4 Zero-Multiply Formal Derivative in the Novel Basis

Because $`\bar{s}_j'(x) = \delta_j := c_j / b_j`$ is a nonzero constant in characteristic 2, differentiating any polynomial $`P(x) = \sum_{k=0}^{2^m - 1} a_k \bar{X}_k(x)`$ applies the product rule to each factor $`\bar{s}_j(x)`$:

```math
P'(x) = \sum_{k=0}^{2^m - 1} \left(\bigoplus_{\substack{j : k_j = 0 \\ k \oplus 2^j \lt 2^m}} \delta_j \cdot a_{k \oplus 2^j}\right) \bar{X}_k(x).
```

For **any Cantor basis**, $`\delta_j = 1`$ for all $`j`$, so the formal derivative costs **ZERO multiplications** (pure XOR accumulation)!

### 3.5 Three-Profile Systematic Encoding & Erasure Decoding (IT2026 Alg 4 & Alg 5)

Given a parent domain of capacity $`C = 2^m`$ and code parameters $`K + R \le C`$, Cheetah chooses the fastest block-structured systematic layout among **three profiles** (ensuring **every** valid $`(K, R)`$ up to $`K + R = C`$ is supported with zero artificial power-of-two restrictions):

```text
  1. HighRate  (R <= K, nextpow2(R) + K <= C, T = nextpow2(R)):
     |<--- Block 0 (size T) --->|<------ Blocks 1..B-1 (data) ------>|<- zero ->|
     [ Parity 0..R-1 | punctured][       Data 0..K-1                 ][shortened]

  2. LowRate   (K < R,  nextpow2(K) + R <= C, T = nextpow2(K)):
     |<--- Block 0 (size T) --->|<----- Blocks 1..B-1 (parity) ----->|<- punc ->|
     [  Data 0..K-1  | shortened][      Parity 0..R-1                ][punctured]

  3. MidRateFull (fallback when neither fits, e.g. K=40000, R=25536 in 65536):
     |<-------------------- Full Parent N_par = nextpow2(K+R) ----------------->|
     [         Data 0..K-1              |    Parity 0..R-1    |    punctured    ]
```

#### Systematic Encode

Each profile embeds the user's $`(K, R)`$ code inside a power-of-two parent RS code of length $`N_{\text{par}}`$ and parent dimension $`D_{\text{par}}`$:
- **Shortened zero coordinates** ($`D_{\text{par}} - K`$ trailing data-side slots) are fixed to $`0`$ and treated as **known-zero survivors** (never erased), so the encoded polynomial satisfies $`\deg P \lt D_{\text{par}}`$.
- **Permanently punctured coordinates** ($`N_{\text{par}} - D_{\text{par}} - R`$ unused parity-side slots) are omitted from the transmitted codeword and treated as **permanent erasures** inside the parent domain during decoding.

Using this embedding:
- *HighRate ($`D_{\text{par}} = N_{\text{par}} - T`$, payload-transform cost $`O(N \log R)`$):* Because $`\deg P \lt N_{\text{par}} - T`$, the top $`T`$ novel-basis coefficients of $`P`$ (indices $`[N_{\text{par}} - T, N_{\text{par}})`$) vanish identically. In an LCH basis with block size $`T`$, summing the block-level $`\mathrm{IFFT}_b(\text{block}_b)`$ coefficient vectors across all $`B = N_{\text{par}} / T`$ blocks yields that exact top block of $`T`$ coefficients (scaled by $`p_{N_{\text{par}} - T}`$), so $`\bigoplus_{b=0}^{B-1} \mathrm{IFFT}_b(\text{block}_b) = 0`$. Inverting each data block $`b \ge 1`$ (with shortened zeros padded in the tail) and XOR-accumulating therefore gives $`\mathrm{IFFT}_0(\text{parity}) = \bigoplus_{b \ge 1} \mathrm{IFFT}_b(\text{data}_b)`$, and one size-$`T`$ output-pruned $`\mathrm{FFT}_0`$ emits all $`R`$ parity shards.
- *LowRate ($`D_{\text{par}} = T`$, payload-transform cost $`O(N \log K)`$):* Run one size-$`T`$ input-pruned $`\mathrm{IFFT}_0`$ on data Block 0 (with shortened zeros in $`[K, T)`$), then evaluate $`\lceil R / T \rceil`$ size-$`T`$ $`\mathrm{FFT}_b`$ transforms on parity blocks $`b \ge 1`$.
- *MidRateFull ($`D_{\text{par}} = K`$, payload-transform cost $`O(N \log N)`$):* Run full-parent formal-derivative erasure recovery with the $`N_{\text{par}} - K`$ parity + punctured indices $`[K, N_{\text{par}})`$ treated as erased (using a cached plan-time encode locator so zero runtime FWHT work is paid).

#### Erasure Decoding via Formal Derivative & IT2026 Alg 4 / Alg 5 ([Chen et al., 2026](#ref-it2026))

Let $`\mathcal{E}_{\text{par}} = \mathcal{E}_{\text{user}} \cup \mathcal{I}_{\text{punc}}`$ be the combined set of user erasures ($`\lvert\mathcal{E}_{\text{user}}\rvert \le R`$) and permanently punctured parent coordinates (excluding shortened zeros, which survive with value $`0`$), so $`\lvert\mathcal{E}_{\text{par}}\rvert \le N_{\text{par}} - D_{\text{par}}`$. Define the **erasure locator polynomial**:

```math
\Lambda(x) := \prod_{e \in \mathcal{E}_{\text{par}}} (x - \omega_e).
```

Because $`\Lambda(\omega_e) = 0`$ at every coordinate in $`\mathcal{E}_{\text{par}}`$, the weighted polynomial $`\hat{P}(x) := P(x)\Lambda(x)`$ is **known at every parent coordinate** (it equals $`0`$ on $`\mathcal{E}_{\text{par}}`$ and on shortened zeros, and $`c_i \Lambda(\omega_i)`$ on surviving user shards) and has degree $`\deg \hat{P} \lt D_{\text{par}} + \lvert\mathcal{E}_{\text{par}}\rvert \le N_{\text{par}}`$. Differentiating $`\hat{P}(x) = P(x)\Lambda(x)`$ at any erased coordinate $`\omega_e`$ (where $`\Lambda(\omega_e) = 0`$) yields the exact **Forney / LCH reveal identity**:

```math
\hat{P}'(\omega_e) = P'(\omega_e)\underbrace{\Lambda(\omega_e)}_{0} + P(\omega_e)\Lambda'(\omega_e) \implies P(\omega_e) = \frac{\hat{P}'(\omega_e)}{\Lambda'(\omega_e)}.
```

Separating the **payload-transform cost** (which scales with shard size $`S`$ bytes) from the $`S`$-independent **scalar locator construction** ($`O(N_{\text{par}} \log N_{\text{par}})`$ FWHT on 1 scalar word per shard, [Section 3.6](#sec-3-6)), [Chen et al. (2026)](#ref-it2026) reduce payload transforms from size $`N_{\text{par}}`$ to block size $`T`$:

**Low-Rate Algorithm 4 (payload transform $`O(N \log K)`$, $`T = \mathrm{nextpow2}(K)`$, $`D_{\text{par}} = T`$):** For surviving weighted values $`y_i = c_i \Lambda(\omega_i)`$ (zero on $`\mathcal{E}_{\text{par}}`$ and shortened zeros), compute:

```math
g = \frac{d}{dx}\mathrm{IFFT}_0(y_0) \;\oplus\; \bigoplus_{b \ge 1} \frac{c_t}{s_t(\omega_{bT} \oplus \omega_0)} \mathrm{IFFT}_b(y_b),
```

recover all erased data in Block 0 via $`P(\omega_e) = \mathrm{FFT}_0(g)(\omega_e) / \Lambda'(\omega_e)`$, and (under `CHEETAH_DECODE_ALL`) re-encode any missing parity shards.

**High-Rate Algorithm 5 (payload transform $`O(N \log R)`$, $`T = \mathrm{nextpow2}(R)`$, $`D_{\text{par}} = N_{\text{par}} - T`$):** Because $`\mathcal{I}_{\text{punc}} \subseteq [R, T)`$, $`\lvert\mathcal{E}_{\text{par}}\rvert = \lvert\mathcal{E}_{\text{user}}\rvert + (T - R) \le T`$. Pad $`\mathcal{E}_{\text{par}}`$ with virtual erasures (preferring surviving parity slots, then trailing data slots) to exact size $`\lvert\tilde{\mathcal{E}}\rvert = T`$ so $`\deg \Lambda = T`$. Let $`\tilde{f}_i = c_i`$ on surviving coordinates and $`0`$ on $`\tilde{\mathcal{E}}`$ (and on shortened zeros), then:

1. Accumulate $`h_{\text{later}} = \bigoplus_{b \ge 1} \mathrm{IFFT}_b(\tilde{f}_b)`$ across data blocks (skipping all-zero blocks).
2. Evaluate Block-0 residual $`h_0 = \mathrm{FFT}_0(h_{\text{later}}) \oplus \tilde{f}_0`$, weight $`z_0 = h_0 \cdot \Lambda_0`$ on Block 0, and invert $`z = \mathrm{IFFT}_0(z_0)`$.
3. Evaluate $`\mathrm{FFT}_b(z)`$ **only on data blocks $`b \ge 1`$ that contain real data erasures**, revealing each lost shard via:

```math
P(\omega_e) = \frac{c_n}{p_{N_{\text{par}} - T} \cdot s_t(\omega_{bT} \oplus \omega_0) \cdot \Lambda'(\omega_e)} \, z(\omega_e),
```

where $`p_k := \prod_{j : \text{bit } j \text{ of } k = 1} b_j`$ ($`c_n = p_{N_{\text{par}}-T} = 1`$ in every Cantor basis!).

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

### 3.7 Two Zero-FWHT Decode Fastpaths (`Regime2B_TowerLCH`)

Cheetah layers two exact algebraic fastpaths ahead of general Alg-5 decoding whenever erasure patterns have favorable structure.

#### 1. Direct Light-Loss Barycentric Streaming ($`1 \le E_d \le 4`$ data erasures, zero FWHT)

When only $`e_d \in \{1, 2, 3, 4\}`$ data shards are lost (and $`\ge e_d`$ parity shards survive), let $`\mathcal{C}_{\text{lost}}`$ be the $`e_d`$ lost data coordinates and pick $`e_d`$ surviving parity coordinates $`\mathcal{C}_{\text{psurv}}`$. Let $`\mathcal{B} := \mathcal{I}_{\text{data}} \cup \mathcal{I}_{\text{short}}`$ be the data + shortened-zero coordinate set (since shortened coordinates are known zero, including them adds zero terms to the Lagrange sum while matching the full block degree!). Precompute once per plan the static weight logs $`W[c] = \sum_{j \in \mathcal{B} \setminus \{c\}} \log(\omega_c \oplus \omega_j) \pmod{65535}`$ via one setup-time FWHT. Then for any surviving coordinate $`c_s`$ and erased data coordinate $`c_m \in \mathcal{C}_{\text{lost}}`$, the exact Lagrange weight $`\ell_{m, s}`$ is computed in **$`O(e_d)`$ modular log additions** (zero runtime FWHT!):

```math
\log N_m = W[c_m] + \sum_{u=0}^{e_d - 1} \log(\omega_{c_m} \oplus \omega_{p_u}) - \sum_{d \neq m} \log(\omega_{c_m} \oplus \omega_{c_d}) \pmod{65535},
```

```math
\log D_s = W[c_s] + \sum_{u : p_u \neq c_s} \log(\omega_{c_s} \oplus \omega_{p_u}) - \sum_{d=0}^{e_d - 1} \log(\omega_{c_s} \oplus \omega_{c_d}) \pmod{65535},
```

```math
\ell_{m, s} = \exp\left(\log N_m - \log D_s - \log(\omega_{c_m} \oplus \omega_{c_s}) \bmod 65535\right).
```

Under `CHEETAH_DECODE_DATA_ONLY` (guard: `use_planar && !has_gl8_conj && 1 <= erased_data_cnt <= 4 && K >= 2 && R >= 2 && !bary_w_logs.empty()` in `src/internal/regime2b/regime2b_tower_lch.cpp`), the recovery streams through the $`K`$ surviving shards in **one single read pass** ($`1.0\times`$ memory traffic) while accumulating all $`e_d \le 4`$ lost data shards simultaneously; under `CHEETAH_DECODE_ALL`, if any parity shards were also lost, Cheetah follows with a parity re-encode pass.

#### 2. Single-Block Coset Parity Recovery (zero FWHT, 100% encode speed)

In `HighRate` mode, when `R == T` (no punctured parity slots), `R >= 2`, **zero** parity shards are erased (`erased_par_cnt == 0`), and **all** lost data shards lie inside a single data block $`b^* \ge 1`$ (`find_single_erased_data_block` in `src/internal/regime2b/regime2b_tower_lch.cpp`, e.g., contiguous burst or rack failure), then from the exact block-sum parity identity $`\bigoplus_{b=0}^{B-1} \mathrm{IFFT}_b(\text{block}_b) = 0`$ we immediately obtain:

```math
\mathrm{IFFT}_{b^*}(\text{block}_{b^*}) = \mathrm{IFFT}_0(\text{parity}) \;\oplus\; \bigoplus_{\substack{b \ge 1 \\ b \neq b^*}} \mathrm{IFFT}_b(\text{block}_b).
```

One output-pruned $`\mathrm{FFT}_{b^*}`$ recovers every lost shard in block $`b^*`$ with **zero locator evaluation, zero formal derivative, and identical cost to encoding** (and because `erased_par_cnt == 0`, no parity re-encode pass is needed even under `CHEETAH_DECODE_ALL`).

---

## 4. Algorithm 1: Subfield-Collapsed Tower-LCH (`PhiLCH16`)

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
- **`PhiLCH16`:** 8 stages $`\times 0.50 + (m - 8)`$ stages $`\times 0.75 = \mathbf{0.75\,m - 2.0}`$ $`\mathbb{F}_{2^8}`$ muls/byte (a flat saving of **2.0 $`\mathbb{F}_{2^8}`$ multiplies per payload byte**—cutting encode multiplies by **13%–26%** and decode multiplies by **19%–42%** vs generic Tower-LCH—while enabling **Radix-8** 3-stage fusion on all 8 decoupled $`\mathbb{F}_{2^8}`$ stages!).

For example, at $`N_{\text{par}} = 1{,}024`$ ($`m = 10`$), **8 out of 10 stages** run in pure $`\mathbb{F}_{2^8}`$ with completely independent Plane 0 and Plane 1—only **2 stages** ever touch full $`\mathbb{F}_{2^{16}}`$ arithmetic!

---

## 5. Algorithm 2: Frobenius-Folded Additive FFT + LCH (`FAFFT`)

`PhiLCH16` achieves slope $`+0.75`$ $`\mathbb{F}_{2^8}`$ multiplies per byte per doubling of $`N_{\text{par}}`$. Can we break the $`0.75\,m`$ barrier and drop the slope to **$`+0.50`$**—making **100% of every butterfly stage pure $`\mathbb{F}_{2^8}`$**, even for $`N = 32{,}640`$ or $`65{,}536`$ shards?

Yes—via the **Frobenius Additive Fast Fourier Transform (FAFFT)** introduced by [Li, Chen, Kuo, Cheng, & Yang (2018)](#ref-fafft2018), generalizing the Frobenius FFT of [van der Hoeven & Larrieu (2017)](#ref-ffft2017)!

> **How FAFFT and LCH-FFT work together in Regime 2A:**  
> Cheetah's Regime 2A (`FAFFT + LCH`) combines **Frobenius folding (on the outside) with pure-$`\mathbb{F}_{2^8}`$ LCH-FFT (on the inside)**. Variant 3A folds directly on $`\Sigma_1 \dots \Sigma_8`$ and retains $`b \in [0, 7]`$ bottom quadratic-tower $`\mathbb{F}_{2^{16}}`$ stages; Cheetah's primary Variant 3B (`CHEETAH_ENGINE_FAFFT`) eliminates all $`\mathbb{F}_{2^{16}}`$ butterfly stages by factoring the transform across up to **255 nonzero cosets**, each running **two 128-point pure-$`\mathbb{F}_{2^8}`$ Cantor LCH-FFTs** (for $`A(\tilde{y})`$ and $`B(\tilde{y})`$) linked by an upper $`\mathbb{F}_{2^8}`$ LCH-FFT and a zero-multiply XOR basis conversion, plus separate zero-coset Multiplicity-2 Hasse handling when active.

### 5.1 Core Idea: Subfield Polynomials & Frobenius Conjugate Symmetry

Instead of encoding $`K`$ 2-byte symbols as a degree-$`\lt K`$ polynomial with $`\mathbb{F}_{2^{16}}`$ coefficients, represent the exact same $`2K`$ bytes of data as a degree-$`\lt 2K`$ polynomial with **base-field $`\mathbb{F}_{2^8}`$ coefficients**:

```math
P(x) = \sum_{d=0}^{2K - 1} p_d \, x^d \in \mathbb{F}_{2^8}[x]_{\lt 2K}.
```

Because every coefficient $`p_d`$ lies in $`\mathbb{F}_{2^8}`$ (fixed by $`\phi_8(p_d) = p_d^{2^8} = p_d`$), evaluating $`P`$ at any element $`x \in \mathbb{F}_{2^{16}} \setminus \mathbb{F}_{2^8}`$ automatically gives the value at its Frobenius conjugate $`\phi_8(x) = x^{256}`$ for **free**:

```math
P\left(\phi_8(x)\right) = \sum_{d=0}^{2K-1} p_d \left(x^{2^8}\right)^d = \left(\sum_{d=0}^{2K-1} p_d \, x^d\right)^{2^8} = \phi_8\left(P(x)\right).
```

Therefore, transmitting **one** 2-byte symbol $`P(x) \in \mathbb{F}_{2^{16}}`$ at $`x \notin \mathbb{F}_{2^8}`$ supplies **two** distinct evaluation points $`\{x, \phi_8(x)\}`$ (two $`\mathbb{F}_{2^8}`$ linear constraints on the $`2K`$ coefficients of $`P`$)!

How many disjoint conjugate pairs $`\{x, \phi_8(x)\}`$ exist in $`\mathbb{F}_{2^{16}} \setminus \mathbb{F}_{2^8}`$?

```math
\frac{65{,}536 - 256}{2} = \mathbf{32{,}640 \text{ disjoint Frobenius orbits!}}
```

Every 2-byte shard lives on one conjugate pair $`\{x, \phi_8(x)\}`$. Because any $`K`$ surviving shards fix $`P`$ at $`2K`$ distinct points of $`\mathbb{F}_{2^{16}}`$, the resulting code is **100% exact MDS** up to $`N = 32{,}640`$ shards—and with the Multiplicity-2 Hasse derivative extension on the remaining 256 base-field points $`\mathbb{F}_{2^8}`$ ([Section 5.4](#sec-5-4)), up to **$`N_{\max} = 32{,}896`$ shards**!

### 5.2 Variant 3A: Direct Folded FAFFT on Cross-Sections $`\Sigma_1 \dots \Sigma_8`$

In `PhiLCH16`'s coordinate indexing $`\text{idx} = (q \ll 8) \mid r`$ where $`\omega_{\text{idx}} = a_0(r) + a_1(q) u`$, the Frobenius map acts as a pure bit-XOR involution:

```math
\phi_8(\omega_{\text{idx}}) = \omega_{\text{idx} \oplus q}.
```

For each nonzero $`q \in \{1, \dots, 255\}`$ with highest set bit $`b := \lfloor \log_2 q \rfloor \in \{0, \dots, 7\}`$, bit $`b`$ of $`q`$ is $`1`$, so restricting bit $`b`$ of $`r`$ to $`0`$ picks **exactly one** representative from every conjugate pair, partitioning all $`32{,}640`$ orbits into 8 disjoint affine cross-sections:

```math
\Sigma_{8 - b} = \left\{\omega_{(q \ll 8) \mid r} : 2^b \le q \lt 2^{b+1},\; \text{bit } b \text{ of } r = 0\right\}, \qquad \lvert\Sigma_{8-b}\rvert = 128 \cdot 2^b, \qquad \sum_{m=1}^{8} \lvert\Sigma_m\rvert = 32{,}640.
```

Inside shell $`b`$, evaluating $`P \in \mathbb{F}_{2^8}[x]`$ runs in three phases:

**1. Top stages $`j \gt b`$:** Pure $`\mathbb{F}_{2^8}`$ LCH butterflies on $`\mathbb{F}_{2^8}`$ values.

**2. Fold stage $`j = b`$ (exact 1-mul fold/unfold):** On shell $`b`$, the stage-$`b`$ twiddle has exact form $`M_b = m_0 + 1 \cdot u`$ ($`m_0 \in \mathbb{F}_{2^8}`$). Since $`(f_0, f_1) \in \mathbb{F}_{2^8}^2`$, we discard the redundant conjugate right half $`f_0 \oplus (m_0 + 1 + u) f_1 = \phi_8(\text{left half})`$ and fold two $`\mathbb{F}_{2^8}`$ streams into one $`\mathbb{F}_{2^{16}}`$ stream in **1 multiply + 1 XOR**:

```math
\text{Fold: } y_0 = f_0 \oplus m_0 f_1,\quad y_1 = f_1; \qquad\qquad \text{Unfold: } f_1 = y_1,\quad f_0 = y_0 \oplus m_0 y_1.
```

**3. Bottom stages $`j = b - 1 \dots 0`$:** Only the bottom $`b`$ stages ($`0 \le b \le 7`$) execute in quadratic-tower $`\mathbb{F}_{2^{16}}`$ LCH on the halved array (`CHEETAH_ENGINE_FAFFT_DIRECT`).

### 5.3 Variant 3B: Pure-$`\mathbb{F}_{2^8}`$ Monomial-Scaled Cantor FAFFT (`CHEETAH_ENGINE_FAFFT`)

To eliminate even those remaining $`b`$ stages of $`\mathbb{F}_{2^{16}}`$ butterflies and achieve **ZERO $`\mathbb{F}_{2^{16}}`$ butterfly stages**, Cheetah's primary FAFFT engine (`Variant 3B`) expands $`P(x) \in \mathbb{F}_{2^8}[x]_{\lt 256 M}`$ ($`M \le 256`$) directly in powers of the Frobenius trace polynomial $`s_8(x) = x^{256} + x`$:

```math
P(x) = \sum_{k=0}^{255} x^k \, P_k\left(s_8(x)\right), \qquad P_k(y) \in \mathbb{F}_{2^8}[y]_{\lt M}.
```

Each row polynomial $`P_k(y)`$ ($`0 \le k \lt 256`$) is stored in an upper $`\mathbb{F}_{2^8}`$ LCH basis over $`M = 2^r`$ coset values $`a_1 \in \mathbb{F}_{2^8}`$.

Now fix any nonzero coset $`a_1 \in \mathbb{F}_{2^8}^*`$, and parameterize its 128 Frobenius orbits as $`x = a_0 + a_1 u = a_1 \tilde{x}`$ where $`\tilde{x} := \tilde{a}_0 + u`$ ($`\tilde{a}_0 = a_0 / a_1 \in \mathbb{F}_{2^8}`$). Because $`s_8(x) = a_1`$:

```math
P(a_1 \tilde{x}) = \sum_{k=0}^{255} \left(P_k(a_1) \, a_1^k\right) \tilde{x}^k =: \tilde{Q}_{a_1}(\tilde{x}) \in \mathbb{F}_{2^8}[\tilde{x}]_{\lt 256}.
```

Furthermore, observe what $`\tilde{y} := \tilde{x}^2 + \tilde{x}`$ equals on this coset:

```math
\tilde{y} = (\tilde{a}_0 + u)^2 + (\tilde{a}_0 + u) = (\tilde{a}_0^2 \oplus \tilde{a}_0) \oplus (u^2 + u) = \alpha \oplus (\tilde{a}_0^2 \oplus \tilde{a}_0) \in H_1 = \alpha + H_0 \subset \mathbb{F}_{2^8}!
```

The quadratic minimal polynomial of the conjugate pair $`\{\tilde{x}, \tilde{x} + 1\} = \{\tilde{x}, \phi_8(\tilde{x})\}`$ over $`\mathbb{F}_{2^8}`$ is literally $`\tilde{x}^2 + \tilde{x} + \tilde{y} = 0`$. Because $`\tilde{a}_0 \mapsto \tilde{a}_0^2 \oplus \tilde{a}_0`$ maps $`\mathbb{F}_{2^8}`$ exactly 2-to-1 onto $`H_0`$ (sending $`\tilde{a}_0`$ and $`\tilde{a}_0 \oplus 1`$ to the same value), $`\tilde{y}`$ ranges **bijectively** over the **128 trace-1 elements $`H_1 = \alpha + H_0`$**—one $`\tilde{y}`$ per conjugate pair! Therefore, converting $`\tilde{Q}_{a_1}(\tilde{x})`$ into the Cantor basis of $`\mathbb{F}_{2^8}`$ immediately splits it into its even and odd $`\tilde{x}`$-parts:

```math
\tilde{Q}_{a_1}(\tilde{x}) = A(\tilde{y}) + \tilde{x} \, B(\tilde{y}), \qquad A, B \in \mathbb{F}_{2^8}[\tilde{y}]_{\lt 128}!
```

This yields the **5-step Pure-$`\mathbb{F}_{2^8}`$ FAFFT Forward Transform** (and its exact step-by-step inverse):

```mermaid
flowchart TD
    P["Input Coefficients P_k(y): 256 rows x M cols in GF(2^8)"]
    S1["Step 1: Upper M-point Pure-GF(2^8) LCH FFT on each of 256 rows"]
    S2["Step 2: Per-coset Monomial Scaling  c_k = P_k(a1) * a1^k  (0 muls when a1 = 1)"]
    S3["Step 3: Zero-Mul 1,536-XOR Binomial-Tensor Monomial -> Cantor (256 pts, L1d-resident)"]
    S4["Step 4: Two 128-point Pure-GF(2^8) Cantor LCH FFTs on H_1 = alpha + H_0 for A(y~) and B(y~)"]
    S5["Step 5: Emit Remainder-Encoded MDS Shard (A(y~_j), B(y~_j))  [0 leaf muls!]"]
    P --> S1 --> S2 --> S3 --> S4 --> S5
```

![Cheetah FAFFT + Tower-LCH Architecture](docs/charts/fafft_architecture.png)

Four algebraic refinements make Variant 3B extraordinarily fast:

#### 1. Zero-Multiply 1,536-XOR Binomial-Tensor Monomial $`\leftrightarrow`$ Cantor Conversion (Step 3)

Because the degree-2, degree-4, and degree-16 Cantor subspace polynomials $`s_1(x) = x^2 + x`$, $`s_2(x) = x^4 + x`$, and $`s_4(x) = x^{16} + x`$ are pure **binomials**, expanding a degree-$`\lt 256`$ polynomial by $`s_4(x) = x^{16} + x`$ decomposes into a $`16 \times 16`$ tensor product of degree-$`\lt 16`$ blocks, each splitting via $`s_2(x) = x^4 + x`$ into $`4 \times 4`$ blocks! Exact verified XOR counts (`monomial_to_cantor_gf256_avx2` in `src/internal/regime2a/gf8_lch_kernels.cpp`):

- $`n = 4`$: **2 XORs**; $`n = 8`$: **8 XORs**; $`n = 16`$: **32 XORs**; $`n = 128`$: **576 XORs** ($`4.5`$ XORs/B); **$`n = 256`$: 1,536 XORs ($`6.0`$ XORs/B), ZERO multiplies!**
- Even outputs `c[2j]` and odd outputs `c[2j+1]` ($`0 \le j \lt 128`$) are the exact 7-dim Cantor LCH coefficients of $`A(\tilde{y})`$ and $`B(\tilde{y})`$!

#### 2. Remainder-Encoded MDS $`(A(\tilde{y}), B(\tilde{y}))`$ & Conjugate `make_rem_twiddle`

Instead of converting $`(A(\tilde{y}), B(\tilde{y})) \mapsto P(x_j) = (A \oplus \tilde{a}_0 B) + B u`$ at the leaves, Cheetah's default `Variant 3B` (`FAF-3B-Rem`) stores the linear remainder $`(A(\tilde{y}), B(\tilde{y})) \in \mathbb{F}_{2^8}[\tilde{x}]/(\tilde{x}^2 + \tilde{x} + \tilde{y})`$ directly as the 2-byte wire shard! Because $`(A, B) \mapsto P(x_j)`$ is an invertible $`2 \times 2`$ map per shard, the code remains **100% MDS** while paying **ZERO leaf multiplications** during encoding.

Even better, during decoding when we must multiply a remainder $`(A + B \tilde{x})`$ by a 16-bit locator scalar $`w = w_0 + w_1 u`$, we **never** toggle between Remainder space and Point space! Substituting $`u = \tilde{a}_0 \oplus \tilde{x}`$ rewrites $`w`$ in the $`\tilde{x}`$-basis:

```math
w = (w_0 \oplus \tilde{a}_0 w_1) + w_1 \tilde{x} \pmod{\tilde{x}^2 + \tilde{x} + \tilde{y}}.
```

Since $`\mathrm{Tr}(\tilde{y}) = 1`$, `make_rem_twiddle(w, a0_tilde, y_tilde)` (`src/internal/regime2a/variant3b_codec.cpp`) builds a standard pre-folded 3-mul `TowerTwiddle` directly modulo $`\tilde{x}^2 + \tilde{x} + \tilde{y}`$!

#### 3. Zero-Multiply Formal Derivative in Variant 3B Basis

Differentiating $`P(x) = \sum_{k=0}^{255} x^k P_k(s_8(x))`$ using $`s_8'(x) = (x^{256} + x)' = 1`$ in characteristic 2 gives:

```math
P'(x) = \sum_{k=0}^{255} x^k \, Z_k\left(s_8(x)\right), \qquad Z_k(y) = P_k'(y) \;\oplus\; \begin{cases} P_{k+1}(y) & k \text{ even}, \\ 0 & k \text{ odd}. \end{cases}
```

For a Cantor upper basis, $`P_k'(y)`$ uses zero multiplies, so the entire formal derivative is pure XORs!

#### 4. Exact Zero-Hasse $`s_8(x)`$-Punctured Locator & Block-Aligned Hasse Promotion

Inside the full 256-coset parent ($`65{,}536`$ $`\mathbb{F}_{2^8}`$ degrees), the 255 nonzero cosets hold an ordinary orbit capacity of **$`32{,}640`$** shards, while the single coset $`a_1 = 0`$ corresponds to the 256 base-field roots of $`s_8(x) = x^{256} + x`$. Whenever no active shard sits on $`a_1 = 0`$ (zero-Hasse Mode A):

- If `zero_coset` sits in the shortened tail ($`P(\beta) = 0`$ for all $`\beta \in \mathbb{F}_{2^8}`$), it contributes zero (`0` ops).
- If `zero_coset` sits in the punctured parity region (e.g., coset 0 of Block 0 when `upper_gamma = 0`), we treat all 256 points of $`\mathbb{F}_{2^8}`$ as **256 permanently punctured simple-root erasures** with monic locator $`s_8(x) = x^{256} + x`$! Multiplying the orbit locator $`\Lambda_{\text{orb}}(x)`$ by $`s_8(x)`$ gives $`\Lambda(x) = s_8(x)\Lambda_{\text{orb}}(x)`$. Since $`s_8(x_i) = a_1`$, $`s_8'(x_i) = 1`$, and $`\Lambda_{\text{orb}}(x_e) = 0`$ at every erased orbit $`x_e`$, we get $`\Lambda'(x_e) = s_8'(x_e)\Lambda_{\text{orb}}(x_e) \oplus s_8(x_e)\Lambda_{\text{orb}}'(x_e) = a_1 \Lambda_{\text{orb}}'(x_e)`$:

```math
\Lambda(x_i) = a_1 \cdot \Lambda_{\text{orb}}(x_i) \quad (\text{surviving}), \qquad \Lambda'(x_e) = a_1 \cdot \Lambda_{\text{orb}}'(x_e) \quad (\text{erased}), \qquad \Lambda(\beta) = 0 \text{ on } a_1 = 0.
```

Because $`z(\beta) = 0`$ identically on all 256 points of $`a_1 = 0`$, the inverse transform skips `zero_coset` completely (**0 ops**, zero Hasse machinery required).

*Block-Aligned Auto-Hasse Promotion (`variant3b_codec.cpp:2029–2048`):* Note that although ordinary orbits alone cover up to $`N = 32{,}640`$, Remainder-mode HighRate (`!point_evaluated`, `R <= K`, default upper basis) may proactively promote up to 256 parity slots onto $`a_1 = 0`$ Hasse points even when $`N \le 32{,}640`$ if neither zero-Hasse placement (`zero_coset = 0` nor `zero_coset = 255`) fits inside 256 cosets without doubling the block size `bm = nextpow2(ceil(R / 128))`. For example, $`(K = 24{,}480, R = 8{,}160)`$ has $`N = 32{,}640`$ yet selects `bm = 64` and promotes $`8{,}160 - 128 \times 63 = 96`$ parity slots to Hasse points to stay in fast HighRate rather than falling back to `MidRateFull`.

**Asymptotic Multiply Scaling & Crossover:** For an active parent size $`N_{\text{par}} = 2^m`$, Variant 3B executes **100% of its butterfly stages in pure $`\mathbb{F}_{2^8}`$** ($`0.50`$ muls/byte/stage) plus a constant $`\approx 1.0`$ mul/byte for monomial scaling $`a_1^k`$, scaling as **$`0.50\,m + 1.0`$** $`\mathbb{F}_{2^8}`$ multiplies/byte versus **`PhiLCH16`'s $`0.75\,m - 2.0`$**. Setting $`0.75\,m - 2.0 = 0.50\,m + 1.0`$ yields the **pure multiply-count crossover at $`m = 12`$ ($`N_{\text{par}} = 4{,}096`$)**. In wall-clock benchmarks, the empirical crossover between `PhiLCH16` and `Variant 3B` depends on code rate, SIMD ISA, and cache residency (shifting higher on GFNI CPUs where `PhiLCH16` pays fewer pure-XOR conversion ops and uses Radix-8 on its 8 collapsed stages, while `Variant 3B` pulls ahead strongly on large-code random-loss decoding and high-shard archival stripes).

<a id="sec-5-4"></a>
### 5.4 Multiplicity-2 Hasse Derivative Extension ($`N_{\max} = 32{,}896`$)

To extend $`\mathbb{F}_{2^{16}}/\mathbb{F}_{2^8}`$ FAFFT past $`32{,}640`$ up to $`N_{\max} = 32{,}640 + 256 = \mathbf{32{,}896}`$ shards (covering the power-of-two $`N = 32{,}768`$!), we assign each of the remaining 256 base-field points $`\beta \in \mathbb{F}_{2^8}`$ the 2-byte **value-and-derivative pair**:

```math
\text{shard}(\beta) := \left(P(\beta),\; P'(\beta)\right) \in \mathbb{F}_{2^8}^2.
```

Each Hasse shard supplies two $`\mathbb{F}_{2^8}`$ linear constraints (fixing $`P(x) \bmod (x - \beta)^2`$), preserving **exact MDS** across arbitrary mixes of orbit shards and Hasse shards!

Two characteristic-2 subtleties must be handled with exact algebra:

#### 1. The Two-Term Identity at $`a_1 = 0`$

Differentiating $`P(x) = \sum_{k=0}^{255} x^k P_k(s_8(x))`$ at $`\beta \in \mathbb{F}_{2^8}`$ (where $`s_8(\beta) = 0`$ and $`s_8'(\beta) = 1`$) produces **two** terms:

```math
P(\beta) = Q_0(\beta), \qquad P'(\beta) = Q_0'(\beta) \oplus Q_1(\beta),
```

where $`Q_0(x) = \sum_{k=0}^{255} P_k(0) x^k`$ and $`Q_1(x) = \sum_{k=0}^{255} P_k'(0) x^k`$. Notice $`Q_1(\beta)`$ is essential: for $`P(x) = s_8(x) = x^{256} + x`$, $`Q_0 \equiv 0`$ yet $`P'(\beta) = 1 = Q_1(\beta)`$!

More generally, when $`2K \gt 65{,}536`$ (e.g., $`N = 32{,}896, K = 32{,}800`$), $`P(x)`$ decomposes uniquely modulo the multiplicity-2 hybrid modulus $`M_{16}(x) = s_{16}(x) s_8(x)`$ (degree $`65{,}536 + 256 = 65{,}792`$) as:

```math
P(x) = P_{\text{main}}(x) + s_{16}(x) P_{\text{top}}(x), \qquad \deg P_{\text{main}} \lt 65{,}536, \quad \deg P_{\text{top}} \lt 256.
```

Since $`s_{16}(\beta + t) = (\beta + t)^{65536} + (\beta + t) = t + t^{65536} \equiv t \pmod{t^4}`$ for every $`\beta \in \mathbb{F}_{2^8}`$, expanding $`P(\beta + t)`$ gives $`P(\beta) = P_{\text{main}}(\beta)`$ and $`P'(\beta) = P_{\text{main}}'(\beta) \oplus P_{\text{top}}(\beta)`$.

#### 2. Why Ordinary Second Derivatives Fail & Exact Hasse Derivatives ([Hasse, 1936](#ref-hasse1936))

An erased Hasse point $`\beta \in \mathcal{E}_H`$ contributes a **double root** $`(x - \beta)^2`$ to the locator $`\Lambda(x) = \Lambda_{\text{orb}}(x) \cdot (\Lambda_H(x))^2 \in \mathbb{F}_{2^8}[x]`$, so $`\Lambda(\beta) = \Lambda'(\beta) = 0`$. In characteristic 2, ordinary repeated differentiation collapses identically because $`\frac{d^2}{dx^2}(x^n) = n(n-1) x^{n-2} \equiv 0`$ for **every** $`n`$!

Instead, Cheetah uses the **Hasse (hyper)derivative** $`f^{[k]}(\beta)`$, defined algebraically as the coefficient of $`t^k`$ in the Taylor shift $`f(\beta + t)`$:

```math
f(\beta + t) = \sum_{k \ge 0} f^{[k]}(\beta)\, t^k, \qquad \left(x^n\right)^{[k]} = \binom{n}{k} x^{n - k} \pmod 2.
```

By Lucas's theorem, $`\binom{n}{k} \equiv 1 \pmod 2`$ if and only if the bitwise AND of $`k`$ and $`n - k`$ is zero (`(k & (n - k)) == 0`)—requiring **zero multiplications**!

Since $`\Lambda(\beta + t) = \Lambda^{[2]}(\beta) t^2 + \Lambda^{[3]}(\beta) t^3 + O(t^4)`$ with:

```math
\Lambda^{[2]}(\beta) = \Lambda_{\text{orb}}(\beta)\left(\Lambda_H'(\beta)\right)^2 \neq 0, \qquad \Lambda^{[3]}(\beta) = \Lambda_{\text{orb}}'(\beta)\left(\Lambda_H'(\beta)\right)^2,
```

matching coefficients of $`t^2`$ and $`t^3`$ in $`\hat{P}(\beta + t) = P(\beta + t)\Lambda(\beta + t)`$ yields the exact Hasse recovery formulas implemented in `decode_modeB_tile_coop` (`src/internal/regime2a/variant3b_codec.cpp`):

```math
P(\beta) = \frac{\hat{P}^{[2]}(\beta)}{\Lambda^{[2]}(\beta)}, \qquad P'(\beta) = \frac{\hat{P}^{[3]}(\beta) \oplus P(\beta)\,\Lambda^{[3]}(\beta)}{\Lambda^{[2]}(\beta)}.
```

### 5.5 Degree-4 Extension to $`N = 65{,}536`$ (`CHEETAH_ENGINE_FAFFT_DEG4`)

To scale pure-$`\mathbb{F}_{2^8}`$ FAFFT all the way to $`N = 65{,}536`$ shards (and beyond), `Variant 4B` lifts $`P(x) \in \mathbb{F}_{2^8}[x]_{\lt 4K}`$ onto size-4 $`\phi_8`$-orbits inside the 24-dimensional subspace $`W_{24} = \{a_0 + a_1 u + a_2 v\} \subset \mathbb{F}_{2^{32}}`$ ([Section 2.3](#sec-2-3)), where every 4-byte shard carries four distinct conjugate evaluations $`\{x, \phi_8(x), \phi_{16}(x), \phi_8^3(x)\}`$.

Because $`s_{16}(x) = x^{2^{16}} + x = a_2 \in \mathbb{F}_{2^8}`$, each nonzero outer coset $`a_2 \in \mathbb{F}_{2^8}^*`$ hosts $`128 \times 128 = \mathbf{16{,}384}`$ disjoint size-4 orbits ($`65{,}536`$ $`\mathbb{F}_{2^8}`$ degrees). Writing $`x = a_2 \tilde{x}`$ ($`\tilde{x} = \tilde{a}_0 + \tilde{a}_1 u + v`$) and $`\tilde{y} = \tilde{x}^2 + \tilde{x} \in \mathbb{F}_{2^{16}}`$ (with $`s_8(\tilde{y}) = t_1 \in H_1`$):

1. Scale $`Q_{a_2}(x)`$ by $`a_2^{k \bmod 255}`$,
2. Taylor-expand by $`\tilde{y} = \tilde{x}^2 + \tilde{x}`$ to split $`Q_{a_2}(\tilde{x}) = A(\tilde{y}) + \tilde{x} B(\tilde{y})`$ (two degree-$`\lt 32{,}768`$ polynomials),
3. Taylor-expand $`A(\tilde{y}), B(\tilde{y})`$ by $`t = \tilde{y}^{256} + \tilde{y}`$,
4. Run **two 16,384-point pure-$`\mathbb{F}_{2^8}`$ Variant 3B transforms**!

Thus `M2 = ceil(N / 16384)` active outer cosets cover:

- $`M_2 = 1 \implies N \le 16{,}384`$ ($`a_2 = 1`$: zero outer scaling!),
- $`M_2 = 2 \implies N \le 32{,}768`$ ($`a_2 \in \{1, \omega^2\}`$),
- **$`M_2 = 3 \implies N \le 49{,}152`$ ($`\mathbb{F}_4`$-pruned!):** Choosing the three nonzero elements of $`\mathbb{F}_4`$, $`a_2 \in \mathbb{F}_4^* = \{1, \omega^2, \omega\} = \{1, \mathtt{0xBD}, \mathtt{0xBC}\}`$, retains a 4-coset mathematical parent ($`M_{\text{par}} = 4`$ over $`\mathbb{F}_4`$, with $`a_2 = 0`$ permanently punctured via $`s_{16}(x)`$) while **pruning all transform work on the inactive $`a_2 = 0`$ coset**!
- $`M_2 = 4 \implies N \le 65{,}536`$ ($`a_2 \in \{1, \omega^2, \mathtt{0x03}, \mathtt{0xBF}\}`$).

**Zero-$`\mathbb{F}_{2^{32}}`$-Multiply Outer Lagrange Parity & Mixed-Coset Correction:** For High-Rate codes with $`R \le 16{,}384`$ (all parity in Block 0, `c = 0`), define the scalar $`\mathbb{F}_{2^8}`$ barycentric weights $`\lambda_c := \prod_{j \neq c}(a_{2,c} \oplus a_{2,j})^{-1}`$ across the $`M_2`$ active outer cosets (for $`M_2 = 3`$ over $`\mathbb{F}_4^*`$: $`\lambda = (1, \omega^2, \omega)`$).
- **Pure-parity Block 0 (`blk0_K == 0`, i.e., $`K \le (M_2 - 1)\cdot 16{,}384`$):** Every data shard sits in cosets $`c \ge 1`$, so the outer degree in $`y_2 = s_{16}(x)`$ is $`\lt M_2 - 1`$ and $`\sum_{c=0}^{M_2 - 1} \lambda_c Q_c(x) = 0`$. Both High-Rate parity encoding (solving for $`t = 0`$) and single-coset burst recovery (solving for any missing outer coset $`t`$) reduce directly to a pure-$`\mathbb{F}_{2^8}`$ linear combination:

```math
Q_t(x) = \bigoplus_{c \neq t} \frac{\lambda_c}{\lambda_t} \, Q_c(x) \in \mathbb{F}_{2^8}[x]_{\lt 65536},
```

requiring **zero outer FFTs and zero $`\mathbb{F}_{2^{32}}`$ multiplies**!
- **Mixed data+parity Block 0 (`blk0_K > 0`, e.g., $`N = 65{,}536, K = 57{,}344, R = 8{,}192`$):** When data overflows into Block 0 alongside parity, `Variant 4B` (`variant4b_codec.cpp:1958–2060`) first evaluates the outer Lagrange contribution $`H_0(x) = \bigoplus_{c=1}^{M_2 - 1} (\lambda_c / \lambda_0) Q_c(x)`$ onto Block 0, forms the residual $`\Delta_0 = \text{data}_{\text{blk0}} \oplus H_0`$ on Block 0's data slots, and runs an inner High-Rate Variant 3B block encode on $`\Delta_0`$ (XORed back with $`H_0`$ on the parity slots) to emit exact MDS parity!

### 5.6 Algebraic Cache-Blocking Analysis

At multi-gigabyte archival stripe sizes ($`N = 16{,}384 \dots 65{,}536`$, $`S = 64\text{ KiB} \implies 1\text{--}4\text{ GiB}`$ total stripe), raw arithmetic is only half the battle: **main-memory DRAM bandwidth** dominates performance if transform stages sweep the entire stripe repeatedly.

Cheetah's two large-code engines target cache locality by design through **algebraic decomposition + 64-byte vertical cache-line tiling** (the working-set sizes below are exact architectural buffer footprints per parallel tile slot, not hardware PMU counter measurements):

| Engine & Sub-Problem | Exact Per-Slot Working Set | Target Cache Level | Architectural Locality Mechanism |
| :--- | :--- | :--- | :--- |
| **FAFFT Variant 3B** — 1 coset (`c_buf`: 256 rows $`\times`$ 32B plane) | **$`8\text{ KiB}`$** | **L1d** (32–48 KiB/core) | Monomial scale + 1,536-XOR `m2c` + two 128-pt Cantor LCH FFTs run inside a single 8 KiB per-thread buffer. |
| **FAFFT Variant 3B** — full 256-coset slabs (32B plane, $`N = 32{,}640`$) | **$`2.02\text{ MiB}`$ / slab** ($`256 \times (8{,}192 + 64)\text{ B}`$; $`4.03\text{ MiB}`$ across `slabA`+`slabB`) | **L3** (16–32 MiB/cluster) | Upper 256-pt $`\mathbb{F}_{2^8}`$ LCH + all 256 cosets fit inside a shared L3 cluster while streaming a 2 GiB stripe in 64B vertical tiles. |
| **Tower-LCH (`PhiLCH16`)** — High-Rate blocks ($`B = 8{,}192`$, 256B tile) | **$`2.0\text{ MiB}`$ / block** ($`4.0\text{ MiB}`$ across `acc` + `tmp`) | **L3** (16–32 MiB/cluster) | 8 decoupled $`\mathbb{F}_{2^8}`$ stages fused up to Radix-8 ($`3\times`$ fewer passes) + block-sum accumulation keep active slabs in L3. |
| **Cache-Set Skewing** (`+64B` stride when raw row $`\equiv 0 \pmod{1024}`$) | $`+64\text{ B/row}`$ | Avoids 4K/set aliasing | Breaks power-of-two L1d set-associativity conflicts during column gather/scatter. |

Because the vertical tile loop processes slice $`[t, t + T_B)`$ across all shards before advancing to the next slice, the design targets a single DRAM read pass per tile across the 10–16 transform stages while keeping intermediate working slabs inside L1/L2/L3 cache.

---

## 6. Code-to-Math Map & References

### 6.1 Where Each Mathematical Component Lives in Cheetah

| Concept in This Document | Cheetah Implementation File(s) |
| :--- | :--- |
| $`\mathbb{F}_{2^8}`$ (`0x11B`), trace, $`\mathbb{F}_4 = \{0, 1, \mathtt{0xBC}, \mathtt{0xBD}\}`$, $`\mathrm{GL}_8(\mathbb{F}_2)`$ affine maps | [`src/internal/fafft/gf256.hpp`](src/internal/fafft/gf256.hpp) |
| $`\mathbb{F}_{2^{16}}`$ Artin–Schreier tower, 1-XOR $`\phi_8`$, norm/inv, 3-mul Karatsuba & all 15 `TwiddleKind` classes | [`src/internal/fafft/gf65536_tower.hpp`](src/internal/fafft/gf65536_tower.hpp) |
| Direct Cauchy Matrix + RAID-5 / RAID-6 fastpaths (`CHEETAH_ENGINE_DIRECT`) | [`src/internal/regime0/regime0_direct.cpp`](src/internal/regime0/regime0_direct.cpp), [`regime0_kernels_gfni.cpp`](src/internal/regime0/regime0_kernels_gfni.cpp) |
| Native $`\mathbb{F}_{2^8}`$ Pruned LCH-FFT ($`N \le 256`$, `CHEETAH_ENGINE_GF256_LCH`) | [`src/internal/regime1/regime1_gf256_lch.cpp`](src/internal/regime1/regime1_gf256_lch.cpp), [`regime1_kernels_gfni.cpp`](src/internal/regime1/regime1_kernels_gfni.cpp) |
| Algorithm 1: Subfield-Collapsed Tower-LCH (`PhiLCH16`), FWHT locator, $`E_d \le 4`$ barycentric, single-block recovery | [`src/internal/regime2b/regime2b_tower_lch.cpp`](src/internal/regime2b/regime2b_tower_lch.cpp), [`regime2b_kernels_gfni.cpp`](src/internal/regime2b/regime2b_kernels_gfni.cpp) |
| Algorithm 2: FAFFT Variant 3A (Direct Folded on $`\Sigma_1\dots\Sigma_8`$) | [`src/internal/regime2a/variant3a_codec.cpp`](src/internal/regime2a/variant3a_codec.cpp) |
| Algorithm 2: FAFFT Variant 3B (Pure-$`\mathbb{F}_{2^8}`$ Monomial-Scaled Cantor, $`s_8`$-punctured locator, Hasse $`H^{[0..3]}`$) | [`src/internal/regime2a/variant3b_codec.cpp`](src/internal/regime2a/variant3b_codec.cpp), [`r2a_math.cpp`](src/internal/regime2a/r2a_math.cpp), [`gf8_lch_kernels.cpp`](src/internal/regime2a/gf8_lch_kernels.cpp) |
| Algorithm 2: Degree-4 $`\mathbb{F}_{2^{32}}/\mathbb{F}_{2^8}`$ FAFFT (Variant 4B, $`\beta = \mathtt{0x2000}`$, $`\mathbb{F}_4`$-pruned $`49{,}152`$, outer Lagrange) | [`src/internal/regime2a/variant4b_codec.cpp`](src/internal/regime2a/variant4b_codec.cpp), [`gf8_lch_kernels.hpp`](src/internal/regime2a/gf8_lch_kernels.hpp) |
| Portable CPU-agnostic split-nibble backends (`AVX2`, `SSSE3`, `ARM NEON`, `Scalar`) | [`src/internal/portable/portable_codecs.cpp`](src/internal/portable/portable_codecs.cpp), [`portable_kernels_template.hpp`](src/internal/portable/portable_kernels_template.hpp), [`vec_ops_*.hpp`](src/internal/portable/) |
| Runtime CPU detection (`CPUID`/`XGETBV`/`AT_HWCAP`) & multi-ISA dispatch | [`src/cheetah_cpu.cpp`](src/cheetah_cpu.cpp), [`src/cheetah.cpp`](src/cheetah.cpp) |

---

### 6.2 Primary Literature & References

- <a id="ref-fafft2018"></a>**FAFFT (Frobenius Additive FFT):**  
  Wen-Ding Li, Ming-Shing Chen, Po-Chun Kuo, Chen-Mou Cheng, and Bo-Yin Yang, *"Frobenius Additive Fast Fourier Transform,"* Proceedings of the 2018 ACM International Symposium on Symbolic and Algebraic Computation (**ISSAC '18**), pp. 263–270, 2018.  
  [arXiv:1802.03932](https://arxiv.org/abs/1802.03932) · [DOI: 10.1145/3208976.3208998](https://doi.org/10.1145/3208976.3208998)

- <a id="ref-ffft2017"></a>**The Frobenius FFT:**  
  Joris van der Hoeven and Robin Larrieu, *"The Frobenius FFT,"* Proceedings of the 2017 ACM International Symposium on Symbolic and Algebraic Computation (**ISSAC '17**), pp. 437–444, 2017.  
  [Authors' page (texmacs.org)](https://www.texmacs.org/joris/ffft/ffft.html) · [DOI: 10.1145/3087604.3087633](https://doi.org/10.1145/3087604.3087633)

- <a id="ref-lch2014"></a>**LCH Novel Polynomial Basis (FOCS 2014):**  
  Sian-Jheng Lin, Wei-Ho Chung, and Yunghsiang S. Han, *"Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes,"* IEEE 55th Annual Symposium on Foundations of Computer Science (**FOCS 2014**), pp. 316–325, 2014.  
  [arXiv:1404.3458](https://arxiv.org/abs/1404.3458)

- <a id="ref-lch2016"></a>**LCH-FFT & Reed–Solomon Erasure Codes (IEEE TIT 2016):**  
  Sian-Jheng Lin, Tareq Y. Al-Naffouri, Yunghsiang S. Han, and Wei-Ho Chung, *"Novel Polynomial Basis With Fast Fourier Transform and Its Application to Reed–Solomon Erasure Codes,"* IEEE Transactions on Information Theory, vol. 62, no. 11, pp. 6284–6299, 2016.  
  [DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)

- <a id="ref-it2026"></a>**Fast High-Rate & Low-Rate LCH Erasure Decoding (Algorithms 4 & 5, IEEE TIT 2026):**  
  Chao Chen, Sian-Jheng Lin, Nianqi Tang, Yunghsiang S. Han, Suihua Cai, Leilei Yu, Zhongwei Li, Baoming Bai, and Bo Bai, *"Two Fast Erasure Decoding Algorithms for Reed–Solomon Codes Based on LCH-FFT,"* IEEE Transactions on Information Theory, vol. 72, no. 6, pp. 3784–3798, 2026.  
  [DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)

- <a id="ref-cantor1989"></a>**Cantor Basis & Additive Polynomial Factorization:**  
  David G. Cantor, *"On Arithmetical Algorithms over Finite Fields,"* Journal of Combinatorial Theory, Series A, vol. 50, no. 2, pp. 285–300, 1989.  
  [DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)

- <a id="ref-gm2010"></a>**Additive Fast Fourier Transforms over Binary Fields:**  
  Shuhong Gao and Todd Mateer, *"Additive Fast Fourier Transforms Over Finite Fields,"* IEEE Transactions on Information Theory, vol. 56, no. 12, pp. 6265–6272, 2010.  
  [DOI: 10.1109/TIT.2010.2079016](https://doi.org/10.1109/TIT.2010.2079016)

- <a id="ref-rs1960"></a>**Original Reed–Solomon Codes:**  
  Irving S. Reed and Gustave Solomon, *"Polynomial Codes over Certain Finite Fields,"* Journal of the Society for Industrial and Applied Mathematics (J. SIAM), vol. 8, no. 2, pp. 300–304, 1960.  
  [DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)

- <a id="ref-hasse1936"></a>**Hasse (Higher) Derivatives in Positive Characteristic:**  
  Helmut Hasse, *"Theorie der höheren Differentiale in einem algebraischen Funktionenkörper mit vollkommenem Konstantenkörper bei beliebiger Charakteristik,"* Journal für die reine und angewandte Mathematik (Crelle's Journal), vol. 175, pp. 50–54, 1936.  
  [DOI: 10.1515/crll.1936.175.50](https://doi.org/10.1515/crll.1936.175.50)

- <a id="ref-leopard"></a>**Leopard-RS (API Heritage & Reference Benchmarks):**  
  Christopher A. Taylor (`catid`), *Leopard-RS: Fast $`O(N \log N)`$ Reed–Solomon Erasure Correction*, [github.com/catid/leopard](https://github.com/catid/leopard).
