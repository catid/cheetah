# Mathematical & Algorithmic Foundations of Cheetah-RS

> **Looking for a quick 5-minute overview?** Start with **[math.md](math.md)** (*Cheetah-RS Math in 5 Minutes*), then return here (`math_details.md`) for complete theorem statements and step-by-step proofs.

This document presents the **pure mathematical and algorithmic theory** behind **Cheetah-RS** from first principles. Every algebraic object, identity, theorem, and decoding algorithm is derived step by step, independent of CPU instruction sets, memory layouts, or implementation heuristics.

> **Companion engineering guide:** For 7-ISA SIMD realization (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARM64 NEON`, `Scalar`), planar wire formats, cache-hierarchy tiling, non-temporal store policies, Shard-EC workspace overlays, pure-(<i>K</i>, <i>R</i>) canonical wire dispatch, and the complete Code-to-Math source map, see **[code_details.md](code_details.md)**.

> **Why is Cheetah fast on every CPU?**  
> Cheetah's asymptotic and constant-factor speed comes from **finite-field tower algebra**, not from any single hardware instruction. By constructing GF(2¹⁶) and GF(2³²) as iterated Artin–Schreier quadratic towers over GF(2⁸) and pairing them with **Subfield-Collapsed Lin–Chung–Han Additive FFTs (`PhiLCH16` & `PhiLCH32`)**, Cheetah collapses the upper stages of large-codeword Reed–Solomon transforms—up to **<i>N</i> ≤ 16,777,216 (2<sup>24</sup>) shards**—into pure-GF(2⁸) and pure-GF(2¹⁶) arithmetic while confining full-GF(2³²) butterflies to at most <i>n</i> − 16 ≤ 8 inner stages on the canonical unshifted domain (<i>γ</i> = 0).

---

## Table of Contents

1. [Reed–Solomon Erasure Coding from Scratch](#1-reedsolomon-erasure-coding-from-scratch)
2. [Binary Finite Fields & Artin–Schreier Towers](#2-binary-finite-fields--artinschreier-towers)
3. [Additive FFTs & the Lin–Chung–Han (LCH) Novel Basis](#3-additive-ffts--the-linchunghan-lch-novel-basis)
4. [Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`)](#4-subfield-collapsed-tower-lch-philch16--philch32)
5. [Shard-Level Errors-and-Erasures: GRS Duals, Syndrome-Only Equivalence & Fast Syndrome Extraction](#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction)
6. [Native-Packet Projection, Adaptive Key-Equation Solvers & 2-Phase Syndrome-Domain Repair](#6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair)
7. [Primary Literature & References](#7-primary-literature--references)

---

### Notation & Conventions

To avoid symbol collisions across finite fields, additive FFTs, and error-correcting decoders, this document adheres to the following global conventions:

| Symbol | Meaning |
| :--- | :--- |
| <i>K</i>, <i>R</i>, <i>N</i> = <i>K</i> + <i>R</i> | Data shard count (<i>K</i> ≥ 1), parity shard count (<i>R</i> ≥ 0), and total codeword length <i>N</i>. |
| <i>S</i> | Shard length in bytes (processed lane-wise in lockstep across all <i>N</i> shards). |
| 𝔽<sub>2<sup><i>b</i></sup></sub> = GF(2<sup><i>b</i></sup>) | Binary finite field of extension degree <i>b</i> ∈ {8, 16, 32} and cardinality <i>q</i> = 2<sup><i>b</i></sup> (written GF(2<sup><i>b</i></sup>) in prose and 𝔽<sub>2<sup><i>b</i></sup></sub> in display equations). |
| <i>N</i><sub>par</sub> = 2<sup><i>n</i></sup>, <i>T</i> = 2<sup><i>t</i></sup>, <i>B</i> = <i>N</i><sub>par</sub> / <i>T</i> | Active LCH parent-domain size (dimension <i>n</i>), block size (dimension <i>t</i>), and block count <i>B</i> ≥ 2, indexed by `blk` ∈ {0, …, <i>B</i> − 1}. |
| <i>d</i><sub>gap</sub> | Block-0 spare slot count: <i>T</i> − <i>R</i> in HighRate, <i>T</i> − <i>K</i> in LowRate. |
| <i>ω<sub>i</sub></i> = <i>γ</i> ⊕ <i>v</i>(<i>i</i>), <i>ξ<sub>i</sub></i> | Parent-domain LCH evaluation points (index <i>i</i> ∈ [0, 2<sup><i>n</i></sup>), shift <i>γ</i>) and user-slot GRS points (<i>ξ<sub>i</sub></i> = <i>ω</i><sub>coord(<i>i</i>)</sub> on LCH; projective RAID-6's ∞ point has no affine parent coordinate). |
| <i>s<sub>j</sub></i>(<i>x</i>), <i>ρ<sub>j</sub></i>, <i>κ<sub>j</sub></i> | Monic vanishing polynomial on subspace <i>V<sub>j</sub></i>, evaluation constant <i>ρ<sub>j</sub></i> = <i>s<sub>j</sub></i>(<i>v<sub>j</sub></i>), and constant formal derivative <i>κ<sub>j</sub></i> = <i>s<sub>j</sub></i>′(<i>x</i>). |
| ℐ<sub>er</sub>, ℰ<sub>true</sub>, 𝒰 | Known erased indices (size <i>s</i>), unknown corrupted indices (size <i>e</i><sub>true</sub>), and combined dirty shard support $`\mathcal{U} = \mathcal{U}_D \cup \{K + r : r \in \mathcal{U}_P\}`$ (size <i>u</i> = <i>u<sub>D</sub></i> + <i>u<sub>P</sub></i>). |
| Λ(<i>X</i>), <i>σ</i>(<i>z</i>), <i>S̃</i>(<i>z</i>) | Monic forward locator Λ(<i>X</i>) = ∏(<i>X</i> − <i>ξ<sub>i</sub></i>), reciprocal key-equation locator <i>σ</i>(<i>z</i>) = ∏(1 ⊕ <i>ξ<sub>i</sub></i> <i>z</i>) with <i>σ</i>(0) = 1, and shifted modified syndrome <i>S̃</i>(<i>z</i>). |
| Algebraic conventions | Empty sums equal 0; empty products equal 1; 0<sup>0</sup> = 1 in formal power series; deg(0) = −∞; `xor` denotes bitwise integer XOR while ⊕ denotes field addition in characteristic 2. |

---

## 1. Reed–Solomon Erasure Coding from Scratch

### 1.1 The Erasure Coding Problem

Suppose we protect <i>K</i> equal-sized data shards <i>D</i><sub>0</sub>, <i>D</i><sub>1</sub>, …, <i>D</i><sub><i>K</i>−1</sub> (each of length <i>S</i> bytes) against the loss ("erasure") of up to <i>R</i> shards. An (<i>N</i>, <i>K</i>) **erasure code** with <i>N</i> = <i>K</i> + <i>R</i> produces <i>R</i> parity shards <i>P</i><sub>0</sub>, …, <i>P</i><sub><i>R</i>−1</sub> so that **any** <i>K</i> surviving shards out of the <i>N</i> total shards suffice to reconstruct every missing shard bit-for-bit.

A code achieving this optimal storage-versus-fault-tolerance bound (zero redundancy overhead beyond the <i>R</i> tolerated losses) is **Maximum Distance Separable (MDS)**.

Because every 1-byte, 2-byte, or 4-byte symbol lane across the <i>S</i>-byte buffers is encoded independently in lockstep, the problem reduces to mapping a vector of <i>K</i> field symbols $`(d_0, \dots, d_{K-1}) \in \mathbb{F}^K`$ into <i>N</i> codeword symbols $`(c_0, \dots, c_{N-1}) \in \mathbb{F}^N`$ over a finite field <b>F</b>.

### 1.2 Polynomial Evaluation & MDS Recovery

Irving Reed and Gustave Solomon ([Reed & Solomon, 1960](#ref-rs1960)) solved this using the polynomial root bound over any finite field <b>F</b> with |<b>F</b>| ≥ <i>N</i>: a nonzero polynomial of degree &lt; <i>K</i> has at most <i>K</i> − 1 roots in <b>F</b>.

Fix <i>N</i> **distinct** evaluation points $`\xi_0, \xi_1, \dots, \xi_{N-1} \in \mathbb{F}`$. A polynomial <i>f</i>(<i>x</i>) ∈ <b>F</b>[<i>x</i>] of degree &lt; <i>K</i> has <i>K</i> coefficients and is uniquely determined by its values at **any** <i>K</i> distinct points.

**1. Systematic Encoding:** Partition the <i>N</i> evaluation points into <i>K</i> data points <i>ξ</i><sub>0</sub>, …, <i>ξ</i><sub><i>K</i>−1</sub> and <i>R</i> parity points <i>ξ<sub>K</sub></i>, …, <i>ξ</i><sub><i>N</i>−1</sub>. Given data symbols $`d_0, \dots, d_{K-1} \in \mathbb{F}`$, there exists a **unique** polynomial $`f(x) \in \mathbb{F}[x]_{\lt K}`$ satisfying:

```math
f(\xi_k) = d_k \qquad \text{for } k = 0, \dots, K - 1.
```

The <i>R</i> parity symbols are the evaluations of that same polynomial at the <i>R</i> parity points:

```math
p_r = f(\xi_{K+r}) \qquad \text{for } r = 0, \dots, R - 1.
```

Because the original data shards appear unmodified in the codeword, the code is **systematic**.

**2. Arbitrary Erasure Decoding (MDS Guarantee):** Suppose up to <i>R</i> shards are lost, leaving a surviving index set $`\mathcal{I}_{\text{surv}} \subseteq \{0, \dots, N-1\}`$ with |ℐ<sub>surv</sub>| ≥ <i>K</i>. Pick any <i>K</i>-element subset ℐ<sub><i>K</i></sub> ⊆ ℐ<sub>surv</sub>. By Lagrange interpolation (equivalently, the Chinese Remainder Theorem in <b>F</b>[<i>x</i>] modulo $`\prod_{i \in \mathcal{I}_K}(x - \xi_i)`$), the unique degree-&lt; <i>K</i> polynomial matching the surviving shards is:

```math
f(x) = \sum_{i \in \mathcal{I}_K} c_i \prod_{\substack{j \in \mathcal{I}_K \\ j \neq i}} \frac{x - \xi_j}{\xi_i - \xi_j}.
```

Evaluating <i>f</i>(<i>ξ<sub>e</sub></i>) at every erased index <i>e</i> ∉ ℐ<sub>surv</sub> recovers every missing shard identically. No two distinct degree-&lt; <i>K</i> polynomials can agree at <i>K</i> points (otherwise their nonzero difference would have ≥ <i>K</i> roots despite degree &lt; <i>K</i>), proving the code is **exact MDS**.

### 1.3 Why Direct <i>O</i>(<i>K R</i>) Matrix Coding Hits a Wall

In classical Cauchy or Vandermonde Reed–Solomon codes (used for small <i>N</i> or small <i>R</i>), systematic encoding computes each parity shard as a linear combination of all <i>K</i> data shards:

```math
p_r = \sum_{j=0}^{K-1} G_{r, j} \, d_j, \qquad G_{r, j} = \frac{1}{x_r \oplus y_j} \quad (\text{Cauchy matrix}),
```

where the parity points {<i>x</i><sub>0</sub>, …, <i>x</i><sub><i>R</i>−1</sub>} are pairwise distinct, the data points {<i>y</i><sub>0</sub>, …, <i>y</i><sub><i>K</i>−1</sub>} are pairwise distinct, and the two sets are disjoint (<i>x<sub>r</sub></i> ≠ <i>y<sub>j</sub></i> for all <i>r</i>, <i>j</i>).

- **Encode cost (per symbol lane):** <i>O</i>(<i>K</i> · <i>R</i>) field multiplications.
- **Decode cost:** <i>O</i>(<i>e<sub>D</sub></i><sup>3</sup>) scalar field operations (or <i>O</i>(<i>e<sub>D</sub></i><sup>2</sup>) via Cauchy-structure inversion) to invert an <i>e<sub>D</sub></i> × <i>e<sub>D</sub></i> submatrix for <i>e<sub>D</sub></i> ≤ <i>R</i> missing *data* shards, plus <i>O</i>(<i>K</i> · <i>e<sub>D</sub></i>) per-lane vector multiplications (and <i>O</i>(<i>K</i> · <i>e<sub>P</sub></i>) to re-generate <i>e<sub>P</sub></i> missing parity shards if requested).

When <i>K</i> and <i>R</i> are small (or for XOR-only RAID-5 at <i>R</i> = 1 and RAID-6 at <i>R</i> = 2), direct matrix coding reads each data shard once with zero transform scratch memory. At large counts (e.g., <i>K</i> = 24,576, <i>R</i> = 8,192), however, direct matrix encoding requires <i>K</i> · <i>R</i> ≈ 2.01 × 10<sup>8</sup> field multiplications per 2-byte lane—hundreds of times more arithmetic than a block-structured additive FFT transform, whose per-lane payload cost is <i>O</i>(<i>N</i>(1 + log min(<i>K</i>, <i>R</i>))) for <i>K</i>, <i>R</i> ≥ 1.

#### Row-0 & Column-0 All-Ones Normalized Cauchy Matrix

For canonical direct systematic coding over GF(2⁸) (<i>N</i> ≤ 256, <i>R</i> ≥ 3) and over GF(2¹⁶) (256 &lt; <i>N</i> ≤ 65,536, <i>R</i> ≥ 2), identify each integer index <i>i</i> ∈ [0, <i>N</i>) with the corresponding field element <i>ι</i>(<i>i</i>) ∈ GF(2<sup><i>b</i></sup>) via its binary bit representation (so `0` maps to 0 and integer `xor` agrees with field addition ⊕). Writing <i>x<sub>r</sub></i> = <i>ι</i>(<i>K</i> + <i>r</i>) and <i>y<sub>j</sub></i> = <i>ι</i>(<i>j</i>)—which are pairwise distinct within each set and disjoint across sets because 0 ≤ <i>j</i> &lt; <i>K</i> ≤ <i>K</i> + <i>r</i> &lt; 2<sup><i>b</i></sup>—Cheetah replaces the raw Cauchy matrix <i>C</i><sub><i>r</i>, <i>j</i></sub> = (<i>x<sub>r</sub></i> ⊕ <i>y<sub>j</sub></i>)<sup>−1</sup> with the **Row-0 & Column-0 Normalized Cauchy Matrix**:

```math
C'_{r, j} = \frac{x_r \, (x_0 \oplus y_j)}{x_0 \, (x_r \oplus y_j)}, \qquad r \in [0, R),\quad j \in [0, K).
```

**Exact MDS Proof & Zero-Multiply Structure:**
1. **Row 0 is pure RAID-5 XOR:** Setting <i>r</i> = 0 gives $`C'_{0, j} = \frac{x_0(x_0 \oplus y_j)}{x_0(x_0 \oplus y_j)} = 1`$ for every <i>j</i> ∈ [0, <i>K</i>)—parity shard <i>P</i><sub>0</sub> costs **zero multiplications**.
2. **Column 0 is pure XOR:** Since <i>y</i><sub>0</sub> = <i>ι</i>(0) = 0, setting <i>j</i> = 0 gives $`C'_{r, 0} = \frac{x_r \, x_0}{x_0 \, x_r} = 1`$ for every <i>r</i> ∈ [0, <i>R</i>)—data shard <i>D</i><sub>0</sub> accumulates across all <i>R</i> parity shards with **zero multiplications**.
3. **Exact MDS Recovery from Nonzero Square Minors:** Factor <i>C</i>′ = <i>D<sub>R</sub></i> · <i>C</i> · <i>D<sub>C</sub></i> where <i>D<sub>R</sub></i> = diag(<i>x<sub>r</sub></i> / <i>x</i><sub>0</sub>) and <i>D<sub>C</sub></i> = diag(<i>x</i><sub>0</sub> ⊕ <i>y<sub>j</sub></i>). Every diagonal entry is nonzero (since 0 &lt; <i>K</i> ≤ <i>K</i> + <i>r</i> &lt; 2<sup><i>b</i></sup> ⇒ <i>x<sub>r</sub></i> ≠ 0 and <i>j</i> &lt; <i>K</i> ⇒ <i>x</i><sub>0</sub> ⊕ <i>y<sub>j</sub></i> ≠ 0). Because every square submatrix of a Cauchy matrix over disjoint point sets is nonsingular, every square submatrix of <i>C</i>′ satisfies $`\det(C'_{\mathcal{R}, \mathcal{J}}) = \det(D_{R, \mathcal{R}}) \det(C_{\mathcal{R}, \mathcal{J}}) \det(D_{C, \mathcal{J}}) \neq 0`$. Whenever <i>e<sub>D</sub></i> data shards indexed by 𝒥 and <i>e<sub>P</sub></i> parity shards are lost with <i>e<sub>D</sub></i> + <i>e<sub>P</sub></i> ≤ <i>R</i>, at least <i>R</i> − <i>e<sub>P</sub></i> ≥ <i>e<sub>D</sub></i> parity shards survive; selecting any <i>e<sub>D</sub></i>-element subset ℛ of surviving parity rows and subtracting the surviving data contributions reduces recovery to solving the invertible <i>e<sub>D</sub></i> × <i>e<sub>D</sub></i> linear system $`C'_{\mathcal{R}, \mathcal{J}} \, \mathbf{d}_{\mathcal{J}} = \mathbf{p}'_{\mathcal{R}}`$, which has a unique solution. ■

This normalization removes <i>K</i> + <i>R</i> − 1 multiplications per lane (**−32.5%** on 10 + 4, **−29.7%** on 16 + 4, **−40.0%** on 10 + 3). For its tiled SIMD and hoisted-nibble realization across all 7 ISAs, see [code_details.md §3](code_details.md#3-seven-isa-cpu-dispatch-build-isolation--simd-kernels).

<a id="algo-01"></a>
#### Unit-Row-0 Low-Erasure Fastpaths, <i>O</i>(<i>e</i><sup>2</sup>) Schechter–Cauchy Inversion &amp; <i>O</i>(<i>e</i> · <i>K</i>) Merged Repair

When a systematic generator matrix <i>G</i> satisfies the **unit-row-0 precondition** <i>G</i><sub>0,<i>j</i></sub> = 1 for every <i>j</i> ∈ [0, <i>K</i>)—which holds identically for RAID-5, projective RAID-6, and the Row-0 &amp; Column-0 Normalized Cauchy matrix above, while explicitly excluding non-uniform generator rows where <i>G</i><sub>0,<i>j</i></sub> ≠ 1—small erasure recovery collapses without general matrix inversion:

1. **Single Data Erasure (<i>e<sub>D</sub></i> = 1, Surviving <i>P</i><sub>0</sub>):** When data shard <i>D<sub>a</sub></i> is erased and row-0 parity <i>P</i><sub>0</sub> survives, the parity check $`P_0 = \bigoplus_{j=0}^{K-1} D_j`$ yields

```math
D_a = P_0 \;\oplus\; \bigoplus_{\substack{0 \le j \lt K \\ j \neq a}} D_j
```

   with **zero field multiplications** and zero auxiliary inversion workspace.
2. **Double Data Erasure (<i>e<sub>D</sub></i> = 2, Surviving <i>P</i><sub>0</sub> and <i>P<sub>r</sub></i>):** When data shards {<i>D<sub>a</sub></i>, <i>D<sub>b</sub></i>} are erased and row-0 parity <i>P</i><sub>0</sub> together with any second parity row <i>P<sub>r</sub></i> (<i>r</i> ≥ 1) survive, subtracting the <i>K</i> − 2 surviving data shards (costing **1 multiply-accumulate + 1 XOR** per surviving shard) yields the two residuals

```math
S_0 := P_0 \;\oplus\; \bigoplus_{j \notin \{a, b\}} D_j = D_a \oplus D_b, \qquad S_r := P_r \;\oplus\; \bigoplus_{j \notin \{a, b\}} G_{r, j} D_j = G_{r, a} D_a \oplus G_{r, b} D_b.
```

   Because the 2 × 2 MDS minor has determinant $`G_{r, a} \oplus G_{r, b} \neq 0`$, setting $`d := (G_{r, a} \oplus G_{r, b})^{-1}`$ and eliminating <i>D<sub>a</sub></i> = <i>S</i><sub>0</sub> ⊕ <i>D<sub>b</sub></i> yields

```math
D_b = d \cdot \big(S_r \oplus G_{r, a} S_0\big), \qquad D_a = S_0 \oplus D_b,
```

   solving the 2 × 2 post-residual system in **2 field multiplications + 2 XORs** per symbol lane (1 multiply-accumulate + 1 scaling multiply + 1 XOR, halving a general 2 × 2 inverse's 4 multiplications).

**Theorem 1.1 (Schechter–Cauchy <i>O</i>(<i>e</i><sup>2</sup>) Inversion &amp; <i>O</i>(<i>e</i> · <i>K</i>) Merged Repair Matrix, [Schechter, 1959](#ref-schechter1959)).** *Let $`C'_{r, j} = \frac{x_r (x_0 \oplus y_j)}{x_0 (x_r \oplus y_j)}`$ be the Row-0 &amp; Column-0 Normalized Cauchy matrix on pairwise-distinct, disjoint sets $`\{x_0, \dots, x_{R-1}\}`$ and $`\{y_0, \dots, y_{K-1}\}`$ with $`0 \notin \{x_0, \dots, x_{R-1}\}`$ (and <i>y</i><sub>0</sub> = 0 for canonical column-0 unit normalization). Given <i>e</i> ≤ <i>R</i> erased data indices $`\mathcal{J} = \{j_0, \dots, j_{e-1}\}`$, surviving data indices $`\mathcal{S} = [0, K) \setminus \mathcal{J}`$, and <i>e</i> surviving parity indices $`\mathcal{R} = \{r_0, \dots, r_{e-1}\}`$, define the two degree-e monic nodal polynomials*

```math
A(z) := \prod_{u=0}^{e-1} (z \oplus x_{r_u}), \qquad B(z) := \prod_{v=0}^{e-1} (z \oplus y_{j_v}).
```

*Set the scalar weights*

```math
\alpha_v := \frac{A(y_{j_v})}{(x_0 \oplus y_{j_v})\, B'(y_{j_v})}, \qquad \beta_u := \frac{x_0 \, B(x_{r_u})}{x_{r_u} \, A'(x_{r_u})}, \qquad \gamma_s := (x_0 \oplus y_s)\, \frac{B(y_s)}{A(y_s)} \quad (s \in \mathcal{S}).
```

*Then:*
1. **<i>O</i>(<i>e</i><sup>2</sup>) Exact Inverse:** *The inverse of the <i>e</i> × <i>e</i> submatrix $`C'_{\mathcal{R}, \mathcal{J}}`$ is given in closed form by*

```math
\big(C'_{\mathcal{R}, \mathcal{J}}\big)^{-1}_{v, u} = \frac{\alpha_v \, \beta_u}{x_{r_u} \oplus y_{j_v}} \qquad (0 \le v, u \lt e),
```

   *requiring <i>O</i>(<i>e</i><sup>2</sup>) scalar field operations (with [Montgomery, 1987](#ref-montgomery1987) batch inversion for denominators) rather than <i>O</i>(<i>e</i><sup>3</sup>) Gaussian elimination.*
2. **<i>O</i>(<i>e</i> · <i>K</i>) Merged Single-Pass Repair Matrix:** *The merged systematic recovery operator $`M := (C'_{\mathcal{R}, \mathcal{J}})^{-1} C'_{\mathcal{R}, \mathcal{S}} \in \mathbb{F}^{e \times (K - e)}`$ expressing every erased data shard directly as $`D_{j_v} = \bigoplus_{s \in \mathcal{S}} M_{v, s} D_s \oplus \bigoplus_{u=0}^{e-1} (C'_{\mathcal{R}, \mathcal{J}})^{-1}_{v, u} P_{r_u}`$ collapses via partial fractions to*

```math
M_{v, s} = \frac{\alpha_v \, \gamma_s}{y_{j_v} \oplus y_s} \qquad (0 \le v \lt e,\; s \in \mathcal{S}),
```

   *eliminating the <i>O</i>(<i>e</i><sup>2</sup> <i>K</i>) matrix-matrix product in favor of <i>O</i>(<i>e</i> · <i>K</i>) scalar setup.*

*Proof.*
1. Write $`C'_{\mathcal{R}, \mathcal{J}} = D_R \, C_{\mathcal{R}, \mathcal{J}} \, D_C`$ with $`D_R = \mathrm{diag}(x_{r_u} / x_0)`$, $`D_C = \mathrm{diag}(x_0 \oplus y_{j_v})`$, and raw Cauchy block $`C_{u, v} = (x_{r_u} \oplus y_{j_v})^{-1}`$. For any fixed <i>w</i> ∈ [0, <i>e</i>), the rational function $`f_w(z) := \frac{B(z)}{A(z)(z \oplus y_{j_w})}`$ has degree −1 and simple poles strictly at $`\{x_{r_0}, \dots, x_{r_{e-1}}\}`$ (the pole at <i>y</i><sub><i>j<sub>w</sub></i></sub> cancels against the factor $`(z \oplus y_{j_w})`$ in <i>B</i>(<i>z</i>)). Its partial-fraction expansion is therefore $`f_w(z) = \sum_{u=0}^{e-1} \frac{B(x_{r_u})}{A'(x_{r_u})(x_{r_u} \oplus y_{j_w})(z \oplus x_{r_u})}`$. Evaluating at <i>z</i> = <i>y</i><sub><i>j<sub>v</sub></i></sub> gives 0 for <i>v</i> ≠ <i>w</i> (since <i>B</i>(<i>y</i><sub><i>j<sub>v</sub></i></sub>) = 0) and $`B'(y_{j_w}) / A(y_{j_w})`$ for <i>v</i> = <i>w</i>. Multiplying by $`A(y_{j_v}) / B'(y_{j_v})`$ establishes $`(C_{\mathcal{R}, \mathcal{J}})^{-1}_{v, u} = \frac{A(y_{j_v}) B(x_{r_u})}{B'(y_{j_v}) A'(x_{r_u}) (x_{r_u} \oplus y_{j_v})}`$, and left-multiplying by <i>D<sub>C</sub></i><sup>−1</sup> and right-multiplying by <i>D<sub>R</sub></i><sup>−1</sup> yields $`\alpha_v \beta_u / (x_{r_u} \oplus y_{j_v})`$.
2. For any surviving data point <i>y<sub>s</sub></i> (<i>s</i> ∈ 𝒮, disjoint from all <i>x</i><sub><i>r<sub>u</sub></i></sub> and <i>y</i><sub><i>j<sub>v</sub></i></sub>), the (<i>v</i>, <i>s</i>) entry of <i>M</i> is

```math
M_{v, s} = \sum_{u=0}^{e-1} \frac{\alpha_v \, \beta_u}{x_{r_u} \oplus y_{j_v}} \cdot \frac{x_{r_u} (x_0 \oplus y_s)}{x_0 (x_{r_u} \oplus y_s)} = \alpha_v (x_0 \oplus y_s) \sum_{u=0}^{e-1} \frac{B(x_{r_u})}{A'(x_{r_u})(x_{r_u} \oplus y_{j_v})(x_{r_u} \oplus y_s)}.
```

   Applying partial-fraction expansion to the strictly proper rational function $`g_{v, s}(z) := \frac{B(z)}{A(z)(z \oplus y_{j_v})(z \oplus y_s)}`$ (which has simple poles at {<i>x<sub>r<sub>u</sub></sub></i>} and at <i>y<sub>s</sub></i>, while <i>y</i><sub><i>j<sub>v</sub></i></sub> is removable) and noting that the sum of residues of a rational function of degree −2 vanishes identically in every field gives

```math
\sum_{u=0}^{e-1} \frac{B(x_{r_u})}{A'(x_{r_u})(x_{r_u} \oplus y_{j_v})(x_{r_u} \oplus y_s)} = \frac{B(y_s)}{A(y_s)(y_s \oplus y_{j_v})}.
```

   Substituting this identity yields $`M_{v, s} = \alpha_v (x_0 \oplus y_s) \frac{B(y_s)}{A(y_s)(y_{j_v} \oplus y_s)} = \frac{\alpha_v \gamma_s}{y_{j_v} \oplus y_s}`$. ■

*(Note: When <i>e</i> small erasures instead satisfy a Vandermonde system <i>V<sub>k,j</sub></i> = <i>x<sub>j</sub><sup>k</sup></i>—as in dual-Lagrange post-solves over polynomial evaluation domains—the rows of <i>V</i><sup>−1</sup> are the coefficients of the <i>e</i> Lagrange basis polynomials $`L_j(X) = \prod_{m \neq j}(X \oplus x_m) / \prod_{m \neq j}(x_j \oplus x_m)`$. Forming the shared monic product $`P(X) = \prod_{m=0}^{e-1}(X \oplus x_m)`$ once in <i>O</i>(<i>e</i><sup>2</sup>) and extracting each numerator $`P(X)/(X \oplus x_j)`$ via <i>O</i>(<i>e</i>) synthetic division builds <i>V</i><sup>−1</sup> in <i>O</i>(<i>e</i><sup>2</sup>) scalar operations, while tiny fixed-<i>e</i> paths may expand each <i>L<sub>j</sub></i> directly.)*

Breaking past the <i>O</i>(<i>K R</i>) wall requires evaluating and interpolating polynomials of degree &lt; <i>K</i> in **<i>O</i>(<i>N</i>(1 + log min(<i>K</i>, <i>R</i>)))** payload operations via additive FFTs over binary finite fields.

---

## 2. Binary Finite Fields & Artin–Schreier Towers

Computer memory is organized in bits and bytes, so erasure codes work over **characteristic-2** finite fields GF(2<sup><i>b</i></sup>). In characteristic 2:

- Addition and subtraction coincide and equal bitwise XOR: <i>a</i> + <i>b</i> = <i>a</i> − <i>b</i> = <i>a</i> ⊕ <i>b</i>, and <i>a</i> ⊕ <i>a</i> = 0.
- The **Freshman's Dream** holds identically: (<i>a</i> ⊕ <i>b</i>)<sup>2<sup><i>k</i></sup></sup> = <i>a</i><sup>2<sup><i>k</i></sup></sup> ⊕ <i>b</i><sup>2<sup><i>k</i></sup></sup> for every integer <i>k</i> ≥ 0.
- The **Frobenius map** <i>φ<sub>k</sub></i>(<i>x</i>) := <i>x</i><sup>2<sup><i>k</i></sup></sup> is therefore a field automorphism (both GF(2)-linear and multiplicative).

### 2.1 Base Field $`\mathbb{F}_{2^8}`$ (`0x11B`)

Cheetah constructs all larger fields atop the standard 8-bit finite field (the AES polynomial):

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x + 1) \qquad (\text{hex } \mathtt{0x11B}).
```

Each element <i>a</i> ∈ GF(2⁸) is one byte $`\sum_{i=0}^{7} a_i x^i \leftrightarrow \sum_{i=0}^{7} a_i 2^i`$. Two algebraic structures inside GF(2⁸) recur throughout Cheetah:

**1. Absolute Trace:** The trace map $`\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2} : \mathbb{F}_{2^8} \to \mathbb{F}_2`$ is defined by:

```math
\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(a) := \sum_{r=0}^{7} a^{2^r} = a + a^2 + a^4 + a^8 + a^{16} + a^{32} + a^{64} + a^{128} \in \{0, 1\}.
```

Because Tr(<i>a</i>)<sup>2</sup> + Tr(<i>a</i>) = <i>a</i><sup>256</sup> + <i>a</i> = 0, the trace always lands in GF(2) = {0, 1}, is GF(2)-linear (Tr(<i>a</i> ⊕ <i>b</i>) = Tr(<i>a</i>) ⊕ Tr(<i>b</i>)), and partitions GF(2⁸) into two halves of 128 elements each:

- <i>H</i><sub>0</sub> := {<i>z</i> ∈ GF(2⁸) : Tr(<i>z</i>) = 0} (a 7-dimensional GF(2)-subspace equal to the Artin–Schreier image {<i>x</i><sup>2</sup> + <i>x</i> : <i>x</i> ∈ GF(2⁸)}).
- <i>H</i><sub>1</sub> := {<i>z</i> ∈ GF(2⁸) : Tr(<i>z</i>) = 1} = <i>α</i> ⊕ <i>H</i><sub>0</sub> for any trace-1 element <i>α</i>.

The smallest nonzero trace-1 element in `0x11B` is <i>α</i> = <i>x</i><sup>5</sup> = `0x20`.

**2. Quadratic Subfield GF(4) ⊂ GF(2⁸):** Since 2 ∣ 8, GF(2⁸) contains a unique 4-element subfield satisfying <i>z</i><sup>4</sup> = <i>z</i> (equivalently <i>z</i><sup>2</sup> + <i>z</i> + 1 = 0 for its two non-prime elements):

```math
\mathbb{F}_4 = \{0,\; 1,\; \zeta_4,\; \zeta_4^2\} = \{\mathtt{0x00},\; \mathtt{0x01},\; \mathtt{0xBC},\; \mathtt{0xBD}\}, \qquad \zeta_4^2 + \zeta_4 + 1 = 0,\quad \zeta_4^3 = 1.
```

### 2.2 Quadratic Artin–Schreier Tower $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)`$

For <i>N</i> &gt; 256 shards, 8-bit symbols no longer provide enough distinct evaluation points (|GF(2⁸)| = 256). Rather than defining GF(2¹⁶) via an unstructured degree-16 irreducible polynomial over GF(2), Cheetah builds GF(2¹⁶) as a **degree-2 Artin–Schreier extension** ([Artin &amp; Schreier, 1927](#ref-as1927)) over GF(2⁸):

```math
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u] / (u^2 + u + \alpha), \qquad \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = 1 \quad (\text{canonical } \alpha = \mathtt{0x20}).
```

**Proof of Irreducibility:** Suppose <i>u</i><sup>2</sup> + <i>u</i> + <i>α</i> = 0 had a root <i>r</i> ∈ GF(2⁸). Applying the GF(2)-linear trace gives:

```math
\mathrm{Tr}(r^2 + r) + \mathrm{Tr}(\alpha) = 0 \implies \mathrm{Tr}(r^2) + \mathrm{Tr}(r) + 1 = 0.
```

Because Tr(<i>r</i><sup>2</sup>) = Tr(<i>r</i>) in GF(2⁸) (raising each term <i>r</i><sup>2<sup><i>i</i></sup></sup> to the square cyclically permutes the same 8 powers), Tr(<i>r</i><sup>2</sup> + <i>r</i>) = 0, yielding 1 = 0. Thus <i>u</i><sup>2</sup> + <i>u</i> + <i>α</i> is irreducible for **all 128** trace-1 elements <i>α</i> ∈ <i>H</i><sub>1</sub>. ■

Every element <i>a</i> ∈ GF(2¹⁶) has the unique two-byte tower representation:

```math
a = a_0 + a_1 u \qquad (a_0, a_1 \in \mathbb{F}_{2^8}).
```

```mermaid
flowchart BT
    F2["GF(2) = {0, 1}  (bits / XOR)"]
    F4["GF(4) = {0, 1, 0xBC, 0xBD}  (z^2 + z + 1 = 0)"]
    F8["GF(2^8) = GF(2)[x] / (x^8 + x^4 + x^3 + x + 1)  (0x11B, 1 byte)"]
    F16["GF(2^16) = GF(2^8)[u] / (u^2 + u + alpha),  alpha = 0x20, Tr(alpha) = 1  (2 bytes: a0 + a1*u)"]
    F32["GF(2^32) = GF(2^16)[v] / (v^2 + v + beta),  beta = 0x2000 = alpha*u  (4 bytes: a0 + a1*u + a2*v + a3*uv)"]
    F2 -->|"deg 2"| F4
    F4 -->|"deg 4"| F8
    F8 -->|"deg-2 Artin-Schreier; phi_8(u) = u + 1 (1 XOR)"| F16
    F16 -->|"deg-2 Artin-Schreier; phi_16(v) = v + 1 (2 XORs)"| F32
```

This Artin–Schreier form yields four exact algebraic shortcuts:

**1. 1-XOR Frobenius Automorphism <i>φ</i><sub>8</sub>(<i>a</i>) := <i>a</i><sup>2<sup>8</sup></sup>:** Repeatedly squaring <i>u</i><sup>2</sup> = <i>u</i> + <i>α</i> yields <i>u</i><sup>4</sup> = <i>u</i> + <i>α</i> + <i>α</i><sup>2</sup> and, by induction:

```math
u^{2^8} = u + \sum_{r=0}^{7} \alpha^{2^r} = u + \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = u + 1.
```

Because <i>φ</i><sub>8</sub> fixes every element of GF(2⁸), conjugating **any** 16-bit element costs **one XOR**:

```math
\phi_8(a_0 + a_1 u) = a_0 + a_1(u + 1) = (a_0 \oplus a_1) + a_1 u.
```

**2. Relative Trace, Norm, Squaring, and Multiplicative Inverse (<i>a</i> ≠ 0):**

```math
\mathrm{Tr}_{16/8}(a) = a \oplus \phi_8(a) = a_1 \in \mathbb{F}_{2^8},
```

```math
N_{16/8}(a) = a \cdot \phi_8(a) = a_0(a_0 \oplus a_1) \oplus \alpha \, a_1^2 \in \mathbb{F}_{2^8},
```

```math
a^2 = (a_0^2 \oplus \alpha \, a_1^2) + a_1^2 u, \qquad a^{-1} = \frac{\phi_8(a)}{N_{16/8}(a)} = \left((a_0 \oplus a_1) N^{-1}\right) + \left(a_1 N^{-1}\right) u \quad (a \neq 0).
```

Since <i>a</i> ≠ 0 implies <i>N</i><sub>16/8</sub>(<i>a</i>) ≠ 0, inverting a 16-bit element reduces to inverting a single 8-bit norm in GF(2⁸).

**3. Pre-Folded 3-Multiply Karatsuba Constant Multiplication:** Expanding (<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i>)(<i>w</i><sub>0</sub> + <i>w</i><sub>1</sub> <i>u</i>) mod (<i>u</i><sup>2</sup> + <i>u</i> + <i>α</i>) gives:

```math
r_0 = a_0 w_0 \oplus \alpha a_1 w_1, \qquad r_1 = a_0 w_1 \oplus a_1 w_0 \oplus a_1 w_1.
```

For any **constant** multiplier <i>w</i> = <i>w</i><sub>0</sub> + <i>w</i><sub>1</sub> <i>u</i>, precompute three GF(2⁸) constants:

```math
K_0 := w_0, \qquad K_1 := \alpha \cdot w_1, \qquad K_2 := w_0 \oplus w_1.
```

Then for any input <i>a</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i>:

```math
p_0 = a_0 K_0, \qquad p_1 = a_1 K_1, \qquad p_2 = (a_0 \oplus a_1) K_2,
```

```math
r_0 = p_0 \oplus p_1, \qquad r_1 = p_0 \oplus p_2.
```

*Verification:* <i>r</i><sub>0</sub> = <i>a</i><sub>0</sub> <i>w</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>(<i>α</i> <i>w</i><sub>1</sub>) matches directly, and <i>r</i><sub>1</sub> = <i>a</i><sub>0</sub> <i>w</i><sub>0</sub> ⊕ (<i>a</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub>)(<i>w</i><sub>0</sub> ⊕ <i>w</i><sub>1</sub>) = <i>a</i><sub>0</sub> <i>w</i><sub>1</sub> ⊕ <i>a</i><sub>1</sub> <i>w</i><sub>0</sub> ⊕ <i>a</i><sub>1</sub> <i>w</i><sub>1</sub>. ■

Every general 16-bit constant product thus costs **3 GF(2⁸) multiplies + 3 XORs** (and whenever <i>w</i><sub>1</sub> = 0, i.e., a **subfield scalar** <i>w</i> ∈ GF(2⁸) ∖ {0, 1}, the product decouples into (<i>a</i><sub>0</sub> <i>K</i><sub>0</sub>, <i>a</i><sub>1</sub> <i>K</i><sub>0</sub>)—just **2 GF(2⁸) multiplies and 0 overhead XORs**, i.e., 1.0 multiply per byte!). Because Tr(<i>α</i>) = 1 implies <i>α</i> ∉ {0, 1}, the conditions <i>w</i><sub>1</sub> = 1 and <i>K</i><sub>1</sub> = <i>α</i> <i>w</i><sub>1</sub> = 1 are mutually exclusive, partitioning all 65,536 elements of GF(2¹⁶) into **15 exact sparse-constant classes** (tabulated in [code_details.md §2](code_details.md#twiddle-classes)).

<a id="sec-2-3"></a>
### 2.3 Degree-4 Iterated Quadratic Tower $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta)`$

To scale past <i>N</i> = 65,536 shards up to <i>N</i> = 16,777,216 (2<sup>24</sup>), Cheetah stacks a second Artin–Schreier extension atop GF(2¹⁶):

```math
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v] / (v^2 + v + \beta), \qquad \mathrm{Tr}_{\mathbb{F}_{2^{16}}/\mathbb{F}_2}(\beta) = \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\mathrm{Tr}_{16/8}(\beta)) = 1.
```

Applying the GF(2⁸)-Frobenius <i>φ</i><sub>8</sub>(<i>x</i>) = <i>x</i><sup>2<sup>8</sup></sup> to <i>v</i><sup>2</sup> = <i>v</i> + <i>β</i> yields <i>φ</i><sub>8</sub>(<i>v</i>) = <i>v</i> + <i>δ</i>(<i>β</i>), where $`\delta(\beta) := \sum_{r=0}^{7} \beta^{2^r}`$. To make <i>φ</i><sub>8</sub> maximally sparse, Cheetah selects <i>β</i> = <i>b</i><sub>0</sub> + <i>α u</i> such that <i>δ</i>(<i>β</i>) = <i>u</i>. Expanding <i>δ</i>(<i>α u</i>) using $`u^{2^r} = u + \sum_{i=0}^{r-1} \alpha^{2^i}`$ gives:

```math
\delta(\alpha u) = \sum_{r=0}^{7} \alpha^{2^r}\!\left(u + \sum_{i=0}^{r-1} \alpha^{2^i}\right) = \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha)\, u + \sum_{0 \le i \lt r \le 7} \alpha^{2^i + 2^r}.
```

The second term is the elementary symmetric polynomial $`e_2(\alpha, \alpha^2, \dots, \alpha^{128}) \in \mathbb{F}_2`$. For canonical <i>α</i> = `0x20`, this symmetric sum equals `0` identically, so **`b_0 = 0x00`** yields the purely imaginary canonical generator:

```math
\beta = \alpha u = \mathtt{0x2000}, \qquad \delta(\beta) = u \quad (\mathtt{0x0100}).
```

Under any tower pair satisfying <i>δ</i>(<i>β</i>) = <i>u</i> (verified for canonical `0x20, 0x2000`), the Frobenius automorphisms act explicitly as:

```math
\phi_8(v) = v + u, \qquad \phi_{16}(v) = \phi_8^2(v) = (v + u) + (u + 1) = v + 1, \qquad \phi_8^4(x) = x.
```

Writing any 4-byte element of the **32-dimensional ambient field** GF(2³²) as <i>x</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> + <i>a</i><sub>3</sub> <i>u v</i> (<i>a<sub>i</sub></i> ∈ GF(2⁸)) and noting <i>φ</i><sub>8</sub>(<i>uv</i>) = (<i>u</i> + 1)(<i>v</i> + <i>u</i>) = <i>uv</i> + <i>v</i> + <i>α</i>:

```math
\phi_8(a_0, a_1, a_2, a_3) = (a_0 \oplus a_1 \oplus \alpha a_3,\; a_1 \oplus a_2,\; a_2 \oplus a_3,\; a_3),
```

```math
\phi_{16}(a_0, a_1, a_2, a_3) = (a_0 \oplus a_2,\; a_1 \oplus a_3,\; a_2,\; a_3).
```

Restricting evaluation points to the **24-dimensional evaluation subspace** <i>W</i><sub>24</sub> := {<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> : <i>a<sub>i</sub></i> ∈ GF(2⁸)} ⊂ GF(2³²) (where <i>a</i><sub>3</sub> = 0; data symbols themselves remain arbitrary elements of the full 32-bit field GF(2³²)), both <i>φ</i><sub>8</sub> and <i>φ</i><sub>16</sub> cost **zero multiplications**:

```math
\phi_8(a_0 + a_1 u + a_2 v) = (a_0 \oplus a_1) + (a_1 \oplus a_2) u + a_2 v, \qquad \phi_{16}(x) \oplus x = a_2 \in \mathbb{F}_{2^8}.
```

<a id="prop-toom25"></a>
#### Tower-Native 5-Const-Mul 7-Point Toom-2.5 Multiplication in GF(2<sup>32</sup>)

A single isolated product in the iterated quadratic tower $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)[v]/(v^2 + v + \beta)`$ costs 9 base-field GF(2⁸) multiplications via nested 3 × 3 Karatsuba (versus 16 for full 4 × 4 schoolbook, or 12 for hybrid Karatsuba-over-schoolbook). When computing multi-output linear combinations $`Y_r = \bigoplus_{j} w_{r, j} \, X_j`$ across <i>k</i><sub>out</sub> outputs simultaneously, the canonical tower (<i>α</i>, <i>β</i>) = (<code>0x20</code>, <code>0x2000</code>) admits an evaluation–interpolation factorization over GF(2⁸) that reduces the per-output bilinear inner-product cost from **9 to 7** GF(2⁸) multiplications while keeping forward evaluation to just **5 constant GF(2⁸) multiplies** per input vector.

**Proposition 2.1 (Tower-Native 7-Point Toom-2.5 Isomorphism in GF(2³²)):** *Over the canonical tower with <i>α</i> = <code>0x20</code>, <i>α</i><sup>−1</sup> = <code>0x3A</code>, $`\gamma := \sqrt{\alpha} = \mathtt{0xC5}`$ (<i>γ</i><sup>2</sup> = <code>0x20</code>), $`\zeta := \mathtt{0xBC} \in \mathbb{F}_4 \setminus \{0, 1\}`$ (<i>ζ</i><sup>2</sup> = <code>0xBD</code> = <i>ζ</i> ⊕ 1), and <i>β</i> = <i>α</i> <i>u</i>, define the quadratic substitution polynomial $`U(t) := \alpha^{-1}(t^2 + t) = \mathtt{0x3A}(t^2 + t) \in \mathbb{F}_{2^8}[t]`$. Then:*

1. **Univariate Polynomial Embedding:** *Because <i>v</i><sup>2</sup> + <i>v</i> = <i>α</i> <i>u</i> implies $`u = \alpha^{-1}(v^2 + v) = U(v)`$, substituting <i>t</i> = <i>v</i> induces the ring isomorphism*

```math
\mathbb{F}_{2^{32}} \;\cong\; \mathbb{F}_{2^8}[t] / \big(U(t)^2 + U(t) + \mathtt{0x20}\big), \qquad a = a_0 + a_1 u + a_2 v + a_3 u v \;\longmapsto\; P_a(t) := a_0 + a_1 U(t) + t\big(a_2 + a_3 U(t)\big),
```

   *where deg <i>P<sub>a</sub></i> ≤ 3 and $`\deg(P_a P_b) \le 6`$ is uniquely determined by seven evaluations over GF(2⁸) ∪ {∞}.*

2. **5-Const-Mul 7-Point Forward Evaluation:** *Evaluating <i>P<sub>a</sub></i>(<i>t</i>) at the seven points $`t \in \{0,\; 1,\; \infty,\; \mathtt{0xBC},\; \mathtt{0xBD},\; \mathtt{0xC5},\; \mathtt{0xC4}\}`$ uses exact values $`U(t) \in \{0,\; 0,\; \infty,\; \mathtt{0x3A},\; \mathtt{0x3A},\; \mathtt{0xD5},\; \mathtt{0xD5}\}`$—specifically:*
   - *At <i>t</i> ∈ {0, 1}: <i>t</i><sup>2</sup> + <i>t</i> = 0 ⇒ <i>U</i>(<i>t</i>) = 0, giving <i>e</i><sub>0</sub> = <i>a</i><sub>0</sub> and <i>e</i><sub>1</sub> = <i>a</i><sub>0</sub> ⊕ <i>a</i><sub>2</sub> (`0` multiplies).*
   - *At <i>t</i> = ∞: the leading <i>t</i><sup>3</sup> coefficient is $`\mathtt{0x3A}\, a_3`$; rescaling by $`\alpha = \mathtt{0x3A}^{-1}`$ gives <i>e</i><sub>2</sub> = <i>a</i><sub>3</sub> (`0` multiplies, absorbing $`\mathtt{0x3A}^2 = \mathtt{0x33}`$ into the reconstruction column of <i>p</i><sub>2</sub>).*
   - *At $`t \in \{\zeta, \zeta \oplus 1\} = \{\mathtt{0xBC}, \mathtt{0xBD}\}`$: <i>t</i><sup>2</sup> + <i>t</i> = 1 ⇒ <i>U</i>(<i>t</i>) = <code>0x3A</code>. Setting $`m_1 := \mathtt{0x3A}\, a_1`$, $`m_3 := \mathtt{0x3A}\, a_3`$, and <i>b<sub>z</sub></i> := <i>a</i><sub>2</sub> ⊕ <i>m</i><sub>3</sub> gives $`e_3 = a_0 \oplus m_1 \oplus \mathtt{0xBC}\, b_z`$ and <i>e</i><sub>4</sub> = <i>e</i><sub>3</sub> ⊕ <i>b<sub>z</sub></i> (`3` multiplies).*
   - *At $`t \in \{\gamma, \gamma \oplus 1\} = \{\mathtt{0xC5}, \mathtt{0xC4}\}`$: <i>t</i><sup>2</sup> + <i>t</i> = <code>0x20</code> ⊕ <code>0xC5</code> = <code>0xE5</code>, so $`U(\mathtt{0xC5}) = U(\mathtt{0xC4}) = \mathtt{0x3A} \cdot \mathtt{0xE5} = 1 \oplus \mathtt{0xC5}\cdot\mathtt{0x3A} = \mathtt{0xD5}`$ and $`\mathtt{0xC5} \cdot U(\mathtt{0xC5}) = \mathtt{0xC5}\cdot\mathtt{0xD5} = 1 \oplus \mathtt{0xC5} = \mathtt{0xC4}`$. Reusing <i>m</i><sub>1</sub> and <i>m</i><sub>3</sub> yields $`e_5 = a_0 \oplus a_1 \oplus a_3 \oplus \mathtt{0xC5}(m_1 \oplus a_2 \oplus a_3)`$ and $`e_6 = e_5 \oplus a_2 \oplus a_3 \oplus \mathtt{0xC5}\, m_3`$ (`2` additional multiplies).*

   *Thus the entire 7-point transform uses **5 constant GF(2⁸) multiplications** over just three constants $`\{\mathtt{0x3A}, \mathtt{0xBC}, \mathtt{0xC5}\}`$.*

3. **7 Pointwise Inner Products & Linear Tower Reconstruction:** *Forming the seven pointwise accumulated planes $`p_k := \bigoplus_{j} e_k(w_{r, j})\, e_k(X_j)`$ (0 ≤ <i>k</i> ≤ 6) costs **7 GF(2⁸) multiplies per source–output pair** (vs. 9 for Karatsuba). Inverting the 7 × 7 Lagrange map and reducing modulo $`U(t)^2 + U(t) + \mathtt{0x20}`$ back to the tower basis (<i>c</i><sub>0</sub>, <i>c</i><sub>1</sub>, <i>c</i><sub>2</sub>, <i>c</i><sub>3</sub>) collapses into one fixed 4 × 7 linear map <i>M</i><sub>rec</sub> applied once per output strip; writing <i>p</i><sub>01</sub> := <i>p</i><sub>0</sub> ⊕ <i>p</i><sub>1</sub>, <i>p</i><sub>34</sub> := <i>p</i><sub>3</sub> ⊕ <i>p</i><sub>4</sub>, and <i>p</i><sub>56</sub> := <i>p</i><sub>5</sub> ⊕ <i>p</i><sub>6</sub>:*

```math
\begin{aligned}
c_0 &= \mathtt{0x80}\, p_0 \oplus \mathtt{0xF3}\, p_2 \oplus \mathtt{0xBC}\, p_3 \oplus p_4 \oplus \mathtt{0x40}\, p_5 \oplus \mathtt{0x7C}\, p_6, \\
c_1 &= \mathtt{0xC5}\, p_0 \oplus \mathtt{0x7D}\, p_2 \oplus \mathtt{0x61}\, p_3 \oplus \mathtt{0x63}\, p_4 \oplus \mathtt{0x76}\, p_5 \oplus \mathtt{0xB1}\, p_6, \\
c_2 &= \mathtt{0x80}\, p_{01} \oplus \mathtt{0xBD}\, p_{34} \oplus \mathtt{0x3C}\, p_{56}, \\
c_3 &= \mathtt{0xC5}\, p_{01} \oplus \mathtt{0x02}\, p_{34} \oplus \mathtt{0xC7}\, p_{56}.
\end{aligned}
```

*Proof.* Because the seven evaluation nodes in GF(2⁸) ∪ {∞} are pairwise distinct, Lagrange interpolation recovers <i>P<sub>a</sub></i>(<i>t</i>) <i>P<sub>b</sub></i>(<i>t</i>) uniquely from (<i>p</i><sub>0</sub>, …, <i>p</i><sub>6</sub>). Verification of <i>U</i>(<code>0xC5</code>) = <code>0xD5</code> and <code>0xC5</code> · <code>0xD5</code> = 1 ⊕ <code>0xC5</code> follows directly from $`\mathtt{0xC5}^2 = \mathtt{0x20} = \alpha`$ and $`\alpha^{-1}\alpha = 1`$:

```math
U(\mathtt{0xC5}) = \alpha^{-1}(\gamma^2 \oplus \gamma) = 1 \oplus \alpha^{-1}\gamma = \mathtt{0xD5}, \qquad \gamma\, U(\mathtt{0xC5}) = \gamma \oplus \alpha^{-1}\gamma^2 = \gamma \oplus 1 = \mathtt{0xC4},
```

so $`P_a(\gamma) = a_0 \oplus a_1(1 \oplus \alpha^{-1}\gamma) \oplus \gamma a_2 \oplus (\gamma \oplus 1) a_3 = e_5`$ and $`P_a(\gamma \oplus 1) \oplus P_a(\gamma) = a_2 \oplus U(\gamma)\, a_3 = a_2 \oplus a_3 \oplus \gamma(\alpha^{-1} a_3)`$, confirming <i>e</i><sub>6</sub>. Finally, since $`t \mapsto t \oplus 1`$ leaves <i>U</i>(<i>t</i>) invariant while shifting <i>P</i>(<i>t</i>) by <i>a</i><sub>2</sub> + <i>a</i><sub>3</sub> <i>U</i>(<i>t</i>), the odd-part sums (<i>p</i><sub>01</sub>, <i>p</i><sub>34</sub>, <i>p</i><sub>56</sub>) isolate (<i>c</i><sub>2</sub>, <i>c</i><sub>3</sub>) directly via the bottom two rows of <i>M</i><sub>rec</sub> (3 + 3 constant multiplies), while $`p_0, p_2, p_3, p_4, p_5, p_6`$ recover (<i>c</i><sub>0</sub>, <i>c</i><sub>1</sub>) modulo $`U(t)^2 + U(t) + \mathtt{0x20}`$ (5 + 6 constant multiplies plus identity <i>p</i><sub>4</sub>)—giving **17 constant-multiply terms total** across all four rows (<i>c</i><sub>0</sub>, <i>c</i><sub>1</sub>, <i>c</i><sub>2</sub>, <i>c</i><sub>3</sub>), amortized once across all accumulated sources. ■

*(Because Proposition 2.1 specializes to canonical (<i>α</i>, <i>β</i>) = (<code>0x20</code>, <code>0x2000</code>), implementations guard entry against custom tower parameters before routing multi-output barycentric sums into Toom-2.5; see [code_details.md §3.2 & §3.4](code_details.md#32-512-bit-avx-512gfni-native-leaves).)*

---

## 3. Additive FFTs & the Lin–Chung–Han (LCH) Novel Basis

### 3.1 Why Classical Multiplicative FFTs Break in Binary Fields

A classical Cooley–Tukey radix-2 FFT evaluates a polynomial on a multiplicative subgroup of size 2<sup><i>n</i></sup>, requiring 2<sup><i>n</i></sup> to divide the multiplicative group order |GF(2<sup><i>b</i></sup>)<sup>×</sup>|. In any binary field, however, the multiplicative group has **odd** order:

```math
\lvert\mathbb{F}_{2^8}^*\rvert = 2^8 - 1 = 255 = 3 \cdot 5 \cdot 17, \qquad \lvert\mathbb{F}_{2^{16}}^*\rvert = 2^{16} - 1 = 65{,}535 = 3 \cdot 5 \cdot 17 \cdot 257.
```

There is **no** power-of-two multiplicative subgroup of size ≥ 2.

By contrast, the **additive** group (GF(2<sup><i>b</i></sup>), ⊕) is a <i>b</i>-dimensional vector space over GF(2) of size 2<sup><i>b</i></sup>. Every <i>j</i>-dimensional GF(2)-subspace <i>V<sub>j</sub></i> ⊂ GF(2<sup><i>b</i></sup>) has exact power-of-two size |<i>V<sub>j</sub></i>| = 2<sup><i>j</i></sup>. Building divide-and-conquer FFTs over nested additive subspaces <i>V</i><sub>0</sub> ⊂ <i>V</i><sub>1</sub> ⊂ … ⊂ <i>V<sub>b</sub></i> was pioneered by [Cantor (1989)](#ref-cantor1989) and [Gao & Mateer (2010)](#ref-gm2010), and brought to its modern Reed–Solomon form by [Lin, Chung, & Han (2014)](#ref-lch2014) and [Lin, Al-Naffouri, Han, & Chung (2016)](#ref-lch2016).

### 3.2 Subspace Vanishing Polynomials, Byte Cantor Chains & the LCH Novel Basis

Fix an ordered GF(2)-independent tuple (<i>v</i><sub>0</sub>, <i>v</i><sub>1</sub>, …, <i>v</i><sub><i>D</i>−1</sub>) spanning a <i>D</i>-dimensional subspace <i>V<sub>D</sub></i> ⊆ GF(2<sup><i>b</i></sup>) (with <i>D</i> = <i>b</i> for <i>b</i> ∈ {8, 16} and <i>D</i> = 24 for <i>W</i><sub>24</sub> ⊂ GF(2³²)) and an optional affine shift <i>γ</i> ∈ GF(2<sup><i>b</i></sup>). Define the nested subspaces, linear indexing map <i>v</i>(·), and shifted evaluation points:

```math
V_0 = \{0\}, \qquad V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1}) \quad (\lvert V_j \rvert = 2^j),
```

```math
v(i) := \bigoplus_{j=0}^{D-1} i_j v_j, \qquad \omega_i := \gamma \oplus v(i) \qquad \text{for } i = \sum_{j=0}^{D-1} i_j 2^j \in [0, 2^D).
```

Observe that for any two indices <i>i</i>, <i>e</i> ∈ [0, 2<sup><i>D</i></sup>), the shift <i>γ</i> cancels identically in pairwise differences:

```math
\omega_i \oplus \omega_e = v(i) \oplus v(e) = v(i \mathbin{\mathrm{xor}} e).
```

For each <i>j</i> ∈ {0, …, <i>D</i>}, define the **monic subspace vanishing polynomial**:

```math
s_j(x) := \prod_{z \in V_j} (x - z), \qquad \deg s_j = 2^j.
```

Because <i>V<sub>j</sub></i> is a GF(2)-subspace, <i>s<sub>j</sub></i>(<i>x</i>) is **GF(2)-linear** (<i>s<sub>j</sub></i>(<i>x</i> ⊕ <i>y</i>) = <i>s<sub>j</sub></i>(<i>x</i>) ⊕ <i>s<sub>j</sub></i>(<i>y</i>)) and obeys the exact quadratic recurrence:

```math
s_0(x) = x, \qquad \rho_j := s_j(v_j) \neq 0, \qquad s_{j+1}(x) = s_j(x)\left(s_j(x) + \rho_j\right).
```

*Proof:* <i>V</i><sub><i>j</i>+1</sub> = <i>V<sub>j</sub></i> ⊔ (<i>v<sub>j</sub></i> ⊕ <i>V<sub>j</sub></i>). For <i>z</i> ∈ <i>V<sub>j</sub></i>, <i>s<sub>j</sub></i>(<i>z</i>) = 0; for <i>z</i> ∈ <i>v<sub>j</sub></i> ⊕ <i>V<sub>j</sub></i>, <i>s<sub>j</sub></i>(<i>z</i>) = <i>s<sub>j</sub></i>(<i>v<sub>j</sub></i>) = <i>ρ<sub>j</sub></i>. Hence <i>s<sub>j</sub></i>(<i>x</i>)(<i>s<sub>j</sub></i>(<i>x</i>) + <i>ρ<sub>j</sub></i>) is monic of degree 2<sup><i>j</i>+1</sup> and vanishes on all of <i>V</i><sub><i>j</i>+1</sub>, so it equals <i>s</i><sub><i>j</i>+1</sub>(<i>x</i>) identically. ■

Differentiating <i>s</i><sub><i>j</i>+1</sub>(<i>x</i>) = <i>s<sub>j</sub></i>(<i>x</i>)<sup>2</sup> + <i>ρ<sub>j</sub></i> <i>s<sub>j</sub></i>(<i>x</i>) in characteristic 2 (where the derivative of any square vanishes) gives a **constant** formal derivative:

```math
\kappa_j := s_j'(x) = \prod_{k=0}^{j-1} \rho_k \in \mathbb{F}_{2^b}^* \qquad (\kappa_0 = 1,\;\; \kappa_{j+1} = \rho_j \kappa_j).
```

**Byte Cantor Chain vs. Unit-Normalized Tower Bases:** A **Cantor basis** ([Cantor, 1989](#ref-cantor1989)) fixes <i>e</i><sub>0</sub> = 1 and solves the Artin–Schreier chain:

```math
e_k^2 + e_k = e_{k-1} \qquad (k = 1, \dots, 7).
```

By induction, <i>s<sub>j</sub></i>(<i>x</i>) = <i>s</i><sub><i>j</i>−1</sub>(<i>x</i>)<sup>2</sup> + <i>s</i><sub><i>j</i>−1</sub>(<i>x</i>) and **<i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1** for every stage <i>j</i> ∈ [0, 7]. In GF(2⁸) (`0x11B`), the canonical 8-bit Cantor basis is:

```math
\mathrm{cb}_8 = [\,\mathtt{0x01},\; \mathtt{0xBC},\; \mathtt{0x5C},\; \mathtt{0x0C},\; \mathtt{0xAE},\; \mathtt{0x5A},\; \mathtt{0x0E},\; \mathtt{0x84}\,],
```

with <i>e</i><sub>0</sub> = 1, <i>e</i><sub>1</sub> = <i>ζ</i><sub>4</sub> = `0xBC` ∈ GF(4), span(<i>e</i><sub>0</sub>, …, <i>e</i><sub>6</sub>) = <i>H</i><sub>0</sub>, and Tr(<i>e</i><sub>7</sub>) = Tr(`0x84`) = 1.

> **Important distinction at tower seams:** In Section 4, Cheetah builds its 16-bit and 24-bit evaluation bases by concatenating tower multiples (<i>e<sub>j</sub></i>, <i>u e<sub>j</sub></i>, <i>v e<sub>j</sub></i>). This concatenated basis **breaks the Artin–Schreier chain at the first seam**: <i>v</i><sub>8</sub> = <i>u</i> satisfies <i>v</i><sub>8</sub><sup>2</sup> + <i>v</i><sub>8</sub> = <i>α</i> = `0x20` ≠ `0x84` = <i>v</i><sub>7</sub>. Nevertheless, as proved in Sections 4.1 and 4.3 via the composition identities <i>s</i><sub>8+<i>r</i></sub> = <i>s<sub>r</sub></i> ∘ <i>s</i><sub>8</sub> and <i>s</i><sub>16+<i>r</i></sub> = <i>s<sub>r</sub></i> ∘ <i>s</i><sub>16</sub>, **every stage still satisfies the unit-normalized property <i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1** and adjacent GF(4) pairing!

**The LCH Novel Polynomial Basis ([Lin–Chung–Han, 2014](#ref-lch2014)):** Define the normalized subspace polynomials $`\bar{s}_j(x) := s_j(x) / \rho_j`$ (so $`\bar{s}_j(v_j) = 1`$, and <i>s̄<sub>j</sub></i> = <i>s<sub>j</sub></i> whenever <i>ρ<sub>j</sub></i> = 1). For every integer $`k = \sum_{j=0}^{D-1} k_j 2^j \in [0, 2^D)`$, the <i>k</i>-th **novel basis polynomial** is:

```math
\bar{X}_k(x) := \prod_{j : k_j = 1} \bar{s}_j(x), \qquad \deg \bar{X}_k = k.
```

Because $`\{\bar{X}_k\}_{k=0}^{2^D - 1}`$ contains exactly one polynomial of each degree 0, …, 2<sup><i>D</i></sup> − 1, it is a basis for $`\mathbb{F}_{2^b}[x]_{\lt 2^D}`$—and keeping code polynomials directly in the novel basis eliminates basis-conversion preprocessing from erasure encoding and decoding.

### 3.3 LCH Butterflies: Radix-2, Cantor Radix-4, Depth-1 $`\mathbb{F}_4`$ Radix-4, and Radix-8

Consider evaluating $`P(x) = \sum_{k=0}^{2^{j+1}-1} a_k \bar{X}_k(x)`$ on an affine coset <i>ω<sub>c</sub></i> ⊕ <i>V</i><sub><i>j</i>+1</sub>, split into two half-cosets <i>ω<sub>c</sub></i> ⊕ <i>V<sub>j</sub></i> and <i>ω<sub>c</sub></i> ⊕ <i>v<sub>j</sub></i> ⊕ <i>V<sub>j</sub></i>. Write:

```math
P(x) = P_{\text{lo}}(x) + \bar{s}_j(x) \, P_{\text{hi}}(x), \qquad \deg P_{\text{lo}}, \deg P_{\text{hi}} \lt 2^j.
```

Because <i>s̄<sub>j</sub></i> vanishes on <i>V<sub>j</sub></i> and equals 1 at <i>v<sub>j</sub></i>, it is **constant** on each half-coset. Setting $`w := M_j(c) := \bar{s}_j(\omega_c)`$:

- On <i>ω<sub>c</sub></i> ⊕ <i>V<sub>j</sub></i>: <i>s̄<sub>j</sub></i>(<i>x</i>) = <i>w</i>, so <i>P</i>(<i>x</i>) = <i>P</i><sub>lo</sub>(<i>x</i>) ⊕ <i>w</i> · <i>P</i><sub>hi</sub>(<i>x</i>).
- On <i>ω<sub>c</sub></i> ⊕ <i>v<sub>j</sub></i> ⊕ <i>V<sub>j</sub></i>: $`\bar{s}_j(x) = w \oplus 1`$, so <i>P</i>(<i>x</i>) = <i>P</i><sub>lo</sub>(<i>x</i>) ⊕ (<i>w</i> ⊕ 1) <i>P</i><sub>hi</sub>(<i>x</i>) = (<i>P</i><sub>lo</sub>(<i>x</i>) ⊕ <i>w</i> <i>P</i><sub>hi</sub>(<i>x</i>)) ⊕ <i>P</i><sub>hi</sub>(<i>x</i>).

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

**Standard Cantor Radix-4:** Fuses two consecutive stages (2<i>j</i> + 1, 2<i>j</i>) with top twiddle <i>w</i><sub>hi</sub> = <i>M</i><sub>2<i>j</i>+1</sub>(<i>c</i>) and bottom twiddles <i>w</i><sub>0</sub> = <i>M</i><sub>2<i>j</i></sub>(<i>c</i>), <i>w</i><sub>1</sub> = <i>w</i><sub>0</sub> ⊕ <i>ζ</i> (where $`\zeta = \bar{s}_{2j}(v_{2j+1}) \in \{\mathtt{0xBC}, \mathtt{0xBD}\}`$). Cost: **4 field multiplies** + 8 XORs (multiplicative depth 2), halving memory passes vs. Radix-2.

**Stage-Decoupled Depth-1 GF(4)-Endomorphism Radix-4:** Whenever $`\zeta := \bar{s}_{2j}(v_{2j+1}) \in \mathbb{F}_4 \setminus \{0, 1\}`$ and <i>ρ</i><sub>2<i>j</i></sub> = <i>ρ</i><sub>2<i>j</i>+1</sub> = 1, set <i>μ</i><sub>0</sub> := <i>s</i><sub>2<i>j</i></sub>(<i>ω<sub>c</sub></i>), <i>k</i><sub>2</sub> := <i>μ</i><sub>0</sub><sup>2</sup> + <i>μ</i><sub>0</sub>, and <i>k</i><sub>3</sub> := <i>μ</i><sub>0</sub> <i>k</i><sub>2</sub>. On the four quarter-cosets of <i>ω<sub>c</sub></i> ⊕ <i>V</i><sub>2<i>j</i>+2</sub>, <i>s</i><sub>2<i>j</i></sub>(<i>x</i>) takes the four values <i>μ</i><sub>0</sub> + <i>z</i> with <i>z</i> ∈ {0, 1, <i>ζ</i>, <i>ζ</i><sup>2</sup>} = GF(4), and <i>s</i><sub>2<i>j</i>+1</sub>(<i>x</i>) = <i>s</i><sub>2<i>j</i></sub>(<i>x</i>)<sup>2</sup> + <i>s</i><sub>2<i>j</i></sub>(<i>x</i>) = <i>k</i><sub>2</sub> + (<i>z</i><sup>2</sup> + <i>z</i>). Expanding the 4-term polynomial $`a_0 + a_1(\mu_0 + z) + a_2(k_2 + z^2 + z) + a_3(\mu_0 + z)(k_2 + z^2 + z)`$ and grouping powers of (1, <i>z</i>, <i>z</i><sup>2</sup> + <i>z</i>, <i>z</i>(<i>z</i><sup>2</sup> + <i>z</i>)) using <i>z</i><sup>2</sup> + <i>z</i> = 0 for <i>z</i> ∈ {0, 1} and <i>z</i><sup>2</sup> + <i>z</i> = 1 for <i>z</i> ∈ {<i>ζ</i>, <i>ζ</i><sup>2</sup>} factors the 4-point transform **algebraically** as:

```math
\mathbf{Y} = \mathrm{DFT}_{\mathbb{F}_4}(\zeta) \cdot S(\mu_0) \cdot \mathbf{a},
```

```math
S(\mu_0) = \begin{pmatrix} 1 & \mu_0 & k_2 & k_3 \\ 0 & 1 & 0 & k_2 \\ 0 & 0 & 1 & \mu_0 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \qquad
\mathrm{DFT}_{\mathbb{F}_4}(\zeta) = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & \zeta & 1 & \zeta \\ 1 & \zeta^2 & 1 & \zeta^2 \end{pmatrix}.
```

*Exact Involution Property:* Because <i>S</i>(<i>μ</i><sub>0</sub>) is unitriangular and (<i>S</i><sup>2</sup>)<sub>0, 3</sub> = <i>k</i><sub>3</sub> ⊕ <i>μ</i><sub>0</sub> <i>k</i><sub>2</sub> ⊕ <i>k</i><sub>2</sub> <i>μ</i><sub>0</sub> ⊕ <i>k</i><sub>3</sub> = 0 in characteristic 2, **<i>S</i>(<i>μ</i><sub>0</sub>)<sup>2</sup> = <i>I</i><sub>4</sub>**, so <i>S</i>(<i>μ</i><sub>0</sub>)<sup>−1</sup> = <i>S</i>(<i>μ</i><sub>0</sub>), giving $`\mathbf{a} = S(\mu_0) \cdot \mathrm{DFT}_{\mathbb{F}_4}(\zeta)^{-1} \cdot \mathbf{Y}`$.

*Multiply-vs.-Depth Tradeoff:*
- At the **<i>μ</i><sub>0</sub> = 0 coset**, <i>S</i>(0) = <i>I</i><sub>4</sub> (0 muls), so the 4-point transform reduces to DFT<sub>GF(4)</sub>(<i>ζ</i>): **1 fixed GF(4) subfield multiply** (<i>ζ</i> · (<i>a</i><sub>1</sub> ⊕ <i>a</i><sub>3</sub>)) + 5 XORs.
- On **general non-subfield cosets (<i>μ</i><sub>0</sub> ≠ 0)**, <i>S</i>(<i>μ</i><sub>0</sub>) executes **5 parallel general-field multiplies** (general-coefficient multiplicative depth 1) followed by 1 fixed GF(4) multiply inside DFT<sub>GF(4)</sub>(<i>ζ</i>)—costing **17 GF(2⁸) multiplies** in GF(2¹⁶) versus **12 GF(2⁸) multiplies** (4 tower products) for Standard Cantor Radix-4. Thus it is algebraically advantageous strictly on the <i>μ</i><sub>0</sub> = 0 coset and on pure-subfield stages (see [code_details.md §4](code_details.md#4-cache-hierarchy-blocking-nt-egress--algorithmic-fastpath-crossovers)).

**Fused Radix-8:** Fuses **3 consecutive stages** (8 points, 12 field multiplies, 24 XORs), reducing memory passes by **3×** compared to Radix-2.

### 3.4 Zero-Multiply Formal Derivative in the Novel Basis

In characteristic 2, differentiating the normalized subspace polynomial gives the constant $`\bar{s}_j'(x) = \delta_j := \kappa_j / \rho_j \in \mathbb{F}_{2^b}^*`$. Applying the product rule to each basis polynomial $`\bar{X}_k(x) = \prod_{j : k_j = 1} \bar{s}_j(x)`$ yields:

```math
\bar{X}_k'(x) = \bigoplus_{j : k_j = 1} \delta_j \, \bar{X}_{k \mathbin{\mathrm{xor}} 2^j}(x).
```

Summing over $`P(x) = \sum_{k=0}^{2^n - 1} a_k \bar{X}_k(x)`$ and relabeling $`k' = k \mathbin{\mathrm{xor}} 2^j`$ (which flips bit <i>j</i> from 1 to 0) produces:

```math
P'(x) = \sum_{k'=0}^{2^n - 1} \left(\bigoplus_{\substack{j : k'_j = 0 \\ k' \mathbin{\mathrm{xor}} 2^j \lt 2^n}} \delta_j \cdot a_{k' \mathbin{\mathrm{xor}} 2^j}\right) \bar{X}_{k'}(x).
```

Whenever **<i>δ<sub>j</sub></i> = <i>κ<sub>j</sub></i> / <i>ρ<sub>j</sub></i> = 1** for every active stage <i>j</i> &lt; <i>n</i>—true for the byte Cantor basis **and** for both unit-normalized tower bases in Section 4—the formal derivative costs **zero multiplications** (pure XOR accumulation).

### 3.5 Two-Profile Zero-`MidRateFull` Layout, Spillover Block-0 Interpolation & Unified Alg 4 / Alg 5

Earlier LCH codecs fell back to an <i>O</i>(<i>N</i> log <i>N</i>) full-parent path (`MidRateFull`) whenever a non-power-of-two rate near field capacity <i>C</i> = 2<sup><i>D</i></sup> satisfied both nextpow2(<i>R</i>) + <i>K</i> &gt; <i>C</i> and nextpow2(<i>K</i>) + <i>R</i> &gt; <i>C</i> (e.g., 200 + 50 in GF(2⁸), 43,690 + 21,846 in GF(2¹⁶), or 11,184,810 + 5,592,406 in GF(2³²)).

Cheetah eliminates `MidRateFull` across all three LCH domains (<i>C</i> = 256, 65,536, and effective capacity 2<sup>22</sup> or 2<sup>24</sup>). For every nontrivial coding configuration (<i>K</i> ≥ 1, <i>R</i> ≥ 1, <i>K</i> + <i>R</i> ≤ <i>C</i>; the degenerate <i>R</i> = 0 case requires no parity transform), (<i>K</i>, <i>R</i>) maps to **one of four block-structured layouts**—`HighRate` (<i>R</i> ≤ <i>K</i>, <i>T</i> = nextpow2(<i>R</i>), <i>N</i><sub>par</sub> = min(<i>C</i>, nextpow2(<i>T</i> + <i>K</i>)), <i>d</i><sub>gap</sub> = <i>T</i> − <i>R</i>, bulk<sub><i>k</i></sub> = min(<i>K</i>, <i>N</i><sub>par</sub> − <i>T</i>), spill = <i>K</i> − bulk<sub><i>k</i></sub>) or `LowRate` (<i>K</i> &lt; <i>R</i>, <i>T</i> = nextpow2(<i>K</i>), <i>N</i><sub>par</sub> = min(<i>C</i>, nextpow2(<i>T</i> + <i>R</i>)), <i>d</i><sub>gap</sub> = <i>T</i> − <i>K</i>, bulk<sub><i>r</i></sub> = min(<i>R</i>, <i>N</i><sub>par</sub> − <i>T</i>), spill = <i>R</i> − bulk<sub><i>r</i></sub>):

| Layout Profile | Degree Bound on <i>P</i> | Data Coordinates | Parity Coordinates | Shortened (Zero) Coordinates | Punctured (Unused) Coordinates |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HighRate Zero-Spillover** (spill = 0) | deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>T</i> | [<i>T</i>, <i>T</i> + <i>K</i>) | [0, <i>R</i>) | [<i>T</i> + <i>K</i>, <i>N</i><sub>par</sub>) | [<i>R</i>, <i>T</i>) |
| **HighRate Spillover** (spill &gt; 0, <i>N</i><sub>par</sub> = <i>C</i>) | deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>R</i> | [<i>T</i>, <i>N</i><sub>par</sub>) ∪ [<i>R</i>, <i>R</i> + spill) | [0, <i>R</i>) | [<i>R</i> + spill, <i>T</i>) | ∅ (**zero punctured!**) |
| **LowRate Zero-Spillover** (spill = 0) | deg <i>P</i> &lt; <i>T</i> | [0, <i>K</i>) | [<i>T</i>, <i>T</i> + <i>R</i>) | [<i>K</i>, <i>T</i>) | [<i>T</i> + <i>R</i>, <i>N</i><sub>par</sub>) |
| **LowRate Spillover** (spill &gt; 0, <i>N</i><sub>par</sub> = <i>C</i>) | deg <i>P</i> &lt; <i>K</i> | [0, <i>K</i>) | [<i>T</i>, <i>N</i><sub>par</sub>) ∪ [<i>K</i>, <i>K</i> + spill) | ∅ | [<i>K</i> + spill, <i>T</i>) |

**Feasibility Invariant:** Whenever spill &gt; 0, we necessarily have <i>N</i><sub>par</sub> = <i>C</i>. In HighRate, <i>K</i> + <i>R</i> ≤ <i>C</i> ⇒ spill = <i>K</i> − (<i>C</i> − <i>T</i>) = (<i>K</i> + <i>R</i> − <i>C</i>) + (<i>T</i> − <i>R</i>) ≤ <i>d</i><sub>gap</sub>; dually in LowRate, spill = <i>R</i> − (<i>C</i> − <i>T</i>) = (<i>K</i> + <i>R</i> − <i>C</i>) + (<i>T</i> − <i>K</i>) ≤ <i>d</i><sub>gap</sub>. Hence overflow shards always fit inside Block 0's <i>d</i><sub>gap</sub> spare slots (with the remaining [<i>R</i> + spill, <i>T</i>) shortened to zero in HighRate Spillover and [<i>K</i> + spill, <i>T</i>) punctured in LowRate Spillover).

#### Top-Block Sum & Spillover Degree Lemma

**Lemma 3.1 (Block-Sum Identity).** *Let <i>N</i><sub>par</sub> = 2<sup><i>n</i></sup> = <i>B</i> · <i>T</i> with <i>T</i> = 2<sup><i>t</i></sup>, and let $`P(x) = \sum_{q=0}^{B-1} Q_q(x)\, \bar{X}_{q T}(x)`$ (where deg <i>Q<sub>q</sub></i> &lt; <i>T</i>) be any polynomial of degree &lt; <i>N</i><sub>par</sub> written in the novel basis over <i>W</i> = <i>γ</i> ⊕ <i>V<sub>n</sub></i>. On each block `blk` ∈ {0, …, <i>B</i> − 1} (coset <i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>V<sub>t</sub></i>), let `IFFT`<sub>`blk`</sub> recover the degree-&lt; <i>T</i> novel-basis interpolant of <i>P</i> restricted to block `blk`. Then:*

```math
\bigoplus_{\text{blk}=0}^{B-1} \mathrm{IFFT}_{\text{blk}}\!\left(P|_{\text{blk}}\right) \;=\; Q_{B-1}(x) \qquad \text{(top } T \text{ novel-basis coefficients of } P\text{)}.
```

*Proof.* On block `blk`, the outer factor <i>X̄<sub>qT</sub></i>(<i>x</i>) is constant and equals $`\bar{X}_{q T}(\omega_{\text{blk}\cdot T})`$, so $`\mathrm{IFFT}_{\text{blk}}(P|_{\text{blk}}) = \sum_{q=0}^{B-1} Q_q(x) \, \bar{X}_{q T}(\omega_{\text{blk}\cdot T})`$. Summing over all `blk` ∈ [0, <i>B</i>) evaluates the top-stage inverse-transform sum $`\bigoplus_{\text{blk}=0}^{B-1} \bar{X}_{q T}(\omega_{\text{blk}\cdot T})`$, which equals `0` for every <i>q</i> &lt; <i>B</i> − 1 and equals `1` for <i>q</i> = <i>B</i> − 1 (the leading coefficient of an additive-coset polynomial is the XOR sum of its evaluations, normalized by $`\prod_{j=t}^{n-1} \bar{s}_j(v_j) = 1`$). ■

Three immediate consequences govern all of Cheetah's LCH encoding and 1-erasure recovery:

**1. Zero-Spillover HighRate (<i>O</i>(<i>N</i>(1 + log <i>R</i>)) payload transforms):** Because deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>T</i> = (<i>B</i> − 1)<i>T</i>, we have <i>Q</i><sub><i>B</i>−1</sub>(<i>x</i>) ≡ 0, giving the exact block-sum conservation identity:

```math
\mathrm{IFFT}_0(\text{parity}) = \bigoplus_{\text{blk}=1}^{B-1} \mathrm{IFFT}_{\text{blk}}(\text{data}_{\text{blk}}).
```

One output-pruned size-<i>T</i> FFT<sub>0</sub> emits all <i>R</i> parity shards.

**2. Spillover HighRate (<i>O</i>(<i>N</i>(1 + log <i>R</i>)) payload transforms + Block-0 Gap Interpolation):** Because deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>R</i> = (<i>B</i> − 1)<i>T</i> + <i>d</i><sub>gap</sub>, we have **deg <i>Q</i><sub><i>B</i>−1</sub> &lt; <i>d</i><sub>gap</sub>**. Accumulating $`h_{\text{acc}} = \bigoplus_{\text{blk}=1}^{B-1} \mathrm{IFFT}_{\text{blk}}(\text{bulk\_data}_{\text{blk}})`$ and evaluating <i>h</i><sub>0</sub> = FFT<sub>0</sub>(<i>h</i><sub>acc</sub>) on Block 0 yields $`\Delta(x) := P|_{\gamma \oplus V_t}(x) \oplus h_0(x) = Q_{B-1}(x)`$ with **deg Δ &lt; <i>d</i><sub>gap</sub>**! Forming the <i>d</i><sub>gap</sub> discrepancies across the **entire gap** [<i>R</i>, <i>T</i>)—<i>δ<sub>j</sub></i> = <i>h</i><sub>0</sub>[<i>R</i> + <i>j</i>] ⊕ (spill data if <i>j</i> &lt; spill else 0)—uniquely determines Δ(<i>x</i>) on [0, <i>R</i>) either via its static <i>R</i> × <i>d</i><sub>gap</sub> Lagrange matrix:

```math
P(\omega_i) = h_0[i] \;\oplus\; \bigoplus_{j=0}^{d_{\text{gap}}-1} C_{i, j}\,\delta_j, \qquad C_{i, j} = \frac{\prod_{l=0}^{d_{\text{gap}}-1}(\omega_i \oplus \omega_{R+l})}{(\omega_i \oplus \omega_{R+j})\prod_{l \neq j}(\omega_{R+j} \oplus \omega_{R+l})},
```

or via a static size-<i>T</i> `MiniLCH` pass using the Block-0 parity locator $`\Lambda_{\text{mini}}(x) := \prod_{i=0}^{R-1}(x - \omega_i)`$ (weighting <i>W</i>[<i>R</i> + <i>j</i>] = <i>δ<sub>j</sub></i> · Λ<sub>mini</sub>(<i>ω</i><sub><i>R</i>+<i>j</i></sub>), <i>W</i>[0 … <i>R</i> − 1] = 0, running <i>w<sub>c</sub></i> = IFFT<sub>0</sub>(<i>W</i>), formal derivative <i>w<sub>c</sub></i>′, and <i>e<sub>v</sub></i> = FFT<sub>0</sub>(<i>w<sub>c</sub></i>′) to obtain <i>P</i>(<i>ω<sub>i</sub></i>) = <i>h</i><sub>0</sub>[<i>i</i>] ⊕ <i>e<sub>v</sub></i>[<i>i</i>] / Λ′<sub>mini</sub>(<i>ω<sub>i</sub></i>)).

**3. 1-Erasure Pure-XOR Identity (Zero-Punctured Profiles):** Whenever the parent domain has **zero punctured coordinates** (HighRate Spillover, HighRate Zero-Spillover with <i>R</i> = <i>T</i>, LowRate Zero-Spillover with <i>T</i> + <i>R</i> = <i>N</i><sub>par</sub>, or LowRate Spillover with <i>K</i> + <i>R</i> = <i>N</i><sub>par</sub>), every non-shard coordinate in <i>W</i> is shortened to zero and deg <i>P</i> &lt; <i>N</i><sub>par</sub> − 1. Applying Lemma 3.1 at <i>T</i> = 1 gives <i>a</i><sub><i>N</i><sub>par</sub>−1</sub> = 0, hence:

```math
\bigoplus_{j=0}^{K-1} D_j \;\oplus\; \bigoplus_{r=0}^{R-1} P_r = 0,
```

so any single erased shard (data or parity) is recovered by pure XOR with zero field multiplications.

**4. Dual LowRate Encode (<i>O</i>(<i>N</i>(1 + log <i>K</i>)) payload transforms):** In Zero-Spillover, pad Block 0 with shortened zeros on [<i>K</i>, <i>T</i>), run one input-pruned IFFT<sub>0</sub>, and evaluate FFT<sub>`blk`</sub> across bulk parity blocks `blk` ≥ 1. In Spillover, first interpolate the unique degree-&lt; <i>K</i> polynomial <i>P</i> from [0, <i>K</i>) onto the **entire gap** [<i>K</i>, <i>T</i>) via the static Lagrange matrix or static size-<i>T</i> `MiniLCH`, emit the spill spillover parities from [<i>K</i>, <i>K</i> + spill), then run `coeffs` = IFFT<sub>0</sub>(<i>b</i><sub>0</sub>) and evaluate FFT<sub>`blk`</sub>(`coeffs`) across bulk parity blocks `blk` ≥ 1.

<a id="thm-alg5"></a>
#### Theorem 3.2 — Unified Zero-Virtual-Padding Algorithm 5 (HighRate) & Dual Algorithm 4 (LowRate)

Earlier formulations of [Chen et al. (2026)](#ref-it2026) Algorithm 5 padded the erasure set with virtual erasures up to exact cardinality <i>T</i> so deg Λ = <i>T</i>. Cheetah's unified formulation eliminates **all** virtual padding while handling Zero-Spillover, Spillover Block-0, and full data+parity recovery in one proof.

**Theorem 3.2 (Unified Zero-Virtual-Padding Alg 5 — HighRate).** *Let <i>W</i> := <i>γ</i> ⊕ <i>V<sub>n</sub></i> (|<i>V<sub>n</sub></i>| = 2<sup><i>n</i></sup> = <i>N</i><sub>par</sub>) and let $`\mathcal{E} \subset [0, N_{\text{par}})`$ index the exact erased-plus-punctured parent coordinates with **no virtual erasures**:*
- *Zero-Spillover:* $`\mathcal{E} = \mathcal{E}_{\text{par}} \cup [R, T) \cup \mathcal{E}_{\text{bulk}}`$, so $`\lvert\mathcal{E}\rvert = e_{\text{actual}} + (T - R) \le T`$.
- *Spillover:* $`\mathcal{E} = \mathcal{E}_{\text{par}} \cup \mathcal{E}_{\text{spill}} \cup \mathcal{E}_{\text{bulk}}`$, so $`\lvert\mathcal{E}\rvert = e_{\text{actual}} \le R \le T`$.

*Define the monic locator $`\Lambda(x) := \prod_{e \in \mathcal{E}}(x - \omega_e)`$ (deg Λ = |ℰ|). Let <i>f̃</i><sub>blk</sub> equal <i>P</i> on surviving points of block `blk` ≥ 1 and 0 on erased/shortened points; accumulate $`h_{\text{later}} = \bigoplus_{\text{blk}=1}^{B-1}\mathrm{IFFT}_{\text{blk}}(\tilde{f}_{\text{blk}})`$ and evaluate <i>h</i><sub>0</sub> = FFT<sub>0</sub>(<i>h</i><sub>later</sub>). Let <i>F</i>(<i>x</i>) be the unique polynomial of degree &lt; <i>N</i><sub>par</sub> − <i>T</i> matching <i>f̃</i><sub>blk</sub> on blocks 1 … <i>B</i> − 1 and <i>h</i><sub>0</sub> on Block 0 (by Lemma 3.1), and define the residual polynomial <i>D</i><sub>res</sub>(<i>x</i>) := <i>P</i>(<i>x</i>) ⊕ <i>F</i>(<i>x</i>). Then:*

**1. Exact Quotient Bound (Zero Virtual Padding):** By construction, <i>D</i><sub>res</sub>(<i>ω<sub>i</sub></i>) = 0 at every surviving point outside Block 0, while Λ(<i>ω<sub>i</sub></i>) = 0 at every erased point. Thus <i>Z</i>(<i>x</i>) := <i>D</i><sub>res</sub>(<i>x</i>) Λ(<i>x</i>) vanishes on all of <i>W</i> ∖ (<i>γ</i> ⊕ <i>V<sub>t</sub></i>), so <i>U</i>(<i>x</i>) := <i>s<sub>n</sub></i>(<i>x</i> ⊕ <i>γ</i>) / <i>s<sub>t</sub></i>(<i>x</i> ⊕ <i>γ</i>) (degree <i>N</i><sub>par</sub> − <i>T</i>) divides <i>Z</i>(<i>x</i>): write <i>Z</i>(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>). Counting degrees in both layouts:
- Zero-Spillover: deg <i>D</i><sub>res</sub> &lt; <i>N</i><sub>par</sub> − <i>T</i> and deg Λ ≤ <i>T</i> ⇒ deg <i>Q</i> &lt; <i>T</i>.
- Spillover: deg <i>D</i><sub>res</sub> &lt; <i>N</i><sub>par</sub> − <i>R</i> and deg Λ ≤ <i>R</i> ⇒ deg <i>Q</i> &lt; (<i>N</i><sub>par</sub> − <i>R</i>) + <i>R</i> − (<i>N</i><sub>par</sub> − <i>T</i>) = <i>T</i>.

Hence **deg <i>Q</i> &lt; <i>T</i> identically with zero virtual padding.**

**2. Block-0 Recovery of <i>Z</i><sub>0</sub>(<i>x</i>) := <i>U</i><sub>0</sub> · <i>Q</i>(<i>x</i>):** Since <i>s<sub>n</sub></i>(<i>x</i> ⊕ <i>γ</i>) = <i>U</i>(<i>x</i>) <i>s<sub>t</sub></i>(<i>x</i> ⊕ <i>γ</i>) with constant derivatives <i>s<sub>n</sub></i>′ = <i>κ<sub>n</sub></i> and <i>s<sub>t</sub></i>′ = <i>κ<sub>t</sub></i>, L'Hôpital's rule on Block 0 (<i>γ</i> ⊕ <i>V<sub>t</sub></i>, where <i>s<sub>t</sub></i>(<i>x</i> ⊕ <i>γ</i>) = 0) gives the nonzero constant <i>U</i><sub>0</sub> = <i>κ<sub>n</sub></i> / <i>κ<sub>t</sub></i>. Therefore <i>z</i><sub>eval0</sub>[<i>i</i>] := (<i>f</i><sub>0</sub>[<i>i</i>] ⊕ <i>h</i><sub>0</sub>[<i>i</i>]) Λ(<i>ω<sub>i</sub></i>) (set to 0 on ℰ and with <i>f</i><sub>0</sub>[<i>i</i>] = 0 on shortened zeros [<i>R</i> + spill, <i>T</i>)) equals <i>Z</i><sub>0</sub>(<i>ω<sub>i</sub></i>) at every <i>i</i> ∈ [0, <i>T</i>), and <i>z</i> = IFFT<sub>0</sub>(<i>z</i><sub>eval0</sub>) recovers <i>Z</i><sub>0</sub>(<i>x</i>) identically.

**3. Bulk Recovery (`blk` ≥ 1):** At any erased bulk index $`i \in \mathcal{E}_{\text{bulk}}`$ in block `blk` ≥ 1, <i>s<sub>t</sub></i>(<i>x</i> ⊕ <i>γ</i>) takes the nonzero constant value <i>s<sub>t</sub></i>(<i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>γ</i>) = <i>s<sub>t</sub></i>(<i>v</i>(`blk` · <i>T</i>)) (strictly using the unshifted subspace vector <i>v</i>(`blk` · <i>T</i>) so arbitrary affine shifts <i>γ</i> ≠ 0 work identically). Differentiating <i>U</i>(<i>x</i>) <i>s<sub>t</sub></i>(<i>x</i> ⊕ <i>γ</i>) = <i>s<sub>n</sub></i>(<i>x</i> ⊕ <i>γ</i>) at <i>ω<sub>i</sub></i> (where <i>U</i>(<i>ω<sub>i</sub></i>) = 0) yields <i>U</i>′(<i>ω<sub>i</sub></i>) = <i>κ<sub>n</sub></i> / <i>s<sub>t</sub></i>(<i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>γ</i>). Differentiating <i>D</i><sub>res</sub>(<i>x</i>) Λ(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>) at <i>ω<sub>i</sub></i> (where Λ(<i>ω<sub>i</sub></i>) = <i>U</i>(<i>ω<sub>i</sub></i>) = 0) gives <i>D</i><sub>res</sub>(<i>ω<sub>i</sub></i>) Λ′(<i>ω<sub>i</sub></i>) = <i>U</i>′(<i>ω<sub>i</sub></i>) <i>Q</i>(<i>ω<sub>i</sub></i>) = (<i>κ<sub>t</sub></i> / <i>s<sub>t</sub></i>(<i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>γ</i>)) <i>Z</i><sub>0</sub>(<i>ω<sub>i</sub></i>), whence (since <i>F</i>(<i>ω<sub>i</sub></i>) = 0):

```math
P(\omega_i) = \frac{\kappa_t}{s_t(\omega_{\text{blk}\cdot T} \oplus \gamma)} \cdot \frac{\mathrm{FFT}_{\text{blk}}(z)(\omega_i)}{\Lambda'(\omega_i)} \qquad (i \in \mathcal{E}_{\text{bulk}}).
```

**4. Block-0 Recovery (Erased Spillover Data & Erased Parities, Zero Re-Encode Pass):** At any erased Block-0 index $`i \in [0, T) \cap \mathcal{E}`$, we have Λ(<i>ω<sub>i</sub></i>) = 0 ⇒ <i>Q</i>(<i>ω<sub>i</sub></i>) = 0, annihilating the <i>U</i>′(<i>ω<sub>i</sub></i>) <i>Q</i>(<i>ω<sub>i</sub></i>) product-rule term. Differentiating <i>D</i><sub>res</sub>(<i>x</i>) Λ(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>) at <i>ω<sub>i</sub></i> therefore yields <i>D</i><sub>res</sub>(<i>ω<sub>i</sub></i>) Λ′(<i>ω<sub>i</sub></i>) = <i>U</i><sub>0</sub> <i>Q</i>′(<i>ω<sub>i</sub></i>) = <i>Z</i><sub>0</sub>′(<i>ω<sub>i</sub></i>):

```math
P(\omega_i) = \frac{\mathrm{FFT}_0(z')(\omega_i)}{\Lambda'(\omega_i)} \oplus h_0(\omega_i) \qquad (i \in [0, T) \cap \mathcal{E}).
```

When all bulk data shards are erased, <i>h</i><sub>0</sub> ≡ 0, omitting the forward FFT<sub>0</sub>(<i>h</i><sub>later</sub>) pass completely. ■

**Unified Dual LowRate Algorithm 4 & Clean-Block Shortcut:**

**Clean-Block Shortcut:** If **any** full bulk parity block `blk*` ≥ 1 has zero erasures, <i>c</i> = IFFT<sub>`blk*`</sub>(<i>P</i>|<sub>`blk*`</sub>) recovers the entire degree-&lt; <i>T</i> polynomial <i>P</i> directly with zero locator evaluation: FFT<sub>0</sub>(<i>c</i>) restores all lost data and spillover parities, and FFT<sub>`blk`</sub>(<i>c</i>) restores lost bulk parities on dirty blocks.

**General Unified Alg 4:** Let ℰ collect all erased data indices in [0, <i>K</i>), erased bulk parities in [<i>T</i>, <i>T</i> + bulk<sub><i>r</i></sub>), and (under Spillover) erased spillover parities [<i>K</i>, <i>K</i> + spill) plus punctured [<i>K</i> + spill, <i>T</i>) (or under Zero-Spillover, punctured [<i>T</i> + <i>R</i>, <i>N</i><sub>par</sub>)). Define <i>y</i><sub>`blk`</sub>(<i>ω<sub>i</sub></i>) := <i>P</i>(<i>ω<sub>i</sub></i>) Λ(<i>ω<sub>i</sub></i>) on surviving coordinates of block `blk` and 0 on erased/punctured/shortened coordinates. Because deg(<i>P</i> Λ) &lt; <i>N</i><sub>par</sub> in both layouts (Zero-Spillover: deg <i>P</i> &lt; <i>T</i>, $`\lvert\mathcal{E}\rvert \le N_{\text{par}} - T`$; Spillover: deg <i>P</i> &lt; <i>K</i>, $`\lvert\mathcal{E}\rvert \le N_{\text{par}} - K`$) and every summand on the right below has degree (<i>N</i><sub>par</sub> − <i>T</i>) + deg <i>Y</i><sub>`blk`</sub> &lt; <i>N</i><sub>par</sub>, matching both sides at all <i>N</i><sub>par</sub> points of <i>W</i> gives an **exact polynomial equality** in <b>F</b>[<i>x</i>]:

```math
(P \Lambda)(x) = \sum_{\text{blk}=0}^{B-1} \frac{s_n(x \oplus \gamma)}{s_t(x \oplus \gamma \oplus v(\text{blk}\cdot T))} \cdot \frac{\kappa_t}{\kappa_n} \, Y_{\text{blk}}(x),
```

where <i>Y</i><sub>`blk`</sub>(<i>x</i>) := IFFT<sub>`blk`</sub>(<i>y</i><sub>`blk`</sub>) has degree &lt; <i>T</i>. Because this is an exact polynomial identity in <b>F</b>[<i>x</i>], differentiating both sides at an **erased Block-0 coordinate** <i>ω<sub>e</sub></i> ($`e \in [0, T) \cap \mathcal{E}`$, where <i>s<sub>t</sub></i>(<i>ω<sub>e</sub></i> ⊕ <i>γ</i>) = 0 and <i>Y</i><sub>0</sub>(<i>ω<sub>e</sub></i>) = <i>y</i><sub>0</sub>(<i>ω<sub>e</sub></i>) = 0 kills the <i>U</i>′(<i>ω<sub>e</sub></i>) <i>Y</i><sub>0</sub>(<i>ω<sub>e</sub></i>) term!) gives:

```math
g(x) := Y_0'(x) \;\oplus\; \bigoplus_{\text{blk}=1}^{B-1} \frac{\kappa_t}{s_t(\omega_{\text{blk}\cdot T} \oplus \gamma)} \, Y_{\text{blk}}(x), \qquad P(\omega_e) = \frac{\mathrm{FFT}_0(g)(\omega_e)}{\Lambda'(\omega_e)} \quad (e \in [0, T) \cap \mathcal{E}).
```

Evaluating FFT<sub>0</sub>(<i>g</i>) across all of Block 0 restores erased data, erased spillover parities, **and** punctured Block-0 slots simultaneously, so <i>c</i> = IFFT<sub>0</sub>(<i>b</i><sub>0</sub>) followed by FFT<sub>`blk`</sub>(<i>c</i>) restores any lost bulk parities with zero re-run of Block-0 interpolation.

<a id="sec-3-6"></a>
### 3.6 Fast <i>O</i>(<i>N</i><sub>par</sub> log <i>N</i><sub>par</sub>) FWHT Erasure Locator & Coset-Partitioned Bridges

Naively evaluating $`\Lambda(\omega_i) = \prod_{e \in \mathcal{E}}(\omega_i \oplus \omega_e)`$ and $`\Lambda'(\omega_e) = \prod_{e' \in \mathcal{E} \setminus \{e\}}(\omega_e \oplus \omega_{e'})`$ across all <i>i</i> ∈ [0, <i>N</i><sub>par</sub>) costs <i>O</i>(<i>N</i><sub>par</sub> · <i>E</i>) scalar field operations (where <i>E</i> := |ℰ|).

Using discrete logarithms in the cyclic multiplicative group GF(2<sup><i>b</i></sup>)<sup>×</sup> (order 2<sup><i>b</i></sup> − 1), products become modular sums. Recalling that <i>ω<sub>i</sub></i> ⊕ <i>ω<sub>e</sub></i> = <i>v</i>(<i>i</i> `xor` <i>e</i>), define the **subspace logarithm kernel** on <i>d</i> ∈ [0, <i>N</i><sub>par</sub>) with an explicit **sentinel value <i>L</i>[0] := 0**:

```math
L[0] := 0, \qquad L[d] := \log\!\big(v(d)\big) \in \mathbb{Z}/(2^b - 1)\mathbb{Z} \quad (d \neq 0).
```

Forming the XOR-convolution against the erasure indicator vector $`\mathbf{1}_{\mathcal{E}}[e] \in \{0, 1\}`$:

```math
C[i] \equiv \sum_{e \in \mathcal{E}} L[i \mathbin{\mathrm{xor}} e] \pmod{2^b - 1}
```

evaluates **both** desired quantities simultaneously in one transform:
- For any **surviving index** <i>i</i> ∉ ℰ, every term has <i>i</i> `xor` <i>e</i> ≠ 0, so <i>C</i>[<i>i</i>] ≡ log Λ(<i>ω<sub>i</sub></i>) (mod 2<sup><i>b</i></sup> − 1).
- For any **erased index** <i>i</i> ∈ ℰ (where log Λ(<i>ω<sub>i</sub></i>) = log(0) is undefined), the sentinel <i>L</i>[0] = 0 silently skips the self-term <i>e</i> = <i>i</i>, leaving $`C[i] \equiv \sum_{e \in \mathcal{E} \setminus \{i\}} \log(\omega_i \oplus \omega_e) = \log \Lambda'(\omega_i) \pmod{2^b - 1}`$!

A length-2<sup><i>n</i></sup> **Fast Walsh–Hadamard Transform (FWHT)** over $`\mathbb{Z}/(2^b - 1)\mathbb{Z}`$ diagonalizes XOR-convolution in <i>O</i>(<i>N</i><sub>par</sub> log <i>N</i><sub>par</sub>) integer additions/subtractions. Because <i>n</i> ≤ <i>b</i>, the exact modular inverse of 2<sup><i>n</i></sup> is a single bit-shift:

```math
2^n \cdot 2^{b - n} = 2^b \equiv 1 \pmod{2^b - 1} \implies (2^n)^{-1} \equiv 2^{b - n} \pmod{2^b - 1}.
```

**Algorithmic Accelerations for Structured or Sparse Erasures:**
1. **Dense-Coset Closed-Form + Signed Residual:** If a size-2<sup><i>k</i></sup> aligned coset <i>c</i> + <i>V<sub>k</sub></i> is mostly erased, its full-coset factor collapses to the single evaluation <i>s<sub>k</sub></i>(<i>ω<sub>i</sub></i> ⊕ <i>ω<sub>c</sub></i>) (with derivative <i>κ<sub>k</sub></i> inside the coset), leaving only a tiny signed multiset of positive/negative residual points to adjust in log space.
2. **Tang–Han–Chen Coset-Partitioned Polynomial Bridge ([Tang, Han & Chen, 2026](#ref-thc2026)):** When <i>E</i> ≪ <i>N</i><sub>par</sub>, choose a coset size <i>B</i><sub>loc</sub> = 2<sup><i>τ</i></sup> ≥ <i>E</i>. Evaluate Λ on Coset 0 ([0, <i>B</i><sub>loc</sub>))—via a size-<i>B</i><sub>loc</sub> FWHT when all erasures lie inside Coset 0, or direct XOR-log summation in <i>O</i>(<i>B</i><sub>loc</sub> <i>E</i>) scalar additions in general—then interpolate the degree-&lt; <i>B</i><sub>loc</sub> polynomial $`\hat{\Lambda}(X) = \Lambda(X) \oplus \mathbf{1}_{E = B_{\text{loc}}}\, s_{\tau}(X \oplus \gamma)`$ via one size-<i>B</i><sub>loc</sub> LCH-IFFT and differentiate it in <i>O</i>(<i>B</i><sub>loc</sub> log <i>B</i><sub>loc</sub>) pure XORs (adding <i>κ<sub>τ</sub></i> to coefficient 0 when <i>E</i> = <i>B</i><sub>loc</sub>). Evaluating Λ̂ on each needed coset <i>ω</i><sub>base</sub> ⊕ <i>V<sub>τ</sub></i> via a size-<i>B</i><sub>loc</sub> LCH-FFT—and adding back that coset's constant <i>s<sub>τ</sub></i>(<i>ω</i><sub>base</sub> ⊕ <i>γ</i>) whenever <i>E</i> = <i>B</i><sub>loc</sub>—plus evaluating Λ′ strictly on dirty cosets reduces total locator work to <i>O</i>(<i>B</i><sub>loc</sub> <i>E</i> + <i>N</i><sub>par</sub> log <i>B</i><sub>loc</sub>) (or <i>O</i>(<i>N</i><sub>par</sub> log <i>B</i><sub>loc</sub>) when all erasures lie in Coset 0).

*(See [code_details.md §4](code_details.md#4-cache-hierarchy-blocking-nt-egress--algorithmic-fastpath-crossovers) for Cheetah's 4-branch dispatch thresholds and 512-bit/256-bit SIMD FWHT kernels.)*

### 3.7 Algebraic Fastpaths: Barycentric Weights, Single-Block Recovery & Sparse `w ⊕ 1` FFT

#### 1. Zero-FWHT Barycentric & Dual-Lagrange Weights

When <i>e<sub>D</sub></i> ≥ 1 data shards at parent coordinates $`\mathcal{C}_{\text{lost}} = \{c_0, \dots, c_{e_D - 1}\}`$ are erased and we select <i>e<sub>D</sub></i> surviving parity coordinates $`\mathcal{C}_{\text{psurv}} = \{p_0, \dots, p_{e_D - 1}\}`$, let ℬ be the static systematic message coordinate set ([<i>T</i>, <i>N</i><sub>par</sub>) for HighRate Zero-Spillover, [<i>R</i>, <i>N</i><sub>par</sub>) for HighRate Spillover, [0, <i>T</i>) for LowRate Zero-Spillover, [0, <i>K</i>) for LowRate Spillover), with monic vanishing polynomial $`A_{\mathcal{B}}(x) := \prod_{j \in \mathcal{B}}(x - \omega_j)`$. Swapping $`\mathcal{C}_{\text{lost}}`$ for $`\mathcal{C}_{\text{psurv}}`$ gives the surviving interpolation set $`\mathcal{B}' = (\mathcal{B} \setminus \mathcal{C}_{\text{lost}}) \cup \mathcal{C}_{\text{psurv}}`$, whose vanishing polynomial satisfies:

```math
A_{\mathcal{B}'}(x) = A_{\mathcal{B}}(x) \cdot \frac{\prod_{p \in \mathcal{C}_{\text{psurv}}}(x - \omega_p)}{\prod_{c \in \mathcal{C}_{\text{lost}}}(x - \omega_c)}.
```

Precomputing the static log-weights $`W[i] := \sum_{j \in \mathcal{B} \setminus \{i\}} \log(\omega_i \oplus \omega_j) \pmod{q - 1}`$ (for <i>q</i> = 2<sup><i>b</i></sup>) once at setup, taking limits at $`c_i \in \mathcal{C}_{\text{lost}}`$ and $`c_s \in \mathcal{B}'`$ yields the exact Lagrange weight <i>ℓ</i><sub><i>i</i>, <i>s</i></sub> from surviving shard <i>c<sub>s</sub></i> to lost data shard <i>c<sub>i</sub></i> in <i>O</i>(<i>e<sub>D</sub></i>) modular additions (zero runtime FWHT!):

```math
\log N_i \equiv W[c_i] + \sum_{u=0}^{e_D - 1} \log(\omega_{c_i} \oplus \omega_{p_u}) - \sum_{d \neq i} \log(\omega_{c_i} \oplus \omega_{c_d}) \pmod{q - 1},
```

```math
\log D_s \equiv W[c_s] + \sum_{u : p_u \neq c_s} \log(\omega_{c_s} \oplus \omega_{p_u}) - \sum_{d=0}^{e_D - 1} \log(\omega_{c_s} \oplus \omega_{c_d}) \pmod{q - 1},
```

```math
\ell_{i, s} = \exp\!\left(\log N_i - \log D_s - \log(\omega_{c_i} \oplus \omega_{c_s}) \bmod (q - 1)\right).
```

Over GF(2³²) (where discrete-log tables are infeasible), the exact same ratio evaluates directly via Montgomery batch inversion—and on HighRate zero-punctured/spillover layouts with tiny total erasure count, the dual constant-weight Lagrange form expresses each lost shard directly from all <i>N</i> − <i>E</i> surviving shards without constructing a subproduct tree.

#### 2. Single-Block Coset Parity Recovery

In HighRate Zero-Spillover mode with <i>R</i> = <i>T</i> ≥ 2 (zero punctured slots), zero parity erasures, and all lost data shards confined to a single bulk block `blk*` ≥ 1, Lemma 3.1 directly isolates that block:

```math
\mathrm{IFFT}_{\text{blk}^*}(\text{block}_{\text{blk}^*}) = \mathrm{IFFT}_0(\text{parity}) \;\oplus\; \bigoplus_{\substack{\text{blk} \ge 1 \\ \text{blk} \neq \text{blk}^*}} \mathrm{IFFT}_{\text{blk}}(\text{block}_{\text{blk}}).
```

One output-pruned FFT<sub>`blk*`</sub> restores every lost shard in block `blk*` with zero locator evaluation, zero formal derivative, and identical transform work to encoding.

#### 3. Sparse-Block `w ⊕ 1` Subtree-Skipping FFT

During Alg 5 bulk recovery (or Alg 4 sparse evaluation), a dirty size-<i>T</i> block often needs only a few target outputs (e.g., a single erasure at coordinate <i>T</i> − 1, where naive prefix pruning [0, max erased] still evaluates the whole block). From the forward LCH Radix-2 butterfly:

```math
x' = x \oplus w \cdot y, \qquad y' = x' \oplus y = x \oplus (w \oplus 1) \cdot y,
```

both halves have **identical** algebraic form: the right half simply replaces the raw field twiddle <i>w</i> by **<i>w</i> ⊕ 1** (applied to the field element before any constant pre-folding, so arbitrary affine shifts <i>γ</i> ≠ 0 are preserved identically). Recursing only into non-empty target subtrees executes, for a single target at **any** coordinate in [0, <i>T</i>), exactly:

```math
\sum_{r=0}^{t - 1} 2^r = T - 1 \text{ half-butterflies} \qquad \text{vs.} \qquad T \log_2 T \text{ full-FFT half-butterflies}
```

on that output path (reducing that block's forward-FFT butterfly count by 12× at <i>T</i> = 4,096 and 14× at <i>T</i> = 16,384; overall decode speedup also depends on the shared inverse-transform and locator phases).

<a id="algo-02-03"></a>
### 3.8 Unified Reduced Quotient Locator &amp; Cropped Bulk Inverse Transform

Theorem 3.2 eliminated virtual padding, yet in HighRate mode with <i>b</i> ≪ <i>R</i> ≤ <i>T</i> bulk erasures (for example, <i>b</i> = 8 erasures on a block with <i>R</i> = 1,000, <i>T</i> = 1,024), forming the full Block-0 locator over [0, <i>T</i>) still inflates deg <i>Z</i><sub>0</sub> by the <i>T</i> − <i>R</i> unused punctured slots [<i>R</i>, <i>T</i>) (e.g., $`\deg Z_0 \lt b + (T - R) = 32`$ instead of <i>b</i> = 8) while forcing the unreduced Block-0 transform IFFT<sub><i>T</i></sub> and every bulk block inverse transform IFFT<sub><i>T</i></sub> to run at full size <i>T</i>. Two coupled theorems collapse both costs to the actual erasure count.

**Theorem 3.3 (Unified Reduced Quotient Locator — HighRate Alg 5).** *In HighRate mode on <i>W</i> = <i>γ</i> ⊕ <i>V<sub>n</sub></i> ($`N_{\text{par}} = B \cdot T`$, <i>T</i> = 2<sup><i>t</i></sup>), let $`b := \lvert\mathcal{E}_{\text{bulk}}\rvert`$ be the bulk erasure count and let <i>g</i> denote the Block-0 degree overhead: <i>g</i> := 0 under Zero-Spillover ($`\deg P \lt N_{\text{par}} - T`$) and <i>g</i> := <i>T</i> − <i>R</i> under Spillover ($`\deg P \lt N_{\text{par}} - R`$). Choose any aligned Block-0 subcoset $`\Omega_v := \omega_v \oplus V_\ell \subseteq \gamma \oplus V_t`$ of size <i>q</i> = 2<sup><i>ℓ</i></sup> ≤ <i>T</i> ($`v = c \cdot q \in [0, T)`$), and let $`J := \mathcal{U}_0 \cap [v, v + q)`$ collect strictly the unavailable coordinates **inside** [<i>v</i>, <i>v</i> + <i>q</i>) (erased parities in [0, <i>R</i>), plus punctured slots in [<i>R</i>, <i>T</i>) under Zero-Spillover or erased spillover data in $`[R, R + \text{spill})`$ under Spillover) subject to*

```math
b + g + \lvert J \rvert \le q.
```

*(A valid subcoset always exists, since <i>q</i> = <i>T</i>, <i>v</i> = 0 recovers Theorem 3.2's bound <i>b</i> + <i>g</i> + |<i>J</i>| ≤ <i>T</i>.) Define the **reduced quotient locator** omitting all unused punctured parities and outside erasures:*

```math
\Lambda_{\text{red}}(x) := \Lambda_B(x) \, \Lambda_J(x) = \prod_{e \in \mathcal{E}_{\text{bulk}}} (x - \omega_e) \prod_{j \in J} (x - \omega_j), \qquad \deg \Lambda_{\text{red}} = b + \lvert J \rvert.
```

*Let $`D_{\text{res}}(x) := P(x) \oplus F(x)`$ be the residual polynomial from Theorem 3.2 (so $`\deg D_{\text{res}} \lt (N_{\text{par}} - T) + g`$). Then:*
1. **Reduced Degree Bound (deg <i>Z</i><sub>0</sub> &lt; <i>q</i>):** *Because $`D_{\text{res}} \Lambda_{\text{red}}`$ vanishes on all of $`W \setminus (\gamma \oplus V_t)`$, $`U(x) = s_n(x \oplus \gamma)/s_t(x \oplus \gamma)`$ divides $`D_{\text{res}} \Lambda_{\text{red}} = U(x) Q_B(x)`$ with*

```math
\deg Q_B \lt \big((N_{\text{par}} - T) + g\big) + (b + \lvert J \rvert) - (N_{\text{par}} - T) = b + g + \lvert J \rvert \le q.
```

   *Hence $`Z_0(x) := U_0 \, Q_B(x)`$ satisfies deg <i>Z</i><sub>0</sub> &lt; <i>q</i> (its top <i>T</i> − <i>q</i> novel-basis coefficients vanish identically) and is recovered from the <i>q</i> points of Ω<sub><i>v</i></sub> alone via one size-<i>q</i> transform $`z = \mathrm{IFFT}_q(z_{\text{eval}}|_{\Omega_v},\; \text{shift} = v)`$.*
2. **Sparse Degree-&lt; <i>q</i> Bulk Recovery:** *Every dirty bulk block evaluates <i>Z</i><sub>0</sub> strictly on dirty size-<i>q</i> subcosets $`\omega_{\text{blk}\cdot T + u} \oplus V_\ell`$ ($`u \in \{0, q, \dots, T - q\}`$) via $`\mathrm{FFT}_q(z,\; \text{shift} = \text{blk} \cdot T + u)`$ (avoiding a full size-<i>T</i> transform whenever <i>q</i> &lt; <i>T</i>), recovering $`P(\omega_i) = \frac{\kappa_t}{s_t(\omega_{\text{blk}\cdot T} \oplus \gamma)} \cdot \frac{Z_0(\omega_i)}{\Lambda'_{\text{red}}(\omega_i)}`$.*
3. **Block-0 Recovery (Inside and Outside Ω<sub><i>v</i></sub>):** *For erased targets inside Ω<sub><i>v</i></sub> (<i>i</i> ∈ <i>J</i>, where $`\Lambda_{\text{red}}(\omega_i) = 0`$), differentiating yields $`P(\omega_i) = h_0(\omega_i) \oplus Z'_0(\omega_i) / \Lambda'_{\text{red}}(\omega_i)`$ via a size-<i>q</i> derivative and $`\mathrm{FFT}_q(z',\; \text{shift} = v)`$. For any erased Block-0 target **outside** Ω<sub><i>v</i></sub> ($`i \in [0, T) \setminus [v, v + q)`$, where $`\Lambda_{\text{red}}(\omega_i) \neq 0`$), direct evaluation requires **no derivative**:*

```math
P(\omega_i) = h_0(\omega_i) \;\oplus\; \frac{Z_0(\omega_i)}{\Lambda_{\text{red}}(\omega_i)} \qquad \big(i \in [0, T) \setminus [v, v + q)\big). \quad \blacksquare
```

**Theorem 3.4 (Cropped Bulk Inverse Transform <i>I</i>(<i>T</i>, <i>q</i>) &amp; Displaced Subcoset Shift Theorem).** *Under HighRate Zero-Spillover (<i>Q</i><sub><i>B</i>−1</sub> ≡ 0, $`\deg P \lt N_{\text{par}} - T`$) and an unshifted domain (<i>γ</i> = 0), restricting <i>h</i><sub>0</sub> to the displaced subcoset Ω<sub><i>v</i></sub> = <i>ω<sub>v</sub></i> ⊕ <i>V<sub>ℓ</sub></i> (<i>q</i> = 2<sup><i>ℓ</i></sup> &lt; <i>T</i>, <i>v</i> = <i>c</i> · <i>q</i>) does not require computing full size-<i>T</i> bulk inverse transforms. Specifically, for each bulk block `blk` ≥ 1, define the top-down collapsed leaf weights <i>α<sub>m</sub></i> (<i>m</i> ∈ [0, <i>T</i>/<i>q</i>)) starting from $`\alpha_{\text{root}} = 1`$ by splitting every top stage $`\text{st} = t - 1, \dots, \ell`$ across node base `base` with the **displaced-subcoset twiddle** $`w = \bar{s}_{\text{st}}\!\big(\omega_{((\text{blk}\cdot T) + \text{base}) \oplus v}\big)`$:*

```math
\alpha_{\text{left}} = (1 \oplus w)\,\alpha_{\text{parent}}, \qquad \alpha_{\text{right}} = w\,\alpha_{\text{parent}}.
```

*Then accumulating the <i>T</i> / <i>q</i> size-<i>q</i> leaf inverse transforms at displaced shifts $`((\text{blk}\cdot T) + m q) \oplus v`$ across all bulk blocks and applying one unshifted size-<i>q</i> forward transform yields <i>h</i><sub>0</sub>|<sub>Ω<sub><i>v</i></sub></sub> identically:*

```math
h_0\big|_{\Omega_v} = \mathrm{FFT}_q\!\left(\bigoplus_{\text{blk}=1}^{B-1} \bigoplus_{m=0}^{T/q - 1} \alpha_m \, \mathrm{IFFT}_q\!\big(\tilde{f}_{\text{blk}}[m q \dots m q + q - 1],\; \text{shift} = ((\text{blk}\cdot T) + m q) \oplus v\big),\;\; \text{shift} = 0\right).
```

*Proof.* By Lemma 3.1, $`h_0(x) = \bigoplus_{\text{blk}=1}^{B-1} H_{\text{blk}}(x)`$, where <i>H</i><sub>blk</sub>(<i>x</i>) ($`\deg H_{\text{blk}} \lt T`$) interpolates <i>f̃</i><sub>blk</sub> on $`\omega_{\text{blk}\cdot T} \oplus V_t`$. Introduce the shifted variable <i>y</i> := <i>x</i> ⊕ <i>ω<sub>v</sub></i> and set $`\tilde{H}_{\text{blk}}(y) := H_{\text{blk}}(y \oplus \omega_v)`$ ($`\deg \tilde{H}_{\text{blk}} \lt T`$). Because <i>γ</i> = 0, the map <i>a</i> ↦ <i>ω<sub>a</sub></i> is GF(2)-linear, so for every index <i>u</i> ∈ [0, <i>T</i>):

```math
\tilde{H}_{\text{blk}}\!\big(\omega_{((\text{blk}\cdot T) \oplus v) \oplus u}\big) = H_{\text{blk}}\!\big(\omega_{((\text{blk}\cdot T) \oplus v) \oplus u} \oplus \omega_v\big) = H_{\text{blk}}\!\big(\omega_{(\text{blk}\cdot T) \oplus u}\big) = \tilde{f}_{\text{blk}}[u].
```

Thus the unshifted novel-basis expansion $`\tilde{H}_{\text{blk}}(y) = \sum_{j=0}^{T-1} \tilde{c}_j \bar{X}_j(y)`$ is obtained directly by running $`\mathrm{IFFT}_T(\tilde{f}_{\text{blk}},\, \text{shift} = (\text{blk}\cdot T) \oplus v)`$ on the **unpermuted** input array <i>f̃</i><sub>blk</sub>. Evaluating <i>H</i><sub>blk</sub> on Ω<sub><i>v</i></sub> = <i>ω<sub>v</sub></i> ⊕ <i>V<sub>ℓ</sub></i> equals evaluating $`\tilde{H}_{\text{blk}}(y)`$ on <i>V<sub>ℓ</sub></i>. Because every novel-basis element <i>X̄<sub>j</sub></i>(<i>y</i>) with <i>j</i> ≥ <i>q</i> = 2<sup><i>ℓ</i></sup> contains a factor <i>s<sub>k</sub></i>(<i>y</i>) (<i>k</i> ≥ <i>ℓ</i>) that vanishes identically on <i>V<sub>ℓ</sub></i>, only the low <i>q</i> coefficients $`\tilde{c}[0 \dots q - 1]`$ survive, giving $`H_{\text{blk}}|_{\Omega_v} = \mathrm{FFT}_q(\tilde{c}[0 \dots q - 1],\, \text{shift} = 0)`$. In the inverse LCH butterfly at any top stage $`\text{st} \in [\ell, t - 1]`$, the low half satisfies $`L_{\text{out}} = L \oplus w(L \oplus R) = (1 \oplus w) L \oplus w R`$ while $`R_{\text{out}} = L \oplus R`$ feeds strictly into indices ≥ <i>q</i> and is discarded. Unfolding stages $`t - 1, \dots, \ell`$ top-down collapses all upper butterflies into the scalar leaf weights <i>α<sub>m</sub></i>, and summing linearly over `blk` = 1 … <i>B</i> − 1 completes the proof. ■

- **Asymptotic Bulk Savings:** Cropped bulk inversion lowers bulk transform complexity from <i>O</i>(<i>K</i> log <i>T</i>) to **<i>O</i>(<i>K</i>(1 + log <i>q</i>))** (collapsing at <i>q</i> = 1 to pure linear scalar accumulation with zero leaf transforms).
- **Exact Domain Preconditions & Outside-Parity Recovery:** Cropping is disabled under **Spillover** (where $`\deg Q_{B-1} \lt T - R`$ is permitted—whether <i>Q</i><sub><i>B</i>−1</sub> vanishes or not—and the intact-data identity $`P|_{\gamma \oplus V_t} = h_0^{\text{intact}} \oplus Q_{B-1}|_{\gamma \oplus V_t}`$ couples erased spillover data in $`[R, R + \text{spill}) \setminus [v, v + q)`$ to values of <i>h</i><sub>0</sub> outside Ω<sub><i>v</i></sub>) and under **affine shifts <i>γ</i> ≠ 0** (since Theorem 3.4's shifted-variable proof requires GF(2)-linearity $`\omega_{a \oplus b} = \omega_a \oplus \omega_b`$ and unshifted twiddles, whereas <i>γ</i> ≠ 0 gives $`\omega_a \oplus \omega_b = v(a \oplus b) \neq \omega_{a \oplus b}`$). Under Zero-Spillover full data+parity recovery with erased parities outside Ω<sub><i>v</i></sub>, because $`P|_{V_t} = h_0^{\text{intact}}`$ once all <i>K</i> data shards are recovered, outside erased parities are restored cleanly via one of five exact options: widening (<i>v</i>, <i>q</i>) to a single aligned covering subcoset $`\text{cov}_q \lt T`$ (when $`b + \lvert J(\text{cov})\rvert \le \text{cov}_q`$, keeping one bulk pass), direct barycentric accumulation when few outside parities exist, one small deferred cropped bulk pass $`I(T, q_{\text{out}})`$ over their covering subcoset $`[v_{\text{out}}, v_{\text{out}} + q_{\text{out}})`$ when $`q_{\text{out}} \lt T / 2`$, inline full-<i>T</i> <i>h</i><sub>0</sub> recovery when $`q_{\text{out}} \ge T / 2`$ or the outside-parity budget is exceeded, or masked parity re-encoding. *(See [code_details.md §4.3](code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates) for the GF(2⁸), `PhiLCH16`, and `PhiLCH32` realizations.)*

<a id="prop-deferred-shear"></a>
**Proposition 3.1 (Pure-GF(2⁸) Deferred-Shear Factorization for Cropped Bulk IFFT &amp; High-Rate Encode).** *Consider an unshifted Cantor domain (<i>γ</i> = 0, unit derivatives <i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1), choose integers $`0 \le \text{st}_0 \le \ell \le g`$, and split any displaced leaf or block shift index as $`\text{shift} = \text{hi} \oplus \text{lo}`$ with lo ∈ [0, 2<sup><i>g</i></sup>) and 2<sup><i>g</i></sup> ∣ hi. For each stage $`\text{st} \in [\text{st}_0, \ell - 1]`$, define the uniform upper-triangular shear operator $`\mathbf{U}_{\text{st}}(h) := I_{2^{\ell - 1 - \text{st}}} \otimes \begin{pmatrix} 1 & h \\ 0 & 1 \end{pmatrix} \otimes I_{2^{\text{st}}}`$ acting strictly on index bit st by $`(x, y) \mapsto (x \oplus h y,\; y)`$. Then the size-<i>q</i> = 2<sup><i>ℓ</i></sup> inverse LCH transform factors identically as:*

```math
I_\ell(\text{hi} \oplus \text{lo}) \;=\; \left(\prod_{\text{st}=\text{st}_0}^{\ell - 1} \mathbf{U}_{\text{st}}\!\big(\bar{s}_{\text{st}}(\omega_{\text{hi}})\big)\right) \circ I_\ell^{(\text{st}_0 \dots \ell - 1)}(\text{lo}) \circ I_\ell^{(0 \dots \text{st}_0 - 1)}(\text{hi} \oplus \text{lo}).
```

*Moreover, because every $`\mathbf{U}_{\text{st}}(\bar{s}_{\text{st}}(\omega_{\text{hi}}))`$ is linear and depends solely on hi, it commutes past scalar leaf weights <i>α<sub>m</sub></i> and factors outside the sum over every group of leaves (or blocks) sharing the same upper index hi:*

```math
\bigoplus_{\text{lo}} \alpha_{\text{lo}}\, I_\ell(\text{hi} \oplus \text{lo})\, \mathbf{y}_{\text{lo}} \;=\; \left(\prod_{\text{st}=\text{st}_0}^{\ell - 1} \mathbf{U}_{\text{st}}\!\big(\bar{s}_{\text{st}}(\omega_{\text{hi}})\big)\right)\!\left(\bigoplus_{\text{lo}} \alpha_{\text{lo}}\, I_\ell^{(\text{st}_0 \dots \ell - 1)}(\text{lo})\, I_\ell^{(0 \dots \text{st}_0 - 1)}(\text{hi} \oplus \text{lo})\, \mathbf{y}_{\text{lo}}\right).
```

*Proof.* By §3.3, the inverse Radix-2 butterfly with twiddle <i>w</i> acts on a pair (<i>x</i>′, <i>y</i>′)<sup>⊤</sup> via $`B_{\text{inv}}(w) = \begin{pmatrix} 1 \oplus w & w \\ 1 & 1 \end{pmatrix}`$. Direct matrix multiplication in characteristic 2 gives:

```math
\begin{pmatrix} 1 & h \\ 0 & 1 \end{pmatrix} \begin{pmatrix} 1 \oplus w & w \\ 1 & 1 \end{pmatrix} = \begin{pmatrix} 1 \oplus w \oplus h & w \oplus h \\ 1 & 1 \end{pmatrix} = B_{\text{inv}}(w \oplus h).
```

Because <i>γ</i> = 0 makes <i>a</i> ↦ <i>ω<sub>a</sub></i> and $`\bar{s}_{\text{st}}`$ both GF(2)-linear, every stage-st butterfly twiddle splits as $`\bar{s}_{\text{st}}(\omega_{\text{hi} \oplus \text{lo} \oplus i}) = \bar{s}_{\text{st}}(\omega_{\text{hi}}) \oplus \bar{s}_{\text{st}}(\omega_{\text{lo} \oplus i})`$, where $`h_{\text{st}} := \bar{s}_{\text{st}}(\omega_{\text{hi}})`$ is independent of <i>i</i> ∈ [0, <i>q</i>). Hence the full stage-st inverse operator factors as $`L_{\text{st}}(\text{hi} \oplus \text{lo}) = \mathbf{U}_{\text{st}}(h_{\text{st}})\, L_{\text{st}}(\text{lo})`$. For any higher stage st′ &gt; st, flipping bit st of <i>i</i> adds $`v_{\text{st}} \in V_{\text{st}'} = \ker \bar{s}_{\text{st}'}`$, leaving every stage-st′ twiddle $`\bar{s}_{\text{st}'}(\omega_{\text{lo} \oplus i})`$ invariant; thus $`L_{\text{st}'}(\text{lo})`$ acts identically across the two halves of bit st and commutes with $`\mathbf{U}_{\text{st}}(h_{\text{st}})`$. Distinct shears $`\mathbf{U}_{\text{st}}`$ and $`\mathbf{U}_{\text{st}'}`$ act on disjoint tensor factors and commute pairwise. Sliding all $`\mathbf{U}_{\text{st}}(h_{\text{st}})`$ ($`\text{st} = \text{st}_0, \dots, \ell - 1`$) left past all higher local stages and pulling the common linear operator outside the $`\alpha_{\text{lo}}`$-weighted group sum completes the proof. ■

- **Exact Pure-GF(2⁸) Group Regimes:** On canonical `PhiLCH16` and `PhiLCH32` bases, every $`\bar{s}_{\text{st}}(V_8) \subseteq \mathbb{F}_{2^8}`$ for st ∈ [0, 7] (`256`-shard groups, <i>g</i> = 8, st<sub>0</sub> = 0, 0 ≤ <i>ℓ</i> ≤ 8), so **all** local leaf stages 0 … <i>ℓ</i> − 1 execute purely in GF(2⁸). Moreover, because <i>V</i><sub>9</sub> = <i>V</i><sub>8</sub> ⊕ GF(2) <i>u</i> satisfies <i>s</i><sub>1</sub>(<i>u</i>) = <i>u</i><sup>2</sup> + <i>u</i> = <i>α</i> ∈ GF(2⁸) and every $`s_{\text{st}} \in \mathbb{F}_{2^8}[x]`$ (st ≥ 1) factors through <i>s</i><sub>1</sub>, we have $`\bar{s}_{\text{st}}(V_9) \subseteq \mathbb{F}_{2^8}`$ for every st ∈ [1, 8] (`512`-shard groups, <i>g</i> = 9, st<sub>0</sub> = 1, requiring 1 ≤ <i>ℓ</i> ≤ 9; note <i>q</i> = 1 / <i>ℓ</i> = 0 is excluded since stage `0` does not exist). In the 512-shard regime, stage `0` remains a full shifted stage (as <i>s</i><sub>0</sub>(<i>u</i>) = <i>u</i> ∉ GF(2⁸) at local shift `256`), while stages 1 … <i>ℓ</i> − 1 execute purely in GF(2⁸) and the higher-field GF(2¹⁶) / GF(2³²) shears amortize once per 256/<i>q</i> or 512/<i>q</i> leaves!
- **Unified High-Rate Systematic Encode Specialization:** Setting <i>q</i> = <i>T</i> (<i>ℓ</i> = <i>t</i>) and $`\alpha_{\text{lo}} \equiv 1`$ applies Proposition 3.1 directly to HighRate Zero-Spillover systematic encoding ($`h_0 = \mathrm{FFT}_T(\bigoplus_{\text{blk}=1}^{B-1} I_t(\text{blk}\cdot T)\, \mathbf{d}_{\text{blk}}, 0)`$): for <i>t</i> ∈ [2, 6], `256`-shard groups ($`g = 8, \text{st}_0 = 0`$) run all local stages 0 … <i>t</i> − 1 in pure GF(2⁸), while `512`-shard groups ($`g = 9, \text{st}_0 = 1`$) run a full shifted stage `0` followed by pure-GF(2⁸) stages 1 … <i>t</i> − 1, with one deferred upper shear applied per group. *(See [code_details.md §4.3](code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates).)*

---

## 4. Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`)

Let <i>n</i> := log<sub>2</sub>(<i>N</i><sub>par</sub>) ∈ [9, 16] be the active parent dimension (<i>N</i><sub>par</sub> = 2<sup><i>n</i></sup>). In a full radix-2 arithmetic cost model (counting general field multiplications per payload byte per stage before special-twiddle `0`/`1` shortcuts and pruning, where each butterfly multiplies one of two 2-byte symbols by a twiddle), a monolithic 16-bit LCH-FFT pays 3 GF(2⁸) multiplies per 4-byte butterfly pair = **0.75** GF(2⁸) muls/byte/stage across all <i>n</i> stages (or 1.00 muls/byte/stage without Karatsuba).

Cheetah's **`PhiLCH16`** algorithm exploits the quadratic Artin–Schreier tower GF(2¹⁶) = GF(2⁸)[<i>u</i>]/(<i>u</i><sup>2</sup> + <i>u</i> + <i>α</i>) to collapse **the theoretical maximum of 8 full stages** into pure GF(2⁸) arithmetic.

<a id="thm-subfield"></a>
### 4.1 Subfield-Stage Maximization Theorem (`PhiLCH16`)

**Theorem 4.1 (Subfield-Stage Maximization & Optimality).** *Let `cb`<sub>8</sub> = (<i>e</i><sub>0</sub>, …, <i>e</i><sub>7</sub>) be the byte Cantor basis of GF(2⁸), and define the ordered GF(2)-basis of GF(2¹⁶) = GF(2⁸)[<i>u</i>]/(<i>u</i><sup>2</sup> + <i>u</i> + <i>α</i>) (for **any** of the 128 trace-1 elements <i>α</i>) by:*

```math
v_j := e_j \quad (0 \le j \le 7), \qquad v_{8+j} := u \cdot e_j \quad (0 \le j \le 7).
```

*Then:*

**1. Rank–Nullity Upper Bound:** On any <i>n</i>-dimensional active parent subspace <i>V<sub>n</sub></i> (<i>n</i> ≤ 16), the GF(2)-linear map <i>s<sub>j</sub></i> : <i>V<sub>n</sub></i> → GF(2¹⁶) has exact kernel ker(<i>s<sub>j</sub></i>|<sub><i>V<sub>n</sub></i></sub>) = <i>V<sub>j</sub></i> (for <i>j</i> ≤ <i>n</i>). By rank–nullity, dim<sub>GF(2)</sub> im(<i>s<sub>j</sub></i>|<sub><i>V<sub>n</sub></i></sub>) = <i>n</i> − <i>j</i>. For all twiddles $`M_j(c) = \bar{s}_j(\omega_c)`$ of stage <i>j</i> (spanning both half-cosets via <i>w</i> and <i>w</i> ⊕ 1) to lie inside a <i>k</i>-dimensional subfield GF(2<sup><i>k</i></sup>), the image dimension must satisfy <i>n</i> − <i>j</i> ≤ <i>k</i>, i.e., **at most <i>k</i> = 8 stages** (specifically <i>j</i> ∈ [<i>n</i> − 8, <i>n</i> − 1]) can ever collapse into GF(2⁸).

**2. <i>φ</i><sub>8</sub>-Invariance & Seam Composition (<i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1):** Every subspace <i>V<sub>j</sub></i> (0 ≤ <i>j</i> ≤ 16) is <i>φ</i><sub>8</sub>-invariant (for <i>j</i> ≤ 8, <i>V<sub>j</sub></i> ⊆ GF(2⁸) is fixed pointwise; for <i>j</i> = 8 + <i>r</i>, <i>φ</i><sub>8</sub>(<i>u e<sub>k</sub></i>) = <i>u e<sub>k</sub></i> ⊕ <i>e<sub>k</sub></i> ∈ <i>V</i><sub>8+<i>r</i></sub> since <i>e<sub>k</sub></i> ∈ <i>V</i><sub>8</sub> ⊆ <i>V</i><sub>8+<i>r</i></sub>). Hence every vanishing polynomial satisfies <i>s<sub>j</sub></i>(<i>x</i>) ∈ GF(2⁸)[<i>x</i>]. Since <i>V</i><sub>8</sub> = GF(2⁸),

```math
s_8(x) = \prod_{z \in \mathbb{F}_{2^8}}(x - z) = x^{256} + x = \phi_8(x) \oplus x \implies s_8(a_0 + a_1 u) = a_1 \in \mathbb{F}_{2^8}.
```

For every <i>r</i> ∈ {0, …, 7}, the monic degree-2<sup>8+<i>r</i></sup> polynomial <i>s<sub>r</sub></i>(<i>s</i><sub>8</sub>(<i>x</i>)) vanishes on every <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> ∈ <i>V</i><sub>8+<i>r</i></sub> = <i>V</i><sub>8</sub> + <i>u V<sub>r</sub></i> (since <i>s</i><sub>8</sub>(<i>z</i>) = <i>a</i><sub>1</sub> ∈ <i>V<sub>r</sub></i> ⇒ <i>s<sub>r</sub></i>(<i>a</i><sub>1</sub>) = 0), so **<i>s</i><sub>8+<i>r</i></sub>(<i>x</i>) = <i>s<sub>r</sub></i>(<i>s</i><sub>8</sub>(<i>x</i>))** identically. Evaluating at <i>v</i><sub>8+<i>r</i></sub> = <i>u e<sub>r</sub></i> gives <i>ρ</i><sub>8+<i>r</i></sub> = <i>s<sub>r</sub></i>(<i>s</i><sub>8</sub>(<i>u e<sub>r</sub></i>)) = <i>s<sub>r</sub></i>(<i>e<sub>r</sub></i>) = 1, proving **<i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1** across all 16 stages despite the broken Artin–Schreier chain at <i>j</i> = 8! Furthermore, for **every** adjacent stage pair <i>j</i> ∈ {0, …, 14} (including the seam <i>j</i> = 7), since <i>ρ<sub>j</sub></i> = <i>ρ</i><sub><i>j</i>+1</sub> = 1 implies <i>s</i><sub><i>j</i>+1</sub>(<i>x</i>) = <i>s<sub>j</sub></i>(<i>x</i>)<sup>2</sup> + <i>s<sub>j</sub></i>(<i>x</i>), evaluating at <i>v</i><sub><i>j</i>+1</sub> immediately gives <i>s<sub>j</sub></i>(<i>v</i><sub><i>j</i>+1</sub>)<sup>2</sup> + <i>s<sub>j</sub></i>(<i>v</i><sub><i>j</i>+1</sub>) = <i>s</i><sub><i>j</i>+1</sub>(<i>v</i><sub><i>j</i>+1</sub>) = 1 ⇒ <i>s<sub>j</sub></i>(<i>v</i><sub><i>j</i>+1</sub>) ∈ {`0xBC`, `0xBD`} = GF(4) ∖ {0, 1}!

**3. Exact Attainment of All 8 Pure-GF(2⁸) Stages at Canonical <i>γ</i> = 0:** For every <i>x</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> ∈ <i>V<sub>n</sub></i> (9 ≤ <i>n</i> ≤ 16), we have <i>a</i><sub>1</sub> ∈ span(<i>e</i><sub>0</sub>, …, <i>e</i><sub><i>n</i>−9</sub>) = <i>V</i><sub><i>n</i>−8</sub>.
- *Outer band (<i>j</i> ∈ [8, <i>n</i> − 1]):* <i>s<sub>j</sub></i>(<i>x</i>) = <i>s</i><sub><i>j</i>−8</sub>(<i>s</i><sub>8</sub>(<i>x</i>)) = <i>s</i><sub><i>j</i>−8</sub>(<i>a</i><sub>1</sub>) ∈ GF(2⁸).
- *Middle band (<i>j</i> ∈ [<i>n</i> − 8, 7]):* Because <i>s<sub>j</sub></i> ∈ GF(2⁸)[<i>x</i>] commutes with <i>φ</i><sub>8</sub> and <i>V</i><sub><i>n</i>−8</sub> ⊆ <i>V<sub>j</sub></i>,

```math
\mathrm{Tr}_{16/8}\!\big(s_j(a_0 + a_1 u)\big) = \phi_8\!\big(s_j(x)\big) \oplus s_j(x) = s_j\!\big(\phi_8(x) \oplus x\big) = s_j(a_1) = 0 \implies s_j(x) \in \mathbb{F}_{2^8}.
```

*(For a translated domain <i>γ</i> ≠ 0, linearity adds <i>s<sub>j</sub></i>(<i>γ</i>), so stage <i>j</i> remains pure-GF(2⁸) if and only if <i>s<sub>j</sub></i>(<i>γ</i>) ∈ GF(2⁸). Within any collapsed subfield band, twiddles `0` and `1` remain their own zero-multiply classes alongside the 254 non-trivial subfield scalars.)* ■

### 4.2 Exact Stage Breakdown & Full Radix-2 Arithmetic Cost Model

Counting both collapsed bands for any active parent <i>N</i><sub>par</sub> = 2<sup><i>n</i></sup> (9 ≤ <i>n</i> ≤ 16):

```math
\underbrace{(n - 8)}_{\text{outer } j \in [8, n-1]} \;+\; \underbrace{\left(8 - (n - 8)\right)}_{\text{middle } j \in [n-8, 7]} \;=\; \mathbf{8 \text{ pure-}\mathbb{F}_{2^8}\text{ stages}} \qquad \text{and only } \mathbf{(n - 8)\text{ full }\mathbb{F}_{2^{16}}\text{ stages.}}
```

```mermaid
flowchart LR
    In["GF(2^16) Input (2-byte symbols)"] --> OutS["Outer Stages j = n-1..8 (n-8 stages): Pure GF(2^8), 2x Decoupled (0.50 mul/B)"]
    OutS --> MidS["Middle Stages j = 7..n-8 (16-n stages): Pure GF(2^8), 2x Decoupled (0.50 mul/B)"]
    MidS --> InnS["Inner Stages j = n-9..0 (n-8 stages): Full GF(2^16) 3-Mul Karatsuba (0.75 mul/B)"]
    InnS --> Out["GF(2^16) Output"]
```

Under the full radix-2 arithmetic cost model (GF(2⁸) multiplies per payload byte, before special-twiddle `0`/`1` shortcuts and pruning):
- **Generic 16-bit LCH (3-mul Karatsuba):** 0.75 <i>n</i> muls/byte (or 1.00 <i>n</i> without Karatsuba).
- **`PhiLCH16`:** 8(0.50) + (<i>n</i> − 8)(0.75) = **0.75 <i>n</i> − 2.0** muls/byte—a flat reduction of **2.0 GF(2⁸) multiplies per payload byte** (relative reduction 8 / (3<i>n</i>): **29.6%** at <i>n</i> = 9, **26.7%** at <i>n</i> = 10, **16.7%** at <i>n</i> = 16 vs. 3-mul generic LCH, and **37.5%–47.2%** vs. 4-mul LCH) while decoupling both byte planes across all 8 subfield stages.

### 4.3 `PhiLCH32`: Scaling to <i>N</i> = 16,777,216 = 2<sup>24</sup> via Symmetric `8 + 8 + 8` Double Subfield Collapse

For stripes exceeding 65,536 shards (65,536 &lt; <i>N</i> ≤ 16,777,216 = 2<sup>24</sup>), **`PhiLCH32`** lifts the same construction one rung higher in the iterated quadratic tower:

```math
\mathbb{F}_{2^8} \;\subset\; \mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha) \;\subset\; \mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta),
```

with canonical <i>α</i> = `0x20` and <i>β</i> = <i>α u</i> = `0x2000` (satisfying <i>δ</i>(<i>β</i>) = <i>u</i>, [Section 2.3](#sec-2-3)). General GF(2³²) constant multiplication nests two levels of pre-folded 3-mul Karatsuba (3 × 3 = 9 GF(2⁸) multiplies per 4-byte symbol, or 9 / 8 = **1.125** muls/byte/stage in the full radix-2 cost model).

**Canonical 24-Dimensional Evaluation Basis on <i>W</i><sub>24</sub> ⊂ GF(2³²):** Over the 24-dimensional evaluation subspace <i>W</i><sub>24</sub> = {<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> : <i>a<sub>i</sub></i> ∈ GF(2⁸)}, define:

```math
v_j = e_j, \qquad v_{8+j} = e_j \, u, \qquad v_{16+j} = e_j \, v \qquad (j = 0, \dots, 7).
```

Because <i>V</i><sub>8</sub> = GF(2⁸) and <i>V</i><sub>16</sub> = GF(2¹⁶), we have <i>s</i><sub>8</sub>(<i>x</i>) = <i>φ</i><sub>8</sub>(<i>x</i>) ⊕ <i>x</i> and <i>s</i><sub>16</sub>(<i>x</i>) = <i>φ</i><sub>16</sub>(<i>x</i>) ⊕ <i>x</i>, which act on <i>W</i><sub>24</sub> as pure coordinate shifts:

```math
s_8(a_0 + a_1 u + a_2 v) = a_1 + a_2 u \in \mathbb{F}_{2^{16}}, \qquad s_{16}(a_0 + a_1 u + a_2 v) = a_2 \in \mathbb{F}_{2^8}.
```

By the same vanishing-root argument as Theorem 4.1, **<i>s</i><sub>8+<i>r</i></sub> = <i>s<sub>r</sub></i> ∘ <i>s</i><sub>8</sub>** and **<i>s</i><sub>16+<i>r</i></sub> = <i>s<sub>r</sub></i> ∘ <i>s</i><sub>16</sub>** for all <i>r</i> ∈ [0, 7], which proves **<i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1** across all 24 stages (zero-multiply formal derivative even at <i>N</i> = 2<sup>24</sup>!) and universal GF(4) pairing across every adjacent stage pair <i>j</i> = 0, …, 22.

**Theorem 4.2 (Double Subfield Collapse for Every <i>n</i> ∈ [17, 24] at Canonical <i>γ</i> = 0).** *Inside any active parent <i>V<sub>n</sub></i> ⊆ <i>W</i><sub>24</sub> (17 ≤ <i>n</i> ≤ 24, <i>N</i><sub>par</sub> = 2<sup><i>n</i></sup>) with <i>γ</i> = 0, every point <i>x</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> ∈ <i>V<sub>n</sub></i> has <i>a</i><sub>2</sub> ∈ <i>V</i><sub><i>n</i>−16</sub> ⊆ GF(2⁸). By rank–nullity (dim im(<i>s<sub>j</sub></i>|<sub><i>V<sub>n</sub></i></sub>) = <i>n</i> − <i>j</i>), at most 8 stages can land in GF(2⁸) and at most 16 stages can land in GF(2¹⁶). Both bounds are attained with equality:*

1. **Top 8 stages (<i>j</i> ∈ [<i>n</i> − 8, <i>n</i> − 1]) — Pure GF(2⁸):** For <i>j</i> ∈ [16, <i>n</i> − 1], <i>s<sub>j</sub></i>(<i>x</i>) = <i>s</i><sub><i>j</i>−16</sub>(<i>a</i><sub>2</sub>) ∈ GF(2⁸); for <i>j</i> ∈ [<i>n</i> − 8, 15], <i>s<sub>j</sub></i>(<i>x</i>) = <i>s</i><sub><i>j</i>−8</sub>(<i>a</i><sub>1</sub> + <i>a</i><sub>2</sub> <i>u</i>) has imaginary part <i>s</i><sub><i>j</i>−8</sub>(<i>a</i><sub>2</sub>) = 0 since <i>a</i><sub>2</sub> ∈ <i>V</i><sub><i>n</i>−16</sub> ⊆ <i>V</i><sub><i>j</i>−8</sub>. All **8 stages** decouple into 4 independent 1-byte lanes (**0.50** muls/byte/stage).
2. **Middle 8 stages (<i>j</i> ∈ [<i>n</i> − 16, <i>n</i> − 9]) — Pure GF(2¹⁶):** For <i>j</i> ∈ [8, <i>n</i> − 9], <i>s<sub>j</sub></i>(<i>x</i>) = <i>s</i><sub><i>j</i>−8</sub>(<i>a</i><sub>1</sub> + <i>a</i><sub>2</sub> <i>u</i>) ∈ GF(2¹⁶); for <i>j</i> ∈ [<i>n</i> − 16, 7], <i>φ</i><sub>16</sub>(<i>s<sub>j</sub></i>(<i>x</i>)) ⊕ <i>s<sub>j</sub></i>(<i>x</i>) = <i>s<sub>j</sub></i>(<i>a</i><sub>2</sub>) = 0 since <i>a</i><sub>2</sub> ∈ <i>V</i><sub><i>n</i>−16</sub> ⊆ <i>V<sub>j</sub></i>, so <i>s<sub>j</sub></i>(<i>x</i>) ∈ GF(2¹⁶). All **8 stages** decouple into 2 independent 2-byte lanes (**0.75** muls/byte/stage).
3. **Bottom <i>n</i> − 16 stages (<i>j</i> ∈ [0, <i>n</i> − 17]) — Local GF(2³²):** Only **<i>n</i> − 16 ≤ 8** inner stages (covering blocks of at most 2<sup><i>n</i>−16</sup> ≤ 256 rows) execute full 9-mul GF(2³²) butterflies (**1.125** muls/byte/stage). *(As in Theorem 4.1, a shifted domain <i>γ</i> ≠ 0 preserves collapse at stage <i>j</i> iff <i>s<sub>j</sub></i>(<i>γ</i>) lies in that stage's subfield.)* ■

```mermaid
flowchart LR
    In["GF(2^32) Input (4-byte symbols)"] --> S8["Top 8 Stages j = n-1..n-8: Pure GF(2^8), 4x Decoupled (0.50 mul/B)"]
    S8 --> S16["Middle 8 Stages j = n-9..n-16: Pure GF(2^16), 2x Decoupled (0.75 mul/B)"]
    S16 --> S32["Bottom (n-16 <= 8) Stages j = n-17..0: Full GF(2^32) 9-Mul (1.125 mul/B)"]
    S32 --> Out["GF(2^32) Output"]
```

In the full radix-2 arithmetic cost model (before special-twiddle `0`/`1` shortcuts and pruning), this symmetric `8 + 8 + (n - 16)` collapse costs:

```math
8 \times 0.50 + 8 \times 0.75 + (n - 16) \times 1.125 = \mathbf{1.125\,n - 8.0\;\mathbb{F}_{2^8}\text{ muls/byte}}
```

—a flat saving of **8.0 GF(2⁸) multiplies per payload byte** versus generic 32-bit LCH (1.125 <i>n</i>): **19.0** vs. 27.0 muls/byte (**−29.6%**) at 2<sup>24</sup>, and **11.125** vs. 19.125 muls/byte (**−41.8%**) at 2<sup>17</sup>.

### 4.4 Zero-Log-Table Monic Subproduct-Tree Locator & Montgomery Batch Inversion

Over GF(2³²), a discrete-log table for FWHT would require 16 GiB. Instead, `PhiLCH32` constructs $`\Lambda(x) = \prod_{e \in \mathcal{E}}(x - \omega_e)`$ directly in the novel LCH basis via a **binary subproduct tree** (<i>O</i>(<i>E</i> log<sup>2</sup> <i>E</i>) scalar operations using LCH-FFT polynomial multiplication):

- **Dyadic-Coset Aligned Splits:** Whenever an erasure interval forms an aligned power-of-two coset <i>ω</i><sub>base</sub> ⊕ <i>V<sub>k</sub></i> of size 2<sup><i>k</i></sup>, its monic vanishing polynomial collapses immediately to the two-term novel-basis polynomial <i>s<sub>k</sub></i>(<i>x</i>) ⊕ <i>s<sub>k</sub></i>(<i>ω</i><sub>base</sub>), multiplying an accumulated locator in a single FFT + scalar tier-scale + IFFT.
- **Montgomery Batch Inversion ([Montgomery, 1987](#ref-montgomery1987)):** After evaluating Λ on survivors and Λ′ (via zero-multiply formal derivative) on erasures, any nonempty batch of <i>B</i><sub>inv</sub> ≥ 1 nonzero denominator elements <i>d</i><sub>0</sub>, …, <i>d</i><sub><i>B</i><sub>inv</sub>−1</sub> is inverted in one forward prefix-product pass and one backward pass using **1** recursive quadratic-norm inversion (GF(2³²) → GF(2¹⁶) → GF(2⁸)) per batch plus 3(<i>B</i><sub>inv</sub> − 1) multiplications.

### 4.5 Algebraic Comparison: $`\mathbb{F}_{2^{32}}`$ Quadratic Tower vs. Cubic $`\mathbb{F}_{2^{24}}`$ ($`16 \nmid 24`$)

At first glance, a 24-bit (3-byte) field GF(2²⁴) appears more compact than 32-bit GF(2³²) for covering 2<sup>24</sup> shards. However, the binary finite-field subfield lattice imposes a sharp structural tradeoff:

1. **Subfield Lattice Obstruction (16 ∤ 24):** A binary field GF(2<sup><i>b</i></sup>) contains GF(2<sup><i>k</i></sup>) as a subfield if and only if <i>k</i> ∣ <i>b</i>. Because 16 ∤ 24 (and 8 ∤ 12), **GF(2²⁴) has no intermediate GF(2¹⁶) subfield.** Above GF(2⁸), GF(2²⁴)/GF(2⁸) is an indivisible **degree-3 (cubic)** extension, e.g., GF(2⁸)[<i>w</i>]/(<i>w</i><sup>3</sup> + <i>ζ</i>) (since 3 ∣ (2<sup>8</sup> − 1) = 255 and $`\zeta \in \mathbb{F}_{2^8}^\times \setminus (\mathbb{F}_{2^8}^\times)^3`$).
2. **Full Radix-2 Byte-Lane Multiply Model at <i>n</i> = 24:** While a trace-aligned basis over GF(2²⁴) can collapse the top 8 stages into pure GF(2⁸) via $`\mathrm{Tr}_{\mathbb{F}_{2^{24}}/\mathbb{F}_{2^8}}(x) = x + x^{256} + x^{65536}`$, the absence of GF(2¹⁶) forces **all 16 remaining stages** (`st = 0..15`) to run full cubic GF(2²⁴) arithmetic (3 bytes/symbol, 6 bytes/butterfly pair):
   - **Cubic GF(2²⁴), direct 3 × 3:** 9/6 = 1.50 muls/B/stage ⇒ 8(0.50) + 16(1.50) = **28.0** GF(2⁸) byte-lane products/B.
   - **Cubic GF(2²⁴), 6-mul Karatsuba + 2 <i>ζ</i>-reductions:** 8/6 = 1.333 muls/B/stage ⇒ 8(0.50) + 16(1.333) = **25.33** GF(2⁸) byte-lane products/B.
   - **Cubic GF(2²⁴), 5-point Toom-3 evaluation-interpolation over GF(2⁸):** 5/6 = 0.833 idealized bilinear products/B/stage ⇒ 8(0.50) + 16(0.833) = 17.33 bilinear products/B *before* counting the mandatory non-binary linear evaluation, interpolation, and <i>w</i><sup>3</sup> + <i>ζ</i> reduction maps across all 16 stages (so 16 ∤ 24 rules out an intermediate GF(2¹⁶) subfield, though cubic-field performance remains a model-and-microarchitecture tradeoff rather than an unconditional impossibility).
   - **`PhiLCH32` (GF(2⁸) ⊂ GF(2¹⁶) ⊂ GF(2³²)):** symmetric `8 + 8 + 8` collapse ⇒ 8(0.50) + 8(0.75) + 8(1.125) = **19.0** GF(2⁸) byte-lane products/B in the full radix-2 cost model (before special-twiddle `0`/`1` shortcuts and pruning—including all tower reductions via pre-folded constants, zero evaluation/interpolation overhead, recursive quadratic norm inversion GF(2³²) → GF(2¹⁶) → GF(2⁸), and power-of-two 4-byte symbol alignment; see [code_details.md §2–§4](code_details.md#2-wire-formats-planar-working-layouts--precomputed-constant-tables) for SIMD packing, L2 strided staging, and NT egress engineering).

<a id="algo-08"></a>
### 4.6 Subfield-Factored GF(2<sup>32</sup>) Residual Recovery

When a `PhiLCH32` stripe (65,536 &lt; <i>N</i> ≤ 2<sup>24</sup>) loses only a small number of shards (<i>e<sub>D</sub></i> ≪ <i>R</i> erased data shards in direct barycentric recovery, or $`e = e_D + e_P \ll R`$ total erased shards in dual-Lagrange power-sum recovery), residual accumulation over GF(2³²) appears at first to require full 9-multiply GF(2³²) scalar-vector multiplications across all surviving data shards. On near-2<sup>16</sup> high-rate storage stripes, the intermediate subfield GF(2¹⁶) ⊂ GF(2³²) collapses nearly all of this work.

**Proposition 4.1 (Subfield-Factored GF(2³²) Residual Recovery).** *Consider `PhiLCH32` in unshifted HighRate Zero-Spillover mode (<i>γ</i> = 0) over the iterated Artin–Schreier tower $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta)`$, where <i>T</i> = 2<sup><i>t</i></sup> ≤ 2<sup>15</sup> = 32,768 and the 16-bit coordinate subspace <i>V</i><sub>16</sub> = GF(2¹⁶) satisfies <i>s<sub>t</sub></i>(<i>V</i><sub>16</sub>) ⊆ GF(2¹⁶) (which holds identically on the canonical `W_24` Cantor basis). Select <i>e<sub>D</sub></i> surviving parity rows $`r \in \mathcal{R} \subset [0, R)`$ and let <i>p</i> = <i>T</i> + <i>j</i> be the parent coordinate of any surviving bulk data shard <i>j</i> ∈ 𝒮. Whenever <i>p</i> &lt; 2<sup>16</sup> = 65,536:*
1. *Every coordinate <i>y<sub>r</sub></i> = <i>ω<sub>r</sub></i> ∈ <i>V<sub>t</sub></i> ⊂ GF(2¹⁶), data point $`z_j = \omega_{T+j} \in \mathbb{F}_{2^{16}}`$, and block-shift scalar <i>s<sub>t</sub></i>(<i>z<sub>j</sub></i>) ∈ GF(2¹⁶) lies strictly inside the intermediate subfield GF(2¹⁶). Therefore the condition <i>p</i> &lt; 65,536 is uniformly **sufficient** to guarantee that every systematic generator weight*

```math
G_{r, j} = \frac{s_t(z_j)}{y_r \oplus z_j} \;\in\; \mathbb{F}_{2^{16}}
```

   *is a 16-bit subfield scalar whose denominator inverts inside GF(2¹⁶) via quadratic norm reduction (GF(2¹⁶) → GF(2⁸), requiring zero GF(2³²) inversions on <i>p</i> &lt; 65,536; individual entries with <i>p</i> ≥ 65,536 can still land in GF(2¹⁶) sporadically, though not uniformly across all rows).*
2. *Over GF(2³²) = GF(2¹⁶) ⊕ GF(2¹⁶) <i>v</i>, multiplying any 4-byte GF(2³²) payload symbol <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>v</i> ($`a_0, a_1 \in \mathbb{F}_{2^{16}}`$) by a subfield scalar <i>w</i> ∈ GF(2¹⁶) decouples completely into two independent GF(2¹⁶) products:*

```math
(a_0 + a_1 v) \cdot w = (w \, a_0) + (w \, a_1)\, v,
```

   *costing **2 × 3 = 6 GF(2⁸) byte multiplies per 4 bytes** (1.50 muls/B) instead of 9 (2.25 muls/B)—a **−33.3% arithmetic reduction** with zero cross-half mixing.*
3. *Full 9-multiply GF(2³²) accumulation is needed at most for the $`K_{\text{tail}} := \max(0, K + T - 65{,}536)`$ surviving bulk shards with <i>p</i> ≥ 65,536. On near-2<sup>16</sup> high-rate stripes this tail is a tiny fraction (for example, 1.6% of shards at $`K = 65{,}537, R = 1{,}000`$ and 0.008% at $`K = 65{,}537, R = 4`$; by contrast, $`K_{\text{tail}} / K`$ grows with <i>K</i> and <i>T</i>, reaching 50.0% at $`K = 65{,}537, T = 32{,}768`$). Finally, an exact GF(2³²) post-solve recovers all erased shards from the accumulated residual rows: an <i>O</i>(<i>e<sub>D</sub></i><sup>2</sup>) scaled-Cauchy inverse for <i>e<sub>D</sub></i> data-only erasures in barycentric recovery, or a Vandermonde inverse for <i>e</i> = <i>e<sub>D</sub></i> + <i>e<sub>P</sub></i> total erasures in dual-Lagrange power-sum recovery (where surviving data and parity shards with <i>p</i> &lt; 65,536 likewise accumulate inside GF(2¹⁶)).* ■

*(See [code_details.md §4.3](code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates) for the 128 B + 64 B quarter-lane tail layout and portable fallback.)*

<a id="thm-transposed-cauchy"></a>
### 4.7 High-Rate Transposed Product-Tree Inverse Cauchy &amp; 1-Column Char-2 Derivative Normalization

In HighRate erasure decoding (Theorem 3.3) and HighRate Shard-EC Path B recovery (Section 6.4), recovering <i>b</i> erased or dirty data shards scattered across many distinct bulk blocks via standard Alg 5 evaluates <i>Z</i><sub>0</sub> and $`\Lambda'_{\text{red}}`$ on every dirty bulk block or size-<i>q</i> subcoset—costing $`O(n_{\text{dirty}} \cdot q \log q)`$ transform work even when each dirty subcoset holds only one target shard. When $`n_{\text{dirty}} \gg \log b`$, transposing the evaluation operator into a **binary product-tree inverse Cauchy transform** <i>U</i><sup>⊤</sup> evaluates all <i>b</i> target shards simultaneously in <i>O</i>(<i>q</i> log <i>q</i> + <i>b</i> log<sup>2</sup> <i>b</i>) operations and eliminates all bulk derivative FFTs via a single characteristic-2 scalar pass.

**Theorem 4.3 (Transposed Spectral <i>U</i><sup>⊤</sup> Recovery &amp; 1-Column Characteristic-2 Derivative Normalization).** *On an unshifted unit-derivative Cantor domain (<i>γ</i> = 0, <i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1), let $`E = \{x_0, \dots, x_{b-1}\}`$ be the <i>b</i> ≥ 1 erased or dirty data coordinates, let Ω<sub><i>v</i></sub> = <i>ω<sub>v</sub></i> ⊕ <i>V<sub>ℓ</sub></i> (<i>q</i> = 2<sup><i>ℓ</i></sup>, <i>b</i> ≤ <i>q</i> ≤ <i>T</i>) be an aligned Block-0 subcoset, and let <i>O</i> ⊆ Ω<sub><i>v</i></sub> (|<i>O</i>| ≥ <i>b</i>) be the observed clean parity points inside Ω<sub><i>v</i></sub> (disjoint from <i>E</i>). Define the monic polynomials:*

```math
P(x) := \prod_{i=0}^{b-1} (x \oplus x_i), \qquad D(x) := \prod_{u \in O} (x \oplus u), \qquad C(x) := \prod_{w \in \Omega_v \setminus O} (x \oplus w),
```

*so that $`D(x) C(x) = s_\ell(x \oplus \omega_v)`$ identically in <b>F</b>[<i>x</i>]. For any vector $`\eta \in \mathbb{F}^q`$ supported on <i>O</i>, define the **transposed spectral operator** $`U^\top : \mathbb{F}^q \to \mathbb{F}^b`$ by:*

```math
(U^\top \eta)_i \;:=\; \sum_{u \in O} \eta_u \, \frac{P(u)}{u \oplus x_i} \qquad (0 \le i \lt b).
```

*Then:*

1. **Exact Target Magnitude Recovery (Uniform Bulk &amp; Spillover):** *Let <i>R<sub>u</sub></i> be the observed clean parity residual on <i>u</i> ∈ <i>O</i> ($`R_u = h_0(u) \oplus P_{\text{code}}(u)`$ in HighRate Zero-Spillover Alg 5, or <i>R<sub>u</sub></i> = Syn[<i>r</i>] / <i>R</i>(<i>r</i>) in Shard-EC HighRate Path B using Section 5.3's parity row factor <i>R</i>(<i>r</i>)), and set $`\eta_u^{\text{pay}} := R_u \, C(u)`$ for <i>u</i> ∈ <i>O</i> (0 outside <i>O</i>). Then every target data symbol <i>E<sub>i</sub></i> satisfies:*

```math
E_i \;=\; \frac{1}{\mathrm{tf}(x_i) \cdot \big(P'(x_i) / D(x_i)\big)} \cdot \big(U^\top \eta^{\text{pay}}\big)_i \qquad (0 \le i \lt b),
```

   *where $`\mathrm{tf}(x_i) = s_t(x_i)`$ in HighRate Zero-Spillover, and in HighRate Spillover $`\mathrm{tf}(x_i) = s_t(x_i) / Q_d(x_i)`$ on bulk data shards and $`\mathrm{tf}(x_i) = 1 / Q'_d(x_i)`$ on Block-0 spillover data shards (matching Section 5.3's column factor <i>C</i>(<i>d</i>)).*

2. **1-Column Characteristic-2 Derivative Normalization (Zero Bulk Derivative FFTs):** *Form the single scalar vector $`\eta_u^{(0)} := \sqrt{C(u) / P(u)}`$ on <i>u</i> ∈ <i>O</i> (0 outside <i>O</i>, computed via recursive 1-multiply tower square root). Applying <i>U</i><sup>⊤</sup> once to the scalar column <i>η</i><sup>(0)</sup> yields every normalization ratio simultaneously:*

```math
\Big(\big(U^\top \eta^{(0)}\big)_i\Big)^2 \;=\; \frac{P'(x_i)}{D(x_i)} \qquad (0 \le i \lt b).
```

3. **Recursive <i>O</i>(<i>q</i> log <i>q</i> + <i>b</i> log<sup>2</sup> <i>b</i>) Binary Product-Tree Evaluation via Shift-Interpolation Symmetry:** *Partition $`E = E_L \sqcup E_R`$ into balanced halves at an internal tree node with parent grid $`\Omega = \omega_v \oplus V_{k_g}`$ (<i>g</i> = 2<sup><i>k<sub>g</sub></i></sup>), sibling polynomials <i>P</i> = <i>P<sub>L</sub></i> <i>P<sub>R</sub></i>, and child grid sizes $`f_L = 2^{k_L} := 2^{\lceil \log_2 \lvert E_L \rvert \rceil}`$ and $`f_R = 2^{k_R} := 2^{\lceil \log_2 \lvert E_R \rvert \rceil}`$ (so <i>f<sub>L</sub></i>, <i>f<sub>R</sub></i> ∣ <i>g</i>, |<i>E<sub>L</sub></i>| ≤ <i>f<sub>L</sub></i>, and |<i>E<sub>R</sub></i>| ≤ <i>f<sub>R</sub></i>). Write <i>F<sub>f</sub></i>(<i>a</i>) and <i>I<sub>f</sub></i>(<i>a</i>) for size-<i>f</i> forward and inverse LCH transforms at shift <i>a</i>. Then restricting <i>η</i> to child <i>L</i> (and symmetrically to <i>R</i> with <i>P<sub>L</sub></i>, <i>f<sub>R</sub></i>, <i>k<sub>R</sub></i>) satisfies:*

```math
\eta_L \;=\; (\eta \cdot P_R)\big|_{\omega_v \oplus V_{k_L}} \;\oplus\; F_{f_L}(v)\!\left(\bigoplus_{\substack{\delta = f_L \\ f_L \mid \delta}}^{g - f_L} I_{f_L}(v \oplus \delta)\, (\eta \cdot P_R)\big|_{\omega_{v \oplus \delta} \oplus V_{k_L}}\right).
```

   *Given precomputed <i>C</i>(<i>u</i>), <i>P</i>(<i>u</i>) on <i>O</i>, both sibling polynomial extension and the recursive <i>U</i><sup>⊤</sup> evaluation execute in <i>O</i>(<i>q</i> log <i>q</i> + <i>b</i> log<sup>2</sup> <i>b</i>) field operations.*

*Proof.*
- **Part 1:** For every clean observed parity <i>u</i> ∈ <i>O</i>, the unified scaled-Cauchy relation (§5.3) gives $`R_u = \sum_{j=0}^{b-1} \frac{\mathrm{tf}(x_j)\, E_j}{u \oplus x_j}`$. Define the polynomial $`H(t) := P(t) \sum_{j=0}^{b-1} \frac{\mathrm{tf}(x_j)\, E_j}{t \oplus x_j}`$, which satisfies $`\deg H \le b - 1 \lt \lvert O \rvert = \deg D`$, <i>H</i>(<i>u</i>) = <i>P</i>(<i>u</i>) <i>R<sub>u</sub></i> on every <i>u</i> ∈ <i>O</i> (<i>O</i> ∩ <i>E</i> = ∅), and $`H(x_i) = P'(x_i)\, \mathrm{tf}(x_i)\, E_i`$ on every <i>x<sub>i</sub></i> ∈ <i>E</i>. Differentiating $`D(t) C(t) = s_\ell(t \oplus \omega_v)`$ with <i>s</i>′<sub><i>ℓ</i></sub> ≡ 1 at any root <i>u</i> ∈ <i>O</i> of <i>D</i> gives <i>D</i>′(<i>u</i>) <i>C</i>(<i>u</i>) = 1 ⇒ 1 / <i>D</i>′(<i>u</i>) = <i>C</i>(<i>u</i>). Lagrange-interpolating <i>H</i>(<i>t</i>) on the |<i>O</i>| roots of <i>D</i>(<i>t</i>) and evaluating at <i>x<sub>i</sub></i> ∈ <i>E</i> therefore yields $`P'(x_i)\, \mathrm{tf}(x_i)\, E_i = H(x_i) = D(x_i) \sum_{u \in O} \frac{R_u C(u) P(u)}{u \oplus x_i} = D(x_i)\,(U^\top \eta^{\text{pay}})_i`$—never dividing by <i>C</i>(<i>x<sub>i</sub></i>), so the identity holds uniformly for every target <i>x<sub>i</sub></i> ∈ <i>E</i> disjoint from <i>O</i>, including both bulk targets and Block-0 spillover data targets (whether they lie inside or outside Ω<sub><i>v</i></sub>).
- **Part 2:** Using the same identity <i>C</i>(<i>u</i>) = 1 / <i>D</i>′(<i>u</i>) (<i>u</i> ∈ <i>O</i>) and applying Freshman's Dream in characteristic 2 to $`(U^\top \eta^{(0)})_i`$ yields:

```math
\Big(\big(U^\top \eta^{(0)}\big)_i\Big)^2 \;=\; \sum_{u \in O} \frac{C(u)}{P(u)} \cdot \frac{P(u)^2}{(u \oplus x_i)^2} \;=\; \sum_{u \in O} \frac{P(u)}{D'(u)\,(u \oplus x_i)^2}.
```

  Now consider the rational function $`r(t) := \frac{P(t)}{D(t)(t \oplus x_i)^2}`$. Because <i>P</i>(<i>x<sub>i</sub></i>) = 0, write $`P(t) = (t \oplus x_i) Q(t)`$ with <i>Q</i>(<i>x<sub>i</sub></i>) = <i>P</i>′(<i>x<sub>i</sub></i>), so $`r(t) = \frac{Q(t)}{D(t)(t \oplus x_i)}`$ has degree $`\deg Q = b - 1 \lt \lvert O \rvert + 1 - 1 = \deg(D(t)(t \oplus x_i)) - 1`$ (as |<i>O</i>| ≥ <i>b</i>). Therefore the sum of all residues of <i>r</i>(<i>t</i>) over <b>F</b> vanishes. Its poles are simple at <i>t</i> = <i>u</i> ∈ <i>O</i> (residue $`\frac{P(u)}{D'(u)(u \oplus x_i)^2}`$) and simple at <i>t</i> = <i>x<sub>i</sub></i> (residue $`\frac{Q(x_i)}{D(x_i)} = \frac{P'(x_i)}{D(x_i)}`$); in characteristic 2, equating the sum of residues to zero gives $`\sum_{u \in O} \frac{P(u)}{D'(u)(u \oplus x_i)^2} = \frac{P'(x_i)}{D(x_i)}`$.
- **Part 3:** For any <i>x<sub>i</sub></i> ∈ <i>E<sub>L</sub></i>, the quotient $`h(u) := P_L(u) / (u \oplus x_i)`$ is a polynomial of degree |<i>E<sub>L</sub></i>| − 1 &lt; <i>f<sub>L</sub></i>. Hence its evaluations on every subcoset $`\omega_{v \oplus \delta} \oplus V_{k_L}`$ (<i>f<sub>L</sub></i> ∣ <i>δ</i>) are determined from $`h|_{\omega_v \oplus V_{k_L}}`$ by $`h|_{\delta} = M_\delta \, h|_0`$, where <i>M</i><sub>0</sub> = <i>I</i><sub><i>f<sub>L</sub></i></sub> for <i>δ</i> = 0 and $`M_\delta := F_{f_L}(v \oplus \delta) I_{f_L}(v)`$ for $`\delta \in \{f_L, 2 f_L, \dots, g - f_L\}`$. By unit-derivative Lagrange interpolation on <i>ω<sub>v</sub></i> ⊕ <i>V</i><sub><i>k<sub>L</sub></i></sub> ($`k_L := \log_2 f_L`$, <i>γ</i> = 0), entry (<i>r</i>, <i>s</i>) of <i>M<sub>δ</sub></i> for <i>δ</i> ≠ 0 is:

```math
(M_\delta)_{r, s} \;=\; \frac{s_{k_L}(\omega_{v \oplus \delta \oplus r} \oplus \omega_v)}{\omega_{v \oplus \delta \oplus r} \oplus \omega_{v \oplus s}} \;=\; \frac{s_{k_L}(\omega_\delta)}{\omega_\delta \oplus \omega_{r \oplus s}} \;=\; (M_\delta)_{s, r} \;=\; \big(F_{f_L}(v)\, I_{f_L}(v \oplus \delta)\big)_{s, r}.
```

  Thus $`M_\delta^\top = F_{f_L}(v)\, I_{f_L}(v \oplus \delta)`$ identically for <i>δ</i> ≠ 0 (in fact $`M_\delta = M_\delta^\top = M_\delta^{-1}`$ is a symmetric involution, alongside $`M_0^\top = I_{f_L}`$). Taking the adjoint in $`(U^\top \eta)_i = \sum_{\delta} \langle (\eta P_R)|_{\delta},\; M_\delta h|_0 \rangle = \langle \sum_{\delta} M_\delta^\top (\eta P_R)|_{\delta},\; h|_0 \rangle`$ and factoring <i>F</i><sub><i>f<sub>L</sub></i></sub>(<i>v</i>) outside the <i>δ</i> ≥ <i>f<sub>L</sub></i> sum yields the exact restriction formula. Because $`\deg P_L = \lvert E_L \rvert \le f_L`$ is monic, sibling evaluations <i>P<sub>L</sub></i> on Ω extend from <i>f<sub>L</sub></i> to <i>g</i> via $`F_{f_L}(v \oplus \delta) I_{f_L}(v)`$ (XORing the constant <i>s</i><sub><i>k<sub>L</sub></i></sub>(<i>ω<sub>δ</sub></i>) when |<i>E<sub>L</sub></i>| = <i>f<sub>L</sub></i>). With balanced splits $`f_J = 2^{\lceil \log_2 \lvert E_J \rvert \rceil}`$, the root level shrinks <i>q</i> → <i>O</i>(<i>b</i>) in <i>O</i>(<i>q</i> log <i>b</i>) ≤ <i>O</i>(<i>q</i> log <i>q</i>) operations and the remaining <i>O</i>(log <i>b</i>) levels sum to <i>O</i>(<i>b</i> log<sup>2</sup> <i>b</i>) operations for both sibling extension and <i>U</i><sup>⊤</sup> evaluation. ■

*(See [code_details.md §4.3](code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates) for the bounded-stack `PhiLCH32` product-tree realization with on-the-fly small-subtree recomputation, and [code_details.md §5.4](code_details.md#54-repair-path-selection-sub-tiling--slab-lifecycle) for its `Shard-EC` High-Rate Path B realization across all three LCH families.)*

---

## 5. Shard-Level Errors-and-Erasures: GRS Duals, Syndrome-Only Equivalence & Fast Syndrome Extraction

Sections 1–4 constructed systematic MDS **erasure** codes where lost shard indices are known. In storage scrubbing, silent bit-rot self-healing, and archival verification, corrupted shards arrive at **unknown** indices alongside known erasures—solved directly over the **exact same wire formats** with zero extra parity bytes.

### 5.1 Bounded-Distance MDS Decoding Contract ($`d_{\min} = R + 1`$)

Because every Cheetah code is MDS of length <i>N</i> = <i>K</i> + <i>R</i> and dimension <i>K</i>, the Singleton bound holds with equality: every pair of distinct codewords differs in at least

```math
d_{\min} = N - K + 1 = R + 1
```

shard positions, where **shard-level Hamming distance** between two <i>S</i>-byte stripes counts the cardinality of the **union of differing shard indices across all symbol lanes**. Suppose a valid codeword $`\mathbf{c} = (D_0, \dots, D_{K-1}, P_0, \dots, P_{R-1})`$ is transmitted, <i>s</i> shards at known indices ℐ<sub>er</sub> are erased, and <i>e</i><sub>true</sub> unknown surviving shards at indices ℰ<sub>true</sub> ⊆ [0, <i>N</i>) ∖ ℐ<sub>er</sub> suffer arbitrary byte corruption $`\mathbf{\Delta}_{\text{true}}`$ (each <i>i</i> ∈ ℰ<sub>true</sub> nonzero on at least one symbol lane).

**Theorem 5.1 (Bounded-Distance Uniqueness & Outside-Radius Semantics).**
1. **Exactness Inside Radius (2 <i>e</i><sub>true</sub> + <i>s</i> ≤ <i>R</i>, <i>R</i> ≥ 1):** Puncturing the code to the <i>N</i> − <i>s</i> surviving coordinates yields an MDS code of minimum distance <i>d</i>′<sub>min</sub> = <i>d</i><sub>min</sub> − <i>s</i> = <i>R</i> − <i>s</i> + 1. Because the **closed** shard-level Hamming balls of radius <i>e</i><sub>max</sub> := ⌊(<i>R</i> − <i>s</i>)/2⌋ around distinct punctured codewords are pairwise disjoint (2 <i>e</i><sub>max</sub> ≤ <i>R</i> − <i>s</i> &lt; <i>d</i>′<sub>min</sub>, including <i>e</i><sub>max</sub> = 0), there is a **unique** codeword within radius <i>e</i><sub>max</sub> of the received surviving stripe—namely <b>c</b> itself. Bounded-distance decoding therefore recovers <b>c</b> bit-for-bit across all <i>S</i> bytes and identifies ℰ<sub>true</sub> deterministically.
2. **Outside-Radius Behavior (<i>s</i> &gt; <i>R</i>, <i>R</i> = 0, or 2 <i>e</i><sub>true</sub> + <i>s</i> &gt; <i>R</i>):**
   - If <i>s</i> &gt; <i>R</i>, insufficient surviving shards exist to determine a codeword (unrecoverable erasure count); at <i>R</i> = 0 with <i>s</i> = 0, no error-detection redundancy exists.
   - When <i>R</i> &gt; 0, <i>s</i> ≤ <i>R</i>, and 2 <i>e</i><sub>true</sub> + <i>s</i> &gt; <i>R</i>, the received surviving stripe either lies outside every closed radius-<i>e</i><sub>max</sub> codeword ball (detected as uncorrectable with zero mutation) or lies within distance ≤ <i>e</i><sub>max</sub> of a *different* valid codeword, to which any bounded-distance decoder converges.
   - *Concrete 1 + 2 Counterexample:* For the (3, 1) repetition code $`\mathcal{C} = \{(x, x, x)\}`$ (<i>K</i> = 1, <i>R</i> = 2, <i>d</i><sub>min</sub> = 3) starting from $`\mathbf{c} = (0, 0, 0)`$: receiving (1, 1, erased) (<i>e</i><sub>true</sub> = 2, <i>s</i> = 1, 2 <i>e</i><sub>true</sub> + <i>s</i> = 5 &gt; 2) sits at distance 0 from valid codeword (1, 1, 1) and decodes to (1, 1, 1) with 0 errors; receiving (1, 1, 0) (<i>e</i><sub>true</sub> = 2, <i>s</i> = 0) sits at distance 1 ≤ <i>e</i><sub>max</sub> = 1 from (1, 1, 1) and repairs shard 2 to `1`. ■

### 5.2 Theorem 5.2 — Syndrome-Only Equivalence ($`H_P \, \mathrm{Syn} = H \, E`$)

A linear (<i>N</i>, <i>K</i>) code over <b>F</b> is **Generalized Reed–Solomon** GRS<sub><i>K</i></sub>(<b><i>ξ</i></b>, <b>g</b>) if every codeword satisfies <i>c<sub>i</sub></i> = <i>g<sub>i</sub></i> <i>f</i>(<i>ξ<sub>i</sub></i>) for some deg <i>f</i> &lt; <i>K</i>, distinct evaluation points $`\xi_0, \dots, \xi_{N-1} \in \mathbb{F}`$, and nonzero column multipliers <i>g<sub>i</sub></i> ∈ <b>F</b><sup>×</sup>. Its **dual code** is the **row space** of the parity-check matrix $`H \in \mathbb{F}^{R \times N}`$, which is itself GRS<sub><i>R</i></sub>(<b><i>ξ</i></b>, <b>v</b>) with entries:

```math
H_{t, i} = v_i \, \xi_i^t \qquad (0 \le t \lt R, \; 0 \le i \lt N), \qquad v_i = \frac{1}{g_i \, W'(\xi_i)}, \qquad W(x) := \prod_{j=0}^{N-1} (x - \xi_j).
```

*Proof of GRS Duality:* For any deg <i>f</i> &lt; <i>K</i> and 0 ≤ <i>t</i> &lt; <i>R</i>, the polynomial <i>x<sup>t</sup></i> <i>f</i>(<i>x</i>) has degree ≤ <i>K</i> + <i>R</i> − 2 = <i>N</i> − 2 &lt; deg <i>W</i>. Expanding <i>x<sup>t</sup></i> <i>f</i>(<i>x</i>) by Lagrange interpolation on {<i>ξ</i><sub>0</sub>, …, <i>ξ</i><sub><i>N</i>−1</sub>} and reading the coefficient of <i>x</i><sup><i>N</i>−1</sup> (which vanishes since deg &lt; <i>N</i> − 1) yields the Lagrange residue identity $`\sum_{i=0}^{N-1} \xi_i^t f(\xi_i) / W'(\xi_i) = 0`$, i.e., $`\sum_{i=0}^{N-1} (v_i \xi_i^t)(g_i f(\xi_i)) = 0`$. Because the Vandermonde rows have rank <i>R</i> = <i>N</i> − <i>K</i>, they span the exact dual code. ■

Let the received stripe (with known-erased shards set to zero) be $`(\tilde{D}, \tilde{P}) = (D \oplus E_D, P \oplus E_P)`$, where <b>E</b><sub>comb</sub> = (<i>E<sub>D</sub></i>, <i>E<sub>P</sub></i>) is the combined error-plus-erasure vector (equal to <i>D<sub>j</sub></i> or <i>P<sub>r</sub></i> on ℐ<sub>er</sub>, $`\Delta_{\text{true}}[j]`$ on ℰ<sub>true</sub>, and 0 elsewhere). Define the raw systematic residual (**syndrome buffer**) by one systematic encode pass:

```math
\mathrm{Syn}[r] := \mathrm{encode}(\tilde{D})[r] \oplus \tilde{P}[r] = \left(\bigoplus_{j=0}^{K-1} G_{r, j} \, E_D[j]\right) \oplus E_P[r] \qquad (0 \le r \lt R).
```

**Theorem 5.2 (Syndrome-Only Equivalence).** *For every systematic linear code over a characteristic-2 field with parity-check matrix <i>H</i> = [<i>H<sub>D</sub></i> ∣ <i>H<sub>P</sub></i>] and systematic generator $`[I_K \mid G_{\text{sys}}^\top]^\top`$, the full-stripe algebraic syndrome $`H \cdot \mathbf{E}_{\text{comb}}`$ depends strictly on the <i>R</i> parity rows of Syn:*

```math
H_P \cdot \mathrm{Syn} = H \cdot \mathbf{E}_{\text{comb}}.
```

*In particular, whenever <i>H</i> is an affine GRS parity-check matrix <i>H</i><sub><i>t</i>, <i>i</i></sub> = <i>v<sub>i</sub></i> <i>ξ<sub>i</sub></i><sup><i>t</i></sup> (0 ≤ <i>t</i> &lt; <i>R</i>), evaluating the <i>t</i>-th row gives the moment expansion:*

```math
S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \, \xi_{K+r}^t \, \mathrm{Syn}[r] \qquad (0 \le t \lt R).
```

*(Note: Projective <i>R</i> = 2 RAID-6 uses an ∞ column with <i>H<sub>P</sub></i> = <i>I</i><sub>2</sub> rather than affine GRS moments; when <i>s</i> = 0 it is solved directly in <i>O</i>(1) via discrete-log ratio, and when <i>s</i> &gt; 0 we have <i>e</i><sub>max</sub> = ⌊(2 − <i>s</i>)/2⌋ = 0, bypassing error location.)*

*Proof.* Every systematic codeword (<i>D</i>, <i>G</i><sub>sys</sub> <i>D</i>) lies in ker <i>H</i>, so <i>H<sub>D</sub></i> <i>D</i> ⊕ <i>H<sub>P</sub></i> <i>G</i><sub>sys</sub> <i>D</i> = 0 for all $`D \in \mathbb{F}^K`$, giving <i>H<sub>D</sub></i> = <i>H<sub>P</sub></i> <i>G</i><sub>sys</sub> in characteristic 2. Left-multiplying Syn = <i>G</i><sub>sys</sub> <i>E<sub>D</sub></i> ⊕ <i>E<sub>P</sub></i> by <i>H<sub>P</sub></i> yields:

```math
H_P \cdot \mathrm{Syn} = H_P G_{\text{sys}} E_D \oplus H_P E_P = H_D E_D \oplus H_P E_P = H \cdot \mathbf{E}_{\text{comb}}.
```

Evaluating row <i>t</i> of <i>H<sub>P</sub></i> yields $`S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \xi_{K+r}^t \mathrm{Syn}[r]`$. ■

Computing all <i>R</i> GRS syndromes (<i>S</i><sub>0</sub>, …, <i>S</i><sub><i>R</i>−1</sub>) therefore never re-reads the <i>K</i> data shards after forming Syn, and Syn ≡ 0 on an intact stripe (<i>s</i> = 0) certifies validity in one pass.

### 5.3 Exact GRS Descriptors Across All Algebraic Code Families ($`N = 2 \dots 2^{24}`$)

Every canonical Cheetah wire format is an exact affine GRS code (or projective <i>R</i> = 2 extension for RAID-6) over its native field:

| Algebraic Code Family | Evaluation Points <i>ξ<sub>i</sub></i> | Dual Weights <i>v<sub>i</sub></i> | Systematic Generator <i>G</i><sub><i>r</i>, <i>d</i></sub> |
| :--- | :--- | :--- | :--- |
| **RAID-5 (<i>R</i> = 1)** | Single parity check <i>H</i> = [1, …, 1] | <i>v<sub>i</sub></i> = 1 | <i>G</i><sub>0, <i>d</i></sub> = 1 |
| **Projective RAID-6 (GF(2⁸), <i>R</i> = 2)** | <i>ξ<sub>j</sub></i> = <i>g<sup>j</sup></i> (<i>g</i> = `0x03`), <i>ξ<sub>K</sub></i> = 0, <i>ξ</i><sub><i>K</i>+1</sub> = ∞ | Projective <i>H</i> with rows [1, …, 1, 1, 0] and [1, …, <i>g</i><sup><i>K</i>−1</sup>, 0, 1] | <i>G</i><sub>0, <i>d</i></sub> = 1, <i>G</i><sub>1, <i>d</i></sub> = `0x03`<sup><i>d</i></sup> |
| **Normalized Cauchy (GF(2⁸) <i>R</i> ≥ 3; GF(2¹⁶) <i>R</i> ≥ 2)** | <i>ξ<sub>j</sub></i> = <i>ι</i>(<i>j</i>) (<i>j</i> &lt; <i>K</i>), <i>ξ</i><sub><i>K</i>+<i>r</i></sub> = <i>ι</i>(<i>K</i> + <i>r</i>) | $`v_j = \dfrac{\xi_K \oplus \xi_j}{B(\xi_j)}`$, $`v_{K+r} = \dfrac{\xi_K}{\xi_{K+r}\, B'(\xi_{K+r})}`$ ($`B(z) = \prod_{u=0}^{R-1}(z \oplus \xi_{K+u})`$) | $`C'_{r, d} = \dfrac{\xi_{K+r}(\xi_K \oplus \xi_d)}{\xi_K(\xi_{K+r} \oplus \xi_d)}`$ |
| **LCH Families (GF(2⁸), `PhiLCH16`, `PhiLCH32`)** | <i>ξ<sub>i</sub></i> = <i>ω</i><sub>coord(<i>i</i>)</sub> (canonical <i>γ</i> = 0; `0` at parity `0` in HR, data `0` in LR) | $`v_i = Z_{\text{punc}}(\xi_i) / \kappa_n`$ (**<i>v<sub>i</sub></i> ≡ 1** when $`\mathcal{I}_{\text{punc}} = \emptyset`$ and <i>κ<sub>n</sub></i> = 1!) | Closed-form &amp; dyadic formulas below |

**Derivations of Dual Weights:**
- *Normalized Cauchy:* Let $`B(z) = \prod_{u=0}^{R-1}(z \oplus \xi_{K+u})`$. For any 0 ≤ <i>t</i> &lt; <i>R</i>, Lagrange-interpolating <i>z<sup>t</sup></i> on the <i>R</i> roots of <i>B</i>(<i>z</i>) gives $`z^t = \sum_{r=0}^{R-1} \xi_{K+r}^t \frac{B(z)}{(z \oplus \xi_{K+r}) B'(\xi_{K+r})}`$. Evaluating at <i>z</i> = <i>ξ<sub>d</sub></i> and multiplying both sides by (<i>ξ<sub>K</sub></i> ⊕ <i>ξ<sub>d</sub></i>) / <i>B</i>(<i>ξ<sub>d</sub></i>) immediately gives $`\sum_{r=0}^{R-1} v_{K+r} \xi_{K+r}^t C'_{r, d} = v_d \xi_d^t`$, confirming <i>H<sub>P</sub></i> <i>C</i>′ = <i>H<sub>D</sub></i>.
- *LCH Families:* Factoring the parent vanishing polynomial across the disjoint partition of [0, <i>N</i><sub>par</sub>) into active wire points, shortened zeros, and punctured slots gives $`s_n(x) = W(x)\, Z_{\text{short}}(x)\, Z_{\text{punc}}(x)`$. Every codeword polynomial vanishes on $`\mathcal{I}_{\text{short}}`$, so it takes the form <i>P</i>(<i>x</i>) = <i>Z</i><sub>short</sub>(<i>x</i>) <i>f</i>(<i>x</i>) with deg <i>f</i> &lt; <i>K</i>—an exact GRS code with column multipliers <i>g<sub>i</sub></i> = <i>Z</i><sub>short</sub>(<i>ξ<sub>i</sub></i>). Differentiating <i>s<sub>n</sub></i>(<i>x</i>) at any wire root <i>ξ<sub>i</sub></i> (where <i>W</i>(<i>ξ<sub>i</sub></i>) = 0) yields <i>κ<sub>n</sub></i> = <i>W</i>′(<i>ξ<sub>i</sub></i>) <i>Z</i><sub>short</sub>(<i>ξ<sub>i</sub></i>) <i>Z</i><sub>punc</sub>(<i>ξ<sub>i</sub></i>), whence <i>v<sub>i</sub></i> = (<i>g<sub>i</sub></i> <i>W</i>′(<i>ξ<sub>i</sub></i>))<sup>−1</sup> = <i>Z</i><sub>punc</sub>(<i>ξ<sub>i</sub></i>) / <i>κ<sub>n</sub></i> (and <i>κ<sub>n</sub></i> = 1 on all canonical unit-normalized bases!). ■

#### Closed-Form LCH Generator Entries, Spillover Identities & Dyadic-Coset Products

Let $`\mathcal{B} := \mathcal{I}_{\text{data}} \cup \mathcal{I}_{\text{short}}`$ be the systematic message domain and $`A_{\mathcal{B}}(x) := \prod_{c \in \mathcal{B}}(x - \omega_c)`$. By Lagrange interpolation:

```math
G_{r, d} = \frac{A_{\mathcal{B}}(\xi_{K+r})}{A'_{\mathcal{B}}(\xi_d) \, (\xi_{K+r} \oplus \xi_d)}.
```

On canonical unit-normalized bases (<i>κ<sub>t</sub></i> = <i>κ<sub>n</sub></i> = 1, <i>γ</i> = 0):

**1. Zero-Spillover (HighRate & LowRate):** In HighRate, $`A_{\mathcal{B}}(x) = s_n(x)/s_t(x)`$, giving $`A_{\mathcal{B}}(\xi_{K+r}) = 1`$ and $`A'_{\mathcal{B}}(\xi_d) = 1/s_t(\omega_{\text{blk}\cdot T})`$; dually in LowRate, $`A_{\mathcal{B}}(x) = s_t(x)`$, giving $`A_{\mathcal{B}}(\xi_{K+r}) = s_t(\omega_{\text{blk}\cdot T})`$ and $`A'_{\mathcal{B}}(\xi_d) = 1`$. Both collapse to one formula:

```math
G_{r, d} = \frac{s_t(\omega_{\text{blk}\cdot T})}{\xi_{K+r} \oplus \xi_d}, \qquad \text{blk} = \begin{cases} \lfloor \text{coord}(d) / T \rfloor & \text{(HighRate)}, \\ \lfloor \text{coord}(K+r) / T \rfloor & \text{(LowRate)}. \end{cases}
```

**2. Spillover Block-0 MiniLCH Identities:** In HighRate Spillover, parity slots [0, <i>R</i>) and gap slots [<i>R</i>, <i>T</i>) partition <i>V<sub>t</sub></i>, so $`\Lambda_{\text{mini}}(x) \cdot Q_d(x) = s_t(x)`$ where $`Q_d(x) := \prod_{u=R}^{T-1}(x - \omega_u)`$. Differentiating with <i>s<sub>t</sub></i>′ ≡ 1 yields $`\Lambda'_{\text{mini}}(x) Q_d(x) \oplus \Lambda_{\text{mini}}(x) Q'_d(x) \equiv 1`$, immediately giving:

```math
Q_d(\omega_r) = \frac{1}{\Lambda'_{\text{mini}}(\omega_r)}, \qquad \frac{1}{Q'_d(\omega_{R+j})} = \Lambda_{\text{mini}}(\omega_{R+j}).
```

The dual identity holds identically in LowRate Spillover with <i>Q<sub>d</sub></i>(<i>x</i>) spanning [<i>K</i>, <i>T</i>).

**3. <i>O</i>(log<sup>2</sup> <i>N</i><sub>par</sub>) Dyadic-Coset Interval Products:** Any non-empty contiguous coordinate interval [<i>L</i>, <i>U</i>) ⊆ [0, 2<sup><i>n</i></sup>) greedily decomposes into disjoint aligned power-of-two cosets [<i>c<sub>i</sub></i>, <i>c<sub>i</sub></i> + 2<sup><i>k<sub>i</sub></i></sup>) (at most max(1, 2(<i>n</i> − 1)) cosets—at most **46** cosets and **506** squarings on [0, 2<sup>24</sup>), attained at [1, 2<sup>24</sup> − 1)). On each aligned coset, $`\prod_{u=c_i}^{c_i+2^{k_i}-1}(\xi \oplus \omega_u) = s_{k_i}(\xi \oplus \omega_{c_i})`$, so:

```math
\prod_{u=L}^{U-1}(\xi \oplus \omega_u) = \prod_{i} s_{k_i}(\xi \oplus \omega_{c_i})
```

evaluates <i>Q<sub>d</sub></i>(<i>ξ</i>) or <i>Z</i><sub>punc</sub>(<i>ξ</i>) in <i>O</i>(log<sup>2</sup> <i>N</i><sub>par</sub>) field operations with zero dense tables.

### 5.4 <i>O</i>(<i>M</i> log <i>M</i> log log <i>M</i>) Zero-Multiply Cantor-to-Monomial Syndrome Extraction

On LCH codes over an unshifted unit-derivative domain (<i>γ</i> = 0, <i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1), direct Horner evaluation of $`S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \xi_{K+r}^t y_r`$ costs <i>O</i>(<i>R</i><sup>2</sup>) multiplications. Letting <i>M</i> = 2<sup><i>k</i></sup> be <i>T</i> (HighRate) or <i>N</i><sub>par</sub> (LowRate), Cheetah extracts all <i>R</i> monomial syndromes in **three steps**:

**Step 1 — Weighted Cantor LCH-IFFT of Length <i>M</i>:** Place <i>w<sub>r</sub></i> := <i>v</i><sub><i>K</i>+<i>r</i></sub> <i>y<sub>r</sub></i> at coordinate coord(<i>K</i> + <i>r</i>) (zeros elsewhere) and run an <i>M</i>-point LCH-IFFT to obtain the novel-basis polynomial $`U(X) = \sum_{j=0}^{M-1} \hat{u}_j \bar{X}_j`$ satisfying <i>U</i>(<i>ω<sub>c</sub></i>) = <i>w<sub>c</sub></i> on <i>V<sub>k</sub></i>. Given pre-available parity weights <i>v</i><sub><i>K</i>+<i>r</i></sub>, this costs **<i>O</i>(<i>M</i> log <i>M</i>) field multiplications** (if $`\mathcal{I}_{\text{punc}} \neq \emptyset`$, computing the <i>R</i> dyadic weights <i>v</i><sub><i>K</i>+<i>r</i></sub> on first use adds up to <i>O</i>(<i>R</i> log<sup>2</sup> <i>N</i><sub>par</sub>) scalar field operations).

**Step 2 — Zero-Multiply Pure-XOR Cantor-to-Monomial Basis Conversion:** Because every unit-normalized vanishing polynomial <i>s<sub>j</sub></i>(<i>X</i>) is monic with coefficients strictly in GF(2) (since <i>s<sub>j</sub></i>(<i>X</i>) = <i>s</i><sub><i>j</i>−1</sub>(<i>X</i>)<sup>2</sup> + <i>s</i><sub><i>j</i>−1</sub>(<i>X</i>) on all unit-normalized stages), the change-of-basis matrix from {<i>X̄<sub>j</sub></i>} to the monomial basis {<i>X<sup>j</sup></i>} is **unitriangular over GF(2)**. Converting $`(\hat{u}_j) \leftrightarrow (u_j)`$ therefore requires **zero field multiplications**—only XORs! Splitting <i>k</i> at the largest power of two <i>L</i> = 2<sup>⌊log<sub>2</sub>(<i>k</i> − 1)⌋</sup> &lt; <i>k</i> (with <i>D</i> = 2<sup><i>L</i></sup>) yields the exact per-element XOR recurrence:

```math
a(k) = a(L) + a(k - L) + \frac{k - L}{2}, \qquad a(1) = 0,
```

which solves to <i>a</i>(<i>k</i>) = (<i>k</i> log<sub>2</sub> <i>k</i>)/4 whenever <i>k</i> is a power of two (total **<i>O</i>(<i>M</i> log <i>M</i> log log <i>M</i>) field-element XORs**; e.g., at <i>M</i> = 2<sup>23</sup>, <i>a</i>(23) = 24 ⇒ 24 · 2<sup>23</sup> = 201,326,592 field-element XORs). Algebraically, at every recursion level of width 2 · `half` with <i>D</i> = 2<sup><i>L</i></sup> ≥ 2, setting <i>q</i> := `half` / <i>D</i> and `shift` := `half` − <i>q</i> ≥ <i>q</i> factors each Taylor-shift step into two sequential XOR maps between disjoint index intervals:

```math
[\text{half}, \; \text{half} + q) \cap [\text{half} + \text{shift}, \; 2\cdot\text{half}) = \emptyset, \qquad [q, \; \text{half}) \cap [\text{half}, \; \text{half} + \text{shift}) = \emptyset,
```

enabling in-place execution with zero temporary coefficient buffer (see [code_details.md §5.3](code_details.md#53-projection-deterministic-atomic-min-lane-sync--solver-thresholds) for its vectorized blocked in-place realization).

**Step 3 — Reverse-Order <i>s<sub>k</sub></i>(<i>X</i>) Laurent Division (0 Multiplies):** On the unshifted unit-derivative domain <i>V<sub>k</sub></i> (where <i>s<sub>k</sub></i>′(<i>ω<sub>c</sub></i>) ≡ 1), partial-fraction expansion of <i>U</i>(<i>X</i>) / <i>s<sub>k</sub></i>(<i>X</i>) yields the formal Laurent series:

```math
\frac{U(X)}{s_k(X)} = \sum_{c=0}^{M-1} \frac{U(\omega_c)}{X - \omega_c} = \sum_{t=0}^{\infty} \left(\bigoplus_{c=0}^{M-1} U(\omega_c) \, \omega_c^t\right) X^{-1 - t} = \sum_{t=0}^{\infty} S_t \, X^{-1 - t}.
```

Multiplying by the additive polynomial $`s_k(X) = X^M \oplus \bigoplus_{0 \le j \lt k,\, \theta_{k, j} = 1} X^{2^j}`$ (binary coefficients <i>θ</i><sub><i>k</i>, <i>j</i></sub> ∈ {0, 1}) and matching coefficients of <i>X</i><sup><i>M</i>−1−<i>t</i></sup> gives the exact zero-multiply recurrence:

```math
S_t = u_{M - 1 - t} \;\oplus\; \bigoplus_{\substack{0 \le j \lt k \\ \theta_{k, j} = 1 \\ t \ge M - 2^j}} S_{t - (M - 2^j)} \qquad (t = 0, \dots, R - 1),
```

requiring **zero multiplications**—and **zero XORs** for all <i>t</i> &lt; <i>M</i> − 1 whenever <i>k</i> ∈ {1, 2, 4, 8, 16} (since <i>s<sub>k</sub></i>(<i>X</i>) = <i>X</i><sup>2<sup><i>k</i></sup></sup> + <i>X</i> has no intermediate terms).

*Worked <i>M</i> = 4 (<i>k</i> = 2) Example:* Over <i>V</i><sub>2</sub> = GF(4), the novel basis is (1, <i>X</i>, <i>X</i><sup>2</sup> + <i>X</i>, <i>X</i><sup>3</sup> + <i>X</i><sup>2</sup>) and <i>s</i><sub>2</sub>(<i>X</i>) = <i>X</i><sup>4</sup> + <i>X</i>. Converting $`U(X) = \hat{u}_0 + \hat{u}_1 X + \hat{u}_2(X^2 + X) + \hat{u}_3(X^3 + X^2)`$ to monomials executes two XORs: $`u_1 = \hat{u}_1 \oplus \hat{u}_2`$ and $`u_2 = \hat{u}_2 \oplus \hat{u}_3`$ ($`u_0 = \hat{u}_0, u_3 = \hat{u}_3`$). Laurent division by <i>X</i><sup>4</sup> + <i>X</i> then reads out <i>S</i><sub>0</sub> = <i>u</i><sub>3</sub>, <i>S</i><sub>1</sub> = <i>u</i><sub>2</sub>, <i>S</i><sub>2</sub> = <i>u</i><sub>1</sub>, and <i>S</i><sub>3</sub> = <i>u</i><sub>0</sub> ⊕ <i>S</i><sub>0</sub>—zero multiplications!

---

## 6. Native-Packet Projection, Adaptive Key-Equation Solvers & 2-Phase Syndrome-Domain Repair

### 6.1 Linear Projection Heuristic & Theorem 6.1 (Zero-Silent-Miscorrection & Adversarial Immunity)

Because every symbol lane <i>ℓ</i> across an <i>S</i>-byte stripe has its unknown corrupted shard indices contained inside the same stripe-wide union ℰ<sub>true</sub> ⊆ [0, <i>N</i>) ∖ ℐ<sub>er</sub>, solving <i>S</i> / (<i>b</i>/8) independent scalar key equations is redundant. Instead, Cheetah linearly projects the <i>R</i>-row syndrome buffer into <i>P</i><sub>0</sub> scalar columns (using deterministic non-periodic weights $`\lambda(\ell, p), \mu(c, p) \in \mathbb{F}^*`$ across symbol lanes <i>ℓ</i> and packets <i>c</i>):

```math
y^{(p)}_r = \bigoplus_{c} \mu(c, p) \bigoplus_{\ell=0}^{L_c - 1} \lambda(\ell, p) \, \mathrm{Syn}[r, c, \ell] \qquad (0 \le p \lt P_0, \; 0 \le r \lt R).
```

By linearity of <i>H<sub>P</sub></i> and <i>G</i><sub>sys</sub>, each projected column <i>y</i><sup>(<i>p</i>)</sup> is the syndrome of the corresponding linear combination of lane error vectors—so the **projected error vector** has unknown support contained inside ℰ<sub>true</sub> (even though its syndrome vector <i>y</i><sup>(<i>p</i>)</sup> itself may be dense).

> **Correctness Basis:** Linear projection is strictly a **deterministic acceleration heuristic**. Cheetah makes no cryptographic or random-oracle claim for projection alone; **100% deterministic correctness** rests solely on Theorem 6.1 below.

**Theorem 6.1 (Zero-Silent-Miscorrection & Seed-Aware Adversarial Immunity).** *Let <b>E</b><sub>comb</sub> = (<b>E</b><sub><i>D</i></sub>, <b>E</b><sub><i>P</i></sub>) be the true combined error-plus-erasure vector (Section 5.2), with per-lane surviving unknown-corruption support $`\mathcal{E}_{\text{unk}}(\ell) := \mathrm{supp}(\mathbf{E}_{\text{comb}}[:, \ell]) \setminus \mathcal{I}_{\text{er}} \subseteq \mathcal{E}_{\text{true}}`$ ($`\lvert\mathcal{E}_{\text{true}}\rvert = e_{\text{true}}`$). Assume:*
- *(H1) An exact scalar bounded-distance decoder (Theorem 5.1) solves any single scalar syndrome column whose surviving unknown-corruption support has size ≤ <i>e</i><sub>max</sub> := ⌊(<i>R</i> − <i>s</i>)/2⌋.*
- *(H2) Given any candidate support ℰ̂ ⊆ [0, <i>N</i>) ∖ ℐ<sub>er</sub> with |ℰ̂| ≤ <i>e</i><sub>max</sub>, the repair stage computes the exact candidate error vector <b>Ê</b> supported on ℰ̂ ∪ ℐ<sub>er</sub> and verifies the full-stripe residual $`\mathrm{Res} := G_{\text{sys}} \hat{\mathbf{E}}_D \oplus \hat{\mathbf{E}}_P \oplus \mathrm{Syn}`$ across all <i>R</i> rows and all <i>S</i> bytes.*

*Then, **for every choice of projection weights**, whenever 2 <i>e</i><sub>true</sub> + <i>s</i> ≤ <i>R</i>:*
1. **Zero Silent Miscorrection:** *If Res ≡ 0 across all <i>R</i> rows and <i>S</i> bytes, then <b>Ê</b> ≡ <b>E</b><sub>comb</sub> bit-for-bit across all <i>S</i> bytes (restoring both unknown corruptions and known erasures identically).*
2. **Guaranteed Deterministic Convergence:** *Solving the initial projected columns produces ℰ̂<sub>0</sub> ⊆ ℰ<sub>true</sub>. Whenever Res ≢ 0 (for example, because a seed-aware adversary placed corruptions in the exact nullspace of all <i>P</i><sub>0</sub> projections), extracting the exact single-lane column Syn[:, <i>ℓ</i><sup>∗</sup>] at the deterministic minimum failing lane $`\ell^* = \min\{\ell : \exists r,\; \mathrm{Res}[r, \ell] \neq 0\}`$ recovers ℰ<sub>unk</sub>(<i>ℓ</i><sup>∗</sup>) ⊆ ℰ<sub>true</sub> containing at least one new index $`i^* \in \mathcal{E}_{\text{true}} \setminus \hat{\mathcal{E}}`$. Unioning it preserves ℰ̂ ⊆ ℰ<sub>true</sub> and strictly increases |ℰ̂|, converging to Res ≡ 0 in at most $`e_{\text{true}} - \lvert\hat{\mathcal{E}}_0\rvert`$ fallback iterations.*

*Proof.*
1. For each symbol lane <i>ℓ</i>, Res[:, <i>ℓ</i>] = 0 means $`\mathbf{E}_{\text{comb}}[:, \ell] \oplus \hat{\mathbf{E}}[:, \ell]`$ lies in ker <i>H</i> (a valid codeword) with support contained in ℰ<sub>true</sub> ∪ ℰ̂ ∪ ℐ<sub>er</sub>, whose cardinality is at most <i>e</i><sub>true</sub> + <i>e</i><sub>max</sub> + <i>s</i> ≤ <i>R</i> &lt; <i>d</i><sub>min</sub> = <i>R</i> + 1. Because the only codeword of weight ≤ <i>R</i> is zero, $`\hat{\mathbf{E}}[:, \ell] = \mathbf{E}_{\text{comb}}[:, \ell]`$ on every lane <i>ℓ</i>.
2. Because every linear combination of lanes (including <i>y</i><sup>(<i>p</i>)</sup> and exact lane Syn[:, <i>ℓ</i><sup>∗</sup>]) has projected error support inside ℰ<sub>true</sub> (size ≤ <i>e</i><sub>max</sub>), (H1) guarantees exact recovery of that column's surviving unknown-corruption support—a subset of ℰ<sub>true</sub>. Hence ℰ̂ ⊆ ℰ<sub>true</sub> holds inductively. If Res[:, <i>ℓ</i><sup>∗</sup>] ≠ 0, then ℰ<sub>unk</sub>(<i>ℓ</i><sup>∗</sup>) cannot lie inside ℰ̂ (otherwise the true lane error would be supported on ℰ̂ ∪ ℐ<sub>er</sub>, so exact support solve (H2) would recover it with Res[:, <i>ℓ</i><sup>∗</sup>] = 0). Thus ℰ<sub>unk</sub>(<i>ℓ</i><sup>∗</sup>) contributes at least one new element of ℰ<sub>true</sub> ∖ ℰ̂, strictly enlarging |ℰ̂| up to at most <i>e</i><sub>true</sub>. ■

### 6.2 Unified Shifted Forney Key Equation & Adaptive Multi-Tier Solver Cascade

Given a scalar syndrome polynomial $`S(z) = \sum_{t=0}^{R-1} S_t z^t`$ and known erasure set ℐ<sub>er</sub> (|ℐ<sub>er</sub>| = <i>s</i>) on any affine GRS code, Cheetah handles whichever user slot <i>i</i><sub>0</sub> carries evaluation point <i>ξ</i><sub><i>i</i><sub>0</sub></sub> = 0 uniformly with zero special cases via the **shifted Forney key equation** ([Forney, 1965](#ref-forney1965); see also the rational-interpolation view of [Welch &amp; Berlekamp, 1986](#ref-wb1986)).

**1. Unit-Constant Product Tree & Strided <i>y</i> = <i>x</i><sup>2</sup> Polynomial Multiplication:** Define the reciprocal erasure locator:

```math
\Gamma(z) := \prod_{\substack{j \in \mathcal{I}_{\text{er}} \\ \xi_j \neq 0}} (1 \oplus \xi_j z), \qquad A_{\text{er}}(X) := \prod_{j \in \mathcal{I}_{\text{er}}} (X - \xi_j) = X^s \, \Gamma(1 / X).
```

Every intermediate factor in Γ(<i>z</i>) has guaranteed constant term 1, so each product-tree merge strips the leading `1` via (1 + <i>z A</i>(<i>z</i>))(1 + <i>z B</i>(<i>z</i>)) = 1 + <i>z</i>(<i>A</i>(<i>z</i>) ⊕ <i>B</i>(<i>z</i>)) ⊕ <i>z</i><sup>2</sup> <i>A</i>(<i>z</i>) <i>B</i>(<i>z</i>) in <i>O</i>(<i>s</i> log<sup>2</sup> <i>s</i>) operations. When an FFT polynomial product of total length <i>L</i><sub>prod</sub> exceeds single-transform capacity <i>C</i><sub>fft</sub> (<i>C</i><sub>fft</sub> &lt; <i>L</i><sub>prod</sub> ≤ 2 · <i>C</i><sub>fft</sub>), splitting operands into even and odd coefficients <i>a</i>(<i>x</i>) = <i>a</i><sub>0</sub>(<i>x</i><sup>2</sup>) + <i>x a</i><sub>1</sub>(<i>x</i><sup>2</sup>), <i>b</i>(<i>x</i>) = <i>b</i><sub>0</sub>(<i>x</i><sup>2</sup>) + <i>x b</i><sub>1</sub>(<i>x</i><sup>2</sup>) (setting <i>y</i> = <i>x</i><sup>2</sup>, [Chen et al., 2026](#ref-chen2026)) evaluates <i>c</i><sub>even</sub>(<i>y</i>) = <i>a</i><sub>0</sub> <i>b</i><sub>0</sub> ⊕ <i>y</i> · <i>a</i><sub>1</sub> <i>b</i><sub>1</sub> and <i>c</i><sub>odd</sub>(<i>y</i>) = <i>a</i><sub>0</sub> <i>b</i><sub>1</sub> ⊕ <i>a</i><sub>1</sub> <i>b</i><sub>0</sub> (deg<sub><i>y</i></sub> &lt; <i>C</i><sub>fft</sub>) using **4 forward + 2 inverse** size-<i>C</i><sub>fft</sub> LCH transforms rather than 10 in 2 × 2 chunk-pair blocking.

**2. Shifted Modified Syndrome <i>S̃</i>(<i>z</i>) (Exact Zero-Point Unification):** Write the full scalar syndrome series $`S_t = \sum_{j \in \mathcal{I}_{\text{er}}} v_j E_j \xi_j^t \oplus \sum_{i \in E} v_i \Delta_i \xi_i^t`$ (with <i>E</i> the column's unknown error support and 0<sup>0</sup> = 1). Form $`\Xi(z) := \Gamma(z) S(z) \bmod z^R`$, and extract the shifted modified syndrome by dropping **exactly the lowest <i>s</i> coefficients**:

```math
\tilde{S}(z) := \sum_{t=0}^{R' - 1} \Xi_{s + t} \, z^t, \qquad R' := R - s.
```

Writing $`\Gamma(z) = \sum_{r=0}^{d_{\Gamma}} \gamma_r z^r`$ (where <i>d</i><sub>Γ</sub> = <i>s</i> if <i>i</i><sub>0</sub> ∉ ℐ<sub>er</sub> and <i>d</i><sub>Γ</sub> = <i>s</i> − 1 if <i>i</i><sub>0</sub> ∈ ℐ<sub>er</sub>), every coefficient <i>s</i> + <i>t</i> (<i>t</i> ≥ 0) of Γ(<i>z</i>) <i>S</i>(<i>z</i>) evaluates directly to:

```math
\tilde{S}_t = \Xi_{s+t} = \sum_{j \in \mathcal{I}_{\text{er}}} v_j E_j \underbrace{\left(\sum_{r=0}^{d_\Gamma} \gamma_r \xi_j^{s + t - r}\right)}_{= \, A_{\text{er}}(\xi_j)\,\xi_j^t \, = \, 0} \;\oplus\; \sum_{i \in E} v_i \Delta_i \, A_{\text{er}}(\xi_i) \, \xi_i^t = \sum_{i \in E} v_i \Delta_i \, A_{\text{er}}(\xi_i) \, \xi_i^t \qquad (0^0 = 1).
```

This single identity explains **both** zero-point cases automatically:
- **Zero point erased (<i>i</i><sub>0</sub> ∈ ℐ<sub>er</sub>, <i>ξ</i><sub><i>i</i><sub>0</sub></sub> = 0):** Even though deg Γ = <i>s</i> − 1, dropping <i>s</i> terms annihilates the <i>t</i> = 0 erasure impulse of <i>ξ</i><sub><i>i</i><sub>0</sub></sub> = 0 (since <i>s</i> + <i>t</i> − <i>r</i> ≥ 1 for all <i>r</i> ≤ <i>s</i> − 1, so 0<sup><i>s</i>+<i>t</i>−<i>r</i></sup> = 0), and <i>A</i><sub>er</sub>(<i>ξ<sub>i</sub></i>) = <i>ξ<sub>i</sub></i> ∏<sub><i>j</i> ≠ <i>i</i><sub>0</sub></sub>(<i>ξ<sub>i</sub></i> − <i>ξ<sub>j</sub></i>) ≠ 0 on every surviving <i>ξ<sub>i</sub></i> ≠ 0.
- **Zero point corrupted (<i>i</i><sub>0</sub> ∈ <i>E</i>, <i>i</i><sub>0</sub> ∉ ℐ<sub>er</sub>):** Here <i>A</i><sub>er</sub>(0) = ∏<sub><i>j</i></sub> <i>ξ<sub>j</sub></i> ≠ 0, so the unknown error at <i>ξ</i><sub><i>i</i><sub>0</sub></sub> = 0 leaves a pure impulse <i>v</i><sub><i>i</i><sub>0</sub></sub> Δ<sub><i>i</i><sub>0</sub></sub> <i>A</i><sub>er</sub>(0) at <i>t</i> = 0 (and 0 for <i>t</i> ≥ 1).

Letting $`\sigma(z) := \prod_{i \in E,\, \xi_i \neq 0}(1 \oplus \xi_i z)`$ (normalized with **<i>σ</i>(0) = 1**), for any **in-radius** scalar error pattern ($`\lvert E \rvert \le e_{\max} = \lfloor R' / 2 \rfloor`$), the minimal linear-feedback recurrence (<i>L</i>, <i>σ</i>) solving the key equation

```math
\sigma(z) \, \tilde{S}(z) \equiv \Omega(z) \pmod{z^{R'}}, \qquad L := \max(\deg \sigma,\; \deg \Omega + 1) \le e_{\max} = \lfloor R' / 2 \rfloor
```

(with the trivial case <i>S̃</i> ≡ 0 solved by <i>L</i> = 0, <i>σ</i> = 1; outside radius, minimal recurrence length can exceed <i>e</i><sub>max</sub>—e.g., at <i>R</i>′ = 2, <i>S̃</i> = (0, 1) has minimal <i>L</i> = 2 &gt; 1 and is rejected) maps directly to the **monic forward error locator**:

```math
\Lambda(X) := X^L \, \sigma(1 / X).
```

Whenever the zero point <i>i</i><sub>0</sub> lies in <i>E</i>, the <i>t</i> = 0 impulse bumps <i>L</i> = deg <i>σ</i> + 1, so <i>X<sup>L</sup></i> <i>σ</i>(1/<i>X</i>) automatically carries <i>X</i> = 0 as a simple root!

**3. Multi-Tier Key-Equation Solver Cascade:** Whenever <i>e</i><sub>max</sub> &gt; 0 (at <i>e</i><sub>max</sub> = 0, i.e., <i>s</i> ≥ <i>R</i> − 1, key-equation solving is skipped completely):

**Tier 0 (<i>R</i> = 1, 2):** RAID-5 (<i>R</i> = 1) has <i>e</i><sub>max</sub> = 0; RAID-6 (<i>R</i> = 2, <i>s</i> = 0) recovers a single corrupted data shard in <i>O</i>(1) via discrete-log ratio <i>d</i> = log<sub>`0x03`</sub>(Syn[1] / Syn[0]) when **both** Syn[0] and Syn[1] are nonzero (while a lone nonzero component Syn[0] ≠ 0, Syn[1] = 0 or Syn[0] = 0, Syn[1] ≠ 0 immediately identifies the corresponding parity shard); 16-bit Normalized Cauchy (<i>R</i> = 2, <i>s</i> = 0) recovers <i>d</i> in <i>O</i>(1) by Möbius inversion of <i>C</i>′<sub>1, <i>d</i></sub> / <i>C</i>′<sub>0, <i>d</i></sub> (or directly identifies a parity-only error when one row is zero).

<a id="algo-06"></a>
**Tier 0.5 (Scaled-Cauchy Single-Error Ratio Inversion, <i>e</i> = 1, <i>s</i> = 0, <i>R</i> ≥ 3):**

**Proposition 6.1 (Unified Scaled-Cauchy Single-Error Syndrome Ratio Inversion).** *Every non-RAID-6 systematic Cheetah family with <i>R</i> ≥ 3—Normalized Cauchy and all HighRate/LowRate Zero-Spillover and Spillover LCH families across $`\mathbb{F}_{2^8}, \mathbb{F}_{2^{16}}, \mathbb{F}_{2^{32}}`$—admits the unified scaled-Cauchy generator factorization (Section 5.3):*

```math
G_{r, j} = \frac{R(r)\, C(j)}{y_r \oplus x_j} \qquad (0 \le r \lt R,\; 0 \le j \lt K),
```

*where <i>y<sub>r</sub></i> = <i>ξ</i><sub><i>K</i>+<i>r</i></sub> and <i>x<sub>j</sub></i> = <i>ξ<sub>j</sub></i> are pairwise-distinct evaluation points, <i>C</i>(<i>j</i>) ≠ 0 depends solely on data column <i>j</i>, and <i>R</i>(<i>r</i>) ≠ 0 depends solely on parity row <i>r</i> (<i>R</i>(<i>r</i>) = <i>y<sub>r</sub></i> / <i>y</i><sub>0</sub> for Normalized Cauchy; <i>R</i>(<i>r</i>) = 1 for Zero-Spillover HighRate LCH; $`R(r) = s_t(\omega_{\text{blk}(r)\cdot T})`$ for Zero-Spillover LowRate LCH; <i>R</i>(<i>r</i>) = <i>Q<sub>d</sub></i>(<i>y<sub>r</sub></i>) for HighRate Spillover LCH; $`R(r) = 1 / Q'_d(y_r)`$ for LowRate Spillover Block-0 parities; and <i>R</i>(<i>r</i>) = <i>s<sub>t</sub></i>(<i>y<sub>r</sub></i>) / <i>Q<sub>d</sub></i>(<i>y<sub>r</sub></i>) for LowRate Spillover bulk parities). Suppose an intact-erasure stripe (<i>s</i> = 0, <i>R</i> ≥ 3) suffers a single unknown shard corruption of magnitude Δ ≠ 0 at slot $`p^* \in [0, K + R)`$:*
1. **Parity Corruption (<i>p</i><sup>∗</sup> = <i>K</i> + <i>r</i><sup>∗</sup>):** *First test whether Syn[0] ≡ 0 and Syn[1] ≡ 0 across the full tile; if so, the first nonzero parity row <i>r</i><sup>∗</sup> ≥ 2 gives the candidate parity slot <i>K</i> + <i>r</i><sup>∗</sup>. Otherwise let <i>ℓ</i><sup>∗</sup> be the first symbol lane where either Syn[0] or Syn[1] is nonzero; if exactly one of $`\mathrm{Syn}[0, \ell^*], \mathrm{Syn}[1, \ell^*]`$ is nonzero, that row (<i>r</i><sup>∗</sup> ∈ {0, 1}) is the unique single-error parity candidate.*
2. **Data Corruption (<i>p</i><sup>∗</sup> = <i>j</i><sup>∗</sup> &lt; <i>K</i>):** *At that witness lane <i>ℓ</i><sup>∗</sup>, both $`S_0 := \mathrm{Syn}[0, \ell^*] = G_{0, j^*} \Delta`$ and $`S_1 := \mathrm{Syn}[1, \ell^*] = G_{1, j^*} \Delta`$ are nonzero. Dividing <i>S</i><sub>1</sub> / <i>S</i><sub>0</sub> by <i>R</i>(1) / <i>R</i>(0) cancels both the unknown error magnitude Δ and column factor <i>C</i>(<i>j</i><sup>∗</sup>), giving the Möbius ratio*

```math
\rho := \frac{S_1 \, R(0)}{S_0 \, R(1)} = \frac{y_0 \oplus x_{j^*}}{y_1 \oplus x_{j^*}} \neq 1 \quad \Longrightarrow \quad x_{j^*} = \frac{y_0 \oplus \rho \, y_1}{1 \oplus \rho},
```

   *which uniquely determines <i>x</i><sub><i>j</i><sup>∗</sup></sub> (and hence data slot <i>j</i><sup>∗</sup>) in <i>O</i>(1) field operations—completely bypassing linear projection, GRS syndrome extraction, key-equation solving, and root finding.*
3. **Deterministic Full-<i>R</i>-Row Certification (Zero False Acceptance Within Radius):** *Before modifying any shard byte, every lane across **all** <i>R</i> syndrome rows is checked deterministically against exact rank-1 consistency: $`\mathrm{Syn}[r] \equiv (G_{r, j^*} / G_{0, j^*})\, \mathrm{Syn}[0]`$ for every <i>r</i> ∈ [1, <i>R</i>) (data candidate <i>j</i><sup>∗</sup>, recovering error vector $`\hat{\Delta} = G_{0, j^*}^{-1} \mathrm{Syn}[0]`$) or Syn[<i>r</i>] ≡ 0 for every <i>r</i> ≠ <i>r</i><sup>∗</sup> (parity candidate <i>K</i> + <i>r</i><sup>∗</sup>, recovering $`\hat{\Delta} = \mathrm{Syn}[r^*]`$). Because <i>d</i><sub>min</sub> = <i>R</i> + 1, any single-error candidate differs from any true error pattern of weight <i>e</i><sub>true</sub> in at most $`e_{\text{true}} + 1`$ coordinates, so Theorem 5.1 guarantees zero silent miscorrection and clean fallback to the general projection and key-equation cascade for every multi-error pattern with $`2 \le e_{\text{true}} \le R - 1`$ (in particular every in-radius pattern $`2 e_{\text{true}} \le R`$), as well as for any non-Cauchy matrix whose candidate column fails full-<i>R</i>-row consistency; conversely, as for any bounded-distance decoder, out-of-radius patterns with $`e_{\text{true}} \ge R`$ can collide with a weight-1 syndrome.* ■

<a id="prop-narrow-prefix"></a>
**Tier 0.75 (Narrow-Prefix Multi-Row Discovery via Annihilated Moments &amp; Stacked Hankel Recurrence, <i>e</i> ≤ 4):**

When <i>R</i> is large (hundreds or thousands of parity rows) and an in-radius stripe ($`2 e_{\text{true}} + s_D + s_P \le R`$) suffers at most $`h := \min(4, e_{\max})`$ prefix-active unknown shard corruptions alongside <i>s<sub>D</sub></i> ≤ 8 known data erasures, full-<i>R</i> linear projection and length-<i>R</i> GRS syndrome extraction touch all <i>R</i> rows of Syn before discovering the error locations. On any unified scaled-Cauchy code (Proposition 6.1), a narrow prefix of <i>m</i> := 2 <i>h</i> + <i>s<sub>D</sub></i> &lt; <i>R</i> surviving parity rows suffices to discover all <i>u</i> ≤ <i>h</i> prefix-active errors deterministically.

**Proposition 6.2 (Narrow-Prefix Annihilated Moments &amp; Stacked Hankel Recurrence).** *Consider any non-RAID-6 systematic scaled-Cauchy family $`G_{r, j} = R(r)\, C(j) / (y_r \oplus x_j)`$ with $`e_{\max} = \lfloor (R - s_D - s_P) / 2 \rfloor \ge 1`$ (2 <i>e</i><sub>max</sub> + <i>s<sub>D</sub></i> + <i>s<sub>P</sub></i> ≤ <i>R</i>), <i>s<sub>D</sub></i> ≤ 8, $`h := \min(4, e_{\max})`$, <i>m</i> := 2 <i>h</i> + <i>s<sub>D</sub></i> &lt; <i>R</i>, and at least <i>m</i> surviving parity rows. Let $`B = \{B_0, \dots, B_{m-1}\}`$ be the first <i>m</i> surviving parity rows with evaluation points <i>b<sub>i</sub></i> := <i>y</i><sub><i>B<sub>i</sub></i></sub>, let $`Q(X) := \prod_{i=0}^{m-1} (X \oplus b_i)`$, and define the partial-fraction row weights:*

```math
w_i \;:=\; \frac{1}{R(B_i)\, Q'(b_i)} \qquad (0 \le i \lt m).
```

*For any column vector $`\mathbf{z} = (z_0, \dots, z_{m-1})^\top`$ drawn from a column basis of the <i>m</i>-row prefix $`\mathrm{Syn}[B_0 \dots B_{m-1}]`$, form the <i>m</i> power moments and convolve them with the monic known-data-erasure annihilator $`A(X) := \prod_{d \in \mathcal{I}_{\text{er}, D}} (X \oplus x_d) = \sum_{a=0}^{s_D} A_a X^a`$:*

```math
M_j \;:=\; \bigoplus_{i=0}^{m-1} w_i \, z_i \, b_i^j \quad (0 \le j \lt m), \qquad T_j \;:=\; \bigoplus_{a=0}^{s_D} A_a \, M_{j + a} \quad (0 \le j \lt 2 h).
```

*Then:*
1. **Pure Geometric Power-Sum Form &amp; Erasure Annihilation:** *Every known data erasure <i>d</i> ∈ ℐ<sub>er,<i>D</i></sub> is annihilated identically in <i>T<sub>j</sub></i>, leaving strictly the unknown prefix-active error slot set $`\mathcal{E}_{\text{pref}} := \mathcal{E}_D \cup \{K + B_{i^*} : i^* \in \mathcal{E}_{P, B}\}`$ of size <i>u</i> := |ℰ<sub>pref</sub>|, with pairwise-distinct GRS evaluation points <i>ξ<sub>s</sub></i> ∈ <b>F</b> (<i>ξ<sub>d</sub></i> := <i>x<sub>d</sub></i> for <i>d</i> ∈ ℰ<sub><i>D</i></sub> and $`\xi_{K + B_{i^*}} := b_{i^*}`$ for $`i^* \in \mathcal{E}_{P, B}`$), such that $`T_j = \bigoplus_{s \in \mathcal{E}_{\text{pref}}} c_s \, \xi_s^j`$ (0 ≤ <i>j</i> &lt; 2 <i>h</i>; 0<sup>0</sup> = 1).*
2. **Stacked Hankel Recurrence &amp; Uniqueness (<i>u</i> ≤ <i>h</i> ≤ 4):** *Let $`T^{(0)}, \dots, T^{(\rho - 1)}`$ be all nonzero annihilated moment sequences extracted from a full column basis of the <i>m</i>-row prefix across the tile. Assume the true prefix-active error count satisfies <i>u</i> ≤ <i>h</i> (with every <i>s</i> ∈ ℰ<sub>pref</sub> nonzero on at least one tile lane):*
   - *When <i>ρ</i> = 0, we have <i>u</i> = 0 identically (empty locator Λ(<i>X</i>) = 1: only known data erasures or outside-prefix parity errors are active).*
   - *When <i>ρ</i> ≥ 1 (1 ≤ <i>u</i> ≤ <i>h</i>), the monic forward locator $`\Lambda(X) = X^u \oplus \bigoplus_{j=0}^{u-1} \Lambda_j X^j = \prod_{s \in \mathcal{E}_{\text{pref}}} (X \oplus \xi_s)`$ is the **unique** minimal-degree solution (no degree <i>L</i> &lt; <i>u</i> solves the system) to the square or overdetermined $`\big(\rho (2 h - u)\big) \times u`$ linear system:*

```math
\bigoplus_{j=0}^{u-1} \Lambda_j \, T_{t + j}^{(c)} \;=\; T_{t + u}^{(c)} \qquad (0 \le c \lt \rho,\;\; 0 \le t \lt 2 h - u),
```

   *whose <i>u</i> roots are extracted directly in closed form by the degree-1 … 4 solvers of Section 6.3 and filtered to map to <i>u</i> distinct surviving shard slots disjoint from ℐ<sub>er</sub> (with Λ = 1 when <i>ρ</i> = 0; note that an out-of-radius pattern with <i>u</i> &gt; <i>h</i> can lie in the kernel of the <i>m</i>-row prefix and yield <i>ρ</i> = 0 or a spurious low-degree locator, which is caught by Step 3 whenever the total error weight stays within $`e_{\text{true}} \le e_{\max}`$).*
3. **Deterministic Full-<i>R</i> Verification &amp; Outside-Prefix Parity Capture:** *Solving the <i>m<sub>D</sub></i> × <i>m<sub>D</sub></i> submatrix on clean prefix rows (<i>m<sub>D</sub></i> := <i>s<sub>D</sub></i> + |ℰ<sub><i>D</i></sub>| ≤ 12; with <i>Ê<sub>D</sub></i> ≡ 0 when <i>m<sub>D</sub></i> = 0) recovers candidate data masks <i>Ê<sub>D</sub></i>. Requiring exact zero residual on every remaining clean prefix row <i>r</i> ≤ <i>B</i><sub><i>m</i>−1</sub> and recording any mismatching surviving outside-prefix parity rows (<i>r</i> &gt; <i>B</i><sub><i>m</i>−1</sub>) up to the remaining error budget deterministically certifies every surviving row across all <i>R</i> parity rows; if the prefix rank exceeds <i>h</i> + <i>s<sub>D</sub></i>, no valid distinct-root locator in <i>u</i> ∈ [0, <i>h</i>] passes filtering, or total discovered errors exceed <i>e</i><sub>max</sub>, decoding falls back cleanly to general projection and key-equation solving—preserving Theorem 5.1 zero silent miscorrection under 2 <i>e</i><sub>max</sub> + <i>s<sub>D</sub></i> + <i>s<sub>P</sub></i> ≤ <i>R</i>.*

*Proof.* For any data shard <i>d</i> ∈ [0, <i>K</i>), its evaluation point <i>x<sub>d</sub></i> is distinct from $`\{b_0, \dots, b_{m-1}\}`$. Consider the rational function $`Z^j / \big(Q(Z)(Z \oplus x_d)\big)`$ for 0 ≤ <i>j</i> &lt; <i>m</i>: because $`j \le m - 1 \lt \deg\big(Q(Z)(Z \oplus x_d)\big) - 1 = m`$, the sum of its residues over <b>F</b> vanishes, yielding the characteristic-2 partial-fraction identity:

```math
\sum_{i=0}^{m-1} \frac{b_i^j}{Q'(b_i)(b_i \oplus x_d)} \;=\; \frac{x_d^j}{Q(x_d)} \qquad (0 \le j \lt m).
```

Multiplying row <i>i</i> of $`z_i = \big(\bigoplus_{d} \frac{R(B_i) C(d)}{b_i \oplus x_d} E_D[d]\big) \oplus E_P[B_i]`$ by <i>w<sub>i</sub> b<sub>i</sub><sup>j</sup></i> cancels <i>R</i>(<i>B<sub>i</sub></i>) and gives $`M_j = \bigoplus_{d} \frac{C(d) E_D[d]}{Q(x_d)} x_d^j \oplus \bigoplus_{i^*} w_{i^*} E_P[B_{i^*}] b_{i^*}^j`$. Convolving with <i>A</i>(<i>X</i>) multiplies each term at point <i>ξ<sub>s</sub></i> by <i>A</i>(<i>ξ<sub>s</sub></i>), which vanishes identically for every <i>d</i> ∈ ℐ<sub>er,<i>D</i></sub> and is nonzero on every unknown slot <i>s</i> ∈ ℰ<sub>pref</sub>, proving Part 1. For Part 2, every <i>s</i> ∈ ℰ<sub>pref</sub> satisfies $`\Lambda(\xi_s) = 0 \implies \xi_s^{t+u} = \bigoplus_{j=0}^{u-1} \Lambda_j \xi_s^{t+j}`$, so linearly combining with amplitudes <i>c<sub>s</sub></i><sup>(<i>c</i>)</sup> confirms existence of the degree-<i>u</i> recurrence. For uniqueness and minimal degree when <i>u</i> ≤ <i>h</i>, note that for any candidate degree <i>L</i> ∈ [1, <i>u</i>] and basis column <i>c</i>, the $`(2 h - L) \times L`$ Hankel block factors as $`H_L^{(c)} = V_{2h - L}\, \mathrm{diag}\!\big(c_s^{(c)}\big)\, V_L^\top`$ where $`V_k := [\xi_s^j]_{0 \le j \lt k,\, s \in \mathcal{E}_{\text{pref}}}`$. Because <i>u</i> ≤ <i>h</i> implies 2 <i>h</i> − <i>L</i> ≥ <i>u</i>, <i>V</i><sub>2<i>h</i>−<i>L</i></sub> has full column rank <i>u</i>, and because the column basis spans all tile lanes (so every active slot <i>s</i> ∈ ℰ<sub>pref</sub> has <i>c<sub>s</sub></i><sup>(<i>c</i>)</sup> ≠ 0 in at least one column <i>c</i>, while <i>s<sub>D</sub></i> + <i>u</i> ≤ <i>s<sub>D</sub></i> + <i>h</i> &lt; <i>m</i> guarantees distinct active columns on the <i>m</i>-row prefix are linearly independent), the stacked Hankel system has full column rank <i>u</i> at <i>L</i> = <i>u</i> (giving unique Λ(<i>X</i>)), is inconsistent for every <i>L</i> &lt; <i>u</i> (since a nonzero degree-<i>L</i> polynomial vanishes on at most <i>L</i> &lt; <i>u</i> points), and yields <i>ρ</i> = 0 if and only if <i>u</i> = 0. Finally, Part 3 checks every surviving parity row across all <i>R</i> rows against <i>Ê<sub>D</sub></i>, so any accepted solution is a valid codeword within distance ≤ <i>e</i><sub>max</sub> of the received stripe, inheriting Theorem 5.1 uniqueness identically. ■

*(See [code_details.md §5.3](code_details.md#53-projection-deterministic-atomic-min-lane-sync--solver-thresholds) for the packet-0-first streaming RCEF column-basis builder and narrow-prefix budgets.)*

**Tier 1 (Closed-Form <i>e</i> ≤ 2, <i>R</i>′ ≥ 2):**
- *<i>e</i> = 1:* $`\tilde{S}_0 \neq 0, \tilde{S}_{1 \dots R'-1} = 0 \implies \Lambda(X) = X`$; or $`\tilde{S}_0, \tilde{S}_1 \neq 0`$ with $`\tilde{S}_t = (\tilde{S}_1 / \tilde{S}_0) \tilde{S}_{t-1}`$ for all <i>t</i> ∈ [2, <i>R</i>′) ⇒ $`\Lambda(X) = X \oplus (\tilde{S}_1 / \tilde{S}_0)`$.
- *<i>e</i> = 2 (<i>R</i>′ ≥ 4):* Single unified Hankel determinant $`\Delta_2 := \tilde{S}_0 \tilde{S}_2 \oplus \tilde{S}_1^2 \neq 0`$ yields Λ(<i>X</i>) = <i>X</i><sup>2</sup> ⊕ Λ<sub>1</sub> <i>X</i> ⊕ Λ<sub>2</sub> with:

```math
\Lambda_1 = \frac{\tilde{S}_0 \tilde{S}_3 \oplus \tilde{S}_1 \tilde{S}_2}{\Delta_2}, \qquad \Lambda_2 = \frac{\tilde{S}_1 \tilde{S}_3 \oplus \tilde{S}_2^2}{\Delta_2},
```

verified in Θ(<i>R</i>′) across all <i>t</i> ∈ [2, <i>R</i>′)—uniformly covering both a zero-point error (where Λ<sub>2</sub> = 0) and identical-value cancellation <i>S̃</i><sub>0</sub> = 0 (where $`\Delta_2 = \tilde{S}_1^2 \neq 0`$).

**Tier 1.5 (Incremental Adaptive Prefix Berlekamp–Massey + Zero-Padded Overlap-Save Tail Verification):** Runs resumable scalar Berlekamp–Massey ([Berlekamp, 1968](#ref-berlekamp1968); [Massey, 1969](#ref-massey1969)) at geometrically growing prefix checkpoints <i>P</i> &lt; <i>R</i>′. Whenever 0 &lt; 2 <i>L</i> &lt; <i>P</i> and <i>L</i> ≤ ⌊<i>R</i>′/2⌋, verifying $`[z^t]\big(\sigma(z)\tilde{S}(z)\big) \equiv 0`$ on the tail [<i>P</i>, <i>R</i>′) certifies exactness by Massey's LFSR uniqueness theorem in <i>O</i>(deg(<i>σ</i>)(<i>R</i>′ − <i>P</i>)) scalar ops or <i>O</i>(<i>R</i>′ log <i>L</i>) field multiplies (+ <i>O</i>(<i>R</i>′ log <i>L</i> log log <i>L</i>) XORs) via **zero-padded overlap-save additive Cantor FFT**.
- *Why strict zero-padding is required for additive Cantor FFT:* Unlike cyclic multiplicative FFTs (modulo <i>X<sup>M</sup></i> − 1, where wraparound stays inside [0, lag)), an additive Cantor FFT of length <i>M</i> multiplies modulo $`s_k(X) = X^M \oplus \bigoplus \theta_{k, j} X^{2^j}`$, whose intermediate powers <i>X</i><sup>2<sup><i>j</i></sup></sup> can fold wraparound terms into [lag, <i>L</i><sub>seg</sub>) whenever deg(seg) + deg(<i>σ</i>) ≥ <i>M</i>. Enforcing <i>L</i><sub>seg</sub> = <i>M</i> − deg(<i>σ</i>) guarantees deg(seg) + deg(<i>σ</i>) ≤ <i>M</i> − 1 (zero modular wraparound).

**Tier 1.75 (Adaptive Prefix Half-GCD) & Tier 2 (Iterative Half-GCD):** For medium-to-large error counts, Cheetah probes geometrically growing prefixes <i>P</i> ≤ ⌊<i>R</i>′/3⌋ with Half-GCD + tail check (completing in <i>O</i>(<i>e</i> log<sup>2</sup> <i>e</i> + <i>R</i>′ log <i>e</i>) when <i>e</i> ≪ <i>R</i>′/2), escalating to full iterative Half-GCD ([von zur Gathen & Gerhard, 2013](#ref-vzgg2013), Alg. 11.4) in **<i>O</i>(<i>R</i>′ log<sup>2</sup> <i>R</i>′) field multiplies + <i>O</i>(<i>R</i>′ log<sup>2</sup> <i>R</i>′ log log <i>R</i>′) XORs**. Fast polynomial division uses **characteristic-2 Frobenius Newton-reciprocal doubling**:

```math
g_{2k}(x) = \big(\mathrm{rev}(b) \bmod x^{2k}\big) \cdot g_k(x)^2 \bmod x^{2k}.
```

*1-Line Proof:* Letting <i>h</i> = rev(<i>b</i>), the inductive invariant <i>h g<sub>k</sub></i> ≡ 1 (mod <i>x<sup>k</sup></i>) implies (<i>h g<sub>k</sub></i>)<sup>2</sup> ≡ 1 (mod <i>x</i><sup>2<i>k</i></sup>) by Freshman's Dream, so <i>h</i> · (<i>h g<sub>k</sub></i><sup>2</sup>) ≡ 1 (mod <i>x</i><sup>2<i>k</i></sup>)—costing only **one** polynomial multiply per doubling step because <i>g<sub>k</sub></i>(<i>x</i>)<sup>2</sup> = ∑ <i>g</i><sub><i>k</i>, <i>i</i></sub><sup>2</sup> <i>x</i><sup>2<i>i</i></sup> is <i>O</i>(<i>k</i>)! ■

### 6.3 Deterministic Root Finders

Once the monic forward locator Λ(<i>X</i>) of degree <i>L</i> ≤ <i>e</i><sub>max</sub> is found, all <i>L</i> roots are extracted deterministically:

**1. <i>L</i> = 1:** <i>O</i>(1) direct inverse coordinate map (mapping root <i>r</i><sub>1</sub> back to its user slot via the inverse of `cb`<sub>8</sub>).

**2. <i>L</i> = 2:** Solving <i>X</i><sup>2</sup> + <i>b</i><sub>1</sub> <i>X</i> + <i>b</i><sub>0</sub> = 0 over GF(2<sup><i>b</i></sup>):
- Require **<i>b</i><sub>1</sub> ≠ 0** (if <i>b</i><sub>1</sub> = 0, then <i>X</i><sup>2</sup> + <i>b</i><sub>0</sub> = (<i>X</i> + <i>b</i><sub>0</sub><sup>1/2</sup>)<sup>2</sup> has a repeated root and cannot be a square-free error locator, so it is rejected).
- If **<i>b</i><sub>0</sub> = 0**, the two distinct roots are immediately **0 and <i>b</i><sub>1</sub>**.
- Otherwise, substituting <i>X</i> = <i>b</i><sub>1</sub> <i>t</i> reduces to <i>t</i><sup>2</sup> + <i>t</i> = <i>b</i><sub>0</sub> / <i>b</i><sub>1</sub><sup>2</sup> =: <i>τ</i>. In any quadratic Artin–Schreier step GF(2<sup>2<i>k</i></sup>) = GF(2<sup><i>k</i></sup>)[<i>u</i>]/(<i>u</i><sup>2</sup> + <i>u</i> + <i>α<sub>k</sub></i>), writing <i>t</i> = <i>t</i><sub>0</sub> + <i>t</i><sub>1</sub> <i>u</i> and <i>τ</i> = <i>τ</i><sub>0</sub> + <i>τ</i><sub>1</sub> <i>u</i> decomposes cleanly into two half-width solves:

```math
t_1^2 + t_1 = \tau_1, \qquad t_0^2 + t_0 = \tau_0 \oplus \alpha_k t_1^2 \quad \big(\text{replace } t_1 \leftarrow t_1 \oplus 1 \text{ if } \mathrm{Tr}(\tau_0 \oplus \alpha_k t_1^2) = 1\big).
```

Here $`\mathrm{Tr}_{\mathbb{F}_{2^{2k}}/\mathbb{F}_2}(\tau) = \mathrm{Tr}_{\mathbb{F}_{2^k}/\mathbb{F}_2}(\tau_1) = 0`$ is the exact solvability condition for the **first** equation (<i>t</i><sub>1</sub><sup>2</sup> + <i>t</i><sub>1</sub> = <i>τ</i><sub>1</sub>); once <i>t</i><sub>1</sub> exists, replacing <i>t</i><sub>1</sub> with <i>t</i><sub>1</sub> ⊕ 1 adds <i>α<sub>k</sub></i> to <i>τ</i><sub>0</sub> ⊕ <i>α<sub>k</sub></i> <i>t</i><sub>1</sub><sup>2</sup>, flipping its trace by Tr(<i>α<sub>k</sub></i>) = 1 from `1` to `0` so the **second** equation is always solvable.

**3. <i>L</i> = 3 (Closed-Form Characteristic-2 Cubic, Zero *Casus Irreducibilis*):** Solving <i>X</i><sup>3</sup> + <i>a</i> <i>X</i><sup>2</sup> + <i>b</i> <i>X</i> + <i>c</i> = 0 for three distinct roots in GF(2<sup><i>n</i></sup>) (<i>n</i> ∈ {8, 16, 32}):
- *Primitive cube root of unity and exact checked cube root:* Because <i>n</i> is even, 3 ∣ (2<sup><i>n</i></sup> − 1), so $`\mathbb{F}_4 = \{0, 1, \zeta, \zeta^2\} \subseteq \mathbb{F}_{2^8} \subseteq \mathbb{F}_{2^n}`$ with <i>ζ</i> = <code>0xBC</code> (<i>ζ</i><sup>2</sup> = <code>0xBD</code> = <i>ζ</i> ⊕ 1, <i>ζ</i><sup>3</sup> = 1), which acts componentwise on base GF(2⁸) coordinates regardless of the tower parameters (<i>α</i>, <i>β</i>). Moreover, the cube-subgroup order $`m_n := (2^n - 1)/3`$ satisfies $`m_n \equiv n / 2 \pmod 3`$, so gcd(3, <i>m<sub>n</sub></i>) = 1 for every <i>n</i> ∈ {8, 16, 32}. Letting $`e_3 := 3^{-1} \bmod m_n`$ (<i>e</i><sub>3</sub> = 57 for <i>n</i> = 8, 7,282 for <i>n</i> = 16, and 954,437,177 = <code>0x38E38E39</code> for <i>n</i> = 32), every nonzero cube $`U = w^3 \in (\mathbb{F}_{2^n}^*)^3`$ satisfies (<i>U</i><sup><i>e</i><sub>3</sub></sup>)<sup>3</sup> = <i>U</i>; conversely, checking $`u^3 \stackrel{?}{=} U`$ on <i>u</i> := <i>U</i><sup><i>e</i><sub>3</sub></sup> (evaluated via a 256-byte LUT in GF(2⁸), a 4-multiply addition chain in GF(2¹⁶), and a 6-multiply addition chain in GF(2³²)) deterministically accepts if and only if <i>U</i> is a cube.
- *Reduction and 3-point DFT:* If <i>c</i> = 0, require <i>b</i> ≠ 0 and solve <i>X</i><sup>2</sup> + <i>a</i> <i>X</i> + <i>b</i> = 0 for two distinct nonzero roots alongside 0. Otherwise depress via <i>X</i> = <i>Y</i> ⊕ <i>a</i>:

```math
Y^3 + p Y + q = 0, \qquad p := a^2 \oplus b, \qquad q := a b \oplus c.
```

  If <i>q</i> = 0, then $`Y(Y^2 + p) = Y(Y + \sqrt{p})^2`$ has a repeated root in characteristic 2 and is rejected. If <i>p</i> = 0, extract a checked cube root <i>u</i><sup>3</sup> = <i>q</i> (<i>u</i> ≠ 0) and return $`\{a \oplus u,\; a \oplus \zeta u,\; a \oplus \zeta^2 u\}`$. When <i>p</i> ≠ 0 and <i>q</i> ≠ 0, substituting <i>Y</i> = <i>u</i> ⊕ <i>v</i> with <i>u</i> <i>v</i> = <i>p</i> gives <i>u</i><sup>3</sup> ⊕ <i>v</i><sup>3</sup> = <i>q</i> and <i>u</i><sup>3</sup> <i>v</i><sup>3</sup> = <i>p</i><sup>3</sup>, so <i>U</i><sub>1</sub> = <i>u</i><sup>3</sup> and <i>U</i><sub>2</sub> = <i>v</i><sup>3</sup> solve the quadratic resolvent

```math
U^2 + q U + p^3 = 0.
```

  Extracting a checked cube root <i>u</i><sup>3</sup> = <i>U</i><sub>1</sub> (<i>u</i> ≠ 0) and setting <i>v</i> := <i>p</i> / <i>u</i> recovers all three roots via the 3-point DFT $`x_j = a \oplus \zeta^j u \oplus \zeta^{-j} v`$ ($`j \in \{0, 1, 2\}`$, using <i>ζ</i><sup>2</sup> <i>w</i> = <i>ζ</i> <i>w</i> ⊕ <i>w</i>).
- *Why zero casus irreducibilis occurs:* Whenever <i>Y</i><sup>3</sup> + <i>p</i> <i>Y</i> + <i>q</i> splits into three distinct roots $`y_0, y_1, y_2 \in \mathbb{F}_{2^n}`$ (satisfying <i>y</i><sub>0</sub> ⊕ <i>y</i><sub>1</sub> ⊕ <i>y</i><sub>2</sub> = 0), the Lagrange resolvents <i>u</i> := <i>y</i><sub>0</sub> ⊕ <i>ζ</i><sup>2</sup> <i>y</i><sub>1</sub> ⊕ <i>ζ</i> <i>y</i><sub>2</sub> and <i>v</i> := <i>y</i><sub>0</sub> ⊕ <i>ζ</i> <i>y</i><sub>1</sub> ⊕ <i>ζ</i><sup>2</sup> <i>y</i><sub>2</sub> already lie in GF(2<sup><i>n</i></sup>) because <i>ζ</i> ∈ GF(2<sup><i>n</i></sup>), and directly satisfy <i>u</i> <i>v</i> = <i>p</i>, <i>u</i><sup>3</sup> ⊕ <i>v</i><sup>3</sup> = <i>q</i>, and $`y_j = \zeta^j u \oplus \zeta^{-j} v`$. Hence both <i>U</i><sub>1</sub> = <i>u</i><sup>3</sup> ∈ GF(2<sup><i>n</i></sup>) and its cube root <i>u</i> ∈ GF(2<sup><i>n</i></sup>) always exist inside the base field without extension.

**4. <i>L</i> = 4 (Closed-Form Characteristic-2 Ferrari Quartic):** Solving $`f(X) = X^4 + a X^3 + b X^2 + c X + d = 0`$ for four distinct roots in GF(2<sup><i>n</i></sup>):
- *Recursive 1-multiply tower square root:* In any quadratic Artin–Schreier step $`\mathbb{F}_{2^{2k}} = \mathbb{F}_{2^k}[w] / (w^2 + w + \alpha_k)`$, squaring <i>x</i> = <i>x</i><sub>0</sub> + <i>x</i><sub>1</sub> <i>w</i> gives $`y_0 + y_1 w = (x_0^2 \oplus \alpha_k x_1^2) + x_1^2 w`$, so inverting Frobenius costs exactly one half-width multiplication plus two half-width square roots for arbitrary valid <i>α<sub>k</sub></i>:

```math
x_1 = \sqrt{y_1}, \qquad x_0 = \sqrt{y_0 \oplus \alpha_k y_1}.
```

- *Derivative-root reciprocal depression and Ferrari resolvent:* If <i>d</i> = 0, require <i>c</i> ≠ 0 and reduce to <i>L</i> = 3 on <i>X</i><sup>3</sup> + <i>a</i> <i>X</i><sup>2</sup> + <i>b</i> <i>X</i> + <i>c</i> = 0 (rejecting 0 or repeated roots). Otherwise, when <i>a</i> ≠ 0, because 4 = 0 in characteristic 2, a pure translation cannot cancel the cubic term; instead, find the unique root <i>h</i> of <i>f</i>′(<i>h</i>) = <i>a</i> <i>h</i><sup>2</sup> ⊕ <i>c</i> = 0 via <i>h</i><sub>2</sub> := <i>c</i> / <i>a</i>, <i>h</i> := √<i>h</i><sub>2</sub>, giving $`f(h) = h_2^2 \oplus b h_2 \oplus d`$ (since <i>a</i> <i>h</i><sup>3</sup> = <i>c</i> <i>h</i>; reject if <i>f</i>(<i>h</i>) = 0, where <i>h</i> is a repeated root). Substituting <i>X</i> = <i>h</i> ⊕ <i>Z</i><sup>−1</sup> eliminates the cubic term identically, yielding the depressed monic quartic

```math
Z^4 + p Z^2 + q Z + r = 0, \qquad (p, q, r) := \begin{cases} \left(\dfrac{b \oplus a h}{f(h)},\; \dfrac{a}{f(h)},\; \dfrac{1}{f(h)}\right) & (a \neq 0), \\ (b, c, d) & (a = 0). \end{cases}
```

  If <i>q</i> = 0, then $`Z^4 + p Z^2 + r = (Z^2 + \sqrt{p}\, Z + \sqrt{r})^2`$ is a perfect square and is rejected. Otherwise factor $`Z^4 + p Z^2 + q Z + r = (Z^2 + \delta Z + w_0)(Z^2 + \delta Z + w_1)`$: matching coefficients gives the depressed cubic resolvent <i>δ</i><sup>3</sup> ⊕ <i>p</i> <i>δ</i> ⊕ <i>q</i> = 0 (which always splits into the three nonzero distinct pairing sums <i>z</i><sub>0</sub> ⊕ <i>z</i><sub>1</sub>, <i>z</i><sub>0</sub> ⊕ <i>z</i><sub>2</sub>, <i>z</i><sub>0</sub> ⊕ <i>z</i><sub>3</sub> whenever <i>Z</i><sup>4</sup> + <i>p</i> <i>Z</i><sup>2</sup> + <i>q</i> <i>Z</i> + <i>r</i> splits into four distinct roots in GF(2<sup><i>n</i></sup>)), followed by the three quadratics

```math
W^2 + \frac{q}{\delta} W + r = 0, \qquad Z^2 + \delta Z + w_0 = 0, \qquad Z^2 + \delta Z + w_1 = 0.
```

  When <i>a</i> ≠ 0, all four roots $`x_i = h \oplus z_i^{-1}`$ (<i>z<sub>i</sub></i> ≠ 0) are recovered with a single 4-element Montgomery batch inversion ([Montgomery, 1987](#ref-montgomery1987): 1 field inversion and 9 multiplications).

**5. <i>L</i> ≥ 5:**
- *Small domain (<i>N</i> ≤ 256):* Direct Horner Chien search across surviving evaluation points.
- *Medium <i>L</i> on large domains (<i>N</i> &gt; 256) — Deterministic Coordinate-Bit Subspace-GCD and GF(2³²)/GF(2¹⁶) Subfield-GCD:*
  - **Coordinate-Bit Subspace-GCD:** Let $`V_m = \mathrm{span}_{\mathbb{F}_2}(\beta_0, \dots, \beta_{m-1})`$ be the <i>m</i>-dimensional coordinate domain ($`m = \log_2 N_{\mathrm{par}} \le 24`$ on canonical <i>γ</i> = 0 Cantor LCH domains, or $`m = \lceil \log_2 N \rceil \le 16`$ on binary-basis Direct GF(2¹⁶) domains) with coordinate map $`\psi(c) := \bigoplus_{r=0}^{m-1} c_r \beta_r`$ (<i>ψ</i>(<i>c</i>) = <i>ω<sub>c</sub></i> on Cantor domains), and let <i>s</i><sub>0</sub>(<i>X</i>) = <i>X</i>, $`s_{j+1}(X) = s_j(X)^2 \oplus c_j s_j(X)`$ be its monic additive vanishing-polynomial ladder (<i>c<sub>j</sub></i> = 1 for Cantor bases; <i>c<sub>j</sub></i> = <i>s<sub>j</sub></i>(<i>β<sub>j</sub></i>) for binary bases). Computing the reduced ladder $`\rho_j(X) := s_j(X) \bmod \tilde{\Lambda}(X)`$ for <i>j</i> = 0, …, <i>m</i> immediately tests square-free splitting inside <i>V<sub>m</sub></i> (<i>ρ<sub>m</sub></i> ≡ 0). For any monic factor <i>P</i>(<i>X</i>) (deg <i>P</i> ≥ 5) whose roots share high coordinate bits <i>π</i> above bit <i>j</i>, GF(2)-linearity of <i>s<sub>j</sub></i> with ker <i>s<sub>j</sub></i> = <i>V<sub>j</sub></i> and <i>s<sub>j</sub></i>(<i>β<sub>j</sub></i>) = <i>c<sub>j</sub></i> ≠ 0 implies $`s_j(x) \oplus s_j(\psi(\pi)) = b_j c_j \in \{0, c_j\}`$ where <i>b<sub>j</sub></i> ∈ {0, 1} is bit <i>j</i> of root <i>x</i>'s coordinate. Forming $`b(X) := (\rho_j(X) \oplus s_j(\psi(\pi))) \bmod P(X)`$ therefore bisects bit <i>j</i> deterministically from <i>j</i> = <i>m</i> − 1 down to 0: <i>b</i> ≡ 0 (<i>b</i> ≡ <i>c<sub>j</sub></i>) sends all roots to bit 0 (bit 1) in <i>O</i>(1) time, and otherwise <i>A</i><sub>0</sub> = gcd(<i>P</i>, <i>b</i>) and <i>A</i><sub>1</sub> = <i>P</i> / <i>A</i><sub>0</sub> split the factor exactly. Any sub-interval disjoint from valid wire coordinates is pruned immediately, every child with deg ≤ 4 terminates via the closed-form degree-1..4 solvers above, and pushing the larger child while descending into the smaller bounds iterative stack depth strictly to $`\lfloor \log_2(L / 5) \rfloor`$ (at most 4 frames for <i>L</i> ≤ 128).
  - **GF(2³²)/GF(2¹⁶) Subfield-GCD:** Over $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v] / (v^2 + v + \beta)`$, decompose monic $`\tilde{\Lambda}(X) = P_0(X) + v P_1(X)`$ with $`P_0, P_1 \in \mathbb{F}_{2^{16}}[X]`$ (if <i>m</i> ≤ 16 and <i>P</i><sub>1</sub> ≢ 0, reject immediately since every valid coordinate lies in GF(2¹⁶)). Computing $`G_{16}(X) := \gcd_{\mathbb{F}_{2^{16}}}(P_0, P_1)`$ and exact GF(2¹⁶) divisions $`Q_{\mathrm{ext}}(X) := (P_0 / G_{16}) + v (P_1 / G_{16})`$ (using zero GF(2³²) multiplications) extracts the maximal GF(2¹⁶)[<i>X</i>]-rational factor <i>G</i><sub>16</sub>. Under the 24-dimensional coordinate map $`\omega_c = \mathrm{cb}_8(c_0) + \mathrm{cb}_8(c_1) u + \mathrm{cb}_8(c_2) v`$ ($`c = c_0 + 2^8 c_1 + 2^{16} c_2 \in [0, 2^{24})`$), the relative Frobenius automorphism $`\mathrm{Frob}_{16}(x) = x^{2^{16}}`$ fixes GF(2¹⁶) and maps $`v \mapsto v \oplus 1`$, so by GF(2)-linearity of cb<sub>8</sub> it pairs every coordinate <i>c</i> with its exact Frobenius conjugate

```math
\mathrm{Frob}_{16}(\omega_c) = \omega_{c'}, \qquad c' = c \oplus \big(\lfloor c / 2^{16} \rfloor \bmod 2^8\big) \qquad (0 \le c \lt 2^{24}).
```

  Consequently, <i>G</i><sub>16</sub> is the exact product of all interior roots (<i>c</i> &lt; 2<sup>16</sup>, fixed by Frob<sub>16</sub>) together with any exterior Frobenius-conjugate pairs $`\{\omega_c, \omega_{c'}\}`$ (<i>c</i> ≥ 2<sup>16</sup>, whose quadratic factors $`(X \oplus \omega_c)(X \oplus \omega_{c'})`$ lie in GF(2¹⁶)[<i>X</i>]). For deg <i>G</i><sub>16</sub> ≥ 5 and <i>m</i> &gt; 16, taking $`G_{\mathrm{int}} := \gcd(G_{16}, s_{16}(X) \bmod G_{16})`$ separates all interior roots (solved purely in GF(2¹⁶)) from the conjugate-pair quotient $`G_{\mathrm{conj}} := G_{16} / G_{\mathrm{int}}`$ (solved over GF(2³²) alongside <i>Q</i><sub>ext</sub>; for deg <i>G</i><sub>16</sub> ≤ 4, trying the closed-form GF(2¹⁶) solver first handles pure-interior factors directly and lifts to GF(2³²) if an exterior conjugate pair is present).
  - *Fallback — Deterministic Trace-Splitting Cantor–Zassenhaus ([Cantor & Zassenhaus, 1981](#ref-cz1981)):* Retained for non-standard evaluation bases or tight workspace conditions. Because squaring a degree-<i>ℓ</i> polynomial in characteristic 2 takes <i>O</i>(<i>ℓ</i>) operations before modular reduction, testing that Λ splits into distinct linear factors over GF(2<sup><i>b</i></sup>) (i.e., Λ(<i>X</i>) ∣ (<i>X</i><sup>2<sup><i>b</i></sup></sup> + <i>X</i>)) and forming trace polynomials Tr(<i>c X</i>) mod <i>f</i>(<i>X</i>) execute via <i>b</i> modular squarings. After deterministic pseudo-random trials, a **provably terminating basis escape** sweeps <i>c</i> = 2<sup>0</sup>, 2<sup>1</sup>, …, 2<sup><i>b</i>−1</sup>: because the binary trace pairing $`(c, \delta) \mapsto \mathrm{Tr}_{\mathbb{F}_{2^b}/\mathbb{F}_2}(c \delta)`$ is non-degenerate, for any two distinct roots <i>r</i><sub>1</sub> ≠ <i>r</i><sub>2</sub> at least one basis vector <i>c</i> = 2<sup><i>k</i></sup> satisfies Tr(<i>c r</i><sub>1</sub>) ≠ Tr(<i>c r</i><sub>2</sub>), guaranteeing a non-trivial split in ≤ <i>b</i> trials.
- *Large <i>L</i>:* Parallel input-pruned LCH-FFT evaluating Λ(<i>X</i>) across size-$`2^{\lceil \log_2(L + 1) \rceil}`$ cosets of the parent domain in <i>O</i>(<i>N</i><sub>par</sub> log <i>L</i>) field multiplications (+ <i>O</i>(<i>L</i> log <i>L</i> log log <i>L</i>) basis-conversion XORs), taking over above domain-aware cutoffs (<i>L</i> &gt; 64 for domains ≤ 65,536, and <i>L</i> &gt; 128 for GF(2³²) domains &gt; 65,536).

**6. Strict Validation:** Every extracted root must map to a distinct surviving user index in [0, <i>N</i>) ∖ ℐ<sub>er</sub>; otherwise the stripe is rejected as uncorrectable with zero mutation.

### 6.4 Three 2-Phase Syndrome-Domain Repair Paths & High-Rate Zero-Tail Degree Theorem

Let 𝒰<sub><i>D</i></sub> ⊆ [0, <i>K</i>) (size <i>u<sub>D</sub></i>) index dirty data shards and 𝒰<sub><i>P</i></sub> ⊆ [0, <i>R</i>) (size <i>u<sub>P</sub></i>) index dirty parity rows, so the combined dirty support is $`\mathcal{U} = \mathcal{U}_D \cup \{K + r : r \in \mathcal{U}_P\} = \hat{\mathcal{E}} \cup \mathcal{I}_{\text{er}}`$ (size **<i>u</i> = <i>u<sub>D</sub></i> + <i>u<sub>P</sub></i> ≤ <i>R</i>**) and the clean parity row set is $`\mathcal{V}_P = [0, R) \setminus \mathcal{U}_P`$ (size <i>R</i> − <i>u<sub>P</sub></i>). Every repair path executes a mutation-free **Verify-Only** check across all <i>S</i> bytes before committing any repair:

**Path A — Direct Submatrix Inverse on Syn (Small <i>u<sub>D</sub></i> & Direct Codes):** Selects <i>u<sub>D</sub></i> clean parity rows to invert the <i>u<sub>D</sub></i> × <i>u<sub>D</sub></i> submatrix <i>G</i><sub>sub</sub> (using closed-form <i>O</i>(<i>u<sub>D</sub></i><sup>2</sup>) Cauchy inversion on Normalized Cauchy codes), solves for <b>Ê</b><sub><i>D</i></sub>, and verifies all remaining <i>R</i> − <i>u</i> clean parity rows (at <i>u</i> = <i>R</i>, zero clean check equations remain and Verify-Only succeeds immediately).

<a id="thm-zero-tail"></a>
**Path B — High-Rate Syndrome-Domain Alg 5 & Zero-Tail Degree Theorem (<i>R</i> ≤ <i>K</i>):** Define the Path B locator matching Theorem 3.2's zero-virtual-padding locator: $`\Lambda_{\text{B}}(X) := \Lambda_{\mathcal{U}}(X) Q_d(X)`$ on Zero-Spillover (degree <i>u</i> + <i>T</i> − <i>R</i>, where $`\Lambda_{\mathcal{U}}(X) = \prod_{i \in \mathcal{U}}(X \oplus \xi_i)`$ and $`Q_d(X) = \prod_{c=R}^{T-1}(X \oplus \omega_c)`$) and $`\Lambda_{\text{B}}(X) := \Lambda_{\mathcal{U}}(X)`$ on Spillover (degree <i>u</i>). Set <i>λ</i><sub>par</sub>[<i>r</i>] := Λ<sub>B</sub>(<i>ω<sub>r</sub></i>) for <i>r</i> ∈ [0, <i>R</i>) (automatically zero weight on dirty parities <i>r</i> ∈ 𝒰<sub><i>P</i></sub>, while preserving raw Syn[<i>r</i>] for Commit).

**Theorem 6.2 (High-Rate Zero-Tail Degree Theorem).** *For both Zero-Spillover and Spillover HighRate LCH layouts (including corrupted spillover data), form the length-<i>T</i> novel-basis transform $`z := \mathrm{IFFT}_0(\mathrm{Syn}_{\text{sub}} \cdot \lambda_{\text{par}}) \in \mathbb{F}^T`$ whose input equals Syn[<i>r</i>] · <i>λ</i><sub>par</sub>[<i>r</i>] on <i>r</i> ∈ [0, <i>R</i>) (automatically zero on dirty parities <i>r</i> ∈ 𝒰<sub><i>P</i></sub>) and zero on [<i>R</i>, <i>T</i>). Then Syn<sub>sub</sub> is consistent with some error vector supported on 𝒰 if and only if the top <i>R</i> − <i>u</i> novel-basis coefficients vanish:*

```math
z\big[T - (R - u) \dots T - 1\big] \equiv 0 \iff \mathrm{Res}[r] \equiv 0 \quad \forall r \in \mathcal{V}_P.
```

*Proof.* Fitting <i>u<sub>D</sub></i> dirty data unknowns against |𝒱<sub><i>P</i></sub>| = <i>R</i> − <i>u<sub>P</sub></i> clean parity equations leaves (<i>R</i> − <i>u<sub>P</sub></i>) − <i>u<sub>D</sub></i> = **<i>R</i> − <i>u</i>** independent linear parity checks (at <i>u</i> = <i>R</i>, the check tail is empty).
- *(⇒, consistency implies zero tail):* Suppose $`\mathrm{Syn}|_{\mathcal{V}_P} = G_{\mathcal{V}_P, \mathcal{U}_D} \mathbf{E}_D`$ for some <b>E</b><sub><i>D</i></sub> supported on 𝒰<sub><i>D</i></sub>, and let <i>P</i><sub>err</sub>(<i>X</i>) be the systematic codeword polynomial encoding (<b>E</b><sub><i>D</i></sub>, <i>G</i><sub>sys</sub> <b>E</b><sub><i>D</i></sub>). Because <i>P</i><sub>err</sub>(<i>ω<sub>c</sub></i>) = 0 on every clean or shortened bulk coordinate while Λ<sub>B</sub>(<i>ω<sub>c</sub></i>) = 0 on every dirty bulk coordinate, <i>U</i>(<i>X</i>) := <i>s<sub>n</sub></i>(<i>X</i>) / <i>s<sub>t</sub></i>(<i>X</i>) (degree <i>N</i><sub>par</sub> − <i>T</i>) divides <i>P</i><sub>err</sub>(<i>X</i>) Λ<sub>B</sub>(<i>X</i>): write <i>P</i><sub>err</sub>(<i>X</i>) Λ<sub>B</sub>(<i>X</i>) = <i>U</i>(<i>X</i>) <i>Q</i>(<i>X</i>). Counting degrees in both layouts—Zero-Spillover (deg <i>P</i><sub>err</sub> &lt; <i>N</i><sub>par</sub> − <i>T</i>, deg Λ<sub>B</sub> = <i>u</i> + <i>T</i> − <i>R</i>) and Spillover (deg <i>P</i><sub>err</sub> &lt; <i>N</i><sub>par</sub> − <i>R</i>, deg Λ<sub>B</sub> = <i>u</i>)—gives deg <i>Q</i> &lt; <i>T</i> − (<i>R</i> − <i>u</i>). On Block 0 (<i>V<sub>t</sub></i>), <i>U</i>(<i>ω<sub>i</sub></i>) ≡ 1, so <i>Q</i>(<i>ω<sub>i</sub></i>) = <i>P</i><sub>err</sub>(<i>ω<sub>i</sub></i>) Λ<sub>B</sub>(<i>ω<sub>i</sub></i>) matches Syn[<i>r</i>] · <i>λ</i><sub>par</sub>[<i>r</i>] on 𝒱<sub><i>P</i></sub> and vanishes on 𝒰<sub><i>P</i></sub> ∪ [<i>R</i>, <i>T</i>). Hence <i>z</i>(<i>X</i>) ≡ <i>Q</i>(<i>X</i>) and <i>z</i>[<i>T</i> − (<i>R</i> − <i>u</i>) … <i>T</i> − 1] ≡ 0.
- *(⇐, zero tail implies consistency):* Any polynomial <i>z</i>(<i>X</i>) of degree &lt; <i>T</i> − (<i>R</i> − <i>u</i>) = <i>u<sub>D</sub></i> + <i>u<sub>P</sub></i> + (<i>T</i> − <i>R</i>) vanishing at the <i>u<sub>P</sub></i> + (<i>T</i> − <i>R</i>) distinct points of 𝒰<sub><i>P</i></sub> ∪ [<i>R</i>, <i>T</i>) lies in a subspace of exact dimension <i>u<sub>D</sub></i>. Because <i>λ</i><sub>par</sub>[<i>r</i>] ≠ 0 on every <i>r</i> ∈ 𝒱<sub><i>P</i></sub>, the linear map $`\mathrm{Syn}|_{\mathcal{V}_P} \mapsto z`$ is injective; thus the kernel of the (<i>R</i> − <i>u</i>)-coefficient tail check inside $`\mathbb{F}^{\mathcal{V}_P}`$ has dimension at most <i>u<sub>D</sub></i>. Because the MDS image $`\mathrm{im}(G_{\mathcal{V}_P, \mathcal{U}_D})`$ lies inside this kernel and has full column rank <i>u<sub>D</sub></i> ≤ <i>R</i> − <i>u<sub>P</sub></i>, the two subspaces coincide identically. ■

Verify-Only therefore executes **zero** IFFTs when <i>u</i> = <i>R</i> (empty check tail) and only **one size-<i>T</i> IFFT<sub>0</sub>** per sub-tile when <i>u</i> &lt; <i>R</i> (zero bulk FFT<sub>`blk`</sub> passes), and Commit directly evaluates <i>z</i> on dirty bulk blocks (Theorem 3.2 Step 3) and <i>z</i>′ on dirty Block-0 slots (Theorem 3.2 Step 4). When dirty data shards span multiple bulk blocks and $`1 \le u_D \le \min(T, R - u_P)`$, Commit can alternatively evaluate all dirty data magnitudes (uniformly covering both bulk and Block-0 spillover data shards) via the **transposed spectral <i>U</i><sup>⊤</sup> Forney product tree** of [Theorem 4.3](#thm-transposed-cauchy) on the evaluation points $`O := \{\omega_r : r \in J\} \subseteq V_{\log_2 q_{\text{obs}}}`$ of the first <i>u<sub>D</sub></i> clean parity rows $`J \subseteq [0, R) \setminus \mathcal{U}_P`$ ($`q_{\text{obs}} = 2^{\lceil \log_2(r_{\text{last}} + 1) \rceil} \le T`$, with normalized residuals $`R_{\omega_r} = \mathrm{Syn}[r] / R(r)`$), using 1-column characteristic-2 derivative normalization to eliminate all bulk derivative FFTs—see [code_details.md §5.4](code_details.md#54-repair-path-selection-sub-tiling--slab-lifecycle) for its Path B HighRate implementation.

**Path C — Low-Rate Clean-Block Shortcut & Syndrome-Domain Alg 4 (<i>K</i> &lt; <i>R</i>):**
- *Clean-Block Shortcut:* If any full bulk parity block `blk*` ≥ 1 contains zero dirty parities, <i>c</i> = IFFT<sub>`blk*`</sub>(Syn<sub>`blk*`</sub>) and <i>b</i><sub>0</sub> = FFT<sub>0</sub>(<i>c</i>) interpolate the entire error polynomial from that single clean block in <i>O</i>(<i>K</i> log <i>K</i>), before verifying zero error on clean data, degree/shortening bounds, clean Block-0 spillover parities, and the remaining bulk parity blocks (adding <i>O</i>(<i>R</i> log <i>K</i>) forward-transform verification work) prior to Commit.
- *General Alg 4 Fallback:* Accumulates $`g = \mathrm{deriv}\!\big(\mathrm{IFFT}_0(y_0)\big) \;\oplus\; \bigoplus_{\text{blk} \ge 1} s_t(\omega_{\text{blk}\cdot T})^{-1} \, \mathrm{IFFT}_{\text{blk}}(y_{\text{blk}})`$ (formal derivative strictly on Block 0, matching Theorem 3.2), recovers dirty data masks <i>b</i><sub>0</sub>[<i>d</i>] = FFT<sub>0</sub>(<i>g</i>)[<i>d</i>] / Λ′(<i>ω<sub>d</sub></i>) (and extrapolates Block-0 spillover slots on LowRate Spillover), verifies clean parities against Syn, and emits dirty parity masks Syn ⊕ <i>P</i><sub>err</sub> during Commit.

*(For implementation details—fused zero-buffer verification, Mode 1 vs. Mode 2 bounded-workspace tiling, Region A / Region B 4-overlay memory layout, atomic minimum-lane synchronization, and exact solver/repair thresholds—see [code_details.md §5](code_details.md#5-shard-ec-execution-engine-workspace-overlays--repair-paths) and the [Code-to-Math Map](code_details.md#6-complete-code-to-math--testvector-map).)*

---

## 7. Primary Literature & References

- <a id="ref-lch2014"></a>**LCH Novel Polynomial Basis (FOCS 2014):**  
  Sian-Jheng Lin, Wei-Ho Chung, and Yunghsiang S. Han, *"Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes,"* IEEE 55th Annual Symposium on Foundations of Computer Science (**FOCS 2014**), pp. 316–325, 2014.  
  [arXiv:1404.3458](https://arxiv.org/abs/1404.3458)

- <a id="ref-lch2016"></a>**LCH-FFT & Reed–Solomon Erasure Codes (IEEE TIT 2016):**  
  Sian-Jheng Lin, Tareq Y. Al-Naffouri, Yunghsiang S. Han, and Wei-Ho Chung, *"Novel Polynomial Basis With Fast Fourier Transform and Its Application to Reed–Solomon Erasure Codes,"* IEEE Transactions on Information Theory, vol. 62, no. 11, pp. 6284–6299, 2016.  
  [DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)

- <a id="ref-it2026"></a>**Fast High-Rate & Low-Rate LCH Erasure Decoding (Algorithms 4 & 5, IEEE TIT 2026):**  
  Chao Chen, Sian-Jheng Lin, Nianqi Tang, Yunghsiang S. Han, Suihua Cai, Leilei Yu, Zhongwei Li, Baoming Bai, and Bo Bai, *"Two Fast Erasure Decoding Algorithms for Reed–Solomon Codes Based on LCH-FFT,"* IEEE Transactions on Information Theory, vol. 72, no. 6, pp. 3784–3798, 2026.  
  [DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)

- <a id="ref-thc2026"></a>**Coset-Partitioned Vanishing Polynomials via FWHT (2026):**  
  Nianqi Tang, Yunghsiang S. Han, and Chao Chen, *"Computing Vanishing Polynomials with Fast Walsh-Hadamard Transforms,"* 2026.  
  [arXiv:2611.39008](https://arxiv.org/abs/2611.39008)

- <a id="ref-chen2026"></a>**Strided Characteristic-2 Additive FFT Polynomial Multiplication (IACR ePrint 2026/1588):**  
  Ming-Shing Chen, Tun-You Chien, Chun-Ming Chiu, Cesare Huang, Han-Hsuan Lin, Chun-Tao Peng, and Bo-Yin Yang, *"Strided Frobenius Additive FFT and its Application to HQC,"* IACR Cryptology ePrint Archive, Paper 2026/1588, 2026.  
  [ePrint 2026/1588](https://eprint.iacr.org/2026/1588)

- <a id="ref-cantor1989"></a>**Cantor Basis & Additive Polynomial Factorization:**  
  David G. Cantor, *"On Arithmetical Algorithms over Finite Fields,"* Journal of Combinatorial Theory, Series A, vol. 50, no. 2, pp. 285–300, 1989.  
  [DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)

- <a id="ref-gm2010"></a>**Additive Fast Fourier Transforms over Binary Fields:**  
  Shuhong Gao and Todd Mateer, *"Additive Fast Fourier Transforms Over Finite Fields,"* IEEE Transactions on Information Theory, vol. 56, no. 12, pp. 6265–6272, 2010.  
  [DOI: 10.1109/TIT.2010.2079016](https://doi.org/10.1109/TIT.2010.2079016)

- <a id="ref-as1927"></a>**Artin–Schreier Extensions in Characteristic <i>p</i> (1927):**<br>
  Emil Artin and Otto Schreier, *"Eine Kennzeichnung der reell abgeschlossenen Körper,"* Abhandlungen aus dem Mathematischen Seminar der Universität Hamburg, vol. 5, pp. 225–231, 1927.<br>
  [DOI: 10.1007/BF02952522](https://doi.org/10.1007/BF02952522)

- <a id="ref-schechter1959"></a>**Closed-Form <i>O</i>(<i>e</i><sup>2</sup>) Cauchy Matrix Inversion (1959):**<br>
  Samuel Schechter, *"On the Inversion of Certain Matrices,"* Mathematical Tables and Other Aids to Computation (Mathematics of Computation), vol. 13, no. 66, pp. 73–77, 1959.<br>
  [DOI: 10.1090/S0025-5718-1959-0105798-2](https://doi.org/10.1090/S0025-5718-1959-0105798-2)

- <a id="ref-rs1960"></a>**Original Reed–Solomon Codes:**  
  Irving S. Reed and Gustave Solomon, *"Polynomial Codes over Certain Finite Fields,"* Journal of the Society for Industrial and Applied Mathematics (J. SIAM), vol. 8, no. 2, pp. 300–304, 1960.  
  [DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)

- <a id="ref-leopard"></a>**Leopard-RS (API Heritage & Reference Benchmarks):**  
  Christopher A. Taylor (`catid`), *Leopard-RS: Fast <i>O</i>(<i>N</i> log <i>N</i>) Reed–Solomon Erasure Correction*, [github.com/catid/leopard](https://github.com/catid/leopard).

- <a id="ref-forney1965"></a>**Erasures-and-Errors Key Equation & BCH Decoding:**  
  G. David Forney, Jr., *"On Decoding BCH Codes,"* IEEE Transactions on Information Theory, vol. 11, no. 4, pp. 549–557, 1965.  
  [DOI: 10.1109/TIT.1965.1053825](https://doi.org/10.1109/TIT.1965.1053825)

- <a id="ref-berlekamp1968"></a>**Berlekamp Key-Equation Algorithm:**  
  Elwyn R. Berlekamp, *Algebraic Coding Theory*, McGraw-Hill, New York, 1968.

- <a id="ref-massey1969"></a>**Shift-Register Synthesis & LFSR Uniqueness:**  
  James L. Massey, *"Shift-Register Synthesis and BCH Decoding,"* IEEE Transactions on Information Theory, vol. 15, no. 1, pp. 122–127, 1969.  
  [DOI: 10.1109/TIT.1969.1054260](https://doi.org/10.1109/TIT.1969.1054260)

- <a id="ref-cz1981"></a>**Probabilistic & Trace-Splitting Polynomial Root Finding:**  
  David G. Cantor and Hans Zassenhaus, *"A New Algorithm for Factoring Polynomials over Finite Fields,"* Mathematics of Computation, vol. 36, no. 154, pp. 587–592, 1981.  
  [DOI: 10.1090/S0025-5718-1981-0606517-5](https://doi.org/10.1090/S0025-5718-1981-0606517-5)

- <a id="ref-wb1986"></a>**Welch–Berlekamp Rational Interpolation Decoding (1986):**<br>
  Lloyd R. Welch and Elwyn R. Berlekamp, *"Error Correction for Algebraic Block Codes,"* U.S. Patent 4,633,470, December 1986.

- <a id="ref-montgomery1987"></a>**Simultaneous Batch Inversion (1987):**<br>
  Peter L. Montgomery, *"Speeding the Pollard and Elliptic Curve Methods of Factorization,"* Mathematics of Computation, vol. 48, no. 177, pp. 243–264, 1987 (Section 10.3.1).<br>
  [DOI: 10.1090/S0025-5718-1987-0866113-7](https://doi.org/10.1090/S0025-5718-1987-0866113-7)

- <a id="ref-vzgg2013"></a>**Half-GCD & Fast Polynomial Arithmetic:**  
  Joachim von zur Gathen and Jürgen Gerhard, *Modern Computer Algebra* (3rd ed.), Chapter 11 (Algorithm 11.4, Fast Euclidean Algorithm), Cambridge University Press, 2013.  
  [DOI: 10.1017/CBO9781139856065](https://doi.org/10.1017/CBO9781139856065)
