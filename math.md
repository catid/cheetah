# Mathematical & Algorithmic Foundations of Cheetah-RS

This document presents the **pure mathematical and algorithmic theory** behind **Cheetah-RS** from first principles. Every algebraic object, identity, theorem, and decoding algorithm is derived step by step, independent of CPU instruction sets, memory layouts, or implementation heuristics.

> **Companion engineering guide:** For 7-ISA SIMD realization (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARM64 NEON`, `Scalar`), planar wire formats, cache-hierarchy tiling, non-temporal store policies, Shard-EC workspace overlays, pure-(<i>K</i>, <i>R</i>) canonical wire dispatch, and the complete Code-to-Math source map, see **[code_details.md](code_details.md)**.

> **Why is Cheetah fast on every CPU?**  
> Cheetah's asymptotic and constant-factor speed comes from **finite-field tower algebra**, not from any single hardware instruction. By constructing GF(2<sup>16</sup>) and GF(2<sup>32</sup>) as iterated Artin–Schreier quadratic towers over GF(2<sup>8</sup>) and pairing them with **Subfield-Collapsed Lin–Chung–Han Additive FFTs (`PhiLCH16` & `PhiLCH32`)**, Cheetah collapses the upper stages of large-codeword Reed–Solomon transforms—up to **<i>N</i> ≤ 16,777,216 (2<sup>24</sup>) shards**—into pure-GF(2<sup>8</sup>) and pure-GF(2<sup>16</sup>) arithmetic while confining full-GF(2<sup>32</sup>) butterflies to at most <i>n</i> − 16 ≤ 8 inner stages on the canonical unshifted domain (<i>γ</i> = 0).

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
| $`\mathbb{F}_{2^b}`$ = GF(2<sup><i>b</i></sup>) | Binary finite field of extension degree <i>b</i> ∈ {8, 16, 32} and cardinality <i>q</i> = 2<sup><i>b</i></sup> (written GF(2<sup><i>b</i></sup>) in prose and $`\mathbb{F}_{2^b}`$ in display equations). |
| <i>N</i><sub>par</sub> = 2<sup><i>n</i></sup>, <i>T</i> = 2<sup><i>t</i></sup>, <i>B</i> = <i>N</i><sub>par</sub> / <i>T</i> | Active LCH parent-domain size (dimension <i>n</i>), block size (dimension <i>t</i>), and block count <i>B</i> ≥ 2, indexed by `blk` ∈ {0, …, <i>B</i> − 1}. |
| <i>d</i><sub>gap</sub> | Block-0 spare slot count: <i>T</i> − <i>R</i> in HighRate, <i>T</i> − <i>K</i> in LowRate. |
| <i>ω</i><sub><i>i</i></sub> = <i>γ</i> ⊕ <i>v</i>(<i>i</i>), <i>ξ</i><sub><i>i</i></sub> | Parent-domain LCH evaluation points (index <i>i</i> ∈ [0, 2<sup><i>n</i></sup>), shift <i>γ</i>) and user-slot GRS points (<i>ξ</i><sub><i>i</i></sub> = <i>ω</i><sub>coord(<i>i</i>)</sub> on LCH; projective RAID-6's ∞ point has no affine parent coordinate). |
| <i>s</i><sub><i>j</i></sub>(<i>x</i>), <i>ρ</i><sub><i>j</i></sub>, <i>κ</i><sub><i>j</i></sub> | Monic vanishing polynomial on subspace <i>V</i><sub><i>j</i></sub>, evaluation constant <i>ρ</i><sub><i>j</i></sub> = <i>s</i><sub><i>j</i></sub>(<i>v</i><sub><i>j</i></sub>), and constant formal derivative <i>κ</i><sub><i>j</i></sub> = <i>s</i><sub><i>j</i></sub>′(<i>x</i>). |
| $`\mathcal{I}_{\text{er}}`$, $`\mathcal{E}_{\text{true}}`$, $`\mathcal{U}`$ | Known erased indices (size <i>s</i>), unknown corrupted indices (size <i>e</i><sub>true</sub>), and combined dirty shard support $`\mathcal{U} = \mathcal{U}_D \cup \{K + r : r \in \mathcal{U}_P\}`$ (size <i>u</i> = <i>u</i><sub><i>D</i></sub> + <i>u</i><sub><i>P</i></sub>). |
| Λ(<i>X</i>), <i>σ</i>(<i>z</i>), $`\tilde{S}(z)`$ | Monic forward locator Λ(<i>X</i>) = ∏(<i>X</i> − <i>ξ</i><sub><i>i</i></sub>), reciprocal key-equation locator <i>σ</i>(<i>z</i>) = ∏(1 ⊕ <i>ξ</i><sub><i>i</i></sub> <i>z</i>) with <i>σ</i>(0) = 1, and shifted modified syndrome $`\tilde{S}(z)`$. |
| Algebraic conventions | Empty sums equal 0; empty products equal 1; 0<sup>0</sup> = 1 in formal power series; deg(0) = −∞; `xor` denotes bitwise integer XOR while ⊕ denotes field addition in characteristic 2. |

---

## 1. Reed–Solomon Erasure Coding from Scratch

### 1.1 The Erasure Coding Problem

Suppose we protect <i>K</i> equal-sized data shards <i>D</i><sub>0</sub>, <i>D</i><sub>1</sub>, …, <i>D</i><sub><i>K</i>−1</sub> (each of length <i>S</i> bytes) against the loss ("erasure") of up to <i>R</i> shards. An (<i>N</i>, <i>K</i>) **erasure code** with <i>N</i> = <i>K</i> + <i>R</i> produces <i>R</i> parity shards <i>P</i><sub>0</sub>, …, <i>P</i><sub><i>R</i>−1</sub> so that **any** <i>K</i> surviving shards out of the <i>N</i> total shards suffice to reconstruct every missing shard bit-for-bit.

A code achieving this optimal storage-versus-fault-tolerance bound (zero redundancy overhead beyond the <i>R</i> tolerated losses) is **Maximum Distance Separable (MDS)**.

Because every 1-byte, 2-byte, or 4-byte symbol lane across the <i>S</i>-byte buffers is encoded independently in lockstep, the problem reduces to mapping a vector of <i>K</i> field symbols $`(d_0, \dots, d_{K-1}) \in \mathbb{F}^K`$ into <i>N</i> codeword symbols $`(c_0, \dots, c_{N-1}) \in \mathbb{F}^N`$ over a finite field $`\mathbb{F}`$.

### 1.2 Polynomial Evaluation & MDS Recovery

Irving Reed and Gustave Solomon ([Reed & Solomon, 1960](#ref-rs1960)) solved this using the polynomial root bound over any finite field $`\mathbb{F}`$ with $`\lvert\mathbb{F}\rvert \ge N`$: a nonzero polynomial of degree &lt; <i>K</i> has at most <i>K</i> − 1 roots in $`\mathbb{F}`$.

Fix <i>N</i> **distinct** evaluation points $`\xi_0, \xi_1, \dots, \xi_{N-1} \in \mathbb{F}`$. A polynomial $`f(x) \in \mathbb{F}[x]`$ of degree &lt; <i>K</i> has <i>K</i> coefficients and is uniquely determined by its values at **any** <i>K</i> distinct points.

**1. Systematic Encoding:** Partition the <i>N</i> evaluation points into <i>K</i> data points <i>ξ</i><sub>0</sub>, …, <i>ξ</i><sub><i>K</i>−1</sub> and <i>R</i> parity points <i>ξ</i><sub><i>K</i></sub>, …, <i>ξ</i><sub><i>N</i>−1</sub>. Given data symbols $`d_0, \dots, d_{K-1} \in \mathbb{F}`$, there exists a **unique** polynomial $`f(x) \in \mathbb{F}[x]_{\lt K}`$ satisfying:

```math
f(\xi_k) = d_k \qquad \text{for } k = 0, \dots, K - 1.
```

The <i>R</i> parity symbols are the evaluations of that same polynomial at the <i>R</i> parity points:

```math
p_r = f(\xi_{K+r}) \qquad \text{for } r = 0, \dots, R - 1.
```

Because the original data shards appear unmodified in the codeword, the code is **systematic**.

**2. Arbitrary Erasure Decoding (MDS Guarantee):** Suppose up to <i>R</i> shards are lost, leaving a surviving index set $`\mathcal{I}_{\text{surv}} \subseteq \{0, \dots, N-1\}`$ with $`\lvert\mathcal{I}_{\text{surv}}\rvert \ge K`$. Pick any <i>K</i>-element subset $`\mathcal{I}_K \subseteq \mathcal{I}_{\text{surv}}`$. By Lagrange interpolation (equivalently, the Chinese Remainder Theorem in $`\mathbb{F}[x]`$ modulo $`\prod_{i \in \mathcal{I}_K}(x - \xi_i)`$), the unique degree-&lt; <i>K</i> polynomial matching the surviving shards is:

```math
f(x) = \sum_{i \in \mathcal{I}_K} c_i \prod_{\substack{j \in \mathcal{I}_K \\ j \neq i}} \frac{x - \xi_j}{\xi_i - \xi_j}.
```

Evaluating <i>f</i>(<i>ξ</i><sub><i>e</i></sub>) at every erased index $`e \notin \mathcal{I}_{\text{surv}}`$ recovers every missing shard identically. No two distinct degree-&lt; <i>K</i> polynomials can agree at <i>K</i> points (otherwise their nonzero difference would have ≥ <i>K</i> roots despite degree &lt; <i>K</i>), proving the code is **exact MDS**.

### 1.3 Why Direct <i>O</i>(<i>K R</i>) Matrix Coding Hits a Wall

In classical Cauchy or Vandermonde Reed–Solomon codes (used for small <i>N</i> or small <i>R</i>), systematic encoding computes each parity shard as a linear combination of all <i>K</i> data shards:

```math
p_r = \sum_{j=0}^{K-1} G_{r, j} \, d_j, \qquad G_{r, j} = \frac{1}{x_r \oplus y_j} \quad (\text{Cauchy matrix}),
```

where the parity points {<i>x</i><sub>0</sub>, …, <i>x</i><sub><i>R</i>−1</sub>} are pairwise distinct, the data points {<i>y</i><sub>0</sub>, …, <i>y</i><sub><i>K</i>−1</sub>} are pairwise distinct, and the two sets are disjoint (<i>x</i><sub><i>r</i></sub> ≠ <i>y</i><sub><i>j</i></sub> for all <i>r</i>, <i>j</i>).

- **Encode cost (per symbol lane):** <i>O</i>(<i>K</i> · <i>R</i>) field multiplications.
- **Decode cost:** <i>O</i>(<i>e</i><sub><i>D</i></sub><sup>3</sup>) scalar field operations (or <i>O</i>(<i>e</i><sub><i>D</i></sub><sup>2</sup>) via Cauchy-structure inversion) to invert an <i>e</i><sub><i>D</i></sub> × <i>e</i><sub><i>D</i></sub> submatrix for <i>e</i><sub><i>D</i></sub> ≤ <i>R</i> missing *data* shards, plus <i>O</i>(<i>K</i> · <i>e</i><sub><i>D</i></sub>) per-lane vector multiplications (and <i>O</i>(<i>K</i> · <i>e</i><sub><i>P</i></sub>) to re-generate <i>e</i><sub><i>P</i></sub> missing parity shards if requested).

When <i>K</i> and <i>R</i> are small (or for XOR-only RAID-5 at <i>R</i> = 1 and RAID-6 at <i>R</i> = 2), direct matrix coding reads each data shard once with zero transform scratch memory. At large counts (e.g., <i>K</i> = 24,576, <i>R</i> = 8,192), however, direct matrix encoding requires <i>K</i> · <i>R</i> ≈ 2.01 × 10<sup>8</sup> field multiplications per 2-byte lane—hundreds of times more arithmetic than a block-structured additive FFT transform, whose per-lane payload cost is <i>O</i>(<i>N</i>(1 + log min(<i>K</i>, <i>R</i>))) for <i>K</i>, <i>R</i> ≥ 1.

#### Row-0 & Column-0 All-Ones Normalized Cauchy Matrix

For canonical direct systematic coding over GF(2<sup>8</sup>) (<i>N</i> ≤ 256, <i>R</i> ≥ 3) and over GF(2<sup>16</sup>) (256 &lt; <i>N</i> ≤ 65,536, <i>R</i> ≥ 2), identify each integer index <i>i</i> ∈ [0, <i>N</i>) with the corresponding field element $`\iota(i) \in \mathbb{F}_{2^b}`$ via its binary bit representation (so `0` maps to 0 and integer `xor` agrees with field addition ⊕). Writing <i>x</i><sub><i>r</i></sub> = <i>ι</i>(<i>K</i> + <i>r</i>) and <i>y</i><sub><i>j</i></sub> = <i>ι</i>(<i>j</i>)—which are pairwise distinct within each set and disjoint across sets because 0 ≤ <i>j</i> &lt; <i>K</i> ≤ <i>K</i> + <i>r</i> &lt; 2<sup><i>b</i></sup>—Cheetah replaces the raw Cauchy matrix <i>C</i><sub><i>r</i>, <i>j</i></sub> = (<i>x</i><sub><i>r</i></sub> ⊕ <i>y</i><sub><i>j</i></sub>)<sup>−1</sup> with the **Row-0 & Column-0 Normalized Cauchy Matrix**:

```math
C'_{r, j} = \frac{x_r \, (x_0 \oplus y_j)}{x_0 \, (x_r \oplus y_j)}, \qquad r \in [0, R),\quad j \in [0, K).
```

**Exact MDS Proof & Zero-Multiply Structure:**
1. **Row 0 is pure RAID-5 XOR:** Setting <i>r</i> = 0 gives $`C'_{0, j} = \frac{x_0(x_0 \oplus y_j)}{x_0(x_0 \oplus y_j)} = 1`$ for every <i>j</i> ∈ [0, <i>K</i>)—parity shard <i>P</i><sub>0</sub> costs **zero multiplications**.
2. **Column 0 is pure XOR:** Since <i>y</i><sub>0</sub> = <i>ι</i>(0) = 0, setting <i>j</i> = 0 gives $`C'_{r, 0} = \frac{x_r \, x_0}{x_0 \, x_r} = 1`$ for every <i>r</i> ∈ [0, <i>R</i>)—data shard <i>D</i><sub>0</sub> accumulates across all <i>R</i> parity shards with **zero multiplications**.
3. **Exact MDS Recovery from Nonzero Square Minors:** Factor <i>C</i>′ = <i>D</i><sub><i>R</i></sub> · <i>C</i> · <i>D</i><sub><i>C</i></sub> where <i>D</i><sub><i>R</i></sub> = diag(<i>x</i><sub><i>r</i></sub> / <i>x</i><sub>0</sub>) and <i>D</i><sub><i>C</i></sub> = diag(<i>x</i><sub>0</sub> ⊕ <i>y</i><sub><i>j</i></sub>). Every diagonal entry is nonzero (since 0 &lt; <i>K</i> ≤ <i>K</i> + <i>r</i> &lt; 2<sup><i>b</i></sup> ⇒ <i>x</i><sub><i>r</i></sub> ≠ 0 and <i>j</i> &lt; <i>K</i> ⇒ <i>x</i><sub>0</sub> ⊕ <i>y</i><sub><i>j</i></sub> ≠ 0). Because every square submatrix of a Cauchy matrix over disjoint point sets is nonsingular, every square submatrix of <i>C</i>′ satisfies $`\det(C'_{\mathcal{R}, \mathcal{J}}) = \det(D_{R, \mathcal{R}}) \det(C_{\mathcal{R}, \mathcal{J}}) \det(D_{C, \mathcal{J}}) \neq 0`$. Whenever <i>e</i><sub><i>D</i></sub> data shards indexed by $`\mathcal{J}`$ and <i>e</i><sub><i>P</i></sub> parity shards are lost with <i>e</i><sub><i>D</i></sub> + <i>e</i><sub><i>P</i></sub> ≤ <i>R</i>, at least <i>R</i> − <i>e</i><sub><i>P</i></sub> ≥ <i>e</i><sub><i>D</i></sub> parity shards survive; selecting any <i>e</i><sub><i>D</i></sub>-element subset $`\mathcal{R}`$ of surviving parity rows and subtracting the surviving data contributions reduces recovery to solving the invertible <i>e</i><sub><i>D</i></sub> × <i>e</i><sub><i>D</i></sub> linear system $`C'_{\mathcal{R}, \mathcal{J}} \, \mathbf{d}_{\mathcal{J}} = \mathbf{p}'_{\mathcal{R}}`$, which has a unique solution. ■

This normalization removes <i>K</i> + <i>R</i> − 1 multiplications per lane (**−32.5%** on 10 + 4, **−29.7%** on 16 + 4, **−40.0%** on 10 + 3). For its tiled SIMD and hoisted-nibble realization across all 7 ISAs, see [code_details.md §3](code_details.md#3-seven-isa-cpu-dispatch-build-isolation--simd-kernels).

<a id="algo-01"></a>
#### Unit-Row-0 Low-Erasure Fastpaths, <i>O</i>(<i>e</i><sup>2</sup>) Schechter–Cauchy Inversion &amp; <i>O</i>(<i>e</i> · <i>K</i>) Merged Repair

When a systematic generator matrix <i>G</i> satisfies the **unit-row-0 precondition** $`G_{0, j} = 1`$ for every $`j \in [0, K)`$—which holds identically for RAID-5, projective RAID-6, and the Row-0 &amp; Column-0 Normalized Cauchy matrix above, while explicitly excluding non-uniform generator rows where $`G_{0, j} \neq 1`$—small erasure recovery collapses without general matrix inversion:

1. **Single Data Erasure (<i>e</i><sub><i>D</i></sub> = 1, Surviving <i>P</i><sub>0</sub>):** When data shard <i>D</i><sub><i>a</i></sub> is erased and row-0 parity <i>P</i><sub>0</sub> survives, the parity check $`P_0 = \bigoplus_{j=0}^{K-1} D_j`$ yields

```math
D_a = P_0 \;\oplus\; \bigoplus_{\substack{0 \le j \lt K \\ j \neq a}} D_j
```

   with **zero field multiplications** and zero auxiliary inversion workspace.
2. **Double Data Erasure (<i>e</i><sub><i>D</i></sub> = 2, Surviving <i>P</i><sub>0</sub> and <i>P</i><sub><i>r</i></sub>):** When data shards {<i>D</i><sub><i>a</i></sub>, <i>D</i><sub><i>b</i></sub>} are erased and row-0 parity <i>P</i><sub>0</sub> together with any second parity row <i>P</i><sub><i>r</i></sub> ($`r \ge 1`$) survive, subtracting the <i>K</i> − 2 surviving data shards (costing **1 multiply-accumulate + 1 XOR** per surviving shard) yields the two residuals

```math
S_0 := P_0 \;\oplus\; \bigoplus_{j \notin \{a, b\}} D_j = D_a \oplus D_b, \qquad S_r := P_r \;\oplus\; \bigoplus_{j \notin \{a, b\}} G_{r, j} D_j = G_{r, a} D_a \oplus G_{r, b} D_b.
```

   Because the 2 × 2 MDS minor has determinant $`G_{r, a} \oplus G_{r, b} \neq 0`$, setting $`d := (G_{r, a} \oplus G_{r, b})^{-1}`$ and eliminating <i>D</i><sub><i>a</i></sub> = <i>S</i><sub>0</sub> ⊕ <i>D</i><sub><i>b</i></sub> yields

```math
D_b = d \cdot \big(S_r \oplus G_{r, a} S_0\big), \qquad D_a = S_0 \oplus D_b,
```

   solving the 2 × 2 post-residual system in **2 field multiplications + 2 XORs** per symbol lane (1 multiply-accumulate + 1 scaling multiply + 1 XOR, halving a general 2 × 2 inverse's 4 multiplications).

**Theorem 1.1 (Schechter–Cauchy <i>O</i>(<i>e</i><sup>2</sup>) Inversion &amp; <i>O</i>(<i>e</i> · <i>K</i>) Merged Repair Matrix, [Schechter, 1959](#ref-schechter1959)).** *Let $`C'_{r, j} = \frac{x_r (x_0 \oplus y_j)}{x_0 (x_r \oplus y_j)}`$ be the Row-0 &amp; Column-0 Normalized Cauchy matrix on pairwise-distinct, disjoint sets $`\{x_0, \dots, x_{R-1}\}`$ and $`\{y_0, \dots, y_{K-1}\}`$ with $`0 \notin \{x_0, \dots, x_{R-1}\}`$ (and $`y_0 = 0`$ for canonical column-0 unit normalization). Given $`e \le R`$ erased data indices $`\mathcal{J} = \{j_0, \dots, j_{e-1}\}`$, surviving data indices $`\mathcal{S} = [0, K) \setminus \mathcal{J}`$, and $`e`$ surviving parity indices $`\mathcal{R} = \{r_0, \dots, r_{e-1}\}`$, define the two degree-e monic nodal polynomials*

```math
A(z) := \prod_{u=0}^{e-1} (z \oplus x_{r_u}), \qquad B(z) := \prod_{v=0}^{e-1} (z \oplus y_{j_v}).
```

*Set the scalar weights*

```math
\alpha_v := \frac{A(y_{j_v})}{(x_0 \oplus y_{j_v})\, B'(y_{j_v})}, \qquad \beta_u := \frac{x_0 \, B(x_{r_u})}{x_{r_u} \, A'(x_{r_u})}, \qquad \gamma_s := (x_0 \oplus y_s)\, \frac{B(y_s)}{A(y_s)} \quad (s \in \mathcal{S}).
```

*Then:*
1. **<i>O</i>(<i>e</i><sup>2</sup>) Exact Inverse:** *The inverse of the $`e \times e`$ submatrix $`C'_{\mathcal{R}, \mathcal{J}}`$ is given in closed form by*

```math
\big(C'_{\mathcal{R}, \mathcal{J}}\big)^{-1}_{v, u} = \frac{\alpha_v \, \beta_u}{x_{r_u} \oplus y_{j_v}} \qquad (0 \le v, u \lt e),
```

   *requiring $`O(e^2)`$ scalar field operations (with [Montgomery, 1987](#ref-montgomery1987) batch inversion for denominators) rather than $`O(e^3)`$ Gaussian elimination.*
2. **<i>O</i>(<i>e</i> · <i>K</i>) Merged Single-Pass Repair Matrix:** *The merged systematic recovery operator $`M := (C'_{\mathcal{R}, \mathcal{J}})^{-1} C'_{\mathcal{R}, \mathcal{S}} \in \mathbb{F}^{e \times (K - e)}`$ expressing every erased data shard directly as $`D_{j_v} = \bigoplus_{s \in \mathcal{S}} M_{v, s} D_s \oplus \bigoplus_{u=0}^{e-1} (C'_{\mathcal{R}, \mathcal{J}})^{-1}_{v, u} P_{r_u}`$ collapses via partial fractions to*

```math
M_{v, s} = \frac{\alpha_v \, \gamma_s}{y_{j_v} \oplus y_s} \qquad (0 \le v \lt e,\; s \in \mathcal{S}),
```

   *eliminating the $`O(e^2 K)`$ matrix-matrix product in favor of $`O(e \cdot K)`$ scalar setup.*

*Proof.*
1. Write $`C'_{\mathcal{R}, \mathcal{J}} = D_R \, C_{\mathcal{R}, \mathcal{J}} \, D_C`$ with $`D_R = \mathrm{diag}(x_{r_u} / x_0)`$, $`D_C = \mathrm{diag}(x_0 \oplus y_{j_v})`$, and raw Cauchy block $`C_{u, v} = (x_{r_u} \oplus y_{j_v})^{-1}`$. For any fixed $`w \in [0, e)`$, the rational function $`f_w(z) := \frac{B(z)}{A(z)(z \oplus y_{j_w})}`$ has degree $`-1`$ and simple poles strictly at $`\{x_{r_0}, \dots, x_{r_{e-1}}\}`$ (the pole at $`y_{j_w}`$ cancels against the factor $`(z \oplus y_{j_w})`$ in $`B(z)`$). Its partial-fraction expansion is therefore $`f_w(z) = \sum_{u=0}^{e-1} \frac{B(x_{r_u})}{A'(x_{r_u})(x_{r_u} \oplus y_{j_w})(z \oplus x_{r_u})}`$. Evaluating at $`z = y_{j_v}`$ gives $`0`$ for $`v \neq w`$ (since $`B(y_{j_v}) = 0`$) and $`B'(y_{j_w}) / A(y_{j_w})`$ for $`v = w`$. Multiplying by $`A(y_{j_v}) / B'(y_{j_v})`$ establishes $`(C_{\mathcal{R}, \mathcal{J}})^{-1}_{v, u} = \frac{A(y_{j_v}) B(x_{r_u})}{B'(y_{j_v}) A'(x_{r_u}) (x_{r_u} \oplus y_{j_v})}`$, and left-multiplying by $`D_C^{-1}`$ and right-multiplying by $`D_R^{-1}`$ yields $`\alpha_v \beta_u / (x_{r_u} \oplus y_{j_v})`$.
2. For any surviving data point $`y_s`$ ($`s \in \mathcal{S}`$, disjoint from all $`x_{r_u}`$ and $`y_{j_v}`$), the $`(v, s)`$ entry of $`M`$ is

```math
M_{v, s} = \sum_{u=0}^{e-1} \frac{\alpha_v \, \beta_u}{x_{r_u} \oplus y_{j_v}} \cdot \frac{x_{r_u} (x_0 \oplus y_s)}{x_0 (x_{r_u} \oplus y_s)} = \alpha_v (x_0 \oplus y_s) \sum_{u=0}^{e-1} \frac{B(x_{r_u})}{A'(x_{r_u})(x_{r_u} \oplus y_{j_v})(x_{r_u} \oplus y_s)}.
```

   Applying partial-fraction expansion to the strictly proper rational function $`g_{v, s}(z) := \frac{B(z)}{A(z)(z \oplus y_{j_v})(z \oplus y_s)}`$ (which has simple poles at $`\{x_{r_u}\}`$ and at $`y_s`$, while $`y_{j_v}`$ is removable) and noting that the sum of residues of a rational function of degree $`-2`$ vanishes identically in every field gives

```math
\sum_{u=0}^{e-1} \frac{B(x_{r_u})}{A'(x_{r_u})(x_{r_u} \oplus y_{j_v})(x_{r_u} \oplus y_s)} = \frac{B(y_s)}{A(y_s)(y_s \oplus y_{j_v})}.
```

   Substituting this identity yields $`M_{v, s} = \alpha_v (x_0 \oplus y_s) \frac{B(y_s)}{A(y_s)(y_{j_v} \oplus y_s)} = \frac{\alpha_v \gamma_s}{y_{j_v} \oplus y_s}`$. ■

*(Note: When $`e`$ small erasures instead satisfy a Vandermonde system $`V_{k, j} = x_j^k`$—as in dual-Lagrange post-solves over polynomial evaluation domains—the rows of $`V^{-1}`$ are the coefficients of the $`e`$ Lagrange basis polynomials $`L_j(X) = \prod_{m \neq j}(X \oplus x_m) / \prod_{m \neq j}(x_j \oplus x_m)`$. Forming the shared monic product $`P(X) = \prod_{m=0}^{e-1}(X \oplus x_m)`$ once in $`O(e^2)`$ and extracting each numerator $`P(X)/(X \oplus x_j)`$ via $`O(e)`$ synthetic division builds $`V^{-1}`$ in $`O(e^2)`$ scalar operations, while tiny fixed-$`e`$ paths may expand each $`L_j`$ directly.)*

Breaking past the <i>O</i>(<i>K R</i>) wall requires evaluating and interpolating polynomials of degree &lt; <i>K</i> in **<i>O</i>(<i>N</i>(1 + log min(<i>K</i>, <i>R</i>)))** payload operations via additive FFTs over binary finite fields.

---

## 2. Binary Finite Fields & Artin–Schreier Towers

Computer memory is organized in bits and bytes, so erasure codes work over **characteristic-2** finite fields GF(2<sup><i>b</i></sup>). In characteristic 2:

- Addition and subtraction coincide and equal bitwise XOR: <i>a</i> + <i>b</i> = <i>a</i> − <i>b</i> = <i>a</i> ⊕ <i>b</i>, and <i>a</i> ⊕ <i>a</i> = 0.
- The **Freshman's Dream** holds identically: (<i>a</i> ⊕ <i>b</i>)<sup>2<sup><i>k</i></sup></sup> = <i>a</i><sup>2<sup><i>k</i></sup></sup> ⊕ <i>b</i><sup>2<sup><i>k</i></sup></sup> for every integer <i>k</i> ≥ 0.
- The **Frobenius map** <i>φ</i><sub><i>k</i></sub>(<i>x</i>) := <i>x</i><sup>2<sup><i>k</i></sup></sup> is therefore a field automorphism (both GF(2)-linear and multiplicative).

### 2.1 Base Field $`\mathbb{F}_{2^8}`$ (`0x11B`)

Cheetah constructs all larger fields atop the standard 8-bit finite field (the AES polynomial):

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x + 1) \qquad (\text{hex } \mathtt{0x11B}).
```

Each element <i>a</i> ∈ GF(2<sup>8</sup>) is one byte $`\sum_{i=0}^{7} a_i x^i \leftrightarrow \sum_{i=0}^{7} a_i 2^i`$. Two algebraic structures inside GF(2<sup>8</sup>) recur throughout Cheetah:

**1. Absolute Trace:** The trace map $`\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2} : \mathbb{F}_{2^8} \to \mathbb{F}_2`$ is defined by:

```math
\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(a) := \sum_{r=0}^{7} a^{2^r} = a + a^2 + a^4 + a^8 + a^{16} + a^{32} + a^{64} + a^{128} \in \{0, 1\}.
```

Because Tr(<i>a</i>)<sup>2</sup> + Tr(<i>a</i>) = <i>a</i><sup>256</sup> + <i>a</i> = 0, the trace always lands in GF(2) = {0, 1}, is GF(2)-linear (Tr(<i>a</i> ⊕ <i>b</i>) = Tr(<i>a</i>) ⊕ Tr(<i>b</i>)), and partitions GF(2<sup>8</sup>) into two halves of 128 elements each:

- <i>H</i><sub>0</sub> := {<i>z</i> ∈ GF(2<sup>8</sup>) : Tr(<i>z</i>) = 0} (a 7-dimensional GF(2)-subspace equal to the Artin–Schreier image {<i>x</i><sup>2</sup> + <i>x</i> : <i>x</i> ∈ GF(2<sup>8</sup>)}).
- <i>H</i><sub>1</sub> := {<i>z</i> ∈ GF(2<sup>8</sup>) : Tr(<i>z</i>) = 1} = <i>α</i> ⊕ <i>H</i><sub>0</sub> for any trace-1 element <i>α</i>.

The smallest nonzero trace-1 element in `0x11B` is <i>α</i> = <i>x</i><sup>5</sup> = `0x20`.

**2. Quadratic Subfield GF(4) ⊂ GF(2<sup>8</sup>):** Since 2 ∣ 8, GF(2<sup>8</sup>) contains a unique 4-element subfield satisfying <i>z</i><sup>4</sup> = <i>z</i> (equivalently <i>z</i><sup>2</sup> + <i>z</i> + 1 = 0 for its two non-prime elements):

```math
\mathbb{F}_4 = \{0,\; 1,\; \zeta_4,\; \zeta_4^2\} = \{\mathtt{0x00},\; \mathtt{0x01},\; \mathtt{0xBC},\; \mathtt{0xBD}\}, \qquad \zeta_4^2 + \zeta_4 + 1 = 0,\quad \zeta_4^3 = 1.
```

### 2.2 Quadratic Artin–Schreier Tower $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)`$

For <i>N</i> &gt; 256 shards, 8-bit symbols no longer provide enough distinct evaluation points (|GF(2<sup>8</sup>)| = 256). Rather than defining GF(2<sup>16</sup>) via an unstructured degree-16 irreducible polynomial over GF(2), Cheetah builds GF(2<sup>16</sup>) as a **degree-2 Artin–Schreier extension** ([Artin &amp; Schreier, 1927](#ref-as1927)) over GF(2<sup>8</sup>):

```math
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u] / (u^2 + u + \alpha), \qquad \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = 1 \quad (\text{canonical } \alpha = \mathtt{0x20}).
```

**Proof of Irreducibility:** Suppose <i>u</i><sup>2</sup> + <i>u</i> + <i>α</i> = 0 had a root <i>r</i> ∈ GF(2<sup>8</sup>). Applying the GF(2)-linear trace gives:

```math
\mathrm{Tr}(r^2 + r) + \mathrm{Tr}(\alpha) = 0 \implies \mathrm{Tr}(r^2) + \mathrm{Tr}(r) + 1 = 0.
```

Because Tr(<i>r</i><sup>2</sup>) = Tr(<i>r</i>) in GF(2<sup>8</sup>) (raising each term <i>r</i><sup>2<sup><i>i</i></sup></sup> to the square cyclically permutes the same 8 powers), Tr(<i>r</i><sup>2</sup> + <i>r</i>) = 0, yielding 1 = 0. Thus <i>u</i><sup>2</sup> + <i>u</i> + <i>α</i> is irreducible for **all 128** trace-1 elements <i>α</i> ∈ <i>H</i><sub>1</sub>. ■

Every element <i>a</i> ∈ GF(2<sup>16</sup>) has the unique two-byte tower representation:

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

Because <i>φ</i><sub>8</sub> fixes every element of GF(2<sup>8</sup>), conjugating **any** 16-bit element costs **one XOR**:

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

Since <i>a</i> ≠ 0 implies <i>N</i><sub>16/8</sub>(<i>a</i>) ≠ 0, inverting a 16-bit element reduces to inverting a single 8-bit norm in GF(2<sup>8</sup>).

**3. Pre-Folded 3-Multiply Karatsuba Constant Multiplication:** Expanding (<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i>)(<i>w</i><sub>0</sub> + <i>w</i><sub>1</sub> <i>u</i>) mod (<i>u</i><sup>2</sup> + <i>u</i> + <i>α</i>) gives:

```math
r_0 = a_0 w_0 \oplus \alpha a_1 w_1, \qquad r_1 = a_0 w_1 \oplus a_1 w_0 \oplus a_1 w_1.
```

For any **constant** multiplier <i>w</i> = <i>w</i><sub>0</sub> + <i>w</i><sub>1</sub> <i>u</i>, precompute three GF(2<sup>8</sup>) constants:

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

Every general 16-bit constant product thus costs **3 GF(2<sup>8</sup>) multiplies + 3 XORs** (and whenever <i>w</i><sub>1</sub> = 0, i.e., a **subfield scalar** <i>w</i> ∈ GF(2<sup>8</sup>) ∖ {0, 1}, the product decouples into (<i>a</i><sub>0</sub> <i>K</i><sub>0</sub>, <i>a</i><sub>1</sub> <i>K</i><sub>0</sub>)—just **2 GF(2<sup>8</sup>) multiplies and 0 overhead XORs**, i.e., 1.0 multiply per byte!). Because Tr(<i>α</i>) = 1 implies <i>α</i> ∉ {0, 1}, the conditions <i>w</i><sub>1</sub> = 1 and <i>K</i><sub>1</sub> = <i>α</i> <i>w</i><sub>1</sub> = 1 are mutually exclusive, partitioning all 65,536 elements of GF(2<sup>16</sup>) into **15 exact sparse-constant classes** (tabulated in [code_details.md §2](code_details.md#twiddle-classes)).

<a id="sec-2-3"></a>
### 2.3 Degree-4 Iterated Quadratic Tower $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta)`$

To scale past <i>N</i> = 65,536 shards up to <i>N</i> = 16,777,216 (2<sup>24</sup>), Cheetah stacks a second Artin–Schreier extension atop GF(2<sup>16</sup>):

```math
\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v] / (v^2 + v + \beta), \qquad \mathrm{Tr}_{\mathbb{F}_{2^{16}}/\mathbb{F}_2}(\beta) = \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\mathrm{Tr}_{16/8}(\beta)) = 1.
```

Applying the GF(2<sup>8</sup>)-Frobenius <i>φ</i><sub>8</sub>(<i>x</i>) = <i>x</i><sup>2<sup>8</sup></sup> to <i>v</i><sup>2</sup> = <i>v</i> + <i>β</i> yields <i>φ</i><sub>8</sub>(<i>v</i>) = <i>v</i> + <i>δ</i>(<i>β</i>), where $`\delta(\beta) := \sum_{r=0}^{7} \beta^{2^r}`$. To make <i>φ</i><sub>8</sub> maximally sparse, Cheetah selects <i>β</i> = <i>b</i><sub>0</sub> + <i>α u</i> such that <i>δ</i>(<i>β</i>) = <i>u</i>. Expanding <i>δ</i>(<i>α u</i>) using $`u^{2^r} = u + \sum_{i=0}^{r-1} \alpha^{2^i}`$ gives:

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

Writing any 4-byte element of the **32-dimensional ambient field** GF(2<sup>32</sup>) as <i>x</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> + <i>a</i><sub>3</sub> <i>u v</i> (<i>a</i><sub><i>i</i></sub> ∈ GF(2<sup>8</sup>)) and noting <i>φ</i><sub>8</sub>(<i>uv</i>) = (<i>u</i> + 1)(<i>v</i> + <i>u</i>) = <i>uv</i> + <i>v</i> + <i>α</i>:

```math
\phi_8(a_0, a_1, a_2, a_3) = (a_0 \oplus a_1 \oplus \alpha a_3,\; a_1 \oplus a_2,\; a_2 \oplus a_3,\; a_3),
```

```math
\phi_{16}(a_0, a_1, a_2, a_3) = (a_0 \oplus a_2,\; a_1 \oplus a_3,\; a_2,\; a_3).
```

Restricting evaluation points to the **24-dimensional evaluation subspace** <i>W</i><sub>24</sub> := {<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> : <i>a</i><sub><i>i</i></sub> ∈ GF(2<sup>8</sup>)} ⊂ GF(2<sup>32</sup>) (where <i>a</i><sub>3</sub> = 0; data symbols themselves remain arbitrary elements of the full 32-bit field GF(2<sup>32</sup>)), both <i>φ</i><sub>8</sub> and <i>φ</i><sub>16</sub> cost **zero multiplications**:

```math
\phi_8(a_0 + a_1 u + a_2 v) = (a_0 \oplus a_1) + (a_1 \oplus a_2) u + a_2 v, \qquad \phi_{16}(x) \oplus x = a_2 \in \mathbb{F}_{2^8}.
```

<a id="prop-toom25"></a>
#### Tower-Native 5-Const-Mul 7-Point Toom-2.5 Multiplication in GF(2<sup>32</sup>)

A single isolated product in the iterated quadratic tower $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)[v]/(v^2 + v + \beta)`$ costs 9 base-field $`\mathbb{F}_{2^8}`$ multiplications via nested 3 × 3 Karatsuba (versus 16 for full 4 × 4 schoolbook, or 12 for hybrid Karatsuba-over-schoolbook). When computing multi-output linear combinations $`Y_r = \bigoplus_{j} w_{r, j} \, X_j`$ across $`k_{\text{out}}`$ outputs simultaneously, the canonical tower $`(\alpha, \beta) = (\mathtt{0x20}, \mathtt{0x2000})`$ admits an evaluation–interpolation factorization over $`\mathbb{F}_{2^8}`$ that reduces the per-output bilinear inner-product cost from **9 to 7** $`\mathbb{F}_{2^8}`$ multiplications while keeping forward evaluation to just **5 constant $`\mathbb{F}_{2^8}`$ multiplies** per input vector.

**Proposition 2.1 (Tower-Native 7-Point Toom-2.5 Isomorphism in $`\mathbb{F}_{2^{32}}`$):** *Over the canonical tower with $`\alpha = \mathtt{0x20}`$, $`\alpha^{-1} = \mathtt{0x3A}`$, $`\gamma := \sqrt{\alpha} = \mathtt{0xC5}`$ ($`\gamma^2 = \mathtt{0x20}`$), $`\zeta := \mathtt{0xBC} \in \mathbb{F}_4 \setminus \{0, 1\}`$ ($`\zeta^2 = \mathtt{0xBD} = \zeta \oplus 1`$), and $`\beta = \alpha u`$, define the quadratic substitution polynomial $`U(t) := \alpha^{-1}(t^2 + t) = \mathtt{0x3A}(t^2 + t) \in \mathbb{F}_{2^8}[t]`$. Then:*

1. **Univariate Polynomial Embedding:** *Because $`v^2 + v = \alpha u`$ implies $`u = \alpha^{-1}(v^2 + v) = U(v)`$, substituting $`t = v`$ induces the ring isomorphism*

```math
\mathbb{F}_{2^{32}} \;\cong\; \mathbb{F}_{2^8}[t] / \big(U(t)^2 + U(t) + \mathtt{0x20}\big), \qquad a = a_0 + a_1 u + a_2 v + a_3 u v \;\longmapsto\; P_a(t) := a_0 + a_1 U(t) + t\big(a_2 + a_3 U(t)\big),
```

   *where $`\deg P_a \le 3`$ and $`\deg(P_a P_b) \le 6`$ is uniquely determined by seven evaluations over $`\mathbb{F}_{2^8} \cup \{\infty\}`$.*

2. **5-Const-Mul 7-Point Forward Evaluation:** *Evaluating $`P_a(t)`$ at the seven points $`t \in \{0,\; 1,\; \infty,\; \mathtt{0xBC},\; \mathtt{0xBD},\; \mathtt{0xC5},\; \mathtt{0xC4}\}`$ uses exact values $`U(t) \in \{0,\; 0,\; \infty,\; \mathtt{0x3A},\; \mathtt{0x3A},\; \mathtt{0xD5},\; \mathtt{0xD5}\}`$—specifically:*
   - *At $`t \in \{0, 1\}`$: $`t^2 + t = 0 \implies U(t) = 0`$, giving $`e_0 = a_0`$ and $`e_1 = a_0 \oplus a_2`$ (`0` multiplies).*
   - *At $`t = \infty`$: the leading $`t^3`$ coefficient is $`\mathtt{0x3A}\, a_3`$; rescaling by $`\alpha = \mathtt{0x3A}^{-1}`$ gives $`e_2 = a_3`$ (`0` multiplies, absorbing $`\mathtt{0x3A}^2 = \mathtt{0x33}`$ into the reconstruction column of $`p_2`$).*
   - *At $`t \in \{\zeta, \zeta \oplus 1\} = \{\mathtt{0xBC}, \mathtt{0xBD}\}`$: $`t^2 + t = 1 \implies U(t) = \mathtt{0x3A}`$. Setting $`m_1 := \mathtt{0x3A}\, a_1`$, $`m_3 := \mathtt{0x3A}\, a_3`$, and $`b_z := a_2 \oplus m_3`$ gives $`e_3 = a_0 \oplus m_1 \oplus \mathtt{0xBC}\, b_z`$ and $`e_4 = e_3 \oplus b_z`$ (`3` multiplies).*
   - *At $`t \in \{\gamma, \gamma \oplus 1\} = \{\mathtt{0xC5}, \mathtt{0xC4}\}`$: $`t^2 + t = \mathtt{0x20} \oplus \mathtt{0xC5} = \mathtt{0xE5}`$, so $`U(\mathtt{0xC5}) = U(\mathtt{0xC4}) = \mathtt{0x3A} \cdot \mathtt{0xE5} = 1 \oplus \mathtt{0xC5}\cdot\mathtt{0x3A} = \mathtt{0xD5}`$ and $`\mathtt{0xC5} \cdot U(\mathtt{0xC5}) = \mathtt{0xC5}\cdot\mathtt{0xD5} = 1 \oplus \mathtt{0xC5} = \mathtt{0xC4}`$. Reusing $`m_1`$ and $`m_3`$ yields $`e_5 = a_0 \oplus a_1 \oplus a_3 \oplus \mathtt{0xC5}(m_1 \oplus a_2 \oplus a_3)`$ and $`e_6 = e_5 \oplus a_2 \oplus a_3 \oplus \mathtt{0xC5}\, m_3`$ (`2` additional multiplies).*

   *Thus the entire 7-point transform uses **5 constant $`\mathbb{F}_{2^8}`$ multiplications** over just three constants $`\{\mathtt{0x3A}, \mathtt{0xBC}, \mathtt{0xC5}\}`$.*

3. **7 Pointwise Inner Products & Linear Tower Reconstruction:** *Forming the seven pointwise accumulated planes $`p_k := \bigoplus_{j} e_k(w_{r, j})\, e_k(X_j)`$ ($`0 \le k \le 6`$) costs **7 $`\mathbb{F}_{2^8}`$ multiplies per source–output pair** (vs. 9 for Karatsuba). Inverting the $`7 \times 7`$ Lagrange map and reducing modulo $`U(t)^2 + U(t) + \mathtt{0x20}`$ back to the tower basis $`(c_0, c_1, c_2, c_3)`$ collapses into one fixed $`4 \times 7`$ linear map $`M_{\text{rec}}`$ applied once per output strip; writing $`p_{01} := p_0 \oplus p_1`$, $`p_{34} := p_3 \oplus p_4`$, and $`p_{56} := p_5 \oplus p_6`$:*

```math
\begin{aligned}
c_0 &= \mathtt{0x80}\, p_0 \oplus \mathtt{0xF3}\, p_2 \oplus \mathtt{0xBC}\, p_3 \oplus p_4 \oplus \mathtt{0x40}\, p_5 \oplus \mathtt{0x7C}\, p_6, \\
c_1 &= \mathtt{0xC5}\, p_0 \oplus \mathtt{0x7D}\, p_2 \oplus \mathtt{0x61}\, p_3 \oplus \mathtt{0x63}\, p_4 \oplus \mathtt{0x76}\, p_5 \oplus \mathtt{0xB1}\, p_6, \\
c_2 &= \mathtt{0x80}\, p_{01} \oplus \mathtt{0xBD}\, p_{34} \oplus \mathtt{0x3C}\, p_{56}, \\
c_3 &= \mathtt{0xC5}\, p_{01} \oplus \mathtt{0x02}\, p_{34} \oplus \mathtt{0xC7}\, p_{56}.
\end{aligned}
```

*Proof.* Because the seven evaluation nodes in $`\mathbb{F}_{2^8} \cup \{\infty\}`$ are pairwise distinct, Lagrange interpolation recovers $`P_a(t) P_b(t)`$ uniquely from $`(p_0, \dots, p_6)`$. Verification of $`U(\mathtt{0xC5}) = \mathtt{0xD5}`$ and $`\mathtt{0xC5} \cdot \mathtt{0xD5} = 1 \oplus \mathtt{0xC5}`$ follows directly from $`\mathtt{0xC5}^2 = \mathtt{0x20} = \alpha`$ and $`\alpha^{-1}\alpha = 1`$:

```math
U(\mathtt{0xC5}) = \alpha^{-1}(\gamma^2 \oplus \gamma) = 1 \oplus \alpha^{-1}\gamma = \mathtt{0xD5}, \qquad \gamma\, U(\mathtt{0xC5}) = \gamma \oplus \alpha^{-1}\gamma^2 = \gamma \oplus 1 = \mathtt{0xC4},
```

so $`P_a(\gamma) = a_0 \oplus a_1(1 \oplus \alpha^{-1}\gamma) \oplus \gamma a_2 \oplus (\gamma \oplus 1) a_3 = e_5`$ and $`P_a(\gamma \oplus 1) \oplus P_a(\gamma) = a_2 \oplus U(\gamma)\, a_3 = a_2 \oplus a_3 \oplus \gamma(\alpha^{-1} a_3)`$, confirming $`e_6`$. Finally, since $`t \mapsto t \oplus 1`$ leaves $`U(t)`$ invariant while shifting $`P(t)`$ by $`a_2 + a_3 U(t)`$, the odd-part sums $`(p_{01}, p_{34}, p_{56})`$ isolate $`(c_2, c_3)`$ directly via the bottom two rows of $`M_{\text{rec}}`$ (3 + 3 constant multiplies), while $`p_0, p_2, p_3, p_4, p_5, p_6`$ recover $`(c_0, c_1)`$ modulo $`U(t)^2 + U(t) + \mathtt{0x20}`$ (5 + 6 constant multiplies plus identity $`p_4`$)—giving **17 constant-multiply terms total** across all four rows $`(c_0, c_1, c_2, c_3)`$, amortized once across all accumulated sources. ■

*(Because Proposition 2.1 specializes to canonical $`(\alpha, \beta) = (\mathtt{0x20}, \mathtt{0x2000})`$, implementations guard entry against custom tower parameters before routing multi-output barycentric sums into Toom-2.5; see [code_details.md §3.2 & §3.4](code_details.md#32-512-bit-avx-512gfni-native-leaves).)*

---

## 3. Additive FFTs & the Lin–Chung–Han (LCH) Novel Basis

### 3.1 Why Classical Multiplicative FFTs Break in Binary Fields

A classical Cooley–Tukey radix-2 FFT evaluates a polynomial on a multiplicative subgroup of size 2<sup><i>n</i></sup>, requiring 2<sup><i>n</i></sup> to divide the multiplicative group order |GF(2<sup><i>b</i></sup>)<sup>×</sup>|. In any binary field, however, the multiplicative group has **odd** order:

```math
\lvert\mathbb{F}_{2^8}^*\rvert = 2^8 - 1 = 255 = 3 \cdot 5 \cdot 17, \qquad \lvert\mathbb{F}_{2^{16}}^*\rvert = 2^{16} - 1 = 65{,}535 = 3 \cdot 5 \cdot 17 \cdot 257.
```

There is **no** power-of-two multiplicative subgroup of size ≥ 2.

By contrast, the **additive** group (GF(2<sup><i>b</i></sup>), ⊕) is a <i>b</i>-dimensional vector space over GF(2) of size 2<sup><i>b</i></sup>. Every <i>j</i>-dimensional GF(2)-subspace <i>V</i><sub><i>j</i></sub> ⊂ GF(2<sup><i>b</i></sup>) has exact power-of-two size |<i>V</i><sub><i>j</i></sub>| = 2<sup><i>j</i></sup>. Building divide-and-conquer FFTs over nested additive subspaces <i>V</i><sub>0</sub> ⊂ <i>V</i><sub>1</sub> ⊂ … ⊂ <i>V</i><sub><i>b</i></sub> was pioneered by [Cantor (1989)](#ref-cantor1989) and [Gao & Mateer (2010)](#ref-gm2010), and brought to its modern Reed–Solomon form by [Lin, Chung, & Han (2014)](#ref-lch2014) and [Lin, Al-Naffouri, Han, & Chung (2016)](#ref-lch2016).

### 3.2 Subspace Vanishing Polynomials, Byte Cantor Chains & the LCH Novel Basis

Fix an ordered GF(2)-independent tuple (<i>v</i><sub>0</sub>, <i>v</i><sub>1</sub>, …, <i>v</i><sub><i>D</i>−1</sub>) spanning a <i>D</i>-dimensional subspace <i>V</i><sub><i>D</i></sub> ⊆ GF(2<sup><i>b</i></sup>) (with <i>D</i> = <i>b</i> for <i>b</i> ∈ {8, 16} and <i>D</i> = 24 for <i>W</i><sub>24</sub> ⊂ GF(2<sup>32</sup>)) and an optional affine shift <i>γ</i> ∈ GF(2<sup><i>b</i></sup>). Define the nested subspaces, linear indexing map <i>v</i>(·), and shifted evaluation points:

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

Because <i>V</i><sub><i>j</i></sub> is a GF(2)-subspace, <i>s</i><sub><i>j</i></sub>(<i>x</i>) is **GF(2)-linear** (<i>s</i><sub><i>j</i></sub>(<i>x</i> ⊕ <i>y</i>) = <i>s</i><sub><i>j</i></sub>(<i>x</i>) ⊕ <i>s</i><sub><i>j</i></sub>(<i>y</i>)) and obeys the exact quadratic recurrence:

```math
s_0(x) = x, \qquad \rho_j := s_j(v_j) \neq 0, \qquad s_{j+1}(x) = s_j(x)\left(s_j(x) + \rho_j\right).
```

*Proof:* <i>V</i><sub><i>j</i>+1</sub> = <i>V</i><sub><i>j</i></sub> $`\sqcup`$ (<i>v</i><sub><i>j</i></sub> ⊕ <i>V</i><sub><i>j</i></sub>). For <i>z</i> ∈ <i>V</i><sub><i>j</i></sub>, <i>s</i><sub><i>j</i></sub>(<i>z</i>) = 0; for <i>z</i> ∈ <i>v</i><sub><i>j</i></sub> ⊕ <i>V</i><sub><i>j</i></sub>, <i>s</i><sub><i>j</i></sub>(<i>z</i>) = <i>s</i><sub><i>j</i></sub>(<i>v</i><sub><i>j</i></sub>) = <i>ρ</i><sub><i>j</i></sub>. Hence <i>s</i><sub><i>j</i></sub>(<i>x</i>)(<i>s</i><sub><i>j</i></sub>(<i>x</i>) + <i>ρ</i><sub><i>j</i></sub>) is monic of degree 2<sup><i>j</i>+1</sup> and vanishes on all of <i>V</i><sub><i>j</i>+1</sub>, so it equals <i>s</i><sub><i>j</i>+1</sub>(<i>x</i>) identically. ■

Differentiating <i>s</i><sub><i>j</i>+1</sub>(<i>x</i>) = <i>s</i><sub><i>j</i></sub>(<i>x</i>)<sup>2</sup> + <i>ρ</i><sub><i>j</i></sub> <i>s</i><sub><i>j</i></sub>(<i>x</i>) in characteristic 2 (where the derivative of any square vanishes) gives a **constant** formal derivative:

```math
\kappa_j := s_j'(x) = \prod_{k=0}^{j-1} \rho_k \in \mathbb{F}_{2^b}^* \qquad (\kappa_0 = 1,\;\; \kappa_{j+1} = \rho_j \kappa_j).
```

**Byte Cantor Chain vs. Unit-Normalized Tower Bases:** A **Cantor basis** ([Cantor, 1989](#ref-cantor1989)) fixes <i>e</i><sub>0</sub> = 1 and solves the Artin–Schreier chain:

```math
e_k^2 + e_k = e_{k-1} \qquad (k = 1, \dots, 7).
```

By induction, <i>s</i><sub><i>j</i></sub>(<i>x</i>) = <i>s</i><sub><i>j</i>−1</sub>(<i>x</i>)<sup>2</sup> + <i>s</i><sub><i>j</i>−1</sub>(<i>x</i>) and **<i>ρ</i><sub><i>j</i></sub> = <i>κ</i><sub><i>j</i></sub> = 1** for every stage <i>j</i> ∈ [0, 7]. In GF(2<sup>8</sup>) (`0x11B`), the canonical 8-bit Cantor basis is:

```math
\mathrm{cb}_8 = [\,\mathtt{0x01},\; \mathtt{0xBC},\; \mathtt{0x5C},\; \mathtt{0x0C},\; \mathtt{0xAE},\; \mathtt{0x5A},\; \mathtt{0x0E},\; \mathtt{0x84}\,],
```

with <i>e</i><sub>0</sub> = 1, <i>e</i><sub>1</sub> = <i>ζ</i><sub>4</sub> = `0xBC` ∈ GF(4), span(<i>e</i><sub>0</sub>, …, <i>e</i><sub>6</sub>) = <i>H</i><sub>0</sub>, and Tr(<i>e</i><sub>7</sub>) = Tr(`0x84`) = 1.

> **Important distinction at tower seams:** In Section 4, Cheetah builds its 16-bit and 24-bit evaluation bases by concatenating tower multiples (<i>e</i><sub><i>j</i></sub>, <i>u e</i><sub><i>j</i></sub>, <i>v e</i><sub><i>j</i></sub>). This concatenated basis **breaks the Artin–Schreier chain at the first seam**: <i>v</i><sub>8</sub> = <i>u</i> satisfies <i>v</i><sub>8</sub><sup>2</sup> + <i>v</i><sub>8</sub> = <i>α</i> = `0x20` ≠ `0x84` = <i>v</i><sub>7</sub>. Nevertheless, as proved in Sections 4.1 and 4.3 via the composition identities <i>s</i><sub>8+<i>r</i></sub> = <i>s</i><sub><i>r</i></sub> ∘ <i>s</i><sub>8</sub> and <i>s</i><sub>16+<i>r</i></sub> = <i>s</i><sub><i>r</i></sub> ∘ <i>s</i><sub>16</sub>, **every stage still satisfies the unit-normalized property <i>ρ</i><sub><i>j</i></sub> = <i>κ</i><sub><i>j</i></sub> = 1** and adjacent GF(4) pairing!

**The LCH Novel Polynomial Basis ([Lin–Chung–Han, 2014](#ref-lch2014)):** Define the normalized subspace polynomials $`\bar{s}_j(x) := s_j(x) / \rho_j`$ (so $`\bar{s}_j(v_j) = 1`$, and $`\bar{s}_j = s_j`$ whenever <i>ρ</i><sub><i>j</i></sub> = 1). For every integer $`k = \sum_{j=0}^{D-1} k_j 2^j \in [0, 2^D)`$, the <i>k</i>-th **novel basis polynomial** is:

```math
\bar{X}_k(x) := \prod_{j : k_j = 1} \bar{s}_j(x), \qquad \deg \bar{X}_k = k.
```

Because $`\{\bar{X}_k\}_{k=0}^{2^D - 1}`$ contains exactly one polynomial of each degree 0, …, 2<sup><i>D</i></sup> − 1, it is a basis for $`\mathbb{F}_{2^b}[x]_{\lt 2^D}`$—and keeping code polynomials directly in the novel basis eliminates basis-conversion preprocessing from erasure encoding and decoding.

### 3.3 LCH Butterflies: Radix-2, Cantor Radix-4, Depth-1 $`\mathbb{F}_4`$ Radix-4, and Radix-8

Consider evaluating $`P(x) = \sum_{k=0}^{2^{j+1}-1} a_k \bar{X}_k(x)`$ on an affine coset <i>ω</i><sub><i>c</i></sub> ⊕ <i>V</i><sub><i>j</i>+1</sub>, split into two half-cosets <i>ω</i><sub><i>c</i></sub> ⊕ <i>V</i><sub><i>j</i></sub> and <i>ω</i><sub><i>c</i></sub> ⊕ <i>v</i><sub><i>j</i></sub> ⊕ <i>V</i><sub><i>j</i></sub>. Write:

```math
P(x) = P_{\text{lo}}(x) + \bar{s}_j(x) \, P_{\text{hi}}(x), \qquad \deg P_{\text{lo}}, \deg P_{\text{hi}} \lt 2^j.
```

Because $`\bar{s}_j`$ vanishes on <i>V</i><sub><i>j</i></sub> and equals 1 at <i>v</i><sub><i>j</i></sub>, it is **constant** on each half-coset. Setting $`w := M_j(c) := \bar{s}_j(\omega_c)`$:

- On <i>ω</i><sub><i>c</i></sub> ⊕ <i>V</i><sub><i>j</i></sub>: $`\bar{s}_j(x) = w`$, so <i>P</i>(<i>x</i>) = <i>P</i><sub>lo</sub>(<i>x</i>) ⊕ <i>w</i> · <i>P</i><sub>hi</sub>(<i>x</i>).
- On <i>ω</i><sub><i>c</i></sub> ⊕ <i>v</i><sub><i>j</i></sub> ⊕ <i>V</i><sub><i>j</i></sub>: $`\bar{s}_j(x) = w \oplus 1`$, so <i>P</i>(<i>x</i>) = <i>P</i><sub>lo</sub>(<i>x</i>) ⊕ (<i>w</i> ⊕ 1) <i>P</i><sub>hi</sub>(<i>x</i>) = (<i>P</i><sub>lo</sub>(<i>x</i>) ⊕ <i>w</i> <i>P</i><sub>hi</sub>(<i>x</i>)) ⊕ <i>P</i><sub>hi</sub>(<i>x</i>).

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

**Stage-Decoupled Depth-1 GF(4)-Endomorphism Radix-4:** Whenever $`\zeta := \bar{s}_{2j}(v_{2j+1}) \in \mathbb{F}_4 \setminus \{0, 1\}`$ and <i>ρ</i><sub>2<i>j</i></sub> = <i>ρ</i><sub>2<i>j</i>+1</sub> = 1, set <i>μ</i><sub>0</sub> := <i>s</i><sub>2<i>j</i></sub>(<i>ω</i><sub><i>c</i></sub>), <i>k</i><sub>2</sub> := <i>μ</i><sub>0</sub><sup>2</sup> + <i>μ</i><sub>0</sub>, and <i>k</i><sub>3</sub> := <i>μ</i><sub>0</sub> <i>k</i><sub>2</sub>. On the four quarter-cosets of <i>ω</i><sub><i>c</i></sub> ⊕ <i>V</i><sub>2<i>j</i>+2</sub>, <i>s</i><sub>2<i>j</i></sub>(<i>x</i>) takes the four values <i>μ</i><sub>0</sub> + <i>z</i> with <i>z</i> ∈ {0, 1, <i>ζ</i>, <i>ζ</i><sup>2</sup>} = GF(4), and <i>s</i><sub>2<i>j</i>+1</sub>(<i>x</i>) = <i>s</i><sub>2<i>j</i></sub>(<i>x</i>)<sup>2</sup> + <i>s</i><sub>2<i>j</i></sub>(<i>x</i>) = <i>k</i><sub>2</sub> + (<i>z</i><sup>2</sup> + <i>z</i>). Expanding the 4-term polynomial $`a_0 + a_1(\mu_0 + z) + a_2(k_2 + z^2 + z) + a_3(\mu_0 + z)(k_2 + z^2 + z)`$ and grouping powers of (1, <i>z</i>, <i>z</i><sup>2</sup> + <i>z</i>, <i>z</i>(<i>z</i><sup>2</sup> + <i>z</i>)) using <i>z</i><sup>2</sup> + <i>z</i> = 0 for <i>z</i> ∈ {0, 1} and <i>z</i><sup>2</sup> + <i>z</i> = 1 for <i>z</i> ∈ {<i>ζ</i>, <i>ζ</i><sup>2</sup>} factors the 4-point transform **algebraically** as:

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
- On **general non-subfield cosets (<i>μ</i><sub>0</sub> ≠ 0)**, <i>S</i>(<i>μ</i><sub>0</sub>) executes **5 parallel general-field multiplies** (general-coefficient multiplicative depth 1) followed by 1 fixed GF(4) multiply inside DFT<sub>GF(4)</sub>(<i>ζ</i>)—costing **17 GF(2<sup>8</sup>) multiplies** in GF(2<sup>16</sup>) versus **12 GF(2<sup>8</sup>) multiplies** (4 tower products) for Standard Cantor Radix-4. Thus it is algebraically advantageous strictly on the <i>μ</i><sub>0</sub> = 0 coset and on pure-subfield stages (see [code_details.md §4](code_details.md#4-cache-hierarchy-blocking-nt-egress--algorithmic-fastpath-crossovers)).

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

Whenever **<i>δ</i><sub><i>j</i></sub> = <i>κ</i><sub><i>j</i></sub> / <i>ρ</i><sub><i>j</i></sub> = 1** for every active stage <i>j</i> &lt; <i>n</i>—true for the byte Cantor basis **and** for both unit-normalized tower bases in Section 4—the formal derivative costs **zero multiplications** (pure XOR accumulation).

### 3.5 Two-Profile Zero-`MidRateFull` Layout, Spillover Block-0 Interpolation & Unified Alg 4 / Alg 5

Earlier LCH codecs fell back to an <i>O</i>(<i>N</i> log <i>N</i>) full-parent path (`MidRateFull`) whenever a non-power-of-two rate near field capacity <i>C</i> = 2<sup><i>D</i></sup> satisfied both nextpow2(<i>R</i>) + <i>K</i> &gt; <i>C</i> and nextpow2(<i>K</i>) + <i>R</i> &gt; <i>C</i> (e.g., 200 + 50 in GF(2<sup>8</sup>), 43,690 + 21,846 in GF(2<sup>16</sup>), or 11,184,810 + 5,592,406 in GF(2<sup>32</sup>)).

Cheetah eliminates `MidRateFull` across all three LCH domains (<i>C</i> = 256, 65,536, and effective capacity 2<sup>22</sup> or 2<sup>24</sup>). For every nontrivial coding configuration (<i>K</i> ≥ 1, <i>R</i> ≥ 1, <i>K</i> + <i>R</i> ≤ <i>C</i>; the degenerate <i>R</i> = 0 case requires no parity transform), (<i>K</i>, <i>R</i>) maps to **one of four block-structured layouts**—`HighRate` (<i>R</i> ≤ <i>K</i>, <i>T</i> = nextpow2(<i>R</i>), <i>N</i><sub>par</sub> = min(<i>C</i>, nextpow2(<i>T</i> + <i>K</i>)), <i>d</i><sub>gap</sub> = <i>T</i> − <i>R</i>, bulk<sub><i>k</i></sub> = min(<i>K</i>, <i>N</i><sub>par</sub> − <i>T</i>), spill = <i>K</i> − bulk<sub><i>k</i></sub>) or `LowRate` (<i>K</i> &lt; <i>R</i>, <i>T</i> = nextpow2(<i>K</i>), <i>N</i><sub>par</sub> = min(<i>C</i>, nextpow2(<i>T</i> + <i>R</i>)), <i>d</i><sub>gap</sub> = <i>T</i> − <i>K</i>, bulk<sub><i>r</i></sub> = min(<i>R</i>, <i>N</i><sub>par</sub> − <i>T</i>), spill = <i>R</i> − bulk<sub><i>r</i></sub>):

| Layout Profile | Degree Bound on <i>P</i> | Data Coordinates | Parity Coordinates | Shortened (Zero) Coordinates | Punctured (Unused) Coordinates |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HighRate Zero-Spillover** (spill = 0) | deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>T</i> | [<i>T</i>, <i>T</i> + <i>K</i>) | [0, <i>R</i>) | [<i>T</i> + <i>K</i>, <i>N</i><sub>par</sub>) | [<i>R</i>, <i>T</i>) |
| **HighRate Spillover** (spill &gt; 0, <i>N</i><sub>par</sub> = <i>C</i>) | deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>R</i> | [<i>T</i>, <i>N</i><sub>par</sub>) ∪ [<i>R</i>, <i>R</i> + spill) | [0, <i>R</i>) | [<i>R</i> + spill, <i>T</i>) | ∅ (**zero punctured!**) |
| **LowRate Zero-Spillover** (spill = 0) | deg <i>P</i> &lt; <i>T</i> | [0, <i>K</i>) | [<i>T</i>, <i>T</i> + <i>R</i>) | [<i>K</i>, <i>T</i>) | [<i>T</i> + <i>R</i>, <i>N</i><sub>par</sub>) |
| **LowRate Spillover** (spill &gt; 0, <i>N</i><sub>par</sub> = <i>C</i>) | deg <i>P</i> &lt; <i>K</i> | [0, <i>K</i>) | [<i>T</i>, <i>N</i><sub>par</sub>) ∪ [<i>K</i>, <i>K</i> + spill) | ∅ | [<i>K</i> + spill, <i>T</i>) |

**Feasibility Invariant:** Whenever spill &gt; 0, we necessarily have <i>N</i><sub>par</sub> = <i>C</i>. In HighRate, <i>K</i> + <i>R</i> ≤ <i>C</i> ⇒ spill = <i>K</i> − (<i>C</i> − <i>T</i>) = (<i>K</i> + <i>R</i> − <i>C</i>) + (<i>T</i> − <i>R</i>) ≤ <i>d</i><sub>gap</sub>; dually in LowRate, spill = <i>R</i> − (<i>C</i> − <i>T</i>) = (<i>K</i> + <i>R</i> − <i>C</i>) + (<i>T</i> − <i>K</i>) ≤ <i>d</i><sub>gap</sub>. Hence overflow shards always fit inside Block 0's <i>d</i><sub>gap</sub> spare slots (with the remaining [<i>R</i> + spill, <i>T</i>) shortened to zero in HighRate Spillover and [<i>K</i> + spill, <i>T</i>) punctured in LowRate Spillover).

#### Top-Block Sum & Spillover Degree Lemma

**Lemma 3.1 (Block-Sum Identity).** *Let <i>N</i><sub>par</sub> = 2<sup><i>n</i></sup> = <i>B</i> · <i>T</i> with <i>T</i> = 2<sup><i>t</i></sup>, and let $`P(x) = \sum_{q=0}^{B-1} Q_q(x)\, \bar{X}_{q T}(x)`$ (where deg <i>Q</i><sub><i>q</i></sub> &lt; <i>T</i>) be any polynomial of degree &lt; <i>N</i><sub>par</sub> written in the novel basis over <i>W</i> = <i>γ</i> ⊕ <i>V</i><sub><i>n</i></sub>. On each block `blk` ∈ {0, …, <i>B</i> − 1} (coset <i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>V</i><sub><i>t</i></sub>), let `IFFT`<sub>`blk`</sub> recover the degree-&lt; <i>T</i> novel-basis interpolant of <i>P</i> restricted to block `blk`. Then:*

```math
\bigoplus_{\text{blk}=0}^{B-1} \mathrm{IFFT}_{\text{blk}}\!\left(P|_{\text{blk}}\right) \;=\; Q_{B-1}(x) \qquad \text{(top } T \text{ novel-basis coefficients of } P\text{)}.
```

*Proof.* On block `blk`, the outer factor $`\bar{X}_{q T}(x)`$ is constant and equals $`\bar{X}_{q T}(\omega_{\text{blk}\cdot T})`$, so $`\mathrm{IFFT}_{\text{blk}}(P|_{\text{blk}}) = \sum_{q=0}^{B-1} Q_q(x) \, \bar{X}_{q T}(\omega_{\text{blk}\cdot T})`$. Summing over all `blk` ∈ [0, <i>B</i>) evaluates the top-stage inverse-transform sum $`\bigoplus_{\text{blk}=0}^{B-1} \bar{X}_{q T}(\omega_{\text{blk}\cdot T})`$, which equals `0` for every <i>q</i> &lt; <i>B</i> − 1 and equals `1` for <i>q</i> = <i>B</i> − 1 (the leading coefficient of an additive-coset polynomial is the XOR sum of its evaluations, normalized by $`\prod_{j=t}^{n-1} \bar{s}_j(v_j) = 1`$). ■

Three immediate consequences govern all of Cheetah's LCH encoding and 1-erasure recovery:

**1. Zero-Spillover HighRate (<i>O</i>(<i>N</i>(1 + log <i>R</i>)) payload transforms):** Because deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>T</i> = (<i>B</i> − 1)<i>T</i>, we have <i>Q</i><sub><i>B</i>−1</sub>(<i>x</i>) ≡ 0, giving the exact block-sum conservation identity:

```math
\mathrm{IFFT}_0(\text{parity}) = \bigoplus_{\text{blk}=1}^{B-1} \mathrm{IFFT}_{\text{blk}}(\text{data}_{\text{blk}}).
```

One output-pruned size-<i>T</i> FFT<sub>0</sub> emits all <i>R</i> parity shards.

**2. Spillover HighRate (<i>O</i>(<i>N</i>(1 + log <i>R</i>)) payload transforms + Block-0 Gap Interpolation):** Because deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>R</i> = (<i>B</i> − 1)<i>T</i> + <i>d</i><sub>gap</sub>, we have **deg <i>Q</i><sub><i>B</i>−1</sub> &lt; <i>d</i><sub>gap</sub>**. Accumulating $`h_{\text{acc}} = \bigoplus_{\text{blk}=1}^{B-1} \mathrm{IFFT}_{\text{blk}}(\text{bulk\_data}_{\text{blk}})`$ and evaluating <i>h</i><sub>0</sub> = FFT<sub>0</sub>(<i>h</i><sub>acc</sub>) on Block 0 yields $`\Delta(x) := P|_{\gamma \oplus V_t}(x) \oplus h_0(x) = Q_{B-1}(x)`$ with **deg Δ &lt; <i>d</i><sub>gap</sub>**! Forming the <i>d</i><sub>gap</sub> discrepancies across the **entire gap** [<i>R</i>, <i>T</i>)—<i>δ</i><sub><i>j</i></sub> = <i>h</i><sub>0</sub>[<i>R</i> + <i>j</i>] ⊕ (spill data if <i>j</i> &lt; spill else 0)—uniquely determines Δ(<i>x</i>) on [0, <i>R</i>) either via its static <i>R</i> × <i>d</i><sub>gap</sub> Lagrange matrix:

```math
P(\omega_i) = h_0[i] \;\oplus\; \bigoplus_{j=0}^{d_{\text{gap}}-1} C_{i, j}\,\delta_j, \qquad C_{i, j} = \frac{\prod_{l=0}^{d_{\text{gap}}-1}(\omega_i \oplus \omega_{R+l})}{(\omega_i \oplus \omega_{R+j})\prod_{l \neq j}(\omega_{R+j} \oplus \omega_{R+l})},
```

or via a static size-<i>T</i> `MiniLCH` pass using the Block-0 parity locator $`\Lambda_{\text{mini}}(x) := \prod_{i=0}^{R-1}(x - \omega_i)`$ (weighting <i>W</i>[<i>R</i> + <i>j</i>] = <i>δ</i><sub><i>j</i></sub> · Λ<sub>mini</sub>(<i>ω</i><sub><i>R</i>+<i>j</i></sub>), <i>W</i>[0 … <i>R</i> − 1] = 0, running <i>w</i><sub><i>c</i></sub> = IFFT<sub>0</sub>(<i>W</i>), formal derivative <i>w</i><sub><i>c</i></sub>′, and <i>e</i><sub><i>v</i></sub> = FFT<sub>0</sub>(<i>w</i><sub><i>c</i></sub>′) to obtain <i>P</i>(<i>ω</i><sub><i>i</i></sub>) = <i>h</i><sub>0</sub>[<i>i</i>] ⊕ <i>e</i><sub><i>v</i></sub>[<i>i</i>] / Λ′<sub>mini</sub>(<i>ω</i><sub><i>i</i></sub>)).

**3. 1-Erasure Pure-XOR Identity (Zero-Punctured Profiles):** Whenever the parent domain has **zero punctured coordinates** (HighRate Spillover, HighRate Zero-Spillover with <i>R</i> = <i>T</i>, LowRate Zero-Spillover with <i>T</i> + <i>R</i> = <i>N</i><sub>par</sub>, or LowRate Spillover with <i>K</i> + <i>R</i> = <i>N</i><sub>par</sub>), every non-shard coordinate in <i>W</i> is shortened to zero and deg <i>P</i> &lt; <i>N</i><sub>par</sub> − 1. Applying Lemma 3.1 at <i>T</i> = 1 gives <i>a</i><sub><i>N</i><sub>par</sub>−1</sub> = 0, hence:

```math
\bigoplus_{j=0}^{K-1} D_j \;\oplus\; \bigoplus_{r=0}^{R-1} P_r = 0,
```

so any single erased shard (data or parity) is recovered by pure XOR with zero field multiplications.

**4. Dual LowRate Encode (<i>O</i>(<i>N</i>(1 + log <i>K</i>)) payload transforms):** In Zero-Spillover, pad Block 0 with shortened zeros on [<i>K</i>, <i>T</i>), run one input-pruned IFFT<sub>0</sub>, and evaluate FFT<sub>`blk`</sub> across bulk parity blocks `blk` ≥ 1. In Spillover, first interpolate the unique degree-&lt; <i>K</i> polynomial <i>P</i> from [0, <i>K</i>) onto the **entire gap** [<i>K</i>, <i>T</i>) via the static Lagrange matrix or static size-<i>T</i> `MiniLCH`, emit the spill spillover parities from [<i>K</i>, <i>K</i> + spill), then run `coeffs` = IFFT<sub>0</sub>(<i>b</i><sub>0</sub>) and evaluate FFT<sub>`blk`</sub>(`coeffs`) across bulk parity blocks `blk` ≥ 1.

<a id="thm-alg5"></a>
#### Theorem 3.2 — Unified Zero-Virtual-Padding Algorithm 5 (HighRate) & Dual Algorithm 4 (LowRate)

Earlier formulations of [Chen et al. (2026)](#ref-it2026) Algorithm 5 padded the erasure set with virtual erasures up to exact cardinality <i>T</i> so deg Λ = <i>T</i>. Cheetah's unified formulation eliminates **all** virtual padding while handling Zero-Spillover, Spillover Block-0, and full data+parity recovery in one proof.

**Theorem 3.2 (Unified Zero-Virtual-Padding Alg 5 — HighRate).** *Let <i>W</i> := <i>γ</i> ⊕ <i>V</i><sub><i>n</i></sub> (|<i>V</i><sub><i>n</i></sub>| = 2<sup><i>n</i></sup> = <i>N</i><sub>par</sub>) and let $`\mathcal{E} \subset [0, N_{\text{par}})`$ index the exact erased-plus-punctured parent coordinates with **no virtual erasures**:*
- *Zero-Spillover:* $`\mathcal{E} = \mathcal{E}_{\text{par}} \cup [R, T) \cup \mathcal{E}_{\text{bulk}}`$, so $`\lvert\mathcal{E}\rvert = e_{\text{actual}} + (T - R) \le T`$.
- *Spillover:* $`\mathcal{E} = \mathcal{E}_{\text{par}} \cup \mathcal{E}_{\text{spill}} \cup \mathcal{E}_{\text{bulk}}`$, so $`\lvert\mathcal{E}\rvert = e_{\text{actual}} \le R \le T`$.

*Define the monic locator $`\Lambda(x) := \prod_{e \in \mathcal{E}}(x - \omega_e)`$ (deg Λ = $`\lvert\mathcal{E}\rvert`$). Let $`\tilde{f}_{\text{blk}}`$ equal <i>P</i> on surviving points of block `blk` ≥ 1 and 0 on erased/shortened points; accumulate $`h_{\text{later}} = \bigoplus_{\text{blk}=1}^{B-1}\mathrm{IFFT}_{\text{blk}}(\tilde{f}_{\text{blk}})`$ and evaluate <i>h</i><sub>0</sub> = FFT<sub>0</sub>(<i>h</i><sub>later</sub>). Let <i>F</i>(<i>x</i>) be the unique polynomial of degree &lt; <i>N</i><sub>par</sub> − <i>T</i> matching $`\tilde{f}_{\text{blk}}`$ on blocks 1 … <i>B</i> − 1 and <i>h</i><sub>0</sub> on Block 0 (by Lemma 3.1), and define the residual polynomial <i>D</i><sub>res</sub>(<i>x</i>) := <i>P</i>(<i>x</i>) ⊕ <i>F</i>(<i>x</i>). Then:*

**1. Exact Quotient Bound (Zero Virtual Padding):** By construction, <i>D</i><sub>res</sub>(<i>ω</i><sub><i>i</i></sub>) = 0 at every surviving point outside Block 0, while Λ(<i>ω</i><sub><i>i</i></sub>) = 0 at every erased point. Thus <i>Z</i>(<i>x</i>) := <i>D</i><sub>res</sub>(<i>x</i>) Λ(<i>x</i>) vanishes on all of <i>W</i> ∖ (<i>γ</i> ⊕ <i>V</i><sub><i>t</i></sub>), so <i>U</i>(<i>x</i>) := <i>s</i><sub><i>n</i></sub>(<i>x</i> ⊕ <i>γ</i>) / <i>s</i><sub><i>t</i></sub>(<i>x</i> ⊕ <i>γ</i>) (degree <i>N</i><sub>par</sub> − <i>T</i>) divides <i>Z</i>(<i>x</i>): write <i>Z</i>(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>). Counting degrees in both layouts:
- Zero-Spillover: deg <i>D</i><sub>res</sub> &lt; <i>N</i><sub>par</sub> − <i>T</i> and deg Λ ≤ <i>T</i> ⇒ deg <i>Q</i> &lt; <i>T</i>.
- Spillover: deg <i>D</i><sub>res</sub> &lt; <i>N</i><sub>par</sub> − <i>R</i> and deg Λ ≤ <i>R</i> ⇒ deg <i>Q</i> &lt; (<i>N</i><sub>par</sub> − <i>R</i>) + <i>R</i> − (<i>N</i><sub>par</sub> − <i>T</i>) = <i>T</i>.

Hence **deg <i>Q</i> &lt; <i>T</i> identically with zero virtual padding.**

**2. Block-0 Recovery of <i>Z</i><sub>0</sub>(<i>x</i>) := <i>U</i><sub>0</sub> · <i>Q</i>(<i>x</i>):** Since <i>s</i><sub><i>n</i></sub>(<i>x</i> ⊕ <i>γ</i>) = <i>U</i>(<i>x</i>) <i>s</i><sub><i>t</i></sub>(<i>x</i> ⊕ <i>γ</i>) with constant derivatives <i>s</i><sub><i>n</i></sub>′ = <i>κ</i><sub><i>n</i></sub> and <i>s</i><sub><i>t</i></sub>′ = <i>κ</i><sub><i>t</i></sub>, L'Hôpital's rule on Block 0 (<i>γ</i> ⊕ <i>V</i><sub><i>t</i></sub>, where <i>s</i><sub><i>t</i></sub>(<i>x</i> ⊕ <i>γ</i>) = 0) gives the nonzero constant <i>U</i><sub>0</sub> = <i>κ</i><sub><i>n</i></sub> / <i>κ</i><sub><i>t</i></sub>. Therefore <i>z</i><sub>eval0</sub>[<i>i</i>] := (<i>f</i><sub>0</sub>[<i>i</i>] ⊕ <i>h</i><sub>0</sub>[<i>i</i>]) Λ(<i>ω</i><sub><i>i</i></sub>) (set to 0 on $`\mathcal{E}`$ and with <i>f</i><sub>0</sub>[<i>i</i>] = 0 on shortened zeros [<i>R</i> + spill, <i>T</i>)) equals <i>Z</i><sub>0</sub>(<i>ω</i><sub><i>i</i></sub>) at every <i>i</i> ∈ [0, <i>T</i>), and <i>z</i> = IFFT<sub>0</sub>(<i>z</i><sub>eval0</sub>) recovers <i>Z</i><sub>0</sub>(<i>x</i>) identically.

**3. Bulk Recovery (`blk` ≥ 1):** At any erased bulk index $`i \in \mathcal{E}_{\text{bulk}}`$ in block `blk` ≥ 1, <i>s</i><sub><i>t</i></sub>(<i>x</i> ⊕ <i>γ</i>) takes the nonzero constant value <i>s</i><sub><i>t</i></sub>(<i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>γ</i>) = <i>s</i><sub><i>t</i></sub>(<i>v</i>(`blk` · <i>T</i>)) (strictly using the unshifted subspace vector <i>v</i>(`blk` · <i>T</i>) so arbitrary affine shifts <i>γ</i> ≠ 0 work identically). Differentiating <i>U</i>(<i>x</i>) <i>s</i><sub><i>t</i></sub>(<i>x</i> ⊕ <i>γ</i>) = <i>s</i><sub><i>n</i></sub>(<i>x</i> ⊕ <i>γ</i>) at <i>ω</i><sub><i>i</i></sub> (where <i>U</i>(<i>ω</i><sub><i>i</i></sub>) = 0) yields <i>U</i>′(<i>ω</i><sub><i>i</i></sub>) = <i>κ</i><sub><i>n</i></sub> / <i>s</i><sub><i>t</i></sub>(<i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>γ</i>). Differentiating <i>D</i><sub>res</sub>(<i>x</i>) Λ(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>) at <i>ω</i><sub><i>i</i></sub> (where Λ(<i>ω</i><sub><i>i</i></sub>) = <i>U</i>(<i>ω</i><sub><i>i</i></sub>) = 0) gives <i>D</i><sub>res</sub>(<i>ω</i><sub><i>i</i></sub>) Λ′(<i>ω</i><sub><i>i</i></sub>) = <i>U</i>′(<i>ω</i><sub><i>i</i></sub>) <i>Q</i>(<i>ω</i><sub><i>i</i></sub>) = (<i>κ</i><sub><i>t</i></sub> / <i>s</i><sub><i>t</i></sub>(<i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>γ</i>)) <i>Z</i><sub>0</sub>(<i>ω</i><sub><i>i</i></sub>), whence (since <i>F</i>(<i>ω</i><sub><i>i</i></sub>) = 0):

```math
P(\omega_i) = \frac{\kappa_t}{s_t(\omega_{\text{blk}\cdot T} \oplus \gamma)} \cdot \frac{\mathrm{FFT}_{\text{blk}}(z)(\omega_i)}{\Lambda'(\omega_i)} \qquad (i \in \mathcal{E}_{\text{bulk}}).
```

**4. Block-0 Recovery (Erased Spillover Data & Erased Parities, Zero Re-Encode Pass):** At any erased Block-0 index $`i \in [0, T) \cap \mathcal{E}`$, we have Λ(<i>ω</i><sub><i>i</i></sub>) = 0 ⇒ <i>Q</i>(<i>ω</i><sub><i>i</i></sub>) = 0, annihilating the <i>U</i>′(<i>ω</i><sub><i>i</i></sub>) <i>Q</i>(<i>ω</i><sub><i>i</i></sub>) product-rule term. Differentiating <i>D</i><sub>res</sub>(<i>x</i>) Λ(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>) at <i>ω</i><sub><i>i</i></sub> therefore yields <i>D</i><sub>res</sub>(<i>ω</i><sub><i>i</i></sub>) Λ′(<i>ω</i><sub><i>i</i></sub>) = <i>U</i><sub>0</sub> <i>Q</i>′(<i>ω</i><sub><i>i</i></sub>) = <i>Z</i><sub>0</sub>′(<i>ω</i><sub><i>i</i></sub>):

```math
P(\omega_i) = \frac{\mathrm{FFT}_0(z')(\omega_i)}{\Lambda'(\omega_i)} \oplus h_0(\omega_i) \qquad (i \in [0, T) \cap \mathcal{E}).
```

When all bulk data shards are erased, <i>h</i><sub>0</sub> ≡ 0, omitting the forward FFT<sub>0</sub>(<i>h</i><sub>later</sub>) pass completely. ■

**Unified Dual LowRate Algorithm 4 & Clean-Block Shortcut:**

**Clean-Block Shortcut:** If **any** full bulk parity block `blk*` ≥ 1 has zero erasures, <i>c</i> = IFFT<sub>`blk*`</sub>(<i>P</i>|<sub>`blk*`</sub>) recovers the entire degree-&lt; <i>T</i> polynomial <i>P</i> directly with zero locator evaluation: FFT<sub>0</sub>(<i>c</i>) restores all lost data and spillover parities, and FFT<sub>`blk`</sub>(<i>c</i>) restores lost bulk parities on dirty blocks.

**General Unified Alg 4:** Let $`\mathcal{E}`$ collect all erased data indices in [0, <i>K</i>), erased bulk parities in [<i>T</i>, <i>T</i> + bulk<sub><i>r</i></sub>), and (under Spillover) erased spillover parities [<i>K</i>, <i>K</i> + spill) plus punctured [<i>K</i> + spill, <i>T</i>) (or under Zero-Spillover, punctured [<i>T</i> + <i>R</i>, <i>N</i><sub>par</sub>)). Define <i>y</i><sub>`blk`</sub>(<i>ω</i><sub><i>i</i></sub>) := <i>P</i>(<i>ω</i><sub><i>i</i></sub>) Λ(<i>ω</i><sub><i>i</i></sub>) on surviving coordinates of block `blk` and 0 on erased/punctured/shortened coordinates. Because deg(<i>P</i> Λ) &lt; <i>N</i><sub>par</sub> in both layouts (Zero-Spillover: deg <i>P</i> &lt; <i>T</i>, $`\lvert\mathcal{E}\rvert \le N_{\text{par}} - T`$; Spillover: deg <i>P</i> &lt; <i>K</i>, $`\lvert\mathcal{E}\rvert \le N_{\text{par}} - K`$) and every summand on the right below has degree (<i>N</i><sub>par</sub> − <i>T</i>) + deg <i>Y</i><sub>`blk`</sub> &lt; <i>N</i><sub>par</sub>, matching both sides at all <i>N</i><sub>par</sub> points of <i>W</i> gives an **exact polynomial equality** in $`\mathbb{F}[x]`$:

```math
(P \Lambda)(x) = \sum_{\text{blk}=0}^{B-1} \frac{s_n(x \oplus \gamma)}{s_t(x \oplus \gamma \oplus v(\text{blk}\cdot T))} \cdot \frac{\kappa_t}{\kappa_n} \, Y_{\text{blk}}(x),
```

where <i>Y</i><sub>`blk`</sub>(<i>x</i>) := IFFT<sub>`blk`</sub>(<i>y</i><sub>`blk`</sub>) has degree &lt; <i>T</i>. Because this is an exact polynomial identity in $`\mathbb{F}[x]`$, differentiating both sides at an **erased Block-0 coordinate** <i>ω</i><sub><i>e</i></sub> ($`e \in [0, T) \cap \mathcal{E}`$, where <i>s</i><sub><i>t</i></sub>(<i>ω</i><sub><i>e</i></sub> ⊕ <i>γ</i>) = 0 and <i>Y</i><sub>0</sub>(<i>ω</i><sub><i>e</i></sub>) = <i>y</i><sub>0</sub>(<i>ω</i><sub><i>e</i></sub>) = 0 kills the <i>U</i>′(<i>ω</i><sub><i>e</i></sub>) <i>Y</i><sub>0</sub>(<i>ω</i><sub><i>e</i></sub>) term!) gives:

```math
g(x) := Y_0'(x) \;\oplus\; \bigoplus_{\text{blk}=1}^{B-1} \frac{\kappa_t}{s_t(\omega_{\text{blk}\cdot T} \oplus \gamma)} \, Y_{\text{blk}}(x), \qquad P(\omega_e) = \frac{\mathrm{FFT}_0(g)(\omega_e)}{\Lambda'(\omega_e)} \quad (e \in [0, T) \cap \mathcal{E}).
```

Evaluating FFT<sub>0</sub>(<i>g</i>) across all of Block 0 restores erased data, erased spillover parities, **and** punctured Block-0 slots simultaneously, so <i>c</i> = IFFT<sub>0</sub>(<i>b</i><sub>0</sub>) followed by FFT<sub>`blk`</sub>(<i>c</i>) restores any lost bulk parities with zero re-run of Block-0 interpolation.

<a id="sec-3-6"></a>
### 3.6 Fast <i>O</i>(<i>N</i><sub>par</sub> log <i>N</i><sub>par</sub>) FWHT Erasure Locator & Coset-Partitioned Bridges

Naively evaluating $`\Lambda(\omega_i) = \prod_{e \in \mathcal{E}}(\omega_i \oplus \omega_e)`$ and $`\Lambda'(\omega_e) = \prod_{e' \in \mathcal{E} \setminus \{e\}}(\omega_e \oplus \omega_{e'})`$ across all <i>i</i> ∈ [0, <i>N</i><sub>par</sub>) costs <i>O</i>(<i>N</i><sub>par</sub> · <i>E</i>) scalar field operations (where $`E := \lvert\mathcal{E}\rvert`$).

Using discrete logarithms in the cyclic multiplicative group GF(2<sup><i>b</i></sup>)<sup>×</sup> (order 2<sup><i>b</i></sup> − 1), products become modular sums. Recalling that <i>ω</i><sub><i>i</i></sub> ⊕ <i>ω</i><sub><i>e</i></sub> = <i>v</i>(<i>i</i> `xor` <i>e</i>), define the **subspace logarithm kernel** on <i>d</i> ∈ [0, <i>N</i><sub>par</sub>) with an explicit **sentinel value <i>L</i>[0] := 0**:

```math
L[0] := 0, \qquad L[d] := \log\!\big(v(d)\big) \in \mathbb{Z}/(2^b - 1)\mathbb{Z} \quad (d \neq 0).
```

Forming the XOR-convolution against the erasure indicator vector $`\mathbf{1}_{\mathcal{E}}[e] \in \{0, 1\}`$:

```math
C[i] \equiv \sum_{e \in \mathcal{E}} L[i \mathbin{\mathrm{xor}} e] \pmod{2^b - 1}
```

evaluates **both** desired quantities simultaneously in one transform:
- For any **surviving index** $`i \notin \mathcal{E}`$, every term has <i>i</i> `xor` <i>e</i> ≠ 0, so <i>C</i>[<i>i</i>] ≡ log Λ(<i>ω</i><sub><i>i</i></sub>) (mod 2<sup><i>b</i></sup> − 1).
- For any **erased index** $`i \in \mathcal{E}`$ (where log Λ(<i>ω</i><sub><i>i</i></sub>) = log(0) is undefined), the sentinel <i>L</i>[0] = 0 silently skips the self-term <i>e</i> = <i>i</i>, leaving $`C[i] \equiv \sum_{e \in \mathcal{E} \setminus \{i\}} \log(\omega_i \oplus \omega_e) = \log \Lambda'(\omega_i) \pmod{2^b - 1}`$!

A length-2<sup><i>n</i></sup> **Fast Walsh–Hadamard Transform (FWHT)** over $`\mathbb{Z}/(2^b - 1)\mathbb{Z}`$ diagonalizes XOR-convolution in <i>O</i>(<i>N</i><sub>par</sub> log <i>N</i><sub>par</sub>) integer additions/subtractions. Because <i>n</i> ≤ <i>b</i>, the exact modular inverse of 2<sup><i>n</i></sup> is a single bit-shift:

```math
2^n \cdot 2^{b - n} = 2^b \equiv 1 \pmod{2^b - 1} \implies (2^n)^{-1} \equiv 2^{b - n} \pmod{2^b - 1}.
```

**Algorithmic Accelerations for Structured or Sparse Erasures:**
1. **Dense-Coset Closed-Form + Signed Residual:** If a size-2<sup><i>k</i></sup> aligned coset <i>c</i> + <i>V</i><sub><i>k</i></sub> is mostly erased, its full-coset factor collapses to the single evaluation <i>s</i><sub><i>k</i></sub>(<i>ω</i><sub><i>i</i></sub> ⊕ <i>ω</i><sub><i>c</i></sub>) (with derivative <i>κ</i><sub><i>k</i></sub> inside the coset), leaving only a tiny signed multiset of positive/negative residual points to adjust in log space.
2. **Tang–Han–Chen Coset-Partitioned Polynomial Bridge ([Tang, Han & Chen, 2026](#ref-thc2026)):** When <i>E</i> ≪ <i>N</i><sub>par</sub>, choose a coset size <i>B</i><sub>loc</sub> = 2<sup><i>τ</i></sup> ≥ <i>E</i>. Evaluate Λ on Coset 0 ([0, <i>B</i><sub>loc</sub>))—via a size-<i>B</i><sub>loc</sub> FWHT when all erasures lie inside Coset 0, or direct XOR-log summation in <i>O</i>(<i>B</i><sub>loc</sub> <i>E</i>) scalar additions in general—then interpolate the degree-&lt; <i>B</i><sub>loc</sub> polynomial $`\hat{\Lambda}(X) = \Lambda(X) \oplus \mathbf{1}_{E = B_{\text{loc}}}\, s_{\tau}(X \oplus \gamma)`$ via one size-<i>B</i><sub>loc</sub> LCH-IFFT and differentiate it in <i>O</i>(<i>B</i><sub>loc</sub> log <i>B</i><sub>loc</sub>) pure XORs (adding <i>κ</i><sub><i>τ</i></sub> to coefficient 0 when <i>E</i> = <i>B</i><sub>loc</sub>). Evaluating $`\hat{\Lambda}`$ on each needed coset <i>ω</i><sub>base</sub> ⊕ <i>V</i><sub><i>τ</i></sub> via a size-<i>B</i><sub>loc</sub> LCH-FFT—and adding back that coset's constant <i>s</i><sub><i>τ</i></sub>(<i>ω</i><sub>base</sub> ⊕ <i>γ</i>) whenever <i>E</i> = <i>B</i><sub>loc</sub>—plus evaluating Λ′ strictly on dirty cosets reduces total locator work to <i>O</i>(<i>B</i><sub>loc</sub> <i>E</i> + <i>N</i><sub>par</sub> log <i>B</i><sub>loc</sub>) (or <i>O</i>(<i>N</i><sub>par</sub> log <i>B</i><sub>loc</sub>) when all erasures lie in Coset 0).

*(See [code_details.md §4](code_details.md#4-cache-hierarchy-blocking-nt-egress--algorithmic-fastpath-crossovers) for Cheetah's 4-branch dispatch thresholds and 512-bit/256-bit SIMD FWHT kernels.)*

### 3.7 Algebraic Fastpaths: Barycentric Weights, Single-Block Recovery & Sparse `w ⊕ 1` FFT

#### 1. Zero-FWHT Barycentric & Dual-Lagrange Weights

When <i>e</i><sub><i>D</i></sub> ≥ 1 data shards at parent coordinates $`\mathcal{C}_{\text{lost}} = \{c_0, \dots, c_{e_D - 1}\}`$ are erased and we select <i>e</i><sub><i>D</i></sub> surviving parity coordinates $`\mathcal{C}_{\text{psurv}} = \{p_0, \dots, p_{e_D - 1}\}`$, let $`\mathcal{B}`$ be the static systematic message coordinate set ([<i>T</i>, <i>N</i><sub>par</sub>) for HighRate Zero-Spillover, [<i>R</i>, <i>N</i><sub>par</sub>) for HighRate Spillover, [0, <i>T</i>) for LowRate Zero-Spillover, [0, <i>K</i>) for LowRate Spillover), with monic vanishing polynomial $`A_{\mathcal{B}}(x) := \prod_{j \in \mathcal{B}}(x - \omega_j)`$. Swapping $`\mathcal{C}_{\text{lost}}`$ for $`\mathcal{C}_{\text{psurv}}`$ gives the surviving interpolation set $`\mathcal{B}' = (\mathcal{B} \setminus \mathcal{C}_{\text{lost}}) \cup \mathcal{C}_{\text{psurv}}`$, whose vanishing polynomial satisfies:

```math
A_{\mathcal{B}'}(x) = A_{\mathcal{B}}(x) \cdot \frac{\prod_{p \in \mathcal{C}_{\text{psurv}}}(x - \omega_p)}{\prod_{c \in \mathcal{C}_{\text{lost}}}(x - \omega_c)}.
```

Precomputing the static log-weights $`W[i] := \sum_{j \in \mathcal{B} \setminus \{i\}} \log(\omega_i \oplus \omega_j) \pmod{q - 1}`$ (for <i>q</i> = 2<sup><i>b</i></sup>) once at setup, taking limits at $`c_i \in \mathcal{C}_{\text{lost}}`$ and $`c_s \in \mathcal{B}'`$ yields the exact Lagrange weight <i>ℓ</i><sub><i>i</i>, <i>s</i></sub> from surviving shard <i>c</i><sub><i>s</i></sub> to lost data shard <i>c</i><sub><i>i</i></sub> in <i>O</i>(<i>e</i><sub><i>D</i></sub>) modular additions (zero runtime FWHT!):

```math
\log N_i \equiv W[c_i] + \sum_{u=0}^{e_D - 1} \log(\omega_{c_i} \oplus \omega_{p_u}) - \sum_{d \neq i} \log(\omega_{c_i} \oplus \omega_{c_d}) \pmod{q - 1},
```

```math
\log D_s \equiv W[c_s] + \sum_{u : p_u \neq c_s} \log(\omega_{c_s} \oplus \omega_{p_u}) - \sum_{d=0}^{e_D - 1} \log(\omega_{c_s} \oplus \omega_{c_d}) \pmod{q - 1},
```

```math
\ell_{i, s} = \exp\!\left(\log N_i - \log D_s - \log(\omega_{c_i} \oplus \omega_{c_s}) \bmod (q - 1)\right).
```

Over GF(2<sup>32</sup>) (where discrete-log tables are infeasible), the exact same ratio evaluates directly via Montgomery batch inversion—and on HighRate zero-punctured/spillover layouts with tiny total erasure count, the dual constant-weight Lagrange form expresses each lost shard directly from all <i>N</i> − <i>E</i> surviving shards without constructing a subproduct tree.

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

Theorem 3.2 eliminated virtual padding, yet in HighRate mode with $`b \ll R \le T`$ bulk erasures (for example, <i>b</i> = 8 erasures on a block with <i>R</i> = 1,000, <i>T</i> = 1,024), forming the full Block-0 locator over $`[0, T)`$ still inflates $`\deg Z_0`$ by the $`T - R`$ unused punctured slots $`[R, T)`$ (e.g., $`\deg Z_0 \lt b + (T - R) = 32`$ instead of $`b = 8`$) while forcing the unreduced Block-0 transform $`\mathrm{IFFT}_T`$ and every bulk block inverse transform $`\mathrm{IFFT}_T`$ to run at full size $`T`$. Two coupled theorems collapse both costs to the actual erasure count.

**Theorem 3.3 (Unified Reduced Quotient Locator — HighRate Alg 5).** *In HighRate mode on $`W = \gamma \oplus V_n`$ ($`N_{\text{par}} = B \cdot T`$, $`T = 2^t`$), let $`b := \lvert\mathcal{E}_{\text{bulk}}\rvert`$ be the bulk erasure count and let $`g`$ denote the Block-0 degree overhead: $`g := 0`$ under Zero-Spillover ($`\deg P \lt N_{\text{par}} - T`$) and $`g := T - R`$ under Spillover ($`\deg P \lt N_{\text{par}} - R`$). Choose any aligned Block-0 subcoset $`\Omega_v := \omega_v \oplus V_\ell \subseteq \gamma \oplus V_t`$ of size $`q = 2^\ell \le T`$ ($`v = c \cdot q \in [0, T)`$), and let $`J := \mathcal{U}_0 \cap [v, v + q)`$ collect strictly the unavailable coordinates **inside** $`[v, v + q)`$ (erased parities in $`[0, R)`$, plus punctured slots in $`[R, T)`$ under Zero-Spillover or erased spillover data in $`[R, R + \text{spill})`$ under Spillover) subject to*

```math
b + g + \lvert J \rvert \le q.
```

*(A valid subcoset always exists, since $`q = T, v = 0`$ recovers Theorem 3.2's bound $`b + g + \lvert J \rvert \le T`$.) Define the **reduced quotient locator** omitting all unused punctured parities and outside erasures:*

```math
\Lambda_{\text{red}}(x) := \Lambda_B(x) \, \Lambda_J(x) = \prod_{e \in \mathcal{E}_{\text{bulk}}} (x - \omega_e) \prod_{j \in J} (x - \omega_j), \qquad \deg \Lambda_{\text{red}} = b + \lvert J \rvert.
```

*Let $`D_{\text{res}}(x) := P(x) \oplus F(x)`$ be the residual polynomial from Theorem 3.2 (so $`\deg D_{\text{res}} \lt (N_{\text{par}} - T) + g`$). Then:*
1. **Reduced Degree Bound ($`\deg Z_0 \lt q`$):** *Because $`D_{\text{res}} \Lambda_{\text{red}}`$ vanishes on all of $`W \setminus (\gamma \oplus V_t)`$, $`U(x) = s_n(x \oplus \gamma)/s_t(x \oplus \gamma)`$ divides $`D_{\text{res}} \Lambda_{\text{red}} = U(x) Q_B(x)`$ with*

```math
\deg Q_B \lt \big((N_{\text{par}} - T) + g\big) + (b + \lvert J \rvert) - (N_{\text{par}} - T) = b + g + \lvert J \rvert \le q.
```

   *Hence $`Z_0(x) := U_0 \, Q_B(x)`$ satisfies $`\deg Z_0 \lt q`$ (its top $`T - q`$ novel-basis coefficients vanish identically) and is recovered from the $`q`$ points of $`\Omega_v`$ alone via one size-$`q`$ transform $`z = \mathrm{IFFT}_q(z_{\text{eval}}|_{\Omega_v},\; \text{shift} = v)`$.*
2. **Sparse Degree-$`\lt q`$ Bulk Recovery:** *Every dirty bulk block evaluates $`Z_0`$ strictly on dirty size-$`q`$ subcosets $`\omega_{\text{blk}\cdot T + u} \oplus V_\ell`$ ($`u \in \{0, q, \dots, T - q\}`$) via $`\mathrm{FFT}_q(z,\; \text{shift} = \text{blk} \cdot T + u)`$ (avoiding a full size-$`T`$ transform whenever $`q \lt T`$), recovering $`P(\omega_i) = \frac{\kappa_t}{s_t(\omega_{\text{blk}\cdot T} \oplus \gamma)} \cdot \frac{Z_0(\omega_i)}{\Lambda'_{\text{red}}(\omega_i)}`$.*
3. **Block-0 Recovery (Inside and Outside $`\Omega_v`$):** *For erased targets inside $`\Omega_v`$ ($`i \in J`$, where $`\Lambda_{\text{red}}(\omega_i) = 0`$), differentiating yields $`P(\omega_i) = h_0(\omega_i) \oplus Z'_0(\omega_i) / \Lambda'_{\text{red}}(\omega_i)`$ via a size-$`q`$ derivative and $`\mathrm{FFT}_q(z',\; \text{shift} = v)`$. For any erased Block-0 target **outside** $`\Omega_v`$ ($`i \in [0, T) \setminus [v, v + q)`$, where $`\Lambda_{\text{red}}(\omega_i) \neq 0`$), direct evaluation requires **no derivative**:*

```math
P(\omega_i) = h_0(\omega_i) \;\oplus\; \frac{Z_0(\omega_i)}{\Lambda_{\text{red}}(\omega_i)} \qquad \big(i \in [0, T) \setminus [v, v + q)\big). \quad \blacksquare
```

**Theorem 3.4 (Cropped Bulk Inverse Transform <i>I</i>(<i>T</i>, <i>q</i>) &amp; Displaced Subcoset Shift Theorem).** *Under HighRate Zero-Spillover ($`Q_{B-1} \equiv 0`$, $`\deg P \lt N_{\text{par}} - T`$) and an unshifted domain ($`\gamma = 0`$), restricting $`h_0`$ to the displaced subcoset $`\Omega_v = \omega_v \oplus V_\ell`$ ($`q = 2^\ell \lt T`$, $`v = c \cdot q`$) does not require computing full size-$`T`$ bulk inverse transforms. Specifically, for each bulk block `blk` ≥ 1, define the top-down collapsed leaf weights $`\alpha_m`$ ($`m \in [0, T/q)`$) starting from $`\alpha_{\text{root}} = 1`$ by splitting every top stage $`\text{st} = t - 1, \dots, \ell`$ across node base $`\text{base}`$ with the **displaced-subcoset twiddle** $`w = \bar{s}_{\text{st}}\!\big(\omega_{((\text{blk}\cdot T) + \text{base}) \oplus v}\big)`$:*

```math
\alpha_{\text{left}} = (1 \oplus w)\,\alpha_{\text{parent}}, \qquad \alpha_{\text{right}} = w\,\alpha_{\text{parent}}.
```

*Then accumulating the $`T / q`$ size-$`q`$ leaf inverse transforms at displaced shifts $`((\text{blk}\cdot T) + m q) \oplus v`$ across all bulk blocks and applying one unshifted size-$`q`$ forward transform yields $`h_0|_{\Omega_v}`$ identically:*

```math
h_0\big|_{\Omega_v} = \mathrm{FFT}_q\!\left(\bigoplus_{\text{blk}=1}^{B-1} \bigoplus_{m=0}^{T/q - 1} \alpha_m \, \mathrm{IFFT}_q\!\big(\tilde{f}_{\text{blk}}[m q \dots m q + q - 1],\; \text{shift} = ((\text{blk}\cdot T) + m q) \oplus v\big),\;\; \text{shift} = 0\right).
```

*Proof.* By Lemma 3.1, $`h_0(x) = \bigoplus_{\text{blk}=1}^{B-1} H_{\text{blk}}(x)`$, where $`H_{\text{blk}}(x)`$ ($`\deg H_{\text{blk}} \lt T`$) interpolates $`\tilde{f}_{\text{blk}}`$ on $`\omega_{\text{blk}\cdot T} \oplus V_t`$. Introduce the shifted variable $`y := x \oplus \omega_v`$ and set $`\tilde{H}_{\text{blk}}(y) := H_{\text{blk}}(y \oplus \omega_v)`$ ($`\deg \tilde{H}_{\text{blk}} \lt T`$). Because $`\gamma = 0`$, the map $`a \mapsto \omega_a`$ is $`\mathbb{F}_2`$-linear, so for every index $`u \in [0, T)`$:

```math
\tilde{H}_{\text{blk}}\!\big(\omega_{((\text{blk}\cdot T) \oplus v) \oplus u}\big) = H_{\text{blk}}\!\big(\omega_{((\text{blk}\cdot T) \oplus v) \oplus u} \oplus \omega_v\big) = H_{\text{blk}}\!\big(\omega_{(\text{blk}\cdot T) \oplus u}\big) = \tilde{f}_{\text{blk}}[u].
```

Thus the unshifted novel-basis expansion $`\tilde{H}_{\text{blk}}(y) = \sum_{j=0}^{T-1} \tilde{c}_j \bar{X}_j(y)`$ is obtained directly by running $`\mathrm{IFFT}_T(\tilde{f}_{\text{blk}},\, \text{shift} = (\text{blk}\cdot T) \oplus v)`$ on the **unpermuted** input array $`\tilde{f}_{\text{blk}}`$. Evaluating $`H_{\text{blk}}`$ on $`\Omega_v = \omega_v \oplus V_\ell`$ equals evaluating $`\tilde{H}_{\text{blk}}(y)`$ on $`V_\ell`$. Because every novel-basis element $`\bar{X}_j(y)`$ with $`j \ge q = 2^\ell`$ contains a factor $`s_k(y)`$ ($`k \ge \ell`$) that vanishes identically on $`V_\ell`$, only the low $`q`$ coefficients $`\tilde{c}[0 \dots q - 1]`$ survive, giving $`H_{\text{blk}}|_{\Omega_v} = \mathrm{FFT}_q(\tilde{c}[0 \dots q - 1],\, \text{shift} = 0)`$. In the inverse LCH butterfly at any top stage $`\text{st} \in [\ell, t - 1]`$, the low half satisfies $`L_{\text{out}} = L \oplus w(L \oplus R) = (1 \oplus w) L \oplus w R`$ while $`R_{\text{out}} = L \oplus R`$ feeds strictly into indices $`\ge q`$ and is discarded. Unfolding stages $`t - 1, \dots, \ell`$ top-down collapses all upper butterflies into the scalar leaf weights $`\alpha_m`$, and summing linearly over `blk` = 1 … <i>B</i> − 1 completes the proof. ■

- **Asymptotic Bulk Savings:** Cropped bulk inversion lowers bulk transform complexity from $`O(K \log T)`$ to **<i>O</i>(<i>K</i>(1 + log <i>q</i>))** (collapsing at $`q = 1`$ to pure linear scalar accumulation with zero leaf transforms).
- **Exact Domain Preconditions & Outside-Parity Recovery:** Cropping is disabled under **Spillover** (where $`\deg Q_{B-1} \lt T - R`$ is permitted—whether $`Q_{B-1}`$ vanishes or not—and the intact-data identity $`P|_{\gamma \oplus V_t} = h_0^{\text{intact}} \oplus Q_{B-1}|_{\gamma \oplus V_t}`$ couples erased spillover data in $`[R, R + \text{spill}) \setminus [v, v + q)`$ to values of $`h_0`$ outside $`\Omega_v`$) and under **affine shifts $`\gamma \neq 0`$** (since Theorem 3.4's shifted-variable proof requires $`\mathbb{F}_2`$-linearity $`\omega_{a \oplus b} = \omega_a \oplus \omega_b`$ and unshifted twiddles, whereas $`\gamma \neq 0`$ gives $`\omega_a \oplus \omega_b = v(a \oplus b) \neq \omega_{a \oplus b}`$). Under Zero-Spillover full data+parity recovery with erased parities outside $`\Omega_v`$, because $`P|_{V_t} = h_0^{\text{intact}}`$ once all $`K`$ data shards are recovered, outside erased parities are restored cleanly via one of five exact options: widening $`(v, q)`$ to a single aligned covering subcoset $`\text{cov}_q \lt T`$ (when $`b + \lvert J(\text{cov})\rvert \le \text{cov}_q`$, keeping one bulk pass), direct barycentric accumulation when few outside parities exist, one small deferred cropped bulk pass $`I(T, q_{\text{out}})`$ over their covering subcoset $`[v_{\text{out}}, v_{\text{out}} + q_{\text{out}})`$ when $`q_{\text{out}} \lt T / 2`$, inline full-$`T`$ $`h_0`$ recovery when $`q_{\text{out}} \ge T / 2`$ or the outside-parity budget is exceeded, or masked parity re-encoding. *(See [code_details.md §4.3](code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates) for the GF(2<sup>8</sup>), `PhiLCH16`, and `PhiLCH32` realizations.)*

<a id="prop-deferred-shear"></a>
**Proposition 3.1 (Pure-GF(2<sup>8</sup>) Deferred-Shear Factorization for Cropped Bulk IFFT &amp; High-Rate Encode).** *Consider an unshifted Cantor domain ($`\gamma = 0`$, unit derivatives $`\rho_j = \kappa_j = 1`$), choose integers $`0 \le \text{st}_0 \le \ell \le g`$, and split any displaced leaf or block shift index as $`\text{shift} = \text{hi} \oplus \text{lo}`$ with $`\text{lo} \in [0, 2^g)`$ and $`2^g \mid \text{hi}`$. For each stage $`\text{st} \in [\text{st}_0, \ell - 1]`$, define the uniform upper-triangular shear operator $`\mathbf{U}_{\text{st}}(h) := I_{2^{\ell - 1 - \text{st}}} \otimes \begin{pmatrix} 1 & h \\ 0 & 1 \end{pmatrix} \otimes I_{2^{\text{st}}}`$ acting strictly on index bit $`\text{st}`$ by $`(x, y) \mapsto (x \oplus h y,\; y)`$. Then the size-$`q = 2^\ell`$ inverse LCH transform factors identically as:*

```math
I_\ell(\text{hi} \oplus \text{lo}) \;=\; \left(\prod_{\text{st}=\text{st}_0}^{\ell - 1} \mathbf{U}_{\text{st}}\!\big(\bar{s}_{\text{st}}(\omega_{\text{hi}})\big)\right) \circ I_\ell^{(\text{st}_0 \dots \ell - 1)}(\text{lo}) \circ I_\ell^{(0 \dots \text{st}_0 - 1)}(\text{hi} \oplus \text{lo}).
```

*Moreover, because every $`\mathbf{U}_{\text{st}}(\bar{s}_{\text{st}}(\omega_{\text{hi}}))`$ is linear and depends solely on $`\text{hi}`$, it commutes past scalar leaf weights $`\alpha_m`$ and factors outside the sum over every group of leaves (or blocks) sharing the same upper index $`\text{hi}`$:*

```math
\bigoplus_{\text{lo}} \alpha_{\text{lo}}\, I_\ell(\text{hi} \oplus \text{lo})\, \mathbf{y}_{\text{lo}} \;=\; \left(\prod_{\text{st}=\text{st}_0}^{\ell - 1} \mathbf{U}_{\text{st}}\!\big(\bar{s}_{\text{st}}(\omega_{\text{hi}})\big)\right)\!\left(\bigoplus_{\text{lo}} \alpha_{\text{lo}}\, I_\ell^{(\text{st}_0 \dots \ell - 1)}(\text{lo})\, I_\ell^{(0 \dots \text{st}_0 - 1)}(\text{hi} \oplus \text{lo})\, \mathbf{y}_{\text{lo}}\right).
```

*Proof.* By §3.3, the inverse Radix-2 butterfly with twiddle $`w`$ acts on a pair $`(x', y')^\top`$ via $`B_{\text{inv}}(w) = \begin{pmatrix} 1 \oplus w & w \\ 1 & 1 \end{pmatrix}`$. Direct matrix multiplication in characteristic 2 gives:

```math
\begin{pmatrix} 1 & h \\ 0 & 1 \end{pmatrix} \begin{pmatrix} 1 \oplus w & w \\ 1 & 1 \end{pmatrix} = \begin{pmatrix} 1 \oplus w \oplus h & w \oplus h \\ 1 & 1 \end{pmatrix} = B_{\text{inv}}(w \oplus h).
```

Because $`\gamma = 0`$ makes $`a \mapsto \omega_a`$ and $`\bar{s}_{\text{st}}`$ both $`\mathbb{F}_2`$-linear, every stage-$`\text{st}`$ butterfly twiddle splits as $`\bar{s}_{\text{st}}(\omega_{\text{hi} \oplus \text{lo} \oplus i}) = \bar{s}_{\text{st}}(\omega_{\text{hi}}) \oplus \bar{s}_{\text{st}}(\omega_{\text{lo} \oplus i})`$, where $`h_{\text{st}} := \bar{s}_{\text{st}}(\omega_{\text{hi}})`$ is independent of $`i \in [0, q)`$. Hence the full stage-$`\text{st}`$ inverse operator factors as $`L_{\text{st}}(\text{hi} \oplus \text{lo}) = \mathbf{U}_{\text{st}}(h_{\text{st}})\, L_{\text{st}}(\text{lo})`$. For any higher stage $`\text{st}' \gt \text{st}`$, flipping bit $`\text{st}`$ of $`i`$ adds $`v_{\text{st}} \in V_{\text{st}'} = \ker \bar{s}_{\text{st}'}`$, leaving every stage-$`\text{st}'`$ twiddle $`\bar{s}_{\text{st}'}(\omega_{\text{lo} \oplus i})`$ invariant; thus $`L_{\text{st}'}(\text{lo})`$ acts identically across the two halves of bit $`\text{st}`$ and commutes with $`\mathbf{U}_{\text{st}}(h_{\text{st}})`$. Distinct shears $`\mathbf{U}_{\text{st}}`$ and $`\mathbf{U}_{\text{st}'}`$ act on disjoint tensor factors and commute pairwise. Sliding all $`\mathbf{U}_{\text{st}}(h_{\text{st}})`$ ($`\text{st} = \text{st}_0, \dots, \ell - 1`$) left past all higher local stages and pulling the common linear operator outside the $`\alpha_{\text{lo}}`$-weighted group sum completes the proof. ■

- **Exact Pure-GF(2<sup>8</sup>) Group Regimes:** On canonical `PhiLCH16` and `PhiLCH32` bases, every $`\bar{s}_{\text{st}}(V_8) \subseteq \mathbb{F}_{2^8}`$ for $`\text{st} \in [0, 7]`$ (`256`-shard groups, $`g = 8`$, $`\text{st}_0 = 0`$, $`0 \le \ell \le 8`$), so **all** local leaf stages $`0 \dots \ell - 1`$ execute purely in $`\mathbb{F}_{2^8}`$. Moreover, because $`V_9 = V_8 \oplus \mathbb{F}_2 u`$ satisfies $`s_1(u) = u^2 + u = \alpha \in \mathbb{F}_{2^8}`$ and every $`s_{\text{st}} \in \mathbb{F}_{2^8}[x]`$ ($`\text{st} \ge 1`$) factors through $`s_1`$, we have $`\bar{s}_{\text{st}}(V_9) \subseteq \mathbb{F}_{2^8}`$ for every $`\text{st} \in [1, 8]`$ (`512`-shard groups, $`g = 9`$, $`\text{st}_0 = 1`$, requiring $`1 \le \ell \le 9`$; note $`q = 1`$ / $`\ell = 0`$ is excluded since stage `0` does not exist). In the 512-shard regime, stage `0` remains a full shifted stage (as $`s_0(u) = u \notin \mathbb{F}_{2^8}`$ at local shift `256`), while stages $`1 \dots \ell - 1`$ execute purely in $`\mathbb{F}_{2^8}`$ and the higher-field $`\mathbb{F}_{2^{16}}`$ / $`\mathbb{F}_{2^{32}}`$ shears amortize once per $`256/q`$ or $`512/q`$ leaves!
- **Unified High-Rate Systematic Encode Specialization:** Setting $`q = T`$ ($`\ell = t`$) and $`\alpha_{\text{lo}} \equiv 1`$ applies Proposition 3.1 directly to HighRate Zero-Spillover systematic encoding ($`h_0 = \mathrm{FFT}_T(\bigoplus_{\text{blk}=1}^{B-1} I_t(\text{blk}\cdot T)\, \mathbf{d}_{\text{blk}}, 0)`$): for $`t \in [2, 6]`$, `256`-shard groups ($`g = 8, \text{st}_0 = 0`$) run all local stages $`0 \dots t - 1`$ in pure GF(2<sup>8</sup>), while `512`-shard groups ($`g = 9, \text{st}_0 = 1`$) run a full shifted stage `0` followed by pure-GF(2<sup>8</sup>) stages $`1 \dots t - 1`$, with one deferred upper shear applied per group. *(See [code_details.md §4.3](code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates).)*

---

## 4. Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`)

Let <i>n</i> := log<sub>2</sub>(<i>N</i><sub>par</sub>) ∈ [9, 16] be the active parent dimension (<i>N</i><sub>par</sub> = 2<sup><i>n</i></sup>). In a full radix-2 arithmetic cost model (counting general field multiplications per payload byte per stage before special-twiddle `0`/`1` shortcuts and pruning, where each butterfly multiplies one of two 2-byte symbols by a twiddle), a monolithic 16-bit LCH-FFT pays 3 GF(2<sup>8</sup>) multiplies per 4-byte butterfly pair = **0.75** GF(2<sup>8</sup>) muls/byte/stage across all <i>n</i> stages (or 1.00 muls/byte/stage without Karatsuba).

Cheetah's **`PhiLCH16`** algorithm exploits the quadratic Artin–Schreier tower GF(2<sup>16</sup>) = GF(2<sup>8</sup>)[<i>u</i>]/(<i>u</i><sup>2</sup> + <i>u</i> + <i>α</i>) to collapse **the theoretical maximum of 8 full stages** into pure GF(2<sup>8</sup>) arithmetic.

<a id="thm-subfield"></a>
### 4.1 Subfield-Stage Maximization Theorem (`PhiLCH16`)

**Theorem 4.1 (Subfield-Stage Maximization & Optimality).** *Let `cb`<sub>8</sub> = (<i>e</i><sub>0</sub>, …, <i>e</i><sub>7</sub>) be the byte Cantor basis of GF(2<sup>8</sup>), and define the ordered GF(2)-basis of GF(2<sup>16</sup>) = GF(2<sup>8</sup>)[<i>u</i>]/(<i>u</i><sup>2</sup> + <i>u</i> + <i>α</i>) (for **any** of the 128 trace-1 elements <i>α</i>) by:*

```math
v_j := e_j \quad (0 \le j \le 7), \qquad v_{8+j} := u \cdot e_j \quad (0 \le j \le 7).
```

*Then:*

**1. Rank–Nullity Upper Bound:** On any <i>n</i>-dimensional active parent subspace <i>V</i><sub><i>n</i></sub> (<i>n</i> ≤ 16), the GF(2)-linear map <i>s</i><sub><i>j</i></sub> : <i>V</i><sub><i>n</i></sub> → GF(2<sup>16</sup>) has exact kernel ker(<i>s</i><sub><i>j</i></sub>|<sub><i>V</i><sub><i>n</i></sub></sub>) = <i>V</i><sub><i>j</i></sub> (for <i>j</i> ≤ <i>n</i>). By rank–nullity, dim<sub>GF(2)</sub> im(<i>s</i><sub><i>j</i></sub>|<sub><i>V</i><sub><i>n</i></sub></sub>) = <i>n</i> − <i>j</i>. For all twiddles $`M_j(c) = \bar{s}_j(\omega_c)`$ of stage <i>j</i> (spanning both half-cosets via <i>w</i> and <i>w</i> ⊕ 1) to lie inside a <i>k</i>-dimensional subfield $`\mathbb{F}_{2^k}`$, the image dimension must satisfy <i>n</i> − <i>j</i> ≤ <i>k</i>, i.e., **at most <i>k</i> = 8 stages** (specifically <i>j</i> ∈ [<i>n</i> − 8, <i>n</i> − 1]) can ever collapse into GF(2<sup>8</sup>).

**2. <i>φ</i><sub>8</sub>-Invariance & Seam Composition (<i>ρ</i><sub><i>j</i></sub> = <i>κ</i><sub><i>j</i></sub> = 1):** Every subspace <i>V</i><sub><i>j</i></sub> (0 ≤ <i>j</i> ≤ 16) is <i>φ</i><sub>8</sub>-invariant (for <i>j</i> ≤ 8, <i>V</i><sub><i>j</i></sub> ⊆ GF(2<sup>8</sup>) is fixed pointwise; for <i>j</i> = 8 + <i>r</i>, <i>φ</i><sub>8</sub>(<i>u e</i><sub><i>k</i></sub>) = <i>u e</i><sub><i>k</i></sub> ⊕ <i>e</i><sub><i>k</i></sub> ∈ <i>V</i><sub>8+<i>r</i></sub> since <i>e</i><sub><i>k</i></sub> ∈ <i>V</i><sub>8</sub> ⊆ <i>V</i><sub>8+<i>r</i></sub>). Hence every vanishing polynomial satisfies <i>s</i><sub><i>j</i></sub>(<i>x</i>) ∈ GF(2<sup>8</sup>)[<i>x</i>]. Since <i>V</i><sub>8</sub> = GF(2<sup>8</sup>),

```math
s_8(x) = \prod_{z \in \mathbb{F}_{2^8}}(x - z) = x^{256} + x = \phi_8(x) \oplus x \implies s_8(a_0 + a_1 u) = a_1 \in \mathbb{F}_{2^8}.
```

For every <i>r</i> ∈ {0, …, 7}, the monic degree-2<sup>8+<i>r</i></sup> polynomial <i>s</i><sub><i>r</i></sub>(<i>s</i><sub>8</sub>(<i>x</i>)) vanishes on every <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> ∈ <i>V</i><sub>8+<i>r</i></sub> = <i>V</i><sub>8</sub> + <i>u V</i><sub><i>r</i></sub> (since <i>s</i><sub>8</sub>(<i>z</i>) = <i>a</i><sub>1</sub> ∈ <i>V</i><sub><i>r</i></sub> ⇒ <i>s</i><sub><i>r</i></sub>(<i>a</i><sub>1</sub>) = 0), so **<i>s</i><sub>8+<i>r</i></sub>(<i>x</i>) = <i>s</i><sub><i>r</i></sub>(<i>s</i><sub>8</sub>(<i>x</i>))** identically. Evaluating at <i>v</i><sub>8+<i>r</i></sub> = <i>u e</i><sub><i>r</i></sub> gives <i>ρ</i><sub>8+<i>r</i></sub> = <i>s</i><sub><i>r</i></sub>(<i>s</i><sub>8</sub>(<i>u e</i><sub><i>r</i></sub>)) = <i>s</i><sub><i>r</i></sub>(<i>e</i><sub><i>r</i></sub>) = 1, proving **<i>ρ</i><sub><i>j</i></sub> = <i>κ</i><sub><i>j</i></sub> = 1** across all 16 stages despite the broken Artin–Schreier chain at <i>j</i> = 8! Furthermore, for **every** adjacent stage pair <i>j</i> ∈ {0, …, 14} (including the seam <i>j</i> = 7), since <i>ρ</i><sub><i>j</i></sub> = <i>ρ</i><sub><i>j</i>+1</sub> = 1 implies <i>s</i><sub><i>j</i>+1</sub>(<i>x</i>) = <i>s</i><sub><i>j</i></sub>(<i>x</i>)<sup>2</sup> + <i>s</i><sub><i>j</i></sub>(<i>x</i>), evaluating at <i>v</i><sub><i>j</i>+1</sub> immediately gives <i>s</i><sub><i>j</i></sub>(<i>v</i><sub><i>j</i>+1</sub>)<sup>2</sup> + <i>s</i><sub><i>j</i></sub>(<i>v</i><sub><i>j</i>+1</sub>) = <i>s</i><sub><i>j</i>+1</sub>(<i>v</i><sub><i>j</i>+1</sub>) = 1 ⇒ <i>s</i><sub><i>j</i></sub>(<i>v</i><sub><i>j</i>+1</sub>) ∈ {`0xBC`, `0xBD`} = GF(4) ∖ {0, 1}!

**3. Exact Attainment of All 8 Pure-GF(2<sup>8</sup>) Stages at Canonical <i>γ</i> = 0:** For every <i>x</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> ∈ <i>V</i><sub><i>n</i></sub> (9 ≤ <i>n</i> ≤ 16), we have <i>a</i><sub>1</sub> ∈ span(<i>e</i><sub>0</sub>, …, <i>e</i><sub><i>n</i>−9</sub>) = <i>V</i><sub><i>n</i>−8</sub>.
- *Outer band (<i>j</i> ∈ [8, <i>n</i> − 1]):* <i>s</i><sub><i>j</i></sub>(<i>x</i>) = <i>s</i><sub><i>j</i>−8</sub>(<i>s</i><sub>8</sub>(<i>x</i>)) = <i>s</i><sub><i>j</i>−8</sub>(<i>a</i><sub>1</sub>) ∈ GF(2<sup>8</sup>).
- *Middle band (<i>j</i> ∈ [<i>n</i> − 8, 7]):* Because <i>s</i><sub><i>j</i></sub> ∈ GF(2<sup>8</sup>)[<i>x</i>] commutes with <i>φ</i><sub>8</sub> and <i>V</i><sub><i>n</i>−8</sub> ⊆ <i>V</i><sub><i>j</i></sub>,

```math
\mathrm{Tr}_{16/8}\!\big(s_j(a_0 + a_1 u)\big) = \phi_8\!\big(s_j(x)\big) \oplus s_j(x) = s_j\!\big(\phi_8(x) \oplus x\big) = s_j(a_1) = 0 \implies s_j(x) \in \mathbb{F}_{2^8}.
```

*(For a translated domain <i>γ</i> ≠ 0, linearity adds <i>s</i><sub><i>j</i></sub>(<i>γ</i>), so stage <i>j</i> remains pure-GF(2<sup>8</sup>) if and only if <i>s</i><sub><i>j</i></sub>(<i>γ</i>) ∈ GF(2<sup>8</sup>). Within any collapsed subfield band, twiddles `0` and `1` remain their own zero-multiply classes alongside the 254 non-trivial subfield scalars.)* ■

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

Under the full radix-2 arithmetic cost model (GF(2<sup>8</sup>) multiplies per payload byte, before special-twiddle `0`/`1` shortcuts and pruning):
- **Generic 16-bit LCH (3-mul Karatsuba):** 0.75 <i>n</i> muls/byte (or 1.00 <i>n</i> without Karatsuba).
- **`PhiLCH16`:** 8(0.50) + (<i>n</i> − 8)(0.75) = **0.75 <i>n</i> − 2.0** muls/byte—a flat reduction of **2.0 GF(2<sup>8</sup>) multiplies per payload byte** (relative reduction 8 / (3<i>n</i>): **29.6%** at <i>n</i> = 9, **26.7%** at <i>n</i> = 10, **16.7%** at <i>n</i> = 16 vs. 3-mul generic LCH, and **37.5%–47.2%** vs. 4-mul LCH) while decoupling both byte planes across all 8 subfield stages.

### 4.3 `PhiLCH32`: Scaling to <i>N</i> = 16,777,216 = 2<sup>24</sup> via Symmetric `8 + 8 + 8` Double Subfield Collapse

For stripes exceeding 65,536 shards (65,536 &lt; <i>N</i> ≤ 16,777,216 = 2<sup>24</sup>), **`PhiLCH32`** lifts the same construction one rung higher in the iterated quadratic tower:

```math
\mathbb{F}_{2^8} \;\subset\; \mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha) \;\subset\; \mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta),
```

with canonical <i>α</i> = `0x20` and <i>β</i> = <i>α u</i> = `0x2000` (satisfying <i>δ</i>(<i>β</i>) = <i>u</i>, [Section 2.3](#sec-2-3)). General GF(2<sup>32</sup>) constant multiplication nests two levels of pre-folded 3-mul Karatsuba (3 × 3 = 9 GF(2<sup>8</sup>) multiplies per 4-byte symbol, or 9 / 8 = **1.125** muls/byte/stage in the full radix-2 cost model).

**Canonical 24-Dimensional Evaluation Basis on <i>W</i><sub>24</sub> ⊂ GF(2<sup>32</sup>):** Over the 24-dimensional evaluation subspace <i>W</i><sub>24</sub> = {<i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> : <i>a</i><sub><i>i</i></sub> ∈ GF(2<sup>8</sup>)}, define:

```math
v_j = e_j, \qquad v_{8+j} = e_j \, u, \qquad v_{16+j} = e_j \, v \qquad (j = 0, \dots, 7).
```

Because <i>V</i><sub>8</sub> = GF(2<sup>8</sup>) and <i>V</i><sub>16</sub> = GF(2<sup>16</sup>), we have <i>s</i><sub>8</sub>(<i>x</i>) = <i>φ</i><sub>8</sub>(<i>x</i>) ⊕ <i>x</i> and <i>s</i><sub>16</sub>(<i>x</i>) = <i>φ</i><sub>16</sub>(<i>x</i>) ⊕ <i>x</i>, which act on <i>W</i><sub>24</sub> as pure coordinate shifts:

```math
s_8(a_0 + a_1 u + a_2 v) = a_1 + a_2 u \in \mathbb{F}_{2^{16}}, \qquad s_{16}(a_0 + a_1 u + a_2 v) = a_2 \in \mathbb{F}_{2^8}.
```

By the same vanishing-root argument as Theorem 4.1, **<i>s</i><sub>8+<i>r</i></sub> = <i>s</i><sub><i>r</i></sub> ∘ <i>s</i><sub>8</sub>** and **<i>s</i><sub>16+<i>r</i></sub> = <i>s</i><sub><i>r</i></sub> ∘ <i>s</i><sub>16</sub>** for all <i>r</i> ∈ [0, 7], which proves **<i>ρ</i><sub><i>j</i></sub> = <i>κ</i><sub><i>j</i></sub> = 1** across all 24 stages (zero-multiply formal derivative even at <i>N</i> = 2<sup>24</sup>!) and universal GF(4) pairing across every adjacent stage pair <i>j</i> = 0, …, 22.

**Theorem 4.2 (Double Subfield Collapse for Every <i>n</i> ∈ [17, 24] at Canonical <i>γ</i> = 0).** *Inside any active parent <i>V</i><sub><i>n</i></sub> ⊆ <i>W</i><sub>24</sub> (17 ≤ <i>n</i> ≤ 24, <i>N</i><sub>par</sub> = 2<sup><i>n</i></sup>) with <i>γ</i> = 0, every point <i>x</i> = <i>a</i><sub>0</sub> + <i>a</i><sub>1</sub> <i>u</i> + <i>a</i><sub>2</sub> <i>v</i> ∈ <i>V</i><sub><i>n</i></sub> has <i>a</i><sub>2</sub> ∈ <i>V</i><sub><i>n</i>−16</sub> ⊆ GF(2<sup>8</sup>). By rank–nullity (dim im(<i>s</i><sub><i>j</i></sub>|<sub><i>V</i><sub><i>n</i></sub></sub>) = <i>n</i> − <i>j</i>), at most 8 stages can land in GF(2<sup>8</sup>) and at most 16 stages can land in GF(2<sup>16</sup>). Both bounds are attained with equality:*

1. **Top 8 stages (<i>j</i> ∈ [<i>n</i> − 8, <i>n</i> − 1]) — Pure GF(2<sup>8</sup>):** For <i>j</i> ∈ [16, <i>n</i> − 1], <i>s</i><sub><i>j</i></sub>(<i>x</i>) = <i>s</i><sub><i>j</i>−16</sub>(<i>a</i><sub>2</sub>) ∈ GF(2<sup>8</sup>); for <i>j</i> ∈ [<i>n</i> − 8, 15], <i>s</i><sub><i>j</i></sub>(<i>x</i>) = <i>s</i><sub><i>j</i>−8</sub>(<i>a</i><sub>1</sub> + <i>a</i><sub>2</sub> <i>u</i>) has imaginary part <i>s</i><sub><i>j</i>−8</sub>(<i>a</i><sub>2</sub>) = 0 since <i>a</i><sub>2</sub> ∈ <i>V</i><sub><i>n</i>−16</sub> ⊆ <i>V</i><sub><i>j</i>−8</sub>. All **8 stages** decouple into 4 independent 1-byte lanes (**0.50** muls/byte/stage).
2. **Middle 8 stages (<i>j</i> ∈ [<i>n</i> − 16, <i>n</i> − 9]) — Pure GF(2<sup>16</sup>):** For <i>j</i> ∈ [8, <i>n</i> − 9], <i>s</i><sub><i>j</i></sub>(<i>x</i>) = <i>s</i><sub><i>j</i>−8</sub>(<i>a</i><sub>1</sub> + <i>a</i><sub>2</sub> <i>u</i>) ∈ GF(2<sup>16</sup>); for <i>j</i> ∈ [<i>n</i> − 16, 7], <i>φ</i><sub>16</sub>(<i>s</i><sub><i>j</i></sub>(<i>x</i>)) ⊕ <i>s</i><sub><i>j</i></sub>(<i>x</i>) = <i>s</i><sub><i>j</i></sub>(<i>a</i><sub>2</sub>) = 0 since <i>a</i><sub>2</sub> ∈ <i>V</i><sub><i>n</i>−16</sub> ⊆ <i>V</i><sub><i>j</i></sub>, so <i>s</i><sub><i>j</i></sub>(<i>x</i>) ∈ GF(2<sup>16</sup>). All **8 stages** decouple into 2 independent 2-byte lanes (**0.75** muls/byte/stage).
3. **Bottom <i>n</i> − 16 stages (<i>j</i> ∈ [0, <i>n</i> − 17]) — Local GF(2<sup>32</sup>):** Only **<i>n</i> − 16 ≤ 8** inner stages (covering blocks of at most 2<sup><i>n</i>−16</sup> ≤ 256 rows) execute full 9-mul GF(2<sup>32</sup>) butterflies (**1.125** muls/byte/stage). *(As in Theorem 4.1, a shifted domain <i>γ</i> ≠ 0 preserves collapse at stage <i>j</i> iff <i>s</i><sub><i>j</i></sub>(<i>γ</i>) lies in that stage's subfield.)* ■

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

—a flat saving of **8.0 GF(2<sup>8</sup>) multiplies per payload byte** versus generic 32-bit LCH (1.125 <i>n</i>): **19.0** vs. 27.0 muls/byte (**−29.6%**) at 2<sup>24</sup>, and **11.125** vs. 19.125 muls/byte (**−41.8%**) at 2<sup>17</sup>.

### 4.4 Zero-Log-Table Monic Subproduct-Tree Locator & Montgomery Batch Inversion

Over GF(2<sup>32</sup>), a discrete-log table for FWHT would require 16 GiB. Instead, `PhiLCH32` constructs $`\Lambda(x) = \prod_{e \in \mathcal{E}}(x - \omega_e)`$ directly in the novel LCH basis via a **binary subproduct tree** (<i>O</i>(<i>E</i> log<sup>2</sup> <i>E</i>) scalar operations using LCH-FFT polynomial multiplication):

- **Dyadic-Coset Aligned Splits:** Whenever an erasure interval forms an aligned power-of-two coset <i>ω</i><sub>base</sub> ⊕ <i>V</i><sub><i>k</i></sub> of size 2<sup><i>k</i></sup>, its monic vanishing polynomial collapses immediately to the two-term novel-basis polynomial <i>s</i><sub><i>k</i></sub>(<i>x</i>) ⊕ <i>s</i><sub><i>k</i></sub>(<i>ω</i><sub>base</sub>), multiplying an accumulated locator in a single FFT + scalar tier-scale + IFFT.
- **Montgomery Batch Inversion ([Montgomery, 1987](#ref-montgomery1987)):** After evaluating Λ on survivors and Λ′ (via zero-multiply formal derivative) on erasures, any nonempty batch of <i>B</i><sub>inv</sub> ≥ 1 nonzero denominator elements <i>d</i><sub>0</sub>, …, <i>d</i><sub><i>B</i><sub>inv</sub>−1</sub> is inverted in one forward prefix-product pass and one backward pass using **1** recursive quadratic-norm inversion ($`\mathbb{F}_{2^{32}} \to \mathbb{F}_{2^{16}} \to \mathbb{F}_{2^8}`$) per batch plus 3(<i>B</i><sub>inv</sub> − 1) multiplications.

### 4.5 Algebraic Comparison: $`\mathbb{F}_{2^{32}}`$ Quadratic Tower vs. Cubic $`\mathbb{F}_{2^{24}}`$ ($`16 \nmid 24`$)

At first glance, a 24-bit (3-byte) field GF(2<sup>24</sup>) appears more compact than 32-bit GF(2<sup>32</sup>) for covering 2<sup>24</sup> shards. However, the binary finite-field subfield lattice imposes a sharp structural tradeoff:

1. **Subfield Lattice Obstruction (16 ∤ 24):** A binary field GF(2<sup><i>b</i></sup>) contains GF(2<sup><i>k</i></sup>) as a subfield if and only if <i>k</i> ∣ <i>b</i>. Because 16 ∤ 24 (and 8 ∤ 12), **GF(2<sup>24</sup>) has no intermediate GF(2<sup>16</sup>) subfield.** Above GF(2<sup>8</sup>), GF(2<sup>24</sup>)/GF(2<sup>8</sup>) is an indivisible **degree-3 (cubic)** extension, e.g., GF(2<sup>8</sup>)[<i>w</i>]/(<i>w</i><sup>3</sup> + <i>ζ</i>) (since 3 ∣ (2<sup>8</sup> − 1) = 255 and $`\zeta \in \mathbb{F}_{2^8}^\times \setminus (\mathbb{F}_{2^8}^\times)^3`$).
2. **Full Radix-2 Byte-Lane Multiply Model at <i>n</i> = 24:** While a trace-aligned basis over GF(2<sup>24</sup>) can collapse the top 8 stages into pure GF(2<sup>8</sup>) via $`\mathrm{Tr}_{\mathbb{F}_{2^{24}}/\mathbb{F}_{2^8}}(x) = x + x^{256} + x^{65536}`$, the absence of GF(2<sup>16</sup>) forces **all 16 remaining stages** (`st = 0..15`) to run full cubic GF(2<sup>24</sup>) arithmetic (3 bytes/symbol, 6 bytes/butterfly pair):
   - **Cubic GF(2<sup>24</sup>), direct 3 × 3:** 9/6 = 1.50 muls/B/stage ⇒ 8(0.50) + 16(1.50) = **28.0** GF(2<sup>8</sup>) byte-lane products/B.
   - **Cubic GF(2<sup>24</sup>), 6-mul Karatsuba + 2 <i>ζ</i>-reductions:** 8/6 = 1.333 muls/B/stage ⇒ 8(0.50) + 16(1.333) = **25.33** GF(2<sup>8</sup>) byte-lane products/B.
   - **Cubic GF(2<sup>24</sup>), 5-point Toom-3 evaluation-interpolation over GF(2<sup>8</sup>):** 5/6 = 0.833 idealized bilinear products/B/stage ⇒ 8(0.50) + 16(0.833) = 17.33 bilinear products/B *before* counting the mandatory non-binary linear evaluation, interpolation, and <i>w</i><sup>3</sup> + <i>ζ</i> reduction maps across all 16 stages (so 16 ∤ 24 rules out an intermediate GF(2<sup>16</sup>) subfield, though cubic-field performance remains a model-and-microarchitecture tradeoff rather than an unconditional impossibility).
   - **`PhiLCH32` (GF(2<sup>8</sup>) ⊂ GF(2<sup>16</sup>) ⊂ GF(2<sup>32</sup>)):** symmetric `8 + 8 + 8` collapse ⇒ 8(0.50) + 8(0.75) + 8(1.125) = **19.0** GF(2<sup>8</sup>) byte-lane products/B in the full radix-2 cost model (before special-twiddle `0`/`1` shortcuts and pruning—including all tower reductions via pre-folded constants, zero evaluation/interpolation overhead, recursive quadratic norm inversion $`\mathbb{F}_{2^{32}} \to \mathbb{F}_{2^{16}} \to \mathbb{F}_{2^8}`$, and power-of-two 4-byte symbol alignment; see [code_details.md §2–§4](code_details.md#2-wire-formats-planar-working-layouts--precomputed-constant-tables) for SIMD packing, L2 strided staging, and NT egress engineering).

<a id="algo-08"></a>
### 4.6 Subfield-Factored GF(2<sup>32</sup>) Residual Recovery

When a `PhiLCH32` stripe ($`65{,}536 \lt N \le 2^{24}`$) loses only a small number of shards ($`e_D \ll R`$ erased data shards in direct barycentric recovery, or $`e = e_D + e_P \ll R`$ total erased shards in dual-Lagrange power-sum recovery), residual accumulation over $`\mathbb{F}_{2^{32}}`$ appears at first to require full 9-multiply $`\mathbb{F}_{2^{32}}`$ scalar-vector multiplications across all surviving data shards. On near-$`2^{16}`$ high-rate storage stripes, the intermediate subfield $`\mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ collapses nearly all of this work.

**Proposition 4.1 (Subfield-Factored $`\mathbb{F}_{2^{32}}`$ Residual Recovery).** *Consider `PhiLCH32` in unshifted HighRate Zero-Spillover mode ($`\gamma = 0`$) over the iterated Artin–Schreier tower $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta)`$, where $`T = 2^t \le 2^{15} = 32{,}768`$ and the 16-bit coordinate subspace $`V_{16} = \mathbb{F}_{2^{16}}`$ satisfies $`s_t(V_{16}) \subseteq \mathbb{F}_{2^{16}}`$ (which holds identically on the canonical `W_24` Cantor basis). Select $`e_D`$ surviving parity rows $`r \in \mathcal{R} \subset [0, R)`$ and let $`p = T + j`$ be the parent coordinate of any surviving bulk data shard $`j \in \mathcal{S}`$. Whenever $`p \lt 2^{16} = 65{,}536`$:*
1. *Every coordinate $`y_r = \omega_r \in V_t \subset \mathbb{F}_{2^{16}}`$, data point $`z_j = \omega_{T+j} \in \mathbb{F}_{2^{16}}`$, and block-shift scalar $`s_t(z_j) \in \mathbb{F}_{2^{16}}`$ lies strictly inside the intermediate subfield $`\mathbb{F}_{2^{16}}`$. Therefore the condition $`p \lt 65{,}536`$ is uniformly **sufficient** to guarantee that every systematic generator weight*

```math
G_{r, j} = \frac{s_t(z_j)}{y_r \oplus z_j} \;\in\; \mathbb{F}_{2^{16}}
```

   *is a 16-bit subfield scalar whose denominator inverts inside $`\mathbb{F}_{2^{16}}`$ via quadratic norm reduction ($`\mathbb{F}_{2^{16}} \to \mathbb{F}_{2^8}`$, requiring zero $`\mathbb{F}_{2^{32}}`$ inversions on $`p \lt 65{,}536`$; individual entries with $`p \ge 65{,}536`$ can still land in $`\mathbb{F}_{2^{16}}`$ sporadically, though not uniformly across all rows).*
2. *Over $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}} \oplus \mathbb{F}_{2^{16}} v`$, multiplying any 4-byte $`\mathbb{F}_{2^{32}}`$ payload symbol $`a_0 + a_1 v`$ ($`a_0, a_1 \in \mathbb{F}_{2^{16}}`$) by a subfield scalar $`w \in \mathbb{F}_{2^{16}}`$ decouples completely into two independent $`\mathbb{F}_{2^{16}}`$ products:*

```math
(a_0 + a_1 v) \cdot w = (w \, a_0) + (w \, a_1)\, v,
```

   *costing **2 × 3 = 6 GF(2<sup>8</sup>) byte multiplies per 4 bytes** (1.50 muls/B) instead of 9 (2.25 muls/B)—a **−33.3% arithmetic reduction** with zero cross-half mixing.*
3. *Full 9-multiply $`\mathbb{F}_{2^{32}}`$ accumulation is needed at most for the $`K_{\text{tail}} := \max(0, K + T - 65{,}536)`$ surviving bulk shards with $`p \ge 65{,}536`$. On near-$`2^{16}`$ high-rate stripes this tail is a tiny fraction (for example, $`1.6\%`$ of shards at $`K = 65{,}537, R = 1{,}000`$ and $`0.008\%`$ at $`K = 65{,}537, R = 4`$; by contrast, $`K_{\text{tail}} / K`$ grows with $`K`$ and $`T`$, reaching $`50.0\%`$ at $`K = 65{,}537, T = 32{,}768`$). Finally, an exact $`\mathbb{F}_{2^{32}}`$ post-solve recovers all erased shards from the accumulated residual rows: an $`O(e_D^2)`$ scaled-Cauchy inverse for $`e_D`$ data-only erasures in barycentric recovery, or a Vandermonde inverse for $`e = e_D + e_P`$ total erasures in dual-Lagrange power-sum recovery (where surviving data and parity shards with $`p \lt 65{,}536`$ likewise accumulate inside $`\mathbb{F}_{2^{16}}`$).* ■

*(See [code_details.md §4.3](code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates) for the 128 B + 64 B quarter-lane tail layout and portable fallback.)*

<a id="thm-transposed-cauchy"></a>
### 4.7 High-Rate Transposed Product-Tree Inverse Cauchy &amp; 1-Column Char-2 Derivative Normalization

In HighRate erasure decoding (Theorem 3.3) and HighRate Shard-EC Path B recovery (Section 6.4), recovering $`b`$ erased or dirty data shards scattered across many distinct bulk blocks via standard Alg 5 evaluates $`Z_0`$ and $`\Lambda'_{\text{red}}`$ on every dirty bulk block or size-$`q`$ subcoset—costing $`O(n_{\text{dirty}} \cdot q \log q)`$ transform work even when each dirty subcoset holds only one target shard. When $`n_{\text{dirty}} \gg \log b`$, transposing the evaluation operator into a **binary product-tree inverse Cauchy transform** $`U^\top`$ evaluates all $`b`$ target shards simultaneously in $`O(q \log q + b \log^2 b)`$ operations and eliminates all bulk derivative FFTs via a single characteristic-2 scalar pass.

**Theorem 4.3 (Transposed Spectral $`U^\top`$ Recovery &amp; 1-Column Characteristic-2 Derivative Normalization).** *On an unshifted unit-derivative Cantor domain ($`\gamma = 0`$, $`\rho_j = \kappa_j = 1`$), let $`E = \{x_0, \dots, x_{b-1}\}`$ be the $`b \ge 1`$ erased or dirty data coordinates, let $`\Omega_v = \omega_v \oplus V_\ell`$ ($`q = 2^\ell`$, $`b \le q \le T`$) be an aligned Block-0 subcoset, and let $`O \subseteq \Omega_v`$ ($`\lvert O \rvert \ge b`$) be the observed clean parity points inside $`\Omega_v`$ (disjoint from $`E`$). Define the monic polynomials:*

```math
P(x) := \prod_{i=0}^{b-1} (x \oplus x_i), \qquad D(x) := \prod_{u \in O} (x \oplus u), \qquad C(x) := \prod_{w \in \Omega_v \setminus O} (x \oplus w),
```

*so that $`D(x) C(x) = s_\ell(x \oplus \omega_v)`$ identically in $`\mathbb{F}[x]`$. For any vector $`\eta \in \mathbb{F}^q`$ supported on $`O`$, define the **transposed spectral operator** $`U^\top : \mathbb{F}^q \to \mathbb{F}^b`$ by:*

```math
(U^\top \eta)_i \;:=\; \sum_{u \in O} \eta_u \, \frac{P(u)}{u \oplus x_i} \qquad (0 \le i \lt b).
```

*Then:*

1. **Exact Target Magnitude Recovery (Uniform Bulk &amp; Spillover):** *Let $`R_u`$ be the observed clean parity residual on $`u \in O`$ ($`R_u = h_0(u) \oplus P_{\text{code}}(u)`$ in HighRate Zero-Spillover Alg 5, or $`R_u = \mathrm{Syn}[r] / R(r)`$ in Shard-EC HighRate Path B using Section 5.3's parity row factor $`R(r)`$), and set $`\eta_u^{\text{pay}} := R_u \, C(u)`$ for $`u \in O`$ ($`0`$ outside $`O`$). Then every target data symbol $`E_i`$ satisfies:*

```math
E_i \;=\; \frac{1}{\mathrm{tf}(x_i) \cdot \big(P'(x_i) / D(x_i)\big)} \cdot \big(U^\top \eta^{\text{pay}}\big)_i \qquad (0 \le i \lt b),
```

   *where $`\mathrm{tf}(x_i) = s_t(x_i)`$ in HighRate Zero-Spillover, and in HighRate Spillover $`\mathrm{tf}(x_i) = s_t(x_i) / Q_d(x_i)`$ on bulk data shards and $`\mathrm{tf}(x_i) = 1 / Q'_d(x_i)`$ on Block-0 spillover data shards (matching Section 5.3's column factor $`C(d)`$).*

2. **1-Column Characteristic-2 Derivative Normalization (Zero Bulk Derivative FFTs):** *Form the single scalar vector $`\eta_u^{(0)} := \sqrt{C(u) / P(u)}`$ on $`u \in O`$ ($`0`$ outside $`O`$, computed via recursive 1-multiply tower square root). Applying $`U^\top`$ once to the scalar column $`\eta^{(0)}`$ yields every normalization ratio simultaneously:*

```math
\Big(\big(U^\top \eta^{(0)}\big)_i\Big)^2 \;=\; \frac{P'(x_i)}{D(x_i)} \qquad (0 \le i \lt b).
```

3. **Recursive $`O(q \log q + b \log^2 b)`$ Binary Product-Tree Evaluation via Shift-Interpolation Symmetry:** *Partition $`E = E_L \sqcup E_R`$ into balanced halves at an internal tree node with parent grid $`\Omega = \omega_v \oplus V_{k_g}`$ ($`g = 2^{k_g}`$), sibling polynomials $`P = P_L P_R`$, and child grid sizes $`f_L = 2^{k_L} := 2^{\lceil \log_2 \lvert E_L \rvert \rceil}`$ and $`f_R = 2^{k_R} := 2^{\lceil \log_2 \lvert E_R \rvert \rceil}`$ (so $`f_L, f_R \mid g`$, $`\lvert E_L \rvert \le f_L`$, and $`\lvert E_R \rvert \le f_R`$). Write $`F_f(a)`$ and $`I_f(a)`$ for size-$`f`$ forward and inverse LCH transforms at shift $`a`$. Then restricting $`\eta`$ to child $`L`$ (and symmetrically to $`R`$ with $`P_L, f_R, k_R`$) satisfies:*

```math
\eta_L \;=\; (\eta \cdot P_R)\big|_{\omega_v \oplus V_{k_L}} \;\oplus\; F_{f_L}(v)\!\left(\bigoplus_{\substack{\delta = f_L \\ f_L \mid \delta}}^{g - f_L} I_{f_L}(v \oplus \delta)\, (\eta \cdot P_R)\big|_{\omega_{v \oplus \delta} \oplus V_{k_L}}\right).
```

   *Given precomputed $`C(u), P(u)`$ on $`O`$, both sibling polynomial extension and the recursive $`U^\top`$ evaluation execute in $`O(q \log q + b \log^2 b)`$ field operations.*

*Proof.*
- **Part 1:** For every clean observed parity $`u \in O`$, the unified scaled-Cauchy relation (§5.3) gives $`R_u = \sum_{j=0}^{b-1} \frac{\mathrm{tf}(x_j)\, E_j}{u \oplus x_j}`$. Define the polynomial $`H(t) := P(t) \sum_{j=0}^{b-1} \frac{\mathrm{tf}(x_j)\, E_j}{t \oplus x_j}`$, which satisfies $`\deg H \le b - 1 \lt \lvert O \rvert = \deg D`$, $`H(u) = P(u)\, R_u`$ on every $`u \in O`$ ($`O \cap E = \emptyset`$), and $`H(x_i) = P'(x_i)\, \mathrm{tf}(x_i)\, E_i`$ on every $`x_i \in E`$. Differentiating $`D(t) C(t) = s_\ell(t \oplus \omega_v)`$ with $`s'_\ell \equiv 1`$ at any root $`u \in O`$ of $`D`$ gives $`D'(u) C(u) = 1 \implies 1 / D'(u) = C(u)`$. Lagrange-interpolating $`H(t)`$ on the $`\lvert O \rvert`$ roots of $`D(t)`$ and evaluating at $`x_i \in E`$ therefore yields $`P'(x_i)\, \mathrm{tf}(x_i)\, E_i = H(x_i) = D(x_i) \sum_{u \in O} \frac{R_u C(u) P(u)}{u \oplus x_i} = D(x_i)\,(U^\top \eta^{\text{pay}})_i`$—never dividing by $`C(x_i)`$, so the identity holds uniformly for every target $`x_i \in E`$ disjoint from $`O`$, including both bulk targets and Block-0 spillover data targets (whether they lie inside or outside $`\Omega_v`$).
- **Part 2:** Using the same identity $`C(u) = 1 / D'(u)`$ ($`u \in O`$) and applying Freshman's Dream in characteristic 2 to $`(U^\top \eta^{(0)})_i`$ yields:

```math
\Big(\big(U^\top \eta^{(0)}\big)_i\Big)^2 \;=\; \sum_{u \in O} \frac{C(u)}{P(u)} \cdot \frac{P(u)^2}{(u \oplus x_i)^2} \;=\; \sum_{u \in O} \frac{P(u)}{D'(u)\,(u \oplus x_i)^2}.
```

  Now consider the rational function $`r(t) := \frac{P(t)}{D(t)(t \oplus x_i)^2}`$. Because $`P(x_i) = 0`$, write $`P(t) = (t \oplus x_i) Q(t)`$ with $`Q(x_i) = P'(x_i)`$, so $`r(t) = \frac{Q(t)}{D(t)(t \oplus x_i)}`$ has degree $`\deg Q = b - 1 \lt \lvert O \rvert + 1 - 1 = \deg(D(t)(t \oplus x_i)) - 1`$ (as $`\lvert O \rvert \ge b`$). Therefore the sum of all residues of $`r(t)`$ over $`\mathbb{F}`$ vanishes. Its poles are simple at $`t = u \in O`$ (residue $`\frac{P(u)}{D'(u)(u \oplus x_i)^2}`$) and simple at $`t = x_i`$ (residue $`\frac{Q(x_i)}{D(x_i)} = \frac{P'(x_i)}{D(x_i)}`$); in characteristic 2, equating the sum of residues to zero gives $`\sum_{u \in O} \frac{P(u)}{D'(u)(u \oplus x_i)^2} = \frac{P'(x_i)}{D(x_i)}`$.
- **Part 3:** For any $`x_i \in E_L`$, the quotient $`h(u) := P_L(u) / (u \oplus x_i)`$ is a polynomial of degree $`\lvert E_L \rvert - 1 \lt f_L`$. Hence its evaluations on every subcoset $`\omega_{v \oplus \delta} \oplus V_{k_L}`$ ($`f_L \mid \delta`$) are determined from $`h|_{\omega_v \oplus V_{k_L}}`$ by $`h|_{\delta} = M_\delta \, h|_0`$, where $`M_0 = I_{f_L}`$ for $`\delta = 0`$ and $`M_\delta := F_{f_L}(v \oplus \delta) I_{f_L}(v)`$ for $`\delta \in \{f_L, 2 f_L, \dots, g - f_L\}`$. By unit-derivative Lagrange interpolation on $`\omega_v \oplus V_{k_L}`$ ($`k_L := \log_2 f_L`$, $`\gamma = 0`$), entry $`(r, s)`$ of $`M_\delta`$ for $`\delta \neq 0`$ is:

```math
(M_\delta)_{r, s} \;=\; \frac{s_{k_L}(\omega_{v \oplus \delta \oplus r} \oplus \omega_v)}{\omega_{v \oplus \delta \oplus r} \oplus \omega_{v \oplus s}} \;=\; \frac{s_{k_L}(\omega_\delta)}{\omega_\delta \oplus \omega_{r \oplus s}} \;=\; (M_\delta)_{s, r} \;=\; \big(F_{f_L}(v)\, I_{f_L}(v \oplus \delta)\big)_{s, r}.
```

  Thus $`M_\delta^\top = F_{f_L}(v)\, I_{f_L}(v \oplus \delta)`$ identically for $`\delta \neq 0`$ (in fact $`M_\delta = M_\delta^\top = M_\delta^{-1}`$ is a symmetric involution, alongside $`M_0^\top = I_{f_L}`$). Taking the adjoint in $`(U^\top \eta)_i = \sum_{\delta} \langle (\eta P_R)|_{\delta},\; M_\delta h|_0 \rangle = \langle \sum_{\delta} M_\delta^\top (\eta P_R)|_{\delta},\; h|_0 \rangle`$ and factoring $`F_{f_L}(v)`$ outside the $`\delta \ge f_L`$ sum yields the exact restriction formula. Because $`\deg P_L = \lvert E_L \rvert \le f_L`$ is monic, sibling evaluations $`P_L`$ on $`\Omega`$ extend from $`f_L`$ to $`g`$ via $`F_{f_L}(v \oplus \delta) I_{f_L}(v)`$ (XORing the constant $`s_{k_L}(\omega_\delta)`$ when $`\lvert E_L \rvert = f_L`$). With balanced splits $`f_J = 2^{\lceil \log_2 \lvert E_J \rvert \rceil}`$, the root level shrinks $`q \to O(b)`$ in $`O(q \log b) \le O(q \log q)`$ operations and the remaining $`O(\log b)`$ levels sum to $`O(b \log^2 b)`$ operations for both sibling extension and $`U^\top`$ evaluation. ■

*(See [code_details.md §4.3](code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates) for the bounded-stack `PhiLCH32` product-tree realization with on-the-fly small-subtree recomputation, and [code_details.md §5.4](code_details.md#54-repair-path-selection-sub-tiling--slab-lifecycle) for its `Shard-EC` High-Rate Path B realization across all three LCH families.)*

---

## 5. Shard-Level Errors-and-Erasures: GRS Duals, Syndrome-Only Equivalence & Fast Syndrome Extraction

Sections 1–4 constructed systematic MDS **erasure** codes where lost shard indices are known. In storage scrubbing, silent bit-rot self-healing, and archival verification, corrupted shards arrive at **unknown** indices alongside known erasures—solved directly over the **exact same wire formats** with zero extra parity bytes.

### 5.1 Bounded-Distance MDS Decoding Contract ($`d_{\min} = R + 1`$)

Because every Cheetah code is MDS of length <i>N</i> = <i>K</i> + <i>R</i> and dimension <i>K</i>, the Singleton bound holds with equality: every pair of distinct codewords differs in at least

```math
d_{\min} = N - K + 1 = R + 1
```

shard positions, where **shard-level Hamming distance** between two <i>S</i>-byte stripes counts the cardinality of the **union of differing shard indices across all symbol lanes**. Suppose a valid codeword $`\mathbf{c} = (D_0, \dots, D_{K-1}, P_0, \dots, P_{R-1})`$ is transmitted, <i>s</i> shards at known indices $`\mathcal{I}_{\text{er}}`$ are erased, and <i>e</i><sub>true</sub> unknown surviving shards at indices $`\mathcal{E}_{\text{true}} \subseteq [0, N) \setminus \mathcal{I}_{\text{er}}`$ suffer arbitrary byte corruption $`\mathbf{\Delta}_{\text{true}}`$ (each $`i \in \mathcal{E}_{\text{true}}`$ nonzero on at least one symbol lane).

**Theorem 5.1 (Bounded-Distance Uniqueness & Outside-Radius Semantics).**
1. **Exactness Inside Radius (2 <i>e</i><sub>true</sub> + <i>s</i> ≤ <i>R</i>, <i>R</i> ≥ 1):** Puncturing the code to the <i>N</i> − <i>s</i> surviving coordinates yields an MDS code of minimum distance <i>d</i>′<sub>min</sub> = <i>d</i><sub>min</sub> − <i>s</i> = <i>R</i> − <i>s</i> + 1. Because the **closed** shard-level Hamming balls of radius <i>e</i><sub>max</sub> := ⌊(<i>R</i> − <i>s</i>)/2⌋ around distinct punctured codewords are pairwise disjoint (2 <i>e</i><sub>max</sub> ≤ <i>R</i> − <i>s</i> &lt; <i>d</i>′<sub>min</sub>, including <i>e</i><sub>max</sub> = 0), there is a **unique** codeword within radius <i>e</i><sub>max</sub> of the received surviving stripe—namely $`\mathbf{c}`$ itself. Bounded-distance decoding therefore recovers $`\mathbf{c}`$ bit-for-bit across all <i>S</i> bytes and identifies $`\mathcal{E}_{\text{true}}`$ deterministically.
2. **Outside-Radius Behavior (<i>s</i> &gt; <i>R</i>, <i>R</i> = 0, or 2 <i>e</i><sub>true</sub> + <i>s</i> &gt; <i>R</i>):**
   - If <i>s</i> &gt; <i>R</i>, insufficient surviving shards exist to determine a codeword (unrecoverable erasure count); at <i>R</i> = 0 with <i>s</i> = 0, no error-detection redundancy exists.
   - When <i>R</i> &gt; 0, <i>s</i> ≤ <i>R</i>, and 2 <i>e</i><sub>true</sub> + <i>s</i> &gt; <i>R</i>, the received surviving stripe either lies outside every closed radius-<i>e</i><sub>max</sub> codeword ball (detected as uncorrectable with zero mutation) or lies within distance ≤ <i>e</i><sub>max</sub> of a *different* valid codeword, to which any bounded-distance decoder converges.
   - *Concrete 1 + 2 Counterexample:* For the (3, 1) repetition code $`\mathcal{C} = \{(x, x, x)\}`$ (<i>K</i> = 1, <i>R</i> = 2, <i>d</i><sub>min</sub> = 3) starting from $`\mathbf{c} = (0, 0, 0)`$: receiving (1, 1, erased) (<i>e</i><sub>true</sub> = 2, <i>s</i> = 1, 2 <i>e</i><sub>true</sub> + <i>s</i> = 5 &gt; 2) sits at distance 0 from valid codeword (1, 1, 1) and decodes to (1, 1, 1) with 0 errors; receiving (1, 1, 0) (<i>e</i><sub>true</sub> = 2, <i>s</i> = 0) sits at distance 1 ≤ <i>e</i><sub>max</sub> = 1 from (1, 1, 1) and repairs shard 2 to `1`. ■

### 5.2 Theorem 5.2 — Syndrome-Only Equivalence ($`H_P \, \mathrm{Syn} = H \, E`$)

A linear (<i>N</i>, <i>K</i>) code over $`\mathbb{F}`$ is **Generalized Reed–Solomon** GRS<sub><i>K</i></sub>($`\boldsymbol{\xi}`$, $`\mathbf{g}`$) if every codeword satisfies <i>c</i><sub><i>i</i></sub> = <i>g</i><sub><i>i</i></sub> <i>f</i>(<i>ξ</i><sub><i>i</i></sub>) for some deg <i>f</i> &lt; <i>K</i>, distinct evaluation points $`\xi_0, \dots, \xi_{N-1} \in \mathbb{F}`$, and nonzero column multipliers $`g_i \in \mathbb{F}^*`$. Its **dual code** is the **row space** of the parity-check matrix $`H \in \mathbb{F}^{R \times N}`$, which is itself GRS<sub><i>R</i></sub>($`\boldsymbol{\xi}`$, $`\mathbf{v}`$) with entries:

```math
H_{t, i} = v_i \, \xi_i^t \qquad (0 \le t \lt R, \; 0 \le i \lt N), \qquad v_i = \frac{1}{g_i \, W'(\xi_i)}, \qquad W(x) := \prod_{j=0}^{N-1} (x - \xi_j).
```

*Proof of GRS Duality:* For any deg <i>f</i> &lt; <i>K</i> and 0 ≤ <i>t</i> &lt; <i>R</i>, the polynomial <i>x</i><sup><i>t</i></sup> <i>f</i>(<i>x</i>) has degree ≤ <i>K</i> + <i>R</i> − 2 = <i>N</i> − 2 &lt; deg <i>W</i>. Expanding <i>x</i><sup><i>t</i></sup> <i>f</i>(<i>x</i>) by Lagrange interpolation on {<i>ξ</i><sub>0</sub>, …, <i>ξ</i><sub><i>N</i>−1</sub>} and reading the coefficient of <i>x</i><sup><i>N</i>−1</sup> (which vanishes since deg &lt; <i>N</i> − 1) yields the Lagrange residue identity $`\sum_{i=0}^{N-1} \xi_i^t f(\xi_i) / W'(\xi_i) = 0`$, i.e., $`\sum_{i=0}^{N-1} (v_i \xi_i^t)(g_i f(\xi_i)) = 0`$. Because the Vandermonde rows have rank <i>R</i> = <i>N</i> − <i>K</i>, they span the exact dual code. ■

Let the received stripe (with known-erased shards set to zero) be $`(\tilde{D}, \tilde{P}) = (D \oplus E_D, P \oplus E_P)`$, where $`\mathbf{E}_{\text{comb}} = (E_D, E_P)`$ is the combined error-plus-erasure vector (equal to <i>D</i><sub><i>j</i></sub> or <i>P</i><sub><i>r</i></sub> on $`\mathcal{I}_{\text{er}}`$, $`\Delta_{\text{true}}[j]`$ on $`\mathcal{E}_{\text{true}}`$, and 0 elsewhere). Define the raw systematic residual (**syndrome buffer**) by one systematic encode pass:

```math
\mathrm{Syn}[r] := \mathrm{encode}(\tilde{D})[r] \oplus \tilde{P}[r] = \left(\bigoplus_{j=0}^{K-1} G_{r, j} \, E_D[j]\right) \oplus E_P[r] \qquad (0 \le r \lt R).
```

**Theorem 5.2 (Syndrome-Only Equivalence).** *For every systematic linear code over a characteristic-2 field with parity-check matrix <i>H</i> = [<i>H</i><sub><i>D</i></sub> ∣ <i>H</i><sub><i>P</i></sub>] and systematic generator $`[I_K \mid G_{\text{sys}}^\top]^\top`$, the full-stripe algebraic syndrome $`H \cdot \mathbf{E}_{\text{comb}}`$ depends strictly on the <i>R</i> parity rows of Syn:*

```math
H_P \cdot \mathrm{Syn} = H \cdot \mathbf{E}_{\text{comb}}.
```

*In particular, whenever <i>H</i> is an affine GRS parity-check matrix <i>H</i><sub><i>t</i>, <i>i</i></sub> = <i>v</i><sub><i>i</i></sub> <i>ξ</i><sub><i>i</i></sub><sup><i>t</i></sup> (0 ≤ <i>t</i> &lt; <i>R</i>), evaluating the <i>t</i>-th row gives the moment expansion:*

```math
S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \, \xi_{K+r}^t \, \mathrm{Syn}[r] \qquad (0 \le t \lt R).
```

*(Note: Projective <i>R</i> = 2 RAID-6 uses an ∞ column with <i>H</i><sub><i>P</i></sub> = <i>I</i><sub>2</sub> rather than affine GRS moments; when <i>s</i> = 0 it is solved directly in <i>O</i>(1) via discrete-log ratio, and when <i>s</i> &gt; 0 we have <i>e</i><sub>max</sub> = ⌊(2 − <i>s</i>)/2⌋ = 0, bypassing error location.)*

*Proof.* Every systematic codeword (<i>D</i>, <i>G</i><sub>sys</sub> <i>D</i>) lies in ker <i>H</i>, so <i>H</i><sub><i>D</i></sub> <i>D</i> ⊕ <i>H</i><sub><i>P</i></sub> <i>G</i><sub>sys</sub> <i>D</i> = 0 for all $`D \in \mathbb{F}^K`$, giving <i>H</i><sub><i>D</i></sub> = <i>H</i><sub><i>P</i></sub> <i>G</i><sub>sys</sub> in characteristic 2. Left-multiplying Syn = <i>G</i><sub>sys</sub> <i>E</i><sub><i>D</i></sub> ⊕ <i>E</i><sub><i>P</i></sub> by <i>H</i><sub><i>P</i></sub> yields:

```math
H_P \cdot \mathrm{Syn} = H_P G_{\text{sys}} E_D \oplus H_P E_P = H_D E_D \oplus H_P E_P = H \cdot \mathbf{E}_{\text{comb}}.
```

Evaluating row <i>t</i> of <i>H</i><sub><i>P</i></sub> yields $`S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \xi_{K+r}^t \mathrm{Syn}[r]`$. ■

Computing all <i>R</i> GRS syndromes (<i>S</i><sub>0</sub>, …, <i>S</i><sub><i>R</i>−1</sub>) therefore never re-reads the <i>K</i> data shards after forming Syn, and Syn ≡ 0 on an intact stripe (<i>s</i> = 0) certifies validity in one pass.

### 5.3 Exact GRS Descriptors Across All Algebraic Code Families ($`N = 2 \dots 2^{24}`$)

Every canonical Cheetah wire format is an exact affine GRS code (or projective <i>R</i> = 2 extension for RAID-6) over its native field:

| Algebraic Code Family | Evaluation Points <i>ξ</i><sub><i>i</i></sub> | Dual Weights <i>v</i><sub><i>i</i></sub> | Systematic Generator <i>G</i><sub><i>r</i>, <i>d</i></sub> |
| :--- | :--- | :--- | :--- |
| **RAID-5 (<i>R</i> = 1)** | Single parity check <i>H</i> = [1, …, 1] | <i>v</i><sub><i>i</i></sub> = 1 | <i>G</i><sub>0, <i>d</i></sub> = 1 |
| **Projective RAID-6 (GF(2<sup>8</sup>), <i>R</i> = 2)** | <i>ξ</i><sub><i>j</i></sub> = <i>g</i><sup><i>j</i></sup> (<i>g</i> = `0x03`), <i>ξ</i><sub><i>K</i></sub> = 0, <i>ξ</i><sub><i>K</i>+1</sub> = ∞ | Projective <i>H</i> with rows [1, …, 1, 1, 0] and [1, …, <i>g</i><sup><i>K</i>−1</sup>, 0, 1] | <i>G</i><sub>0, <i>d</i></sub> = 1, <i>G</i><sub>1, <i>d</i></sub> = `0x03`<sup><i>d</i></sup> |
| **Normalized Cauchy (GF(2<sup>8</sup>) <i>R</i> ≥ 3; GF(2<sup>16</sup>) <i>R</i> ≥ 2)** | <i>ξ</i><sub><i>j</i></sub> = <i>ι</i>(<i>j</i>) (<i>j</i> &lt; <i>K</i>), <i>ξ</i><sub><i>K</i>+<i>r</i></sub> = <i>ι</i>(<i>K</i> + <i>r</i>) | $`v_j = \dfrac{\xi_K \oplus \xi_j}{B(\xi_j)}`$, $`v_{K+r} = \dfrac{\xi_K}{\xi_{K+r}\, B'(\xi_{K+r})}`$ ($`B(z) = \prod_{u=0}^{R-1}(z \oplus \xi_{K+u})`$) | $`C'_{r, d} = \dfrac{\xi_{K+r}(\xi_K \oplus \xi_d)}{\xi_K(\xi_{K+r} \oplus \xi_d)}`$ |
| **LCH Families (GF(2<sup>8</sup>), `PhiLCH16`, `PhiLCH32`)** | <i>ξ</i><sub><i>i</i></sub> = <i>ω</i><sub>coord(<i>i</i>)</sub> (canonical <i>γ</i> = 0; `0` at parity `0` in HR, data `0` in LR) | $`v_i = Z_{\text{punc}}(\xi_i) / \kappa_n`$ (**<i>v</i><sub><i>i</i></sub> ≡ 1** when $`\mathcal{I}_{\text{punc}} = \emptyset`$ and <i>κ</i><sub><i>n</i></sub> = 1!) | Closed-form &amp; dyadic formulas below |

**Derivations of Dual Weights:**
- *Normalized Cauchy:* Let $`B(z) = \prod_{u=0}^{R-1}(z \oplus \xi_{K+u})`$. For any 0 ≤ <i>t</i> &lt; <i>R</i>, Lagrange-interpolating <i>z</i><sup><i>t</i></sup> on the <i>R</i> roots of <i>B</i>(<i>z</i>) gives $`z^t = \sum_{r=0}^{R-1} \xi_{K+r}^t \frac{B(z)}{(z \oplus \xi_{K+r}) B'(\xi_{K+r})}`$. Evaluating at <i>z</i> = <i>ξ</i><sub><i>d</i></sub> and multiplying both sides by (<i>ξ</i><sub><i>K</i></sub> ⊕ <i>ξ</i><sub><i>d</i></sub>) / <i>B</i>(<i>ξ</i><sub><i>d</i></sub>) immediately gives $`\sum_{r=0}^{R-1} v_{K+r} \xi_{K+r}^t C'_{r, d} = v_d \xi_d^t`$, confirming <i>H</i><sub><i>P</i></sub> <i>C</i>′ = <i>H</i><sub><i>D</i></sub>.
- *LCH Families:* Factoring the parent vanishing polynomial across the disjoint partition of [0, <i>N</i><sub>par</sub>) into active wire points, shortened zeros, and punctured slots gives $`s_n(x) = W(x)\, Z_{\text{short}}(x)\, Z_{\text{punc}}(x)`$. Every codeword polynomial vanishes on $`\mathcal{I}_{\text{short}}`$, so it takes the form <i>P</i>(<i>x</i>) = <i>Z</i><sub>short</sub>(<i>x</i>) <i>f</i>(<i>x</i>) with deg <i>f</i> &lt; <i>K</i>—an exact GRS code with column multipliers <i>g</i><sub><i>i</i></sub> = <i>Z</i><sub>short</sub>(<i>ξ</i><sub><i>i</i></sub>). Differentiating <i>s</i><sub><i>n</i></sub>(<i>x</i>) at any wire root <i>ξ</i><sub><i>i</i></sub> (where <i>W</i>(<i>ξ</i><sub><i>i</i></sub>) = 0) yields <i>κ</i><sub><i>n</i></sub> = <i>W</i>′(<i>ξ</i><sub><i>i</i></sub>) <i>Z</i><sub>short</sub>(<i>ξ</i><sub><i>i</i></sub>) <i>Z</i><sub>punc</sub>(<i>ξ</i><sub><i>i</i></sub>), whence <i>v</i><sub><i>i</i></sub> = (<i>g</i><sub><i>i</i></sub> <i>W</i>′(<i>ξ</i><sub><i>i</i></sub>))<sup>−1</sup> = <i>Z</i><sub>punc</sub>(<i>ξ</i><sub><i>i</i></sub>) / <i>κ</i><sub><i>n</i></sub> (and <i>κ</i><sub><i>n</i></sub> = 1 on all canonical unit-normalized bases!). ■

#### Closed-Form LCH Generator Entries, Spillover Identities & Dyadic-Coset Products

Let $`\mathcal{B} := \mathcal{I}_{\text{data}} \cup \mathcal{I}_{\text{short}}`$ be the systematic message domain and $`A_{\mathcal{B}}(x) := \prod_{c \in \mathcal{B}}(x - \omega_c)`$. By Lagrange interpolation:

```math
G_{r, d} = \frac{A_{\mathcal{B}}(\xi_{K+r})}{A'_{\mathcal{B}}(\xi_d) \, (\xi_{K+r} \oplus \xi_d)}.
```

On canonical unit-normalized bases (<i>κ</i><sub><i>t</i></sub> = <i>κ</i><sub><i>n</i></sub> = 1, <i>γ</i> = 0):

**1. Zero-Spillover (HighRate & LowRate):** In HighRate, $`A_{\mathcal{B}}(x) = s_n(x)/s_t(x)`$, giving $`A_{\mathcal{B}}(\xi_{K+r}) = 1`$ and $`A'_{\mathcal{B}}(\xi_d) = 1/s_t(\omega_{\text{blk}\cdot T})`$; dually in LowRate, $`A_{\mathcal{B}}(x) = s_t(x)`$, giving $`A_{\mathcal{B}}(\xi_{K+r}) = s_t(\omega_{\text{blk}\cdot T})`$ and $`A'_{\mathcal{B}}(\xi_d) = 1`$. Both collapse to one formula:

```math
G_{r, d} = \frac{s_t(\omega_{\text{blk}\cdot T})}{\xi_{K+r} \oplus \xi_d}, \qquad \text{blk} = \begin{cases} \lfloor \text{coord}(d) / T \rfloor & \text{(HighRate)}, \\ \lfloor \text{coord}(K+r) / T \rfloor & \text{(LowRate)}. \end{cases}
```

**2. Spillover Block-0 MiniLCH Identities:** In HighRate Spillover, parity slots [0, <i>R</i>) and gap slots [<i>R</i>, <i>T</i>) partition <i>V</i><sub><i>t</i></sub>, so $`\Lambda_{\text{mini}}(x) \cdot Q_d(x) = s_t(x)`$ where $`Q_d(x) := \prod_{u=R}^{T-1}(x - \omega_u)`$. Differentiating with <i>s</i><sub><i>t</i></sub>′ ≡ 1 yields $`\Lambda'_{\text{mini}}(x) Q_d(x) \oplus \Lambda_{\text{mini}}(x) Q'_d(x) \equiv 1`$, immediately giving:

```math
Q_d(\omega_r) = \frac{1}{\Lambda'_{\text{mini}}(\omega_r)}, \qquad \frac{1}{Q'_d(\omega_{R+j})} = \Lambda_{\text{mini}}(\omega_{R+j}).
```

The dual identity holds identically in LowRate Spillover with <i>Q</i><sub><i>d</i></sub>(<i>x</i>) spanning [<i>K</i>, <i>T</i>).

**3. <i>O</i>(log<sup>2</sup> <i>N</i><sub>par</sub>) Dyadic-Coset Interval Products:** Any non-empty contiguous coordinate interval [<i>L</i>, <i>U</i>) ⊆ [0, 2<sup><i>n</i></sup>) greedily decomposes into disjoint aligned power-of-two cosets [<i>c</i><sub><i>i</i></sub>, <i>c</i><sub><i>i</i></sub> + 2<sup><i>k</i><sub><i>i</i></sub></sup>) (at most max(1, 2(<i>n</i> − 1)) cosets—at most **46** cosets and **506** squarings on [0, 2<sup>24</sup>), attained at [1, 2<sup>24</sup> − 1)). On each aligned coset, $`\prod_{u=c_i}^{c_i+2^{k_i}-1}(\xi \oplus \omega_u) = s_{k_i}(\xi \oplus \omega_{c_i})`$, so:

```math
\prod_{u=L}^{U-1}(\xi \oplus \omega_u) = \prod_{i} s_{k_i}(\xi \oplus \omega_{c_i})
```

evaluates <i>Q</i><sub><i>d</i></sub>(<i>ξ</i>) or <i>Z</i><sub>punc</sub>(<i>ξ</i>) in <i>O</i>(log<sup>2</sup> <i>N</i><sub>par</sub>) field operations with zero dense tables.

### 5.4 <i>O</i>(<i>M</i> log <i>M</i> log log <i>M</i>) Zero-Multiply Cantor-to-Monomial Syndrome Extraction

On LCH codes over an unshifted unit-derivative domain (<i>γ</i> = 0, <i>ρ</i><sub><i>j</i></sub> = <i>κ</i><sub><i>j</i></sub> = 1), direct Horner evaluation of $`S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \xi_{K+r}^t y_r`$ costs <i>O</i>(<i>R</i><sup>2</sup>) multiplications. Letting <i>M</i> = 2<sup><i>k</i></sup> be <i>T</i> (HighRate) or <i>N</i><sub>par</sub> (LowRate), Cheetah extracts all <i>R</i> monomial syndromes in **three steps**:

**Step 1 — Weighted Cantor LCH-IFFT of Length <i>M</i>:** Place <i>w</i><sub><i>r</i></sub> := <i>v</i><sub><i>K</i>+<i>r</i></sub> <i>y</i><sub><i>r</i></sub> at coordinate coord(<i>K</i> + <i>r</i>) (zeros elsewhere) and run an <i>M</i>-point LCH-IFFT to obtain the novel-basis polynomial $`U(X) = \sum_{j=0}^{M-1} \hat{u}_j \bar{X}_j`$ satisfying <i>U</i>(<i>ω</i><sub><i>c</i></sub>) = <i>w</i><sub><i>c</i></sub> on <i>V</i><sub><i>k</i></sub>. Given pre-available parity weights <i>v</i><sub><i>K</i>+<i>r</i></sub>, this costs **<i>O</i>(<i>M</i> log <i>M</i>) field multiplications** (if $`\mathcal{I}_{\text{punc}} \neq \emptyset`$, computing the <i>R</i> dyadic weights <i>v</i><sub><i>K</i>+<i>r</i></sub> on first use adds up to <i>O</i>(<i>R</i> log<sup>2</sup> <i>N</i><sub>par</sub>) scalar field operations).

**Step 2 — Zero-Multiply Pure-XOR Cantor-to-Monomial Basis Conversion:** Because every unit-normalized vanishing polynomial <i>s</i><sub><i>j</i></sub>(<i>X</i>) is monic with coefficients strictly in GF(2) (since <i>s</i><sub><i>j</i></sub>(<i>X</i>) = <i>s</i><sub><i>j</i>−1</sub>(<i>X</i>)<sup>2</sup> + <i>s</i><sub><i>j</i>−1</sub>(<i>X</i>) on all unit-normalized stages), the change-of-basis matrix from $`\{\bar{X}_j\}`$ to the monomial basis {<i>X</i><sup><i>j</i></sup>} is **unitriangular over GF(2)**. Converting $`(\hat{u}_j) \leftrightarrow (u_j)`$ therefore requires **zero field multiplications**—only XORs! Splitting <i>k</i> at the largest power of two <i>L</i> = 2<sup>⌊log<sub>2</sub>(<i>k</i> − 1)⌋</sup> &lt; <i>k</i> (with <i>D</i> = 2<sup><i>L</i></sup>) yields the exact per-element XOR recurrence:

```math
a(k) = a(L) + a(k - L) + \frac{k - L}{2}, \qquad a(1) = 0,
```

which solves to <i>a</i>(<i>k</i>) = (<i>k</i> log<sub>2</sub> <i>k</i>)/4 whenever <i>k</i> is a power of two (total **<i>O</i>(<i>M</i> log <i>M</i> log log <i>M</i>) field-element XORs**; e.g., at <i>M</i> = 2<sup>23</sup>, <i>a</i>(23) = 24 ⇒ 24 · 2<sup>23</sup> = 201,326,592 field-element XORs). Algebraically, at every recursion level of width 2 · `half` with <i>D</i> = 2<sup><i>L</i></sup> ≥ 2, setting <i>q</i> := `half` / <i>D</i> and `shift` := `half` − <i>q</i> ≥ <i>q</i> factors each Taylor-shift step into two sequential XOR maps between disjoint index intervals:

```math
[\text{half}, \; \text{half} + q) \cap [\text{half} + \text{shift}, \; 2\cdot\text{half}) = \emptyset, \qquad [q, \; \text{half}) \cap [\text{half}, \; \text{half} + \text{shift}) = \emptyset,
```

enabling in-place execution with zero temporary coefficient buffer (see [code_details.md §5.3](code_details.md#53-projection-deterministic-atomic-min-lane-sync--solver-thresholds) for its vectorized blocked in-place realization).

**Step 3 — Reverse-Order <i>s</i><sub><i>k</i></sub>(<i>X</i>) Laurent Division (0 Multiplies):** On the unshifted unit-derivative domain <i>V</i><sub><i>k</i></sub> (where <i>s</i><sub><i>k</i></sub>′(<i>ω</i><sub><i>c</i></sub>) ≡ 1), partial-fraction expansion of <i>U</i>(<i>X</i>) / <i>s</i><sub><i>k</i></sub>(<i>X</i>) yields the formal Laurent series:

```math
\frac{U(X)}{s_k(X)} = \sum_{c=0}^{M-1} \frac{U(\omega_c)}{X - \omega_c} = \sum_{t=0}^{\infty} \left(\bigoplus_{c=0}^{M-1} U(\omega_c) \, \omega_c^t\right) X^{-1 - t} = \sum_{t=0}^{\infty} S_t \, X^{-1 - t}.
```

Multiplying by the additive polynomial $`s_k(X) = X^M \oplus \bigoplus_{0 \le j \lt k,\, \theta_{k, j} = 1} X^{2^j}`$ (binary coefficients <i>θ</i><sub><i>k</i>, <i>j</i></sub> ∈ {0, 1}) and matching coefficients of <i>X</i><sup><i>M</i>−1−<i>t</i></sup> gives the exact zero-multiply recurrence:

```math
S_t = u_{M - 1 - t} \;\oplus\; \bigoplus_{\substack{0 \le j \lt k \\ \theta_{k, j} = 1 \\ t \ge M - 2^j}} S_{t - (M - 2^j)} \qquad (t = 0, \dots, R - 1),
```

requiring **zero multiplications**—and **zero XORs** for all <i>t</i> &lt; <i>M</i> − 1 whenever <i>k</i> ∈ {1, 2, 4, 8, 16} (since <i>s</i><sub><i>k</i></sub>(<i>X</i>) = <i>X</i><sup>2<sup><i>k</i></sup></sup> + <i>X</i> has no intermediate terms).

*Worked <i>M</i> = 4 (<i>k</i> = 2) Example:* Over <i>V</i><sub>2</sub> = GF(4), the novel basis is (1, <i>X</i>, <i>X</i><sup>2</sup> + <i>X</i>, <i>X</i><sup>3</sup> + <i>X</i><sup>2</sup>) and <i>s</i><sub>2</sub>(<i>X</i>) = <i>X</i><sup>4</sup> + <i>X</i>. Converting $`U(X) = \hat{u}_0 + \hat{u}_1 X + \hat{u}_2(X^2 + X) + \hat{u}_3(X^3 + X^2)`$ to monomials executes two XORs: $`u_1 = \hat{u}_1 \oplus \hat{u}_2`$ and $`u_2 = \hat{u}_2 \oplus \hat{u}_3`$ ($`u_0 = \hat{u}_0, u_3 = \hat{u}_3`$). Laurent division by <i>X</i><sup>4</sup> + <i>X</i> then reads out <i>S</i><sub>0</sub> = <i>u</i><sub>3</sub>, <i>S</i><sub>1</sub> = <i>u</i><sub>2</sub>, <i>S</i><sub>2</sub> = <i>u</i><sub>1</sub>, and <i>S</i><sub>3</sub> = <i>u</i><sub>0</sub> ⊕ <i>S</i><sub>0</sub>—zero multiplications!

---

## 6. Native-Packet Projection, Adaptive Key-Equation Solvers & 2-Phase Syndrome-Domain Repair

### 6.1 Linear Projection Heuristic & Theorem 6.1 (Zero-Silent-Miscorrection & Adversarial Immunity)

Because every symbol lane <i>ℓ</i> across an <i>S</i>-byte stripe has its unknown corrupted shard indices contained inside the same stripe-wide union $`\mathcal{E}_{\text{true}} \subseteq [0, N) \setminus \mathcal{I}_{\text{er}}`$, solving <i>S</i> / (<i>b</i>/8) independent scalar key equations is redundant. Instead, Cheetah linearly projects the <i>R</i>-row syndrome buffer into <i>P</i><sub>0</sub> scalar columns (using deterministic non-periodic weights $`\lambda(\ell, p), \mu(c, p) \in \mathbb{F}^*`$ across symbol lanes <i>ℓ</i> and packets <i>c</i>):

```math
y^{(p)}_r = \bigoplus_{c} \mu(c, p) \bigoplus_{\ell=0}^{L_c - 1} \lambda(\ell, p) \, \mathrm{Syn}[r, c, \ell] \qquad (0 \le p \lt P_0, \; 0 \le r \lt R).
```

By linearity of <i>H</i><sub><i>P</i></sub> and <i>G</i><sub>sys</sub>, each projected column $`y^{(p)}`$ is the syndrome of the corresponding linear combination of lane error vectors—so the **projected error vector** has unknown support contained inside $`\mathcal{E}_{\text{true}}`$ (even though its syndrome vector $`y^{(p)}`$ itself may be dense).

> **Correctness Basis:** Linear projection is strictly a **deterministic acceleration heuristic**. Cheetah makes no cryptographic or random-oracle claim for projection alone; **100% deterministic correctness** rests solely on Theorem 6.1 below.

**Theorem 6.1 (Zero-Silent-Miscorrection & Seed-Aware Adversarial Immunity).** *Let $`\mathbf{E}_{\text{comb}} = (\mathbf{E}_D, \mathbf{E}_P)`$ be the true combined error-plus-erasure vector (Section 5.2), with per-lane surviving unknown-corruption support $`\mathcal{E}_{\text{unk}}(\ell) := \mathrm{supp}(\mathbf{E}_{\text{comb}}[:, \ell]) \setminus \mathcal{I}_{\text{er}} \subseteq \mathcal{E}_{\text{true}}`$ ($`\lvert\mathcal{E}_{\text{true}}\rvert = e_{\text{true}}`$). Assume:*
- *(H1) An exact scalar bounded-distance decoder (Theorem 5.1) solves any single scalar syndrome column whose surviving unknown-corruption support has size ≤ <i>e</i><sub>max</sub> := ⌊(<i>R</i> − <i>s</i>)/2⌋.*
- *(H2) Given any candidate support $`\hat{\mathcal{E}} \subseteq [0, N) \setminus \mathcal{I}_{\text{er}}`$ with $`\lvert\hat{\mathcal{E}}\rvert \le e_{\max}`$, the repair stage computes the exact candidate error vector $`\hat{\mathbf{E}}`$ supported on $`\hat{\mathcal{E}} \cup \mathcal{I}_{\text{er}}`$ and verifies the full-stripe residual $`\mathrm{Res} := G_{\text{sys}} \hat{\mathbf{E}}_D \oplus \hat{\mathbf{E}}_P \oplus \mathrm{Syn}`$ across all <i>R</i> rows and all <i>S</i> bytes.*

*Then, **for every choice of projection weights**, whenever 2 <i>e</i><sub>true</sub> + <i>s</i> ≤ <i>R</i>:*
1. **Zero Silent Miscorrection:** *If Res ≡ 0 across all <i>R</i> rows and <i>S</i> bytes, then $`\hat{\mathbf{E}} \equiv \mathbf{E}_{\text{comb}}`$ bit-for-bit across all <i>S</i> bytes (restoring both unknown corruptions and known erasures identically).*
2. **Guaranteed Deterministic Convergence:** *Solving the initial projected columns produces $`\hat{\mathcal{E}}_0 \subseteq \mathcal{E}_{\text{true}}`$. Whenever Res ≢ 0 (for example, because a seed-aware adversary placed corruptions in the exact nullspace of all <i>P</i><sub>0</sub> projections), extracting the exact single-lane column Syn[:, <i>ℓ</i><sup>∗</sup>] at the deterministic minimum failing lane $`\ell^* = \min\{\ell : \exists r,\; \mathrm{Res}[r, \ell] \neq 0\}`$ recovers $`\mathcal{E}_{\text{unk}}(\ell^*) \subseteq \mathcal{E}_{\text{true}}`$ containing at least one new index $`i^* \in \mathcal{E}_{\text{true}} \setminus \hat{\mathcal{E}}`$. Unioning it preserves $`\hat{\mathcal{E}} \subseteq \mathcal{E}_{\text{true}}`$ and strictly increases $`\lvert\hat{\mathcal{E}}\rvert`$, converging to Res ≡ 0 in at most $`e_{\text{true}} - \lvert\hat{\mathcal{E}}_0\rvert`$ fallback iterations.*

*Proof.*
1. For each symbol lane <i>ℓ</i>, Res[:, <i>ℓ</i>] = 0 means $`\mathbf{E}_{\text{comb}}[:, \ell] \oplus \hat{\mathbf{E}}[:, \ell]`$ lies in ker <i>H</i> (a valid codeword) with support contained in $`\mathcal{E}_{\text{true}} \cup \hat{\mathcal{E}} \cup \mathcal{I}_{\text{er}}`$, whose cardinality is at most <i>e</i><sub>true</sub> + <i>e</i><sub>max</sub> + <i>s</i> ≤ <i>R</i> &lt; <i>d</i><sub>min</sub> = <i>R</i> + 1. Because the only codeword of weight ≤ <i>R</i> is zero, $`\hat{\mathbf{E}}[:, \ell] = \mathbf{E}_{\text{comb}}[:, \ell]`$ on every lane <i>ℓ</i>.
2. Because every linear combination of lanes (including $`y^{(p)}`$ and exact lane Syn[:, <i>ℓ</i><sup>∗</sup>]) has projected error support inside $`\mathcal{E}_{\text{true}}`$ (size ≤ <i>e</i><sub>max</sub>), (H1) guarantees exact recovery of that column's surviving unknown-corruption support—a subset of $`\mathcal{E}_{\text{true}}`$. Hence $`\hat{\mathcal{E}} \subseteq \mathcal{E}_{\text{true}}`$ holds inductively. If Res[:, <i>ℓ</i><sup>∗</sup>] ≠ 0, then $`\mathcal{E}_{\text{unk}}(\ell^*)`$ cannot lie inside $`\hat{\mathcal{E}}`$ (otherwise the true lane error would be supported on $`\hat{\mathcal{E}} \cup \mathcal{I}_{\text{er}}`$, so exact support solve (H2) would recover it with Res[:, <i>ℓ</i><sup>∗</sup>] = 0). Thus $`\mathcal{E}_{\text{unk}}(\ell^*)`$ contributes at least one new element of $`\mathcal{E}_{\text{true}} \setminus \hat{\mathcal{E}}`$, strictly enlarging $`\lvert\hat{\mathcal{E}}\rvert`$ up to at most <i>e</i><sub>true</sub>. ■

### 6.2 Unified Shifted Forney Key Equation & Adaptive Multi-Tier Solver Cascade

Given a scalar syndrome polynomial $`S(z) = \sum_{t=0}^{R-1} S_t z^t`$ and known erasure set $`\mathcal{I}_{\text{er}}`$ ($`\lvert\mathcal{I}_{\text{er}}\rvert = s`$) on any affine GRS code, Cheetah handles whichever user slot <i>i</i><sub>0</sub> carries evaluation point <i>ξ</i><sub><i>i</i><sub>0</sub></sub> = 0 uniformly with zero special cases via the **shifted Forney key equation** ([Forney, 1965](#ref-forney1965); see also the rational-interpolation view of [Welch &amp; Berlekamp, 1986](#ref-wb1986)).

**1. Unit-Constant Product Tree & Strided <i>y</i> = <i>x</i><sup>2</sup> Polynomial Multiplication:** Define the reciprocal erasure locator:

```math
\Gamma(z) := \prod_{\substack{j \in \mathcal{I}_{\text{er}} \\ \xi_j \neq 0}} (1 \oplus \xi_j z), \qquad A_{\text{er}}(X) := \prod_{j \in \mathcal{I}_{\text{er}}} (X - \xi_j) = X^s \, \Gamma(1 / X).
```

Every intermediate factor in Γ(<i>z</i>) has guaranteed constant term 1, so each product-tree merge strips the leading `1` via (1 + <i>z A</i>(<i>z</i>))(1 + <i>z B</i>(<i>z</i>)) = 1 + <i>z</i>(<i>A</i>(<i>z</i>) ⊕ <i>B</i>(<i>z</i>)) ⊕ <i>z</i><sup>2</sup> <i>A</i>(<i>z</i>) <i>B</i>(<i>z</i>) in <i>O</i>(<i>s</i> log<sup>2</sup> <i>s</i>) operations. When an FFT polynomial product of total length <i>L</i><sub>prod</sub> exceeds single-transform capacity <i>C</i><sub>fft</sub> (<i>C</i><sub>fft</sub> &lt; <i>L</i><sub>prod</sub> ≤ 2 · <i>C</i><sub>fft</sub>), splitting operands into even and odd coefficients <i>a</i>(<i>x</i>) = <i>a</i><sub>0</sub>(<i>x</i><sup>2</sup>) + <i>x a</i><sub>1</sub>(<i>x</i><sup>2</sup>), <i>b</i>(<i>x</i>) = <i>b</i><sub>0</sub>(<i>x</i><sup>2</sup>) + <i>x b</i><sub>1</sub>(<i>x</i><sup>2</sup>) (setting <i>y</i> = <i>x</i><sup>2</sup>, [Chen et al., 2026](#ref-chen2026)) evaluates <i>c</i><sub>even</sub>(<i>y</i>) = <i>a</i><sub>0</sub> <i>b</i><sub>0</sub> ⊕ <i>y</i> · <i>a</i><sub>1</sub> <i>b</i><sub>1</sub> and <i>c</i><sub>odd</sub>(<i>y</i>) = <i>a</i><sub>0</sub> <i>b</i><sub>1</sub> ⊕ <i>a</i><sub>1</sub> <i>b</i><sub>0</sub> (deg<sub><i>y</i></sub> &lt; <i>C</i><sub>fft</sub>) using **4 forward + 2 inverse** size-<i>C</i><sub>fft</sub> LCH transforms rather than 10 in 2 × 2 chunk-pair blocking.

**2. Shifted Modified Syndrome $`\tilde{S}(z)`$ (Exact Zero-Point Unification):** Write the full scalar syndrome series $`S_t = \sum_{j \in \mathcal{I}_{\text{er}}} v_j E_j \xi_j^t \oplus \sum_{i \in E} v_i \Delta_i \xi_i^t`$ (with <i>E</i> the column's unknown error support and 0<sup>0</sup> = 1). Form $`\Xi(z) := \Gamma(z) S(z) \bmod z^R`$, and extract the shifted modified syndrome by dropping **exactly the lowest <i>s</i> coefficients**:

```math
\tilde{S}(z) := \sum_{t=0}^{R' - 1} \Xi_{s + t} \, z^t, \qquad R' := R - s.
```

Writing $`\Gamma(z) = \sum_{r=0}^{d_{\Gamma}} \gamma_r z^r`$ (where <i>d</i><sub>Γ</sub> = <i>s</i> if $`i_0 \notin \mathcal{I}_{\text{er}}`$ and <i>d</i><sub>Γ</sub> = <i>s</i> − 1 if $`i_0 \in \mathcal{I}_{\text{er}}`$), every coefficient <i>s</i> + <i>t</i> (<i>t</i> ≥ 0) of Γ(<i>z</i>) <i>S</i>(<i>z</i>) evaluates directly to:

```math
\tilde{S}_t = \Xi_{s+t} = \sum_{j \in \mathcal{I}_{\text{er}}} v_j E_j \underbrace{\left(\sum_{r=0}^{d_\Gamma} \gamma_r \xi_j^{s + t - r}\right)}_{= \, A_{\text{er}}(\xi_j)\,\xi_j^t \, = \, 0} \;\oplus\; \sum_{i \in E} v_i \Delta_i \, A_{\text{er}}(\xi_i) \, \xi_i^t = \sum_{i \in E} v_i \Delta_i \, A_{\text{er}}(\xi_i) \, \xi_i^t \qquad (0^0 = 1).
```

This single identity explains **both** zero-point cases automatically:
- **Zero point erased ($`i_0 \in \mathcal{I}_{\text{er}}`$, <i>ξ</i><sub><i>i</i><sub>0</sub></sub> = 0):** Even though deg Γ = <i>s</i> − 1, dropping <i>s</i> terms annihilates the <i>t</i> = 0 erasure impulse of <i>ξ</i><sub><i>i</i><sub>0</sub></sub> = 0 (since <i>s</i> + <i>t</i> − <i>r</i> ≥ 1 for all <i>r</i> ≤ <i>s</i> − 1, so 0<sup><i>s</i>+<i>t</i>−<i>r</i></sup> = 0), and <i>A</i><sub>er</sub>(<i>ξ</i><sub><i>i</i></sub>) = <i>ξ</i><sub><i>i</i></sub> ∏<sub><i>j</i> ≠ <i>i</i><sub>0</sub></sub>(<i>ξ</i><sub><i>i</i></sub> − <i>ξ</i><sub><i>j</i></sub>) ≠ 0 on every surviving <i>ξ</i><sub><i>i</i></sub> ≠ 0.
- **Zero point corrupted ($`i_0 \in E`$, $`i_0 \notin \mathcal{I}_{\text{er}}`$):** Here <i>A</i><sub>er</sub>(0) = ∏<sub><i>j</i></sub> <i>ξ</i><sub><i>j</i></sub> ≠ 0, so the unknown error at <i>ξ</i><sub><i>i</i><sub>0</sub></sub> = 0 leaves a pure impulse <i>v</i><sub><i>i</i><sub>0</sub></sub> Δ<sub><i>i</i><sub>0</sub></sub> <i>A</i><sub>er</sub>(0) at <i>t</i> = 0 (and 0 for <i>t</i> ≥ 1).

Letting $`\sigma(z) := \prod_{i \in E,\, \xi_i \neq 0}(1 \oplus \xi_i z)`$ (normalized with **<i>σ</i>(0) = 1**), for any **in-radius** scalar error pattern ($`\lvert E \rvert \le e_{\max} = \lfloor R' / 2 \rfloor`$), the minimal linear-feedback recurrence (<i>L</i>, <i>σ</i>) solving the key equation

```math
\sigma(z) \, \tilde{S}(z) \equiv \Omega(z) \pmod{z^{R'}}, \qquad L := \max(\deg \sigma,\; \deg \Omega + 1) \le e_{\max} = \lfloor R' / 2 \rfloor
```

(with the trivial case $`\tilde{S} \equiv 0`$ solved by <i>L</i> = 0, <i>σ</i> = 1; outside radius, minimal recurrence length can exceed <i>e</i><sub>max</sub>—e.g., at <i>R</i>′ = 2, $`\tilde{S} = (0, 1)`$ has minimal <i>L</i> = 2 &gt; 1 and is rejected) maps directly to the **monic forward error locator**:

```math
\Lambda(X) := X^L \, \sigma(1 / X).
```

Whenever the zero point <i>i</i><sub>0</sub> lies in <i>E</i>, the <i>t</i> = 0 impulse bumps <i>L</i> = deg <i>σ</i> + 1, so <i>X</i><sup><i>L</i></sup> <i>σ</i>(1/<i>X</i>) automatically carries <i>X</i> = 0 as a simple root!

**3. Multi-Tier Key-Equation Solver Cascade:** Whenever <i>e</i><sub>max</sub> &gt; 0 (at <i>e</i><sub>max</sub> = 0, i.e., <i>s</i> ≥ <i>R</i> − 1, key-equation solving is skipped completely):

**Tier 0 (<i>R</i> = 1, 2):** RAID-5 (<i>R</i> = 1) has <i>e</i><sub>max</sub> = 0; RAID-6 (<i>R</i> = 2, <i>s</i> = 0) recovers a single corrupted data shard in <i>O</i>(1) via discrete-log ratio <i>d</i> = log<sub>`0x03`</sub>(Syn[1] / Syn[0]) when **both** Syn[0] and Syn[1] are nonzero (while a lone nonzero component Syn[0] ≠ 0, Syn[1] = 0 or Syn[0] = 0, Syn[1] ≠ 0 immediately identifies the corresponding parity shard); 16-bit Normalized Cauchy (<i>R</i> = 2, <i>s</i> = 0) recovers <i>d</i> in <i>O</i>(1) by Möbius inversion of <i>C</i>′<sub>1, <i>d</i></sub> / <i>C</i>′<sub>0, <i>d</i></sub> (or directly identifies a parity-only error when one row is zero).

<a id="algo-06"></a>
**Tier 0.5 (Scaled-Cauchy Single-Error Ratio Inversion, <i>e</i> = 1, <i>s</i> = 0, <i>R</i> ≥ 3):**

**Proposition 6.1 (Unified Scaled-Cauchy Single-Error Syndrome Ratio Inversion).** *Every non-RAID-6 systematic Cheetah family with $`R \ge 3`$—Normalized Cauchy and all HighRate/LowRate Zero-Spillover and Spillover LCH families across $`\mathbb{F}_{2^8}, \mathbb{F}_{2^{16}}, \mathbb{F}_{2^{32}}`$—admits the unified scaled-Cauchy generator factorization (Section 5.3):*

```math
G_{r, j} = \frac{R(r)\, C(j)}{y_r \oplus x_j} \qquad (0 \le r \lt R,\; 0 \le j \lt K),
```

*where $`y_r = \xi_{K+r}`$ and $`x_j = \xi_j`$ are pairwise-distinct evaluation points, $`C(j) \neq 0`$ depends solely on data column $`j`$, and $`R(r) \neq 0`$ depends solely on parity row $`r`$ ($`R(r) = y_r / y_0`$ for Normalized Cauchy; $`R(r) = 1`$ for Zero-Spillover HighRate LCH; $`R(r) = s_t(\omega_{\text{blk}(r)\cdot T})`$ for Zero-Spillover LowRate LCH; $`R(r) = Q_d(y_r)`$ for HighRate Spillover LCH; $`R(r) = 1 / Q'_d(y_r)`$ for LowRate Spillover Block-0 parities; and $`R(r) = s_t(y_r) / Q_d(y_r)`$ for LowRate Spillover bulk parities). Suppose an intact-erasure stripe ($`s = 0`$, $`R \ge 3`$) suffers a single unknown shard corruption of magnitude $`\Delta \neq 0`$ at slot $`p^* \in [0, K + R)`$:*
1. **Parity Corruption ($`p^* = K + r^*`$):** *First test whether $`\mathrm{Syn}[0] \equiv 0`$ and $`\mathrm{Syn}[1] \equiv 0`$ across the full tile; if so, the first nonzero parity row $`r^* \ge 2`$ gives the candidate parity slot $`K + r^*`$. Otherwise let $`\ell^*`$ be the first symbol lane where either $`\mathrm{Syn}[0]`$ or $`\mathrm{Syn}[1]`$ is nonzero; if exactly one of $`\mathrm{Syn}[0, \ell^*], \mathrm{Syn}[1, \ell^*]`$ is nonzero, that row ($`r^* \in \{0, 1\}`$) is the unique single-error parity candidate.*
2. **Data Corruption ($`p^* = j^* \lt K`$):** *At that witness lane $`\ell^*`$, both $`S_0 := \mathrm{Syn}[0, \ell^*] = G_{0, j^*} \Delta`$ and $`S_1 := \mathrm{Syn}[1, \ell^*] = G_{1, j^*} \Delta`$ are nonzero. Dividing $`S_1 / S_0`$ by $`R(1) / R(0)`$ cancels both the unknown error magnitude $`\Delta`$ and column factor $`C(j^*)`$, giving the Möbius ratio*

```math
\rho := \frac{S_1 \, R(0)}{S_0 \, R(1)} = \frac{y_0 \oplus x_{j^*}}{y_1 \oplus x_{j^*}} \neq 1 \quad \Longrightarrow \quad x_{j^*} = \frac{y_0 \oplus \rho \, y_1}{1 \oplus \rho},
```

   *which uniquely determines $`x_{j^*}`$ (and hence data slot $`j^*`$) in $`O(1)`$ field operations—completely bypassing linear projection, GRS syndrome extraction, key-equation solving, and root finding.*
3. **Deterministic Full-$`R`$-Row Certification (Zero False Acceptance Within Radius):** *Before modifying any shard byte, every lane across **all** $`R`$ syndrome rows is checked deterministically against exact rank-1 consistency: $`\mathrm{Syn}[r] \equiv (G_{r, j^*} / G_{0, j^*})\, \mathrm{Syn}[0]`$ for every $`r \in [1, R)`$ (data candidate $`j^*`$, recovering error vector $`\hat{\Delta} = G_{0, j^*}^{-1} \mathrm{Syn}[0]`$) or $`\mathrm{Syn}[r] \equiv 0`$ for every $`r \neq r^*`$ (parity candidate $`K + r^*`$, recovering $`\hat{\Delta} = \mathrm{Syn}[r^*]`$). Because $`d_{\min} = R + 1`$, any single-error candidate differs from any true error pattern of weight $`e_{\text{true}}`$ in at most $`e_{\text{true}} + 1`$ coordinates, so Theorem 5.1 guarantees zero silent miscorrection and clean fallback to the general projection and key-equation cascade for every multi-error pattern with $`2 \le e_{\text{true}} \le R - 1`$ (in particular every in-radius pattern $`2 e_{\text{true}} \le R`$), as well as for any non-Cauchy matrix whose candidate column fails full-$`R`$-row consistency; conversely, as for any bounded-distance decoder, out-of-radius patterns with $`e_{\text{true}} \ge R`$ can collide with a weight-1 syndrome.* ■

<a id="prop-narrow-prefix"></a>
**Tier 0.75 (Narrow-Prefix Multi-Row Discovery via Annihilated Moments &amp; Stacked Hankel Recurrence, <i>e</i> ≤ 4):**

When $`R`$ is large (hundreds or thousands of parity rows) and an in-radius stripe ($`2 e_{\text{true}} + s_D + s_P \le R`$) suffers at most $`h := \min(4, e_{\max})`$ prefix-active unknown shard corruptions alongside $`s_D \le 8`$ known data erasures, full-$`R`$ linear projection and length-$`R`$ GRS syndrome extraction touch all $`R`$ rows of $`\mathrm{Syn}`$ before discovering the error locations. On any unified scaled-Cauchy code (Proposition 6.1), a narrow prefix of $`m := 2 h + s_D \lt R`$ surviving parity rows suffices to discover all $`u \le h`$ prefix-active errors deterministically.

**Proposition 6.2 (Narrow-Prefix Annihilated Moments &amp; Stacked Hankel Recurrence).** *Consider any non-RAID-6 systematic scaled-Cauchy family $`G_{r, j} = R(r)\, C(j) / (y_r \oplus x_j)`$ with $`e_{\max} = \lfloor (R - s_D - s_P) / 2 \rfloor \ge 1`$ ($`2 e_{\max} + s_D + s_P \le R`$), $`s_D \le 8`$, $`h := \min(4, e_{\max})`$, $`m := 2 h + s_D \lt R`$, and at least $`m`$ surviving parity rows. Let $`B = \{B_0, \dots, B_{m-1}\}`$ be the first $`m`$ surviving parity rows with evaluation points $`b_i := y_{B_i}`$, let $`Q(X) := \prod_{i=0}^{m-1} (X \oplus b_i)`$, and define the partial-fraction row weights:*

```math
w_i \;:=\; \frac{1}{R(B_i)\, Q'(b_i)} \qquad (0 \le i \lt m).
```

*For any column vector $`\mathbf{z} = (z_0, \dots, z_{m-1})^\top`$ drawn from a column basis of the $`m`$-row prefix $`\mathrm{Syn}[B_0 \dots B_{m-1}]`$, form the $`m`$ power moments and convolve them with the monic known-data-erasure annihilator $`A(X) := \prod_{d \in \mathcal{I}_{\text{er}, D}} (X \oplus x_d) = \sum_{a=0}^{s_D} A_a X^a`$:*

```math
M_j \;:=\; \bigoplus_{i=0}^{m-1} w_i \, z_i \, b_i^j \quad (0 \le j \lt m), \qquad T_j \;:=\; \bigoplus_{a=0}^{s_D} A_a \, M_{j + a} \quad (0 \le j \lt 2 h).
```

*Then:*
1. **Pure Geometric Power-Sum Form &amp; Erasure Annihilation:** *Every known data erasure $`d \in \mathcal{I}_{\text{er}, D}`$ is annihilated identically in $`T_j`$, leaving strictly the unknown prefix-active error slot set $`\mathcal{E}_{\text{pref}} := \mathcal{E}_D \cup \{K + B_{i^*} : i^* \in \mathcal{E}_{P, B}\}`$ of size $`u := \lvert \mathcal{E}_{\text{pref}} \rvert`$, with pairwise-distinct GRS evaluation points $`\xi_s \in \mathbb{F}`$ ($`\xi_d := x_d`$ for $`d \in \mathcal{E}_D`$ and $`\xi_{K + B_{i^*}} := b_{i^*}`$ for $`i^* \in \mathcal{E}_{P, B}`$), such that $`T_j = \bigoplus_{s \in \mathcal{E}_{\text{pref}}} c_s \, \xi_s^j`$ ($`0 \le j \lt 2 h`$; $`0^0 = 1`$).*
2. **Stacked Hankel Recurrence &amp; Uniqueness ($`u \le h \le 4`$):** *Let $`T^{(0)}, \dots, T^{(\rho - 1)}`$ be all nonzero annihilated moment sequences extracted from a full column basis of the $`m`$-row prefix across the tile. Assume the true prefix-active error count satisfies $`u \le h`$ (with every $`s \in \mathcal{E}_{\text{pref}}`$ nonzero on at least one tile lane):*
   - *When $`\rho = 0`$, we have $`u = 0`$ identically (empty locator $`\Lambda(X) = 1`$: only known data erasures or outside-prefix parity errors are active).*
   - *When $`\rho \ge 1`$ ($`1 \le u \le h`$), the monic forward locator $`\Lambda(X) = X^u \oplus \bigoplus_{j=0}^{u-1} \Lambda_j X^j = \prod_{s \in \mathcal{E}_{\text{pref}}} (X \oplus \xi_s)`$ is the **unique** minimal-degree solution (no degree $`L \lt u`$ solves the system) to the square or overdetermined $`\big(\rho (2 h - u)\big) \times u`$ linear system:*

```math
\bigoplus_{j=0}^{u-1} \Lambda_j \, T_{t + j}^{(c)} \;=\; T_{t + u}^{(c)} \qquad (0 \le c \lt \rho,\;\; 0 \le t \lt 2 h - u),
```

   *whose $`u`$ roots are extracted directly in closed form by the degree-$`1 \dots 4`$ solvers of Section 6.3 and filtered to map to $`u`$ distinct surviving shard slots disjoint from $`\mathcal{I}_{\text{er}}`$ (with $`\Lambda = 1`$ when $`\rho = 0`$; note that an out-of-radius pattern with $`u \gt h`$ can lie in the kernel of the $`m`$-row prefix and yield $`\rho = 0`$ or a spurious low-degree locator, which is caught by Step 3 whenever the total error weight stays within $`e_{\text{true}} \le e_{\max}`$).*
3. **Deterministic Full-$`R`$ Verification &amp; Outside-Prefix Parity Capture:** *Solving the $`m_D \times m_D`$ submatrix on clean prefix rows ($`m_D := s_D + \lvert \mathcal{E}_D \rvert \le 12`$; with $`\hat{E}_D \equiv 0`$ when $`m_D = 0`$) recovers candidate data masks $`\hat{E}_D`$. Requiring exact zero residual on every remaining clean prefix row $`r \le B_{m-1}`$ and recording any mismatching surviving outside-prefix parity rows ($`r \gt B_{m-1}`$) up to the remaining error budget deterministically certifies every surviving row across all $`R`$ parity rows; if the prefix rank exceeds $`h + s_D`$, no valid distinct-root locator in $`u \in [0, h]`$ passes filtering, or total discovered errors exceed $`e_{\max}`$, decoding falls back cleanly to general projection and key-equation solving—preserving Theorem 5.1 zero silent miscorrection under $`2 e_{\max} + s_D + s_P \le R`$.*

*Proof.* For any data shard $`d \in [0, K)`$, its evaluation point $`x_d`$ is distinct from $`\{b_0, \dots, b_{m-1}\}`$. Consider the rational function $`Z^j / \big(Q(Z)(Z \oplus x_d)\big)`$ for $`0 \le j \lt m`$: because $`j \le m - 1 \lt \deg\big(Q(Z)(Z \oplus x_d)\big) - 1 = m`$, the sum of its residues over $`\mathbb{F}`$ vanishes, yielding the characteristic-2 partial-fraction identity:

```math
\sum_{i=0}^{m-1} \frac{b_i^j}{Q'(b_i)(b_i \oplus x_d)} \;=\; \frac{x_d^j}{Q(x_d)} \qquad (0 \le j \lt m).
```

Multiplying row $`i`$ of $`z_i = \big(\bigoplus_{d} \frac{R(B_i) C(d)}{b_i \oplus x_d} E_D[d]\big) \oplus E_P[B_i]`$ by $`w_i b_i^j`$ cancels $`R(B_i)`$ and gives $`M_j = \bigoplus_{d} \frac{C(d) E_D[d]}{Q(x_d)} x_d^j \oplus \bigoplus_{i^*} w_{i^*} E_P[B_{i^*}] b_{i^*}^j`$. Convolving with $`A(X)`$ multiplies each term at point $`\xi_s`$ by $`A(\xi_s)`$, which vanishes identically for every $`d \in \mathcal{I}_{\text{er}, D}`$ and is nonzero on every unknown slot $`s \in \mathcal{E}_{\text{pref}}`$, proving Part 1. For Part 2, every $`s \in \mathcal{E}_{\text{pref}}`$ satisfies $`\Lambda(\xi_s) = 0 \implies \xi_s^{t+u} = \bigoplus_{j=0}^{u-1} \Lambda_j \xi_s^{t+j}`$, so linearly combining with amplitudes $`c_s^{(c)}`$ confirms existence of the degree-$`u`$ recurrence. For uniqueness and minimal degree when $`u \le h`$, note that for any candidate degree $`L \in [1, u]`$ and basis column $`c`$, the $`(2 h - L) \times L`$ Hankel block factors as $`H_L^{(c)} = V_{2h - L}\, \mathrm{diag}\!\big(c_s^{(c)}\big)\, V_L^\top`$ where $`V_k := [\xi_s^j]_{0 \le j \lt k,\, s \in \mathcal{E}_{\text{pref}}}`$. Because $`u \le h`$ implies $`2 h - L \ge u`$, $`V_{2h - L}`$ has full column rank $`u`$, and because the column basis spans all tile lanes (so every active slot $`s \in \mathcal{E}_{\text{pref}}`$ has $`c_s^{(c)} \neq 0`$ in at least one column $`c`$, while $`s_D + u \le s_D + h \lt m`$ guarantees distinct active columns on the $`m`$-row prefix are linearly independent), the stacked Hankel system has full column rank $`u`$ at $`L = u`$ (giving unique $`\Lambda(X)`$), is inconsistent for every $`L \lt u`$ (since a nonzero degree-$`L`$ polynomial vanishes on at most $`L \lt u`$ points), and yields $`\rho = 0`$ if and only if $`u = 0`$. Finally, Part 3 checks every surviving parity row across all $`R`$ rows against $`\hat{E}_D`$, so any accepted solution is a valid codeword within distance $`\le e_{\max}`$ of the received stripe, inheriting Theorem 5.1 uniqueness identically. ■

*(See [code_details.md §5.3](code_details.md#53-projection-deterministic-atomic-min-lane-sync--solver-thresholds) for the packet-0-first streaming RCEF column-basis builder and narrow-prefix budgets.)*

**Tier 1 (Closed-Form <i>e</i> ≤ 2, <i>R</i>′ ≥ 2):**
- *<i>e</i> = 1:* $`\tilde{S}_0 \neq 0, \tilde{S}_{1 \dots R'-1} = 0 \implies \Lambda(X) = X`$; or $`\tilde{S}_0, \tilde{S}_1 \neq 0`$ with $`\tilde{S}_t = (\tilde{S}_1 / \tilde{S}_0) \tilde{S}_{t-1}`$ for all <i>t</i> ∈ [2, <i>R</i>′) ⇒ $`\Lambda(X) = X \oplus (\tilde{S}_1 / \tilde{S}_0)`$.
- *<i>e</i> = 2 (<i>R</i>′ ≥ 4):* Single unified Hankel determinant $`\Delta_2 := \tilde{S}_0 \tilde{S}_2 \oplus \tilde{S}_1^2 \neq 0`$ yields $`\Lambda(X) = X^2 \oplus \Lambda_1 X \oplus \Lambda_2`$ with:

```math
\Lambda_1 = \frac{\tilde{S}_0 \tilde{S}_3 \oplus \tilde{S}_1 \tilde{S}_2}{\Delta_2}, \qquad \Lambda_2 = \frac{\tilde{S}_1 \tilde{S}_3 \oplus \tilde{S}_2^2}{\Delta_2},
```

verified in Θ(<i>R</i>′) across all <i>t</i> ∈ [2, <i>R</i>′)—uniformly covering both a zero-point error (where Λ<sub>2</sub> = 0) and identical-value cancellation $`\tilde{S}_0 = 0`$ (where $`\Delta_2 = \tilde{S}_1^2 \neq 0`$).

**Tier 1.5 (Incremental Adaptive Prefix Berlekamp–Massey + Zero-Padded Overlap-Save Tail Verification):** Runs resumable scalar Berlekamp–Massey ([Berlekamp, 1968](#ref-berlekamp1968); [Massey, 1969](#ref-massey1969)) at geometrically growing prefix checkpoints <i>P</i> &lt; <i>R</i>′. Whenever 0 &lt; 2 <i>L</i> &lt; <i>P</i> and <i>L</i> ≤ ⌊<i>R</i>′/2⌋, verifying $`[z^t]\big(\sigma(z)\tilde{S}(z)\big) \equiv 0`$ on the tail [<i>P</i>, <i>R</i>′) certifies exactness by Massey's LFSR uniqueness theorem in <i>O</i>(deg(<i>σ</i>)(<i>R</i>′ − <i>P</i>)) scalar ops or <i>O</i>(<i>R</i>′ log <i>L</i>) field multiplies (+ <i>O</i>(<i>R</i>′ log <i>L</i> log log <i>L</i>) XORs) via **zero-padded overlap-save additive Cantor FFT**.
- *Why strict zero-padding is required for additive Cantor FFT:* Unlike cyclic multiplicative FFTs (modulo <i>X</i><sup><i>M</i></sup> − 1, where wraparound stays inside [0, lag)), an additive Cantor FFT of length <i>M</i> multiplies modulo $`s_k(X) = X^M \oplus \bigoplus \theta_{k, j} X^{2^j}`$, whose intermediate powers <i>X</i><sup>2<sup><i>j</i></sup></sup> can fold wraparound terms into [lag, <i>L</i><sub>seg</sub>) whenever deg(seg) + deg(<i>σ</i>) ≥ <i>M</i>. Enforcing <i>L</i><sub>seg</sub> = <i>M</i> − deg(<i>σ</i>) guarantees deg(seg) + deg(<i>σ</i>) ≤ <i>M</i> − 1 (zero modular wraparound).

**Tier 1.75 (Adaptive Prefix Half-GCD) & Tier 2 (Iterative Half-GCD):** For medium-to-large error counts, Cheetah probes geometrically growing prefixes <i>P</i> ≤ ⌊<i>R</i>′/3⌋ with Half-GCD + tail check (completing in <i>O</i>(<i>e</i> log<sup>2</sup> <i>e</i> + <i>R</i>′ log <i>e</i>) when <i>e</i> ≪ <i>R</i>′/2), escalating to full iterative Half-GCD ([von zur Gathen & Gerhard, 2013](#ref-vzgg2013), Alg. 11.4) in **<i>O</i>(<i>R</i>′ log<sup>2</sup> <i>R</i>′) field multiplies + <i>O</i>(<i>R</i>′ log<sup>2</sup> <i>R</i>′ log log <i>R</i>′) XORs**. Fast polynomial division uses **characteristic-2 Frobenius Newton-reciprocal doubling**:

```math
g_{2k}(x) = \big(\mathrm{rev}(b) \bmod x^{2k}\big) \cdot g_k(x)^2 \bmod x^{2k}.
```

*1-Line Proof:* Letting <i>h</i> = rev(<i>b</i>), the inductive invariant <i>h g</i><sub><i>k</i></sub> ≡ 1 (mod <i>x</i><sup><i>k</i></sup>) implies (<i>h g</i><sub><i>k</i></sub>)<sup>2</sup> ≡ 1 (mod <i>x</i><sup>2<i>k</i></sup>) by Freshman's Dream, so <i>h</i> · (<i>h g</i><sub><i>k</i></sub><sup>2</sup>) ≡ 1 (mod <i>x</i><sup>2<i>k</i></sup>)—costing only **one** polynomial multiply per doubling step because <i>g</i><sub><i>k</i></sub>(<i>x</i>)<sup>2</sup> = ∑ <i>g</i><sub><i>k</i>, <i>i</i></sub><sup>2</sup> <i>x</i><sup>2<i>i</i></sup> is <i>O</i>(<i>k</i>)! ■

### 6.3 Deterministic Root Finders

Once the monic forward locator Λ(<i>X</i>) of degree <i>L</i> ≤ <i>e</i><sub>max</sub> is found, all <i>L</i> roots are extracted deterministically:

**1. <i>L</i> = 1:** <i>O</i>(1) direct inverse coordinate map (mapping root <i>r</i><sub>1</sub> back to its user slot via the inverse of `cb`<sub>8</sub>).

**2. <i>L</i> = 2:** Solving <i>X</i><sup>2</sup> + <i>b</i><sub>1</sub> <i>X</i> + <i>b</i><sub>0</sub> = 0 over GF(2<sup><i>b</i></sup>):
- Require **<i>b</i><sub>1</sub> ≠ 0** (if <i>b</i><sub>1</sub> = 0, then <i>X</i><sup>2</sup> + <i>b</i><sub>0</sub> = (<i>X</i> + <i>b</i><sub>0</sub><sup>1/2</sup>)<sup>2</sup> has a repeated root and cannot be a square-free error locator, so it is rejected).
- If **<i>b</i><sub>0</sub> = 0**, the two distinct roots are immediately **0 and <i>b</i><sub>1</sub>**.
- Otherwise, substituting <i>X</i> = <i>b</i><sub>1</sub> <i>t</i> reduces to <i>t</i><sup>2</sup> + <i>t</i> = <i>b</i><sub>0</sub> / <i>b</i><sub>1</sub><sup>2</sup> =: <i>τ</i>. In any quadratic Artin–Schreier step GF(2<sup>2<i>k</i></sup>) = GF(2<sup><i>k</i></sup>)[<i>u</i>]/(<i>u</i><sup>2</sup> + <i>u</i> + <i>α</i><sub><i>k</i></sub>), writing <i>t</i> = <i>t</i><sub>0</sub> + <i>t</i><sub>1</sub> <i>u</i> and <i>τ</i> = <i>τ</i><sub>0</sub> + <i>τ</i><sub>1</sub> <i>u</i> decomposes cleanly into two half-width solves:

```math
t_1^2 + t_1 = \tau_1, \qquad t_0^2 + t_0 = \tau_0 \oplus \alpha_k t_1^2 \quad \big(\text{replace } t_1 \leftarrow t_1 \oplus 1 \text{ if } \mathrm{Tr}(\tau_0 \oplus \alpha_k t_1^2) = 1\big).
```

Here $`\mathrm{Tr}_{\mathbb{F}_{2^{2k}}/\mathbb{F}_2}(\tau) = \mathrm{Tr}_{\mathbb{F}_{2^k}/\mathbb{F}_2}(\tau_1) = 0`$ is the exact solvability condition for the **first** equation (<i>t</i><sub>1</sub><sup>2</sup> + <i>t</i><sub>1</sub> = <i>τ</i><sub>1</sub>); once <i>t</i><sub>1</sub> exists, replacing <i>t</i><sub>1</sub> with <i>t</i><sub>1</sub> ⊕ 1 adds <i>α</i><sub><i>k</i></sub> to <i>τ</i><sub>0</sub> ⊕ <i>α</i><sub><i>k</i></sub> <i>t</i><sub>1</sub><sup>2</sup>, flipping its trace by Tr(<i>α</i><sub><i>k</i></sub>) = 1 from `1` to `0` so the **second** equation is always solvable.

**3. <i>L</i> = 3 (Closed-Form Characteristic-2 Cubic, Zero *Casus Irreducibilis*):** Solving $`X^3 + a X^2 + b X + c = 0`$ for three distinct roots in $`\mathbb{F}_{2^n}`$ ($`n \in \{8, 16, 32\}`$):
- *Primitive cube root of unity and exact checked cube root:* Because $`n`$ is even, $`3 \mid (2^n - 1)`$, so $`\mathbb{F}_4 = \{0, 1, \zeta, \zeta^2\} \subseteq \mathbb{F}_{2^8} \subseteq \mathbb{F}_{2^n}`$ with $`\zeta = \mathtt{0xBC}`$ ($`\zeta^2 = \mathtt{0xBD} = \zeta \oplus 1`$, $`\zeta^3 = 1`$), which acts componentwise on base $`\mathbb{F}_{2^8}`$ coordinates regardless of the tower parameters $`(\alpha, \beta)`$. Moreover, the cube-subgroup order $`m_n := (2^n - 1)/3`$ satisfies $`m_n \equiv n / 2 \pmod 3`$, so $`\gcd(3, m_n) = 1`$ for every $`n \in \{8, 16, 32\}`$. Letting $`e_3 := 3^{-1} \bmod m_n`$ ($`e_3 = 57`$ for $`n = 8`$, $`7{,}282`$ for $`n = 16`$, and $`954{,}437{,}177 = \mathtt{0x38E38E39}`$ for $`n = 32`$), every nonzero cube $`U = w^3 \in (\mathbb{F}_{2^n}^*)^3`$ satisfies $`(U^{e_3})^3 = U`$; conversely, checking $`u^3 \stackrel{?}{=} U`$ on $`u := U^{e_3}`$ (evaluated via a 256-byte LUT in $`\mathbb{F}_{2^8}`$, a 4-multiply addition chain in $`\mathbb{F}_{2^{16}}`$, and a 6-multiply addition chain in $`\mathbb{F}_{2^{32}}`$) deterministically accepts if and only if $`U`$ is a cube.
- *Reduction and 3-point DFT:* If $`c = 0`$, require $`b \neq 0`$ and solve $`X^2 + a X + b = 0`$ for two distinct nonzero roots alongside $`0`$. Otherwise depress via $`X = Y \oplus a`$:

```math
Y^3 + p Y + q = 0, \qquad p := a^2 \oplus b, \qquad q := a b \oplus c.
```

  If $`q = 0`$, then $`Y(Y^2 + p) = Y(Y + \sqrt{p})^2`$ has a repeated root in characteristic 2 and is rejected. If $`p = 0`$, extract a checked cube root $`u^3 = q`$ ($`u \neq 0`$) and return $`\{a \oplus u,\; a \oplus \zeta u,\; a \oplus \zeta^2 u\}`$. When $`p \neq 0`$ and $`q \neq 0`$, substituting $`Y = u \oplus v`$ with $`u v = p`$ gives $`u^3 \oplus v^3 = q`$ and $`u^3 v^3 = p^3`$, so $`U_1 = u^3`$ and $`U_2 = v^3`$ solve the quadratic resolvent

```math
U^2 + q U + p^3 = 0.
```

  Extracting a checked cube root $`u^3 = U_1`$ ($`u \neq 0`$) and setting $`v := p / u`$ recovers all three roots via the 3-point DFT $`x_j = a \oplus \zeta^j u \oplus \zeta^{-j} v`$ ($`j \in \{0, 1, 2\}`$, using $`\zeta^2 w = \zeta w \oplus w`$).
- *Why zero casus irreducibilis occurs:* Whenever $`Y^3 + p Y + q`$ splits into three distinct roots $`y_0, y_1, y_2 \in \mathbb{F}_{2^n}`$ (satisfying $`y_0 \oplus y_1 \oplus y_2 = 0`$), the Lagrange resolvents $`u := y_0 \oplus \zeta^2 y_1 \oplus \zeta y_2`$ and $`v := y_0 \oplus \zeta y_1 \oplus \zeta^2 y_2`$ already lie in $`\mathbb{F}_{2^n}`$ because $`\zeta \in \mathbb{F}_{2^n}`$, and directly satisfy $`u v = p`$, $`u^3 \oplus v^3 = q`$, and $`y_j = \zeta^j u \oplus \zeta^{-j} v`$. Hence both $`U_1 = u^3 \in \mathbb{F}_{2^n}`$ and its cube root $`u \in \mathbb{F}_{2^n}`$ always exist inside the base field without extension.

**4. <i>L</i> = 4 (Closed-Form Characteristic-2 Ferrari Quartic):** Solving $`f(X) = X^4 + a X^3 + b X^2 + c X + d = 0`$ for four distinct roots in $`\mathbb{F}_{2^n}`$:
- *Recursive 1-multiply tower square root:* In any quadratic Artin–Schreier step $`\mathbb{F}_{2^{2k}} = \mathbb{F}_{2^k}[w] / (w^2 + w + \alpha_k)`$, squaring $`x = x_0 + x_1 w`$ gives $`y_0 + y_1 w = (x_0^2 \oplus \alpha_k x_1^2) + x_1^2 w`$, so inverting Frobenius costs exactly one half-width multiplication plus two half-width square roots for arbitrary valid $`\alpha_k`$:

```math
x_1 = \sqrt{y_1}, \qquad x_0 = \sqrt{y_0 \oplus \alpha_k y_1}.
```

- *Derivative-root reciprocal depression and Ferrari resolvent:* If $`d = 0`$, require $`c \neq 0`$ and reduce to $`L = 3`$ on $`X^3 + a X^2 + b X + c = 0`$ (rejecting $`0`$ or repeated roots). Otherwise, when $`a \neq 0`$, because $`4 = 0`$ in characteristic 2, a pure translation cannot cancel the cubic term; instead, find the unique root $`h`$ of $`f'(h) = a h^2 \oplus c = 0`$ via $`h_2 := c / a`$, $`h := \sqrt{h_2}`$, giving $`f(h) = h_2^2 \oplus b h_2 \oplus d`$ (since $`a h^3 = c h`$; reject if $`f(h) = 0`$, where $`h`$ is a repeated root). Substituting $`X = h \oplus Z^{-1}`$ eliminates the cubic term identically, yielding the depressed monic quartic

```math
Z^4 + p Z^2 + q Z + r = 0, \qquad (p, q, r) := \begin{cases} \left(\dfrac{b \oplus a h}{f(h)},\; \dfrac{a}{f(h)},\; \dfrac{1}{f(h)}\right) & (a \neq 0), \\ (b, c, d) & (a = 0). \end{cases}
```

  If $`q = 0`$, then $`Z^4 + p Z^2 + r = (Z^2 + \sqrt{p}\, Z + \sqrt{r})^2`$ is a perfect square and is rejected. Otherwise factor $`Z^4 + p Z^2 + q Z + r = (Z^2 + \delta Z + w_0)(Z^2 + \delta Z + w_1)`$: matching coefficients gives the depressed cubic resolvent $`\delta^3 \oplus p \delta \oplus q = 0`$ (which always splits into the three nonzero distinct pairing sums $`z_0 \oplus z_1`$, $`z_0 \oplus z_2`$, $`z_0 \oplus z_3`$ whenever $`Z^4 + p Z^2 + q Z + r`$ splits into four distinct roots in $`\mathbb{F}_{2^n}`$), followed by the three quadratics

```math
W^2 + \frac{q}{\delta} W + r = 0, \qquad Z^2 + \delta Z + w_0 = 0, \qquad Z^2 + \delta Z + w_1 = 0.
```

  When $`a \neq 0`$, all four roots $`x_i = h \oplus z_i^{-1}`$ ($`z_i \neq 0`$) are recovered with a single 4-element Montgomery batch inversion ([Montgomery, 1987](#ref-montgomery1987): 1 field inversion and 9 multiplications).

**5. <i>L</i> ≥ 5:**
- *Small domain ($`N \le 256`$):* Direct Horner Chien search across surviving evaluation points.
- *Medium <i>L</i> on large domains ($`N > 256`$) — Deterministic Coordinate-Bit Subspace-GCD and $`\mathbb{F}_{2^{32}} / \mathbb{F}_{2^{16}}`$ Subfield-GCD:*
  - **Coordinate-Bit Subspace-GCD:** Let $`V_m = \mathrm{span}_{\mathbb{F}_2}(\beta_0, \dots, \beta_{m-1})`$ be the $`m`$-dimensional coordinate domain ($`m = \log_2 N_{\mathrm{par}} \le 24`$ on canonical $`\gamma = 0`$ Cantor LCH domains, or $`m = \lceil \log_2 N \rceil \le 16`$ on binary-basis Direct $`\mathbb{F}_{2^{16}}`$ domains) with coordinate map $`\psi(c) := \bigoplus_{r=0}^{m-1} c_r \beta_r`$ ($`\psi(c) = \omega_c`$ on Cantor domains), and let $`s_0(X) = X`$, $`s_{j+1}(X) = s_j(X)^2 \oplus c_j s_j(X)`$ be its monic additive vanishing-polynomial ladder ($`c_j = 1`$ for Cantor bases; $`c_j = s_j(\beta_j)`$ for binary bases). Computing the reduced ladder $`\rho_j(X) := s_j(X) \bmod \tilde{\Lambda}(X)`$ for $`j = 0, \dots, m`$ immediately tests square-free splitting inside $`V_m`$ ($`\rho_m \equiv 0`$). For any monic factor $`P(X)`$ ($`\deg P \ge 5`$) whose roots share high coordinate bits $`\pi`$ above bit $`j`$, $`\mathbb{F}_2`$-linearity of $`s_j`$ with $`\ker s_j = V_j`$ and $`s_j(\beta_j) = c_j \neq 0`$ implies $`s_j(x) \oplus s_j(\psi(\pi)) = b_j c_j \in \{0, c_j\}`$ where $`b_j \in \{0, 1\}`$ is bit $`j`$ of root $`x`$'s coordinate. Forming $`b(X) := (\rho_j(X) \oplus s_j(\psi(\pi))) \bmod P(X)`$ therefore bisects bit $`j`$ deterministically from $`j = m - 1`$ down to $`0`$: $`b \equiv 0`$ ($`b \equiv c_j`$) sends all roots to bit $`0`$ (bit $`1`$) in $`O(1)`$ time, and otherwise $`A_0 = \gcd(P, b)`$ and $`A_1 = P / A_0`$ split the factor exactly. Any sub-interval disjoint from valid wire coordinates is pruned immediately, every child with $`\deg \le 4`$ terminates via the closed-form degree-1..4 solvers above, and pushing the larger child while descending into the smaller bounds iterative stack depth strictly to $`\lfloor \log_2(L / 5) \rfloor`$ (at most 4 frames for $`L \le 128`$).
  - **$`\mathbb{F}_{2^{32}} / \mathbb{F}_{2^{16}}`$ Subfield-GCD:** Over $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v] / (v^2 + v + \beta)`$, decompose monic $`\tilde{\Lambda}(X) = P_0(X) + v P_1(X)`$ with $`P_0, P_1 \in \mathbb{F}_{2^{16}}[X]`$ (if $`m \le 16`$ and $`P_1 \not\equiv 0`$, reject immediately since every valid coordinate lies in $`\mathbb{F}_{2^{16}}`$). Computing $`G_{16}(X) := \gcd_{\mathbb{F}_{2^{16}}}(P_0, P_1)`$ and exact $`\mathbb{F}_{2^{16}}`$ divisions $`Q_{\mathrm{ext}}(X) := (P_0 / G_{16}) + v (P_1 / G_{16})`$ (using zero $`\mathbb{F}_{2^{32}}`$ multiplications) extracts the maximal $`\mathbb{F}_{2^{16}}[X]`$-rational factor $`G_{16}`$. Under the 24-dimensional coordinate map $`\omega_c = \mathrm{cb}_8(c_0) + \mathrm{cb}_8(c_1) u + \mathrm{cb}_8(c_2) v`$ ($`c = c_0 + 2^8 c_1 + 2^{16} c_2 \in [0, 2^{24})`$), the relative Frobenius automorphism $`\mathrm{Frob}_{16}(x) = x^{2^{16}}`$ fixes $`\mathbb{F}_{2^{16}}`$ and maps $`v \mapsto v \oplus 1`$, so by $`\mathbb{F}_2`$-linearity of $`\mathrm{cb}_8`$ it pairs every coordinate $`c`$ with its exact Frobenius conjugate

```math
\mathrm{Frob}_{16}(\omega_c) = \omega_{c'}, \qquad c' = c \oplus \big(\lfloor c / 2^{16} \rfloor \bmod 2^8\big) \qquad (0 \le c \lt 2^{24}).
```

  Consequently, $`G_{16}`$ is the exact product of all interior roots ($`c \lt 2^{16}`$, fixed by $`\mathrm{Frob}_{16}`$) together with any exterior Frobenius-conjugate pairs $`\{\omega_c, \omega_{c'}\}`$ ($`c \ge 2^{16}`$, whose quadratic factors $`(X \oplus \omega_c)(X \oplus \omega_{c'})`$ lie in $`\mathbb{F}_{2^{16}}[X]`$). For $`\deg G_{16} \ge 5`$ and $`m > 16`$, taking $`G_{\mathrm{int}} := \gcd(G_{16}, s_{16}(X) \bmod G_{16})`$ separates all interior roots (solved purely in $`\mathbb{F}_{2^{16}}`$) from the conjugate-pair quotient $`G_{\mathrm{conj}} := G_{16} / G_{\mathrm{int}}`$ (solved over $`\mathbb{F}_{2^{32}}`$ alongside $`Q_{\mathrm{ext}}`$; for $`\deg G_{16} \le 4`$, trying the closed-form $`\mathbb{F}_{2^{16}}`$ solver first handles pure-interior factors directly and lifts to $`\mathbb{F}_{2^{32}}`$ if an exterior conjugate pair is present).
  - *Fallback — Deterministic Trace-Splitting Cantor–Zassenhaus ([Cantor & Zassenhaus, 1981](#ref-cz1981)):* Retained for non-standard evaluation bases or tight workspace conditions. Because squaring a degree-<i>ℓ</i> polynomial in characteristic 2 takes <i>O</i>(<i>ℓ</i>) operations before modular reduction, testing that Λ splits into distinct linear factors over GF(2<sup><i>b</i></sup>) (i.e., Λ(<i>X</i>) ∣ (<i>X</i><sup>2<sup><i>b</i></sup></sup> + <i>X</i>)) and forming trace polynomials Tr(<i>c X</i>) mod <i>f</i>(<i>X</i>) execute via <i>b</i> modular squarings. After deterministic pseudo-random trials, a **provably terminating basis escape** sweeps <i>c</i> = 2<sup>0</sup>, 2<sup>1</sup>, …, 2<sup><i>b</i>−1</sup>: because the binary trace pairing $`(c, \delta) \mapsto \mathrm{Tr}_{\mathbb{F}_{2^b}/\mathbb{F}_2}(c \delta)`$ is non-degenerate, for any two distinct roots <i>r</i><sub>1</sub> ≠ <i>r</i><sub>2</sub> at least one basis vector <i>c</i> = 2<sup><i>k</i></sup> satisfies Tr(<i>c r</i><sub>1</sub>) ≠ Tr(<i>c r</i><sub>2</sub>), guaranteeing a non-trivial split in ≤ <i>b</i> trials.
- *Large <i>L</i>:* Parallel input-pruned LCH-FFT evaluating Λ(<i>X</i>) across size-$`2^{\lceil \log_2(L + 1) \rceil}`$ cosets of the parent domain in <i>O</i>(<i>N</i><sub>par</sub> log <i>L</i>) field multiplications (+ <i>O</i>(<i>L</i> log <i>L</i> log log <i>L</i>) basis-conversion XORs), taking over above domain-aware cutoffs ($`L > 64`$ for domains $`\le 65{,}536`$, and $`L > 128`$ for $`\mathbb{F}_{2^{32}}`$ domains $`> 65{,}536`$).

**6. Strict Validation:** Every extracted root must map to a distinct surviving user index in $`[0, N) \setminus \mathcal{I}_{\text{er}}`$; otherwise the stripe is rejected as uncorrectable with zero mutation.

### 6.4 Three 2-Phase Syndrome-Domain Repair Paths & High-Rate Zero-Tail Degree Theorem

Let $`\mathcal{U}_D \subseteq [0, K)`$ (size <i>u</i><sub><i>D</i></sub>) index dirty data shards and $`\mathcal{U}_P \subseteq [0, R)`$ (size <i>u</i><sub><i>P</i></sub>) index dirty parity rows, so the combined dirty support is $`\mathcal{U} = \mathcal{U}_D \cup \{K + r : r \in \mathcal{U}_P\} = \hat{\mathcal{E}} \cup \mathcal{I}_{\text{er}}`$ (size **<i>u</i> = <i>u</i><sub><i>D</i></sub> + <i>u</i><sub><i>P</i></sub> ≤ <i>R</i>**) and the clean parity row set is $`\mathcal{V}_P = [0, R) \setminus \mathcal{U}_P`$ (size <i>R</i> − <i>u</i><sub><i>P</i></sub>). Every repair path executes a mutation-free **Verify-Only** check across all <i>S</i> bytes before committing any repair:

**Path A — Direct Submatrix Inverse on Syn (Small <i>u</i><sub><i>D</i></sub> & Direct Codes):** Selects <i>u</i><sub><i>D</i></sub> clean parity rows to invert the <i>u</i><sub><i>D</i></sub> × <i>u</i><sub><i>D</i></sub> submatrix <i>G</i><sub>sub</sub> (using closed-form <i>O</i>(<i>u</i><sub><i>D</i></sub><sup>2</sup>) Cauchy inversion on Normalized Cauchy codes), solves for $`\hat{\mathbf{E}}_D`$, and verifies all remaining <i>R</i> − <i>u</i> clean parity rows (at <i>u</i> = <i>R</i>, zero clean check equations remain and Verify-Only succeeds immediately).

<a id="thm-zero-tail"></a>
**Path B — High-Rate Syndrome-Domain Alg 5 & Zero-Tail Degree Theorem (<i>R</i> ≤ <i>K</i>):** Define the Path B locator matching Theorem 3.2's zero-virtual-padding locator: $`\Lambda_{\text{B}}(X) := \Lambda_{\mathcal{U}}(X) Q_d(X)`$ on Zero-Spillover (degree <i>u</i> + <i>T</i> − <i>R</i>, where $`\Lambda_{\mathcal{U}}(X) = \prod_{i \in \mathcal{U}}(X \oplus \xi_i)`$ and $`Q_d(X) = \prod_{c=R}^{T-1}(X \oplus \omega_c)`$) and $`\Lambda_{\text{B}}(X) := \Lambda_{\mathcal{U}}(X)`$ on Spillover (degree <i>u</i>). Set <i>λ</i><sub>par</sub>[<i>r</i>] := Λ<sub>B</sub>(<i>ω</i><sub><i>r</i></sub>) for <i>r</i> ∈ [0, <i>R</i>) (automatically zero weight on dirty parities $`r \in \mathcal{U}_P`$, while preserving raw Syn[<i>r</i>] for Commit).

**Theorem 6.2 (High-Rate Zero-Tail Degree Theorem).** *For both Zero-Spillover and Spillover HighRate LCH layouts (including corrupted spillover data), form the length-<i>T</i> novel-basis transform $`z := \mathrm{IFFT}_0(\mathrm{Syn}_{\text{sub}} \cdot \lambda_{\text{par}}) \in \mathbb{F}^T`$ whose input equals Syn[<i>r</i>] · <i>λ</i><sub>par</sub>[<i>r</i>] on <i>r</i> ∈ [0, <i>R</i>) (automatically zero on dirty parities $`r \in \mathcal{U}_P`$) and zero on [<i>R</i>, <i>T</i>). Then Syn<sub>sub</sub> is consistent with some error vector supported on $`\mathcal{U}`$ if and only if the top <i>R</i> − <i>u</i> novel-basis coefficients vanish:*

```math
z\big[T - (R - u) \dots T - 1\big] \equiv 0 \iff \mathrm{Res}[r] \equiv 0 \quad \forall r \in \mathcal{V}_P.
```

*Proof.* Fitting <i>u</i><sub><i>D</i></sub> dirty data unknowns against $`\lvert\mathcal{V}_P\rvert = R - u_P`$ clean parity equations leaves (<i>R</i> − <i>u</i><sub><i>P</i></sub>) − <i>u</i><sub><i>D</i></sub> = **<i>R</i> − <i>u</i>** independent linear parity checks (at <i>u</i> = <i>R</i>, the check tail is empty).
- *(⇒, consistency implies zero tail):* Suppose $`\mathrm{Syn}|_{\mathcal{V}_P} = G_{\mathcal{V}_P, \mathcal{U}_D} \mathbf{E}_D`$ for some $`\mathbf{E}_D`$ supported on $`\mathcal{U}_D`$, and let <i>P</i><sub>err</sub>(<i>X</i>) be the systematic codeword polynomial encoding ($`\mathbf{E}_D`$, <i>G</i><sub>sys</sub> $`\mathbf{E}_D`$). Because <i>P</i><sub>err</sub>(<i>ω</i><sub><i>c</i></sub>) = 0 on every clean or shortened bulk coordinate while Λ<sub>B</sub>(<i>ω</i><sub><i>c</i></sub>) = 0 on every dirty bulk coordinate, <i>U</i>(<i>X</i>) := <i>s</i><sub><i>n</i></sub>(<i>X</i>) / <i>s</i><sub><i>t</i></sub>(<i>X</i>) (degree <i>N</i><sub>par</sub> − <i>T</i>) divides <i>P</i><sub>err</sub>(<i>X</i>) Λ<sub>B</sub>(<i>X</i>): write <i>P</i><sub>err</sub>(<i>X</i>) Λ<sub>B</sub>(<i>X</i>) = <i>U</i>(<i>X</i>) <i>Q</i>(<i>X</i>). Counting degrees in both layouts—Zero-Spillover (deg <i>P</i><sub>err</sub> &lt; <i>N</i><sub>par</sub> − <i>T</i>, deg Λ<sub>B</sub> = <i>u</i> + <i>T</i> − <i>R</i>) and Spillover (deg <i>P</i><sub>err</sub> &lt; <i>N</i><sub>par</sub> − <i>R</i>, deg Λ<sub>B</sub> = <i>u</i>)—gives deg <i>Q</i> &lt; <i>T</i> − (<i>R</i> − <i>u</i>). On Block 0 (<i>V</i><sub><i>t</i></sub>), <i>U</i>(<i>ω</i><sub><i>i</i></sub>) ≡ 1, so <i>Q</i>(<i>ω</i><sub><i>i</i></sub>) = <i>P</i><sub>err</sub>(<i>ω</i><sub><i>i</i></sub>) Λ<sub>B</sub>(<i>ω</i><sub><i>i</i></sub>) matches Syn[<i>r</i>] · <i>λ</i><sub>par</sub>[<i>r</i>] on $`\mathcal{V}_P`$ and vanishes on $`\mathcal{U}_P \cup [R, T)`$. Hence <i>z</i>(<i>X</i>) ≡ <i>Q</i>(<i>X</i>) and <i>z</i>[<i>T</i> − (<i>R</i> − <i>u</i>) … <i>T</i> − 1] ≡ 0.
- *(⇐, zero tail implies consistency):* Any polynomial <i>z</i>(<i>X</i>) of degree &lt; <i>T</i> − (<i>R</i> − <i>u</i>) = <i>u</i><sub><i>D</i></sub> + <i>u</i><sub><i>P</i></sub> + (<i>T</i> − <i>R</i>) vanishing at the <i>u</i><sub><i>P</i></sub> + (<i>T</i> − <i>R</i>) distinct points of $`\mathcal{U}_P \cup [R, T)`$ lies in a subspace of exact dimension <i>u</i><sub><i>D</i></sub>. Because <i>λ</i><sub>par</sub>[<i>r</i>] ≠ 0 on every $`r \in \mathcal{V}_P`$, the linear map $`\mathrm{Syn}|_{\mathcal{V}_P} \mapsto z`$ is injective; thus the kernel of the (<i>R</i> − <i>u</i>)-coefficient tail check inside $`\mathbb{F}^{\mathcal{V}_P}`$ has dimension at most <i>u</i><sub><i>D</i></sub>. Because the MDS image $`\mathrm{im}(G_{\mathcal{V}_P, \mathcal{U}_D})`$ lies inside this kernel and has full column rank <i>u</i><sub><i>D</i></sub> ≤ <i>R</i> − <i>u</i><sub><i>P</i></sub>, the two subspaces coincide identically. ■

Verify-Only therefore executes **zero** IFFTs when <i>u</i> = <i>R</i> (empty check tail) and only **one size-<i>T</i> IFFT<sub>0</sub>** per sub-tile when <i>u</i> &lt; <i>R</i> (zero bulk FFT<sub>`blk`</sub> passes), and Commit directly evaluates <i>z</i> on dirty bulk blocks (Theorem 3.2 Step 3) and <i>z</i>′ on dirty Block-0 slots (Theorem 3.2 Step 4). When dirty data shards span multiple bulk blocks and $`1 \le u_D \le \min(T, R - u_P)`$, Commit can alternatively evaluate all dirty data magnitudes (uniformly covering both bulk and Block-0 spillover data shards) via the **transposed spectral $`U^\top`$ Forney product tree** of [Theorem 4.3](#thm-transposed-cauchy) on the evaluation points $`O := \{\omega_r : r \in J\} \subseteq V_{\log_2 q_{\text{obs}}}`$ of the first $`u_D`$ clean parity rows $`J \subseteq [0, R) \setminus \mathcal{U}_P`$ ($`q_{\text{obs}} = 2^{\lceil \log_2(r_{\text{last}} + 1) \rceil} \le T`$, with normalized residuals $`R_{\omega_r} = \mathrm{Syn}[r] / R(r)`$), using 1-column characteristic-2 derivative normalization to eliminate all bulk derivative FFTs—see [code_details.md §5.4](code_details.md#54-repair-path-selection-sub-tiling--slab-lifecycle) for its Path B HighRate implementation.

**Path C — Low-Rate Clean-Block Shortcut & Syndrome-Domain Alg 4 (<i>K</i> &lt; <i>R</i>):**
- *Clean-Block Shortcut:* If any full bulk parity block `blk*` ≥ 1 contains zero dirty parities, <i>c</i> = IFFT<sub>`blk*`</sub>(Syn<sub>`blk*`</sub>) and <i>b</i><sub>0</sub> = FFT<sub>0</sub>(<i>c</i>) interpolate the entire error polynomial from that single clean block in <i>O</i>(<i>K</i> log <i>K</i>), before verifying zero error on clean data, degree/shortening bounds, clean Block-0 spillover parities, and the remaining bulk parity blocks (adding <i>O</i>(<i>R</i> log <i>K</i>) forward-transform verification work) prior to Commit.
- *General Alg 4 Fallback:* Accumulates $`g = \mathrm{deriv}\!\big(\mathrm{IFFT}_0(y_0)\big) \;\oplus\; \bigoplus_{\text{blk} \ge 1} s_t(\omega_{\text{blk}\cdot T})^{-1} \, \mathrm{IFFT}_{\text{blk}}(y_{\text{blk}})`$ (formal derivative strictly on Block 0, matching Theorem 3.2), recovers dirty data masks <i>b</i><sub>0</sub>[<i>d</i>] = FFT<sub>0</sub>(<i>g</i>)[<i>d</i>] / Λ′(<i>ω</i><sub><i>d</i></sub>) (and extrapolates Block-0 spillover slots on LowRate Spillover), verifies clean parities against Syn, and emits dirty parity masks Syn ⊕ <i>P</i><sub>err</sub> during Commit.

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
