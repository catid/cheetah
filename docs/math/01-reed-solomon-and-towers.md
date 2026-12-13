> **Navigation:** [← Chapter Index](../../math_details.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 2 — Additive FFTs & LCH Basis →](02-additive-fft-lch-basis.md)

# Chapter 1: Reed–Solomon Erasure Coding & Artin–Schreier Finite-Field Towers

> [!NOTE]
> **What you'll learn in this chapter (§1–§2):** How polynomial evaluation achieves Maximum Distance Separable (MDS) erasure recovery, why Row-0/Column-0 Normalized Cauchy matrices and `O(e²)` Schechter inversion accelerate small-`K`/`R` regimes, and how Cheetah constructs GF(2¹⁶) and GF(2³²) as iterated Artin–Schreier quadratic towers over GF(2⁸) (`0x11B`) with 1-XOR Frobenius conjugation, 3-multiply Karatsuba, and 7-point Toom-2.5.

---

## 1. Reed–Solomon Erasure Coding from Scratch

### 1.1 The Erasure Coding Problem

Suppose we protect <i>K</i> equal-sized data shards <i>D</i><sub>0</sub>, <i>D</i><sub>1</sub>, …, <i>D</i><sub><i>K</i>−1</sub> (each of length <i>S</i> bytes) against the loss ("erasure") of up to <i>R</i> shards. An (<i>N</i>, <i>K</i>) **erasure code** with <i>N</i> = <i>K</i> + <i>R</i> produces <i>R</i> parity shards <i>P</i><sub>0</sub>, …, <i>P</i><sub><i>R</i>−1</sub> so that **any** <i>K</i> surviving shards out of the <i>N</i> total shards suffice to reconstruct every missing shard bit-for-bit.

A code achieving this optimal storage-versus-fault-tolerance bound (zero redundancy overhead beyond the <i>R</i> tolerated losses) is **Maximum Distance Separable (MDS)**.

Because every 1-byte, 2-byte, or 4-byte symbol lane across the <i>S</i>-byte buffers is encoded independently in lockstep, the problem reduces to mapping a vector of <i>K</i> field symbols $`(d_0, \dots, d_{K-1}) \in \mathbb{F}^K`$ into <i>N</i> codeword symbols $`(c_0, \dots, c_{N-1}) \in \mathbb{F}^N`$ over a finite field <b>F</b>.

### 1.2 Polynomial Evaluation & MDS Recovery

Irving Reed and Gustave Solomon ([Reed & Solomon, 1960](08-references.md#ref-rs1960)) solved this using the polynomial root bound over any finite field <b>F</b> with |<b>F</b>| ≥ <i>N</i>: a nonzero polynomial of degree &lt; <i>K</i> has at most <i>K</i> − 1 roots in <b>F</b>.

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

This normalization removes <i>K</i> + <i>R</i> − 1 multiplications per lane (**−32.5%** on 10 + 4, **−29.7%** on 16 + 4, **−40.0%** on 10 + 3). For its tiled SIMD and hoisted-nibble realization across all 7 ISAs, see [code_details.md §3](../../code_details.md#3-seven-isa-cpu-dispatch-build-isolation--simd-kernels).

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

**Theorem 1.1 (Schechter–Cauchy <i>O</i>(<i>e</i><sup>2</sup>) Inversion &amp; <i>O</i>(<i>e</i> · <i>K</i>) Merged Repair Matrix, [Schechter, 1959](08-references.md#ref-schechter1959)).** *Let $`C'_{r, j} = \frac{x_r (x_0 \oplus y_j)}{x_0 (x_r \oplus y_j)}`$ be the Row-0 &amp; Column-0 Normalized Cauchy matrix on pairwise-distinct, disjoint sets $`\{x_0, \dots, x_{R-1}\}`$ and $`\{y_0, \dots, y_{K-1}\}`$ with $`0 \notin \{x_0, \dots, x_{R-1}\}`$ (and <i>y</i><sub>0</sub> = 0 for canonical column-0 unit normalization). Given <i>e</i> ≤ <i>R</i> erased data indices $`\mathcal{J} = \{j_0, \dots, j_{e-1}\}`$, surviving data indices $`\mathcal{S} = [0, K) \setminus \mathcal{J}`$, and <i>e</i> surviving parity indices $`\mathcal{R} = \{r_0, \dots, r_{e-1}\}`$, define the two degree-e monic nodal polynomials*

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

   *requiring <i>O</i>(<i>e</i><sup>2</sup>) scalar field operations (with [Montgomery, 1987](08-references.md#ref-montgomery1987) batch inversion for denominators) rather than <i>O</i>(<i>e</i><sup>3</sup>) Gaussian elimination.*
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

<a id="sec-2-1"></a>
### 2.1 Base Field GF(2⁸) (`0x11B`)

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

<a id="sec-2-2"></a>
### 2.2 Quadratic Artin–Schreier Tower GF(2¹⁶) = GF(2⁸)[u]/(u² + u + α)

For <i>N</i> &gt; 256 shards, 8-bit symbols no longer provide enough distinct evaluation points (|GF(2⁸)| = 256). Rather than defining GF(2¹⁶) via an unstructured degree-16 irreducible polynomial over GF(2), Cheetah builds GF(2¹⁶) as a **degree-2 Artin–Schreier extension** ([Artin &amp; Schreier, 1927](08-references.md#ref-as1927)) over GF(2⁸):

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

Every general 16-bit constant product thus costs **3 GF(2⁸) multiplies + 3 XORs** (and whenever <i>w</i><sub>1</sub> = 0, i.e., a **subfield scalar** <i>w</i> ∈ GF(2⁸) ∖ {0, 1}, the product decouples into (<i>a</i><sub>0</sub> <i>K</i><sub>0</sub>, <i>a</i><sub>1</sub> <i>K</i><sub>0</sub>)—just **2 GF(2⁸) multiplies and 0 overhead XORs**, i.e., 1.0 multiply per byte!). Because Tr(<i>α</i>) = 1 implies <i>α</i> ∉ {0, 1}, the conditions <i>w</i><sub>1</sub> = 1 and <i>K</i><sub>1</sub> = <i>α</i> <i>w</i><sub>1</sub> = 1 are mutually exclusive, partitioning all 65,536 elements of GF(2¹⁶) into **15 exact sparse-constant classes** (tabulated in [code_details.md §2](../../code_details.md#twiddle-classes)).

<a id="sec-2-3"></a>
### 2.3 Degree-4 Iterated Quadratic Tower GF(2³²) = GF(2¹⁶)[v]/(v² + v + β)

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

*(Because Proposition 2.1 specializes to canonical (<i>α</i>, <i>β</i>) = (<code>0x20</code>, <code>0x2000</code>), implementations guard entry against custom tower parameters before routing multi-output barycentric sums into Toom-2.5; see [code_details.md §3.2 & §3.4](../../code_details.md#32-512-bit-avx-512gfni-native-leaves).)*


---

> **Navigation:** [← Chapter Index](../../math_details.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 2 — Additive FFTs & LCH Basis →](02-additive-fft-lch-basis.md)
