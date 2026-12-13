> **Navigation:** [← Prev: Ch. 4 — 16-Bit Tower-LCH (PhiLCH16)](04-tower-lch-philch16.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 6 — Shard-EC Duals & Syndromes →](06-shard-ec-syndromes.md)

# Chapter 5: Double-Subfield-Collapsed 32-Bit Tower-LCH (`PhiLCH32`) & Transposed Cauchy

> [!NOTE]
> **What you'll learn in this chapter (§4.3–§4.7):** How `PhiLCH32` scales to `N = 16,777,216 = 2²⁴` shards via symmetric `8 + 8 + (n − 16)` double subfield collapse (Theorem 4.2), how quartic GF(2³²) compares against cubic GF(2²⁴) (`16 ∤ 24`, SIMD/subfield-alignment tradeoffs vs. idealized product counts), and how zero-log-table subproduct trees, GF(2¹⁶)-subfield residual factorization, and transposed product-tree inverse Cauchy `U^T` (Theorem 4.3) eliminate bulk derivative FFTs.

---

## 4 (Part II). Quartic Double Subfield Collapse (`PhiLCH32`) & Transposed Cauchy

### 4.3 `PhiLCH32`: Scaling to <i>N</i> = 16,777,216 = 2<sup>24</sup> via Symmetric `8 + 8 + 8` Double Subfield Collapse

For stripes exceeding 65,536 shards (65,536 &lt; <i>N</i> ≤ 16,777,216 = 2<sup>24</sup>), **`PhiLCH32`** lifts the same construction one rung higher in the iterated quadratic tower:

```math
\mathbb{F}_{2^8} \;\subset\; \mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha) \;\subset\; \mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta),
```

with canonical <i>α</i> = `0x20` and <i>β</i> = <i>α u</i> = `0x2000` (satisfying <i>δ</i>(<i>β</i>) = <i>u</i>, [Section 2.3](01-reed-solomon-and-towers.md#sec-2-3)). General GF(2³²) constant multiplication nests two levels of pre-folded 3-mul Karatsuba (3 × 3 = 9 GF(2⁸) multiplies per 4-byte symbol, or 9 / 8 = **1.125** muls/byte/stage in the full radix-2 cost model).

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
- **Montgomery Batch Inversion ([Montgomery, 1987](08-references.md#ref-montgomery1987)):** After evaluating Λ on survivors and Λ′ (via zero-multiply formal derivative) on erasures, any nonempty batch of <i>B</i><sub>inv</sub> ≥ 1 nonzero denominator elements <i>d</i><sub>0</sub>, …, <i>d</i><sub><i>B</i><sub>inv</sub>−1</sub> is inverted in one forward prefix-product pass and one backward pass using **1** recursive quadratic-norm inversion (GF(2³²) → GF(2¹⁶) → GF(2⁸)) per batch plus 3(<i>B</i><sub>inv</sub> − 1) multiplications.

<a id="sec-4-5"></a>
### 4.5 Algebraic Comparison: GF(2³²) Quadratic Tower vs. Cubic GF(2²⁴) (16 ∤ 24)

At first glance, a 24-bit (3-byte) field GF(2²⁴) appears more compact than 32-bit GF(2³²) for covering 2<sup>24</sup> shards. However, the binary finite-field subfield lattice imposes a sharp structural tradeoff:

1. **Subfield Lattice Obstruction (16 ∤ 24):** A binary field GF(2<sup><i>b</i></sup>) contains GF(2<sup><i>k</i></sup>) as a subfield if and only if <i>k</i> ∣ <i>b</i>. Because 16 ∤ 24 (and 8 ∤ 12), **GF(2²⁴) has no intermediate GF(2¹⁶) subfield.** Above GF(2⁸), GF(2²⁴)/GF(2⁸) is an indivisible **degree-3 (cubic)** extension, e.g., GF(2⁸)[<i>w</i>]/(<i>w</i><sup>3</sup> + <i>ζ</i>) (since 3 ∣ (2<sup>8</sup> − 1) = 255 and $`\zeta \in \mathbb{F}_{2^8}^\times \setminus (\mathbb{F}_{2^8}^\times)^3`$).
2. **Full Radix-2 Byte-Lane Multiply Model at <i>n</i> = 24:** While a trace-aligned basis over GF(2²⁴) can collapse the top 8 stages into pure GF(2⁸) via $`\mathrm{Tr}_{\mathbb{F}_{2^{24}}/\mathbb{F}_{2^8}}(x) = x + x^{256} + x^{65536}`$, the absence of GF(2¹⁶) forces **all 16 remaining stages** (`st = 0..15`) to run full cubic GF(2²⁴) arithmetic (3 bytes/symbol, 6 bytes/butterfly pair):
   - **Cubic GF(2²⁴), direct 3 × 3:** 9/6 = 1.50 muls/B/stage ⇒ 8(0.50) + 16(1.50) = **28.0** GF(2⁸) byte-lane products/B.
   - **Cubic GF(2²⁴), 6-mul Karatsuba + 2 <i>ζ</i>-reductions:** 8/6 = 1.333 muls/B/stage ⇒ 8(0.50) + 16(1.333) = **25.33** GF(2⁸) byte-lane products/B.
   - **Cubic GF(2²⁴), 5-point Toom-3 evaluation-interpolation over GF(2⁸):** 5/6 = 0.833 idealized bilinear products/B/stage ⇒ 8(0.50) + 16(0.833) = 17.33 bilinear products/B *before* counting the mandatory non-binary linear evaluation, interpolation, and <i>w</i><sup>3</sup> + <i>ζ</i> reduction maps across all 16 stages (so 16 ∤ 24 rules out an intermediate GF(2¹⁶) subfield, though cubic-field performance remains a model-and-microarchitecture tradeoff rather than an unconditional impossibility).
   - **`PhiLCH32` (GF(2⁸) ⊂ GF(2¹⁶) ⊂ GF(2³²)):** symmetric `8 + 8 + 8` collapse ⇒ 8(0.50) + 8(0.75) + 8(1.125) = **19.0** GF(2⁸) byte-lane products/B in the full radix-2 cost model (before special-twiddle `0`/`1` shortcuts and pruning—including all tower reductions via pre-folded constants, zero evaluation/interpolation overhead, recursive quadratic norm inversion GF(2³²) → GF(2¹⁶) → GF(2⁸), and power-of-two 4-byte symbol alignment; see [code_details.md §2–§4](../../code_details.md#2-wire-formats-planar-working-layouts--precomputed-constant-tables) for SIMD packing, L2 strided staging, and NT egress engineering).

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

*(See [code_details.md §4.3](../../code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates) for the 128 B + 64 B quarter-lane tail layout and portable fallback.)*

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

*(See [code_details.md §4.3](../../code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates) for the bounded-stack `PhiLCH32` product-tree realization with on-the-fly small-subtree recomputation, and [code_details.md §5.4](../../code_details.md#54-repair-path-selection-sub-tiling--slab-lifecycle) for its `Shard-EC` High-Rate Path B realization across all three LCH families.)*


---

> **Navigation:** [← Prev: Ch. 4 — 16-Bit Tower-LCH (PhiLCH16)](04-tower-lch-philch16.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 6 — Shard-EC Duals & Syndromes →](06-shard-ec-syndromes.md)
