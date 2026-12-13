> **Navigation:** [← Prev: Ch. 3 — LCH Layouts & Deferred-Shear Quotient](03-lch-layouts-and-quotient.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 5 — 32-Bit Tower-LCH (PhiLCH32) →](05-tower-lch-philch32.md)

# Chapter 4: Subfield-Collapsed 16-Bit Tower-LCH (`PhiLCH16`)

> [!NOTE]
> **What you'll learn in this chapter (§4.1–§4.2):** Proof of the Subfield-Stage Maximization Theorem (Theorem 4.1) showing that at most 8 stages of a 16-bit LCH transform can ever collapse into 1-byte GF(2⁸) arithmetic by rank–nullity, and how `PhiLCH16` attains all 8 pure-GF(2⁸) stages while preserving `ρ_j = κ_j = 1` across the broken Artin–Schreier tower seam.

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


---

> **Navigation:** [← Prev: Ch. 3 — LCH Layouts & Deferred-Shear Quotient](03-lch-layouts-and-quotient.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 5 — 32-Bit Tower-LCH (PhiLCH32) →](05-tower-lch-philch32.md)
