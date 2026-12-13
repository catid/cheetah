> **Navigation:** [← Prev: Ch. 1 — RS & Finite-Field Towers](01-reed-solomon-and-towers.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 3 — LCH Layouts & Deferred-Shear Quotient →](03-lch-layouts-and-quotient.md)

# Chapter 2: Additive FFTs, the LCH Novel Basis & Radix-2/4/8 Butterflies

> [!NOTE]
> **What you'll learn in this chapter (§3.1–§3.4):** Why power-of-two multiplicative FFTs cannot exist in binary fields, how nested GF(2)-subspace vanishing polynomials `s_j(x)` and the Lin–Chung–Han (LCH) novel basis restore radix-2/4/8 divide-and-conquer butterflies, when stage-decoupled depth-1 𝔽₄ radix-4 beats Cantor radix-4, and why formal differentiation costs zero multiplications on unit-normalized bases.

---

## 3. Additive FFTs & the Lin–Chung–Han (LCH) Novel Basis

### 3.1 Why Classical Multiplicative FFTs Break in Binary Fields

A classical Cooley–Tukey radix-2 FFT evaluates a polynomial on a multiplicative subgroup of size 2<sup><i>n</i></sup>, requiring 2<sup><i>n</i></sup> to divide the multiplicative group order |GF(2<sup><i>b</i></sup>)<sup>×</sup>|. In any binary field, however, the multiplicative group has **odd** order:

```math
\lvert\mathbb{F}_{2^8}^*\rvert = 2^8 - 1 = 255 = 3 \cdot 5 \cdot 17, \qquad \lvert\mathbb{F}_{2^{16}}^*\rvert = 2^{16} - 1 = 65{,}535 = 3 \cdot 5 \cdot 17 \cdot 257.
```

There is **no** power-of-two multiplicative subgroup of size ≥ 2.

By contrast, the **additive** group (GF(2<sup><i>b</i></sup>), ⊕) is a <i>b</i>-dimensional vector space over GF(2) of size 2<sup><i>b</i></sup>. Every <i>j</i>-dimensional GF(2)-subspace <i>V<sub>j</sub></i> ⊂ GF(2<sup><i>b</i></sup>) has exact power-of-two size |<i>V<sub>j</sub></i>| = 2<sup><i>j</i></sup>. Building divide-and-conquer FFTs over nested additive subspaces <i>V</i><sub>0</sub> ⊂ <i>V</i><sub>1</sub> ⊂ … ⊂ <i>V<sub>b</sub></i> was pioneered by [Cantor (1989)](08-references.md#ref-cantor1989) and [Gao & Mateer (2010)](08-references.md#ref-gm2010), and brought to its modern Reed–Solomon form by [Lin, Chung, & Han (2014)](08-references.md#ref-lch2014) and [Lin, Al-Naffouri, Han, & Chung (2016)](08-references.md#ref-lch2016).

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

**Byte Cantor Chain vs. Unit-Normalized Tower Bases:** A **Cantor basis** ([Cantor, 1989](08-references.md#ref-cantor1989)) fixes <i>e</i><sub>0</sub> = 1 and solves the Artin–Schreier chain:

```math
e_k^2 + e_k = e_{k-1} \qquad (k = 1, \dots, 7).
```

By induction, <i>s<sub>j</sub></i>(<i>x</i>) = <i>s</i><sub><i>j</i>−1</sub>(<i>x</i>)<sup>2</sup> + <i>s</i><sub><i>j</i>−1</sub>(<i>x</i>) and **<i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1** for every stage <i>j</i> ∈ [0, 7]. In GF(2⁸) (`0x11B`), the canonical 8-bit Cantor basis is:

```math
\mathrm{cb}_8 = [\,\mathtt{0x01},\; \mathtt{0xBC},\; \mathtt{0x5C},\; \mathtt{0x0C},\; \mathtt{0xAE},\; \mathtt{0x5A},\; \mathtt{0x0E},\; \mathtt{0x84}\,],
```

with <i>e</i><sub>0</sub> = 1, <i>e</i><sub>1</sub> = <i>ζ</i><sub>4</sub> = `0xBC` ∈ GF(4), span(<i>e</i><sub>0</sub>, …, <i>e</i><sub>6</sub>) = <i>H</i><sub>0</sub>, and Tr(<i>e</i><sub>7</sub>) = Tr(`0x84`) = 1.

> **Important distinction at tower seams:** In Section 4, Cheetah builds its 16-bit and 24-bit evaluation bases by concatenating tower multiples (<i>e<sub>j</sub></i>, <i>u e<sub>j</sub></i>, <i>v e<sub>j</sub></i>). This concatenated basis **breaks the Artin–Schreier chain at the first seam**: <i>v</i><sub>8</sub> = <i>u</i> satisfies <i>v</i><sub>8</sub><sup>2</sup> + <i>v</i><sub>8</sub> = <i>α</i> = `0x20` ≠ `0x84` = <i>v</i><sub>7</sub>. Nevertheless, as proved in Sections 4.1 and 4.3 via the composition identities <i>s</i><sub>8+<i>r</i></sub> = <i>s<sub>r</sub></i> ∘ <i>s</i><sub>8</sub> and <i>s</i><sub>16+<i>r</i></sub> = <i>s<sub>r</sub></i> ∘ <i>s</i><sub>16</sub>, **every stage still satisfies the unit-normalized property <i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1** and adjacent GF(4) pairing!

**The LCH Novel Polynomial Basis ([Lin–Chung–Han, 2014](08-references.md#ref-lch2014)):** Define the normalized subspace polynomials $`\bar{s}_j(x) := s_j(x) / \rho_j`$ (so $`\bar{s}_j(v_j) = 1`$, and <i>s̄<sub>j</sub></i> = <i>s<sub>j</sub></i> whenever <i>ρ<sub>j</sub></i> = 1). For every integer $`k = \sum_{j=0}^{D-1} k_j 2^j \in [0, 2^D)`$, the <i>k</i>-th **novel basis polynomial** is:

```math
\bar{X}_k(x) := \prod_{j : k_j = 1} \bar{s}_j(x), \qquad \deg \bar{X}_k = k.
```

Because $`\{\bar{X}_k\}_{k=0}^{2^D - 1}`$ contains exactly one polynomial of each degree 0, …, 2<sup><i>D</i></sup> − 1, it is a basis for $`\mathbb{F}_{2^b}[x]_{\lt 2^D}`$—and keeping code polynomials directly in the novel basis eliminates basis-conversion preprocessing from erasure encoding and decoding.

<a id="sec-3-3"></a>
### 3.3 LCH Butterflies: Radix-2, Cantor Radix-4, Depth-1 𝔽₄ Radix-4, and Radix-8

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
- On **general non-subfield cosets (<i>μ</i><sub>0</sub> ≠ 0)**, <i>S</i>(<i>μ</i><sub>0</sub>) executes **5 parallel general-field multiplies** (general-coefficient multiplicative depth 1) followed by 1 fixed GF(4) multiply inside DFT<sub>GF(4)</sub>(<i>ζ</i>)—costing **17 GF(2⁸) multiplies** in GF(2¹⁶) versus **12 GF(2⁸) multiplies** (4 tower products) for Standard Cantor Radix-4. Thus it is algebraically advantageous strictly on the <i>μ</i><sub>0</sub> = 0 coset and on pure-subfield stages (see [code_details.md §4](../../code_details.md#4-cache-hierarchy-blocking-nt-egress--algorithmic-fastpath-crossovers)).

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

---

> **Navigation:** [← Prev: Ch. 1 — RS & Finite-Field Towers](01-reed-solomon-and-towers.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 3 — LCH Layouts & Deferred-Shear Quotient →](03-lch-layouts-and-quotient.md)
