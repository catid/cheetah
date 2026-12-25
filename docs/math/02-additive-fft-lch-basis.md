> **Navigation:** [← Prev: Ch. 1b — Cauchy & Tower Proofs](01b-cauchy-and-tower-proofs.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 3 — LCH Layouts & Quotient →](03-lch-layouts-and-quotient.md)

# Chapter 2: Additive FFTs, the LCH Novel Basis & Radix-2/4/8 Butterflies

> [!NOTE]
> **What you'll learn in this chapter (§3.1–§3.4):** Why power-of-two multiplicative FFTs cannot exist in binary fields, how nested $`\mathbb{F}_2`$-subspace vanishing polynomials $`s_j(x)`$ and the Lin–Chung–Han (LCH) novel basis restore radix-2/4/8 divide-and-conquer butterflies (distinguishing 7 twiddle positions from 12 butterfly products in Radix-8), when depth-1 $`\mathbb{F}_4`$ radix-4 beats Cantor radix-4, and why formal differentiation costs zero multiplications on unit-normalized bases.

---

## 3. Additive FFTs & the Lin–Chung–Han (LCH) Novel Basis

### 3.1 Why Classical Multiplicative FFTs Break in Binary Fields

A classical Cooley–Tukey radix-2 FFT evaluates a polynomial on a multiplicative subgroup of size $`2^n`$, requiring $`2^n \mid \lvert\mathbb{F}_{2^b}^*\rvert`$. In any binary field, however, the multiplicative group has **odd** order:

```math
\lvert\mathbb{F}_{2^8}^*\rvert = 2^8 - 1 = 255 = 3 \cdot 5 \cdot 17, \qquad \lvert\mathbb{F}_{2^{16}}^*\rvert = 2^{16} - 1 = 65{,}535 = 3 \cdot 5 \cdot 17 \cdot 257.
```

There is **no** power-of-two multiplicative subgroup of size $`\ge 2`$. By contrast, the **additive** group $`(\mathbb{F}_{2^b}, \oplus)`$ is a $`b`$-dimensional $`\mathbb{F}_2`$-vector space where every $`j`$-dimensional subspace $`V_j \subset \mathbb{F}_{2^b}`$ has exact power-of-two size $`\lvert V_j \rvert = 2^j`$. Building FFTs over nested additive subspaces $`V_0 \subset V_1 \subset \dots \subset V_b`$ was pioneered by [Cantor (1989)](08-references.md#ref-cantor1989) and [Gao & Mateer (2010)](08-references.md#ref-gm2010), and brought to systematic Reed–Solomon coding by [Lin, Chung, & Han (2014)](08-references.md#ref-lch2014) and [Lin, Al-Naffouri, Han, & Chung (2016)](08-references.md#ref-lch2016).

### 3.2 Subspace Vanishing Polynomials, Byte Cantor Chains & the LCH Novel Basis

Fix an ordered $`\mathbb{F}_2`$-independent tuple $`(v_0, \dots, v_{D-1})`$ spanning $`V_D \subseteq \mathbb{F}_{2^b}`$ ($`D = b`$ for $`b \in \{8, 16\}`$; $`D = 24`$ for $`W_{24} \subset \mathbb{F}_{2^{32}}`$) and an affine shift $`\gamma \in \mathbb{F}_{2^b}`$. Define nested subspaces, linear indexing map $`v(\cdot)`$, and evaluation points:

```math
V_0 = \{0\}, \qquad V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1}), \qquad v(i) := \bigoplus_{j=0}^{D-1} i_j v_j, \qquad \omega_i := \gamma \oplus v(i) \quad \big(i = \sum_{j=0}^{D-1} i_j 2^j\big).
```

For any indices $`i, e \in [0, 2^D)`$, the shift cancels in differences: $`\omega_i \oplus \omega_e = v(i \mathbin{\mathrm{xor}} e)`$. Define the **monic subspace vanishing polynomial**:

```math
s_j(x) := \prod_{z \in V_j} (x - z), \qquad \deg s_j = 2^j.
```

Because $`V_j`$ is an $`\mathbb{F}_2`$-subspace, $`s_j`$ is $`\mathbb{F}_2`$-linear ($`s_j(x \oplus y) = s_j(x) \oplus s_j(y)`$) and satisfies the exact quadratic recurrence (formalized in `TowerLchShardEc.subspacePoly_monic_additive_and_deriv` and `subspacePoly_ker_and_prod`):

```math
s_0(x) = x, \qquad \rho_j := s_j(v_j) \neq 0, \qquad s_{j+1}(x) = s_j(x)\big(s_j(x) + \rho_j\big).
```

*Proof:* $`V_{j+1} = V_j \sqcup (v_j \oplus V_j)`$. On $`V_j`$, $`s_j(z) = 0`$; on $`v_j \oplus V_j`$, $`s_j(z) = s_j(v_j) = \rho_j`$. Thus $`s_j(x)(s_j(x) + \rho_j)`$ is monic of degree $`2^{j+1}`$ vanishing on $`V_{j+1}`$, so it equals $`s_{j+1}(x)`$. $`\blacksquare`$

Differentiating $`s_{j+1}(x) = s_j(x)^2 + \rho_j s_j(x)`$ in characteristic $`2`$ kills the square term, giving a **constant** formal derivative:

```math
\kappa_j := s_j'(x) = \prod_{k=0}^{j-1} \rho_k \in \mathbb{F}_{2^b}^* \qquad (\kappa_0 = 1,\;\; \kappa_{j+1} = \rho_j \kappa_j).
```

**Byte Cantor Chain vs. Unit-Normalized Tower Bases:** A **Cantor basis** ([Cantor, 1989](08-references.md#ref-cantor1989); `TowerLchShardEc.cantorChain_unit_normalized_and_independent`) fixes $`e_0 = 1`$ and solves $`e_k^2 + e_k = e_{k-1}`$ ($`k = 1, \dots, 7`$), ensuring $`\rho_j = \kappa_j = 1`$ across all 8 byte stages. In $`\mathbb{F}_{2^8}`$ (`0x11D`), the canonical Cantor basis is:

```math
\mathrm{cb}_8 = [\,\mathtt{0x01},\; \mathtt{0xD7},\; \mathtt{0x4E},\; \mathtt{0x0A},\; \mathtt{0xC5},\; \mathtt{0x48},\; \mathtt{0x09},\; \mathtt{0xFA}\,],
```

with $`e_0 = 1`$, $`e_1 = \zeta_4 = \mathtt{0xD7} \in \mathbb{F}_4`$, $`\mathrm{span}(e_0, \dots, e_6) = H_0`$, and $`\mathrm{Tr}(e_7) = 1`$.

> **Tower-seam distinction:** Concatenating tower multiples $`(e_j, u e_j, v e_j)`$ in §4 breaks the Artin–Schreier chain at $`j = 8`$ ($`v_8^2 + v_8 = \alpha = \mathtt{0x20} \neq \mathtt{0xFA} = v_7`$), yet seam composition $`s_{8+r} = s_r \circ s_8`$ and $`s_{16+r} = s_r \circ s_{16}`$ preserves **$`\rho_j = \kappa_j = 1`$** and adjacent $`\mathbb{F}_4`$ pairing across all 24 stages!

**The LCH Novel Polynomial Basis ([Lin–Chung–Han, 2014](08-references.md#ref-lch2014); `TowerLchShardEc.novelBasisPoly_degree_and_monic`):** Setting $`\bar{s}_j(x) := s_j(x) / \rho_j`$, define for $`k = \sum_{j=0}^{D-1} k_j 2^j \in [0, 2^D)`$:

```math
\bar{X}_k(x) := \prod_{j : k_j = 1} \bar{s}_j(x), \qquad \deg \bar{X}_k = k.
```

Because $`\{\bar{X}_k\}`$ has exactly one polynomial of each degree $`0 \dots 2^D - 1`$, it is a basis of $`\mathbb{F}_{2^b}[x]_{\lt 2^D}`$ requiring no monomial basis conversion during erasure coding.

<a id="sec-3-3"></a>
### 3.3 LCH Butterflies: Radix-2, Cantor Radix-4, Depth-1 $`\mathbb{F}_4`$ Radix-4 & Radix-8

To evaluate $`P(x) = P_{\mathrm{lo}}(x) + \bar{s}_j(x) P_{\mathrm{hi}}(x)`$ ($`\deg P_{\mathrm{lo}}, \deg P_{\mathrm{hi}} \lt 2^j`$) on $`\omega_c \oplus V_{j+1}`$, let $`w := M_j(c) := \bar{s}_j(\omega_c)`$. On $`\omega_c \oplus V_j`$, $`\bar{s}_j(x) = w`$; on $`\omega_c \oplus v_j \oplus V_j`$, $`\bar{s}_j(x) = w \oplus 1`$. This gives the **1-multiply LCH Radix-2 butterfly**:

```text
  Forward Radix-2 (twiddle w = M_j(c)):        Inverse Radix-2 (twiddle w = M_j(c)):

    x ----------(+)-------+--> x'                x' --+----------(+)--> x
                 ^        |                           |           ^
                 | * w    v                           v           | * w
    y ---+------>*-------(+)-> y'                y' --(+)----+--->*
         +---------------+                                   +--------> y

    x' = x ^ (w * y)                             y  = x' ^ y'
    y' = x' ^ y                                  x  = x' ^ (w * y)
```

- **Radix-2:** 1 field multiply + 2 XORs per butterfly ($`w = 0`$: 0 muls, 1 XOR; $`w = 1`$: 0 muls, 1 XOR + swap).
- **Standard Cantor Radix-4:** Fuses two consecutive stages $`(2j+1, 2j)`$ with top twiddle $`w_{\mathrm{hi}} = M_{2j+1}(c)`$ and bottom twiddles $`w_0 = M_{2j}(c)`$, $`w_1 = w_0 \oplus \zeta`$ ($`\zeta = \bar{s}_{2j}(v_{2j+1}) \in \{\mathtt{0xD7}, \mathtt{0xD6}\}`$): **4 field multiplies + 8 XORs** per 4 points (multiplicative depth 2), halving memory passes vs. Radix-2.
- **Stage-Decoupled Depth-1 $`\mathbb{F}_4`$-Endomorphism Radix-4:** Whenever $`\zeta = \bar{s}_{2j}(v_{2j+1}) \in \mathbb{F}_4 \setminus \{0, 1\}`$ and $`\rho_{2j} = \rho_{2j+1} = 1`$, set $`\mu_0 = s_{2j}(\omega_c)`$, $`k_2 = \mu_0^2 + \mu_0`$, and $`k_3 = \mu_0 k_2`$. Grouping quarter-cosets over $`z \in \{0, 1, \zeta, \zeta^2\} = \mathbb{F}_4`$ factors the 4-point transform as:

```math
\mathbf{Y} = \mathrm{DFT}_{\mathbb{F}_4}(\zeta) \cdot S(\mu_0) \cdot \mathbf{a}, \qquad
S(\mu_0) = \begin{pmatrix} 1 & \mu_0 & k_2 & k_3 \\ 0 & 1 & 0 & k_2 \\ 0 & 0 & 1 & \mu_0 \\ 0 & 0 & 0 & 1 \end{pmatrix}, \qquad
\mathrm{DFT}_{\mathbb{F}_4}(\zeta) = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & \zeta & 1 & \zeta \\ 1 & \zeta^2 & 1 & \zeta^2 \end{pmatrix},
```

where $`S(\mu_0)^2 = I_4`$ is an exact involution. At $`\mu_0 = 0`$, $`S(0) = I_4`$, costing **1 fixed $`\mathbb{F}_4`$ multiply + 5 XORs**; on general non-subfield cosets ($`\mu_0 \neq 0`$), $`S(\mu_0)`$ requires 5 general multiplies + 1 $`\mathbb{F}_4`$ multiply (17 byte multiplies in $`\mathbb{F}_{2^{16}}`$ vs. 12 for Cantor Radix-4), so it is selected only at $`\mu_0 = 0`$ or on pure-subfield stages.
- **Fused Radix-8 (Subfield & General-Field):** Fusing **3 consecutive stages** across an 8-point group has **7 distinct twiddle positions** ($`1`$ top-stage twiddle, $`2`$ middle-stage twiddles, $`4`$ bottom-stage twiddles) and executes

```math
4 + 4 + 4 = 12 \text{ field products}, \qquad 24 \text{ field XORs}
```

per 8-point group — reducing memory passes by **3x** compared to Radix-2. In $`\mathbb{F}_{2^{16}}`$ (`PhiLCH16`), before special-twiddle (`0`/`1`) shortcuts, a pure-$`\mathbb{F}_{2^8}`$ subfield Radix-8 group costs at most **$`12 \times 2 = 24`$ byte multiplies**, whereas a general-field $`\mathbb{F}_{2^{16}}`$ Radix-8 group (added for AVX-512+GFNI in §4.2) costs at most **$`12 \times 3 = 36`$ byte multiplies** while preserving the full 3x pass reduction.

### 3.4 Zero-Multiply Formal Derivative in the Novel Basis

Because $`\bar{s}_j'(x) = \delta_j := \kappa_j / \rho_j`$ is constant, the product rule gives $`\bar{X}_k'(x) = \bigoplus_{j : k_j = 1} \delta_j \bar{X}_{k \mathbin{\mathrm{xor}} 2^j}(x)`$. Relabeling $`k' = k \mathbin{\mathrm{xor}} 2^j`$ on $`P(x) = \sum_{k=0}^{2^n - 1} a_k \bar{X}_k(x)`$ yields:

```math
P'(x) = \sum_{k'=0}^{2^n - 1} \left(\bigoplus_{\substack{j : k'_j = 0 \\ k' \mathbin{\mathrm{xor}} 2^j < 2^n}} \delta_j \cdot a_{k' \mathbin{\mathrm{xor}} 2^j}\right) \bar{X}_{k'}(x).
```

Whenever **$`\delta_j = \kappa_j / \rho_j = 1`$** for every active stage $`j \lt n`$ — true for $`\mathrm{cb}_8`$ and both unit-normalized tower bases `PhiLCH16` and `PhiLCH32` — formal differentiation costs **zero multiplications** (pure XOR accumulation).

---

> **Navigation:** [← Prev: Ch. 1b — Cauchy & Tower Proofs](01b-cauchy-and-tower-proofs.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 3 — LCH Layouts & Quotient →](03-lch-layouts-and-quotient.md)
