> **Navigation:** [← Prev: Ch. 3b — LCH Decoding Proofs](03b-lch-decoding-proofs.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 5 — 32-Bit Tower-LCH (PhiLCH32) →](05-tower-lch-philch32.md)

# Chapter 4: Subfield-Collapsed 16-Bit Tower-LCH (`PhiLCH16`)

> [!NOTE]
> **What you'll learn in this chapter (§4.1–§4.2):** Proof of the Subfield-Stage Maximization Theorem (Theorem 4.1) showing the exact biconditional $`s_j(V_n) \subseteq \mathbb{F}_{2^8} \iff n - j \le 8`$, how `PhiLCH16` preserves $`\rho_j = \kappa_j = 1`$ and $`\mathbb{F}_4`$ pairing across the broken Artin–Schreier seam $`j = 7`$, the flat $`-2.0`$ byte-muls/B reduction, and general-field AVX-512+GFNI Radix-8 fusion.

---

## 4. Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`)

Let $`n := \log_2(N_{\mathrm{par}}) \in [9, 16]`$ be the active parent dimension ($`N_{\mathrm{par}} = 2^n`$). In the generic radix-2 arithmetic cost model (counting base-field multiplies per payload byte per stage before special-twiddle `0`/`1` shortcuts and pruning, where each butterfly multiplies one of two 2-byte symbols by a twiddle), monolithic 16-bit LCH pays $`3`$ $`\mathbb{F}_{2^8}`$ multiplies per 4-byte butterfly pair = **$`0.75`$** muls/byte/stage across all $`n`$ stages (or $`1.00`$ without Karatsuba).

Cheetah's **`PhiLCH16`** algorithm exploits the quadratic Artin–Schreier tower $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)`$ to collapse **the theoretical maximum of 8 full stages** into pure $`\mathbb{F}_{2^8}`$ arithmetic.

<a id="thm-subfield"></a>
### 4.1 Subfield-Stage Maximization Theorem (`PhiLCH16`)

**Theorem 4.1 (Subfield-Stage Maximization & Exact Classification).** *Let $`\mathrm{cb}_8 = (e_0, \dots, e_7)`$ be the byte Cantor basis of $`\mathbb{F}_{2^8}`$, and define the ordered $`\mathbb{F}_2`$-basis of $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)`$ (for **any** of the 128 trace-1 elements $`\alpha`$) by:*

```math
v_j := e_j \quad (0 \le j \le 7), \qquad v_{8+j} := u \cdot e_j \quad (0 \le j \le 7).
```

*(Formalized in Lean 4 as `TowerLchShardEc.subspace_stage_collapse_finrank_bound` and `TowerLchShardEc.phiLCH16_seam_and_subfield_collapse`.) Then:*

1. **Rank–Nullity Upper Bound & Exact Biconditional:** On any $`n`$-dimensional active parent $`V_n`$ ($`n \le 16`$) at $`\gamma = 0`$, the $`\mathbb{F}_2`$-linear map $`s_j : V_n \to \mathbb{F}_{2^{16}}`$ has kernel $`\ker(s_j|_{V_n}) = V_j`$ ($`j \le n`$), so $`\dim_{\mathbb{F}_2} \mathrm{im}(s_j|_{V_n}) = n - j`$. For every stage-$`j`$ twiddle to lie inside $`\mathbb{F}_{2^8}`$ (dimension $`8`$), we necessarily need $`n - j \le 8`$, i.e., **at most 8 stages** ($`j \in [n - 8, n - 1]`$) can ever collapse into $`\mathbb{F}_{2^8}`$. On the `PhiLCH16` basis, the exact equivalence holds:

```math
s_j(V_n) \subseteq \mathbb{F}_{2^8} \iff n - j \le 8.
```

2. **$`\phi_8`$-Invariance & Seam Composition ($`\rho_j = \kappa_j = 1`$):** Every subspace $`V_j`$ ($`0 \le j \le 16`$) is $`\phi_8`$-invariant (for $`j \le 8`$, $`V_j \subseteq \mathbb{F}_{2^8}`$ is fixed; for $`j = 8 + r`$, $`\phi_8(u e_k) = u e_k \oplus e_k \in V_{8+r}`$ since $`e_k \in V_8 \subseteq V_{8+r}`$). Hence $`s_j(x) \in \mathbb{F}_{2^8}[x]`$. Since $`V_8 = \mathbb{F}_{2^8}`$,

```math
s_8(x) = \prod_{z \in \mathbb{F}_{2^8}}(x - z) = x^{256} + x = \phi_8(x) \oplus x \implies s_8(a_0 + a_1 u) = a_1 \in \mathbb{F}_{2^8}.
```

For every $`r \in \{0, \dots, 7\}`$, the monic degree-$`2^{8+r}`$ polynomial $`s_r(s_8(x))`$ vanishes on $`V_{8+r} = V_8 + u V_r`$, so **$`s_{8+r} = s_r \circ s_8`$** identically. Evaluating at $`v_{8+r} = u e_r`$ yields $`\rho_{8+r} = s_r(e_r) = 1`$, proving **$`\rho_j = \kappa_j = 1`$** across all 16 stages despite the broken Artin–Schreier chain at $`j = 8`$. Furthermore, for every adjacent stage pair $`j \in \{0, \dots, 14\}`$ (including the tower seam $`j = 7`$), $`s_j(v_{j+1})^2 + s_j(v_{j+1}) = s_{j+1}(v_{j+1}) = 1 \implies s_j(v_{j+1}) \in \{\mathtt{0xD7}, \mathtt{0xD6}\} = \mathbb{F}_4 \setminus \{0, 1\}`$.

3. **Exact Attainment of All 8 Pure-$`\mathbb{F}_{2^8}`$ Stages at $`\gamma = 0`$:** Every $`x = a_0 + a_1 u \in V_n`$ ($`9 \le n \le 16`$) satisfies $`a_1 \in V_{n-8}`$.
   - *Outer band ($`j \in [8, n - 1]`$):* $`s_j(x) = s_{j-8}(a_1) \in \mathbb{F}_{2^8}`$.
   - *Middle band ($`j \in [n - 8, 7]`$):* Since $`s_j \in \mathbb{F}_{2^8}[x]`$ commutes with $`\phi_8`$ and $`V_{n-8} \subseteq V_j`$,

```math
\mathrm{Tr}_{16/8}\!\big(s_j(a_0 + a_1 u)\big) = \phi_8\!\big(s_j(x)\big) \oplus s_j(x) = s_j(a_1) = 0 \implies s_j(x) \in \mathbb{F}_{2^8}.
```

*(Under an affine shift $`\gamma \ne 0`$, stage $`j`$ with unshifted collapse $`s_j(V_n) \subseteq \mathbb{F}_{2^8}`$ remains pure-$`\mathbb{F}_{2^8}`$ if and only if $`s_j(\gamma) \in \mathbb{F}_{2^8}`$.)* $`\blacksquare`$

### 4.2 Stage Breakdown, Cost Model & General-Field Radix-8 Fusion

For every active parent $`N_{\mathrm{par}} = 2^n`$ ($`9 \le n \le 16`$), the two collapsed bands total:

```math
\underbrace{(n - 8)}_{\text{outer } j \in [8, n-1]} \;+\; \underbrace{\big(8 - (n - 8)\big)}_{\text{middle } j \in [n-8, 7]} \;=\; \mathbf{8 \text{ pure-}\mathbb{F}_{2^8}\text{ stages}} \qquad \text{and only } \mathbf{(n - 8)\text{ full }\mathbb{F}_{2^{16}}\text{ stages.}}
```

```mermaid
flowchart LR
    In["GF(2^16) Input (2-byte symbols)"] --> OutS["Outer Stages j = n-1..8 (n-8 stages): Pure GF(2^8), 2x Decoupled (0.50 mul/B)"]
    OutS --> MidS["Middle Stages j = 7..n-8 (16-n stages): Pure GF(2^8), 2x Decoupled (0.50 mul/B)"]
    MidS --> InnS["Inner Stages j = n-9..0 (n-8 stages): Full GF(2^16) 3-Mul Karatsuba (0.75 mul/B)"]
    InnS --> Out["GF(2^16) Output"]
```

- **Generic Radix-2 Cost:** `PhiLCH16` costs $`8(0.50) + (n - 8)(0.75) = \mathbf{0.75 n - 2.0}`$ byte-muls/B versus $`0.75 n`$ for monolithic 3-mul LCH — a flat **$`-2.0`$ byte-muls/B** reduction ($`29.6\%`$ at $`n = 9`$, $`16.7\%`$ at $`n = 16`$) while decoupling both byte planes across all 8 upper stages.
- **General-Field AVX-512+GFNI Radix-8 Fusion:** Previously restricted to pure-$`\mathbb{F}_{2^8}`$ subfield stages ($`\le 24`$ byte products per 8-point group), `PhiLCH16` now fuses 3 consecutive **general-field $`\mathbb{F}_{2^{16}}`$** stages on AVX-512+GFNI across forward, inverse, out-of-place, inverse-XOR accumulation, and direct pointer ingress/egress kernels (`7` twiddle positions, `12` field products = $`\le 36`$ byte products, `24` field XORs, cutting memory passes 3x). The recursive radix selector permits 3-stage fusion whenever Radix-8 is chosen and either all three stages are subfield or the remaining dimension is divisible by $`3`$.

---

> **Navigation:** [← Prev: Ch. 3b — LCH Decoding Proofs](03b-lch-decoding-proofs.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 5 — 32-Bit Tower-LCH (PhiLCH32) →](05-tower-lch-philch32.md)
