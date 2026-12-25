> **Navigation:** [← Prev: Ch. 4 — 16-Bit Tower-LCH (PhiLCH16)](04-tower-lch-philch16.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 5b — PhiLCH32 Transposed Cauchy Proof →](05b-philch32-transposed-cauchy-proof.md)

# Chapter 5: Double-Subfield-Collapsed 32-Bit Tower-LCH (`PhiLCH32`) & Transposed Cauchy

> [!NOTE]
> **What you'll learn in this chapter (§4.3–§4.7):** How `PhiLCH32` scales to $`N = 16{,}777{,}216 = 2^{24}`$ via symmetric `8 + 8 + (n - 16)` double subfield collapse (Theorem 4.2, $`W_{24} = s_{16}^{-1}(\mathbb{F}_{2^8})`$), quartic $`\mathbb{F}_{2^{32}}`$ vs. cubic $`\mathbb{F}_{2^{24}}`$ ($`16 \nmid 24`$), zero-log-table subproduct trees, native packed-64B two-level `256 -> 65,536` deferred shear, prepared Sub16, Toom-2.5 & `StackLchDeferred` L1d-stack strip-mining, and transposed product-tree inverse Cauchy $`U^\top`$ (Theorem 4.3).

---

## 4 (Part II). Quartic Double Subfield Collapse (`PhiLCH32`) & Transposed Cauchy

### 4.3 `PhiLCH32`: Scaling to $`N = 16{,}777{,}216 = 2^{24}`$ via Symmetric `8 + 8 + 8` Double Subfield Collapse

For $`65{,}536 \lt N \le 2^{24}`$, **`PhiLCH32`** lifts the Artin–Schreier tower one quadratic rung higher:

```math
\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha) \subset \mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta) \qquad (\alpha = \mathtt{0x20},\; \beta = \alpha u = \mathtt{0x2000}).
```

Nested $`3 \times 3`$ Karatsuba costs $`9`$ $`\mathbb{F}_{2^8}`$ multiplies per 4-byte symbol ($`9/8 = 1.125`$ byte-muls/B/stage in the generic radix-2 cost model). Over the 24-dimensional evaluation subspace $`W_{24} = \{a_0 + a_1 u + a_2 v : a_i \in \mathbb{F}_{2^8}\} = s_{16}^{-1}(\mathbb{F}_{2^8})`$ (note $`s_{16}(uv) = u \notin \mathbb{F}_{2^8}`$), define:

```math
v_j = e_j, \qquad v_{8+j} = e_j u, \qquad v_{16+j} = e_j v \qquad (j = 0, \dots, 7).
```

With $`\delta(\mathtt{0x2000}) = u \oplus 1`$, $`s_8(a_0 + a_1 u + a_2 v) = (a_1 \oplus a_2) + a_2 u \in \mathbb{F}_{2^{16}}`$ and $`s_{16}(a_0 + a_1 u + a_2 v) = a_2 \in \mathbb{F}_{2^8}`$, yielding seam compositions **$`s_{8+r} = s_r \circ s_8`$** and **$`s_{16+r} = s_r \circ s_{16}`$**, unit constants **$`\rho_j = \kappa_j = 1`$** across all 24 stages (zero-multiply formal derivatives even at $`N = 2^{24}`$), and universal adjacent $`\mathbb{F}_4`$ pairing including seams $`j = 7, 15`$.

**Theorem 4.2 (Double Subfield Collapse for Every $`n \in [17, 24]`$ at $`\gamma = 0`$).** *(Formalized in Lean 4 as `TowerLchShardEc.phiLCH32_seam_and_double_subfield_collapse`.) Inside any active parent $`V_n \subseteq W_{24}`$ ($`17 \le n \le 24`$) at $`\gamma = 0`$, the exact collapse equivalences $`s_j(V_n) \subseteq \mathbb{F}_{2^k} \iff n - j \le k`$ hold for both $`k = 8`$ and $`k = 16`$, attaining both rank–nullity upper bounds with equality:*

1. **Top 8 stages ($`j \in [n - 8, n - 1]`$) — Pure $`\mathbb{F}_{2^8}`$:** 4 decoupled 1-byte lanes (**0.50** byte-muls/B/stage).
2. **Middle 8 stages ($`j \in [n - 16, n - 9]`$) — Pure $`\mathbb{F}_{2^{16}}`$:** 2 decoupled 2-byte lanes (**0.75** byte-muls/B/stage).
3. **Bottom $`n - 16 \le 8`$ stages ($`j \in [0, n - 17]`$) — Local $`\mathbb{F}_{2^{32}}`$:** Cache-local ($`\le 256`$-row) 9-mul butterflies (**1.125** byte-muls/B/stage). *(For $`\gamma \ne 0`$, stage $`j`$ preserves collapse iff $`s_j(\gamma)`$ lies in that stage's subfield.)* $`\blacksquare`$

```mermaid
flowchart LR
    In["GF(2^32) Input (4-byte symbols)"] --> S8["Top 8 Stages j = n-1..n-8: Pure GF(2^8), 4x Decoupled (0.50 mul/B)"]
    S8 --> S16["Middle 8 Stages j = n-9..n-16: Pure GF(2^16), 2x Decoupled (0.75 mul/B)"]
    S16 --> S32["Bottom (n-16 <= 8) Stages j = n-17..0: Full GF(2^32) 9-Mul (1.125 mul/B)"]
    S32 --> Out["GF(2^32) Output"]
```

In the generic radix-2 cost model, `PhiLCH32` costs $`8(0.50) + 8(0.75) + (n - 16)(1.125) = \mathbf{1.125 n - 8.0}`$ byte-muls/B — a flat **$`-8.0`$ byte-muls/B** reduction (**19.0** vs. 27.0 at $`2^{24}`$, **$`-29.6\%`$**; **11.125** vs. 19.125 at $`2^{17}`$, **$`-41.8\%`$**).

### 4.4 Zero-Log-Table Subproduct-Tree Locator & $`S = 64`$ B Pad Commutation

- **Subproduct-Tree Locator & Montgomery Batch Inversion:** Avoiding a 16 GiB $`\mathbb{F}_{2^{32}}`$ discrete-log table, `PhiLCH32` builds $`\Lambda(x) = \prod_{e \in \mathcal{E}}(x \oplus \omega_e)`$ in the novel basis via an $`O(E \log^2 E)`$ binary subproduct tree, collapsing aligned $`2^k`$-cosets to $`s_k(x) \oplus s_k(\omega_{\mathrm{base}})`$ and inverting denominators via [Montgomery (1987)](08-references.md#ref-montgomery1987) batch inversion (`1` recursive norm inverse + $`3(B_{\mathrm{inv}} - 1)`$ multiplies).
- **Full-$`T`$ Deferred-Shear Decoding & $`S = 64`$ B Pad Commutation:** HighRate Zero-Spillover encode and decode both apply Proposition 3.1's 256/512/1024-shard deferred shear ($`q \le 128`$; portable pure-byte callbacks use 256-shard groups for $`q \le 128`$). Moreover, for $`S = 64`$ B shards (16 bytes per quarter-plane), let $`J`$ embed each 16-byte plane into a 32-byte plane via zero extension. Because pure-$`\mathbb{F}_{2^8}`$ local stages are byte-independent, $`J`$ commutes with every local transform $`A`$:

```math
J A_{64} = A_{128} J, \qquad J\!\left(\bigoplus_b A_b D_b\right) = \bigoplus_b A_b J(D_b).
```

Under $`S = 64`$, HighRate, $`R = T`$, $`2 \le t \le 7`$, zero spillover, verified pure-$`\mathbb{F}_{2^8}`$ local stages, and unmasked encode, every aligned 256-shard subgroup therefore accumulates natively at 64-byte stride (packing all four 16-byte quarter-lanes inside a single 512-bit ZMM or paired 256-bit YMMs) without intermediate padding.
- **Two-Level `256 -> 65,536` Deferred $`\mathbb{F}_{2^{32}}`$ Shear:** Splitting any 24-bit parent block index into three 8-bit digits $`H_2 \oplus H_1 \oplus L`$ ($`2^{16} \mid H_2`$, $`2^8 \mid H_1 \lt 2^{16}`$, $`L \lt 2^8`$) composes Proposition 3.1 across **both** tower seams:

```math
\bigoplus_{H_2, H_1, L} I_\ell(H_2 \oplus H_1 \oplus L)\, \mathbf{y}
= \bigoplus_{H_2} \mathcal{U}^{(32)}_{H_2}\!\left(\bigoplus_{H_1} \mathcal{U}^{(16)}_{H_1}\!\left(\bigoplus_{L} I_\ell^{(\mathbb{F}_{2^8})}(L)\, \mathbf{y}\right)\right).
```

  Every 256-shard subgroup runs pure-$`\mathbb{F}_{2^8}`$ local butterflies (`0.50` byte-muls/B), applies a decoupled $`\mathbb{F}_{2^{16}}`$ shear $`\mathcal{U}^{(16)}_{H_1}`$ once per 256 shards (`256x` amortized) into a 65,536-shard supergroup accumulator, and applies the full $`\mathbb{F}_{2^{32}}`$ shear $`\mathcal{U}^{(32)}_{H_2}`$ once per 65,536 shards (`65,536x` amortized, cutting full-field shears by **`256x`** over single-level grouping at `+0 B` workspace).

<a id="sec-4-5"></a>
### 4.5 Algebraic Comparison: $`\mathbb{F}_{2^{32}}`$ Quadratic Tower vs. Cubic $`\mathbb{F}_{2^{24}}`$ ($`16 \nmid 24`$)

Because $`\mathbb{F}_{2^k} \subset \mathbb{F}_{2^b} \iff k \mid b`$, **$`16 \nmid 24`$ rules out an intermediate $`\mathbb{F}_{2^{16}}`$ subfield inside $`\mathbb{F}_{2^{24}}`$**. While a trace-aligned basis collapses 8 stages into $`\mathbb{F}_{2^8}`$, all 16 remaining stages execute cubic $`\mathbb{F}_{2^{24}}`$ arithmetic on unaligned 3-byte symbols:
- **Cubic $`\mathbb{F}_{2^{24}}`$ direct $`3 \times 3`$ (9/6 = 1.50/B/stage):** $`8(0.50) + 16(1.50) = \mathbf{28.0}`$ byte-muls/B.
- **Cubic $`\mathbb{F}_{2^{24}}`$ 6-mul Karatsuba + 2 $`\zeta`$-reductions (1.333/B/stage):** $`\mathbf{25.33}`$ byte-muls/B.
- **Cubic $`\mathbb{F}_{2^{24}}`$ 5-point Toom-3 (0.833 idealized bilinear/B/stage):** $`17.33`$ bilinear products/B *before* mandatory evaluation, interpolation, and $`w^3 + \zeta`$ reduction maps on all 16 stages.
- **`PhiLCH32` (`8 + 8 + 8`):** **19.0** byte-muls/B including all tower reductions, recursive quadratic norm inversion, and 4-byte alignment.

<a id="algo-08"></a>
### 4.6 Prepared Sub16 & 7-Point Toom-2.5 Residual Recovery

When a `PhiLCH32` stripe suffers small loss ($`e_D \le 16`$ barycentric, or $`2 \le e_D + e_P \le \min(16, R)`$ dual-Vandermonde), `PreparedRepairPlan` combines two lower-multiply regimes rather than paying 9-mul Karatsuba across the entire stripe:

**Proposition 4.1 (Subfield-Factored Sub16 & Exterior Toom-2.5 Recovery).** *Under unshifted HighRate Zero-Spillover ($`\gamma = 0`$) with $`T \le 32{,}768`$ on the canonical $`W_{24}`$ basis, every surviving bulk shard with parent coordinate $`p = T + j \lt 65{,}536`$ has $`y_r, z_j, s_t(z_j) \in \mathbb{F}_{2^{16}}`$, so its generator entry $`G_{r, j} = s_t(z_j) / (y_r \oplus z_j) \in \mathbb{F}_{2^{16}}`$ acts independently on both 2-byte halves:*

```math
(a_0 + a_1 v) \cdot w = (w a_0) + (w a_1) v \qquad \big(w \in \mathbb{F}_{2^{16}},\; \mathbf{6 \text{ byte-muls/4B}}\big).
```

- **Sub16 (Interior $`p \lt 65{,}536`$, 3-plane packed):** Prepacks $`(K_0, K_1, K_2) = (w_0, \alpha w_1, w_0 \oplus w_1)`$ across 8 destinations per group (**6 byte-muls/4B**, valid on custom towers too; gated on HighRate zero spillover, $`T \le 32{,}768`$, verified subfield membership, $`1 \le e_D \le 16`$, and data-only or $`e_P = 0`$).
- **Toom-2.5 (Exterior tail $`p \ge 65{,}536`$, 7-plane packed):** Instead of 9-mul Karatsuba, multi-output exterior sums on the canonical tower $`(\mathtt{0x20}, \mathtt{0x2000})`$ pre-evaluate 7 Toom-2.5 coefficient planes across 8 destinations per group (**7 byte-muls/4B**, Proposition 2.1; dual-Vandermonde on HighRate zero-punctured layouts also eliminates the zeroth-moment multiply via pure XOR). Prepared packing generally starts at 5 outputs on GFNI (3 on eligible portable backends; dual high-field counts $`e - 1`$ nonconstant rows; coefficient budget 32 MiB).
- **`StackLchDeferred` (L1d-Stack 256/512-Shard Deferred-Shear Prepared Decode, `+0 B` WS):** When a HighRate Zero-Spillover `PreparedRepairPlan` faces wider small-loss patterns where $`O(K \log q)`$ deferred-shear LCH beats direct $`O(e_D K)`$ dense/Toom-2.5 summation, strip-mining Proposition 3.1's 256/512-shard deferred-shear LCH inside a `<= 12 KiB` L1d-resident stack slab runs pure-$`\mathbb{F}_{2^8}`$ local transforms and a once-per-group shear before emitting all erased targets directly — preserving the strict **`0 B` caller workspace** contract of `PreparedRepairPlan`. $`\blacksquare`$

<a id="thm-transposed-cauchy"></a>
### 4.7 High-Rate Transposed Product-Tree Inverse Cauchy ($`U^\top`$) & 1-Column Normalization

When $`b`$ erased or dirty data shards scatter across many bulk blocks ($`n_{\mathrm{dirty}} \gg \log b`$), evaluating $`Z_0`$ and $`\Lambda'_{\mathrm{red}}`$ per dirty subcoset costs $`O(n_{\mathrm{dirty}} q \log q)`$. Transposing evaluation into a binary product-tree inverse Cauchy operator $`U^\top`$ recovers all $`b`$ targets simultaneously in $`O(q \log q + b \log^2 b)`$ with zero bulk derivative FFTs.

**Theorem 4.3 (Transposed Spectral $`U^\top`$ Recovery & 1-Column Char-2 Normalization).** *On an unshifted unit-derivative Cantor domain ($`\gamma = 0, \rho_j = \kappa_j = 1`$), let $`E = \{x_0, \dots, x_{b-1}\}`$ be the $`b \ge 1`$ target data points, $`\Omega_v = \omega_v \oplus V_\ell`$ ($`q = 2^\ell, b \le q \le T`$) an aligned Block-0 subcoset, and $`O \subseteq \Omega_v`$ ($`\lvert O \rvert \ge b`$) the observed clean parity points disjoint from $`E`$. Define $`P(x) = \prod_{i=0}^{b-1}(x \oplus x_i)`$, $`D(x) = \prod_{u \in O}(x \oplus u)`$, $`C(x) = \prod_{w \in \Omega_v \setminus O}(x \oplus w)`$ (so $`D C = s_\ell(\cdot \oplus \omega_v)`$), and*

```math
(U^\top \eta)_i := \sum_{u \in O} \eta_u \frac{P(u)}{u \oplus x_i} \qquad (0 \le i < b).
```

1. **Exact Target Magnitude Recovery:** *With $`\eta_u^{\mathrm{pay}} := R_u C(u)`$ on $`u \in O`$ ($`0`$ outside $`O`$), every target data symbol satisfies $`E_i = \frac{1}{\mathrm{tf}(x_i)(P'(x_i)/D(x_i))} (U^\top \eta^{\mathrm{pay}})_i`$ (uniformly covering bulk and Block-0 spillover targets).*
2. **1-Column Char-2 Derivative Normalization:** *Applying $`U^\top`$ once to the single scalar column $`\eta_u^{(0)} := \sqrt{C(u)/P(u)}`$ ($`u \in O`$) yields every denominator ratio simultaneously with zero bulk derivative FFTs:*

```math
\Big(\big(U^\top \eta^{(0)}\big)_i\Big)^2 = \frac{P'(x_i)}{D(x_i)} \qquad (0 \le i < b).
```

3. **Recursive $`O(q \log q + b \log^2 b)`$ Product-Tree Descent:** *Splitting $`E = E_L \sqcup E_R`$ ($`P = P_L P_R`$, child sizes $`f_L = 2^{k_L}, f_R = 2^{k_R} \mid g`$) restricts $`\eta`$ to child $`L`$ (and symmetrically $`R`$) via shift-interpolation symmetry $`M_\delta^\top = F_{f_L}(v) I_{f_L}(v \oplus \delta)`$:*

```math
\eta_L = (\eta P_R)\big|_{\omega_v \oplus V_{k_L}} \oplus F_{f_L}(v)\!\left(\bigoplus_{\substack{\delta = f_L \\ f_L \mid \delta}}^{g - f_L} I_{f_L}(v \oplus \delta)\, (\eta P_R)\big|_{\omega_{v \oplus \delta} \oplus V_{k_L}}\right).
```

(*Complete 3-part proof of Theorem 4.3 — together with wide $`q \le 2048`$ coupled-projection group-loss rank theory and `0x11D` recovery certificates — lives in [Ch. 5b](05b-philch32-transposed-cauchy-proof.md).*)

---

> **Navigation:** [← Prev: Ch. 4 — 16-Bit Tower-LCH (PhiLCH16)](04-tower-lch-philch16.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 5b — PhiLCH32 Transposed Cauchy Proof →](05b-philch32-transposed-cauchy-proof.md)
