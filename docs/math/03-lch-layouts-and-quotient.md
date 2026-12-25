> **Navigation:** [← Prev: Ch. 2 — Additive FFTs & LCH Basis](02-additive-fft-lch-basis.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 3b — LCH Decoding Proofs →](03b-lch-decoding-proofs.md)

# Chapter 3: Two-Profile LCH Layouts, Fast Interpolation & Deferred-Shear Quotient

> [!NOTE]
> **What you'll learn in this chapter (§3.5–§3.8):** How HighRate/LowRate Zero-Spillover and Spillover Block-0 layouts eliminate `MidRateFull` across every valid $`(K, R)`$, Theorem 3.2 (unified Algorithms 4 & 5), Stage-3 dual accumulation for $`T=16`$, FWHT & Tang–Han–Chen locators, 8-way barycentric repair, reduced quotient & cropped bulk IFFTs, 256/512/1024-shard deferred shear, and Portable `PhiLCH16` full-locator cropping with direct Step 4a evaluation.

---

## 3 (Part II). Block-Structured LCH Profiles & Fast Erasure Decoding

### 3.5 Two-Profile Zero-`MidRateFull` Layout, Spillover Block-0 Interpolation & Unified Alg 4 / Alg 5

Earlier LCH codecs fell back to an $`O(N \log N)`$ full-parent path (`MidRateFull`) whenever a non-power-of-two rate near field capacity $`C = 2^D`$ had both $`\mathrm{nextpow2}(R) + K \gt C`$ and $`\mathrm{nextpow2}(K) + R \gt C`$ (e.g., `200+50` in $`\mathbb{F}_{2^8}`$, `43,690+21,846` in $`\mathbb{F}_{2^{16}}`$).

Cheetah eliminates `MidRateFull` across all three LCH domains ($`C = 256, 65{,}536`$, and $`2^{22}`$ or $`2^{24}`$). Every nontrivial $`(K, R)`$ ($`K, R \ge 1`$, $`K + R \le C`$) maps to one of four layouts — `HighRate` ($`R \le K`$, $`T = \mathrm{nextpow2}(R)`$, $`N_{\mathrm{par}} = \min(C, \mathrm{nextpow2}(T + K))`$, $`d_{\mathrm{gap}} = T - R`$, $`\mathrm{bulk}_k = \min(K, N_{\mathrm{par}} - T)`$, $`\mathrm{spill} = K - \mathrm{bulk}_k`$) or `LowRate` ($`K \lt R`$, $`T = \mathrm{nextpow2}(K)`$, $`N_{\mathrm{par}} = \min(C, \mathrm{nextpow2}(T + R))`$, $`d_{\mathrm{gap}} = T - K`$, $`\mathrm{bulk}_r = \min(R, N_{\mathrm{par}} - T)`$, $`\mathrm{spill} = R - \mathrm{bulk}_r`$):

| Layout Profile | Degree Bound on $`P`$ | Data Coords | Parity Coords | Shortened (Zero) | Punctured |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HighRate Zero-Spillover** ($`\mathrm{spill} = 0`$) | $`\deg P \lt N_{\mathrm{par}} - T`$ | $`[T, T + K)`$ | $`[0, R)`$ | $`[T + K, N_{\mathrm{par}})`$ | $`[R, T)`$ |
| **HighRate Spillover** ($`\mathrm{spill} \gt 0, N_{\mathrm{par}} = C`$) | $`\deg P \lt N_{\mathrm{par}} - R`$ | $`[T, N_{\mathrm{par}}) \cup [R, R + \mathrm{spill})`$ | $`[0, R)`$ | $`[R + \mathrm{spill}, T)`$ | $`\emptyset`$ |
| **LowRate Zero-Spillover** ($`\mathrm{spill} = 0`$) | $`\deg P \lt T`$ | $`[0, K)`$ | $`[T, T + R)`$ | $`[K, T)`$ | $`[T + R, N_{\mathrm{par}})`$ |
| **LowRate Spillover** ($`\mathrm{spill} \gt 0, N_{\mathrm{par}} = C`$) | $`\deg P \lt K`$ | $`[0, K)`$ | $`[T, N_{\mathrm{par}}) \cup [K, K + \mathrm{spill})`$ | $`\emptyset`$ | $`[K + \mathrm{spill}, T)`$ |

Whenever $`\mathrm{spill} \gt 0`$, $`N_{\mathrm{par}} = C`$ and $`K + R \le C`$ ensure $`\mathrm{spill} \le d_{\mathrm{gap}}`$, so spillover shards always fit inside Block 0's $`d_{\mathrm{gap}}`$ spare slots.

#### Top-Block Sum, Spillover Interpolation & Stage-3 Dual Accumulation ($`T = 16`$)

**Lemma 3.1 (Block-Sum Identity).** *Write $`N_{\mathrm{par}} = B \cdot T`$ ($`T = 2^t`$) and $`P(x) = \sum_{q=0}^{B-1} Q_q(x) \bar{X}_{qT}(x)`$ ($`\deg Q_q \lt T`$). Then:*

```math
\bigoplus_{\mathrm{blk}=0}^{B-1} \mathrm{IFFT}_{\mathrm{blk}}\!\big(P|_{\mathrm{blk}}\big) = Q_{B-1}(x).
```

(*Proof in [Ch. 3b §1](03b-lch-decoding-proofs.md#1-proof-of-lemma-31-and-theorem-32-alg-5--dual-alg-4).*) Consequences:

1. **Zero-Spillover HighRate Encode:** $`\deg P \lt (B-1)T \implies Q_{B-1} \equiv 0`$, so $`\mathrm{IFFT}_0(\text{parity}) = \bigoplus_{\mathrm{blk}=1}^{B-1} \mathrm{IFFT}_{\mathrm{blk}}(\text{data}_{\mathrm{blk}})`$, followed by one output-pruned $`\mathrm{FFT}_0`$.
2. **Spillover HighRate Encode:** $`\deg Q_{B-1} \lt d_{\mathrm{gap}}`$. Setting $`h_0 = \mathrm{FFT}_0\big(\bigoplus_{\mathrm{blk}=1}^{B-1} \mathrm{IFFT}_{\mathrm{blk}}(\text{bulk}_{\mathrm{blk}})\big)`$, the discrepancy $`\Delta(x) := P|_{\gamma \oplus V_t}(x) \oplus h_0(x) = Q_{B-1}(x)`$ has $`\deg \Delta \lt d_{\mathrm{gap}}`$ and is interpolated across $`[0, R)`$ from the $`d_{\mathrm{gap}}`$ values $`\delta_j = h_0[R + j] \oplus (\text{spill}_j \text{ or } 0)`$ via either a static $`R \times d_{\mathrm{gap}}`$ Lagrange matrix or a static size-$`T`$ `MiniLCH` pass.
3. **1-Erasure Pure-XOR Identity:** Whenever a profile has zero punctured slots, $`\deg P \lt N_{\mathrm{par}} - 1 \implies \bigoplus_{j=0}^{K-1} D_j \oplus \bigoplus_{r=0}^{R-1} P_r = 0`$, so any single erasure recovers by pure XOR.
4. **Stage-3 Dual Accumulation ($`T = 16`$ HighRate Zero-Spillover, Regime 1):** For each bulk block $`b \ge 1`$, define half-block inverse transforms $`L_b = I_8(16 b) D_{b, \mathrm{lo}}`$, $`H_b = I_8(16 b + 8) D_{b, \mathrm{hi}}`$, and top-stage twiddle $`w_b = \bar{s}_3(\omega_{16 b})`$. Composing each block's displaced stage-3 inverse butterfly with Block 0's zero-twiddle (`stage_tw[3][0] == 0`) forward top butterfly eliminates the intermediate 16-point transform:

```math
A_{\mathrm{lo}} = \bigoplus_{b \ge 1} \big((1 \oplus w_b) L_b \oplus w_b H_b\big), \qquad A_{\mathrm{hi}} = \bigoplus_{b \ge 1} \big(w_b L_b \oplus (1 \oplus w_b) H_b\big), \qquad P_{\mathrm{lo}} = F_8(0) A_{\mathrm{lo}}, \qquad P_{\mathrm{hi}} = F_8(8) A_{\mathrm{hi}}.
```

*Exact preconditions:* HighRate, $`T = 16`$, zero spillover, no `GL8` conjugation, `stage_tw[3][0] == 0`, one worker per transform slab (independent slabs run concurrently; partial blocks zero-filled; used by both encode and fused verification).
5. **Single-Pass $`T = 16`$ / $`T = 64`$ GFNI Algorithm 5 Decode:** For small-to-medium $`\mathbb{F}_{2^8}`$ HighRate stripes ($`T \in \{16, 64\}`$), fusing bulk block accumulation, Block-0 interpolation $`z = \mathrm{IFFT}_0(z_{\mathrm{eval}, 0})`$, and dirty-block forward recovery over L1d-resident tiles eliminates intermediate full-slab round-trips while keeping the exact algebraic result of Theorem 3.2.

<a id="thm-alg5"></a>
#### Theorem 3.2 — Unified Zero-Virtual-Padding Algorithm 5 (HighRate) & Dual Algorithm 4 (LowRate)

Unlike earlier versions of [Chen et al. (2026)](08-references.md#ref-it2026) that padded erasures up to cardinality $`T`$, Cheetah eliminates **all** virtual padding.

**Theorem 3.2 (Unified Zero-Virtual-Padding Alg 5 — HighRate).** *Let $`\mathcal{E} \subset [0, N_{\mathrm{par}})`$ index the exact erased-plus-punctured coordinates ($`\mathcal{E} = \mathcal{E}_{\mathrm{par}} \cup [R, T) \cup \mathcal{E}_{\mathrm{bulk}}`$ under Zero-Spillover; $`\mathcal{E} = \mathcal{E}_{\mathrm{par}} \cup \mathcal{E}_{\mathrm{spill}} \cup \mathcal{E}_{\mathrm{bulk}}`$ under Spillover), with monic locator $`\Lambda(x) = \prod_{e \in \mathcal{E}}(x \oplus \omega_e)`$ ($`\deg \Lambda \le T`$). Accumulate $`h_{\mathrm{later}} = \bigoplus_{\mathrm{blk}=1}^{B-1} \mathrm{IFFT}_{\mathrm{blk}}(\tilde{f}_{\mathrm{blk}})`$ ($`\tilde{f}_{\mathrm{blk}} = 0`$ on erased/shortened coordinates), evaluate $`h_0 = \mathrm{FFT}_0(h_{\mathrm{later}})`$, form $`z_{\mathrm{eval}, 0}[i] = (f_0[i] \oplus h_0[i])\Lambda(\omega_i)`$ (zero on $`\mathcal{E}`$), and interpolate $`z = \mathrm{IFFT}_0(z_{\mathrm{eval}, 0})`$. Then $`\deg z \lt T`$ with zero virtual padding, and every erased coordinate recovers via:*

```math
P(\omega_i) = \frac{\kappa_t}{s_t(\omega_{\mathrm{blk}\cdot T} \oplus \gamma)} \cdot \frac{\mathrm{FFT}_{\mathrm{blk}}(z)(\omega_i)}{\Lambda'(\omega_i)} \quad (i \in \mathcal{E}_{\mathrm{bulk}}), \qquad
P(\omega_i) = \frac{\mathrm{FFT}_0(z')(\omega_i)}{\Lambda'(\omega_i)} \oplus h_0(\omega_i) \quad (i \in [0, T) \cap \mathcal{E}).
```

**Dual LowRate Algorithm 4:** If any full bulk parity block $`\mathrm{blk}^* \ge 1`$ has zero erasures, $`c = \mathrm{IFFT}_{\mathrm{blk}^*}(P|_{\mathrm{blk}^*})`$ recovers $`P`$ directly (**Clean-Block Shortcut**). Otherwise, with $`Y_{\mathrm{blk}} = \mathrm{IFFT}_{\mathrm{blk}}(y_{\mathrm{blk}})`$ ($`y_{\mathrm{blk}} = P \Lambda`$ on survivors, $`0`$ elsewhere), forming $`g = Y_0' \oplus \bigoplus_{\mathrm{blk}=1}^{B-1} \frac{\kappa_t}{s_t(\omega_{\mathrm{blk}\cdot T} \oplus \gamma)} Y_{\mathrm{blk}}`$ restores all erased Block-0 coordinates via $`P(\omega_e) = \mathrm{FFT}_0(g)(\omega_e) / \Lambda'(\omega_e)`$. (*Full proofs in [Ch. 3b §1](03b-lch-decoding-proofs.md#1-proof-of-lemma-31-and-theorem-32-alg-5--dual-alg-4).*)

<a id="sec-3-6"></a>
### 3.6 Fast $`O(N_{\mathrm{par}} \log N_{\mathrm{par}})`$ FWHT Erasure Locator & Coset-Partitioned Bridges

In $`\mathbb{F}_{2^b}^\times`$ ($`b \in \{8, 16\}`$), define the discrete-log kernel with explicit sentinel $`L[0] := 0`$ and $`L[d] := \log(v(d)) \in \mathbb{Z}/(2^b - 1)\mathbb{Z}`$ ($`d \ne 0`$). The XOR-convolution

```math
C[i] \equiv \sum_{e \in \mathcal{E}} L[i \mathbin{\mathrm{xor}} e] \pmod{2^b - 1}
```

computed by a Fast Walsh–Hadamard Transform (with exact inverse shift $`(2^n)^{-1} \equiv 2^{b-n} \pmod{2^b - 1}`$) simultaneously yields $`\log \Lambda(\omega_i)`$ on survivors ($`i \notin \mathcal{E}`$) and $`\log \Lambda'(\omega_i)`$ on erasures ($`i \in \mathcal{E}`$, since $`L[0] = 0`$ skips $`e = i`$). In $`\mathbb{F}_{2^8}`$ ($`N_{\mathrm{par}} \le 256`$), every exact integer sum stays below $`2^{16}`$, enabling vectorized `int32_t` FWHT + mod-$`255`$ reduction (and direct GFNI XOR-log accumulation for small $`E`$) across SIMD backends with zero scalar inner loops. For $`E \ll N_{\mathrm{par}}`$ in $`\mathbb{F}_{2^{16}}`$, Cheetah combines dense-coset closed forms ($`s_k(\omega_i \oplus \omega_c)`$) with the **Tang–Han–Chen Coset-Partitioned Polynomial Bridge** ([Tang, Han & Chen, 2026](08-references.md#ref-thc2026)): evaluating $`\Lambda`$ on Coset 0 of size $`B_{\mathrm{loc}} = 2^\tau \ge E`$, interpolating $`\hat{\Lambda} = \Lambda \oplus \mathbf{1}_{E = B_{\mathrm{loc}}} s_\tau(X \oplus \gamma)`$ via one size-$`B_{\mathrm{loc}}`$ LCH-IFFT, differentiating via pure XORs, and evaluating only on needed cosets in $`O(B_{\mathrm{loc}} E + N_{\mathrm{par}} \log B_{\mathrm{loc}})`$.

### 3.7 Algebraic Fastpaths: 8-Way Barycentric, Single-Block & Sparse `w xor 1` FFT

1. **Zero-FWHT Barycentric & 8-Way Grouped Repair:** Swapping $`e_D`$ erased data coordinates $`\mathcal{C}_{\mathrm{lost}}`$ for $`e_D`$ surviving parities $`\mathcal{C}_{\mathrm{psurv}}`$ inside the static message set $`\mathcal{B}`$ forms $`\mathcal{B}' = (\mathcal{B} \setminus \mathcal{C}_{\mathrm{lost}}) \cup \mathcal{C}_{\mathrm{psurv}}`$, with Lagrange weights

```math
\ell_{i, s} = \frac{A_{\mathcal{B}'}(\omega_{c_i})}{(\omega_{c_i} \oplus \omega_{c_s}) A'_{\mathcal{B}'}(\omega_{c_s})}, \qquad D_i = \bigoplus_{s \in \mathcal{B}'} \ell_{i, s} D_s,
```

computed in $`O(e_D)`$ modular log additions from precomputed static weights $`W[i] = \sum_{j \in \mathcal{B} \setminus \{i\}} \log(\omega_i \oplus \omega_j)`$ (or Montgomery batch inversion over $`\mathbb{F}_{2^{32}}`$). In Regime 1 ($`\mathbb{F}_{2^8}`$ LCH, no `GL8`), the **8-way barycentric kernel** shares every survivor load across up to 8 output accumulators (8-way for outputs `0..7`, then 4-way for `8..e_D-1` when $`e_D \ge 8`$; 4-way grouping for $`e_D \lt 8`$) whenever

```math
1 \le e_D \le 12, \qquad R > 1, \qquad 2 e_D K \le 3 N_{\mathrm{par}} \max(1, t).
```

2. **Single-Block Coset Parity Recovery:** In HighRate Zero-Spillover with $`R = T \ge 2`$, zero parity erasures, and all losses inside one bulk block $`\mathrm{blk}^* \ge 1`$, Lemma 3.1 directly gives $`\mathrm{IFFT}_{\mathrm{blk}^*}(\text{block}_{\mathrm{blk}^*}) = \mathrm{IFFT}_0(\text{parity}) \oplus \bigoplus_{\mathrm{blk} \ne \mathrm{blk}^*} \mathrm{IFFT}_{\mathrm{blk}}(\text{block}_{\mathrm{blk}})`$, requiring zero locator evaluation.
3. **Sparse-Block `w xor 1` Subtree-Skipping FFT:** Because the forward butterfly has $`x' = x \oplus w y`$ and $`y' = x \oplus (w \oplus 1) y`$, recursing only into occupied target subtrees evaluates a single target at any coordinate in $`T - 1`$ half-butterflies instead of $`T \log_2 T`$.

<a id="algo-02-03"></a>
### 3.8 Reduced Quotient, Deferred-Shear Coset Grouping & Portable Step 4a

**Theorem 3.3 (Reduced Quotient Locator) & Theorem 3.4 (Cropped Bulk IFFT $`I(T, q)`$).** In HighRate mode, let $`b = \lvert\mathcal{E}_{\mathrm{bulk}}\rvert`$ and $`g_{\mathrm{ov}} = 0`$ (Zero-Spillover) or $`T - R`$ (Spillover). Picking any aligned Block-0 subcoset $`\Omega_v = \omega_v \oplus V_\ell`$ ($`q = 2^\ell \le T`$) whose local unavailable set $`J`$ satisfies $`b + g_{\mathrm{ov}} + \lvert J \rvert \le q`$, the reduced locator $`\Lambda_{\mathrm{red}} = \Lambda_B \Lambda_J`$ bounds $`\deg Z_0 \lt q`$, shrinking Block-0 recovery to size $`q`$. Under **Zero-Spillover and $`\gamma = 0`$**, Theorem 3.4 further crops bulk inverse transforms from $`O(K \log T)`$ to **$`O(K(1 + \log q))`$** by folding top stages $`\mathrm{st} = t - 1 \dots \ell`$ into displaced leaf weights $`\alpha_{\mathrm{left}} = (1 \oplus w)\alpha`$, $`\alpha_{\mathrm{right}} = w \alpha`$ with $`w = \bar{s}_{\mathrm{st}}(\omega_{((\mathrm{blk}\cdot T) + \mathrm{base}) \oplus v})`$. (*Cropping is disabled under Spillover and $`\gamma \ne 0`$; full proofs in [Ch. 3b §2](03b-lch-decoding-proofs.md#2-proofs-of-theorems-33--34-reduced-quotient--cropped-bulk-ifft).*)

<a id="prop-deferred-shear"></a>
**Proposition 3.1 (Pure-$`\mathbb{F}_{2^8}`$ Deferred-Shear Factorization: 256 / 512 / 1024-Shard Cosets).** *On an unshifted unit-normalized domain ($`\gamma = 0`$), write the inverse Radix-2 butterfly as $`B^{-1}(w) = \begin{pmatrix} 1 \oplus w & w \\ 1 & 1 \end{pmatrix}`$ and upper-triangular shear as $`U(h) = \begin{pmatrix} 1 & h \\ 0 & 1 \end{pmatrix}`$. Then $`B^{-1}(w \oplus h) = U(h) B^{-1}(w)`$ identically. Splitting any displaced shift into $`H \oplus L`$ ($`L \in [0, 2^g)`$, $`2^g \mid H`$), the common upper shear $`\mathcal{U}_H := \prod_{j=j_0}^{\ell-1} U_j(\bar{s}_j(\omega_H))`$ commutes past higher local stages and scalar leaf weights $`\alpha_L`$, factoring outside every coset group sharing $`H`$:*

```math
\bigoplus_{L} \alpha_L \, I_\ell(H \oplus L)\, \mathbf{y}_L = \mathcal{U}_H \left(\bigoplus_{L} \alpha_L \, I_\ell^{(j_0 \dots \ell - 1)}(L)\, I_\ell^{(0 \dots j_0 - 1)}(H \oplus L)\, \mathbf{y}_L\right).
```

By the exact stage-collapse biconditional $`s_j(V_g) \subseteq \mathbb{F}_{2^8} \iff g - j \le 8`$ (Theorem 4.1 / Lean `phiLCH16_seam_and_subfield_collapse`), setting $`j_0 = g - 8`$ yields **three** pure-$`\mathbb{F}_{2^8}`$ coset-group regimes (including the 1024-shard regime justified by **$`s_2(V_{10}) \subseteq \mathbb{F}_{2^8}`$**):

| Group Size | $`g`$ | $`j_0`$ | Full Shifted Stages | Local Pure-$`\mathbb{F}_{2^8}`$ Stages | GFNI `PhiLCH16` / `PhiLCH32` | Portable `PhiLCH16` / `PhiLCH32` |
|---:|---:|---:|---|---|---|---|
| **256** | 8 | 0 | None | $`0, \dots, \ell - 1`$ | $`q \in \{4\dots 64\}`$ / $`q = 4`$ | $`T \in \{4\dots 32\}`$ / $`q \in \{4\dots 128\}`$ (pure-byte) |
| **512** | 9 | 1 | $`0`$ | $`1, \dots, \ell - 1`$ | — / $`q \in \{8\dots 64\}`$ | $`T = 64`$ / fallback |
| **1024** | 10 | 2 | $`0, 1`$ | $`2, \dots, \ell - 1`$ | $`q = 128`$ / $`q = 128`$ | $`T = 128`$ / fallback |

All implemented deferred-shear ranges are dyadic and bounded at $`q \le 128`$ (applied both to HighRate Zero-Spillover encode with $`q = T, \alpha_L \equiv 1`$ and to bulk decode).

#### Portable `PhiLCH16` Full-Locator Cropping & Direct Step 4a Evaluation

Distinct from Theorem 3.3's displaced reduced-quotient subcoset, portable non-GFNI `PhiLCH16` retains the full parent erasure locator $`\Lambda`$ (including punctures, $`E = e_D + e_P + (T - R)`$) under Zero-Spillover: since $`\deg Z_0 \lt E`$, setting $`q = 2^{\lceil \log_2 E \rceil}`$ crops Step 2b's Block-0 output and Step 3's interpolation whenever $`0 \lt E`$, $`q \lt T`$, no Block-0 recovery is needed, and bulk accumulation succeeded. For small bulk loss sets ($`1 \le e_{\mathrm{bulk}}, E \le 32`$, planar storage, no `GL8`, zero spillover), **Direct Step 4a** replaces dirty-block forward transforms with a single $`\mathbb{F}_{2^{16}}`$ matrix multiply:

```math
M_{i, d} = \frac{\kappa_t \, \bar{X}_d(\omega_i)}{s_t\big(v(\mathrm{blk}(i)\, T)\big)\, \Lambda'(\omega_i)}, \qquad P(\omega_i) = \bigoplus_{d=0}^{E-1} M_{i, d} \, z_d,
```

selected when $`c \, e_{\mathrm{bulk}} E \le n_{\mathrm{dirty}} T \max(1, t)`$ ($`c = 4`$ for verified pure-byte 256-group cases with $`K_{\mathrm{bulk}} \le 256`$, else $`c = 2`$). Note that the denominator strictly uses the formal derivative $`\Lambda'(\omega_i)`$ (obtained from the self-excluding locator log sum), as $`\Lambda(\omega_i) = 0`$ at every erased coordinate. (*Proof in [Ch. 3b §3](03b-lch-decoding-proofs.md#3-proof-of-proposition-31-deferred-shear--portable-step-4a).*)

---

> **Navigation:** [← Prev: Ch. 2 — Additive FFTs & LCH Basis](02-additive-fft-lch-basis.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 3b — LCH Decoding Proofs →](03b-lch-decoding-proofs.md)
