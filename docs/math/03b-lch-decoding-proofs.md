> **Navigation:** [← Prev: Ch. 3 — LCH Layouts & Quotient](03-lch-layouts-and-quotient.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 4 — 16-Bit Tower-LCH (PhiLCH16) →](04-tower-lch-philch16.md)

# Chapter 3b: Complete Proofs for LCH Decoding, Reduced Quotient & Deferred Shear

> [!NOTE]
> **Companion proofs for Chapter 3 (§3.5–§3.8):** Complete step-by-step proofs of Lemma 3.1, Theorem 3.2 (Unified Zero-Virtual-Padding Alg 5 and Dual Alg 4), Stage-3 dual accumulation ($`T=16`$), Theorem 3.3 (Reduced Quotient Locator), Theorem 3.4 (Cropped Bulk IFFT and outside-parity restoration), Proposition 3.1 (256/512/1024-shard Deferred Shear), and Portable Step 4a evaluation.

---

## 1. Proof of Lemma 3.1 and Theorem 3.2 (Alg 5 & Dual Alg 4)

### Proof of Lemma 3.1 (Block-Sum Identity)

Write $`P(x) = \sum_{q=0}^{B-1} Q_q(x)\bar{X}_{qT}(x)`$ ($`\deg Q_q \lt T`$). On each block $`\mathrm{blk} \in \{0, \dots, B - 1\}`$ (coset $`\omega_{\mathrm{blk}\cdot T} \oplus V_t`$), every outer factor $`\bar{X}_{qT}(x)`$ is constant and equals $`\bar{X}_{qT}(\omega_{\mathrm{blk}\cdot T})`$. Thus $`\mathrm{IFFT}_{\mathrm{blk}}(P|_{\mathrm{blk}}) = \sum_{q=0}^{B-1} Q_q(x) \bar{X}_{qT}(\omega_{\mathrm{blk}\cdot T})`$. Summing over $`\mathrm{blk} = 0 \dots B - 1`$ evaluates the top-stage inverse-transform sum $`\bigoplus_{\mathrm{blk}=0}^{B-1} \bar{X}_{qT}(\omega_{\mathrm{blk}\cdot T})`$, which equals $`0`$ for $`q \lt B - 1`$ and $`1`$ for $`q = B - 1`$ (because the leading coefficient of an additive-coset polynomial is the XOR sum of its evaluations, normalized by $`\prod_{j=t}^{n-1}\bar{s}_j(v_j) = 1`$). Hence $`\bigoplus_{\mathrm{blk}=0}^{B-1} \mathrm{IFFT}_{\mathrm{blk}}(P|_{\mathrm{blk}}) = Q_{B-1}(x)`$. $`\blacksquare`$

### Derivation of Stage-3 Dual Accumulation ($`T = 16`$)

Under HighRate Zero-Spillover at $`T = 16`$ with `stage_tw[3][0] == 0`, each bulk block $`b \ge 1`$ runs an 8-point inverse transform on its low and high halves, $`L_b = I_8(16 b) D_{b, \mathrm{lo}}`$ and $`H_b = I_8(16 b + 8) D_{b, \mathrm{hi}}`$, followed by the stage-3 inverse butterfly with twiddle $`w_b = \bar{s}_3(\omega_{16 b})`$:

```math
c_{b, \mathrm{hi}} = L_b \oplus H_b, \qquad c_{b, \mathrm{lo}} = L_b \oplus w_b(L_b \oplus H_b) = (1 \oplus w_b) L_b \oplus w_b H_b.
```

Summing across $`b \ge 1`$ yields Block 0's novel coefficients $`C_{\mathrm{lo}} = \bigoplus_b c_{b, \mathrm{lo}}`$ and $`C_{\mathrm{hi}} = \bigoplus_b c_{b, \mathrm{hi}}`$. Block 0's forward stage-3 butterfly has twiddle $`w_0 = \bar{s}_3(\omega_0) = 0`$, mapping $`(C_{\mathrm{lo}}, C_{\mathrm{hi}}) \mapsto (C_{\mathrm{lo}},\; C_{\mathrm{lo}} \oplus C_{\mathrm{hi}})`$. Substituting $`c_{b, \mathrm{lo}} \oplus c_{b, \mathrm{hi}} = w_b L_b \oplus (1 \oplus w_b) H_b`$ collapses both stage-3 butterflies directly into $`A_{\mathrm{lo}} = \bigoplus_b ((1 \oplus w_b) L_b \oplus w_b H_b)`$ and $`A_{\mathrm{hi}} = \bigoplus_b (w_b L_b \oplus (1 \oplus w_b) H_b)`$, followed by $`P_{\mathrm{lo}} = F_8(0) A_{\mathrm{lo}}`$ and $`P_{\mathrm{hi}} = F_8(8) A_{\mathrm{hi}}`$. $`\blacksquare`$

### Proof of Theorem 3.2 (Unified HighRate Alg 5 & Dual LowRate Alg 4)

**HighRate Alg 5:** Let $`F(x)`$ be the unique polynomial of degree $`\lt N_{\mathrm{par}} - T`$ matching $`\tilde{f}_{\mathrm{blk}}`$ on blocks $`1 \dots B - 1`$ and $`h_0`$ on Block 0 (by Lemma 3.1), and set $`D_{\mathrm{res}}(x) := P(x) \oplus F(x)`$.

1. *Zero-virtual-padding degree bound:* $`D_{\mathrm{res}}(\omega_i) = 0`$ on every surviving point outside Block 0, while $`\Lambda(\omega_i) = 0`$ on $`\mathcal{E}`$. Hence $`Z(x) := D_{\mathrm{res}}(x)\Lambda(x)`$ vanishes on $`W \setminus (\gamma \oplus V_t)`$, so $`U(x) := s_n(x \oplus \gamma)/s_t(x \oplus \gamma)`$ (degree $`N_{\mathrm{par}} - T`$) divides $`Z(x) = U(x) Q(x)`$. Under Zero-Spillover ($`\deg D_{\mathrm{res}} \lt N_{\mathrm{par}} - T`$, $`\deg \Lambda \le T`$) and Spillover ($`\deg D_{\mathrm{res}} \lt N_{\mathrm{par}} - R`$, $`\deg \Lambda \le R`$), both yield $`\deg Q \lt T`$.
2. *Block-0 recovery of $`Z_0 := U_0 Q`$:* Differentiating $`s_n(x \oplus \gamma) = U(x) s_t(x \oplus \gamma)`$ on Block 0 (where $`s_t(x \oplus \gamma) = 0`$) gives $`U_0 = \kappa_n / \kappa_t \ne 0`$. Thus $`z_{\mathrm{eval}, 0}[i] = (f_0[i] \oplus h_0[i])\Lambda(\omega_i)`$ equals $`Z_0(\omega_i)`$ on $`[0, T)`$, so $`z = \mathrm{IFFT}_0(z_{\mathrm{eval}, 0}) = Z_0`$.
3. *Bulk recovery ($`\mathrm{blk} \ge 1`$):* At $`i \in \mathcal{E}_{\mathrm{bulk}}`$, $`s_t(x \oplus \gamma)`$ equals the nonzero constant $`s_t(\omega_{\mathrm{blk}\cdot T} \oplus \gamma) = s_t(v(\mathrm{blk}\cdot T))`$. Differentiating $`U s_t = s_n`$ at $`\omega_i`$ gives $`U'(\omega_i) = \kappa_n / s_t(\omega_{\mathrm{blk}\cdot T} \oplus \gamma)`$. Differentiating $`D_{\mathrm{res}} \Lambda = U Q`$ at $`\omega_i`$ (where $`\Lambda(\omega_i) = U(\omega_i) = 0`$) gives $`P(\omega_i)\Lambda'(\omega_i) = U'(\omega_i) Q(\omega_i) = \frac{\kappa_t}{s_t(\omega_{\mathrm{blk}\cdot T} \oplus \gamma)} Z_0(\omega_i)`$.
4. *Block-0 recovery ($`i \in [0, T) \cap \mathcal{E}`$):* Here $`\Lambda(\omega_i) = 0 \implies Q(\omega_i) = 0`$, annihilating $`U'(\omega_i) Q(\omega_i)`$ and leaving $`D_{\mathrm{res}}(\omega_i)\Lambda'(\omega_i) = U_0 Q'(\omega_i) = Z_0'(\omega_i)`$, so $`P(\omega_i) = \mathrm{FFT}_0(z')(\omega_i)/\Lambda'(\omega_i) \oplus h_0(\omega_i)`$.

**Dual LowRate Alg 4:** In both Zero-Spillover ($`\deg P \lt T, \lvert\mathcal{E}\rvert \le N_{\mathrm{par}} - T`$) and Spillover ($`\deg P \lt K, \lvert\mathcal{E}\rvert \le N_{\mathrm{par}} - K`$), we have $`\deg(P\Lambda) \lt N_{\mathrm{par}}`$. Matching both sides across all $`N_{\mathrm{par}}`$ points of $`W`$ gives the exact polynomial identity:

```math
(P\Lambda)(x) = \sum_{\mathrm{blk}=0}^{B-1} \frac{s_n(x \oplus \gamma)}{s_t(x \oplus \gamma \oplus v(\mathrm{blk}\cdot T))} \cdot \frac{\kappa_t}{\kappa_n} \, Y_{\mathrm{blk}}(x).
```

Differentiating at any erased Block-0 coordinate $`\omega_e`$ (where $`s_t(\omega_e \oplus \gamma) = 0`$ and $`Y_0(\omega_e) = 0`$ kills the $`U'(\omega_e) Y_0(\omega_e)`$ term) yields $`P(\omega_e) = \mathrm{FFT}_0(g)(\omega_e) / \Lambda'(\omega_e)`$ with $`g = Y_0' \oplus \bigoplus_{\mathrm{blk}=1}^{B-1} \frac{\kappa_t}{s_t(\omega_{\mathrm{blk}\cdot T} \oplus \gamma)} Y_{\mathrm{blk}}`$. $`\blacksquare`$

---

## 2. Proofs of Theorems 3.3 & 3.4 (Reduced Quotient & Cropped Bulk IFFT)

### Proof of Theorem 3.3 (Reduced Quotient Locator)

Let $`\Lambda_{\mathrm{red}}(x) := \Lambda_B(x)\Lambda_J(x)`$ have degree $`b + \lvert J \rvert`$ over bulk erasures $`\mathcal{E}_{\mathrm{bulk}}`$ and local unavailable indices $`J \subseteq [v, v + q)`$ inside $`\Omega_v = \omega_v \oplus V_\ell`$ ($`q = 2^\ell \le T`$). Since $`D_{\mathrm{res}}\Lambda_{\mathrm{red}}`$ vanishes on $`W \setminus (\gamma \oplus V_t)`$, $`U(x) = s_n(x \oplus \gamma)/s_t(x \oplus \gamma)`$ divides $`D_{\mathrm{res}}\Lambda_{\mathrm{red}} = U(x) Q_B(x)`$ with

```math
\deg Q_B < \big((N_{\mathrm{par}} - T) + g_{\mathrm{ov}}\big) + (b + \lvert J \rvert) - (N_{\mathrm{par}} - T) = b + g_{\mathrm{ov}} + \lvert J \rvert \le q.
```

Thus $`Z_0 := U_0 Q_B`$ has degree $`\lt q`$ (its top $`T - q`$ novel-basis coefficients vanish) and is recovered strictly on $`\Omega_v`$ via $`z = \mathrm{IFFT}_q(z_{\mathrm{eval}}|_{\Omega_v}, \text{shift} = v)`$. Dirty bulk subcosets evaluate $`Z_0`$ via $`\mathrm{FFT}_q(z, \text{shift} = \mathrm{blk}\cdot T + u)`$. For erased Block-0 targets inside $`\Omega_v`$ ($`i \in J`$), differentiating yields $`P(\omega_i) = h_0(\omega_i) \oplus Z_0'(\omega_i)/\Lambda_{\mathrm{red}}'(\omega_i)`$; for erased Block-0 targets **outside** $`\Omega_v`$, $`\Lambda_{\mathrm{red}}(\omega_i) \ne 0`$ so no derivative is needed: $`P(\omega_i) = h_0(\omega_i) \oplus Z_0(\omega_i)/\Lambda_{\mathrm{red}}(\omega_i)`$. $`\blacksquare`$

### Proof of Theorem 3.4 (Cropped Bulk Inverse Transform $`I(T, q)`$)

Assume HighRate Zero-Spillover ($`Q_{B-1} \equiv 0`$) and $`\gamma = 0`$. By Lemma 3.1, $`h_0(x) = \bigoplus_{\mathrm{blk}=1}^{B-1} H_{\mathrm{blk}}(x)`$ where $`H_{\mathrm{blk}}`$ ($`\deg \lt T`$) interpolates $`\tilde{f}_{\mathrm{blk}}`$ on $`\omega_{\mathrm{blk}\cdot T} \oplus V_t`$. Set $`y := x \oplus \omega_v`$ and $`\tilde{H}_{\mathrm{blk}}(y) := H_{\mathrm{blk}}(y \oplus \omega_v)`$. Because $`\gamma = 0`$ makes $`a \mapsto \omega_a`$ $`\mathbb{F}_2`$-linear, for every $`u \in [0, T)`$:

```math
\tilde{H}_{\mathrm{blk}}\!\big(\omega_{((\mathrm{blk}\cdot T) \oplus v) \oplus u}\big) = H_{\mathrm{blk}}\!\big(\omega_{(\mathrm{blk}\cdot T) \oplus u}\big) = \tilde{f}_{\mathrm{blk}}[u].
```

Hence $`\tilde{H}_{\mathrm{blk}}(y) = \sum_{j=0}^{T-1} \tilde{c}_j \bar{X}_j(y)`$ is given by $`\mathrm{IFFT}_T(\tilde{f}_{\mathrm{blk}}, \text{shift} = (\mathrm{blk}\cdot T) \oplus v)`$ on the unpermuted array. Evaluating $`H_{\mathrm{blk}}`$ on $`\Omega_v = \omega_v \oplus V_\ell`$ equals evaluating $`\tilde{H}_{\mathrm{blk}}`$ on $`V_\ell`$, where every $`\bar{X}_j(y)`$ with $`j \ge q = 2^\ell`$ vanishes identically. Only $`\tilde{c}[0 \dots q - 1]`$ survives! In the inverse LCH butterfly at top stages $`\mathrm{st} \in [\ell, t - 1]`$, $`L_{\mathrm{out}} = (1 \oplus w) L \oplus w R`$ while $`R_{\mathrm{out}} = L \oplus R`$ feeds solely into discarded indices $`\ge q`$. Unfolding stages $`t - 1 \dots \ell`$ top-down collapses all upper butterflies into scalar leaf weights $`\alpha_m`$ ($`m \in [0, T/q)`$):

```math
h_0\big|_{\Omega_v} = \mathrm{FFT}_q\!\left(\bigoplus_{\mathrm{blk}=1}^{B-1} \bigoplus_{m=0}^{T/q - 1} \alpha_m \, \mathrm{IFFT}_q\!\big(\tilde{f}_{\mathrm{blk}}[mq \dots mq+q-1],\; \text{shift} = ((\mathrm{blk}\cdot T) + mq) \oplus v\big),\;\; \text{shift} = 0\right). \quad \blacksquare
```

*(Under Zero-Spillover full data+parity recovery with erased parities outside $`\Omega_v`$, once all $`K`$ data shards are restored, outside erased parities are recovered via widening $`(v, q)`$ to a covering subcoset $`\mathrm{cov}_q \lt T`$, direct barycentric accumulation, a small deferred cropped bulk pass $`I(T, q_{\mathrm{out}})`$, full-$`T`$ $`h_0`$ recovery, or masked re-encoding.)*

---

## 3. Proof of Proposition 3.1 (Deferred Shear) & Portable Step 4a

### Proof of Proposition 3.1 (256 / 512 / 1024-Shard Deferred Shear)

Direct matrix multiplication over characteristic $`2`$ verifies the butterfly factorization:

```math
\begin{pmatrix} 1 & h \\ 0 & 1 \end{pmatrix} \begin{pmatrix} 1 \oplus w & w \\ 1 & 1 \end{pmatrix} = \begin{pmatrix} 1 \oplus w \oplus h & w \oplus h \\ 1 & 1 \end{pmatrix} = B^{-1}(w \oplus h).
```

Because $`\gamma = 0`$ makes $`a \mapsto \omega_a`$ and $`\bar{s}_j`$ both $`\mathbb{F}_2`$-linear, splitting $`\mathrm{shift} = H \oplus L`$ yields stage-$`j`$ twiddles $`\bar{s}_j(\omega_{H \oplus L \oplus i}) = \bar{s}_j(\omega_H) \oplus \bar{s}_j(\omega_{L \oplus i})`$, where $`h_j := \bar{s}_j(\omega_H)`$ is independent of $`i \in [0, q)`$. Thus stage $`j`$'s inverse operator factors as $`L_j(H \oplus L) = U_j(h_j) L_j(L)`$. For any higher stage $`j' \gt j`$, flipping index bit $`j`$ adds $`v_j \in V_{j'} = \ker \bar{s}_{j'}`$, leaving every stage-$`j'`$ twiddle $`\bar{s}_{j'}(\omega_{L \oplus i})`$ invariant; hence $`L_{j'}(L)`$ commutes with $`U_j(h_j)`$. Distinct shears $`U_j, U_{j'}`$ act on disjoint tensor factors and commute pairwise. Sliding all $`U_j(h_j)`$ ($`j = j_0 \dots \ell - 1`$) left past local stages and pulling $`\mathcal{U}_H = \prod_{j=j_0}^{\ell-1} U_j(\bar{s}_j(\omega_H))`$ outside the $`\alpha_L`$-weighted coset sum completes the proof.

To verify the three pure-$`\mathbb{F}_{2^8}`$ regimes on canonical `PhiLCH16` / `PhiLCH32`: by Theorem 4.1 (formalized in Lean), $`s_j(V_g) \subseteq \mathbb{F}_{2^8} \iff g - j \le 8`$. Hence:
- $`g = 8`$ (256-shard cosets): $`s_j(V_8) \subseteq \mathbb{F}_{2^8}`$ for all $`j \ge 0`$ ($`j_0 = 0`$).
- $`g = 9`$ (512-shard cosets): $`s_j(V_9) \subseteq \mathbb{F}_{2^8}`$ for all $`j \ge 1`$ ($`j_0 = 1`$, since $`s_1(u) = \alpha \in \mathbb{F}_{2^8}`$).
- $`g = 10`$ (1024-shard cosets): $`s_j(V_{10}) \subseteq \mathbb{F}_{2^8}`$ for all $`j \ge 2`$ ($`j_0 = 2`$, since $`s_1(e_1 u) = u \oplus \alpha(e_1 \oplus 1)`$ and $`s_2(e_1 u) = s_1(e_1 u)^2 \oplus s_1(e_1 u) \in \mathbb{F}_{2^8}`$). $`\blacksquare`$

### Derivation of Portable `PhiLCH16` Cropping & Direct Step 4a

Under HighRate Zero-Spillover with full parent erasure locator $`\Lambda`$ of degree $`E = e_D + e_P + (T - R)`$, Theorem 3.2 gives $`D_{\mathrm{res}}(x)\Lambda(x) = U(x) Q(x)`$ with $`\deg D_{\mathrm{res}} \lt N_{\mathrm{par}} - T`$ and $`\deg U = N_{\mathrm{par}} - T`$, so $`\deg Z_0 = \deg Q \lt E`$. Setting $`q = 2^{\lceil \log_2 E \rceil}`$, the top $`T - q`$ novel-basis coefficients of $`Z_0`$ vanish identically, so $`z = Z_0`$ is uniquely recovered from its length-$`q`$ Block-0 projection whenever $`q \lt T`$ and no Block-0 erasures require full-$`T`$ recovery. Expanding $`Z_0(\omega_i) = \bigoplus_{d=0}^{E-1} z_d \bar{X}_d(\omega_i)`$ inside Theorem 3.2's bulk formula directly yields the Step 4a matrix:

```math
P(\omega_i) = \frac{\kappa_t}{s_t(v(\mathrm{blk}(i)\, T))\,\Lambda'(\omega_i)} \bigoplus_{d=0}^{E-1} z_d \bar{X}_d(\omega_i) = \bigoplus_{d=0}^{E-1} M_{i, d} z_d, \qquad M_{i, d} = \frac{\kappa_t \bar{X}_d(\omega_i)}{s_t(v(\mathrm{blk}(i)\, T))\,\Lambda'(\omega_i)}. \quad \blacksquare
```

---

> **Navigation:** [← Prev: Ch. 3 — LCH Layouts & Quotient](03-lch-layouts-and-quotient.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 4 — 16-Bit Tower-LCH (PhiLCH16) →](04-tower-lch-philch16.md)
