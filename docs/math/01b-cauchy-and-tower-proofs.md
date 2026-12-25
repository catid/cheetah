> **Navigation:** [← Prev: Ch. 1 — RS & Towers](01-reed-solomon-and-towers.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 2 — Additive FFTs & LCH Basis →](02-additive-fft-lch-basis.md)

# Chapter 1b: Proofs of Schechter–Cauchy Inversion & 7-Point Toom-2.5

> [!NOTE]
> **Companion proofs for Chapter 1 (§1–§2):** Complete derivations of Theorem 1.1 ($`O(e^2)`$ Schechter–Cauchy inversion and $`O(e K)`$ merged repair matrix), Artin–Schreier irreducibility and Frobenius conjugation, and Proposition 2.1 (tower-native 5-const-mul 7-point Toom-2.5 forward evaluation and $`4 \times 7`$ reconstruction matrix $`M_{\mathrm{rec}}`$).

---

## 1. Proof of Theorem 1.1 (Schechter–Cauchy Inversion & Merged Repair)

Let $`C'_{r, j} = \frac{x_r (x_0 \oplus y_j)}{x_0 (x_r \oplus y_j)}`$ be the Row-0 and Column-0 Normalized Cauchy matrix on pairwise-distinct disjoint sets $`\{x_0, \dots, x_{R-1}\}`$ ($`0 \notin \{x_r\}`$) and $`\{y_0, \dots, y_{K-1}\}`$ ($`y_0 = 0`$). For erased data indices $`\mathcal{J} = \{j_0, \dots, j_{e-1}\}`$, surviving data indices $`\mathcal{S} = [0, K) \setminus \mathcal{J}`$, and surviving parity indices $`\mathcal{R} = \{r_0, \dots, r_{e-1}\}`$, recall $`A(z) = \prod_{u=0}^{e-1}(z \oplus x_{r_u})`$ and $`B(z) = \prod_{v=0}^{e-1}(z \oplus y_{j_v})`$.

1. **Closed-Form $`O(e^2)`$ Inverse:** Factor $`C'_{\mathcal{R}, \mathcal{J}} = D_R \, C_{\mathcal{R}, \mathcal{J}} \, D_C`$ with $`D_R = \mathrm{diag}(x_{r_u} / x_0)`$, $`D_C = \mathrm{diag}(x_0 \oplus y_{j_v})`$, and raw Cauchy block $`C_{u, v} = (x_{r_u} \oplus y_{j_v})^{-1}`$. For fixed $`w \in [0, e)`$, the rational function

```math
f_w(z) := \frac{B(z)}{A(z)(z \oplus y_{j_w})}
```

has degree $`-1`$ and simple poles strictly at $`\{x_{r_0}, \dots, x_{r_{e-1}}\}`$ because the factor $`(z \oplus y_{j_w})`$ cancels inside $`B(z)`$. Its partial-fraction expansion is

```math
f_w(z) = \sum_{u=0}^{e-1} \frac{B(x_{r_u})}{A'(x_{r_u})(x_{r_u} \oplus y_{j_w})(z \oplus x_{r_u})}.
```

Evaluating at $`z = y_{j_v}`$ yields $`0`$ for $`v \ne w`$ (as $`B(y_{j_v}) = 0`$) and $`B'(y_{j_w}) / A(y_{j_w})`$ for $`v = w`$. Scaling by $`A(y_{j_v}) / B'(y_{j_v})`$ proves $`(C_{\mathcal{R}, \mathcal{J}})^{-1}_{v, u} = \frac{A(y_{j_v}) B(x_{r_u})}{B'(y_{j_v}) A'(x_{r_u})(x_{r_u} \oplus y_{j_v})}`$. Left-multiplying by $`D_C^{-1}`$ and right-multiplying by $`D_R^{-1}`$ gives $`\big(C'_{\mathcal{R}, \mathcal{J}}\big)^{-1}_{v, u} = \frac{\alpha_v \beta_u}{x_{r_u} \oplus y_{j_v}}`$.

2. **Closed-Form $`O(e K)`$ Merged Repair Matrix:** For any surviving data index $`s \in \mathcal{S}`$, $`y_s`$ is disjoint from all $`x_{r_u}`$ and $`y_{j_v}`$, and

```math
M_{v, s} = \sum_{u=0}^{e-1} \frac{\alpha_v \, \beta_u}{x_{r_u} \oplus y_{j_v}} \cdot \frac{x_{r_u}(x_0 \oplus y_s)}{x_0 (x_{r_u} \oplus y_s)} = \alpha_v (x_0 \oplus y_s) \sum_{u=0}^{e-1} \frac{B(x_{r_u})}{A'(x_{r_u})(x_{r_u} \oplus y_{j_v})(x_{r_u} \oplus y_s)}.
```

The strictly proper rational function $`g_{v, s}(z) := \frac{B(z)}{A(z)(z \oplus y_{j_v})(z \oplus y_s)}`$ has degree $`-2`$ and simple poles strictly at $`\{x_{r_u}\}`$ and $`y_s`$ (the zero at $`y_{j_v}`$ cancels). Because the sum of residues of a degree-$`-2`$ rational function vanishes identically in every field,

```math
\sum_{u=0}^{e-1} \frac{B(x_{r_u})}{A'(x_{r_u})(x_{r_u} \oplus y_{j_v})(x_{r_u} \oplus y_s)} = \frac{B(y_s)}{A(y_s)(y_s \oplus y_{j_v})},
```

yielding $`M_{v, s} = \alpha_v (x_0 \oplus y_s) \frac{B(y_s)}{A(y_s)(y_{j_v} \oplus y_s)} = \frac{\alpha_v \gamma_s}{y_{j_v} \oplus y_s}`$. $`\blacksquare`$

*(Note: For small Vandermonde systems $`V_{k, j} = x_j^k`$ arising in dual-Lagrange post-solves, forming the shared product $`P(X) = \prod_{m=0}^{e-1}(X \oplus x_m)`$ in $`O(e^2)`$ and dividing out each $`X \oplus x_j`$ via $`O(e)`$ synthetic division builds $`V^{-1}`$ in $`O(e^2)`$ scalar operations.)*

---

## 2. Artin–Schreier Irreducibility, Frobenius & 7-Point Toom-2.5

### 2.1 Irreducibility & 1-XOR Frobenius in $`\mathbb{F}_{2^{16}}`$

Suppose $`u^2 + u + \alpha = 0`$ had a root $`r \in \mathbb{F}_{2^8}`$ with $`\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = 1`$. Applying the $`\mathbb{F}_2`$-linear trace gives $`\mathrm{Tr}(r^2) \oplus \mathrm{Tr}(r) \oplus \mathrm{Tr}(\alpha) = 0`$. Since squaring cyclically permutes $`\{r^{2^i}\}_{i=0}^7`$, $`\mathrm{Tr}(r^2) = \mathrm{Tr}(r)`$, yielding $`1 = 0`$, a contradiction. Thus $`u^2 + u + \alpha`$ is irreducible for all 128 trace-1 elements $`\alpha \in H_1`$. Iterating $`u^2 = u \oplus \alpha`$ eight times telescopes to

```math
u^{2^8} = u \oplus \bigoplus_{r=0}^{7} \alpha^{2^r} = u \oplus \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = u \oplus 1,
```

so $`\phi_8(a_0 + a_1 u) = (a_0 \oplus a_1) + a_1 u`$. For Karatsuba with $`(K_0, K_1, K_2) = (w_0, \alpha w_1, w_0 \oplus w_1)`$, $`r_0 = p_0 \oplus p_1 = a_0 w_0 \oplus \alpha a_1 w_1`$ and $`r_1 = p_0 \oplus p_2 = a_0 w_0 \oplus (a_0 \oplus a_1)(w_0 \oplus w_1) = a_0 w_1 \oplus a_1 w_0 \oplus a_1 w_1`$.

In the quartic step $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta)`$ with $`\beta = \alpha u`$, expanding $`\delta(\alpha u) := \bigoplus_{r=0}^7 (\alpha u)^{2^r}`$ via $`u^{2^r} = u \oplus \bigoplus_{i=0}^{r-1} \alpha^{2^i}`$ yields:

```math
\delta(\alpha u) = \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha)\, u \;\oplus\; \bigoplus_{0 \le i < r \le 7} \alpha^{2^i + 2^r}.
```

For $`\alpha = \mathtt{0x20}`$ over `0x11D` (minimal polynomial $`X^8 + X^7 + X^6 + X^5 + X^4 + X + 1`$), the quadratic elementary symmetric sum $`e_2(\alpha, \dots, \alpha^{128})`$ equals $`1`$, so $`\delta(\mathtt{0x2000}) = u \oplus 1`$ and $`\mathrm{Tr}_{\mathbb{F}_{2^{16}}/\mathbb{F}_2}(\mathtt{0x2000}) = (u \oplus 1) \oplus u = 1`$, giving $`\phi_8(v) = v \oplus u \oplus 1`$ and $`\phi_{16}(v) = \phi_8^2(v) = (v \oplus u \oplus 1) \oplus (u \oplus 1) \oplus 1 = v \oplus 1`$. $`\blacksquare`$

<a id="2-proof-of-proposition-21-7-point-toom-25-in-gf232"></a>
### 2.2 Proof of Proposition 2.1 (7-Point Toom-2.5 in $`\mathbb{F}_{2^{32}}`$)

Let $`\alpha = \mathtt{0x20}`$, $`\alpha^{-1} = \mathtt{0x6C}`$, $`\gamma = \sqrt{\alpha} = \mathtt{0x2E}`$, $`\zeta = \mathtt{0xD7}`$, and $`U(t) = \mathtt{0x6C}(t^2 + t)`$ over $`\mathbb{F}_{2^8}`$ (`0x11D`). Since $`v^2 + v = \alpha u`$, we have $`u = U(v)`$ and $`P_a(t) = a_0 + a_1 U(t) + t(a_2 + a_3 U(t))`$ satisfies $`\deg P_a \le 3`$ and $`\deg(P_a P_b) \le 6`$.

**1. 5-Const-Mul Forward Evaluation at $`\{0, 1, \infty, \mathtt{0xD7}, \mathtt{0xD6}, \mathtt{0x2E}, \mathtt{0x2F}\}`$:**
- $`t \in \{0, 1\}`$: $`U(t) = 0`$, giving $`e_0 = a_0`$ and $`e_1 = a_0 \oplus a_2`$ (**0 multiplies**).
- $`t = \infty`$: the leading $`t^3`$ coefficient is $`\mathtt{0x6C}\, a_3`$; scaling by $`\alpha = \mathtt{0x6C}^{-1}`$ sets $`e_2 = a_3`$ (**0 multiplies**, absorbing $`\mathtt{0x6C}^2 = \mathtt{0xE9}`$ into the reconstruction column of $`p_2`$).
- $`t \in \{\zeta, \zeta \oplus 1\} = \{\mathtt{0xD7}, \mathtt{0xD6}\}`$: $`t^2 + t = 1 \implies U(t) = \mathtt{0x6C}`$. Setting $`m_1 = \mathtt{0x6C}\, a_1`$, $`m_3 = \mathtt{0x6C}\, a_3`$, and $`b_z = a_2 \oplus m_3`$ yields $`e_3 = a_0 \oplus m_1 \oplus \mathtt{0xD7}\, b_z`$ and $`e_4 = e_3 \oplus b_z`$ (**3 multiplies**).
- $`t \in \{\gamma, \gamma \oplus 1\} = \{\mathtt{0x2E}, \mathtt{0x2F}\}`$: since $`\gamma^2 = \alpha`$,

```math
U(\gamma) = \alpha^{-1}(\gamma^2 \oplus \gamma) = 1 \oplus \alpha^{-1}\gamma = \mathtt{0x32}, \qquad \gamma\, U(\gamma) = \gamma \oplus \alpha^{-1}\gamma^2 = \gamma \oplus 1 = \mathtt{0x2F}.
```

Hence $`P_a(\gamma) = a_0 \oplus a_1 \oplus a_3 \oplus \mathtt{0x2E}(m_1 \oplus a_2 \oplus a_3) =: e_5`$ and $`P_a(\gamma \oplus 1) \oplus P_a(\gamma) = a_2 \oplus U(\gamma) a_3 = a_2 \oplus a_3 \oplus \mathtt{0x2E}\, m_3`$, giving $`e_6 = e_5 \oplus a_2 \oplus a_3 \oplus \mathtt{0x2E}\, m_3`$ (**2 additional multiplies**, 5 total over $`\{\mathtt{0x6C}, \mathtt{0xD7}, \mathtt{0x2E}\}`$).

**2. 7 Pointwise Inner Products & $`4 \times 7`$ Reconstruction $`M_{\mathrm{rec}}`$:** Forming $`p_k = \bigoplus_j e_k(w_{r, j}) e_k(X_j)`$ ($`0 \le k \le 6`$) costs **7 byte multiplies per source–output pair**. Writing $`p_{01} = p_0 \oplus p_1`$, $`p_{34} = p_3 \oplus p_4`$, and $`p_{56} = p_5 \oplus p_6`$, Lagrange interpolation modulo $`U(t)^2 + U(t) + \mathtt{0x20}`$ over `0x11D` yields:

```math
\begin{aligned}
c_0 &= \mathtt{0xBD}\, p_0 \oplus \mathtt{0x89}\, p_2 \oplus \mathtt{0x03}\, p_3 \oplus \mathtt{0x67}\, p_4 \oplus \mathtt{0xBE}\, p_5 \oplus \mathtt{0x66}\, p_6, \\
c_1 &= \mathtt{0x2E}\, p_0 \oplus \mathtt{0x69}\, p_2 \oplus \mathtt{0x4D}\, p_3 \oplus \mathtt{0xF4}\, p_4 \oplus \mathtt{0x19}\, p_5 \oplus \mathtt{0x8E}\, p_6, \\
c_2 &= \mathtt{0xBD}\, p_{01} \oplus \mathtt{0x64}\, p_{34} \oplus \mathtt{0xD8}\, p_{56}, \\
c_3 &= \mathtt{0x2E}\, p_{01} \oplus \mathtt{0xB9}\, p_{34} \oplus \mathtt{0x97}\, p_{56}.
\end{aligned}
```

Because $`t \mapsto t \oplus 1`$ leaves $`U(t)`$ invariant while shifting $`P(t)`$ by $`a_2 + a_3 U(t)`$, the odd-part sums $`(p_{01}, p_{34}, p_{56})`$ isolate $`(c_2, c_3)`$ directly (3 + 3 multiplies), while $`(c_0, c_1)`$ require 6 + 6 multiplies, totaling **18 constant-multiply terms** amortized once per output strip. In `PreparedRepairPlan` (§4.6), the 7 scalar evaluation planes $`e_k(w_{r, j})`$ are precomputed and packed into 8-output groups once before iterating over payload strips. $`\blacksquare`$

---

> **Navigation:** [← Prev: Ch. 1 — RS & Towers](01-reed-solomon-and-towers.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 2 — Additive FFTs & LCH Basis →](02-additive-fft-lch-basis.md)
