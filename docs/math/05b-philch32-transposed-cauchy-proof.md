> **Navigation:** [← Prev: Ch. 5 — 32-Bit Tower-LCH (PhiLCH32)](05-tower-lch-philch32.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 6 — Shard-EC Duals & Syndromes →](06-shard-ec-syndromes.md)

# Chapter 5b: Complete Proof of Theorem 4.3 (Transposed Product-Tree Inverse Cauchy)

> [!NOTE]
> **Companion proof for Chapter 5 (§4.7):** Complete three-part proof of Theorem 4.3 — exact target magnitude recovery for bulk and Block-0 spillover targets, 1-column characteristic-2 squaring derivative normalization, and $`O(q \log q + b \log^2 b)`$ recursive restriction via shift-interpolation involution symmetry.

---

## Proof of Theorem 4.3

Recall the setting of [Chapter 5 §4.7](05-tower-lch-philch32.md#thm-transposed-cauchy): an unshifted unit-derivative Cantor domain ($`\gamma = 0, \rho_j = \kappa_j = 1`$), target data coordinates $`E = \{x_0, \dots, x_{b-1}\}`$, aligned Block-0 subcoset $`\Omega_v = \omega_v \oplus V_\ell`$ ($`q = 2^\ell`$, $`b \le q \le T`$), clean observed parity points $`O \subseteq \Omega_v`$ ($`\lvert O \rvert \ge b`$, $`O \cap E = \emptyset`$), and monic polynomials

```math
P(x) = \prod_{i=0}^{b-1}(x \oplus x_i), \qquad D(x) = \prod_{u \in O}(x \oplus u), \qquad C(x) = \prod_{w \in \Omega_v \setminus O}(x \oplus w), \qquad D(x) C(x) = s_\ell(x \oplus \omega_v).
```

### Part 1: Exact Target Magnitude Recovery (Uniform Bulk & Spillover)

On every clean observed parity point $`u \in O`$, the unified scaled-Cauchy relation ([Ch. 6 §5.3](06-shard-ec-syndromes.md#sec-5-3)) gives

```math
R_u = \sum_{j=0}^{b-1} \frac{\mathrm{tf}(x_j)\, E_j}{u \oplus x_j},
```

where $`\mathrm{tf}(x_i) = s_t(x_i)`$ under HighRate Zero-Spillover, and under HighRate Spillover $`\mathrm{tf}(x_i) = s_t(x_i) / Q_d(x_i)`$ on bulk data shards and $`\mathrm{tf}(x_i) = 1 / Q_d'(x_i)`$ on Block-0 spillover data shards (matching §5.3's column factor $`C(d)`$, with normalized residual $`R_u = h_0(u) \oplus P_{\mathrm{code}}(u)`$ in Alg 5 or $`R_u = \mathrm{Syn}[r] / R(r)`$ in Shard-EC HighRate Path B).

Define the polynomial

```math
H(t) := P(t) \sum_{j=0}^{b-1} \frac{\mathrm{tf}(x_j)\, E_j}{t \oplus x_j}.
```

Then $`\deg H \le b - 1 < \lvert O \rvert = \deg D`$, $`H(u) = P(u) R_u`$ on every $`u \in O`$ (since $`O \cap E = \emptyset`$), and $`H(x_i) = P'(x_i) \mathrm{tf}(x_i) E_i`$ on every $`x_i \in E`$. Differentiating $`D(t) C(t) = s_\ell(t \oplus \omega_v)`$ with $`s'_\ell \equiv 1`$ at any root $`u \in O`$ of $`D`$ yields $`D'(u) C(u) = 1 \implies 1 / D'(u) = C(u)`$. Lagrange-interpolating $`H(t)`$ on the $`\lvert O \rvert`$ roots of $`D`$ and evaluating at $`x_i \in E`$ gives:

```math
P'(x_i)\, \mathrm{tf}(x_i)\, E_i = H(x_i) = D(x_i) \sum_{u \in O} \frac{R_u C(u) P(u)}{u \oplus x_i} = D(x_i)\, (U^\top \eta^{\mathrm{pay}})_i.
```

Because this expression never divides by $`C(x_i)`$, it holds uniformly for every target $`x_i \in E`$ disjoint from $`O`$ — including both bulk data targets and Block-0 spillover data targets (inside or outside $`\Omega_v`$).

### Part 2: 1-Column Characteristic-2 Derivative Normalization

Set $`\eta_u^{(0)} := \sqrt{C(u) / P(u)}`$ on $`u \in O`$ ($`0`$ outside $`O`$), computed via recursive 1-multiply tower square root. Using $`C(u) = 1 / D'(u)`$ and applying Freshman's Dream in characteristic $`2`$:

```math
\Big(\big(U^\top \eta^{(0)}\big)_i\Big)^2 = \sum_{u \in O} \frac{C(u)}{P(u)} \cdot \frac{P(u)^2}{(u \oplus x_i)^2} = \sum_{u \in O} \frac{P(u)}{D'(u)\,(u \oplus x_i)^2}.
```

Consider the rational function $`r(t) := \frac{P(t)}{D(t)(t \oplus x_i)^2}`$. Since $`P(x_i) = 0`$, write $`P(t) = (t \oplus x_i) Q(t)`$ with $`Q(x_i) = P'(x_i)`$, giving $`r(t) = \frac{Q(t)}{D(t)(t \oplus x_i)}`$. Because $`\deg Q = b - 1 < \lvert O \rvert = \deg(D(t)(t \oplus x_i)) - 1`$ (as $`\lvert O \rvert \ge b`$), $`r(t)`$ has degree $`\le -2`$, so the sum of its residues over $`\mathbb{F}`$ vanishes identically. Its poles are simple at $`t = u \in O`$ with residue $`\frac{P(u)}{D'(u)(u \oplus x_i)^2}`$ and simple at $`t = x_i`$ with residue $`\frac{Q(x_i)}{D(x_i)} = \frac{P'(x_i)}{D(x_i)}`$. In characteristic $`2`$, equating the residue sum to zero establishes:

```math
\Big(\big(U^\top \eta^{(0)}\big)_i\Big)^2 = \sum_{u \in O} \frac{P(u)}{D'(u)\,(u \oplus x_i)^2} = \frac{P'(x_i)}{D(x_i)}.
```

### Part 3: Recursive $`O(q \log q + b \log^2 b)`$ Product-Tree Evaluation via Shift-Interpolation Symmetry

At an internal tree node with parent grid $`\Omega = \omega_v \oplus V_{k_g}`$ ($`g = 2^{k_g}`$), split $`E = E_L \sqcup E_R`$ ($`P = P_L P_R`$) into balanced halves with child grid sizes $`f_L = 2^{k_L} := 2^{\lceil \log_2 \lvert E_L \rvert \rceil}`$ and $`f_R = 2^{k_R} := 2^{\lceil \log_2 \lvert E_R \rvert \rceil}`$ ($`f_L, f_R \mid g`$).

For any $`x_i \in E_L`$, the quotient $`h(u) := P_L(u) / (u \oplus x_i)`$ has degree $`\lvert E_L \rvert - 1 < f_L`$. Thus its evaluations on every subcoset $`\omega_{v \oplus \delta} \oplus V_{k_L}`$ ($`f_L \mid \delta`$) satisfy $`h|_\delta = M_\delta h|_0`$, where $`M_0 = I_{f_L}`$ and $`M_\delta := F_{f_L}(v \oplus \delta) I_{f_L}(v)`$ for $`\delta \in \{f_L, 2 f_L, \dots, g - f_L\}`$. By unit-derivative Lagrange interpolation on $`\omega_v \oplus V_{k_L}`$ ($`\gamma = 0`$), entry $`(r, s)`$ of $`M_\delta`$ ($`\delta \ne 0`$) is:

```math
(M_\delta)_{r, s} = \frac{s_{k_L}(\omega_{v \oplus \delta \oplus r} \oplus \omega_v)}{\omega_{v \oplus \delta \oplus r} \oplus \omega_{v \oplus s}} = \frac{s_{k_L}(\omega_\delta)}{\omega_\delta \oplus \omega_{r \oplus s}} = (M_\delta)_{s, r} = \big(F_{f_L}(v)\, I_{f_L}(v \oplus \delta)\big)_{s, r}.
```

Hence $`M_\delta^\top = F_{f_L}(v) I_{f_L}(v \oplus \delta)`$ identically (in fact $`M_\delta = M_\delta^\top = M_\delta^{-1}`$ is a symmetric involution). Taking the adjoint in $`(U^\top \eta)_i = \sum_\delta \langle (\eta P_R)|_\delta,\; M_\delta h|_0 \rangle = \langle \sum_\delta M_\delta^\top (\eta P_R)|_\delta,\; h|_0 \rangle`$ and factoring $`F_{f_L}(v)`$ outside the $`\delta \ge f_L`$ sum gives the exact restriction formula of Theorem 4.3(3). Because $`P_L`$ is monic of degree $`\lvert E_L \rvert \le f_L`$, sibling evaluations extend from $`f_L`$ to $`g`$ via $`F_{f_L}(v \oplus \delta) I_{f_L}(v)`$ (XORing $`s_{k_L}(\omega_\delta)`$ when $`\lvert E_L \rvert = f_L`$). Under balanced splits, the root shrinks $`q \to O(b)`$ in $`O(q \log b) \le O(q \log q)`$ operations, and the remaining $`O(\log b)`$ levels sum to $`O(b \log^2 b)`$ operations for both sibling extension and $`U^\top`$ evaluation. $`\blacksquare`$

---

> **Navigation:** [← Prev: Ch. 5 — 32-Bit Tower-LCH (PhiLCH32)](05-tower-lch-philch32.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 6 — Shard-EC Duals & Syndromes →](06-shard-ec-syndromes.md)
