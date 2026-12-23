> **Navigation:** [← Prev: Ch. 5 — 32-Bit Tower-LCH (PhiLCH32)](05-tower-lch-philch32.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 6 — Shard-EC Duals & Syndromes →](06-shard-ec-syndromes.md)

# Chapter 5b: Proofs for `PhiLCH32` Transposed Cauchy ($`U^\top`$) & Coupled-Projection Group-Loss Rank

> [!NOTE]
> **Companion proofs for Chapter 5 (§4.7):**
> 1. Three-part proof of Theorem 4.3 — bulk/spillover target recovery, 1-column char-2 squaring derivative normalization, and $`O(q \log q + b \log^2 b)`$ shift-interpolation restriction.
> 2. Coupled-projection group-loss theory ($`q \le 2048`$): Check-Overlap Ceiling (Theorem 4.4), Binary Additive-Subspace Group-Loss Rank via $`(I \oplus \tau_g)^2 = 0`$ (Theorem 4.5), and per-mask `0x11D` witnesses.

---

## 1. Proof of Theorem 4.3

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

Then $`\deg H \le b - 1 \lt \lvert O \rvert = \deg D`$, $`H(u) = P(u) R_u`$ on every $`u \in O`$ (since $`O \cap E = \emptyset`$), and $`H(x_i) = P'(x_i) \mathrm{tf}(x_i) E_i`$ on every $`x_i \in E`$. Differentiating $`D(t) C(t) = s_\ell(t \oplus \omega_v)`$ with $`s'_\ell \equiv 1`$ at any root $`u \in O`$ of $`D`$ yields $`D'(u) C(u) = 1 \implies 1 / D'(u) = C(u)`$. Lagrange-interpolating $`H(t)`$ on the $`\lvert O \rvert`$ roots of $`D`$ and evaluating at $`x_i \in E`$ gives:

```math
P'(x_i)\, \mathrm{tf}(x_i)\, E_i = H(x_i) = D(x_i) \sum_{u \in O} \frac{R_u C(u) P(u)}{u \oplus x_i} = D(x_i)\, (U^\top \eta^{\mathrm{pay}})_i.
```

Because this expression never divides by $`C(x_i)`$, it holds uniformly for every target $`x_i \in E`$ disjoint from $`O`$ — including both bulk data targets and Block-0 spillover data targets (inside or outside $`\Omega_v`$).

### Part 2: 1-Column Characteristic-2 Derivative Normalization

Set $`\eta_u^{(0)} := \sqrt{C(u) / P(u)}`$ on $`u \in O`$ ($`0`$ outside $`O`$), computed via recursive 1-multiply tower square root. Using $`C(u) = 1 / D'(u)`$ and applying Freshman's Dream in characteristic $`2`$:

```math
\Big(\big(U^\top \eta^{(0)}\big)_i\Big)^2 = \sum_{u \in O} \frac{C(u)}{P(u)} \cdot \frac{P(u)^2}{(u \oplus x_i)^2} = \sum_{u \in O} \frac{P(u)}{D'(u)\,(u \oplus x_i)^2}.
```

Consider the rational function $`r(t) := \frac{P(t)}{D(t)(t \oplus x_i)^2}`$. Since $`P(x_i) = 0`$, write $`P(t) = (t \oplus x_i) Q(t)`$ with $`Q(x_i) = P'(x_i)`$, giving $`r(t) = \frac{Q(t)}{D(t)(t \oplus x_i)}`$. Because $`\deg Q = b - 1 \lt \lvert O \rvert = \deg(D(t)(t \oplus x_i)) - 1`$ (as $`\lvert O \rvert \ge b`$), $`r(t)`$ has degree $`\le -2`$, so the sum of its residues over $`\mathbb{F}`$ vanishes identically. Its poles are simple at $`t = u \in O`$ with residue $`\frac{P(u)}{D'(u)(u \oplus x_i)^2}`$ and simple at $`t = x_i`$ with residue $`\frac{Q(x_i)}{D(x_i)} = \frac{P'(x_i)}{D(x_i)}`$. In characteristic $`2`$, equating the residue sum to zero establishes:

```math
\Big(\big(U^\top \eta^{(0)}\big)_i\Big)^2 = \sum_{u \in O} \frac{P(u)}{D'(u)\,(u \oplus x_i)^2} = \frac{P'(x_i)}{D(x_i)}.
```

### Part 3: Recursive $`O(q \log q + b \log^2 b)`$ Product-Tree Evaluation via Shift-Interpolation Symmetry

At an internal tree node with parent grid $`\Omega = \omega_v \oplus V_{k_g}`$ ($`g = 2^{k_g}`$), split $`E = E_L \sqcup E_R`$ ($`P = P_L P_R`$) into balanced halves with child grid sizes $`f_L = 2^{k_L} := 2^{\lceil \log_2 \lvert E_L \rvert \rceil}`$ and $`f_R = 2^{k_R} := 2^{\lceil \log_2 \lvert E_R \rvert \rceil}`$ ($`f_L, f_R \mid g`$).

For any $`x_i \in E_L`$, the quotient $`h(u) := P_L(u) / (u \oplus x_i)`$ has degree $`\lvert E_L \rvert - 1 \lt f_L`$. Thus its evaluations on every subcoset $`\omega_{v \oplus \delta} \oplus V_{k_L}`$ ($`f_L \mid \delta`$) satisfy $`h|_\delta = M_\delta h|_0`$, where $`M_0 = I_{f_L}`$ and $`M_\delta := F_{f_L}(v \oplus \delta) I_{f_L}(v)`$ for $`\delta \in \{f_L, 2 f_L, \dots, g - f_L\}`$. By unit-derivative Lagrange interpolation on $`\omega_v \oplus V_{k_L}`$ ($`\gamma = 0`$), entry $`(r, s)`$ of $`M_\delta`$ ($`\delta \ne 0`$) is:

```math
(M_\delta)_{r, s} = \frac{s_{k_L}(\omega_{v \oplus \delta \oplus r} \oplus \omega_v)}{\omega_{v \oplus \delta \oplus r} \oplus \omega_{v \oplus s}} = \frac{s_{k_L}(\omega_\delta)}{\omega_\delta \oplus \omega_{r \oplus s}} = (M_\delta)_{s, r} = \big(F_{f_L}(v)\, I_{f_L}(v \oplus \delta)\big)_{s, r}.
```

Hence $`M_\delta^\top = F_{f_L}(v) I_{f_L}(v \oplus \delta)`$ identically (in fact $`M_\delta = M_\delta^\top = M_\delta^{-1}`$ is a symmetric involution). Taking the adjoint in $`(U^\top \eta)_i = \sum_\delta \langle (\eta P_R)|_\delta,\; M_\delta h|_0 \rangle = \langle \sum_\delta M_\delta^\top (\eta P_R)|_\delta,\; h|_0 \rangle`$ and factoring $`F_{f_L}(v)`$ outside the $`\delta \ge f_L`$ sum gives the exact restriction formula of Theorem 4.3(3). Because $`P_L`$ is monic of degree $`\lvert E_L \rvert \le f_L`$, sibling evaluations extend from $`f_L`$ to $`g`$ via $`F_{f_L}(v \oplus \delta) I_{f_L}(v)`$ (XORing $`s_{k_L}(\omega_\delta)`$ when $`\lvert E_L \rvert = f_L`$). Under balanced splits, the root shrinks $`q \to O(b)`$ in $`O(q \log b) \le O(q \log q)`$ operations, and the remaining $`O(\log b)`$ levels sum to $`O(b \log^2 b)`$ operations for both sibling extension and $`U^\top`$ evaluation. $`\blacksquare`$

---

<a id="sec-ch-t2-proof"></a>
## 2. Coupled Projections, Check-Overlap Ceiling & Binary Additive-Subspace Group-Loss Rank

Pairing a main $`\mathbb{F}_2`$-linear projection $`\phi = L_W`$ ($`\lvert W \rvert = R/q`$, $`q`$ checks) with a side projection $`\beta = L_U`$ ($`\lvert U \rvert = R/P`$, $`P`$ checks) inside $`V_r`$ ($`R = 2^r \gg q`$) requires bounding $`\beta`$'s incremental rank ceiling and characterizing nonsingularity across structured coset-loss patterns.

### 2.1 Coupled Schur Complement & Check-Overlap Information Ceiling

Over a binary finite field $`\mathbb{F} = \mathbb{F}_{2^m}`$, let $`W, U \subset \mathbb{F}`$ be $`\mathbb{F}_2`$-subspaces of dimensions $`d_W, d_U`$ inside an active parity space $`V_r`$ ($`\lvert V_r \rvert = R = 2^r`$), with $`q = R / \lvert W \rvert`$ and $`P = R / \lvert U \rvert`$. Define the coupled parity-check subspaces:

```math
\mathcal{V}_W := \mathrm{span}_{\mathbb{F}}\!\big\{\phi(x)^j : 0 \le j < q\big\}, \qquad
\mathcal{V}_U := \mathrm{span}_{\mathbb{F}}\!\big\{\beta(x)^k : 0 \le k < P\big\},
```

where $`\phi(x) = L_W(x) := \prod_{w \in W}(x \oplus w)`$ and $`\beta(x) = L_U(x) := \prod_{u \in U}(x \oplus u)`$. On $`E = q + s`$ erased positions ($`s \le P`$, so the coupled check matrix is **rectangular** $`(q + P) \times (q + s)`$ whenever $`s \lt P`$, e.g., $`1088 \times 1040`$ at $`q = 1024, P = 64, E = 1040`$) partitioned into a $`q`$-column main pivot block $`A`$ (invertible when main-projection images are distinct) and $`s`$ excess columns, writing $`M = \begin{pmatrix} A & B \\ H & J \end{pmatrix}`$ with $`C := A^{-1} B`$ yields the rectangular $`P \times s`$ characteristic-2 Schur complement:

```math
S := J \oplus H C \in \mathbb{F}^{P \times s}, \qquad \mathrm{rank}\!\begin{pmatrix} A & B \\ H & J \end{pmatrix} = q + \mathrm{rank}(S).
```

**Theorem 4.4 (Check-Overlap Information Ceiling).** *For any two $`\mathbb{F}_2`$-linear subspace projections $`\phi = L_W`$ and $`\beta = L_U`$ on $`V_r`$ with $`\lvert W \rvert = R/q`$ and $`\lvert U \rvert = R/P`$, the intersection of their parity-check function spaces on $`V_r`$ has exact dimension:*

```math
\dim_{\mathbb{F}}\big(\mathcal{V}_W \cap \mathcal{V}_U\big) = \frac{R}{\lvert W + U \rvert} = \frac{P \cdot \lvert W \cap U \rvert}{\lvert W \rvert},
```

*so adding the $`P`$-row side projection $`\beta`$ increases total parity-check rank over $`\mathcal{V}_W`$ by at most:*

```math
\Delta_{\max} = \dim_{\mathbb{F}}\big(\mathcal{V}_W + \mathcal{V}_U\big) - q = P\left(1 - \frac{\lvert W \cap U \rvert}{\lvert W \rvert}\right).
```

*Proof:* Because $`\mathcal{V}_W`$ consists of all functions on $`V_r`$ constant on $`W`$-cosets (dimension $`R / \lvert W \rvert = q`$) and $`\mathcal{V}_U`$ consists of all functions constant on $`U`$-cosets (dimension $`R / \lvert U \rvert = P`$), a function lies in $`\mathcal{V}_W \cap \mathcal{V}_U`$ if and only if it is invariant under translation by both $`W`$ and $`U`$ — equivalently, constant on every coset of $`W + U`$. The number of distinct $`(W + U)`$-cosets in $`V_r`$ is $`R / \lvert W + U \rvert`$. By the subspace dimension formula $`\lvert W + U \rvert = \lvert W \rvert \cdot \lvert U \rvert / \lvert W \cap U \rvert`$, we obtain $`R / \lvert W + U \rvert = (R / \lvert U \rvert) \cdot (\lvert W \cap U \rvert / \lvert W \rvert) = P \cdot \lvert W \cap U \rvert / \lvert W \rvert`$. Subtracting from $`\dim \mathcal{V}_U = P`$ gives $`\Delta_{\max} = P(1 - \lvert W \cap U \rvert / \lvert W \rvert)`$. $`\blacksquare`$

> **Consequence (Why Acyclicity Alone Is Insufficient):** Even with zero short cycles in the $`(W, U)`$-coset erasure hypergraph, $`\mathrm{rank}(S) \le \Delta_{\max}`$. Since $`W + U \subseteq V_r`$ ($`\lvert V_r \rvert = R = 2^r`$), $`\lvert W \rvert = R/q`$ and $`\lvert U \rvert = R/P`$ force $`\lvert W \cap U \rvert = \lvert W \rvert \cdot \lvert U \rvert / \lvert W + U \rvert \ge \max(1,\; R / (q P))`$. Trivial overlap $`W \cap U = \{0\}`$ (giving $`\Delta_{\max} = P(1 - q/R)`$) is achievable for subspaces $`W, U \subseteq V_r`$ of sizes $`R/q, R/P`$ iff $`R \le q P`$, whereas attaining the $`P - 1`$ incremental-rank ceiling ($`\dim_{\mathbb{F}}(\mathcal{V}_W \cap \mathcal{V}_U) = 1`$, constant-only overlap) holds iff $`W + U = V_r`$ (achievable iff $`R \ge q P`$, where $`\lvert W \cap U \rvert = R / (q P)`$; both are simultaneously achievable iff $`R = q P`$; for fixed $`W, U`$, both hold iff $`V_r = W \oplus U`$).

### 2.2 Binary Additive-Subspace Group-Loss Rank Theorem

Now suppose erasures occur as $`m`$ aligned cosets of an $`\mathbb{F}_2`$-subspace $`T \subset \mathbb{F}`$ of size $`t = \lvert T \rvert = 2^d`$ ($`t \mid q`$ and $`t \mid P`$):

```math
\mathcal{E} = \bigsqcup_{i=1}^{m} (c_i \oplus T), \qquad E = \lvert\mathcal{E}\rvert = m t,
```

with $`\mathbb{F}_2`$-linear main projection $`\phi = L_W`$ ($`\dim W = d_W`$, $`q`$ rows) and side projection $`\beta = L_U`$ (or $`\beta_s(x) = b_s \cdot \psi(x)`$, $`P`$ rows), forming the rectangular $`(q + P) \times m t`$ coupled evaluation rows $`\{\phi(x)^j : 0 \le j \lt q\} \cup \{\beta(x)^k : 0 \le k \lt P\}`$.

**Theorem 4.5 (Binary Additive-Subspace Group-Loss Rank Reduction via $`(I \oplus \tau_g)^2 = 0`$ ).** *Let $`T \subset \mathbb{F}`$ be an $`\mathbb{F}_2`$-subspace of size $`t = 2^d`$, and $`\mathcal{E} = \bigsqcup_{i=1}^{m}(c_i \oplus T)`$ be $`m`$ distinct $`T`$-cosets. For $`g \in T`$, define $`(\tau_g \mathbf{v})_{c_i \oplus h} := v_{c_i \oplus h \oplus g}`$ on $`\mathbb{F}^{\mathcal{E}}`$. For any linear system $`M \mathbf{v} = \mathbf{0}`$ whose rows span a $`T`$-translation-invariant evaluation space $`\mathcal{F}`$ (including coupled polynomial rows $`\phi(x)^j, \beta(x)^k`$ of $`\mathbb{F}_2`$-linear maps, so $`M \tau_g = A_g M`$), let $`K := \ker(M)`$ and $`K^T := \{\mathbf{v} \in K : \tau_g \mathbf{v} = \mathbf{v}\;\forall g \in T\}`$. Then:*

1. **Unipotent Characteristic-2 Fixed-Point Equivalence:** *Every translation satisfies $`\tau_g^2 = I \implies (I \oplus \tau_g)^2 = 0`$. Consequently, $`K \ne \{\mathbf{0}\} \iff K^T \ne \{\mathbf{0}\}`$: any nonzero nullspace vector guarantees a nonzero group-constant nullspace vector.*
2. **Projection Kernel Dichotomy on $`K^T`$:** *For any $`\mathbb{F}_2`$-linear map $`\phi = L_W`$, write $`B := \phi(T)`$ ($`\lvert B \rvert = \lvert T \rvert / \lvert W \cap T \rvert`$) and $`L_B(z) := \prod_{b \in B}(z \oplus b)`$. On any group-constant vector $`\mathbf{v} \in K^T`$ (constant value $`w_i`$ on coset $`c_i \oplus T`$):*
   - *If $`W \cap T \ne \{0\}`$, then every fiber sum $`\bigoplus_{h \in T} \phi(c_i \oplus h)^j`$ repeats every image value an even number ($`\lvert W \cap T \rvert`$) of times in characteristic $`2`$, so **every** row $`\phi(x)^j`$ vanishes identically on $`K^T`$ ($`\sum_{x \in \mathcal{E}} \phi(x)^j v_x = 0`$). Thus any projection with $`W \cap T \ne \{0\}`$ contributes zero rank against group-constant losses.*
   - *If $`W \cap T = \{0\}`$, then $`\lvert B \rvert = t`$ and $`L_B(\phi(x)) = L_{W+T}(x)`$ takes the constant value $`y_i := L_{W+T}(c_i)`$ across $`c_i \oplus T`$. Expanding each polynomial of degree $`\lt q`$ uniquely as $`Z^j L_B(Z)^k`$ ($`0 \le j \lt t`$, $`0 \le k \lt q/t`$), every row with $`j \lt t - 1`$ sums to $`0`$ over $`B`$, while the top-degree trace row $`j = t - 1`$ yields the nonzero constant $`c_B := \bigoplus_{b \in B} b^{t-1} \ne 0`$, collapsing the $`q`$-row block identically to the $`(q/t)`$-row reduced Vandermonde block $`[y_i^k]_{0 \le k \lt q/t}`$:*

```math
\sum_{x \in c_i \oplus T} \phi(x)^{t - 1} L_B\!\big(\phi(x)\big)^k = c_B \, L_{W+T}(c_i)^k \qquad \big(0 \le k < q/t\big).
```

3. **Exact Rank Lifting ($`r_{\mathrm{full}} \times m t \iff r_{\mathrm{red}} \times m`$ Rectangular Group System):** *When each coupled projection $`\phi_\nu = L_{W_\nu}`$ ($`q_\nu`$ rows, $`t \mid q_\nu`$) satisfies $`W_\nu \cap T = \{0\}`$, the rectangular $`r_{\mathrm{full}} \times m t`$ full erasure matrix $`M`$ ($`r_{\mathrm{full}} = \sum_\nu q_\nu = q + P`$) has full column rank $`m t`$ if and only if the compressed rectangular $`r_{\mathrm{red}} \times c_{\mathrm{red}}`$ group-constant system ($`r_{\mathrm{red}} = \sum_\nu q_\nu / t = q/t + P/t`$ rows — $`q/t`$ from $`\phi`$ plus $`P/t`$ from $`\beta`$ — on the $`c_{\mathrm{red}} = m`$ coset representatives $`L_{W_\nu + T}(c_i)`$) has full column rank $`m`$, reducing verification from $`(q + P) \times m t`$ to $`(q/t + P/t) \times m`$ with zero approximation.*

*Proof:*
- *(1)* Pick a basis $`g_1, \dots, g_d`$ of $`T`$. Because $`x \mapsto x \oplus g_r`$ is a bijection on each $`T`$-coset and the row evaluation space $`\mathcal{F}`$ is closed under $`f \mapsto (y \mapsto f(y \oplus g_r))`$ (since $`L_W(y \oplus g_r) = L_W(y) \oplus L_W(g_r)`$ preserves polynomial degree $`\lt q`$), each column-shifted row $`(M \tau_{g_r})_{a, y} = f_a(y \oplus g_r)`$ lies in the row span of $`M`$; thus there exists a row transformation matrix $`A_{g_r}`$ satisfying $`M \tau_{g_r} = A_{g_r} M`$, so $`\mathbf{v} \in K \implies M(\tau_{g_r} \mathbf{v}) = A_{g_r}(M \mathbf{v}) = \mathbf{0}`$ and $`K`$ is $`\tau_{g_r}`$-invariant. Moreover $`\{\tau_{g_r}\}`$ pairwise commute and satisfy $`\tau_{g_r}^2 = I`$, so $`N_r := I \oplus \tau_{g_r}`$ is nilpotent of index $`2`$ ($`N_r^2 = I \oplus 2\tau_{g_r} \oplus \tau_{g_r}^2 = 0`$ in characteristic $`2`$). Inductively along $`r = 1, \dots, d`$: given any nonzero $`\mathbf{v} \in K \cap \bigcap_{j \lt r} \ker(N_j)`$, either $`N_r \mathbf{v} = \mathbf{0}`$ (keep $`\mathbf{v}`$) or $`\mathbf{v}' := N_r \mathbf{v} \ne \mathbf{0}`$, which satisfies $`N_r \mathbf{v}' = N_r^2 \mathbf{v} = \mathbf{0}`$ and $`N_j \mathbf{v}' = N_r N_j \mathbf{v} = \mathbf{0}`$ for all $`j \lt r`$. After $`d`$ steps we obtain a nonzero $`\mathbf{v}^* \in K^T`$. The converse $`K^T \ne \{0\} \Rightarrow K \ne \{0\}`$ is trivial.
- *(2)* On coset $`c_i \oplus T`$, $`\phi(c_i \oplus h) = \phi(c_i) \oplus \phi(h)`$. If $`W \cap T \ne \{0\}`$, every fiber of $`\phi|_T`$ has even cardinality $`\lvert W \cap T \rvert \ge 2`$, so every sum over $`T`$ cancels pairwise in characteristic $`2`$. If $`W \cap T = \{0\}`$, $`\phi|_T`$ is injective onto the $`t`$-element subspace $`B = \phi(T)`$. Because $`L_B(z) = \prod_{b \in B}(z \oplus b)`$ is $`\mathbb{F}_2`$-linear of degree $`t`$, $`L_B(\phi(c_i) \oplus b) = L_B(\phi(c_i)) = L_{W+T}(c_i)`$ is constant on $`b \in B`$. By Lagrange interpolation on $`B`$ (using $`L_B'(z) \equiv \kappa_B \ne 0`$), $`\bigoplus_{b \in B} b^j = 0`$ for every $`0 \le j \lt t - 1`$ while $`\bigoplus_{b \in B} b^{t-1} = \kappa_B =: c_B \ne 0`$ (since $`1 = [Z^{t-1}] \sum_{b \in B} b^{t-1} \frac{L_B(Z)}{\kappa_B (Z \oplus b)} = \kappa_B^{-1} \bigoplus_{b \in B} b^{t-1}`$). Applying this to the basis $`\{Z^j L_B(Z)^k\}`$ of $`\mathbb{F}[Z]_{\lt q}`$ kills all $`j \lt t - 1`$ rows and leaves the exact $`(q/t)`$-row Vandermonde system on $`y_i = L_{W+T}(c_i)`$.
- *(3)* Immediate from (1) and (2): $`\ker(M) = \{0\} \iff K^T = \{0\} \iff`$ the reduced $`m`$-column system on $`K^T`$ has trivial kernel. $`\blacksquare`$

### 2.3 Per-Mask `0x11D` Group-Loss Witnesses ($`q \in \{512, 1024, 2048\}`$)

Computing the side-projection multiplier $`b_s \in \mathbb{F}_{2^{16}}`$ natively over Cheetah's `0x11D` tower ($`\alpha = \mathtt{0x20}`$, $`\mathrm{cb}_8 = [\mathtt{0x01}, \mathtt{0xD7}, \mathtt{0x4E}, \mathtt{0x0A}, \mathtt{0xC5}, \mathtt{0x48}, \mathtt{0x09}, \mathtt{0xFA}]`$; computed directly in `0x11D` since $`T_8(\mathtt{0x20}) = \mathtt{0x33} \ne \mathtt{0x20}`$) yields full-rank witnesses on the tested canonical $`(q, t)`$ coset masks:

| Main Size $`q`$ | Group Size $`t`$ | Certified Loss Ratio $`m / M`$ | `0x11D` Fast $`b_s`$ Certificate | `0x11D` Explicit $`b_s`$ Certificate |
| :---: | :---: | :---: | :---: | :---: |
| `512` | `8` | `65 / 128` | `0x24FF` | `0x000B` |
| `512` | `16` | `33 / 64` | `0x335E` | `0x0099` |
| `512` | `32` | `17 / 32` | `0x342F` | `0x0045` |
| `512` | `64` | `9 / 16` | `0xB205` | `0x0045` |
| `1024` | `16` | `65 / 128` | **`0xC2D4`** | `0x0098` |
| `1024` | `32` | `33 / 64` | `0x74C8` | `0x0044` |
| `1024` | `64` | `17 / 32` | `0x68AE` | `0x0044` |
| `2048` | `32` | `65 / 128` | `0xD291` | `0x00D7` |

- **Per-Mask Rectangular Rank-Reduction Leverage & Witness Scope:** For any fixed $`m`$-coset mask $`\mathcal{E} = \bigsqcup_{i=1}^{m}(c_i \oplus T)`$ (and its $`T`$-coset translation orbit), Theorem 4.5 compresses the rectangular $`r_{\mathrm{full}} \times c_{\mathrm{full}} = (q + P) \times m t`$ full erasure rank check into an exact rectangular $`r_{\mathrm{red}} \times c_{\mathrm{red}} = (q/t + P/t) \times m`$ reduced-group check on $`\{c_1, \dots, c_m\}`$ (e.g., $`1088 \times 1040 \to 68 \times 65`$ at $`(q, P, t, m) = (1024, 64, 16, 65)`$). Because both row and column dimensions divide by $`t`$, rectangular Gaussian-elimination cost drops from $`\mathcal{O}\big(r_{\mathrm{full}} c_{\mathrm{full}} \min(r_{\mathrm{full}}, c_{\mathrm{full}})\big)`$ to $`\mathcal{O}\big(r_{\mathrm{red}} c_{\mathrm{red}} \min(r_{\mathrm{red}}, c_{\mathrm{red}})\big)`$ ($`t^3 = 4{,}096\times`$ leading-order cubic reduction at $`t = 16`$, and $`\approx 4{,}184\times`$ exact trailing-submatrix update ratio on $`1088 \times 1040 \to 68 \times 65`$, rectangular elimination rather than square $`n^3`$). Certifying full column rank $`m`$ on an $`r_{\mathrm{red}} \times m`$ reduced matrix ($`r_{\mathrm{red}} \ge m`$, e.g., $`68 \times 65`$) requires exhibiting at least one nonsingular $`m \times m`$ row minor (found via pivoted elimination across all $`r_{\mathrm{red}}`$ rows; a single singular $`m \times m`$ row minor is inconclusive unless all $`\binom{r_{\mathrm{red}}}{m}`$ maximal minors vanish). Because distinct coset selections yield distinct $`r_{\mathrm{red}} \times m`$ reduced column submatrices across the $`\binom{128}{65} \approx 2.36 \times 10^{37}`$ 65-of-128 masks, each `0x11D` $`b_s`$ entry above certifies strictly the explicitly tested $`m`$-of-$`M`$ coset masks (never all $`\binom{M}{m}`$ subsets from one submatrix). Exhaustive small-domain verification under `0x11D` across all `784` mask/direction pairs (`400` full-rank, `384` rank-deficient) confirms 100% exact per-mask equivalence.
- *Production runtime vs. algebraic groundwork:* In `PhiLCH32` (`regime2b_tower_lch32.cpp`), single-pass cropped-quotient + transposed $`U^\top`$ recovery (§1) handles unshifted unit-derivative HighRate Zero-Spillover bulk erasures for $`32 \le b \le q \le q_{\max}`$ across $`\ge 8`$ dirty subcosets ($`q_{\max} = 2{,}048`$ when $`T \ge 4{,}096`$, $`1{,}024`$ when $`T \lt 4{,}096`$; block LCH-FFT above $`q_{\max}`$). Section 2 and its `0x11D` $`b_s`$ witnesses remain algebraic groundwork for coupled-projection extensions rather than an active runtime path.
- *Formalization scope boundary:* Theorem 4.3 Parts 1–2 and Theorems 4.4–4.5 are machine-checked in `proofs/tower_lch_shard_ec/` (`transposed_cauchy_recovery_and_char2_sq_norm`, `coupled_projection_check_overlap_ceiling`, `binary_subspace_group_loss_rank_reduction`; [Ch. 8](08-references.md)), while Theorem 4.3(3)'s $`O(q \log q + b \log^2 b)`$ count is derived above and the `0x11D` $`b_s`$ witness table is verified computationally.

---

> **Navigation:** [← Prev: Ch. 5 — 32-Bit Tower-LCH (PhiLCH32)](05-tower-lch-philch32.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 6 — Shard-EC Duals & Syndromes →](06-shard-ec-syndromes.md)
