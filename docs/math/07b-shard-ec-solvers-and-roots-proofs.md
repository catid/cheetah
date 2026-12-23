> **Navigation:** [← Prev: Ch. 7 — Solvers & Repair](07-shard-ec-solvers-and-repair.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 8 — References & Lean Formalization →](08-references.md)

# Chapter 7b: Proofs for Shard-EC Solvers, Deterministic Root Finders & Zero-Tail Repair

> [!NOTE]
> **Companion proofs for Chapter 7 (§6.2–§6.4):** Complete proofs of Proposition 6.2 (Narrow-Prefix Stacked Hankel), Frobenius Newton-reciprocal doubling, closed-form characteristic-2 quadratic/cubic/quartic root finders, Coordinate-Bit Subspace-GCD and $`\mathbb{F}_{2^{32}}/\mathbb{F}_{2^{16}}`$ Subfield-GCD, basis-escape Cantor–Zassenhaus, and Theorem 6.2 (High-Rate Zero-Tail Degree Theorem).

---

<a id="1-proof-of-proposition-62-narrow-prefix-stacked-hankel"></a>
## 1. Proof of Proposition 6.2 (Narrow-Prefix Stacked Hankel) & Newton Reciprocal

### Proof of Proposition 6.2

On an eligible scaled-Cauchy stripe ($`e_{\max} \ge 1`$, $`h := \min(4, e_{\max})`$, $`s_D \le 8`$, $`R \ge 2h + s_D + 4`$, excluding RAID-5/6 and explicit dense Direct matrices), for a chosen prefix length $`m \in \{m_{\mathrm{fast}}, m_{\mathrm{full}}\}`$ ($`m_{\mathrm{fast}} = h + 1 + s_D`$ probed when the tile has $`\ge 64`$ symbol lanes, escalating to $`m_{\mathrm{full}} = 2h + s_D`$; $`s_D \lt m \le 16`$, $`m \lt R`$, $`R - s_P \ge m`$, $`m' := m - s_D \in \{h + 1, 2h\}`$), let $`B = \{B_0, \dots, B_{m-1}\}`$ be the first $`m`$ surviving parity rows with prefix-specific points $`b_i = y_{B_i}`$, $`Q_B(X) = \prod_{i=0}^{m-1}(X \oplus b_i)`$, and weights $`w_{B, i} = (R(B_i) Q_B'(b_i))^{-1}`$ recomputed for $`B`$. For any data shard $`d \in [0, K)`$, $`x_d \notin \{b_0, \dots, b_{m-1}\}`$. For $`0 \le j \lt m`$, the rational function $`Z^j / \big(Q_B(Z)(Z \oplus x_d)\big)`$ has degree $`\le (m - 1) - (m + 1) = -2`$, so the sum of its residues over $`\mathbb{F}`$ vanishes, yielding the characteristic-2 partial-fraction identity:

```math
\sum_{i=0}^{m-1} \frac{b_i^j}{Q_B'(b_i)(b_i \oplus x_d)} = \frac{x_d^j}{Q_B(x_d)} \qquad (0 \le j < m).
```

Parity errors outside $`B`$ ($`r \in \mathcal{E}_P \setminus B`$) do not appear in $`z_i`$ ($`0 \le i \lt m`$) and contribute $`0`$ to $`B`$'s moments. Multiplying row $`i`$ of $`z_i = \big(\bigoplus_d \frac{R(B_i) C(d)}{b_i \oplus x_d} E_D[d]\big) \oplus E_P[B_i]`$ by $`w_{B, i} b_i^j`$ cancels $`R(B_i)`$ and yields

```math
M_j = \bigoplus_{d} \frac{C(d) E_D[d]}{Q_B(x_d)} x_d^j \;\oplus\; \bigoplus_{B_{i^*} \in \mathcal{E}_P \cap B} w_{B, i^*} E_P[B_{i^*}] b_{i^*}^j.
```

Convolving $`M_j`$ with the known-data-erasure annihilator $`A(X) = \prod_{d \in \mathcal{I}_{\mathrm{er}, D}}(X \oplus x_d) = \sum_{a=0}^{s_D} A_a X^a`$ multiplies each coordinate $`\xi_s`$ by $`A(\xi_s)`$, which vanishes identically on $`\mathcal{I}_{\mathrm{er}, D}`$ and is nonzero on every unknown **prefix-active** slot $`s \in \mathcal{E}_{\mathrm{pref}}(B) := \mathcal{E}_D \cup \{K + B_{i^*} : B_{i^*} \in \mathcal{E}_P \cap B\}`$ (note $`\mathcal{E}_{\mathrm{pref}}(B_{\mathrm{fast}}) \subseteq \mathcal{E}_{\mathrm{pref}}(B_{\mathrm{full}})`$), proving $`T_j^{(c)} = \bigoplus_{s \in \mathcal{E}_{\mathrm{pref}}(B)} c_{B, s}^{(c)} \xi_s^j`$ ($`0 \le j \lt m'`$) across the $`0 \le \rho_B^{\mathrm{raw}} \le u_B + s_D`$ raw RCEF basis columns of $`B`$.

Define the $`k \times u_B`$ Vandermonde matrix $`V_k := [\xi_s^j]_{0 \le j \lt k,\, s \in \mathcal{E}_{\mathrm{pref}}(B)} \in \mathbb{F}^{k \times u_B}`$ (rows $`0 \le j \lt k`$, columns $`s \in \mathcal{E}_{\mathrm{pref}}(B)`$) and the $`\rho_B^{\mathrm{raw}} \times u_B`$ prefix-active amplitude matrix $`C_B := [c_{B, s}^{(c)}]_{0 \le c \lt \rho_B^{\mathrm{raw}},\, s \in \mathcal{E}_{\mathrm{pref}}(B)}`$, so the erase-annihilated moment matrix satisfies $`T := [T_j^{(c)}]_{0 \le j \lt m',\, 0 \le c \lt \rho_B^{\mathrm{raw}}} = V_{m'} C_B^\top \in \mathbb{F}^{m' \times \rho_B^{\mathrm{raw}}}`$. Note that raw prefix rank $`\rho_B^{\mathrm{raw}}`$ can be nonzero when $`u_B = 0`$ (e.g., $`s_D = 1`$ nonzero known-erased shard gives $`\rho_B^{\mathrm{raw}} = 1`$ while $`A(X)`$ annihilates $`M^{(0)}`$ to $`T^{(0)} = \mathbf{0}`$); however, for $`u_B := \lvert\mathcal{E}_{\mathrm{pref}}(B)\rvert \le h \le 4`$, $`m' \ge h + 1 \gt u_B`$ gives $`\mathrm{rank}(V_{m'}) = u_B`$, and because the raw RCEF basis spans all tile lanes (with $`s_D + u_B \le s_D + h \lt m`$ ensuring independent prefix columns), every $`s \in \mathcal{E}_{\mathrm{pref}}(B)`$ has $`c_{B, s}^{(c)} \ne 0`$ for some $`c`$, so the **post-annihilation rank** $`\rho_B^{\mathrm{ann}} := \mathrm{rank}(T) = \mathrm{rank}(C_B)`$ satisfies $`0 \le \rho_B^{\mathrm{ann}} \le u_B`$ and $`\rho_B^{\mathrm{ann}} = 0 \iff u_B = 0`$. When $`1 \le u_B \le h`$, $`\Lambda_B(\xi_s) = 0 \implies \xi_s^{t + u_B} = \bigoplus_{j=0}^{u_B - 1} \Lambda_j \xi_s^{t+j}`$:
- *Full prefix $`m_{\mathrm{full}} = 2h + s_D`$ ($`m' = 2h`$):* For any $`L \in [1, u_B]`$, each $`(2h - L) \times L`$ Hankel block factors conformably as $`H_L^{(c)} = V_{2h - L}\, \mathrm{diag}(c_{B, s}^{(c)})\, V_L^\top`$ with $`V_{2h - L} \in \mathbb{F}^{(2h - L) \times u_B}`$, $`\mathrm{diag}(c_{B, s}^{(c)}) \in \mathbb{F}^{u_B \times u_B}`$, and $`V_L^\top \in \mathbb{F}^{u_B \times L}`$. Since $`u_B \le h \implies 2h - L \ge u_B`$, $`V_{2h - L}`$ has full column rank $`u_B`$; because every $`s \in \mathcal{E}_{\mathrm{pref}}(B)`$ has $`c_{B, s}^{(c)} \ne 0`$ in some RCEF column $`c`$, the stacked system has full column rank $`u_B`$ at $`L = u_B`$ (unique $`\Lambda_B`$) and is inconsistent for every $`L \lt u_B`$.
- *Opportunistic short prefix $`m_{\mathrm{fast}} = h + 1 + s_D`$ ($`m' = h + 1`$):* Assume $`C_B \in \mathbb{F}^{\rho_B^{\mathrm{raw}} \times u_B}`$ has full column rank $`\rho_B^{\mathrm{ann}} = \mathrm{rank}(C_B) = u_B \le h`$ (so $`C_B`$ is injective with $`\rho_B^{\mathrm{raw}} \ge u_B`$ and $`m' - u_B = h + 1 - u_B \ge 1`$; if $`\rho_B^{\mathrm{ann}} \lt u_B`$, $`m_{\mathrm{fast}}`$ rejects and escalates to $`m_{\mathrm{full}}`$). Stacking the $`t = 0`$ shift rows across $`0 \le c \lt \rho_B^{\mathrm{raw}}`$ yields the $`\rho_B^{\mathrm{raw}} \times L`$ system $`(C_B V_L^\top) \boldsymbol{\lambda} = C_B \boldsymbol{\xi}^L`$ with $`V_L^\top \in \mathbb{F}^{u_B \times L}`$ and column vector $`\boldsymbol{\xi}^L = [\xi_s^L]_{s \in \mathcal{E}_{\mathrm{pref}}(B)} \in \mathbb{F}^{u_B}`$. Because $`C_B`$ is injective and $`V_{L+1}^\top \in \mathbb{F}^{u_B \times (L + 1)}`$ has full column rank $`L + 1`$ for every $`L \lt u_B`$, $`\boldsymbol{\xi}^L \notin \mathrm{colspan}(V_L^\top) \implies C_B \boldsymbol{\xi}^L \notin \mathrm{colspan}(C_B V_L^\top)`$ (inconsistent for every $`L \lt u_B`$), while at $`L = u_B`$ both injective $`C_B`$ and the square $`u_B \times u_B`$ Vandermonde $`V_{u_B}^\top`$ have full column rank $`u_B`$, uniquely determining $`\Lambda_B`$ across all shifts $`0 \le t \lt h + 1 - u_B`$.

Finally, solving for $`\hat{\mathbf{E}}_D`$ on $`\mathcal{E}_D \cup \mathcal{I}_{\mathrm{er}, D}`$ and verifying all $`R`$ parity rows requires zero residual on every surviving prefix row $`r \in B \setminus \mathcal{E}_P`$ and counts mismatching surviving exterior rows $`\mathcal{E}_{P, \mathrm{ext}} \subseteq [0, R) \setminus (\mathcal{I}_{\mathrm{er}, P} \cup B)`$, accepting within Tier 0.75 strictly when $`u_B + \lvert\mathcal{E}_{P, \mathrm{ext}}\rvert \le \lfloor(R - s)/2\rfloor`$ and $`\lvert\mathcal{E}_{P, \mathrm{ext}}\rvert \le 8`$ (escalating to the full-$`R`$ solver cascade if $`\lvert\mathcal{E}_{P, \mathrm{ext}}\rvert \gt 8`$), which inherits Theorem 5.1 bounded-distance uniqueness across all $`R`$ rows. $`\blacksquare`$

### 1-Line Proof of Characteristic-2 Frobenius Newton-Reciprocal Doubling

Let $`h := \mathrm{rev}(b)`$. Inductively, $`h g_k \equiv 1 \pmod{x^k}`$. By Freshman's Dream in characteristic $`2`$, $`(h g_k)^2 = h^2 g_k^2 \equiv 1 \pmod{x^{2k}}`$, so $`h \cdot (h g_k^2) \equiv 1 \pmod{x^{2k}}`$. Setting $`g_{2k} = (h \bmod x^{2k})\, g_k^2 \bmod x^{2k}`$ doubles precision with **one** polynomial multiply because $`g_k(x)^2 = \sum g_{k, i}^2 x^{2i}`$ costs $`O(k)`$. $`\blacksquare`$

---

<a id="2-closed-form-l234--deterministic-gcd-root-finders"></a>
## 2. Closed-Form ($`L = 2, 3, 4`$) & Deterministic GCD Root Finders

### 2.1 Quadratic ($`L = 2`$) via Recursive Artin–Schreier Half-Width Solve

Solving $`X^2 + b_1 X + b_0 = 0`$ over $`\mathbb{F}_{2^b}`$: reject $`b_1 = 0`$ (double root); if $`b_0 = 0`$ return $`\{0, b_1\}`$. Else set $`X = b_1 t`$, reducing to $`t^2 + t = \tau := b_0 / b_1^2`$. In each quadratic tower step $`\mathbb{F}_{2^{2k}} = \mathbb{F}_{2^k}[u]/(u^2 + u + \alpha_k)`$, writing $`t = t_0 + t_1 u`$ and $`\tau = \tau_0 + \tau_1 u`$ splits into:

```math
t_1^2 + t_1 = \tau_1, \qquad t_0^2 + t_0 = \tau_0 \oplus \alpha_k t_1^2 \quad \big(\text{flip } t_1 \leftarrow t_1 \oplus 1 \text{ if } \mathrm{Tr}(\tau_0 \oplus \alpha_k t_1^2) = 1\big).
```

Solvability of the first equation is $`\mathrm{Tr}(\tau) = \mathrm{Tr}(\tau_1) = 0`$; flipping $`t_1 \leftarrow t_1 \oplus 1`$ adds $`\alpha_k`$ (trace $`1`$), guaranteeing solvability of the second equation.

### 2.2 Cubic ($`L = 3`$, Zero *Casus Irreducibilis*)

Solve $`X^3 + a X^2 + b X + c = 0`$ over $`\mathbb{F}_{2^n}`$ ($`n \in \{8, 16, 32\}`$). Since $`n`$ is even, $`3 \mid (2^n - 1)`$ and $`\mathbb{F}_4 = \{0, 1, \zeta, \zeta^2\} \subseteq \mathbb{F}_{2^8} \subseteq \mathbb{F}_{2^n}`$ with $`\zeta = \mathtt{0xD7}`$. Moreover $`m_n := (2^n - 1)/3 \equiv n/2 \pmod 3`$ satisfies $`\gcd(3, m_n) = 1`$ for $`n \in \{8, 16, 32\}`$. Letting $`e_3 := 3^{-1} \bmod m_n`$ ($`57`$ for $`n=8`$; $`7{,}282`$ for $`n=16`$; $`\mathtt{0x38E38E39}`$ for $`n=32`$), checking $`u^3 \stackrel{?}{=} U`$ on $`u := U^{e_3}`$ deterministically tests and extracts cube roots.

If $`c = 0`$, require $`b \ne 0`$ and solve $`X^2 + a X + b = 0`$ alongside $`0`$. Otherwise substitute $`X = Y \oplus a`$ to obtain $`Y^3 + p Y + q = 0`$ ($`p = a^2 \oplus b`$, $`q = a b \oplus c`$). Reject $`q = 0`$ (repeated root $`\sqrt{p}`$). If $`p = 0`$, extract checked $`u^3 = q`$ and return $`\{a \oplus \zeta^j u\}_{j=0}^2`$. When $`p, q \ne 0`$, setting $`Y = u \oplus v`$ with $`u v = p`$ yields the quadratic resolvent

```math
U^2 + q U + p^3 = 0 \qquad (U_1 = u^3,\; U_2 = v^3).
```

Extracting checked $`u^3 = U_1`$ and $`v = p / u`$ returns $`x_j = a \oplus \zeta^j u \oplus \zeta^{-j} v`$ ($`j \in \{0, 1, 2\}`$). Because $`\zeta \in \mathbb{F}_{2^n}`$, whenever the cubic splits into three distinct roots $`y_0, y_1, y_2 \in \mathbb{F}_{2^n}`$, the Lagrange resolvents $`u = y_0 \oplus \zeta^2 y_1 \oplus \zeta y_2`$ and $`v = y_0 \oplus \zeta y_1 \oplus \zeta^2 y_2`$ already lie in $`\mathbb{F}_{2^n}`$ — proving **zero *casus irreducibilis***.

### 2.3 Quartic ($`L = 4`$) via Recursive 1-Mul Square Root & Ferrari Resolvent

In $`\mathbb{F}_{2^{2k}} = \mathbb{F}_{2^k}[w]/(w^2 + w + \alpha_k)`$, inverting squaring $`(x_0 + x_1 w)^2 = (x_0^2 \oplus \alpha_k x_1^2) + x_1^2 w`$ costs one half-width multiply: $`x_1 = \sqrt{y_1}`$, $`x_0 = \sqrt{y_0 \oplus \alpha_k y_1}`$.

To solve $`f(X) = X^4 + a X^3 + b X^2 + c X + d = 0`$: if $`d = 0`$, require $`c \ne 0`$ and reduce to $`L = 3`$. When $`a = 0`$, $`f`$ is already depressed ($`Z = X`$). When $`a \ne 0`$, find the unique root $`h`$ of $`f'(h) = a h^2 \oplus c = 0`$ via $`h_2 = c / a`$, $`h = \sqrt{h_2}`$, $`f(h) = h_2^2 \oplus b h_2 \oplus d`$ (reject if $`f(h) = 0`$), and substitute $`X = h \oplus Z^{-1}`$ to eliminate the cubic term. Both branches yield the depressed quartic $`Z^4 + p Z^2 + q Z + r = 0`$ with

```math
(p, q, r) := \begin{cases} \left(\dfrac{b \oplus a h}{f(h)},\; \dfrac{a}{f(h)},\; \dfrac{1}{f(h)}\right) & (a \neq 0), \\ (b, c, d) & (a = 0). \end{cases}
```

Reject $`q = 0`$ (perfect square). Factoring $`(Z^2 + \delta Z + w_0)(Z^2 + \delta Z + w_1)`$ gives the depressed cubic resolvent $`\delta^3 \oplus p \delta \oplus q = 0`$ (whose roots are the three distinct nonzero pairing sums $`z_0 \oplus z_1, z_0 \oplus z_2, z_0 \oplus z_3`$), followed by $`W^2 + (q/\delta) W + r = 0`$ and $`Z^2 + \delta Z + w_{0, 1} = 0`$. Solving the depressed quartic via its cubic resolvent and two quadratics uses standard field divisions, while the depression and root back-map steps add **zero extra field inversions** on the $`a = 0`$ identity branch ($`x_i = z_i`$), versus the initial $`c/a`$ and $`1/f(h)`$ reciprocal-depression normalizations plus one final 4-element Montgomery batch inversion ($`x_i = h \oplus z_i^{-1}`$) when $`a \ne 0`$.

### 2.4 Coordinate-Bit Subspace-GCD, $`\mathbb{F}_{2^{32}}/\mathbb{F}_{2^{16}}`$ Subfield-GCD & Basis-Escape CZ

- **Coordinate-Bit Subspace-GCD:** On $`V_m = \mathrm{span}_{\mathbb{F}_2}(\beta_0, \dots, \beta_{m-1})`$ with coordinate map $`\psi(c) = \bigoplus_{r=0}^{m-1} c_r \beta_r`$ and vanishing ladder $`s_{j+1}(X) = s_j(X)^2 \oplus c_j s_j(X)`$, compute $`\rho_j(X) := s_j(X) \bmod \tilde{\Lambda}(X)`$ ($`j = 0 \dots m`$); square-free splitting inside $`V_m`$ requires $`\rho_m \equiv 0`$. For any monic factor $`P(X)`$ ($`\deg P \ge 5`$) whose roots share high bits $`\pi`$ above bit $`j`$, $`\mathbb{F}_2`$-linearity of $`s_j`$ gives $`s_j(x) \oplus s_j(\psi(\pi)) = b_j c_j \in \{0, c_j\}`$ where $`b_j \in \{0, 1\}`$ is bit $`j`$ of $`x`$'s coordinate. Forming $`b(X) := (\rho_j(X) \oplus s_j(\psi(\pi))) \bmod P(X)`$ bisects bit $`j`$ deterministically ($`A_0 = \gcd(P, b)`$, $`A_1 = P / A_0`$), prunes out-of-range sub-intervals, terminates at $`\deg \le 4`$ via closed forms, and pushes the larger child first to cap iterative stack depth at $`\lfloor \log_2(L/5) \rfloor`$.
- **$`\mathbb{F}_{2^{32}}/\mathbb{F}_{2^{16}}`$ Subfield-GCD:** Decomposing monic $`\tilde{\Lambda}(X) = P_0(X) + v P_1(X)`$ ($`P_0, P_1 \in \mathbb{F}_{2^{16}}[X]`$), $`G_{16} := \gcd_{\mathbb{F}_{2^{16}}}(P_0, P_1)`$ and $`Q_{\mathrm{ext}} = (P_0 / G_{16}) + v(P_1 / G_{16})`$ cost zero $`\mathbb{F}_{2^{32}}`$ multiplies. Under $`\omega_c = \mathrm{cb}_8(c_0) + \mathrm{cb}_8(c_1) u + \mathrm{cb}_8(c_2) v`$, $`\mathrm{Frob}_{16}(v) = v \oplus 1`$ pairs every coordinate $`c`$ with its conjugate:

```math
\mathrm{Frob}_{16}(\omega_c) = \omega_{c'}, \qquad c' = c \oplus \big(\lfloor c / 2^{16} \rfloor \bmod 2^8\big) \qquad (0 \le c < 2^{24}).
```

Hence $`G_{16}`$ is the exact product of interior roots ($`c \lt 2^{16}`$) and exterior conjugate pairs $`\{\omega_c, \omega_{c'}\}`$. Taking $`G_{\mathrm{int}} = \gcd(G_{16}, s_{16}(X) \bmod G_{16})`$ isolates interior roots (solved purely in $`\mathbb{F}_{2^{16}}`$) from $`G_{\mathrm{conj}} = G_{16} / G_{\mathrm{int}}`$ (solved over $`\mathbb{F}_{2^{32}}`$ alongside $`Q_{\mathrm{ext}}`$).
- **Basis-Escape Cantor–Zassenhaus Fallback:** After checking $`\Lambda(X) \mid (X^{2^b} + X)`$ and running deterministic PRNG trace splits $`\mathrm{Tr}(c X) \bmod f(X)`$, sweeping $`c = 2^0, \dots, 2^{b-1}`$ is guaranteed to split any two distinct roots $`r_1 \ne r_2`$ in $`\le b`$ trials by non-degeneracy of the binary trace pairing $`(c, \delta) \mapsto \mathrm{Tr}_{\mathbb{F}_{2^b}/\mathbb{F}_2}(c \delta)`$.

---

## 3. Proof of Theorem 6.2 (High-Rate Zero-Tail Degree Theorem)

Recall $`\mathcal{U} = \mathcal{U}_D \cup \{K + r : r \in \mathcal{U}_P\}`$ ($`u = u_D + u_P \le R`$), clean parity rows $`\mathcal{V}_P = [0, R) \setminus \mathcal{U}_P`$ ($`\lvert\mathcal{V}_P\rvert = R - u_P`$), and $`z := \mathrm{IFFT}_0(\mathrm{Syn}_{\mathrm{sub}} \cdot \lambda_{\mathrm{par}}) \in \mathbb{F}^T`$.

- **($`\Rightarrow`$, consistency implies zero tail):** Suppose $`\mathrm{Syn}|_{\mathcal{V}_P} = G_{\mathcal{V}_P, \mathcal{U}_D} \mathbf{E}_D`$ for some $`\mathbf{E}_D`$ supported on $`\mathcal{U}_D`$, and let $`P_{\mathrm{err}}(X)`$ encode $`(\mathbf{E}_D, G_{\mathrm{sys}} \mathbf{E}_D)`$. Because $`P_{\mathrm{err}}(\omega_c) = 0`$ on every clean or shortened bulk coordinate and $`\Lambda_B(\omega_c) = 0`$ on every dirty bulk coordinate, $`U(X) := s_n(X)/s_t(X)`$ ($`\deg = N_{\mathrm{par}} - T`$) divides $`P_{\mathrm{err}}(X)\Lambda_B(X) = U(X) Q(X)`$. In both Zero-Spillover ($`\deg P_{\mathrm{err}} \lt N_{\mathrm{par}} - T`$, $`\deg \Lambda_B = u + T - R`$) and Spillover ($`\deg P_{\mathrm{err}} \lt N_{\mathrm{par}} - R`$, $`\deg \Lambda_B = u`$), counting degrees yields $`\deg Q \lt u + T - R = T - (R - u)`$. On Block 0 ($`V_t`$), $`U \equiv 1`$, so $`Q`$ matches $`\mathrm{Syn}[r]\lambda_{\mathrm{par}}[r]`$ on $`\mathcal{V}_P`$ and vanishes on $`\mathcal{U}_P \cup [R, T)`$. Hence $`z \equiv Q`$ and $`z[T - (R - u) \dots T - 1] \equiv 0`$.
- **($`\Leftarrow`$, zero tail implies consistency):** Any $`z(X)`$ of degree $`\lt u + T - R = u_D + u_P + (T - R)`$ vanishing at the $`u_P + (T - R)`$ distinct points of $`\mathcal{U}_P \cup [R, T)`$ lies in a subspace of dimension $`u_D`$. Because $`\lambda_{\mathrm{par}}[r] \ne 0`$ on $`\mathcal{V}_P`$, the map $`\mathrm{Syn}|_{\mathcal{V}_P} \mapsto z`$ is injective, so the kernel of the $`(R - u)`$-coefficient tail check inside $`\mathbb{F}^{\mathcal{V}_P}`$ has dimension $`\le u_D`$. Since the MDS image $`\mathrm{im}(G_{\mathcal{V}_P, \mathcal{U}_D})`$ lies inside this kernel and has full column rank $`u_D \le R - u_P`$, the two subspaces coincide identically. $`\blacksquare`$

---

> **Navigation:** [← Prev: Ch. 7 — Solvers & Repair](07-shard-ec-solvers-and-repair.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 8 — References & Lean Formalization →](08-references.md)
