# 7b. Why can the solver try a few rows first?

Suppose there are 16 parity rows, one known data erasure and four unknown errors. The decoder can try six surviving rows first. One row pays for the erasure. With five remaining measurements per symbol position, four independent error patterns can give enough equations for a degree-four locator.

What if all four errors have the same pattern? Nine surviving rows give eight measurements after removing the erasure, enough to find four distinct locations even from one sequence if all four are active there. Either way, an error in a parity row outside the sample has to be found separately.

[Prefix moments](#how-can-a-prefix-have-its-own-syndromes) · [Direct matrices](#what-does-a-dependence-among-direct-rows-tell-us) · [Roots](#how-can-we-solve-degrees-up-to-four) · [Repair](#why-do-zero-high-coefficients-certify-a-repair)

## How can a prefix have its own syndromes?

Take the first $`m`$ surviving parity rows $`B_i`$. Write $`b_i=y_{B_i}`$ and $`x_d`$ for the data points. Use the [scaled Cauchy representation](06-shard-ec-syndromes.md#how-can-one-formula-cover-direct-and-transform-weights) $`G(y,x)=r(y)c(x)/(y+x)`$. At a fixed symbol position the raw differences are

```math
Y_{B_i}=\sum_d\frac{r(b_i)c(x_d)}{b_i+x_d}E_d+E_{K+B_i}.
```

Only parity errors inside this prefix can appear on the right. Define the polynomial and weights **for these rows**.

```math
Q_B(X)=\prod_{i=0}^{m-1}(X+b_i),\qquad
w_i=\frac1{r(b_i)Q_B'(b_i)}.
```

Interpolate $`X^j`$ at the $`b_i`$, evaluate at a data point $`x`$, and divide by $`Q_B(x)`$. For $`0\le j\lt m`$ this gives

```math
\sum_i\frac{b_i^j}{Q_B'(b_i)(x+b_i)}=\frac{x^j}{Q_B(x)}.
```

Multiplying the raw rows by $`w_i b_i^j`$ and summing now gives a sequence of moments.

```math
\begin{aligned}
M_j&=\sum_i w_i b_i^j Y_{B_i}\\
   &=\sum_d\frac{c(x_d) E_d}{Q_B(x_d)}x_d^j
     +\sum_i w_i E_{K+B_i} b_i^j.
\end{aligned}
```

Let $`D`$ contain the $`s_D`$ known data erasures. As in [the full solver](07-shard-ec-solvers-and-repair.md#how-do-we-remove-known-erasures), use their vanishing polynomial to remove them.

```math
\begin{aligned}
A(X)&=\prod_{d\in D}(X+x_d)=\sum_{a=0}^{s_D}A_a X^a,\\
T_j&=\sum_{a=0}^{s_D} A_a M_{j+a},\qquad 0\le j\lt m'=m-s_D.
\end{aligned}
```

Every term with point $`\xi`$ picks up a factor $`A(\xi)`$. This factor is zero at known data erasures and nonzero at every other point in the sum.

### How much information survives?

Stack the raw rows across the symbol positions in a tile. The decoder keeps a basis for the **column space** of that matrix. Forming moments and removing erasures are linear maps, so applying them to this basis spans the transformed columns too.

Let $`u`$ be the number of active unknown indices in the tile, counting data errors and just the parity errors inside the prefix. For basis column $`c`$, write

```math
\begin{aligned}
T_j^{(c)}&=\sum_{i=1}^u C_{ci}\xi_i^j,\\
(V_k)_{ji}&=\xi_i^j,\qquad 0\le j\lt k,\\
T&=V_{m'} C^\top.
\end{aligned}
```

For $`u\lt m'`$ the Vandermonde matrix $`V_{m'}`$ has full column rank. The amplitudes are therefore uniquely determined by each transformed column. Every active index occurs with nonzero amplitude in at least one basis column, or it would be absent from every original column too.

The raw rank can include contributions from known erasures. For example, one erased nonzero data shard and no errors can give raw rank one. After applying $`A`$ the rank is zero. In general the rank after erasure removal equals $`\mathrm{rank}\,C`$.

### Why do the two sample sizes work?

With $`s`$ declared erasures in all, the ordinary error budget is $`e_{\max}=\lfloor(R-s)/2\rfloor`$. Put $`h=\min(4,e_{\max})`$ and suppose $`u\le h`$. For a candidate monic polynomial $`P`$ of degree $`L\le u`$, the recurrence equations are exactly

```math
\sum_{i=1}^u C_{ci}\xi_i^t P(\xi_i)=0
\qquad\text{for every }c,\quad 0\le t\lt m'-L.
```

These are stacked Hankel equations. Each row consists of consecutive moments, so an entry depends only on the sum of its row and column indices within a block.

**Full sample, $`m'=2h`$.** For each $`c`$, the equations multiply the vector with entries $`C_{ci}P(\xi_i)`$ by $`V_{m'-L}`$. Since $`m'-L\ge u`$, that vector must vanish. Every index occurs in some column, so $`P`$ vanishes at all $`u`$ points.

**Short sample, $`m'=h+1`$.** Suppose $`C`$ has full column rank $`u`$. The equations for $`t=0`$ alone force $`C(P(\xi_i))_i=0`$, hence all $`P(\xi_i)=0`$. This rank condition is sufficient. A lack of independent amplitudes can make the short test inconclusive.

In both arguments a lower degree is impossible and the degree-$`u`$ monic solution is unique. When $`u=0`$, all the transformed moments vanish.

<details>
<summary>When does the implementation try these samples?</summary>

The scaled Cauchy path requires a positive error budget, at most eight known data erasures and `R ≥ 2h + s_D + 4`. A sample must fit in 16 rows and have enough surviving parity rows. The short attempt requires at least 64 symbol positions in the tile. A distinct full sample can follow if needed.

The decoder reconstructs data in scratch. Every surviving prefix row classified as clean must agree. It can count up to eight additional damaged parity rows outside the prefix, subject to the total bound `2e + s ≤ R`. A failed shortcut leaves the general solver available.

</details>

## What does a dependence among direct rows tell us?

For normalized `DIRECT` Cauchy matrices there is another way to use a sample. Divide each surviving row of $`Y`$ by its row factor $`r(y)`$. Prepend one column $`1/(y+x_d)`$ per known data erasure. Look for the first linear dependence among the rows of this augmented matrix.

If $`w`$ is a nonzero left null vector on the sampled rows $`I`$, define

```math
f(z)=\sum_{i\in I}\frac{w_i}{y_i+z}.
```

By construction $`f(x_d)=0`$ on every known erasure. On the sampled symbol columns we also have

```math
\sum_{j\notin D}c(x_j)f(x_j)E_j
+\sum_{i\in I}\frac{w_i}{r(y_i)}E_{K+i}=0.
```

For independent nonzero error patterns each individual coefficient must vanish. The data zeros suggest the damaged indices, and a sampled parity error must have $`w_i=0`$. Dependent error patterns can cancel. The implementation therefore tests the hypothesis across the stripe, including symbols outside the sample.

The search uses up to 16 known data erasures and $`a=\min(16,e_{\max})`$ candidate unknown data positions. It needs at least $`s_D+2`$ surviving rows and takes at most $`s_D+a+1`$. Starting at the first packet with a nonzero surviving difference, it samples up to 64 bytes in the byte field or 128 bytes in the two-byte field, requiring at least 16 symbol positions.

A candidate must give a nonzero error at each proposed unknown data position, agree on the required clean rows and fit the total error budget after counting parity errors. The [implementation](../../src/internal/shard_ec/shard_ec.cpp) checks these conditions before it can use the result.

## Why does polynomial division need only one multiply per doubling?

Polynomial division in the half-GCD solver can use a reciprocal of the reversed divisor $`h`$. Given $`h g_k\equiv 1\pmod{X^k}`$, square both sides. In characteristic two the cross terms vanish, so

```math
h^2 g_k^2\equiv1\pmod{X^{2k}},\qquad
g_{2k}= h g_k^2\bmod X^{2k}.
```

Squaring the polynomial just squares its coefficients and doubles their exponents. The remaining product by $`h`$ doubles the available precision.

## How can we solve degrees up to four?

The locator must split into distinct linear factors over the working field. A linear locator gives its root immediately. For a higher degree with constant term zero, take out one factor $`X`$ and solve the smaller problem. If zero appears twice, reject the locator.

### Two roots

For $`X^2+bX+c`$ with $`b\ne0`$, set $`X=bt`$ and $`\tau=c/b^2`$. Solve $`t^2+t=\tau`$. The two answers for $`X`$ differ by $`b`$. If $`b=0`$, the polynomial has a repeated root.

At a [tower step](01b-cauchy-and-tower-proofs.md) $`w^2=w+\alpha`$, split $`t=t_0+t_1w`$ and $`\tau=\tau_0+\tau_1w`$. This reduces the problem to two half-width equations.

```math
t_1^2+t_1=\tau_1,\qquad
t_0^2+t_0=\tau_0+\alpha t_1^2.
```

The absolute trace of $`\tau`$ equals the half-width absolute trace of $`\tau_1`$. If that trace is one there is no solution. Otherwise the two choices for $`t_1`$ differ by one. Switching between them adds $`\alpha`$ to the right side of the second equation. Since $`\alpha`$ has trace one, exactly one choice makes the second equation solvable.

### Three roots

For $`X^3+aX^2+bX+c`$, substitute $`X=Y+a`$. We need $`Y^3+pY+q=0`$ where $`p=a^2+b`$ and $`q=ab+c`$. If $`q=0`$ the polynomial has a repeated root.

Set $`Y=u+v`$ and require $`uv=p`$. The two cubes $`u^3,v^3`$ then have sum $`q`$ and product $`p^3`$. They solve

```math
U^2+qU+p^3=0.
```

Choose a nonzero solution and extract a checked cube root $`u`$. Put $`v=p/u`$. For $`p=0`$ use $`u^3=q`$ and $`v=0`$ directly. With the cube root of unity $`\zeta=\mathtt{D7}`$ the answers are

```math
x_j=a+\zeta^j u+\zeta^{-j}v,\qquad j=0,1,2.
```

If the three distinct depressed roots $`y_0,y_1,y_2`$ lie in the field, so do $`u=y_0+\zeta^2y_1+\zeta y_2`$ and $`v=y_0+\zeta y_1+\zeta^2y_2`$. Expanding shows that $`u+v=y_0`$ and $`uv=p`$. The intermediate cube roots therefore exist whenever all three desired roots do.

For $`b=8,16,32`$, the subgroup of nonzero cubes has order $`m=(2^b-1)/3`$, coprime to three. On this subgroup, exponentiating by $`3^{-1}\bmod m`$ undoes cubing. The exponents are 57, 7,282 and 954,437,177 respectively. The byte implementation uses a lookup. The wider implementations cube the result to check it.

### Four roots

Let $`f=X^4+aX^3+bX^2+cX+d`$. The goal is to remove the cubic term. When $`a=0`$ take $`Z=X`$. Otherwise choose $`h=\sqrt{c/a}`$, so $`f'(h)=0`$. A zero value of $`f(h)`$ would give a repeated root.

The square root is unique. At a tower step $`w^2=w+\alpha`$, the square root of $`y_0+y_1w`$ has components $`\sqrt{y_0+\alpha y_1}`$ and $`\sqrt{y_1}`$.

For $`a\ne0`$ substitute $`X=h+1/Z`$ and multiply by $`Z^4/f(h)`$. In both cases we get $`Z^4+pZ^2+qZ+r`$, with

```math
(p,q,r)=
\begin{cases}
(b,c,d)&a=0,\\
\bigl((b+ah)/f(h),\, a/f(h),\,1/f(h)\bigr)&a\ne0.
\end{cases}
```

If $`q=0`$, the entire quartic is a perfect square and cannot have four distinct roots. Factor the polynomial as $`(Z^2+\delta Z+w_0)(Z^2+\delta Z+w_1)`$. Comparing coefficients gives a cubic for $`\delta`$ and a quadratic for the two $`w`$ values.

```math
\delta^3+p\delta+q=0,\qquad
W^2+(q/\delta)W+r=0.
```

For four distinct roots the three ways of pairing them give three different nonzero pair sums $`\delta`$. Solve both remaining quadratics. Only the reciprocal substitution needs a final inversion, which can be shared across all four roots.

## How does a larger locator become a list of shard indices?

For degree $`L\ge5`$ the [root search](../../src/internal/shard_ec/shard_ec.cpp) depends on both the number of transmitted points and the size of the evaluation domain.

| Situation | Search |
| --- | --- |
| $`N\le256`$ | Evaluate on the byte field and filter a 256-bit root mask when available, or use Horner evaluation at the transmitted points. |
| Standard `PHILCH16` with $`N\gt256`$, $`5\le L\le32`$, $`512\le M\le4{,}096`$ | Shift the monic locator onto each 256-point byte coset, evaluate its monic byte projection across $`F_8`$, and filter hits on the $`u`$ component. |
| Larger $`N`$ with $`L`$ up to the cutoff | Split factors by binary coordinate using polynomial GCDs. |
| Larger $`N`$ above the cutoff | Convert to the LCH basis and evaluate on selected power-of-two cosets. |

The cutoff is 128 for a 32-bit field with a domain larger than 65,536, and 64 otherwise. For `DIRECT` the domain here is the field. For a transform code it is the parent domain. The decoder needs exactly $`L`$ distinct results that map to transmitted, unerased indices.

### How does subfield projection test a 256-point coset?

In standard `PHILCH16` with parent domain $`M\le4{,}096`$, every coordinate $`c=256k+r`$ ($`0\le k\lt M/256`$, $`0\le r\lt256`$) maps to $`\omega_c=y+s_k`$, where $`y=\mathrm{cb}_8(r)\in F_8`$ and $`s_k=\mathrm{cb}_8(k)u`$. Applying binary Taylor shifts $`X\mapsto X+s_k`$ to the monic locator $`\Lambda`$ produces a shifted monic polynomial

```math
a(X)=\Lambda(X+s_k)=X^L+\sum_{j=0}^{L-1}(a_{j,0}+a_{j,1}u)X^j.
```

Because $`y^j\in F_8`$ for every $`y\in F_8`$ and $`\{1,u\}`$ is an $`F_8`$-basis of $`F_{16}`$, evaluating at $`y\in F_8`$ splits into two byte polynomials:

```math
a(y)=A_0(y)+uA_1(y)=0
\iff
A_0(y)=0\ \text{and}\ A_1(y)=0,
\qquad
A_0(Y)=Y^L+\sum_{j=0}^{L-1}a_{j,0}Y^j\in F_8[Y].
```

Since $`A_0`$ remains **monic of degree $`L`$** (never identically zero), at most $`L`$ elements $`y\in F_8`$ can satisfy $`A_0(y)=0`$ on any coset. SIMD kernels evaluate $`A_0`$ in batches over all 256 byte values. GFNI kernels use Horner evaluation. Portable SIMD kernels use [Fedorenko normal-basis orbit tables](../../src/internal/portable/philch16_fed8_tables.hpp) and singleton powers. Both test $`A_1(y)=0`$ only on those $`\le L`$ candidates. On non-GFNI backends at $`M=4{,}096`$ and $`L\lt11`$, the search defers to coordinate splitting instead of scanning 16 cosets.

### How does one coordinate split a factor?

Write $`\psi(c)=\sum_i c_i\beta_i`$ for the binary basis map and $`s_j`$ for the polynomial vanishing on the first $`j`$ basis directions. Put $`d_j=s_j(\beta_j)`$. Compute the remainders of $`s_j`$ modulo the monic locator by repeated squaring and addition, using $`s_{j+1}=s_j^2+d_j s_j`$.

For the locator to split with distinct roots in the $`m`$-dimensional domain, it must divide $`s_m`$. Suppose a factor $`P`$ has roots sharing the same high bits $`\pi`$ above bit $`j`$, with all other bits of $`\pi`$ zero. At a root $`x=\psi(c)`$, additivity gives

```math
s_j(x)+s_j(\psi(\pi))=c_j d_j.
```

The GCD of $`P`$ with $`s_j(X)+s_j(\psi(\pi))`$ keeps exactly the roots with bit zero. The quotient holds the others. Repeat on lower bits, using the small formulas once a factor has degree at most four.

### Which roots can be found in the half-width field?

In the 32-bit tower write the locator as $`P_0+vP_1`$ with coefficients of $`P_0,P_1`$ in $`F_{16}`$. Their GCD $`G`$ is the largest monic factor defined over $`F_{16}`$. Indeed, division by a polynomial over $`F_{16}`$ operates separately on both components.

For a split, square-free locator this includes **both** individual subfield roots and complete conjugate pairs outside it. Since $`v^{2^{16}}=v+1`$, a 24-bit coordinate and its conjugate satisfy

```math
\omega_c^{2^{16}}=\omega_{c'},\qquad
c'=c\mathbin{\mathrm{xor}}\lfloor c/2^{16}\rfloor,
\qquad 0\le c\lt2^{24}.
```

Taking $`\gcd(G,s_{16})`$ isolates the individual subfield roots. The conjugate pairs and any remaining factors still need the larger field.

### What if the coordinate method cannot finish?

A trace-based factorization can first test divisibility into $`X^{2^b}+X`$ over $`F_b`$. For a factor with distinct roots, split by $`\mathrm{Tr}(cX)`$. If trial multipliers fail, try a binary basis for $`c`$.

For any two distinct roots their difference $`\delta`$ is nonzero. The trace pairing is nondegenerate, so some basis element has $`\mathrm{Tr}(c\delta)=1`$. It separates the two roots. This gives a deterministic way to make progress.

## Why do zero high coefficients certify a repair?

In a [high-rate layout](03-lch-layouts-and-quotient.md), let $`M=2^n`$ be the parent length, $`T=2^t`$ the size of block 0 and $`Y`$ the raw parity differences. Suppose the proposed positions include $`u_D`$ data and $`u_P`$ parity indices, with $`u=u_D+u_P\le R`$.

Form $`\lambda`$ with roots at those positions and at all punctures. Interpolate on block 0 to get $`Z`$ of degree below $`T`$, with values $`Y_r\lambda(\omega_r)`$ for $`r\lt R`$ and zero for $`R\le r\lt T`$. Then the proposed positions explain the observations exactly when

```math
\deg Z\lt T-(R-u).
```

By the degree ordering of the LCH basis this is a test of the final $`R-u`$ inverse-transform coefficients.

### Why is the test necessary?

Suppose the data errors explain all the clean parity rows. Let $`P`$ encode just those data errors. At every point outside block 0 either $`P`$ vanishes because the data are clean or shortened, or $`\lambda`$ vanishes. Hence

```math
P\lambda=(s_n/s_t)Q.
```

| Layout | Degree of $`P`$ | Degree of $`\lambda`$ |
| --- | --- | --- |
| No spill | $`\lt M-T`$ | $`u+T-R`$ |
| Spill | $`\lt M-R`$ | $`u`$ |

The divisor has degree $`M-T`$, so both cases give $`\deg Q\lt u+T-R`$. On block 0 the divisor evaluates to one. On clean parity rows $`P`$ equals $`Y_r`$, and on proposed parity positions $`\lambda`$ vanishes.

The remaining positions in block 0 are punctures without spill. With spill they are clean data, proposed data or shortened zeros. In each case $`P\lambda`$ vanishes there. Thus $`Q`$ agrees with $`Z`$ at all $`T`$ points, which proves the bound.

### Why is it sufficient?

Every passing polynomial already vanishes at the $`u_P+T-R`$ proposed parity and unused block positions. Within the degree bound, this leaves a space of dimension

```math
(u+T-R)-(u_P+T-R)=u_D.
```

The map from the clean parity observations to $`Z`$ is injective because every corresponding locator value is nonzero. Thus at most $`u_D`$ independent observation vectors can pass.

The proposed data columns restricted to the $`R-u_P`$ clean rows have rank $`u_D`$ by the MDS property. The first direction showed that all of their combinations pass. These spaces have the same dimension and must coincide, proving sufficiency.

---

← [Locating and repairing errors](07-shard-ec-solvers-and-repair.md) · [All chapters](../../math_details.md) · [References and proofs](08-references.md) →
