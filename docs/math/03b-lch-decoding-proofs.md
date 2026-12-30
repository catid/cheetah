# 3b. Why does block decoding recover the right values?

Consider the `10+6` stripe again. There are 32 points, but a high-rate decoder can work with a polynomial of degree below eight. To see how, subtract the polynomial predicted by the available data. The difference is already zero at most data points.

We use the [four layouts](03-lch-layouts-and-quotient.md), parent length $`L=2^n`$, block size $`T=2^t`$ and $`B=L/T`$ blocks. Addition means XOR. Let $`a_b=v(bT)`$, so block $`b`$ is $`\gamma+a_b+V_t`$.

## Why do the block interpolants add to the top coefficients?

Write $`P=\sum_{q=0}^{B-1}Q_q X_{qT}`$ with $`\deg Q_q\lt T`$. All factors of $`X_{qT}`$ have indices at least $`t`$ and are constant on a block. Thus its block interpolant is

```math
I_b(P|_b)=\sum_{q=0}^{B-1}Q_q X_{qT}(\gamma+a_b).
```

Performing the remaining $`n-t`$ levels of inverse butterflies recovers the $`Q_q`$. The coefficient group indexed by $`B-1`$ selects the high output at every level, since every index bit is one. That output is always the sum of both inputs. Therefore

```math
Q_{B-1}=\sum_b I_b(P|_b).
```

This proof applies to displaced blocks as well. In the high-rate code without spillover, $`Q_{B-1}=0`$. With spillover it can have only its first $`T-R`$ coefficients nonzero.

### A useful special case for 16 points

Suppose the high-rate layout has no spillover and the first block has zero top multiplier. For each later block let $`L_b,H_b`$ be the eight-point interpolants of its two halves, and $`w_b=\bar s_3(\gamma+a_b)`$.

The final inverse butterfly produces $`L_b+w_b(L_b+H_b)`$ and $`L_b+H_b`$. Sum these pairs and apply the first forward butterfly on block 0. Its multiplier is zero, so the two halves needed for the final eight-point evaluations are

```math
\begin{aligned}
A_{\rm lo}&=\sum_{b\ge1}\bigl((1+w_b)L_b+w_b H_b\bigr),\\
A_{\rm hi}&=\sum_{b\ge1}\bigl(w_bL_b+(1+w_b)H_b\bigr).
\end{aligned}
```

This directly composes the two butterflies. It is the same block-sum rule, with no intermediate array of 16 coefficients required.

## How does a high-rate decoder use just block 0?

Fill missing data outside block 0 with temporary zeros. There is a unique polynomial $`F`$ of degree below $`L-T`$ agreeing with these values on all later blocks. The sum identity evaluates it on block 0. Call those values $`h_0`$.

Let $`D=P+F`$ be the discrepancy. On every later block, $`D`$ vanishes at intact points and equals the missing value at an erased point. Let $`E`$ contain the erased and punctured indices and let $`\Lambda(x)=\prod_{i\in E}(x+\omega_i)`$ be their locator.

### Factor out every point outside block 0

The product $`D\Lambda`$ vanishes at each of the $`L-T`$ points outside block 0. Factoring out those simple roots gives

```math
D(x)\Lambda(x)=U(x)Q(x),\qquad
U(x)=\frac{s_n(x+\gamma)}{s_t(x+\gamma)}.
```

Without spillover, $`\deg D\lt L-T`$ and $`\deg\Lambda\le T`$. With spillover, $`\deg D\lt L-R`$ and $`\deg\Lambda\le R`$. In both cases $`\deg Q\lt T`$.

Differentiate $`U(x)s_t(x+\gamma)=s_n(x+\gamma)`$. On block 0, $`s_t`$ vanishes, leaving $`U_0=\kappa_n/\kappa_t`$, the same nonzero constant at each point. Interpolate $`Z=U_0 Q`$ on that block from

```math
Z(\omega_i)=
\begin{cases}
(P(\omega_i)+h_0[i])\Lambda(\omega_i),&i\notin E,\\
0,&i\in E.
\end{cases}
```

The second line needs no knowledge of $`P(\omega_i)`$. This is why the temporary zero fill is safe.

### Recover a value outside block 0

At a missing point in block $`b\ne0`$, both $`U`$ and $`\Lambda`$ vanish. The differentiated identities give $`U'(\omega_i)=\kappa_n/s_t(a_b)`$ and $`D(\omega_i)\Lambda'(\omega_i)=U'(\omega_i)Q(\omega_i)`$. Since $`F(\omega_i)=0`$,

```math
P(\omega_i)=\frac{\kappa_t}{s_t(a_b)}
              \frac{Z(\omega_i)}{\Lambda'(\omega_i)}.
```

The first factor is constant across a block. Only blocks with requested outputs need an evaluation of $`Z`$.

### Recover a value inside block 0

At a missing point here $`U_0\ne0`$, so $`Q(\omega_i)=0`$. Differentiating $`D\Lambda=UQ`$ now leaves $`D(\omega_i)\Lambda'(\omega_i)=U_0 Q'(\omega_i)`$. Restore the prediction too.

```math
P(\omega_i)=h_0[i]+\frac{Z'(\omega_i)}{\Lambda'(\omega_i)}.
```

The Lean theorem `lch_block_sum_and_zero_padding_alg5_recovery` proves the block sum and residual identities under the degree and vanishing assumptions. See [LchButterfliesAlg5.lean](../../proofs/tower_lch_shard_ec/TowerLchShardEc/LchButterfliesAlg5.lean).

## What changes when the data are in block 0?

For $`K\lt R`$, let $`Y_b`$ interpolate $`P\Lambda`$ on block $`b`$, using zeros at unavailable indices. Define

```math
U_b(x)=\frac{s_n(x+\gamma)}{s_t(x+\gamma+a_b)}.
```

The scaled polynomial $`(\kappa_t/\kappa_n)U_b`$ equals one on its own block and zero on the other blocks. Both sides below have degree below $`L`$ and agree at all $`L`$ points.

```math
P\Lambda=\frac{\kappa_t}{\kappa_n}\sum_b U_bY_b.
```

At an erased point of block 0, $`Y_0`$ vanishes. For the other blocks, $`U_b`$ vanishes and $`U_b'=\kappa_n/s_t(a_b)`$ there. Differentiation gives all missing block-0 values by evaluating a single polynomial $`g`$.

```math
g=Y_0'+\sum_{b=1}^{B-1}\frac{\kappa_t}{s_t(a_b)}Y_b,
\qquad P(\omega_i)=\frac{g(\omega_i)}{\Lambda'(\omega_i)}.
```

With data restored, ordinary encoding can produce any requested parity. These two derivations correspond to the high-rate and low-rate forms of [block erasure decoding](08-references.md#ref-it2026).

## How small can the residual transform be?

Suppose $`b`$ erasures lie outside block 0. Choose an aligned subcoset of block 0 starting at $`v`$ with size $`q=2^\ell`$. Let $`J`$ be the unavailable points **inside that subcoset**. Use only those points and the $`b`$ outside erasures as roots of a reduced locator $`\Lambda_r`$.

The factor $`U`$ still divides $`D\Lambda_r`$. Write $`g=0`$ without spillover and $`g=T-R`$ with spillover. Since $`\deg D\lt L-T+g`$,

```math
\deg(D\Lambda_r/U)\lt b+g+\lvert J\rvert.
```

If the right side is at most $`q`$, the chosen subcoset suffices to interpolate $`Z=U_0D\Lambda_r/U`$. For example, with three missing data values outside block 0, no spill and four intact parity values in an aligned group, $`q=4`$ suffices.

Inside that group, a missing point uses $`Z'/\Lambda_r'`$ as before. At an unavailable block-0 point *outside* the group, $`\Lambda_r(\omega_i)\ne0`$. Once $`h_0[i]`$ is available, use

```math
P(\omega_i)=h_0[i]+\frac{Z(\omega_i)}{\Lambda_r(\omega_i)}.
```

Re-encoding parity after restoring the data is also valid. A related optimization keeps the full locator and uses the bound $`\deg Z\lt\deg\Lambda`$ when there is no spillover. It can round the number of evaluations up to the next power of two while keeping the same locator.

### Can the encoder skip coefficients of the prediction too?

For the unshifted layout without spillover, let $`H_b`$ interpolate one later block. Translate the variable by $`\omega_v`$ so the target subcoset is $`V_\ell`$. On that subspace every basis function $`X_k`$ with $`k\ge q`$ vanishes. Only the first $`q`$ coefficients of $`H_b(x+\omega_v)`$ matter.

At an upper inverse butterfly the desired low output is $`(1+w)L+wR`$. Recurse through the levels above $`\ell`$, giving the two children weights $`(1+w)\alpha`$ and $`w\alpha`$ when the parent has weight $`\alpha`$. The shift of the transform is the original block index XOR the displacement $`v`$.

Each leaf is now a size-$`q`$ interpolant. Sum the weighted leaves and evaluate on $`V_\ell`$. This gives the needed prediction in $`O(K(1+\log q))`$ work per symbol position. If only one output is needed during evaluation, a right child can likewise use $`x+(w+1)y`$ directly.

### When can a common multiplication wait?

Let $`B^{-1}(w)`$ be an inverse butterfly. Adding a common offset $`h`$ to its multiplier has the same effect as a *shear*, adding $`h`$ times the high output to the low one.

```math
\begin{aligned}
B^{-1}(w+h)
 &=\begin{pmatrix}1+w+h&w+h\\1&1\end{pmatrix}\\
 &=\begin{pmatrix}1&h\\0&1\end{pmatrix}
   \begin{pmatrix}1+w&w\\1&1\end{pmatrix}.
\end{aligned}
```

Split a block displacement into a shared high part and a varying low part. Additivity of $`\bar s_j`$ gives the same $`h_j`$ at each pair of level $`j`$ for the high part. Every higher level $`k\gt j`$ has identical multipliers at points differing by $`v_j`$, since $`v_j\in V_k`$. Thus the shear commutes with the higher levels.

Shears on distinct bits commute. They also commute with scalar leaf weights. The common shears can therefore run **once after summing** the local interpolants. This is the deferred shear used in the [tower transforms](04-tower-lch-philch16.md).

### When is direct evaluation cheaper?

If $`Z=\sum_{d=0}^{m-1}z_dX_d`$ and only a few later points are needed, fold the recovery factor into a small matrix. A target $`i`$ in block $`b`$ has row

```math
M_{id}=\frac{\kappa_t X_d(\omega_i)}{s_t(a_b)\Lambda'(\omega_i)},
\qquad P(\omega_i)=\sum_{d=0}^{m-1}M_{id}z_d.
```

The denominator uses the derivative at the target. The locator itself is zero there. The [portable implementation](../../src/internal/portable/portable_codecs.cpp) can use this form for small two-byte recoveries.

## What if we XOR a group before multiplying?

The [quotient repair planner](../../src/internal/core/quotient_repair.hpp) can do this for up to four targets in eligible high-rate byte and two-byte codes without spillover. It chooses a binary subspace $`U\subseteq V_t`$ of size $`g`$. A *fiber* is a coset $`x+U`$, with label $`y=\phi(x)`$ given by the monic vanishing polynomial $`\phi`$ of $`U`$.

Each fiber is contained in one block. Its points have the same label because $`\phi`$ is additive and has kernel $`U`$. Distinct fibers have distinct labels. We need one more fact to use them as a smaller Reed–Solomon code.

Expand $`P`$ in the basis $`x^i\phi(x)^j`$ with $`0\le i\lt g`$. This is possible because the degrees $`i+gj`$ cover each nonnegative integer once. Since $`\deg P\lt L-T`$ and $`g`$ divides both lengths,

```math
P(x)=\sum_{i=0}^{g-1}x^i Q_i(\phi(x)),\qquad
\deg Q_i\lt (L-T)/g.
```

On a fiber the degree in $`x`$ is below $`g`$ after fixing the label. Its top coefficient is $`Q_{g-1}(y)`$. Lagrange interpolation on the roots of $`\phi(x)+y`$ gives this coefficient by summing the values divided by the common nonzero derivative $`\phi'`$.

```math
\sum_{x:\phi(x)=y}P(x)=\phi'\, Q_{g-1}(y).
```

The fiber sums therefore form a code with $`L/g`$ positions and dimension $`(L-T)/g`$. Interpolate the missing sums, then XOR out the known members of each affected fiber to reveal its single missing value.

For `192+64` and groups of eight, 256 points become 32 sums, 24 of which determine the rest. The planner must separate the targets, avoid punctures in the needed groups and find enough complete parity groups. If it cannot, another recovery method handles the same erasures.

---

← [Block layouts and decoding](03-lch-layouts-and-quotient.md) · [All chapters](../../math_details.md) · [PHILCH16](04-tower-lch-philch16.md) →
