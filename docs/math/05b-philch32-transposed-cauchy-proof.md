# 5b. How do we recover scattered targets together?

Suppose two unknown weighted symbols are at points `4e` and `d6` in the byte field. After removing known contributions and normalizing the rows, three observations remain.

| Point | `00` | `01` | `d7` |
| --- | --- | --- | --- |
| Residual | `a8` | `f5` | `14` |

We will recover **`22 33`** from these observations. This small calculation illustrates the algebra of the [large-field decoder](05-tower-lch-philch32.md). The implementation reserves the product tree for larger patterns.

## What does the transposed operator compute?

Take distinct targets $`x_0,\ldots,x_{b-1}`$ and an observed set $`O`$ of at least $`b`$ points, disjoint from the targets. The [scaled Cauchy form](06-shard-ec-syndromes.md) gives the following relation after dividing each parity residual by its row factor. The unknown $`E_j`$ has a known nonzero column factor $`a_j`$.

```math
R_u=\sum_{j=0}^{b-1}\frac{a_j E_j}{u+x_j}\qquad (u\in O).
```

Let $`\Omega`$ be a size-$`q`$ coset containing $`O`$. Its vanishing polynomial has derivative one on Cheetah's basis. Define

```math
\begin{aligned}
P(X)&=\prod_j(X+x_j),\\
D(X)&=\prod_{u\in O}(X+u),\\
C(X)&=\prod_{w\in\Omega\setminus O}(X+w).
\end{aligned}
```

Since $`(DC)'=1`$, at every observation $`D'(u)C(u)=1`$. This lets us reuse the same linear operator for the payload and the normalization.

```math
(U^\top\eta)_i=\sum_{u\in O}\eta_u\frac{P(u)}{u+x_i}.
```

### Why does the payload formula work?

After canceling each denominator, the following expression is a polynomial of degree below $`b`$.

```math
H(X)=\sum_j a_jE_j\frac{P(X)}{X+x_j}.
```

At an observation, $`H(u)=P(u)R_u`$. At a target all but one term vanish and $`H(x_i)=P'(x_i)a_iE_i`$. Interpolating $`H`$ at the observations and evaluating at $`x_i`$ gives

```math
P'(x_i)a_iE_i=D(x_i)\bigl(U^\top\eta^{\rm pay}\bigr)_i,
\qquad \eta^{\rm pay}_u=R_u C(u).
```

This uses $`D(x_i)\ne0`$ and never divides by $`C(x_i)`$. The identity remains valid for a target in $`\Omega\setminus O`$, including a spillover point when the residuals are properly normalized.

### Where does the derivative ratio come from?

Every element of a finite binary field has a unique square root. Set $`\eta^{(0)}_u=\sqrt{C(u)/P(u)}`$. Squaring a sum introduces no cross terms, so

```math
\bigl((U^\top\eta^{(0)})_i\bigr)^2
=\sum_{u\in O}\frac{P(u)}{D'(u)(u+x_i)^2}.
```

Interpolate the degree-$`b-1`$ polynomial $`P(X)/(X+x_i)`$ on $`O`$ and evaluate it at $`x_i`$. Its value there is $`P'(x_i)`$. The interpolation formula is exactly the sum above multiplied by $`D(x_i)`$. Hence

```math
\bigl((U^\top\eta^{(0)})_i\bigr)^2=\frac{P'(x_i)}{D(x_i)},\qquad
E_i=\frac{(U^\top\eta^{\rm pay})_i}
{a_i\bigl((U^\top\eta^{(0)})_i\bigr)^2}.
```

One scalar input column gives all normalization factors and can be reused across payload positions.

### Finish the example

Use $`\Omega=\{\mathtt{00},\mathtt{01},\mathtt{D7},\mathtt{D6}\}`$, excluding `d6` from $`O`$. Take both column factors to be one. The two rows of $`U^\top`$ are just the differences from the opposite target, since $`P`$ has two factors.

```text
                            Observations
                              00  01  d7
P(u)                          93  0a  99
C(u)                          d6  d7  01
Payload input                 7a  9a  14
Square-root input             0b  dc  45

Row for 4e                    d6  d7  01
Row for d6                    4e  4f  99
```

Multiplying by the payload column gives `a9 2a`. Multiplying by the square-root column and squaring gives `4e 98`. The two field divisions are `a9 / 4e = 22` and `2a / 98 = 33`. One target belongs to the unobserved part of the coset, and the other is outside it.

## How does a product tree avoid a dense matrix?

Split the targets into balanced sets with $`P=P_LP_R`$. In the left branch, absorb $`P_R(u)`$ into the input. The remaining function $`h_i(X)=P_L(X)/(X+x_i)`$ has degree below the number of left targets.

Round that number up to a power of two $`f=2^k`$. Partition the parent grid into translates by $`\delta`$ of a base coset of size $`f`$. Write $`F_\delta,I_\delta`$ for evaluation and interpolation there. The evaluations of $`h_i`$ on a translated coset equal $`M_\delta h_i|_0`$ for $`M_\delta=F_\delta I_0`$.

For a distinct coset, using the same within-coset offsets $`r,s\in V_k`$ gives the Lagrange entry

```math
(M_\delta)_{rs}=\frac{s_k(\delta)}{\delta+r+s}.
```

It is symmetric. The reverse displacement is also $`\delta`$, so $`M_\delta^\top=F_0 I_\delta`$. Move each matrix to the other side of the dot product. Extending inputs by zero off $`O`$, the smaller input to the left branch is

```math
\eta_L=(\eta P_R)|_0+
 F_0\left(\sum_{\delta\ne0} I_\delta\bigl((\eta P_R)|_\delta\bigr)\right).
```

The right branch exchanges $`L`$ and $`R`$. If a monic sibling polynomial has degree exactly its grid size, subtract the grid's monic vanishing polynomial before interpolation and restore it on the translated grids.

At the root, the work to reduce $`q`$ observations to grids of size $`O(b)`$ is $`O(q(1+\log q))`$. At each later depth the grid lengths sum to $`O(b)`$ and transforms add a logarithmic factor. The balanced descent therefore costs $`O(q(1+\log q)+b(1+\log^2 b))`$ field operations.

## How many independent checks do two projections give?

This is a separate algebraic question about grouped losses. Cheetah's [production recovery code](../../src/internal/regime2b/regime2b_tower_lch32.cpp) uses the transposed calculation above. The next results describe what one can prove about a proposed pair of checks.

On a binary space $`V`$ of size $`R`$, take subspaces $`W,U`$. Write $`L_W(x)=\prod_{w\in W}(x+w)`$ and similarly for $`U`$. Each map is constant on cosets of its kernel and separates distinct cosets.

The powers of $`L_W`$ from zero through $`q-1`$, with $`q=R/\lvert W\rvert`$, span every function on $`V`$ constant on $`W`$-cosets. Indeed there are $`q`$ distinct labels and ordinary interpolation prescribes their values. Let $`p=R/\lvert U\rvert`$ for the other projection.

A function belongs to both spaces precisely when it is invariant under all translations in $`W+U`$. Thus the overlap and number of additional independent checks are

```math
\begin{aligned}
\dim(\mathcal V_W\cap\mathcal V_U)
 &=\frac{R}{\lvert W+U\rvert}
 =p\,\frac{\lvert W\cap U\rvert}{\lvert W\rvert},\\
\dim(\mathcal V_W+\mathcal V_U)-q
 &=p\left(1-\frac{\lvert W\cap U\rvert}{\lvert W\rvert}\right).
\end{aligned}
```

Restriction to particular erased coordinates can reduce rank further. If the first $`q`$ rows have an invertible pivot block $`A`$, block elimination gives the exact rank on that selection.

```math
\mathrm{rank}\,\begin{pmatrix}A&B\\H&J\end{pmatrix}
=q+\mathrm{rank}(J+HA^{-1}B).
```

For $`q+s`$ erasures the last matrix has $`p`$ rows and $`s`$ columns. We need full **column** rank.

## Can a test on entire groups replace a test on individual losses?

Suppose the missing positions are $`m`$ disjoint translates $`c_i+T`$ of a binary subspace of size $`t`$. Let $`M`$ be a matrix of checks with a row space invariant under translation by $`T`$. The polynomial rows above have this property because a translation adds a constant to each projected variable, preserving its degree bound.

If the kernel of $`M`$ contains a nonzero vector, it contains a nonzero vector **constant on each group**. To prove it, take a basis of translations $`\tau_g`$ in turn. They commute, and

```math
(I+\tau_g)^2=I+2\tau_g+\tau_g^2=0.
```

If the current vector is fixed, keep it. Otherwise replace it by its nonzero image under $`I+\tau_g`$. This stays in the kernel, becomes fixed by $`\tau_g`$ and retains all earlier invariances. After the last translation it is constant on each coset.

### Which checks survive summing a group?

Let $`\phi=L_W`$. If $`W\cap T\ne\{0\}`$, every image occurs an even number of times, so every sum of a polynomial in $`\phi`$ vanishes on that group.

Otherwise $`B=\phi(T)`$ has size $`t`$. If $`t\mid q`$, use the polynomial basis $`Z^j L_B(Z)^k`$ with $`0\le j\lt t`$, $`0\le k\lt q/t`$. The factor $`L_B(\phi(x))=L_{W+T}(x)`$ is constant over a group. Lagrange interpolation of the top coefficient, as in [quotient repair](03b-lch-decoding-proofs.md#what-if-we-xor-a-group-before-multiplying), gives

```math
\sum_{x\in c_i+T}\phi(x)^j L_B(\phi(x))^k
=\begin{cases}
0,& j\lt t-1,\\
L_B'(0)L_{W+T}(c_i)^k,&j=t-1.
\end{cases}
```

The derivative factor is nonzero. After dividing it out, each injective projection contributes $`q/t`$ or $`p/t`$ Vandermonde rows. When both projections are injective on $`T`$ and both row counts are divisible by $`t`$, testing full column rank reduces from $`(q+p)\times mt`$ to $`(q/t+p/t)\times m`$. For $`(q,p,t,m)=(1024,64,16,65)`$ that means $`1088\times1040`$ becomes $`68\times65`$.

### A rank test you can reproduce

In the byte field take the eight values `00` through `07` as $`V`$. Use $`T=\{0,1\}`$, $`W=\{0,2\}`$ and $`U=\{0,4\}`$. Then $`q=p=4`$ and the two sets of checks overlap in two dimensions.

Lose the three pairs starting at `00`, `02` and `04`. Each projection contributes a row of ones and a row of group labels. For the first projection the final label is `04·05·06·07 = 75`. For the second the middle label is `02·03·06·07 = 6c`.

```text
Group start          00   02   04
First projection     01   01   01
                     00   00   75
Second projection    01   01   01
                     00   6c   00
```

The last two nonconstant rows isolate the last two columns. An all-ones row then isolates the first. The reduced matrix has rank three, so the full eight-by-six matrix has rank six. Adding the pair at `06` would require a fourth independent reduced row. The duplicate all-ones rows prevent that.

[The Lean development](../../proofs/tower_lch_shard_ec/TowerLchShardEc/TowerToomTransposed.lean) covers transposed recovery and squaring, the overlap dimension, the fixed-vector argument and the coset sums. The tree cost and numerical examples here follow from those identities and the stated arithmetic model.

---

← [PHILCH32](05-tower-lch-philch32.md) · [All chapters](../../math_details.md) · [Syndromes](06-shard-ec-syndromes.md) →
