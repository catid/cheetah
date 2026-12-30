# 2. How does an additive FFT share work?

At the two points `d7` and `d6`, the line $`a+bx`$ has values $`a+\mathtt{D7}b`$ and $`a+\mathtt{D6}b`$. The two points differ by one in the field, so **the second value is the first plus $`b`$**. Both evaluations together need only one multiplication.

The [Lin–Chung–Han (LCH) basis](08-references.md#ref-lch2014) lets us repeat this trick on halves of a block. Understanding why takes two steps. First arrange the points in pairs, then choose polynomials that are constant on larger groups of points.

## Why add the points?

A usual radix-two FFT uses roots of unity of power-of-two order. The nonzero elements of $`\mathbb F_{2^b}`$ form a multiplicative group of odd order $`2^b-1`$. No element of order two exists.

Under addition the same field is a vector space over $`\mathbb F_2`$. A subspace of dimension $`j`$ has exactly $`2^j`$ points. This is the starting point for [additive transforms](08-references.md#ref-gm2010).

Choose independent vectors $`v_0,\ldots,v_{D-1}`$. For an integer $`i`$ with bits $`i_j`$, define

```math
\begin{aligned}
V_j&=\mathrm{span}_{\mathbb F_2}(v_0,\ldots,v_{j-1}),\\
v(i)&=\sum_j i_jv_j,\\
\omega_i&=\gamma+v(i).
\end{aligned}
```

Here $`V_0=\{0\}`$ and $`\gamma`$ is a common shift, zero for the public plans. A *coset* is a translated subspace $`a+V_j`$. Every aligned run of $`2^j`$ indices gives such a coset. The common shift cancels in differences, so $`\omega_i+\omega_k=v(i\mathbin{\mathrm{xor}}k)`$.

Write $`e_i=v_i`$ for the first eight vectors. They form the [Cantor chain](08-references.md#ref-cantor1989) in [gf256.hpp](../../src/internal/core/gf256.hpp). Each **point** is the XOR of the vectors selected by its index.

```text
Vector index        0   1   2   3   4   5   6   7
Byte vector        01  d7  4e  0a  c5  48  09  fa
Point at index     00  01  d7  d6  4e  4f  99  98
```

For example, binary `110` selects `d7 ⊕ 4e = 99`. These are the pairs in the [four-byte example](../../codec_details.md#3-how-can-many-parity-rows-share-work).

## Which polynomial is constant on a coset?

The monic polynomial vanishing on $`V_j`$ is $`s_j(x)=\prod_{a\in V_j}(x+a)`$. Since $`V_{j+1}`$ is the disjoint union of $`V_j`$ and $`v_j+V_j`$, induction gives

```math
\begin{aligned}
s_0(x)&=x,\\
\rho_j&=s_j(v_j),\\
s_{j+1}(x)&=s_j(x)^2+\rho_j s_j(x).
\end{aligned}
```

Indeed $`s_0`$ is additive. If $`s_j`$ is additive, the product over the second half is $`s_j(x+v_j)=s_j(x)+\rho_j`$. Squaring and scalar multiplication preserve additivity, proving the induction step. Independence makes $`\rho_j\ne0`$.

On $`a+V_j`$ the value is always $`s_j(a)`$. Normalize with $`\bar s_j=s_j/\rho_j`$ so the value rises by one when we add $`v_j`$. The formal derivative is also particularly simple, since the derivative of a square vanishes in characteristic two.

```math
\kappa_j=s_j'(x)=\prod_{i=0}^{j-1}\rho_i,\qquad
\bar s_j'(x)=\kappa_j/\rho_j.
```

For the byte chain $`e_0=1`$ and $`e_i^2+e_i=e_{i-1}`$. Thus applying $`x\mapsto x^2+x`$ exactly $`j`$ times to $`e_j`$ yields one. Inductively $`\rho_j=\kappa_j=1`$.

The tower bases preserve this normalization across several shorter chains. For example, $`v_8^2+v_8=\mathtt{20}`$ while $`v_7=\mathtt{FA}`$. [PHILCH16](04-tower-lch-philch16.md) and [PHILCH32](05-tower-lch-philch32.md) explain the boundaries.

## How does a butterfly split a polynomial?

For $`k=\sum_j k_j2^j`$, take the basis element

```math
X_k(x)=\prod_{j:k_j=1}\bar s_j(x).
```

Its degree is $`k`$ because the degrees of the factors are the powers of two selected by the bits. One polynomial of each degree gives a basis. In particular, $`X_0=1`$, $`X_1=x`$, $`X_2=x^2+x`$ and $`X_3=x(x^2+x)`$ for the byte chain.

Split a polynomial of degree below $`2^{j+1}`$ by bit $`j`$ of the coefficient index. Write it as $`P=A+\bar s_j B`$ with both parts of degree below $`2^j`$. On the left and right halves of $`a+V_{j+1}`$, the multiplier is respectively $`w=\bar s_j(a)`$ and $`w+1`$.

For each pair of coefficients $`(x,y)`$, the forward and inverse *butterflies* are

```math
\begin{aligned}
L&=x+wy,& R&=L+y,\\
y&=L+R,& x&=L+wy.
\end{aligned}
```

Recurse on the two halves to evaluate. Run the levels in reverse to interpolate. A block of size $`T=2^t`$ has $`tT/2`$ butterflies. A multiplier of zero or one only needs an XOR and possibly an exchange.

### What changes when we group four or eight points?

| Group | Levels | Positions holding multipliers | Butterfly products before shortcuts |
| --- | ---: | ---: | ---: |
| 2 | 1 | 1 | 1 |
| 4 | 2 | 3 | 4 |
| 8 | 3 | 7 | 12 |

At eight points, four pairs use the top multiplier, two pairs each use the next two, and one pair each uses the final four. Grouping the levels reduces trips through memory. It leaves the same twelve products before simplification.

### Why do four points sometimes use a fixed transform?

Let $`z=s_j(x)`$ on a pair of adjacent levels with unit normalization. Then $`s_{j+1}=z^2+z`$. For $`\zeta=s_j(v_{j+1})`$, normalization at the next level implies $`\zeta^2+\zeta=1`$. Thus the four values of $`z`$ are a translate by $`\mu`$ of $`0,1,\zeta,\zeta+1`$.

Write $`k=\mu^2+\mu`$. Substituting $`z+\mu`$ for $`z`$ adds $`\mu`$ to the second basis function $`z`$ and $`k`$ to the third, $`z^2+z`$. Expanding their product gives the fourth column of the translation matrix.

```math
S(\mu)=\begin{pmatrix}
1&\mu&k&\mu k\\
0&1&0&k\\
0&0&1&\mu\\
0&0&0&1
\end{pmatrix}.
```

Now evaluate the four functions $`1,z,z^2+z,z(z^2+z)`$ at the unshifted points. Each row below corresponds to one point.

```math
D=\begin{pmatrix}
1&0&0&0\\
1&1&0&0\\
1&\zeta&1&\zeta\\
1&\zeta+1&1&\zeta+1
\end{pmatrix}.
```

For coefficient column $`a`$, the result is $`D S(\mu)a`$. Translating twice cancels, so $`S(\mu)^2=I`$. At $`\mu=0`$ the translation disappears. In $`D`$, multiplying $`a_1+a_3`$ by $`\zeta`$ once suffices for both bottom rows.

A general translation adds up to five products. The [quadratic tower implementation](../../src/internal/regime2b/regime2b_tower_lch.cpp) checks the multiplier before choosing this factorization.

## Why is the derivative just XOR?

Apply the product rule to $`X_k`$. Differentiating the factor corresponding to a set bit removes that bit and contributes the constant $`\kappa_j/\rho_j`$.

```math
X_k'(x)=\sum_{j:k_j=1}\frac{\kappa_j}{\rho_j}X_{k-2^j}(x).
```

For Cheetah's bases each constant is one. For example, $`X_3'=X_2+X_1`$. To differentiate $`P=\sum_k a_kX_k`$, add the original $`a_k`$ into each output indexed by clearing one set bit of $`k`$. No field multiplications are needed.

This matters in erasure recovery. The locator is zero at a missing point, but its derivative there is the product of all the other factors. [The next chapter](03-lch-layouts-and-quotient.md) uses that product to recover the value.

[Lean subspace and basis proofs](../../proofs/tower_lch_shard_ec/TowerLchShardEc/SubspaceCantor.lean) · [Butterflies and derivatives](../../proofs/tower_lch_shard_ec/TowerLchShardEc/LchButterfliesAlg5.lean)

---

← [Cauchy and tower proofs](01b-cauchy-and-tower-proofs.md) · [All chapters](../../math_details.md) · [Block layouts and decoding](03-lch-layouts-and-quotient.md) →
