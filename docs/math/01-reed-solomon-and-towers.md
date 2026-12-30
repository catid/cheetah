# 1. Why can any K shards recover the data?

In a `4+2` stripe, losing two data shards leaves two equations. Losing one data shard and one parity shard leaves one equation. Losing both parity shards leaves all the data. The code must work in **all three** cases.

Take one symbol position across the stripe. Write $`d`$ for the $`K`$ data symbols, $`p`$ for the $`R`$ parity symbols and $`N=K+R`$. A systematic encoder stores $`(d,p)`$ with $`p=Gd`$. The [byte layout](../../codec_details.md#6-how-do-the-bytes-fit-together) determines which bytes make up each symbol.

## What does the polynomial guarantee?

Choose $`N`$ distinct points in a field $`F`$. A polynomial $`f`$ of degree below $`K`$ is uniquely determined by its values at any $`K`$ points. If two candidates agree there, their difference has more roots than its degree permits.

For surviving indices $`I`$ with $`\lvert I\rvert=K`$, use the Lagrange interpolation formula. The factor for index $`i`$ equals one at its own point and zero at every other survivor.

```math
f(x)=\sum_{i\in I} f(\xi_i)
  \prod_{\substack{j\in I\\j\ne i}}
  \frac{x-\xi_j}{\xi_i-\xi_j}.
```

That gives the [Reed–Solomon construction](08-references.md#ref-rs1960). A *generalized* Reed–Solomon code can also multiply each evaluation by a fixed nonzero weight. Divide the weight out before interpolating.

Distinct codewords differ at $`N-(K-1)=R+1`$ or more positions. No code of this size can have greater minimum distance, since deleting $`R+1`$ positions leaves too few coordinates to distinguish all messages. This is the **maximum distance separable** (MDS) property.

## How can we check the matrix directly?

Let $`J`$ contain the $`d_{\rm lost}`$ missing data indices. At most $`R-d_{\rm lost}`$ parity shards can also be missing, so we can select $`d_{\rm lost}`$ surviving rows $`I`$. Write $`S_D`$ for the surviving data indices.

```math
G_{I,J}d_J=p_I-G_{I,S_D}d_{S_D}.
```

The right side is known. Every square submatrix of $`G`$ must be nonsingular, since each could be the matrix on the left. Conversely, this condition solves every admissible erasure pattern.

### One or two parity rows

In characteristic two, subtraction and addition are both XOR. A single all-ones row recovers any one erasure. With two parity rows in byte-field `DIRECT`, set $`g=\mathtt{02}`$ and use

```math
G=\begin{pmatrix}
1&1&1&\cdots&1\\
1&g&g^2&\cdots&g^{K-1}
\end{pmatrix}.
```

Each entry is nonzero. A two-column determinant is $`g^a+g^b`$ for $`a\ne b`$. The element $`g`$ has order 255 and $`K\le254`$, so this determinant cannot vanish.

If the residuals are $`s_0=d_a+d_b`$ and $`s_1=g^a d_a+g^b d_b`$, then

```math
d_b=\frac{s_1+g^a s_0}{g^a+g^b},
\qquad d_a=s_0+d_b.
```

For $`a=1`$ and $`b=2`$, the denominator is `06`. That is the [two-byte calculation](../../codec_details.md#1-recover-two-bytes-by-hand). The parity-check matrix has columns $`(1,g^j)^\top`$, $`(1,0)^\top`$ and $`(0,1)^\top`$. The last column is the projective point at infinity.

### Why is the first Cauchy row all ones?

For other `DIRECT` codes with parity, start with $`C_{rj}=1/(y_r+x_j)`$. The labels are the field bit patterns of the **integer** indices $`K+r`$ and $`j`$. This separates the nonzero row labels $`y_r`$ from the column labels $`x_j`$, with $`x_0=0`$.

Multiply each row by $`y_r/y_0`$ and each column by $`y_0+x_j`$. The result is the normalized Cauchy matrix

```math
G_{rj}=\frac{y_r(y_0+x_j)}{y_0(y_r+x_j)}.
```

Substitute $`r=0`$ or $`j=0`$ and the expression reduces to one. This gives $`K+R-1`$ unit entries. For `10+4`, 13 of the 40 contributions therefore need only XOR.

To see why every square minor survives, suppose a linear combination of $`m`$ unscaled columns vanishes on $`m`$ selected rows. Multiply $`\sum_j a_j/(z+x_j)`$ by $`\prod_j(z+x_j)`$ over the selected columns. The resulting polynomial has degree below $`m`$ and vanishes at every selected row label.

It must vanish identically. Evaluation at each $`x_j`$ then forces $`a_j=0`$. Nonzero scaling preserves independence. The [explicit inverse](01b-cauchy-and-tower-proofs.md) turns this proof into repair weights.

### What changes when one data shard changes?

Let $`U`$ be the set of changed indices. With $`p=Gd`$ and new data $`d'`$, linearity gives

```math
p'_r=p_r+\sum_{j\in U}G_{rj}(d'_j+d_j).
```

This identity also holds when a transform computes $`Gd`$ implicitly. In the [column evaluator](../../src/internal/core/generator_column.hpp), the coefficient is the parity response to a unit input in column $`j`$. It depends only on the plan and the indices.

## Which arithmetic do the symbols use?

A byte is the polynomial whose coefficients are its bits, low bit first. Multiplication reduces the polynomial product modulo

```math
m(X)=X^8+X^4+X^3+X^2+1
\qquad(\mathtt{0x11D}).
```

For example, `80·02 = 1d`. Carryless multiplication gives $`X^8`$, and reduction leaves $`X^4+X^3+X^2+1`$. The byte field $`F_8=\mathbb F_{2^8}`$ contains the four-element subfield generated by $`\zeta=\mathtt{D7}`$, with $`\zeta^2=\zeta+1=\mathtt{D6}`$.

Use the byte field twice to build a quadratic extension, then repeat with pairs of those elements. The subscript on $`F_b`$ counts **bits**.

| Field | One element | Reduction rule |
| --- | --- | --- |
| $`F_8`$ | One byte | $`m(X)=0`$ |
| $`F_{16}`$ | $`a_0+a_1u`$ over $`F_8`$ | $`u^2=u+\alpha`$, $`\alpha=\mathtt{20}`$ |
| $`F_{32}`$ | $`A+Bv`$ over $`F_{16}`$ | $`v^2=v+\beta`$, $`\beta=\alpha u=\mathtt{2000}`$ |

These quadratic polynomials have no roots in their respective base fields. The [trace argument](01b-cauchy-and-tower-proofs.md) explains the choice of constants. See [gf256.hpp](../../src/internal/core/gf256.hpp) and [gf65536_tower.hpp](../../src/internal/core/gf65536_tower.hpp) for the arithmetic.

### How many byte products make a two-byte product?

Fix $`w=w_0+w_1u`$. Prepare $`w_0`$, $`\alpha w_1`$ and $`w_0+w_1`$ once. For each input $`a=a_0+a_1u`$, form

```math
\begin{aligned}
p_0&=a_0w_0,\\
p_1&=a_1(\alpha w_1),\\
p_2&=(a_0+a_1)(w_0+w_1),\\
aw&=(p_0+p_1)+(p_0+p_2)u.
\end{aligned}
```

Expanding the high component cancels $`a_0w_0`$, leaving the two cross products and $`a_1w_1`$ from reducing $`u^2`$. This is Karatsuba multiplication with a fixed coefficient. A byte weight has $`w_1=0`$, so two independent byte products suffice.

For a sum of products, one can also accumulate $`\sum a_1w_1`$ and multiply that sum by $`\alpha`$ once. This uses distributivity, just as XORing deltas does.

### How do we divide?

Conjugation over the byte field sends $`u`$ to $`u+1`$. Multiplying a nonzero element by its conjugate gives a nonzero byte, the norm.

```math
\begin{aligned}
\overline a&=(a_0+a_1)+a_1u,\\
a\overline a&=a_0(a_0+a_1)+\alpha a_1^2,\\
a^{-1}&=\frac{\overline a}{a\overline a}.
\end{aligned}
```

For $`F_{32}`$ repeat the same calculation with $`v`$ and $`\beta`$. This reduces an inversion to a smaller field at each step. [Seven-point multiplication](01b-cauchy-and-tower-proofs.md) offers another way to handle sums of four-byte products.

[Engine selection](../USAGE.md#which-engine-and-shard-length-should-i-use) · [Hardware arithmetic](../../simd_details.md) · [Lean statements](../../proofs/tower_lch_shard_ec/Challenge.lean)

---

← [Overview](../../math.md) · [All chapters](../../math_details.md) · [Cauchy and tower proofs](01b-cauchy-and-tower-proofs.md) →
