# 1b. How do the repair weights and tower products follow?

Suppose two data shards are missing and both surviving parity rows have nontrivial weights. You can invert a two-by-two matrix by hand. With 64 missing shards, it helps to have a formula that gives one inverse entry at a time.

The first proof derives that formula for the [normalized Cauchy matrix](01-reed-solomon-and-towers.md). The next two show why the same byte arithmetic works for larger fields.

## How do we invert a Cauchy submatrix?

Select $`m`$ surviving parity labels $`Y_i`$ and $`m`$ missing data labels $`X_j`$. Write $`y_0`$ for the label of parity row zero, even if that row was lost. All labels in the two selected sets are distinct. Define

```math
\begin{aligned}
A(z)&=\prod_i(z+Y_i),\\
B(z)&=\prod_j(z+X_j),\\
C_{ij}&=\frac1{Y_i+X_j}.
\end{aligned}
```

The derivative $`A'(Y_i)`$ is the product of the differences from every *other* row label, so it is nonzero. The same holds for $`B'(X_j)`$.

Cancel the factor $`z+X_j`$ in the numerator of the following rational function. All remaining poles are simple, at the $`Y_i`$.

```math
\frac{B(z)}{A(z)(z+X_j)}
 =\sum_i\frac{B(Y_i)}
 {A'(Y_i)(Y_i+X_j)(z+Y_i)}.
```

To check this identity, multiply both sides by $`A`$. Each side is a polynomial of degree below $`m`$, and they agree at all $`m`$ row labels.

At $`z=X_k`$ the left side is zero for $`j\ne k`$ and $`B'(X_j)/A(X_j)`$ for $`j=k`$. These are precisely the equations for an inverse, after scaling the row. This gives [Schechter's formula](08-references.md#ref-schechter1959) in characteristic two.

```math
(C^{-1})_{ji}=
\frac{A(X_j)B(Y_i)}
{B'(X_j)A'(Y_i)(Y_i+X_j)}.
```

Cheetah scales row $`i`$ by $`Y_i/y_0`$ and column $`j`$ by $`y_0+X_j`$. Undo the column scaling on the left of the inverse and the row scaling on the right. With $`G_*`$ denoting the selected normalized matrix, the result is

```math
\begin{aligned}
a_j&=\frac{A(X_j)}{(y_0+X_j)B'(X_j)},&
b_i&=\frac{y_0 B(Y_i)}{Y_i A'(Y_i)},\\
(G_*^{-1})_{ji}&=\frac{a_j b_i}{Y_i+X_j}.
\end{aligned}
```

### Can we apply the inverse directly to survivors?

Take the label $`x_s`$ of a surviving data shard. Substitute $`z=x_s`$ into the partial fractions above. Writing $`c_s=(y_0+x_s)B(x_s)/A(x_s)`$, we obtain the coefficient of this survivor after multiplying its column by the inverse.

```math
\begin{aligned}
\sum_i(G_*^{-1})_{ji}G_{r_i,s}
 &=a_j(y_0+x_s)
   \sum_i\frac{B(Y_i)}{A'(Y_i)(Y_i+X_j)(Y_i+x_s)}\\
 &=\frac{a_j c_s}{X_j+x_s}.
\end{aligned}
```

For missing data index $`j_*`$ with label $`X_j`$, use the surviving parity indices $`r_i`$ and surviving data set $`S_D`$ directly.

```math
d_{j_*}=\sum_i\frac{a_j b_i}{Y_i+X_j}\,p_{r_i}
       +\sum_{s\in S_D}\frac{a_j c_s}{X_j+x_s}\,d_s.
```

The inverse needs $`O(m^2)`$ field operations. Forming all the survivor weights needs $`O(mK)`$. A batch of nonzero denominators can share a single inversion by forming prefix products and walking back through them. The payload then uses the same weights at every symbol position.

See [direct recovery](../../src/internal/regime0/regime0_direct.cpp) and the Lean statement `schechter_normalizedCauchy_inv_and_merged_repair`. The formula assumes the Cauchy rows. The Vandermonde pair has its own [two-equation solution](01-reed-solomon-and-towers.md).

## Why are the two extensions fields?

In $`F_b=\mathbb F_{2^b}`$, the absolute trace is

```math
\mathrm{Tr}_b(a)=\sum_{i=0}^{b-1}a^{2^i}.
```

Squaring permutes the terms, so $`\mathrm{Tr}_b(r^2+r)=0`$. If $`a`$ has trace one, $`X^2+X+a`$ has no root in $`F_b`$. A quadratic with no root is irreducible.

For $`\alpha=\mathtt{20}`$ in the `0x11D` byte field, repeated squaring gives trace one. From $`u^2=u+\alpha`$, eight squarings give

```math
u^{256}=u+\sum_{i=0}^7\alpha^{2^i}=u+1.
```

The relative trace of $`\beta=\alpha u`$ down to the byte field is $`\beta+\beta^{256}=\alpha`$. Its absolute trace is therefore one as well. The second extension $`v^2=v+\beta`$ gives $`v^{65536}=v+1`$.

We also need the effect of just eight squarings on $`v`$. These are the successive squares of $`\beta`$, written high byte first with the coefficient of $`u`$ in the high byte.

```text
2000 ⊕ 7426 ⊕ b463 ⊕ 6a7d ⊕ fd23 ⊕ e6e0 ⊕ bef4 ⊕ 2e0e = 0101
```

Consequently $`v^{256}=v+u+1`$. This is the key to [the 24-dimensional evaluation space](05-tower-lch-philch32.md).

### Why can another byte representation give the same product?

The substitution $`X\mapsto X+1`$ preserves sums and products. Applying it twice gives the identity. Expanding over $`\mathbb F_2`$ gives

```math
\begin{aligned}
&(X+1)^8+(X+1)^4+(X+1)^3+(X+1)^2+1\\
&\qquad = X^8+X^4+X^3+X+1.
\end{aligned}
```

Thus `0x11D` and `0x11B` are related by a self-inverse change of basis. This justifies converting inputs and results around a multiplier for the second polynomial. The [hardware guide](../../simd_details.md) explains the constant-multiplier case. Stored symbols use `0x11D`.

## How can seven byte products multiply two four-byte symbols?

Two nested Karatsuba steps use nine variable byte products. For a long sum of products, Cheetah can pay for a change of coordinates once per input and once per output, then use seven products per input-output pair. The source calls this Toom-2.5.

Write $`a=a_0+a_1u+a_2v+a_3uv`$. The relation $`v^2+v=\alpha u`$ eliminates $`u`$.

```math
\begin{aligned}
U(t)&=\alpha^{-1}(t^2+t),\\
P_a(t)&=a_0+a_1 U(t)+t\bigl(a_2+a_3 U(t)\bigr).
\end{aligned}
```

Now $`P_a(v)=a`$ and $`\deg P_a\le3`$. The product of two such polynomials has degree at most six. Six distinct evaluations and its leading coefficient determine it uniquely. Subtract two candidates to see why. Their difference has degree at most five and six roots.

### Which seven coordinates are cheap to evaluate?

Set $`h=\alpha^{-1}=\mathtt{6C}`$, $`\zeta=\mathtt{D7}`$ and $`\gamma=\sqrt{\alpha}=\mathtt{2E}`$. Use points $`0,1,\infty,\zeta,\zeta+1,\gamma,\gamma+1`$ in that order. At infinity store $`a_3`$, the leading coefficient scaled by $`\alpha`$.

At any two points $`t,t+1`$, the value of $`U`$ is the same. Their evaluations add to $`a_2+a_3U(t)`$. At $`\zeta`$ we have $`U(\zeta)=h`$, and at $`\gamma`$ we have $`U(\gamma)=1+h\gamma`$ and $`\gamma U(\gamma)=\gamma+1`$.

Define $`m_1=ha_1`$, $`m_3=ha_3`$ and $`b=a_2+m_3`$. Substitution gives

```math
\begin{aligned}
(e_0,e_1,e_2)&=(a_0,a_0+a_2,a_3),\\
e_3&=a_0+m_1+\zeta b,\\
e_4&=e_3+b,\\
e_5&=a_0+a_1+a_3+\gamma(m_1+a_2+a_3),\\
e_6&=e_5+a_2+a_3+\gamma m_3.
\end{aligned}
```

The two products by $`h`$, one by $`\zeta`$ and two by $`\gamma`$ give five constant multiplications per input.

### How do we get four coefficients back?

For one output form $`p_k=\sum_j e_k(w_j)e_k(a_j)`$. Put $`L=h^2p_2`$ to undo the scaling at infinity. For the finite points $`t_i`$, let $`\ell_i`$ be the six-point Lagrange polynomials. The product sum is

```math
Q(t)=Lt^6+\sum_{i\ne2}(p_i+Lt_i^6)\ell_i(t).
```

Evaluate at $`v`$ and reduce with $`v^2=v+\alpha u`$ and $`u^2=u+\alpha`$. Column $`i\ne2`$ of the matrix below is the coordinate vector of $`\ell_i(v)`$. Column 2 is $`h^2(v^6+\sum_{i\ne2}t_i^6\ell_i(v))`$.

```text
         p0  p1  p2  p3  p4  p5  p6
1        bd  00  89  03  67  be  66
u        2e  00  69  4d  f4  19  8e
v        bd  bd  00  64  64  d8  d8
u·v      2e  2e  00  b9  b9  97  97
```

The repeated coefficients in the bottom rows let us add the paired inputs first. That leaves $`6+6+3+3=18`$ constant multiplications for reconstruction, independent of the number of sources.

The Lean theorem `pascal_shift_0x11D_0x11B_and_toom25_gf32` proves the substitution, evaluation identities and uniqueness argument. The numerical matrix and a compile-time product check are in [r2b32_kernel_table.hpp](../../src/internal/regime2b/r2b32_kernel_table.hpp).

---

← [Reed–Solomon and field arithmetic](01-reed-solomon-and-towers.md) · [All chapters](../../math_details.md) · [The additive FFT](02-additive-fft-lch-basis.md) →
