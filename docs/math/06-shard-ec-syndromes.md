# 6. How do parity differences reveal a damaged shard?

Take the [`4+3` Cauchy matrix](../../codec_details.md#2-where-do-the-weights-come-from). One data byte changes from `33` to `32` while the original parity stays on disk.

| | Parity 0 | Parity 1 | Parity 2 |
| --- | --- | --- | --- |
| Stored | `44` | `5c` | `4a` |
| Computed from the damaged data | `45` | `00` | `0c` |
| XOR difference | `01` | `5c` | `46` |

The error was `01` in data shard 2, so the difference is exactly column 2 of the matrix. The decoder does not know the column or the error value in advance. The **syndrome** is the evidence it has to work with.

## How much damage can it identify?

One erroneous symbol anywhere in a shard makes that shard count once. Let $`e`$ count the union of corrupt surviving indices across all symbol positions, and let $`s`$ count known erasures. Data and parity both count.

Two distinct codewords differ in at least $`R+1`$ shards. Erasing $`s\le R`$ positions leaves distance at least $`R-s+1`$. If a received stripe were within $`e`$ errors of two different codewords, those survivors could differ in at most $`2e`$ positions. This proves uniqueness for

```math
2e+s\le R,\qquad e_{\max}=\left\lfloor\frac{R-s}{2}\right\rfloor.
```

The same proof covers whole shards. Two stripes that differ have at least one symbol position where the scalar codewords differ. That position alone accounts for at least $`R+1`$ differing shards before erasures.

**What happens outside the bound?** With `1+2`, three copies of `00` form a valid stripe. If two change to `01`, the observation `01 01 00` is only one error away from `01 01 01`. A bounded-distance decoder can accept that other stripe. A successful correction alone cannot establish the original contents beyond the bound.

## Why can location start with just R buffers?

Write $`G`$ for the parity matrix and $`H=[H_D\mid H_P]`$ for a parity-check matrix. Every valid stripe $`(D,GD)`$ satisfies $`H_D+H_PG=0`$. Let $`\widetilde D,\widetilde P`$ be received values with erasures treated as zero. Their differences from the original are $`E_D,E_P`$.

Re-encoding once and comparing against the received parity yields the **raw syndrome**. In characteristic two,

```math
Y=G\widetilde D+\widetilde P=GE_D+E_P.
```

Multiplying just those rows by $`H_P`$ gives all the algebraic checks.

```math
\begin{aligned}
H_PY&=H_PGE_D+H_PE_P\\
    &=H_DE_D+H_PE_P\\
    &=H\binom{E_D}{E_P}.
\end{aligned}
```

Erased values contribute their original symbols to $`E`$. A solver can use the known indices to remove these contributions. The library can process sections of the buffers at a time.

## Which weights turn those rows into moments?

In a generalized Reed–Solomon code, $`c_i=g_i f(\xi_i)`$ for distinct evaluation points $`\xi_i`$, nonzero weights $`g_i`$ and $`\deg f\lt K`$. Let $`W(X)=\prod_i(X+\xi_i)`$ over the transmitted points. The dual weights and checks are

```math
v_i=\frac1{g_iW'(\xi_i)},\qquad
H_{ti}=v_i\xi_i^t,\qquad 0\le t\lt R.
```

To verify the checks, interpolate $`X^t f(X)`$ on all $`N`$ points. Its degree is at most $`N-2`$. The coefficient of $`X^{N-1}`$ is therefore zero, giving $`\sum_i v_i\xi_i^t c_i=0`$. Any $`R`$ columns are a scaled invertible Vandermonde matrix, so these checks have full rank.

For one symbol position the **moments** are

```math
S_t=\sum_{r=0}^{R-1} v_{K+r}\xi_{K+r}^tY_r
   =\sum_i v_i E_i\xi_i^t.
```

If one shard has an error, the right side is a single geometric sequence. With several errors it is a sum of geometric sequences. [The next chapter](07-shard-ec-solvers-and-repair.md) recovers their common recurrence.

### Direct matrices

With one parity row, the check is the XOR of all symbols. There is no unknown-error correction budget. For `DIRECT` with two byte-field parity rows, use [the projective columns](01-reed-solomon-and-towers.md) $`(1,g^j)^\top`$ for data and the identity for parity. The raw differences already give the two checks.

For the normalized Cauchy case, use $`x_j=\xi_j`$ for the data label $`j`$ and $`y_r=\xi_{K+r}`$ for the parity label $`K+r`$. Let $`B(X)=\prod_r(X+y_r)`$. The weights are

```math
v_j=\frac{y_0+x_j}{B(x_j)},\qquad
v_{K+r}=\frac{y_0}{y_rB'(y_r)}.
```

Interpolate $`X^t`$ on the roots of $`B`$ and evaluate at $`x_j`$. Multiplying by $`v_j`$ gives $`v_j x_j^t=\sum_r v_{K+r}y_r^t G_{rj}`$, as required.

For the opening example the parity weights are `8e 62 a7`. The raw `01 5c 46` becomes the moments `a0 5d ba`. Their common ratio is `02`, the label of the damaged data shard.

### Transform codes

Let $`Z_s`$ and $`Z_p`$ be the monic products over shortened and punctured points of the [parent layout](03-lch-layouts-and-quotient.md). The parent polynomial vanishes at every shortened point, so it has the form $`P=Z_s f`$ with $`\deg f\lt K`$. At a transmitted point $`g_i=Z_s(\xi_i)`$.

The full parent vanishing polynomial factors as $`s_n=W Z_s Z_p`$ for the unshifted domain. Differentiate at a transmitted point to get

```math
\kappa_n=W'(\xi_i)Z_s(\xi_i)Z_p(\xi_i),
\qquad v_i=\frac{Z_p(\xi_i)}{\kappa_n}.
```

Cheetah's bases have $`\kappa_n=1`$. In the absence of punctures, **all dual weights are one**. Shortened points still affect the encoding matrix.

## How can one formula cover direct and transform weights?

For the Cauchy and LCH families, let $`x`$ be a data point and $`y`$ a parity point. Write the entry as

```math
G(y,x)=\frac{r(y)c(x)}{y+x}.
```

For LCH take $`A`$ to be the monic product over the data and shortened points. Interpolating a unit data vector gives $`r(y)=A(y)`$ and $`c(x)=1/A'(x)`$.

For a layout with spillover, put $`m=\min(K,R)`$ and $`Q(X)=\prod_{i=m}^{T-1}(X+\omega_i)`$. Define $`J(z)`$ to be the polynomial $`s_t/Q`$ evaluated after cancellation. At a root of $`Q`$ it is $`1/Q'(z)`$, since $`s_t'=1`$.

| Family | Row factor $`r(y)`$ | Column factor $`c(x)`$ |
| --- | --- | --- |
| Normalized `DIRECT` Cauchy | $`y/y_0`$ | $`y_0+x`$ |
| High rate, no spill | $`1`$ | $`s_t(x)`$ |
| High rate, spill | $`Q(y)`$ | $`J(x)`$ |
| Low rate, no spill | $`s_t(y)`$ | $`1`$ |
| Low rate, spill | $`J(y)`$ | $`Q(x)`$ |

To derive the high-rate rows, set $`U=s_n/s_t`$. Then $`U(y)=1`$ in block 0 and $`U'(x)=1/s_t(x)`$ outside it. Without spill, $`A=U`$. With spill, $`A=UQ`$, which also gives $`A'(x)=Q'(x)`$ for data inside block 0.

At low rate $`A=s_t`$ without spill and $`A=s_t/Q`$ with spill. This proves both low-rate rows. The same identities appear in [ShardECModel](../../src/internal/shard_ec/shard_ec.cpp) and the [parity update evaluator](../../src/internal/core/generator_column.hpp).

<details>
<summary>How are interval products evaluated without storing a dense matrix?</summary>

Split the interval into aligned power-of-two runs. For example, [50, 64) is the union of [50, 52), [52, 56) and [56, 64). Each run is an additive coset with one vanishing polynomial.

Multiply the three polynomial values to evaluate the whole product. At a root, replace the term for its own run by that run's derivative, one on the public bases. Adjacent parity rows can reuse factors that stayed constant.

</details>

## How can a transform produce ordinary powers?

For many parity rows, computing every moment by a separate sum is costly. The `compute_grs_syndromes` routine uses a transform for LCH when $`R\gt32`$. Put $`M=2^k`$, taking $`M=T`$ at high rate and $`M=2^n`$ at low rate.

Place $`v_{K+r}Y_r`$ at each parity coordinate and zeros elsewhere. If an earlier step has already applied the dual weight, use its result directly. Interpolate these $`M`$ values to a polynomial $`U(X)=\sum_{i=0}^{M-1}u_i X^i`$.

The inverse FFT returns [LCH coefficients](02-additive-fft-lch-basis.md). Each $`s_j`$ is monic over $`\mathbb F_2`$ because $`s_{j+1}=s_j^2+s_j`$. Their products thus give a triangular conversion to ordinary powers using only XORs.

Since $`s_k'=1`$, partial fractions and expansion in inverse powers give

```math
\frac{U(X)}{s_k(X)}=\sum_{a\in V_k}\frac{U(a)}{X+a}
=\sum_{t\ge0}S_t X^{-1-t}.
```

Write $`s_k(X)=X^M+\sum_{j\lt k}\theta_j X^{2^j}`$ with binary $`\theta_j`$. Comparing coefficients after multiplying through by $`s_k`$ yields

```math
S_t=u_{M-1-t}+
\sum_{\substack{j\lt k,\ \theta_j=1\\t\ge M-2^j}}S_{t-(M-2^j)}
\qquad(0\le t\lt R).
```

For $`k`$ a power of two, $`s_k=X^M+X`$. The moments through $`t=M-2`$ are then simply the coefficients in reverse order. The implementation can also map two-byte `DIRECT` parity labels onto the complete 65,536-point transform when $`R\ge3277`$ and the temporary buffer is available.

[Lean distance and syndrome proofs](../../proofs/tower_lch_shard_ec/TowerLchShardEc/ShardEcMds.lean) · [Usage and error reports](../USAGE.md#what-is-in-a-report)

---

← [Transposed interpolation and rank](05b-philch32-transposed-cauchy-proof.md) · [All chapters](../../math_details.md) · [Locating and repairing errors](07-shard-ec-solvers-and-repair.md) →
