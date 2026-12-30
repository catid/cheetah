# 3. Where do the missing points go?

A `10+6` stripe transmits 16 shards. Its `GF256_LCH` parent code uses **32 evaluation points**. The apparent extra positions play two different roles.

```text
Point        0 … 5      6 … 7      8 … 17      18 … 31
Meaning      parity     unknown    data        known zero
```

The sender omits two parity values (*puncturing*) and fixes 14 data values at zero (*shortening*). With six lost shards, the receiver has ten survivors plus 14 known zeros. These give the 24 evaluations needed to interpolate a polynomial of degree below 24.

## How large is the parent code?

Take positive counts $`K,R`$. Let $`T=2^t`$ be the smallest power of two at least $`\min(K,R)`$. Call the first $`T`$ points **block 0**. The other blocks hold the larger side of the stripe.

Let $`L=2^n`$ be the parent length and $`C`$ the domain cap. Here $`\mathrm{ceilpow2}(x)`$ rounds up and leaves powers of two unchanged.

```math
\begin{aligned}
L&=\min\bigl(C,\mathrm{ceilpow2}(T+\max(K,R))\bigr),\\
h&=\max(0,T+\max(K,R)-L).
\end{aligned}
```

The excess $`h`$ is the **spillover**. When it is positive, $`L=C`$ and $`K+R\le C`$ ensures $`h\le T-\min(K,R)`$. The excess always fits alongside the smaller set in block 0.

| Engine | Domain cap $`C`$ | Implementation |
| --- | ---: | --- |
| `GF256_LCH` | 256 | [Byte layout selection](../../src/internal/regime1/regime1_gf256_lch.cpp) |
| `PHILCH16` | 65,536 | [Two-byte layout selection](../../src/internal/regime2b/regime2b_tower_lch.cpp) |
| `PHILCH32`, $`N\le 2^{22}`$ | 4,194,304 | [Four-byte layout selection](../../src/internal/regime2b/regime2b_tower_lch32.cpp) |
| `PHILCH32`, $`N\gt 2^{22}`$ | 16,777,216 | Same implementation |

The cap limits how far the parent can grow. For example, $`L`$ can be $`2^{23}`$ even though the larger `PHILCH32` cap is $`2^{24}`$.

### Which index represents each shard?

All intervals below exclude their right endpoint. Read multiple intervals in the order printed. $`D`$ is the number of coefficients allowed, so $`\deg P\lt D`$. The public shard array always puts data first.

| Layout | $`D`$ | Data points | Parity points | Known zeros | Punctures |
| --- | --- | --- | --- | --- | --- |
| $`R\le K`$, no spill | $`L-T`$ | `[T,T+K)` | `[0,R)` | `[T+K,L)` | `[R,T)` |
| $`R\le K`$, spill | $`L-R`$ | `[T,L)` then `[R,R+h)` | `[0,R)` | `[R+h,T)` | None |
| $`K\lt R`$, no spill | $`T`$ | `[0,K)` | `[T,T+R)` | `[K,T)` | `[T+R,L)` |
| $`K\lt R`$, spill | $`K`$ | `[0,K)` | `[T,L)` then `[K,K+h)` | None | `[K+h,T)` |

For `200+50`, we have $`T=64`$, $`L=256`$ and $`h=8`$. Data indices 0–191 occupy points 64–255. Data indices 192–199 use points 50–57. Points 58–63 are known zeros.

Reverse the counts to `50+200` and the last eight parity shards use points 50–57. Points 58–63 are now punctures. See the [coordinate functions](../../src/internal/core/generator_column.hpp) used to evaluate delta weights.

In each row, $`D`$ equals $`K`$ plus the number of known zeros. Thus $`K`$ intact transmitted symbols and the zeros determine $`P`$. This proves the MDS property for all four layouts.

## How does the encoder avoid a full parent transform?

Let $`B=L/T`$. Write $`I_b`$ for interpolation on block $`b`$ and $`F_b`$ for evaluation there, both using $`T`$ points. Split the [LCH basis](02-additive-fft-lch-basis.md) at multiples of $`T`$.

```math
P(x)=\sum_{q=0}^{B-1}Q_q(x)X_{qT}(x),
\qquad \deg Q_q\lt T.
```

The **block-sum identity** says that the high group of coefficients is the sum of the block interpolants.

```math
Q_{B-1}=\sum_{b=0}^{B-1}I_b(P|_b).
```

[The proof](03b-lch-decoding-proofs.md) uses the high output of each inverse butterfly. It explains both encoding directions.

### More data than parity, or equal counts

In the high-rate layout without spillover, $`\deg P\lt L-T`$, so $`Q_{B-1}=0`$. Interpolate the later blocks and sum the coefficients. Evaluating this sum on block 0 produces parity.

With spillover the degree bound is $`L-R`$, so $`\deg Q_{B-1}\lt T-R`$. The same procedure gives a provisional block $`h_0`$. Its differences from the required data or zeros at $`[R,T)`$ give exactly $`T-R`$ values of $`Q_{B-1}`$.

Interpolate that small correction and add it to $`h_0`$ on the transmitted parity positions. Cheetah can use a fixed interpolation matrix or a block transform for this step.

### More parity than data

In the low-rate layout without spillover, block 0 contains the $`K`$ inputs and $`T-K`$ zeros. Interpolate that block once and evaluate the polynomial at the required parity positions.

With spillover the polynomial has degree below $`K`$. Interpolate the $`K`$ inputs to fill the rest of block 0 before using the power-of-two transform. Only the first $`h`$ of those extra values are transmitted.

## Why does multiplying by a locator help?

Let $`E`$ contain the unavailable parent coordinates, including punctures and excluding known zeros. Define the monic erasure locator

```math
\Lambda(x)=\prod_{i\in E}(x+\omega_i).
```

At a survivor we can compute $`P\Lambda`$. At an unavailable point we also know it, since it vanishes. With at most $`R`$ transmitted losses, $`D+\lvert E\rvert\le L`$, so interpolation of this product is unique. At $`i\in E`$ the product rule leaves just one term.

```math
\begin{aligned}
(P\Lambda)'(\omega_i)&=P(\omega_i)\Lambda'(\omega_i),\\
\Lambda'(\omega_i)&=\prod_{j\in E,\ j\ne i}(\omega_i+\omega_j)\ne0.
\end{aligned}
```

This would work with a full parent transform. The [block decoder](03b-lch-decoding-proofs.md) instead interpolates a residual on block 0 when $`R\le K`$, or combines the derivatives and values of block interpolants when $`K\lt R`$. Both use the actual number of unavailable points.

### Can the decoder evaluate many locator values together?

For $`F_b`$ with $`b=8`$ or $`16`$, fix the log table for nonzero field elements and set the **table entry** $`A[0]=0`$. For $`d\ne0`$ set $`A[d]=\log(v(d))`$. The shift cancels from each difference. Hence

```math
C[i]=\sum_{j\in E} A[i\mathbin{\mathrm{xor}}j]\pmod{2^b-1}.
```

For $`i\notin E`$ this is the log of $`\Lambda(\omega_i)`$. For $`i\in E`$ the sentinel skips exactly the self factor, so it gives the log of **the derivative** there. The locator itself is still zero at those points.

An XOR convolution between the erasure indicator and $`A`$ can use the fast Walsh–Hadamard transform (FWHT). Its square is $`2^nI`$, so the inverse scale modulo $`2^b-1`$ is $`2^{b-n}`$. Small cases can sum the terms directly.

The [two-byte implementation](../../src/internal/regime2b/regime2b_tower_lch.cpp) also evaluates locators on selected cosets. Choose a power of two $`B_0=2^\tau\ge\lvert E\rvert`$ and evaluate on a first coset of that size. Interpolate

```math
\widehat\Lambda(x)=
\begin{cases}
\Lambda(x),&\lvert E\rvert\lt B_0,\\
\Lambda(x)+s_\tau(x+\gamma),&\lvert E\rvert=B_0.
\end{cases}
```

The second case cancels the leading term without changing any value on the first coset. Restore the omitted polynomial when evaluating elsewhere, and restore its constant derivative $`\kappa_\tau`$ when computing derivatives. This lets the decoder evaluate only the cosets it needs.

## When can recovery use fewer equations?

**One missing shard with no punctures.** Summing evaluations over the entire parent extracts the top LCH coefficient. It is zero because $`D\lt L`$. Known zeros contribute nothing, so XORing all the survivors gives the missing shard. The argument needs every untransmitted point to be a known zero.

**An intact low-rate block.** Any $`T`$ intact points determine $`P`$ because $`D\le T`$. A complete aligned block gives those values in the order a single inverse transform needs.

**One damaged high-rate data block.** With no spillover and all $`T=R`$ parity values intact, the sum identity determines the missing block interpolant from all the other blocks.

**A few scattered losses.** Replace lost data points in the original interpolation set by surviving parity points. Include every shortened zero. For this new set $`A`$ of $`D`$ points, write $`B_A(x)=\prod_{a\in A}(x+a)`$. At any missing point $`y`$, the barycentric weights give

```math
P(y)=\sum_{a\in A}P(a)
 \frac{B_A(y)}{(y+a)B_A'(a)}.
```

Zeros drop out of the sum but still affect the weights. Updating the products for just the removed and inserted points saves setup work. Other patterns admit [recovery from sums over cosets](03b-lch-decoding-proofs.md#what-if-we-xor-a-group-before-multiplying) or a smaller residual transform. These are choices of computation for the same code.

---

← [The additive FFT](02-additive-fft-lch-basis.md) · [All chapters](../../math_details.md) · [Block decoding proofs](03b-lch-decoding-proofs.md) →
