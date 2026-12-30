# 5. Why does PHILCH32 use 32-bit symbols for 24-bit points?

A stripe with 16,777,152 data shards and 64 parity shards needs exactly $`2^{24}`$ distinct labels. A 24-bit label suffices. Yet a four-byte shard can contain **any** of $`2^{32}`$ symbols.

The distinction matters. Cheetah evaluates on a 24-dimensional binary subspace of a 32-bit field. The field contains both the byte and two-byte fields, so many weights can use the cheaper arithmetic of those subfields.

## Which points are in the domain?

Use $`F_b=\mathbb F_{2^b}`$, $`u^2=u+\alpha`$, $`v^2=v+\alpha u`$ and $`\alpha=\mathtt{20}`$. Write each payload symbol in the [external plane order](../../codec_details.md#6-how-do-the-bytes-fit-together).

```math
x=a_0+a_1u+a_2v+a_3uv,\qquad a_i\in F_8.
```

Take the eight [Cantor vectors](02-additive-fft-lch-basis.md), then their multiples by $`u`$, then their multiples by $`v`$. These 24 vectors span

```math
W_{24}=\{a_0+a_1u+a_2v:a_0,a_1,a_2\in F_8\}.
```

The evaluation points all have $`a_3=0`$. Payloads and intermediate results may have $`a_3\ne0`$. The domain need only be closed under addition. Multiplying the points $`u`$ and $`v`$ already leaves it.

A field $`\mathbb F_{2^d}`$ contains $`F_{16}`$ exactly when 16 divides $`d`$. Taking $`d=32`$ gives Cheetah the intermediate field used below. A field of size $`2^{24}`$ would lack it.

## Why do the upper levels need smaller weights?

The [tower calculation](01b-cauchy-and-tower-proofs.md) gives $`u^{256}=u+1`$, $`v^{256}=v+u+1`$ and $`v^{65536}=v+1`$. The first eight basis vectors span $`F_8`$, and the first sixteen span $`F_{16}`$. Their vanishing polynomials are $`s_8(x)=x^{256}+x`$ and $`s_{16}(x)=x^{65536}+x`$.

For any four-byte symbol the second map extracts its upper half.

```math
s_{16}(x)=a_2+a_3u.
```

Thus $`s_{16}(x)\in F_8`$ exactly when $`a_3=0`$, proving $`W_{24}=s_{16}^{-1}(F_8)`$. On that subspace the two maps reduce to

```math
s_8(x)=a_1+a_2(u+1),\qquad s_{16}(x)=a_2.
```

For $`0\le r\lt8`$, matching roots and leading terms as in [PHILCH16](04-tower-lch-philch16.md) gives $`s_{8+r}=s_r\circ s_8`$ and $`s_{16+r}=s_r\circ s_{16}`$. Evaluating at the next basis vector gives one at each level. All formal derivative constants are one, including across the two field boundaries.

### What if the parent has fewer than 24 dimensions?

On the unshifted prefix $`V_n`$ with $`0\le j\le n\le24`$, we have the exact criterion

```math
s_j(V_n)\subseteq F_k
\quad\Longleftrightarrow\quad n-j\le k
\qquad (k=8\ \text{or}\ 16).
```

The image has dimension $`n-j`$, proving necessity. For sufficiency observe that $`s_k(V_n)\subseteq V_{\max(0,n-k)}`$ by the coordinate formulas above. For example, with $`n=19`$ the coefficient $`a_2`$ uses only the first three Cantor vectors. Then $`s_8(x)`$ uses at most the first eleven and $`s_{16}(x)`$ at most the first three.

Since the normalization constants are one, $`s_j`$ is the $`j`$-fold iterate of $`x\mapsto x^2+x`$. The maps commute, so for $`n-j\le k`$,

```math
s_k(s_j(x))=s_j(s_k(x))=0.
```

The kernel of $`s_k`$ is $`F_k`$. This proves the claim. A common translation $`\gamma`$ preserves it when $`s_j(\gamma)\in F_k`$.

### How much work is that?

For $`16\le n\le24`$, count prepared multiplications in one complete radix-two transform, before pruning or special weights. One butterfly spans two four-byte symbols and multiplies just one of them.

| Levels $`j`$ | Field sufficient for every weight | Byte products per butterfly |
| --- | --- | ---: |
| $`n-8\le j\lt n`$ | $`F_8`$, four independent bytes | 4 |
| $`n-16\le j\lt n-8`$ | $`F_{16}`$, two quadratic products | 6 |
| $`0\le j\lt n-16`$ | $`F_{32}`$, nested Karatsuba | 9 |

Divide each cost by the eight bytes in a butterfly and sum over levels. The number of byte products per payload byte is

```math
8\cdot\frac{4}{8}+8\cdot\frac{6}{8}+(n-16)\cdot\frac{9}{8}
=\frac{9n}{8}-8.
```

At $`n=24`$ this gives 19 products. Applying nested Karatsuba to every weight would take 27. This full-transform count excludes preparation, inversions, data movement and the savings from using short blocks. It does not predict a speed ratio.

## How does this help a 64-byte shard?

In the [largest measured stripe](../BENCHMARKS.md), $`K=2^{24}-64`$ and $`R=T=64`$. There are $`2^{18}`$ blocks including parity. A block transform runs just six levels. A block far from the origin can have wide multipliers even at these short lengths.

The [deferred shear identity](03b-lch-decoding-proofs.md#when-can-a-common-multiplication-wait) separates a displacement into parts shared by many blocks. Split the 24-bit position into three bytes.

1. Within each aligned 256-point group, use the low byte for local transforms and add the coefficients.
2. Apply the middle-byte displacement with two-byte arithmetic. Accumulate groups inside an aligned region of 65,536 points.
3. Apply the remaining displacement with four-byte arithmetic to that sum.

The [encoder](../../src/internal/regime2b/regime2b_tower_lch32.cpp) checks subfield membership and kernel availability. The specialized `encode_s64_range` path supports an unmasked high-rate encode with no spill, $`S=64`$ and $`T=R`$ a power of two from 4 through 64. Other lengths and layouts have separate paths.

A 64-byte shard has four 16-byte planes. Let $`J`$ extend each plane with zeros to length 32. Because symbol positions are independent, a linear coding operation $`A`$ on those positions satisfies

```math
J A_{64}=A_{128}J.
```

This explains why a kernel can accumulate the short form directly and still give the same bytes as a padded calculation. The [hardware guide](../../simd_details.md) describes the memory layout.

## How does recovery scale?

A table with one four-byte entry for every possible symbol would take 16 GiB. The large-field decoder can instead build an erasure locator in a **product tree**. Leaves represent factors $`x+\omega_i`$. Each parent multiplies its two children. A complete aligned coset of size $`2^j`$ at point $`a`$ has the single compact product $`s_j(x)+s_j(a)`$.

Combining polynomials by additive FFT at each tree level costs $`O(m\log^2 m)`$ for $`m`$ roots with fast polynomial multiplication. The decoder can batch the field inversions for the weights. Small repairs can also work directly with [interpolation weights](03-lch-layouts-and-quotient.md).

### How do the smaller fields help with a few missing values?

In the high-rate layout without spill, a parity point $`y`$ and bulk data point $`z`$ give the coefficient

```math
G(y,z)=\frac{s_t(z)}{y+z}.
```

When $`T\le32768`$ and the data coordinate index is below 65,536, all three of $`y,z,s_t(z)`$ are in $`F_{16}`$. A weight $`w`$ there acts on $`A+Bv`$ as $`wA+(wB)v`$. This takes six prepared byte products. For sums with general weights the implementation also has [seven-point multiplication](01b-cauchy-and-tower-proofs.md).

The internal [prepared repair types](../../src/internal/core/repair_contract.hpp) can store coefficient planes for a fixed erasure pattern. The public API uses the [operation scratch query](../USAGE.md#how-much-memory-do-i-need). Its answer depends on the plan, size and requested operations.

### What if the losses are scattered?

Evaluating a polynomial separately on every affected group can repeat work. A transposed Cauchy calculation combines observations into all target values by descending a product tree. The [next chapter](05b-philch32-transposed-cauchy-proof.md) proves the recovery formula and its normalization.

In the high-rate block decoder, this path requires no spill, zero shift, unit derivatives and at least 32 bulk erasures across at least eight affected subcosets. Both the number of bulk erasures and the chosen subcoset length must fit the limit, 2,048 for $`T\ge4096`$ and 1,024 otherwise. Those are implementation choices. They do not change the erasure bound.

[Field definitions](../../src/internal/core/gf65536_tower.hpp) · [Lean tower proofs](../../proofs/tower_lch_shard_ec/TowerLchShardEc/TowerPhiLch.lean)

---

← [PHILCH16](04-tower-lch-philch16.md) · [All chapters](../../math_details.md) · [Transposed interpolation and rank](05b-philch32-transposed-cauchy-proof.md) →
