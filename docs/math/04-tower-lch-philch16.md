# 4. When does PHILCH16 need a two-byte multiplier?

A `384+128` stripe uses 512 points. Its symbols are two bytes wide, yet eight of the nine levels of a full transform can use **byte weights**. Only level zero can require a wider multiplier. The symbol size stays the same.

For example, $`w(a_0+a_1u)=wa_0+(wa_1)u`$ whenever $`w`$ belongs to the byte field. Each half of the symbol can then be multiplied independently. The question is which FFT levels guarantee this for every weight.

## What happens at the eighth basis vector?

Let $`F_b=\mathbb F_{2^b}`$. Take the [byte Cantor chain](02-additive-fft-lch-basis.md) $`e_0,\ldots,e_7`$ and the [quadratic extension](01b-cauchy-and-tower-proofs.md) with $`u^2=u+\mathtt{20}`$. The basis uses two copies of the byte chain.

```math
v_i=e_i,\qquad v_{8+i}=ue_i \qquad (0\le i\lt8).
```

These vectors are independent over $`\mathbb F_2`$ because $`1,u`$ are independent over $`F_8`$. The first eight span $`F_8`$. Their vanishing polynomial is monic of degree 256 and has all byte values as roots. Since $`u^{256}=u+1`$,

```math
s_8(x)=x^{256}+x,\qquad
s_8(a_0+a_1u)=a_1.
```

The polynomial $`s_r(s_8(x))`$ is monic of degree $`2^{8+r}`$ and vanishes on $`F_8+uV_r=V_{8+r}`$. These conditions identify it uniquely. Therefore

```math
\begin{aligned}
s_{8+r}&=s_r\circ s_8,\\
s_{8+r}(ue_r)&=s_r(e_r)=1 \qquad(0\le r\lt8).
\end{aligned}
```

The same normalization holds in both halves. All $`\rho_j`$ and $`\kappa_j`$ are one. Also $`s_j(v_{j+1})^2+s_j(v_{j+1})=1`$ for each adjacent pair, including $`j=7`$. This preserves the [four-point factorization](02-additive-fft-lch-basis.md#why-do-four-points-sometimes-use-a-fixed-transform).

## Which levels are entirely in the byte field?

For $`0\le j\le n\le16`$ on an unshifted parent $`V_n`$, the precise condition is

```math
s_j(V_n)\subseteq F_8\quad\Longleftrightarrow\quad n-j\le8.
```

**Necessity.** The kernel of the binary-linear map $`s_j`$ on $`V_n`$ is exactly $`V_j`$. Its image has dimension $`n-j`$. A byte field has dimension eight over $`\mathbb F_2`$, so a larger image cannot fit.

**Sufficiency.** For $`n\le8`$ every point is a byte. Otherwise write $`x=a_0+a_1u`$ with $`a_1\in V_{n-8}`$. Unit normalization gives $`s_{j+1}=s_j^2+s_j`$, so $`s_j`$ commutes with raising to the 256th power.

```math
s_j(x)^{256}+s_j(x)=s_j(x^{256}+x)=s_j(a_1).
```

When $`j\ge n-8`$, the last term vanishes, so $`s_j(x)`$ is fixed by the 256th power map. Its fixed field is $`F_8`$. This proves sufficiency and attains the dimension bound.

For a translated parent $`\gamma+V_n`$, additivity adds the same $`s_j(\gamma)`$ to the entire image. The unshifted condition and $`s_j(\gamma)\in F_8`$ are both necessary and together sufficient.

## Does a short block always get byte weights?

A block transform of size $`2^t`$ runs only levels $`0,\ldots,t-1`$. Its displacement in the parent still matters. In the opening example $`T=128`$, so one block uses levels 0–6. Its level-zero multiplier may involve $`u`$ even though the block has fewer than 256 points.

For [deferred shear](03b-lch-decoding-proofs.md#when-can-a-common-multiplication-wait), separate the high displacement first. Apply the same theorem to the remaining local group.

| Points in a local group | Binary dimension | First level guaranteed to use byte weights |
| ---: | ---: | ---: |
| 256 | 8 | 0 |
| 512 | 9 | 1 |
| 1,024 | 10 | 2 |

For example, $`s_1(u)=\mathtt{20}`$ is a byte. But $`s_1(ue_1)=u+\alpha(e_1+1)`$ still contains $`u`$. Applying $`s_1`$ once more clears that coefficient. This explains the extra level in the 1,024-point row.

## What does the arithmetic save?

Each radix-two butterfly operates on four payload bytes. Its one weighted product costs two byte products for a byte weight and three for a prepared general weight. On a **full** transform with $`8\le n\le16`$, counting all pairs before zero or unit shortcuts gives the following number of byte products per payload byte.

```math
8\cdot\frac{2}{4}+(n-8)\cdot\frac{3}{4}=\frac{3n}{4}-2.
```

At $`n=16`$ the count is ten, compared with twelve if all multipliers were general. These are operation counts for a full transform. Block pruning, memory traffic and the chosen instructions affect elapsed time.

[Source](../../src/internal/regime2b/regime2b_tower_lch.cpp) · [Lean proof](../../proofs/tower_lch_shard_ec/TowerLchShardEc/TowerPhiLch.lean) · [Hardware guide](../../simd_details.md)

---

← [Block decoding proofs](03b-lch-decoding-proofs.md) · [All chapters](../../math_details.md) · [PHILCH32](05-tower-lch-philch32.md) →
