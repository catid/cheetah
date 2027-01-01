# Cheetah's math in five minutes

Four data shards and two parity shards arrive with two gaps. Look at one byte from each, in hexadecimal.

| Data 0 | Data 1 | Data 2 | Data 3 | Parity 0 | Parity 1 |
| --- | --- | --- | --- | --- | --- |
| `11` | **B** | **C** | `44` | `44` | `83` |

The first parity byte gives $`B\oplus C=\mathtt{11}`$. Many pairs fit. The second parity byte gives a weighted equation. **What makes the answer unique?**

[Two equations](#why-can-we-divide-by-06) · [Any losses](#why-do-any-k-shards-suffice) · [Transforms](#how-can-parity-equations-share-work) · [Larger fields](#why-do-four-byte-symbols-still-use-byte-weights) · [Errors](#what-if-the-receiver-doesnt-know-which-shards-are-wrong)

## Why can we divide by 06?

The default `4+2` code uses weights `01 01 01 01` for the first parity and `01 02 04 08` for the second. Remove the known terms. With every number in hexadecimal, the two equations are

```math
\begin{aligned}
B\oplus C &= \mathtt{11},\\
\mathtt{02}\,B\oplus\mathtt{04}\,C &= \mathtt{88}.
\end{aligned}
```

Double the first equation and XOR it with the second. The two copies of $`\mathtt{02}\,B`$ cancel. The coefficient of $`C`$ is $`\mathtt{02}\oplus\mathtt{04}=\mathtt{06}`$, so $`\mathtt{06}\,C=\mathtt{aa}`$.

These are **field** operations. Every nonzero byte has a multiplicative inverse. For `06` the inverse is `7a`. Multiply to get $`C=\mathtt{33}`$, then $`B=\mathtt{11}\oplus\mathtt{33}=\mathtt{22}`$.

<details>
<summary>Check the multiplication without a table</summary>

A byte represents a polynomial with one bit per coefficient. XOR adds the coefficients modulo two. Doubling multiplies by the polynomial variable.

If the result has a ninth bit, XOR it with `0x11D`. Doubling `7a` gives `f4`, then doubling `f4` gives `1e8 ⊕ 11d = f5`. So `06·7a = f4 ⊕ f5 = 01`.

The [codec guide](codec_details.md#1-recover-two-bytes-by-hand) works through the original parity bytes too.

</details>

The two weights differ, so their XOR is nonzero. The second row gives every data shard a different power of `02`, so this works for **any two** missing data shards.

## Why do any K shards suffice?

Let $`K`$ be the number of data shards, $`R`$ the number of parity shards and $`N=K+R`$. At one symbol position across the stripe, think of the $`K`$ input values as samples of a polynomial $`f`$ of degree below $`K`$. Parity supplies more samples.

If two candidate polynomials agree at $`K`$ distinct points, their difference has $`K`$ roots. A nonzero polynomial of degree below $`K`$ cannot do that. So **any $`K`$ samples determine all $`N`$ values at that position**. Known nonzero scale factors can be divided out before interpolation. Repeat at each position to recover the entire stripe.

This property is called *maximum distance separable* (MDS). It also says that two distinct valid stripes differ in at least $`R+1`$ shard positions. Otherwise they would agree on at least $`K`$ and would have to be identical.

### Do we have to find the polynomial?

For a fixed set of points, interpolation is linear. Precompute the weight of each input in each output. With parity matrix $`G`$, data vector $`d`$ and parity vector $`p`$, the whole calculation is

```math
p=Gd,\qquad p_r=\sum_{j=0}^{K-1}G_{rj}d_j.
```

If $`m`$ data symbols are missing, remove the known contributions from $`m`$ surviving parity equations. The remaining $`m\times m`$ matrix must be invertible. Otherwise two possible inputs would give the same survivors.

`DIRECT` uses XOR for one row and the two-row power construction for byte symbols with two parity shards. For other positive parity counts it uses a scaled Cauchy matrix. [Chapter 1](docs/math/01-reed-solomon-and-towers.md) proves the matrix conditions, including the special two-row case. [Chapter 1b](docs/math/01b-cauchy-and-tower-proofs.md) derives the inverse.

Linearity also makes overwrites cheap. Change only input $`j`$ by $`\Delta=d_j^{\mathrm{old}}\oplus d_j^{\mathrm{new}}`$ and each parity gets just $`G_{rj}\Delta`$ XORed into it. For example, changing `22` to `23` adds `01` and `02` to the two parities. They become `45 81`.

## How can parity equations share work?

A direct `192+64` matrix has 12,288 entries. Cheetah shares work across the 64 sums by arranging the points into four groups of 64 and using a fast Fourier transform (FFT) on each group.

The nonzero elements of a binary field form a multiplicative group of odd size, so it has no element of order two. The **additive** group splits neatly into halves. The Lin–Chung–Han (LCH) basis uses polynomials that take one constant value $`w`$ on one half and $`w+1`$ on the other.

For two coefficients $`a,b`$, compute both outputs with one multiplication. This step is called a *butterfly*.

```math
\begin{aligned}
L&=a+wb, & H&=L+b,\\
b&=L+H, & a&=L+wb.
\end{aligned}
```

The second line undoes the first because addition and subtraction are both XOR. A transform on 64 points needs six levels of these pairs.

In our `192+64` stripe, parity occupies the first group. The other three hold the data. Inverse-transform the three data groups, XOR the coefficient lists, then transform that sum on the parity group.

**Why is the XOR enough?** Interpolating all 256 values would give 256 coefficients. The polynomial has degree below 192, so the last 64 are zero. Those coefficients are exactly the XOR of the four group interpolants. Any one group therefore equals the sum of the other three in coefficient form.

[Chapter 2](docs/math/02-additive-fft-lch-basis.md) builds the basis. [Chapters 3](docs/math/03-lch-layouts-and-quotient.md) and [3b](docs/math/03b-lch-decoding-proofs.md) explain uneven counts, more parity than data, and the recovery calculation.

<details>
<summary>Will the matrix and FFT engines produce the same bytes?</summary>

The engines can choose different points and scaling factors. Force `GF256_LCH` in the opening example and the same four bytes give parity `74 30`. The default `DIRECT` plan gives `44 83`.

Each has the MDS property. Use the [same engine and layout](docs/USAGE.md#which-engine-and-shard-length-should-i-use) at both ends. A different CPU can evaluate the same equations.

</details>

## Why do four-byte symbols still use byte weights?

There are only 256 distinct byte values. Larger codes need more evaluation points. Cheetah builds two larger fields from the byte field $`F_8=\mathbb F_{2^8}`$.

```math
\begin{aligned}
F_{16}&=F_8[u], &&u^2=u+\mathtt{20},\\
F_{32}&=F_{16}[v], &&v^2=v+\mathtt{20}\,u.
\end{aligned}
```

A four-byte symbol is $`a_0+a_1u+a_2v+a_3uv`$. If a weight belongs to $`F_8`$, it multiplies the four byte coefficients independently. The challenge is to make this happen often.

The FFT uses nested binary subspaces $`V_j`$. The polynomial $`s_j`$ vanishes on $`V_j`$ and supplies weights at level $`j`$. On Cheetah's unshifted $`2^n`$-point domain, the image $`s_j(V_n)`$ has binary dimension $`n-j`$. The basis aligns that image with the smaller fields.

| Levels in the full 2²⁴-point transform | Smallest of the three fields sufficient for all weights |
| --- | --- |
| 16–23 | Byte field |
| 8–15 | Two-byte field |
| 0–7 | Four-byte field |

Thus a `PHILCH32` stripe can have **16,777,152 data shards and 64 parity shards** while using byte arithmetic for many weights. The stored symbols stay four bytes wide. [Chapter 4](docs/math/04-tower-lch-philch16.md) shows the first extension and [chapter 5](docs/math/05-tower-lch-philch32.md) shows the second.

## What if the receiver doesn't know which shards are wrong?

Recompute parity and XOR it with the received parity. A valid stripe gives zero. A single error of size $`\Delta`$ in data shard $`j`$ gives the $`j`$th column of $`G`$ multiplied by $`\Delta`$.

Change `33` to `32` in the opening example. The two differences are `01 04`. Their ratio is `04`, the weight of data shard 2. Knowing the index lets us undo the error.

More generally, suppose $`s`$ positions are missing and $`e`$ other shards are corrupt. Two possible answers could differ only on the missing positions and the two proposed sets of errors, at most $`s+2e`$ positions. Since distinct answers would have to differ in at least $`R+1`$ places, the unique correction bound is

```math
2e+s\le R.
```

With two parity shards, that buys either two erasures or one unknown error. Outside the bound, a received stripe can be closer to a different codeword. A parity check establishes consistency. It cannot tell you which valid stripe was stored.

[Chapters 6](docs/math/06-shard-ec-syndromes.md) and [7](docs/math/07-shard-ec-solvers-and-repair.md) turn the differences into a locator. [Chapter 9](docs/math/09-subblock-witness-scrub.md) shows when 16-byte tags can supply locations for individual blocks.

---

[All chapters and notation](math_details.md) · [44 Lean theorems](docs/math/08-references.md#which-results-have-lean-proofs) · [Scalar guide](codec_details.md) · [SIMD guide](simd_details.md) · [Using Cheetah](docs/USAGE.md)

## Papers and supporting material

See the [technical paper](docs/papers/01_block_tower_storage_fec.pdf) ([source](docs/papers/01_block_tower_storage_fec.tex), [TDCommons](https://www.tdcommons.org/dpubs_series/14269), [Zenodo](https://doi.org/10.5281/zenodo.25497474)), and [December 2026 addendum](https://doi.org/10.5281/zenodo.25765389) ([TDCommons #14576](https://www.tdcommons.org/dpubs_series/14576)).
