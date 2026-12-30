# Cheetah mathematics and proofs

A `10+6` stripe stores 16 shards. Its transform uses 32 points. Fourteen of the extra points are known zeros and two are unknowns. Why does the receiver still need only ten surviving shards?

[Chapter 3](docs/math/03-lch-layouts-and-quotient.md) counts the points and [chapter 3b](docs/math/03b-lch-decoding-proofs.md) derives the recovery equations. If you are starting with a few bytes, try the [worked example](codec_details.md#1-recover-two-bytes-by-hand) or the [five-minute overview](math.md).

[Encoding and recovery](#how-does-an-encoder-make-parity) · [Large stripes](#how-does-the-code-scale) · [Silent damage](#how-do-we-tell-which-shard-is-wrong) · [Proofs](#what-can-i-check-in-lean) · [Notation](#what-do-the-symbols-mean) · [Hardware](simd_details.md)

## How does an encoder make parity?

| Chapter | Question | Result |
| --- | --- | --- |
| [1. Reed–Solomon and field arithmetic](docs/math/01-reed-solomon-and-towers.md) | Why does any set of `K` intact shards work? | Polynomial uniqueness, the two-row code, Cauchy minors and linear updates |
| [1b. Cauchy and tower proofs](docs/math/01b-cauchy-and-tower-proofs.md) | Can we compute a repair weight directly? | Inverse entries, combined survivor weights and the algebra of the field extensions |
| [2. The additive FFT](docs/math/02-additive-fft-lch-basis.md) | What lets a pair of evaluations share a multiplication? | Nested subspaces, the LCH basis, butterflies and formal derivatives |
| [3. Block layouts and decoding](docs/math/03-lch-layouts-and-quotient.md) | What if the shard counts are uneven? | Shortening, puncturing, spillover and missing-point locators |
| [3b. Block decoding proofs](docs/math/03b-lch-decoding-proofs.md) | Can we recover just the missing values? | Block sums, high- and low-rate recovery, reduced transforms and deferred multiplication |

For a small overwrite, start with [the delta identity](docs/math/01-reed-solomon-and-towers.md#what-changes-when-one-data-shard-changes). The [C example](docs/USAGE.md#how-do-i-change-data-without-re-encoding) shows how to apply it.

## How does the code scale?

| Chapter | Question | Result |
| --- | --- | --- |
| [4. PHILCH16](docs/math/04-tower-lch-philch16.md) | When can two-byte symbols use one-byte weights? | The projection onto the byte field and the condition for shifted blocks |
| [5. PHILCH32](docs/math/05-tower-lch-philch32.md) | Why use four bytes for a 24-bit domain? | The two subfield projections, operation counts and recovery choices |
| [5b. Transposed interpolation and rank](docs/math/05b-philch32-transposed-cauchy-proof.md) | What can several missing targets share? | Transposed Cauchy interpolation, derivative weights and a worked rank calculation |

The field size, number of evaluation points and number of transmitted shards are separate quantities. For example, `PHILCH32` uses a field of $`2^{32}`$ elements, a parent of at most $`2^{24}`$ points, and exactly $`N`$ shard buffers.

## How do we tell which shard is wrong?

| Chapter | Question | Result |
| --- | --- | --- |
| [6. Syndromes](docs/math/06-shard-ec-syndromes.md) | Where does the information about damage come from? | The distance bound, a one-byte error and the conversion from parity differences to moments |
| [7. Locating and repairing errors](docs/math/07-shard-ec-solvers-and-repair.md) | How do moments give the bad indices? | Erasure removal, recurrences, projections, optional collaborative decoding and repair |
| [7b. Solver and root proofs](docs/math/07b-shard-ec-solvers-and-roots-proofs.md) | When is a proposed location set sufficient? | Prefix rank, finding roots and the high-rate coefficient test |
| [9. Sub-block scrubbing](docs/math/09-subblock-witness-scrub.md) | What changes when tags identify damaged blocks? | Conditional recovery, tag-only writes, ambiguity and tagless retries |

For the ordinary correction guarantee count **distinct shard indices** across the stripe. For scrubbing count damage at one block offset across all shards. The [API guide](docs/USAGE.md#how-do-i-scrub-part-of-a-shard) explains how to interpret partial progress.

## What can I check in Lean?

[8. References and proofs](docs/math/08-references.md) connects the derivations with the papers, source and tests. The two Lean 4 projects check **44 theorem statements**.

- [TowerLchShardEc](proofs/tower_lch_shard_ec/README.md) covers 38 results on fields, matrices, transforms, erasures, error location, repair and the dimension of helper transmissions.
- [SubBlockWitnessBounds](proofs/subblock_witness_bounds/README.md) covers six results on witness assumptions, erasure recovery, ambiguity and byte counts.

The theorem statements describe the mathematical models. For the code that implements them, see the [scalar algorithms and wire layout](codec_details.md) and [SIMD kernels](simd_details.md).

## What do the symbols mean?

### Stripes and fields

| Symbol | Meaning |
| --- | --- |
| $`K,R,N`$ | Data count, parity count and total $`N=K+R`$. The library allows $`K\ge1`$ and $`R\ge0`$. Recovery formulas that use parity assume $`R\gt0`$. |
| $`S`$ | Bytes per shard. One *symbol position* takes a corresponding field element from every shard. |
| $`F_b=\mathbb F_{2^b}`$ | Field with $`b`$ bits per symbol. Thus $`F_{16}`$ has 65,536 elements. The trace repair proofs also use `GF(16)`, which has 16 elements. |
| $`G,d,p`$ | The $`R\times K`$ parity matrix, input symbols and parity symbols, with $`p=Gd`$. |
| $`x_j,y_r`$ | Data and parity labels respectively in the Cauchy formulas. The public parity index is $`K+r`$. |
| $`\xi_i,g_i`$ | Evaluation point and nonzero multiplier at transmitted index $`i`$ in an affine generalized Reed–Solomon code. |

### Transforms

| Symbol | Meaning |
| --- | --- |
| $`V_j,v_j,v(i)`$ | Span of the first $`j`$ binary basis vectors, the next vector, and the vector selected by the set bits of $`i`$. |
| $`\omega_i=\gamma+v(i)`$ | Point at parent coordinate $`i`$, with shift $`\gamma`$. The public parent is unshifted. |
| $`s_j,\rho_j,\kappa_j`$ | Polynomial vanishing on $`V_j`$, its value at $`v_j`$ and its constant derivative. Here $`\rho_j=\kappa_j=1`$. |
| $`X_k`$ | LCH polynomial of degree $`k`$ formed from the normalized factors selected by the bits of $`k`$. |
| $`L=2^n,T=2^t`$ | Parent length and block size in chapter 3. The parent has $`L/T`$ blocks. |
| $`D,E,\Lambda`$ | In block decoding, $`\deg P\lt D`$, $`E`$ contains unavailable points including punctures, and $`\Lambda`$ vanishes there. |

### Errors and erasures

| Symbol | Meaning |
| --- | --- |
| $`s,e`$ | Counts of caller-declared erasures and unknown corrupt survivors. Unique correction holds for $`2e+s\le R`$. |
| $`Y,H,S_t`$ | Raw parity differences, a parity-check matrix and the moment of order $`t`$. |
| $`R',T_t`$ | $`R-s`$ remaining moments and their values after annihilating known erasures. |
| $`L,\Lambda,\sigma`$ | In the locator solver, the recurrence length, its monic forward locator and its reciprocal form. Use $`L`$ for reversal even if the reciprocal degree is smaller. |
| $`U_D,U_P`$ | Proposed affected data and parity positions, including known erasures. |

Field addition and subtraction both mean XOR. An ordinary integer sum such as $`K+r`$ forms an index before converting it to a field label. Intervals such as `[a,b)` exclude `b`. Empty sums are zero and empty products are one. We take $`0^0=1`$ in moment formulas and $`\deg 0=-\infty`$.

[Start with chapter 1 →](docs/math/01-reed-solomon-and-towers.md)
