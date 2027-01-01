# 7. How does Cheetah find the wrong shard?

The [previous example](06-shard-ec-syndromes.md) produced three check values, `a0 5d ba`. Doubling `a0` gives `5d` after reduction, and doubling `5d` gives `ba`. The sequence therefore has ratio `02`.

If there is one error, that ratio is the label of the bad shard. Here the `DIRECT` Cauchy data labels are the indices, so the decoder should inspect data shard 2. **A ratio proposes a location.** To accept it, the decoder must account for the checks across every symbol position.

[Location](#what-can-a-few-rows-tell-us) · [General solver](#how-do-we-remove-known-erasures) · [Validation](#what-if-a-projection-hides-an-error) · [Collaborative decoding](#what-can-independent-errors-buy) · [Repair](#how-are-the-bytes-repaired)

## What can a few rows tell us?

Let $`Y_r`$ denote the raw parity difference for row $`r`$ at one symbol position. Assume there are no declared erasures. If a single data error has value $`\Delta`$ at label $`x`$, the scaled Cauchy form gives $`Y_r=r(y_r)c(x)\Delta/(y_r+x)`$.

Use two rows with nonzero values. Their ratio eliminates both the unknown error and the common column factor.

```math
\rho=\frac{Y_1r(y_0)}{Y_0r(y_1)}
     =\frac{y_0+x}{y_1+x},
\qquad x=\frac{y_0+\rho y_1}{1+\rho}.
```

Distinct row points force $`\rho\ne1`$ in the single-error case. A lone nonzero row instead suggests damage to that parity shard. For the special two-row `DIRECT` byte code the raw ratio is $`\mathtt{02}^j`$, so the corresponding power identifies the data index.

### What if several locations are wrong?

The implementation has two shortcuts using a prefix of **surviving** parity rows. Both can reject a tentative answer and continue with the general solver.

- **Short recurrence.** From a small set of rows, remove the known data erasures algebraically and stack equations from multiple symbol positions. This looks for up to four unknown locations visible in that prefix. A parity error outside it is invisible at first. Verification can identify up to eight such additional parity indices, subject to the overall error budget.
- **Direct Cauchy dependence.** For normalized `DIRECT` matrices, combine the columns for known data erasures with a slice of the parity differences. A linear dependence among the rows produces a rational function whose zeros suggest additional data indices. The search allows up to 16 candidate unknown data positions and up to 16 known data erasures.

The second shortcut can handle patterns larger than the first. It also needs enough independent information in the sampled slice. A cancellation can make a wrong set of positions look plausible. Both paths reconstruct in scratch and check the remaining rows before accepting. See the [two prefix derivations](07b-shard-ec-solvers-and-roots-proofs.md).

## How do we remove known erasures?

Let $`A`$ be the set of $`s`$ erased indices. For the affine evaluation codes, use the [moments](06-shard-ec-syndromes.md) $`S_t=\sum_i v_iE_i\xi_i^t`$. The polynomial $`A_e(X)`$ vanishes at the known erasures. Its reciprocal form $`\Gamma`$ acts on the moment sequence.

```math
\begin{aligned}
A_e(X)&=\prod_{i\in A}(X+\xi_i),\\
\Gamma(z)&=\prod_{i\in A}(1+\xi_i z),\\
S(z)&=\sum_{t=0}^{R-1} S_t z^t.
\end{aligned}
```

Multiply by $`\Gamma`$ and discard exactly the first $`s`$ coefficients. Writing $`R'=R-s`$, the remaining moments are

```math
\begin{aligned}
T_t&=[z^{s+t}]\Gamma(z)S(z)\\
   &=\sum_{i\notin A}v_iE_iA_e(\xi_i)\xi_i^t
       \qquad(0\le t\lt R').
\end{aligned}
```

To see why, expand the coefficient of one location using $`X^s\Gamma(1/X)=A_e(X)`$ as a polynomial identity. The contribution is multiplied by zero exactly at the known positions. This is the [Forney syndrome](08-references.md#ref-forney1965) calculation.

If the erased label is zero, its factor in $`\Gamma`$ is one. We still discard one coefficient for it. A zero point contributes to $`S_0`$ since $`0^0=1`$ here, and to no later moment.

## How do the remaining moments give locations?

Let $`B`$ be the unknown indices active at this position and $`L=\lvert B\rvert`$. The monic locator $`\Lambda(X)=\prod_{i\in B}(X+\xi_i)`$ gives a recurrence by substituting each root into the polynomial.

```math
T_{t+L}=\sum_{j=0}^{L-1}\Lambda_j T_{t+j},
\qquad 0\le t\lt R'-L.
```

For two errors and at least four moments, the first two equations suffice when $`D=T_0T_2+T_1^2\ne0`$.

```math
\Lambda_1=\frac{T_0T_3+T_1T_2}{D},
\qquad \Lambda_0=\frac{T_1T_3+T_2^2}{D}.
```

Check the recurrence on every remaining moment. More generally, with $`T(z)=\sum_{t=0}^{R'-1}T_tz^t`$, solve the key equation

```math
\begin{aligned}
\sigma(z)T(z)&\equiv\Omega(z)\pmod{z^{R'}},\\
\sigma(0)&=1,\\
L&=\max(\deg\sigma,1+\deg\Omega).
\end{aligned}
```

For a nonempty set of distinct active points and enough moments, the minimal recurrence has length $`L`$. Reverse with that **length**, $`\Lambda(X)=X^L\sigma(1/X)`$. An error at label zero contributes no degree to $`\sigma`$. Reversing by degree alone would lose the root at zero.

### Which solver runs?

The [solver](../../src/internal/shard_ec/shard_ec.cpp) handles an all-zero sequence directly. It tries formulas for one or two errors, then can increase the number of moments used for discovery.

| Method | How it uses the sequence |
| --- | --- |
| [Berlekamp–Massey](08-references.md#ref-massey1969) | Extend a recurrence through checkpoints at 64, 256 and 1,024 moments, stopping at the available length. |
| Prefix half-GCD | For sufficiently large sequences, try 4,096 moments and increase by a factor of four while the prefix fits in one third of the sequence. |
| Full half-GCD | Solve the remaining large cases by polynomial Euclidean reduction. |

At a partial checkpoint of length $`p`$, early acceptance requires $`0\lt 2L\lt p`$ and a successful recurrence check on the rest of the sequence. The ordinary correction budget is $`L\le\lfloor R'/2\rfloor`$.

To turn the locator into indices, the decoder checks that it finds exactly $`L`$ distinct roots corresponding to transmitted, unerased shards. It can solve degrees one through four directly. For larger degrees it uses a small-domain scan, monic subfield projection across 256-point byte cosets, polynomial splitting or evaluation over cosets. [Root extraction](07b-shard-ec-solvers-and-roots-proofs.md) explains the choices.

### When can a short shard use direct moments?

The [bounded-distance decoder](../../src/internal/shard_ec/shard_ec.cpp) has a direct-moment path for high-rate `GF256_LCH` stripes. It requires one complete slice of at most 4 KiB per shard, no spillover or known erasures, collaborative decoding disabled and $`T=R`$ with $`R`$ equal to 8 or 16. This is a solver inside the transform engine. It does not change the stored parity to the `DIRECT` format.

Clean and single-error checks run first. A narrow prefix can also run first above 2,048 bytes with AVX-512+GFNI or 512 bytes on other backends. The direct path combines contributions from paired points $`x`$ and $`x+1`$ to form moments. It finds roots from a nonzero byte column with Berlekamp–Massey, removes their contributions across columns and uses the resulting triangular system to recover magnitudes.

## What if a projection hides an error?

Suppose the same shard has two bad bytes, each off by `01`. XORing the two symbol columns gives a projected error of `00`. That shard vanishes from this projection.

A projection takes a field-linear combination of columns of $`Y`$. The same combination applies to the error values. It can hide an index through cancellation, but it cannot introduce an error at a clean index. This makes a single projected sequence useful for a first guess.

Let $`U`$ contain the known erasures and the errors found so far. At each symbol position, ask whether some error supported on $`U`$ explains **every** parity difference.

```math
Y=G\widehat E_D+\widehat E_P,\qquad
\mathrm{supp}(\widehat E)\subseteq U.
```

If the equation holds, the difference from the true error is a codeword. In the ordinary decoding radius it has weight at most $`s+e+e_{\max}\le R`$. The [distance bound](06-shard-ec-syndromes.md) forces that difference to be zero.

If a column fails the test, the general bounded-distance solver can take that symbol position from the **original syndrome**, remove the contributions of the known positions, and solve again. At least one new index must be present there. Adding indices preserves the validity of every column already checked, since any previous solution can be extended by zeros.

Within the bound, at most $`e`$ index additions are needed. Across multiple tiles of the same stripe, the decoder keeps the union of the discovered indices. It checks all tiles before writing a repair.

## What can independent errors buy?

Each position in a shard gives another sequence with the same possible error locations. The optional `CHEETAH_CORRECT_COLLABORATIVE_IRS` flag asks `cheetah_plan_correct` to use several sequences together. This is [interleaved Reed–Solomon decoding](08-references.md#ref-irs2009).

If $`m`$ sequences each contain $`R'=R-s`$ moments, a locator of degree $`e`$ has $`e`$ unknown coefficients and $`m(R'-e)`$ equations. Even with full rank, we need

```math
m(R'-e)\ge e,\qquad
e\le\left\lfloor\frac{mR'}{m+1}\right\rfloor.
```

For $`R'=24`$ and eight sequences, this count allows 21 errors. The guaranteed ordinary radius is 12. Eight copies of the **same** sequence give only one sequence's worth of information.

The solver tries projections and can sample a failing position and up to 64 strided positions. It can continue through unvisited positions if necessary. It filters dependent columns, with a target of at most 15 sequences for a remaining length up to 16 and eight for longer sequences. The length, available lanes and scratch space can reduce that target.

Beyond the ordinary radius, the solver requires full column rank for the common locator and checks the reconstructed stripe. For a combined multi-tile candidate, the global rank test removes only caller-declared erasures. It must justify the whole locator, including locations found in earlier tiles.

These checks establish consistency and uniqueness of a recurrence at the tested degree. **They cannot identify the original stripe for arbitrary damage beyond the distance bound.** Correlated errors may defeat the solver. A different valid stripe can also explain the observations.

## How are the bytes repaired?

Let $`U_D,U_P`$ be the proposed data and parity positions, including erasures. Write $`u_D,u_P`$ for their sizes and $`u=u_D+u_P\le R`$. On parity rows outside $`U_P`$, we must have

```math
Y_r=\sum_{j\in U_D}G_{rj}\widehat E_j.
```

- **Small systems.** Pick $`u_D`$ available equations. The square submatrix is invertible by the MDS property. Solve for the data errors once per symbol position, then check the unused rows. The same inverse works across the whole stripe.
- **High-rate transforms.** Multiply the parity differences by the locator for $`U`$, also including punctures when present. Extend the block by zeros and apply an inverse FFT. The last $`R-u`$ coefficients must be zero. The [proof of the tail test](07b-shard-ec-solvers-and-roots-proofs.md#why-do-zero-high-coefficients-certify-a-repair) shows that this condition is sufficient too.
- **Low-rate transforms.** An intact parity block can determine the polynomial. With more scattered losses the [block decoder](03b-lch-decoding-proofs.md) combines contributions from several blocks.

When $`u=R`$ there are no spare checks. Every choice of $`K`$ survivors determines a codeword. In particular, recovery from exactly $`K`$ shards cannot certify that all the survivors were good.

For a present shard, XOR its error into the received bytes. For an erasure the received value was zero, so the reconstructed error is already the missing value. Parity differences left over after correcting the data give the errors in parity.

| Call | Effect on shard buffers |
| --- | --- |
| `cheetah_plan_verify` | Reports whether the supplied stripe is consistent. |
| `cheetah_plan_locate` | Reports corrupt surviving indices without writing shards. |
| `cheetah_plan_correct` with `CHEETAH_CORRECT_DATA_ONLY` | Restores data and leaves parity alone. |
| `cheetah_plan_correct` with `CHEETAH_CORRECT_ALL` | Restores data and parity. |

With valid, disjoint buffers, a failed whole-stripe correction leaves shards unchanged. [Sub-block scrubbing](09-subblock-witness-scrub.md) has a different unit of progress. See the [API guide](../USAGE.md#what-is-in-a-report) for the report and the erasure bitmap.

---

← [Syndromes](06-shard-ec-syndromes.md) · [All chapters](../../math_details.md) · [Solver and root proofs](07b-shard-ec-solvers-and-roots-proofs.md) →
