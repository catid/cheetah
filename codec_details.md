# How Cheetah recovers missing shards

[Architecture](#architecture-and-core-innovations) · [Worked example](#1-recover-two-bytes-by-hand) · [Direct coding](#2-where-do-the-weights-come-from) · [Additive FFT](#3-how-can-many-parity-rows-share-work) · [Recovery](#4-what-if-a-shard-is-wrong) · [Updates](#5-how-much-work-does-one-write-take) · [Bytes](#6-how-do-the-bytes-fit-together) · [Costs](#7-what-does-each-operation-cost)

## Architecture and core innovations

Cheetah is a zero-allocation systematic `(K, R)` Maximum Distance Separable (MDS) Reed–Solomon erasure, syndrome error-correction (`s + 2e ≤ R`), incremental parity-update, and sub-block witness scrubbing engine scaling from `N = K + R = 2` up to **`N = 16,777,216` (`2²⁴`) shards** over the Cantor/Artin–Schreier binary field tower `F₈ = GF(2⁸)` (`x⁸ + x⁴ + x³ + x² + 1`, `0x11D`), `F₁₆ = F₈[u] / (u² + u + 0x20)`, and `F₃₂ = F₁₆[v] / (v² + v + 0x20·u)` ([gf256.hpp](src/internal/core/gf256.hpp), [gf65536_tower.hpp](src/internal/core/gf65536_tower.hpp), [optimal_rs_dispatch.hpp](src/internal/optimal_rs_dispatch.hpp)). At plan creation (`AUTO`), Cheetah selects among four deterministic MDS engines based solely on `(K, R)`:

| Engine (`CheetahEngine`) | Auto-Selection Regime (`N = K + R`) | Symbol & Packet Plane Layout | Algebraic Construction & Transform | Encode / `d`-Shard Erasure Decode / `U`-Delta Update Complexity | Primary Implementation |
| --- | --- | --- | --- | --- | --- |
| **`DIRECT`** | `N ≤ 256` with `min(K,R) ≤ 4`; or `257 ≤ N ≤ 65,536` with `R ≤ 2` | `1 B` (`F₈`) or `2 B` (`64 B` = `2 × 32 B` planes in `F₁₆`) | `R = 1`: pure XOR; `R = 2, N ≤ 256`: `[1; 02ʲ]` Vandermonde; otherwise border-ones normalized Cauchy `G[r,j] = y·(K⊕x) / (K·(y⊕x))` (`y = K + r`, `x = j`) | Encode: `O(K · R)` (`Row 0` + `Col 0` unit weights become pure XOR); Decode `d` erasures: `O(d²)` Schechter/matrix setup + `O(K · d)` MACs; Update: `O(U · R)` (`0 B` scratch for `U ≤ 4, R ≤ 64`) | [regime0_direct.cpp](src/internal/regime0/regime0_direct.cpp), [parity_update.cpp](src/internal/shard_ec/parity_update.cpp) |
| **`GF256_LCH`** | `N ≤ 256` with `K > 4` and `R > 4` | `1 B` (`F₈`) | Block-partitioned **Lin–Chung–Han (LCH) additive FFT** (`T = 2^⌈log₂ min(K,R)⌉`) with `1`-multiply butterfly `(L = a ⊕ w·b, H = L ⊕ b)` and highest-block zero-coefficient quotient sum (+ spill correction when `T + max(K,R) > 256`) | Encode: `O(N · (1 + log₂ T))` (`12,288` weights at `192+64` collapse to `3` inverse + `1` forward `64`-pt transforms); Erasure decode: formal-derivative locator-product FFT skipping unrequested output blocks | [regime1_gf256_lch.cpp](src/internal/regime1/regime1_gf256_lch.cpp), [quotient_repair.hpp](src/internal/core/quotient_repair.hpp) |
| **`PHILCH16`** | `257 ≤ N ≤ 65,536` with `R > 2` | `2 B` (`64 B` = `2 × 32 B` planes `[1, u]`; tail `r` split `r/2 + r/2`) | Degree-graded `16`-dimensional Cantor subspace polynomials `s_j` over `F₁₆` whose evaluation images `s_j(V_n)` align with `F₈` on top transform stages | Encode/Decode: `O(N · (1 + log₂ T))`; top `8` levels of the `2¹⁶`-point domain use **pure `1 B` `F₈` weights** acting independently on both `32 B` planes without cross-plane Karatsuba mixing | [regime2b_tower_lch.cpp](src/internal/regime2b/regime2b_tower_lch.cpp), [shard_layout.hpp](src/internal/core/shard_layout.hpp) |
| **`PHILCH32`** | `65,537 ≤ N ≤ 16,777,216` (`2²⁴`) | `4 B` (`128 B` = `4 × 32 B` planes `[1, u, v, u·v]`; `64 < r < 128` split `4×16 B + 4×(r−64)/4 B`) | `24`-bit point domain inside `32`-bit `F₃₂` tower aligning subspace images `s_j(V₂₄)` with nested subfields `F₈ ⊂ F₁₆ ⊂ F₃₂` | Encode/Decode: `O(N · (1 + log₂ T))`; levels `16–23` use **`1 B` `F₈` weights** (`4` independent byte ops), levels `8–15` use **`2 B` `F₁₆` weights**, and only levels `0–7` require full `4 B` `F₃₂` multipliers | [regime2b_tower_lch32.cpp](src/internal/regime2b/regime2b_tower_lch32.cpp), [shard_layout.hpp](src/internal/core/shard_layout.hpp) |

- **Subfield-collapsed additive LCH tower (`F₈ ⊂ F₁₆ ⊂ F₃₂`).** Multiplicative-group radix-2 FFTs do not exist over `GF(2ᵐ)` because `2ᵐ − 1` is odd. LCH splits `GF(2ᵐ)` along nested *additive* `F₂`-subspaces `V_j` via linearized subspace polynomials `s_j` that take constant values `w` and `w ⊕ 1` on paired cosets (`1` multiply + `2` XORs per butterfly). By choosing Artin–Schreier tower generators `u² = u ⊕ 0x20` and `v² = v ⊕ 0x20·u` aligned with the Cantor chain, Cheetah collapses the image `s_j(V_n)` into `F₈` or `F₁₆` across up to two-thirds of a `2²⁴`-shard transform—executing `16.7M`-shard butterfly passes at `GF(2⁸)` byte-SIMD throughput while keeping every engine linear so single-shard overwrites (`update_parity`, [generator_column.hpp](src/internal/core/generator_column.hpp)) always cost `O(U · R)` column updates regardless of `K` or whether the stripe was FFT-encoded.
- **Syndrome error location (`s + 2e ≤ R`) & sub-block witness scrubbing ([shard_ec.cpp](src/internal/shard_ec/shard_ec.cpp), [cheetah_scrub.cpp](src/cheetah_scrub.cpp)).** Beyond pure erasure `recover`, `verify`/`locate`/`correct` evaluate multi-lane parity syndromes across shard offsets to isolate up to `e ≤ ⌊(R − s)/2⌋` silent corruptions via shifted-Forney key equations (with an optional collaborative multi-offset solver when independent errors occur at distinct offsets). For staggered media bit-rot across drives, `cheetah_scrub.cpp` (`CHEETAH_2.1`) verifies `4 KiB` sub-blocks independently—either algebraically per offset or with `16 B` `VAES`/`AES-NI`/`ARMv8-AES` sub-block witnesses that promote localized silent corruptions into known erasures, doubling the per-offset repairable fault radius toward `R` while avoiding data rewrites on tag-only rot.

*The sections below walk through the same mechanics step by step on a four-byte `4+2` stripe; skip them if the summary above is already clear.*

---

## 1. Recover two bytes by hand

Take one byte from each drive, written in hexadecimal. This is the actual `4+2` stripe from the [quick start](README.md#quick-start). The default engine for these counts is `DIRECT`.

| | Data 0 | Data 1 | Data 2 | Data 3 | Parity 0 | Parity 1 |
| --- | --- | --- | --- | --- | --- | --- |
| Stored | `11` | `22` | `33` | `44` | `44` | `83` |
| Available | `11` | **B** | **C** | `44` | `44` | `83` |
| Weight for parity 0 | `01` | `01` | `01` | `01` | | |
| Weight for parity 1 | `01` | `02` | `04` | `08` | | |

The first parity byte is `11 ⊕ 22 ⊕ 33 ⊕ 44 = 44`, where `⊕` means XOR. Remove the two known data bytes by XORing them again.

```text
B ⊕ C = 44 ⊕ 11 ⊕ 44 = 11
```

So far, `00 ⊕ 11` and `22 ⊕ 33` both fit. For the second parity byte, the sender multiplies each data byte by its weight before taking the XOR.

```text
01·11 ⊕ 02·22 ⊕ 04·33 ⊕ 08·44 = 11 ⊕ 44 ⊕ cc ⊕ 1a = 83
```

Remove `11` and `1a`. Then double the first equation and XOR it with the second.

```text
02·B ⊕ 02·C = 22
02·B ⊕ 04·C = 83 ⊕ 11 ⊕ 1a = 88
──────────────────────────────────
       06·C = aa
```

The inverse of `06` is `7a`. That gives **`C = 7a·aa = 33`** and **`B = 11 ⊕ 33 = 22`**. The same weights work at every byte offset, including the last byte of a 923-byte shard.

<details>
<summary>How can doubling 44 twice give 0d?</summary>

The byte field `GF(2⁸)` has 256 values. Addition and subtraction both mean XOR. Multiplication distributes over XOR, and every value except zero has an inverse.

To multiply by `02`, shift left once. If the result has a ninth bit, XOR with `0x11D`. Thus `44 → 88 → 110 ⊕ 11d = 0d → 1a`. To multiply by `06`, XOR the results for `02` and `04`.

You can check the division the same way. `02·7a = f4` and `04·7a = f5`, so `06·7a = f4 ⊕ f5 = 01`.

</details>

## 2. Where do the weights come from?

A **stripe** has `K` data shards and `R` parity shards, each `S` bytes long. The first `K` shards contain your original bytes. This is what *systematic* means.

Each parity row is a recipe. Multiply each input by its weight, then XOR the products. Write `G[r,j]` for the weight of data shard `j` in parity shard `r`.

```text
parity[r] = G[r,0]·data[0] ⊕ … ⊕ G[r,K−1]·data[K−1]
```

If three data shards disappear, remove the known terms from three surviving parity rows. You now have a three-by-three system. For **any** three losses to be repairable, every such square selection of rows and columns must be invertible. The same test applies for any number of missing data shards up to `R`.

### Which matrix does DIRECT use?

| Case | Weights |
| --- | --- |
| One parity shard | All ones. XOR the data. |
| Two parity shards, at most 256 shards in all | All ones in row 0. Successive powers of `02` in row 1. |
| Other `DIRECT` plans with parity | A Cauchy matrix scaled to put ones across row 0 and down column 0. |

The two-row byte-field case uses a Vandermonde matrix. Powers of `02` stay distinct through all the data columns. After elimination, the surviving weight is the XOR of two distinct powers, just like `02 ⊕ 04 = 06` above.

For a Cauchy matrix, give the columns and rows disjoint labels. A weight depends on the inverse of the difference between two labels. Distinct labels make every square selection invertible. Scaling whole rows and columns by nonzero values keeps that property.

<details>
<summary>Calculate the DIRECT matrix for four data shards and three parity shards</summary>

Use the bit patterns of the indices as field values. For row `r`, form `y = K + r` by ordinary integer addition. For column `j`, use `x = j`. All the arithmetic in the following expression is in the field.

```text
G[r,j] = y · (K ⊕ x) / (K · (y ⊕ x))

             Data 0    Data 1    Data 2    Data 3    Result
Parity 0        01        01        01        01        44
Parity 1        01        d9        5c        ac        5c
Parity 2        01        5c        46        7b        4a
```

The data are still `11 22 33 44`. Setting `y = K` or `x = 0` cancels the numerator against the denominator. That explains the ones.

Changing `R` from two to three changes the second row too. Recompute parity when changing the code parameters.

</details>

### Why does Reed–Solomon work at larger sizes?

Two points determine a line. Three determine a polynomial of degree at most two. In general, `K` values at distinct points pin down a unique polynomial of degree below `K`.

Two different answers would have a nonzero difference with at least `K` roots, which is impossible at that degree.

Evaluate at `R` more points and any `K` values suffice to interpolate the polynomial again. Known nonzero scaling factors can be undone first. This is the common idea behind the direct matrices and the transform engines. [The proofs](docs/math/01-reed-solomon-and-towers.md) cover the special two-row code and the effect of scaling.

### Which engine runs?

With at least one parity shard, `AUTO` uses the counts alone. Let `N = K + R`.

| Total shards | Use `DIRECT` when | Otherwise use | Size of one symbol |
| --- | --- | --- | ---: |
| 2–256 | `K ≤ 4` or `R ≤ 4` | `GF256_LCH` | 1 B |
| 257–65,536 | `R ≤ 2` | `PHILCH16` | 2 B |
| 65,537–16,777,216 | Never | `PHILCH32` | 4 B |

For example, `10+6` uses `GF256_LCH`. A `256+2` plan uses `DIRECT` with a two-byte Cauchy matrix. With zero parity there is nothing to compute and no loss protection. See [engine overrides and size checks](docs/USAGE.md#which-engine-and-shard-length-should-i-use).

## 3. How can many parity rows share work?

For `192+64`, a direct matrix has 12,288 weights. Grouping points into blocks of 64 lets all 64 output rows share work.

A fast Fourier transform (FFT) evaluates a polynomial on an entire block. The inverse transform recovers its coefficients from those values.

Cheetah uses the additive FFT of [Lin, Chung and Han (LCH)](docs/math/08-references.md#ref-lch2014). At each split, a function of the evaluation point has one value `w` on the left half and `w ⊕ 1` on the right. That turns two evaluations into one multiplication and two XORs. This calculation is called a **butterfly**.

```text
Coefficients → values           Values → coefficients
left  = a ⊕ w·b                 b = left ⊕ right
right = left ⊕ b                a = left ⊕ w·b
```

The right output reuses the left. The inverse works because two copies of `left` cancel. Repeating this split across a block of `T` points takes `log₂ T` levels.

### Can we see the same four bytes go through the FFT?

Force `GF256_LCH` on `4+2`. Reserve the first pair of points for parity, put the data in the next two pairs and fill the last pair of the eight-point domain with known zeros.

| Pair | Values | `w` | `b = left ⊕ right` | `a = left ⊕ w·b` |
| --- | --- | --- | --- | --- |
| 1 | `11 22` | `d7` | `33` | `11 ⊕ 6a = 7b` |
| 2 | `33 44` | `4e` | `77` | `33 ⊕ 3c = 0f` |
| 3 | `00 00` | `99` | `00` | `00` |

XOR the coefficient pairs to get `(7b ⊕ 0f, 33 ⊕ 77) = (74, 44)`. At the parity pair `w = 00`, so the forward butterfly returns **`74 30`**.

Why can we XOR the coefficients? The highest group of coefficients in this code is zero. The inverse transform computes that group by XORing the coefficients from *all* pairs. The missing pair must therefore equal the XOR of the rest. The [block identity](docs/math/03b-lch-decoding-proofs.md) proves this for any power-of-two block size.

<details>
<summary>Where did the weights d7, 4e and 99 come from?</summary>

Cheetah builds its first eight evaluation points by XORing combinations of three independent field values, `01`, `d7` and `4e`. Read the bits of each point index from right to left. For example, index 6 is `110` in binary. It picks `d7 ⊕ 4e = 99`.

```text
Index       0   1     2   3     4   5     6   7
Point      00  01    d7  d6    4e  4f    99  98
```

At this size each pair uses a line `a ⊕ x·b`. The weight `w` is the first point in that pair. Its neighbor always differs by `01`, so the value there differs by `b`.

For larger blocks the [LCH basis](docs/math/02-additive-fft-lch-basis.md) builds a polynomial that is constant on one half and changes by one on the other. That lets the encoder use the same butterfly at every level.

</details>

| Engine | Data | Parity | After changing `22` to `23` |
| --- | --- | --- | --- |
| `DIRECT` | `11 22 33 44` | `44 83` | `45 81` |
| `GF256_LCH` | `11 22 33 44` | `74 30` | `a3 e6` |

**Save the resolved engine with the stripe.** Both rows recover any two losses, but they describe different bytes on disk.

### Where do the blocks go?

Round the smaller of `K` and `R` up to a power of two, `T`. The positions here are internal evaluation points. Your array always lists data first and parity second.

- **At least as much data as parity** (`R ≤ K`). Reserve block 0 for parity. Interpolate each data block, XOR its coefficients into a running sum, then evaluate the sum on block 0.
- **More parity than data** (`K < R`). Put data in block 0. Interpolate once and evaluate on the later blocks to produce parity.

A **shortened** position holds a known zero. A **punctured** position is an untransmitted evaluation whose value the decoder doesn't know. In `10+6` the block size is eight. Positions 0–5 carry parity, 6–7 are punctured, 8–17 carry data and 18–31 are shortened.

How can ten survivors be enough for this 32-point calculation? The polynomial has 24 coefficients. The ten survivors and 14 known zeros give exactly 24 values at distinct points. The receiver can interpolate the polynomial without knowing either punctured value.

<details>
<summary>What if rounding up takes more points than the field has?</summary>

In `200+50` the first block needs 64 points and only 192 of the 256 points remain. The last eight data shards spill into positions 50–57 beside parity. Positions 58–63 hold known zeros.

The simple block sum now needs a correction. The 14 known values at 50–63 determine a polynomial of degree below 14 giving the difference from the simple sum. Interpolate that difference and XOR it into the first 50 evaluations. With more parity than data, the excess parity can similarly occupy the end of block 0.

[All four layouts](docs/math/03-lch-layouts-and-quotient.md) specify exactly which indices move and which values count as missing.

</details>

### How do the tower fields extend the range?

A byte gives us only 256 distinct points. For `PHILCH16`, take a pair of bytes `a, b` and treat them as one number `a ⊕ b·u` with `u² = u ⊕ 20`. For `PHILCH32`, pair two such numbers using `v² = v ⊕ 2000`. The constants are hexadecimal.

Each larger field contains the smaller field. When a butterfly weight fits in a byte, multiplying a two-byte number by it just multiplies both bytes by the same weight. The [tower chapters](docs/math/04-tower-lch-philch16.md) explain which weights get this shortcut.

`PHILCH32` uses 24 bits to label points and all 32 bits of each payload symbol. With 64 parity shards it can protect **16,777,152 data shards**. That is 16,777,216 points in total.

## 4. What if a shard is wrong?

Suppose the receiver reads `11 23 33 44` with the original `DIRECT` parity `44 83`. Recomputing parity gives `45 81`. XOR each result with the stored byte.

```text
First difference  = 45 ⊕ 44 = 01
Second difference = 81 ⊕ 83 = 02
```

The first difference gives the error value. The second is twice the first, so the bad byte has weight `02`. That is data shard 1. XOR `01` into `23` and you get `22` back.

This reasoning assumes one error. If only one parity byte were wrong, just its own check would fail. More generally, Cheetah combines parity checks called **syndromes** from across the shard. A single wrong byte is enough to count the whole shard as corrupt.

| What happened? | What the receiver does |
| --- | --- |
| A read failed at a known index | Mark an erasure and use `recover` with trusted survivors. |
| Every read succeeded | `verify` checks whether the data and parity agree. |
| You want the indices before making changes | `locate` finds unknown errors without writing to shards. |
| Reads failed and other shards may be wrong | `correct` finds errors and repairs the selected outputs. |

With `s` erasures and `e` unknown errors, the unique recovery guarantee is **`s + 2e ≤ R`**. An unknown error takes an extra equation to find. With two parity shards you can lose both middle drives or correct one silent error. One of each exceeds the guarantee.

Beyond that limit, the decoder can fail or return a different valid stripe. The optional [collaborative solver](docs/math/07-shard-ec-solvers-and-repair.md) can use independent errors across symbol positions to go farther under additional rank conditions.

<details>
<summary>Does recovery always solve a square system?</summary>

With just parity missing, Cheetah can regenerate it from intact data. With one missing data shard and a surviving all-ones row, XOR suffices. For a few losses, the decoder can compute interpolation weights for just those targets and reuse them along the shards.

For many losses, form a polynomial called a *locator* with one root at each unavailable point. Multiplying the encoded polynomial by this locator makes every unavailable evaluation a known zero. Interpolate the product, then differentiate at a missing point. The derivative of the product there equals the missing value times the derivative of the locator, which is nonzero.

The [block decoder](docs/math/03b-lch-decoding-proofs.md) uses the same idea on a smaller polynomial. It can skip blocks with no requested outputs. The [error locator](docs/math/06-shard-ec-syndromes.md) handles the harder case where the receiver must first discover which indices are wrong.

</details>

### What if different drives have damage at different offsets?

For a `4+2` stripe, imagine one bad block on each of three drives, each at a different offset. Whole-shard correction would have to find three unknown errors. A [scrub](docs/USAGE.md#how-do-i-scrub-part-of-a-shard) sees one bad block at a time, within the single-error bound for each offset.

Optional witnesses add 16 bytes per block. A mismatch marks a suspect location, which can turn an unknown error into an erasure. A bad witness also consumes budget. A parity check helps distinguish a damaged tag from damaged data. See the [assumptions and boundary cases](docs/math/09-subblock-witness-scrub.md).

## 5. How much work does one write take?

Say you meant to change `22` to `23`. Your **delta** is the XOR of the old and new bytes, `01`. Every unchanged contribution cancels when you compare old and new parity. Only column 1 remains.

```text
New parity 0 = 44 ⊕ 01·01 = 45
New parity 1 = 83 ⊕ 02·01 = 81
```

This works for every engine. Even if the encoder used an FFT, the parity still depends linearly on every input. The [column evaluator](src/internal/core/generator_column.hpp) reads cached weights or generates just the columns it needs.

Supply either the old and new shard buffers or a precomputed XOR delta. `update_parity` writes only the parity buffers. You control when the data changes reach storage. Two consecutive deltas for the same index compose by XOR.

**Up to four changes with at most 64 parity shards require zero bytes of caller scratch.** This includes one-byte shards on byte-field plans. For larger batches, query the workspace with the largest number of changes you will supply. [Try the update example](docs/USAGE.md#how-do-i-change-data-without-re-encoding).

## 6. How do the bytes fit together?

A **symbol** is the group of bytes that forms one field value. The encoder combines the same symbol position across shards. You can hand it ordinary byte buffers. For the larger fields it interprets a group of bytes as several planes, one per coefficient.

| Field | Complete group | First symbol uses byte offsets |
| --- | --- | --- |
| `GF(2⁸)` | Each byte stands alone | `0` |
| `GF(2¹⁶)` | 64 B, two 32-byte planes | `0, 32` |
| `GF(2³²)` | 128 B, four 32-byte planes | `0, 32, 64, 96` |

For example, a six-byte `PHILCH16` shard holds three symbols. The first three bytes are the low parts. The next three multiply `u`.

```text
Bytes       11   22   33   44   55   66
Symbol 0    11             44             → 11 ⊕ 44·u
Symbol 1         22             55        → 22 ⊕ 55·u
Symbol 2              33             66   → 33 ⊕ 66·u
```

For `PHILCH32`, the plane order is `1, u, v, u·v`. The number of complete groups and the size of the last group depend on `S`.

<details>
<summary>Where do the last few bytes go?</summary>

Consume complete groups first. For a nonempty remainder use the following rules from [shard_layout.hpp](src/internal/core/shard_layout.hpp).

| Remainder | Plane lengths in bytes |
| --- | --- |
| Two-byte symbols, `r` bytes | Two planes of `r / 2` |
| Four-byte symbols, `r ≤ 64` | Four planes of `r / 4` |
| Four-byte symbols, `64 < r < 128` | Four planes of 16, then a separate group of four planes of `(r − 64) / 4` |

An 80-byte `PHILCH32` shard starts with 16 symbols using planes at offsets `0, 16, 32, 48`. The last four symbols use planes at `64, 68, 72, 76`. Reading the whole shard as four 20-byte planes would pair the wrong bytes.

The external buffers contain exactly `S` bytes. Preserve that length for decoding and for deltas. If you split an operation into calls, cut at complete group boundaries so the symbols stay together.

</details>

### Can I process two halves separately?

Yes, when the split keeps each group intact. For example, two independent 128-byte operations give the same parity as one 256-byte operation in `PHILCH32`. Two 64-byte operations can give a different answer.

<details>
<summary>Check the plane offsets with a single nonzero input byte</summary>

Take `65,537+4` with every data byte zero except the first byte of the last data shard. Set that byte to `01`. Its weight in parity row 0 has the four components `45 15 d6 20`, in hexadecimal. These are the only nonzero bytes in that parity shard.

| Shard length | Offset of `45` | Offset of `15` | Offset of `d6` | Offset of `20` |
| --- | ---: | ---: | ---: | ---: |
| 64 B | 0 | 16 | 32 | 48 |
| 128 B | 0 | 32 | 64 | 96 |

The first half of the 128-byte result has just two of those bytes. A separate 64-byte encoding has all four. For a [scrub](docs/USAGE.md#how-do-i-scrub-part-of-a-shard) of a longer `PHILCH32` shard, use blocks of 128 bytes or a larger power of two. The default 4 KiB works whenever it divides the shard length.

</details>

### What must travel with a stripe?

Keep the **resolved engine, `K`, `R`, `S` and the index of each shard**. Positions `0 … K−1` are data. Position `K + r` is parity row `r`. Keep the original object length too if you padded the data.

The core library adds no header. The [file tool](docs/USAGE.md#how-can-i-try-the-command-line-tool) saves a manifest. The [wire vectors](tests/wire_vectors.json) give fixed examples for checking interoperability.

## 7. What does each operation cost?

Count the work for one symbol position. A shard contains `S`, `S / 2` or `S / 4` such positions. Setup and moving the bytes matter too.

| Operation | Main work |
| --- | --- |
| Direct encode | `K × R` contributions. A weight of one needs only XOR. |
| Block FFT encode | About `N × (1 + log₂ T)` work across the blocks, plus any spill correction. |
| Direct repair of `d` missing data shards | Solve for the weights once, then combine about `K × d` terms. Rebuilding missing parity adds work. |
| Update `U` shards | `U × R` contributions, independent of the number of untouched inputs. |
| Locate and correct | Compute checks, find a common set of bad indices, validate it and repair the requested shards. |

For example, `4+2` needs just one XOR row and one weighted row. At `192+64` the transform shares work across 64 rows. For the cost on a particular machine, see [how the hardware executes these operations](simd_details.md) and the [measurements](docs/BENCHMARKS.md).

### Can I reproduce the arithmetic?

<details>
<summary>Check both 4+2 encoders with plain Python</summary>

Each step of `mul` either includes the current multiple of `x` or skips it, then doubles `x` for the next bit. The transform calculation uses the two nonzero pairs from [the example](#can-we-see-the-same-four-bytes-go-through-the-fft).

```python
def mul(x, y):
    product = 0
    while y:
        if y & 1:
            product ^= x
        x <<= 1
        if x & 0x100:
            x ^= 0x11d
        y >>= 1
    return product

def direct(a, b, c, d):
    return a ^ b ^ c ^ d, a ^ mul(2, b) ^ mul(4, c) ^ mul(8, d)

def lch(a, b, c, d):
    left = a ^ mul(0xd7, a ^ b)
    right = c ^ mul(0x4e, c ^ d)
    p = left ^ right
    return p, p ^ a ^ b ^ c ^ d

assert mul(0x06, 0x7a) == 1
assert mul(0x7a, 0xaa) == 0x33
for middle in (0x22, 0x23):
    data = (0x11, middle, 0x33, 0x44)
    print(bytes(direct(*data)).hex(), bytes(lch(*data)).hex())
```

The first line prints `4483 7430`. The second prints `4581 a3e6`. Try changing the third input instead. Its weight in the second `DIRECT` row is `04`, so toggling its low bit changes that parity byte by `04`.

</details>

For more shapes, run `python3 -B scripts/generate_wire_vectors_oracle.py --verify --self-test` from the repository root. The [independent calculation](scripts/generate_wire_vectors_oracle.py) checks the stored [wire vectors](tests/wire_vectors.json).

[Back to Cheetah](README.md) · [Five-minute math guide](math.md) · [Proofs and derivations](math_details.md) · [API guide](docs/USAGE.md)
