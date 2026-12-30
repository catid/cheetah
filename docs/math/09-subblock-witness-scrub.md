# 9. How can a 16-byte witness help recover a 4 KiB block?

A `4+2` stripe has two parity shards. Change a byte in data shard 1 and a byte in data shard 3. With the locations unknown, two errors exceed the [ordinary correction radius](06-shard-ec-syndromes.md).

If the changes are in **different** 4 KiB blocks, each block position has just one error. The scrubber can correct both independently. If the changes are at the **same** position, two intact witness tags can identify the two bad blocks. Two parity equations can then recover both by erasure decoding.

[Block layout](#what-is-a-block-position) · [Witness bound](#what-do-the-tags-have-to-tell-us) · [Repair decisions](#what-happens-before-a-write) · [Without tags](#can-we-scrub-without-storing-tags) · [Tag format](#what-goes-into-a-witness) · [C++ example](../USAGE.md#how-do-i-scrub-part-of-a-shard)

## What is a block position?

Split each $`S`$-byte shard into $`M=S/B`$ blocks of $`B`$ bytes. Position $`b`$ means the interval $`[bB,(b+1)B)`$ across **all** $`N=K+R`$ shards. Take complete field symbols in the [same byte layout](../../codec_details.md#6-how-do-the-bytes-fit-together) as an independently encoded block.

Each symbol position is a separate MDS codeword. Two distinct block stripes differ at some symbol position and therefore differ in at least $`R+1`$ blocks. This is why we can apply the same erasure and error bounds separately at each offset.

The [public API](../../include/cheetah/scrub.h) accepts powers of two from 64 bytes through `CHEETAH_SCRUB_MAX_BLOCK_BYTES`. The block size must divide the shard length and respect the plan granularity. Zero selects 4,096 bytes.

For `PHILCH32` a standalone 64-byte shard has four planes of 16 bytes. A 128-byte packet has four planes of 32 bytes, so its first 64 bytes contain only **two** planes. Use 128 bytes or a larger power of two when splitting a longer shard to preserve the block-code assumption above. [Check a nonzero parity column](../../codec_details.md#can-i-process-two-halves-separately).

One `CheetahWitness128` covers one block of one shard. Tags are stored in shard order, so tag $`(j,b)`$ is at index $`jM+b`$. For 1 MiB shards at the default size, each shard has 256 blocks and 4 KiB of tags. The overhead relative to all encoded bytes is $`16/4096=1/256`$, or **0.390625%**.

## What do the tags have to tell us?

Fix one block position. Let $`c_j`$ be the original block, $`x_j`$ the block read back, $`t_j`$ the stored tag and $`W_j`$ the witness function at that position. Define three sets of shard indices.

```math
\begin{aligned}
E_{\mathrm{data}}&=\{j:x_j\ne c_j\},\\
E_{\mathrm{tag}}&=\{j:t_j\ne W_j(c_j)\},\\
F&=\{j:t_j\ne W_j(x_j)\}.
\end{aligned}
```

Here “data” includes the contents of parity shards too. The scrubber observes only $`F`$, the mismatch set. It cannot tell from a mismatch alone whether the block or its tag is wrong.

**Witness soundness** at this position means every changed block is flagged, $`E_{\mathrm{data}}\subseteq F`$. This is an assumption about the observation. For example, a stale block and its matching stale tag can agree with each other. The [Lean model](../../proofs/subblock_witness_bounds/README.md) takes soundness as a hypothesis.

### Why does the combined bound suffice?

If a mismatch occurs when the block is unchanged, the tag must have changed. Thus $`F\subseteq E_{\mathrm{data}}\cup E_{\mathrm{tag}}`$. Suppose soundness holds and

```math
\lvert E_{\mathrm{data}}\rvert+\lvert E_{\mathrm{tag}}\rvert\le R.
```

Then at most $`R`$ positions are flagged, and every unflagged block is correct. A codeword reconstructed from these survivors can differ from the original in at most $`R`$ blocks. The minimum distance forces it to equal the original.

| Example with $`R=4`$ | Count against the bound | Reason |
| --- | ---: | --- |
| Four damaged blocks with intact tags | 4 | One per block |
| One damaged block and three bad tags on other shards | 4 | All four indices can be erased |
| Two damaged blocks, each with a bad tag | 4 | Each index contributes twice to the budget |
| Three damaged blocks and two bad tags | 5 | Outside the guarantee, even if some indices overlap |

With intact tags and soundness, this permits $`R`$ damaged blocks at one position. Without known locations, bounded-distance correction permits $`\lfloor R/2\rfloor`$.

### Why stop above R mismatches?

If $`R+1`$ positions are flagged, only $`K-1`$ reliable values remain. Keep those values fixed. Choose one flagged position and assign it either of two different values. Each choice extends the $`K`$ specified values to a valid codeword by MDS interpolation.

These words agree on every unflagged position. The survivors alone cannot distinguish them. This is the ambiguity formalized by `mds_singleton_over_radius_ambiguity`.

## What happens before a write?

The [scrubber](../../src/cheetah_scrub.cpp) checks the tags and also uses the parity equations. It can verify runs of consecutive blocks together. For one block position, the decisions are as follows.

| Mismatches | Check and action |
| --- | --- |
| Zero | Verify parity. If it fails, report this position as uncorrectable. |
| More than $`R`$ | Reject this position before attempting even a tag-only repair. |
| One through $`R`$, parity already valid | Regenerate only the affected in-scope tags. |
| One through $`R`$, parity invalid | Treat the flagged positions as erasures and reconstruct all of them in scratch. Check the candidate before copying it back. |

**Why trust intact parity in the third case?** Under soundness the observed word differs from the original at no more than $`\lvert F\rvert\le R`$ indices. If both words satisfy parity, they must be the same word.

**Fewer than $`R`$ erasures.** At least one parity equation remains beyond those needed to reconstruct the erased values. The scrubber verifies the completed stripe. This can detect inconsistencies outside the proposed erasures.

**Exactly $`R`$ erasures.** There is no spare equation. Under the combined bound, $`\lvert F\rvert=R`$ forces the sets of damaged blocks and damaged tags to be disjoint. Otherwise their union would have fewer than $`R`$ elements.

Accordingly, the default check at each flagged index requires either unchanged block contents or a stored tag matching the reconstructed block. `CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION` lets a caller waive that check. This can accept simultaneous block and tag damage outside the guarantee.

### How much gets rewritten?

With default flags the tagged path compares the reconstructed block and the regenerated tag separately. At the default block size, a changed block with an intact tag costs 4,096 bytes, a bad tag alone costs 16 bytes, and changing both costs 4,112 bytes.

For one repair of 4,112 bytes, the integer ratios to a 16 MiB or 64 MiB whole-shard write are 4,080 and 16,320. These are **buffer byte counts**. Filesystem, device and writeback policies determine the physical writes.

## Can we scrub without storing tags?

Yes. With `tags_inout == NULL`, the scrubber checks parity on ranges of blocks, dividing them when needed to isolate individual positions. On an inconsistent position it runs bounded-distance location, reconstructs the proposed erasures in scratch and checks the completed word.

Consider a `10+4` stripe. Damage on shards 2 and 5 at one offset and shard 7 at another can identify three suspects. An unresolved offset with errors on all three can use that information, even though three unknown errors exceed the ordinary radius of two.

Let $`U`$ be the union of suspect indices found by location. A retry treats $`U`$ as erasures. If $`\lvert U\rvert\le R`$ **and all damage at this position is in $`U`$**, the survivors are correct. The same MDS proof forces the reconstruction to be the original.

The default retry requires $`1\le\lvert U\rvert\le R-1`$, leaving at least one spare parity check. The promotion flag permits $`\lvert U\rvert=R`$, which relies on coverage of the damage by the suspect set. Neither a successful retry nor the initial bounded-distance search can guarantee the original outside its hypotheses.

**Progress is per block position.** `CHEETAH_UNCORRECTABLE` can accompany successful repairs at other positions. `CHEETAH_SCRUB_VERIFY_ONLY` previews the result without writing. `CHEETAH_SCRUB_DATA_ONLY` leaves parity and its tags read-only. The [report](../USAGE.md#how-do-i-scrub-part-of-a-shard) counts healed positions and regenerated tags separately.

## What goes into a witness?

Generate tags for a known good stripe. Reuse its 64-bit `stripe_id` and block size on reads. After a legitimate update, refresh the tags of every changed data and parity block. The format uses fixed constants and has no secret key.

The [domain words and constants](../../src/internal/scrub/scrub_kernels.hpp) and the [scalar function](../../src/cheetah_scrub.cpp) specify the byte format. The hardware implementations use the same round sequence.

<details>
<summary>How is the starting value packed?</summary>

For each lane `l` from 0 to 3, form two unsigned 64-bit words. Products wrap at 64 bits. Here `^` denotes XOR.

```text
lo = stripe_id ^ (j * 0x9E3779B97F4A7C15) ^ (l * 0xD1B54A32D192ED03)
hi = b ^ (B << 32) ^ ((l ^ 5) * 0x94D049BB133111EB)
```

Write `lo` then `hi` in little-endian order. The two words form one 16-byte starting value per lane. Shard indices and block indices start at zero.

</details>

Let $`A_i(x)`$ mean one AES encryption round with the 16-byte constant `kWitnessRk[i]`. Initialize each lane from its packed input $`D_\ell`$ as $`a_\ell=A_1(A_0(D_\ell))`$. Each successive 64-byte group contains four consecutive 16-byte pieces $`m_\ell`$. Update the four lanes independently.

```math
a_\ell\gets A_2\bigl(A_1(a_\ell\oplus m_\ell)\bigr)\oplus m_\ell.
```

After the last group, combine the four lanes into a single tag.

```math
\begin{aligned}
p&=A_2(a_0)\oplus A_3(a_1),\\
q&=A_3(a_2)\oplus A_0(a_3),\\
W&=A_2\bigl(A_1(p)\oplus q\bigr)\oplus p\oplus q.
\end{aligned}
```

The [six scrub theorems](../../proofs/subblock_witness_bounds/README.md) concern the coding argument and the byte counts. They assume a witness function and make no estimate of the probability of an undetected change.

---

← [References and proofs](08-references.md) · [All chapters](../../math_details.md) · [Using Cheetah](../USAGE.md) →
