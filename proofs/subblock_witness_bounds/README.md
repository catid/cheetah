# What does a witness prove about a damaged block?

A `4+2` stripe can lose two known blocks at the same offset. If two unknown blocks change, ordinary correction has only enough information to locate one. Two witness mismatches can supply the missing locations.

The important premise is that **every changed block is flagged**. This Lean 4 project proves what follows from that premise and from the code's distance. It treats the witness as a function and assumes no particular tag format.

[Worked example and derivations](../../docs/math/09-subblock-witness-scrub.md) · [Scrub API](../../include/cheetah/scrub.h) · [Implementation](../../src/cheetah_scrub.cpp) · [Other 38 coding theorems](../tower_lch_shard_ec/README.md)

## What are the assumptions?

Fix one block offset across all `N = K + R` data and parity shards. Compare the observed blocks and tags with those of a known good codeword. A mismatch means the stored tag disagrees with the witness computed on the observed block.

[Challenge.lean](Challenge.lean) gives three definitions in the `SubBlockWitnessBounds` namespace.

| Definition | Meaning |
| --- | --- |
| `countTrue` | Count the indices in `Fin N` where a Boolean predicate holds. |
| `IsMDSCode` | Codewords differing in at most `R` places are equal. Every assignment to the `K` survivors of `R` erasures extends to a codeword. |
| `WitnessSoundOn` | For this observation, every changed block disagrees with its stored tag. |

Every mismatch involves a changed block, a changed tag or both. The mismatch count is at most the number of changed blocks plus the number of changed tags. A changed block with a damaged tag contributes **twice** to this upper bound.

If the sum is at most `R`, at least `K` blocks are unflagged. Under soundness all of those blocks are correct, so only the original codeword can agree with them.

## Which six theorems are checked?

The [proofs](SubBlockWitnessBounds.lean) are exported through [Solution.lean](Solution.lean). The [comparator manifest](comparator.json) lists the six names with their namespace.

| Theorem | Conclusion |
| --- | --- |
| `mds_subblock_witness_unique_recovery` | Under soundness and the combined budget, at most `R` indices are flagged. Any valid reconstruction agreeing off that set is the original. |
| `mds_tag_only_rot_zero_data_rewrite` | If the observed blocks form a codeword, soundness and at most `R` mismatches imply zero changed blocks. Only tags need attention. |
| `mds_singleton_over_radius_ambiguity` | For positive dimension and at least two alphabet symbols, every set of `R + 1` flags leaves two distinct codewords that agree outside it. |
| `cross_lba_promotion_soundness` | Without tags, a suspect set of at most `R` indices suffices if it covers every changed block and the reconstruction agrees elsewhere. |
| `witness_radius_doubles_bdd_and_wear_bounds` | Compares `R` with `2 × floor(R / 2)` and proves the metadata and rewrite arithmetic below. |
| `nonvacuous_parity_mds_witness_instantiation` | Constructs a Boolean single-parity code satisfying `IsMDSCode K 1` for every `K`. The unknown-error radius is zero. |

<details>
<summary>What exactly do the arithmetic bounds count?</summary>

The bound `2 × floor(R / 2) ≤ R` is equality for even `R` and strict for odd `R`. A 16-byte tag per 4,096-byte block adds 1/256, or 0.390625%, relative to the encoded bytes.

Dividing 16 MiB and 64 MiB by 4,112 bytes with integer division gives 4,080 and 16,320. Those ratios compare a whole-shard write with a single block plus its tag. Device wear depends on the storage system.

</details>

The proofs do not establish that a particular fault will trigger a mismatch, that a suspect set will cover all damage, or that the C++ implementation meets the model. The [scrub guide](../../docs/USAGE.md#how-do-i-scrub-part-of-a-shard) explains the checks performed before writing.

## How do I check the proofs?

From the repository root, use [the pinned Lean toolchain](lean-toolchain). The mathematical development needs only Lean's `Init` library. The audit uses Lean's metaprogramming API.

```bash
cd proofs/subblock_witness_bounds
python3 -B scripts/check-lean-sources.py
lake build
```

The default [Lake targets](lakefile.toml) include the statements, solution and [AxiomAudit.lean](AxiomAudit.lean). Expect `sorry` warnings for the six statement placeholders in `Challenge.lean`. The solution supplies separate, complete proofs.

The audit compares the declarations and definitions, checks the manifest and inspects proof bodies. It rejects `sorryAx`, `Lean.ofReduceBool` and `Lean.trustCompiler` in the solution. The permitted axioms are `propext`, `Quot.sound` and `Classical.choice`.
