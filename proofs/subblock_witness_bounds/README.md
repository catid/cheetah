# Sub-Block Witness Beyond-$`\lfloor R/2 \rfloor`$ Silent Bit-Rot Bounds (`proofs/subblock_witness_bounds`)

Zero-Mathlib (`Init`-only) Lean 4 formalization (`leanprover/lean4:v4.35.0-rc2`) of the information-theoretic and coding-theoretic foundations for **`Cheetah-RS v3.1` (`CHEETAH_2.1`) Sub-Block Witness Scrubbing** (`include/cheetah/scrub.h`, `src/cheetah_scrub.cpp`).

Every advertised theorem is proved from first principles using **only** Lean 4's core `Init` library (`0` `sorry`, `0` custom axioms, `0` `native_decide`, `0` `Lean.ofReduceBool` / `Lean.trustCompiler`), and is verified by `AxiomAudit.lean` and independent proof checkers (`comparator`, `nanoda`).

---

## 1. Mathematical Model & Trusted Definitions (`Challenge.lean`)

Let $`N = K + R`$ denote a stripe of $`K`$ data shards and $`R`$ parity shards partitioned into sub-blocks of width $`B`$ bytes (default $`B = 4{,}096\text{ B}`$, matching native NVMe `4096+16 B` metadata sectors). Fix a single sub-block LBA $`b`$ across the stripe:

1. **`countTrue N P`:** Exact coordinate weight $`\lvert\{i \in \{0, \dots, N-1\} : P(i) = \mathsf{true}\}\rvert`$.
2. **`IsMDSCode K R Code`:** Universal Maximum Distance Separable (`MDS`) code contract of dimension $`K`$ and redundancy $`R`$ (minimum Hamming distance $`d_{\min} = R + 1`$):
   - **Uniqueness within distance $`R`$:** Any two valid codewords $`c_1, c_2 \in \mathrm{Code}`$ differing in at most $`R`$ coordinates satisfy $`c_1 = c_2`$ identically.
   - **Information-set erasure solvability:** For every $`R`$-erasure mask $`\mathrm{Erased}`$ ($`|\mathrm{Erased}| = R`$) and any target vector $`t`$, there exists $`c \in \mathrm{Code}`$ agreeing with $`t`$ on all $`K`$ un-erased coordinates.
3. **`WitnessSoundOn N c obsData obsTag W`:** No corrupted sub-block $`\mathrm{obsData}_i \ne c_i`$ collides with the observed 128-bit domain-separated `AES128-MMO` witness tag $`\mathrm{obsTag}_i \ne W_i(\mathrm{obsData}_i)`$ (unkeyed random-oracle collision bound $`2^{-128} \approx 2.94 \times 10^{-39}`$ per corrupted sub-block).

---

## 2. Advertised Theorems (`6 / 6` Verified Theorems)

| # | Theorem Name | Mathematical Guarantee | Production Code Counterpart |
|---|---|---|---|
| 1 | `mds_subblock_witness_unique_recovery` | Whenever $`\lvert E_{\mathrm{data}}\rvert + \lvert E_{\mathrm{tag}}\rvert \le R`$ and witness soundness holds, the witness-mismatch set $`\mathrm{Flagged}`$ satisfies $`\lvert\mathrm{Flagged}\rvert \le R`$ and **uniquely** recovers $`c_{\mathrm{rec}} = c`$ across all $`N`$ shards — doubling classical $`\lfloor R/2 \rfloor`$ bounded-distance decoding up to $`e = R`$. | `cheetah_plan_scrub_extents` (`Mode A`, `tags_inout != NULL`) |
| 2 | `mds_tag_only_rot_zero_data_rewrite` | Whenever $`\lvert\mathrm{Flagged}\rvert \le R`$, witness soundness holds, and `cheetah_plan_verify` confirms $`\mathrm{obsData} \in \mathrm{Code}`$, then $`\mathrm{obsData} = c`$ identically ($`\lvert E_{\mathrm{data}}\rvert = 0`$), requiring **`0 B` shard data rewrite** (only bad witness tags are regenerated). | `cheetah_plan_scrub_extents` tag-rot short-circuit (`execute_plan_verify`) |
| 3 | `mds_singleton_over_radius_ambiguity` | **Sharp Singleton Converse:** For every $`(K + 1 + R, K + 1)`$ MDS code over an alphabet with $`\lvert\Sigma\rvert \ge 2`$ and **every** flagged set $`\lvert\mathrm{Flagged}\rvert = R + 1`$, there exist two distinct valid codewords $`c_0 \ne c_1`$ agreeing on all $`K`$ unflagged shards — proving $`e = R`$ is information-theoretically tight and justifying `CHEETAH_UNCORRECTABLE` refusal (`0` false heals) at $`\lvert\mathrm{Flagged}\rvert \ge R + 1`$. | `n_bad > pv.R` refusal gate (`++loc_uncorr`, `0` false writes) |
| 4 | `cross_lba_promotion_soundness` | **`0.000%`-Tag Fallback:** When Pass-1 single-LBA localization accumulates a stripe-wide suspect mask $`\mathrm{Suspect}`$ with $`\lvert\mathrm{Suspect}\rvert \le R`$ covering all corrupted shards on multi-hit LBA $`b`$, parity-verified erasure decoding on $`\mathrm{Suspect}`$ uniquely recovers $`c_{\mathrm{rec}} = c`$. | `cheetah_plan_scrub_extents` (`Mode B`, `tags_inout == NULL` Pass 2) |
| 5 | `witness_radius_doubles_bdd_and_wear_bounds` | Proves $`2 \lfloor R/2 \rfloor \le R`$ for all $`R`$ (equality $`2m`$ for all even $`R = 2m`$, strict gain $`2m \lt 2m+1`$ for all odd $`R = 2m+1`$), exact $`16 / 4096 = 1/256 \lt 0.5\%`$ metadata ratio, and $`4{,}080\times`$ (`16 MiB`) to $`16{,}320\times`$ (`64 MiB`) single-sector NVMe rewrite wear reduction. | `CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES` (`4096 B` + `16 B` `CheetahWitness128`) |
| 6 | `nonvacuous_parity_mds_witness_instantiation` | Constructive non-vacuity witness: defines the $`(K + 1, K)`$ single-parity XOR code for arbitrary $`K \in \mathbb{N}`$ and proves `IsMDSCode K 1` from first principles (where classical BDD corrects $`\lfloor 1/2 \rfloor = 0`$ unknown errors while sub-block witness scrubbing uniquely heals $`e = R = 1`$ corrupted shard). | `R = 1` RAID-5 / single-parity stripes (`1/2 = 0 -> e = 1`) |

```math
\lvert E_{\mathrm{data}}\rvert + \lvert E_{\mathrm{tag}}\rvert \le R
\;\Longrightarrow\;
\lvert\mathrm{Flagged}\rvert \le R
\;\Longrightarrow\;
c_{\mathrm{rec}} = c
\quad\text{(2}\times\text{ classical }\lfloor R/2 \rfloor\text{ BDD radius)}.
```

---

## 3. Reproducible Verification

```bash
cd proofs/subblock_witness_bounds
lake build
```
