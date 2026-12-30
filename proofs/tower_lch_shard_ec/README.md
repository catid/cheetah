# Which parts of Cheetah does Lean check?

Suppose a `10+6` stripe has two missing shards and two unknown errors. Two proposed codewords could then differ in at most `2 + 2 × 2 = 6` places. The code's minimum distance is seven. Both proposals must describe the same stripe.

[`bounded_distance_mds_unique`](TowerLchShardEc/ShardEcMds.lean) proves this argument for general parameters. It is one of **38 theorems** in `TowerLchShardEc`. The [six scrub theorems](../subblock_witness_bounds/README.md) bring the total to **44**.

[Build](#how-do-i-check-the-proofs) · [Proof map](#where-is-each-proof) · [Trace repair](#what-does-the-trace-repair-bound-mean) · [Contributing](CONTRIBUTING.md) · [Mathematical guide](../../math_details.md)

## How do I check the proofs?

Use Lean 4 with [the pinned toolchain](lean-toolchain) and the Mathlib revision in [lakefile.toml](lakefile.toml). With Elan, Lake and Python 3 on your path, run the following from the Cheetah repository root. The first build downloads dependencies.

```bash
cd proofs/tower_lch_shard_ec
python3 -B scripts/check-lean-sources.py
lake exe cache get
lake build
```

[Challenge.lean](Challenge.lean) states the problems. Each of its 38 theorem statements ends in `by sorry`, so warnings from **that file** are expected. [Solution.lean](Solution.lean) imports the [completed proofs](TowerLchShardEc.lean) in a separate environment.

The default build runs [AxiomAudit.lean](AxiomAudit.lean). It checks that theorem types and definition bodies agree between the two environments, that names match [comparator.json](comparator.json) and [formalization.yaml](formalization.yaml), and that the three existence results have the expected structure.

It inspects project proof bodies and rejects `sorryAx`, `Lean.ofReduceBool` and `Lean.trustCompiler`. The allowed axiom dependencies are `propext`, `Quot.sound` and `Classical.choice`. The [contributor guide](CONTRIBUTING.md) covers the separate Comparator run with Lean, NanoDa and con-ron.

<details>
<summary>Why does the audit count more definitions than I see in the file?</summary>

[Defs.lean](TowerLchShardEc/Defs.lean) and `Challenge.lean` each spell out the following 12 definitions.

| Purpose | Names |
| --- | --- |
| Subspaces and polynomials | `subspaceSpan`, `subspacePoly`, `subspaceEvalConst`, `subspaceDerivConst`, `novelBasisPoly` |
| Field bases | `IsCantorChain`, `phiLCH16Basis`, `phiLCH32Basis`, `W24Set` |
| Parity checks | `IsMDSParityCheck`, `systematicParityCheck`, `combineVec` |

The pinned Lean compiler also emits eight auxiliary definitions for recursion and pattern matching. The audit compares all 20. Its count of proof bodies likewise includes helper lemmas. The 38 entries in `theorem_names` identify the results listed below.

</details>

## Where is each proof?

All names below belong to the `TowerLchShardEc` namespace. The in-source assumptions are part of each result. These theorems establish algebraic properties of the models. The [wire tests](../../tests/wire_vectors.json) and [SIMD checks](../../simd_details.md) cover implementation behavior separately.

### How do the fields and transforms work?

[SubspaceCantor.lean](TowerLchShardEc/SubspaceCantor.lean) proves the ingredients of the [additive FFT](../../docs/math/02-additive-fft-lch-basis.md).

| Theorem | What to look for |
| --- | --- |
| `subspacePoly_monic_additive_and_deriv` | Degree 2ʲ, additivity and a constant derivative |
| `subspacePoly_ker_and_prod` | The roots are the subspace, with a factor for each point |
| `cantorChain_unit_normalized_and_independent` | Independence and unit normalization for a Cantor chain |
| `novelBasisPoly_degree_and_monic` | The index gives the degree, with monicity under unit normalization |
| `subspace_stage_collapse_finrank_bound` | Dimension limit on subfield values and the condition for an affine shift |

[TowerPhiLch.lean](TowerLchShardEc/TowerPhiLch.lean) explains why the [two-byte](../../docs/math/04-tower-lch-philch16.md) and [four-byte](../../docs/math/05-tower-lch-philch32.md) transforms can use smaller weights.

| Theorem | What to look for |
| --- | --- |
| `artinSchreier_irreducible_and_frobenius` | Trace one gives an irreducible quadratic and u²⁵⁶ = u + 1 |
| `phiLCH16_seam_and_subfield_collapse` | Composition across the first eight directions and the exact byte-field condition |
| `phiLCH32_quartic_frobenius_and_W24_maps` | Frobenius maps and the 24-dimensional evaluation space |
| `phiLCH32_seam_and_double_subfield_collapse` | When 8-bit or 16-bit weights suffice, including adjacent levels at both field boundaries |
| `canonical_0x11D_0x20_0x2000_tower_frobenius` | The trace and Frobenius formulas for Cheetah's specific polynomial and extension constants |

[LchButterfliesAlg5.lean](TowerLchShardEc/LchButterfliesAlg5.lean) connects local transform identities to [block decoding](../../docs/math/03b-lch-decoding-proofs.md).

| Theorem | What to look for |
| --- | --- |
| `lch_butterflies_f4_radix4_and_deferred_shear` | Inverse butterfly, deferred linear updates and paired levels over the four-element field |
| `novelBasis_zeroMul_formal_derivative` | The formal derivative in the normalized polynomial basis uses addition alone |
| `lch_block_sum_and_zero_padding_alg5_recovery` | Summing block interpolants extracts the top group of coefficients and supports high-rate erasure recovery |

### Which data can be recovered?

[CauchySchechter.lean](TowerLchShardEc/CauchySchechter.lean) covers [matrix recovery and parity updates](../../docs/math/01b-cauchy-and-tower-proofs.md).

| Theorem | What to look for |
| --- | --- |
| `schechter_normalizedCauchy_inv_and_merged_repair` | Inverse of a scaled Cauchy submatrix and equivalence of merged and two-step recovery |
| `normalizedCauchy_row0_col0_mds_and_dual_weights` | All-one first row and column, invertible minors and dual weights |
| `shortened_punctured_mds_and_schur_rmw` | MDS preservation, uniqueness of the residual solve and exact sparse delta updates |

[ShardEcMds.lean](TowerLchShardEc/ShardEcMds.lean) establishes the [distance and syndrome identities](../../docs/math/06-shard-ec-syndromes.md).

| Theorem | What to look for |
| --- | --- |
| `mdsParityCheck_minWeight_iff` | Equivalence of independent check columns and the weight bound, including attainment when R < N |
| `bounded_distance_mds_unique` | At most one answer within 2e + s ≤ R |
| `multiLane_zero_silent_miscorrection` | Equality across symbol positions under the stated support and check conditions |
| `syndrome_only_equivalence` | Applying the parity part of the check matrix to the raw differences gives the full syndrome |
| `grs_dual_orthogonality_and_mds` | Dual checks annihilate generalized Reed–Solomon words and have the required rank |

[TowerToomTransposed.lean](TowerLchShardEc/TowerToomTransposed.lean) proves arithmetic and [interpolation identities](../../docs/math/05b-philch32-transposed-cauchy-proof.md).

| Theorem | What to look for |
| --- | --- |
| `pascal_shift_0x11D_0x11B_and_toom25_gf32` | Involutive polynomial shift between byte representations and uniqueness of a product from seven values |
| `transposed_cauchy_recovery_and_char2_sq_norm` | Transposed recovery and the squared expression for its derivative normalization |
| `coupled_projection_check_overlap_ceiling` | How the intersection of two check spaces limits new information |
| `binary_subspace_group_loss_rank_reduction` | Translation invariance and the resulting reduction for grouped losses |

### How does the solver check its answer?

[SolversZeroTail.lean](TowerLchShardEc/SolversZeroTail.lean) proves the main [location and consistency checks](../../docs/math/07-shard-ec-solvers-and-repair.md).

| Theorem | What to look for |
| --- | --- |
| `scaled_cauchy_single_error_moebius_inversion` | The ratio of two scaled differences identifies a single data error |
| `shifted_forney_modified_syndrome_identity` | Multiplying the syndrome and shifting removes the known erasures |
| `shifted_forney_key_equation_and_forward_locator` | The key equation and padded reversal also work for label zero |
| `degreeGradedBasis_top_coeffs_zero_iff` | Vanishing high coefficients are equivalent to a degree bound |
| `highRate_zero_tail_degree_iff` | The high-rate degree bound holds exactly when the proposed positions can explain the clean parity rows |

[HankelFallbackRoots.lean](TowerLchShardEc/HankelFallbackRoots.lean) covers the [shortcuts and fallback arguments](../../docs/math/07b-shard-ec-solvers-and-roots-proofs.md).

| Theorem | What to look for |
| --- | --- |
| `narrow_prefix_annihilated_moments_and_hankel` | Prefix moments, erasure removal and uniqueness of a monic recurrence under rank conditions |
| `multiLane_adversarial_fallback_step_and_prefix_retention` | Progress with an exact single-column decoder and preservation of already verified positions |
| `char2_frobenius_newton_and_subfield_gcd_split` | Reciprocal doubling, subfield factors and splitting roots with the trace pairing |

[Witnesses.lean](TowerLchShardEc/Witnesses.lean) checks that the hypotheses can actually hold together.

| Theorem | Example |
| --- | --- |
| `nonvacuous_tower_phiLCH16_and_phiLCH32` | A field tower over `GaloisField 2 8` realizing both transform bases |
| `nonvacuous_shard_ec_moebius_and_zero_tail_gf256` | A `12+4` code exercising a zero label, the single-error ratio and high-rate recovery |

### What does the trace repair bound mean?

[TraceRepair.lean](TowerLchShardEc/TraceRepair.lean) studies the information helpers would have to send for a repair. This is a mathematical model. The [public API](../../include/cheetah.h) takes shard buffers and has no trace-download operation.

Here `GF(16)` means **16 elements**, or four bits. It differs from the 16-bit symbol field `GF(2¹⁶)` used by `PHILCH16`.

| Theorem | What to look for |
| --- | --- |
| `gf16_closed_form_trace_repair_quotient` | A polynomial isolates one erased symbol. The recovery identity applies when 16 times the number of erasures is at most R. |
| `trace_repair_redundant_bit_finrank_bound` | Vanishing values and derivatives give linear constraints on the helper transmissions. The statement includes arithmetic for 960-bit and 472-bit bounds. |
| `nonvacuous_gf256_trace_repair_192_64_h4_cut` | A 96-dimensional polynomial space over the binary field realizes the 960-bit upper bound for every four-erasure set in a `192+64` model. |

For the last example, 252 surviving helpers times four bits gives 1,008 bits per symbol position. The model supplies at least `96 − (4 + 8) × 4 = 48` independent constraints. That leaves at most 960 independent bits, equivalent in size to 120 bytes. This dimension bound alone gives no throughput or network measurement.
