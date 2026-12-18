# TowerLchShardEc — Formal Verification of Subfield-Collapsed Artin–Schreier Tower LCH Transforms & Shard-Level Reed–Solomon Error Correction

Lean `v4.35.0-rc2` + Mathlib formalization of **Subfield-Collapsed Artin–Schreier Tower Lin–Chung–Han (LCH) Transforms (`PhiLCH16`, `PhiLCH32`) and Shard-Level Reed–Solomon Error/Erasure Decoding** adapted from [Cheetah-RS](https://github.com/catid/cheetah), prepared for submission to the [Palomar Registry](https://palomar-registry.org/) via [https://submit.palomar-registry.org/](https://submit.palomar-registry.org/).

All `12` core definitions carry complete bodies (`0` definition `sorry`s), and all `22` advertised theorems in `Challenge.lean` (`comparator.json`) have complete symbolic proofs in `Solution.lean` (`TowerLchShardEc/*`) using only the standard Lean axioms (`propext`, `Quot.sound`, `Classical.choice`), with `sorry` confined strictly to the `22` theorem stubs in `Challenge.lean` and zero `native_decide`.

## Mathematical Scope

- **Part I — Subspace Vanishing Polynomials, Cantor Chains & LCH Novel Basis (`TowerLchShardEc/SubspaceCantor.lean`):**
  - Monicity, exact degree `2 ^ j`, `𝔽₂`-additivity, constant formal derivative `κ_j`, kernel `V_j`, and linear-factor product `∏_{z ∈ V_j} (X - z)` of `subspacePoly` (`subspacePoly_monic_additive_and_deriv`, `subspacePoly_ker_and_prod`).
  - `𝔽₂`-linear independence and unit normalization (`ρ_j = κ_j = 1`, `s_j'(X) = 1`) of `m`-step Artin–Schreier Cantor chains (`cantorChain_unit_normalized_and_independent`).
  - Exact binary degree `k` of `novelBasisPoly` when all active bit stages have nonzero evaluation constants (`ρ_j ≠ 0` whenever `k.testBit j = true`), together with monicity when active bit stages satisfy `ρ_j = 1` (`novelBasisPoly_degree_and_monic`).
  - Under unshifted stage collapse `s_j(V_n) ⊆ K_sub`, both the rank–nullity optimality bound `n - j ≤ dim_{𝔽₂} K_sub` and the conditional affine-shift collapse equivalence `s_j(γ + V_n) ⊆ K_sub ↔ s_j(γ) ∈ K_sub` (`subspace_stage_collapse_finrank_bound`).
- **Part II — Artin–Schreier Tower (`GF(2^8) → GF(2^16) → GF(2^32)`), `PhiLCH16` & `PhiLCH32` (`TowerLchShardEc/TowerPhiLch.lean`):**
  - Quadratic Artin–Schreier irreducibility of `X^2 + X + α` over `|F_8| = 256` under `Tr(α) = 1` and 1-XOR `256`-power Frobenius `u^256 = u + 1` (`artinSchreier_irreducible_and_frobenius`).
  - `PhiLCH16` seam composition `s_{8+r} = s_r ∘ s_8` on the 16-dimensional tower basis in `F_16`, unit normalization `ρ_j = κ_j = 1`, universal adjacent `GF(4)` radix-4 pairing across the `j = 7` seam, and exact stage-collapse equivalence `s_j(V_n) ⊆ F_8 ↔ n - j ≤ 8` (`phiLCH16_seam_and_subfield_collapse`).
  - Quartic Artin–Schreier Frobenius (`v^256 = v + δ(β)` for `δ(β) ∈ {u, u + 1}`, `v^65536 = v + 1`), canonical `0x11D` / `α = 0x20` / `β = 0x2000` trace and half-trace `δ(0x2000) = u + 1` (`v^256 = v + u + 1`), 24-element independence, exact characterization `W_24 = s_{16}^{-1}(F_8)` (`s_8(W_24) ⊆ F_16`, `s_{16}(W_24) ⊆ F_8`, `s_{16}(u v) = u ∉ F_8`), and `PhiLCH32` double subfield collapse on `W_24 ⊂ F_32` into `F_8` (`n - j ≤ 8`) and `F_16` (`n - j ≤ 16`) across all 24 stages (`phiLCH32_quartic_frobenius_and_W24_maps`, `phiLCH32_seam_and_double_subfield_collapse`, `canonical_0x11D_0x20_0x2000_tower_frobenius`).
- **Part III — Shard-Level Error/Erasure MDS Guarantees, GRS Duals & Syndrome-Only Equivalence (`TowerLchShardEc/ShardEcMds.lean`):**
  - Equivalence of `R × R` minor invertibility with `R ≤ N` and minimum nonzero codeword weight `≥ R + 1`, plus conditional exact attainment of minimum weight `R + 1` whenever `R < N` (`mdsParityCheck_minWeight_iff`).
  - Bounded-distance MDS uniqueness (`2 |E| + |I_er| ≤ R`) and multi-lane cross-lane zero-silent-miscorrection theorem (`bounded_distance_mds_unique`, `multiLane_zero_silent_miscorrection`).
  - Systematic syndrome-only equivalence `Syn = E_P - G E_D` and `H_P · Syn = H · E_comb` (`syndrome_only_equivalence`) and affine generalized Reed–Solomon dual parity-check orthogonality and MDS invertibility (`grs_dual_orthogonality_and_mds`).
- **Part IV — Scaled-Cauchy Möbius Inversion, Unified Shifted Forney & High-Rate Zero-Tail (`TowerLchShardEc/SolversZeroTail.lean`):**
  - Characteristic-2 `O(1)` single-error Möbius ratio inversion `x_{j^*} = (y_0 + ρ y_1) / (1 + ρ)`, with uniqueness across all data columns under `Function.Injective x` (`scaled_cauchy_single_error_moebius_inversion`).
  - Unified shifted Forney modified-syndrome erasure annihilation, key equation `σ(z) S̃(z) ≡ Ω(z) (mod z^{R - |I_er|})`, and `|E|`-padded reversal identity `∑_{k=0}^{|E|} σ_{|E| - k} X^k = ∏_{i ∈ E} (X - ξ_i)` uniformly handling zero evaluation points `0 ∈ ξ(I_er ∪ E)` (`shifted_forney_modified_syndrome_identity`, `shifted_forney_key_equation_and_forward_locator`).
  - Top-coefficient vanishing equivalence (`m ≤ k < T`) for any degree-graded basis `deg (B k) = k` with threshold `m ≤ T` (applicable to LCH `novelBasisPoly` via `novelBasisPoly_degree_and_monic`), and the Unified High-Rate Zero-Tail Degree Theorem `deg z < u + (|B_0| - R)` where `u = |U_D| + |U_P|` and `R = |I_par|` (`degreeGradedBasis_top_coeffs_zero_iff`, `highRate_zero_tail_degree_iff`).
- **Part V — Purely Symbolic Non-Vacuity Witnesses over `GaloisField 2 8` (`TowerLchShardEc/Witnesses.lean`):**
  - Symbolic existence witness for the full `F_8 → F_16 → F_32` Artin–Schreier tower, `PhiLCH16`, and `PhiLCH32` (`nonvacuous_tower_phiLCH16_and_phiLCH32`).
  - Symbolic existence witness for a coupled systematic `12 + 4` (`N = 16, K = 12, R = 4`) affine GRS / LCH code on `V_4 ⊂ GF(256)` simultaneously exercising shifted Forney at `2e + s = 4` with `y_0 = 0`, single-error Möbius ratio inversion, and High-Rate Zero-Tail polynomial recovery (`nonvacuous_shard_ec_moebius_and_zero_tail_gf256`).

## Repository Structure

- `Challenge.lean` — Small, self-contained trusted statement surface importing only `Mathlib.*` (`12` definitions, `22` advertised theorems, `0` definition holes).
- `Solution.lean` — Exports every advertised declaration in `Challenge.lean` (`comparator.json`) via `TowerLchShardEc`.
- `TowerLchShardEc/Defs.lean` — Public definitions shared across `TowerLchShardEc` (`subspaceSpan`, `subspacePoly`, `subspaceEvalConst`, `subspaceDerivConst`, `novelBasisPoly`, `IsCantorChain`, `phiLCH16Basis`, `phiLCH32Basis`, `W24Set`, `IsMDSParityCheck`, `systematicParityCheck`, `combineVec`).
- `TowerLchShardEc/SubspaceCantor.lean` — Proofs of Part I (`5` theorems).
- `TowerLchShardEc/TowerPhiLch.lean` — Proofs of Part II (`5` theorems).
- `TowerLchShardEc/ShardEcMds.lean` — Proofs of Part III (`5` theorems).
- `TowerLchShardEc/SolversZeroTail.lean` — Proofs of Part IV (`5` theorems).
- `TowerLchShardEc/Witnesses.lean` — Proofs of Part V (`2` symbolic non-vacuity theorems).
- `comparator.json` — Declaration manifest verified across Lean's default kernel, `nanoda`, and `con-ron` by `lake comparator`.
- `formalization.yaml` — `v0.4` formalization metadata, provenance, and 22-theorem alignment table.
- `docbuild/` — Nested `doc-gen4` API documentation build configuration.

## Local Verification

```bash
ulimit -n 65536
export PATH="$HOME/.elan/bin:$PATH"
python3 -B scripts/check-lean-sources.py
ruby scripts/validate-formalization.rb formalization.yaml
ruby test/validate_formalization_test.rb
lake exe cache get
lake build
(cd docbuild && lake build TowerLchShardEc:docs)
./scripts/verify-comparator.sh
```

## Module system and file sizes

Every regular `.lean` source file in the submitted repository must use Lean's
module system and contain at most **10,000 physical lines**. This includes
Challenge, Solution, unused source files, generated certificates, contained
projects, and local path dependencies. Ordinary comments may precede the
`module` header; module documentation belongs after it. Blank and comment lines
count. LF and CRLF each delimit one line; an unterminated final line counts,
and a final newline does not add an empty line.

Lake configuration files named `lakefile.lean` are exempt from the module
header requirement, but still have the 10,000-line cap. Files below `.git` or
`.lake` are excluded; submitted `.lean` symbolic links are rejected so a link
cannot hide an oversized source file. Separately declared
substantive source repositories for thin wrappers receive the same checks.
External pinned Git dependencies are outside this per-file limit; Lean still
checks their compatibility with the module system. The existing Challenge
limits of **1,000 lines and 100 KiB** also apply.

Porting requires more than adding `module`: make the declarations needed by
other modules public, use `public import` where the public interface needs an
import, and expose definitions whose bodies clients need. See
[Lean's modules and visibility reference](https://lean-lang.org/doc/reference/latest/Source-Files-and-Modules/#modules-and-visibility).
Rebuild and rerun Comparator after porting. Split oversized files into smaller
modules or reduce generated certificates; do not hide them in excluded paths.
