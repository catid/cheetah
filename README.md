# TowerLchShardEc — Formal Verification of Subfield-Collapsed Artin–Schreier Tower LCH Transforms & Shard-Level Reed–Solomon Error Correction

Lean `v4.35.0-rc2` + Mathlib formalization of **Subfield-Collapsed Artin–Schreier Tower Lin–Chung–Han (LCH) Transforms (`PhiLCH16`, `PhiLCH32`), Schechter–Cauchy & Zero-Virtual-Padding Alg 5 Erasure Coding, Transposed Spectral Cauchy & Coupled Group-Loss Rank, and Shard-Level Reed–Solomon Error/Erasure Decoding** adapted from [Cheetah-RS](https://github.com/catid/cheetah) (stable `main` commit [`e70bb5d5b989eddc2833a723b8f2aa3ac6fef21c`](https://github.com/catid/cheetah/tree/e70bb5d5b989eddc2833a723b8f2aa3ac6fef21c)), prepared for submission to the [Palomar Registry](https://palomar-registry.org/) via <https://submit.palomar-registry.org/>.

**Primary Source:** `https://github.com/catid/cheetah` at commit `e70bb5d5b989eddc2833a723b8f2aa3ac6fef21c` — `math.md`, `math_details.md`, `docs/math/01-reed-solomon-and-towers.md`, `docs/math/01b-cauchy-and-tower-proofs.md`, `docs/math/02-additive-fft-lch-basis.md`, `docs/math/03-lch-layouts-and-quotient.md`, `docs/math/03b-lch-decoding-proofs.md`, `docs/math/04-tower-lch-philch16.md`, `docs/math/05-tower-lch-philch32.md`, `docs/math/05b-philch32-transposed-cauchy-proof.md`, `docs/math/06-shard-ec-syndromes.md`, `docs/math/07-shard-ec-solvers-and-repair.md`, `docs/math/07b-shard-ec-solvers-and-roots-proofs.md`, and `docs/math/08-references.md`.

All `12` core definitions carry complete bodies (`0` definition `sorry`s), and all `35` advertised theorems in `Challenge.lean` (`comparator.json`) have complete symbolic proofs in `Solution.lean` (`TowerLchShardEc/*`) using only the standard Lean axioms (`propext`, `Quot.sound`, `Classical.choice`), with `sorry` confined strictly to the `35` theorem stubs in `Challenge.lean` (`972` physical lines, `76,555 B` / `74.76 KiB`) and zero `native_decide`. No runtime or operation-count cost model is formalized: Lean proves algebraic coefficient identities, reciprocal precision doubling, and equality of sparse parity updates with full recomputation, while any associated asymptotic runtime discussion (such as $`O(k)`$ squaring or linear-time parity updates) is informal.

## Mathematical Scope (`35` Theorems Across Parts I–VI)

- **Part I — Subspace Vanishing Polynomials, Cantor Chains & LCH Novel Basis (`TowerLchShardEc/SubspaceCantor.lean`, `5` theorems):**
  - Monicity, exact degree $`2^j`$, $`\mathbb{F}_2`$-additivity, constant formal derivative $`\kappa_j`$, kernel $`V_j`$, and linear-factor product $`\prod_{z \in V_j}(X - z)`$ of `subspacePoly` (`subspacePoly_monic_additive_and_deriv`, `subspacePoly_ker_and_prod`).
  - $`\mathbb{F}_2`$-linear independence and unit normalization ($`\rho_j = \kappa_j = 1`$, $`s_j'(X) = 1`$) of $`m`$-step Artin–Schreier Cantor chains (`cantorChain_unit_normalized_and_independent`).
  - Exact binary degree $`k`$ of `novelBasisPoly` when active bit stages satisfy $`\rho_j \ne 0`$ (under Lean's $`0^{-1} = 0`$, an active stage with $`\rho_j = 0`$ yields the zero polynomial), together with monicity when active bit stages satisfy $`\rho_j = 1`$ (`novelBasisPoly_degree_and_monic`).
  - Under unshifted stage collapse $`s_j(V_n) \subseteq K_{\mathrm{sub}}`$, both the rank–nullity optimality bound $`n - j \le \dim_{\mathbb{F}_2} K_{\mathrm{sub}}`$ and the conditional affine-shift collapse equivalence $`s_j(\gamma + V_n) \subseteq K_{\mathrm{sub}} \iff s_j(\gamma) \in K_{\mathrm{sub}}`$ (`subspace_stage_collapse_finrank_bound`).
- **Part II — Artin–Schreier Tower ($`\mathbb{F}_{2^8} \to \mathbb{F}_{2^{16}} \to \mathbb{F}_{2^{32}}`$), `PhiLCH16` & `PhiLCH32` (`TowerLchShardEc/TowerPhiLch.lean`, `5` theorems):**
  - Quadratic Artin–Schreier irreducibility of $`X^2 + X + \alpha`$ over $`\lvert F_8 \rvert = 256`$ under $`\mathrm{Tr}(\alpha) = 1`$ and 1-XOR $`256`$-power Frobenius $`u^{256} = u + 1`$ (`artinSchreier_irreducible_and_frobenius`).
  - `PhiLCH16` seam composition $`s_{8+r} = s_r \circ s_8`$ on the 16-dimensional tower basis in $`F_{16}`$, unit normalization $`\rho_j = \kappa_j = 1`$, universal adjacent $`\mathbb{F}_4`$ radix-4 pairing across the $`j = 7`$ seam, and exact stage-collapse equivalence $`s_j(V_n) \subseteq F_8 \iff n - j \le 8`$ (`phiLCH16_seam_and_subfield_collapse`).
  - Quartic Artin–Schreier Frobenius ($`v^{256} = v + \delta(\beta)`$ for $`\delta(\beta) \in \{u, u + 1\}`$, $`v^{65536} = v + 1`$), canonical `0x11D` / $`\alpha = \mathtt{0x20}`$ / $`\beta = \mathtt{0x2000}`$ trace and half-trace $`\delta(\mathtt{0x2000}) = u + 1`$ ($`v^{256} = v + u + 1`$), 24-element independence, exact characterization $`W_{24} = s_{16}^{-1}(F_8)`$ ($`s_8(W_{24}) \subseteq F_{16}`$, $`s_{16}(W_{24}) \subseteq F_8`$, $`s_{16}(u v) = u \notin F_8`$), and `PhiLCH32` double subfield collapse on $`W_{24} \subset F_{32}`$ into $`F_8`$ ($`n - j \le 8`$) and $`F_{16}`$ ($`n - j \le 16`$) across all 24 stages (`phiLCH32_quartic_frobenius_and_W24_maps`, `phiLCH32_seam_and_double_subfield_collapse`, `canonical_0x11D_0x20_0x2000_tower_frobenius`).
- **Part III — Shard-Level Error/Erasure MDS Guarantees, GRS Duals & Syndrome-Only Equivalence (`TowerLchShardEc/ShardEcMds.lean`, `5` theorems):**
  - Equivalence of $`R \times R`$ minor invertibility with $`R \le N`$ and minimum nonzero codeword weight $`\ge R + 1`$, plus conditional exact attainment of minimum weight $`R + 1`$ whenever $`R \lt N`$ (`mdsParityCheck_minWeight_iff`).
  - Bounded-distance MDS uniqueness ($`2 \lvert E \rvert + \lvert I_{\mathrm{er}} \rvert \le R`$) and multi-lane cross-lane zero-silent-miscorrection (`bounded_distance_mds_unique`, `multiLane_zero_silent_miscorrection`).
  - Systematic syndrome-only equivalence $`\mathrm{Syn} = E_P - G E_D`$ and $`H_P\,\mathrm{Syn} = H\,E_{\mathrm{comb}}`$ (`syndrome_only_equivalence`), plus affine generalized Reed–Solomon dual parity-check orthogonality and MDS invertibility (`grs_dual_orthogonality_and_mds`).
- **Part IV — Scaled-Cauchy Möbius Inversion, Unified Shifted Forney & High-Rate Zero-Tail (`TowerLchShardEc/SolversZeroTail.lean`, `5` theorems):**
  - Characteristic-2 single-error Möbius ratio inversion $`x_{j^*} = (y_0 + \rho y_1) / (1 + \rho)`$, with uniqueness across all data columns under injective $`x`$ (`scaled_cauchy_single_error_moebius_inversion`).
  - Unified shifted Forney modified-syndrome erasure annihilation, upper degree bounds $`\deg \sigma \le \lvert E \rvert`$ and $`\deg \Omega \lt \lvert E \rvert`$ ($`\le \lvert E \rvert - 1`$ for $`\lvert E \rvert \gt 0`$), key equation $`\sigma(z)\,\tilde{S}(z) \equiv \Omega(z) \pmod{z^{R - \lvert I_{\mathrm{er}} \rvert}}`$, and exact $`\lvert E \rvert`$-padded reversal $`\sum_{k=0}^{\lvert E \rvert} \sigma_{\lvert E \rvert - k} X^k = \prod_{i \in E}(X - \xi_i)`$ (admitting multiple zero evaluation points, zero weighted amplitudes, and error/erasure overlap, so exact degree $`\lvert E \rvert - 1`$ and minimal LFSR length $`\lvert E \rvert`$ are not claimed unconditionally; `shifted_forney_modified_syndrome_identity`, `shifted_forney_key_equation_and_forward_locator`).
  - Top-coefficient vanishing equivalence ($`m \le k \lt T`$) for any degree-graded basis $`\deg B_k = k`$ with threshold $`m \le T`$, and the Unified High-Rate Zero-Tail Degree Theorem $`\deg z \lt u + (\lvert B_0 \rvert - R)`$ where $`u = \lvert U_D \rvert + \lvert U_P \rvert`$ and $`R = \lvert I_{\mathrm{par}} \rvert`$ (`degreeGradedBasis_top_coeffs_zero_iff`, `highRate_zero_tail_degree_iff`).
- **Part V — Purely Symbolic Non-Vacuity Witnesses over `GaloisField 2 8` (`TowerLchShardEc/Witnesses.lean`, `2` theorems):**
  - Symbolic existence witness for the full $`F_8 \to F_{16} \to F_{32}`$ Artin–Schreier tower, `PhiLCH16`, and `PhiLCH32` (`nonvacuous_tower_phiLCH16_and_phiLCH32`).
  - Symbolic existence witness for a coupled systematic `12 + 4` ($`N = 16, K = 12, R = 4`$) affine GRS / LCH code on $`V_4 \subset \mathrm{GF}(256)`$ simultaneously exercising shifted Forney at $`2e + s = 4`$ with $`y_0 = 0`$, single-error Möbius ratio inversion, and High-Rate Zero-Tail polynomial recovery (`nonvacuous_shard_ec_moebius_and_zero_tail_gf256`).
- **Part VI — Schechter–Cauchy Repair, LCH Butterflies & Alg 5, Toom-2.5, Transposed Cauchy & Adaptive Solvers (`13` theorems across `4` modules):**
  - *Cauchy, Shortened/Punctured MDS & Delta-RMW (`TowerLchShardEc/CauchySchechter.lean`, `3` theorems):* Closed-form Schechter normalized-Cauchy submatrix inverse $`\mathrm{Inv}_{v,u} = \frac{\alpha_v \beta_u}{y_{j_v} - x_{r_u}}`$, merged single-pass repair coefficients $`\frac{\alpha_v \gamma_s}{y_s - y_{j_v}}`$, and exact `stack_syn` two-stage Schur equivalence (`schechter_normalizedCauchy_inv_and_merged_repair`); Row-0/Col-0 all-ones borders, arbitrary minor invertibility, systematic MDS parity check $`[-C' \mid I_R]`$, and closed-form GRS dual weights (`normalizedCauchy_row0_col0_mds_and_dual_weights`); and systematic MDS square-minor equivalence, shortened/punctured MDS preservation, Schur erasure uniqueness, and algebraic equality of sparse delta-RMW parity updates with full recomputation (any associated linear-time runtime analysis is informal; `shortened_punctured_mds_and_schur_rmw`).
  - *LCH Butterflies, Novel-Basis Derivative & Alg 5 (`TowerLchShardEc/LchButterfliesAlg5.lean`, `3` theorems):* Radix-2 forward/inverse butterfly inverse pair ($`B^{-1}(w) B(w) = B(w) B^{-1}(w) = I_2`$, not an involution since e.g. $`B(1)^2 \ne I_2`$), involutive shear matrices ($`U(h)^2 = I_2`$ and Depth-1 $`\mathbb{F}_4`$ shear $`S(\mu_0)^2 = I_4`$), deferred-shear factorization $`B^{-1}(w + h) = U(h) B^{-1}(w)`$, hypercube stage-shear commutation, and Depth-1 $`\mathbb{F}_4`$ quarter-coset evaluation (`lch_butterflies_f4_radix4_and_deferred_shear`); algebraic formal-derivative coefficient identity in the LCH novel basis (`novelBasis_zeroMul_formal_derivative`); and unrestricted coset constancy of `novelBasisPoly v (q * 2^t)` (also covering zero polynomials when an active stage has $`\rho_j = 0`$ under Lean's $`0^{-1} = 0`$), coset block-sum top-coefficient isolation, plus unified zero-virtual-padding HighRate Alg 5 bulk and Block-0 erasure recovery (`lch_block_sum_and_zero_padding_alg5_recovery`).
  - *Pascal Conjugation, 7-Point Toom-2.5, Transposed Cauchy & Coupled Group-Loss Rank (`TowerLchShardEc/TowerToomTransposed.lean`, `4` theorems):* Involutive Pascal shift $`p(X) \mapsto p(X + 1)`$ swapping `0x11D` and `0x11B` modular products and 7-point Toom-2.5 over $`\mathbb{F}_{2^{32}}`$ (5 constant multiplications for forward evaluation of one operand, 7 pointwise base-field products uniquely determining the degree-$`\le 6`$ product; total multiplication cost across evaluation, interpolation, and reconstruction is not formalized; `pascal_shift_0x11D_0x11B_and_toom25_gf32`); transposed spectral Cauchy $`U^\top`$ uniform weighted target recovery determining $`\mathrm{tf}(i) \cdot E(i)`$ without dividing by $`C_{\mathrm{comp}}(x_i)`$ (recovering the underlying target $`E(i)`$ requires $`\mathrm{tf}(i) \ne 0`$) and 1-column squaring derivative normalization $`((U^\top \eta^{(0)})_i)^2 = P'(x_i) / D(x_i)`$ (`transposed_cauchy_recovery_and_char2_sq_norm`); coupled-projection check-overlap dimension ceiling (`coupled_projection_check_overlap_ceiling`); and binary additive-subspace group-loss rank reduction via unipotent $`(I + \tau_g)^2 = 0`$ fixed-point equivalence and coset power-sum collapse (`binary_subspace_group_loss_rank_reduction`).
  - *Narrow-Prefix Stacked Hankel, Multi-Lane Fallback & Deterministic Root Splitting (`TowerLchShardEc/HankelFallbackRoots.lean`, `3` theorems):* Cauchy-to-Vandermonde prefix moment extraction, known-data-erasure convolution annihilation, and stacked multi-column Vandermonde–Hankel degree-minimality and monic locator uniqueness (`narrow_prefix_annihilated_moments_and_hankel`); multi-lane adversarial fallback single-lane support discovery (on any lane where a candidate procedure matching the syndrome whenever a solution exists on $`\mathrm{proposed\_support} \cup \mathrm{known\_erasures}`$ still fails residual verification $`H v_{\mathrm{cand}} \ne \mathrm{Syn}_{\ell^*}`$, which implies that restricted syndrome system admits no solution) and monotonic verified-prefix retention (`multiLane_adversarial_fallback_step_and_prefix_retention`); and characteristic-2 Frobenius squaring coefficient identities and Newton reciprocal precision doubling (any associated $`O(k)`$ or 1-multiply runtime analysis is informal), $`\mathbb{F}_{2^{32}}/\mathbb{F}_{2^{16}}`$ Subfield-GCD root and Frobenius-conjugate isolation, and basis-escape binary trace root splitting in $`\le b`$ trials (`char2_frobenius_newton_and_subfield_gcd_split`).

## Repository Structure

- `Challenge.lean` — Small, self-contained trusted statement surface importing only `Mathlib.*` (`12` definitions, `35` advertised theorems, `0` definition holes, `972` physical lines).
- `Solution.lean` — Exports every advertised declaration in `Challenge.lean` (`comparator.json`) via `TowerLchShardEc`.
- `TowerLchShardEc/Defs.lean` — Public definitions shared across `TowerLchShardEc` (`subspaceSpan`, `subspacePoly`, `subspaceEvalConst`, `subspaceDerivConst`, `novelBasisPoly`, `IsCantorChain`, `phiLCH16Basis`, `phiLCH32Basis`, `W24Set`, `IsMDSParityCheck`, `systematicParityCheck`, `combineVec`).
- `TowerLchShardEc/SubspaceCantor.lean` — Proofs of Part I (`5` theorems).
- `TowerLchShardEc/TowerPhiLch.lean` — Proofs of Part II (`5` theorems).
- `TowerLchShardEc/ShardEcMds.lean` — Proofs of Part III (`5` theorems).
- `TowerLchShardEc/SolversZeroTail.lean` — Proofs of Part IV (`5` theorems).
- `TowerLchShardEc/Witnesses.lean` — Proofs of Part V (`2` symbolic non-vacuity theorems).
- `TowerLchShardEc/CauchySchechter.lean` — Proofs of Part VI.A (`3` theorems).
- `TowerLchShardEc/LchButterfliesAlg5.lean` — Proofs of Part VI.B (`3` theorems).
- `TowerLchShardEc/TowerToomTransposed.lean` — Proofs of Part VI.C (`4` theorems).
- `TowerLchShardEc/HankelFallbackRoots.lean` — Proofs of Part VI.D (`3` theorems).
- `comparator.json` — Declaration manifest (`35` theorems) verified across Lean's default kernel, `nanoda`, and `con-ron` by `lake comparator`.
- `formalization.yaml` — `v0.4` formalization metadata, provenance, and 35-theorem alignment table.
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
