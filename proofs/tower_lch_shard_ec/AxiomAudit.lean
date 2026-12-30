module

public meta import Lean
public import Solution

public meta section

/-!
# Compile-Time Axiom, Equivalence & Witness Structure Audit (`AxiomAudit.lean`)

Verifies at compile time across `Challenge`, `Solution`, `comparator.json`, `formalization.yaml`,
and all `TowerLchShardEc` modules:
1. `Challenge` (`<= 960` physical lines, well below Palomar's `1,000`-line hard cap, `<= 102,400` B)
   imports only `Init` / `Mathlib.*` and contains `0` definition `sorry`s, custom axioms, opaques,
   unsafe declarations, or compiler-trust reductions.
2. Exact synchronization across `Challenge`, `Solution`, `comparator.json`, and
   `formalization.yaml` (`38 / 38` advertised theorems + `12` public definitions `Meta.isDefEq` with
   identical universe parameters).
3. Transitive axioms `⊆ {propext, Quot.sound, Classical.choice}` and full `allowOpaque := true`
   proof-body scan across every project module (`0` `sorryAx`, `0` `Lean.ofReduceBool` /
   `Lean.trustCompiler`), including a synthetic negative self-test on `auditConstantClean`.
4. Concrete existential non-vacuity witnesses (`3 / 3`):
   `nonvacuous_tower_phiLCH16_and_phiLCH32`,
   `nonvacuous_shard_ec_moebius_and_zero_tail_gf256`, and
   `nonvacuous_gf256_trace_repair_192_64_h4_cut`.
-/

namespace TowerLchShardEc.AxiomAudit

open Lean Meta Elab Command

private def advertisedTheorems : List Name := [
  `TowerLchShardEc.subspacePoly_monic_additive_and_deriv,
  `TowerLchShardEc.subspacePoly_ker_and_prod,
  `TowerLchShardEc.cantorChain_unit_normalized_and_independent,
  `TowerLchShardEc.novelBasisPoly_degree_and_monic,
  `TowerLchShardEc.subspace_stage_collapse_finrank_bound,
  `TowerLchShardEc.artinSchreier_irreducible_and_frobenius,
  `TowerLchShardEc.phiLCH16_seam_and_subfield_collapse,
  `TowerLchShardEc.phiLCH32_quartic_frobenius_and_W24_maps,
  `TowerLchShardEc.phiLCH32_seam_and_double_subfield_collapse,
  `TowerLchShardEc.canonical_0x11D_0x20_0x2000_tower_frobenius,
  `TowerLchShardEc.mdsParityCheck_minWeight_iff,
  `TowerLchShardEc.bounded_distance_mds_unique,
  `TowerLchShardEc.multiLane_zero_silent_miscorrection,
  `TowerLchShardEc.syndrome_only_equivalence,
  `TowerLchShardEc.grs_dual_orthogonality_and_mds,
  `TowerLchShardEc.scaled_cauchy_single_error_moebius_inversion,
  `TowerLchShardEc.shifted_forney_modified_syndrome_identity,
  `TowerLchShardEc.shifted_forney_key_equation_and_forward_locator,
  `TowerLchShardEc.degreeGradedBasis_top_coeffs_zero_iff,
  `TowerLchShardEc.highRate_zero_tail_degree_iff,
  `TowerLchShardEc.nonvacuous_tower_phiLCH16_and_phiLCH32,
  `TowerLchShardEc.nonvacuous_shard_ec_moebius_and_zero_tail_gf256,
  `TowerLchShardEc.schechter_normalizedCauchy_inv_and_merged_repair,
  `TowerLchShardEc.normalizedCauchy_row0_col0_mds_and_dual_weights,
  `TowerLchShardEc.shortened_punctured_mds_and_schur_rmw,
  `TowerLchShardEc.lch_butterflies_f4_radix4_and_deferred_shear,
  `TowerLchShardEc.novelBasis_zeroMul_formal_derivative,
  `TowerLchShardEc.lch_block_sum_and_zero_padding_alg5_recovery,
  `TowerLchShardEc.pascal_shift_0x11D_0x11B_and_toom25_gf32,
  `TowerLchShardEc.transposed_cauchy_recovery_and_char2_sq_norm,
  `TowerLchShardEc.coupled_projection_check_overlap_ceiling,
  `TowerLchShardEc.binary_subspace_group_loss_rank_reduction,
  `TowerLchShardEc.narrow_prefix_annihilated_moments_and_hankel,
  `TowerLchShardEc.multiLane_adversarial_fallback_step_and_prefix_retention,
  `TowerLchShardEc.char2_frobenius_newton_and_subfield_gcd_split,
  `TowerLchShardEc.gf16_closed_form_trace_repair_quotient,
  `TowerLchShardEc.trace_repair_redundant_bit_finrank_bound,
  `TowerLchShardEc.nonvacuous_gf256_trace_repair_192_64_h4_cut
]

private def nonVacuityWitnesses : List (Name × List Name) := [
  (`TowerLchShardEc.nonvacuous_tower_phiLCH16_and_phiLCH32,
   [`GaloisField, `TowerLchShardEc.IsCantorChain, `TowerLchShardEc.phiLCH16Basis,
    `TowerLchShardEc.phiLCH32Basis]),
  (`TowerLchShardEc.nonvacuous_shard_ec_moebius_and_zero_tail_gf256,
   [`GaloisField, `TowerLchShardEc.subspaceSpan, `TowerLchShardEc.systematicParityCheck]),
  (`TowerLchShardEc.nonvacuous_gf256_trace_repair_192_64_h4_cut,
   [`Module.Basis, `Module.finrank, `Submodule.span, `Polynomial.derivative])
]

private def permittedAxioms : List Name := [
  ``propext,
  ``Quot.sound,
  ``Classical.choice
]

private def forbiddenRefs : List Name := [
  ``sorryAx,
  `Lean.ofReduceBool,
  `Lean.trustCompiler
]

private def isProjectModule (m : Name) : Bool :=
  let s := m.toString
  s == "TowerLchShardEc" || s.startsWith "TowerLchShardEc." ||
  s == "Solution" || s == "AxiomAudit"

private def isAllowedChallengeImport (m : Name) : Bool :=
  let s := m.toString
  s == "Init" || s.startsWith "Init." || s == "Mathlib" || s.startsWith "Mathlib."

private def hasExistentialWitness (e : Expr) : Bool :=
  match e.consumeMData with
  | .app (.app (.const ``Exists _) _) _ => true
  | .app (.app (.const ``And _) _) rhs =>
    match rhs.consumeMData with
    | .app (.app (.const ``Exists _) _) _ => true
    | _ => false
  | _ => false

private def countPhysicalLines (s : String) : Nat :=
  let nl := s.foldl (fun acc c => if c == '\n' then acc + 1 else acc) 0
  if !s.isEmpty && !s.endsWith "\n" then nl + 1 else nl

private def extractYamlAlignmentTheorems (yamlText : String) : List Name :=
  yamlText.splitOn "\n" |>.filterMap fun line =>
    match line.splitOn "lean: \"" with
    | [_, rest] =>
      match rest.splitOn "\"" with
      | nameStr :: _ => some nameStr.toName
      | [] => none
    | _ => none

private def auditConstantClean (modName : Name) (ci : ConstantInfo) : CommandElabM Bool := do
  match ci with
  | .axiomInfo _ =>
    throwError "AxiomAudit: forbidden custom axiom '{ci.name}' in '{modName}'"
  | .opaqueInfo _ =>
    throwError "AxiomAudit: forbidden opaque declaration '{ci.name}' in '{modName}'"
  | .thmInfo tv =>
    if tv.type.isConstOf ``True then
      throwError "AxiomAudit: vacuous True theorem '{ci.name}' in '{modName}'"
  | _ => pure ()
  if ci.isUnsafe then
    throwError "AxiomAudit: forbidden unsafe declaration '{ci.name}' in '{modName}'"
  for u in ci.type.getUsedConstants do
    if forbiddenRefs.contains u then
      throwError "AxiomAudit: '{ci.name}' in '{modName}' references '{u}' in its type"
  if let some v := ci.value? (allowOpaque := true) then
    for u in v.getUsedConstants do
      if forbiddenRefs.contains u then
        throwError "AxiomAudit: '{ci.name}' in '{modName}' references '{u}' in its body"
    return (ci matches .thmInfo _)
  else
    if ci matches .thmInfo _ then
      throwError "AxiomAudit: missing theorem body for '{ci.name}' in '{modName}'"
    return false

elab "#run_cheetah_tower_lch_axiom_audit" : command => do
  if advertisedTheorems.length != 38 || advertisedTheorems.eraseDups.length != 38 then
    throwError "AxiomAudit: expected 38 unique advertised theorems"

  -- Self-test: ensure `auditConstantClean` rejects forbidden refs inside an unadvertised `.thmInfo` body
  let fakeBadThm : ConstantInfo := .thmInfo {
    name := `_AxiomAuditSelfTest.badHelper
    levelParams := []
    type := mkConst ``False
    value := mkConst `Lean.ofReduceBool
    all := [`_AxiomAuditSelfTest.badHelper]
  }
  let caughtBad ← try
      let _ ← auditConstantClean `_SelfTest fakeBadThm
      pure false
    catch _ =>
      pure true
  if !caughtBad then
    throwError "AxiomAudit self-test FAILED: auditConstantClean did not inspect theorem body!"

  let challBytes ← liftIO (IO.FS.readBinFile "Challenge.lean")
  let challText ← liftIO (IO.FS.readFile "Challenge.lean")
  let challLines := countPhysicalLines challText
  if challLines > 960 || challBytes.size > 102400 then
    throwError "AxiomAudit: Challenge.lean ({challLines} lines, {challBytes.size} B) exceeds 960 lines / 102400 B"

  let compRaw ← liftIO (IO.FS.readFile "comparator.json")
  let .ok compJson := Json.parse compRaw
    | throwError "AxiomAudit: invalid comparator.json"
  let .ok compArr := compJson.getObjValAs? (Array String) "theorem_names"
    | throwError "AxiomAudit: missing theorem_names in comparator.json"
  if compArr.toList.map String.toName != advertisedTheorems then
    throwError "AxiomAudit: comparator.json theorem_names mismatch"

  let yamlRaw ← liftIO (IO.FS.readFile "formalization.yaml")
  if extractYamlAlignmentTheorems yamlRaw != advertisedTheorems then
    throwError "AxiomAudit: formalization.yaml alignment statements mismatch"

  Lean.initSearchPath (← Lean.findSysroot)
  let envSol  ← liftIO (Lean.importModules #[{ module := `Solution, importAll := true }] {})
  let envChal ← liftIO (Lean.importModules #[{ module := `Challenge, importAll := true }] {})

  let some chalIdx := envChal.header.moduleNames.findIdx? (· == `Challenge)
    | throwError "AxiomAudit: Challenge module missing from imported Challenge environment"
  let chalModData := envChal.header.moduleData[chalIdx]!
  for imp in chalModData.imports do
    if !isAllowedChallengeImport imp.module then
      throwError "AxiomAudit: Challenge imports disallowed module '{imp.module}'"

  let mut chalDefsChecked : Nat := 0
  for ci in chalModData.constants do
    match ci with
    | .axiomInfo _ =>
      throwError "AxiomAudit: Challenge contains custom axiom '{ci.name}'"
    | .opaqueInfo _ =>
      throwError "AxiomAudit: Challenge contains opaque '{ci.name}'"
    | .thmInfo tv =>
      for u in ci.type.getUsedConstants do
        if forbiddenRefs.contains u then
          throwError "AxiomAudit: Challenge theorem '{ci.name}' has forbidden '{u}' in type"
      if ci.name.isInternalDetail || (`ServalV2Bounds.HybridStickyState).isPrefixOf ci.name then
        for u in tv.value.getUsedConstants do
          if forbiddenRefs.contains u then
            throwError "AxiomAudit: internal Challenge theorem '{ci.name}' uses forbidden '{u}'"
        let some (ConstantInfo.thmInfo tvSolAux) := envSol.find? ci.name
          | throwError "AxiomAudit: auxiliary Challenge theorem '{ci.name}' missing in Solution"
        let (eqAux, _) ← liftIO ((Meta.isDefEq tv.type tvSolAux.type).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
        if !eqAux then
          throwError "AxiomAudit: auxiliary Challenge theorem '{ci.name}' failed isDefEq"
      else if !advertisedTheorems.contains ci.name then
        throwError "AxiomAudit: Challenge declares unadvertised theorem '{ci.name}'"
    | _ =>
      if ci.isUnsafe then
        throwError "AxiomAudit: Challenge declaration '{ci.name}' is unsafe"
      for u in ci.type.getUsedConstants do
        if forbiddenRefs.contains u then
          throwError "AxiomAudit: Challenge definition '{ci.name}' has forbidden '{u}' in type"
      if let some v := ci.value? (allowOpaque := true) then
        for u in v.getUsedConstants do
          if forbiddenRefs.contains u then
            throwError "AxiomAudit: Challenge definition '{ci.name}' uses forbidden '{u}' (definition sorry!)"
      if let .defnInfo dvChal := ci then
        let some (ConstantInfo.defnInfo dvSol) := envSol.find? ci.name
          | throwError "AxiomAudit: Challenge definition '{ci.name}' missing as defnInfo in Solution"
        if dvChal.levelParams != dvSol.levelParams then
          throwError "AxiomAudit: universe parameter mismatch on definition '{ci.name}'"
        let (eqType, _) ← liftIO ((Meta.isDefEq dvChal.type dvSol.type).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
        let (eqVal, _)  ← liftIO ((Meta.isDefEq dvChal.value dvSol.value).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
        if !eqType || !eqVal then
          throwError "AxiomAudit: Challenge/Solution definition '{ci.name}' failed isDefEq"
        chalDefsChecked := chalDefsChecked + 1

  for thm in advertisedTheorems do
    let some (ConstantInfo.thmInfo tvChal) := envChal.find? thm
      | throwError "AxiomAudit: advertised theorem '{thm}' missing as thmInfo in Challenge"
    let some (ConstantInfo.thmInfo tvSol) := envSol.find? thm
      | throwError "AxiomAudit: advertised theorem '{thm}' missing as thmInfo in Solution"
    if tvSol.type.isConstOf ``True then
      throwError "AxiomAudit: Solution theorem '{thm}' has vacuous True type"
    if tvChal.levelParams != tvSol.levelParams then
      throwError "AxiomAudit: universe parameter mismatch between Challenge and Solution on '{thm}'"
    let (eqThm, _) ← liftIO ((Meta.isDefEq tvChal.type tvSol.type).run' |>.toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
    if !eqThm then
      throwError "AxiomAudit: Challenge and Solution types are NOT isDefEq for '{thm}'"
    let (axs, _) ← liftIO (((Lean.collectAxioms thm : CoreM (Array Name))).toIO { fileName := "AxiomAudit", fileMap := default } { env := envSol })
    for ax in axs do
      if !permittedAxioms.contains ax then
        throwError "AxiomAudit: theorem '{thm}' depends on unpermitted axiom '{ax}'"

  for (wName, reqSyms) in nonVacuityWitnesses do
    let some (ConstantInfo.thmInfo wv) := envSol.find? wName
      | throwError "AxiomAudit: missing non-vacuity witness '{wName}'"
    if !hasExistentialWitness wv.type then
      throwError "AxiomAudit: non-vacuity witness '{wName}' must carry an existential witness proposition"
    let usedType := wv.type.getUsedConstants
    for req in reqSyms do
      if !usedType.contains req then
        throwError "AxiomAudit: non-vacuity witness '{wName}' missing required domain symbol '{req}'"

  let modNames := envSol.header.moduleNames
  let modData  := envSol.header.moduleData
  let mut scannedMods : Nat := 0
  let mut scannedThmBodies : Nat := 0
  for idx in [:modNames.size] do
    let mName := modNames[idx]!
    if isProjectModule mName then
      scannedMods := scannedMods + 1
      for ci in modData[idx]!.constants do
        if (← auditConstantClean mName ci) then
          scannedThmBodies := scannedThmBodies + 1
  let envSelf ← getEnv
  for (_, ci) in envSelf.constants.map₂.toList do
    if (← auditConstantClean `AxiomAudit ci) then
      scannedThmBodies := scannedThmBodies + 1
  if scannedMods < 12 then
    throwError "AxiomAudit: expected >= 12 project modules scanned, got {scannedMods}"
  if scannedThmBodies < 60 then
    throwError "AxiomAudit: expected >= 60 theorem bodies scanned with allowOpaque := true, got {scannedThmBodies}"

  logInfo m!"AxiomAudit PASS: 38/38 theorems isDefEq (Challenge == Solution, JSON/YAML synced), {chalDefsChecked} Challenge defs sorry-free & isDefEq, 3/3 witness declarations structurally validated, {scannedMods} project modules & {scannedThmBodies} theorem bodies scanned (axioms <= \{propext, Quot.sound, Classical.choice}, 0 sorryAx/ofReduceBool/trustCompiler)."

#run_cheetah_tower_lch_axiom_audit

end TowerLchShardEc.AxiomAudit
