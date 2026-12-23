module

public meta import Lean
public import Solution

public meta section

/-!
# Compile-Time Axiom, Equivalence & Witness Structure Audit (`AxiomAudit.lean`)

Verifies at compile time across `Challenge`, `Solution`, `comparator.json`, and `SubBlockWitnessBounds`:
1. `Challenge` (`<= 960` physical lines, `<= 102,400` B) imports only `Init` and contains `0`
   definition `sorry`s, custom axioms, opaques, unsafe declarations, or compiler-trust reductions.
2. Exact synchronization across `Challenge`, `Solution`, and `comparator.json` (`6 / 6` advertised
   theorems + `3` public definitions `Meta.isDefEq` with identical universe parameters).
3. Transitive axioms `⊆ {propext, Quot.sound, Classical.choice}` and full `allowOpaque := true`
   proof-body scan across every project module (`0` `sorryAx`, `0` `Lean.ofReduceBool` /
   `Lean.trustCompiler`), including a synthetic negative self-test on `auditConstantClean`.
4. Concrete existential non-vacuity witness (`nonvacuous_parity_mds_witness_instantiation`).
-/

namespace SubBlockWitnessBounds.AxiomAudit

open Lean Meta Elab Command

private def advertisedTheorems : List Name := [
  `SubBlockWitnessBounds.mds_subblock_witness_unique_recovery,
  `SubBlockWitnessBounds.mds_tag_only_rot_zero_data_rewrite,
  `SubBlockWitnessBounds.mds_singleton_over_radius_ambiguity,
  `SubBlockWitnessBounds.cross_lba_promotion_soundness,
  `SubBlockWitnessBounds.witness_radius_doubles_bdd_and_wear_bounds,
  `SubBlockWitnessBounds.nonvacuous_parity_mds_witness_instantiation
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
  s == "SubBlockWitnessBounds" || s.startsWith "SubBlockWitnessBounds." ||
  s == "Solution" || s == "AxiomAudit"

private def isAllowedChallengeImport (m : Name) : Bool :=
  let s := m.toString
  s == "Init" || s.startsWith "Init."

private partial def hasExistentialWitness (e : Expr) : Bool :=
  match e.consumeMData with
  | .app (.app (.const ``Exists _) _) _ => true
  | .forallE _ _ body _ => hasExistentialWitness body
  | _ => false

private def countPhysicalLines (s : String) : Nat :=
  let nl := s.foldl (fun acc c => if c == '\n' then acc + 1 else acc) 0
  if !s.isEmpty && !s.endsWith "\n" then nl + 1 else nl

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

elab "#run_subblock_witness_axiom_audit" : command => do
  if advertisedTheorems.length != 6 || advertisedTheorems.eraseDups.length != 6 then
    throwError "AxiomAudit: expected 6 unique advertised theorems"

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
      if ci.name.isInternalDetail then
        for u in tv.value.getUsedConstants do
          if forbiddenRefs.contains u then
            throwError "AxiomAudit: internal Challenge theorem '{ci.name}' uses forbidden '{u}'"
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

  if chalDefsChecked < 3 then
    throwError "AxiomAudit: expected at least 3 public Challenge definitions"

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

  let some (ConstantInfo.thmInfo wv) := envSol.find? `SubBlockWitnessBounds.nonvacuous_parity_mds_witness_instantiation
    | throwError "AxiomAudit: missing non-vacuity witness"
  if !hasExistentialWitness wv.type then
    throwError "AxiomAudit: non-vacuity witness must carry an existential witness proposition"
  if !wv.type.getUsedConstants.contains `SubBlockWitnessBounds.IsMDSCode then
    throwError "AxiomAudit: non-vacuity witness must instantiate IsMDSCode"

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
  if scannedMods == 0 || scannedThmBodies < 6 then
    throwError "AxiomAudit: failed to scan project module bodies"

#run_subblock_witness_axiom_audit

end SubBlockWitnessBounds.AxiomAudit
