import Lean

open Lean

namespace ComparatorAudit

/-- Permitted foundational axioms in Lean 4 kernel verification. -/
def permittedAxioms : List Name :=
  [`propext, `Quot.sound, `Classical.choice]

def isPermittedAxiom (n : Name) : Bool :=
  permittedAxioms.contains n

/-- Check whether a constant in `env` carries `@[implemented_by ...]`. -/
def hasImplementedBy (env : Environment) (c : Name) : Bool :=
  (Lean.Compiler.getImplementedBy? env c).isSome

/-- Check whether a constant in `env` carries `@[extern ...]`. -/
def hasExtern (env : Environment) (c : Name) : Bool :=
  Lean.isExtern env c

/-- Return exact list of constants declared in module `modName` inside `env.header`. -/
def getModuleDeclaredConsts (env : Environment) (modName : Name) : List Name := Id.run do
  let mut out : List Name := []
  let names := env.header.moduleNames
  let datas := env.header.moduleData
  for i in [0 : names.size] do
    if h1 : i < names.size then
      if names[i] == modName then
        if h2 : i < datas.size then
          for c in datas[i].constNames do
            out := c :: out
  return out.reverse

/-- Collect all user-space constants (those not already in `baseEnv`) transitively reachable from `roots`. -/
partial def collectUserReachableConsts
    (baseEnv : Environment)
    (env : Environment)
    (roots : List Name) : NameSet :=
  let rec loop (todo : List Name) (visited : NameSet) : NameSet :=
    match todo with
    | [] => visited
    | c :: rest =>
      if visited.contains c || baseEnv.contains c then
        loop rest visited
      else
        let visited' := visited.insert c
        match env.find? c with
        | none => loop rest visited'
        | some ci =>
          let deps := ci.getUsedConstantsAsSet.toList
          loop (deps ++ rest) visited'
  loop roots RBTree.empty

def jsonEscape (s : String) : String :=
  s.foldl (fun acc ch =>
    if ch == '"' then acc ++ "\\\""
    else if ch == '\\' then acc ++ "\\\\"
    else if ch == '\n' then acc ++ "\\n"
    else if ch == '\r' then acc ++ "\\r"
    else if ch == '\t' then acc ++ "\\t"
    else acc.push ch
  ) ""

def jsonStr (s : String) : String :=
  "\"" ++ jsonEscape s ++ "\""

def jsonStrList (xs : List String) : String :=
  "[" ++ String.intercalate ", " (xs.map jsonStr) ++ "]"

def emitFailure (reason : String) (details : List String := []) : IO UInt32 := do
  IO.println s!"\{\"ok\": false, \"reason\": {jsonStr reason}, \"details\": {jsonStrList details}}"
  return 0

/--
CLI Usage:
  comparator_audit <olean_dir> <mode:locked|locked_no_prim|ai_verifier|lib_only> <challenge_mod> <solution_mod> <fn_name> <pre_name> <post_name> <thm_name>
-/
unsafe def runAudit (args : List String) : IO UInt32 := do
  match args with
  | [oleanDir, mode, chalModStr, solModStr, fnStr, preStr, postStr, thmStr] =>
    let sysroot ← Lean.findSysroot
    Lean.initSearchPath sysroot [System.FilePath.mk oleanDir]

    let baseEnv ←
      try
        Lean.importModules #[{ module := `VerinaPrelude }] {}
      catch e =>
        return (← emitFailure "prelude_import_error" [toString e])

    let solMod := solModStr.toName
    let solEnv ←
      try
        Lean.importModules #[{ module := solMod }] {}
      catch e =>
        return (← emitFailure "solution_import_error" [toString e])

    if mode == "lib_only" then
      let libConsts := getModuleDeclaredConsts solEnv solMod
      let mut badAxioms : List String := []
      let mut unsafeConsts : List String := []
      let mut externOrImplConsts : List String := []
      let mut opaqueOrPartialConsts : List String := []

      for c in libConsts do
        if !c.isInternal then
          match solEnv.find? c with
          | none => pure ()
          | some ci =>
            let (_, st) := (Lean.CollectAxioms.collect c).run solEnv {}
            for ax in st.axioms.toList do
              if !isPermittedAxiom ax then
                let tag := s!"{c} -> {ax}"
                if !badAxioms.contains tag then
                  badAxioms := tag :: badAxioms
            if ci.isUnsafe then
              unsafeConsts := c.toString :: unsafeConsts
            if hasExtern solEnv c || hasImplementedBy solEnv c then
              externOrImplConsts := c.toString :: externOrImplConsts
            match ci with
            | .opaqueInfo _ => opaqueOrPartialConsts := c.toString :: opaqueOrPartialConsts
            | .axiomInfo _ => badAxioms := c.toString :: badAxioms
            | _ => pure ()

      if !badAxioms.isEmpty then
        return (← emitFailure "disallowed_axioms" badAxioms)
      if !unsafeConsts.isEmpty then
        return (← emitFailure "unsafe_constants" unsafeConsts)
      if !externOrImplConsts.isEmpty then
        return (← emitFailure "extern_or_implemented_by" externOrImplConsts)
      if !opaqueOrPartialConsts.isEmpty then
        return (← emitFailure "opaque_or_partial_in_lib" opaqueOrPartialConsts)

      IO.println s!"\{\"ok\": true, \"mode\": \"lib_only\", \"lib_consts_audited\": {libConsts.length}}"
      return 0

    let chalMod := chalModStr.toName
    let chalEnv ←
      try
        Lean.importModules #[{ module := chalMod }] {}
      catch e =>
        return (← emitFailure "challenge_import_error" [toString e])

    let fnName := fnStr.toName
    let preName := preStr.toName
    let postName := postStr.toName
    let thmName := thmStr.toName

    -- 1. Verify required declarations exist in Solution.olean and target is a genuine theorem
    let some solFn := solEnv.find? fnName
      | return (← emitFailure "missing_fn_in_solution" [fnStr])
    let some solPre := solEnv.find? preName
      | return (← emitFailure "missing_precond_in_solution" [preStr])
    let some solPost := solEnv.find? postName
      | return (← emitFailure "missing_postcond_in_solution" [postStr])
    let some solThmInfo := solEnv.find? thmName
      | return (← emitFailure "missing_theorem_in_solution" [thmStr])

    match solThmInfo with
    | .thmInfo _ => pure ()
    | _ => return (← emitFailure "target_not_theorem_decl" [thmStr])

    -- 2. Kernel `Expr` Environment Comparison against Challenge.olean
    let chalConsts := getModuleDeclaredConsts chalEnv chalMod
    if chalConsts.isEmpty then
      return (← emitFailure "empty_challenge_module" [chalModStr])

    if mode == "locked" || mode == "locked_no_prim" then
      let mut mismatches : List String := []
      for c in chalConsts do
        let cStr := c.toString
        let isFnSub := (c != fnName) && (cStr.startsWith (fnStr ++ ".") || cStr.endsWith ("." ++ fnStr))
        let isThmSub := (c != thmName) && (cStr.startsWith (thmStr ++ ".") || cStr.endsWith ("." ++ thmStr))
        let isCompilerInternal := (c != fnName) && (c != thmName) && (c != preName) && (c != postName) && (c.isInternal || cStr.startsWith "_private.")
        if !isFnSub && !isThmSub && !isCompilerInternal then
          match chalEnv.find? c, solEnv.find? c with
          | some chalCi, some solCi =>
            if chalCi.levelParams != solCi.levelParams then
              mismatches := s!"level_params_mismatch:{c}" :: mismatches
            if chalCi.type != solCi.type then
              mismatches := s!"type_expr_mismatch:{c}" :: mismatches
            if c != fnName && c != thmName then
              if chalCi.value? != solCi.value? then
                mismatches := s!"value_expr_shadowed_or_modified:{c}" :: mismatches
          | some _, none =>
            mismatches := s!"missing_challenge_const:{c}" :: mismatches
          | none, _ => pure ()
      if !mismatches.isEmpty then
        return (← emitFailure "challenge_expr_mismatch" mismatches)

      if mode == "locked_no_prim" then
        -- Arm 0: Statically & kernel-enforce ban on custom top-level helper defs/lemmas/structures beyond Challenge
        let solConsts := getModuleDeclaredConsts solEnv solMod
        let mut extraDecls : List String := []
        for c in solConsts do
          if !chalConsts.contains c then
            let cStr := c.toString
            let isCompilerAux :=
              c.isInternal
              || cStr.startsWith (fnStr ++ ".")
              || cStr.startsWith (thmStr ++ ".")
              || cStr.startsWith (preStr ++ ".")
              || cStr.startsWith (postStr ++ ".")
              || cStr.startsWith "_private."
            if !isCompilerAux then
              extraDecls := cStr :: extraDecls
        if !extraDecls.isEmpty then
          return (← emitFailure "arm0_helper_primitives_banned" extraDecls)

    else if mode == "ai_verifier" then
      let some chalFn := chalEnv.find? fnName
        | return (← emitFailure "missing_fn_in_challenge" [fnStr])
      let some chalPre := chalEnv.find? preName
        | return (← emitFailure "missing_pre_in_challenge" [preStr])
      let some chalPost := chalEnv.find? postName
        | return (← emitFailure "missing_post_in_challenge" [postStr])
      let some chalThm := chalEnv.find? thmName
        | return (← emitFailure "missing_thm_in_challenge" [thmStr])

      let mut sigMismatches : List String := []
      if chalPre.type != solPre.type then
        sigMismatches := s!"precond_type_mismatch:{preStr}" :: sigMismatches
      if chalFn.type != solFn.type then
        sigMismatches := s!"fn_type_mismatch:{fnStr}" :: sigMismatches
      if chalPost.type != solPost.type then
        sigMismatches := s!"postcond_type_mismatch:{postStr}" :: sigMismatches
      if chalThm.type != solThmInfo.type || chalThm.levelParams != solThmInfo.levelParams then
        sigMismatches := s!"thm_type_mismatch:{thmStr}" :: sigMismatches
      if !sigMismatches.isEmpty then
        return (← emitFailure "ai_verifier_signature_mismatch" sigMismatches)

      -- Non-Strawman Kernel Self-Call Guard: `fnName` MUST NOT appear in transitive closure of `preName` or `postName`!
      let specReachable := collectUserReachableConsts baseEnv solEnv [preName, postName]
      if specReachable.contains fnName then
        return (← emitFailure "spec_calls_target_code_fn" [fnStr])
    else
      return (← emitFailure "unknown_mode" [mode])

    -- 3. Transitive Axiom Closure (`Lean.CollectAxioms.collect`) across thm, fn, pre, post
    let mut allAxioms : List Name := []
    for root in [thmName, fnName, preName, postName] do
      let (_, st) := (Lean.CollectAxioms.collect root).run solEnv {}
      for ax in st.axioms.toList do
        if !allAxioms.contains ax then
          allAxioms := ax :: allAxioms

    let disallowedAxioms := allAxioms.filter (fun ax => !isPermittedAxiom ax)
    if !disallowedAxioms.isEmpty then
      return (← emitFailure "disallowed_axioms" (disallowedAxioms.map Name.toString))

    -- 4. User-Space Constant Safety Closure (`0` unsafe, `0` @[extern], `0` @[implemented_by], `0` partial/opaque in spec/proof)
    let allReachable := collectUserReachableConsts baseEnv solEnv [thmName, fnName, preName, postName]
    let specProofReachable := collectUserReachableConsts baseEnv solEnv [thmName, preName, postName]

    let mut unsafeHits : List String := []
    let mut externImplHits : List String := []
    let mut partialSpecProofHits : List String := []

    for c in allReachable.toList do
      if !c.isInternal then
        match solEnv.find? c with
        | none => pure ()
        | some ci =>
          if ci.isUnsafe then
            unsafeHits := c.toString :: unsafeHits
          if hasExtern solEnv c || hasImplementedBy solEnv c then
            externImplHits := c.toString :: externImplHits
          let cStr := c.toString
          let isFnRelated := (c == fnName) || cStr.startsWith (fnStr ++ ".") || ((cStr.splitOn ("." ++ fnStr ++ ".")).length > 1)
          if specProofReachable.contains c && !isFnRelated then
            match ci with
            | .opaqueInfo _ => partialSpecProofHits := c.toString :: partialSpecProofHits
            | _ => pure ()

    if !unsafeHits.isEmpty then
      return (← emitFailure "unsafe_constants" unsafeHits)
    if !externImplHits.isEmpty then
      return (← emitFailure "extern_or_implemented_by" externImplHits)
    if !partialSpecProofHits.isEmpty then
      return (← emitFailure "opaque_or_partial_in_spec_or_proof" partialSpecProofHits)

    -- Compute non-Challenge user constants actually referenced in the proof (tracks cross-task ATGLib reuse at kernel Expr level!)
    let solDeclared := getModuleDeclaredConsts solEnv solMod
    let mut importedLibUsed : List String := []
    for c in allReachable.toList do
      if !chalConsts.contains c && !solDeclared.contains c then
        importedLibUsed := c.toString :: importedLibUsed

    let axStrs := allAxioms.map Name.toString
    IO.println s!"\{\"ok\": true, \"mode\": {jsonStr mode}, \"axioms\": {jsonStrList axStrs}, \"user_consts_audited\": {allReachable.size}, \"imported_lib_consts_used\": {jsonStrList importedLibUsed}}"
    return 0
  | _ =>
    emitFailure "invalid_cli_args" ["Expected 8 args: <olean_dir> <mode> <chal_mod> <sol_mod> <fn> <pre> <post> <thm>"]

end ComparatorAudit

unsafe def main (args : List String) : IO UInt32 :=
  ComparatorAudit.runAudit args
