import Lean

open Lean

namespace ComparatorDisjointAudit

/-- Return constants declared directly in `modName` inside `env.header`. -/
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

/--
Extract constants used inside a root definition's `ConstantInfo.value?`, peeling outer lambda
binders and skipping the outer `(h_precond : <preName> ...)` binder type so shared precondition
signatures do not pollute value-level reachability.
-/
def rootBodyUsedConsts (preName : Name) (e : Expr) : List Name :=
  let rec peel (curr : Expr) (acc : NameSet) : NameSet :=
    match curr with
    | .lam bName bType bBody _ =>
      let isPreBinder := (bName == `h_precond) || bType.getUsedConstantsAsSet.contains preName
      let acc' :=
        if isPreBinder then acc
        else bType.getUsedConstantsAsSet.fold (fun s n => s.insert n) acc
      peel bBody acc'
    | _ =>
      curr.getUsedConstantsAsSet.fold (fun s n => s.insert n) acc
  (peel e RBTree.empty).toList

/-- Return direct value-level (and custom inductive/constructor) dependencies of constant `c`. -/
def directValueDeps (env : Environment) (c : Name) : List Name :=
  match env.find? c with
  | none => []
  | some ci =>
    match ci with
    | .defnInfo dv => dv.value.getUsedConstantsAsSet.toList
    | .thmInfo tv => tv.value.getUsedConstantsAsSet.toList
    | .ctorInfo cv => [cv.induct] ++ cv.type.getUsedConstantsAsSet.toList
    | .recInfo rv => rv.all
    | .inductInfo iv => iv.ctors
    | .opaqueInfo ov => ov.value.getUsedConstantsAsSet.toList
    | .axiomInfo _ => []
    | .quotInfo _ => []

/--
Transitive value-closure reachability walking `ConstantInfo.value?` (and custom constructors/inductives)
across all non-base constants, traversing through Lean compiler-internal matchers (`match_1`, `_unary`)
so helpers nested inside `match` arms or `let rec` are never missed.
-/
partial def collectValueReachable
    (baseEnv : Environment)
    (env : Environment)
    (preName : Name)
    (rootName : Name) : NameSet :=
  let seeds : List Name :=
    match env.find? rootName with
    | some ci =>
      match ci.value? with
      | some v => rootBodyUsedConsts preName v
      | none => directValueDeps env rootName
    | none => []
  let rec loop (todo : List Name) (visited : NameSet) : NameSet :=
    match todo with
    | [] => visited
    | c :: rest =>
      if visited.contains c || baseEnv.contains c || c == preName || c == rootName then
        loop rest visited
      else
        let visited' := visited.insert c
        let deps := directValueDeps env c
        loop (deps ++ rest) visited'
  loop seeds RBTree.empty

def isCompilerAuxSuffix (s : String) : Bool :=
  (s.splitOn ".match_").length > 1
  || (s.splitOn "._unary").length > 1
  || (s.splitOn "._mutual").length > 1
  || (s.splitOn "._sunfold").length > 1
  || (s.splitOn "._cstage").length > 1
  || (s.splitOn "._closed_").length > 1
  || s.endsWith ".eq_def"
  || s.endsWith ".eq_1"
  || s.endsWith ".eq_2"
  || s.endsWith ".eq_3"

def filterToUserInventedConsts
    (baseEnv : Environment)
    (chalHelperSet : NameSet)
    (reservedRoots : NameSet)
    (rawSet : NameSet) : List String := Id.run do
  let mut out : List String := []
  for c in rawSet.toList do
    let s := c.toString
    let keep :=
      !baseEnv.contains c
      && !chalHelperSet.contains c
      && !reservedRoots.contains c
      && !c.isInternal
      && !s.startsWith "_private."
      && !isCompilerAuxSuffix s
    if keep then
      out := s :: out
  return out.mergeSort (fun a b => a <= b)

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
  IO.println s!"\{\"ok\": false, \"gate_p4_passed\": false, \"reason\": {jsonStr reason}, \"details\": {jsonStrList details}}"
  return 0

/--
CLI Usage (`Gate P4` — Code–Spec Value-Closure Constant Disjointness Auditor):
  comparator_disjoint_audit <olean_dir> <mode:locked|ai_verifier> <challenge_mod> <solution_mod> <fn_name> <pre_name> <post_name> <thm_name>
-/
unsafe def runDisjointAudit (args : List String) : IO UInt32 := do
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

    let fnName := fnStr.toName
    let preName := preStr.toName
    let postName := postStr.toName
    let thmName := thmStr.toName

    if (solEnv.find? fnName).isNone then
      return (← emitFailure "missing_fn_in_solution" [fnStr])
    if (solEnv.find? postName).isNone then
      return (← emitFailure "missing_postcond_in_solution" [postStr])

    let mut reservedRoots : NameSet := RBTree.empty
    for r in [fnName, preName, postName, thmName] do
      reservedRoots := reservedRoots.insert r

    let mut chalHelperSet : NameSet := RBTree.empty
    if mode == "locked" then
      let chalMod := chalModStr.toName
      let chalEnv ←
        try
          Lean.importModules #[{ module := chalMod }] {}
        catch e =>
          return (← emitFailure "challenge_import_error" [toString e])
      for c in getModuleDeclaredConsts chalEnv chalMod do
        if !reservedRoots.contains c then
          chalHelperSet := chalHelperSet.insert c

    let rawCodeReach := collectValueReachable baseEnv solEnv preName fnName
    let rawPostReach := collectValueReachable baseEnv solEnv preName postName

    let userCodeConsts := filterToUserInventedConsts baseEnv chalHelperSet reservedRoots rawCodeReach
    let userPostConsts := filterToUserInventedConsts baseEnv chalHelperSet reservedRoots rawPostReach

    -- Also guard against direct self-call (`fnName` inside `rawPostReach`)
    let directSelfCall := rawPostReach.contains fnName
    let mut overlap : List String := userCodeConsts.filter (fun s => userPostConsts.contains s)
    if directSelfCall && !overlap.contains fnStr then
      overlap := fnStr :: overlap

    let p4Pass := overlap.isEmpty && !directSelfCall
    let reasonStr := if p4Pass then "clean_disjoint_value_closures" else "shared_user_constants_between_code_and_spec"

    IO.println (
      "{\"ok\": true, \"gate_p4_passed\": " ++ (if p4Pass then "true" else "false") ++
      ", \"mode\": " ++ jsonStr mode ++
      ", \"reason\": " ++ jsonStr reasonStr ++
      ", \"reachable_user_val_code\": " ++ jsonStrList userCodeConsts ++
      ", \"reachable_user_val_postcond\": " ++ jsonStrList userPostConsts ++
      ", \"overlap_user\": " ++ jsonStrList overlap ++ "}"
    )
    return 0
  | _ =>
    emitFailure "invalid_cli_args" ["Expected 8 args: <olean_dir> <mode> <chal_mod> <sol_mod> <fn> <pre> <post> <thm>"]

end ComparatorDisjointAudit

unsafe def main (args : List String) : IO UInt32 :=
  ComparatorDisjointAudit.runDisjointAudit args
