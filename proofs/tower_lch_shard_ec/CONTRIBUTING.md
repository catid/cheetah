# Contributing to TowerLchShardEc

1. Keep `Challenge.lean` as a concise, self-contained human-auditable statement
   surface importing only `Mathlib.*`. Every advertised theorem in
   `Challenge.lean` remains statement-only (`by sorry`), while its complete
   proof lives under `TowerLchShardEc/` and is re-exported through
   `TowerLchShardEc.lean` and `Solution.lean`.
2. Keep every public definition in `TowerLchShardEc/Defs.lean` definitionally
   identical to its counterpart in `Challenge.lean`, and ensure
   `comparator.json` lists every advertised theorem with
   `definition_names: []` and
   `permitted_axioms: ["propext", "Quot.sound", "Classical.choice"]`.
3. Do not introduce `sorry` outside `Challenge.lean`, custom axioms, or
   `native_decide` (`Lean.ofReduceBool` / `Lean.trustCompiler`).
4. Keep `formalization.yaml` synchronized with `Challenge.lean` and
   `comparator.json` under the `v0.4` schema (`project.license: "Apache-2.0"`
   matching the root `LICENSE` file), and verify it with
   `ruby scripts/validate-formalization.rb formalization.yaml` and
   `ruby test/validate_formalization_test.rb`.
5. If Lean or Mathlib dependencies change, run `lake update` and
   `(cd docbuild && MATHLIB_NO_CACHE_ON_UPDATE=1 lake update)` and commit both
   `lake-manifest.json` files.
6. Before opening a pull request or submitting a revision to Palomar, run:
   - `python3 -B scripts/check-lean-sources.py`
   - `ruby scripts/validate-formalization.rb formalization.yaml`
   - `lake build`
   - `(cd docbuild && lake build TowerLchShardEc:docs)`
   - `./scripts/verify-comparator.sh`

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

The submission form and HTTPS intake check a bounded subset of the submitted
repository at the exact commit and report incomplete scans explicitly. They do
not scan separately declared substantive repositories; preparation checks those. The verifier scans the complete
checkout before builds and confirms headers with Lean's parser before running
submitted Lake code. Violations identify the file and require a corrected new
commit. These rules apply to new ordinary submissions and revisions; metadata
corrections retain their registered source and are not retroactively rejected.

Run `python3 scripts/check-lean-sources.py` before `lake build`. CI repeats this
non-executing check before installing dependencies or building. The supplied
modules use public imports and declarations; keep this structure as you add
files. This local check complements the full Palomar reusable workflow.
