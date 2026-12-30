# Contributing to TowerLchShardEc

Suppose you simplify the proof of `bounded_distance_mds_unique`. Its statement stays in [Challenge.lean](Challenge.lean) and the proof belongs in [ShardEcMds.lean](TowerLchShardEc/ShardEcMds.lean). The audit loads both environments and compares the resulting types.

[Proof map](README.md#where-is-each-proof) · [Source check](scripts/check-lean-sources.py) · [Audit](AxiomAudit.lean) · [Verification commands](#what-should-i-run-before-submitting)

## Which files change together?

| Change | Files to keep in sync |
| --- | --- |
| Proof or private lemma | The relevant file in [TowerLchShardEc](TowerLchShardEc/) |
| Public definition | [Challenge.lean](Challenge.lean) and [Defs.lean](TowerLchShardEc/Defs.lean), including universe parameters and bodies |
| Theorem in the manifest | Statement, implementation, [audit list](AxiomAudit.lean), [comparator manifest](comparator.json), [alignment table](formalization.yaml) and [proof map](README.md) |
| New module | Export it from [TowerLchShardEc.lean](TowerLchShardEc.lean) so [Solution.lean](Solution.lean) sees it |
| Dependency | [Toolchain](lean-toolchain), [Lake configuration](lakefile.toml) and the lockfiles for this project and [docbuild](docbuild/) as applicable |

Keep the statement file self-contained. It imports Mathlib modules and uses `by sorry` only for the 38 theorem placeholders in the manifest. Supply complete definitions in both environments. Keep supporting lemmas in the proof modules.

Keep theorem names in the same order across the audit, JSON and YAML. The comparator configuration uses an empty `definition_names` array. The audit separately checks definition types and bodies for definitional equality.

The permitted axioms are `propext`, `Quot.sound` and `Classical.choice`. Avoid custom axioms, opaque declarations, unsafe definitions, `native_decide` and proof terms depending on `sorryAx`, `Lean.ofReduceBool` or `Lean.trustCompiler`.

## What are the source limits?

The local audit enforces **at most 960 physical lines and 102,400 bytes** for `Challenge.lean`. Count both limits. A file containing Unicode mathematical symbols can have many more bytes than characters.

The [source check](scripts/check-lean-sources.py) also examines regular `.lean` files throughout the project, including contained projects and files that Lake never imports.

- Use the `module` header and at most 10,000 physical lines per file. A `lakefile.lean` only needs to meet the line limit.
- Put module documentation after the header. Ordinary comments may precede it. Use `public import` and expose definitions where other modules need their bodies.
- Use UTF-8 regular files. The checker rejects symbolic links to Lean source files and skips `.git` and `.lake` directories.
- Blank lines and comments count. Each LF or CRLF ends a line. A final unterminated line counts once.

## What should I run before submitting?

Start in `proofs/tower_lch_shard_ec`. The source check needs Python 3. The [metadata validator](scripts/validate-formalization.rb) and its tests use Ruby. It checks the schema identifier and the `Apache-2.0` license declared in [formalization.yaml](formalization.yaml) for [this proof project](LICENSE).

```bash
python3 -B scripts/check-lean-sources.py
ruby scripts/validate-formalization.rb formalization.yaml
ruby test/validate_formalization_test.rb
lake exe cache get
lake build
(cd docbuild && lake build TowerLchShardEc:docs)
./scripts/verify-comparator.sh
```

The [Comparator script](scripts/verify-comparator.sh) needs Bash, `bwrap`, Python 3, Lake and Lean. It creates a temporary configuration with the toolchain's NanoDa and con-ron binaries, fetches the Mathlib cache and runs `lake comparator`. Leave `external_kernels` out of the checked-in JSON.

<details>
<summary>What if the dependencies change?</summary>

Update both Lake projects from this directory.

```bash
lake update
(cd docbuild && MATHLIB_NO_CACHE_ON_UPDATE=1 lake update)
```

Review both manifests and include the changes together. Rebuild the proofs and documentation and rerun Comparator. If the build hits the open-file limit, check the shell's hard limit before raising the soft limit with `ulimit -n 65536`.

</details>
