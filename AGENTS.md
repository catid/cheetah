# Agent Instructions (`catid/cheetah`)

## 1. Documentation, Benchmarks & Math Update Policy

### When to Update Docs
Update `README.md`, `docs/BENCHMARKS.md`, `docs/benchmark_tables.md`, `docs/charts/*.png`, `math.md`, `math_details.md`, and `docs/math/*.md` **together** before landing any milestone or performance/algorithm wave on `main`:
- **Benchmark refreshes.** Rerun quiet pinned benchmarks (`results/*.csv`). From the repository root, generate 13 charts and a draft table file with `python3 -B scripts/plot_benchmarks.py --csv results/vs_actual_leopard.csv --out-charts build/report/charts --out-tables build/report/tables.md`. Inspect the charts for overlap and clipping before refreshing `docs/charts/`. Check the numbers against the CSVs and update `README.md`, `docs/BENCHMARKS.md` and `docs/benchmark_tables.md` by hand. Keep generated tables under `build/` to preserve the curated pages.
- **Algorithm and proof changes.** Update `math.md` (a five-minute overview under 18 KiB), `math_details.md` (chapter index) and the relevant chapters under `docs/math/` (each under 22 KiB). Keep both Lean projects in sync with their theorem lists. The [coding and recovery proofs](proofs/tower_lch_shard_ec/README.md) and [sub-block witness proofs](proofs/subblock_witness_bounds/README.md) cover **38 + 6 = 44** theorems. Update `codec_details.md` and `simd_details.md` when wire layouts or SIMD kernels change.
- **README tone:** Keep `README.md` crisp and product-facing. Never leak internal workflow jargon (`"Wave 2"`, `"Cycle 1"`, `"Phase 3"`, internal ticket IDs) into `README.md`.

### README Editorial Standard (Chris's Policy)
- **95% of visitors only read `README.md`:** Keep it welcoming, fun, educational, and immediately clear to an engineer discovering the project for the first time, showcasing the full breadth of what the library does and *why* the core idea works.
- **Short paragraphs & clean tables:** Use 2–3 sentence paragraphs, generous whitespace, compact scannable tables, and a working Quick Start — never walls of text, number-blasts, or nested parentheticals (move exhaustive benchmarks and API knobs to `docs/BENCHMARKS.md` / `docs/USAGE.md` / `math.md`).
- **Keep `README.md`, `docs/USAGE.md` and `codec_details.md` free of math delimiters and `math` blocks.** Use plain Unicode and inline code (`K`, `R`, `→`, `≤`, `GF(2⁸)`, `GF(2¹⁶)`, `GF(2³²)`, `2²⁴`) for GitHub Mobile, editors, package registries and terminals. Reserve MathJax for `math.md`, `docs/math/*.md`, `simd_details.md` and `docs/BENCHMARKS.md`.
- **Zero internal workflow jargon:** Never leak internal wave/phase/cycle labels, ticket IDs, or invariant tags (`Wave 4`, `Phase 3`, `Cycle 1`, `INV-*`) into `README.md` or `docs/USAGE.md`.

### Mandatory GitHub GFM + MathJax v3 Formatting Rules
GitHub runs `cmark-gfm` **before** MathJax. Plain `$...$` and `$$...$$` repeatedly break on GitHub even when regex linters pass. Follow these rules on **every** `.md` file in this repo:

1. **Inline math MUST use GitHub's backtick-protected syntax `` $`...`$ ``** (never plain `$...$`).
   - Plain `$...$` allows `cmark-gfm` to eat matching `_` subscripts (e.g., `$\mathbb{F}_{2^8}$ to $\mathbb{F}_{2^{16}}$` -> broken `<em>`), `*` superscripts (`i^*`), escaped braces `\{` / `\}`, and hyphen-prefixed math (`degree-$\le 3$`).
2. **Never place a single italic `*` directly touching `` $` `` or `` `$ ``.**
   - The adjacent single-asterisk patterns below break into literal `$<code>x</code>$` on GitHub:

```text
BAD: *$`x`$*   and   1. *$`x`$ ...*
```

   - Bold `` **$`x`$** `` is safe, and punctuation between `` `$ `` and `*` (e.g. `` ... $`x`$.* ``) is safe. When starting an italicized theorem/list item with math, start `*` after the leading expression (e.g., `` 1. $`P(x)`$ *satisfies...* ``).
3. **Display math MUST use flush-left (column-0) fenced ` ```math ` blocks** (never raw `$$ ... $$`, and **never indent ` ```math ` inside a list item**!).
   - Inside `$$ ... $$`, `cmark-gfm` strips `\\` -> `\` (breaking `\begin{aligned}`, `\begin{pmatrix}`, `\begin{cases}`) and strips `\&` -> `&` (causing MathJax `Misplaced &` errors on `\mathbin{\&}`). Indented ` ```math ` inside list items fails to convert to `<math-renderer>` on GitHub and renders as a raw `<pre lang="math">` code block.
4. **Never put raw `<` or `>` inside `` $`...`$ `` inline math — ALWAYS use `\lt` and `\gt`!**
   - `cmark-gfm` double-escapes `<`/`>` in backtick inline math to `&amp;lt;`/`&amp;gt;`, which browser DOM `textContent` unescapes once to literal `&lt;`/`&gt;`, causing MathJax `Misplaced &` errors on GitHub.
5. **Strict MathJax v3 TeX hygiene:**
   - Never use `\[...\]` or `\(...\)` delimiters (unsupported on GitHub).
   - Never put `\textbackslash` inside `\text{...}` or `\texttt{...}` (`\textbackslash is only supported in math mode`); exit text mode for `\backslash`.
   - Always escape bitwise AND as `\mathbin{\&}` (never bare `&` outside matrix/alignment environments).
   - Stick strictly to GitHub's supported MathJax v3 packages (`base`, `ams`, `newcommand`, `boldsymbol`, `braket`, `cancel`, `color`, `enclose`, `extpfeil`, `html`, `mhchem`, `unicode`, `verb`, `mathtools`, `cases` — never `physics`).
   - Inside GFM tables, avoid raw `|` inside math (use `\mid`, `\lvert`/`\rvert`, `\lVert`/`\rVert`).

### Mandatory Verification Gate Before Every Push (No Exceptions)
Before committing or pushing **any** edit to `README.md`, `docs/BENCHMARKS.md`, `math.md`, `math_details.md`, `codec_details.md`, `simd_details.md` or `docs/math/*.md`, run the GitHub GFM and MathJax v3 verifier. Require **zero errors across all three stages**.

```bash
python3 -B scripts/verify_github_math.py \
  README.md docs/BENCHMARKS.md math.md math_details.md codec_details.md simd_details.md docs/math
```

This checks:
1. **Stage 1 (Live GitHub GFM API `POST https://api.github.com/markdown`):** `0` unrendered `$`, `0` broken `$<code>...</code>$`, `0` HTML tags leaked inside `<math-renderer>`.
2. **Stage 2 (Real MathJax v3 `mathjax-full` TeX-to-SVG compiler, strict GitHub packages with `noerrors`/`noundefined` OFF):** `0` TeX compile errors across every extracted equation.
3. **Stage 3 (Local syntax & links):** `0` raw `$$` fences, `0` single-`*` touching `` $`...`$ ``, `0` broken local links/images.

Do **not** declare a documentation update complete until this command exits `0` with `local_errs=0, gfm_errs=0, mathjax_tex_errs=0`.

## 2. Build, ISA Isolation & Push Hygiene
- **Non-interactive shell commands:** Always pass `-f` / `-rf` for `cp`/`mv`/`rm` and `-o BatchMode=yes` for `ssh`/`scp`.
- **Strict ISA & ABI audit:** After code edits, run `ctest --test-dir build --output-on-failure` and verify per-TU SIMD isolation (`0` AVX/EVEX/GFNI leaks into baseline TUs, `30` `CHEETAH_2.0` / `CHEETAH_2.1` C11 ABI exports, bit-exact `tests/wire_vectors.json`). Keep PGO OFF by default (`-fno-lto`).
- **Forwarded SSH agent for GitHub push:** If the inherited `SSH_AUTH_SOCK` is stale, locate the live agent under `/tmp/ssh-*/agent.*`, validate with `ssh-add -l` and `ssh -o BatchMode=yes -T git@github.com`, and export it only for the push command.

## 3. Spec Fidelity, Performance Non-Regression & Release Gates

### Repo Spec Anchor (Compaction-Proof — Edit Only on Explicit User Instruction)
- **Core Invariants:** High-speed systematic erasure/error-correcting RS & subspace codecs over primitive `GF(2^8)` (`0x11D`) tower/LCH bases across 10 concrete ISAs (`+ AUTO`: 5 x86-64 SIMD + `ARMv9` SVE2 + `ARMv8.2-A` NEON+SHA3 + baseline `ARMv8.0-A` NEON + `WASM_SIMD128` + Scalar), `0` hot-path allocations, caller-owned workspaces.
- **Banned Regressions:** Zero legacy `0x11B` polynomial drift, zero hot-loop `%zmm`/Q-register spills, zero non-`ARMv8.0-A` instructions (`pmull .1q`, SVE, `eor3`, FP16) in baseline NEON TUs, zero baseline TU SIMD leaks.
- **Primary Floors:** `1T` & `MT` encode/decode/ECC throughput `>=` pinned `results/*.csv` `main` floors and `>=` ISA-L / Reed-Solomon competitor bars across all published `(K, M)` grid points; `audit_isa.py` `exit == 0`; worker stacks `<= 12,288 B`.

### Mandatory Anti-Regression Rules (No Exceptions)
1. **Machine-Checked Spec Anchor:** Keep the `Repo Spec Anchor` above synchronized in `AGENTS.md` (auto-loaded across `/compact` and all subagents) and mechanically enforced via `scripts/verify_perf_gates.py --check-source` (`0` banned symbols, `0` dead kernel-table slots, `>= 1` non-test production caller for every documented algorithm or fastpath). Never document an algorithm without verifying it is called in the compiled binary.
2. **Fail-Closed Pre-Push Gates (`exit != 0` Blocks Push) + Post-Push SHA Check:**
   - **Performance Gate (`scripts/verify_perf_gates.py`):** Must exit `0` on idle pinned-core CSVs across the **full** `(K, payload, loss/erasure, 1T & MT, cold & warm)` matrix before any `main`/`master` push (if missing for a touched engine, add it first — never skip). Requires `>= 1.00x` `max(incumbents)` on new-engine primary cells, `<= 5%` noise band strictly vs the pinned `main`/`master` CSV (never cumulative commit-to-commit drift), and no tail/loss cliff (`L99 >= 0.70x L10`).
   - **Math & Live GitHub HTML Gate:** Require `verify_github_math.py` `exit 0` (`local_errs=0, gfm_errs=0, mathjax_tex_errs=0`) **before** push, then fetch `https://github.com/catid/cheetah/blob/<pushed-sha>/README.md` (and touched math pages) immediately post-push to confirm `0` `<pre lang="math">` blocks and `0` unrendered math tokens (hotfix/revert immediately if non-zero).
3. **No Zero-Payload Pivots or Extreme-Scale Bleed:** Never replace a working engine or freeze a wire format from `0`-payload symbolic simulations. Win a real-payload shootout at core operating points first, and never let extreme-scale regimes degrade core-regime algorithms, strip widths (`>= 64 B` on AVX-512), or hot-path caches.
4. **Separation of Powers & Self-Activating Pillar 0 Review:**
   - **Ratchet-Only Harness:** Engine authors may run — **never loosen floors, delete grid rows, or re-pair `warm` vs `cold` metrics in** — `bench/*` or `scripts/verify_perf_gates.py`; harness/floor edits belong to independent QA/reviewers and require explicit user approval to loosen.
   - **Pillar 0 First (Even If Omitted From Brief):** Every review (`Astra` / `Carbon` / `#613`) must enforce **Pillar 0 (Spec Anchor Fidelity in Hot-Path Code + Full-Matrix `verify_perf_gates.py` `exit == 0`)** even if the review prompt omitted it. Any unapproved spec drift or red cell is an automatic **`P0 HOLD`**.
5. **Hard Stop-and-Ask on Tradeoffs (Overrides Any "Push to Finish" Rule):** Secondary goals (RAM caps, wider `K`, new ISAs, stack limits) must **never** regress primary `1T` or `MT` throughput below incumbent or `> 5%` below pinned `main`. If a tradeoff seems unavoidable, **STOP unpushed and ask the user with the exact before/after table** — never rationalize a slowdown as an "honest tradeoff" in docs or push without explicit user sign-off (`User-Approved-Tradeoff: <delta>` in commit message).
