# Mathematical & Algorithmic Foundations of Cheetah-RS

> **Looking for a quick 5-minute overview?** Start with **[math.md](math.md)** (*Cheetah-RS Math in 5 Minutes*), then return here (`math_details.md`) for complete theorem statements and step-by-step proofs.

This document indexes the **mathematical and algorithmic theory** behind **Cheetah-RS** from first principles. Every algebraic object, identity, theorem, and decoding algorithm is derived step by step, independent of CPU instruction sets or cache-blocking heuristics.

> **Companion engineering guide:** For 10-ISA SIMD realization (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARMv9 SVE2`, `ARMv8.2 NEON+SHA3`, `ARMv8.0 NEON`, `WASM_SIMD128`, `Scalar`), planar wire formats, cache-hierarchy tiling, non-temporal store policies, Shard-EC workspace overlays, pure-$`(K, R)`$ canonical wire dispatch, and the complete Code-to-Math source map, see **[code_details.md](code_details.md)**.

> **Machine-checked Lean 4 formalization:** Core algebraic theorems across Parts I–VII — **38 proved theorems** and **12 complete core definitions** with zero solution `sorry`s and no `native_decide` (Lean + Mathlib `v4.35.0-rc2`, multi-kernel verified via Lean, `nanoda`, and `con-ron` under standard axioms `propext`, `Quot.sound`, `Classical.choice`) — live in **[proofs/tower_lch_shard_ec/](proofs/tower_lch_shard_ec/README.md)** ([manifest](proofs/tower_lch_shard_ec/formalization.yaml)). *Scope boundary:* the formalization proves the algebraic theorems (including Schechter–Cauchy repair, LCH deferred shear & Alg 5, Pascal `0x11D`/`0x11B` shift & 7-point Toom-2.5, transposed $`U^\top`$ Cauchy, coupled-projection group-loss rank reduction, narrow-prefix Hankel, multi-lane fallback, Subfield-GCD root splitting, and closed-form $`\mathbb{F}_{2^4}`$ multi-erasure trace-repair & redundant-bit dimension bounds) plus symbolic $`\mathbb{F}_{2^8}`$ non-vacuity witnesses; it does not certify C++ SIMD kernels, Stage-3 dual accumulation, concrete per-mask `0x11D` $`b_s`$ group-witness matrices (Ch. 5b §2), or hardcoded `0x11D` byte tables.

---

## Chapter Guide

Every chapter below is kept compact (`< 22 KiB`) for fast GitHub MathJax rendering and cross-linked to the global notation table and 10-ISA source map:

| Chapter | Sections | Core Theory & Headline Results | Read Time |
| :--- | :---: | :--- | :---: |
| **[01 — Reed–Solomon & Towers](docs/math/01-reed-solomon-and-towers.md)** | §1–§2 | Polynomial MDS recovery, canonical AUTO dispatch, Normalized Cauchy & Schechter inversion, $`\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}`$ Artin–Schreier towers, 1-XOR Frobenius, 3-mul Karatsuba, 7-pt Toom-2.5 & NEON deferred reduction. | ~7 min |
| **[01b — Cauchy & Tower Proofs](docs/math/01b-cauchy-and-tower-proofs.md)** | §1–§2 Proofs | Step-by-step proofs of Theorem 1.1 (Schechter inversion & merged repair), Artin–Schreier irreducibility, and Proposition 2.1 (Toom-2.5 $`M_{\mathrm{rec}}`$ reconstruction & prepared amortization). | ~5 min |
| **[02 — Additive FFTs & LCH Basis](docs/math/02-additive-fft-lch-basis.md)** | §3.1–§3.4 | Why multiplicative radix-2 FFTs fail in char 2; $`\mathbb{F}_2`$-subspace vanishing polynomials, byte Cantor chains, LCH novel basis, radix-2/4/8 (7 twiddles / 12 products) & depth-1 $`\mathbb{F}_4`$ butterflies, zero-multiply derivative. | ~6 min |
| **[03 — Two-Profile Layouts & Quotient](docs/math/03-lch-layouts-and-quotient.md)** | §3.5–§3.8 | Zero-`MidRateFull` layouts, Theorem 3.2 (Alg 4/5), Stage-3 dual accumulation ($`T=16`$), single-pass $`T=16/64`$ decode, SIMD FWHT & Tang–Han–Chen locators, 8-way barycentric repair, reduced quotient, 256/512/1024-shard deferred shear & portable Step 4a. | ~8 min |
| **[03b — LCH Decoding Proofs](docs/math/03b-lch-decoding-proofs.md)** | §3.5–§3.8 Proofs | Full proofs of Lemma 3.1, Theorem 3.2 (Alg 5 & Dual Alg 4), Theorem 3.3 (Reduced Quotient), Theorem 3.4 (Cropped Bulk IFFT), Proposition 3.1 (Deferred Shear), and Portable Step 4a. | ~7 min |
| **[04 — 16-Bit Tower-LCH (`PhiLCH16`)](docs/math/04-tower-lch-philch16.md)** | §4.1–§4.2 | Subfield-Stage Maximization Theorem (Thm. 4.1): exact collapse $`s_j(V_n) \subseteq \mathbb{F}_{2^8} \iff n - j \le 8`$, seam composition ($`\rho_j = \kappa_j = 1`$), flat $`-2.0`$ byte-muls/B & general Radix-8 fusion. | ~4 min |
| **[05 — 32-Bit Tower-LCH (`PhiLCH32`)](docs/math/05-tower-lch-philch32.md)** | §4.3–§4.7 | Scaling to $`N = 2^{24}`$ via symmetric `8 + 8 + (n - 16)` double collapse (Thm. 4.2, $`W_{24} = s_{16}^{-1}(\mathbb{F}_{2^8})`$), quartic vs. cubic ($`16 \nmid 24`$), packed-64B two-level `256 -> 65,536` deferred shear, prepared Sub16/Toom-2.5/`StackLchDeferred` & $`U^\top`$ Cauchy (Thm. 4.3). | ~7 min |
| **[05b — `PhiLCH32` $`U^\top`$ Cauchy & Group-Loss Proofs](docs/math/05b-philch32-transposed-cauchy-proof.md)** | §4.7 Proofs | Complete 3-part proof of Theorem 4.3 ($`U^\top`$ recovery, 1-column char-2 squaring normalization, shift-interpolation symmetry), plus Check-Overlap Ceiling, rectangular $`(q/t + P/t) \times m`$ Binary Additive-Subspace Group-Loss Rank Theorem ($`(I \oplus \tau_g)^2 = 0`$), and per-mask `0x11D` $`b_s`$ group witnesses. | ~7 min |
| **[06 — Shard-EC Duals & Syndromes](docs/math/06-shard-ec-syndromes.md)** | §5.1–§5.4 | Bounded-distance MDS contract $`2e + s \le R`$ (Thm. 5.1), Syndrome-Only Equivalence $`H_P \mathrm{Syn} = H E`$ (Thm. 5.2), closed-form GRS duals across all wire families, zero-multiply Cantor-to-Monomial extraction. | ~7 min |
| **[07 — Shard-EC Solvers & Repair](docs/math/07-shard-ec-solvers-and-repair.md)** | §6.1–§6.4 | Zero-silent-miscorrection (Thm. 6.1), $`p=0`$-only upfront projection, shifted Forney key equation, Tiers 0–2 (Möbius, Narrow-Prefix Hankel, SIMD Prefix-BM `64/256/1024`, Prefix-HGCD `4096+`, Half-GCD), root-finder dispatch, Zero-Tail Degree Theorem (Thm. 6.2) & strip-major Path B. | ~8 min |
| **[07b — Solvers & Root-Finder Proofs](docs/math/07b-shard-ec-solvers-and-roots-proofs.md)** | §6.2–§6.4 Proofs | Full proofs of Prop. 6.2 (erase-annihilated stacked Hankel), Frobenius Newton-reciprocal doubling, closed-form char-2 cubic/quartic solvers, Subspace-GCD & Subfield-GCD ($`\mathrm{Frob}_{16}`$), basis-escape Cantor–Zassenhaus, and Theorem 6.2. | ~8 min |
| **[08 — References & Lean Formalization](docs/math/08-references.md)** | §7–§8 | Complete bibliography with DOIs/arXiv links (`#ref-as1927` through `#ref-wb1986`) and full 38-theorem Lean 4 formalization table. | ~4 min |
| **[09 — Sub-Block Witness Scrubbing & Singleton Bounds](docs/math/09-subblock-witness-scrub.md)** | §9 | `4 KiB` `AES128-MMO` sub-block witness tags (`0.39%` NVMe `4096+16 B`), beyond $`\lfloor R/2 \rfloor`$ unique recovery up to $`e_{\mathrm{data}} + e_{\mathrm{tag}} \le R`$, tag-only `0 B` data-rewrite theorem, Singleton $`R+1`$ converse, `0%`-tag Cross-LBA fallback, and `6` Zero-Mathlib Lean 4 theorems. | ~5 min |

### Suggested Reading Paths

1. **5-Minute Architectural Intuition:** Start with **[math.md](math.md)** for visual diagrams and plain-language summaries before diving into proofs.
2. **Erasure Coding & Additive FFTs (`encode` / `decode`):** **[Ch. 1](docs/math/01-reed-solomon-and-towers.md)** → **[Ch. 2](docs/math/02-additive-fft-lch-basis.md)** → **[Ch. 3](docs/math/03-lch-layouts-and-quotient.md)** (with full proofs in **[1b](docs/math/01b-cauchy-and-tower-proofs.md)** and **[3b](docs/math/03b-lch-decoding-proofs.md)**).
3. **Scaling to 65K & 16.7M Shards (`PhiLCH16` / `PhiLCH32`):** **[Ch. 1 (§2)](docs/math/01-reed-solomon-and-towers.md#2-binary-finite-fields--artinschreier-towers)** → **[Ch. 4](docs/math/04-tower-lch-philch16.md)** → **[Ch. 5](docs/math/05-tower-lch-philch32.md)** (and **[5b](docs/math/05b-philch32-transposed-cauchy-proof.md)**).
4. **Silent Bit-Rot Self-Healing (`verify` / `locate` / `correct` / `scrub`):** **[Ch. 6](docs/math/06-shard-ec-syndromes.md)** → **[Ch. 7](docs/math/07-shard-ec-solvers-and-repair.md)** → **[Ch. 7b](docs/math/07b-shard-ec-solvers-and-roots-proofs.md)** → **[Ch. 9](docs/math/09-subblock-witness-scrub.md)**.
5. **10-ISA SIMD Realization & Formal Verification:** Pair any chapter with **[code_details.md](code_details.md)** and **[Ch. 8](docs/math/08-references.md)**.

---

### Notation & Conventions

To avoid symbol collisions across finite fields, additive FFTs, and error-correcting decoders, this document adheres to the following global conventions:

| Symbol | Meaning |
| :--- | :--- |
| $`K, R, N = K + R`$ | Data shard count ($`K \ge 1`$), parity shard count ($`R \ge 0`$), and total codeword length $`N`$. |
| $`S`$ | Shard length in bytes (processed lane-wise in lockstep across all $`N`$ shards). |
| $`\mathbb{F}_{2^b}`$ | Binary finite field of extension degree $`b \in \{8, 16, 32\}`$ and cardinality $`q_{\mathbb{F}} = 2^b`$ (written $`\mathbb{F}_{2^b}`$ in equations; `GF(2^b)` in code). |
| $`N_{\mathrm{par}} = 2^n, T = 2^t, B = N_{\mathrm{par}} / T`$ | Active LCH parent-domain size (dimension $`n`$), block size (dimension $`t`$), and block count $`B \ge 2`$, indexed by $`\mathrm{blk} \in \{0, \dots, B - 1\}`$. |
| $`q = 2^\ell`$ | Cropped Block-0 subcoset / transform size ($`\ell \le t`$, $`q \le T`$), distinct from field cardinality $`q_{\mathbb{F}} = 2^b`$. |
| $`d_{\mathrm{gap}}`$ | Block-0 spare slot count: $`T - R`$ in HighRate, $`T - K`$ in LowRate. |
| $`\omega_i = \gamma \oplus v(i),\; \xi_i`$ | Parent-domain LCH evaluation points (index $`i \in [0, 2^n)`$, shift $`\gamma`$) and user-slot GRS points ($`\xi_i = \omega_{\mathrm{coord}(i)}`$ on LCH; projective RAID-6's $`\infty`$ point has no affine parent coordinate). |
| $`s_j(x),\; \rho_j,\; \kappa_j`$ | Monic vanishing polynomial on subspace $`V_j`$, evaluation constant $`\rho_j = s_j(v_j)`$, and constant formal derivative $`\kappa_j = s_j'(x)`$. |
| $`\mathcal{E},\; E = \lvert\mathcal{E}\rvert`$ | In erasure decoding (§3–§4): erased-plus-punctured parent coordinate set and its cardinality $`E`$. |
| $`\mathcal{I}_{\mathrm{er}},\; \mathcal{E}_{\mathrm{true}},\; \mathcal{U}`$ | In Shard-EC (§5–§6): known erased indices (size $`s`$), unknown corrupted indices (size $`e_{\mathrm{true}}`$; scalar-column unknown support denoted $`E_{\mathrm{col}}`$), and combined dirty shard support $`\mathcal{U} = \mathcal{U}_D \cup \{K + r : r \in \mathcal{U}_P\}`$ (size $`u = u_D + u_P`$). |
| $`\Lambda(X),\; \sigma(z),\; \tilde{S}(z)`$ | Monic forward locator $`\Lambda(X) = \prod(X \oplus \xi_i)`$, reciprocal key-equation locator $`\sigma(z) = \prod_{\xi_i \ne 0}(1 \oplus \xi_i z)`$ with $`\sigma(0) = 1`$, and shifted modified syndrome $`\tilde{S}(z)`$. |
| Algebraic conventions | Empty sums equal $`0`$; empty products equal $`1`$; $`0^0 = 1`$ in formal power series; $`\deg(0) = -\infty`$; `xor` denotes bitwise integer XOR while $`\oplus`$ denotes field addition in characteristic $`2`$. |

---

## Credits & Foundational Prior Art

- **Lin, Chung, Han, Al-Naffouri, Chen, Tang, Cai, Yu, Li, Bai, et al.** — Novel polynomial basis LCH-FFT, fast erasure decoding, and FWHT vanishing polynomials (`FOCS 2014`, `IEEE TIT 2016`, `IEEE TIT 2026`, `arXiv:2611.39008`), plus **Chen, Chien, Chiu, Huang, Lin, Peng & Yang** (`IACR ePrint 2026/1588`).
- **Artin & Schreier** (`1927`), **Cantor** (`1989`), and **Gao & Mateer** (`2010`) — Artin–Schreier towers and additive FFTs over binary extension fields.
- **Schechter** (`1959`), **Reed & Solomon** (`1960`), **Forney** (`1965`), **Berlekamp & Massey** (`1968–1969`), **Cantor & Zassenhaus** (`1981`), **Welch & Berlekamp** (`1986`), **Montgomery** (`1987`), **Schmidt, Sidorenko & Bossert** (`2009`), and **von zur Gathen & Gerhard** (`2013`) — Cauchy inversion, bounded-distance and collaborative IRS decoding, batch inversion, and Half-GCD solvers.
- **Jeff Reid** (`Correspondence with Jeff Reid, 2026`) — Direct `GF(2^8)` kernel optimization insights (`R = 1, 2, 5, 7` single-pass GFNI, zero-spill AVX2 tiling, hoisted read-modify-write parity updates) and guarded Cantor `GF(2^16)` parity updates.
- **Christopher A. Taylor (`catid`)** — [Leopard-RS](https://github.com/catid/leopard) API heritage; **Intel Corporation** — [Intel ISA-L](https://github.com/intel/isa-l) Cauchy Reed–Solomon benchmark baseline. Full DOIs live in **[Ch. 8 — References](docs/math/08-references.md)**.

---

> **Start reading:** **[Chapter 1 — Reed–Solomon Erasure Coding & Artin–Schreier Finite-Field Towers →](docs/math/01-reed-solomon-and-towers.md)** (or jump to **[math.md](math.md)** for the 5-minute overview).
