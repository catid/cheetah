# Mathematical & Algorithmic Foundations of Cheetah-RS

> **Looking for a quick 5-minute overview?** Start with **[math.md](math.md)** (*Cheetah-RS Math in 5 Minutes*), then return here (`math_details.md`) for complete theorem statements and step-by-step proofs.

This document presents the **pure mathematical and algorithmic theory** behind **Cheetah-RS** from first principles. Every algebraic object, identity, theorem, and decoding algorithm is derived step by step, independent of CPU instruction sets, memory layouts, or implementation heuristics.

> **Companion engineering guide:** For 7-ISA SIMD realization (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARM64 NEON`, `Scalar`), planar wire formats, cache-hierarchy tiling, non-temporal store policies, Shard-EC workspace overlays, pure-(<i>K</i>, <i>R</i>) canonical wire dispatch, and the complete Code-to-Math source map, see **[code_details.md](code_details.md)**.

> **Why is Cheetah fast on every CPU?**  
> Cheetah's asymptotic and constant-factor speed comes from **finite-field tower algebra**, not from any single hardware instruction. By constructing GF(2¹⁶) and GF(2³²) as iterated Artin–Schreier quadratic towers over GF(2⁸) and pairing them with **Subfield-Collapsed Lin–Chung–Han Additive FFTs (`PhiLCH16` & `PhiLCH32`)**, Cheetah collapses the upper stages of large-codeword Reed–Solomon transforms—up to **<i>N</i> ≤ 16,777,216 (2<sup>24</sup>) shards**—into pure-GF(2⁸) and pure-GF(2¹⁶) arithmetic while confining full-GF(2³²) butterflies to at most <i>n</i> − 16 ≤ 8 inner stages on the canonical unshifted domain (<i>γ</i> = 0).

---

## Chapter Guide

Each chapter below is self-contained, fast-rendering in GitHub's browser viewer, and cross-linked to the global notation table and 7-ISA source map:

| Chapter | Sections | Core Theory & Headline Results | Read Time |
| :--- | :---: | :--- | :---: |
| **[01 — Reed–Solomon & Finite-Field Towers](docs/math/01-reed-solomon-and-towers.md)** | §1–§2 | Polynomial MDS recovery, Row-0/Col-0 Normalized Cauchy & <i>O</i>(<i>e</i><sup>2</sup>) Schechter inversion; GF(2<sup>8</sup>) ⊂ GF(2<sup>16</sup>) ⊂ GF(2<sup>32</sup>) Artin–Schreier towers, 1-XOR Frobenius, 3-mul Karatsuba & 7-point Toom-2.5 (Prop. 2.1). | ~10 min |
| **[02 — Additive FFTs & LCH Novel Basis](docs/math/02-additive-fft-lch-basis.md)** | §3.1–§3.4 | Why multiplicative radix-2 FFTs fail in char 2; GF(2)-subspace vanishing polynomials, byte Cantor chains, LCH novel basis, radix-2/4/8 & depth-1 𝔽<sub>4</sub> butterflies, zero-multiply formal derivative. | ~6 min |
| **[03 — Two-Profile Layouts & Quotient Repair](docs/math/03-lch-layouts-and-quotient.md)** | §3.5–§3.8 | Zero-`MidRateFull` HighRate/LowRate + Spillover Block-0 layouts, unified Algorithms 4 & 5 (Thm. 3.2), FWHT & Tang–Han–Chen locators, reduced quotient & pure-GF(2<sup>8</sup>) deferred-shear cropped IFFT (Prop. 3.1). | ~12 min |
| **[04 — 16-Bit Tower-LCH (`PhiLCH16`)](docs/math/04-tower-lch-philch16.md)** | §4.1–§4.2 | Subfield-Stage Maximization Theorem (Thm. 4.1): rank–nullity 8-stage upper bound, seam composition <i>s</i><sub>8+<i>r</i></sub> = <i>s<sub>r</sub></i> ∘ <i>s</i><sub>8</sub> (<i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1), and flat −2.0 byte-muls/B reduction. | ~4 min |
| **[05 — 32-Bit Tower-LCH (`PhiLCH32`) & `U^T` Cauchy](docs/math/05-tower-lch-philch32.md)** | §4.3–§4.7 | Scaling to <i>N</i> = 2<sup>24</sup> via symmetric `8 + 8 + (n − 16)` double subfield collapse (Thm. 4.2), quartic GF(2<sup>32</sup>) vs. cubic GF(2<sup>24</sup>) (16 ∤ 24), GF(2<sup>16</sup>)-subfield residuals, transposed product-tree inverse Cauchy <i>U</i><sup>⊤</sup> (Thm. 4.3). | ~9 min |
| **[06 — Shard-EC Duals & Fast Syndromes](docs/math/06-shard-ec-syndromes.md)** | §5.1–§5.4 | Bounded-distance MDS contract 2<i>e</i> + <i>s</i> ≤ <i>R</i> (Thm. 5.1), Syndrome-Only Equivalence <i>H<sub>P</sub></i> Syn = <i>H</i> <i>E</i> (Thm. 5.2), closed-form GRS duals across all code families, zero-multiply Cantor-to-Monomial extraction. | ~7 min |
| **[07 — Key-Equation Solvers & 2-Phase Repair](docs/math/07-shard-ec-solvers-and-repair.md)** | §6.1–§6.4 | Zero-silent-miscorrection & adversarial immunity within the bounded-distance radius 2<i>e</i><sub>true</sub> + <i>s</i> ≤ <i>R</i> (Thm. 6.1), shifted Forney key equation, Tiers 0–2 (<i>O</i>(1) Möbius ratio Prop. 6.1, narrow-prefix Hankel Prop. 6.2, Prefix-BM, Half-GCD), deterministic root finders, High-Rate Zero-Tail Degree Theorem (Thm. 6.2). | ~18 min |
| **[08 — Primary Literature & References](docs/math/08-references.md)** | §7 | Complete bibliography, DOIs, and arXiv/ePrint links (`#ref-as1927` through `#ref-wb1986`). | ~3 min |

### Suggested Reading Paths

1. **5-Minute Architectural Intuition:** Start with **[math.md](math.md)** for visual diagrams and plain-language summaries before diving into proofs.
2. **Erasure Coding & Fast Additive FFTs (`encode` / `decode`):** Read **[Ch. 1](docs/math/01-reed-solomon-and-towers.md)** (Normalized Cauchy & tower fields) → **[Ch. 2](docs/math/02-additive-fft-lch-basis.md)** (LCH novel basis & butterflies) → **[Ch. 3](docs/math/03-lch-layouts-and-quotient.md)** (Zero-`MidRateFull` layouts & deferred-shear quotient).
3. **Scaling to 65K & 16.7M Shards (`PhiLCH16` / `PhiLCH32`):** Read **[Ch. 1 (§2)](docs/math/01-reed-solomon-and-towers.md#2-binary-finite-fields--artinschreier-towers)** → **[Ch. 4](docs/math/04-tower-lch-philch16.md)** (8-stage `PhiLCH16` collapse) → **[Ch. 5](docs/math/05-tower-lch-philch32.md)** (`8 + 8 + (n − 16)` `PhiLCH32` double collapse & transposed `U^T` Cauchy).
4. **Silent Bit-Rot Detection & Self-Healing (`verify` / `locate` / `correct`):** Read **[Ch. 6](docs/math/06-shard-ec-syndromes.md)** (Syndrome-Only Equivalence & GRS duals) → **[Ch. 7](docs/math/07-shard-ec-solvers-and-repair.md)** (shifted Forney key equation, Tiers 0–2, deterministic root finders & Zero-Tail Degree Theorem).
5. **7-ISA SIMD Realization & Source Map:** Pair any chapter above with **[code_details.md](code_details.md)** (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX-512`, `AVX2`, `SSSE3`, `ARM64 NEON`, `Scalar`) and **[Ch. 8](docs/math/08-references.md)** (primary literature & DOIs).

> [!TIP]
> Every chapter in `docs/math/` carries **Prev / Chapter Index / 5-Min Overview / Next** navigation bars at the top and bottom, and refers back to the global **Notation & Conventions** table below.

---

### Notation & Conventions

To avoid symbol collisions across finite fields, additive FFTs, and error-correcting decoders, this document adheres to the following global conventions:

| Symbol | Meaning |
| :--- | :--- |
| <i>K</i>, <i>R</i>, <i>N</i> = <i>K</i> + <i>R</i> | Data shard count (<i>K</i> ≥ 1), parity shard count (<i>R</i> ≥ 0), and total codeword length <i>N</i>. |
| <i>S</i> | Shard length in bytes (processed lane-wise in lockstep across all <i>N</i> shards). |
| 𝔽<sub>2<sup><i>b</i></sup></sub> = GF(2<sup><i>b</i></sup>) | Binary finite field of extension degree <i>b</i> ∈ {8, 16, 32} and cardinality <i>q</i> = 2<sup><i>b</i></sup> (written GF(2<sup><i>b</i></sup>) in prose and 𝔽<sub>2<sup><i>b</i></sup></sub> in display equations). |
| <i>N</i><sub>par</sub> = 2<sup><i>n</i></sup>, <i>T</i> = 2<sup><i>t</i></sup>, <i>B</i> = <i>N</i><sub>par</sub> / <i>T</i> | Active LCH parent-domain size (dimension <i>n</i>), block size (dimension <i>t</i>), and block count <i>B</i> ≥ 2, indexed by `blk` ∈ {0, …, <i>B</i> − 1}. |
| <i>d</i><sub>gap</sub> | Block-0 spare slot count: <i>T</i> − <i>R</i> in HighRate, <i>T</i> − <i>K</i> in LowRate. |
| <i>ω<sub>i</sub></i> = <i>γ</i> ⊕ <i>v</i>(<i>i</i>), <i>ξ<sub>i</sub></i> | Parent-domain LCH evaluation points (index <i>i</i> ∈ [0, 2<sup><i>n</i></sup>), shift <i>γ</i>) and user-slot GRS points (<i>ξ<sub>i</sub></i> = <i>ω</i><sub>coord(<i>i</i>)</sub> on LCH; projective RAID-6's ∞ point has no affine parent coordinate). |
| <i>s<sub>j</sub></i>(<i>x</i>), <i>ρ<sub>j</sub></i>, <i>κ<sub>j</sub></i> | Monic vanishing polynomial on subspace <i>V<sub>j</sub></i>, evaluation constant <i>ρ<sub>j</sub></i> = <i>s<sub>j</sub></i>(<i>v<sub>j</sub></i>), and constant formal derivative <i>κ<sub>j</sub></i> = <i>s<sub>j</sub></i>′(<i>x</i>). |
| ℐ<sub>er</sub>, ℰ<sub>true</sub>, 𝒰 | Known erased indices (size <i>s</i>), unknown corrupted indices (size <i>e</i><sub>true</sub>), and combined dirty shard support $`\mathcal{U} = \mathcal{U}_D \cup \{K + r : r \in \mathcal{U}_P\}`$ (size <i>u</i> = <i>u<sub>D</sub></i> + <i>u<sub>P</sub></i>). |
| Λ(<i>X</i>), <i>σ</i>(<i>z</i>), <i>S̃</i>(<i>z</i>) | Monic forward locator Λ(<i>X</i>) = ∏(<i>X</i> − <i>ξ<sub>i</sub></i>), reciprocal key-equation locator <i>σ</i>(<i>z</i>) = ∏(1 ⊕ <i>ξ<sub>i</sub></i> <i>z</i>) with <i>σ</i>(0) = 1, and shifted modified syndrome <i>S̃</i>(<i>z</i>). |
| Algebraic conventions | Empty sums equal 0; empty products equal 1; 0<sup>0</sup> = 1 in formal power series; deg(0) = −∞; `xor` denotes bitwise integer XOR while ⊕ denotes field addition in characteristic 2. |

---

> **Start reading:** **[Chapter 1 — Reed–Solomon Erasure Coding & Artin–Schreier Finite-Field Towers →](docs/math/01-reed-solomon-and-towers.md)** (or jump to **[math.md](math.md)** for the 5-minute overview).
