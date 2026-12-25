> **Navigation:** [← Prev: Ch. 7b — Solvers & Root-Finder Proofs](07b-shard-ec-solvers-and-roots-proofs.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Chapter Index →](../../math_details.md)

# Chapter 8: Primary Literature, References & Lean 4 Formalization

> [!NOTE]
> **What you'll learn in this chapter (§7–§8):** Complete bibliographic citations, DOIs, and arXiv/ePrint identifiers for all primary papers cited across Chapters 1–7, plus the complete 38-theorem Lean 4 formalization inventory (`proofs/tower_lch_shard_ec/`).

---

## 7. Primary Literature & References

- <a id="ref-lch2014"></a>**LCH Novel Polynomial Basis (FOCS 2014):**
  Sian-Jheng Lin, Wei-Ho Chung, and Yunghsiang S. Han, *"Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes,"* IEEE 55th Annual Symposium on Foundations of Computer Science (**FOCS 2014**), pp. 316–325, 2014. [arXiv:1404.3458](https://arxiv.org/abs/1404.3458)
- <a id="ref-lch2016"></a>**LCH-FFT & Reed–Solomon Erasure Codes (IEEE TIT 2016):**
  Sian-Jheng Lin, Tareq Y. Al-Naffouri, Yunghsiang S. Han, and Wei-Ho Chung, *"Novel Polynomial Basis With Fast Fourier Transform and Its Application to Reed–Solomon Erasure Codes,"* IEEE Transactions on Information Theory, vol. 62, no. 11, pp. 6284–6299, 2016. [DOI: 10.1109/TIT.2016.2608892](https://doi.org/10.1109/TIT.2016.2608892)
- <a id="ref-it2026"></a>**Fast High-Rate & Low-Rate LCH Erasure Decoding (Algorithms 4 & 5, IEEE TIT 2026):**
  Chao Chen, Sian-Jheng Lin, Nianqi Tang, Yunghsiang S. Han, Suihua Cai, Leilei Yu, Zhongwei Li, Baoming Bai, and Bo Bai, *"Two Fast Erasure Decoding Algorithms for Reed–Solomon Codes Based on LCH-FFT,"* IEEE Transactions on Information Theory, vol. 72, no. 6, pp. 3784–3798, 2026. [DOI: 10.1109/TIT.2026.3685291](https://doi.org/10.1109/TIT.2026.3685291)
- <a id="ref-thc2026"></a>**Coset-Partitioned Vanishing Polynomials via FWHT (2026):**
  Nianqi Tang, Yunghsiang S. Han, and Chao Chen, *"Computing Vanishing Polynomials with Fast Walsh-Hadamard Transforms,"* 2026. [arXiv:2611.39008](https://arxiv.org/abs/2611.39008)
- <a id="ref-chen2026"></a>**Strided Characteristic-2 Additive FFT Polynomial Multiplication (IACR ePrint 2026/1588):**
  Ming-Shing Chen, Tun-You Chien, Chun-Ming Chiu, Cesare Huang, Han-Hsuan Lin, Chun-Tao Peng, and Bo-Yin Yang, *"Strided Frobenius Additive FFT and its Application to HQC,"* IACR Cryptology ePrint Archive, Paper 2026/1588, 2026. [ePrint 2026/1588](https://eprint.iacr.org/2026/1588)
- <a id="ref-cantor1989"></a>**Cantor Basis & Additive Polynomial Factorization:**
  David G. Cantor, *"On Arithmetical Algorithms over Finite Fields,"* Journal of Combinatorial Theory, Series A, vol. 50, no. 2, pp. 285–300, 1989. [DOI: 10.1016/0097-3165(89)90020-4](https://doi.org/10.1016/0097-3165(89)90020-4)
- <a id="ref-gm2010"></a>**Additive Fast Fourier Transforms over Binary Fields:**
  Shuhong Gao and Todd Mateer, *"Additive Fast Fourier Transforms Over Finite Fields,"* IEEE Transactions on Information Theory, vol. 56, no. 12, pp. 6265–6272, 2010. [DOI: 10.1109/TIT.2010.2079016](https://doi.org/10.1109/TIT.2010.2079016)
- <a id="ref-as1927"></a>**Artin–Schreier Extensions in Characteristic $`p`$ (1927):**
  Emil Artin and Otto Schreier, *"Eine Kennzeichnung der reell abgeschlossenen Körper,"* Abhandlungen aus dem Mathematischen Seminar der Universität Hamburg, vol. 5, pp. 225–231, 1927. [DOI: 10.1007/BF02952522](https://doi.org/10.1007/BF02952522)
- <a id="ref-schechter1959"></a>**Closed-Form $`O(e^2)`$ Cauchy Matrix Inversion (1959):**
  Samuel Schechter, *"On the Inversion of Certain Matrices,"* Mathematical Tables and Other Aids to Computation (*Mathematics of Computation*), vol. 13, no. 66, pp. 73–77, 1959. [DOI: 10.1090/S0025-5718-1959-0105798-2](https://doi.org/10.1090/S0025-5718-1959-0105798-2)
- <a id="ref-rs1960"></a>**Original Reed–Solomon Codes:**
  Irving S. Reed and Gustave Solomon, *"Polynomial Codes over Certain Finite Fields,"* Journal of the Society for Industrial and Applied Mathematics (J. SIAM), vol. 8, no. 2, pp. 300–304, 1960. [DOI: 10.1137/0108018](https://doi.org/10.1137/0108018)
- <a id="ref-leopard"></a>**Leopard-RS (API Heritage & Reference Benchmarks):**
  Christopher A. Taylor (`catid`), *Leopard-RS: Fast $`O(N \log N)`$ Reed–Solomon Erasure Correction*, [github.com/catid/leopard](https://github.com/catid/leopard).
- <a id="ref-forney1965"></a>**Erasures-and-Errors Key Equation & BCH Decoding:**
  G. David Forney, Jr., *"On Decoding BCH Codes,"* IEEE Transactions on Information Theory, vol. 11, no. 4, pp. 549–557, 1965. [DOI: 10.1109/TIT.1965.1053825](https://doi.org/10.1109/TIT.1965.1053825)
- <a id="ref-berlekamp1968"></a>**Berlekamp Key-Equation Algorithm:**
  Elwyn R. Berlekamp, *Algebraic Coding Theory*, McGraw-Hill, New York, 1968.
- <a id="ref-massey1969"></a>**Shift-Register Synthesis & LFSR Uniqueness:**
  James L. Massey, *"Shift-Register Synthesis and BCH Decoding,"* IEEE Transactions on Information Theory, vol. 15, no. 1, pp. 122–127, 1969. [DOI: 10.1109/TIT.1969.1054260](https://doi.org/10.1109/TIT.1969.1054260)
- <a id="ref-cz1981"></a>**Probabilistic & Trace-Splitting Polynomial Root Finding:**
  David G. Cantor and Hans Zassenhaus, *"A New Algorithm for Factoring Polynomials over Finite Fields,"* Mathematics of Computation, vol. 36, no. 154, pp. 587–592, 1981. [DOI: 10.1090/S0025-5718-1981-0606517-5](https://doi.org/10.1090/S0025-5718-1981-0606517-5)
- <a id="ref-wb1986"></a>**Welch–Berlekamp Rational Interpolation Decoding (1986):**
  Lloyd R. Welch and Elwyn R. Berlekamp, *"Error Correction for Algebraic Block Codes,"* U.S. Patent 4,633,470, December 1986.
- <a id="ref-montgomery1987"></a>**Simultaneous Batch Inversion (1987):**
  Peter L. Montgomery, *"Speeding the Pollard and Elliptic Curve Methods of Factorization,"* Mathematics of Computation, vol. 48, no. 177, pp. 243–264, 1987 (Section 10.3.1). [DOI: 10.1090/S0025-5718-1987-0866113-7](https://doi.org/10.1090/S0025-5718-1987-0866113-7)
- <a id="ref-vzgg2013"></a>**Half-GCD & Fast Polynomial Arithmetic:**
  Joachim von zur Gathen and Jürgen Gerhard, *Modern Computer Algebra* (3rd ed.), Chapter 11 (Algorithm 11.4, Fast Euclidean Algorithm), Cambridge University Press, 2013. [DOI: 10.1017/CBO9781139856065](https://doi.org/10.1017/CBO9781139856065)
- <a id="ref-gw2017"></a>**Linear-Subspace Dual Trace Repair for Reed–Solomon Codes (IEEE TIT 2017):**
  Venkatesan Guruswami and Mary Wootters, *"Repairing Reed-Solomon Codes,"* IEEE Transactions on Information Theory, vol. 63, no. 9, pp. 5684–5698, 2017. [DOI: 10.1109/TIT.2017.2702660](https://doi.org/10.1109/TIT.2017.2702660)
- <a id="ref-reid2026"></a>**Direct $`\mathbb{F}_{2^8}`$ SIMD & Incremental Parity-Update Kernel Optimizations:**
  Correspondence with Jeff Reid, 2026 (single-pass `R = 1, 2, 5, 7` GFNI & non-GFNI `AVX-512` matmuls, zero-spill `AVX2` `VPSHUFB` cache tiling, and register-hoisted read-modify-write parity updates).

---

## 8. Machine-Checked Lean 4 Formalization (`TowerLchShardEc`)

The companion Palomar formalization in **[proofs/tower_lch_shard_ec/](../../proofs/tower_lch_shard_ec/README.md)** ([manifest](../../proofs/tower_lch_shard_ec/formalization.yaml), [comparator](../../proofs/tower_lch_shard_ec/comparator.json)) mechanizes **38 proved theorems** and **12 complete core definitions** in Lean + Mathlib `v4.35.0-rc2` with zero solution `sorry`s, zero definition `sorry`s, no `native_decide`, standard axioms (`propext`, `Quot.sound`, `Classical.choice`), and multi-kernel verification reported across Lean, `nanoda`, and `con-ron`:

| Part | Count | Lean Declarations (`TowerLchShardEc.*`) & Mathematical Scope |
| :---: | :---: | :--- |
| **I** | 5 | `subspacePoly_monic_additive_and_deriv`, `subspacePoly_ker_and_prod`, `cantorChain_unit_normalized_and_independent`, `novelBasisPoly_degree_and_monic`, `subspace_stage_collapse_finrank_bound` (subspace vanishing, Cantor normalization, rank–nullity & affine-shift criterion). |
| **II** | 5 | `artinSchreier_irreducible_and_frobenius`, `phiLCH16_seam_and_subfield_collapse`, `phiLCH32_quartic_frobenius_and_W24_maps`, `phiLCH32_seam_and_double_subfield_collapse`, `canonical_0x11D_0x20_0x2000_tower_frobenius` (quadratic/quartic Artin–Schreier towers across $`\delta(\beta) \in \{u, u \oplus 1\}`$, canonical `0x11D` / $`\alpha = \mathtt{0x20}`$ / $`\beta = \mathtt{0x2000}`$ half-trace $`\delta(\mathtt{0x2000}) = u \oplus 1`$, $`s_j(V_n) \subseteq \mathbb{F}_{2^k} \iff n - j \le k`$, $`W_{24} = s_{16}^{-1}(\mathbb{F}_{2^8})`$, universal adjacent $`\mathbb{F}_4`$ pairing including seams $`j = 7, 15`$). |
| **III** | 5 | `mdsParityCheck_minWeight_iff`, `bounded_distance_mds_unique`, `multiLane_zero_silent_miscorrection`, `syndrome_only_equivalence`, `grs_dual_orthogonality_and_mds` (Singleton/MDS equivalence, bounded-distance uniqueness, multi-lane zero silent miscorrection, $`H_P \mathrm{Syn} = H E`$, affine GRS duality). |
| **IV** | 5 | `scaled_cauchy_single_error_moebius_inversion`, `shifted_forney_modified_syndrome_identity`, `shifted_forney_key_equation_and_forward_locator`, `degreeGradedBasis_top_coeffs_zero_iff`, `highRate_zero_tail_degree_iff` ($`O(1)`$ Möbius inversion, shifted Forney & padded reversal admitting zero points, High-Rate Zero-Tail equivalence). |
| **V** | 2 | `nonvacuous_tower_phiLCH16_and_phiLCH32`, `nonvacuous_shard_ec_moebius_and_zero_tail_gf256` (purely symbolic $`\mathbb{F}_{2^8}`$ non-vacuity witnesses). |
| **VI.A** | 3 | `schechter_normalizedCauchy_inv_and_merged_repair`, `normalizedCauchy_row0_col0_mds_and_dual_weights`, `shortened_punctured_mds_and_schur_rmw` (Schechter normalized-Cauchy inverse & merged repair, Row-0/Col-0 MDS & GRS dual weights, shortened/punctured MDS & sparse delta-RMW parity exactness). |
| **VI.B** | 3 | `lch_butterflies_f4_radix4_and_deferred_shear`, `novelBasis_zeroMul_formal_derivative`, `lch_block_sum_and_zero_padding_alg5_recovery` (radix-2/$`\mathbb{F}_4`$ radix-4 butterflies & deferred shear, zero-multiply LCH formal derivative, coset block-sum & zero-virtual-padding HighRate Alg 5 recovery). |
| **VI.C** | 4 | `pascal_shift_0x11D_0x11B_and_toom25_gf32`, `transposed_cauchy_recovery_and_char2_sq_norm`, `coupled_projection_check_overlap_ceiling`, `binary_subspace_group_loss_rank_reduction` (involutive Pascal `0x11D`/`0x11B` shift & 7-point Toom-2.5 over $`\mathbb{F}_{2^{32}}`$, transposed $`U^\top`$ Cauchy & 1-column squaring normalization, check-overlap ceiling, and $`(I \oplus \tau_g)^2 = 0`$ group-loss rank reduction). |
| **VI.D** | 3 | `narrow_prefix_annihilated_moments_and_hankel`, `multiLane_adversarial_fallback_step_and_prefix_retention`, `char2_frobenius_newton_and_subfield_gcd_split` (narrow-prefix stacked Vandermonde–Hankel uniqueness, multi-lane adversarial fallback support discovery & prefix retention, Frobenius Newton-reciprocal doubling, $`\mathbb{F}_{2^{32}}/\mathbb{F}_{2^{16}}`$ Subfield-GCD & trace root splitting). |
| **VII** | 3 | `gf16_closed_form_trace_repair_quotient`, `trace_repair_redundant_bit_finrank_bound`, `nonvacuous_gf256_trace_repair_192_64_h4_cut` (closed-form derivative-free $`\mathbb{F}_{2^4}`$ multi-erasure trace-repair quotient, `Module.finrank` helper transmission redundant-bit bound, and concrete zero-`native_decide` $`\mathbb{F}_{2^8}`$ `96`-dimensional `192 + 64, h = 4` `120`-shard cut witness). |

> **Formalization scope note:** The 38-theorem Lean suite certifies the algebraic theorems above and symbolic $`\mathbb{F}_{2^8}`$ existence witnesses. It does not verify C++ SIMD kernels, Stage-3 dual accumulation, concrete `0x11D` $`b_s`$ group-certificate matrices ([Ch. 5b §2](05b-philch32-transposed-cauchy-proof.md#sec-ch-t2-proof)), or hardcoded `0x11D` byte tables.

---

> **Navigation:** [← Prev: Ch. 7b — Solvers & Root-Finder Proofs](07b-shard-ec-solvers-and-roots-proofs.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Chapter Index →](../../math_details.md)
