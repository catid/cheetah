# 8. Which results can I check for myself?

For the `4+2` example, there are three different questions. Why do two surviving parity equations determine two missing data bytes? Does the implementation produce `44 83`? How fast does it run on a particular machine?

| Question | Where to check |
| --- | --- |
| Why is recovery unique? | [Distance argument](06-shard-ec-syndromes.md) and [Lean proof](../../proofs/tower_lch_shard_ec/TowerLchShardEc/ShardEcMds.lean) |
| Which bytes are stored? | [Worked example](../../codec_details.md#1-recover-two-bytes-by-hand), [runnable program](../../README.md#quick-start) and [wire vectors](../../tests/wire_vectors.json) |
| What does a throughput number measure? | [Benchmark methodology](../BENCHMARKS.md), [tables](../benchmark_tables.md) and [CSV files](../../results/) |

The [project manuscript](../papers/01_block_tower_storage_fec.tex) develops the storage and coding model. The papers below give the underlying results. The [implementation guide](../../simd_details.md) describes how the code uses them.

## Where does the mathematics come from?

### Polynomial codes and field arithmetic

<a id="ref-rs1960"></a>

**Polynomial interpolation.** I. S. Reed and G. Solomon, [Polynomial Codes over Certain Finite Fields](https://doi.org/10.1137/0108018), *J. SIAM* 8, 300–304 (1960). [Chapter 1](01-reed-solomon-and-towers.md) uses the fact that a degree bound limits the number of roots.

<a id="ref-schechter1959"></a>

**Cauchy matrices.** S. Schechter, [On the Inversion of Certain Matrices](https://doi.org/10.1090/S0025-5718-1959-0105798-2), *Mathematical Tables and Other Aids to Computation* 13, 73–77 (1959). [Chapter 1b](01b-cauchy-and-tower-proofs.md) includes the row and column factors for the systematic code.

<a id="ref-artin-schreier"></a>

**Quadratic extensions.** The Stacks Project, [Artin–Schreier extensions](https://stacks.math.columbia.edu/tag/09I7). In characteristic two the defining equation becomes $`w^2+w=\alpha`$. [Chapters 4](04-tower-lch-philch16.md) and [5](05-tower-lch-philch32.md) apply it twice to the byte field.

<a id="ref-montgomery1987"></a>

**Batch inversion.** P. L. Montgomery, [Mathematics of Computation 48, 243–264](https://doi.org/10.1090/S0025-5718-1987-0866113-7) (1987). The [generator column evaluator](../../src/internal/core/generator_column.hpp) shares a single inversion among multiple nonzero denominators.

### Additive transforms and erasure decoding

<a id="ref-cantor1989"></a>

**Binary subspaces.** D. G. Cantor, [On Arithmetical Algorithms over Finite Fields](https://doi.org/10.1016/0097-3165(89)90020-4), *Journal of Combinatorial Theory, Series A* 50, 285–300 (1989).

<a id="ref-gm2010"></a>

**Additive FFTs.** S. Gao and T. Mateer, [Additive Fast Fourier Transforms over Finite Fields](https://doi.org/10.1109/TIT.2010.2079016), *IEEE Transactions on Information Theory* 56, 6265–6272 (2010).

<a id="ref-lch2014"></a>

**The LCH basis.** S.-J. Lin, W.-H. Chung and Y. S. Han, [Novel Polynomial Basis and Its Application to Reed–Solomon Erasure Codes](https://arxiv.org/abs/1404.3458), [FOCS 2014](https://doi.org/10.1109/FOCS.2014.41), 316–325. [Chapter 2](02-additive-fft-lch-basis.md) builds a butterfly from the basis.

<a id="ref-lah2016"></a>

**Binary extension fields.** S.-J. Lin, T. Y. Al-Naffouri, and Y. S. Han, [FFT Algorithm for Binary Extension Finite Fields and Its Application to Reed–Solomon Codes](https://doi.org/10.1109/TIT.2016.2600417), *IEEE Transactions on Information Theory* 62, 5343–5358 (2016). [arXiv:1503.05761](https://arxiv.org/abs/1503.05761)

<a id="ref-lch2016"></a>

**Transform coding.** S.-J. Lin, T. Y. Al-Naffouri, Y. S. Han and W.-H. Chung, [Novel Polynomial Basis With Fast Fourier Transform and Its Application to Reed–Solomon Erasure Codes](https://doi.org/10.1109/TIT.2016.2608892), *IEEE Transactions on Information Theory* 62, 6284–6299 (2016).

<a id="ref-it2026"></a>

**Low- and high-rate recovery.** C. Chen, S.-J. Lin, N. Tang, Y. S. Han, S. Cai, L. Yu, Z. Li, B. Bai and B. Bai, [Two Fast Erasure Decoding Algorithms for Reed–Solomon Codes Based on LCH-FFT](https://doi.org/10.1109/TIT.2026.3685291), *IEEE Transactions on Information Theory* 72, 3784–3798 (2026). Compare Algorithms 4 and 5 with the [block derivations](03b-lch-decoding-proofs.md).

<a id="ref-thc2026"></a>

**Locator evaluation.** N. Tang, Y. S. Han and C. Chen, [Computing Vanishing Polynomials with Fast Walsh-Hadamard Transforms](https://arxiv.org/abs/2611.39008) (2026). [Chapter 3](03-lch-layouts-and-quotient.md) explains why a zero log-table entry can give the derivative at an erasure.

### Locating errors and checking a repair

<a id="ref-forney1965"></a>

**Known erasures.** G. D. Forney, Jr., [On Decoding BCH Codes](https://doi.org/10.1109/TIT.1965.1053825), *IEEE Transactions on Information Theory* 11, 549–557 (1965). See [removing an erasure at label zero](07-shard-ec-solvers-and-repair.md#how-do-we-remove-known-erasures).

<a id="ref-berlekamp1968"></a>
<a id="ref-massey1969"></a>

**Recurrences.** E. R. Berlekamp, *Algebraic Coding Theory*, McGraw-Hill (1968), and J. L. Massey, [Shift-Register Synthesis and BCH Decoding](https://doi.org/10.1109/TIT.1969.1054260), *IEEE Transactions on Information Theory* 15, 122–127 (1969).

<a id="ref-irs2009"></a>

**Interleaved codes.** G. Schmidt, V. R. Sidorenko and M. Bossert, [Collaborative Decoding of Interleaved Reed-Solomon Codes and Concatenated Code Designs](https://doi.org/10.1109/TIT.2009.2021308), *IEEE Transactions on Information Theory* 55, 2991–3012 (2009). [Chapter 7](07-shard-ec-solvers-and-repair.md#what-can-independent-errors-buy) distinguishes the equation count from the rank requirement.

<a id="ref-cz1981"></a>

**Polynomial factors.** D. G. Cantor and H. Zassenhaus, [A New Algorithm for Factoring Polynomials over Finite Fields](https://doi.org/10.1090/S0025-5718-1981-0606517-5), *Mathematics of Computation* 36, 587–592 (1981). [Chapter 7b](07b-shard-ec-solvers-and-roots-proofs.md) explains the binary trace split.

<a id="ref-vzgg2013"></a>

**Fast Euclidean reduction.** J. von zur Gathen and J. Gerhard, [Modern Computer Algebra](https://doi.org/10.1017/CBO9781139856065), third edition, Cambridge University Press (2013), chapter 11.

<a id="ref-gw2017"></a>

**Repair bandwidth.** V. Guruswami and M. Wootters, [Repairing Reed-Solomon Codes](https://arxiv.org/abs/1509.04764). The [trace repair proofs](../../proofs/tower_lch_shard_ec/README.md#what-does-the-trace-repair-bound-mean) address the dimension of information sent by helpers.

## Which results have Lean proofs?

The two Lean 4 projects advertise **44 theorems**. Each project keeps a separate statement file, a solution and an audit that compares them.

| Project | Count | Scope |
| --- | ---: | --- |
| [TowerLchShardEc](../../proofs/tower_lch_shard_ec/README.md) | 38 | Subspace polynomials, field towers, Cauchy inversion, transforms, distance, syndromes, locator and repair identities, trace repair |
| [SubBlockWitnessBounds](../../proofs/subblock_witness_bounds/README.md) | 6 | Conditional witness recovery, tag-only writes, ambiguity, suspect coverage, byte counts and a single-parity example |

The linked inventories give each theorem name, its source and build commands. The models leave implementation choices such as buffer validation, dispatch and register allocation to separate testing. The [scrub results](09-subblock-witness-scrub.md) require an explicit assumption about what the tags flag.

## Who contributed to the implementation?

<a id="ref-reid2026"></a>

Jeff Reid contributed ideas for processing several direct parity rows together and for updating parity in registers. See the [AVX-512 GFNI kernels](../../src/internal/regime0/regime0_kernels_avx512_gfni.cpp) and [AVX2 operations](../../src/internal/portable/vec_ops_avx2.hpp).

<a id="ref-leopard"></a>

Christopher A. Taylor's [Leopard](https://github.com/catid/leopard) and [Intel ISA-L](https://github.com/intel/isa-l) are among the implementations compared in the [benchmarks](../BENCHMARKS.md). Each comparison lists its own workload and units.

---

← [Solver and root proofs](07b-shard-ec-solvers-and-roots-proofs.md) · [All chapters](../../math_details.md) · [Sub-block scrubbing](09-subblock-witness-scrub.md) →
