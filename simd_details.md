# How Cheetah runs the same equations on many bytes

[SIMD architecture](#simd-architecture-and-kernel-design) · [Worked example](#1-which-bytes-go-in-a-vector) · [Multiplication](#2-how-do-you-multiply-a-vector-of-bytes) · [Matrix kernels](#3-how-can-one-load-feed-several-parity-rows) · [Planes](#4-where-do-the-parts-of-a-symbol-live) · [FFT](#5-what-does-a-vector-butterfly-do) · [Cache](#6-how-much-fits-in-cache) · [Threads](#7-what-does-a-worker-own) · [Dispatch](#8-which-instructions-can-run) · [Checks](#9-how-do-we-check-the-build)

## SIMD architecture and kernel design

Cheetah executes all four MDS engines (`DIRECT`, `GF256_LCH`, `PHILCH16`, `PHILCH32`), incremental parity updates, syndrome solvers, and sub-block witness scrubbers across 10 runtime-dispatched ISA targets (`AVX512_GFNI`, `AVX2_GFNI`, `AVX512`, `AVX2`, `SSSE3`, `SVE2`, `NEON_SHA3`, baseline `NEON` + optional `PMULL` TU, `WASM_SIMD128`, `SCALAR`) with per-TU compiler flag isolation (`-fno-lto`), zero hot-path heap allocations, audited zero hot-loop vector spills (`verify_simd_spills.py`), and `≤ 12,288 B` worker call-chain stack ceilings (`verify_worker_stack.py`) ([cheetah_cpu.cpp](src/cheetah_cpu.cpp), [portable_codecs.cpp](src/internal/portable/portable_codecs.cpp)):

| Kernel Subsystem | Vector Instruction & Register-Blocking Design | Cache-Tiling, Tail & Threading Strategy | Source Anchor |
| --- | --- | --- | --- |
| **Constant- & dynamic-weight `GF(2⁸)` (`0x11D`) primitives** | **Fixed weight (`GFNI`):** `1` `VGF2P8AFFINEQB(..., 0)` applying the `64b`-packed `8 × 8` `0x11D` linear bit matrix across `32` or `64` bytes (note `AVX2_GFNI` outranks non-GFNI `AVX512` in auto-dispatch). **Dynamic weight (`GFNI`):** maps `0x11D ↔ 0x11B` via self-inverse affine map `p(X) → p(X+1)` (`0xFFAACC88F0A0C080`) around `VGF2P8MULB`. **Non-GFNI:** split-nibble `16 B` shuffles (`PSHUFB` / `VPSHUFB` / `TBL` / `SVE2` predicated table / `i8x16.swizzle`) or `vmull_p8` unreduced `16b` sum with single deferred reduction (`EOR3` on `NEON_SHA3` / `SVE2`) | Branchless inner loops; unaligned shard pointers supported natively with configurable `CheetahOptions.nt_policy` (`AUTO` / `OFF` / `ALWAYS`) enabling non-temporal streaming stores on `64 B`-aligned cold outputs | [gf256.hpp](src/internal/core/gf256.hpp), [split_nibble_tables.hpp](src/internal/portable/split_nibble_tables.hpp), [vec_ops_neon.hpp](src/internal/portable/vec_ops_neon.hpp), [kernels_sve2.cpp](src/internal/portable/kernels_sve2.cpp) |
| **Multi-row fused `DIRECT` & `update_parity` tiles** | `gf256_matmul_tile_wide` packs coefficients by input column, exploits border-ones (`Row0Ones` template specialization turns parity `0` and column `0` into pure XOR/copy), pairs consecutive inputs into `VPTERNLOGD` 3-way XORs, and bounds `rows × vectors_per_row ≤ 16` (`AVX512_GFNI`, e.g. `3 rows × 4 ZMM = 256 B/output`) or `≤ 12` (`AVX2_GFNI`, `3 × 2 YMM`) so zero accumulators spill | Reduces source read passes by `3×–4×` on encode/erasure-repair; `update_parity` fuses `4`-output delta MACs in `0 B` caller scratch (`U ≤ 4, R ≤ 64`) or `32`-delta × `4 KiB` cache strips | [regime0_kernels_avx512_gfni.cpp](src/internal/regime0/regime0_kernels_avx512_gfni.cpp), [regime0_kernels_gfni.cpp](src/internal/regime0/regime0_kernels_gfni.cpp), [parity_update.cpp](src/internal/shard_ec/parity_update.cpp) |
| **Radix-4 / Radix-8 register-fused LCH butterflies** | Holds `4` (`2` levels) or `8` (`3` levels, `12` butterflies) transform rows in registers across multi-level distance `(4, 2, 1)` splits (`X ← X ⊕ w·Y`, `Y ← Y ⊕ X`), pruning zero-input and unrequested-output branches and fusing inverse-FFT output XOR directly into the block-sum accumulator | Adaptive strip/tile sizing (`≤ 5/8` private L2 on single-thread `GFNI`, L3-shared budgets on MT, `32 × 1 KiB` or `16 × 2–4 KiB` L1/L2 caps on portable codecs, plus address-stride conflict avoidance) prevents `2ⁿ`-stride cache-set thrashing | [regime1_kernels_avx512_gfni.cpp](src/internal/regime1/regime1_kernels_avx512_gfni.cpp), [regime1_gf256_lch.cpp](src/internal/regime1/regime1_gf256_lch.cpp), [portable_codecs.cpp](src/internal/portable/portable_codecs.cpp) |
| **Packet-planar `PHILCH16` (`64 B`) & `PHILCH32` (`128 B`) tower kernels** | Groups `32` consecutive symbols into `32 B` contiguous byte planes (`[a₀][a₁]` in `64 B` packets; `[a₀][a₁][a₂][a₃]` for `[1, u, v, u·v]` in `128 B` packets). Executes `1 B` (`F₈`) and `2 B` (`F₁₆`, `3`-product Karatsuba) butterfly stages plane-wise without deinterleaving, and evaluates general `4 B` (`F₃₂`) inner products via **`7`-point Toom/evaluation accumulation** before a single inverse basis map | Short remainder tails expand/compact losslessly in bounded scratch (`shard_layout.hpp`) without misaligning planes; lock-free `PoolLeaseGuard` leases worker teams across disjoint byte strips with local-caller fallback under contention | [regime2b_kernels_avx512_gfni.cpp](src/internal/regime2b/regime2b_kernels_avx512_gfni.cpp), [regime2b32_kernels_avx512_gfni.cpp](src/internal/regime2b/regime2b32_kernels_avx512_gfni.cpp), [shard_layout.hpp](src/internal/core/shard_layout.hpp), [topology.hpp](src/internal/core/topology.hpp) |
| **`4`-lane `VAES` / `AES-NI` / `ARMv8-AES` sub-block witness kernels** | Splits each `64 B` sub-block chunk across `4` independent `128b` AES accumulators (`1` `512b` `VAES` instruction per `64 B`), folding into an ISA-invariant `16 B` sub-block witness tag | Runs at L1 memory bandwidth during background or on-read `4 KiB` sub-block scrubbing | [scrub_kernels_vaes.cpp](src/internal/scrub/scrub_kernels_vaes.cpp), [scrub_kernels_aesni.cpp](src/internal/scrub/scrub_kernels_aesni.cpp), [scrub_kernels_arm64_aes.cpp](src/internal/scrub/scrub_kernels_arm64_aes.cpp) |
| **Syndrome & monic subfield-projection `PHILCH16` root-location kernels** | Planar `GF(2¹⁶)` Berlekamp–Massey, fused `4`-output scale/XOR-compare checks, and zero-setup `consteval` monic `GF(2¹⁶) → GF(2⁸)` coset root location (`704 B` `GFNI` binary Taylor shift + `256`-point byte Horner; normal-basis cyclotomic-orbit `16 B` table lookups + singleton powers across `AVX512`, `AVX2`, `SSSE3`, `NEON` / `SVE2`, and `WASM_SIMD128`) | Evaluates monic `A₀(y)` across all `256` `GF(2⁸)` points in registers with `0` spills and `0 B` heap, filtering `≤ L` hits via `A₁(y) = 0` (`5 ≤ L ≤ 32`, `256 ≤ M ≤ 4,096`) | [shard_ec_kernels_avx512_gfni.cpp](src/internal/shard_ec/shard_ec_kernels_avx512_gfni.cpp), [shard_ec_kernels_gfni.cpp](src/internal/shard_ec/shard_ec_kernels_gfni.cpp), [philch16_fed8_tables.hpp](src/internal/portable/philch16_fed8_tables.hpp) |

*The sections below walk through the same vector operations step by step on a four-byte `4+3` stripe; skip them if the summary above is already clear.*

---

## 1. Which bytes go in a vector?

Take the [four data bytes](codec_details.md#2-where-do-the-weights-come-from) `11 22 33 44`, where three `DIRECT` parity rows give `44 5c 4a`. Read **down** the first numeric column below to see that stripe, and read **across** a row to see four adjacent bytes in one shard. Each column is an independent calculation.

| Shard | Offset 0 | Offset 1 | Offset 2 | Offset 3 |
| --- | --- | --- | --- | --- |
| Data 0 | `11` | `00` | `00` | `11` |
| Data 1 | `22` | `00` | `01` | `23` |
| Data 2 | `33` | `01` | `00` | `33` |
| Data 3 | `44` | `00` | `00` | `44` |
| **Parity 0** | `44` | `01` | `01` | `45` |
| **Parity 1** | `5c` | `5c` | `d9` | `85` |
| **Parity 2** | `4a` | `46` | `5c` | `16` |

At offset 1 only data shard 2 contributes. Its three weights are `01 5c 46`. At offset 2 only data shard 1 contributes, revealing `01 d9 5c`.

Offset 3 is the XOR of offsets 0 and 2. The middle parity row gives `5c ⊕ d9 = 85`. This is also how a one-byte [parity update](codec_details.md#5-how-much-work-does-one-write-take) works.

For a full 512-bit vector the kernel can do 64 such columns at once. A 256-bit vector spans 32 bytes and a 128-bit vector spans 16. Shorter tails take a separate path. An application can still send one byte or 923 bytes with a byte-field plan.

## 2. How do you multiply a vector of bytes?

Consider the weight `d9` in the middle row. We need the product of `d9` with every byte of data shard 1. The GFNI and byte-shuffle kernels implement the same linear map.

### With GFNI, use an eight-by-eight bit matrix

Multiplication by a fixed field element distributes over XOR. A byte has eight bits, so the products with the eight one-bit inputs tell us the product with **every** byte.

```text
input bit    01  02  04  08  10  20  40  80
d9 × bit     d9  af  43  86  11  22  44  88
```

For `22 = 02 ⊕ 20`, look up the two contributions. Their XOR is `af ⊕ 22 = 8d`. The GFNI affine instruction computes all eight output bits together for each byte.

[gf256.hpp](src/internal/core/gf256.hpp) transposes those eight products into bit masks. Mask `i` selects the input bits whose XOR gives output bit `i`. The instruction takes the masks in reverse byte order within a 64-bit word. For `d9` the packed word is `0x172e4a831122458b`.

The kernel repeats that word across the vector and uses `VGF2P8AFFINEQB` with an additive constant of zero. It needs one affine instruction for the whole fixed-weight product. Loads, coefficient preparation and accumulation are separate work.

<details>
<summary>Why does the code also mention 0x11B?</summary>

Cheetah represents field bytes modulo `0x11D`. The matrix above already includes that reduction. The hardware instruction for multiplying **two varying bytes**, `VGF2P8MULB`, uses `0x11B` internally.

The substitution `p(X) → p(X + 1)` interchanges the two polynomials. Applying it twice is the identity. The variable-product helper converts both operands, multiplies and converts back using the matrix `0xFFAACC88F0A0C080`. The public bytes stay in `0x11D` representation.

See [the field derivation](docs/math/01b-cauchy-and-tower-proofs.md) and the `gf256_mul_dyn_256` and `gf256_mul_dyn_512` helpers in [gf256.hpp](src/internal/core/gf256.hpp).

</details>

### With byte shuffles, split the input into two nibbles

A nibble holds four bits. Precompute two 16-byte tables for weight `w`, one for the low nibble and one for the high nibble in its original position.

```text
lo[i] = w · i
hi[i] = w · (i << 4)
w · x = lo[x & 15] ⊕ hi[x >> 4]
```

For `w = d9` and `x = 22`, read entry 2 from both tables. Again the result is `af ⊕ 22 = 8d`.

The [table builder](src/internal/portable/split_nibble_tables.hpp) prepares these values. Each vector shuffle selects a different entry for every input byte. The low and high results combine with XOR. On x86 the shuffle works within 16-byte groups, so wider vectors repeat the tables.

| Backend | How it selects or combines bytes |
| --- | --- |
| [SSSE3](src/internal/portable/vec_ops_ssse3.hpp), [AVX2](src/internal/portable/vec_ops_avx2.hpp), [AVX-512](src/internal/portable/vec_ops_avx512.hpp) | `PSHUFB` or its vector forms select low and high products. |
| [NEON](src/internal/portable/vec_ops_neon.hpp) | `TBL` selects bytes. Some kernels use polynomial products instead. |
| [NEON with SHA3](src/internal/portable/kernels_neon_sha3.cpp) | `EOR3` combines the accumulator and two contributions in one instruction. |
| [SVE2](src/internal/portable/kernels_sve2.cpp) | Predicated loads and stores, table lookups and polynomial products adapt to the current vector length. |
| [WebAssembly SIMD128](src/internal/portable/vec_ops_wasm_simd128.hpp) | `i8x16.swizzle` selects from 16-byte tables. |
| [Scalar](src/internal/portable/vec_ops_scalar.hpp) | The same field operations are available without a SIMD requirement. |

### Why can Arm postpone reduction?

An unreduced byte product is a polynomial of degree at most 14. It fits in 16 bits. Polynomial reduction distributes over XOR, so a dot product can accumulate several unreduced products and reduce their sum once.

The [NEON implementation](src/internal/portable/vec_ops_neon.hpp) can use `vmull_p8` for these byte products on baseline Armv8-A. The optional [64-bit polynomial multiply kernels](src/internal/portable/kernels_neon_pmull.cpp) live in their own translation unit. The two operations have different instruction requirements.

## 3. How can one load feed several parity rows?

Here is a simplified version of the `4+3` calculation. Each letter denotes a vector at the **same offset** in a different shard. All constants are hexadecimal.

```text
A = load(data[0])
P = A
Q = A
T = A

B = load(data[1])    P ⊕= B    Q ⊕= d9·B    T ⊕= 5c·B
C = load(data[2])    P ⊕= C    Q ⊕= 5c·C    T ⊕= 46·C
D = load(data[3])    P ⊕= D    Q ⊕= ac·D    T ⊕= 7b·D

store(P)    store(Q)    store(T)
```

The first column of the coefficient matrix is all ones, so one load initializes three accumulators. The first row is all ones, so its remaining work is XOR. The other two rows use six weighted products in total.

Computing three separate dot products would request twelve input vectors. This schedule requests four. Physical memory traffic depends on which loads hit in cache and how many row batches the matrix needs.

### How many rows fit?

The [AVX-512 GFNI kernel](src/internal/regime0/regime0_kernels_avx512_gfni.cpp) packs a tile's coefficients by input column. It can take two successive input vectors and combine both products with an accumulator using a three-input XOR. A template parameter removes the multiplication on the all-ones row.

One wide specialization handles three output rows at four vector offsets each. That uses 12 accumulators and covers 256 bytes per output. The corresponding [AVX2 GFNI specialization](src/internal/regime0/regime0_kernels_gfni.cpp) handles three rows at two offsets each, or 64 bytes per output.

| Byte matrix kernel | Limit in `gf256_matmul_tile_wide` |
| --- | --- |
| AVX-512 + GFNI | Rows × vectors per row ≤ 16 |
| AVX2 + GFNI | Rows × vectors per row ≤ 12 |

These limits leave registers for inputs, coefficients and temporary values. More rows can mean more reuse, but spilling partial sums to the stack adds loads and stores. The dispatcher selects a shape that fits the work left.

### Does recovery need a different multiplier?

No. For known losses, the decoder builds the [repair matrix](docs/math/01b-cauchy-and-tower-proofs.md) from the surviving indices. A row now produces a missing shard. A few erased positions can share the same source loads as in the encoder.

An overwrite uses one or more columns of the generator matrix. The update kernel reads a supplied XOR delta or forms it from the old and new bytes. It XORs the weighted contribution into the existing parity. No unchanged data shard is needed.

The [update dispatcher](src/internal/shard_ec/parity_update.cpp) can use a four-output multiply-accumulate kernel. The [workspace layout](src/internal/core/update_layout.hpp) needs no caller scratch for up to four changes and at most 64 parity shards. Larger updates can work in groups of up to 32 deltas and strips of up to 4 KiB. Query the plan for the actual space required.

## 4. Where do the parts of a symbol live?

In `PHILCH16`, one symbol is `a₀ ⊕ a₁·u`. A vector of the low parts and a vector of the high parts let the kernel work on 32 symbols without first separating interleaved pairs. Each contiguous run of like parts is a *plane*.

```text
Complete 64-byte packet, two-byte symbols
offset       0                     32                     64
             [ a₀ for 32 symbols  ][ a₁ for 32 symbols  ]

Complete 128-byte packet, four-byte symbols
offset       0             32            64            96            128
             [ a₀ × 32    ][ a₁ × 32    ][ a₂ × 32    ][ a₃ × 32    ]
basis           1             u             v             u·v
```

For a two-byte symbol, byte offsets 7 and 39 belong together. For a four-byte symbol, take offsets 7, 39, 71 and 103. The pattern repeats **within each packet**. The next packet begins with its own low plane.

The caller supplies ordinary contiguous shard bytes. The codec assigns them this meaning. All backends must agree on that assignment, even when the machine's vector width differs from 32 bytes.

### What does a two-byte multiplication cost?

For the fixed weight `w₀ ⊕ w₁·u`, prepare three byte multipliers. Each line below applies to whole byte vectors. The field relation is `u² = u ⊕ 20` in hexadecimal.

```text
p = a₀ · w₀
q = a₁ · (20 · w₁)
r = (a₀ ⊕ a₁) · (w₀ ⊕ w₁)

low  = p ⊕ q
high = p ⊕ r
```

The [two-byte kernels](src/internal/regime2b/regime2b_kernels_avx512_gfni.cpp) can specialize for the weight. If `w₁ = 0`, both planes use the same byte weight independently. No mixing between planes is needed. [The derivation](docs/math/01-reed-solomon-and-towers.md#how-many-byte-products-make-a-two-byte-product) shows where the cross terms went.

Four-byte symbols have two similar shortcuts. A byte weight acts on all four planes independently. A two-byte weight acts on the two pairs of planes independently.

For general four-byte inner products, selected [PHILCH32 kernels](src/internal/regime2b/regime2b32_kernels_avx512_gfni.cpp) use [seven evaluation values](docs/math/01b-cauchy-and-tower-proofs.md). Products at each point accumulate across inputs before the final conversion back to four planes. Seven byte products count only the pointwise work. Preparing inputs and converting outputs also cost instructions.

<details>
<summary>What happens to a short final packet?</summary>

The [tail helpers](src/internal/core/shard_layout.hpp) can expand a compact tail into a zero-filled packet and copy back just the caller's bytes. A six-byte two-plane tail has three low and three high bytes. Its first high byte moves from offset 3 to temporary offset 32.

For a four-plane tail of 80 bytes, the first 64 bytes contain four 16-byte planes. The last 16 contain four 4-byte planes. The helper appends each short plane to its matching long plane in scratch. It never interprets the input as four consecutive 20-byte planes.

Use the [layout rules](codec_details.md#6-how-do-the-bytes-fit-together) when splitting a large shard. A vector boundary inside a plane is a poor place to cut the wire format.

</details>

## 5. What does a vector butterfly do?

The additive FFT uses the [same two equations](docs/math/02-additive-fft-lch-basis.md#how-does-a-butterfly-split-a-polynomial) on every symbol in two rows. Load a vector from each row and use a common weight `w`.

```text
Forward                            Inverse
X ← X ⊕ w·Y                        Y ← Y ⊕ X
Y ← Y ⊕ X                          X ← X ⊕ w·Y
```

Read each column from top to bottom. The second line uses the new value from the first line. With `w = 00` the forward transform needs just the second XOR. The inverse needs just its first XOR.

The [byte FFT kernels](src/internal/regime1/regime1_kernels_avx512_gfni.cpp) include variants for a single valid input, a single requested output and a full pair. When the encoder knows a row is zero or an output is unused, it can avoid moving that row.

### Why combine levels?

In a radix-two transform, each level pairs rows a different distance apart. Running three levels as separate memory passes would store intermediate rows and load them again. A radix-eight kernel holds values for eight rows in registers through those three levels.

```text
Eight rows, one vector offset in each

distance 4      (0,4) (1,5) (2,6) (3,7)
distance 2      (0,2) (1,3) (4,6) (5,7)
distance 1      (0,1) (2,3) (4,5) (6,7)
```

Those are twelve butterflies. The arithmetic can simplify further for special weights. The inverse walks the dependencies in reverse order. Four-row kernels combine two levels when that better fits the field operations and registers.

For `192+64` the encoder can inverse-transform three data groups of 64 and accumulate their coefficients. A forward transform produces the parity group. The [block-sum proof](docs/math/03b-lch-decoding-proofs.md) explains why this works. Fused inverse-and-accumulate kernels can XOR directly into the running sum.

On a wider field, the [two-byte](docs/math/04-tower-lch-philch16.md) and [four-byte](docs/math/05-tower-lch-philch32.md) transforms classify weights by the smallest field that contains them. A group of three levels with only byte weights can use byte butterflies on every plane. A shifted group can require wider weights, even for a short transform.

## 6. How much fits in cache?

A **strip** is a consecutive range of byte offsets in a shard. A transform works on the same strip across many rows. A **tile** is those strips together. Its payload footprint is approximately `rows × bytes per strip`, plus any padding, weights and temporary buffers.

For 32 temporary rows, 1 KiB per row makes 32 KiB. Doubling the strip to 2 KiB doubles the working set. On a machine with 48 KiB of L1 data cache, those choices have very different consequences for the next butterfly pass.

| Example in the source | How the implementation limits the active data |
| --- | --- |
| [Portable byte FFT](src/internal/portable/portable_codecs.cpp) | One schedule caps 32 temporary rows at 1,024 bytes each. For 16 rows it uses a 2,048- or 4,096-byte cap depending on shard size. |
| [GFNI byte FFT](src/internal/regime1/regime1_gf256_lch.cpp) | For single-thread and shard-split work, a tile calculation targets five eighths of private L2. Parallel work also budgets for the threads sharing L3. A warm single-thread transform can use a smaller L1 target. |
| [Four-byte FFT](src/internal/regime2b/regime2b_tower_lch32.cpp) | The scheduler can group strided work in an L2 tile, then finish smaller transforms locally. It accounts for the number of active rows and the 128-byte packet layout. |

These are scheduling choices. The full stripe can be much bigger than any cache. Even a tile small enough by byte count can evict itself if many rows map to the same cache sets. This is why the [direct kernels](src/internal/regime0/regime0_kernels_avx512_gfni.cpp) also check address spacing and can change how they group sources.

### When should a store bypass the cache?

If the next operation reads the parity immediately, cached output can save a trip to memory. If a large output will sit unread while the encoder moves on, streaming stores can leave more room for inputs and temporary rows.

`CheetahOptions.nt_policy` accepts three settings. `CHEETAH_NT_AUTO` lets the implementation decide, `CHEETAH_NT_OFF` keeps ordinary stores and `CHEETAH_NT_ALWAYS` requests streaming stores on eligible output. The backend, operation, alignment and remaining length still matter.

Shard pointers may be unaligned. Aligning outputs to 64 bytes makes more streaming paths available. A non-null workspace pointer must be 64-byte aligned. See the [warm and cold measurements](docs/BENCHMARKS.md) for the difference buffer reuse can make.

## 7. What does a worker own?

For a long shard, two workers can operate on disjoint byte ranges of every row. Each can run the complete calculation for its range with private temporary storage. When there are few byte ranges, independent row groups or transform blocks can provide more work.

The [planner](src/cheetah.cpp) uses the allowed CPUs, cache topology, shard counts, thread request and size hint. A plan's thread count is a capacity. The scheduler can run a small job on fewer threads. The [pool](src/internal/core/topology.hpp) can include the calling thread in the work.

| Lifetime | Storage |
| --- | --- |
| Plan creation | Codec configuration, prepared constants and any worker pool the plan owns |
| One call | Caller-owned workspace for pointer tables, loss information, coefficient panels and temporary rows as needed |
| One worker | Its assigned ranges, temporary space, registers and bounded stack frames |

The native coding calls allocate no heap memory on the hot path. Plan creation, wrapper buffers and growing a C++ scratch object can allocate. To keep setup out of a loop, create the plan and [query scratch](docs/USAGE.md#how-much-memory-do-i-need) for the intended operations, length and update count ahead of time.

For example, [error correction](src/internal/shard_ec/shard_ec.cpp) can reuse the same workspace region for encoding, polynomial solving and repair when those temporary values are needed at different times. Information needed across the steps, such as the proposed indices, has separate storage.

### Can I share a plan?

Yes. Give concurrent calls separate scratch, writable shard buffers and reports. Keep a borrowed pool alive while any plan uses it. `PoolLeaseGuard` tries to claim an idle team with an atomic exchange. If none is free the caller can proceed locally. This avoids waiting for another call to release its workers.

The default options use one thread. Setting `num_threads = 0` requests automatic sizing. An explicit shared pool takes precedence. A size hint helps choose a schedule at plan creation. See the [multithreaded example](examples/multithreaded_example.cpp).

### Why measure the stack separately?

A zero-byte scratch requirement still allows local variables and registers. The [stack checker](scripts/verify_worker_stack.py) follows active call chains from worker and operational entry points. The limit is **12,288 bytes** for the audited chain. This is separate from the operating system's thread-stack reservation.

## 8. Which instructions can run?

Two decisions happen at plan creation. The [engine](codec_details.md#which-engine-runs) fixes the equations and byte layout. The [runtime dispatcher](src/cheetah_cpu.cpp) chooses how to evaluate them on the current machine. Use `cheetah_plan_engine` and `cheetah_plan_isa` to inspect the result.

There are ten concrete `CheetahCpuIsa` choices. `CHEETAH_ISA_AUTO` selects the first compiled and supported option in the applicable row, with `SCALAR` available as the fallback.

| Target | Preference order, omitting the `CHEETAH_ISA_` prefix |
| --- | --- |
| x86-64 | `AVX512_GFNI` → `AVX2_GFNI` → `AVX512` → `AVX2` → `SSSE3` → `SCALAR` |
| Arm | `SVE2` → `NEON_SHA3` → `NEON` → `SCALAR` |
| WebAssembly | `WASM_SIMD128` → `SCALAR` in a SIMD-capable build |
| Portable C++ | `SCALAR` |

For instance, automatic selection prefers AVX2 with GFNI to AVX-512 without GFNI. An unavailable explicitly requested ISA returns `CHEETAH_PLATFORM_UNSUPPORTED`. Use `cheetah_detected_isa()` to see the automatic choice before creating a plan.

<details>
<summary>What exactly does the CPU check cover?</summary>

On x86-64, CPUID reports instruction support. The AVX paths also check OSXSAVE and XCR0 for the saved register state. The AVX-512 paths require the AVX2 checks plus AVX-512F, DQ, BW and VL and support for saving mask registers and the extended vector state. The GFNI paths additionally check GFNI, BMI1, BMI2 and POPCNT. Native MSVC builds also require FMA, BMI1 and BMI2 for AVX2 and additionally CD, F16C and POPCNT for AVX-512.

On Arm, the SVE2 backend requires Advanced SIMD, SHA3, SVE and SVE2. NEON with SHA3 requires the SHA3 extension. The [portable factory](src/internal/portable/portable_codecs.cpp) can select optional polynomial multiply routines under `NEON` when the build and CPU support them.

For [WebAssembly](docs/USAGE.md#webassembly-from-node), select a module the runtime can load. A runtime without SIMD128 needs `cheetah_scalar.wasm`. It can reject a SIMD module during validation, before any C++ dispatcher runs.

</details>

### Is the inner loop branchless?

For a fixed shape, kernels such as the fused matrix multiply have no per-byte branch to choose an ISA or decide whether a bit contributes. A shuffle, affine map or XOR does the work in every lane. A compile-time choice such as `Row0Ones` removes tests from the arithmetic.

There are still branches for loop bounds, available rows, tails, loss patterns and scheduling. The plan selects the backend once. Kernel tables and specialized functions handle the different shapes within that backend.

### How do witness tags fit in?

The [scrubber](src/cheetah_scrub.cpp) selects its witness implementation separately. Where supported it can use [VAES](src/internal/scrub/scrub_kernels_vaes.cpp) on an AVX-512 plan, [AES-NI](src/internal/scrub/scrub_kernels_aesni.cpp) on x86 or [Arm AES](src/internal/scrub/scrub_kernels_arm64_aes.cpp). Scalar and WebAssembly plans use the scalar witness routine.

The four 16-byte pieces of a 64-byte input group feed four independent accumulators. One 512-bit VAES operation can process four 128-bit lanes. All implementations must produce the same [16-byte tag](docs/math/09-subblock-witness-scrub.md#what-goes-into-a-witness).

## 9. How do we check the build?

[CMake](CMakeLists.txt) sets instruction flags per translation unit. The baseline x86 code can run before feature detection. AVX2 + GFNI kernels use VEX encodings and stay independent of AVX-512. The baseline Armv8-A NEON files stay separate from SHA3, SVE2 and 64-bit polynomial multiply files.

Profile-guided optimization defaults to off. The build disables link-time optimization across these boundaries. Avoid global `-march=native` or `-mavx512f` flags, which can let the compiler use optional instructions in ordinary control code.

On x86-64 Linux, a shared release build lets the audit check both the instructions and the exported C functions. Run from the repository root.

```bash
cmake -S . -B build-audit -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build-audit --parallel
ctest --test-dir build-audit --output-on-failure
python3 -B tests/audit_isa.py build-audit --hooks-off --require-shared --check-linked-elfs
python3 -B scripts/verify_simd_spills.py build-audit
python3 -B scripts/generate_wire_vectors_oracle.py --verify --self-test
```

The [ISA audit](tests/audit_isa.py) inspects compiled objects and linked binaries. The [version map](cmake/cheetah.map) exposes 27 core functions under `CHEETAH_2.0` and three scrub functions under `CHEETAH_2.1`. The [wire oracle](scripts/generate_wire_vectors_oracle.py) checks the expected bytes in [wire_vectors.json](tests/wire_vectors.json).

<details>
<summary>How do I reproduce the worker-stack check with GCC?</summary>

Generate the compiler's stack-usage records in a separate build directory.

```bash
cmake -S . -B build-stack -DCMAKE_BUILD_TYPE=Release \
  -DCHEETAH_BUILD_TESTS=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DCMAKE_C_FLAGS=-fstack-usage -DCMAKE_CXX_FLAGS=-fstack-usage
cmake --build build-stack --parallel
python3 -B scripts/verify_worker_stack.py build-stack
```

The [spill checker](scripts/verify_simd_spills.py) answers a different question. It looks for vector registers saved and reloaded in hot loops. A function can stay under its stack limit and still pay for such spills.

</details>

---

[Scalar codec guide](codec_details.md) · [Math in five minutes](math.md) · [Mathematical reference](math_details.md) · [Benchmarks](docs/BENCHMARKS.md) · [API guide](docs/USAGE.md)
