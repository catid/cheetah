# Cheetah-RS Implementation & Code-to-Math Details (`v2.1.0`)

This document is the systems-engineering companion to **[math.md](math.md)**. Where `math.md` derives the CPU-agnostic finite-field algebra, additive FFT theorems, and error-correction proofs, **`code_details.md`** documents how Cheetah-RS `v2.1.0` realizes those algorithms in C++20/C11 across all **6 CPU ISAs**, planar memory layouts, cache-hierarchy tilings, non-temporal store policies, zero-allocation Shard-EC workspace overlays, and exact source files/symbols.

![Cheetah v2.1.0 Architecture](docs/charts/cheetah_architecture.png)

---

## Table of Contents

1. [Public Contract & Pure-`(K, R)` Wire-Invariant Dispatch](#1-public-contract--pure-k-r-wire-invariant-dispatch)
2. [Wire Formats, Planar Working Layouts & Precomputed Constant Tables](#2-wire-formats-planar-working-layouts--precomputed-constant-tables)
3. [Six-ISA CPU Dispatch, Build Isolation & SIMD Kernels](#3-six-isa-cpu-dispatch-build-isolation--simd-kernels)
4. [Cache-Hierarchy Blocking, NT Egress & Algorithmic Fastpath Crossovers](#4-cache-hierarchy-blocking-nt-egress--algorithmic-fastpath-crossovers)
5. [Shard-EC Execution Engine, Workspace Overlays & Repair Paths](#5-shard-ec-execution-engine-workspace-overlays--repair-paths)
6. [Complete Code-to-Math & Test/Vector Map](#6-complete-code-to-math--testvector-map)

---

## 1. Public Contract & Pure-`(K, R)` Wire-Invariant Dispatch

Cheetah strictly decouples **wire-format selection** (`resolve_canonical_auto_engine(K, R)` in [`src/cheetah.cpp`](src/cheetah.cpp)) from **runtime execution scheduling** (`select_native_dispatch` in [`src/cheetah.cpp`](src/cheetah.cpp)):

- **Pure-`(K, R)` Wire Invariance:** Under `CHEETAH_ENGINE_AUTO` (or any explicit engine override), the exact mathematical wire format depends **solely** on `(K, R)` and the selected engine—never on CPU architecture, active SIMD ISA (`AVX-512+GFNI`, `AVX2+GFNI`, `AVX2`, `SSSE3`, `ARM NEON`, `Scalar`), thread count, cache topology, or shard byte length `S`. Any stripe encoded on one machine decodes bit-identically on every other machine (verified against the 11 frozen `v2.0.0` golden wire vectors in [`tests/wire_vectors.json`](tests/wire_vectors.json)).
- **Wire-Neutral Runtime Scheduling:** When automatic threading is requested (`num_threads == 0`) for `N <= 65,536`, `select_native_dispatch` supplies four wire-neutral scheduling hints—thread count, parallel strategy, chunk size, and thread-pinning policy—after which plan construction (`src/cheetah.cpp`) applies the Direct single-CCD packing override when `K * shard_size_hint < 2 MiB`, while each engine codec independently selects wire-neutral stage radices, tile sizes, and non-temporal egress store policies.

### 1.1 Canonical `CHEETAH_ENGINE_AUTO` Wire Map

| Parameter Domain (`CHEETAH_ENGINE_AUTO`) | Canonical Engine | Frozen Wire Format & Theory Link |
| :--- | :--- | :--- |
| `R = 0` (`1 <= K <= 16,777,216`) | `NOOP_ZERO_RECOVERY` | Zero workspace and zero parity arithmetic (`resolved_engine = DIRECT` if `N <= 256` else `TOWER_LCH`; encode/decode validate non-null original pointers; decode returns `CHEETAH_NEED_MORE_DATA` if any original is `NULL`; `locate`/`correct` return `CHEETAH_UNSUPPORTED` on intact `R = 0` plans and `CHEETAH_NEED_MORE_DATA` if any original is `NULL`). |
| `N <= 256`, `R >= 1`, and (`R <= 4` or `K <= 4`) | `CHEETAH_ENGINE_DIRECT` | GF(2<sup>8</sup>) (`0x11B`): RAID-5 (`R = 1`), projective RAID-6 (`R = 2`, generator `0x03`), Row-0/Col-0 Normalized Cauchy (`R >= 3`). See [math.md §1.3](math.md#13-why-direct-ok-r-matrix-coding-hits-a-wall). |
| `N <= 256`, `R > 4`, and `K > 4` | `CHEETAH_ENGINE_GF256_LCH` | `Regime 1`, byte Cantor-8 (`cb8`), `γ = 0`, `gl8 = Id`, Two-Profile Zero-`MidRateFull` (+ Spillover Block-0). See [math.md §3.5](math.md#35-two-profile-zero-midratefull-layout-spillover-block-0-interpolation--unified-alg-4--alg-5). |
| `256 < N <= 65,536` and `1 <= R <= 2` | `CHEETAH_ENGINE_DIRECT` | GF(2<sup>16</sup>) (`α = 0x20`, 64 B planar): RAID-5 (`R = 1`), Row-0/Col-0 Normalized Cauchy (`R = 2`). See [math.md §1.3](math.md#13-why-direct-ok-r-matrix-coding-hits-a-wall). |
| `256 < N <= 65,536` and `R > 2` | `CHEETAH_ENGINE_TOWER_LCH` | `PhiLCH16`, `α = 0x20`, unit-normalized tower-16, `γ = 0`, 64 B planar, Two-Profile Zero-`MidRateFull`. See [math.md §4.1](math.md#thm-subfield). |
| `65,536 < N <= 16,777,216` and `R >= 1` | `CHEETAH_ENGINE_TOWER_LCH` | `PhiLCH32`, `α = 0x20`, `β = 0x2000`, unit-normalized `W_24` tower-24, `γ = 0`, 128 B planar (64 B wire granularity), `eff_cap` (`2^22` / `2^24`), Two-Profile Zero-`MidRateFull`. See [math.md §4.3](math.md#43-philch32-scaling-to-n--16777216--224-via-symmetric-8--8--8-double-subfield-collapse). |

- **Validation & Explicit Engine Ceilings:** Count validation runs first (`K == 0` or `K + R > 16,777,216` returns `CHEETAH_INVALID_COUNTS`). Explicit overrides remain available within their algebraic domains—`DIRECT` up to `65,536`, `GF256_LCH` up to `256`, and `TOWER_LCH` up to `16,777,216`—returning `CHEETAH_UNSUPPORTED` when valid counts exceed the requested engine's ceiling.
- **`4M` Wire-Compatible `effective_cap` (`PhiLCH32`):** To preserve 100% bit-exactness with Cheetah's original `4M` wire format while scaling up to `16,777,216`, `Regime2BTowerLCH32` sets its parent-bump capacity ceiling to:
  ```math
  \text{eff\_cap}(N) = \begin{cases} 2^{22} = 4{,}194{,}304 & \text{if } N \le 4{,}194{,}304, \\ 2^{24} = 16{,}777{,}216 & \text{if } 4{,}194{,}304 \lt N \le 16{,}777{,}216. \end{cases}
  ```
- **Public C11/C++20 Primitives & Atomicity ([`include/cheetah.h`](include/cheetah.h), [`include/cheetah.hpp`](include/cheetah.hpp)):**
  - `cheetah_plan_encode` / `cheetah_plan_decode_ex`: zero hot-path heap allocations; caller supplies 64-byte-aligned buffers (`CHEETAH_GRANULARITY = 64`) and reusable workspace (`cheetah_plan_workspace_bytes`).
  - `cheetah_plan_verify`: fused single-pass codeword-membership scrub across every engine (zero external syndrome matrix).
  - `cheetah_plan_locate`: strictly read-only on caller shard buffers (`const void* const*`, verified on `PROT_READ` pages), populating `CheetahErrorReport` and up to `max_locations` sorted corrupted shard indices in `[0, K + R)` (setting `CHEETAH_REPORT_TRUNCATED` when `num_errors > max_locations`).
  - `cheetah_plan_correct`: atomic **Verify-Then-Commit** self-healer for `e` unknown corruptions + `s` known erasures (`2e + s <= R`) provided caller inputs remain stable and all writable shard/recovery buffers, `out_report`, `error_indices`, and `workspace` are mutually disjoint and disjoint from every readable shard buffer, pointer array, and `CheetahPlan` (`include/cheetah.h`). On `CHEETAH_NEED_MORE_DATA` (`s > R`) or `CHEETAH_UNCORRECTABLE`, zero caller shard or recovery-destination bytes are modified (while `CheetahErrorReport`, if provided, still records failure diagnostics).

---

## 2. Wire Formats, Planar Working Layouts & Precomputed Constant Tables

### 2.1 Native Wire-Packet Granularity & Planar Layouts

All engines enforce `CHEETAH_GRANULARITY = 64` bytes on external shard buffers while storing multi-byte tower symbols in **planar byte-slice packets** that eliminate inner-loop byte-deinterleaving shuffles:

| Field & Engines | Native Packet Width <i>P</i><sub>pkt</sub> | Physical Byte Layout per Packet | Symbols / Packet |
| :--- | :---: | :--- | :---: |
| **GF(2<sup>8</sup>)** (`DirectGF8`, `Regime 1`) | `64 B` | `[64B bytes]` (contiguous 1-byte symbols) | `64` |
| **GF(2<sup>16</sup>)** (`DirectGF16`, `PhiLCH16`) | `64 B` | `[32B a0 \| 32B a1]` (32 low bytes followed by 32 high bytes; scalar packing `a0 \| (a1 << 8)`) | `32` |
| **GF(2<sup>32</sup>)** (`PhiLCH32`) | `128 B` | `[32B b0 \| 32B b1 \| 32B b2 \| 32B b3]` (4 planar 32-byte lanes) | `32` |
| **GF(2<sup>32</sup>) Terminal Tail** (`S % 128 == 64`) | `64 B` (final slice only) | `[16B b0 \| 16B b1 \| 16B b2 \| 16B b3]` (quarter-lane tail padded/unpadded at boundaries) | `16` |

- **512-Bit `AVX-512+GFNI` Wire Preservation:** The `v2.1.0` ZMM kernels process **two consecutive packets per iteration** (`128 B` = 64 symbols for `GF(2^{16})`, `256 B` = 64 symbols for `GF(2^{32})`) using in-register `vshufi64x2` repacks on block entry and exit—preserving the exact canonical 64 B / 128 B wire packets with **zero wire-format changes** vs. 256-bit and portable backends.
- **`TilePartition` Contract (`src/internal/shard_ec/shard_ec.cpp`):** Every scheduled `(abs_off, slice_bytes)` tile over an `S`-byte stripe enforces: (1) `abs_off % P_pkt == 0`, (2) every non-terminal slice satisfies `slice_bytes % P_pkt == 0`, and (3) only the terminal slice (`abs_off + slice_bytes == S`) may have `slice_bytes % 128 == 64` on 32-bit engines (`encode_slice_zero_null` consumes pre-validated slices directly). In Mode 1, `exec_tile = min(S, b_slice_min)` can split large stripes into multiple slices (`exec_tile < S`), while short terminal slices (`S < b_slice_min`, including small 32-bit tail stripes `S ∈ {64, 192, …, 4032}`) keep their full length `S` without rounding down.

<a id="twiddle-classes"></a>
### 2.2 All 15 Sparse `TwiddleKind` Classes in GF(2<sup>16</sup>) (`gf65536_tower.hpp`)

Using Cheetah's pre-folded Karatsuba constants `(K0, K1, K2) = (w0, α·w1, w0 ⊕ w1)` ([math.md §2.2](math.md#22-quadratic-artinschreier-tower-mathbbf_216--mathbbf_28uu2--u--alpha)), `TwiddleKind` in [`src/internal/core/gf65536_tower.hpp`](src/internal/core/gf65536_tower.hpp) partitions all 65,536 GF(2<sup>16</sup>) constants into 15 exact specialization classes (skipping multiplies whenever any of `K0, K1, K2 ∈ {0, 1}`):

| `TwiddleKind` | Locus in GF(2<sup>16</sup>) | Count | GF(2<sup>8</sup>) Muls / 2B | Extra XORs / 2B | Exact Output `(r0, r1)` |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Zero` | `w0 = 0, w1 = 0` | 1 | 0 | 0 | `(0, 0)` |
| `One` | `w0 = 1, w1 = 0` | 1 | 0 | 0 | `(a0, a1)` |
| `Subfield` | `w1 = 0, w0 ∉ {0, 1}` | 254 | **2** | **0** | `(a0·K0, a1·K0)` — **planes decoupled** |
| `ImaginaryUnitW1` | `w0 = 0, w1 = 1` | 1 | 1 | 1 | `(a1·K1, a0 ⊕ a1)` |
| `ImaginaryUnitK1` | `w0 = 0, w1 = α⁻¹` | 1 | 1 | 1 | `(a1, (a0 ⊕ a1)·K2)` |
| `Imaginary` | `w0 = 0`, other `w1` | 253 | 2 | 1 | `(a1·K1, (a0 ⊕ a1)·K2)` |
| `DiagonalUnit` | `w0 = w1 = 1` | 1 | 1 | 1 | `(a0 ⊕ a1·K1, a0)` |
| `DiagonalUnitK1` | `w0 = w1 = α⁻¹` | 1 | 1 | 1 | `(a0·K0 ⊕ a1, a0·K0)` |
| `Diagonal` | `w0 = w1`, other | 253 | 2 | 1 | `(p0 ⊕ a1·K1, p0)` |
| `UnitK0K1` | `K0 = 1, K1 = 1` | 1 | 1 | 2 | `s = a0 ⊕ a1; (s, a0 ⊕ s·K2)` |
| `UnitK1K2` | `K1 = 1, K2 = 1` | 1 | 1 | 2 | `p0 = a0·K0, r0 = p0 ⊕ a1; (r0, r0 ⊕ a0)` |
| `UnitK0` | `K0 = 1`, general | 253 | 2 | 3 | `s = a0 ⊕ a1; (a0 ⊕ a1·K1, a0 ⊕ s·K2)` |
| `UnitK1` | `K1 = 1`, general | 252 | 2 | 3 | `s = a0 ⊕ a1, p0 = a0·K0; (p0 ⊕ a1, p0 ⊕ s·K2)` |
| `UnitK2` | `K2 = 1`, general | 253 | 2 | 3 | `s = a0 ⊕ a1, p0 = a0·K0; (p0 ⊕ a1·K1, p0 ⊕ s)` |
| `General` | All other `w` | 64,010 | 3 | 3 | `s = a0 ⊕ a1; (p0 ⊕ p1, p0 ⊕ p2)` |
| **Total** | | **65,536** | | | |

### 2.3 GF(2<sup>32</sup>) `LinTw32` Folding & L1d-Resident `3 KiB` Point LUT (`PhiLCH32`)

- **Pre-Folded `LinTw32`:** In `PhiLCH32` (`regime2b_tower_lch32.cpp` / `r2b32_kernel_table.hpp`), every 32-bit twiddle is pre-folded into nested 3×3 Karatsuba GF(2<sup>8</sup>) constants (`9` byte-lane multiplies). Because canonical `β = α u = 0x2000`, pre-folding `Z1 = β W1` requires only two 256-byte LUTs (`alpha_mul_tbl` and `alpha_sq_mul_tbl`).
- **L1d-Resident `3 KiB` 3×8-Bit Evaluation Point LUT:** Instead of storing `2^24` 32-bit points (`64 MiB`), `PhiLCH32` stores three 256-entry tables spanning `basis_v[0..7]`, `basis_v[8..15]`, and `basis_v[16..23]` (`3 × 256 × 4 B = 3 KiB` in L1d, with `pt0[0] = γ`, `pt1[0] = pt2[0] = 0`):
  ```math
  \omega_{\text{idx}} = \mathrm{pt}_0[\text{idx} \mathbin{\&} \mathtt{0xFF}] \;\oplus\; \mathrm{pt}_1[(\text{idx} \gg 8) \mathbin{\&} \mathtt{0xFF}] \;\oplus\; \mathrm{pt}_2[(\text{idx} \gg 16) \mathbin{\&} \mathtt{0xFF}].
  ```
  Unshifted subspace points `ω_idx ⊕ γ` simply XOR out `γ`.

---

## 3. Six-ISA CPU Dispatch, Build Isolation & SIMD Kernels

### 3.1 Runtime CPU Detection & Strict Leaf Build Isolation

- **Runtime Probe (`src/cheetah_cpu.cpp`, `include/cheetah.h`):**
  - `CHEETAH_ISA_AVX512_GFNI` (`6`): verifies CPUID leaf 1 (`OSXSAVE`, `AVX`, `POPCNT`), `XCR0 & 0xE6 == 0xE6` (XMM + YMM + opmask `k0–k7` + `ZMM_Hi256` + `Hi16_ZMM`), and CPUID leaf 7 (`AVX512F`, `AVX512BW`, `AVX512VL`, `GFNI`, `AVX2`, `BMI1`, `BMI2`). Under MSVC (`/arch:AVX512`), `cheetah_cpu.cpp` additionally verifies leaf 7 `AVX512DQ & AVX512CD` to match MSVC's codegen floor 1:1.
  - Remaining public ABI enum values (`include/cheetah.h`): `CHEETAH_ISA_SCALAR` (`1`), `CHEETAH_ISA_SSSE3` (`2`), `CHEETAH_ISA_AVX2` (`3`), `CHEETAH_ISA_AVX2_GFNI` (`4`), and `CHEETAH_ISA_NEON` (`5`, via `getauxval` / mandatory AArch64 baseline).
- **CMake Leaf Isolation (`CMakeLists.txt`):**
  - All orchestration translation units (`cheetah.cpp`, `cheetah_cpu.cpp`, `shard_ec.cpp`, `portable_codecs.cpp`, `regime*_*.cpp`) compile at **strict baseline ISA** (`SSE2` on x86-64 via `-mno-avx -mno-avx2 -mno-gfni -mno-avx512f` or MSVC `/arch:SSE2`), preventing accidental AVX/EVEX instruction leakage before runtime dispatch.
  - **5 isolated pure-POD 512-bit leaf TUs** (`*_kernels_avx512_gfni.cpp`) compile on GCC/Clang with `-mavx512f -mavx512bw -mavx512vl -mgfni -mavx2 -mbmi -mbmi2 -mpopcnt -mno-avx512dq -mno-avx512cd -mno-avx512vbmi -mno-avx512vbmi2 -fno-exceptions` (explicitly disabling DQ/CD/VBMI/VBMI2 in codegen; MSVC uses `/arch:AVX512`). CI ELF disassembly audits (`FORBIDDEN_AVX512_EXT` in `.github/workflows/ci.yml`) additionally scan AVX-512 leaves for forbidden extension mnemonics (`vpclmul`, `vaes`, `vbmi`/`vbmi2`, etc.) and verify **0 EVEX instructions** in every lower-tier leaf.
  - **Zero-Regression Lower-Tier Isolation:** All 7 lower-tier x86 SIMD leaves (`kernels_ssse3.cpp`, `kernels_avx2.cpp`, and the 5 VEX `*_kernels_gfni.cpp` leaves) remain compiled at `-mno-avx512*` with zero code-path changes.
- **Dual Dispatch Architecture (`src/cheetah.cpp`):**
  - **Direct-call dual instantiation** for `Regime 0`, `Regime 1`, and `PhiLCH16`: three 5-line baseline-SSE2 wrapper TUs (`regime0_direct_avx512.cpp`, `regime1_gf256_lch_avx512.cpp`, `regime2b_tower_lch_avx512.cpp`) define `CHEETAH_INSTANTIATE_AVX512_GFNI 1` and `#include` the main engine `.cpp`, binding directly to kernel namespaces `r0_avx512_gfni`, `r1_avx512_gfni`, and `r2b_avx512_gfni` with zero indirect-call overhead.
  - **Pure-POD kernel tables** for `PhiLCH32` (`r2b32::r2b32_kernels_avx512_gfni()` / `r2b32_kernels_avx2_gfni()`) and `Shard-EC` (`get_shard_ec_kernels_avx512_gfni()` / `_gfni()` / `_avx2()` / `_ssse3()` / `_neon()` / `_scalar()`).

### 3.2 512-Bit `AVX-512+GFNI` Native Leaves (`v2.1.0`)

Across all 5 leaves, 32 architectural ZMM registers, 64-lane `vgf2p8mulb` (`19/64 = 0.297` ZMM multiply instructions/B at `PhiLCH32` `n = 24` vs. `0.594` YMM instructions/B on `AVX2+GFNI`), and 3-input `VPTERNLOGD(0x96)` eliminate inner-loop register spills:

1. **Direct (`regime0_kernels_avx512_gfni.cpp`):**
   - GF(2<sup>8</sup>): `gf256_matmul_tile_64B<Rows, Row0Ones>` (`Rows ∈ {12, 16}`), `gf256_matmul_tile_wide<Rows, Vecs, Row0Ones>` (`Rows = 8, 6` × 2 ZMMs; `Rows = 4, 3, 2, 1` × 4 ZMMs, up to 16 ZMM accumulators), plus `gf256_matmul_tile_32B_ymm` tail.
   - GF(2<sup>16</sup>): `gf65536_matmul_tile_128B<Rows, PlanarAltmap, Row0Ones>` (`Rows ∈ {1, 2, 3, 4, 6, 8}`, unpacking/repacking 2 × 64 B planar packets via `vshufi64x2` or interleaved `vpunpcklbw`/`vpunpckhbw`) plus `gf65536_matmul_tile_64B_ymm` tail.
   - All batched source loops (`kSourceBatch = 32`) govern column-0 zero-multiply preload with the single batch-local predicate `preload_src0 = (col0_is_ones && first_batch)` so subsequent batches (`j >= 32`) and general decode inverses (`col0_is_ones = false`) never skip source 0.
2. **Regime 1 (`regime1_kernels_avx512_gfni.cpp`):** 2×-unrolled 128 B/iter ZMM Radix-4 and Radix-8 (`16` row + `7` twiddle = `23/32` ZMMs, 0 spills), `VPTERNLOGD`, 2×64 B ZMM barycentric accumulators, and **direct** 64 B `_mm512_stream_si512` NT egress (`gf256_r{4,8}_fwd_to_ptrs_t`, 2× unrolled 128 B = 2 consecutive cache lines per destination—no `kStageB` L1 stack staging needed!).
3. **PhiLCH16 (`regime2b_kernels_avx512_gfni.cpp`):**
   - *Locator/FWHT:* fused 6-stage `dist = 1..32` mod-65535 FWHT over 64 `uint16_t` lanes in 2 ZMMs; 64 B `vptestmb` (`_mm512_test_epi8_mask`) coset occupancy scan + `vpcompressd` (`_mm512_mask_compressstoreu_epi32`) index compaction; single-pass ZMM 8×8 transpose across 32 cosets in `lch_eval_cosets32_gfni`.
   - *Subfield stages (GF(2<sup>8</sup>)):* 2×-unrolled 128 B/iter ZMM Radix-4 (`11/32` ZMMs) and Radix-8 (`23/32` ZMMs) with **direct** 64 B `_mm512_stream_si512` NT egress (`sub_r{4,8}_fwd_to_ptrs_512_t`, no `kStageB` L1 staging).
   - *Tower stages (GF(2<sup>16</sup>)):* 2-packet (`128 B` = 64 symbols) `vshufi64x2` planar repack once on entry / once on exit for Radix-2 and fused Radix-4 (`<= 18/32` ZMMs, 0 spills), plus 1..4-output ZMM barycentric accumulators.
4. **PhiLCH32 (`regime2b32_kernels_avx512_gfni.cpp`):** Complete native ZMM implementation (zero forwarding to AVX2): Tier 0 (`GF(2^8)`) 128 B/iter ZMM Radix-8 (`23/32` ZMMs); Tier 1 (`GF(2^{16})`) 128 B ZMM via 2× `vshufi64x2(0x44/0xEE)` + fused Radix-4 (`21/32` ZMMs); Tier 2 (`GF(2^{32})`) 2-packet 256 B/iter ZMM via 4× `vshufi64x2` unpack → 9-mul ZMM Karatsuba + `VPTERNLOGD(0x96)` → 4× `vshufi64x2` repack (+ 128 B 32-reg EVEX YMM tail); 512 B/iter (4-block) ZMM `lch_leaf5_planar`, ZMM `subproduct_batch32`, ZMM `mont_fwd_pass`/`mont_bwd_pass`, 256 B ZMM `LinTw32` barycentric MAC, and direct 64 B NT stores.
5. **Shard-EC (`shard_ec_kernels_avx512_gfni.cpp`):** 512-bit ZMM `xor_and_or_reduce` & `xor_cmp_or_reduce`; `vptestmb`/`vpcmpneqb` 64/128/256 B deterministic `first_nonzero_lane_gf{8,16,32}` scanners; 256 B/iter (2-packet) 9-ZMM-accumulator `project_dot_gf32_col_avx512` (peak `23/32` ZMMs, 0 spills, folding `α` and `β` once in the scalar epilogue, + 128 B 32-reg EVEX YMM tail); in-lane 4×4 256 B ZMM byte-plane transpose for `scale_gf32_interleaved_avx512` (0 cross-lane shuffles); and ZMM `scale_gf8` / `scale_gf16` / pointwise evaluation scalers.

### 3.3 256-Bit `AVX2+GFNI` Native Leaves (`*_kernels_gfni.cpp`)

- **Direct (`regime0_kernels_gfni.cpp`):** `gf256_matmul_tile_32B<Rows, Row0Ones>` (`Rows ∈ {8, 10, 12}`), `gf256_matmul_tile_wide<Rows, Vecs, Row0Ones>` (`Rows = 4, 3` × 2 YMMs; `Rows = 2, 1` × 4 YMMs), and `gf65536_matmul_tile_64B<Rows, PlanarAltmap, Row0Ones>` (`Rows ∈ {1, 2, 4, 5}`), sharing the `preload_src0 = (col0_is_ones && first_batch)` batch predicate.
- **L1-Staged 64 B NT Bursts (`regime1_kernels_gfni.cpp`, `regime2b_kernels_gfni.cpp`):** Because each 256-bit YMM holds only half a 64-byte cache line, fused `AVX2+GFNI` egress kernels accumulate outputs in L1-resident staging slices (`kStageB = 512 B`) and flush full 64-byte cache lines via paired 32 B `VMOVNTDQ` stores (with one `sfence` per parallel slice), avoiding partial-line write-combining splits.
- **Shard-EC (`shard_ec_kernels_gfni.cpp`):** `project_dot_gf32_col_128_gfni` uses 9 byte-plane YMM accumulators (`9` vs. `12` `vgf2p8mulb`, 0 spills), alongside 256-bit `scale_gf{8,16,32_interleaved}`, `xor_and_or_reduce`, `xor_cmp_or_reduce`, and `first_nonzero_lane_gf*`.

### 3.4 Portable 4-ISA Backends (`AVX2`, `SSSE3`, `ARM NEON`, `Scalar`)

Implemented via `PortableKernelImpl<Ops>` template instantiation parameterized on an ISA operations struct `Ops` (`src/internal/portable/portable_kernels_template.hpp` + `vec_ops_{avx2,ssse3,neon,scalar}.hpp` + `portable_codecs.cpp`):

- **Hoisted-Nibble `gf8_matmul_4out` (x86 & NEON Fallback):** On `AVX2` (`vpshufb`), `SSSE3` (`pshufb`), and the non-`PMULL` / ARMv7 `NEON` fallback (`vqtbl1q_u8`/`vtbl2_u8`), each source vector `x` is loaded once, split once into low and high 4-bit nibbles (`lo = x & 0x0F`, `hi = (x >> 4) & 0x0F`), and reused across up to 4 output accumulators (`acc0 ^= x` with zero table lookups when `row0_is_ones`), cutting source loads and nibble unpacks by 4×. On AArch64 `NEON`, `gf8_matmul_4out_t` instead uses `PMULL.8H` (`vmull_p8` / `vmull_high_p8`) with deferred `0x11B` reduction (below).
- **Linear-XOR Nibble Karatsuba:** Portable quadratic-tower kernels apply `lo(a ⊕ b) = lo(a) ⊕ lo(b)` and `hi(a ⊕ b) = hi(a) ⊕ hi(b)` to form the Karatsuba middle term `(a0 ⊕ a1) K2` with zero extra shift/mask instructions.
- **Register-Fused Radix-4:** `AVX2`, `SSSE3`, and AArch64 `NEON` execute 4-row register-fused `gf8_r4_fwd`, `gf8_r4_inv`, `gf8_r4_fwd_batch`, `gf8_r4_inv_batch`, and batched `tower_r2_fwd_planar`, `tower_r2_inv_planar`, `tower_r4_fwd_planar`, `tower_r4_inv_planar` (plus `_batch` variants) butterflies with zero register spills (32-bit `ARMv7` NEON executes `gf8_r4_fwd` as four radix-2 passes in 256-byte strips in `vec_ops_neon.hpp`).
- **ARM64 Baseline `PMULL.8H` + Deferred `0x11B` Reduction (`vec_ops_neon.hpp`):** Implements GF(2<sup>8</sup>), GF(2<sup>16</sup>), and GF(2<sup>32</sup>) multiplication using mandatory ARMv8-A 8-bit `PMULL.8H` (`vmull_p8` / `vmull_high_p8`—zero `+crypto` / `PMULL.1Q` extensions required!), deferring `0x11B` reduction across accumulated 15-bit products in matmul and Shard-EC kernels, paired with compile-time `+sha3`-guarded `EOR3` (falling back cleanly to two `VEOR` instructions when `+sha3` is absent, with precomputed `α^2` tables on `+sha3` / Apple Silicon builds).

---

## 4. Cache-Hierarchy Blocking, NT Egress & Algorithmic Fastpath Crossovers

### 4.1 Cache Tiling & `PhiLCH32` Strided L2 Staging

- **L2/L3 Tile Sizing:** `Regime 1` uses L2-targeted tiling; `PhiLCH16` uses L2-targeted tiling with a `512 B` `1T` L3-fallback floor and a `256 B` `ShardChunkParallel` floor, shrinking down to `64 B` when `S`, per-thread slice, or `l3_cap` requires it (`regime2b_tower_lch.cpp`).
- **Multi-Stage Strided L2 Staging Tiles (`plan_staged_top_windows` in `regime2b_tower_lch32.cpp`):** When cooperative `Regime2BTowerLCH32` runs on an eligible thread team (`ts >= 3 && ts != 4`) with `>= 16 KiB` staging capacity, an aligned active range, `top_q >= 6`, active slab bytes `>= max(32 MiB, L3_team / 2)`, and unstaged execution that would otherwise perform `>= 2` full-slab passes, the planner partitions the upper `g_total = top_q - q_bot >= 4` stages into `1..4` strided L2 staging windows (`StageWindow`, rejecting candidates if fewer than `16` runs fit per staging buffer or if more than `4` windows would be required). Each window gathers strided block rows into a compact L2-resident staging buffer, executes fused top-stage butterflies inside cache, and scatters back—eliminating repeated DRAM slab traversals on huge stripes while adding zero overhead to L3-resident stripes.
- **Bottom-Stage L1d Residency (`PhiLCH32`):** Because only `n - 16 <= 8` stages touch full GF(2<sup>32</sup>) arithmetic ([math.md §4.3](math.md#43-philch32-scaling-to-n--16777216--224-via-symmetric-8--8--8-double-subfield-collapse)), each 128 B planar pass covers at most `256 × 128 B = 32 KiB` of active butterfly rows—fitting inside a 32–48 KiB L1d cache—while dynamic `stage_tier_in_block` checks collapse low-shift blocks further into GF(2<sup>16</sup>) or GF(2<sup>8</sup>).

### 4.2 Automatic Non-Temporal Egress Thresholds (`effective_nt_for`)

To eliminate DRAM Read-For-Ownership (RFO) traffic on stripes that exceed cache without evicting cache-warm stripes, automatic NT egress activates for `S >= 256 B` (unless explicitly forced) with engine-specific boundaries:

| Engine | Automatic NT Boundary (`effective_nt_for`) | Egress Store Mechanism |
| :--- | :--- | :--- |
| **`Regime 1`** (`regime1_gf256_lch.cpp`) | `S >= ceil(L3_active / N)` (i.e., `N · S >= L3_active`) | `AVX-512+GFNI`: direct 64 B `_mm512_stream_si512`; `AVX2+GFNI`: `kStageB = 512 B` L1-staged 64 B `VMOVNTDQ` bursts; 1 `sfence` / slice. |
| **`PhiLCH16`** (`regime2b_tower_lch.cpp`) | **Strict** `S > floor(L3_active / N)` (i.e., `N · S > L3_active`, keeping exact-L3 stripes like `3072+1024 @ 64 KiB = 256 MiB` warm in L3) | `AVX-512+GFNI`: direct 64 B `_mm512_stream_si512`; `AVX2+GFNI`: `kStageB = 512 B` L1-staged 64 B `VMOVNTDQ` bursts; 1 `sfence` / slice. |
| **`PhiLCH32`** (`regime2b_tower_lch32.cpp`) | `S >= ceil(L3_active / N)` (`N · S >= L3_active`); cooperative staged executor separately gates `should_use_slab_nt` (`>= L3_team`) and `should_use_egress_nt` (`>= L3_team / 2`) | Direct 128 B streaming (`2× ZMM` on `AVX-512+GFNI` or `4× YMM` on `AVX2+GFNI`) to 64 B/32 B-aligned destinations; `sfence` at staged phase boundaries. |

### 4.3 Algorithmic Fastpath Crossovers & Dispatch Predicates

- **Depth-1 GF(4) Radix-4 vs. Cantor Radix-4:** `Radix4_DecoupledF4` is dispatched strictly when `(f4_omega[st] != 0) && (mu0 == 0 || is_subfield)` (capturing the 1-mul `mu0 = 0` coset and pure-subfield stages), while general non-subfield tower stages dispatch zero-spill `Radix4_Cantor` ([math.md §3.3](math.md#33-lch-butterflies-radix-2-cantor-radix-4-depth-1-mathbbf_4-radix-4-and-radix-8)).
- **Spillover Block-0 Static Solver (`Regime 1`, `PhiLCH16`, `PhiLCH32`):** Selects static Lagrange `Cauchy` whenever `d_gap <= kSpilloverCauchyMaxD` (`32`) and `rows * d_gap <= kSpilloverCauchyMaxEntries` (`131,072`, where `rows = R` in HighRate and `K` in LowRate; `d_gap = 1` reduces to pure XOR), and static size-`T` `MiniLCH` (`spill_mini_lam_surv`, `spill_mini_inv_lam_d`) otherwise.
- **1-Erasure Pure-XOR Fastpath (`has_zero_punctured`):** In `Regime 1` and `PhiLCH16`, when HighRate satisfies `has_spillover || (R == T)` or LowRate satisfies `has_spillover ? (K + R == N_par) : (T + R == N_par)`, a single lost shard bypasses FWHT/FFT completely via pure XOR (`raid5_xor_batch_avx2` across both VEX and `r*_avx512_gfni` namespaces). In `PhiLCH32`, the pure-XOR `bary32_xor_accum` path runs specifically inside HighRate dual-Lagrange dispatch (`decode_dual_lagrange`); LowRate single data-shard loss takes `decode_barycentric` when zero-spillover and `K >= 2, R >= 2` (falling back to clean-block parity recovery or Alg 4 otherwise).
- **4-Branch Coset-Partitioned Locator (`eval_locator_logs_impl` in `regime2b_tower_lch.cpp`, `N_par >= 64`):** Runs a single-pass size-32 coset occupancy scan (`scan_erased_cosets32_avx2` on AVX2+GFNI; 64 B `vptestmb` + `vpcompressd` on AVX-512+GFNI) and dispatches on parent-mask erasure count `E`:
  1. *Branch A (Dense Size-32 Cosets):* When `full32_cnt > 0`, signed residual `res_tot <= 32`, and work stays under FWHT budget, evaluates the `s_5 / κ_5` coset kernel (`coset32_phi_log`, or length-`N_par/32` FWHT via `coset32_phi_walsh` when `full32_cnt > 8`) plus `<= 32` signed residual updates (`pos_e`/`neg_e`), skipping untouched bulk cosets in HighRate mode.
  2. *Branch B (Direct XOR-Log Sum):* For tiny `E <= 12..24` (depending on HighRate vs. full mode and `T`/`N_par`), accumulates `subspace_log[i ^ e]` directly (`add_subspace_log_xor_avx2`).
  3. *Branch C (Tang–Han–Chen Polynomial Bridge, `eval_locator_logs_poly_bridge`):* Active when `E <= 512`, `B_loc = max(16, next_pow2(E)) <= min(512, N_par / 64)`, and `64 * B_loc` bytes of caller scratch are available when `B_loc > 64`; evaluates Λ on needed cosets and Λ′ strictly on dirty cosets in 32-coset planar batches (`lch_eval_cosets32_gfni`).
  4. *Branch D (L1-Blocked Mod-65535 FWHT):* General vectorized mod-65535 FWHT (`fwht_mod_65535_from_u8_avx2` fusing `dist = 1..16` on AVX2+GFNI, or 64-lane ZMM `dist = 1..32` on AVX-512+GFNI, with empty-tile pruning). *(Portable `PhiLCH16` uses a direct-sum fastpath for `E <= 16` or `N_par <= 16` in `portable_codecs.cpp` before full FWHT.)*
- **Zero-FWHT Barycentric & Dual-Lagrange Streaming:**
  - `Regime 1` (`kMaxBaryE = 12`, adaptive L1d strips `4 KiB` for `e_D <= 4`, `2 KiB` for `e_D > 4`) and `PhiLCH16` (`kMaxBaryE = 16`, strips `8 KiB` for `e_D = 1`, `4 KiB` for `2 <= e_D <= 4`, `2 KiB` for `e_D > 4`) stream 8-source batches into 1..4-output SIMD accumulators (`bary_accum_{1..4}_gfni` / `_gf8_gfni`), sustaining `1.0×` DRAM read traffic.
  - `PhiLCH16` gates planned decode via `should_use_direct_bary` (`use_planar && !has_gl8_conj && (e_D * K <= num_blocks * T * max(1, log2(T)))`), and one-shot decode via `should_use_direct_bary_oneshot`, adding a bytes-per-effective-worker (`bpt`) guard when `bpt < 256`: `4 * e_D * K <= num_blocks * T * max(1, log2(T)) * (1 + floor(bpt / 64))` so single-threaded `O(e_D K)` setup yields to the FFT cascade on tiny/many-thread shards (lost parities under `CHEETAH_DECODE_ALL` are restored by masked parity re-encode).
  - `PhiLCH32` (`regime2b_tower_lch32.cpp`) distinguishes `dual_eligible` (`1 <= E_total <= min(4, R)` on HighRate Spillover or zero-spillover `R == T`) from `dual_preferred` (rate, spillover, and recover-all criteria) before dispatching `decode_dual_lagrange`, and otherwise checks its zero-spillover `1..4` data-loss barycentric fastpath (`decode_barycentric`, gated on data-only decode or zero parity losses, using direct 32-bit `montgomery_batch_inv`).
- **Sparse-Block `w ⊕ 1` FFT (`fft_sparse_rec` / `fft_sparse_from_src`):** Recurses over sorted target index slices `[tb, te)` using `gf256_r2_fwd_lo_only_gfni` and `gf256_r2_fwd_lo_only_oop_gfni` (`Regime 1`) and `tower_r2_fwd_lo_only_gfni` and `tower_r2_fwd_lo_only_oop_gfni` (`PhiLCH16`)—left-only with `w`, right-only with raw `w ^ 1` compacting contiguously into `[off, off + half)`—handing off to fused Radix-4/Radix-8 once dense, and emitting directly at leaves (`cq == 0`).

---

## 5. Shard-EC Execution Engine, Workspace Overlays & Repair Paths

All Shard-EC orchestration lives in [`src/internal/shard_ec/shard_ec.cpp`](src/internal/shard_ec/shard_ec.cpp) and [`shard_ec.hpp`](src/internal/shard_ec/shard_ec.hpp), querying an immutable `ShardECWireDescriptor` from the resolved `IErasureCodec` (`src/internal/core/codec_api.hpp`).

### 5.1 Fused Zero-Buffer Verification (`cheetah_plan_verify`)

Every codec implements `verify_fused` with **zero external `R × v_tile` syndrome matrix**. Native and portable LCH codecs share `compute_verify_tile_cap` (`src/internal/core/codec_api.hpp`):

```math
v_{\text{tile\_cap}}(R, P_{\text{pkt}}, \text{slab\_rows}) := \max\!\left(P_{\text{pkt}},\; \left\lfloor \frac{\max\!\left(\lfloor 16\text{ MiB} / R \rfloor,\; \min\!\left(4096,\; \lfloor 256\text{ MiB} / \max(1, 2 \cdot \text{slab\_rows}) \rfloor\right)\right)}{P_{\text{pkt}}} \right\rfloor P_{\text{pkt}}\right).
```

Computed parity rows are compared against `recovery_data[]` via `xor_cmp_or_reduce` directly against the in-place transform slab (or small stack parity tile on `DirectGF8`/`DirectGF16`, using `8,192 B` chunks on native `DirectGF16` and `4,096 B` on portable Direct; `K = R = 1` compares `original_data[0]` directly). All `DirectGF8` shapes, `DirectGF16` (`K <= 1024`), all `PortableDirect*` codecs, and every `R = 1` RAID-5 engine across all 6 ISAs stage shifted pointers on the stack, report **`0 B`** verify workspace, and accept `(NULL, 0)` (native `DirectGF16` allocates a `K`-pointer workspace table when `K > 1024, R > 1`).

### 5.2 Dual Memory Policy (`TilePartition`) & Unified 4-Overlay Bump Allocator

`cheetah_plan_correct` and `cheetah_plan_locate` partition the `S`-byte stripe against a `cap_syn = 64 MiB` target (floored at 1 packet `P_pkt`, so `R · B_tile` exceeds `64 MiB` only when `R · P_pkt > 64 MiB`, e.g., balanced `2^24`):

```math
b_{\text{tile\_cap}}(R) := \max\!\left(P_{\text{pkt}},\; \left\lfloor \frac{\lfloor 64\text{ MiB} / R \rfloor}{P_{\text{pkt}}} \right\rfloor P_{\text{pkt}}\right), \qquad B_{\text{tile}}(R, S) := \min(S, b_{\text{tile\_cap}}(R)).
```

- **Mode 1 (1-Pass, `S <= b_tile_cap(R)`):** Computes `Syn` in scaled slices `b_slice_min = align_down(clamp(4 MiB / R, min(4096, b_tile_cap), b_tile_cap), P_pkt)` (skipping clean zero tiles and cost-model-gating speculative zero-write `verify_fused` on intact `s = 0` stripes so clean scrubs run at `1.0×` `verify` speed), solves once, runs full-stripe Verify-Only, and (`cheetah_plan_correct` only) commits into caller buffers (`cheetah_plan_locate` returns cleanly after Verify-Only without committing).
- **Mode 2 (Bounded-Workspace Packet-Tiled, `S > b_tile_cap(R)`):** Pass 1 certifies and unions global support across `B_tile` super-tiles (skipping clean tiles, verifying later dirty tiles against already-discovered global support before projecting, aborting atomically if `2 |E_global| + s > R`); `cheetah_plan_locate` returns cleanly after Pass 1, while `cheetah_plan_correct` runs Pass 2 replaying only dirty tiles via `encode_slice_zero_null` (zero-filling clean erased slices without re-reading data).
- **Unified Bump Allocator (`build_shard_ec_layout`):** Performs both sizing and 64 B-aligned carving with overflow checks into:
  - **Region A (Persistent across Mode-2 Pass 2):** `syn_buf`, `dirty_tile_bits`, `syn_ptrs`, `support_slot0..3`, `proj_cols`, `support_tables`, `hr_blk_offsets`, `hr_blk_items`.
  - **Region B (Mutually-Exclusive Overlays):** `max(Overlay 1 Tile Encode [live codec->workspace_bytes(B_tile)], Overlay 2 Solver, Overlay 3a Support Setup, Overlay 3b Sub-Tiled Repair)`.
  - **Total Workspace:** `max(Region A + Region B, verify_ws(S))` so speculative zero-write `verify_fused` never exceeds the caller workspace.

### 5.3 Projection, Deterministic Atomic Min-Lane Sync & Solver Thresholds

- **SplitMix64 Projection (`kProjSalt = 0x5EED1234`):** Projects dirty tiles into `P_0 = 4` columns in GF(2<sup>8</sup>) or `P_0 = 2` columns in GF(2<sup>16</sup>)/GF(2<sup>32</sup>) using aperiodic per-packet weights `μ(c, p)` (seeded from absolute packet index `c`, mapping `0 -> 1`). On GF(2<sup>16</sup>)/GF(2<sup>32</sup>), both `p = 0, 1` columns are computed eagerly together while the `p = 1` solve runs lazily (only if `s = 0` and `p = 0` found zero errors, or if Verify-Only finds a residual).
- **4-Step Atomic Min-Key Protocol (`1T == 64T` Determinism on `> 4 GiB` Shards):** Inside each tile (`B_tile <= 64 MiB ⇒ local_lane < 2^26 < 2^32`), Verify-Only: (1) initializes `std::atomic<uint64_t> tile_min_key{UINT64_MAX}`, (2) has each worker CAS-min `local_key = (uint64_t(local_lane) << 32) | uint32_t(sub_idx)` (relaxed load / release CAS, where `sub_idx` is the parity row `r` on Path A/C or the failing tail-coefficient index on Path B), (3) joins workers at the tile boundary, and (4) loads `best = tile_min_key.load(acquire)` to reconstruct `abs_lane = tile_base_lane + size_t(best >> 32)`.
- **Syndrome Extraction & Lazy Dual-Weight Cache (`ShardECModel::compute_grs_syndromes`):** For `R > 32` on LCH engines, runs Step 1 (`scale_gf{8,16,32_interleaved}` across all 6 ISAs for half-blocks `>= 64 B`), Step 2 (`c2m_blocked_inplace` / `m2c_blocked_inplace` dispatching contiguous spans to `kt->mem_xor` and parallelizing super-blocks above the parallel size gate), and Step 3 (reverse-order `s_k(X)` Laurent recurrence from `syn_slot0` into `out_S`). When `I_punc != ∅`, parity weights `v_{K+r}` are computed lazily on demand and cached in Overlay 2 across solver calls (cached for `R <= 32,768` in GF(2<sup>16</sup>)), costing zero plan RAM on clean stripes.
- **Exact Solver Tier Thresholds (`shard_ec.cpp`):**
  - *Unit-constant gamma tree (`build_gamma_product_tree`):* uses LCH-FFT when `R > 256 && s > 32`, schoolbook otherwise.
  - *Strided `y = x^2` product (`poly_mul_lch`):* active for `cap < full_len <= 2 * cap` using 5 temporary FFT slots (`TempFftSlots`); falls back to chunk-pair blocking above `2 * cap`.
  - *Tier 1.5 (`adaptive_prefix_berlekamp_massey` + `verify_key_eq_tail`):* `PolyArena`-backed checkpoints `P ∈ {64, 256, 1024}` (exiting early for `e <= 31, 127, 511`); tail verification uses scalar scan on GF(2<sup>8</sup>), when `tail_fmas <= 131,072`, or when `blk_sz <= lag + deg(σ)`; otherwise uses zero-padded overlap-save Cantor FFT, running chunk-parallel in stack-local `es_local[8192]` buffers when threaded, `blk_sz * sb <= 8192 B`, and `>= 4` chunks (else `fft.buf[0..1]`).
  - *Tier 1.75 (Prefix Half-GCD):* probes `P ∈ {4096, 16384, 65536, …}` while `P <= floor(R' / 3)` (active for `R' >= 12,288`).
  - *Tier 2 (Iterative Half-GCD):* explicit fixed stack `kMaxHgcdFrames = 24` (`<= ceil(log2(2^24 / 64)) + 1 = 19` max depth, zero recursion/heap allocs) with leaf degree `kHgcdLeafDeg = 64` inside fixed Overlay-2 budget `max(2, p0) * align64(M_syn * sb) + 20 * align64(R * sb) + 5 * align64(fft_sz * sb)`.
  - *Root Finders (`noexcept`, zero heap allocs):* `L = 1` via 3-LUT `cb8_inv` (rejecting `(r1 >> 24) != 0` in `PhiLCH32`); `L = 2` via 1/2/4 256-byte GF(2<sup>8</sup>) Artin–Schreier LUT lookups; `L >= 3` via Horner Chien for `N <= 256`, 32 deterministic SplitMix64 trials + basis-escape Cantor–Zassenhaus (schoolbook modular reductions) for `L <= 64`, and parallel input-pruned LCH-FFT for `L > 64` (pruning forced `DirectGF16` cosets via exact `cb8_fwd[hb] <= ((N - 1) >> 8)` to skip empty cosets without missing non-contiguous high-byte slots for `N > 512`).

### 5.4 Repair Path Selection, Sub-Tiling & Slab Lifecycle

Bounded sub-tile sizes: `r_tile_a = min(B_tile, max(P_pkt, 4096))`; `r_tile_bc = min(B_tile, align_down_pkt(clamp(16 MiB / (2T), 256, 65536)))`.

- **Path A (`u_D <= kPathAMaxTargets = 16` on LCH, or all `DIRECT` shapes):** Factors `G_sub^{-1}` once per support into `Region A.support_tables` (specialized `u_D = 0, 1` fastpaths, Gauss–Jordan for LCH across `u_D ∈ [2, 16]` and `DIRECT` for `u_D ∈ {2, 3, 4}`, and `O(u_D^2)` `cauchy_invert_direct` on normalized `DIRECT` for `u_D > 4`). Clean check rows compute on-the-fly via 64-row Montgomery `batch_inv` on LCH engines (or from a persistent Mode-2 check-row cache in unused `support_tables` tail / `hr_blk_items`).
- **Path B (`u_D > 16, R <= K`, `path_b_hr_verify_only_tile`):** Implements [Theorem 6.2](math.md#thm-zero-tail). At `u = R` (empty check tail), Verify-Only returns immediately with `out_slab1_ready = false` (0 IFFTs). For `u < R`, Verify-Only runs one `IFFT_0` per sub-tile; in Mode 1 with 1 sub-tile and `dirty_tile_count == 1`, Commit directly **reuses Slab 1 `z`** to emit dirty bulk data via sparse `FFT_blk(z)` (indexed by CSR `Region A.hr_blk_offsets` / `hr_blk_items`) and dirty Block-0 spillover/parity masks via `z'` + `FFT_0(z')` in Slab 2.
- **Path C (`u_D > 16, K < R`):**
  - *Clean-Block Shortcut:* Recovers `coeffs = IFFT_{blk*}(Syn_{blk*})` in **Slab 2** and `b0 = FFT_0(coeffs)` in **Slab 1**, verifying clean data, shortening/degree bounds, clean Block-0 spillover parities, and remaining bulk blocks while accumulating minimum `bad_lane` across both Block 0 and bulk blocks.
  - *2-Slab Streaming Alg 4 Fallback:* Runs strictly in 2 reusable `T × r_tile_bc` slabs with explicit **live-`b0` ordering**: while `b0` is still live in Slab 1, Verify-Only checks clean Block-0 spillover parities `b0[K + s] == Syn[bulk_r + s]` and Commit emits dirty data masks `b0[d]` and dirty Block-0 spillover parity masks `Syn[bulk_r + s] ^ b0[K + s]`; only **after** Block-0 emission does Slab 1 overwrite in-place with `coeffs = IFFT_0(b0)` and stream bulk parity blocks into Slab 2.

---

## 6. Complete Code-to-Math & Test/Vector Map

Every row links the mathematical derivation in [math.md](math.md) to exact searchable symbols, relative source files, and test/wire-vector coverage:

| Mathematical Concept (`math.md`) | Source File(s) | Key Searchable Symbols | Verification / Vectors |
| :--- | :--- | :--- | :--- |
| Base field GF(2<sup>8</sup>) (`0x11B`), trace, GF(4) ([§2.1](math.md#21-base-field-mathbbf_28-0x11b)) & internal `GL_8(GF(2))` helpers | [`src/internal/core/gf256.hpp`](src/internal/core/gf256.hpp) | `gf256_mul`, `gf256_inv`, `gf256_trace` | [`tests/cheetah_tests.cpp`](tests/cheetah_tests.cpp) |
| GF(2<sup>16</sup>) & GF(2<sup>32</sup>) Artin–Schreier towers, `φ_8`, Karatsuba, 15 `TwiddleKind` classes ([§2.2–2.3](math.md#22-quadratic-artinschreier-tower-mathbbf_216--mathbbf_28uu2--u--alpha)) | [`src/internal/core/gf65536_tower.hpp`](src/internal/core/gf65536_tower.hpp) | `kDefaultTowerAlpha`, `TwiddleKind`, `TowerTwiddle`, `tower_mul`, `tower_inv` | [`tests/cheetah_tests.cpp`](tests/cheetah_tests.cpp) |
| Row-0/Col-0 Normalized Cauchy Matrix + RAID-5 / RAID-6 ([§1.3](math.md#13-why-direct-ok-r-matrix-coding-hits-a-wall)) | [`regime0_direct.cpp`](src/internal/regime0/regime0_direct.cpp), [`regime0_direct_avx512.cpp`](src/internal/regime0/regime0_direct_avx512.cpp), [`regime0_kernels_gfni.cpp`](src/internal/regime0/regime0_kernels_gfni.cpp), [`regime0_kernels_avx512_gfni.cpp`](src/internal/regime0/regime0_kernels_avx512_gfni.cpp) | `gf256_matmul_tile_64B`, `gf256_matmul_tile_32B`, `gf65536_matmul_tile_128B`, `gf65536_matmul_tile_64B` | [`tests/wire_vectors.json`](tests/wire_vectors.json) (`DIRECT` shapes) |
| Native GF(2<sup>8</sup>) Zero-`MidRateFull` LCH-FFT (`Regime 1`, `N <= 256`) ([§3.5–3.7](math.md#35-two-profile-zero-midratefull-layout-spillover-block-0-interpolation--unified-alg-4--alg-5)) | [`regime1_gf256_lch.cpp`](src/internal/regime1/regime1_gf256_lch.cpp), [`regime1_gf256_lch_avx512.cpp`](src/internal/regime1/regime1_gf256_lch_avx512.cpp), [`regime1_kernels_gfni.cpp`](src/internal/regime1/regime1_kernels_gfni.cpp), [`regime1_kernels_avx512_gfni.cpp`](src/internal/regime1/regime1_kernels_avx512_gfni.cpp) | `effective_nt_for`, `fft_sparse_rec`, `bary_accum_4_gf8_gfni`, `gf256_r8_fwd_to_ptrs_t` | [`tests/wire_vectors.json`](tests/wire_vectors.json) (`GF256_LCH` shapes) |
| Subfield-Collapsed `PhiLCH16` (`N <= 65,536`), 4-branch locator, Tang–Han–Chen bridge ([§3.6](math.md#sec-3-6), [§4.1–4.2](math.md#thm-subfield)) | [`regime2b_tower_lch.cpp`](src/internal/regime2b/regime2b_tower_lch.cpp), [`regime2b_tower_lch_avx512.cpp`](src/internal/regime2b/regime2b_tower_lch_avx512.cpp), [`regime2b_kernels_gfni.cpp`](src/internal/regime2b/regime2b_kernels_gfni.cpp), [`regime2b_kernels_avx512_gfni.cpp`](src/internal/regime2b/regime2b_kernels_avx512_gfni.cpp) | `eval_locator_logs_impl`, `eval_locator_logs_poly_bridge`, `lch_eval_cosets32_gfni`, `sub_r8_fwd_to_ptrs_512_t`, `should_use_direct_bary_oneshot` | [`tests/wire_vectors.json`](tests/wire_vectors.json) (`TOWER_LCH` 16-bit) |
| Double-Subfield-Collapsed `PhiLCH32` (`N <= 16,777,216`), `3 KiB` LUT, Subproduct Tree + Montgomery Batch Inv ([§4.3–4.5](math.md#43-philch32-scaling-to-n--16777216--224-via-symmetric-8--8--8-double-subfield-collapse)) | [`regime2b_tower_lch32.hpp`](src/internal/regime2b/regime2b_tower_lch32.hpp), [`regime2b_tower_lch32.cpp`](src/internal/regime2b/regime2b_tower_lch32.cpp), [`regime2b32_kernels_gfni.cpp`](src/internal/regime2b/regime2b32_kernels_gfni.cpp), [`regime2b32_kernels_avx512_gfni.cpp`](src/internal/regime2b/regime2b32_kernels_avx512_gfni.cpp), [`r2b32_kernel_table.hpp`](src/internal/regime2b/r2b32_kernel_table.hpp) | `plan_staged_top_windows`, `decode_dual_lagrange`, `decode_barycentric`, `montgomery_batch_inv`, `subproduct_batch32`, `lch_leaf5_planar` | [`tests/wire_vectors.json`](tests/wire_vectors.json) (`TOWER_LCH` 32-bit) |
| Portable 4-ISA backends (`AVX2`, `SSSE3`, `ARM64 NEON PMULL.P8`, `Scalar`) ([§1.3](math.md#13-why-direct-ok-r-matrix-coding-hits-a-wall), [§4](math.md#4-subfield-collapsed-tower-lch-philch16--philch32)) | [`portable_codecs.cpp`](src/internal/portable/portable_codecs.cpp), [`portable_kernels_template.hpp`](src/internal/portable/portable_kernels_template.hpp), [`src/internal/portable/vec_ops_*.hpp`](src/internal/portable/) | `gf8_matmul_4out`, `gf8_r4_fwd`, `eval_locator_logs` | All host-available ISAs (6-ISA suite in [`tests/cheetah_tests.cpp`](tests/cheetah_tests.cpp)) |
| Pure-`(K, R)` canonical wire dispatch, CPUID/XCR0 detection & public API | [`include/cheetah.h`](include/cheetah.h), [`include/cheetah.hpp`](include/cheetah.hpp), [`src/cheetah.cpp`](src/cheetah.cpp), [`src/cheetah_cpu.cpp`](src/cheetah_cpu.cpp), [`CMakeLists.txt`](CMakeLists.txt) | `resolve_canonical_auto_engine`, `select_native_dispatch`, `cheetah_detected_isa` | [`tests/cheetah_tests.cpp`](tests/cheetah_tests.cpp), [`python/tests/test_cheetah_rs.py`](python/tests/test_cheetah_rs.py) |
| Shard-EC orchestrator: GRS duals, `c2m`/`m2c`, Prefix-BM/HGCD/Half-GCD, CZ root finder, Mode 1/2, Path A/B/C ([§5–6](math.md#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction)) | [`shard_ec.hpp`](src/internal/shard_ec/shard_ec.hpp), [`shard_ec.cpp`](src/internal/shard_ec/shard_ec.cpp), [`codec_api.hpp`](src/internal/core/codec_api.hpp) | `ShardECWireDescriptor`, `compute_verify_tile_cap`, `build_shard_ec_layout`, `compute_grs_syndromes`, `c2m_blocked_inplace`, `adaptive_prefix_berlekamp_massey`, `verify_key_eq_tail`, `build_gamma_product_tree`, `poly_mul_lch`, `path_b_hr_verify_only_tile` | [`tests/cheetah_tests.cpp`](tests/cheetah_tests.cpp) (Shard-EC suite) |
| Shard-EC 6-ISA leaf kernels (`verify`, lane scan, 9-plane projection, interleaved scaling) ([§5.4](math.md#54-om-log-m-log-log-m-zero-multiply-cantor-to-monomial-syndrome-extraction), [§6.1](math.md#61-linear-projection-heuristic--theorem-61-zero-silent-miscorrection--adversarial-immunity)) | [`shard_ec_kernels.hpp`](src/internal/shard_ec/shard_ec_kernels.hpp), [`shard_ec_kernels_gfni.cpp`](src/internal/shard_ec/shard_ec_kernels_gfni.cpp), [`shard_ec_kernels_avx512_gfni.cpp`](src/internal/shard_ec/shard_ec_kernels_avx512_gfni.cpp), [`portable_kernels_template.hpp`](src/internal/portable/portable_kernels_template.hpp) | `xor_and_or_reduce`, `xor_cmp_or_reduce`, `project_dot_gf32_col_avx512`, `project_dot_gf32_col_128_gfni`, `scale_gf32_interleaved_avx512`, `first_nonzero_lane_gf{8,16,32}` | [`tests/cheetah_tests.cpp`](tests/cheetah_tests.cpp) |
