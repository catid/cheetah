# How Cheetah Walks Through the Matrix (`code_details.md`)

Cheetah encodes `K` data shards `D[0..K-1]` (`S` bytes each, unpadded `S % g == 0`, `g ∈ {1, 2, 4} B`) into `R` systematic MDS parity shards `P[0..R-1]` (`N = K + R ≤ 2²⁴`). Over that **single codeword**, Cheetah runs `encode`, `O(U·R·S)` `update_parity`, `R`-erasure `recover`, `Shard-EC` (`2e + s ≤ R`), and `4 KiB` sub-block `scrub_extents` (`e ≤ R`).

Companion docs: **[README.md](README.md)** · **[math.md](math.md)** · **[math_details.md](math_details.md)** · **[USAGE.md](docs/USAGE.md)** · **[BENCHMARKS.md](docs/BENCHMARKS.md)**.

> **Density legend:** `·` skipped zero (`0` work/RAM) · `:` identity or pure `GF(2)` `XOR` (`0` muls) · `▓` subfield butterfly (`1B` `GF(2⁸)` or `2B` `GF(2¹⁶)` twiddle) · `█` full matrix or top-tower butterfly (`GF(2⁸)`, `GF(2¹⁶)`, `GF(2³²)`)

---

## 1. The Codeword Matrix & Block-Coset Grid (Sizes & Density)

Every operation evaluates `P = G · D` over `GF(2⁸) → GF(2¹⁶) → GF(2³²)` (`0x11D`). Purely from `(K, R)`, Cheetah represents `G` in one of two shapes:

1. **Direct Normalized Cauchy (`Regime 0` — `R ≤ 4` at `N ≤ 256`, or `R ≤ 2` at `N ≤ 65,536`):** Compact `R × K` matrix with row `0` and col `0` set to `1` (`:` pure `XOR`), reading each byte once.
2. **Factored Coset-Block `LCH` Grid (`Regimes 1 & 2` — `R ≥ 5` or `N > 65,536`, up to `2²⁴`):** **Never materializes `R × K`!** Places `N` shards onto `GF(2)`-linear coset blocks of width `T = nextpow2(min(K, R))`, fills unused tail blocks with `·` shortened zeros (`0` RAM/ops), and couples blocks via `T`-point `LCH` additive FFTs (`O(N log T)`).

```text
A. REGIME 0: DIRECT NORMALIZED CAUCHY  —  (K + R) × K Systematic Stack  (e.g. 10 + 4)

                     col 0        cols 1 .. K-1
                   +-------+---------------------------+     +-------+     +-------+
  Data rows (K)    |   :   |  ·    ·    ·    ·    ·    |     |  D_0  |     |  D_0  |
  (identity I_K,   |   ·   |  :    ·    ·    ·    ·    |     |  D_1  |     |  D_1  |
   untouched!)     |   ·   |  ·    :    ·    ·    ·    |     |  ...  |     |  ...  |
                   |   ·   |  ·    ·    ·    ·    :    |     | D_K-1 |     | D_K-1 |
                   +=======+===========================+  ×  +-------+  =  +=======+
  Parity row P_0   |   :   |  :    :    :    :    :    |                   |  P_0  | (XOR)
                   +-------+---------------------------+                   +-------+
  Parity P_1..R-1  |   :   | █████████████████████████ |                   |  P_1  |
  (Cauchy core)    |   :   | ██  1 / (x_r ⊕ y_j)  ████ |                   |  ...  |
                   |   :   | █████████████████████████ |                   | P_R-1 |
                   +-------+---------------------------+                   +-------+

B. REGIMES 1 & 2: FACTORED COSET-BLOCK LCH GRID  —  B = N_par / T Blocks of Width T
   HighRate layout (R <= K, T = nextpow2(R), e.g. 1,024 + 64 -> T = 64, 17 of 32 blocks)

   Block 0 [0..T-1]     Block 1 [T..2T-1]    ...  Block 16          Blocks 17..31 (tail)
  +--------------+----+--------------------+ ... +-----------------+--------------------+
  | P_0 .. P_R-1 | ·· |   D_0 .. D_T-1     |     | D_960 .. D_1023 | ·  ·  ·  ·  ·  ·   |
  |  (R parity)  |zero|    (T data)        |     |   (64 data)     | (960 shortened 0s) |
  +--------------+----+--------------------+ ... +-----------------+--------------------+
         ^                     |                         |             (0 RAM, 0 ops)
         +--- FFT_0(acc) <--- acc[0..T-1] = IFFT_1(B_1) ⊕ ... ⊕ IFFT_16(B_16)

   * Block-0 Spillover (200 + 50, T = 64): Block 0 holds [P_0..49 | D_192..199 | 6 zeros],
     tucking 8 overflow data shards into Block 0 so N = 250 stays in 1-byte GF(2^8)!

C. PLANAR PACKING PER SHARD  —  1 B Pointer Alignment, Zero Caller Padding
   GF(2^8)  (g=1B, 64B pkt):  [ 64 contiguous bytes ] ... + [ r_tail = 1..63 B ]
   GF(2^16) (g=2B, 64B pkt):  [ 32B lo | 32B hi ]     ... + [ h B lo | h B hi ] (2h B)
   GF(2^32) (g=4B, 128B pkt): [ 4 × 32B byte planes ] ... + [ 4 × h B split planes ]
```

| Stripe | Engine & Field | Matrix / Grid | `:` XOR | `▓` Subfield | `█` Full Field | `·` Skipped `0`s |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`10 + 4`** | `DIRECT` `GF(2⁸)` | `4 × 10` Cauchy | `32.5%` | — | `67.5%` (`8b`) | `0` |
| **`200 + 50`** | `GF256_LCH` `GF(2⁸)` | `T=64`, `B=4` (`8` spill) | Stage `0` | `6/6` stages (`8b`) | `0` multi-byte | `6 / 256` (`2.3%`) |
| **`1,024 + 64`** | `PHILCH16` `GF(2¹⁶)` | `T=64`, `17` of `32` blks | Stage `0` | `6/6` stages (`8b`!) | `0` (`2b` = `0`!) | `46.9%` of `2,048` |
| **`64 + 1,024`** | `PHILCH16` (`LowRate`) | `T=64`, `17` of `32` blks | Stage `0` | `6/6` stages (`8b`!) | `0` (`2b` = `0`!) | `46.9%` of `2,048` |
| **`1,048,576 + 64`** | `PHILCH32` `GF(2³²)` | `T=64`, `16,385 / 32,768` | Stage `0` | `6/6` stages (`8b`!) | `0` (`4b` = `0`!) | `50.0%` of `2²¹` |

*(Whenever `min(K, R) ≤ 256`, `log₂ T ≤ 8`, so **100% of every `T`-point block `IFFT`/`FFT` runs in stages `0..7` — multiplying planar `GF(2¹⁶)`/`GF(2³²)` buffers by `1B` `GF(2⁸)` twiddles `▓`**! Even at `min(K, R) = 65,536` in `PHILCH32`, stages `0..7` use `GF(2⁸)` `▓`, `8..15` use `GF(2¹⁶)` `▓`, and only `16+` need `GF(2³²)` `█`.)*

---

## 2. How Encoding Walks Through the Matrix (By Regime)

### 2.1 Regime 0 (`DIRECT`): Single-Pass Strip Sweep & `O(U·R)` Delta Update

Workers split `[0, S)` into L1/L2 vertical strips (`4–64 KiB`). `P[0..R-1]` stays pinned in SIMD registers while sweeping `j = 0 → K-1` once (`RAID-5` at `R = 1`, `RAID-6` `0x02ʲ` at `R = 2, N ≤ 256`, normalized Cauchy else):

```text
1. FULL ENCODE SWEEP  (1 vertical byte strip, sweeping j = 0 -> K-1)

        j=0   j=1   j=2  ...  j=K-1       SIMD Accumulators (ZMM / VEX / NEON)
      +-----+-----+-----+---+-------+    +----------------------------------------+
  P_0 |  :  |  :  |  :  | : |   :   | -> | acc_0 ^= D_j           (0 multiplies!) |
  P_1 |  :  |  █  |  █  | █ |   █   | -> | acc_1 ^= G[1,j] * D_j  (j=0 pure XOR)  |
  P_2 |  :  |  █  |  █  | █ |   █   | -> | acc_2 ^= G[2,j] * D_j  (fused 4..8-row |
  P_3 |  :  |  █  |  █  | █ |   █   | -> | acc_3 ^= G[3,j] * D_j   GFNI / VTBL)   |
      +-----+-----+-----+---+-------+    +----------------------------------------+

2. IN-PLACE DELTA UPDATE  (cheetah_plan_update_parity: U = 2 edited shards j = 2, 7)

        j=0   j=1  [j=2] j=3..6 [j=7] j=8..K-1
      +-----+-----+-----+------+-----+--------+
  G   |  ·  |  ·  |  :  |  ··  |  :  |   ··   |  Row 0:   P_0 ^= ΔD_2 ⊕ ΔD_7
      |  ·  |  ·  |  █  |  ··  |  █  |   ··   |  Row 1..: P_r ^= G[r,2]·ΔD_2 ⊕ G[r,7]·ΔD_7
      +-----+-----+-----+------+-----+--------+
      (K - U unchanged shards NEVER read!  ΔD = old ⊕ new; 0 B scratch for U<=4, R<=64)
```

*(Delta update works identically on `LCH` by evaluating closed-form `G[:, j]` into a `≤ 2 KiB` stack or `64 KiB` L2 panel.)*

### 2.2 Regimes 1 & 2 (`LCH`): Folding Blocks Through the Butterfly Grid

In `HighRate` (`R ≤ K`, `T = nextpow2(R)`), each worker keeps one `T × strip` L2 slab `acc[0..T-1]` and folds data blocks through `log₂ T` butterfly stages:

```text
STEP 1: STREAM DATA BLOCKS b = 1 .. B_data  ->  T-POINT IFFT_b  ->  XOR INTO acc[0..T-1]
        (Inside one T = 16 Cantor IFFT_b -> 4 stages s = 0, 1, 2, 3)

   Data Block b        s=0 (stride 1)    s=1 (stride 2)    s=2 (stride 4)    s=3 (stride 8)
   D_{bT + 0..15}  ->  [ : / ▓ 1B ]  ->  [ ▓ 1B GF256 ] -> [ ▓ 1B GF256 ] -> [ ▓ 1B GF256 ]
                                                                                    |
   acc[0..T-1] (L1/L2 resident)  <=================  acc[u] ^= out[u]  <------------+
   (Shortened tail blocks b > B_data are · skipped completely with 0 memory reads!)

STEP 2: BLOCK-0 SPILLOVER FIXUP  (only when T + K > field cap, e.g. 200 + 50 at T = 64)
   Block 0 holds [ ?..?(R parities) | D_spill (known) | ··(0s) ]. Solve the R-unknown
   discrepancy on Block 0 via direct Cauchy (R <= 32) or Mini-LCH (R > 32).

STEP 3: SINGLE BLOCK-0 FORWARD FFT_0  ->  EMIT PARITY P[0..R-1]
   acc[0..T-1]  -->  [ s=3 ▓ ] -> [ s=2 ▓ ] -> [ s=1 ▓ ] -> [ s=0 : / ▓ ]  -->  P[0..R-1]
```

- **Cached Small-`K` LCH Matrix (`K ≤ 32, 2 ≤ R ≤ 8`, e.g., `10 + 6`):** Pre-computes the exact `K × R` LCH matrix (`≤ 256 B`) so `encode`/`verify` run in `1` GFNI sweep.
- **`LowRate` (`K < R`, `T = nextpow2(K)`):** Computes `c_hat = IFFT_0([D_0..K-1, ··])` once, then streams `FFT_b(c_hat)` to parity blocks `b ≥ 1`.
- **Unpadded Tail (`r_tail = S mod P_pkt > 0`):** Stages the final `1..124 B` split-plane tail into `1` stack packet, runs the kernel once, and writes strictly `r_tail` bytes.

---

## 3. How Decoding Walks Through the Matrix (By Regime)

Given `e_d` missing data and `e_p` missing parity shards (`e_d + e_p ≤ R`), `e_d == 0` returns immediately (or re-encodes requested parities). For `e_d ≥ 1`:

### 3.1 `1`-Loss Pure `XOR`, Cauchy Inverse & Few-Loss Barycentric (`e_d ≤ 16`)

Grouping `K - e_d` surviving data columns `D_surv` and `e_d` lost columns `D_lost`, the first `e_d` intact parity rows isolate a tiny **`e_d × e_d` submatrix `G_E`**:

```text
STEP 1: INVERT TINY e_d × e_d SUBMATRIX G_E  (0 payload bytes touched!)

                    <-- K - e_d survivors --> <- e_d lost ->
                   +-------------------------+--------------+     +--------+     +----------+
  e_d intact       | ███████████████████████ | ████████████ |     | D_surv |     | P_intact |
  parity rows      | ██      G_surv       ██ | ██   G_E  ██ |  ×  +--------+  =  |  (e_d)   |
                   +-------------------------+--------------+     | D_lost |     +----------+
                                                    |             +--------+
   * e_d == 1 with P_0 intact (Row 0 == all 1s): 1-pass pure-XOR sum across the stripe!
   * Otherwise: invert G_E in O(e_d^2) scalar ops (Schechter Cauchy inverse) and form
     M = G_E^-1 · G_surv  ->  compact e_d × K repair matrix [ M | G_E^-1 ]!

STEP 2: SINGLE-PASS SIMD MATRIX SWEEP REBUILDS ALL e_d LOST SHARDS AT ONCE

   +--------+     +-------------------------+--------------+   +----------+
   | D_lost |  =  | ████  M = G_E^-1·G_surv | ██ G_E^-1 ██ | × |  D_surv  |
   +--------+     +-------------------------+--------------+   | P_intact |
                    (e.g. e_d = 4 at K = 1,024 -> 4 × 1,024)   +----------+
```

*(LCH also takes this Direct Barycentric sweep when `e_d ≤ 12..16` and `e_d · K ≤ B · T · log₂ T`, using `3`-plane `Sub16` or `7`-plane `Toom-2.5` strip precomputation in `PHILCH32` to skip all `FWHT`/FFTs.)*

### 3.2 Heavy-Loss `LCH` Transform Walk (`Algorithm 5` `HighRate` & `Algorithm 4` `LowRate`)

When `e_d` is large (e.g., `e_d = 500` in `4,096 + 1,024`), `O(N log T)` block transforms rebuild all `500` shards in `~20` butterfly ops/byte instead of `500` matrix ops/byte:

```text
HEAVY-LOSS LCH WALK  (HighRate Algorithm 5: R <= K, T = nextpow2(R))

  1. LOCATOR Λ(x) = ∏_{lost ℓ} (x ⊕ ω_ℓ)  [once per stripe via FWHT mod (q - 1), 0 payload]
     Evaluates Λ(ω_m) on all active points and formal derivatives Λ'(ω_ℓ) on erased points.

  2. ZERO ERASED POSITIONS & FOLD SURVIVORS INTO T-ROW FREQUENCY SLAB
     Block 0        Block 1 (damaged)      Block 2 (clean)     Block 3 (damaged)
     [recv | ··]    [D_0 | · | D_2 | ·]    [D_4 .. D_7]        [· | D_9 | · | D_11]
          |                  |                   |                      |
          +-------> Fold survivors -> Block-0 discrepancy Δ_0 = recv_0 ⊕ h_0, scale by
                    Λ(ω_m), and run cropped q <= T quotient / block IFFTs -> slab[0..T-1].

  3. PURE-XOR CANTOR FORMAL DERIVATIVE IN L1 CACHE  (0 multiplies!)
     slab[0..T-1]  -->  [ : row-XOR permutation c_k -> c'_k ]  -->  deriv_slab[0..T-1]

  4. FORWARD FFT ONLY ON DAMAGED BLOCKS  +  1 / Λ'(ω_ℓ) POST-SCALE
     deriv_slab  --+--> FFT_1 --> scale erased entries by 1/Λ'(ω_ℓ) --> [D_1, D_3 rebuilt]
                   |    (Block 2 has 0 erasures -> · SKIPPED!)
                   +--> FFT_3 --> scale erased entries by 1/Λ'(ω_ℓ) --> [D_8, D_10 rebuilt]
```

### 3.3 Silent Bit-Rot: Whole-Shard `Shard-EC` (`2e + s ≤ R`) vs `4 KiB` Witness Grid (`e ≤ R`)

```text
A. WHOLE-SHARD SHARD-EC (cheetah_plan_correct — 0% extra metadata, heals 2e + s <= R)
   [1] Syndrome:  Syn[0..R-1] = P_recv ⊕ Encode(D_recv with s known erasures zeroed).
   [2] Locate:    GRS moments (R' = R - s) -> Berlekamp-Massey / Half-GCD (or opt-in
                  Collaborative IRS) on projected lanes -> candidate bad columns E.
   [3] Verify-Then-Commit across ALL S byte lanes BEFORE writing 1 byte to caller buffers:
                  - Path A (DIRECT or u_D <= 16): solve u_D rows, check remaining R - u!
                  - Path B (HighRate u_D > 16):   top R - u coeffs of IFFT_0(w·Syn) == 0!
                  - Path C (LowRate  u_D > 16):   rebuild Block 0, verify all survivors!
                  Unresolvable stripes abort with CHEETAH_UNCORRECTABLE & 0 bytes mutated.

B. 4 KiB SUB-BLOCK WITNESS GRID (cheetah_plan_scrub_extents — 16 B AES128-MMO tag / 4 KiB)
   Example: 10 + 4 stripe (R = 4), 4 drives rot on LBA 1 (classical ⌊4/2⌋ = 2 FAILS!)

                Shard 0  Shard 1  Shard 2 .. Shard 9 | Par 0   Par 1   Par 2   Par 3
              +--------+--------+--------+--+--------+-------+-------+-------+-------+
   LBA 0 (4K) |   ok   |   ok   |   ok   |  |   ok   |  ok   |  ok   |  ok   |  ok   |
   LBA 1 (4K) |  [XX]  |   ok   |  [XX]  |  |  [XX]  |  ok   | [XX]  |  ok   |  ok   |
   LBA 2 (4K) |   ok   |  [tag] |   ok   |  |   ok   |  ok   |  ok   |  ok   |  ok   |
              +--------+--------+--------+--+--------+-------+-------+-------+-------+
   * LBA 1 (4 rotted <= R=4): 128b AES tags pinpoint [0, 2, 9, Par 1] -> promoted to 4 KiB
     erasures, authenticated via stored 128b tags, rewriting ONLY 16 KiB (RAID-5 heals 1!).
   * LBA 2 ([tag] mismatch, RS parity valid): tag-only rot -> 0 B shard data rewritten!
   * Mode B (NULL tags, 0% overhead): Pass 1 heals <= ⌊R/2⌋ LBAs -> suspect mask S; Pass 2
     promotes S (1 <= |S| <= R-1) to erasures on multi-hit LBAs and verifies RS parity.
```

---

## 4. Regime Cheatsheet & Where to Read the Code

All hot paths run with **`0` heap allocations** on an immutable, lock-free `CheetahPlan` (`≤ 12 KiB` worker stack).

| Matrix Stage | Primary Source Files | Key Functions to Read First |
| :--- | :--- | :--- |
| **Regime Dispatch & Tails** | [`cheetah.cpp`](src/cheetah.cpp), [`shard_layout.hpp`](src/internal/core/shard_layout.hpp) | `resolve_canonical_auto_engine`, `ShardTailLayout`, `stage_tail_in` |
| **Regime 0 Direct Cauchy** | [`regime0_direct.cpp`](src/internal/regime0/regime0_direct.cpp), [`regime0_kernels_avx512_gfni.cpp`](src/internal/regime0/regime0_kernels_avx512_gfni.cpp) | `Regime0DirectGF256`, `gf256_invert_cauchy_normalized_ws`, `PackedTowerKara64` |
| **Regime 1 `GF(2⁸)` `LCH`** | [`regime1_gf256_lch.cpp`](src/internal/regime1/regime1_gf256_lch.cpp) | `Regime1GF256LCH`, `has_direct_lch_mat_`, `ifft_slab`, `decode_high_alg5` |
| **Regime 2 `PhiLCH16/32`** | [`regime2b_tower_lch.cpp`](src/internal/regime2b/regime2b_tower_lch.cpp), [`regime2b_tower_lch32.cpp`](src/internal/regime2b/regime2b_tower_lch32.cpp) | `SplitHalfTw512`, `staged_tile_fft_rec`, `bary32_accum_toom7_precomp` |
| **Delta Parity Updates** | [`parity_update.cpp`](src/internal/shard_ec/parity_update.cpp), [`generator_column.hpp`](src/internal/core/generator_column.hpp) | `execute_plan_update_parity`, `PuPanelStepperState`, `pu_try_guarded_cantor_gf16` |
| **`Shard-EC` & `4 KiB` Scrub** | [`shard_ec.cpp`](src/internal/shard_ec/shard_ec.cpp), [`cheetah_scrub.cpp`](src/cheetah_scrub.cpp), [`scrub.h`](include/cheetah/scrub.h) | `execute_plan_correct`, `prepare_support_tables`, `cheetah_plan_scrub_extents` |
