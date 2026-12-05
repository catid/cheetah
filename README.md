# Cheetah-RS

**High-throughput, zero-dependency Reed-Solomon erasure coding for C11 and C++20.**

Cheetah recovers up to **65,536 total shards** (`1 <= K`, `K + R <= 65,536`) with exact Maximum Distance Separable (MDS) fault tolerance: any `K` surviving shards out of `K + R` recover all lost data bit-for-bit. Built around **Frobenius-Folded Additive FFT (FAFFT)** and **Subfield-Collapsed Quadratic Tower LCH**, Cheetah reduces large-field erasure coding into cache-blocking `GF(2^8)` arithmetic and dispatches automatically at runtime to the fastest instruction set supported by the host CPU (`AVX2+GFNI`, `AVX2`, `SSSE3`, `ARM NEON`, or portable `Scalar` C++20) — with **100% bit-exact wire compatibility across every CPU architecture**.

---

## Features

- **Full `N = 1 .. 65,536` MDS coverage** across small packet/QUIC FEC, mid-size object storage, and multi-gigabyte archival stripes.
- **Unified zero-dependency engine suite** behind one clean API:
  - **Direct Matrix + RAID-5/RAID-6 Fastpaths**: single-pass XOR and Cauchy matrix kernels for small `N` or low parity `R`.
  - **Native `GF(2^8)` Pruned LCH-AFFT** (`N <= 256`): canonical Cantor-basis additive FFT with Radix-8/4/2 fusion.
  - **Subfield-Collapsed Quadratic Tower LCH** (`N <= 65,536`): `GF(2^16) = GF(2^8)[u]/(u^2 + u + alpha)` splitting the 16-stage transform into 8 pure-`GF(2^8)` plane-decoupled stages + `<= 8` pre-folded 3-multiply tower stages.
  - **Frobenius-Folded Additive FFT (FAFFT + LCH)** (`N <= 32,896` over `GF(2^16)/GF(2^8)` and `N <= 65,536` over Degree-4 `GF(2^32)/GF(2^8)`): factors large-field evaluation and interpolation directly into cache-blocking 128-point pure-`GF(2^8)` sub-transforms.
- **Runs on every CPU with runtime ISA dispatch**: x86-64 (`AVX2+GFNI`, `AVX2` without GFNI, `SSSE3`), ARM64 / ARM32 (`NEON` on Apple Silicon, Raspberry Pi, AWS Graviton), and portable `Scalar` C++20 (RISC-V, PowerPC, s390x, LoongArch, WebAssembly, or any C++20 target).
- **100% bit-exact cross-ISA wire format**: shards encoded on any CPU/ISA (e.g., an x86 server with `AVX2+GFNI`) decode bit-for-bit on any other CPU/ISA (e.g., an ARM64 Raspberry Pi with `NEON`, an older x86 laptop with `AVX2` or `SSSE3`, or a RISC-V node using `Scalar`). Every explicit `CheetahEngine` (e.g., `CHEETAH_ENGINE_TOWER_LCH` or `CHEETAH_ENGINE_FAFFT`) is 100% wire-invariant across all ISAs, thread counts, and buffer-size hints; `CHEETAH_ENGINE_AUTO` selects its code family/basis from `(K, R, hint_buffer_bytes, 1T vs MT)`, so heterogeneous deployments where peers may mix `num_threads=0` across 1-vCPU vs multi-core hosts (or differ in `hint_buffer_bytes`) should specify an explicit `CheetahEngine` (or identical explicit `num_threads >= 1` and `hint_buffer_bytes`).
- **Zero dynamic heap allocations on hot paths**: reusable `CheetahPlan` + caller-owned 64-byte aligned workspace.
- **Thread-safe & topology-aware**: concurrent calls on a shared `const CheetahPlan*` (lock-free at `1T`) plus optional multi-threading (`num_threads > 1` or `0` for hardware auto-tuning).
- **Clean C11 & C++20 APIs**: Leopard-style one-shot C functions (`cheetah_encode` / `cheetah_decode`), reusable Plan API (`cheetah_plan_*`), and ergonomic header-only RAII C++20 wrapper (`include/cheetah.hpp`).
- **Permissive BSD-3-Clause license** with zero external library dependencies.

---

## Supported CPUs & Runtime Dispatch

Cheetah probes CPU capabilities safely at runtime inside `cheetah_init()` (via baseline `CPUID` + `OSXSAVE` + `XGETBV` on x86-64, `getauxval(AT_HWCAP)` on Linux ARM, and platform defaults on macOS/Windows ARM64) and automatically selects the fastest safe backend:

| ISA Backend | `CheetahCpuIsa` | Arithmetic Kernel | Target Hardware |
| :--- | :--- | :--- | :--- |
| **AVX2 + GFNI** | `CHEETAH_ISA_AVX2_GFNI` | 256-bit VEX `vgf2p8mulb` / `vgf2p8affineqb` (`-mno-avx512*`) | AMD Zen 4/5, Intel Ice Lake / Alder Lake / Raptor Lake / Sapphire Rapids+ |
| **AVX2 (No GFNI)** | `CHEETAH_ISA_AVX2` | 256-bit `vpshufb` split-nibble LUT over `0x11B` | Intel Haswell / Broadwell / Skylake / Coffee Lake, AMD Zen 1/2/3 |
| **SSSE3** | `CHEETAH_ISA_SSSE3` | 128-bit `pshufb` split-nibble LUT over `0x11B` | Intel Core 2 / Nehalem / Sandy Bridge / Ivy Bridge, older x86-64 |
| **ARM NEON** | `CHEETAH_ISA_NEON` | 128-bit `vqtbl1q_u8` (AArch64) / `vtbl2_u8` (ARMv7) split-nibble LUT | Apple Silicon (M1–M4), Raspberry Pi 3/4/5, AWS Graviton, Snapdragon ARM64 |
| **Scalar C++20** | `CHEETAH_ISA_SCALAR` | 64-bit XOR + `0x11B` byte-table lookup | RISC-V, PowerPC, s390x, LoongArch, WebAssembly, any C++20 CPU |

- **Zero-`SIGILL` compilation discipline**: all high-level C++ orchestration and STL translation units compile strictly at the platform's baseline ISA (on x86-64: `-mno-avx -mno-avx2 -mno-gfni -mno-ssse3 -mno-bmi -mno-bmi2 -mno-popcnt`). Only isolated, pure-POD, zero-STL leaf kernel files receive per-file SIMD flags, guaranteeing zero COMDAT symbol poisoning on older CPUs.
- **Explicit ISA selection for testing/benchmarking**: set `opts.cpu_isa` (default `CHEETAH_ISA_AUTO`) and inspect the active backend with `cheetah_detected_isa()` / `cheetah_plan_isa(plan)` / `cheetah_isa_name(isa)`.

---

## Build & Integration

### Requirements

- CMake >= 3.20 and a C++20 compiler (GCC 11+, Clang 15+, Apple Clang 15+, or MSVC 2022)
- Any supported CPU architecture (x86-64, ARM64, ARM32, RISC-V, PowerPC, etc.)

### Build, Test, and Run Examples

```bash
cmake -S . -B build_cheetah -DCMAKE_BUILD_TYPE=Release
cmake --build build_cheetah -j
ctest --test-dir build_cheetah --output-on-failure

./build_cheetah/cheetah_basic_c_api
./build_cheetah/cheetah_cpp_example
./build_cheetah/cheetah_multithreaded_example
```

### Integrating via CMake

```cmake
add_subdirectory(cheetah)
target_link_libraries(your_target PRIVATE cheetah::cheetah)
```

Downstream targets only include `cheetah.h` or `cheetah.hpp` and do **not** require special CPU architecture or SIMD compiler flags.

---

## Quickstart

### C++20 (`include/cheetah.hpp`)

```cpp
#include "cheetah.hpp"
#include <cstring>
#include <vector>

int main() {
    const uint32_t K = 1024, R = 256;
    const size_t S = 4096;  // Multiple of 64 bytes

    cheetah::Codec codec(K, R, S);
    cheetah::Workspace ws = codec.make_workspace(S);

    cheetah::AlignedBuffer orig_slab(size_t(K) * S);
    cheetah::AlignedBuffer rec_slab(size_t(R) * S);
    cheetah::AlignedBuffer out_slab(size_t(K) * S);

    std::vector<const uint8_t*> orig(K), dec_orig(K), dec_rec(R);
    std::vector<uint8_t*> rec(R), out(K);
    for (uint32_t i = 0; i < K; ++i) {
        orig[i] = dec_orig[i] = orig_slab.data() + size_t(i) * S;
        out[i]  = out_slab.data() + size_t(i) * S;
    }
    for (uint32_t r = 0; r < R; ++r) {
        rec[r] = rec_slab.data() + size_t(r) * S;
        dec_rec[r] = rec[r];
    }

    // 1. Encode (zero heap allocations)
    codec.encode(S, orig, rec, ws);

    // 2. Drop up to R shards (mark lost slots as nullptr)
    for (uint32_t i = 0; i < 200; ++i) dec_orig[i * 5] = nullptr;
    for (uint32_t r = 0; r < 56;  ++r) dec_rec[r * 4]  = nullptr;

    // 3. Recover all lost original shards (zero heap allocations)
    codec.decode(S, dec_orig, dec_rec, out, ws);
}
```

### C11 One-Shot API (`include/cheetah.h`)

```c
#include "cheetah.h"

cheetah_init();

size_t ws_bytes = cheetah_workspace_bytes(K, R, S, NULL);
void* workspace = cheetah_alloc_aligned(ws_bytes);

/* Encode K original shards into R recovery shards (all pointers 64B-aligned, S % 64 == 0). */
cheetah_encode(S, K, R, orig_ptrs, rec_ptrs, workspace, ws_bytes);

/* Mark lost shards as NULL; supply writable 64B-aligned buffers in recovered_ptrs for lost originals. */
cheetah_decode(S, K, R, dec_orig_ptrs, dec_rec_ptrs, recovered_ptrs, workspace, ws_bytes);

cheetah_free_aligned(workspace);
```

See [examples/basic_c_api.cpp](examples/basic_c_api.cpp), [examples/cpp_example.cpp](examples/cpp_example.cpp), and [examples/multithreaded_example.cpp](examples/multithreaded_example.cpp) for complete runnable programs.

---

## How Cheetah Works

Cheetah's algorithmic speedup comes from **architecture-agnostic finite-field algebra and cache-hierarchy blocking** — reducing 16-bit and 32-bit Reed-Solomon transforms over large shard counts (`N <= 65,536`) into `GF(2^8)` arithmetic (over `0x11B`, `x^8 + x^4 + x^3 + x + 1`) and cache-resident sub-transforms. Every CPU backend executes the exact same mathematical transforms and wire format.

### 1. Subfield-Collapsed Quadratic Tower LCH (`N <= 65,536`)

Instead of treating `GF(2^16)` as a monolithic 16-bit extension field (where every stage requires full 16-bit multiplication), Cheetah builds `GF(2^16)` as a quadratic tower over `GF(2^8)`:

```text
GF(2^16) = GF(2^8)[u] / (u^2 + u + alpha),    Tr_{GF(2^8)/F_2}(alpha) = 1
```

In this representation:
- Every general `GF(2^16)` constant multiplication decomposes via Karatsuba with pre-folded twiddle constants `(K0, K1, K2)` into **3 `GF(2^8)` multiplies + 3 XORs** (instead of 4), with sparse loci dropping to 0–2 multiplies.
- The Frobenius automorphism `phi_8(a + b*u) = (a + b) + b*u` costs **one single XOR**.
- By ordering the 16-dimensional Cantor basis as `v_0..v_7` in `GF(2^8)` followed by `v_8..v_15 = u * v_0..u * v_7` (`PhiLCH16`), **all 8 lower stages have pure `GF(2^8)` twiddles** — collapsing to plane-decoupled 8-bit butterflies (only 1 `GF(2^8)` multiply per byte, fused up to Radix-8 / 3 stages per memory pass). Only the upper `<= 8` stages touch full `GF(2^16)` tower arithmetic, while a planar `[32B lo | 32B hi]` layout eliminates byte-interleaving shuffles.
- High-rate (`K/N >= 0.5`) and low-rate (`K/N < 0.5`) erasure decoding use `O(N log R)` and `O(N log K)` pruned sub-block transforms (IT2026 Alg-4 / Alg-5) with `O(N_par log N_par)` Fast Walsh-Hadamard Transform (FWHT) locator evaluation, plus a single-pass barycentric streaming fastpath for 1–4 erasures.

### 2. Frobenius-Folded Additive FFT (`FAFFT + LCH`, `N <= 65,536`)

For large shard counts where standard 16-stage transforms repeatedly stream the full stripe through DRAM, Cheetah's **FAFFT** engine represents `K` 16-bit data shards as a degree-`< 2K` polynomial `P(x)` with **subfield `GF(2^8)` coefficients**, decomposed via the Frobenius trace polynomial `s_8(x) = x^256 + x`:

```text
P(x) = sum_{k=0}^{255} x^k * P_k(x^256 + x),    P_k in GF(2^8)[y]
```

Because `x^256 + x` maps every Frobenius conjugate pair `{x, phi_8(x)}` onto a single point in `GF(2^8)` across disjoint affine cosets, the entire 2D transform factors into cache-blocked pure-`GF(2^8)` stages:

```text
  [Input Shards (2B/sym)]
            │
            ▼   Step 1: Pure-GF(2^8) 128-pt Sub-Transforms (L1d/L2/L3 cache-blocked)
  [Frobenius Orbit Fibers]
            │
            ▼   Step 2: Zero-Multiply Monomial <-> Cantor XOR Tensor
  [s_8(x) Taylor / LCH Domain]
            │
            ▼   Step 3: Pure-GF(2^8) LCH-AFFT Across Cosets (1 GF(2^8) mul / butterfly)
  [Output Parity / Recovered Shards]
```

- **Zero `GF(2^16)` butterfly multiplies** in the Pure-`GF(2^8)` FAFFT path (`Variant 3B`): every butterfly across all stages operates purely in `GF(2^8)`.
- **Zero-Hasse up to `N = 32,640`**: the `255` non-subfield cosets of `x^256 + x` yield `255 * 128 = 32,640` conjugate-disjoint points.
- **Multiplicity-2 Hasse Extension to `N = 32,896`**: adding `(P(beta_j), P'(beta_j))` on the `256` base-field points `beta_j in GF(2^8)` extends exact MDS recovery to `32,640 + 256 = 32,896` shards.
- **Degree-4 `GF(2^32)/GF(2^8)` Extension to `N = 65,536`**: 4-byte symbols with `phi_8` orbits of size 4 reach the full `65,536`-shard envelope using the exact same pure-`GF(2^8)` cache-blocked sub-transforms.
- **Algebraic Cache Blocking**: factoring a `32,640`-shard problem into independent 128-point 8-bit fibers keeps each core/cluster's working set inside L2/L3 cache instead of repeatedly thrashing DRAM on multi-gigabyte stripes.

![Cheetah FAFFT + Tower-LCH Architecture](docs/charts/fafft_architecture.png)

### 3. Small-Codeword Engines (`N <= 256`)

For small `N` or low parity count `R`, Cheetah dispatches to:
- **Direct Matrix + RAID-5/RAID-6 Fastpaths**: single-pass XOR (`R = 1`), RAID-6 (`R = 2`), or systematic Cauchy matrix multiplication (`R >= 3`) when `O(K * R)` beats transform setup overhead.
- **Native `GF(2^8)` Pruned LCH-AFFT** (`N <= 256`): canonical Cantor-basis 8-bit additive FFT with Radix-8/4/2 stage fusion and zero-allocation FWHT erasure decoding.

---

## Benchmarks vs Actual Upstream Leopard (v1 & v2) and Intel ISA-L

> Measured apples-to-apples on an idle **AMD Ryzen Threadripper 9980X (64C/128T, 8 CCDs × 32 MiB L3 = 256 MiB Agg-L3)** using identical 64B-aligned buffers, `CLOCK_MONOTONIC_RAW` median of 5–7 runs after warmup, and mandatory 5-pattern exact MDS verification before accepting every measurement. All values report **Goodput** (`K·S / t_median`, SI decimal GB/s). Cheetah is compiled strictly **256-bit VEX AVX2 + VEX GFNI (`-mno-avx512*`)** on the benchmark host; full 1,304-row verified dataset in [results/vs_actual_leopard.csv](results/vs_actual_leopard.csv) and full tables in [docs/benchmark_tables.md](docs/benchmark_tables.md).

![Single-Core Scaling vs Leopard](docs/charts/scaling_1t_vs_leopard.png)
![Multi-Core L3 to True DRAM Crossover](docs/charts/scaling_mt_dram_vs_leopard.png)
![Realistic Production Workloads](docs/charts/realistic_workloads_vs_leopard.png)

### Highlights — Multi-Core (64C/128T) Scaling & 1–4 GiB True DRAM (`S = 64 KiB`, Rate `K/N = 0.75`, `Enc / Dec` GB/s)

| `N` | `K` | Tier | Cheetah AUTO | Leopard v1 (AVX2) | Leopard 2 (AVX2) | Leopard 2 (256b GFNI) | Leopard 2 (AVX-512VL) | Cheetah vs Leo2-GFNI |
| ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 512 | 384 | L3-CCD | **172.27 / 90.30** | 31.49 / 16.77 | 34.71 / 56.62 | 67.70 / 71.87 | 30.39 / 63.44 | **2.54x / 1.26x** |
| 1,024 | 768 | L3-Agg | **194.55 / 87.40** | 26.07 / 14.91 | 24.95 / 52.89 | 61.87 / 62.78 | 21.98 / 53.29 | **3.14x / 1.39x** |
| 2,048 | 1,536 | L3-Agg | **237.81 / 91.38** | 26.00 / 18.60 | 26.00 / 46.77 | 43.51 / 60.31 | 22.27 / 14.30 | **5.47x / 1.52x** |
| 4,096 | 3,072 | L3-Agg | **160.65 / 68.48** | 28.78 / 11.43 | 31.62 / 37.63 | 34.41 / 42.43 | 22.48 / 36.00 | **4.67x / 1.61x** |
| 8,192 | 6,144 | DRAM | **72.75 / 54.68** | 27.78 / 4.78 | 26.89 / 26.77 | 33.00 / 21.34 | 23.18 / 28.11 | **2.20x / 2.56x** |
| 16,384 | 12,288 | 1 GiB DRAM | **64.67 / 51.41** | 14.03 / 2.75 | 13.91 / 11.07 | 15.88 / 10.44 | 11.84 / 10.31 | **4.07x / 4.93x** |
| 32,640 | 24,480 | 2 GiB DRAM | **43.42 / 35.45** | 7.51 / 2.34 | 6.77 / 5.50 | 8.33 / 5.68 | 7.35 / 5.78 | **5.22x / 6.25x** |
| 32,768 | 24,576 | 2 GiB DRAM | **56.50 / 36.56** | 6.86 / 2.36 | 7.45 / 5.32 | 8.62 / 5.95 | 7.46 / 5.72 | **6.55x / 6.14x** |
| 32,896 | 24,672 | 2 GiB Hasse | **33.07 / 27.57** | 4.97 / 1.52 | 4.80 / 2.84 | 6.04 / 3.09 | 5.55 / 3.16 | **5.47x / 8.93x** |
| 49,152 | 36,864 | 3 GiB DRAM | **34.54 / 28.64** | 5.07 / 1.86 | 5.18 / 3.65 | 6.16 / 3.93 | 5.78 / 3.91 | **5.61x / 7.28x** |
| 65,536 | 49,152 | 4 GiB DRAM | **34.99 / 29.02** | 5.43 / 2.13 | 5.31 / 4.30 | 6.58 / 4.71 | 6.04 / 4.55 | **5.31x / 6.17x** |

See [docs/benchmark_tables.md](docs/benchmark_tables.md) for the complete single-core (`1T` `4 KiB` & `64 KiB`), Packet/QUIC FEC, Distributed Object Storage (`Ceph`/`S3`), and 50%-rate archival tables.

### Where Leopard 2 Is Faster

Cheetah's primary engineering focus is large-codeword (`N > 256`), multi-core, and DRAM-resident Reed-Solomon erasure coding. Across our apples-to-apples benchmark suite, upstream **Leopard 2** (particularly its hand-specialized 256-bit `GFNI` backend) outperforms Cheetah in the following regimes (exact verified numbers from [results/vs_actual_leopard.csv](results/vs_actual_leopard.csv)):

1. **Small-codeword `GF(2^8)` regime (`N <= 256`):** Leopard 2's hand-specialized `GF(2^8)` butterfly kernels (`T2/T8/T16/T32`) outperform Cheetah by `1.1x–3.5x` on many small-`N` sizes (especially 1T encode and cold-DRAM small-stripe storage):
   - `12+4` (`S=64 KiB`, warm, 1T): Cheetah `46.6 / 34.2` vs Leo2-GFNI `79.4 / 24.5 GB/s`
   - `64+16` (`S=1408 B`, warm, 1T): Cheetah `16.2 / 8.1` vs Leo2-GFNI `28.8 / 9.3 GB/s`
   - `200+50` (`S=1408 B`, warm, 1T): Cheetah `5.2 / 4.9` vs Leo2-GFNI `14.8 / 4.2 GB/s`
   - `10+4` (`S=64 KiB`, cold, MT): Cheetah `17.1 / 20.3` vs Leo2 `59.2 / 34.1 GB/s`
   - `16+4` (`S=64 KiB`, cold, MT): Cheetah `18.0 / 24.1` vs Leo2-GFNI `53.1 / 35.4 GB/s`
   - `64+16` (`S=1 MiB`, cold, MT): Cheetah `71.6 / 62.8` vs Leo2-GFNI `80.3 / 89.4 GB/s`
2. **Single-core (`1T`) encode in the mid-size `N = 320..8,192` band:** Leopard 2 (`leopard2_gfni`) edges out Cheetah on `1T` encode by `1.04x–1.49x`, while Cheetah wins all warm `scaling_a` decode cells across that band and wins both `1T` encode and decode for `N >= 16,384..65,536` (plus multi-core encode and decode across `N > 256`):
   - `256+64` (`S=64 KiB`, cold, 1T): Leo2-GFNI enc `12.19` vs Cheetah `11.28 GB/s` (**1.08x**; Cheetah wins decode `6.02` vs `5.97 GB/s`)
   - `384+128` (`S=4 KiB`, warm, 1T): Leo2-GFNI enc `16.68` vs Cheetah `15.78 GB/s` (**1.06x**; Cheetah wins decode `9.48` vs `5.33 GB/s`)
   - `384+128` (`S=64 KiB`, warm, 1T): Leo2-GFNI enc `13.01` vs Cheetah `10.66 GB/s` (**1.22x**; Cheetah wins decode `7.64` vs `5.17 GB/s`)
   - `6144+2048` (`S=4 KiB`, warm, 1T): Leo2-GFNI enc `6.67` vs Cheetah `4.88 GB/s` (**1.37x**; Cheetah wins decode `3.47` vs `2.71 GB/s`)
   - `2048+2048` (`S=4 KiB`, warm, 1T): Leo2-GFNI enc `7.48` vs Cheetah `5.03 GB/s` (**1.49x**; Cheetah wins decode `5.00` vs `4.83 GB/s`)
   - `4096+4096` (`S=4 KiB`, warm, 1T): Leo2-GFNI enc `5.90` vs Cheetah `4.69 GB/s` (**1.26x**; Cheetah wins decode `4.76` vs `3.43 GB/s`)
3. **Isolated `N > 256` exceptions:**
   - `1024+256` (`S=64 KiB`, cold, 1T): Cheetah `8.9 / 4.4` vs Leo2 `8.6 / 4.7 GB/s` (and random decode `2.8` vs `3.1 GB/s`)
   - Planned `decode_with_plan()` exceptions at `256+64` (`S=256 KiB`, cold, MT: Leo2 `89.9` vs Cheetah `74.1 GB/s`), `2048+2048` (`S=4 KiB`, warm, 1T: Leo2 `5.4` vs Cheetah `5.0 GB/s`), and `16448+16448` (`S=4 KiB`, warm, MT: Leo2 `12.4` vs Cheetah `3.2 GB/s`, though Cheetah wins unplanned encode/decode `43.0 / 23.3 GB/s`).

---

## License

BSD-3-Clause — see [License.md](License.md).
