# Cheetah-RS

**High-throughput, zero-dependency AVX2 + GFNI MDS Reed-Solomon erasure coding for C11 and C++20.**

Cheetah recovers up to **65,536 total shards** (`1 <= K`, `K + R <= 65,536`) with exact Maximum Distance Separable (MDS) fault tolerance: any `K` surviving shards out of `K + R` recover all lost data bit-for-bit. It is engineered strictly for **256-bit VEX AVX2 + VEX GFNI** (`ymm0..ymm15`, zero AVX-512 / EVEX assumptions, zero inner-loop vector spills) so it runs at full speed on modern AMD Zen 4/5 and Intel Ice Lake / Alder Lake / Raptor Lake / Sapphire Rapids / Granite Rapids processors without downclocking or 512-bit dependencies.

---

## Features

- **Full `N = 1 .. 65,536` MDS coverage** across small packet/QUIC FEC, mid-size object storage, and massive multi-gigabyte archival stripes.
- **Unified zero-dependency engine suite** behind one clean API:
  - **Direct GFNI Matrix + RAID-5/RAID-6 Fastpaths**: fused 1-pass XOR/GFNI kernels for small `N` or low parity `R`.
  - **Native `GF(2^8)` Pruned LCH-AFFT** (`N <= 256`): 1-cycle-per-32-byte `vgf2p8mulb` Radix-8/4/2 additive FFT.
  - **Subfield-Collapsed Quadratic Tower LCH** (`N <= 65,536`): `GF(2^16) = GF(2^8)[u]/(u^2 + u + alpha)` splitting the 16-stage transform into 8 pure-`GF(2^8)` plane-decoupled stages + `<= 8` pre-folded 3-`vgf2p8mulb` tower stages.
  - **Frobenius-Folded Additive FFT (FAFFT + LCH)** (`N <= 32,896` over `GF(2^16)/GF(2^8)` and `N <= 65,536` over Degree-4 `GF(2^32)/GF(2^8)`): reduces large-field evaluation and interpolation directly to cache-blocking 128-point pure-`GF(2^8)` sub-transforms.
- **Zero dynamic heap allocations on hot paths**: reusable `CheetahPlan` + caller-owned 64-byte aligned workspace.
- **Thread-safe & CCD-aware**: concurrent calls on a shared `const CheetahPlan*` (lock-free at `1T`) plus optional CCD-pinned multi-threading (`num_threads > 1` or `0` for hardware auto-tuning).
- **Clean C11 & C++20 APIs**: Leopard-style one-shot C functions (`cheetah_encode` / `cheetah_decode`), reusable Plan API (`cheetah_plan_*`), and ergonomic header-only RAII C++20 wrapper (`include/cheetah.hpp`).
- **Permissive BSD-3-Clause license** with zero external library dependencies.

---

## Build & Integration

### Requirements

- x86-64 CPU with **AVX2 + GFNI + BMI1/BMI2 + POPCNT** (runtime-verified safely by `cheetah_init()` via scalar CPUID + XGETBV)
- CMake >= 3.20 and a C++20 compiler (GCC 11+ or Clang 15+)

### Build, Test, and Run Examples

```bash
cmake -S . -B build_cheetah -G Ninja -DCMAKE_BUILD_TYPE=Release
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

Downstream targets only include `cheetah.h` or `cheetah.hpp` and do **not** require `-mavx2` or `-mgfni` flags of their own.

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

Traditional `GF(2^16)` Reed-Solomon libraries (including classic AVX2 split-nibble FFTs) multiply 16-bit symbols by splitting each 16-bit lane into four 4-bit nibbles and issuing **8 `vpshufb` table lookups + 4 `vpxor`s + byte-splitting masks** per 16-bit multiply. On AVX2, that lookup pressure bottlenecks both register allocation (only 16 YMM registers) and shuffle throughput.

Cheetah eliminates nibble lookup tables altogether by combining hardware **VEX GFNI** (`vgf2p8mulb` / `vgf2p8affineqb`) with three algebraic constructions:

### 1. Native `GF(2^8)` via GFNI (`N <= 256`)

x86's `vgf2p8mulb` instruction executes **32 exact `GF(2^8)` multiplications modulo `0x11B` (`x^8 + x^4 + x^3 + x + 1`) in a single 256-bit instruction** (2/cycle on modern Zen and Intel cores — 64 multiplies per cycle per core). Cheetah builds its `N <= 256` LCH-AFFT directly over `0x11B` in a canonical Cantor basis, fusing up to 3 stages into a single spill-free **Radix-8** memory pass.

### 2. Subfield-Collapsed Quadratic Tower LCH (`N <= 65,536`)

To lift `GF(2^8)` to `GF(2^16)` without leaving native `vgf2p8mulb`, Cheetah constructs the quadratic tower:

```text
GF(2^16) = GF(2^8)[u] / (u^2 + u + alpha),    Tr_{GF(2^8)/F_2}(alpha) = 1
```

In this tower, every `GF(2^16)` multiply takes just **3 `vgf2p8mulb` instructions** (Karatsuba with pre-folded twiddle constants `(K0, K1, K2)`), and the Frobenius automorphism `phi_8(a + b*u) = (a + b) + b*u` costs **one single `vpxor`**.

By ordering the 16-dimensional Cantor basis as `v_0..v_7` in `GF(2^8)` followed by `v_8..v_15 = u * v_0..u * v_7` (`PhiLCH16`), **all 8 lower stages have pure `GF(2^8)` twiddles** — collapsing to plane-decoupled 1-`vgf2p8mulb` 8-bit Radix-8 butterflies! Only the upper `<= 8` stages touch full `GF(2^16)` tower arithmetic, while an ALTMAP planar `[32B lo | 32B hi]` layout eliminates inter-lane shuffles.

### 3. Frobenius-Folded Additive FFT (`FAFFT + LCH`, `N <= 65,536`)

Instead of evaluating a polynomial over `GF(2^16)` coefficients, Cheetah's **FAFFT** engine represents `K` 16-bit data shards as a degree-`< 2K` polynomial `P(x)` with **subfield `GF(2^8)` coefficients**, decomposed via the Frobenius trace polynomial `s_8(x) = x^256 + x`:

```text
P(x) = sum_{k=0}^{255} x^k * P_k(x^256 + x),    P_k in GF(2^8)[y]
```

Because `x^256 + x` collapses every Frobenius conjugate orbit `{x, phi_8(x)}` onto a single value in `GF(2^8)` (or `GF(2^16)` across disjoint affine cosets `Sigma_1..Sigma_8`), the entire 2D transform factors into:

```text
  [Input Shards (2B/sym)]
            │
            ▼   Step 1: Pure-GF(2^8) 128-pt Sub-Transforms (L1d/L2/L3 cache-blocked!)
  [Frobenius Orbit Fibers]
            │
            ▼   Step 2: Zero-Multiply Monomial <-> Cantor XOR Tensor (pure vpxor)
  [s_8(x) Taylor / LCH Domain]
            │
            ▼   Step 3: Pure-GF(2^8) LCH-AFFT Across Cosets (1 vgf2p8mulb / butterfly)
  [Output Parity / Recovered Shards]
```

- **Zero `GF(2^16)` butterfly multiplies** in the Pure-`GF(2^8)` FAFFT path (`Variant 3B`): every butterfly across all stages is a 1-byte `vgf2p8mulb`.
- **Zero-Hasse up to `N = 32,640`**: the `255` non-subfield cosets of `x^256 + x` yield `255 * 128 = 32,640` conjugate-disjoint points.
- **Multiplicity-2 Hasse Extension to `N = 32,896`**: adding `(P(beta_j), P'(beta_j))` on the `256` base-field points `beta_j in GF(2^8)` extends exact MDS recovery to `32,640 + 256 = 32,896` shards.
- **Degree-4 `GF(2^32)/GF(2^8)` Extension to `N = 65,536`**: 4-byte symbols with `phi_8` orbits of size 4 reach the full `65,536`-shard envelope using the exact same pure-`GF(2^8)` cache-blocked sub-transforms.
- **Algebraic L3 Cache Blocking**: on multi-CCD servers with giant 1–4 GiB stripes, factoring a `32,640`-shard problem into independent 128-point 8-bit fibers keeps each CCD's active working set cleanly inside its private L3 cache instead of thrashing DRAM.

![Cheetah FAFFT + Tower-LCH Architecture](docs/charts/fafft_architecture.png)

---

## Benchmarks vs Leopard

*Pending final quiet-machine benchmark campaign against upstream Leopard v1 & Leopard v2 (`AVX2`, `AVX2+GFNI`, and `AVX-512+GFNI` modes) across single-core (`1T`), multi-core (`64T`/`128T`), L3-warm, and true cold-DRAM regimes.*

Final charts and summary tables will be published here:
- `docs/charts/scaling_1t_vs_leopard.png`
- `docs/charts/scaling_mt_dram_vs_leopard.png`
- `docs/charts/realistic_workloads_vs_leopard.png`
- `docs/benchmark_tables.md`

---

## License

BSD-3-Clause — see [License.md](License.md).
