# <img src="docs/logo.svg" alt="" width="56" height="56" align="absmiddle"> Cheetah

**Recover missing shards and correct silent corruption with the same parity.** Cheetah is a Reed–Solomon library for packets and storage stripes with up to **16,777,216 total shards**.

![A five-data, three-parity stripe recovers a missing shard and repairs a damaged one](docs/charts/cheetah_rs_demo.gif)

## Why Cheetah?

- **Repair mixed damage.** Six parity shards cover six erasures, three unknown errors or two of each. Each unknown error costs two parity shards. Keep an independent integrity check for damage beyond this limit.
- **Update one shard.** At `1,000+64` with 4 KiB shards, applying one XOR delta ran at **60.4×** the stripe rate of a full encode on one thread.
- **Scale across cores.** With 64 threads and warm `1,536+512` stripes of 64 KiB shards, Cheetah measured **163.55 GB/s** for encode and **159.76 GB/s** for recovery. Leopard 2 GFNI measured 32.11 and 72.23 GB/s.
- **Control memory.** Reuse a plan and caller-owned scratch for allocation-free native coding.
- **Use it commercially.** The BSD-3-Clause codec comes with the author’s [royalty-free patent grant](PATENTS.md).

![Encode and recovery of shuffled data losses on 64 threads with 64 KiB shards](docs/charts/headline_large_mt_a_enc_dec.png)

These Threadripper 9980X measurements count original data bytes per second. The recovery run rebuilt 512 missing data shards.

[Quick start](#quick-start) · [Integration guides](#integrate-and-learn-more) · [PurrFEC](https://purrfec.com)

## Quick start

[Try it in your browser](https://purrfec.com/demo/) or build the native example below. The CPU codec needs no third-party libraries.

From the repository root, build with CMake 3.20 or newer, a C11 compiler and a C++20 compiler.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/cheetah_cpp_example
```

Encode four one-byte shards with two parity shards, then recover **both missing middle bytes**. Save it as `recover.cpp`.

<details>
<summary>Show the complete C++20 example</summary>

```cpp
#include <cheetah.hpp>
#include <array>
#include <cstdint>
#include <cstdio>
#include <span>

int main() {
    cheetah::Plan plan(4, 2);
    auto scratch = plan.make_scratch(1, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER);
    std::array<std::array<uint8_t, 1>, 6> shards{{
        {0x11}, {0x22}, {0x33}, {0x44}, {0}, {0}
    }};
    auto stripe = std::span{shards};
    if (plan.encode(1, stripe.first(4), stripe.last(2), scratch) != CHEETAH_SUCCESS)
        return 1;

    shards[1][0] = shards[2][0] = 0;
    std::array<uint8_t, 6> erased{0, 1, 1, 0, 0, 0};
    if (plan.recover(1, shards, erased, scratch) != CHEETAH_SUCCESS)
        return 1;

    for (auto shard : shards)
        std::printf("%02x ", static_cast<unsigned>(shard[0]));
    std::puts("");
}
```

</details>

On Linux with the default static build, compile and run it from the repository root.

```bash
c++ -std=c++20 -Iinclude recover.cpp build/libcheetah.a -pthread -o recover
./recover
```

The program prints `11 22 33 44 44 83`. Reuse the plan across stripes, with separate scratch and output buffers for concurrent calls. The native coding operations allocate no heap memory after setup.

Save the resolved engine, shard counts, length and order with your data. The engine determines the parity bytes.

## Integrate and learn more

| Guide | What it covers |
| --- | --- |
| [Usage](docs/USAGE.md) | C11 and C++20, CLI, mobile and WebAssembly |
| [Python](bindings/python/README.md) · [Rust](bindings/rust/README.md) · [Go](bindings/go/README.md) | Binding examples and installation |
| [Benchmarks](docs/BENCHMARKS.md) | Throughput, memory and test conditions |
| [SIMD](simd_details.md) | x86-64 SIMD, Arm NEON and SVE2, optional WebAssembly Relaxed SIMD |
| [Optional companions](docs/CUDA_AND_COMPANIONS.md) | CUDA and Koetter–Vardy decoding, both off by default |
| [Math](math.md) | 44 Lean 4 theorems on coding, recovery and witnesses |

## Credits and license

Christopher A. Taylor created Cheetah. Jeff Reid contributed insights on direct byte kernels and Cantor-basis updates. AI tools assisted with algorithm exploration, proof search and benchmarking.

**S.-J. Lin** and his coauthors laid the foundation for Cheetah's fast Reed–Solomon decoding. Their work on the novel polynomial basis and additive FFTs underpins `GF256_LCH`, `PHILCH16` and `PHILCH32`.

The codec uses the [BSD-3-Clause license](License.md). The tower and shard proofs have their own [Apache-2.0 license](proofs/tower_lch_shard_ec/LICENSE) · [Security policy](SECURITY.md)
