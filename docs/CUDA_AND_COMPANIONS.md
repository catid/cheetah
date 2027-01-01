# CUDA and soft Reed–Solomon decoding

Cheetah builds for the CPU by default. Each switch adds a separate static
library with a C99 header. The CPU target and its wire format stay unchanged.

| CMake option | Library | Installed header |
| --- | --- | --- |
| `CHEETAH_ENABLE_CUDA` | `cheetah_cuda` | `cheetah/cheetah_cuda.h` |
| `CHEETAH_ENABLE_KVRS` | `cheetah_kvrs` | `cheetah/cheetah_kvrs.h` |
| Both | `cheetah_kvrs_cuda` | `cheetah/cheetah_kvrs_cuda.h` |

Both options default to `OFF`. The three companion headers declare seven CUDA functions, four CPU soft-decoder functions and three CUDA soft-decoder functions. They are separate from the 30 functions in the core [ELF export map](../cmake/cheetah.map).

## Build and link

For soft decoding on the CPU, configure with `-DCHEETAH_ENABLE_KVRS=ON`.
For CUDA use a native build with NVIDIA CUDA 12 or newer. Select architectures
supported by the compiler and driver. For example, with CUDA 13.5 run

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release \
  -DCHEETAH_ENABLE_CUDA=ON -DCHEETAH_ENABLE_KVRS=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89;90;103;120" \
  -DCHEETAH_CUDA_SANITIZER_TESTS=ON
cmake --build build-gpu
ctest --test-dir build-gpu -R 'cheetah_(cuda|kvrs)' --output-on-failure
cmake --install build-gpu --prefix ./stage
```

The sanitizer switch registers memcheck and racecheck tests. GPU tests need
a device. A CPU consumer can omit CUDA even when using the same installation.
Request only the installed components you need, for example

```cmake
find_package(cheetah REQUIRED COMPONENTS kvrs cuda kvrs_cuda)
target_link_libraries(client PRIVATE cheetah::cheetah_kvrs
    cheetah::cheetah_cuda cheetah::cheetah_kvrs_cuda)
```

## Device stripes

Use at least one data shard and one parity shard, with at most 65,536 shards in total. Above 256 shards, the [device API](../include/cheetah/cheetah_cuda.h) requires an even byte count per shard.

Create one plan per concurrent stream. Allocate a contiguous, 16-byte aligned
device stripe with data shards first and parity last. Use the split kernel for
large stripes with 64 parity shards and 128-byte multiples. The tensor memory
path falls back to ordinary loads for device code compiled below SM 90.
Encode and verify enqueue work. Synchronize before using results on the host
or destroying the plan. A zero mismatch word means the checks passed.

Recover accepts up to the parity count in declared erasures. Locate and
correct handle erasures plus twice the number of unknown bad shards up to
the smaller of 64 and the parity count. Pass host indices and reserve 32
indices for unknown errors. Outside that bound, use an independent integrity
check before trusting any repair.

## Soft decoding

The [CPU interface](../include/cheetah/cheetah_kvrs.h) accepts `5 ≤ k ≤ n − 5` and `n ≤ 512`. Round the smaller of `k` and `n − k` up to a power of two. Its sum with the larger side must fit in the field. Supply 1–16 distinct hypotheses per coordinate and a cost from `k` through 8,192.

The Koetter–Vardy companion takes a row of symbol hypotheses and probabilities
per coordinate. Give the highest probability first. For a 64-symbol word
carrying 32 data symbols, try cost 64 first and raise the CPU budget for
harder frames. More constraints cost additional time and memory. The CPU
implementation allocates temporary storage and only commits a candidate
accepted by the supplied verifier. It supports the transform geometries
described in the header, using byte symbols or 16-bit tower symbols.

The synchronous CUDA companion specializes in 64/32 at cost 64. The host
assigns multiplicities and one warp processes each word. Supply 28 data
bytes followed by a little-endian IEEE CRC-32. Check the per-frame status
before reading the 32-byte output. CRC detects accidental errors and does
not authenticate a sender. CPU and GPU functions take host buffers for
this module.

For binary audits that inspect printable strings, add
`-DCMAKE_CUDA_FLAGS=--no-compress` with NVIDIA nvcc. This keeps device
images inspectable at the cost of larger CUDA archives. It has no effect
on CPU libraries. The 16-bit soft decoder selects GFNI with AVX-512 at
runtime on supported x86 CPUs and uses NEON on little-endian AArch64.
