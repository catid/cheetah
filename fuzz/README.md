# Cheetah codec checks

For a `4+2` stripe, two known erasures and one unknown error are two different repair cases. Each uses both parity equations. If a stripe has **both** two erasures and one error, the usual recovery guarantee no longer applies.

The three test programs here compare the codec's results with the original bytes, a scalar calculation or an API contract, depending on what the test knows.

## What does each program check?

| Program | Expected result |
|---|---|
| [`fuzz_cheetah_c_api`](fuzz_cheetah_c_api.cpp) | The C interface follows its return, buffer and lifetime contracts across plan reuse, parity edits, worker pools and block scrubbing. The source calls all 27 core functions and all three scrub functions. |
| [`fuzz_cheetah_codec`](fuzz_cheetah_codec.cpp) | Holding the wire engine fixed, supported native backends and thread counts agree on parity and erasure recovery. Data-only recovery leaves parity alone. |
| [`fuzz_shard_ec`](fuzz_shard_ec.cpp) | Within the correction budget, location and correction agree on the damaged indices and requested repairs reproduce the original bytes. Failed whole-shard correction leaves the stripe unchanged. |

## When should outputs be identical?

**Same engine, different CPU.** A `DIRECT` stripe encoded on a vector backend must match the scalar calculation for the same plan and data. Changing the engine can change parity. The [wire examples](../codec_details.md) show why `DIRECT` and `GF256_LCH` give different answers even at `4+2`.

The native comparison starts with scalar and checks available candidates from five x86 and three Arm backends. WebAssembly has a [separate Node test](../bindings/wasm/test_node.mjs). The native cases include 64, 128 and 192 bytes, which exercise a short packet, a whole packet and both together in `PHILCH32`.

**Same stripe, different repair requests.** Recovery of all shards must restore missing parity as well as data. For data-only repair the test compares the repaired data with the originals and checks that parity was left alone.

**Unknown errors.** If `2 × errors + erasures ≤ R`, the original codeword is unique within that bound. Beyond it, a decoder can find a different valid codeword. Where exact recovery is no longer guaranteed, the tests distinguish specific impossible cases from cases where a consistent result is possible.

## How can I check a build against fixed expectations?

From the repository root, use the [normal build](../docs/USAGE.md#how-do-i-build-it) and compare the committed [wire vectors](../tests/wire_vectors.json) with the independent calculation.

```sh
ctest --test-dir build --output-on-failure
python3 -B scripts/generate_wire_vectors_oracle.py --verify --self-test
```

The [block scrub tests](../tests/test_scrub_witness.cpp) check a separate contract. A scrub can commit successful repairs at one block offset even if another offset cannot be recovered. The [scrub guide](../docs/USAGE.md#how-do-i-scrub-part-of-a-shard) explains how to read the report.

<details>
<summary>How do these checks fit into the build?</summary>

[`cmake/fuzz.cmake`](../cmake/fuzz.cmake) defines the three optional libFuzzer targets. `CHEETAH_BUILD_FUZZERS` defaults to off. The separate `cheetah_fuzz_lib` uses the production baseline and SIMD sources with per-file instruction flags. Unity builds and link-time optimization are disabled for this library.

The optional targets use a POSIX-style Clang driver with libFuzzer support. For a libFuzzer driver the fixed-seed smoke tests default to 200 runs per target. They are separate from the regular CTest suite above.

</details>
