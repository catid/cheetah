# Using Cheetah

You have 29 bytes to store on six drives. Put eight bytes on each of four drives, filling the last three bytes with zeros. Put parity on the other two. Any four intact drives can reconstruct the 32 bytes. Keep **29** with the stripe so you know where the object ends.

Cheetah works on equal-length byte buffers. You choose the split, save the length and identify each buffer's position. The command-line tool handles those steps for a file.

[Build](#how-do-i-build-it) · [CLI](#how-can-i-try-the-command-line-tool) · [Engine choice](#which-engine-and-shard-length-should-i-use) · [Memory](#how-much-memory-do-i-need) · [C11](#recover-two-shards-in-c11) · [C++20](#find-and-correct-damage-in-c20) · [Updates](#how-do-i-change-data-without-re-encoding) · [Scrubbing](#how-do-i-scrub-part-of-a-shard) · [Bindings](#which-platforms-and-bindings-can-i-use)

## How do I build it?

Use CMake 3.20 or newer, a C11 compiler and a C++20 compiler. From the repository root on a desktop host, run the following commands.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/cheetah_basic_c_api
./build/cheetah_cpp_example
./build/cheetah_multithreaded_example
```

The examples show [the C API](../examples/basic_c_api.cpp), [the C++ wrapper](../examples/cpp_example.cpp) and [a multithreaded plan](../examples/multithreaded_example.cpp).

These paths assume a single-configuration generator. For a multi-configuration build, add `--config Release` to the build, `-C Release` to CTest and look under `build/Release` for the executables.

### Link an application

If Cheetah is a subdirectory of your project, add `add_subdirectory(cheetah)` and link your target to `cheetah::cheetah`. To use an installed package, run `cmake --install build --prefix /path/to/prefix` and set `CMAKE_PREFIX_PATH` to that prefix when configuring your application.

```cmake
cmake_minimum_required(VERSION 3.20)
project(recover LANGUAGES CXX)
find_package(cheetah 3 REQUIRED)
add_executable(recover recover.cpp)
target_link_libraries(recover PRIVATE cheetah::cheetah)
```

Use [recover.cpp from the quick start](../README.md#quick-start) for this project. The installed target also supports a C-only application including [cheetah.h](../include/cheetah.h). The C++ wrapper is in [cheetah.hpp](../include/cheetah.hpp).

For `pkg-config`, put the installed `lib/pkgconfig` directory on `PKG_CONFIG_PATH` if needed. The following builds the [C11 example](#recover-two-shards-in-c11) against a static installation on Linux.

```bash
cc -std=c11 -c recover.c -o recover.o `pkg-config --cflags cheetah`
cc recover.o -o recover `pkg-config --libs --static cheetah`
```

<details>
<summary>Which build options matter?</summary>

| CMake setting | Effect |
| --- | --- |
| `BUILD_SHARED_LIBS=ON` | Build a shared library. For the default standalone build the library is static. |
| `CHEETAH_BUILD_TESTS=OFF` | Omit the test suite. |
| `CHEETAH_BUILD_EXAMPLES=OFF` | Omit the three example programs. |
| `CHEETAH_BUILD_CLI=OFF` | Omit the `cheetah` executable. |
| `CHEETAH_INSTALL=OFF` | Omit installation rules, useful for an embedded build. |
| `CHEETAH_ENABLE_CUDA=OFF` | Set to `ON` for the [CUDA library](CUDA_AND_COMPANIONS.md). |
| `CHEETAH_ENABLE_KVRS=OFF` | Set to `ON` for soft decoding. With CUDA enabled this also builds `cheetah_kvrs_cuda`. |
| `CHEETAH_SVE2=OFF` | Linux AArch64 alias for `CHEETAH_SVE2_EXTRAS`. Controls optional two-table strips within the [SVE2 backend](../simd_details.md). |
| `CHEETAH_PGO_MODE=OFF` | Use the default build without profile-guided optimization. |

The library sets instruction flags separately for each backend. Leave architecture-wide flags such as `-march=native` off the library build. The [hardware guide](../simd_details.md) covers runtime detection and isolation.

</details>

## How can I try the command-line tool?

<details>
<summary>Can I use a prebuilt CLI on Linux?</summary>

From [Releases](https://github.com/catid/cheetah/releases), download `SHA256SUMS.txt` and one package ending in `-linux-x86_64.tar.gz` or `-linux-arm64.tar.gz` to a fresh directory. Run `sha256sum --check --ignore-missing SHA256SUMS.txt` there. Check that the chosen filename reports `OK`.

Extract the package and run `./bin/cheetah selftest` from the extracted directory. In the examples below, substitute `./bin/cheetah` for `./build/cheetah`.

The [release workflow](../.github/workflows/release.yml) links `libstdc++` and `libgcc` statically and checks that the binary requires no glibc symbol newer than `GLIBC_2.35`.

</details>

Use a fresh directory name for the encoded stripe. This example moves one of the files aside to simulate a missing data shard.

```bash
printf 'How many shards do you need?\n' > message.txt
./build/cheetah encode -k 4 -r 2 -s 8 message.txt -o example-stripe
./build/cheetah verify example-stripe
mv -f example-stripe/data_000001.bin data-backup.bin
./build/cheetah decode example-stripe -o copy.txt
cmp message.txt copy.txt
./build/cheetah correct example-stripe -o healed.txt
cmp data-backup.bin example-stripe/data_000001.bin
./build/cheetah verify example-stripe
```

`decode` writes a reassembled file. `correct` also writes repaired shard files back to the stripe directory. The manifest `cheetah_stripe.json` records the length, counts, engine and FNV-1a digest. The CLI checks the payload digest and zero fill before writing a reconstructed object. Protect the manifest independently.

Omit `-s` to have the CLI round the required length per shard up to a multiple of 64 B, with a minimum of 64 B. An explicit length must fit the object and meet the plan's granularity. The library itself accepts a one-byte shard on a byte-field plan.

The CLI budgets **4 GiB** by default for stripe operations and benchmarking. Allow room for the plan and scratch as well as the shards. The `--max-mem-mb` option takes **MiB**, so `./build/cheetah verify example-stripe --max-mem-mb 8192` sets an 8 GiB budget.

| Command | What to check |
| --- | --- |
| `info -k 10 -r 6 -s 923` | Resolved engine, ISA, thread count and workspace |
| `verify example-stripe` | Requires a complete stripe. Exit 0 for valid, 1 for a missing shard file, 2 for a parity, digest or padding mismatch. |
| `locate example-stripe --json` | Read-only diagnosis that treats missing files as erasures. Exit 0 for clean, 2 for located errors or erasures, 3 for unrecoverable input. |
| `correct example-stripe` | Repairs data and parity by default. With `--data-only`, parity can remain missing or damaged even on success. |
| `decode example-stripe -o copy.txt` | Use for known erasures with trusted survivors. Both decode and correct use exit 3 for unrecoverable data. |
| `selftest` | Compare available backends. `--full` adds a wide stripe. |

With zero parity, CLI `verify` still checks the manifest's FNV-1a digest and zero padding. With parity, use `locate` if files might be missing. When all data is present and it finds no unknown errors, `locate` also checks the digest and padding, even if parity is missing. A failed check here returns 3.

Exit 1 indicates a command or execution error. See `cheetah command --help` for command-specific flags. To time a local workload, vary the counts, shard length, thread count and fault count.

```bash
./build/cheetah bench -k 192 -r 64 -s 65536 -t 4 -e 8 --iters 11 --json
```

## Which engine and shard length should I use?

Start with `CHEETAH_ENGINE_AUTO`. For `K ≥ 1`, `R ≥ 0` and `N = K + R ≤ 16,777,216`, the counts alone select the wire format. With parity present, the [plan builder](../src/cheetah.cpp) uses this table.

| Total shards | Condition | Resolved engine | S must be a multiple of |
| --- | --- | --- | ---: |
| 2–256 | `R ≤ 4` or `K ≤ 4` | `DIRECT` | 1 B |
| 2–256 | Both counts at least 5 | `GF256_LCH` | 1 B |
| 257–65,536 | `R ≤ 2` | `DIRECT` | 2 B |
| 257–65,536 | `R ≥ 3` | `PHILCH16` | 2 B |
| 65,537–16,777,216 | Any positive `R` | `PHILCH32` | 4 B |

A `10+6` plan therefore selects `GF256_LCH`. A `4+10` plan selects `DIRECT`. An explicit `DIRECT` plan also accepts `10+6`, but produces different parity. See the [worked examples](../codec_details.md).

Persist **`K`, `R`, exact `shard_bytes`, resolved engine, shard indices and original object length**. The tower fields group bytes into planes, including a compact final group that depends on the length. Preserve the order of the data and parity buffers. The ISA and worker count are local choices.

<details>
<summary>When can I force an engine or use zero parity?</summary>

Use `CHEETAH_ENGINE_DIRECT` up to 65,536 total shards. Its divisor is 1 through 256 shards and 2 above that. `CHEETAH_ENGINE_GF256_LCH` is limited to 256 shards. `CHEETAH_ENGINE_PHILCH16` and `CHEETAH_ENGINE_PHILCH32` accept up to 65,536 and 16,777,216 shards respectively. With parity they require multiples of 2 and 4 even for small counts.

A single parity shard is the XOR of the originals. For other shapes, assume that different engine choices require different parity. Use `cheetah_plan_engine` and `cheetah_plan_granularity` to inspect the actual plan.

With `R = 0`, `AUTO` selects `DIRECT` through 256 shards, `PHILCH16` through 65,536 and `PHILCH32` above that. The divisor is always 1. Encode, intact recovery and updates need no workspace.

Without parity, an erasure cannot be recovered. The library's `cheetah_plan_verify` and scrubbing operations need parity. Locating or correcting an intact stripe without parity returns `CHEETAH_UNSUPPORTED`. The CLI can still check the stored digest and padding independently.

</details>

## How much memory do I need?

A complete stripe occupies `N × S` bytes, plus the pointer arrays, masks, plan and scratch space. For a `32+32` stripe of 923-byte shards that is 59,072 bytes of shard storage. Scratch depends on the operation, backend and plan.

1. Create a reusable `CheetahPlan` from `K`, `R` and optional `CheetahOptions`.
2. Call `cheetah_plan_scratch_bytes(plan, S, mask, max_updates, &bytes)`. OR the operation bits for calls that will reuse the buffer **sequentially**. The result is the maximum capacity needed by the supported operations in the mask.
3. Allocate once with `cheetah_alloc_aligned(bytes)` and release with `cheetah_free_aligned`. When the query succeeds with zero bytes, pass `NULL, 0`.
4. Give each concurrent call its own scratch, writable outputs and report. Keep the plan and any borrowed pool alive until all calls finish.

| Operation | C function | C++ method | Scratch bit |
| --- | --- | --- | --- |
| Make parity | `cheetah_plan_encode` | `encode` | `CHEETAH_OP_ENCODE` |
| Fill missing shards | `cheetah_plan_recover` | `recover` | `CHEETAH_OP_RECOVER` |
| Check all parity | `cheetah_plan_verify` | `verify` | `CHEETAH_OP_VERIFY` |
| Find corrupt indices | `cheetah_plan_locate` | `locate` | `CHEETAH_OP_LOCATE` |
| Repair in place | `cheetah_plan_correct` | `correct` | `CHEETAH_OP_CORRECT` |
| Apply data changes | `cheetah_plan_update_parity` | `update_parity` | `CHEETAH_OP_UPDATE` |

`CHEETAH_OP_ALL` includes these six bits. Supply the largest update batch you will use, at most `K`. The default `max_updates = 0` reserves no update-specific space. Scrubbing has a [separate query](#how-do-i-scrub-part-of-a-shard).

<details>
<summary>Why do some calls need no scratch?</summary>

Some operations need only stack space and the tables already stored in the plan. For example, a `4+2` byte-field `DIRECT` plan needs zero bytes for `CHEETAH_OP_VERIFY`. The same plan can still need workspace for encoding or recovery.

The answer can change with the backend. For `65,534+2` on x86-64, the [GFNI implementation of two-byte DIRECT](../src/internal/regime0/regime0_direct.cpp) uses a table of 65,534 pointers for verification. At eight bytes each, rounded up to 64 bytes, the query returns **524,288 bytes**. The [portable implementation](../src/internal/portable/portable_codecs.cpp) returns zero for the same operation.

The [small-update rule](#how-do-i-change-data-without-re-encoding) is independent of verification. A batch of up to four changes with at most 64 parity shards needs zero bytes for `CHEETAH_OP_UPDATE`.

</details>

### Which buffers may overlap?

- Each shard is `0 < S ≤ SIZE_MAX / 4` bytes for the core operations. Shard and delta pointers may start at any byte. A non-null workspace must be **64-byte aligned**, even when you supply your own allocator.
- Writable regions must be disjoint from each other, the plan, descriptor arrays, masks and read-only inputs. Include the output flag, report and index storage in this rule. Two read-only inputs may share storage.
- Keep input storage stable throughout a call. In-place repair reads survivors and writes the buffers it repairs. Reserve a writable buffer for every index the call might heal.

For recovery and correction, `CHEETAH_FLAG_PREVALIDATED` skips pairwise shard overlap checks and workspace overlap checks against the plan, shard pointer array, erasure mask and shard buffers. Use it only when your allocator or caller enforces the **entire** disjointness contract, including report and index storage. Size, alignment and required-pointer checks still apply.

The six core operations leave destination shard bytes unchanged on an error return when the buffer contract is met. Scratch and diagnostic outputs can change. A successful verification can report a mismatch, so always inspect **both** the status and the output flag.

<details>
<summary>How do threads and reuse interact?</summary>

`NULL` options, `cheetah_options_default()` and `cheetah::Options{}` select one thread. A zero-initialized **C** options struct selects `num_threads = 0`, which requests automatic sizing. Without a shared pool, the plan sizes its worker team at creation and assumes 4 KiB if `hint_shard_bytes` is zero. Give it a representative upper size divisible by the plan granularity. Later calls can use different lengths.

A positive thread request is subject to available CPUs. A borrowed `options.pool` takes precedence over `num_threads`. Keep the pool alive longer than every plan using it. A busy pool can leave a concurrent caller doing the work itself. See the [thread-count example](../examples/multithreaded_example.cpp).

`spin_hold_us = 0` selects the 1,500 µs default. `CHEETAH_SPIN_HOLD_OFF` disables idle spinning. `nt_policy` accepts `CHEETAH_NT_AUTO`, `CHEETAH_NT_OFF` or `CHEETAH_NT_ALWAYS`. Streaming stores depend on alignment and kernel support.

</details>

## Recover two shards in C11

For `recover`, pass `N` pointers in **data first, then parity** order and a required `N`-byte erasure mask. Any nonzero byte marks a missing shard. Its pointer names the destination. The surviving shards are read-only.

Here is a complete `recover.c`. It checks the same parity bytes as the [C++ quick start](../README.md#quick-start), loses two shards and checks the recovered bytes.

```c
#include <cheetah.h>
#include <stdio.h>

int main(void) {
    uint8_t bytes[6] = {0x11, 0x22, 0x33, 0x44, 0, 0};
    const void *data[4] = {bytes, bytes+1, bytes+2, bytes+3};
    void *parity[2] = {bytes+4, bytes+5};
    void *shards[6] = {bytes, bytes+1, bytes+2, bytes+3, bytes+4, bytes+5};
    uint8_t erased[6] = {0, 1, 1, 0, 0, 0};

    CheetahPlan *plan = NULL;
    size_t size = 0;
    void *ws = NULL;
    int failed = 1;
    CheetahResult rc = cheetah_plan_create(4, 2, NULL, &plan);
    if (rc != CHEETAH_SUCCESS) goto done;
    rc = cheetah_plan_scratch_bytes(plan, 1,
            CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0, &size);
    if (rc != CHEETAH_SUCCESS) goto done;
    if (size && !(ws = cheetah_alloc_aligned(size))) {
        rc = CHEETAH_OUT_OF_MEMORY;
        goto done;
    }

    rc = cheetah_plan_encode(plan, 1, data, parity, ws, size);
    if (rc != CHEETAH_SUCCESS || bytes[4] != 0x44 || bytes[5] != 0x83)
        goto done;
    bytes[1] = bytes[2] = 0;
    rc = cheetah_plan_recover(plan, 1, shards, erased,
                              CHEETAH_RECOVER_ALL, ws, size);
    failed = rc != CHEETAH_SUCCESS || bytes[1] != 0x22 || bytes[2] != 0x33;
done:
    if (rc != CHEETAH_SUCCESS) fprintf(stderr, "%s\n", cheetah_result_string(rc));
    cheetah_free_aligned(ws);
    cheetah_plan_destroy(plan);
    return failed;
}
```

`CHEETAH_RECOVER_DATA_ONLY` writes only missing originals. Erased parity pointers may then be null. `CHEETAH_RECOVER_ALL` needs space for every missing shard. Both count erased parity toward the limit `s ≤ R`. Clear the mask yourself before reusing it.

## Find and correct damage in C++20

Use `recover` only when you trust every survivor. If some may be corrupt, `locate` reports the unknown positions and `correct` reconstructs the stripe. You can call `correct` directly if you don't need a read-only preview.

This program loses one data shard and silently changes a parity byte. With `R = 3` it uses exactly the available budget, `2 × 1 + 1 = 3`.

```cpp
#include <cheetah.hpp>
#include <array>
#include <cstdint>
#include <span>

int main() {
    constexpr size_t S = 923;
    cheetah::Plan plan(4, 3);
    auto scratch = plan.make_scratch(S);
    std::array<std::array<uint8_t, S>, 7> shards{};
    auto stripe = std::span{shards};
    for (unsigned i = 0; i < 4; ++i)
        shards[i].fill(static_cast<uint8_t>(i + 1));
    if (plan.encode(S, stripe.first(4), stripe.last(3), scratch) != CHEETAH_SUCCESS)
        return 1;
    const auto intact = shards;

    shards[5][42] ^= 0xa5;
    bool valid = true;
    if (plan.verify(S, stripe.first(4), stripe.last(3), valid, scratch)
            != CHEETAH_SUCCESS || valid)
        return 1;

    shards[1].fill(0);
    std::array<uint8_t, 7> erased{0, 1, 0, 0, 0, 0, 0};
    if (plan.locate(S, shards, erased, scratch) != CHEETAH_SUCCESS)
        return 1;
    auto bad = scratch.error_indices();
    if (bad.size() != 1 || bad[0] != 5) return 1;

    if (plan.correct(S, shards, erased, CHEETAH_CORRECT_ALL, scratch)
            != CHEETAH_SUCCESS)
        return 1;
    return shards == intact ? 0 : 1;
}
```

The range overloads accept sized ranges such as these arrays and spans. Keep their backing storage alive. With no explicit report, read `scratch.error_indices()` before reusing the scratch. For a C-style pointer array, use the [pointer overloads](../include/cheetah.hpp). Their argument order can differ, particularly for `correct`.

The convenience constructors can throw on setup failure or abort in exception-free builds. For status returns use `cheetah::Plan::create`, `Scratch::ensure_for` and `Scratch::ensure_for_scrub`. These setup calls can allocate. Range overloads need the extra pointer and mask storage that the plan-aware scratch helpers prepare.

### What is in a report?

The C API requires a `CheetahErrorReport` for `cheetah_plan_locate`. It is optional for `cheetah_plan_correct`. For both calls, `erased = NULL` means no erasures. Pass an empty span for the equivalent C++ range call.

- Set `error_indices` and `max_locations` before calling. For counts alone set them to `NULL` and zero.
- On success, `num_errors` counts **unknown** corrupt shards and `num_erasures` counts marked ones. The returned indices are sorted and include parity positions starting at `K`.
- If `num_errors > max_locations`, the array contains the first indices that fit and `flags_out` has `CHEETAH_REPORT_TRUNCATED`. The total count is still available.

`CHEETAH_CORRECT_DATA_ONLY` leaves parity alone, including corrupt parity. An erased parity pointer may be null in that mode. `CHEETAH_CORRECT_ALL` needs all `N` buffers available for repair. Use `locate` when you want all shard buffers to remain read-only.

<details>
<summary>What if the corruption exceeds the guarantee?</summary>

With `s` known erasures, the decoder guarantees the original codeword for at most `floor((R − s) / 2)` unknown errors. More erasures than parity give `CHEETAH_NEED_MORE_DATA`. If no codeword fits the bounded-distance radius, the decoder returns `CHEETAH_UNCORRECTABLE`. Beyond the bound a different valid codeword can be close enough to pass.

`CHEETAH_CORRECT_COLLABORATIVE_IRS` opts correction into an additional solver. It combines evidence from several symbol positions. For `m` independent sequences and `e` unknown positions, `m × (R − s − e) ≥ e` is a necessary equation count. Even then the solver needs full rank and checks the candidate against the whole stripe.

This can help with independent errors spread across many bytes, up to a ceiling of `R − s − 1`. Correlated errors can supply little extra information. Keep the ordinary bound for capacity planning. See [syndromes](math/06-shard-ec-syndromes.md) and [solvers](math/07-shard-ec-solvers-and-repair.md).

</details>

## How do I change data without re-encoding?

Start with parity for the **old** stripe. An update changes parity only. Apply the corresponding data changes yourself and keep the two writes consistent in your storage system.

| Input to `CheetahParityUpdate` | `old_data` | `new_data` | What the encoder applies |
| --- | --- | --- | --- |
| Both versions | Old shard | New shard | `old XOR new` |
| Precomputed delta | `NULL` | Delta bytes | Delta as supplied |

Both forms take `S` bytes per supplied buffer. A batch contains `0 ≤ U ≤ K` descriptors. Indices can be unsorted and repeated.

For example, two replacements `A → B` and `B → C` for one index combine into `A XOR C`. Two copies of the same delta cancel.

This C11 program applies both forms and verifies the result. It then shows the read-only location and in-place correction calls on the updated stripe.

```c
#include <cheetah.h>
#include <string.h>

int main(void) {
    enum { K = 4, R = 3, N = K + R, S = 7 };
    uint8_t buf[N][S] = {{1}, {2}, {3}, {4}};
    uint8_t next[S] = {9, 8}, delta[S] = {0, 0x10};
    CheetahParityUpdate updates[2] = {{buf[2], next, 2}, {NULL, delta, 0}};
    const void *data[K] = {buf[0], buf[1], buf[2], buf[3]};
    void *parity[R] = {buf[4], buf[5], buf[6]};
    const void *check[R] = {buf[4], buf[5], buf[6]};
    const void *readable[N];
    void *shards[N];
    for (unsigned i = 0; i < N; ++i) readable[i] = shards[i] = buf[i];

    CheetahPlan *plan = NULL;
    void *ws = NULL;
    size_t size = 0;
    int failed = 1;
    uint8_t valid = 0, erased[N] = {0, 1};
    uint32_t indices[R];
    CheetahErrorReport report = {.error_indices = indices, .max_locations = R};

    if (cheetah_plan_create(K, R, NULL, &plan) != CHEETAH_SUCCESS) goto done;
    if (cheetah_plan_scratch_bytes(plan, S, CHEETAH_OP_ALL, 2, &size)
            != CHEETAH_SUCCESS) goto done;
    if (size && !(ws = cheetah_alloc_aligned(size))) goto done;
    if (cheetah_plan_encode(plan, S, data, parity, ws, size) != CHEETAH_SUCCESS)
        goto done;
    if (cheetah_plan_update_parity(plan, S, updates, 2, parity, NULL, 0)
            != CHEETAH_SUCCESS) goto done;
    memcpy(buf[2], next, S);
    for (unsigned b = 0; b < S; ++b) buf[0][b] ^= delta[b];
    if (cheetah_plan_verify(plan, S, data, check, &valid, ws, size)
            != CHEETAH_SUCCESS || !valid) goto done;

    memset(buf[1], 0, S);
    buf[2][0] ^= 1;
    if (cheetah_plan_locate(plan, S, readable, erased, &report, ws, size)
            != CHEETAH_SUCCESS || report.num_errors != 1 || indices[0] != 2)
        goto done;
    if (cheetah_plan_correct(plan, S, shards, erased, CHEETAH_CORRECT_ALL,
                              &report, ws, size) != CHEETAH_SUCCESS) goto done;
    failed = buf[1][0] != 2 || memcmp(buf[2], next, S) != 0;
done:
    cheetah_free_aligned(ws);
    cheetah_plan_destroy(plan);
    return failed;
}
```

The update alone accepts `NULL, 0` because `R ≤ 64` and `U ≤ 4`. Other operations in the program use the queried workspace. In C++ construct descriptors with `cheetah::make_replace_update` and `cheetah::make_delta_update`, then pass a span of descriptors to `plan.update_parity(S, updates, parity, scratch)`.

For a zero-length batch, the C descriptor pointer may be null. The parity buffers are read and modified in place for nonempty updates. If the old parity may already be wrong, check it before applying the change. See the [update cost measurements](benchmark_tables.md#how-much-does-an-overwrite-cost).

## How do I scrub part of a shard?

For a 1 MiB shard split into 4 KiB blocks, there are 256 block positions. The scrubber handles the same position across all `N` shards as a small stripe. Damage near the beginning of one drive and the end of another can fall in separate recovery budgets.

The [scrub API](../include/cheetah/scrub.h) accepts a power-of-two block size from 64 B through `CHEETAH_SCRUB_MAX_BLOCK_BYTES`. It must divide `S` and respect the field granularity. Zero selects 4 KiB.

**For `PHILCH32` shards longer than 64 B, use blocks of at least 128 B.** The size check accepts 64 B, but [the first 64 bytes of a packet](../codec_details.md#can-i-process-two-halves-separately) can differ from a standalone 64-byte encoding. A 64-byte shard can still be scrubbed as one block.

The implementation caps `S` for scrubbing at 1 TiB on 64-bit hosts and 1 GiB on 32-bit hosts.

**With tags**, generate `N × (S / block_bytes)` witnesses after encoding good data. Each takes 16 bytes. Store them in shard order, indexed by `shard_index × blocks_per_shard + block_index`. Reuse the same stripe ID and block size on every check. Refresh tags for legitimate changes, including parity changes.

**Without tags**, pass `NULL` in C or an empty tag span in C++. The scrubber tries bounded-distance correction separately for each dirty block position. It can retry unresolved positions using suspect shard indices found at other offsets.

### Try a tagged repair

Here two drives have damaged bytes at the same offset. Two parity shards would ordinarily correct one unknown error. Intact tags identify both locations, so the scrubber can recover the two blocks.

```cpp
#include <cheetah.hpp>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

int main() {
    constexpr size_t S = 8192, block = 4096;
    constexpr uint64_t id = 42;
    cheetah::Plan plan(4, 2);
    auto encode = plan.make_scratch(S, CHEETAH_OP_ENCODE);
    auto scrub = plan.make_scrub_scratch(S, block);
    std::vector<std::array<uint8_t, S>> shards(6);
    shards[0][17] = 3;
    shards[1][17] = 9;
    auto stripe = std::span{shards};
    if (plan.encode(S, stripe.first(4), stripe.last(2), encode) != CHEETAH_SUCCESS)
        return 1;

    std::array<cheetah::Witness128, 6 * (S / block)> tags{};
    if (plan.witness_generate(id, S, block, shards, tags, scrub) != CHEETAH_SUCCESS)
        return 1;
    shards[0][17] ^= 1;
    shards[1][17] ^= 2;
    cheetah::ScrubReport report{};
    if (plan.scrub_extents(id, S, block, shards, tags, scrub,
                           CHEETAH_SCRUB_DEFAULT, &report) != CHEETAH_SUCCESS)
        return 1;
    return shards[0][17] != 3 || shards[1][17] != 9 ||
           report.blocks_healed != 1 || report.bytes_rewritten != 2 * block;
}
```

The C equivalents are `cheetah_plan_scrub_scratch_bytes`, `cheetah_plan_witness_generate` and `cheetah_plan_scrub_extents`. The first sizes scratch for either mode. Tag generation itself accepts `NULL, 0` workspace. Scrubbing needs the queried workspace and all `N` shard buffers.

**A scrub commits per block position.** A return of `CHEETAH_UNCORRECTABLE` can mean other positions were repaired successfully. Check `uncorrectable_blocks`. Use `CHEETAH_SCRUB_VERIFY_ONLY` for a read-only preview and `CHEETAH_SCRUB_DATA_ONLY` to leave parity and its tags untouched. Both modes still inspect parity.

<details>
<summary>What limits a tagged or tagless repair?</summary>

For each position, count damaged data or parity blocks plus damaged tags. If both a block and its tag are damaged, count them twice. The tagged guarantee assumes the witnesses flag all affected positions and the sum is at most `R`.

The scrubber checks parity too. If the bytes already satisfy parity, a tag-only repair writes no shard bytes.

With fewer than `R` mismatches, extra parity equations check the proposal. With exactly `R`, every flagged position must have unchanged bytes or a stored tag matching the reconstruction. More than `R` mismatches leave that block position uncorrectable.

Without tags, the first pass guarantees correction of at most `floor(R / 2)` unknown corrupt shards at each block position. The retry uses a nonempty suspect set of at most `R − 1` indices by default. It succeeds when those suspects cover the remaining damage and the parity checks pass. Beyond the ordinary radius, a different valid codeword can also pass.

`CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION` relaxes the boundary checks. In tagless mode it allows `R` suspected positions, leaving no spare parity check. With tags it allows recovery at `R` mismatches even if both the block and tag at one position are damaged. Only use this when you have independent evidence for the suspect set.

`blocks_healed` counts block positions with an in-scope shard repair, including proposed repairs under verify-only. `tags_regenerated` counts tags separately. A block with only tag damage counts as neither clean nor healed. `bytes_rewritten` includes tag writes and is zero in verify-only mode. See the [witness analysis](math/09-subblock-witness-scrub.md).

</details>

## How do I interpret a result code?

| Result | What to do |
| --- | --- |
| `CHEETAH_SUCCESS` | Inspect the operation's outputs, especially the validity byte on verify. |
| `CHEETAH_NEED_MORE_DATA` | Supply more intact shards. More than `R` were marked missing. |
| `CHEETAH_UNCORRECTABLE` | Check the erasure mask and consult another copy. For scrub, read the per-extent report. |
| `CHEETAH_INVALID_COUNTS` | Check `K ≥ 1` and `K + R ≤ CHEETAH_MAX_SHARDS`. |
| `CHEETAH_INVALID_SIZE` | Check length, divisor and arithmetic limits. |
| `CHEETAH_INVALID_ARGUMENT` | Check pointers, descriptor counts, overlapping regions, option values and flags. |
| `CHEETAH_BAD_ALIGNMENT` | Align the workspace to 64 B. |
| `CHEETAH_WORKSPACE_TOO_SMALL` | Repeat the query for this plan, length, operation and batch capacity. |
| `CHEETAH_UNSUPPORTED` | Check engine capacity and whether the operation requires parity. |
| `CHEETAH_PLATFORM_UNSUPPORTED` | The requested backend is unavailable. Select `CHEETAH_ISA_AUTO`. |
| `CHEETAH_OUT_OF_MEMORY` | Check resources for creating a plan, pool or wrapper buffers. |
| `CHEETAH_INTERNAL_ERROR` | Preserve the inputs and report a reproducible failure. |

<details>
<summary>Which functions does the C ABI export?</summary>

The [ELF version map](../cmake/cheetah.map) groups 30 functions under two version tags. The 27 core functions in [cheetah.h](../include/cheetah.h) use `CHEETAH_2.0`. The three scrub functions in [scrub.h](../include/cheetah/scrub.h) use `CHEETAH_2.1`. Public result and option enums occupy 32 bits.

| Purpose | Exported functions |
| --- | --- |
| Defaults and names | `cheetah_options_default`, `cheetah_detected_isa`, `cheetah_engine_name`, `cheetah_isa_name`, `cheetah_result_string` |
| Aligned memory | `cheetah_alignment`, `cheetah_alloc_aligned`, `cheetah_free_aligned` |
| Worker pool | `cheetah_thread_pool_create`, `cheetah_thread_pool_num_threads`, `cheetah_thread_pool_destroy` |
| Plan lifetime | `cheetah_plan_create`, `cheetah_plan_destroy` |
| Implementation | `cheetah_plan_engine`, `cheetah_plan_engine_detail`, `cheetah_plan_isa`, `cheetah_plan_num_threads` |
| Geometry and scratch | `cheetah_plan_original_count`, `cheetah_plan_recovery_count`, `cheetah_plan_granularity`, `cheetah_plan_scratch_bytes` |
| Coding | `cheetah_plan_encode`, `cheetah_plan_recover`, `cheetah_plan_update_parity` |
| Whole-shard checks | `cheetah_plan_verify`, `cheetah_plan_locate`, `cheetah_plan_correct` |
| Sub-block checks | `cheetah_plan_scrub_scratch_bytes`, `cheetah_plan_witness_generate`, `cheetah_plan_scrub_extents` |

</details>

## Which platforms and bindings can I use?

| Environment | Start here |
| --- | --- |
| Python | `pip install purrfec-cheetah`, then `import cheetah_rs`. See the [buffer examples](../bindings/python/README.md). |
| Rust | [Safe wrapper](../bindings/rust/cheetah-ec/README.md), [raw FFI](../bindings/rust/cheetah-sys/README.md) and [workspace instructions](../bindings/rust/README.md). Try the [codec example](../bindings/rust/cheetah-ec/examples/codec.rs). |
| Go | [cgo package](../bindings/go/README.md) and [demo](../bindings/go/cmd/demo/main.go) |
| WebAssembly | [JavaScript module](../bindings/wasm/cheetah.mjs), [TypeScript types](../bindings/wasm/cheetah.d.ts) and [Node tests](../bindings/wasm/test_node.mjs) |
| Apple | [Swift package](../Package.swift) and [module map](../include/module.modulemap) expose `import CCheetah` on iOS 15+, macOS 12+, tvOS 15+ and visionOS 1+. The [XCFramework script](../scripts/build_ios_xcframework.sh) builds iOS device and simulator targets. |
| Android | Set `ANDROID_NDK_HOME` and run [build_android.sh](../scripts/build_android.sh). It builds `arm64-v8a`, `armeabi-v7a` and `x86_64` by default and checks 16 KiB load segment alignment. |
| Linux on Arm | Use the ordinary CMake build. Runtime detection selects a compiled backend appropriate to the device. |

<details>
<summary>How do I build the mobile libraries?</summary>

On macOS with Xcode and CMake, run `bash scripts/build_ios_xcframework.sh`. The output is `build-ios-xcframework/Cheetah.xcframework`. It contains a static arm64 library for devices and a universal arm64/x86_64 library for simulators. The default deployment target is iOS 15.

For Android, point `ANDROID_NDK_HOME` or `ANDROID_NDK_ROOT` at an NDK r23 or newer and run `bash scripts/build_android.sh`. Look under `build-android/` for each ABI's shared library. Set `ANDROID_ABIS` to a space-separated subset or `ANDROID_API_LEVEL` to override the default of 24.

</details>

### WebAssembly from Node

With Clang and a WASI sysroot, run the [build script](../scripts/build_wasm.sh) and test both modules.

```bash
WASI_SYSROOT=/path/to/wasi-sysroot bash scripts/build_wasm.sh
node bindings/wasm/test_node.mjs
```

The CMake switch `CHEETAH_WASM_RELAXED_SIMD` defaults to `OFF`. TypeScript users can load the [NodeNext declarations](../bindings/wasm/cheetah.d.mts).

The output directory is `build-wasm/dist`. Use `cheetah_simd128.wasm` on a runtime that supports SIMD128 and `cheetah_scalar.wasm` otherwise, or set `WASM_RELAXED_SIMD=ON` when building to emit `cheetah_relaxed_simd128.wasm` and probe tiers automatically with `loadCheetahWasmAuto`. Save this example as `recover.mjs` in the repository root.

```js
import { readFile } from "node:fs/promises"
import { loadCheetahWasm } from "./bindings/wasm/cheetah.mjs"

const bytes = await readFile("build-wasm/dist/cheetah_scalar.wasm")
const wasm = await loadCheetahWasm(bytes)
const stripe = wasm.createStripe(4, 2, 1)
try {
    for (let i = 0; i < 4; i++) stripe.shardView(i)[0] = (i + 1) * 0x11
    stripe.encode()
    stripe.shardView(1)[0] = 0
    stripe.erasedMaskView().set([0, 1, 0, 0, 0, 0])
    stripe.recover()
    if (stripe.shardView(1)[0] !== 0x22 || !stripe.verify())
        throw new Error("Recovery failed")

    stripe.erasedMaskView().fill(0)
    stripe.shardView(2)[0] ^= 1
    const repair = stripe.correct()
    if (!repair.ok || repair.errorIndices[0] !== 2 || !stripe.verify())
        throw new Error("Correction failed")
} finally {
    stripe.destroy()
}
```

Clear the mask after recovering all missing shards. By default, `locate()` and `correct()` use the current mask. Both return a report. Check `ok` before reading `errorIndices`, then check `truncated` if you limited the number of locations.

The session owns its buffers. `shardView` and `erasedMaskView` borrow WebAssembly memory. Reacquire views after memory grows. Copy out any bytes you want to keep before calling `destroy()`. The freestanding modules run single-threaded.

[Codec guide](../codec_details.md) · [SIMD and hardware](../simd_details.md) · [Wire vectors](../tests/wire_vectors.json) · [Test harnesses](../fuzz/README.md) · [Security policy](../SECURITY.md) · [License](../License.md)
