# Cheetah for Python

For the standalone [ctypes adapter](cheetah_ctypes.py), set `CHEETAH_LIB_PATH` to the installed shared library and add `bindings/python` to `PYTHONPATH`. Use `from cheetah_ctypes import encode, recover` for copying, byte-oriented erasure recovery. Pass `None` for missing shards.

What can you recover from four bytes of data and two bytes of parity? With the default `4+2` plan you can lose any two bytes if you know which ones are missing. Or you can find and correct one wrong byte without knowing its position.

## How do I try it?

Install `purrfec-cheetah` and import `cheetah_rs`. The package requires Python 3.9 or newer and has no third-party runtime dependencies.

```sh
python3 -m pip install purrfec-cheetah
```

For a checkout, run `python3 -m pip install ./bindings/python` from the repository root. A source build uses CMake, a C11 compiler, a C++20 compiler and Python development headers. The source distribution includes the native library sources.

```python
import cheetah_rs as rs

data = [bytes([b]) for b in (0x11, 0x22, 0x33, 0x44)]
with rs.Plan(k=4, r=2) as plan:
    parity = plan.encode(data)
    assert parity == [b"\x44", b"\x83"]

    # None marks a missing shard. The survivors are trusted.
    missing = [data[0], None, None, data[3], *parity]
    assert plan.recover(missing) == data
    assert plan.recover(missing, recover_all=True) == data + parity

    # Now the location is unknown. Only the second shard is wrong.
    damaged = [data[0], b"\x23", data[2], data[3], *parity]
    healed, report = plan.correct(damaged, flags=rs.CorrectFlags.ALL)
    assert report.error_indices == (1,)
    assert healed == data + parity
```

The same calls work with larger shards. Use equal, positive byte lengths divisible by `plan.granularity`. For a file, `rs.split_bytes(payload, plan.k, granularity=plan.granularity)` returns the padded data shards and original length. Save the length for `rs.join_bytes`.

## Which methods return copies?

| Task | Convenient result | With caller-owned buffers |
|---|---|---|
| Encode | `encode` returns `R` parity shards as `bytes`. | `encode_into` fills writable parity. |
| Recover known losses | `recover` returns `K` data shards, or all `K + R` with `recover_all=True`. | `recover_into` takes a boolean mask and writes the requested missing shards. |
| Correct unknown errors | `correct` returns a full shard list and an `ErrorReport`. | `correct_into` repairs in place and returns the report. |
| Inspect | `verify(data, parity)` returns a boolean. | `locate(shards)` reports error positions without changing the stripe. |

Use data first, then parity. A full `erased` mask uses `True` for missing entries. The default repair mode is data only. Request `RecoverFlags.ALL` for in-place parity recovery or `CorrectFlags.ALL` for parity correction. With data-only correction an erased parity entry can remain `None`.

Recovery needs at least `K` trustworthy survivors. For correction the usual limit is `2 × unknown errors + erasures ≤ R`. A parity match tells you the stripe is internally consistent. It cannot identify a different valid stripe. Check `report.truncated` if you limit `max_locations`.

## How do I reuse storage?

Contiguous buffers such as `bytes`, `bytearray`, `memoryview`, `mmap` and C-contiguous NumPy arrays can hold shards. Writable outputs must be disjoint. `recover_into` can read immutable survivors, while `correct_into` needs every shard it might repair to be writable.

Here the second byte changes from `22` to `23`. Its XOR delta is `01`. Applying that delta updates the existing parity without reading the other originals.

```python
import cheetah_rs as rs

with rs.Plan(4, 2) as plan:
    data = [bytearray([b]) for b in (0x11, 0x22, 0x33, 0x44)]
    parity = [bytearray(1) for _ in range(plan.r)]
    scratch = rs.Scratch.for_plan(plan, 1, max_updates=1)
    plan.encode_into(data, parity, workspace=scratch)

    update = rs.ParityUpdate.delta(1, b"\x01")
    plan.update_parity([update], parity, workspace=scratch)
    data[1][0] ^= 1
    assert parity == [b"\x45", b"\x81"]
    assert plan.verify(data, parity, workspace=scratch)
```

`ParityUpdate.replace(index, old, new)` computes the delta for you. Both forms change only parity. Keep the data and parity changes together when storing the stripe.

<details>
<summary>How much scratch do I need, and can I share a plan?</summary>

`Scratch.for_plan` reserves aligned workspace and reusable metadata. Its default covers the six core operations and up to `K` updates. To narrow this, pass an `OpMask` and `max_updates`. The separate `plan.scratch_bytes` and `plan.alloc_scratch` calls default to zero updates.

The extension releases the GIL during native codec work. A plan defaults to one native thread. You can share it across Python threads with separate workspaces and writable buffers. Keep all inputs stable until each call returns. Use `pool=` with a common `rs.ThreadPool` to share native workers across plans.

</details>

## How do I check individual blocks?

Choose **4 KiB** blocks when that size divides the shard length. Otherwise use a power of two that divides the length, with a minimum of 64 B.

For `PHILCH32` shards longer than 64 B, use **at least 128 B** per block. Splitting a 128 B group into two 64 B blocks changes which bytes form each symbol. If no suitable size divides the shard, check and repair whole shards instead.

Generate tags from a known-good stripe. Save them with the stripe ID and block size. Here a single 4 KiB block on each shard gives six 16-byte tags. Two damaged blocks have the same offset, and their intact tags tell the decoder which ones to rebuild.

```python
import cheetah_rs as rs

with rs.Plan(4, 2) as plan:
    data = [bytes([b]) * 4096 for b in (1, 2, 3, 4)]
    original = data + plan.encode(data)
    tags = bytearray(plan.witness_generate(42, original))
    assert len(tags) == 6 * 16

    shards = [bytearray(s) for s in original]
    shards[1][0] ^= 1
    shards[3][7] ^= 2
    report = plan.scrub_extents(42, shards, tags)
    assert report.blocks_healed == 1
    assert shards == original
```

For a preview, use `flags=rs.ScrubFlags.VERIFY_ONLY`. For repair, supply writable shards and writable tags if present. `plan.scrub_scratch_bytes` sizes the workspace separately. A scrub can repair some offsets and raise `UncorrectableError` for others. Inspect the exception's `report`.

## Can I try this on a file?

From `bindings/python` with the package installed, run `python3 examples/file_protect.py demo`. The [file example](https://github.com/catid/cheetah/blob/main/bindings/python/examples/file_protect.py) also supports `encode`, `verify` and `heal`. It uses its own `manifest.json` format, so use the same tool to write and read those directories.

Run `python3 examples/codec.py` for [examples of odd-length shards, updates and shared workers](https://github.com/catid/cheetah/blob/main/bindings/python/examples/codec.py).

Read the [usage guide](https://github.com/catid/cheetah/blob/main/docs/USAGE.md) for error handling and scrub limits, the [codec guide](https://github.com/catid/cheetah/blob/main/codec_details.md) for wire compatibility and the [type stubs](https://github.com/catid/cheetah/blob/main/bindings/python/cheetah_rs/__init__.pyi) for signatures.
