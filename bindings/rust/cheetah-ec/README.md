# Cheetah for Rust slices

Start with four one-byte shards, `11 22 33 44` in hex. A `4+2` plan adds `44 83`. Lose the middle two bytes and the same plan can reconstruct them from the remaining four. With one wrong byte and no erasures, it can also locate and repair the error.

## How do I recover a stripe?

Run `cargo add purrfec-cheetah` in your project. The default build needs a C++20 compiler. This complete example uses only fixed-size arrays for the shards.

```rust
use purrfec_cheetah::{Error, ParityUpdate, Plan, Scratch, CORRECT_ALL};

fn main() -> Result<(), Error> {
    let plan = Plan::new(4, 2)?;
    let mut scratch = Scratch::for_plan(&plan, 1)?;
    let mut shards = [[0x11u8], [0x22], [0x33], [0x44], [0], [0]];

    let (data, parity) = shards.split_at_mut(4);
    plan.encode(data, parity, &mut scratch)?;
    assert_eq!(parity, &[[0x44], [0x83]]);

    let erased = [false, true, true, false, false, false];
    shards[1] = [0];
    shards[2] = [0];
    plan.recover(&mut shards, &erased, true, &mut scratch)?;
    assert_eq!(shards[1..3], [[0x22], [0x33]]);

    // No known erasures this time. Find the wrong byte and repair it.
    shards[0][0] ^= 1;
    let report = plan.correct(&mut shards, &[], CORRECT_ALL, &mut scratch)?;
    assert_eq!(report.error_indices, &[0]);
    assert_eq!(shards[0], [0x11]);

    // Change the second data byte from 22 to 23 in hex.
    let changes = [ParityUpdate::delta(1, &[1])];
    plan.update_parity(&changes, &mut shards[4..], &mut scratch)?;
    shards[1][0] ^= 1;
    assert_eq!(shards[4..], [[0x45], [0x81]]);
    assert!(plan.verify(&shards[..4], &shards[4..], &mut scratch)?);
    Ok(())
}
```

`split_at_mut` gives the encoder disjoint ranges. Put all `K` data shards first and all `R` parity shards last. Use the same positive byte length throughout, divisible by `plan.granularity()`. Ordinary byte slices work at any address.

## What if I don't know which shards are wrong?

| Situation | Call | What to check |
|---|---|---|
| All shards present | `verify` | `Ok(false)` means the parity check failed. |
| Known losses, trusted survivors | `recover` | Pass a full mask. The boolean after the mask asks to recover missing parity too. |
| Suspected corruption | `locate` | Read-only report of unknown error indices. |
| Repair in place | `correct` | Use `CORRECT_ALL` for both data and parity, or `CORRECT_DATA_ONLY` to leave parity untouched. |
| Known edits | `update_parity` | Use `ParityUpdate::replace` for old and new bytes or `delta` for their XOR. Update your data separately. |

For `locate` and `correct`, `&[]` means no erasures. Otherwise mark each known missing shard with `true`. In data-only recovery you may supply empty slices for missing parity. Those erasures still count toward `2 × unknown errors + erasures ≤ R`.

`LocateReport::error_indices` borrows scratch. Finish reading it before reusing the scratch, or copy the indices. `locate_into` accepts your own `&mut [u32]` and returns counts, including `written` and a `truncated` flag.

## What should I keep between calls?

`Plan` is `Send + Sync`. Reuse it for the same counts, even if the shard length changes. Pass a separate `&mut Scratch` and separate writable buffers to each concurrent call. `Scratch::for_plan` reserves native workspace and Rust arrays for the six core operations, including up to `K` updates. Use `for_plan_ops` to reserve less.

The default plan uses one thread with automatic engine and CPU selection. `Plan::with_options` accepts an `Options` value. Use `with_num_threads(0)` for automatic sizing or `with_pool` with an `Arc<ThreadPool>` to share workers. Record `plan.engine()` with stored stripes so the reader selects the same wire format.

<details>
<summary>Can I repair only the damaged blocks?</summary>

Choose **4 KiB** blocks when that size divides the shard length. Otherwise use a power of two that divides the length, with a minimum of 64 B.

For `PHILCH32` shards longer than 64 B, use **at least 128 B** per block. Splitting a 128 B group into two 64 B blocks changes which bytes form each symbol. If no suitable size divides the shard, check and repair whole shards instead.

Use `Scratch::for_plan_scrub` for the shard length, block size and flags. Generate one `Witness128` per shard block with `witness_generate` while the data is good. Pass the tags to `scrub_extents`, or pass `None` to use the tagless decoder.

Some block positions can be repaired even when others exceed the correction budget. Use `scrub_extents_with_report` to keep the report on `Err(Error::Uncorrectable)`. The [scrub guide](https://github.com/catid/cheetah/blob/main/docs/USAGE.md#how-do-i-scrub-part-of-a-shard) explains the limits.

</details>

[Workspace and linking](https://github.com/catid/cheetah/tree/main/bindings/rust) · [Worked examples](https://github.com/catid/cheetah/blob/main/codec_details.md) · [Rust API](https://docs.rs/purrfec-cheetah)
