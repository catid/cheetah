# Cheetah C bindings for Rust

A `4+2` plan can encode one byte per shard. A `300+20` plan needs a multiple of two bytes. Both use the same C functions. Ask the plan for its shard length requirement before allocating buffers.

Use [`purrfec-cheetah`](https://crates.io/crates/purrfec-cheetah) for safe slices and automatic cleanup. Use `cargo add purrfec-cheetah-sys` if you need to manage native pointers and lifetimes yourself.

## What does the raw interface expose?

[`purrfec_cheetah_sys`](https://github.com/catid/cheetah/blob/main/bindings/rust/cheetah-sys/src/lib.rs) declares all 30 public C functions. On ELF systems the [version map](https://github.com/catid/cheetah/blob/main/cmake/cheetah.map) assigns them to two groups.

| Header | ELF tag | Functions |
|---|---|---|
| [`cheetah.h`](https://github.com/catid/cheetah/blob/main/include/cheetah.h) | `CHEETAH_2.0` | 27 for setup, metadata, memory, coding, correction and updates |
| [`cheetah/scrub.h`](https://github.com/catid/cheetah/blob/main/include/cheetah/scrub.h) | `CHEETAH_2.1` | 3 for scrub sizing, tag generation and block repair |

## How do I query a plan?

A null options pointer selects the default engine, CPU dispatch and one thread. This example checks the result before reading the handle and releases it after the last query.

```rust
use purrfec_cheetah_sys as sys;
use std::ptr;

fn granularity(k: u32, r: u32) -> Result<usize, sys::CheetahResult> {
    let mut plan = ptr::null_mut();
    // SAFETY: plan is a writable output. Only a successful call transfers ownership.
    let rc = unsafe { sys::cheetah_plan_create(k, r, ptr::null(), &mut plan) };
    if rc != sys::CHEETAH_SUCCESS {
        return Err(rc);
    }
    // SAFETY: the plan is live, used here only, and destroyed exactly once.
    unsafe {
        let bytes = sys::cheetah_plan_granularity(plan);
        sys::cheetah_plan_destroy(plan);
        Ok(bytes)
    }
}

fn main() {
    assert_eq!(granularity(4, 2), Ok(1));
    assert_eq!(granularity(300, 20), Ok(2));
    assert_eq!(granularity(65_537, 4), Ok(4));
}
```

## Who owns the memory?

- Keep any pool referenced by `CheetahOptions.pool` alive until all its plans are destroyed. Finish all calls before destroying a plan.
- Keep shards, pointer arrays, masks, reports and workspace alive for the full call. Give each simultaneous call its own workspace and writable buffers. Shards allow byte alignment.
- Query `cheetah_plan_scratch_bytes` for the operations, shard length and maximum update count. Scrubbing uses `cheetah_plan_scrub_scratch_bytes`. A non-null workspace needs 64-byte alignment. Pair `cheetah_alloc_aligned` with `cheetah_free_aligned`.
- Use `K` data pointers followed by `R` parity pointers for recovery. A nonzero erasure byte marks a missing shard. The corresponding pointer must provide writable storage if that shard will be rebuilt.

The default build compiles C++20 sources with `cc`. Enable `system-cheetah` to link a matching external library. See the [workspace build instructions](https://github.com/catid/cheetah/tree/main/bindings/rust) and the [C call examples](https://github.com/catid/cheetah/blob/main/docs/USAGE.md#recover-two-shards-in-c11) for details.
