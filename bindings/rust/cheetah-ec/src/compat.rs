//! Drop-in compatibility adapter (`ShredCoder`) for Solana Agave / `reed-solomon-erasure` callers.
//!
//! Supports arbitrary 1-byte aligned shard slices (including Solana Agave `923 B`, `987 B`,
//! and `1,228 B` shreds), systematic encoding, full/data-only reconstruction, verification,
//! and incremental `O(R * S)` data shred parity updates.

use std::cell::RefCell;

use crate::{Error, Options, ParityUpdate, Plan, Scratch};

thread_local! {
    static TLS_SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::new());
}

fn with_tls_scratch<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
    let mut f_opt = Some(f);
    if let Ok(Some(res)) = TLS_SCRATCH.try_with(|cell| {
        cell.try_borrow_mut()
            .ok()
            .map(|mut guard| (f_opt.take().expect("invoked once"))(&mut guard))
    }) {
        return res;
    }
    let mut fallback = Scratch::new();
    (f_opt.take().expect("invoked once"))(&mut fallback)
}

/// Drop-in Reed-Solomon shred coder (`Send + Sync`, zero hot-path allocations via thread-local
/// `Scratch` or caller-supplied `*_with_scratch` methods).
#[derive(Debug)]
pub struct ShredCoder {
    plan: Plan,
}

impl ShredCoder {
    /// Construct a new `ShredCoder` for `data_shards` (`K`) and `parity_shards` (`R`) using
    /// Cheetah's canonical `AUTO` engine and fastest detected host ISA.
    pub fn new(data_shards: usize, parity_shards: usize) -> Result<Self, Error> {
        Self::with_options(data_shards, parity_shards, &Options::default())
    }

    /// Construct a `ShredCoder` with explicit [`Options`].
    pub fn with_options(
        data_shards: usize,
        parity_shards: usize,
        opts: &Options,
    ) -> Result<Self, Error> {
        let k = u32::try_from(data_shards).map_err(|_| Error::InvalidCounts)?;
        let r = u32::try_from(parity_shards).map_err(|_| Error::InvalidCounts)?;
        let plan = Plan::with_options(k, r, opts)?;
        Ok(Self { plan })
    }

    #[inline]
    pub fn data_shard_count(&self) -> usize {
        self.plan.original_count() as usize
    }

    #[inline]
    pub fn parity_shard_count(&self) -> usize {
        self.plan.recovery_count() as usize
    }

    #[inline]
    pub fn total_shard_count(&self) -> usize {
        self.plan.total_shards()
    }

    #[inline]
    pub fn granularity(&self) -> usize {
        self.plan.granularity()
    }

    #[inline]
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// Systematic encode in `reed-solomon-erasure` layout:
    /// `shards[0..K]` are read as data shards; `shards[K..K+R]` are overwritten with parity shards.
    pub fn encode<T: AsMut<[u8]>>(&self, shards: &mut [T]) -> Result<(), Error> {
        with_tls_scratch(|s| self.encode_with_scratch(shards, s))
    }

    /// Zero-allocation [`Self::encode`] using a caller-owned [`Scratch`].
    pub fn encode_with_scratch<T: AsMut<[u8]>>(
        &self,
        shards: &mut [T],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let k = self.data_shard_count();
        let r = self.parity_shard_count();
        if shards.len() != k + r {
            return Err(Error::InvalidCounts);
        }
        let (data_mut, parity_mut) = shards.split_at_mut(k);
        self.plan.encode_mut_inputs(data_mut, parity_mut, scratch)
    }

    /// Encode from separate read-only `data` slices into writable `parity` slices.
    pub fn encode_sep<D: AsRef<[u8]>, P: AsMut<[u8]>>(
        &self,
        data: &[D],
        parity: &mut [P],
    ) -> Result<(), Error> {
        with_tls_scratch(|s| self.plan.encode(data, parity, s))
    }

    /// Zero-allocation [`Self::encode_sep`] using a caller-owned [`Scratch`].
    pub fn encode_sep_with_scratch<D: AsRef<[u8]>, P: AsMut<[u8]>>(
        &self,
        data: &[D],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        self.plan.encode(data, parity, scratch)
    }

    /// Verify parity integrity across `shards[0..K+R]`.
    pub fn verify<T: AsRef<[u8]>>(&self, shards: &[T]) -> Result<bool, Error> {
        with_tls_scratch(|s| self.verify_with_scratch(shards, s))
    }

    /// Zero-allocation [`Self::verify`] using a caller-owned [`Scratch`].
    pub fn verify_with_scratch<T: AsRef<[u8]>>(
        &self,
        shards: &[T],
        scratch: &mut Scratch,
    ) -> Result<bool, Error> {
        let k = self.data_shard_count();
        let r = self.parity_shard_count();
        if shards.len() != k + r {
            return Err(Error::InvalidCounts);
        }
        let (data, parity) = shards.split_at(k);
        self.plan.verify(data, parity, scratch)
    }

    /// Reconstruct all missing data and parity shards in `reed-solomon-erasure` `Option<Vec<u8>>` layout.
    pub fn reconstruct(&self, shards: &mut [Option<Vec<u8>>]) -> Result<(), Error> {
        with_tls_scratch(|s| self.reconstruct_with_scratch(shards, true, s))
    }

    /// Reconstruct missing data shards only (`shards[0..K]`) in `Option<Vec<u8>>` layout.
    pub fn reconstruct_data(&self, shards: &mut [Option<Vec<u8>>]) -> Result<(), Error> {
        with_tls_scratch(|s| self.reconstruct_with_scratch(shards, false, s))
    }

    /// Reconstruct missing shards in `Option<Vec<u8>>` layout using a caller-owned [`Scratch`].
    pub fn reconstruct_with_scratch(
        &self,
        shards: &mut [Option<Vec<u8>>],
        recover_parity: bool,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let k = self.data_shard_count();
        let r = self.parity_shard_count();
        if shards.len() != k + r {
            return Err(Error::InvalidCounts);
        }

        let mut shard_len: Option<usize> = None;
        let mut missing_total = 0usize;
        for slot in shards.iter() {
            match slot {
                Some(buf) => {
                    if let Some(prev) = shard_len {
                        if buf.len() != prev {
                            return Err(Error::InvalidSize);
                        }
                    } else {
                        shard_len = Some(buf.len());
                    }
                }
                None => missing_total += 1,
            }
        }
        if missing_total > r {
            return Err(Error::NeedMoreData);
        }
        let s = match shard_len {
            Some(0) | None => return Err(Error::InvalidSize),
            Some(n) => n,
        };
        self.plan.validate_shard_len(s)?;
        if missing_total == 0 {
            return Ok(());
        }

        let (data_slots, parity_slots) = shards.split_at(k);
        let data_in: Vec<Option<&[u8]>> = data_slots.iter().map(|o| o.as_deref()).collect();
        let parity_in: Vec<Option<&[u8]>> = parity_slots.iter().map(|o| o.as_deref()).collect();

        let mut out_data: Vec<Option<Vec<u8>>> = (0..k)
            .map(|i| {
                if data_in[i].is_none() {
                    Some(vec![0u8; s])
                } else {
                    None
                }
            })
            .collect();
        let mut out_parity: Vec<Option<Vec<u8>>> = (0..r)
            .map(|j| {
                if recover_parity && parity_in[j].is_none() {
                    Some(vec![0u8; s])
                } else {
                    None
                }
            })
            .collect();

        if recover_parity {
            self.plan
                .decode_all(&data_in, &parity_in, &mut out_data, &mut out_parity, scratch)?;
        } else {
            self.plan
                .decode(&data_in, &parity_in, &mut out_data, scratch)?;
        }

        for (i, recovered) in out_data.into_iter().enumerate() {
            if let Some(buf) = recovered {
                shards[i] = Some(buf);
            }
        }
        if recover_parity {
            for (j, recovered) in out_parity.into_iter().enumerate() {
                if let Some(buf) = recovered {
                    shards[k + j] = Some(buf);
                }
            }
        }
        Ok(())
    }

    /// Zero-allocation in-place reconstruction directly into caller-provided `shards[0..K+R]`
    /// buffers, where `present[i] == false` marks erased shards to be written in place.
    pub fn reconstruct_in_place<T: AsMut<[u8]>>(
        &self,
        shards: &mut [T],
        present: &[bool],
        recover_parity: bool,
    ) -> Result<(), Error> {
        with_tls_scratch(|s| {
            self.plan
                .reconstruct_in_place(shards, present, recover_parity, s)
        })
    }

    /// Zero-allocation [`Self::reconstruct_in_place`] using a caller-owned [`Scratch`].
    pub fn reconstruct_in_place_with_scratch<T: AsMut<[u8]>>(
        &self,
        shards: &mut [T],
        present: &[bool],
        recover_parity: bool,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        self.plan
            .reconstruct_in_place(shards, present, recover_parity, scratch)
    }

    /// Incremental `O(R * S)` parity update when data shred `index` changes from `old_shred` to `new_shred`.
    pub fn update_data_shred<P: AsMut<[u8]>>(
        &self,
        index: usize,
        old_shred: &[u8],
        new_shred: &[u8],
        parity: &mut [P],
    ) -> Result<(), Error> {
        with_tls_scratch(|s| {
            self.update_data_shred_with_scratch(index, old_shred, new_shred, parity, s)
        })
    }

    /// Zero-allocation [`Self::update_data_shred`] using a caller-owned [`Scratch`].
    pub fn update_data_shred_with_scratch<P: AsMut<[u8]>>(
        &self,
        index: usize,
        old_shred: &[u8],
        new_shred: &[u8],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let idx = u32::try_from(index).map_err(|_| Error::InvalidArgument)?;
        self.plan
            .update_parity(idx, old_shred, new_shred, parity, scratch)
    }

    /// Incremental `O(R * S)` parity update using a precomputed XOR `delta` for data shred `index`.
    pub fn update_data_shred_delta<P: AsMut<[u8]>>(
        &self,
        index: usize,
        delta: &[u8],
        parity: &mut [P],
    ) -> Result<(), Error> {
        let idx = u32::try_from(index).map_err(|_| Error::InvalidArgument)?;
        with_tls_scratch(|s| self.plan.update_parity_delta(idx, delta, parity, s))
    }

    /// Fused multi-shred parity update batch (strictly ascending `original_index` order).
    pub fn update_data_shreds_batch<P: AsMut<[u8]>>(
        &self,
        updates: &[ParityUpdate<'_>],
        parity: &mut [P],
    ) -> Result<(), Error> {
        with_tls_scratch(|s| self.plan.update_parity_batch(updates, parity, s))
    }
}
