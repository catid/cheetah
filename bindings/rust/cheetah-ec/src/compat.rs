//! Drop-in compatibility adapter (`ShredCoder`) for Solana Agave / `reed-solomon-erasure` callers.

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
/// [`Scratch`] or caller-supplied `*_with_scratch` methods).
#[derive(Debug)]
pub struct ShredCoder {
    plan: Plan,
}

impl ShredCoder {
    pub fn new(data_shards: usize, parity_shards: usize) -> Result<Self, Error> {
        Self::with_options(data_shards, parity_shards, &Options::default())
    }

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

    pub fn encode<T: AsMut<[u8]>>(&self, shards: &mut [T]) -> Result<(), Error> {
        with_tls_scratch(|s| self.encode_with_scratch(shards, s))
    }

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

    pub fn encode_sep<D: AsRef<[u8]>, P: AsMut<[u8]>>(
        &self,
        data: &[D],
        parity: &mut [P],
    ) -> Result<(), Error> {
        with_tls_scratch(|s| self.plan.encode(data, parity, s))
    }

    pub fn encode_sep_with_scratch<D: AsRef<[u8]>, P: AsMut<[u8]>>(
        &self,
        data: &[D],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        self.plan.encode(data, parity, scratch)
    }

    pub fn verify<T: AsRef<[u8]>>(&self, shards: &[T]) -> Result<bool, Error> {
        with_tls_scratch(|s| self.verify_with_scratch(shards, s))
    }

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

    pub fn reconstruct(&self, shards: &mut [Option<Vec<u8>>]) -> Result<(), Error> {
        with_tls_scratch(|s| self.reconstruct_with_scratch(shards, true, s))
    }

    pub fn reconstruct_data(&self, shards: &mut [Option<Vec<u8>>]) -> Result<(), Error> {
        with_tls_scratch(|s| self.reconstruct_with_scratch(shards, false, s))
    }

    pub fn reconstruct_with_scratch(
        &self,
        shards: &mut [Option<Vec<u8>>],
        recover_parity: bool,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let k = self.data_shard_count();
        let r = self.parity_shard_count();
        let n = k + r;
        if shards.len() != n {
            return Err(Error::InvalidCounts);
        }

        let mut shard_len: Option<usize> = None;
        let mut missing_total = 0usize;
        for slot in shards.iter() {
            match slot {
                Some(buf) => {
                    self.plan.validate_shard_len(buf.len())?;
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
        let s = shard_len.ok_or(Error::NeedMoreData)?;
        if missing_total == 0 {
            return Ok(());
        }

        let mut erased = vec![false; n];
        for i in 0..n {
            if shards[i].is_none() {
                erased[i] = true;
                if i < k || recover_parity {
                    shards[i] = Some(vec![0u8; s]);
                }
            }
        }
        let mut slice_views: Vec<&mut [u8]> = shards
            .iter_mut()
            .map(|opt| match opt.as_mut() {
                Some(v) => v.as_mut_slice(),
                None => &mut [][..],
            })
            .collect();
        let res = self
            .plan
            .recover(&mut slice_views, &erased, recover_parity, scratch);
        if res.is_err() {
            for i in 0..n {
                if erased[i] {
                    shards[i] = None;
                }
            }
        }
        res
    }

    /// Zero-allocation in-place reconstruction over `shards[0..K+R]` with `erased[i] == true`
    /// marking erased slots (`CHEETAH_2.0` uniform `erased` convention, `C-31`).
    pub fn recover_in_place<T: AsMut<[u8]>>(
        &self,
        shards: &mut [T],
        erased: &[bool],
        recover_parity: bool,
    ) -> Result<(), Error> {
        with_tls_scratch(|s| self.plan.recover(shards, erased, recover_parity, s))
    }

    pub fn recover_in_place_with_scratch<T: AsMut<[u8]>>(
        &self,
        shards: &mut [T],
        erased: &[bool],
        recover_parity: bool,
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        self.plan.recover(shards, erased, recover_parity, scratch)
    }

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

    pub fn update_data_shred_with_scratch<P: AsMut<[u8]>>(
        &self,
        index: usize,
        old_shred: &[u8],
        new_shred: &[u8],
        parity: &mut [P],
        scratch: &mut Scratch,
    ) -> Result<(), Error> {
        let idx = u32::try_from(index).map_err(|_| Error::InvalidArgument)?;
        let upd = [ParityUpdate::replace(idx, old_shred, new_shred)];
        self.plan.update_parity(&upd, parity, scratch)
    }

    pub fn update_data_shred_delta<P: AsMut<[u8]>>(
        &self,
        index: usize,
        delta: &[u8],
        parity: &mut [P],
    ) -> Result<(), Error> {
        let idx = u32::try_from(index).map_err(|_| Error::InvalidArgument)?;
        let upd = [ParityUpdate::delta(idx, delta)];
        with_tls_scratch(|s| self.plan.update_parity(&upd, parity, s))
    }

    pub fn update_data_shreds<P: AsMut<[u8]>>(
        &self,
        updates: &[ParityUpdate<'_>],
        parity: &mut [P],
    ) -> Result<(), Error> {
        with_tls_scratch(|s| self.plan.update_parity(updates, parity, s))
    }
}
