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

/// Drop-in Reed-Solomon shred coder (`Send + Sync`).
///
/// Slice-in-place operations (`encode*`, `verify*`, `recover_in_place*`, `update_data_shred*`)
/// perform zero hot-path heap allocations once thread-local or caller-supplied [`Scratch`] is
/// warm; `Option<Vec<u8>>` `reconstruct*` allocates only the missing output shard `Vec<u8>`s
/// without temporary mask or slice-view staging allocations.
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
        self.plan.recover_option_vecs(shards, recover_parity, scratch)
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
