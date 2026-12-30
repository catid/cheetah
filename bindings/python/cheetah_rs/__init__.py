"""Cheetah-RS (CHEETAH_2.0 / CHEETAH_2.1): High-throughput MDS Reed-Solomon erasure coding and error correction.

Supports exact MDS erasure coding, shard-level errors-and-erasures correction
(``2*e + s <= R``, plus opt-in collaborative IRS scrubbing up to ``e <= R - s - 1``),
and auto-sorting/coalescing incremental parity updates up to ``16,777,216`` shards
with a 100% deterministic wire format across x86 AVX-512+GFNI, AVX2+GFNI, AVX-512,
AVX2, SSSE3, ARMv9 SVE2, ARMv8.2-A NEON+SHA3, ARMv8.0-A NEON, WebAssembly SIMD128, and Scalar backends.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from mmap import mmap
from operator import index as _operator_index
from pickle import PickleBuffer
import sys
from typing import Dict, List, Optional, Protocol, Sequence, SupportsIndex, Tuple, Union

if sys.version_info >= (3, 12):
    from collections.abc import Buffer as _ReadOnlyBuffer

from . import _cheetah_rs as _c
from ._cheetah_rs import (
    AlignedBuffer,
    CheetahError,
    InvalidArgumentError,
    NeedMoreDataError,
    UncorrectableError,
    UnsupportedError,
)

__version__ = f"{_c.CHEETAH_VERSION_MAJOR}.{_c.CHEETAH_VERSION_MINOR}.{_c.CHEETAH_VERSION_PATCH}"
VERSION_INFO: Tuple[int, int, int] = (
    int(_c.CHEETAH_VERSION_MAJOR),
    int(_c.CHEETAH_VERSION_MINOR),
    int(_c.CHEETAH_VERSION_PATCH),
)
API_VERSION: int = int(_c.CHEETAH_API_VERSION)
HAS_SHARD_EC: bool = bool(_c.CHEETAH_HAS_SHARD_EC)
MAX_SHARDS: int = int(_c.CHEETAH_MAX_SHARDS)
ALIGNMENT: int = int(_c.CHEETAH_ALIGNMENT)
SPIN_HOLD_OFF: int = int(_c.CHEETAH_SPIN_HOLD_OFF)
SCRUB_DEFAULT_BLOCK_BYTES: int = int(_c.CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES)
SCRUB_MIN_BLOCK_BYTES: int = int(_c.CHEETAH_SCRUB_MIN_BLOCK_BYTES)
SCRUB_MAX_BLOCK_BYTES: int = int(_c.CHEETAH_SCRUB_MAX_BLOCK_BYTES)

class _SupportsWritableArray(Protocol):
    @property
    def __array_interface__(self) -> Dict[str, object]: ...


WritableBuffer = Union[
    bytearray,
    memoryview,
    AlignedBuffer,
    mmap,
    array,
    PickleBuffer,
    _SupportsWritableArray,
]
if sys.version_info >= (3, 12):
    ReadableBuffer = Union[bytes, WritableBuffer, _ReadOnlyBuffer]
else:
    ReadableBuffer = Union[bytes, WritableBuffer]


class Result(IntEnum):
    """Status codes matching ``CheetahResult`` in ``cheetah.h`` (CHEETAH_2.0)."""

    SUCCESS = int(_c.CHEETAH_SUCCESS)
    NEED_MORE_DATA = int(_c.CHEETAH_NEED_MORE_DATA)
    INVALID_ARGUMENT = int(_c.CHEETAH_INVALID_ARGUMENT)
    INVALID_COUNTS = int(_c.CHEETAH_INVALID_COUNTS)
    INVALID_SIZE = int(_c.CHEETAH_INVALID_SIZE)
    BAD_ALIGNMENT = int(_c.CHEETAH_BAD_ALIGNMENT)
    WORKSPACE_TOO_SMALL = int(_c.CHEETAH_WORKSPACE_TOO_SMALL)
    UNSUPPORTED = int(_c.CHEETAH_UNSUPPORTED)
    PLATFORM_UNSUPPORTED = int(_c.CHEETAH_PLATFORM_UNSUPPORTED)
    OUT_OF_MEMORY = int(_c.CHEETAH_OUT_OF_MEMORY)
    INTERNAL_ERROR = int(_c.CHEETAH_INTERNAL_ERROR)
    UNCORRECTABLE = int(_c.CHEETAH_UNCORRECTABLE)


class Engine(IntEnum):
    """Reed-Solomon wire-format engine policy matching ``CheetahEngine`` in ``cheetah.h``.

    Warning: explicit engines (``DIRECT``, ``GF256_LCH``, ``PHILCH16``, ``PHILCH32``) use distinct
    generator matrices for ``R >= 3`` (and ``R == 2, K >= 2``) and are not wire-interchangeable;
    cooperating encoders and decoders must resolve to the same engine and exact ``shard_bytes``.
    """

    AUTO = int(_c.CHEETAH_ENGINE_AUTO)
    DIRECT = int(_c.CHEETAH_ENGINE_DIRECT)
    GF256_LCH = int(_c.CHEETAH_ENGINE_GF256_LCH)
    PHILCH16 = int(_c.CHEETAH_ENGINE_PHILCH16)
    PHILCH32 = int(_c.CHEETAH_ENGINE_PHILCH32)


class CpuIsa(IntEnum):
    """Hardware SIMD backend selection matching ``CheetahCpuIsa`` in ``cheetah.h``."""

    AUTO = int(_c.CHEETAH_ISA_AUTO)
    SCALAR = int(_c.CHEETAH_ISA_SCALAR)
    SSSE3 = int(_c.CHEETAH_ISA_SSSE3)
    AVX2 = int(_c.CHEETAH_ISA_AVX2)
    AVX2_GFNI = int(_c.CHEETAH_ISA_AVX2_GFNI)
    NEON = int(_c.CHEETAH_ISA_NEON)
    AVX512_GFNI = int(_c.CHEETAH_ISA_AVX512_GFNI)
    AVX512 = int(_c.CHEETAH_ISA_AVX512)
    NEON_SHA3 = int(_c.CHEETAH_ISA_NEON_SHA3)
    SVE2 = int(_c.CHEETAH_ISA_SVE2)
    WASM_SIMD128 = int(_c.CHEETAH_ISA_WASM_SIMD128)


class NtPolicy(IntEnum):
    """Non-temporal streaming store policy matching ``CheetahNtPolicy`` in ``cheetah.h``."""

    AUTO = int(_c.CHEETAH_NT_AUTO)
    OFF = int(_c.CHEETAH_NT_OFF)
    ALWAYS = int(_c.CHEETAH_NT_ALWAYS)


class OpMask(IntFlag):
    """Operation bitmask for ``Plan.scratch_bytes`` matching ``CHEETAH_OP_*``."""

    ENCODE = int(_c.CHEETAH_OP_ENCODE)
    RECOVER = int(_c.CHEETAH_OP_RECOVER)
    VERIFY = int(_c.CHEETAH_OP_VERIFY)
    LOCATE = int(_c.CHEETAH_OP_LOCATE)
    CORRECT = int(_c.CHEETAH_OP_CORRECT)
    UPDATE = int(_c.CHEETAH_OP_UPDATE)
    ALL = int(_c.CHEETAH_OP_ALL)


class RecoverFlags(IntFlag):
    """Flags for ``Plan.recover_into`` matching ``CHEETAH_RECOVER_*``.

    Safety: ``PREVALIDATED`` skips C's ``O(N log N)`` pairwise buffer-overlap check; callers must
    guarantee all writable destination shard buffers and ``workspace`` are mutually disjoint.
    """

    DATA_ONLY = int(_c.CHEETAH_RECOVER_DATA_ONLY)
    ALL = int(_c.CHEETAH_RECOVER_ALL)
    PREVALIDATED = int(_c.CHEETAH_FLAG_PREVALIDATED)


class CorrectFlags(IntFlag):
    """Flags for ``Plan.correct`` / ``Plan.correct_into`` matching ``CHEETAH_CORRECT_*``.

    Safety: ``PREVALIDATED`` skips C's ``O(N log N)`` pairwise buffer-overlap check; callers of
    ``correct_into`` must guarantee all writable shard buffers and ``workspace`` are disjoint.
    """

    DATA_ONLY = int(_c.CHEETAH_CORRECT_DATA_ONLY)
    ALL = int(_c.CHEETAH_CORRECT_ALL)
    COLLABORATIVE_IRS = int(_c.CHEETAH_CORRECT_COLLABORATIVE_IRS)
    PREVALIDATED = int(_c.CHEETAH_FLAG_PREVALIDATED)


class ScrubFlags(IntFlag):
    """Flags for ``Plan.scrub_extents`` / ``Plan.scrub_scratch_bytes`` (``cheetah/scrub.h``).

    Safety: tagless Mode B (``tags_inout=None``) promotes ``1 <= |S| <= R - 1`` suspect drives by
    default (verified by ``>= 1`` spare parity check). ``ALLOW_UNVERIFIED_R_PROMOTION`` opts into
    full ``|S| == R`` promotion with ``0`` spare parity checks.
    """

    NONE = 0
    VERIFY_ONLY = int(_c.CHEETAH_SCRUB_VERIFY_ONLY)
    DATA_ONLY = int(_c.CHEETAH_SCRUB_DATA_ONLY)
    ALLOW_UNVERIFIED_R_PROMOTION = int(_c.CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION)


@dataclass(frozen=True)
class ScrubReport:
    """Result of ``Plan.scrub_extents()`` (``CheetahScrubReport`` in ``cheetah/scrub.h``)."""

    blocks_total: int
    blocks_verified_clean: int
    blocks_healed: int
    tags_regenerated: int
    uncorrectable_blocks: int
    bytes_rewritten: int
    culprit_shard_mask_lo: int
    culprit_shard_count: int
    witness_mode: int


@dataclass(frozen=True)
class ErrorReport:
    """Result of ``Plan.locate()`` or ``Plan.correct()`` / ``Plan.correct_into()``."""

    error_indices: Tuple[int, ...]
    num_errors: int
    num_erasures: int
    truncated: bool


@dataclass(frozen=True)
class ParityUpdate:
    """Compact 24-byte shard mutation descriptor for ``Plan.update_parity`` (C-27).

    When ``old_data is None``, ``new_data`` holds the precomputed XOR delta.
    When ``old_data is not None``, ``delta := old_data XOR new_data``.
    """

    original_index: int
    new_data: ReadableBuffer
    old_data: Optional[ReadableBuffer] = None

    @classmethod
    def replace(
        cls,
        original_index: int,
        old_data: ReadableBuffer,
        new_data: ReadableBuffer,
    ) -> "ParityUpdate":
        return cls(original_index=original_index, new_data=new_data, old_data=old_data)

    @classmethod
    def delta(cls, original_index: int, delta: ReadableBuffer) -> "ParityUpdate":
        return cls(original_index=original_index, new_data=delta, old_data=None)


_ENGINE_STR_MAP = {
    "auto": Engine.AUTO,
    "direct": Engine.DIRECT,
    "gf256_lch": Engine.GF256_LCH,
    "gf256-lch": Engine.GF256_LCH,
    "gf256": Engine.GF256_LCH,
    "philch16": Engine.PHILCH16,
    "philch-16": Engine.PHILCH16,
    "tower_lch_gf65536": Engine.PHILCH16,
    "philch32": Engine.PHILCH32,
    "philch-32": Engine.PHILCH32,
    "tower_lch_gf2_32": Engine.PHILCH32,
}

_ISA_STR_MAP = {
    "auto": CpuIsa.AUTO,
    "scalar": CpuIsa.SCALAR,
    "ssse3": CpuIsa.SSSE3,
    "avx2": CpuIsa.AVX2,
    "avx2_gfni": CpuIsa.AVX2_GFNI,
    "avx2-gfni": CpuIsa.AVX2_GFNI,
    "gfni": CpuIsa.AVX2_GFNI,
    "neon": CpuIsa.NEON,
    "avx512_gfni": CpuIsa.AVX512_GFNI,
    "avx512-gfni": CpuIsa.AVX512_GFNI,
    "avx512": CpuIsa.AVX512,
    "avx512_nogfni": CpuIsa.AVX512,
    "avx512-nogfni": CpuIsa.AVX512,
    "neon_sha3": CpuIsa.NEON_SHA3,
    "neon-sha3": CpuIsa.NEON_SHA3,
    "sve2": CpuIsa.SVE2,
    "wasm_simd128": CpuIsa.WASM_SIMD128,
    "wasm-simd128": CpuIsa.WASM_SIMD128,
    "simd128": CpuIsa.WASM_SIMD128,
}

_NON_SEQ_UPDATE_TYPES = (bytes, bytearray, str, memoryview)


def _invalid_arg_error(message: str) -> InvalidArgumentError:
    err = InvalidArgumentError(f"CHEETAH_INVALID_ARGUMENT: {message}")
    err.code = int(Result.INVALID_ARGUMENT)
    return err


def _strict_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    return _operator_index(value)


def _coerce_engine(engine: Union[Engine, int, str]) -> int:
    if isinstance(engine, str):
        key = engine.strip().lower()
        if key not in _ENGINE_STR_MAP:
            raise _invalid_arg_error(f"unknown engine name: {engine!r}")
        return int(_ENGINE_STR_MAP[key])
    return _strict_int(engine, "engine")


def _coerce_isa(cpu_isa: Union[CpuIsa, int, str]) -> int:
    if isinstance(cpu_isa, str):
        key = cpu_isa.strip().lower()
        if key not in _ISA_STR_MAP:
            raise _invalid_arg_error(f"unknown cpu_isa name: {cpu_isa!r}")
        return int(_ISA_STR_MAP[key])
    return _strict_int(cpu_isa, "cpu_isa")


def parse_wire_engine_name(wire_name: str, k: int, r: int) -> Engine:
    """Resolve frozen ``tests/wire_vectors.json`` engine names to ``Engine``."""
    key = wire_name.strip().lower()
    if key in ("tower_lch", "tower_lch_gf65536"):
        return Engine.PHILCH32 if (_strict_int(k, "k") + _strict_int(r, "r")) > 65536 else Engine.PHILCH16
    return Engine(_coerce_engine(key))


def alignment() -> int:
    """Return required byte alignment for C workspaces (64 B)."""
    return int(_c.alignment())


def detected_isa() -> CpuIsa:
    """Return the fastest SIMD/scalar backend available on this host."""
    return CpuIsa(_c.detected_isa())


def supported_isas() -> Tuple[CpuIsa, ...]:
    """Return all backends supported on this host, fastest first."""
    return tuple(CpuIsa(v) for v in _c.supported_isas())


def isa_name(isa: Union[CpuIsa, int]) -> str:
    """Return the canonical name string for a ``CpuIsa`` enum value."""
    return str(_c.isa_name(_strict_int(isa, "isa")))


def engine_name(engine: Union[Engine, int]) -> str:
    """Return the canonical name string for an ``Engine`` enum value."""
    return str(_c.engine_name(_strict_int(engine, "engine")))


def result_string(code: Union[Result, int]) -> str:
    """Return the canonical name string for a ``Result`` status code."""
    return str(_c.result_string(_strict_int(code, "code")))


def alloc_aligned(size: int, *, fill: int = 0) -> AlignedBuffer:
    """Allocate a 64-byte aligned writable buffer of ``size`` bytes."""
    return AlignedBuffer(_strict_int(size, "size"), fill=_strict_int(fill, "fill"))


def alloc_shards(count: int, shard_bytes: int, *, fill: int = 0) -> List[AlignedBuffer]:
    """Allocate ``count`` independent 64-byte aligned shard buffers of ``shard_bytes`` each."""
    cnt = _strict_int(count, "count")
    sb = _strict_int(shard_bytes, "shard_bytes")
    fv = _strict_int(fill, "fill")
    if cnt < 0:
        raise ValueError("count must be >= 0")
    return [AlignedBuffer(sb, fill=fv) for _ in range(cnt)]


def split_bytes(
    data: ReadableBuffer,
    k: int,
    *,
    granularity: int = 1,
) -> Tuple[List[bytes], int]:
    """Split an arbitrary-length byte payload into ``k`` equal shards padded to ``granularity`` bytes."""
    k_int = _strict_int(k, "k")
    if k_int <= 0:
        raise ValueError("k must be >= 1")
    gran_int = _strict_int(granularity, "granularity")
    if gran_int <= 0:
        raise ValueError("granularity must be >= 1")
    mv = memoryview(data).cast("B")
    orig_len = len(mv)
    raw_shard = max(1, (orig_len + k_int - 1) // k_int)
    shard_bytes = ((raw_shard + gran_int - 1) // gran_int) * gran_int
    total_padded = shard_bytes * k_int
    buf = bytearray(total_padded)
    buf[:orig_len] = mv
    shards = [bytes(buf[i * shard_bytes : (i + 1) * shard_bytes]) for i in range(k_int)]
    return shards, orig_len


def join_bytes(shards: Sequence[ReadableBuffer], original_length: int) -> bytes:
    """Join ``k`` equal-sized shards back into the original byte payload of length ``original_length``."""
    orig_len = _strict_int(original_length, "original_length")
    if orig_len < 0:
        raise ValueError("original_length must be >= 0")
    joined = b"".join(bytes(s) for s in shards)
    if orig_len > len(joined):
        raise ValueError(
            f"original_length ({orig_len}) exceeds total shard bytes ({len(joined)})"
        )
    return joined[:orig_len]


class ThreadPool:
    """Shared topology-aware worker thread pool reusable across many :class:`Plan` instances (C-30)."""

    __slots__ = ("_raw",)

    def __init__(self, num_threads: int = 0, *, spin_hold_us: int = 0) -> None:
        self._raw = _c._ThreadPool(
            _strict_int(num_threads, "num_threads"),
            _strict_int(spin_hold_us, "spin_hold_us"),
        )

    @property
    def num_threads(self) -> int:
        return int(self._raw.num_threads)

    @property
    def closed(self) -> bool:
        return bool(self._raw.closed)

    def close(self) -> None:
        self._raw.close()

    def __enter__(self) -> "ThreadPool":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"ThreadPool(num_threads={self.num_threads}, closed={self.closed})"


class Scratch:
    """Reusable 64-byte aligned scratch workspace and per-call metadata staging (C-28, W4-P0-19)."""

    __slots__ = ("_raw",)

    def __init__(self, initial_bytes: int = 0) -> None:
        self._raw = _c._Scratch(_strict_int(initial_bytes, "initial_bytes"))

    @classmethod
    def for_plan(
        cls,
        plan: "Plan",
        shard_bytes: int,
        *,
        op_mask: Union[OpMask, int] = OpMask.ALL,
        max_updates: Optional[int] = None,
    ) -> "Scratch":
        mask_int = _strict_int(op_mask, "op_mask")
        has_update = bool(mask_int & int(OpMask.UPDATE))
        mu = (
            plan.k
            if (max_updates is None and has_update)
            else (0 if max_updates is None else _strict_int(max_updates, "max_updates"))
        )
        req = plan.scratch_bytes(shard_bytes, op_mask=mask_int, max_updates=mu)
        sc = cls(req)
        sc._raw.reserve_meta(plan.n, plan.r, mu if has_update else 0)
        return sc

    def ensure(self, required_bytes: int) -> AlignedBuffer:
        return self._raw.ensure(_strict_int(required_bytes, "required_bytes"))

    @property
    def buffer(self) -> AlignedBuffer:
        return self._raw.buffer

    @property
    def nbytes(self) -> int:
        return int(self._raw.nbytes)

    @property
    def meta_alloc_count(self) -> int:
        return int(self._raw.meta_alloc_count)

    def __len__(self) -> int:
        return int(self._raw.nbytes)

    def __buffer__(self, flags: int) -> memoryview:
        return memoryview(self._raw.buffer)


def _unwrap_ws(ws: Optional[Union[WritableBuffer, Scratch]]) -> object:
    if isinstance(ws, Scratch):
        return ws._raw
    return ws


class Plan:
    """Immutable, lock-free reusable Cheetah-RS codec plan (CHEETAH_2.0 / CHEETAH_2.1).

    A single :class:`Plan` can be shared across concurrent Python threads with zero
    internal mutex serialization (all C operations release the GIL; pass per-thread
    :class:`Scratch` or :class:`AlignedBuffer` workspaces).

    Note: ``num_threads=1`` is the single-threaded default. Passing ``num_threads=0`` with
    ``pool=None`` and ``hint_shard_bytes=0`` permanently sizes the plan-owned worker pool assuming
    ``4 KiB`` shards; pass ``hint_shard_bytes`` or a shared :class:`ThreadPool` for larger shards.
    """

    __slots__ = ("_plan",)

    def __init__(
        self,
        k: int,
        r: int,
        *,
        engine: Union[Engine, int, str] = Engine.AUTO,
        cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
        num_threads: int = 1,
        spin_hold_us: int = 0,
        nt_policy: Union[NtPolicy, int] = NtPolicy.AUTO,
        hint_shard_bytes: int = 0,
        pool: Optional[ThreadPool] = None,
    ) -> None:
        raw_pool = None
        if pool is not None:
            if not isinstance(pool, ThreadPool):
                raise TypeError("pool must be a cheetah_rs.ThreadPool or None")
            raw_pool = pool._raw
        self._plan = _c._Plan(
            k,
            r,
            _coerce_engine(engine),
            _coerce_isa(cpu_isa),
            num_threads,
            spin_hold_us,
            _strict_int(nt_policy, "nt_policy"),
            hint_shard_bytes,
            raw_pool,
        )

    def close(self) -> None:
        self._plan.close()

    def __enter__(self) -> "Plan":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    @property
    def closed(self) -> bool:
        return bool(self._plan.closed)

    @property
    def k(self) -> int:
        return int(self._plan.k)

    @property
    def r(self) -> int:
        return int(self._plan.r)

    @property
    def n(self) -> int:
        return int(self._plan.k) + int(self._plan.r)

    @property
    def engine(self) -> Engine:
        return Engine(self._plan.engine)

    @property
    def engine_detail(self) -> str:
        return str(self._plan.engine_detail)

    @property
    def isa(self) -> CpuIsa:
        return CpuIsa(self._plan.isa)

    @property
    def num_threads(self) -> int:
        return int(self._plan.num_threads)

    @property
    def granularity(self) -> int:
        return int(self._plan.granularity)

    @property
    def shard_granularity(self) -> int:
        return int(self._plan.granularity)

    def scratch_bytes(
        self,
        shard_bytes: int,
        op_mask: Union[OpMask, int] = OpMask.ALL,
        max_updates: int = 0,
    ) -> int:
        """Exact 64B-aligned scratch workspace bytes required for ``op_mask`` and ``max_updates``."""
        return int(
            self._plan.scratch_bytes(
                shard_bytes,
                _strict_int(op_mask, "op_mask"),
                _strict_int(max_updates, "max_updates"),
            )
        )

    def alloc_scratch(
        self,
        shard_bytes: int,
        op_mask: Union[OpMask, int] = OpMask.ALL,
        max_updates: int = 0,
    ) -> AlignedBuffer:
        """Allocate a reusable 64B-aligned ``AlignedBuffer`` sized for ``op_mask`` and ``max_updates``."""
        return AlignedBuffer(self.scratch_bytes(shard_bytes, op_mask=op_mask, max_updates=max_updates))

    # ---- High-level returning API ----

    def encode(
        self,
        data_shards: Sequence[ReadableBuffer],
        *,
        workspace: Optional[Union[WritableBuffer, Scratch]] = None,
    ) -> List[bytes]:
        """Compute and return ``r`` parity shards as ``list[bytes]``."""
        return self._plan.encode_bytes(data_shards, _unwrap_ws(workspace))

    def verify(
        self,
        data_shards: Sequence[ReadableBuffer],
        parity_shards: Sequence[ReadableBuffer],
        *,
        workspace: Optional[Union[WritableBuffer, Scratch]] = None,
    ) -> bool:
        """Intact-stripe parity verification (C-33): ``True`` if valid, ``False`` if corrupted."""
        return bool(self._plan.verify(data_shards, parity_shards, _unwrap_ws(workspace)))

    def recover(
        self,
        shards: Sequence[Optional[ReadableBuffer]],
        erased: Optional[Sequence[bool]] = None,
        *,
        recover_all: bool = False,
        workspace: Optional[Union[WritableBuffer, Scratch]] = None,
    ) -> List[bytes]:
        """Unified erasure recovery over ``shards[0..K+R]`` returning ``K`` (or ``K+R``) ``bytes`` shards."""
        return self._plan.recover_bytes(
            shards,
            erased,
            bool(recover_all),
            _unwrap_ws(workspace),
        )

    def locate(
        self,
        shards: Sequence[Optional[ReadableBuffer]],
        erased: Optional[Sequence[bool]] = None,
        *,
        max_locations: Optional[int] = None,
        workspace: Optional[Union[WritableBuffer, Scratch]] = None,
    ) -> ErrorReport:
        """Read-only shard-level error location over ``shards[0..K+R]`` (``2*e + s <= R``)."""
        ml = None if max_locations is None else _strict_int(max_locations, "max_locations")
        indices, num_err, num_era, trunc = self._plan.locate(
            shards, erased, ml, _unwrap_ws(workspace)
        )
        return ErrorReport(
            error_indices=indices,
            num_errors=int(num_err),
            num_erasures=int(num_era),
            truncated=bool(trunc),
        )

    def correct(
        self,
        shards: Sequence[Optional[ReadableBuffer]],
        erased: Optional[Sequence[bool]] = None,
        *,
        flags: Union[CorrectFlags, int] = CorrectFlags.DATA_ONLY,
        max_locations: Optional[int] = None,
        workspace: Optional[Union[WritableBuffer, Scratch]] = None,
    ) -> Tuple[List[Optional[bytes]], ErrorReport]:
        """Atomic errors-and-erasures correction returning ``(repaired_shards, report)`` (never mutates caller buffers)."""
        ml = None if max_locations is None else _strict_int(max_locations, "max_locations")
        flags_val = _strict_int(flags, "flags")
        out_shards, rep_t = self._plan.correct_bytes(
            shards,
            erased,
            flags_val,
            ml,
            _unwrap_ws(workspace),
        )
        indices, num_err, num_era, trunc = rep_t
        return (
            out_shards,
            ErrorReport(
                error_indices=indices,
                num_errors=int(num_err),
                num_erasures=int(num_era),
                truncated=bool(trunc),
            ),
        )

    # ---- Zero-copy preallocated / in-place API ----

    def encode_into(
        self,
        data_shards: Sequence[ReadableBuffer],
        parity_out: Sequence[WritableBuffer],
        *,
        workspace: Optional[Union[WritableBuffer, Scratch]] = None,
    ) -> None:
        """Write ``r`` parity shards directly into writable ``parity_out`` buffers."""
        self._plan.encode_into(data_shards, parity_out, _unwrap_ws(workspace))

    def recover_into(
        self,
        shards: Sequence[Optional[WritableBuffer]],
        erased: Sequence[bool],
        *,
        flags: Union[RecoverFlags, int] = RecoverFlags.DATA_ONLY,
        shard_bytes: Optional[int] = None,
        workspace: Optional[Union[WritableBuffer, Scratch]] = None,
    ) -> None:
        """Unified zero-copy erasure recovery over ``shards[0..K+R]`` and ``erased[0..K+R]`` (``True`` = erased)."""
        flags_val = _strict_int(flags, "flags")
        self._plan.recover_into(
            shards,
            erased,
            flags_val,
            shard_bytes,
            _unwrap_ws(workspace),
        )

    def correct_into(
        self,
        shards: Sequence[Optional[WritableBuffer]],
        erased: Optional[Sequence[bool]] = None,
        *,
        flags: Union[CorrectFlags, int] = CorrectFlags.DATA_ONLY,
        max_locations: Optional[int] = None,
        shard_bytes: Optional[int] = None,
        workspace: Optional[Union[WritableBuffer, Scratch]] = None,
    ) -> ErrorReport:
        """Unified atomic Verify-Then-Commit in-place error correction + erasure recovery (C-29, C-31).

        Under ``CorrectFlags.DATA_ONLY`` (default), data slots ``[0..K)`` are repaired in-place
        (must be writable), surviving parity slots ``[K..K+R)`` are read-only, and erased parity
        slots may be ``None``. Under ``CorrectFlags.ALL``, all ``K + R`` slots must be writable.
        """
        ml = None if max_locations is None else _strict_int(max_locations, "max_locations")
        flags_val = _strict_int(flags, "flags")
        indices, num_err, num_era, trunc = self._plan.correct_into(
            shards,
            erased,
            flags_val,
            ml,
            shard_bytes,
            _unwrap_ws(workspace),
        )
        return ErrorReport(
            error_indices=indices,
            num_errors=int(num_err),
            num_erasures=int(num_era),
            truncated=bool(trunc),
        )

    def update_parity(
        self,
        updates: Sequence[
            Union[
                ParityUpdate,
                Tuple[int, ReadableBuffer, ReadableBuffer],
                Tuple[int, ReadableBuffer],
            ]
        ],
        parity_shards: Sequence[WritableBuffer],
        *,
        workspace: Optional[Union[WritableBuffer, Scratch]] = None,
    ) -> None:
        """Unified auto-sorting & duplicate-coalescing incremental parity update (C-27).

        Each entry may be a :class:`ParityUpdate`, a 3-tuple ``(original_index, old_data, new_data)``,
        or a 2-tuple ``(original_index, delta)``.
        """
        if isinstance(updates, _NON_SEQ_UPDATE_TYPES):
            raise _invalid_arg_error("updates must be a sequence of update descriptors")
        self._plan.update_parity(updates, parity_shards, _unwrap_ws(workspace))

    def scrub_scratch_bytes(
        self,
        shard_bytes: int,
        *,
        block_bytes: int = 0,
        flags: Union[ScrubFlags, int] = ScrubFlags.NONE,
    ) -> int:
        """Return exact scratch workspace bytes required by :meth:`scrub_extents`."""
        return int(self._plan.scrub_scratch_bytes(shard_bytes, block_bytes, int(flags)))

    def witness_generate(
        self,
        stripe_id: int,
        shards: Sequence[ReadableBuffer],
        *,
        block_bytes: int = 0,
        out_tags: Optional[WritableBuffer] = None,
        workspace: Optional[Union[WritableBuffer, Scratch]] = None,
    ) -> Optional[bytes]:
        """Generate 128-bit domain-separated sub-block witness tags across all ``K + R`` shards."""
        if isinstance(shards, _NON_SEQ_UPDATE_TYPES):
            raise _invalid_arg_error("shards must be a sequence of buffers")
        return self._plan.witness_generate(
            stripe_id, shards, block_bytes, out_tags, _unwrap_ws(workspace)
        )

    def scrub_extents(
        self,
        stripe_id: int,
        shards: Sequence[ReadableBuffer],
        tags_inout: Optional[ReadableBuffer] = None,
        *,
        block_bytes: int = 0,
        flags: Union[ScrubFlags, int] = ScrubFlags.NONE,
        workspace: Optional[Union[WritableBuffer, Scratch]] = None,
    ) -> ScrubReport:
        """Scrub and heal sub-block silent bit-rot across all ``K + R`` shards.

        Requires ``WritableBuffer`` entries in ``shards`` (and ``tags_inout`` when provided) unless
        ``ScrubFlags.VERIFY_ONLY`` is set in ``flags``.
        """
        if isinstance(shards, _NON_SEQ_UPDATE_TYPES):
            raise _invalid_arg_error("shards must be a sequence of buffers")
        try:
            raw_rep = self._plan.scrub_extents(
                stripe_id, shards, tags_inout, block_bytes, int(flags), _unwrap_ws(workspace)
            )
        except UncorrectableError as exc:
            raw_err_rep = getattr(exc, "_raw_report", None)
            if raw_err_rep is not None:
                etot, eclean, ehealed, eregen, euncorr, erew, emask, eccnt, ewmode = raw_err_rep
                exc.report = ScrubReport(
                    blocks_total=int(etot),
                    blocks_verified_clean=int(eclean),
                    blocks_healed=int(ehealed),
                    tags_regenerated=int(eregen),
                    uncorrectable_blocks=int(euncorr),
                    bytes_rewritten=int(erew),
                    culprit_shard_mask_lo=int(emask),
                    culprit_shard_count=int(eccnt),
                    witness_mode=int(ewmode),
                )
                try:
                    delattr(exc, "_raw_report")
                except AttributeError:
                    pass
            raise
        tot, clean, healed, regen, uncorr, rewritten, mask_lo, c_cnt, w_mode = raw_rep
        return ScrubReport(
            blocks_total=int(tot),
            blocks_verified_clean=int(clean),
            blocks_healed=int(healed),
            tags_regenerated=int(regen),
            uncorrectable_blocks=int(uncorr),
            bytes_rewritten=int(rewritten),
            culprit_shard_mask_lo=int(mask_lo),
            culprit_shard_count=int(c_cnt),
            witness_mode=int(w_mode),
        )

    def __repr__(self) -> str:
        if getattr(self, "_plan", None) is None:
            return "Plan(<uninitialized>)"
        if self.closed:
            return f"Plan(k={self.k}, r={self.r}, closed=True)"
        return (
            f"Plan(k={self.k}, r={self.r}, engine={self.engine.name}, "
            f"detail={self.engine_detail!r}, isa={self.isa.name}, "
            f"num_threads={self.num_threads})"
        )


Codec = Plan

__all__ = [
    "__version__",
    "VERSION_INFO",
    "API_VERSION",
    "HAS_SHARD_EC",
    "MAX_SHARDS",
    "ALIGNMENT",
    "SPIN_HOLD_OFF",
    "SCRUB_DEFAULT_BLOCK_BYTES",
    "SCRUB_MIN_BLOCK_BYTES",
    "SCRUB_MAX_BLOCK_BYTES",
    "ReadableBuffer",
    "WritableBuffer",
    "Result",
    "Engine",
    "CpuIsa",
    "NtPolicy",
    "OpMask",
    "RecoverFlags",
    "CorrectFlags",
    "ScrubFlags",
    "ScrubReport",
    "ParityUpdate",
    "ErrorReport",
    "AlignedBuffer",
    "Scratch",
    "ThreadPool",
    "Plan",
    "Codec",
    "CheetahError",
    "NeedMoreDataError",
    "UncorrectableError",
    "UnsupportedError",
    "InvalidArgumentError",
    "alignment",
    "detected_isa",
    "supported_isas",
    "isa_name",
    "engine_name",
    "result_string",
    "parse_wire_engine_name",
    "alloc_aligned",
    "alloc_shards",
    "split_bytes",
    "join_bytes",
]
