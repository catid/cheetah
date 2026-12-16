"""Cheetah-RS: High-throughput MDS Reed-Solomon erasure coding and error correction.

Supports exact MDS erasure coding and shard-level errors-and-erasures correction
(``2*e + s <= R``) up to ``16,777,216`` shards with a 100% deterministic
``(k, r, resolved_engine)`` bit-identical wire format (``Engine.AUTO`` resolves
deterministically from ``(k, r)`` alone) across x86 AVX-512+GFNI, AVX2+GFNI,
AVX-512, AVX2, SSSE3, ARM NEON, and portable Scalar backends.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, IntFlag
from operator import index as _operator_index
from typing import Iterable, List, Optional, Sequence, Tuple, Union

from . import _cheetah_rs as _c
from ._cheetah_rs import (
    AlignedBuffer,
    CheetahError,
    DataCorruptedError,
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
GRANULARITY: int = int(_c.CHEETAH_GRANULARITY)

ReadableBuffer = Union[bytes, bytearray, memoryview, AlignedBuffer]
WritableBuffer = Union[bytearray, memoryview, AlignedBuffer]


class Result(IntEnum):
    """Status codes matching ``CheetahResult`` in ``cheetah.h``."""

    SUCCESS = 0
    NEED_MORE_DATA = -1
    INVALID_ARGUMENT = -2
    INVALID_COUNTS = -3
    INVALID_SIZE = -4
    BAD_ALIGNMENT = -5
    WORKSPACE_TOO_SMALL = -6
    UNSUPPORTED = -7
    PLATFORM_UNSUPPORTED = -8
    NOT_INITIALIZED = -9
    OUT_OF_MEMORY = -10
    INTERNAL_ERROR = -11
    DATA_CORRUPTED = -12
    UNCORRECTABLE = -13


class Engine(IntEnum):
    """Reed-Solomon engine policy matching ``CheetahEngine`` in ``cheetah.h``."""

    AUTO = 0
    DIRECT = 1
    GF256_LCH = 2
    TOWER_LCH = 3


class CpuIsa(IntEnum):
    """Hardware SIMD backend selection matching ``CheetahCpuIsa`` in ``cheetah.h``."""

    AUTO = 0
    SCALAR = 1
    SSSE3 = 2
    AVX2 = 3
    AVX2_GFNI = 4
    NEON = 5
    AVX512_GFNI = 6
    AVX512 = 7


class DecodeFlags(IntFlag):
    """Flags for ``decode_into`` matching ``CHEETAH_DECODE_*``."""

    DATA_ONLY = 0
    ALL = 1


class CorrectFlags(IntFlag):
    """Flags for ``correct_into`` matching ``CHEETAH_CORRECT_*``."""

    DATA_ONLY = 0
    ALL = 1
    LOCATE_ONLY = 2


class UpdateKind(IntEnum):
    """Descriptor kind for ``Codec.update_parity_batch`` matching ``CheetahUpdateKind``."""

    REPLACE = int(_c.CHEETAH_UPDATE_REPLACE)
    DELTA = int(_c.CHEETAH_UPDATE_DELTA)


@dataclass(frozen=True)
class ErrorReport:
    """Result of ``locate()`` or ``correct()`` / ``correct_into()``."""

    error_indices: Tuple[int, ...]
    num_errors: int
    num_erasures: int
    truncated: bool


@dataclass(frozen=True)
class ParityUpdate:
    """Single shard mutation descriptor for ``Codec.update_parity_batch``."""

    original_index: int
    kind: UpdateKind
    old_data: Optional[ReadableBuffer] = None
    new_data: Optional[ReadableBuffer] = None
    delta: Optional[ReadableBuffer] = None

    @classmethod
    def replace(
        cls,
        original_index: int,
        old_data: ReadableBuffer,
        new_data: ReadableBuffer,
    ) -> "ParityUpdate":
        return cls(
            original_index=original_index,
            kind=UpdateKind.REPLACE,
            old_data=old_data,
            new_data=new_data,
            delta=None,
        )

    @classmethod
    def from_delta(cls, original_index: int, delta: ReadableBuffer) -> "ParityUpdate":
        return cls(
            original_index=original_index,
            kind=UpdateKind.DELTA,
            old_data=None,
            new_data=None,
            delta=delta,
        )


UpdateSpec = ParityUpdate


_ENGINE_STR_MAP = {
    "auto": Engine.AUTO,
    "direct": Engine.DIRECT,
    "gf256_lch": Engine.GF256_LCH,
    "gf256-lch": Engine.GF256_LCH,
    "gf256": Engine.GF256_LCH,
    "tower_lch": Engine.TOWER_LCH,
    "tower-lch": Engine.TOWER_LCH,
    "tower_lch_gf65536": Engine.TOWER_LCH,
    "tower": Engine.TOWER_LCH,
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
}


def _strict_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    return _operator_index(value)


def _coerce_engine(engine: Union[Engine, int, str]) -> int:
    if isinstance(engine, str):
        key = engine.strip().lower()
        if key not in _ENGINE_STR_MAP:
            raise InvalidArgumentError(f"unknown engine name: {engine!r}")
        return int(_ENGINE_STR_MAP[key])
    return _strict_int(engine, "engine")


def _coerce_isa(cpu_isa: Union[CpuIsa, int, str]) -> int:
    if isinstance(cpu_isa, str):
        key = cpu_isa.strip().lower()
        if key not in _ISA_STR_MAP:
            raise InvalidArgumentError(f"unknown cpu_isa name: {cpu_isa!r}")
        return int(_ISA_STR_MAP[key])
    return _strict_int(cpu_isa, "cpu_isa")


def is_supported() -> bool:
    """Return ``True`` if Cheetah-RS can execute on this host CPU."""
    return bool(_c.is_supported())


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
    data: Union[bytes, bytearray, memoryview],
    k: int,
    *,
    granularity: int = 1,
) -> Tuple[List[bytes], int]:
    """Split an arbitrary-length byte payload into ``k`` equal shards padded to ``granularity`` bytes.

    Defaults to ``granularity=1`` (minimum padding for ``GF(2^8)`` plans; pass
    ``granularity=codec.shard_granularity`` for ``GF(2^16)``/``GF(2^32)`` plans or
    ``granularity=GRANULARITY`` for 64-byte-multiple shards).
    Returns ``(shards, original_length)`` as standard ``bytes`` objects.
    Reassemble with :func:`join_bytes`.
    """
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


class Codec:
    """Reusable, thread-safe Cheetah-RS codec plan.

    A single ``Codec`` instance can safely be shared across concurrent Python
    threads (all C operations release the GIL; pass per-call ``workspace``
    ``AlignedBuffer`` objects to avoid native Cheetah scratch allocations on
    hot loops, and stripes with ``k + r <= 64`` additionally avoid C wrapper
    heap allocations via a thread-safe stack fast-path).

    Buffer stability & concurrency contract:
      - PEP 3118 buffer exports pin storage lifetime and prevent resizing, but
        do NOT freeze mutable buffer contents while the GIL is released.
      - All readable input buffers MUST remain byte-stable until the call returns.
      - Writable shard buffers and caller ``workspace`` REQUIRE exclusive access
        (concurrent calls MUST use disjoint writable storage and workspaces).
    """

    __slots__ = ("_plan",)

    def __init__(
        self,
        k: int,
        r: int,
        shard_bytes: int = 4096,
        *,
        engine: Union[Engine, int, str] = Engine.AUTO,
        cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
        num_threads: int = 1,
    ) -> None:
        self._plan = _c._Plan(
            k,
            r,
            shard_bytes,
            _coerce_engine(engine),
            _coerce_isa(cpu_isa),
            num_threads,
        )

    @property
    def k(self) -> int:
        """Original data shard count ``K``."""
        return int(self._plan.k)

    @property
    def r(self) -> int:
        """Recovery parity shard count ``R``."""
        return int(self._plan.r)

    @property
    def n(self) -> int:
        """Total shard count ``K + R``."""
        return int(self._plan.k) + int(self._plan.r)

    @property
    def engine(self) -> Engine:
        """Resolved Reed-Solomon engine."""
        return Engine(self._plan.engine)

    @property
    def engine_detail(self) -> str:
        """Resolved internal codec class name."""
        return str(self._plan.engine_detail)

    @property
    def isa(self) -> CpuIsa:
        """Resolved SIMD/scalar CPU backend."""
        return CpuIsa(self._plan.isa)

    @property
    def num_threads(self) -> int:
        """Resolved worker thread count."""
        return int(self._plan.num_threads)

    @property
    def shard_granularity(self) -> int:
        """Minimum shard byte-size quantum (``1`` for ``GF(2^8)``/``r==0``, ``2`` for ``GF(2^16)``, ``4`` for ``GF(2^32)``)."""
        return int(self._plan.granularity)

    def update_workspace_bytes(self, shard_bytes: int, num_updates: int = 1) -> int:
        """Exact minimum 64B-aligned workspace bytes for ``update_parity*`` (0 when ``r <= 64`` and ``num_updates <= 4``)."""
        return int(self._plan.update_workspace_bytes(shard_bytes, num_updates))

    def workspace_bytes(self, shard_bytes: int) -> int:
        """Exact minimum workspace bytes for ``encode``/``decode`` at ``shard_bytes``."""
        return int(self._plan.workspace_bytes(shard_bytes))

    def verify_workspace_bytes(self, shard_bytes: int) -> int:
        """Exact minimum workspace bytes for ``verify`` at ``shard_bytes`` (may be 0)."""
        return int(self._plan.verify_workspace_bytes(shard_bytes))

    def correct_workspace_bytes(self, shard_bytes: int) -> int:
        """Exact minimum workspace bytes for ``locate``/``correct`` at ``shard_bytes``."""
        return int(self._plan.correct_workspace_bytes(shard_bytes))

    def alloc_workspace(self, shard_bytes: int, *, for_correct: bool = False) -> AlignedBuffer:
        """Allocate a reusable 64B-aligned workspace sized for ``encode``/``decode`` (or ``correct``)."""
        need = self.workspace_bytes(shard_bytes)
        if for_correct:
            need = max(need, self.correct_workspace_bytes(shard_bytes))
        return AlignedBuffer(need)

    # ---- High-level returning API (accepts bytes/bytearray/memoryview/AlignedBuffer/NumPy) ----

    def encode(
        self,
        data_shards: Sequence[ReadableBuffer],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> List[bytes]:
        """Compute and return ``r`` parity shards as ``list[bytes]``."""
        return self._plan.encode_bytes(data_shards, workspace=workspace)

    def decode(
        self,
        data_shards: Sequence[Optional[ReadableBuffer]],
        parity_shards: Sequence[Optional[ReadableBuffer]],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> List[bytes]:
        """Recover all ``k`` original data shards as ``list[bytes]`` (pass ``None`` for lost shards)."""
        return self._plan.decode_bytes(
            data_shards, parity_shards, decode_all=False, workspace=workspace
        )

    def decode_all(
        self,
        data_shards: Sequence[Optional[ReadableBuffer]],
        parity_shards: Sequence[Optional[ReadableBuffer]],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> Tuple[List[bytes], List[bytes]]:
        """Recover both all ``k`` data shards and all ``r`` parity shards as ``(data, parity)``."""
        return self._plan.decode_bytes(
            data_shards, parity_shards, decode_all=True, workspace=workspace
        )

    def verify(
        self,
        data_shards: Sequence[ReadableBuffer],
        parity_shards: Sequence[ReadableBuffer],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> bool:
        """Fast fused intact-stripe parity verification. Returns ``True`` if clean, ``False`` if corrupted."""
        return bool(self._plan.verify(data_shards, parity_shards, workspace=workspace))

    def locate(
        self,
        data_shards: Sequence[Optional[ReadableBuffer]],
        parity_shards: Sequence[Optional[ReadableBuffer]],
        *,
        max_locations: Optional[int] = None,
        workspace: Optional[WritableBuffer] = None,
    ) -> ErrorReport:
        """Read-only shard-level error location for up to ``2*e + s <= r``."""
        ml = -1 if max_locations is None else _strict_int(max_locations, "max_locations")
        indices, num_err, num_era, trunc = self._plan.locate(
            data_shards, parity_shards, max_locations=ml, workspace=workspace
        )
        return ErrorReport(
            error_indices=indices,
            num_errors=int(num_err),
            num_erasures=int(num_era),
            truncated=bool(trunc),
        )

    # ---- Incremental O(R * S) parity updates (CHEETAH_1.1) ----

    def update_parity(
        self,
        original_index: int,
        old_data: ReadableBuffer,
        new_data: ReadableBuffer,
        parity_shards: Sequence[WritableBuffer],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> None:
        """Incrementally update ``parity_shards`` in place for replacing data shard ``original_index``."""
        self._plan.update_parity(
            original_index, old_data, new_data, parity_shards, workspace=workspace
        )

    def update_parity_delta(
        self,
        original_index: int,
        delta: ReadableBuffer,
        parity_shards: Sequence[WritableBuffer],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> None:
        """Incrementally update ``parity_shards`` in place using precomputed XOR ``delta``."""
        self._plan.update_parity_delta(
            original_index, delta, parity_shards, workspace=workspace
        )

    def update_parity_batch(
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
        workspace: Optional[WritableBuffer] = None,
    ) -> None:
        """Fused multi-shard parity update across strictly ascending ``original_index`` entries.

        Each entry may be a :class:`ParityUpdate` / :class:`UpdateSpec`, a 3-tuple
        ``(original_index, old_data, new_data)``, or a 2-tuple ``(original_index, delta)``.
        """
        normalized = []
        for item in updates:
            if isinstance(item, ParityUpdate):
                normalized.append(
                    (
                        item.original_index,
                        int(item.kind),
                        item.old_data,
                        item.new_data,
                        item.delta,
                    )
                )
            elif isinstance(item, tuple):
                if len(item) == 3:
                    normalized.append((item[0], int(UpdateKind.REPLACE), item[1], item[2], None))
                elif len(item) == 2:
                    normalized.append((item[0], int(UpdateKind.DELTA), None, None, item[1]))
                elif len(item) == 5:
                    normalized.append(item)
                else:
                    raise InvalidArgumentError(
                        "update tuple must be (idx, old, new), (idx, delta), or 5-tuple"
                    )
            else:
                raise InvalidArgumentError(
                    f"unsupported update descriptor type: {type(item).__name__}"
                )
        self._plan.update_parity_batch(normalized, parity_shards, workspace=workspace)

    def correct(
        self,
        data_shards: Sequence[Optional[ReadableBuffer]],
        parity_shards: Sequence[Optional[ReadableBuffer]],
        *,
        correct_parity: bool = False,
        max_locations: Optional[int] = None,
        workspace: Optional[WritableBuffer] = None,
    ) -> Tuple[List[bytes], List[Optional[bytes]], ErrorReport]:
        """Atomic errors-and-erasures correction returning ``(repaired_data, parity, report)``.

        Never mutates caller buffers. When ``correct_parity=True``, erased and
        corrupted parity shards are also repaired; otherwise surviving parity
        shards are returned unchanged and erased parity slots remain ``None``.
        """
        ml = -1 if max_locations is None else _strict_int(max_locations, "max_locations")
        d_out, p_out, rep_t = self._plan.correct_bytes(
            data_shards,
            parity_shards,
            correct_parity=bool(correct_parity),
            max_locations=ml,
            workspace=workspace,
        )
        indices, num_err, num_era, trunc = rep_t
        return (
            d_out,
            p_out,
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
        workspace: Optional[WritableBuffer] = None,
    ) -> None:
        """Write ``r`` parity shards directly into ``parity_out`` (zero-copy when 64B-aligned)."""
        self._plan.encode_into(data_shards, parity_out, workspace=workspace)

    def decode_into(
        self,
        data_shards: Sequence[Optional[ReadableBuffer]],
        parity_shards: Sequence[Optional[ReadableBuffer]],
        recovered_data: Optional[Sequence[Optional[WritableBuffer]]],
        *,
        recovered_parity: Optional[Sequence[Optional[WritableBuffer]]] = None,
        decode_all: bool = False,
        workspace: Optional[WritableBuffer] = None,
    ) -> None:
        """Recover missing shards directly into preallocated buffers (zero-copy when 64B-aligned)."""
        self._plan.decode_into(
            data_shards,
            parity_shards,
            recovered_data,
            recovered_parity=recovered_parity,
            decode_all=bool(decode_all),
            workspace=workspace,
        )

    def correct_into(
        self,
        data_shards: Sequence[Optional[ReadableBuffer]],
        parity_shards: Sequence[Optional[ReadableBuffer]],
        recovered_data: Optional[Sequence[Optional[WritableBuffer]]] = None,
        recovered_parity: Optional[Sequence[Optional[WritableBuffer]]] = None,
        *,
        flags: Union[CorrectFlags, int] = CorrectFlags.DATA_ONLY,
        max_locations: Optional[int] = None,
        workspace: Optional[WritableBuffer] = None,
    ) -> ErrorReport:
        """Atomic Verify-Then-Commit in-place error correction + erasure recovery.

        Surviving mutable shards are repaired in-place only after full syndrome
        verification succeeds. Under ``CorrectFlags.DATA_ONLY`` (default),
        ``parity_shards`` are treated as strictly read-only.

        Concurrency & commit-boundary contract:
          - Readable inputs must remain byte-stable and writable shards /
            ``workspace`` require exclusive access while the GIL is released.
          - Native correction commits repaired bytes atomically upon
            ``CHEETAH_SUCCESS`` before the Python ``ErrorReport`` object is
            constructed. If a Python ``MemoryError`` occurs while constructing
            ``ErrorReport`` after native success, caller buffers have already
            been validly repaired.
        """
        ml = -1 if max_locations is None else _strict_int(max_locations, "max_locations")
        flags_val = _strict_int(flags, "flags")
        indices, num_err, num_era, trunc = self._plan.correct_into(
            data_shards,
            parity_shards,
            recovered_data=recovered_data,
            recovered_parity=recovered_parity,
            flags=flags_val,
            max_locations=ml,
            workspace=workspace,
        )
        return ErrorReport(
            error_indices=indices,
            num_errors=int(num_err),
            num_erasures=int(num_era),
            truncated=bool(trunc),
        )

    def __repr__(self) -> str:
        return (
            f"Codec(k={self.k}, r={self.r}, engine={self.engine.name}, "
            f"detail={self.engine_detail!r}, isa={self.isa.name}, "
            f"num_threads={self.num_threads})"
        )


def _infer_shard_bytes(seqs: Iterable[Sequence[Optional[ReadableBuffer]]]) -> int:
    for seq in seqs:
        for item in seq:
            if item is not None:
                return len(memoryview(item).cast("B"))
    return 4096


def encode(
    data_shards: Sequence[ReadableBuffer],
    r: int,
    *,
    engine: Union[Engine, int, str] = Engine.AUTO,
    cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
    num_threads: int = 1,
) -> List[bytes]:
    """One-shot systematic encode returning ``r`` parity shards."""
    sb = _infer_shard_bytes((data_shards,))
    return Codec(
        len(data_shards), r, sb, engine=engine, cpu_isa=cpu_isa, num_threads=num_threads
    ).encode(data_shards)


def decode(
    data_shards: Sequence[Optional[ReadableBuffer]],
    parity_shards: Sequence[Optional[ReadableBuffer]],
    *,
    engine: Union[Engine, int, str] = Engine.AUTO,
    cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
    num_threads: int = 1,
) -> List[bytes]:
    """One-shot systematic erasure decode returning all ``k`` data shards."""
    sb = _infer_shard_bytes((data_shards, parity_shards))
    return Codec(
        len(data_shards),
        len(parity_shards),
        sb,
        engine=engine,
        cpu_isa=cpu_isa,
        num_threads=num_threads,
    ).decode(data_shards, parity_shards)


def verify(
    data_shards: Sequence[ReadableBuffer],
    parity_shards: Sequence[ReadableBuffer],
    *,
    engine: Union[Engine, int, str] = Engine.AUTO,
    cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
    num_threads: int = 1,
) -> bool:
    """One-shot intact-stripe parity verification."""
    sb = _infer_shard_bytes((data_shards, parity_shards))
    return Codec(
        len(data_shards),
        len(parity_shards),
        sb,
        engine=engine,
        cpu_isa=cpu_isa,
        num_threads=num_threads,
    ).verify(data_shards, parity_shards)


def locate(
    data_shards: Sequence[Optional[ReadableBuffer]],
    parity_shards: Sequence[Optional[ReadableBuffer]],
    *,
    max_locations: Optional[int] = None,
    engine: Union[Engine, int, str] = Engine.AUTO,
    cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
    num_threads: int = 1,
) -> ErrorReport:
    """One-shot read-only shard-level error location."""
    sb = _infer_shard_bytes((data_shards, parity_shards))
    return Codec(
        len(data_shards),
        len(parity_shards),
        sb,
        engine=engine,
        cpu_isa=cpu_isa,
        num_threads=num_threads,
    ).locate(data_shards, parity_shards, max_locations=max_locations)


def correct(
    data_shards: Sequence[Optional[ReadableBuffer]],
    parity_shards: Sequence[Optional[ReadableBuffer]],
    *,
    correct_parity: bool = False,
    max_locations: Optional[int] = None,
    engine: Union[Engine, int, str] = Engine.AUTO,
    cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
    num_threads: int = 1,
) -> Tuple[List[bytes], List[Optional[bytes]], ErrorReport]:
    """One-shot atomic shard-level errors-and-erasures correction."""
    sb = _infer_shard_bytes((data_shards, parity_shards))
    return Codec(
        len(data_shards),
        len(parity_shards),
        sb,
        engine=engine,
        cpu_isa=cpu_isa,
        num_threads=num_threads,
    ).correct(
        data_shards,
        parity_shards,
        correct_parity=correct_parity,
        max_locations=max_locations,
    )


__all__ = [
    "__version__",
    "VERSION_INFO",
    "API_VERSION",
    "HAS_SHARD_EC",
    "MAX_SHARDS",
    "ALIGNMENT",
    "GRANULARITY",
    "Result",
    "Engine",
    "CpuIsa",
    "DecodeFlags",
    "CorrectFlags",
    "UpdateKind",
    "ParityUpdate",
    "UpdateSpec",
    "ErrorReport",
    "AlignedBuffer",
    "Codec",
    "CheetahError",
    "NeedMoreDataError",
    "DataCorruptedError",
    "UncorrectableError",
    "UnsupportedError",
    "InvalidArgumentError",
    "is_supported",
    "detected_isa",
    "supported_isas",
    "isa_name",
    "engine_name",
    "result_string",
    "alloc_aligned",
    "alloc_shards",
    "split_bytes",
    "join_bytes",
    "encode",
    "decode",
    "verify",
    "locate",
    "correct",
]
