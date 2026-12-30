from array import array
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from mmap import mmap
from pickle import PickleBuffer
import sys
from typing import (
    Dict,
    List,
    Literal,
    Optional,
    Protocol,
    Sequence,
    SupportsIndex,
    Tuple,
    Union,
    overload,
)

if sys.version_info >= (3, 12):
    from collections.abc import Buffer as _ReadOnlyBuffer

__version__: str
VERSION_INFO: Tuple[int, int, int]
API_VERSION: int
HAS_SHARD_EC: bool
MAX_SHARDS: int
ALIGNMENT: int
SPIN_HOLD_OFF: int
SCRUB_DEFAULT_BLOCK_BYTES: int
SCRUB_MIN_BLOCK_BYTES: int
SCRUB_MAX_BLOCK_BYTES: int

class CheetahError(RuntimeError):
    code: int

class NeedMoreDataError(CheetahError): ...
class UncorrectableError(CheetahError):
    report: Optional[ScrubReport]
class UnsupportedError(CheetahError): ...
class InvalidArgumentError(CheetahError, ValueError): ...

class _SupportsWritableArray(Protocol):
    @property
    def __array_interface__(self) -> Dict[str, object]: ...

class AlignedBuffer:
    def __init__(self, size: int, *, fill: int = 0) -> None: ...
    @classmethod
    def from_bytes(cls, data: ReadableBuffer, /) -> AlignedBuffer: ...
    def tobytes(self) -> bytes: ...
    def fill(self, byte_val: int, /) -> None: ...
    def resize(self, size: int, *, fill: int = 0) -> None: ...
    def close(self) -> None: ...
    def __len__(self) -> int: ...
    def __buffer__(self, flags: int) -> memoryview: ...
    @property
    def address(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def is_aligned(self) -> bool: ...
    @property
    def closed(self) -> bool: ...

# WritableBuffer strictly excludes immutable `bytes`, `collections.abc.Buffer`, and `Any`.
WritableBuffer = Union[
    bytearray,
    memoryview,
    AlignedBuffer,
    mmap,
    array[int],
    PickleBuffer,
    _SupportsWritableArray,
]

if sys.version_info >= (3, 12):
    ReadableBuffer = Union[bytes, WritableBuffer, _ReadOnlyBuffer]
else:
    ReadableBuffer = Union[bytes, WritableBuffer]

_IntLike = SupportsIndex

class Result(IntEnum):
    SUCCESS = 0
    NEED_MORE_DATA = -1
    INVALID_ARGUMENT = -2
    INVALID_COUNTS = -3
    INVALID_SIZE = -4
    BAD_ALIGNMENT = -5
    WORKSPACE_TOO_SMALL = -6
    UNSUPPORTED = -7
    PLATFORM_UNSUPPORTED = -8
    OUT_OF_MEMORY = -9
    INTERNAL_ERROR = -10
    UNCORRECTABLE = -11

class Engine(IntEnum):
    """Reed-Solomon wire-format engine policy (explicit engines are non-interchangeable for R >= 2)."""

    AUTO = 0
    DIRECT = 1
    GF256_LCH = 2
    PHILCH16 = 3
    PHILCH32 = 4

class CpuIsa(IntEnum):
    AUTO = 0
    SCALAR = 1
    SSSE3 = 2
    AVX2 = 3
    AVX2_GFNI = 4
    NEON = 5
    AVX512_GFNI = 6
    AVX512 = 7
    NEON_SHA3 = 8
    SVE2 = 9
    WASM_SIMD128 = 10

class NtPolicy(IntEnum):
    AUTO = 0
    OFF = 1
    ALWAYS = 2

class OpMask(IntFlag):
    ENCODE = 1
    RECOVER = 2
    VERIFY = 4
    LOCATE = 8
    CORRECT = 16
    UPDATE = 32
    ALL = 63

class RecoverFlags(IntFlag):
    DATA_ONLY = 0
    ALL = 1
    PREVALIDATED = 128

class CorrectFlags(IntFlag):
    DATA_ONLY = 0
    ALL = 1
    COLLABORATIVE_IRS = 4
    PREVALIDATED = 128

class ScrubFlags(IntFlag):
    NONE = 0
    VERIFY_ONLY = 1
    DATA_ONLY = 2
    ALLOW_UNVERIFIED_R_PROMOTION = 4

@dataclass(frozen=True)
class ScrubReport:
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
    error_indices: Tuple[int, ...]
    num_errors: int
    num_erasures: int
    truncated: bool

@dataclass(frozen=True)
class ParityUpdate:
    original_index: int
    new_data: ReadableBuffer
    old_data: Optional[ReadableBuffer] = None
    @classmethod
    def replace(
        cls,
        original_index: int,
        old_data: ReadableBuffer,
        new_data: ReadableBuffer,
    ) -> ParityUpdate: ...
    @classmethod
    def delta(cls, original_index: int, delta: ReadableBuffer) -> ParityUpdate: ...

class ThreadPool:
    def __init__(self, num_threads: int = 0, *, spin_hold_us: int = 0) -> None: ...
    @property
    def num_threads(self) -> int: ...
    @property
    def closed(self) -> bool: ...
    def close(self) -> None: ...
    def __enter__(self) -> ThreadPool: ...
    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...

class Scratch:
    def __init__(self, initial_bytes: int = 0) -> None: ...
    @classmethod
    def for_plan(
        cls,
        plan: Plan,
        shard_bytes: int,
        *,
        op_mask: Union[OpMask, int] = OpMask.ALL,
        max_updates: Optional[int] = None,
    ) -> Scratch: ...
    def ensure(self, required_bytes: int) -> AlignedBuffer: ...
    @property
    def buffer(self) -> AlignedBuffer: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def meta_alloc_count(self) -> int: ...
    def __len__(self) -> int: ...
    def __buffer__(self, flags: int) -> memoryview: ...

_WorkspaceArg = Optional[Union[WritableBuffer, Scratch]]

# Shard slot roles for zero-copy `recover_into` and `correct_into`:
# - Static homogeneous `Sequence[...]` annotations are deliberately conservative: under `ALL`
#   they require non-None `WritableBuffer`s across all `K + R` elements (and `Optional[WritableBuffer]`
#   under `DATA_ONLY`, strictly excluding immutable `bytes` from writable destination slots).
# - At runtime, native `recover_into` accepts read-only buffers in surviving non-erased slots and
#   only requires writable buffers in erased destination slots. Because `correct_into` may heal
#   unknown corruptions in any surviving shard in place, it requires writable buffers for all
#   surviving data slots (plus all surviving parity slots under `ALL`) as well as all reconstructed
#   erased destination slots, allowing read-only buffers or `None` only in unrecovered parity slots
#   under `DATA_ONLY`.
_RecoverAllShard = WritableBuffer
_RecoverDataOnlyShard = Optional[WritableBuffer]
_CorrectAllShard = WritableBuffer
_CorrectDataOnlyShard = Optional[WritableBuffer]
_RecoverDataOnlyFlags = Literal[RecoverFlags.DATA_ONLY, RecoverFlags.PREVALIDATED]
_CorrectDataOnlyFlags = Literal[
    CorrectFlags.DATA_ONLY,
    CorrectFlags.COLLABORATIVE_IRS,
    CorrectFlags.PREVALIDATED,
]

def alignment() -> int: ...
def detected_isa() -> CpuIsa: ...
def supported_isas() -> Tuple[CpuIsa, ...]: ...
def isa_name(isa: Union[CpuIsa, _IntLike]) -> str: ...
def engine_name(engine: Union[Engine, _IntLike]) -> str: ...
def result_string(code: Union[Result, _IntLike]) -> str: ...
def parse_wire_engine_name(wire_name: str, k: _IntLike, r: _IntLike) -> Engine: ...
def alloc_aligned(size: _IntLike, *, fill: _IntLike = 0) -> AlignedBuffer: ...
def alloc_shards(count: _IntLike, shard_bytes: _IntLike, *, fill: _IntLike = 0) -> List[AlignedBuffer]: ...
def split_bytes(
    data: ReadableBuffer,
    k: _IntLike,
    *,
    granularity: _IntLike = 1,
) -> Tuple[List[bytes], int]: ...
def join_bytes(shards: Sequence[ReadableBuffer], original_length: _IntLike) -> bytes: ...

class Plan:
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
    ) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Plan: ...
    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...
    @property
    def closed(self) -> bool: ...
    @property
    def k(self) -> int: ...
    @property
    def r(self) -> int: ...
    @property
    def n(self) -> int: ...
    @property
    def engine(self) -> Engine: ...
    @property
    def engine_detail(self) -> str: ...
    @property
    def isa(self) -> CpuIsa: ...
    @property
    def num_threads(self) -> int: ...
    @property
    def granularity(self) -> int: ...
    @property
    def shard_granularity(self) -> int: ...
    def scratch_bytes(
        self,
        shard_bytes: int,
        op_mask: Union[OpMask, int] = OpMask.ALL,
        max_updates: int = 0,
    ) -> int: ...
    def alloc_scratch(
        self,
        shard_bytes: int,
        op_mask: Union[OpMask, int] = OpMask.ALL,
        max_updates: int = 0,
    ) -> AlignedBuffer: ...
    def encode(
        self,
        data_shards: Sequence[ReadableBuffer],
        *,
        workspace: _WorkspaceArg = None,
    ) -> List[bytes]: ...
    def verify(
        self,
        data_shards: Sequence[ReadableBuffer],
        parity_shards: Sequence[ReadableBuffer],
        *,
        workspace: _WorkspaceArg = None,
    ) -> bool: ...
    def recover(
        self,
        shards: Sequence[Optional[ReadableBuffer]],
        erased: Optional[Sequence[bool]] = None,
        *,
        recover_all: bool = False,
        workspace: _WorkspaceArg = None,
    ) -> List[bytes]: ...
    def locate(
        self,
        shards: Sequence[Optional[ReadableBuffer]],
        erased: Optional[Sequence[bool]] = None,
        *,
        max_locations: Optional[int] = None,
        workspace: _WorkspaceArg = None,
    ) -> ErrorReport: ...
    def correct(
        self,
        shards: Sequence[Optional[ReadableBuffer]],
        erased: Optional[Sequence[bool]] = None,
        *,
        flags: Union[CorrectFlags, int] = CorrectFlags.DATA_ONLY,
        max_locations: Optional[int] = None,
        workspace: _WorkspaceArg = None,
    ) -> Tuple[List[Optional[bytes]], ErrorReport]: ...
    def encode_into(
        self,
        data_shards: Sequence[ReadableBuffer],
        parity_out: Sequence[WritableBuffer],
        *,
        workspace: _WorkspaceArg = None,
    ) -> None: ...
    @overload
    def recover_into(
        self,
        shards: Sequence[_RecoverDataOnlyShard],
        erased: Sequence[bool],
        *,
        flags: _RecoverDataOnlyFlags = ...,
        shard_bytes: Optional[int] = None,
        workspace: _WorkspaceArg = None,
    ) -> None: ...
    @overload
    def recover_into(
        self,
        shards: Sequence[_RecoverAllShard],
        erased: Sequence[bool],
        *,
        flags: Union[RecoverFlags, int],
        shard_bytes: Optional[int] = None,
        workspace: _WorkspaceArg = None,
    ) -> None: ...
    @overload
    def correct_into(
        self,
        shards: Sequence[_CorrectDataOnlyShard],
        erased: Optional[Sequence[bool]] = None,
        *,
        flags: _CorrectDataOnlyFlags = ...,
        max_locations: Optional[int] = None,
        shard_bytes: Optional[int] = None,
        workspace: _WorkspaceArg = None,
    ) -> ErrorReport: ...
    @overload
    def correct_into(
        self,
        shards: Sequence[_CorrectAllShard],
        erased: Optional[Sequence[bool]] = None,
        *,
        flags: Union[CorrectFlags, int],
        max_locations: Optional[int] = None,
        shard_bytes: Optional[int] = None,
        workspace: _WorkspaceArg = None,
    ) -> ErrorReport: ...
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
        workspace: _WorkspaceArg = None,
    ) -> None: ...
    def scrub_scratch_bytes(
        self,
        shard_bytes: int,
        *,
        block_bytes: int = 0,
        flags: Union[ScrubFlags, int] = ScrubFlags.NONE,
    ) -> int: ...
    @overload
    def witness_generate(
        self,
        stripe_id: int,
        shards: Sequence[ReadableBuffer],
        *,
        block_bytes: int = 0,
        out_tags: None = None,
        workspace: _WorkspaceArg = None,
    ) -> bytes: ...
    @overload
    def witness_generate(
        self,
        stripe_id: int,
        shards: Sequence[ReadableBuffer],
        *,
        block_bytes: int = 0,
        out_tags: WritableBuffer,
        workspace: _WorkspaceArg = None,
    ) -> None: ...
    @overload
    def scrub_extents(
        self,
        stripe_id: int,
        shards: Sequence[WritableBuffer],
        tags_inout: Optional[WritableBuffer] = None,
        *,
        block_bytes: int = 0,
        flags: Literal[
            ScrubFlags.NONE,
            ScrubFlags.DATA_ONLY,
            ScrubFlags.ALLOW_UNVERIFIED_R_PROMOTION,
        ] = ...,
        workspace: _WorkspaceArg = None,
    ) -> ScrubReport: ...
    @overload
    def scrub_extents(
        self,
        stripe_id: int,
        shards: Sequence[ReadableBuffer],
        tags_inout: Optional[ReadableBuffer] = None,
        *,
        block_bytes: int = 0,
        flags: Literal[ScrubFlags.VERIFY_ONLY],
        workspace: _WorkspaceArg = None,
    ) -> ScrubReport: ...
    @overload
    def scrub_extents(
        self,
        stripe_id: int,
        shards: Sequence[ReadableBuffer],
        tags_inout: Optional[ReadableBuffer] = None,
        *,
        block_bytes: int = 0,
        flags: Union[ScrubFlags, int],
        workspace: _WorkspaceArg = None,
    ) -> ScrubReport: ...

Codec = Plan

__all__: List[str]
