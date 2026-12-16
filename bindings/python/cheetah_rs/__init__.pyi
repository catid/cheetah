from dataclasses import dataclass
from enum import IntEnum, IntFlag
import sys
from typing import List, Optional, Sequence, SupportsIndex, Tuple, Union

if sys.version_info >= (3, 12):
    from collections.abc import Buffer as _Buffer
else:
    from typing import Any as _Buffer

__version__: str
VERSION_INFO: Tuple[int, int, int]
API_VERSION: int
HAS_SHARD_EC: bool
MAX_SHARDS: int
ALIGNMENT: int
GRANULARITY: int

class CheetahError(RuntimeError):
    code: int

class NeedMoreDataError(CheetahError): ...
class DataCorruptedError(CheetahError): ...
class UncorrectableError(CheetahError): ...
class UnsupportedError(CheetahError): ...
class InvalidArgumentError(CheetahError, ValueError): ...

class AlignedBuffer:
    def __init__(self, size: int, *, fill: int = 0) -> None: ...
    @classmethod
    def from_bytes(cls, data: ReadableBuffer) -> AlignedBuffer: ...
    def tobytes(self) -> bytes: ...
    def fill(self, byte_val: int, /) -> None: ...
    def __len__(self) -> int: ...
    def __buffer__(self, flags: int) -> memoryview: ...
    @property
    def address(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def is_aligned(self) -> bool: ...

ReadableBuffer = Union[bytes, bytearray, memoryview, AlignedBuffer, _Buffer]
WritableBuffer = Union[bytearray, memoryview, AlignedBuffer, _Buffer]
IntLike = SupportsIndex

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
    NOT_INITIALIZED = -9
    OUT_OF_MEMORY = -10
    INTERNAL_ERROR = -11
    DATA_CORRUPTED = -12
    UNCORRECTABLE = -13

class Engine(IntEnum):
    AUTO = 0
    DIRECT = 1
    GF256_LCH = 2
    TOWER_LCH = 3

class CpuIsa(IntEnum):
    AUTO = 0
    SCALAR = 1
    SSSE3 = 2
    AVX2 = 3
    AVX2_GFNI = 4
    NEON = 5
    AVX512_GFNI = 6
    AVX512 = 7

class DecodeFlags(IntFlag):
    DATA_ONLY = 0
    ALL = 1

class CorrectFlags(IntFlag):
    DATA_ONLY = 0
    ALL = 1
    LOCATE_ONLY = 2

class UpdateKind(IntEnum):
    REPLACE = 0
    DELTA = 1

@dataclass(frozen=True)
class ErrorReport:
    error_indices: Tuple[int, ...]
    num_errors: int
    num_erasures: int
    truncated: bool

@dataclass(frozen=True)
class ParityUpdate:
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
    ) -> ParityUpdate: ...
    @classmethod
    def from_delta(cls, original_index: int, delta: ReadableBuffer) -> ParityUpdate: ...

UpdateSpec = ParityUpdate

def is_supported() -> bool: ...
def detected_isa() -> CpuIsa: ...
def supported_isas() -> Tuple[CpuIsa, ...]: ...
def isa_name(isa: Union[CpuIsa, IntLike]) -> str: ...
def engine_name(engine: Union[Engine, IntLike]) -> str: ...
def result_string(code: Union[Result, IntLike]) -> str: ...
def alloc_aligned(size: IntLike, *, fill: IntLike = 0) -> AlignedBuffer: ...
def alloc_shards(count: IntLike, shard_bytes: IntLike, *, fill: IntLike = 0) -> List[AlignedBuffer]: ...
def split_bytes(data: ReadableBuffer, k: IntLike) -> Tuple[List[bytes], int]: ...
def join_bytes(shards: Sequence[ReadableBuffer], original_length: IntLike) -> bytes: ...

class Codec:
    """Reusable, thread-safe Cheetah-RS codec plan.

    Readable inputs must remain byte-stable and writable shards / ``workspace``
    require exclusive access across concurrent GIL-released calls.
    """
    def __init__(
        self,
        k: int,
        r: int,
        shard_bytes: int = 4096,
        *,
        engine: Union[Engine, int, str] = Engine.AUTO,
        cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
        num_threads: int = 1,
    ) -> None: ...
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
    def shard_granularity(self) -> int: ...
    def update_workspace_bytes(self, shard_bytes: int, num_updates: int = 1) -> int: ...
    def workspace_bytes(self, shard_bytes: int) -> int: ...
    def verify_workspace_bytes(self, shard_bytes: int) -> int: ...
    def correct_workspace_bytes(self, shard_bytes: int) -> int: ...
    def alloc_workspace(self, shard_bytes: int, *, for_correct: bool = False) -> AlignedBuffer: ...
    def encode(
        self,
        data_shards: Sequence[ReadableBuffer],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> List[bytes]: ...
    def decode(
        self,
        data_shards: Sequence[Optional[ReadableBuffer]],
        parity_shards: Sequence[Optional[ReadableBuffer]],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> List[bytes]: ...
    def decode_all(
        self,
        data_shards: Sequence[Optional[ReadableBuffer]],
        parity_shards: Sequence[Optional[ReadableBuffer]],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> Tuple[List[bytes], List[bytes]]: ...
    def verify(
        self,
        data_shards: Sequence[ReadableBuffer],
        parity_shards: Sequence[ReadableBuffer],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> bool: ...
    def locate(
        self,
        data_shards: Sequence[Optional[ReadableBuffer]],
        parity_shards: Sequence[Optional[ReadableBuffer]],
        *,
        max_locations: Optional[int] = None,
        workspace: Optional[WritableBuffer] = None,
    ) -> ErrorReport: ...
    def correct(
        self,
        data_shards: Sequence[Optional[ReadableBuffer]],
        parity_shards: Sequence[Optional[ReadableBuffer]],
        *,
        correct_parity: bool = False,
        max_locations: Optional[int] = None,
        workspace: Optional[WritableBuffer] = None,
    ) -> Tuple[List[bytes], List[Optional[bytes]], ErrorReport]: ...
    def encode_into(
        self,
        data_shards: Sequence[ReadableBuffer],
        parity_out: Sequence[WritableBuffer],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> None: ...
    def decode_into(
        self,
        data_shards: Sequence[Optional[ReadableBuffer]],
        parity_shards: Sequence[Optional[ReadableBuffer]],
        recovered_data: Optional[Sequence[Optional[WritableBuffer]]],
        *,
        recovered_parity: Optional[Sequence[Optional[WritableBuffer]]] = None,
        decode_all: bool = False,
        workspace: Optional[WritableBuffer] = None,
    ) -> None: ...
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
    ) -> ErrorReport: ...
    def update_parity(
        self,
        original_index: int,
        old_data: ReadableBuffer,
        new_data: ReadableBuffer,
        parity_shards: Sequence[WritableBuffer],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> None: ...
    def update_parity_delta(
        self,
        original_index: int,
        delta: ReadableBuffer,
        parity_shards: Sequence[WritableBuffer],
        *,
        workspace: Optional[WritableBuffer] = None,
    ) -> None: ...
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
    ) -> None: ...

def encode(
    data_shards: Sequence[ReadableBuffer],
    r: int,
    *,
    engine: Union[Engine, int, str] = Engine.AUTO,
    cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
    num_threads: int = 1,
) -> List[bytes]: ...
def decode(
    data_shards: Sequence[Optional[ReadableBuffer]],
    parity_shards: Sequence[Optional[ReadableBuffer]],
    *,
    engine: Union[Engine, int, str] = Engine.AUTO,
    cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
    num_threads: int = 1,
) -> List[bytes]: ...
def verify(
    data_shards: Sequence[ReadableBuffer],
    parity_shards: Sequence[ReadableBuffer],
    *,
    engine: Union[Engine, int, str] = Engine.AUTO,
    cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
    num_threads: int = 1,
) -> bool: ...
def locate(
    data_shards: Sequence[Optional[ReadableBuffer]],
    parity_shards: Sequence[Optional[ReadableBuffer]],
    *,
    max_locations: Optional[int] = None,
    engine: Union[Engine, int, str] = Engine.AUTO,
    cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
    num_threads: int = 1,
) -> ErrorReport: ...
def correct(
    data_shards: Sequence[Optional[ReadableBuffer]],
    parity_shards: Sequence[Optional[ReadableBuffer]],
    *,
    correct_parity: bool = False,
    max_locations: Optional[int] = None,
    engine: Union[Engine, int, str] = Engine.AUTO,
    cpu_isa: Union[CpuIsa, int, str] = CpuIsa.AUTO,
    num_threads: int = 1,
) -> Tuple[List[bytes], List[Optional[bytes]], ErrorReport]: ...
