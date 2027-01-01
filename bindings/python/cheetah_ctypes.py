"""Standalone, copying encode and erasure recovery via libcheetah."""
import ctypes as C
from ctypes.util import find_library
import os
import sys

P, U, S = C.c_void_p, C.c_uint32, C.c_size_t
_path = os.getenv("CHEETAH_LIB_PATH") or find_library("cheetah")
if not _path:
    _path = "cheetah.dll" if os.name == "nt" else "libcheetah.dylib" if sys.platform == "darwin" else "libcheetah.so"
_lib = C.CDLL(_path)


def _fn(name, result, *args):
    f = getattr(_lib, "cheetah_" + name)
    f.restype, f.argtypes = result, args
    return f


_create = _fn("plan_create", C.c_int, U, U, P, P)
_destroy = _fn("plan_destroy", None, P)
_scratch = _fn("plan_scratch_bytes", C.c_int, P, S, U, U, P)
_encode = _fn("plan_encode", C.c_int, P, S, P, P, P, S)
_recover = _fn("plan_recover", C.c_int, P, S, P, P, U, P, S)
_message = _fn("result_string", C.c_char_p, C.c_int)


def _check(status):
    if status:
        raise ValueError(_message(status).decode())


def _run(shards, k, recovering):
    if type(k) is not int or not 1 <= k <= len(shards) <= 16777216:
        raise ValueError("invalid shard counts")
    r = len(shards) - k
    views = [memoryview(x).cast("B") if x is not None else None for x in shards]
    size = next((len(x) for x in views if x is not None), 0)
    if not size or any(x is not None and len(x) != size for x in views):
        raise ValueError("expected equal nonempty shards")
    plan = P()
    _check(_create(k, r, None, C.byref(plan)))
    try:
        required = S()
        _check(_scratch(plan, size, 2 if recovering else 1, 0, C.byref(required)))
        scratch = C.create_string_buffer(required.value + 63)
        workspace = (C.addressof(scratch) + 63) & ~63
        buffers = [C.create_string_buffer(size) if x is None else C.create_string_buffer(bytes(x), size)
                   for x in views]
        ptrs = (P * len(buffers))(*(C.addressof(x) for x in buffers))
        if recovering:
            erased = (C.c_ubyte * len(views))(*(x is None for x in views))
            _check(_recover(plan, size, ptrs, erased, 1, workspace, required))
            return [x.raw for x in buffers]
        _check(_encode(plan, size, ptrs, C.byref(ptrs, k*C.sizeof(P)), workspace, required))
        return [x.raw for x in buffers[k:]]
    finally:
        _destroy(plan)


def encode(originals, recovery_count):
    """Return parity shards in wire order."""
    if type(recovery_count) is not int or not 0 <= recovery_count < 16777216:
        raise ValueError("invalid parity count")
    data = list(originals)
    if not data or len(data) + recovery_count > 16777216:
        raise ValueError("invalid shard counts")
    if any(x is None for x in data):
        raise ValueError("missing original")
    return _run(data + [None]*recovery_count, len(data), False)


def recover(shards, original_count):
    """Return all shards, replacing missing (None) entries."""
    return _run(list(shards), original_count, True)
