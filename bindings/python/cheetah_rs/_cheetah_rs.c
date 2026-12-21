/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Pure-C11 CPython C-API extension for Cheetah-RS (CHEETAH_2.0):
      - Zero external dependencies (Python.h + libcheetah.a only)
      - Compiled at strict baseline ISA (zero AVX/AVX2/AVX-512/SVE/SHA3 leakage)
      - Releases the GIL around every C codec, pool, and plan operation
      - Direct zero-copy PEP 3118 buffer pinning (1-byte shard alignment; 64-byte workspace alignment)
      - Zero duplicate Python-side qsort/malloc interval sorting (C-7: delegated to C cheetah_plan_*)
      - Unified C-5 preflight validation order across recover, verify, locate, correct, and update_parity
      - Reference-counted shared ThreadPool lifecycle preventing premature pool teardown UAF
*/

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cheetah.h"

#define CHEETAH_PY_STACK_MAX 64u

/* ============================================================================
   Module Exception Hierarchy (PEP 3121 Module-Owned State)
   ============================================================================ */

typedef struct {
    PyObject* exc_cheetah;
    PyObject* exc_need_more_data;
    PyObject* exc_uncorrectable;
    PyObject* exc_unsupported;
    PyObject* exc_invalid_arg;
} CheetahModState;

static struct PyModuleDef cheetah_module;

static CheetahModState* get_mod_state(void) {
    PyObject* mod = PyState_FindModule(&cheetah_module);
    if (mod == NULL) {
        return NULL;
    }
    return (CheetahModState*)PyModule_GetState(mod);
}

static PyObject* exc_type_for_result(CheetahResult rc) {
    CheetahModState* st = get_mod_state();
    if (st == NULL) {
        return PyExc_RuntimeError;
    }
    switch (rc) {
        case CHEETAH_NEED_MORE_DATA:
            return st->exc_need_more_data ? st->exc_need_more_data : PyExc_RuntimeError;
        case CHEETAH_UNCORRECTABLE:
            return st->exc_uncorrectable ? st->exc_uncorrectable : PyExc_RuntimeError;
        case CHEETAH_UNSUPPORTED:
        case CHEETAH_PLATFORM_UNSUPPORTED:
            return st->exc_unsupported ? st->exc_unsupported : PyExc_RuntimeError;
        case CHEETAH_INVALID_ARGUMENT:
        case CHEETAH_INVALID_COUNTS:
        case CHEETAH_INVALID_SIZE:
        case CHEETAH_BAD_ALIGNMENT:
        case CHEETAH_WORKSPACE_TOO_SMALL:
            return st->exc_invalid_arg ? st->exc_invalid_arg : PyExc_ValueError;
        case CHEETAH_OUT_OF_MEMORY:
            return PyExc_MemoryError;
        default:
            return st->exc_cheetah ? st->exc_cheetah : PyExc_RuntimeError;
    }
}

static void raise_cheetah_error(CheetahResult rc, const char* detail) {
    if (rc == CHEETAH_OUT_OF_MEMORY) {
        PyErr_NoMemory();
        return;
    }
    PyObject* exc_cls = exc_type_for_result(rc);
    const char* name = cheetah_result_string(rc);
    PyObject* msg = NULL;
    if (detail != NULL && detail[0] != '\0') {
        msg = PyUnicode_FromFormat("%s: %s", name, detail);
    } else {
        msg = PyUnicode_FromString(name);
    }
    if (msg == NULL) {
        return;
    }
    PyObject* err = PyObject_CallOneArg(exc_cls, msg);
    Py_DECREF(msg);
    if (err == NULL) {
        return;
    }
    PyObject* code_obj = PyLong_FromLong((long)rc);
    if (code_obj == NULL || PyObject_SetAttrString(err, "code", code_obj) < 0) {
        Py_XDECREF(code_obj);
        Py_DECREF(err);
        return;
    }
    Py_DECREF(code_obj);
    PyErr_SetObject(exc_cls, err);
    Py_DECREF(err);
}

/* ============================================================================
   Helpers: Strict Integer Parsing & Overflow-Safe Math
   ============================================================================ */

static int parse_u32_strict(PyObject* obj, uint32_t* out, uint32_t max_val,
                            CheetahResult err_code, const char* name) {
    if (PyBool_Check(obj)) {
        PyErr_Format(PyExc_TypeError, "%s must be an integer, not bool", name);
        return -1;
    }
    PyObject* idx = PyNumber_Index(obj);
    if (idx == NULL) {
        return -1;
    }
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(idx, &overflow);
    Py_DECREF(idx);
    if (v == -1 && PyErr_Occurred()) {
        return -1;
    }
    if (overflow != 0 || v < 0 || (unsigned long long)v > (unsigned long long)max_val) {
        char msg[128];
        snprintf(msg, sizeof(msg), "%s out of valid range [0, %u]", name, max_val);
        raise_cheetah_error(err_code, msg);
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int parse_shard_bytes_gran(PyObject* obj, size_t granularity, size_t* out) {
    if (PyBool_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "shard_bytes must be an integer, not bool");
        return -1;
    }
    PyObject* idx = PyNumber_Index(obj);
    if (idx == NULL) {
        return -1;
    }
    if (_PyLong_Sign(idx) <= 0) {
        Py_DECREF(idx);
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "shard_bytes must be > 0");
        return -1;
    }
    size_t v = PyLong_AsSize_t(idx);
    Py_DECREF(idx);
    if (v == (size_t)-1 && PyErr_Occurred()) {
        PyErr_Clear();
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "shard_bytes overflows size_t");
        return -1;
    }
    if (v == 0u || v > (SIZE_MAX / 4u)) {
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "shard_bytes out of valid range (0, SIZE_MAX/4]");
        return -1;
    }
    if (granularity > 1u && (v % granularity) != 0u) {
        char msg[160];
        snprintf(msg, sizeof(msg),
                 "shard_bytes (%zu) must be a multiple of plan granularity (%zu)",
                 v, granularity);
        raise_cheetah_error(CHEETAH_INVALID_SIZE, msg);
        return -1;
    }
    *out = v;
    return 0;
}

static int parse_max_locations_strict(PyObject* obj, uint32_t R, uint32_t* out_max_loc) {
    if (obj == NULL || obj == Py_None) {
        *out_max_loc = R;
        return 0;
    }
    if (PyBool_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "max_locations must be an integer or None, not bool");
        return -1;
    }
    PyObject* idx = PyNumber_Index(obj);
    if (idx == NULL) {
        return -1;
    }
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(idx, &overflow);
    Py_DECREF(idx);
    if (v == -1 && PyErr_Occurred()) {
        return -1;
    }
    if (overflow < 0 || v < -1) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "max_locations must be >= 0 (or None)");
        return -1;
    }
    if (v == -1) {
        *out_max_loc = R;
        return 0;
    }
    if (overflow > 0 || (unsigned long long)v > (unsigned long long)R) {
        *out_max_loc = R;
    } else {
        *out_max_loc = (uint32_t)v;
    }
    return 0;
}

static int is_aligned64(const void* ptr) {
    return (((uintptr_t)ptr) & (CHEETAH_ALIGNMENT - 1u)) == 0u;
}

/* ============================================================================
   WorkspaceHolder: Zero-Copy 64B-Aligned Caller Scratch or Owned C Fallback
   ============================================================================ */

typedef struct {
    Py_buffer view;
    int has_view;
    void* ptr;
    size_t size;
    int owned;
} WorkspaceHolder;

static void workspace_holder_init(WorkspaceHolder* ws) {
    memset(ws, 0, sizeof(*ws));
}

static void workspace_holder_release(WorkspaceHolder* ws) {
    if (ws->owned && ws->ptr != NULL) {
        cheetah_free_aligned(ws->ptr);
    }
    if (ws->has_view) {
        PyBuffer_Release(&ws->view);
    }
    memset(ws, 0, sizeof(*ws));
}

/* Step 1 preflight: if caller passed a non-None workspace, pin PyBUF_WRITABLE and verify 64B alignment
   BEFORE any early-exit checks (C-5), so invalid/misaligned/read-only workspaces never slip past! */
static int workspace_holder_pin_caller(PyObject* ws_obj, WorkspaceHolder* ws) {
    workspace_holder_init(ws);
    if (ws_obj == NULL || ws_obj == Py_None) {
        return 0;
    }
    if (PyObject_GetBuffer(ws_obj, &ws->view, PyBUF_WRITABLE) != 0) {
        return -1;
    }
    ws->has_view = 1;
    if (ws->view.len < 0) {
        workspace_holder_release(ws);
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid workspace buffer length");
        return -1;
    }
    const size_t ulen = (size_t)ws->view.len;
    if (ulen > 0u && !is_aligned64(ws->view.buf)) {
        workspace_holder_release(ws);
        raise_cheetah_error(CHEETAH_BAD_ALIGNMENT,
                            "workspace buffer must be 64-byte aligned (use cheetah_rs.AlignedBuffer)");
        return -1;
    }
    ws->ptr = (ulen > 0u) ? ws->view.buf : NULL;
    ws->size = ulen;
    ws->owned = 0;
    return 0;
}

static int workspace_holder_ensure_size(WorkspaceHolder* ws, size_t req_bytes) {
    if (ws->has_view) {
        if (ws->size < req_bytes) {
            char msg[160];
            snprintf(msg, sizeof(msg),
                     "workspace size (%zu) is smaller than required %zu bytes",
                     ws->size, req_bytes);
            raise_cheetah_error(CHEETAH_WORKSPACE_TOO_SMALL, msg);
            return -1;
        }
        return 0;
    }
    if (req_bytes == 0u) {
        ws->ptr = NULL;
        ws->size = 0u;
        return 0;
    }
    ws->ptr = cheetah_alloc_aligned(req_bytes);
    if (ws->ptr == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    ws->size = req_bytes;
    ws->owned = 1;
    return 0;
}

static PyObject* build_error_report_tuple(const uint32_t* indices,
                                          uint32_t max_loc,
                                          const CheetahErrorReport* rep) {
    const uint32_t emitted = (rep->num_errors < max_loc) ? rep->num_errors : max_loc;
    PyObject* idx_tuple = PyTuple_New((Py_ssize_t)emitted);
    if (idx_tuple == NULL) {
        return NULL;
    }
    for (uint32_t i = 0u; i < emitted; ++i) {
        PyObject* v = PyLong_FromUnsignedLong((unsigned long)indices[i]);
        if (v == NULL) {
            Py_DECREF(idx_tuple);
            return NULL;
        }
        PyTuple_SET_ITEM(idx_tuple, (Py_ssize_t)i, v);
    }
    PyObject* truncated = ((rep->flags_out & CHEETAH_REPORT_TRUNCATED) != 0u) ? Py_True : Py_False;
    return Py_BuildValue("(NKKO)",
                         idx_tuple,
                         (unsigned long long)rep->num_errors,
                         (unsigned long long)rep->num_erasures,
                         truncated);
}

/* ============================================================================
   Sequence Snapshot Helper (Immune to Reentrant __buffer__ List Mutation)
   ============================================================================ */

typedef struct {
    PyObject* stack_items[CHEETAH_PY_STACK_MAX];
    PyObject* heap_tuple;
    PyObject** items;
    uint32_t count;
    int use_stack;
} SeqSnapshot;

static void seq_snapshot_init(SeqSnapshot* snap) {
    memset(snap, 0, sizeof(*snap));
}

static void seq_snapshot_release(SeqSnapshot* snap) {
    if (snap->use_stack) {
        for (uint32_t i = 0u; i < snap->count; ++i) {
            Py_XDECREF(snap->stack_items[i]);
        }
    }
    Py_XDECREF(snap->heap_tuple);
    memset(snap, 0, sizeof(*snap));
}

static int seq_snapshot_acquire(PyObject* seq_obj, uint32_t expected_count,
                                int exact_count, uint32_t max_count,
                                CheetahResult count_err, const char* name,
                                SeqSnapshot* snap) {
    seq_snapshot_init(snap);
    if (PyBytes_Check(seq_obj) || PyByteArray_Check(seq_obj) || PyUnicode_Check(seq_obj)) {
        char msg[128];
        snprintf(msg, sizeof(msg), "%s must be a sequence of shard buffers, not a single bytes/str", name);
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, msg);
        return -1;
    }
    PyObject* fast = PySequence_Fast(seq_obj, "expected a sequence");
    if (fast == NULL) {
        return -1;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    if (n < 0 || (exact_count && (uint64_t)n != (uint64_t)expected_count) ||
        (!exact_count && (uint64_t)n > (uint64_t)max_count)) {
        Py_DECREF(fast);
        char msg[160];
        if (exact_count) {
            snprintf(msg, sizeof(msg), "%s length (%zd) does not match expected (%u)",
                     name, n, expected_count);
        } else {
            snprintf(msg, sizeof(msg), "%s length (%zd) exceeds maximum (%u)",
                     name, n, max_count);
        }
        raise_cheetah_error(count_err, msg);
        return -1;
    }
    const uint32_t cnt = (uint32_t)n;
    snap->count = cnt;
    if (cnt <= CHEETAH_PY_STACK_MAX) {
        PyObject** src = PySequence_Fast_ITEMS(fast);
        for (uint32_t i = 0u; i < cnt; ++i) {
            snap->stack_items[i] = src[i];
            Py_INCREF(snap->stack_items[i]);
        }
        Py_DECREF(fast);
        snap->use_stack = 1;
        snap->items = snap->stack_items;
        return 0;
    }
    if (PyTuple_CheckExact(fast)) {
        snap->heap_tuple = fast;
    } else {
        PyObject* tup = PySequence_Tuple(fast);
        Py_DECREF(fast);
        if (tup == NULL) {
            return -1;
        }
        snap->heap_tuple = tup;
    }
    snap->items = PySequence_Fast_ITEMS(snap->heap_tuple);
    return 0;
}

/* ============================================================================
   AlignedBuffer: 64-Byte Aligned Writable PEP 3118 Buffer Object
   ============================================================================ */

#if defined(_MSC_VER)
__declspec(align(64)) static uint8_t g_empty_aligned_dummy[64];
#else
static uint8_t g_empty_aligned_dummy[64] __attribute__((aligned(64)));
#endif

typedef struct {
    PyObject_HEAD
    uint8_t* ptr;
    Py_ssize_t size;
    Py_ssize_t exports;
} AlignedBufferObject;

static PyTypeObject AlignedBufferType;

static void AlignedBuffer_dealloc(AlignedBufferObject* self) {
    if (self->ptr != NULL && self->ptr != g_empty_aligned_dummy) {
        cheetah_free_aligned(self->ptr);
        self->ptr = NULL;
    }
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static int AlignedBuffer_init(AlignedBufferObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"size", "fill", NULL};
    PyObject* size_obj = NULL;
    PyObject* fill_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|$O", kwlist, &size_obj, &fill_obj)) {
        return -1;
    }
    if (self->exports > 0) {
        PyErr_SetString(PyExc_BufferError, "cannot re-initialize AlignedBuffer with active exports");
        return -1;
    }
    if (PyBool_Check(size_obj)) {
        PyErr_SetString(PyExc_TypeError, "size must be an integer, not bool");
        return -1;
    }
    PyObject* idx = PyNumber_Index(size_obj);
    if (idx == NULL) return -1;
    Py_ssize_t sz = PyLong_AsSsize_t(idx);
    Py_DECREF(idx);
    if (sz == -1 && PyErr_Occurred()) return -1;
    if (sz < 0) {
        PyErr_SetString(PyExc_ValueError, "AlignedBuffer size must be >= 0");
        return -1;
    }

    uint32_t fill_byte = 0u;
    if (fill_obj != NULL && fill_obj != Py_None) {
        if (PyBool_Check(fill_obj)) {
            PyErr_SetString(PyExc_TypeError, "fill must be an integer in [0, 255], not bool");
            return -1;
        }
        PyObject* fidx = PyNumber_Index(fill_obj);
        if (fidx == NULL) return -1;
        long fv = PyLong_AsLong(fidx);
        Py_DECREF(fidx);
        if (fv == -1 && PyErr_Occurred()) return -1;
        if (fv < 0 || fv > 255) {
            PyErr_SetString(PyExc_ValueError, "fill byte must be in [0, 255]");
            return -1;
        }
        fill_byte = (uint32_t)fv;
    }

    uint8_t* new_ptr = NULL;
    if (sz == 0) {
        new_ptr = g_empty_aligned_dummy;
    } else {
        Py_BEGIN_ALLOW_THREADS
        new_ptr = (uint8_t*)cheetah_alloc_aligned((size_t)sz);
        if (new_ptr != NULL) {
            memset(new_ptr, (int)fill_byte, (size_t)sz);
        }
        Py_END_ALLOW_THREADS
        if (new_ptr == NULL) {
            PyErr_NoMemory();
            return -1;
        }
    }

    if (self->ptr != NULL && self->ptr != g_empty_aligned_dummy) {
        cheetah_free_aligned(self->ptr);
    }
    self->ptr = new_ptr;
    self->size = sz;
    return 0;
}

static int AlignedBuffer_getbuffer(AlignedBufferObject* self, Py_buffer* view, int flags) {
    if (self->ptr == NULL) {
        PyErr_SetString(PyExc_BufferError, "AlignedBuffer is uninitialized");
        return -1;
    }
    int rc = PyBuffer_FillInfo(view, (PyObject*)self, self->ptr, self->size, 0, flags);
    if (rc == 0) {
        self->exports++;
    }
    return rc;
}

static void AlignedBuffer_releasebuffer(AlignedBufferObject* self, Py_buffer* view) {
    (void)view;
    if (self->exports > 0) {
        self->exports--;
    }
}

static Py_ssize_t AlignedBuffer_length(AlignedBufferObject* self) {
    return self->size;
}

static PyObject* AlignedBuffer_from_bytes(PyTypeObject* type, PyObject* arg) {
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) != 0) {
        return NULL;
    }
    const Py_ssize_t sz = view.len;
    AlignedBufferObject* obj = (AlignedBufferObject*)type->tp_alloc(type, 0);
    if (obj == NULL) {
        PyBuffer_Release(&view);
        return NULL;
    }
    if (sz == 0) {
        obj->ptr = g_empty_aligned_dummy;
        obj->size = 0;
    } else {
        uint8_t* p = NULL;
        Py_BEGIN_ALLOW_THREADS
        p = (uint8_t*)cheetah_alloc_aligned((size_t)sz);
        if (p != NULL && view.buf != NULL) {
            memcpy(p, view.buf, (size_t)sz);
        }
        Py_END_ALLOW_THREADS
        if (p == NULL) {
            PyBuffer_Release(&view);
            Py_DECREF(obj);
            return PyErr_NoMemory();
        }
        obj->ptr = p;
        obj->size = sz;
    }
    PyBuffer_Release(&view);
    return (PyObject*)obj;
}

static PyObject* AlignedBuffer_tobytes(AlignedBufferObject* self, PyObject* ignored) {
    (void)ignored;
    if (self->ptr == NULL || self->size == 0) {
        return PyBytes_FromStringAndSize("", 0);
    }
    return PyBytes_FromStringAndSize((const char*)self->ptr, self->size);
}

static PyObject* AlignedBuffer_fill(AlignedBufferObject* self, PyObject* arg) {
    if (PyBool_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "fill byte must be an integer in [0, 255], not bool");
        return NULL;
    }
    PyObject* idx = PyNumber_Index(arg);
    if (idx == NULL) return NULL;
    long fv = PyLong_AsLong(idx);
    Py_DECREF(idx);
    if (fv == -1 && PyErr_Occurred()) return NULL;
    if (fv < 0 || fv > 255) {
        PyErr_SetString(PyExc_ValueError, "fill byte must be in [0, 255]");
        return NULL;
    }
    if (self->ptr != NULL && self->size > 0) {
        Py_BEGIN_ALLOW_THREADS
        memset(self->ptr, (int)fv, (size_t)self->size);
        Py_END_ALLOW_THREADS
    }
    Py_RETURN_NONE;
}

static PyObject* AlignedBuffer_get_address(AlignedBufferObject* self, void* closure) {
    (void)closure;
    return PyLong_FromVoidPtr((void*)self->ptr);
}

static PyObject* AlignedBuffer_get_nbytes(AlignedBufferObject* self, void* closure) {
    (void)closure;
    return PyLong_FromSsize_t(self->size);
}

static PyObject* AlignedBuffer_get_is_aligned(AlignedBufferObject* self, void* closure) {
    (void)closure;
    if (self->ptr != NULL && is_aligned64(self->ptr)) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

static PyObject* AlignedBuffer_repr(AlignedBufferObject* self) {
    return PyUnicode_FromFormat("AlignedBuffer(size=%zd, aligned64=%s)",
                                self->size,
                                (self->ptr != NULL && is_aligned64(self->ptr)) ? "True" : "False");
}

static PyBufferProcs AlignedBuffer_as_buffer = {
    .bf_getbuffer = (getbufferproc)AlignedBuffer_getbuffer,
    .bf_releasebuffer = (releasebufferproc)AlignedBuffer_releasebuffer,
};

static PySequenceMethods AlignedBuffer_as_sequence = {
    .sq_length = (lenfunc)AlignedBuffer_length,
};

static PyMethodDef AlignedBuffer_methods[] = {
    {"from_bytes", (PyCFunction)(void (*)(void))AlignedBuffer_from_bytes, METH_O | METH_CLASS,
     "Allocate a 64-byte aligned copy of any 1D bytes-like buffer."},
    {"tobytes", (PyCFunction)(void (*)(void))AlignedBuffer_tobytes, METH_NOARGS,
     "Copy buffer contents into an immutable Python bytes object."},
    {"fill", (PyCFunction)(void (*)(void))AlignedBuffer_fill, METH_O,
     "Fill buffer in place with a single byte value in [0, 255]."},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef AlignedBuffer_getset[] = {
    {"address", (getter)AlignedBuffer_get_address, NULL, "Raw 64B-aligned memory address.", NULL},
    {"nbytes", (getter)AlignedBuffer_get_nbytes, NULL, "Buffer size in bytes.", NULL},
    {"is_aligned", (getter)AlignedBuffer_get_is_aligned, NULL, "True if 64-byte aligned.", NULL},
    {NULL, NULL, 0, NULL, NULL}
};

static PyTypeObject AlignedBufferType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cheetah_rs._cheetah_rs.AlignedBuffer",
    .tp_doc = "64-byte aligned writable PEP 3118 buffer allocated via cheetah_alloc_aligned.",
    .tp_basicsize = sizeof(AlignedBufferObject),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)AlignedBuffer_init,
    .tp_dealloc = (destructor)AlignedBuffer_dealloc,
    .tp_repr = (reprfunc)AlignedBuffer_repr,
    .tp_as_buffer = &AlignedBuffer_as_buffer,
    .tp_as_sequence = &AlignedBuffer_as_sequence,
    .tp_methods = AlignedBuffer_methods,
    .tp_getset = AlignedBuffer_getset,
};

/* ============================================================================
   _ThreadPool: Reference-Counted Shared CheetahThreadPool (C-30)
   ============================================================================ */

typedef struct {
    PyObject_HEAD
    CheetahThreadPool* pool;
    size_t active_plans;
    int closing;
} ThreadPoolObject;

static PyTypeObject ThreadPoolType;

static void thread_pool_maybe_destroy(ThreadPoolObject* self) {
    if (self->closing && self->active_plans == 0u && self->pool != NULL) {
        CheetahThreadPool* raw = self->pool;
        self->pool = NULL;
        Py_BEGIN_ALLOW_THREADS
        cheetah_thread_pool_destroy(raw);
        Py_END_ALLOW_THREADS
    }
}

static void ThreadPool_dealloc(ThreadPoolObject* self) {
    self->closing = 1;
    thread_pool_maybe_destroy(self);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static PyObject* ThreadPool_new(PyTypeObject* type, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"num_threads", "spin_hold_us", NULL};
    PyObject* nt_obj = NULL;
    PyObject* spin_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|O", kwlist, &nt_obj, &spin_obj)) {
        return NULL;
    }
    uint32_t nt = 0u;
    uint32_t spin = 0u;
    if (parse_u32_strict(nt_obj, &nt, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "num_threads") != 0) {
        return NULL;
    }
    if (spin_obj != NULL && spin_obj != Py_None) {
        if (parse_u32_strict(spin_obj, &spin, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "spin_hold_us") != 0) {
            return NULL;
        }
    }

    CheetahThreadPool* raw = NULL;
    CheetahResult rc = CHEETAH_INTERNAL_ERROR;
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_thread_pool_create(nt, spin, &raw);
    Py_END_ALLOW_THREADS
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_thread_pool_create failed");
        return NULL;
    }

    ThreadPoolObject* self = (ThreadPoolObject*)type->tp_alloc(type, 0);
    if (self == NULL) {
        cheetah_thread_pool_destroy(raw);
        return NULL;
    }
    self->pool = raw;
    self->active_plans = 0u;
    self->closing = 0;
    return (PyObject*)self;
}

static PyObject* ThreadPool_close(ThreadPoolObject* self, PyObject* ignored) {
    (void)ignored;
    self->closing = 1;
    thread_pool_maybe_destroy(self);
    Py_RETURN_NONE;
}

static PyObject* ThreadPool_get_num_threads(ThreadPoolObject* self, void* closure) {
    (void)closure;
    if (self->pool == NULL || self->closing) {
        return PyLong_FromUnsignedLong(0UL);
    }
    return PyLong_FromUnsignedLong((unsigned long)cheetah_thread_pool_num_threads(self->pool));
}

static PyObject* ThreadPool_get_closed(ThreadPoolObject* self, void* closure) {
    (void)closure;
    if (self->pool == NULL || self->closing) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

static PyMethodDef ThreadPool_methods[] = {
    {"close", (PyCFunction)(void (*)(void))ThreadPool_close, METH_NOARGS,
     "Close shared thread pool (defers C teardown until active Plans release their lease)."},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef ThreadPool_getset[] = {
    {"num_threads", (getter)ThreadPool_get_num_threads, NULL, "Worker thread count.", NULL},
    {"closed", (getter)ThreadPool_get_closed, NULL, "True once close() has been called.", NULL},
    {NULL, NULL, 0, NULL, NULL}
};

static PyTypeObject ThreadPoolType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cheetah_rs._cheetah_rs._ThreadPool",
    .tp_doc = "Shared topology-aware worker thread pool for Cheetah Plans.",
    .tp_basicsize = sizeof(ThreadPoolObject),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = ThreadPool_new,
    .tp_init = NULL,
    .tp_dealloc = (destructor)ThreadPool_dealloc,
    .tp_methods = ThreadPool_methods,
    .tp_getset = ThreadPool_getset,
};

/* ============================================================================
   _Plan: Immutable Lock-Free CheetahPlan Wrapper (CHEETAH_2.0)
   ============================================================================ */

typedef struct {
    PyObject_HEAD
    CheetahPlan* plan;
    ThreadPoolObject* pool_ref;
    uint32_t k;
    uint32_t r;
    size_t granularity;
} PlanObject;

static PyTypeObject PlanType;

static void plan_release_native(PlanObject* self) {
    if (self->plan != NULL) {
        CheetahPlan* p = self->plan;
        self->plan = NULL;
        Py_BEGIN_ALLOW_THREADS
        cheetah_plan_destroy(p);
        Py_END_ALLOW_THREADS
    }
    if (self->pool_ref != NULL) {
        ThreadPoolObject* tp = self->pool_ref;
        self->pool_ref = NULL;
        if (tp->active_plans > 0u) {
            tp->active_plans--;
        }
        thread_pool_maybe_destroy(tp);
        Py_DECREF(tp);
    }
}

static void Plan_dealloc(PlanObject* self) {
    plan_release_native(self);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static int ensure_plan_open(const PlanObject* self) {
    if (self->plan == NULL) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "Plan is closed");
        return -1;
    }
    return 0;
}

static PyObject* Plan_new(PyTypeObject* type, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {
        "k", "r", "engine", "cpu_isa", "num_threads",
        "spin_hold_us", "nt_policy", "hint_shard_bytes", "pool", NULL
    };
    PyObject* k_obj = NULL;
    PyObject* r_obj = NULL;
    PyObject* eng_obj = NULL;
    PyObject* isa_obj = NULL;
    PyObject* nt_obj = NULL;
    PyObject* spin_obj = NULL;
    PyObject* ntp_obj = NULL;
    PyObject* hint_obj = NULL;
    PyObject* pool_obj = Py_None;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OO|OOOOOOO", kwlist,
            &k_obj, &r_obj, &eng_obj, &isa_obj, &nt_obj,
            &spin_obj, &ntp_obj, &hint_obj, &pool_obj)) {
        return NULL;
    }

    uint32_t k_u32 = 0u, r_u32 = 0u;
    if (parse_u32_strict(k_obj, &k_u32, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "k") != 0) return NULL;
    if (parse_u32_strict(r_obj, &r_u32, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "r") != 0) return NULL;

    CheetahOptions opts = cheetah_options_default();
    if (eng_obj != NULL && eng_obj != Py_None) {
        uint32_t v = 0u;
        if (parse_u32_strict(eng_obj, &v, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "engine") != 0) return NULL;
        opts.engine = (CheetahEngine)v;
    }
    if (isa_obj != NULL && isa_obj != Py_None) {
        uint32_t v = 0u;
        if (parse_u32_strict(isa_obj, &v, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "cpu_isa") != 0) return NULL;
        opts.cpu_isa = (CheetahCpuIsa)v;
    }
    if (nt_obj != NULL && nt_obj != Py_None) {
        if (parse_u32_strict(nt_obj, &opts.num_threads, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "num_threads") != 0) {
            return NULL;
        }
    }
    if (spin_obj != NULL && spin_obj != Py_None) {
        if (parse_u32_strict(spin_obj, &opts.spin_hold_us, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "spin_hold_us") != 0) {
            return NULL;
        }
    }
    if (ntp_obj != NULL && ntp_obj != Py_None) {
        uint32_t v = 0u;
        if (parse_u32_strict(ntp_obj, &v, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "nt_policy") != 0) return NULL;
        opts.nt_policy = (CheetahNtPolicy)v;
    }
    if (hint_obj != NULL && hint_obj != Py_None) {
        if (parse_u32_strict(hint_obj, &opts.hint_shard_bytes, UINT32_MAX, CHEETAH_INVALID_SIZE, "hint_shard_bytes") != 0) {
            return NULL;
        }
    }

    ThreadPoolObject* tp = NULL;
    if (pool_obj != NULL && pool_obj != Py_None) {
        if (!PyObject_TypeCheck(pool_obj, &ThreadPoolType)) {
            PyErr_SetString(PyExc_TypeError, "pool must be a cheetah_rs.ThreadPool or None");
            return NULL;
        }
        tp = (ThreadPoolObject*)pool_obj;
        if (tp->pool == NULL || tp->closing) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "ThreadPool is closed");
            return NULL;
        }
        opts.pool = tp->pool;
    }

    CheetahPlan* raw_plan = NULL;
    CheetahResult rc = CHEETAH_INTERNAL_ERROR;
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_create(k_u32, r_u32, &opts, &raw_plan);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_create failed");
        return NULL;
    }

    PlanObject* self = (PlanObject*)type->tp_alloc(type, 0);
    if (self == NULL) {
        cheetah_plan_destroy(raw_plan);
        return NULL;
    }
    self->plan = raw_plan;
    self->k = k_u32;
    self->r = r_u32;
    const size_t gran = cheetah_plan_granularity(raw_plan);
    self->granularity = (gran > 0u) ? gran : 1u;
    if (tp != NULL) {
        Py_INCREF(tp);
        tp->active_plans++;
        self->pool_ref = tp;
    } else {
        self->pool_ref = NULL;
    }
    return (PyObject*)self;
}

static PyObject* Plan_close(PlanObject* self, PyObject* ignored) {
    (void)ignored;
    plan_release_native(self);
    Py_RETURN_NONE;
}

static PyObject* Plan_get_k(PlanObject* self, void* closure) {
    (void)closure;
    return PyLong_FromUnsignedLong((unsigned long)self->k);
}

static PyObject* Plan_get_r(PlanObject* self, void* closure) {
    (void)closure;
    return PyLong_FromUnsignedLong((unsigned long)self->r);
}

static PyObject* Plan_get_engine(PlanObject* self, void* closure) {
    (void)closure;
    if (ensure_plan_open(self) != 0) return NULL;
    return PyLong_FromUnsignedLong((unsigned long)cheetah_plan_engine(self->plan));
}

static PyObject* Plan_get_engine_detail(PlanObject* self, void* closure) {
    (void)closure;
    if (ensure_plan_open(self) != 0) return NULL;
    return PyUnicode_FromString(cheetah_plan_engine_detail(self->plan));
}

static PyObject* Plan_get_isa(PlanObject* self, void* closure) {
    (void)closure;
    if (ensure_plan_open(self) != 0) return NULL;
    return PyLong_FromUnsignedLong((unsigned long)cheetah_plan_isa(self->plan));
}

static PyObject* Plan_get_num_threads(PlanObject* self, void* closure) {
    (void)closure;
    if (ensure_plan_open(self) != 0) return NULL;
    return PyLong_FromUnsignedLong((unsigned long)cheetah_plan_num_threads(self->plan));
}

static PyObject* Plan_get_granularity(PlanObject* self, void* closure) {
    (void)closure;
    return PyLong_FromSize_t(self->granularity);
}

static PyObject* Plan_get_closed(PlanObject* self, void* closure) {
    (void)closure;
    if (self->plan == NULL) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

/* --- scratch_bytes(shard_bytes, op_mask=CHEETAH_OP_ALL, max_updates=0) --- */
static PyObject* Plan_scratch_bytes(PlanObject* self, PyObject* args, PyObject* kwds) {
    if (ensure_plan_open(self) != 0) return NULL;
    static char* kwlist[] = {"shard_bytes", "op_mask", "max_updates", NULL};
    PyObject* sb_obj = NULL;
    PyObject* op_obj = NULL;
    PyObject* mu_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|OO", kwlist, &sb_obj, &op_obj, &mu_obj)) {
        return NULL;
    }
    size_t sb = 0u;
    if (parse_shard_bytes_gran(sb_obj, self->granularity, &sb) != 0) return NULL;
    uint32_t op_mask = CHEETAH_OP_ALL;
    if (op_obj != NULL && op_obj != Py_None) {
        if (parse_u32_strict(op_obj, &op_mask, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "op_mask") != 0) {
            return NULL;
        }
    }
    uint32_t max_updates = 0u;
    if (mu_obj != NULL && mu_obj != Py_None) {
        if (parse_u32_strict(mu_obj, &max_updates, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "max_updates") != 0) {
            return NULL;
        }
    }
    size_t out_bytes = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(self->plan, sb, op_mask, max_updates, &out_bytes);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes failed");
        return NULL;
    }
    return PyLong_FromSize_t(out_bytes);
}

/* --- encode_into(data_shards, parity_out, workspace=None) --- */
static PyObject* Plan_encode_into(PlanObject* self, PyObject* args, PyObject* kwds) {
    if (ensure_plan_open(self) != 0) return NULL;
    static char* kwlist[] = {"data_shards", "parity_out", "workspace", NULL};
    PyObject* data_obj = NULL;
    PyObject* parity_obj = NULL;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|O", kwlist, &data_obj, &parity_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    SeqSnapshot data_snap, par_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&data_snap);
    seq_snapshot_init(&par_snap);
    workspace_holder_init(&ws);

    Py_buffer st_dviews[CHEETAH_PY_STACK_MAX];
    Py_buffer st_pviews[CHEETAH_PY_STACK_MAX];
    const void* st_dptrs[CHEETAH_PY_STACK_MAX];
    void* st_pptrs[CHEETAH_PY_STACK_MAX];

    Py_buffer* dviews = st_dviews;
    Py_buffer* pviews = st_pviews;
    const void** dptrs = st_dptrs;
    void** pptrs = st_pptrs;
    uint32_t n_dviews = 0u, n_pviews = 0u;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire(data_obj, K, 1, K, CHEETAH_INVALID_COUNTS, "data_shards", &data_snap) != 0) goto cleanup;
    if (seq_snapshot_acquire(parity_obj, R, 1, R, CHEETAH_INVALID_COUNTS, "parity_out", &par_snap) != 0) goto cleanup;

    if (K > CHEETAH_PY_STACK_MAX) {
        dviews = (Py_buffer*)calloc(K, sizeof(Py_buffer));
        dptrs = (const void**)calloc(K, sizeof(const void*));
        if (!dviews || !dptrs) { PyErr_NoMemory(); goto cleanup; }
    }
    if (R > CHEETAH_PY_STACK_MAX) {
        pviews = (Py_buffer*)calloc(R, sizeof(Py_buffer));
        pptrs = (void**)calloc(R, sizeof(void*));
        if (!pviews || !pptrs) { PyErr_NoMemory(); goto cleanup; }
    }

    size_t shard_bytes = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (data_snap.items[i] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "data_shards entries must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(data_snap.items[i], &dviews[i], PyBUF_SIMPLE) != 0) goto cleanup;
        n_dviews = i + 1u;
        const size_t ulen = (dviews[i].len > 0) ? (size_t)dviews[i].len : 0u;
        if (i == 0u) {
            if (ulen == 0u || ulen > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (ulen % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid data_shards[0] byte length");
                goto cleanup;
            }
            shard_bytes = ulen;
        } else if (ulen != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched data shard byte length");
            goto cleanup;
        }
        dptrs[i] = dviews[i].buf;
    }

    for (uint32_t j = 0u; j < R; ++j) {
        if (par_snap.items[j] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "parity_out entries must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(par_snap.items[j], &pviews[j], PyBUF_WRITABLE) != 0) goto cleanup;
        n_pviews = j + 1u;
        if ((size_t)pviews[j].len != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched parity_out shard byte length");
            goto cleanup;
        }
        pptrs[j] = pviews[j].buf;
    }

    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(self->plan, shard_bytes, CHEETAH_OP_ENCODE, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(ENCODE) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_encode(self->plan, shard_bytes, dptrs, (R > 0u) ? pptrs : NULL, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_encode failed");
        goto cleanup;
    }
    Py_INCREF(Py_None);
    ret = Py_None;

cleanup:
    for (uint32_t j = n_pviews; j-- > 0u; ) PyBuffer_Release(&pviews[j]);
    for (uint32_t i = n_dviews; i-- > 0u; ) PyBuffer_Release(&dviews[i]);
    if (dviews != st_dviews) free(dviews);
    if (dptrs != st_dptrs) free((void*)dptrs);
    if (pviews != st_pviews) free(pviews);
    if (pptrs != st_pptrs) free(pptrs);
    workspace_holder_release(&ws);
    seq_snapshot_release(&par_snap);
    seq_snapshot_release(&data_snap);
    return ret;
}

/* --- encode_bytes(data_shards, workspace=None) -> list[bytes] --- */
static PyObject* Plan_encode_bytes(PlanObject* self, PyObject* args, PyObject* kwds) {
    if (ensure_plan_open(self) != 0) return NULL;
    static char* kwlist[] = {"data_shards", "workspace", NULL};
    PyObject* data_obj = NULL;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|O", kwlist, &data_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    SeqSnapshot data_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&data_snap);
    workspace_holder_init(&ws);

    Py_buffer st_dviews[CHEETAH_PY_STACK_MAX];
    const void* st_dptrs[CHEETAH_PY_STACK_MAX];
    void* st_pptrs[CHEETAH_PY_STACK_MAX];

    Py_buffer* dviews = st_dviews;
    const void** dptrs = st_dptrs;
    void** pptrs = st_pptrs;
    uint32_t n_dviews = 0u;
    PyObject* out_list = NULL;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire(data_obj, K, 1, K, CHEETAH_INVALID_COUNTS, "data_shards", &data_snap) != 0) goto cleanup;

    if (K > CHEETAH_PY_STACK_MAX) {
        dviews = (Py_buffer*)calloc(K, sizeof(Py_buffer));
        dptrs = (const void**)calloc(K, sizeof(const void*));
        if (!dviews || !dptrs) { PyErr_NoMemory(); goto cleanup; }
    }
    if (R > CHEETAH_PY_STACK_MAX) {
        pptrs = (void**)calloc(R, sizeof(void*));
        if (!pptrs) { PyErr_NoMemory(); goto cleanup; }
    }

    size_t shard_bytes = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (data_snap.items[i] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "data_shards entries must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(data_snap.items[i], &dviews[i], PyBUF_SIMPLE) != 0) goto cleanup;
        n_dviews = i + 1u;
        const size_t ulen = (dviews[i].len > 0) ? (size_t)dviews[i].len : 0u;
        if (i == 0u) {
            if (ulen == 0u || ulen > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (ulen % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid data_shards[0] byte length");
                goto cleanup;
            }
            shard_bytes = ulen;
        } else if (ulen != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched data shard byte length");
            goto cleanup;
        }
        dptrs[i] = dviews[i].buf;
    }

    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(self->plan, shard_bytes, CHEETAH_OP_ENCODE, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(ENCODE) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    out_list = PyList_New((Py_ssize_t)R);
    if (out_list == NULL) goto cleanup;
    for (uint32_t j = 0u; j < R; ++j) {
        PyObject* b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)shard_bytes);
        if (b == NULL) goto cleanup;
        PyList_SET_ITEM(out_list, (Py_ssize_t)j, b);
        pptrs[j] = (void*)PyBytes_AS_STRING(b);
    }

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_encode(self->plan, shard_bytes, dptrs, (R > 0u) ? pptrs : NULL, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_encode failed");
        goto cleanup;
    }
    ret = out_list;
    out_list = NULL;

cleanup:
    Py_XDECREF(out_list);
    for (uint32_t i = n_dviews; i-- > 0u; ) PyBuffer_Release(&dviews[i]);
    if (dviews != st_dviews) free(dviews);
    if (dptrs != st_dptrs) free((void*)dptrs);
    if (pptrs != st_pptrs) free(pptrs);
    workspace_holder_release(&ws);
    seq_snapshot_release(&data_snap);
    return ret;
}

/* --- verify(data_shards, parity_shards, workspace=None) -> bool (C-33) --- */
static PyObject* Plan_verify(PlanObject* self, PyObject* args, PyObject* kwds) {
    if (ensure_plan_open(self) != 0) return NULL;
    static char* kwlist[] = {"data_shards", "parity_shards", "workspace", NULL};
    PyObject* data_obj = NULL;
    PyObject* parity_obj = NULL;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|O", kwlist, &data_obj, &parity_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    SeqSnapshot data_snap, par_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&data_snap);
    seq_snapshot_init(&par_snap);
    workspace_holder_init(&ws);

    Py_buffer st_dviews[CHEETAH_PY_STACK_MAX];
    Py_buffer st_pviews[CHEETAH_PY_STACK_MAX];
    const void* st_dptrs[CHEETAH_PY_STACK_MAX];
    const void* st_pptrs[CHEETAH_PY_STACK_MAX];

    Py_buffer* dviews = st_dviews;
    Py_buffer* pviews = st_pviews;
    const void** dptrs = st_dptrs;
    const void** pptrs = st_pptrs;
    uint32_t n_dviews = 0u, n_pviews = 0u;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire(data_obj, K, 1, K, CHEETAH_INVALID_COUNTS, "data_shards", &data_snap) != 0) goto cleanup;
    if (seq_snapshot_acquire(parity_obj, R, 1, R, CHEETAH_INVALID_COUNTS, "parity_shards", &par_snap) != 0) goto cleanup;

    if (K > CHEETAH_PY_STACK_MAX) {
        dviews = (Py_buffer*)calloc(K, sizeof(Py_buffer));
        dptrs = (const void**)calloc(K, sizeof(const void*));
        if (!dviews || !dptrs) { PyErr_NoMemory(); goto cleanup; }
    }
    if (R > CHEETAH_PY_STACK_MAX) {
        pviews = (Py_buffer*)calloc(R, sizeof(Py_buffer));
        pptrs = (const void**)calloc(R, sizeof(const void*));
        if (!pviews || !pptrs) { PyErr_NoMemory(); goto cleanup; }
    }

    size_t shard_bytes = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (data_snap.items[i] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "data_shards entries must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(data_snap.items[i], &dviews[i], PyBUF_SIMPLE) != 0) goto cleanup;
        n_dviews = i + 1u;
        const size_t ulen = (dviews[i].len > 0) ? (size_t)dviews[i].len : 0u;
        if (i == 0u) {
            if (ulen == 0u || ulen > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (ulen % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid data_shards[0] byte length");
                goto cleanup;
            }
            shard_bytes = ulen;
        } else if (ulen != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched data shard byte length");
            goto cleanup;
        }
        dptrs[i] = dviews[i].buf;
    }

    if (R == 0u) {
        raise_cheetah_error(CHEETAH_UNSUPPORTED, "verify is unsupported when r == 0");
        goto cleanup;
    }

    for (uint32_t j = 0u; j < R; ++j) {
        if (par_snap.items[j] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "parity_shards entries must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(par_snap.items[j], &pviews[j], PyBUF_SIMPLE) != 0) goto cleanup;
        n_pviews = j + 1u;
        if ((size_t)pviews[j].len != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched parity shard byte length");
            goto cleanup;
        }
        pptrs[j] = pviews[j].buf;
    }

    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(self->plan, shard_bytes, CHEETAH_OP_VERIFY, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(VERIFY) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    uint8_t valid = 0u;
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_verify(self->plan, shard_bytes, dptrs, pptrs, &valid, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_verify failed");
        goto cleanup;
    }
    ret = (valid != 0u) ? Py_True : Py_False;
    Py_INCREF(ret);

cleanup:
    for (uint32_t j = n_pviews; j-- > 0u; ) PyBuffer_Release(&pviews[j]);
    for (uint32_t i = n_dviews; i-- > 0u; ) PyBuffer_Release(&dviews[i]);
    if (dviews != st_dviews) free(dviews);
    if (dptrs != st_dptrs) free((void*)dptrs);
    if (pviews != st_pviews) free(pviews);
    if (pptrs != st_pptrs) free((void*)pptrs);
    workspace_holder_release(&ws);
    seq_snapshot_release(&par_snap);
    seq_snapshot_release(&data_snap);
    return ret;
}

/* Helper to parse erased mask (or infer from shards[i] is None when erased_obj is None). */
static int parse_erased_mask(PyObject* erased_obj, const SeqSnapshot* shards_snap,
                             uint32_t N, uint8_t* erased_out, uint32_t* out_missing) {
    uint32_t missing = 0u;
    if (erased_obj == NULL || erased_obj == Py_None) {
        for (uint32_t i = 0u; i < N; ++i) {
            const uint8_t is_er = (shards_snap->items[i] == Py_None) ? 1u : 0u;
            erased_out[i] = is_er;
            missing += is_er;
        }
        *out_missing = missing;
        return 0;
    }
    SeqSnapshot er_snap;
    if (seq_snapshot_acquire(erased_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "erased", &er_snap) != 0) {
        return -1;
    }
    for (uint32_t i = 0u; i < N; ++i) {
        int truth = PyObject_IsTrue(er_snap.items[i]);
        if (truth < 0) {
            seq_snapshot_release(&er_snap);
            return -1;
        }
        const uint8_t is_er = (truth != 0) ? 1u : 0u;
        erased_out[i] = is_er;
        missing += is_er;
    }
    seq_snapshot_release(&er_snap);
    *out_missing = missing;
    return 0;
}

/* --- recover_into(shards, erased, flags=0, shard_bytes=None, workspace=None) (C-5, C-29, C-31) --- */
static PyObject* Plan_recover_into(PlanObject* self, PyObject* args, PyObject* kwds) {
    if (ensure_plan_open(self) != 0) return NULL;
    static char* kwlist[] = {"shards", "erased", "flags", "shard_bytes", "workspace", NULL};
    PyObject* shards_obj = NULL;
    PyObject* erased_obj = NULL;
    PyObject* flags_obj = NULL;
    PyObject* sb_obj = Py_None;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|OOO", kwlist,
                                     &shards_obj, &erased_obj, &flags_obj, &sb_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const uint32_t N = K + R;
    uint32_t flags = CHEETAH_RECOVER_DATA_ONLY;
    if (flags_obj != NULL && flags_obj != Py_None) {
        if (parse_u32_strict(flags_obj, &flags, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "flags") != 0) {
            return NULL;
        }
    }
    if ((flags & ~(CHEETAH_RECOVER_ALL | CHEETAH_FLAG_PREVALIDATED)) != 0u) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "invalid recover flags");
        return NULL;
    }

    size_t explicit_sb = 0u;
    int has_explicit_sb = 0;
    if (sb_obj != NULL && sb_obj != Py_None) {
        if (parse_shard_bytes_gran(sb_obj, self->granularity, &explicit_sb) != 0) return NULL;
        has_explicit_sb = 1;
    }

    SeqSnapshot sh_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&sh_snap);
    workspace_holder_init(&ws);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_has_view[CHEETAH_PY_STACK_MAX];
    uint8_t st_erased[CHEETAH_PY_STACK_MAX];
    void* st_ptrs[CHEETAH_PY_STACK_MAX];

    Py_buffer* views = st_views;
    uint8_t* has_view = st_has_view;
    uint8_t* erased = st_erased;
    void** ptrs = st_ptrs;
    PyObject* ret = NULL;

    if (N <= CHEETAH_PY_STACK_MAX) {
        memset(st_has_view, 0, sizeof(st_has_view));
    } else {
        views = (Py_buffer*)calloc(N, sizeof(Py_buffer));
        has_view = (uint8_t*)calloc(N, 1u);
        erased = (uint8_t*)calloc(N, 1u);
        ptrs = (void**)calloc(N, sizeof(void*));
        if (!views || !has_view || !erased || !ptrs) { PyErr_NoMemory(); goto cleanup; }
    }

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &sh_snap) != 0) goto cleanup;
    uint32_t missing = 0u;
    if (parse_erased_mask(erased_obj, &sh_snap, N, erased, &missing) != 0) goto cleanup;

    /* Unified C-5 preflight order:
       (1) Validate present non-erased shards (read-only PyBUF_SIMPLE). */
    size_t shard_bytes = has_explicit_sb ? explicit_sb : 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        if (erased[i]) continue;
        if (sh_snap.items[i] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "non-erased shard slot must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(sh_snap.items[i], &views[i], PyBUF_SIMPLE) != 0) goto cleanup;
        has_view[i] = 1u;
        const size_t ulen = (views[i].len > 0) ? (size_t)views[i].len : 0u;
        if (shard_bytes == 0u) {
            if (ulen == 0u || ulen > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (ulen % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid present shard byte length");
                goto cleanup;
            }
            shard_bytes = ulen;
        } else if (ulen != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched present shard byte length");
            goto cleanup;
        }
        ptrs[i] = views[i].buf;
    }

    /* (2) Check missing > R BEFORE staging destinations (covers R == 0 & all-erased NeedMoreData). */
    if (missing > R || shard_bytes == 0u) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "erased shard count exceeds recovery_count");
        goto cleanup;
    }

    /* (3) Stage writable destination shards for requested erased slots. */
    const int rec_all = ((flags & CHEETAH_RECOVER_ALL) != 0u);
    for (uint32_t i = 0u; i < N; ++i) {
        if (!erased[i]) continue;
        if (i < K || rec_all) {
            if (sh_snap.items[i] == Py_None) {
                raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "erased output shard slot must be a writable buffer");
                goto cleanup;
            }
            if (PyObject_GetBuffer(sh_snap.items[i], &views[i], PyBUF_WRITABLE) != 0) goto cleanup;
            has_view[i] = 1u;
            if ((size_t)views[i].len != shard_bytes) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched erased destination shard byte length");
                goto cleanup;
            }
            ptrs[i] = views[i].buf;
        } else {
            ptrs[i] = NULL;
        }
    }

    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(self->plan, shard_bytes, CHEETAH_OP_RECOVER, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(RECOVER) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_recover(self->plan, shard_bytes, ptrs, erased, flags, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_recover failed");
        goto cleanup;
    }
    Py_INCREF(Py_None);
    ret = Py_None;

cleanup:
    if (has_view != NULL && views != NULL) {
        for (uint32_t i = N; i-- > 0u; ) {
            if (has_view[i]) PyBuffer_Release(&views[i]);
        }
    }
    if (views != st_views) free(views);
    if (has_view != st_has_view) free(has_view);
    if (erased != st_erased) free(erased);
    if (ptrs != st_ptrs) free(ptrs);
    workspace_holder_release(&ws);
    seq_snapshot_release(&sh_snap);
    return ret;
}

/* --- recover_bytes(shards, erased=None, recover_all=False, workspace=None) -> list[bytes] --- */
static PyObject* Plan_recover_bytes(PlanObject* self, PyObject* args, PyObject* kwds) {
    if (ensure_plan_open(self) != 0) return NULL;
    static char* kwlist[] = {"shards", "erased", "recover_all", "workspace", NULL};
    PyObject* shards_obj = NULL;
    PyObject* erased_obj = Py_None;
    int recover_all = 0;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|OpO", kwlist,
                                     &shards_obj, &erased_obj, &recover_all, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const uint32_t N = K + R;
    const uint32_t out_cnt = recover_all ? N : K;

    SeqSnapshot sh_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&sh_snap);
    workspace_holder_init(&ws);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_has_view[CHEETAH_PY_STACK_MAX];
    uint8_t st_erased[CHEETAH_PY_STACK_MAX];
    void* st_ptrs[CHEETAH_PY_STACK_MAX];

    Py_buffer* views = st_views;
    uint8_t* has_view = st_has_view;
    uint8_t* erased = st_erased;
    void** ptrs = st_ptrs;
    PyObject* out_list = NULL;
    PyObject* ret = NULL;

    if (N <= CHEETAH_PY_STACK_MAX) {
        memset(st_has_view, 0, sizeof(st_has_view));
    } else {
        views = (Py_buffer*)calloc(N, sizeof(Py_buffer));
        has_view = (uint8_t*)calloc(N, 1u);
        erased = (uint8_t*)calloc(N, 1u);
        ptrs = (void**)calloc(N, sizeof(void*));
        if (!views || !has_view || !erased || !ptrs) { PyErr_NoMemory(); goto cleanup; }
    }

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &sh_snap) != 0) goto cleanup;
    uint32_t missing = 0u;
    if (parse_erased_mask(erased_obj, &sh_snap, N, erased, &missing) != 0) goto cleanup;

    size_t shard_bytes = 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        if (erased[i]) {
            ptrs[i] = NULL;
            continue;
        }
        if (sh_snap.items[i] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "non-erased shard slot must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(sh_snap.items[i], &views[i], PyBUF_SIMPLE) != 0) goto cleanup;
        has_view[i] = 1u;
        const size_t ulen = (views[i].len > 0) ? (size_t)views[i].len : 0u;
        if (shard_bytes == 0u) {
            if (ulen == 0u || ulen > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (ulen % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid present shard byte length");
                goto cleanup;
            }
            shard_bytes = ulen;
        } else if (ulen != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched present shard byte length");
            goto cleanup;
        }
        ptrs[i] = views[i].buf;
    }

    if (missing > R || shard_bytes == 0u) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "erased shard count exceeds recovery_count");
        goto cleanup;
    }

    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(self->plan, shard_bytes, CHEETAH_OP_RECOVER, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(RECOVER) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    out_list = PyList_New((Py_ssize_t)out_cnt);
    if (out_list == NULL) goto cleanup;
    for (uint32_t i = 0u; i < out_cnt; ++i) {
        PyObject* b = NULL;
        if (erased[i]) {
            b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)shard_bytes);
            if (b == NULL) goto cleanup;
            ptrs[i] = (void*)PyBytes_AS_STRING(b);
        } else {
            b = PyBytes_FromStringAndSize((const char*)views[i].buf, (Py_ssize_t)shard_bytes);
            if (b == NULL) goto cleanup;
        }
        PyList_SET_ITEM(out_list, (Py_ssize_t)i, b);
    }

    const uint32_t flags = recover_all ? CHEETAH_RECOVER_ALL : CHEETAH_RECOVER_DATA_ONLY;
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_recover(self->plan, shard_bytes, ptrs, erased, flags, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_recover failed");
        goto cleanup;
    }
    ret = out_list;
    out_list = NULL;

cleanup:
    Py_XDECREF(out_list);
    if (has_view != NULL && views != NULL) {
        for (uint32_t i = N; i-- > 0u; ) {
            if (has_view[i]) PyBuffer_Release(&views[i]);
        }
    }
    if (views != st_views) free(views);
    if (has_view != st_has_view) free(has_view);
    if (erased != st_erased) free(erased);
    if (ptrs != st_ptrs) free(ptrs);
    workspace_holder_release(&ws);
    seq_snapshot_release(&sh_snap);
    return ret;
}

/* --- locate(shards, erased=None, max_locations=None, workspace=None) (C-5, C-29) --- */
static PyObject* Plan_locate(PlanObject* self, PyObject* args, PyObject* kwds) {
    if (ensure_plan_open(self) != 0) return NULL;
    static char* kwlist[] = {"shards", "erased", "max_locations", "workspace", NULL};
    PyObject* shards_obj = NULL;
    PyObject* erased_obj = Py_None;
    PyObject* ml_obj = Py_None;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|OOO", kwlist,
                                     &shards_obj, &erased_obj, &ml_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const uint32_t N = K + R;
    uint32_t max_loc = 0u;
    if (parse_max_locations_strict(ml_obj, R, &max_loc) != 0) return NULL;

    SeqSnapshot sh_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&sh_snap);
    workspace_holder_init(&ws);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_has_view[CHEETAH_PY_STACK_MAX];
    uint8_t st_erased[CHEETAH_PY_STACK_MAX];
    const void* st_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_idx[CHEETAH_PY_STACK_MAX];

    Py_buffer* views = st_views;
    uint8_t* has_view = st_has_view;
    uint8_t* erased = st_erased;
    const void** ptrs = st_ptrs;
    uint32_t* err_idx = st_idx;
    PyObject* ret = NULL;

    if (N <= CHEETAH_PY_STACK_MAX) {
        memset(st_has_view, 0, sizeof(st_has_view));
    } else {
        views = (Py_buffer*)calloc(N, sizeof(Py_buffer));
        has_view = (uint8_t*)calloc(N, 1u);
        erased = (uint8_t*)calloc(N, 1u);
        ptrs = (const void**)calloc(N, sizeof(const void*));
        if (!views || !has_view || !erased || !ptrs) { PyErr_NoMemory(); goto cleanup; }
    }
    if (max_loc > CHEETAH_PY_STACK_MAX) {
        err_idx = (uint32_t*)calloc(max_loc, sizeof(uint32_t));
        if (!err_idx) { PyErr_NoMemory(); goto cleanup; }
    }

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &sh_snap) != 0) goto cleanup;
    uint32_t missing = 0u;
    if (parse_erased_mask(erased_obj, &sh_snap, N, erased, &missing) != 0) goto cleanup;

    /* Unified C-5 preflight order:
       (1) Validate present shards, (2) missing > R -> NeedMoreData, (3) R == 0 -> Unsupported. */
    size_t shard_bytes = 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        if (erased[i]) {
            ptrs[i] = NULL;
            continue;
        }
        if (sh_snap.items[i] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "non-erased shard slot must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(sh_snap.items[i], &views[i], PyBUF_SIMPLE) != 0) goto cleanup;
        has_view[i] = 1u;
        const size_t ulen = (views[i].len > 0) ? (size_t)views[i].len : 0u;
        if (shard_bytes == 0u) {
            if (ulen == 0u || ulen > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (ulen % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid present shard byte length");
                goto cleanup;
            }
            shard_bytes = ulen;
        } else if (ulen != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched present shard byte length");
            goto cleanup;
        }
        ptrs[i] = views[i].buf;
    }

    if (missing > R || shard_bytes == 0u) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "erased shard count exceeds recovery_count");
        goto cleanup;
    }
    if (R == 0u) {
        raise_cheetah_error(CHEETAH_UNSUPPORTED, "locate is unsupported when r == 0");
        goto cleanup;
    }

    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(self->plan, shard_bytes, CHEETAH_OP_LOCATE, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(LOCATE) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    CheetahErrorReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.error_indices = (max_loc > 0u) ? err_idx : NULL;
    rep.max_locations = max_loc;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_locate(self->plan, shard_bytes, ptrs, erased, &rep, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_locate failed");
        goto cleanup;
    }
    ret = build_error_report_tuple(err_idx, max_loc, &rep);

cleanup:
    if (has_view != NULL && views != NULL) {
        for (uint32_t i = N; i-- > 0u; ) {
            if (has_view[i]) PyBuffer_Release(&views[i]);
        }
    }
    if (views != st_views) free(views);
    if (has_view != st_has_view) free(has_view);
    if (erased != st_erased) free(erased);
    if (ptrs != st_ptrs) free((void*)ptrs);
    if (err_idx != st_idx) free(err_idx);
    workspace_holder_release(&ws);
    seq_snapshot_release(&sh_snap);
    return ret;
}

/* --- correct_into(shards, erased=None, flags=0, max_locations=None, shard_bytes=None, workspace=None) --- */
static PyObject* Plan_correct_into(PlanObject* self, PyObject* args, PyObject* kwds) {
    if (ensure_plan_open(self) != 0) return NULL;
    static char* kwlist[] = {
        "shards", "erased", "flags", "max_locations", "shard_bytes", "workspace", NULL
    };
    PyObject* shards_obj = NULL;
    PyObject* erased_obj = Py_None;
    PyObject* flags_obj = NULL;
    PyObject* ml_obj = Py_None;
    PyObject* sb_obj = Py_None;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|OOOOO", kwlist,
                                     &shards_obj, &erased_obj, &flags_obj, &ml_obj, &sb_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const uint32_t N = K + R;
    uint32_t flags = CHEETAH_CORRECT_DATA_ONLY;
    if (flags_obj != NULL && flags_obj != Py_None) {
        if (parse_u32_strict(flags_obj, &flags, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "flags") != 0) {
            return NULL;
        }
    }
    const uint32_t valid_mask = CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS | CHEETAH_FLAG_PREVALIDATED;
    if ((flags & ~valid_mask) != 0u) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "invalid correct flags");
        return NULL;
    }

    uint32_t max_loc = 0u;
    if (parse_max_locations_strict(ml_obj, R, &max_loc) != 0) return NULL;

    size_t explicit_sb = 0u;
    int has_explicit_sb = 0;
    if (sb_obj != NULL && sb_obj != Py_None) {
        if (parse_shard_bytes_gran(sb_obj, self->granularity, &explicit_sb) != 0) return NULL;
        has_explicit_sb = 1;
    }

    SeqSnapshot sh_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&sh_snap);
    workspace_holder_init(&ws);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_has_view[CHEETAH_PY_STACK_MAX];
    uint8_t st_erased[CHEETAH_PY_STACK_MAX];
    void* st_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_idx[CHEETAH_PY_STACK_MAX];

    Py_buffer* views = st_views;
    uint8_t* has_view = st_has_view;
    uint8_t* erased = st_erased;
    void** ptrs = st_ptrs;
    uint32_t* err_idx = st_idx;
    PyObject* ret = NULL;

    if (N <= CHEETAH_PY_STACK_MAX) {
        memset(st_has_view, 0, sizeof(st_has_view));
    } else {
        views = (Py_buffer*)calloc(N, sizeof(Py_buffer));
        has_view = (uint8_t*)calloc(N, 1u);
        erased = (uint8_t*)calloc(N, 1u);
        ptrs = (void**)calloc(N, sizeof(void*));
        if (!views || !has_view || !erased || !ptrs) { PyErr_NoMemory(); goto cleanup; }
    }
    if (max_loc > CHEETAH_PY_STACK_MAX) {
        err_idx = (uint32_t*)calloc(max_loc, sizeof(uint32_t));
        if (!err_idx) { PyErr_NoMemory(); goto cleanup; }
    }

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &sh_snap) != 0) goto cleanup;
    uint32_t missing = 0u;
    if (parse_erased_mask(erased_obj, &sh_snap, N, erased, &missing) != 0) goto cleanup;

    const int corr_all = ((flags & CHEETAH_CORRECT_ALL) != 0u);
    /* Unified C-5 preflight order:
       (1) Validate present shards (surviving data [0..K) and, under CORRECT_ALL, surviving parity [K..N)
           require PyBUF_WRITABLE for in-place repair; surviving parity under DATA_ONLY only needs PyBUF_SIMPLE). */
    size_t shard_bytes = has_explicit_sb ? explicit_sb : 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        if (erased[i]) {
            ptrs[i] = NULL;
            continue;
        }
        if (sh_snap.items[i] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "non-erased shard slot must not be None");
            goto cleanup;
        }
        const int buf_flags = (i < K || corr_all) ? PyBUF_WRITABLE : PyBUF_SIMPLE;
        if (PyObject_GetBuffer(sh_snap.items[i], &views[i], buf_flags) != 0) goto cleanup;
        has_view[i] = 1u;
        const size_t ulen = (views[i].len > 0) ? (size_t)views[i].len : 0u;
        if (shard_bytes == 0u) {
            if (ulen == 0u || ulen > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (ulen % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid present shard byte length");
                goto cleanup;
            }
            shard_bytes = ulen;
        } else if (ulen != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched present shard byte length");
            goto cleanup;
        }
        ptrs[i] = views[i].buf;
    }

    /* (2) Check missing > R -> NeedMoreData BEFORE R == 0 -> Unsupported and BEFORE erased destinations. */
    if (missing > R || shard_bytes == 0u) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "erased shard count exceeds recovery_count");
        goto cleanup;
    }
    /* (3) Check R == 0 -> Unsupported on intact stripes. */
    if (R == 0u) {
        raise_cheetah_error(CHEETAH_UNSUPPORTED, "correct is unsupported when r == 0");
        goto cleanup;
    }

    /* (4) Stage writable destinations for requested erased slots. */
    for (uint32_t i = 0u; i < N; ++i) {
        if (!erased[i]) continue;
        if (i < K || corr_all) {
            if (sh_snap.items[i] == Py_None) {
                raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "erased output shard slot must be a writable buffer");
                goto cleanup;
            }
            if (PyObject_GetBuffer(sh_snap.items[i], &views[i], PyBUF_WRITABLE) != 0) goto cleanup;
            has_view[i] = 1u;
            if ((size_t)views[i].len != shard_bytes) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched erased destination shard byte length");
                goto cleanup;
            }
            ptrs[i] = views[i].buf;
        } else {
            ptrs[i] = NULL;
        }
    }

    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(self->plan, shard_bytes, CHEETAH_OP_CORRECT, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(CORRECT) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    CheetahErrorReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.error_indices = (max_loc > 0u) ? err_idx : NULL;
    rep.max_locations = max_loc;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_correct(self->plan, shard_bytes, ptrs, erased, flags, &rep, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_correct failed");
        goto cleanup;
    }
    ret = build_error_report_tuple(err_idx, max_loc, &rep);

cleanup:
    if (has_view != NULL && views != NULL) {
        for (uint32_t i = N; i-- > 0u; ) {
            if (has_view[i]) PyBuffer_Release(&views[i]);
        }
    }
    if (views != st_views) free(views);
    if (has_view != st_has_view) free(has_view);
    if (erased != st_erased) free(erased);
    if (ptrs != st_ptrs) free(ptrs);
    if (err_idx != st_idx) free(err_idx);
    workspace_holder_release(&ws);
    seq_snapshot_release(&sh_snap);
    return ret;
}

/* --- correct_bytes(shards, erased=None, flags=0, max_locations=None, workspace=None) --- */
static PyObject* Plan_correct_bytes(PlanObject* self, PyObject* args, PyObject* kwds) {
    if (ensure_plan_open(self) != 0) return NULL;
    static char* kwlist[] = {"shards", "erased", "flags", "max_locations", "workspace", NULL};
    PyObject* shards_obj = NULL;
    PyObject* erased_obj = Py_None;
    PyObject* flags_obj = NULL;
    PyObject* ml_obj = Py_None;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|OOOO", kwlist,
                                     &shards_obj, &erased_obj, &flags_obj, &ml_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const uint32_t N = K + R;
    uint32_t flags = CHEETAH_CORRECT_DATA_ONLY;
    if (flags_obj != NULL && flags_obj != Py_None) {
        if (parse_u32_strict(flags_obj, &flags, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "flags") != 0) {
            return NULL;
        }
    }
    const uint32_t valid_mask = CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS | CHEETAH_FLAG_PREVALIDATED;
    if ((flags & ~valid_mask) != 0u) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "invalid correct flags");
        return NULL;
    }

    uint32_t max_loc = 0u;
    if (parse_max_locations_strict(ml_obj, R, &max_loc) != 0) return NULL;

    SeqSnapshot sh_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&sh_snap);
    workspace_holder_init(&ws);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_has_view[CHEETAH_PY_STACK_MAX];
    uint8_t st_erased[CHEETAH_PY_STACK_MAX];
    void* st_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_idx[CHEETAH_PY_STACK_MAX];

    Py_buffer* views = st_views;
    uint8_t* has_view = st_has_view;
    uint8_t* erased = st_erased;
    void** ptrs = st_ptrs;
    uint32_t* err_idx = st_idx;
    PyObject* out_list = NULL;
    PyObject* ret = NULL;

    if (N <= CHEETAH_PY_STACK_MAX) {
        memset(st_has_view, 0, sizeof(st_has_view));
    } else {
        views = (Py_buffer*)calloc(N, sizeof(Py_buffer));
        has_view = (uint8_t*)calloc(N, 1u);
        erased = (uint8_t*)calloc(N, 1u);
        ptrs = (void**)calloc(N, sizeof(void*));
        if (!views || !has_view || !erased || !ptrs) { PyErr_NoMemory(); goto cleanup; }
    }
    if (max_loc > CHEETAH_PY_STACK_MAX) {
        err_idx = (uint32_t*)calloc(max_loc, sizeof(uint32_t));
        if (!err_idx) { PyErr_NoMemory(); goto cleanup; }
    }

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &sh_snap) != 0) goto cleanup;
    uint32_t missing = 0u;
    if (parse_erased_mask(erased_obj, &sh_snap, N, erased, &missing) != 0) goto cleanup;

    size_t shard_bytes = 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        if (erased[i]) {
            ptrs[i] = NULL;
            continue;
        }
        if (sh_snap.items[i] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "non-erased shard slot must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(sh_snap.items[i], &views[i], PyBUF_SIMPLE) != 0) goto cleanup;
        has_view[i] = 1u;
        const size_t ulen = (views[i].len > 0) ? (size_t)views[i].len : 0u;
        if (shard_bytes == 0u) {
            if (ulen == 0u || ulen > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (ulen % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid present shard byte length");
                goto cleanup;
            }
            shard_bytes = ulen;
        } else if (ulen != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched present shard byte length");
            goto cleanup;
        }
    }

    if (missing > R || shard_bytes == 0u) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "erased shard count exceeds recovery_count");
        goto cleanup;
    }
    if (R == 0u) {
        raise_cheetah_error(CHEETAH_UNSUPPORTED, "correct is unsupported when r == 0");
        goto cleanup;
    }

    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(self->plan, shard_bytes, CHEETAH_OP_CORRECT, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(CORRECT) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    const int corr_all = ((flags & CHEETAH_CORRECT_ALL) != 0u);
    out_list = PyList_New((Py_ssize_t)N);
    if (out_list == NULL) goto cleanup;
    for (uint32_t i = 0u; i < N; ++i) {
        if (erased[i]) {
            if (i < K || corr_all) {
                PyObject* b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)shard_bytes);
                if (b == NULL) goto cleanup;
                ptrs[i] = (void*)PyBytes_AS_STRING(b);
                PyList_SET_ITEM(out_list, (Py_ssize_t)i, b);
            } else {
                ptrs[i] = NULL;
                Py_INCREF(Py_None);
                PyList_SET_ITEM(out_list, (Py_ssize_t)i, Py_None);
            }
        } else {
            PyObject* b = PyBytes_FromStringAndSize((const char*)views[i].buf, (Py_ssize_t)shard_bytes);
            if (b == NULL) goto cleanup;
            ptrs[i] = (void*)PyBytes_AS_STRING(b);
            PyList_SET_ITEM(out_list, (Py_ssize_t)i, b);
        }
    }

    CheetahErrorReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.error_indices = (max_loc > 0u) ? err_idx : NULL;
    rep.max_locations = max_loc;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_correct(self->plan, shard_bytes, ptrs, erased, flags, &rep, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_correct failed");
        goto cleanup;
    }

    PyObject* rep_tup = build_error_report_tuple(err_idx, max_loc, &rep);
    if (rep_tup == NULL) goto cleanup;
    ret = PyTuple_Pack(2, out_list, rep_tup);
    Py_DECREF(rep_tup);
    if (ret != NULL) {
        Py_DECREF(out_list);
        out_list = NULL;
    }

cleanup:
    Py_XDECREF(out_list);
    if (has_view != NULL && views != NULL) {
        for (uint32_t i = N; i-- > 0u; ) {
            if (has_view[i]) PyBuffer_Release(&views[i]);
        }
    }
    if (views != st_views) free(views);
    if (has_view != st_has_view) free(has_view);
    if (erased != st_erased) free(erased);
    if (ptrs != st_ptrs) free(ptrs);
    if (err_idx != st_idx) free(err_idx);
    workspace_holder_release(&ws);
    seq_snapshot_release(&sh_snap);
    return ret;
}

/* --- update_parity(updates, parity_shards, workspace=None) (C-27 unified 24B CheetahParityUpdate) ---
   Each normalized item in `updates` is a 3-tuple `(original_index, old_data_or_None, new_data)`. */
static PyObject* Plan_update_parity(PlanObject* self, PyObject* args, PyObject* kwds) {
    if (ensure_plan_open(self) != 0) return NULL;
    static char* kwlist[] = {"updates", "parity_shards", "workspace", NULL};
    PyObject* updates_obj = NULL;
    PyObject* parity_obj = NULL;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|O", kwlist, &updates_obj, &parity_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    SeqSnapshot upd_snap, par_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&upd_snap);
    seq_snapshot_init(&par_snap);
    workspace_holder_init(&ws);

    CheetahParityUpdate st_upds[CHEETAH_PY_STACK_MAX];
    Py_buffer st_uviews[CHEETAH_PY_STACK_MAX * 2u];
    Py_buffer st_pviews[CHEETAH_PY_STACK_MAX];
    void* st_pptrs[CHEETAH_PY_STACK_MAX];

    CheetahParityUpdate* c_upds = st_upds;
    Py_buffer* uviews = st_uviews;
    Py_buffer* pviews = st_pviews;
    void** pptrs = st_pptrs;
    size_t n_uviews = 0u;
    uint32_t n_pviews = 0u;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire(parity_obj, R, 1, R, CHEETAH_INVALID_COUNTS, "parity_shards", &par_snap) != 0) goto cleanup;
    if (seq_snapshot_acquire(updates_obj, 0u, 0, K, CHEETAH_INVALID_ARGUMENT, "updates", &upd_snap) != 0) goto cleanup;

    const uint32_t U = upd_snap.count;
    if (U > CHEETAH_PY_STACK_MAX) {
        c_upds = (CheetahParityUpdate*)calloc(U, sizeof(CheetahParityUpdate));
        uviews = (Py_buffer*)calloc((size_t)U * 2u, sizeof(Py_buffer));
        if (!c_upds || !uviews) { PyErr_NoMemory(); goto cleanup; }
    }
    if (R > CHEETAH_PY_STACK_MAX) {
        pviews = (Py_buffer*)calloc(R, sizeof(Py_buffer));
        pptrs = (void**)calloc(R, sizeof(void*));
        if (!pviews || !pptrs) { PyErr_NoMemory(); goto cleanup; }
    }

    size_t shard_bytes = 0u;
    for (uint32_t i = 0u; i < U; ++i) {
        PyObject* tup = upd_snap.items[i];
        if (!PyTuple_Check(tup) || PyTuple_GET_SIZE(tup) != 3) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT,
                                "each update descriptor must normalize to (original_index, old_data, new_data)");
            goto cleanup;
        }
        uint32_t orig_idx = 0u;
        if (parse_u32_strict(PyTuple_GET_ITEM(tup, 0), &orig_idx, K - 1u,
                             CHEETAH_INVALID_ARGUMENT, "original_index") != 0) {
            goto cleanup;
        }
        PyObject* old_obj = PyTuple_GET_ITEM(tup, 1);
        PyObject* new_obj = PyTuple_GET_ITEM(tup, 2);
        if (new_obj == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "update new_data/delta buffer must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(new_obj, &uviews[n_uviews], PyBUF_SIMPLE) != 0) goto cleanup;
        const size_t new_len = (uviews[n_uviews].len > 0) ? (size_t)uviews[n_uviews].len : 0u;
        const void* new_ptr = uviews[n_uviews].buf;
        n_uviews++;

        if (shard_bytes == 0u) {
            if (new_len == 0u || new_len > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (new_len % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid update shard byte length");
                goto cleanup;
            }
            shard_bytes = new_len;
        } else if (new_len != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched update new_data byte length");
            goto cleanup;
        }

        const void* old_ptr = NULL;
        if (old_obj != Py_None) {
            if (PyObject_GetBuffer(old_obj, &uviews[n_uviews], PyBUF_SIMPLE) != 0) goto cleanup;
            const size_t old_len = (uviews[n_uviews].len > 0) ? (size_t)uviews[n_uviews].len : 0u;
            old_ptr = uviews[n_uviews].buf;
            n_uviews++;
            if (old_len != shard_bytes) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched update old_data byte length");
                goto cleanup;
            }
        }

        c_upds[i].old_data = old_ptr;
        c_upds[i].new_data = new_ptr;
        c_upds[i].original_index = orig_idx;
    }

    for (uint32_t j = 0u; j < R; ++j) {
        if (par_snap.items[j] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "parity_shards entries must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(par_snap.items[j], &pviews[j], PyBUF_WRITABLE) != 0) goto cleanup;
        n_pviews = j + 1u;
        const size_t plen = (pviews[j].len > 0) ? (size_t)pviews[j].len : 0u;
        if (shard_bytes == 0u) {
            if (plen == 0u || plen > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (plen % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid parity shard byte length");
                goto cleanup;
            }
            shard_bytes = plen;
        } else if (plen != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched parity shard byte length");
            goto cleanup;
        }
        pptrs[j] = pviews[j].buf;
    }

    if (U == 0u && R == 0u) {
        /* Empty update on R == 0 plan: validate workspace alignment only and return cleanly. */
        Py_INCREF(Py_None);
        ret = Py_None;
        goto cleanup;
    }

    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(self->plan, shard_bytes, CHEETAH_OP_UPDATE, U, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(UPDATE) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_update_parity(
        self->plan, shard_bytes, (U > 0u) ? c_upds : NULL, U,
        (R > 0u) ? pptrs : NULL, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_update_parity failed");
        goto cleanup;
    }
    Py_INCREF(Py_None);
    ret = Py_None;

cleanup:
    for (uint32_t j = n_pviews; j-- > 0u; ) PyBuffer_Release(&pviews[j]);
    for (size_t v = n_uviews; v-- > 0u; ) PyBuffer_Release(&uviews[v]);
    if (c_upds != st_upds) free(c_upds);
    if (uviews != st_uviews) free(uviews);
    if (pviews != st_pviews) free(pviews);
    if (pptrs != st_pptrs) free(pptrs);
    workspace_holder_release(&ws);
    seq_snapshot_release(&upd_snap);
    seq_snapshot_release(&par_snap);
    return ret;
}

static PyMethodDef Plan_methods[] = {
    {"close", (PyCFunction)(void (*)(void))Plan_close, METH_NOARGS,
     "Release native CheetahPlan handle (and any shared ThreadPool lease)."},
    {"scratch_bytes", (PyCFunction)(void (*)(void))Plan_scratch_bytes, METH_VARARGS | METH_KEYWORDS,
     "Exact scratch workspace bytes required for op_mask and max_updates at shard_bytes."},
    {"encode_into", (PyCFunction)(void (*)(void))Plan_encode_into, METH_VARARGS | METH_KEYWORDS,
     "Direct zero-copy systematic encode into preallocated writable parity buffers."},
    {"encode_bytes", (PyCFunction)(void (*)(void))Plan_encode_bytes, METH_VARARGS | METH_KEYWORDS,
     "Systematic encode returning a list of r parity bytes objects."},
    {"verify", (PyCFunction)(void (*)(void))Plan_verify, METH_VARARGS | METH_KEYWORDS,
     "Intact-stripe parity verification returning True if valid, False if corrupted."},
    {"recover_into", (PyCFunction)(void (*)(void))Plan_recover_into, METH_VARARGS | METH_KEYWORDS,
     "Unified zero-copy erasure recovery over shards[0..K+R] and erased[0..K+R]."},
    {"recover_bytes", (PyCFunction)(void (*)(void))Plan_recover_bytes, METH_VARARGS | METH_KEYWORDS,
     "Unified erasure recovery returning recovered bytes objects."},
    {"locate", (PyCFunction)(void (*)(void))Plan_locate, METH_VARARGS | METH_KEYWORDS,
     "Unified read-only error location returning (error_indices, num_errors, num_erasures, truncated)."},
    {"correct_into", (PyCFunction)(void (*)(void))Plan_correct_into, METH_VARARGS | METH_KEYWORDS,
     "Unified atomic Verify-Then-Commit in-place shard error correction and erasure recovery."},
    {"correct_bytes", (PyCFunction)(void (*)(void))Plan_correct_bytes, METH_VARARGS | METH_KEYWORDS,
     "Unified atomic errors-and-erasures correction returning (shards_out, report_tuple)."},
    {"update_parity", (PyCFunction)(void (*)(void))Plan_update_parity, METH_VARARGS | METH_KEYWORDS,
     "Unified auto-sorting/coalescing incremental parity update across replacement & delta entries."},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef Plan_getset[] = {
    {"k", (getter)Plan_get_k, NULL, "Original data shard count K.", NULL},
    {"r", (getter)Plan_get_r, NULL, "Recovery parity shard count R.", NULL},
    {"engine", (getter)Plan_get_engine, NULL, "Resolved CheetahEngine enum value.", NULL},
    {"engine_detail", (getter)Plan_get_engine_detail, NULL, "Human-readable internal engine name.", NULL},
    {"isa", (getter)Plan_get_isa, NULL, "Resolved CheetahCpuIsa enum value.", NULL},
    {"num_threads", (getter)Plan_get_num_threads, NULL, "Resolved worker thread count.", NULL},
    {"granularity", (getter)Plan_get_granularity, NULL, "Plan field symbol byte quantum in {1, 2, 4}.", NULL},
    {"closed", (getter)Plan_get_closed, NULL, "True once close() has been called.", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject PlanType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cheetah_rs._cheetah_rs._Plan",
    .tp_doc = "Immutable, lock-free reusable Cheetah-RS codec plan (CHEETAH_2.0).",
    .tp_basicsize = sizeof(PlanObject),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = Plan_new,
    .tp_init = NULL,
    .tp_dealloc = (destructor)Plan_dealloc,
    .tp_methods = Plan_methods,
    .tp_getset = Plan_getset,
};

/* ============================================================================
   Module-Level Diagnostic Helpers & PEP 3121 Lifecycle
   ============================================================================ */

static int parse_enum_int_strict(PyObject* arg, long long* out, int* out_overflow, const char* name) {
    if (PyBool_Check(arg)) {
        PyErr_Format(PyExc_TypeError, "%s must be an integer, not bool", name);
        return -1;
    }
    PyObject* idx = PyNumber_Index(arg);
    if (idx == NULL) {
        return -1;
    }
    int overflow = 0;
    long long v = PyLong_AsLongLongAndOverflow(idx, &overflow);
    Py_DECREF(idx);
    if (v == -1 && PyErr_Occurred()) {
        return -1;
    }
    *out = v;
    *out_overflow = overflow;
    return 0;
}

static PyObject* mod_detected_isa(PyObject* self, PyObject* ignored) {
    (void)self;
    (void)ignored;
    return PyLong_FromUnsignedLong((unsigned long)cheetah_detected_isa());
}

static PyObject* mod_alignment(PyObject* self, PyObject* ignored) {
    (void)self;
    (void)ignored;
    return PyLong_FromSize_t(cheetah_alignment());
}

static PyObject* mod_isa_name(PyObject* self, PyObject* arg) {
    (void)self;
    long long v = 0;
    int ov = 0;
    if (parse_enum_int_strict(arg, &v, &ov, "isa") != 0) return NULL;
    if (ov != 0 || v < 0 || (unsigned long long)v > (unsigned long long)UINT32_MAX) {
        return PyUnicode_FromString("UNKNOWN_ISA");
    }
    return PyUnicode_FromString(cheetah_isa_name((CheetahCpuIsa)v));
}

static PyObject* mod_engine_name(PyObject* self, PyObject* arg) {
    (void)self;
    long long v = 0;
    int ov = 0;
    if (parse_enum_int_strict(arg, &v, &ov, "engine") != 0) return NULL;
    if (ov != 0 || v < 0 || (unsigned long long)v > (unsigned long long)UINT32_MAX) {
        return PyUnicode_FromString("UNKNOWN_ENGINE");
    }
    return PyUnicode_FromString(cheetah_engine_name((CheetahEngine)v));
}

static PyObject* mod_result_string(PyObject* self, PyObject* arg) {
    (void)self;
    long long v = 0;
    int ov = 0;
    if (parse_enum_int_strict(arg, &v, &ov, "code") != 0) return NULL;
    if (ov != 0 || v < (long long)INT32_MIN || v > (long long)INT32_MAX) {
        return PyUnicode_FromString("CHEETAH_UNKNOWN_RESULT");
    }
    return PyUnicode_FromString(cheetah_result_string((CheetahResult)v));
}

static PyObject* mod_supported_isas(PyObject* self, PyObject* ignored) {
    (void)self;
    (void)ignored;
    static const CheetahCpuIsa kCandidates[] = {
        CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_AVX512,
        CHEETAH_ISA_AVX2,
        CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_SVE2,
        CHEETAH_ISA_NEON_SHA3,
        CHEETAH_ISA_NEON,
        CHEETAH_ISA_SCALAR,
    };
    PyObject* lst = PyList_New(0);
    if (lst == NULL) return NULL;

    for (size_t i = 0u; i < sizeof(kCandidates) / sizeof(kCandidates[0]); ++i) {
        CheetahOptions opts = cheetah_options_default();
        opts.cpu_isa = kCandidates[i];
        opts.num_threads = 1u;
        CheetahPlan* plan = NULL;
        CheetahResult rc = cheetah_plan_create(4u, 2u, &opts, &plan);
        if (rc == CHEETAH_SUCCESS && plan != NULL) {
            cheetah_plan_destroy(plan);
            PyObject* item = PyLong_FromUnsignedLong((unsigned long)kCandidates[i]);
            if (item == NULL || PyList_Append(lst, item) < 0) {
                Py_XDECREF(item);
                Py_DECREF(lst);
                return NULL;
            }
            Py_DECREF(item);
        }
    }
    PyObject* tup = PyList_AsTuple(lst);
    Py_DECREF(lst);
    return tup;
}

static PyMethodDef module_methods[] = {
    {"detected_isa", mod_detected_isa, METH_NOARGS, "Return runtime-detected fastest CheetahCpuIsa."},
    {"alignment", mod_alignment, METH_NOARGS, "Return required byte alignment for C workspaces (64 B)."},
    {"supported_isas", mod_supported_isas, METH_NOARGS, "Return tuple of supported ISAs on host, fastest first."},
    {"isa_name", mod_isa_name, METH_O, "Return canonical string name for CheetahCpuIsa."},
    {"engine_name", mod_engine_name, METH_O, "Return canonical string name for CheetahEngine."},
    {"result_string", mod_result_string, METH_O, "Return canonical string name for CheetahResult."},
    {NULL, NULL, 0, NULL}
};

static int cheetah_mod_traverse(PyObject* mod, visitproc visit, void* arg) {
    CheetahModState* st = (CheetahModState*)PyModule_GetState(mod);
    if (st != NULL) {
        Py_VISIT(st->exc_cheetah);
        Py_VISIT(st->exc_need_more_data);
        Py_VISIT(st->exc_uncorrectable);
        Py_VISIT(st->exc_unsupported);
        Py_VISIT(st->exc_invalid_arg);
    }
    return 0;
}

static int cheetah_mod_clear(PyObject* mod) {
    CheetahModState* st = (CheetahModState*)PyModule_GetState(mod);
    if (st != NULL) {
        Py_CLEAR(st->exc_cheetah);
        Py_CLEAR(st->exc_need_more_data);
        Py_CLEAR(st->exc_uncorrectable);
        Py_CLEAR(st->exc_unsupported);
        Py_CLEAR(st->exc_invalid_arg);
    }
    return 0;
}

static void cheetah_mod_free(void* mod) {
    (void)cheetah_mod_clear((PyObject*)mod);
}

static struct PyModuleDef cheetah_module = {
    PyModuleDef_HEAD_INIT,
    "_cheetah_rs",
    "Native C11 CPython extension for Cheetah-RS (CHEETAH_2.0).",
    sizeof(CheetahModState),
    module_methods,
    NULL,
    cheetah_mod_traverse,
    cheetah_mod_clear,
    cheetah_mod_free,
};

static int add_exception(PyObject* mod, const char* qualname, const char* attr,
                         PyObject* base, PyObject** out_exc) {
    PyObject* exc = PyErr_NewException(qualname, base, NULL);
    if (exc == NULL) return -1;
    Py_INCREF(exc);
    if (PyModule_AddObject(mod, attr, exc) < 0) {
        Py_DECREF(exc);
        Py_DECREF(exc);
        return -1;
    }
    *out_exc = exc;
    return 0;
}

PyMODINIT_FUNC PyInit__cheetah_rs(void) {
    if (PyType_Ready(&AlignedBufferType) < 0) return NULL;
    if (PyType_Ready(&ThreadPoolType) < 0) return NULL;
    if (PyType_Ready(&PlanType) < 0) return NULL;

    PyObject* mod = PyModule_Create(&cheetah_module);
    if (mod == NULL) return NULL;

    CheetahModState* st = (CheetahModState*)PyModule_GetState(mod);
    if (st == NULL) {
        Py_DECREF(mod);
        return NULL;
    }

    if (add_exception(mod, "cheetah_rs.CheetahError", "CheetahError",
                      PyExc_RuntimeError, &st->exc_cheetah) < 0) goto fail;
    if (add_exception(mod, "cheetah_rs.NeedMoreDataError", "NeedMoreDataError",
                      st->exc_cheetah, &st->exc_need_more_data) < 0) goto fail;
    if (add_exception(mod, "cheetah_rs.UncorrectableError", "UncorrectableError",
                      st->exc_cheetah, &st->exc_uncorrectable) < 0) goto fail;
    if (add_exception(mod, "cheetah_rs.UnsupportedError", "UnsupportedError",
                      st->exc_cheetah, &st->exc_unsupported) < 0) goto fail;
    {
        PyObject* bases = PyTuple_Pack(2, st->exc_cheetah, PyExc_ValueError);
        if (bases == NULL) goto fail;
        int rc = add_exception(mod, "cheetah_rs.InvalidArgumentError", "InvalidArgumentError",
                               bases, &st->exc_invalid_arg);
        Py_DECREF(bases);
        if (rc < 0) goto fail;
    }

    Py_INCREF(&AlignedBufferType);
    if (PyModule_AddObject(mod, "AlignedBuffer", (PyObject*)&AlignedBufferType) < 0) {
        Py_DECREF(&AlignedBufferType);
        goto fail;
    }
    Py_INCREF(&ThreadPoolType);
    if (PyModule_AddObject(mod, "_ThreadPool", (PyObject*)&ThreadPoolType) < 0) {
        Py_DECREF(&ThreadPoolType);
        goto fail;
    }
    Py_INCREF(&PlanType);
    if (PyModule_AddObject(mod, "_Plan", (PyObject*)&PlanType) < 0) {
        Py_DECREF(&PlanType);
        goto fail;
    }

    if (PyModule_AddIntMacro(mod, CHEETAH_VERSION_MAJOR) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_VERSION_MINOR) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_VERSION_PATCH) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_API_VERSION) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_HAS_SHARD_EC) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_MAX_SHARDS) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_ALIGNMENT) < 0) goto fail;
    if (PyModule_AddObject(mod, "CHEETAH_SPIN_HOLD_OFF",
                           PyLong_FromUnsignedLong((unsigned long)CHEETAH_SPIN_HOLD_OFF)) < 0) goto fail;

    if (PyModule_AddIntConstant(mod, "CHEETAH_SUCCESS", CHEETAH_SUCCESS) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_NEED_MORE_DATA", CHEETAH_NEED_MORE_DATA) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_INVALID_ARGUMENT", CHEETAH_INVALID_ARGUMENT) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_INVALID_COUNTS", CHEETAH_INVALID_COUNTS) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_INVALID_SIZE", CHEETAH_INVALID_SIZE) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_BAD_ALIGNMENT", CHEETAH_BAD_ALIGNMENT) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_WORKSPACE_TOO_SMALL", CHEETAH_WORKSPACE_TOO_SMALL) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_UNSUPPORTED", CHEETAH_UNSUPPORTED) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_PLATFORM_UNSUPPORTED", CHEETAH_PLATFORM_UNSUPPORTED) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_OUT_OF_MEMORY", CHEETAH_OUT_OF_MEMORY) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_INTERNAL_ERROR", CHEETAH_INTERNAL_ERROR) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_UNCORRECTABLE", CHEETAH_UNCORRECTABLE) < 0) goto fail;

    if (PyModule_AddIntConstant(mod, "CHEETAH_ENGINE_AUTO", (long)CHEETAH_ENGINE_AUTO) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ENGINE_DIRECT", (long)CHEETAH_ENGINE_DIRECT) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ENGINE_GF256_LCH", (long)CHEETAH_ENGINE_GF256_LCH) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ENGINE_PHILCH16", (long)CHEETAH_ENGINE_PHILCH16) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ENGINE_PHILCH32", (long)CHEETAH_ENGINE_PHILCH32) < 0) goto fail;

    if (PyModule_AddIntConstant(mod, "CHEETAH_ISA_AUTO", (long)CHEETAH_ISA_AUTO) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ISA_SCALAR", (long)CHEETAH_ISA_SCALAR) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ISA_SSSE3", (long)CHEETAH_ISA_SSSE3) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ISA_AVX2", (long)CHEETAH_ISA_AVX2) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ISA_AVX2_GFNI", (long)CHEETAH_ISA_AVX2_GFNI) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ISA_NEON", (long)CHEETAH_ISA_NEON) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ISA_AVX512_GFNI", (long)CHEETAH_ISA_AVX512_GFNI) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ISA_AVX512", (long)CHEETAH_ISA_AVX512) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ISA_NEON_SHA3", (long)CHEETAH_ISA_NEON_SHA3) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_ISA_SVE2", (long)CHEETAH_ISA_SVE2) < 0) goto fail;

    if (PyModule_AddIntConstant(mod, "CHEETAH_NT_AUTO", (long)CHEETAH_NT_AUTO) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_NT_OFF", (long)CHEETAH_NT_OFF) < 0) goto fail;
    if (PyModule_AddIntConstant(mod, "CHEETAH_NT_ALWAYS", (long)CHEETAH_NT_ALWAYS) < 0) goto fail;

    if (PyModule_AddIntMacro(mod, CHEETAH_OP_ENCODE) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_OP_RECOVER) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_OP_VERIFY) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_OP_LOCATE) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_OP_CORRECT) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_OP_UPDATE) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_OP_ALL) < 0) goto fail;

    if (PyModule_AddIntMacro(mod, CHEETAH_RECOVER_DATA_ONLY) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_RECOVER_ALL) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_FLAG_PREVALIDATED) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_CORRECT_DATA_ONLY) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_CORRECT_ALL) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_CORRECT_COLLABORATIVE_IRS) < 0) goto fail;

    return mod;

fail:
    Py_DECREF(mod);
    return NULL;
}
