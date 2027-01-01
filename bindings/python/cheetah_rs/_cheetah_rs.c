/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Pure-C11 CPython C-API extension for Cheetah-RS (CHEETAH_2.0 / CHEETAH_2.1):
      - Zero external dependencies (Python.h + libcheetah.a only)
      - Compiled at strict baseline ISA (zero AVX/AVX2/AVX-512/SVE/SHA3 leakage)
      - Releases the GIL around every C codec, pool, and plan operation
      - Direct zero-copy PEP 3118 buffer pinning (1-byte shard alignment; 64-byte workspace alignment)
      - Zero duplicate Python-side qsort/malloc interval sorting (C-7: delegated to C cheetah_plan_*)
      - Unified C-5 preflight validation order across recover, verify, locate, correct, and update_parity
      - Active-operation lease counters on _Plan, _ThreadPool, and AlignedBuffer preventing concurrent close/resize UAF
      - POSIX os.fork() creator-PID tracking on _ThreadPool and threaded _Plan handles
      - Reusable _Scratch metadata staging eliminating per-call PyMem_RawMalloc on large plans (N > 64, U > 64)
*/

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <sys/types.h>
#include <unistd.h>
typedef pid_t cheetah_pid_t;
static cheetah_pid_t cheetah_current_pid(void) {
    return getpid();
}
#else
typedef long cheetah_pid_t;
static cheetah_pid_t cheetah_current_pid(void) {
    return 0L;
}
#endif

#include "cheetah.h"
#include "cheetah/scrub.h"

#define CHEETAH_PY_STACK_MAX 64u
#define CHEETAH_MOD_IDX_CACHE_LEN 1024u

/* ============================================================================
   Module Exception Hierarchy (PEP 3121 Module-Owned State)
   ============================================================================ */

typedef struct {
    PyObject* exc_cheetah;
    PyObject* exc_need_more_data;
    PyObject* exc_uncorrectable;
    PyObject* exc_unsupported;
    PyObject* exc_invalid_arg;
    PyObject* str_original_index;
    PyObject* str_old_data;
    PyObject* str_new_data;
    PyObject* str_code;
    PyObject* idx_cache[CHEETAH_MOD_IDX_CACHE_LEN];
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

static void raise_cheetah_error_with_raw_report(CheetahResult rc, const char* detail, PyObject* raw_report) {
    PyErr_Clear();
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
    CheetahModState* st = get_mod_state();
    int set_rc = -1;
    if (code_obj != NULL) {
        set_rc = (st != NULL && st->str_code != NULL)
                     ? PyObject_SetAttr(err, st->str_code, code_obj)
                     : PyObject_SetAttrString(err, "code", code_obj);
    }
    if (code_obj == NULL || set_rc < 0) {
        Py_XDECREF(code_obj);
        Py_DECREF(err);
        return;
    }
    Py_DECREF(code_obj);
    if (rc == CHEETAH_UNCORRECTABLE) {
        if (PyObject_SetAttrString(err, "report", Py_None) < 0) {
            Py_DECREF(err);
            return;
        }
        if (raw_report != NULL) {
            if (PyObject_SetAttrString(err, "_raw_report", raw_report) < 0) {
                Py_DECREF(err);
                return;
            }
        }
    }
    PyErr_SetObject(exc_cls, err);
    Py_DECREF(err);
}

static void raise_cheetah_error(CheetahResult rc, const char* detail) {
    raise_cheetah_error_with_raw_report(rc, detail, NULL);
}

/* ============================================================================
   Helpers: Zero-Alloc Fastcall Parsing, Strict Integer Parsing & Overflow-Safe Math
   ============================================================================ */

static int parse_fastcall_args(PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames,
                               const char* func_name, const char* const* param_names,
                               Py_ssize_t min_pos, Py_ssize_t max_params,
                               PyObject** out_vals) {
    if (max_params < 0 || max_params > 31) {
        PyErr_SetString(PyExc_SystemError, "invalid fastcall max_params");
        return -1;
    }
    if (nargs > max_params) {
        PyErr_Format(PyExc_TypeError, "%s() takes at most %zd positional arguments (%zd given)",
                     func_name, max_params, nargs);
        return -1;
    }
    uint32_t seen_mask = 0u;
    for (Py_ssize_t i = 0; i < nargs; ++i) {
        out_vals[i] = args[i];
        seen_mask |= (((uint32_t)1u) << (uint32_t)i);
    }
    const Py_ssize_t nkw = (kwnames != NULL) ? PyTuple_GET_SIZE(kwnames) : 0;
    for (Py_ssize_t k = 0; k < nkw; ++k) {
        PyObject* kw = PyTuple_GET_ITEM(kwnames, k);
        if (!PyUnicode_Check(kw)) {
            PyErr_Format(PyExc_TypeError, "%s() keywords must be strings", func_name);
            return -1;
        }
        Py_ssize_t kw_len = 0;
        const char* kw_str = PyUnicode_AsUTF8AndSize(kw, &kw_len);
        if (kw_str == NULL) {
            return -1;
        }
        Py_ssize_t match = -1;
        for (Py_ssize_t p = 0; p < max_params; ++p) {
            const size_t plen = strlen(param_names[p]);
            if (kw_len >= 0 && (size_t)kw_len == plen && memcmp(kw_str, param_names[p], plen) == 0) {
                match = p;
                break;
            }
        }
        if (match < 0) {
            PyErr_Format(PyExc_TypeError, "%s() got an unexpected keyword argument '%U'",
                         func_name, kw);
            return -1;
        }
        const uint32_t bit = (1u << (uint32_t)match);
        if ((seen_mask & bit) != 0u) {
            PyErr_Format(PyExc_TypeError, "%s() got multiple values for argument '%s'",
                         func_name, param_names[match]);
            return -1;
        }
        seen_mask |= bit;
        out_vals[match] = args[nargs + k];
    }
    for (Py_ssize_t r = 0; r < min_pos; ++r) {
        if ((seen_mask & (1u << (uint32_t)r)) == 0u || out_vals[r] == NULL) {
            PyErr_Format(PyExc_TypeError, "%s() missing required argument '%s'",
                         func_name, param_names[r]);
            return -1;
        }
    }
    return 0;
}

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
    int writing;
    int resizing;
    int closed;
} AlignedBufferObject;

static PyTypeObject AlignedBufferType;

static void AlignedBuffer_dealloc(AlignedBufferObject* self) {
    if (self->ptr != NULL && self->ptr != g_empty_aligned_dummy) {
        cheetah_free_aligned(self->ptr);
        self->ptr = NULL;
    }
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static int parse_nonneg_ssize_strict(PyObject* obj, Py_ssize_t* out, const char* err_msg, const char* name) {
    if (PyBool_Check(obj)) {
        PyErr_Format(PyExc_TypeError, "%s must be an integer, not bool", name);
        return -1;
    }
    PyObject* idx = PyNumber_Index(obj);
    if (idx == NULL) return -1;
    Py_ssize_t v = PyLong_AsSsize_t(idx);
    Py_DECREF(idx);
    if (v == -1 && PyErr_Occurred()) return -1;
    if (v < 0) {
        PyErr_SetString(PyExc_ValueError, err_msg);
        return -1;
    }
    *out = v;
    return 0;
}

static int aligned_buffer_realloc_impl(AlignedBufferObject* self,
                                       PyObject* size_obj,
                                       PyObject* fill_obj,
                                       int preserve_prefix) {
    /* R2-P0-17: Convert ALL Python integer arguments FIRST (reentrant __index__ may export,
       resize, or close `self`), THEN check closed/exports/resizing/writing and lock state! */
    Py_ssize_t sz = 0;
    if (parse_nonneg_ssize_strict(size_obj, &sz, "AlignedBuffer size must be >= 0", "size") != 0) {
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

    if (preserve_prefix && self->closed) {
        PyErr_SetString(PyExc_ValueError, "operation on closed AlignedBuffer");
        return -1;
    }
    if (self->exports > 0 || self->resizing || self->writing) {
        PyErr_SetString(PyExc_BufferError,
                        "cannot resize or re-initialize AlignedBuffer with active exports or operations");
        return -1;
    }

    uint8_t* old_ptr = self->ptr;
    const Py_ssize_t old_size = self->closed ? 0 : self->size;
    const Py_ssize_t copy_len = (preserve_prefix && old_ptr != NULL && old_size > 0)
                                    ? ((old_size < sz) ? old_size : sz)
                                    : 0;

    uint8_t* new_ptr = NULL;
    if (sz == 0) {
        new_ptr = g_empty_aligned_dummy;
    } else {
        /* Guard against concurrent getbuffer/fill/tobytes/close/reinit across GIL release. */
        self->resizing = 1;
        Py_BEGIN_ALLOW_THREADS
        new_ptr = (uint8_t*)cheetah_alloc_aligned((size_t)sz);
        if (new_ptr != NULL) {
            if (copy_len > 0) {
                memcpy(new_ptr, old_ptr, (size_t)copy_len);
            }
            if (sz > copy_len) {
                memset(new_ptr + copy_len, (int)fill_byte, (size_t)(sz - copy_len));
            }
        }
        Py_END_ALLOW_THREADS
        self->resizing = 0;
        if (new_ptr == NULL) {
            PyErr_NoMemory();
            return -1;
        }
    }

    if (old_ptr != NULL && old_ptr != g_empty_aligned_dummy) {
        cheetah_free_aligned(old_ptr);
    }
    self->ptr = new_ptr;
    self->size = sz;
    self->closed = 0;
    return 0;
}

static int AlignedBuffer_init(AlignedBufferObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"size", "fill", NULL};
    PyObject* size_obj = NULL;
    PyObject* fill_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|$O", kwlist, &size_obj, &fill_obj)) {
        return -1;
    }
    return aligned_buffer_realloc_impl(self, size_obj, fill_obj, 0);
}

static PyObject* AlignedBuffer_resize(AlignedBufferObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"size", "fill", NULL};
    PyObject* size_obj = NULL;
    PyObject* fill_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|$O", kwlist, &size_obj, &fill_obj)) {
        return NULL;
    }
    if (aligned_buffer_realloc_impl(self, size_obj, fill_obj, 1) < 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* AlignedBuffer_close(AlignedBufferObject* self, PyObject* ignored) {
    (void)ignored;
    if (self->closed) {
        Py_RETURN_NONE;
    }
    if (self->exports > 0 || self->resizing || self->writing) {
        PyErr_SetString(PyExc_BufferError,
                        "cannot close AlignedBuffer with active exports or in-flight operations");
        return NULL;
    }
    if (self->ptr != NULL && self->ptr != g_empty_aligned_dummy) {
        cheetah_free_aligned(self->ptr);
    }
    self->ptr = NULL;
    self->size = 0;
    self->closed = 1;
    Py_RETURN_NONE;
}

static int AlignedBuffer_getbuffer(AlignedBufferObject* self, Py_buffer* view, int flags) {
    if (self->closed) {
        PyErr_SetString(PyExc_ValueError, "operation on closed AlignedBuffer");
        return -1;
    }
    if (self->resizing || self->writing) {
        PyErr_SetString(PyExc_BufferError,
                        "cannot export AlignedBuffer while resize or fill is in flight");
        return -1;
    }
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
    return self->closed ? 0 : self->size;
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
    if (self->closed) {
        PyErr_SetString(PyExc_ValueError, "operation on closed AlignedBuffer");
        return NULL;
    }
    if (self->resizing || self->writing) {
        PyErr_SetString(PyExc_BufferError,
                        "AlignedBuffer is busy with an in-flight resize or fill");
        return NULL;
    }
    if (self->ptr == NULL || self->size == 0) {
        return PyBytes_FromStringAndSize("", 0);
    }
    return PyBytes_FromStringAndSize((const char*)self->ptr, self->size);
}

static PyObject* AlignedBuffer_fill(AlignedBufferObject* self, PyObject* arg) {
    /* R2-P0-17 & R2-P0-18: Convert integer arg FIRST, then check closed/exports/resizing/writing
       and hold exclusive `writing = 1` across GIL-released memset! */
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
    if (self->closed) {
        PyErr_SetString(PyExc_ValueError, "operation on closed AlignedBuffer");
        return NULL;
    }
    if (self->exports > 0 || self->resizing || self->writing) {
        PyErr_SetString(PyExc_BufferError,
                        "cannot fill AlignedBuffer with active exports or concurrent operations");
        return NULL;
    }
    if (self->ptr != NULL && self->size > 0) {
        uint8_t* ptr = self->ptr;
        const size_t sz = (size_t)self->size;
        self->writing = 1;
        Py_BEGIN_ALLOW_THREADS
        memset(ptr, (int)fv, sz);
        Py_END_ALLOW_THREADS
        self->writing = 0;
    }
    Py_RETURN_NONE;
}

static PyObject* AlignedBuffer_get_address(AlignedBufferObject* self, void* closure) {
    (void)closure;
    if (self->closed || self->resizing || self->ptr == NULL) {
        return PyLong_FromUnsignedLong(0UL);
    }
    return PyLong_FromVoidPtr((void*)self->ptr);
}

static PyObject* AlignedBuffer_get_nbytes(AlignedBufferObject* self, void* closure) {
    (void)closure;
    return PyLong_FromSsize_t(self->closed ? 0 : self->size);
}

static PyObject* AlignedBuffer_get_is_aligned(AlignedBufferObject* self, void* closure) {
    (void)closure;
    if (!self->closed && !self->resizing && self->ptr != NULL && is_aligned64(self->ptr)) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

static PyObject* AlignedBuffer_get_closed(AlignedBufferObject* self, void* closure) {
    (void)closure;
    if (self->closed) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

static PyObject* AlignedBuffer_repr(AlignedBufferObject* self) {
    if (self->closed) {
        return PyUnicode_FromString("AlignedBuffer(closed=True)");
    }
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
    {"resize", (PyCFunction)(void (*)(void))AlignedBuffer_resize, METH_VARARGS | METH_KEYWORDS,
     "Resize buffer preserving prefix bytes and filling newly exposed trailing bytes."},
    {"close", (PyCFunction)(void (*)(void))AlignedBuffer_close, METH_NOARGS,
     "Release underlying 64-byte aligned memory immediately (raises BufferError if exported or active)."},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef AlignedBuffer_getset[] = {
    {"address", (getter)AlignedBuffer_get_address, NULL, "Raw 64B-aligned memory address.", NULL},
    {"nbytes", (getter)AlignedBuffer_get_nbytes, NULL, "Buffer size in bytes.", NULL},
    {"is_aligned", (getter)AlignedBuffer_get_is_aligned, NULL, "True if 64-byte aligned.", NULL},
    {"closed", (getter)AlignedBuffer_get_closed, NULL, "True once close() has been called.", NULL},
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
   _Scratch: Reusable C Workspace + Per-Call Metadata Staging (W4-P0-19)
   ============================================================================ */

typedef struct {
    PyObject_HEAD
    AlignedBufferObject* buf;
    int in_use;
    size_t meta_alloc_count;

    Py_buffer* views_a;
    size_t views_a_cap;
    Py_buffer* views_b;
    size_t views_b_cap;

    void** ptrs_a;
    size_t ptrs_a_cap;
    void** ptrs_b;
    size_t ptrs_b_cap;

    const void** c_ptrs_a;
    size_t c_ptrs_a_cap;
    const void** c_ptrs_b;
    size_t c_ptrs_b_cap;

    uint8_t* mask_a;
    size_t mask_a_cap;
    uint8_t* mask_b;
    size_t mask_b_cap;

    uint32_t* err_idx;
    size_t err_idx_cap;

    CheetahParityUpdate* updates;
    size_t updates_cap;

    PyObject** snap_a;
    size_t snap_a_cap;
    PyObject** snap_b;
    size_t snap_b_cap;

    PyObject** idx_cache;
    size_t idx_cache_cap;
} ScratchObject;

static PyTypeObject ScratchType;

static void scratch_free_meta(ScratchObject* self) {
    if (self->views_a != NULL)  { PyMem_RawFree(self->views_a);  self->views_a = NULL;  self->views_a_cap = 0u; }
    if (self->views_b != NULL)  { PyMem_RawFree(self->views_b);  self->views_b = NULL;  self->views_b_cap = 0u; }
    if (self->ptrs_a != NULL)   { PyMem_RawFree(self->ptrs_a);   self->ptrs_a = NULL;   self->ptrs_a_cap = 0u; }
    if (self->ptrs_b != NULL)   { PyMem_RawFree(self->ptrs_b);   self->ptrs_b = NULL;   self->ptrs_b_cap = 0u; }
    if (self->c_ptrs_a != NULL) { PyMem_RawFree((void*)self->c_ptrs_a); self->c_ptrs_a = NULL; self->c_ptrs_a_cap = 0u; }
    if (self->c_ptrs_b != NULL) { PyMem_RawFree((void*)self->c_ptrs_b); self->c_ptrs_b = NULL; self->c_ptrs_b_cap = 0u; }
    if (self->mask_a != NULL)   { PyMem_RawFree(self->mask_a);   self->mask_a = NULL;   self->mask_a_cap = 0u; }
    if (self->mask_b != NULL)   { PyMem_RawFree(self->mask_b);   self->mask_b = NULL;   self->mask_b_cap = 0u; }
    if (self->err_idx != NULL)  { PyMem_RawFree(self->err_idx);  self->err_idx = NULL;  self->err_idx_cap = 0u; }
    if (self->updates != NULL)  { PyMem_RawFree(self->updates);  self->updates = NULL;  self->updates_cap = 0u; }
    if (self->snap_a != NULL)   { PyMem_RawFree(self->snap_a);   self->snap_a = NULL;   self->snap_a_cap = 0u; }
    if (self->snap_b != NULL)   { PyMem_RawFree(self->snap_b);   self->snap_b = NULL;   self->snap_b_cap = 0u; }
    if (self->idx_cache != NULL) {
        for (size_t k = 0u; k < self->idx_cache_cap; ++k) {
            Py_CLEAR(self->idx_cache[k]);
        }
        PyMem_RawFree(self->idx_cache);
        self->idx_cache = NULL;
        self->idx_cache_cap = 0u;
    }
}

static int scratch_ensure_idx_cache(ScratchObject* self, size_t need) {
    if (need == 0u || (self->idx_cache != NULL && need <= self->idx_cache_cap)) {
        return 0;
    }
    if (need > (SIZE_MAX / sizeof(PyObject*))) {
        PyErr_NoMemory();
        return -1;
    }
    const size_t old_cap = (self->idx_cache != NULL) ? self->idx_cache_cap : 0u;
    PyObject** next = (PyObject**)PyMem_RawRealloc(self->idx_cache, need * sizeof(PyObject*));
    if (next == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    self->idx_cache = next;
    for (size_t k = old_cap; k < need; ++k) {
        self->idx_cache[k] = NULL;
    }
    self->meta_alloc_count++;
    for (size_t k = old_cap; k < need; ++k) {
        PyObject* obj = PyLong_FromSize_t(k);
        if (obj == NULL) {
            self->idx_cache_cap = k;
            return -1;
        }
        self->idx_cache[k] = obj;
    }
    self->idx_cache_cap = need;
    return 0;
}

/* R2-P0-20: Strict-aliasing-clean slab growth helper (takes `void* cur_ptr` by value and returns
   replacement `void*`; NEVER type-puns typed struct pointer fields through `void**`). */
static void* scratch_ensure_array(void* cur_ptr, size_t* cap_slot,
                                  size_t need, size_t elem_size,
                                  size_t* alloc_counter, int zero_init) {
    if (need == 0u) {
        return cur_ptr;
    }
    if (need > (SIZE_MAX / elem_size)) {
        PyErr_NoMemory();
        return NULL;
    }
    const size_t bytes = need * elem_size;
    void* ptr = cur_ptr;
    if (need > *cap_slot || ptr == NULL) {
        void* next = PyMem_RawRealloc(ptr, bytes);
        if (next == NULL) {
            PyErr_NoMemory();
            return NULL;
        }
        ptr = next;
        *cap_slot = need;
        if (alloc_counter != NULL) {
            (*alloc_counter)++;
        }
    }
    if (zero_init) {
        memset(ptr, 0, bytes);
    }
    return ptr;
}

static int scratch_reserve_meta_internal(ScratchObject* self,
                                         uint32_t n_shards,
                                         uint32_t r_shards,
                                         uint32_t max_updates) {
    const size_t n = (size_t)n_shards;
    const size_t r = (size_t)r_shards;
    const size_t u = (size_t)max_updates;
    const size_t u2 = (u <= (SIZE_MAX / 2u)) ? (u * 2u) : u;
    const size_t va_need = (n >= u2) ? n : u2;
    const size_t snap_a_need = (n >= u) ? n : u;
    const size_t snap_b_need = n;
    void* next = NULL;

    if (va_need > CHEETAH_PY_STACK_MAX) {
        next = scratch_ensure_array(self->views_a, &self->views_a_cap, va_need,
                                    sizeof(Py_buffer), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->views_a = (Py_buffer*)next;
    }
    if (r > CHEETAH_PY_STACK_MAX) {
        next = scratch_ensure_array(self->views_b, &self->views_b_cap, r,
                                    sizeof(Py_buffer), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->views_b = (Py_buffer*)next;

        next = scratch_ensure_array(self->ptrs_b, &self->ptrs_b_cap, r,
                                    sizeof(void*), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->ptrs_b = (void**)next;

        next = scratch_ensure_array((void*)self->c_ptrs_b, &self->c_ptrs_b_cap, r,
                                    sizeof(const void*), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->c_ptrs_b = (const void**)next;

        next = scratch_ensure_array(self->err_idx, &self->err_idx_cap, r,
                                    sizeof(uint32_t), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->err_idx = (uint32_t*)next;
    }
    if (n > CHEETAH_PY_STACK_MAX) {
        next = scratch_ensure_array(self->ptrs_a, &self->ptrs_a_cap, n,
                                    sizeof(void*), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->ptrs_a = (void**)next;

        next = scratch_ensure_array((void*)self->c_ptrs_a, &self->c_ptrs_a_cap, n,
                                    sizeof(const void*), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->c_ptrs_a = (const void**)next;

        next = scratch_ensure_array(self->mask_a, &self->mask_a_cap, n,
                                    sizeof(uint8_t), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->mask_a = (uint8_t*)next;

        next = scratch_ensure_array(self->mask_b, &self->mask_b_cap, n,
                                    sizeof(uint8_t), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->mask_b = (uint8_t*)next;
    }
    if (u > CHEETAH_PY_STACK_MAX) {
        next = scratch_ensure_array(self->updates, &self->updates_cap, u,
                                    sizeof(CheetahParityUpdate), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->updates = (CheetahParityUpdate*)next;
    }
    if (snap_a_need > CHEETAH_PY_STACK_MAX) {
        next = scratch_ensure_array(self->snap_a, &self->snap_a_cap, snap_a_need,
                                    sizeof(PyObject*), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->snap_a = (PyObject**)next;
    }
    if (snap_b_need > CHEETAH_PY_STACK_MAX) {
        next = scratch_ensure_array(self->snap_b, &self->snap_b_cap, snap_b_need,
                                    sizeof(PyObject*), &self->meta_alloc_count, 0);
        if (next == NULL) return -1;
        self->snap_b = (PyObject**)next;
    }
    if (snap_a_need > 0u) {
        if (scratch_ensure_idx_cache(self, snap_a_need) != 0) return -1;
    }
    return 0;
}

static void Scratch_dealloc(ScratchObject* self) {
    scratch_free_meta(self);
    Py_CLEAR(self->buf);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static AlignedBufferObject* alloc_aligned_buffer_c(Py_ssize_t sz) {
    AlignedBufferObject* obj = (AlignedBufferObject*)AlignedBufferType.tp_alloc(&AlignedBufferType, 0);
    if (obj == NULL) {
        return NULL;
    }
    if (sz == 0) {
        obj->ptr = g_empty_aligned_dummy;
        obj->size = 0;
        return obj;
    }
    uint8_t* p = NULL;
    Py_BEGIN_ALLOW_THREADS
    p = (uint8_t*)cheetah_alloc_aligned((size_t)sz);
    if (p != NULL) {
        memset(p, 0, (size_t)sz);
    }
    Py_END_ALLOW_THREADS
    if (p == NULL) {
        Py_DECREF(obj);
        PyErr_NoMemory();
        return NULL;
    }
    obj->ptr = p;
    obj->size = sz;
    return obj;
}

static int Scratch_init(ScratchObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"initial_bytes", NULL};
    PyObject* init_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|O", kwlist, &init_obj)) {
        return -1;
    }
    /* R2-P0-17: Convert Python integer arg FIRST, then check/lock `in_use`! */
    Py_ssize_t sz = 0;
    if (init_obj != NULL) {
        if (parse_nonneg_ssize_strict(init_obj, &sz, "initial_bytes must be >= 0", "initial_bytes") != 0) {
            return -1;
        }
    }
    if (self->in_use) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "cannot re-initialize Scratch while in use");
        return -1;
    }
    if (self->buf != NULL && !self->buf->closed &&
        (self->buf->exports > 0 || self->buf->resizing || self->buf->writing)) {
        PyErr_SetString(PyExc_BufferError,
                        "cannot re-initialize Scratch while its AlignedBuffer has active exports or operations");
        return -1;
    }
    self->in_use = 1;
    AlignedBufferObject* new_buf = alloc_aligned_buffer_c(sz);
    self->in_use = 0;
    if (new_buf == NULL) {
        return -1;
    }
    Py_XSETREF(self->buf, new_buf);
    return 0;
}

static PyObject* Scratch_ensure(ScratchObject* self, PyObject* req_obj) {
    /* R2-P0-17: Convert Python integer arg FIRST, then check/lock `in_use`! */
    Py_ssize_t req = 0;
    if (parse_nonneg_ssize_strict(req_obj, &req, "required_bytes must be >= 0", "required_bytes") != 0) {
        return NULL;
    }
    if (self->in_use) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "cannot resize Scratch while in use");
        return NULL;
    }
    if (self->buf == NULL || self->buf->closed || req > self->buf->size) {
        if (self->buf != NULL && !self->buf->closed &&
            (self->buf->exports > 0 || self->buf->resizing || self->buf->writing)) {
            PyErr_SetString(PyExc_BufferError,
                            "cannot grow Scratch while its AlignedBuffer has active exports or operations");
            return NULL;
        }
        self->in_use = 1;
        AlignedBufferObject* new_buf = alloc_aligned_buffer_c(req);
        self->in_use = 0;
        if (new_buf == NULL) return NULL;
        Py_XSETREF(self->buf, new_buf);
    }
    Py_INCREF(self->buf);
    return (PyObject*)self->buf;
}

static PyObject* Scratch_reserve_meta(ScratchObject* self, PyObject* args) {
    PyObject* n_obj = NULL;
    PyObject* r_obj = NULL;
    PyObject* u_obj = NULL;
    if (!PyArg_ParseTuple(args, "OOO", &n_obj, &r_obj, &u_obj)) {
        return NULL;
    }
    /* R2-P0-17: Convert ALL Python integer arguments FIRST before checking `in_use`! */
    uint32_t n = 0u, r = 0u, u = 0u;
    if (parse_u32_strict(n_obj, &n, CHEETAH_MAX_SHARDS, CHEETAH_INVALID_COUNTS, "n") != 0) return NULL;
    if (parse_u32_strict(r_obj, &r, CHEETAH_MAX_SHARDS, CHEETAH_INVALID_COUNTS, "r") != 0) return NULL;
    if (parse_u32_strict(u_obj, &u, CHEETAH_MAX_SHARDS, CHEETAH_INVALID_ARGUMENT, "max_updates") != 0) return NULL;
    if (self->in_use) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "cannot reserve Scratch metadata while in use");
        return NULL;
    }
    if (scratch_reserve_meta_internal(self, n, r, u) < 0) {
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* Scratch_get_buffer(ScratchObject* self, void* closure) {
    (void)closure;
    if (self->buf == NULL) {
        Py_RETURN_NONE;
    }
    Py_INCREF(self->buf);
    return (PyObject*)self->buf;
}

static PyObject* Scratch_get_nbytes(ScratchObject* self, void* closure) {
    (void)closure;
    Py_ssize_t n = (self->buf != NULL && !self->buf->closed) ? self->buf->size : 0;
    return PyLong_FromSsize_t(n);
}

static PyObject* Scratch_get_meta_alloc_count(ScratchObject* self, void* closure) {
    (void)closure;
    return PyLong_FromSize_t(self->meta_alloc_count);
}

static PyMethodDef Scratch_methods[] = {
    {"ensure", (PyCFunction)(void (*)(void))Scratch_ensure, METH_O,
     "Ensure underlying 64B-aligned C workspace buffer has at least required_bytes."},
    {"reserve_meta", (PyCFunction)(void (*)(void))Scratch_reserve_meta, METH_VARARGS,
     "Pre-reserve per-call pointer, Py_buffer, mask, and update descriptor arrays."},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef Scratch_getset[] = {
    {"buffer", (getter)Scratch_get_buffer, NULL, "Underlying 64B-aligned AlignedBuffer.", NULL},
    {"nbytes", (getter)Scratch_get_nbytes, NULL, "Current C workspace capacity in bytes.", NULL},
    {"meta_alloc_count", (getter)Scratch_get_meta_alloc_count, NULL,
     "Number of C metadata slab allocations/reallocations performed by this Scratch.", NULL},
    {NULL, NULL, 0, NULL, NULL}
};

static PyTypeObject ScratchType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cheetah_rs._cheetah_rs._Scratch",
    .tp_doc = "Reusable 64B-aligned C workspace and per-call pointer/descriptor staging.",
    .tp_basicsize = sizeof(ScratchObject),
    .tp_itemsize = 0,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = PyType_GenericNew,
    .tp_init = (initproc)Scratch_init,
    .tp_dealloc = (destructor)Scratch_dealloc,
    .tp_methods = Scratch_methods,
    .tp_getset = Scratch_getset,
};

/* ============================================================================
   WorkspaceHolder + Metadata Allocation Helpers (Backed by _Scratch or Raw Heap)
   ============================================================================ */

typedef struct {
    Py_buffer view;
    int has_view;
    void* ptr;
    size_t size;
    int owned;
    ScratchObject* scratch;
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
    if (ws->scratch != NULL) {
        ws->scratch->in_use = 0;
        Py_DECREF(ws->scratch);
    }
    memset(ws, 0, sizeof(*ws));
}

/* Step 1 preflight: if caller passed a non-None workspace (_Scratch or WritableBuffer),
   pin PyBUF_WRITABLE and verify 64B alignment BEFORE any early-exit checks (C-5). */
static int workspace_holder_pin_caller(PyObject* ws_obj, WorkspaceHolder* ws) {
    workspace_holder_init(ws);
    if (ws_obj == NULL || ws_obj == Py_None) {
        return 0;
    }
    PyObject* buf_target = ws_obj;
    if (PyObject_TypeCheck(ws_obj, &ScratchType)) {
        ScratchObject* sc = (ScratchObject*)ws_obj;
        if (sc->in_use) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT,
                                "Scratch is already in use by another concurrent operation");
            return -1;
        }
        if (sc->buf == NULL) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "Scratch is uninitialized");
            return -1;
        }
        sc->in_use = 1;
        Py_INCREF(sc);
        ws->scratch = sc;
        buf_target = (PyObject*)sc->buf;
    }
    if (PyObject_GetBuffer(buf_target, &ws->view, PyBUF_WRITABLE) != 0) {
        workspace_holder_release(ws);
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

static void* meta_raw_calloc(size_t count, size_t elem_size) {
    if (count == 0u || elem_size == 0u) {
        return PyMem_RawMalloc(1u);
    }
    if (count > (SIZE_MAX / elem_size)) {
        PyErr_NoMemory();
        return NULL;
    }
    const size_t total = count * elem_size;
    void* p = PyMem_RawMalloc(total);
    if (p == NULL) {
        PyErr_NoMemory();
        return NULL;
    }
    memset(p, 0, total);
    return p;
}

static Py_buffer* ws_alloc_views_a(WorkspaceHolder* ws, size_t n, Py_buffer* stack_buf, int* out_heap) {
    *out_heap = 0;
    if (n <= CHEETAH_PY_STACK_MAX) return stack_buf;
    if (ws->scratch != NULL) {
        void* next = scratch_ensure_array(ws->scratch->views_a, &ws->scratch->views_a_cap,
                                          n, sizeof(Py_buffer), &ws->scratch->meta_alloc_count, 1);
        if (next == NULL) return NULL;
        ws->scratch->views_a = (Py_buffer*)next;
        return ws->scratch->views_a;
    }
    *out_heap = 1;
    return (Py_buffer*)meta_raw_calloc(n, sizeof(Py_buffer));
}

static Py_buffer* ws_alloc_views_b(WorkspaceHolder* ws, size_t n, Py_buffer* stack_buf, int* out_heap) {
    *out_heap = 0;
    if (n <= CHEETAH_PY_STACK_MAX) return stack_buf;
    if (ws->scratch != NULL) {
        void* next = scratch_ensure_array(ws->scratch->views_b, &ws->scratch->views_b_cap,
                                          n, sizeof(Py_buffer), &ws->scratch->meta_alloc_count, 1);
        if (next == NULL) return NULL;
        ws->scratch->views_b = (Py_buffer*)next;
        return ws->scratch->views_b;
    }
    *out_heap = 1;
    return (Py_buffer*)meta_raw_calloc(n, sizeof(Py_buffer));
}

static void** ws_alloc_ptrs_a(WorkspaceHolder* ws, size_t n, void** stack_buf, int* out_heap) {
    *out_heap = 0;
    if (n <= CHEETAH_PY_STACK_MAX) return stack_buf;
    if (ws->scratch != NULL) {
        void* next = scratch_ensure_array(ws->scratch->ptrs_a, &ws->scratch->ptrs_a_cap,
                                          n, sizeof(void*), &ws->scratch->meta_alloc_count, 1);
        if (next == NULL) return NULL;
        ws->scratch->ptrs_a = (void**)next;
        return ws->scratch->ptrs_a;
    }
    *out_heap = 1;
    return (void**)meta_raw_calloc(n, sizeof(void*));
}

static void** ws_alloc_ptrs_b(WorkspaceHolder* ws, size_t n, void** stack_buf, int* out_heap) {
    *out_heap = 0;
    if (n <= CHEETAH_PY_STACK_MAX) return stack_buf;
    if (ws->scratch != NULL) {
        void* next = scratch_ensure_array(ws->scratch->ptrs_b, &ws->scratch->ptrs_b_cap,
                                          n, sizeof(void*), &ws->scratch->meta_alloc_count, 1);
        if (next == NULL) return NULL;
        ws->scratch->ptrs_b = (void**)next;
        return ws->scratch->ptrs_b;
    }
    *out_heap = 1;
    return (void**)meta_raw_calloc(n, sizeof(void*));
}

static const void** ws_alloc_c_ptrs_a(WorkspaceHolder* ws, size_t n, const void** stack_buf, int* out_heap) {
    *out_heap = 0;
    if (n <= CHEETAH_PY_STACK_MAX) return stack_buf;
    if (ws->scratch != NULL) {
        void* next = scratch_ensure_array((void*)ws->scratch->c_ptrs_a, &ws->scratch->c_ptrs_a_cap,
                                          n, sizeof(const void*), &ws->scratch->meta_alloc_count, 1);
        if (next == NULL) return NULL;
        ws->scratch->c_ptrs_a = (const void**)next;
        return ws->scratch->c_ptrs_a;
    }
    *out_heap = 1;
    return (const void**)meta_raw_calloc(n, sizeof(const void*));
}

static const void** ws_alloc_c_ptrs_b(WorkspaceHolder* ws, size_t n, const void** stack_buf, int* out_heap) {
    *out_heap = 0;
    if (n <= CHEETAH_PY_STACK_MAX) return stack_buf;
    if (ws->scratch != NULL) {
        void* next = scratch_ensure_array((void*)ws->scratch->c_ptrs_b, &ws->scratch->c_ptrs_b_cap,
                                          n, sizeof(const void*), &ws->scratch->meta_alloc_count, 1);
        if (next == NULL) return NULL;
        ws->scratch->c_ptrs_b = (const void**)next;
        return ws->scratch->c_ptrs_b;
    }
    *out_heap = 1;
    return (const void**)meta_raw_calloc(n, sizeof(const void*));
}

static uint8_t* ws_alloc_mask_a(WorkspaceHolder* ws, size_t n, uint8_t* stack_buf, int* out_heap) {
    *out_heap = 0;
    if (n <= CHEETAH_PY_STACK_MAX) {
        memset(stack_buf, 0, n);
        return stack_buf;
    }
    if (ws->scratch != NULL) {
        void* next = scratch_ensure_array(ws->scratch->mask_a, &ws->scratch->mask_a_cap,
                                          n, sizeof(uint8_t), &ws->scratch->meta_alloc_count, 1);
        if (next == NULL) return NULL;
        ws->scratch->mask_a = (uint8_t*)next;
        return ws->scratch->mask_a;
    }
    *out_heap = 1;
    return (uint8_t*)meta_raw_calloc(n, sizeof(uint8_t));
}

static uint8_t* ws_alloc_mask_b(WorkspaceHolder* ws, size_t n, uint8_t* stack_buf, int* out_heap) {
    *out_heap = 0;
    if (n <= CHEETAH_PY_STACK_MAX) {
        memset(stack_buf, 0, n);
        return stack_buf;
    }
    if (ws->scratch != NULL) {
        void* next = scratch_ensure_array(ws->scratch->mask_b, &ws->scratch->mask_b_cap,
                                          n, sizeof(uint8_t), &ws->scratch->meta_alloc_count, 1);
        if (next == NULL) return NULL;
        ws->scratch->mask_b = (uint8_t*)next;
        return ws->scratch->mask_b;
    }
    *out_heap = 1;
    return (uint8_t*)meta_raw_calloc(n, sizeof(uint8_t));
}

static uint32_t* ws_alloc_err_idx(WorkspaceHolder* ws, size_t n, uint32_t* stack_buf, int* out_heap) {
    *out_heap = 0;
    if (n <= CHEETAH_PY_STACK_MAX) return stack_buf;
    if (ws->scratch != NULL) {
        void* next = scratch_ensure_array(ws->scratch->err_idx, &ws->scratch->err_idx_cap,
                                          n, sizeof(uint32_t), &ws->scratch->meta_alloc_count, 1);
        if (next == NULL) return NULL;
        ws->scratch->err_idx = (uint32_t*)next;
        return ws->scratch->err_idx;
    }
    *out_heap = 1;
    return (uint32_t*)meta_raw_calloc(n, sizeof(uint32_t));
}

static CheetahParityUpdate* ws_alloc_updates(WorkspaceHolder* ws, size_t n,
                                             CheetahParityUpdate* stack_buf, int* out_heap) {
    *out_heap = 0;
    if (n <= CHEETAH_PY_STACK_MAX) return stack_buf;
    if (ws->scratch != NULL) {
        void* next = scratch_ensure_array(ws->scratch->updates, &ws->scratch->updates_cap,
                                          n, sizeof(CheetahParityUpdate), &ws->scratch->meta_alloc_count, 1);
        if (next == NULL) return NULL;
        ws->scratch->updates = (CheetahParityUpdate*)next;
        return ws->scratch->updates;
    }
    *out_heap = 1;
    return (CheetahParityUpdate*)meta_raw_calloc(n, sizeof(CheetahParityUpdate));
}

/* ============================================================================
   Sequence Snapshot Helper (Immune to Reentrant __buffer__ List Mutation)
   ============================================================================ */

typedef struct {
    PyObject* stack_items[CHEETAH_PY_STACK_MAX];
    PyObject* heap_tuple;
    PyObject** raw_items;
    PyObject** items;
    uint32_t count;
    int owns_item_refs;
} SeqSnapshot;

static void seq_snapshot_init(SeqSnapshot* snap) {
    memset(snap, 0, sizeof(*snap));
}

static void seq_snapshot_release(SeqSnapshot* snap) {
    if (snap->owns_item_refs && snap->items != NULL) {
        for (uint32_t i = 0u; i < snap->count; ++i) {
            Py_XDECREF(snap->items[i]);
            snap->items[i] = NULL;
        }
    }
    if (snap->raw_items != NULL) {
        PyMem_RawFree(snap->raw_items);
    }
    Py_XDECREF(snap->heap_tuple);
    memset(snap, 0, sizeof(*snap));
}

static int seq_snapshot_check_len(Py_ssize_t n, uint32_t expected_count,
                                  int exact_count, uint32_t max_count,
                                  CheetahResult count_err, const char* name) {
    if (n < 0 || (exact_count && (uint64_t)n != (uint64_t)expected_count) ||
        (!exact_count && (uint64_t)n > (uint64_t)max_count)) {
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
    return 0;
}

static PyObject** seq_snapshot_alloc_slots(SeqSnapshot* snap, uint32_t cnt,
                                           WorkspaceHolder* ws, int scratch_slot) {
    if (cnt <= CHEETAH_PY_STACK_MAX) {
        return snap->stack_items;
    }
    if (ws != NULL && ws->scratch != NULL && (scratch_slot == 0 || scratch_slot == 1)) {
        ScratchObject* sc = ws->scratch;
        if (scratch_slot == 0) {
            void* next = scratch_ensure_array(sc->snap_a, &sc->snap_a_cap,
                                              (size_t)cnt, sizeof(PyObject*), &sc->meta_alloc_count, 0);
            if (next == NULL) return NULL;
            sc->snap_a = (PyObject**)next;
            return sc->snap_a;
        }
        void* next = scratch_ensure_array(sc->snap_b, &sc->snap_b_cap,
                                          (size_t)cnt, sizeof(PyObject*), &sc->meta_alloc_count, 0);
        if (next == NULL) return NULL;
        sc->snap_b = (PyObject**)next;
        return sc->snap_b;
    }
    PyObject** raw = (PyObject**)meta_raw_calloc((size_t)cnt, sizeof(PyObject*));
    if (raw == NULL) return NULL;
    snap->raw_items = raw;
    return raw;
}

static PyObject* seq_getitem_cached_index(PyObject* seq_obj, uint32_t idx,
                                          WorkspaceHolder* ws, CheetahModState* mod_st) {
    PyObject* cached = NULL;
    if (ws != NULL && ws->scratch != NULL && (size_t)idx < ws->scratch->idx_cache_cap) {
        cached = ws->scratch->idx_cache[idx];
    } else if (mod_st != NULL && (size_t)idx < CHEETAH_MOD_IDX_CACHE_LEN) {
        cached = mod_st->idx_cache[idx];
    }
    if (cached != NULL) {
        Py_INCREF(cached);
        PyObject* elem = PyObject_GetItem(seq_obj, cached);
        Py_DECREF(cached);
        return elem;
    }
    PyObject* tmp_idx = PyLong_FromUnsignedLong((unsigned long)idx);
    if (tmp_idx == NULL) {
        return NULL;
    }
    PyObject* elem = PyObject_GetItem(seq_obj, tmp_idx);
    Py_DECREF(tmp_idx);
    return elem;
}

static int seq_snapshot_acquire_ws_ex(PyObject* seq_obj, uint32_t expected_count,
                                      int exact_count, uint32_t max_count,
                                      CheetahResult count_err, const char* name,
                                      WorkspaceHolder* ws, int scratch_slot,
                                      int reject_memoryview, SeqSnapshot* snap) {
    seq_snapshot_init(snap);
    if (PyBytes_Check(seq_obj) || PyByteArray_Check(seq_obj) ||
        PyUnicode_Check(seq_obj) || (reject_memoryview && PyMemoryView_Check(seq_obj))) {
        char msg[128];
        snprintf(msg, sizeof(msg), "%s must be a sequence, not a single bytes/str/memoryview buffer", name);
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, msg);
        return -1;
    }
    if (!reject_memoryview && PyMemoryView_Check(seq_obj)) {
        const Py_buffer* mvb = PyMemoryView_GET_BUFFER(seq_obj);
        if (mvb->ndim != 1) {
            char msg[128];
            snprintf(msg, sizeof(msg), "%s memoryview must be 1-dimensional", name);
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, msg);
            return -1;
        }
    }

    /* R3-P0-02 & R3-P0-17: Restrict direct ob_item access strictly to exact built-in tuple and list
       (`PyTuple_CheckExact` / `PyList_CheckExact`); route list/tuple subclasses and custom Sequence
       containers through the sequence protocol using pre-reserved PyLong index objects (0 boxing allocs!). */
    if (PyTuple_CheckExact(seq_obj)) {
        const Py_ssize_t n = PyTuple_GET_SIZE(seq_obj);
        if (seq_snapshot_check_len(n, expected_count, exact_count, max_count, count_err, name) != 0) {
            return -1;
        }
        Py_INCREF(seq_obj);
        snap->heap_tuple = seq_obj;
        snap->count = (uint32_t)n;
        snap->items = (n > 0) ? &PyTuple_GET_ITEM(seq_obj, 0) : snap->stack_items;
        snap->owns_item_refs = 0;
        return 0;
    }

    if (PyList_CheckExact(seq_obj)) {
        const Py_ssize_t n = PyList_GET_SIZE(seq_obj);
        if (seq_snapshot_check_len(n, expected_count, exact_count, max_count, count_err, name) != 0) {
            return -1;
        }
        const uint32_t cnt = (uint32_t)n;
        PyObject** dst = seq_snapshot_alloc_slots(snap, cnt, ws, scratch_slot);
        if (dst == NULL) return -1;
        PyObject** src = PySequence_Fast_ITEMS(seq_obj);
        for (uint32_t i = 0u; i < cnt; ++i) {
            dst[i] = src[i];
            Py_INCREF(dst[i]);
        }
        snap->count = cnt;
        snap->items = dst;
        snap->owns_item_refs = 1;
        return 0;
    }

    if (PySequence_Check(seq_obj) && !PyDict_Check(seq_obj)) {
        const Py_ssize_t n = PySequence_Size(seq_obj);
        if (n >= 0) {
            if (seq_snapshot_check_len(n, expected_count, exact_count, max_count, count_err, name) != 0) {
                return -1;
            }
            const uint32_t cnt = (uint32_t)n;
            if (ws != NULL && ws->scratch != NULL && (size_t)cnt > ws->scratch->idx_cache_cap) {
                if (scratch_ensure_idx_cache(ws->scratch, (size_t)cnt) != 0) {
                    return -1;
                }
            }
            PyObject** dst = seq_snapshot_alloc_slots(snap, cnt, ws, scratch_slot);
            if (dst == NULL) return -1;
            snap->items = dst;
            snap->owns_item_refs = 1;
            CheetahModState* mod_st = get_mod_state();
            for (uint32_t i = 0u; i < cnt; ++i) {
                PyObject* elem = seq_getitem_cached_index(seq_obj, i, ws, mod_st);
                if (elem == NULL) {
                    snap->count = i;
                    seq_snapshot_release(snap);
                    return -1;
                }
                dst[i] = elem;
            }
            snap->count = cnt;
            return 0;
        }
        if (!PyErr_ExceptionMatches(PyExc_TypeError)) {
            return -1;
        }
        PyErr_Clear();
    }

    PyObject* fast = PySequence_Fast(seq_obj, "expected a sequence");
    if (fast == NULL) {
        return -1;
    }
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
    if (seq_snapshot_check_len(n, expected_count, exact_count, max_count, count_err, name) != 0) {
        Py_DECREF(fast);
        return -1;
    }
    const uint32_t cnt = (uint32_t)n;
    PyObject** dst = seq_snapshot_alloc_slots(snap, cnt, ws, scratch_slot);
    if (dst == NULL) {
        Py_DECREF(fast);
        return -1;
    }
    PyObject** src = PySequence_Fast_ITEMS(fast);
    for (uint32_t i = 0u; i < cnt; ++i) {
        dst[i] = src[i];
        Py_INCREF(dst[i]);
    }
    Py_DECREF(fast);
    snap->count = cnt;
    snap->items = dst;
    snap->owns_item_refs = 1;
    return 0;
}

static int seq_snapshot_acquire_ws(PyObject* seq_obj, uint32_t expected_count,
                                   int exact_count, uint32_t max_count,
                                   CheetahResult count_err, const char* name,
                                   WorkspaceHolder* ws, int scratch_slot,
                                   SeqSnapshot* snap) {
    return seq_snapshot_acquire_ws_ex(seq_obj, expected_count, exact_count, max_count,
                                      count_err, name, ws, scratch_slot, 1, snap);
}

/* ============================================================================
   _ThreadPool: Reference-Counted Shared CheetahThreadPool (C-30, W4-P0-19, W4-P1-19)
   ============================================================================ */

typedef struct {
    PyObject_HEAD
    CheetahThreadPool* pool;
    size_t active_plans;
    int closing;
    cheetah_pid_t owner_pid;
} ThreadPoolObject;

static PyTypeObject ThreadPoolType;

static int thread_pool_is_foreign_fork(const ThreadPoolObject* self) {
#if !defined(_WIN32)
    return self->owner_pid != cheetah_current_pid();
#else
    (void)self;
    return 0;
#endif
}

static void thread_pool_maybe_destroy(ThreadPoolObject* self) {
    if (self->closing && self->active_plans == 0u && self->pool != NULL) {
        CheetahThreadPool* raw = self->pool;
        self->pool = NULL;
        if (thread_pool_is_foreign_fork(self)) {
            /* W4-P1-19: NEVER join/destroy inherited parent-PID OS worker threads after fork(). */
            return;
        }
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

    const cheetah_pid_t creator_pid = cheetah_current_pid();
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
    self->owner_pid = creator_pid;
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
    if (thread_pool_is_foreign_fork(self)) {
        raise_cheetah_error(
            CHEETAH_INVALID_ARGUMENT,
            "inherited ThreadPool cannot be used after os.fork(); create a new ThreadPool in the child");
        return NULL;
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
   _Plan: Immutable Lock-Free CheetahPlan Wrapper (CHEETAH_2.0, W4-P0-19, W4-P1-19)
   ============================================================================ */

typedef struct {
    PyObject_HEAD
    CheetahPlan* plan;
    ThreadPoolObject* pool_ref;
    size_t active_ops;
    int closing;
    int is_threaded;
    cheetah_pid_t owner_pid;
    uint32_t k;
    uint32_t r;
    size_t granularity;
} PlanObject;

static PyTypeObject PlanType;

static int plan_is_foreign_threaded_fork(const PlanObject* self) {
#if !defined(_WIN32)
    return self->is_threaded && (self->owner_pid != cheetah_current_pid());
#else
    (void)self;
    return 0;
#endif
}

static void plan_maybe_destroy_locked(PlanObject* self) {
    if (!self->closing || self->active_ops != 0u) {
        return;
    }
    /* R2-P0-19: Atomically detach BOTH `self->plan` AND `self->pool_ref` into locals while
       holding the GIL BEFORE releasing the GIL for `cheetah_plan_destroy(p)` so a second
       concurrent `Plan.close()` cannot release the pool lease mid-destroy! */
    CheetahPlan* p = self->plan;
    ThreadPoolObject* tp = self->pool_ref;
    self->plan = NULL;
    self->pool_ref = NULL;

    if (p != NULL && !plan_is_foreign_threaded_fork(self)) {
        Py_BEGIN_ALLOW_THREADS
        cheetah_plan_destroy(p);
        Py_END_ALLOW_THREADS
    }
    if (tp != NULL) {
        if (tp->active_plans > 0u) {
            tp->active_plans--;
        }
        thread_pool_maybe_destroy(tp);
        Py_DECREF(tp);
    }
}

static void Plan_dealloc(PlanObject* self) {
    self->closing = 1;
    plan_maybe_destroy_locked(self);
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static int ensure_plan_open(const PlanObject* self) {
    if (self->closing || self->plan == NULL) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "Plan is closed");
        return -1;
    }
    if (plan_is_foreign_threaded_fork(self)) {
        raise_cheetah_error(
            CHEETAH_INVALID_ARGUMENT,
            "inherited threaded Plan cannot be used after os.fork(); create a new Plan in the child");
        return -1;
    }
    return 0;
}

static int plan_acquire_op(PlanObject* self, CheetahPlan** out_plan) {
    if (ensure_plan_open(self) != 0) {
        return -1;
    }
    self->active_ops++;
    *out_plan = self->plan;
    return 0;
}

static void plan_release_op(PlanObject* self) {
    if (self->active_ops > 0u) {
        self->active_ops--;
    }
    if (self->closing && self->active_ops == 0u) {
        plan_maybe_destroy_locked(self);
    }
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

    const cheetah_pid_t creator_pid = cheetah_current_pid();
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
        if (thread_pool_is_foreign_fork(tp)) {
            raise_cheetah_error(
                CHEETAH_INVALID_ARGUMENT,
                "inherited ThreadPool cannot be used after os.fork(); create a new ThreadPool in the child");
            return NULL;
        }
        opts.pool = tp->pool;
        /* W4-P0-19: Retain ThreadPool + increment active_plans BEFORE releasing GIL! */
        Py_INCREF(tp);
        tp->active_plans++;
    }

    CheetahPlan* raw_plan = NULL;
    CheetahResult rc = CHEETAH_INTERNAL_ERROR;
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_create(k_u32, r_u32, &opts, &raw_plan);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        if (tp != NULL) {
            if (tp->active_plans > 0u) tp->active_plans--;
            thread_pool_maybe_destroy(tp);
            Py_DECREF(tp);
        }
        raise_cheetah_error(rc, "cheetah_plan_create failed");
        return NULL;
    }

    PlanObject* self = (PlanObject*)type->tp_alloc(type, 0);
    if (self == NULL) {
        cheetah_plan_destroy(raw_plan);
        if (tp != NULL) {
            if (tp->active_plans > 0u) tp->active_plans--;
            thread_pool_maybe_destroy(tp);
            Py_DECREF(tp);
        }
        return NULL;
    }
    const uint32_t resolved_threads = cheetah_plan_num_threads(raw_plan);
    self->plan = raw_plan;
    self->pool_ref = tp;
    self->active_ops = 0u;
    self->closing = 0;
    self->is_threaded = (tp != NULL || resolved_threads > 1u || opts.num_threads > 1u) ? 1 : 0;
    self->owner_pid = creator_pid;
    self->k = cheetah_plan_original_count(raw_plan);
    self->r = cheetah_plan_recovery_count(raw_plan);
    const size_t gran = cheetah_plan_granularity(raw_plan);
    self->granularity = (gran > 0u) ? gran : 1u;
    return (PyObject*)self;
}

static PyObject* Plan_close(PlanObject* self, PyObject* ignored) {
    (void)ignored;
    self->closing = 1;
    plan_maybe_destroy_locked(self);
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
    if (self->closing || self->plan == NULL) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

static int ensure_not_forked_before_c(const PlanObject* self) {
    if (plan_is_foreign_threaded_fork(self)) {
        raise_cheetah_error(
            CHEETAH_INVALID_ARGUMENT,
            "inherited threaded Plan cannot be used after os.fork(); create a new Plan in the child");
        return -1;
    }
    return 0;
}

/* --- scratch_bytes(shard_bytes, op_mask=CHEETAH_OP_ALL, max_updates=0) --- */
static PyObject* Plan_scratch_bytes(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"shard_bytes", "op_mask", "max_updates"};
    PyObject* vals[3] = {NULL, NULL, NULL};
    if (parse_fastcall_args(args, nargs, kwnames, "scratch_bytes", params, 1, 3, vals) != 0) {
        return NULL;
    }
    PyObject* sb_obj = vals[0];
    PyObject* op_obj = vals[1];
    PyObject* mu_obj = vals[2];

    /* Mirror native C cheetah_plan_scratch_bytes validation order: op_mask & max_updates BEFORE shard_bytes. */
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
    if (op_mask == 0u || (op_mask & ~CHEETAH_OP_ALL) != 0u) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "invalid op_mask");
        return NULL;
    }
    if ((op_mask & CHEETAH_OP_UPDATE) != 0u && max_updates > self->k) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "max_updates exceeds original_count");
        return NULL;
    }
    size_t sb = 0u;
    if (parse_shard_bytes_gran(sb_obj, self->granularity, &sb) != 0) return NULL;

    /* R2-P0-21: Re-check open + creator_pid and acquire an `active_ops` lease AFTER all Python
       `__index__` conversions so reentrant `plan.close()` or `os.fork()` cannot UAF `self->plan`! */
    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) {
        return NULL;
    }
    size_t out_bytes = 0u;
    CheetahResult rc = CHEETAH_INTERNAL_ERROR;
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_scratch_bytes(raw_plan, sb, op_mask, max_updates, &out_bytes);
    Py_END_ALLOW_THREADS
    plan_release_op(self);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes failed");
        return NULL;
    }
    return PyLong_FromSize_t(out_bytes);
}

/* --- encode_into(data_shards, parity_out, workspace=None) --- */
static PyObject* Plan_encode_into(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"data_shards", "parity_out", "workspace"};
    PyObject* vals[3] = {NULL, NULL, Py_None};
    if (parse_fastcall_args(args, nargs, kwnames, "encode_into", params, 2, 3, vals) != 0) {
        return NULL;
    }
    PyObject* data_obj = vals[0];
    PyObject* parity_obj = vals[1];
    PyObject* ws_obj = vals[2];

    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;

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
    int free_dviews = 0, free_pviews = 0, free_dptrs = 0, free_pptrs = 0;
    uint32_t n_dviews = 0u, n_pviews = 0u;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire_ws(data_obj, K, 1, K, CHEETAH_INVALID_COUNTS, "data_shards", &ws, 0, &data_snap) != 0) goto cleanup;
    if (seq_snapshot_acquire_ws(parity_obj, R, 1, R, CHEETAH_INVALID_COUNTS, "parity_out", &ws, 1, &par_snap) != 0) goto cleanup;

    dviews = ws_alloc_views_a(&ws, K, st_dviews, &free_dviews);
    dptrs = ws_alloc_c_ptrs_a(&ws, K, st_dptrs, &free_dptrs);
    if (!dviews || !dptrs) goto cleanup;
    if (R > 0u) {
        pviews = ws_alloc_views_b(&ws, R, st_pviews, &free_pviews);
        pptrs = ws_alloc_ptrs_b(&ws, R, st_pptrs, &free_pptrs);
        if (!pviews || !pptrs) goto cleanup;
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

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(raw_plan, shard_bytes, CHEETAH_OP_ENCODE, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(ENCODE) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;
    if (ensure_not_forked_before_c(self) != 0) goto cleanup;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_encode(raw_plan, shard_bytes, dptrs, (R > 0u) ? pptrs : NULL, ws.ptr, ws.size);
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
    if (free_dviews) PyMem_RawFree(dviews);
    if (free_dptrs) PyMem_RawFree((void*)dptrs);
    if (free_pviews) PyMem_RawFree(pviews);
    if (free_pptrs) PyMem_RawFree(pptrs);
    seq_snapshot_release(&par_snap);
    seq_snapshot_release(&data_snap);
    workspace_holder_release(&ws);
    plan_release_op(self);
    return ret;
}

/* --- encode_bytes(data_shards, workspace=None) -> list[bytes] --- */
static PyObject* Plan_encode_bytes(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"data_shards", "workspace"};
    PyObject* vals[2] = {NULL, Py_None};
    if (parse_fastcall_args(args, nargs, kwnames, "encode_bytes", params, 1, 2, vals) != 0) {
        return NULL;
    }
    PyObject* data_obj = vals[0];
    PyObject* ws_obj = vals[1];

    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;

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
    int free_dviews = 0, free_dptrs = 0, free_pptrs = 0;
    uint32_t n_dviews = 0u;
    PyObject* out_list = NULL;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire_ws(data_obj, K, 1, K, CHEETAH_INVALID_COUNTS, "data_shards", &ws, 0, &data_snap) != 0) goto cleanup;

    dviews = ws_alloc_views_a(&ws, K, st_dviews, &free_dviews);
    dptrs = ws_alloc_c_ptrs_a(&ws, K, st_dptrs, &free_dptrs);
    if (!dviews || !dptrs) goto cleanup;
    if (R > 0u) {
        pptrs = ws_alloc_ptrs_b(&ws, R, st_pptrs, &free_pptrs);
        if (!pptrs) goto cleanup;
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

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(raw_plan, shard_bytes, CHEETAH_OP_ENCODE, 0u, &req_ws);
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
    if (ensure_not_forked_before_c(self) != 0) goto cleanup;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_encode(raw_plan, shard_bytes, dptrs, (R > 0u) ? pptrs : NULL, ws.ptr, ws.size);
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
    if (free_dviews) PyMem_RawFree(dviews);
    if (free_dptrs) PyMem_RawFree((void*)dptrs);
    if (free_pptrs) PyMem_RawFree(pptrs);
    seq_snapshot_release(&data_snap);
    workspace_holder_release(&ws);
    plan_release_op(self);
    return ret;
}

/* --- verify(data_shards, parity_shards, workspace=None) -> bool (C-33) --- */
static PyObject* Plan_verify(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"data_shards", "parity_shards", "workspace"};
    PyObject* vals[3] = {NULL, NULL, Py_None};
    if (parse_fastcall_args(args, nargs, kwnames, "verify", params, 2, 3, vals) != 0) {
        return NULL;
    }
    PyObject* data_obj = vals[0];
    PyObject* parity_obj = vals[1];
    PyObject* ws_obj = vals[2];

    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;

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
    int free_dviews = 0, free_pviews = 0, free_dptrs = 0, free_pptrs = 0;
    uint32_t n_dviews = 0u, n_pviews = 0u;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire_ws(data_obj, K, 1, K, CHEETAH_INVALID_COUNTS, "data_shards", &ws, 0, &data_snap) != 0) goto cleanup;
    if (seq_snapshot_acquire_ws(parity_obj, R, 1, R, CHEETAH_INVALID_COUNTS, "parity_shards", &ws, 1, &par_snap) != 0) goto cleanup;

    dviews = ws_alloc_views_a(&ws, K, st_dviews, &free_dviews);
    dptrs = ws_alloc_c_ptrs_a(&ws, K, st_dptrs, &free_dptrs);
    if (!dviews || !dptrs) goto cleanup;
    if (R > 0u) {
        pviews = ws_alloc_views_b(&ws, R, st_pviews, &free_pviews);
        pptrs = ws_alloc_c_ptrs_b(&ws, R, st_pptrs, &free_pptrs);
        if (!pviews || !pptrs) goto cleanup;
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

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(raw_plan, shard_bytes, CHEETAH_OP_VERIFY, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(VERIFY) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    uint8_t valid = 0u;
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_verify(raw_plan, shard_bytes, dptrs, pptrs, &valid, ws.ptr, ws.size);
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
    if (free_dviews) PyMem_RawFree(dviews);
    if (free_dptrs) PyMem_RawFree((void*)dptrs);
    if (free_pviews) PyMem_RawFree(pviews);
    if (free_pptrs) PyMem_RawFree((void*)pptrs);
    seq_snapshot_release(&par_snap);
    seq_snapshot_release(&data_snap);
    workspace_holder_release(&ws);
    plan_release_op(self);
    return ret;
}

/* Helper to parse erased mask (or infer from shards[i] is None when erased_obj is None). */
static int parse_erased_mask(PyObject* erased_obj, const SeqSnapshot* shards_snap,
                             uint32_t N, WorkspaceHolder* ws,
                             uint8_t* erased_out, uint32_t* out_missing) {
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
    if (seq_snapshot_acquire_ws_ex(erased_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "erased", ws, 1, 0, &er_snap) != 0) {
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
static PyObject* Plan_recover_into(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"shards", "erased", "flags", "shard_bytes", "workspace"};
    PyObject* vals[5] = {NULL, NULL, NULL, Py_None, Py_None};
    if (parse_fastcall_args(args, nargs, kwnames, "recover_into", params, 2, 5, vals) != 0) {
        return NULL;
    }
    PyObject* shards_obj = vals[0];
    PyObject* erased_obj = vals[1];
    PyObject* flags_obj = vals[2];
    PyObject* sb_obj = vals[3];
    PyObject* ws_obj = vals[4];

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

    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const uint32_t N = K + R;
    SeqSnapshot sh_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&sh_snap);
    workspace_holder_init(&ws);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_has_view[CHEETAH_PY_STACK_MAX];
    uint8_t st_erased[CHEETAH_PY_STACK_MAX];
    void* st_ptrs[CHEETAH_PY_STACK_MAX];

    Py_buffer* views = NULL;
    uint8_t* has_view = NULL;
    uint8_t* erased = NULL;
    void** ptrs = NULL;
    int free_views = 0, free_has_view = 0, free_erased = 0, free_ptrs = 0;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    views = ws_alloc_views_a(&ws, N, st_views, &free_views);
    has_view = ws_alloc_mask_a(&ws, N, st_has_view, &free_has_view);
    erased = ws_alloc_mask_b(&ws, N, st_erased, &free_erased);
    ptrs = ws_alloc_ptrs_a(&ws, N, st_ptrs, &free_ptrs);
    if (!views || !has_view || !erased || !ptrs) goto cleanup;

    if (seq_snapshot_acquire_ws(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &ws, 0, &sh_snap) != 0) goto cleanup;
    uint32_t missing = 0u;
    if (parse_erased_mask(erased_obj, &sh_snap, N, &ws, erased, &missing) != 0) goto cleanup;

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

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(raw_plan, shard_bytes, CHEETAH_OP_RECOVER, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(RECOVER) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;
    if (ensure_not_forked_before_c(self) != 0) goto cleanup;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_recover(raw_plan, shard_bytes, ptrs, erased, (flags & ~CHEETAH_FLAG_PREVALIDATED), ws.ptr, ws.size);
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
    if (free_views) PyMem_RawFree(views);
    if (free_has_view) PyMem_RawFree(has_view);
    if (free_erased) PyMem_RawFree(erased);
    if (free_ptrs) PyMem_RawFree(ptrs);
    seq_snapshot_release(&sh_snap);
    workspace_holder_release(&ws);
    plan_release_op(self);
    return ret;
}

/* --- recover_bytes(shards, erased=None, recover_all=False, workspace=None) -> list[bytes] --- */
static PyObject* Plan_recover_bytes(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"shards", "erased", "recover_all", "workspace"};
    PyObject* vals[4] = {NULL, Py_None, NULL, Py_None};
    if (parse_fastcall_args(args, nargs, kwnames, "recover_bytes", params, 1, 4, vals) != 0) {
        return NULL;
    }
    PyObject* shards_obj = vals[0];
    PyObject* erased_obj = vals[1];
    int recover_all = 0;
    if (vals[2] != NULL) {
        recover_all = PyObject_IsTrue(vals[2]);
        if (recover_all < 0) return NULL;
    }
    PyObject* ws_obj = vals[3];

    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;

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

    Py_buffer* views = NULL;
    uint8_t* has_view = NULL;
    uint8_t* erased = NULL;
    void** ptrs = NULL;
    int free_views = 0, free_has_view = 0, free_erased = 0, free_ptrs = 0;
    PyObject* out_list = NULL;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    views = ws_alloc_views_a(&ws, N, st_views, &free_views);
    has_view = ws_alloc_mask_a(&ws, N, st_has_view, &free_has_view);
    erased = ws_alloc_mask_b(&ws, N, st_erased, &free_erased);
    ptrs = ws_alloc_ptrs_a(&ws, N, st_ptrs, &free_ptrs);
    if (!views || !has_view || !erased || !ptrs) goto cleanup;

    if (seq_snapshot_acquire_ws(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &ws, 0, &sh_snap) != 0) goto cleanup;
    uint32_t missing = 0u;
    if (parse_erased_mask(erased_obj, &sh_snap, N, &ws, erased, &missing) != 0) goto cleanup;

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

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(raw_plan, shard_bytes, CHEETAH_OP_RECOVER, 0u, &req_ws);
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
        } else if (PyBytes_CheckExact(sh_snap.items[i])) {
            b = sh_snap.items[i];
            Py_INCREF(b);
        } else {
            b = PyBytes_FromStringAndSize((const char*)views[i].buf, (Py_ssize_t)shard_bytes);
            if (b == NULL) goto cleanup;
        }
        PyList_SET_ITEM(out_list, (Py_ssize_t)i, b);
    }

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    const uint32_t flags = recover_all ? CHEETAH_RECOVER_ALL : CHEETAH_RECOVER_DATA_ONLY;
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_recover(raw_plan, shard_bytes, ptrs, erased, (flags & ~CHEETAH_FLAG_PREVALIDATED), ws.ptr, ws.size);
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
    if (free_views) PyMem_RawFree(views);
    if (free_has_view) PyMem_RawFree(has_view);
    if (free_erased) PyMem_RawFree(erased);
    if (free_ptrs) PyMem_RawFree(ptrs);
    seq_snapshot_release(&sh_snap);
    workspace_holder_release(&ws);
    plan_release_op(self);
    return ret;
}

/* --- locate(shards, erased=None, max_locations=None, workspace=None) (C-5, C-29) --- */
static PyObject* Plan_locate(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"shards", "erased", "max_locations", "workspace"};
    PyObject* vals[4] = {NULL, Py_None, Py_None, Py_None};
    if (parse_fastcall_args(args, nargs, kwnames, "locate", params, 1, 4, vals) != 0) {
        return NULL;
    }
    PyObject* shards_obj = vals[0];
    PyObject* erased_obj = vals[1];
    PyObject* ml_obj = vals[2];
    PyObject* ws_obj = vals[3];

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const uint32_t N = K + R;
    uint32_t max_loc = 0u;
    if (parse_max_locations_strict(ml_obj, R, &max_loc) != 0) return NULL;

    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;

    SeqSnapshot sh_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&sh_snap);
    workspace_holder_init(&ws);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_has_view[CHEETAH_PY_STACK_MAX];
    uint8_t st_erased[CHEETAH_PY_STACK_MAX];
    const void* st_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_idx[CHEETAH_PY_STACK_MAX];

    Py_buffer* views = NULL;
    uint8_t* has_view = NULL;
    uint8_t* erased = NULL;
    const void** ptrs = NULL;
    uint32_t* err_idx = st_idx;
    int free_views = 0, free_has_view = 0, free_erased = 0, free_ptrs = 0, free_err_idx = 0;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    views = ws_alloc_views_a(&ws, N, st_views, &free_views);
    has_view = ws_alloc_mask_a(&ws, N, st_has_view, &free_has_view);
    erased = ws_alloc_mask_b(&ws, N, st_erased, &free_erased);
    ptrs = ws_alloc_c_ptrs_a(&ws, N, st_ptrs, &free_ptrs);
    if (!views || !has_view || !erased || !ptrs) goto cleanup;
    if (max_loc > 0u) {
        err_idx = ws_alloc_err_idx(&ws, max_loc, st_idx, &free_err_idx);
        if (!err_idx) goto cleanup;
    }

    if (seq_snapshot_acquire_ws(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &ws, 0, &sh_snap) != 0) goto cleanup;
    uint32_t missing = 0u;
    if (parse_erased_mask(erased_obj, &sh_snap, N, &ws, erased, &missing) != 0) goto cleanup;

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

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(raw_plan, shard_bytes, CHEETAH_OP_LOCATE, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(LOCATE) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    CheetahErrorReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.error_indices = (max_loc > 0u) ? err_idx : NULL;
    rep.max_locations = max_loc;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_locate(raw_plan, shard_bytes, ptrs, erased, &rep, ws.ptr, ws.size);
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
    if (free_views) PyMem_RawFree(views);
    if (free_has_view) PyMem_RawFree(has_view);
    if (free_erased) PyMem_RawFree(erased);
    if (free_ptrs) PyMem_RawFree((void*)ptrs);
    if (free_err_idx) PyMem_RawFree(err_idx);
    seq_snapshot_release(&sh_snap);
    workspace_holder_release(&ws);
    plan_release_op(self);
    return ret;
}

/* --- correct_into(shards, erased=None, flags=0, max_locations=None, shard_bytes=None, workspace=None) --- */
static PyObject* Plan_correct_into(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {
        "shards", "erased", "flags", "max_locations", "shard_bytes", "workspace"
    };
    PyObject* vals[6] = {NULL, Py_None, NULL, Py_None, Py_None, Py_None};
    if (parse_fastcall_args(args, nargs, kwnames, "correct_into", params, 1, 6, vals) != 0) {
        return NULL;
    }
    PyObject* shards_obj = vals[0];
    PyObject* erased_obj = vals[1];
    PyObject* flags_obj = vals[2];
    PyObject* ml_obj = vals[3];
    PyObject* sb_obj = vals[4];
    PyObject* ws_obj = vals[5];

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const uint32_t N = K + R;

    size_t explicit_sb = 0u;
    int has_explicit_sb = 0;
    if (sb_obj != NULL && sb_obj != Py_None) {
        if (parse_shard_bytes_gran(sb_obj, self->granularity, &explicit_sb) != 0) return NULL;
        has_explicit_sb = 1;
    }

    uint32_t flags = CHEETAH_CORRECT_DATA_ONLY;
    if (flags_obj != NULL && flags_obj != Py_None) {
        if (parse_u32_strict(flags_obj, &flags, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "flags") != 0) {
            return NULL;
        }
    }
    const uint32_t valid_mask = CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS | CHEETAH_FLAG_PREVALIDATED;

    uint32_t max_loc = 0u;
    if (parse_max_locations_strict(ml_obj, R, &max_loc) != 0) return NULL;

    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;

    SeqSnapshot sh_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&sh_snap);
    workspace_holder_init(&ws);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_has_view[CHEETAH_PY_STACK_MAX];
    uint8_t st_erased[CHEETAH_PY_STACK_MAX];
    void* st_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_idx[CHEETAH_PY_STACK_MAX];

    Py_buffer* views = NULL;
    uint8_t* has_view = NULL;
    uint8_t* erased = NULL;
    void** ptrs = NULL;
    uint32_t* err_idx = st_idx;
    int free_views = 0, free_has_view = 0, free_erased = 0, free_ptrs = 0, free_err_idx = 0;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    views = ws_alloc_views_a(&ws, N, st_views, &free_views);
    has_view = ws_alloc_mask_a(&ws, N, st_has_view, &free_has_view);
    erased = ws_alloc_mask_b(&ws, N, st_erased, &free_erased);
    ptrs = ws_alloc_ptrs_a(&ws, N, st_ptrs, &free_ptrs);
    if (!views || !has_view || !erased || !ptrs) goto cleanup;
    if (max_loc > 0u) {
        err_idx = ws_alloc_err_idx(&ws, max_loc, st_idx, &free_err_idx);
        if (!err_idx) goto cleanup;
    }

    if (seq_snapshot_acquire_ws(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &ws, 0, &sh_snap) != 0) goto cleanup;
    uint32_t missing = 0u;
    if (parse_erased_mask(erased_obj, &sh_snap, N, &ws, erased, &missing) != 0) goto cleanup;

    /* R2-P1-36: Do not demand PyBUF_WRITABLE on surviving parity slots when `flags` contains
       unknown/invalid bits (e.g. `flags=0x401` with immutable `bytes` parity must raise
       `InvalidArgumentError`, while still checking present `shard_bytes` first per C-5!). */
    const int flags_valid = ((flags & ~valid_mask) == 0u);
    const int corr_all = flags_valid && ((flags & CHEETAH_CORRECT_ALL) != 0u);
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
        const int buf_flags = (flags_valid && (i < K || corr_all)) ? PyBUF_WRITABLE : PyBUF_SIMPLE;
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

    if (!flags_valid) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "invalid correct flags");
        goto cleanup;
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

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(raw_plan, shard_bytes, CHEETAH_OP_CORRECT, 0u, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(CORRECT) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;
    if (ensure_not_forked_before_c(self) != 0) goto cleanup;

    CheetahErrorReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.error_indices = (max_loc > 0u) ? err_idx : NULL;
    rep.max_locations = max_loc;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_correct(raw_plan, shard_bytes, ptrs, erased, (flags & ~CHEETAH_FLAG_PREVALIDATED), &rep, ws.ptr, ws.size);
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
    if (free_views) PyMem_RawFree(views);
    if (free_has_view) PyMem_RawFree(has_view);
    if (free_erased) PyMem_RawFree(erased);
    if (free_ptrs) PyMem_RawFree(ptrs);
    if (free_err_idx) PyMem_RawFree(err_idx);
    seq_snapshot_release(&sh_snap);
    workspace_holder_release(&ws);
    plan_release_op(self);
    return ret;
}

/* --- correct_bytes(shards, erased=None, flags=0, max_locations=None, workspace=None) --- */
static PyObject* Plan_correct_bytes(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"shards", "erased", "flags", "max_locations", "workspace"};
    PyObject* vals[5] = {NULL, Py_None, NULL, Py_None, Py_None};
    if (parse_fastcall_args(args, nargs, kwnames, "correct_bytes", params, 1, 5, vals) != 0) {
        return NULL;
    }
    PyObject* shards_obj = vals[0];
    PyObject* erased_obj = vals[1];
    PyObject* flags_obj = vals[2];
    PyObject* ml_obj = vals[3];
    PyObject* ws_obj = vals[4];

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

    uint32_t max_loc = 0u;
    if (parse_max_locations_strict(ml_obj, R, &max_loc) != 0) return NULL;

    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;

    SeqSnapshot sh_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&sh_snap);
    workspace_holder_init(&ws);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_has_view[CHEETAH_PY_STACK_MAX];
    uint8_t st_erased[CHEETAH_PY_STACK_MAX];
    void* st_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_idx[CHEETAH_PY_STACK_MAX];

    Py_buffer* views = NULL;
    uint8_t* has_view = NULL;
    uint8_t* erased = NULL;
    void** ptrs = NULL;
    uint32_t* err_idx = st_idx;
    int free_views = 0, free_has_view = 0, free_erased = 0, free_ptrs = 0, free_err_idx = 0;
    PyObject* out_list = NULL;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    views = ws_alloc_views_a(&ws, N, st_views, &free_views);
    has_view = ws_alloc_mask_a(&ws, N, st_has_view, &free_has_view);
    erased = ws_alloc_mask_b(&ws, N, st_erased, &free_erased);
    ptrs = ws_alloc_ptrs_a(&ws, N, st_ptrs, &free_ptrs);
    if (!views || !has_view || !erased || !ptrs) goto cleanup;
    if (max_loc > 0u) {
        err_idx = ws_alloc_err_idx(&ws, max_loc, st_idx, &free_err_idx);
        if (!err_idx) goto cleanup;
    }

    if (seq_snapshot_acquire_ws(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &ws, 0, &sh_snap) != 0) goto cleanup;
    uint32_t missing = 0u;
    if (parse_erased_mask(erased_obj, &sh_snap, N, &ws, erased, &missing) != 0) goto cleanup;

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

    if ((flags & ~valid_mask) != 0u) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "invalid correct flags");
        goto cleanup;
    }

    if (missing > R || shard_bytes == 0u) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "erased shard count exceeds recovery_count");
        goto cleanup;
    }
    if (R == 0u) {
        raise_cheetah_error(CHEETAH_UNSUPPORTED, "correct is unsupported when r == 0");
        goto cleanup;
    }

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(raw_plan, shard_bytes, CHEETAH_OP_CORRECT, 0u, &req_ws);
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
            /* W4-P0-18: ALWAYS allocate fresh unshared PyBytes via PyBytes_FromStringAndSize(NULL, shard_bytes)
               and memcpy! Passing non-NULL views[i].buf when shard_bytes == 1 returns CPython's global interned
               1-byte singleton, whose mutation would corrupt b'\xNN' interpreter-wide! */
            PyObject* b = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)shard_bytes);
            if (b == NULL) goto cleanup;
            char* dst = PyBytes_AS_STRING(b);
            if (shard_bytes > 0u && views[i].buf != NULL) {
                memcpy(dst, views[i].buf, shard_bytes);
            }
            ptrs[i] = (void*)dst;
            PyList_SET_ITEM(out_list, (Py_ssize_t)i, b);
        }
    }

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    CheetahErrorReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.error_indices = (max_loc > 0u) ? err_idx : NULL;
    rep.max_locations = max_loc;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_correct(raw_plan, shard_bytes, ptrs, erased, (flags & ~CHEETAH_FLAG_PREVALIDATED), &rep, ws.ptr, ws.size);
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
    if (free_views) PyMem_RawFree(views);
    if (free_has_view) PyMem_RawFree(has_view);
    if (free_erased) PyMem_RawFree(erased);
    if (free_ptrs) PyMem_RawFree(ptrs);
    if (free_err_idx) PyMem_RawFree(err_idx);
    seq_snapshot_release(&sh_snap);
    workspace_holder_release(&ws);
    plan_release_op(self);
    return ret;
}

static int type_defines_attr_descriptor(PyTypeObject* tp, PyObject* name_obj) {
    if (tp == NULL || name_obj == NULL) {
        return 0;
    }
    PyObject* mro = tp->tp_mro;
    if (mro != NULL && PyTuple_Check(mro)) {
        Py_INCREF(mro);
        const Py_ssize_t n = PyTuple_GET_SIZE(mro);
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* base = PyTuple_GET_ITEM(mro, i);
            if (!PyType_Check(base)) {
                continue;
            }
            Py_INCREF(base);
            PyObject* dict = ((PyTypeObject*)base)->tp_dict;
            if (dict != NULL && PyDict_Check(dict)) {
                Py_INCREF(dict);
                PyObject* descr = PyDict_GetItemWithError(dict, name_obj);
                if (descr != NULL) {
                    /* Uninitialized `__slots__` fields use `PyMemberDescr_Type`, whose
                     * `AttributeError` means the attribute is missing on the instance
                     * (must map to `InvalidArgumentError`), whereas `@property` and custom
                     * descriptors execute getter code whose internal `AttributeError` must propagate. */
                    const int is_user_descr =
                        (Py_TYPE(descr) != &PyMemberDescr_Type && Py_TYPE(descr)->tp_descr_get != NULL) ? 1 : 0;
                    Py_DECREF(dict);
                    Py_DECREF(base);
                    Py_DECREF(mro);
                    return is_user_descr;
                }
                Py_DECREF(dict);
                if (PyErr_Occurred()) {
                    PyErr_Clear();
                    Py_DECREF(base);
                    Py_DECREF(mro);
                    return 0;
                }
            }
            Py_DECREF(base);
        }
        Py_DECREF(mro);
    }
    return 0;
}

static int get_update_attr_or_invalid(PyObject* item, PyObject* attr_name,
                                      const char* fallback_name, PyObject** out_val) {
    PyObject* val = (attr_name != NULL)
                        ? PyObject_GetAttr(item, attr_name)
                        : PyObject_GetAttrString(item, fallback_name);
    if (val != NULL) {
        *out_val = val;
        return 0;
    }
    if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
#if PY_VERSION_HEX >= 0x030C0000
        PyObject* saved_exc = PyErr_GetRaisedException();
#else
        PyObject *etype = NULL, *eval = NULL, *etb = NULL;
        PyErr_Fetch(&etype, &eval, &etb);
#endif
        PyObject* tmp_name = NULL;
        PyObject* lookup_name = attr_name;
        if (lookup_name == NULL && fallback_name != NULL) {
            tmp_name = PyUnicode_FromString(fallback_name);
            if (tmp_name == NULL) {
                PyErr_Clear();
            }
            lookup_name = tmp_name;
        }
        const int has_descr = type_defines_attr_descriptor(Py_TYPE(item), lookup_name);
        Py_XDECREF(tmp_name);
        if (has_descr) {
#if PY_VERSION_HEX >= 0x030C0000
            PyErr_SetRaisedException(saved_exc);
#else
            PyErr_Restore(etype, eval, etb);
#endif
            return -1;
        }
#if PY_VERSION_HEX >= 0x030C0000
        Py_XDECREF(saved_exc);
#else
        Py_XDECREF(etype);
        Py_XDECREF(eval);
        Py_XDECREF(etb);
#endif
        raise_cheetah_error(
            CHEETAH_INVALID_ARGUMENT,
            "unsupported update descriptor type (expected ParityUpdate or 2/3-tuple)");
        return -1;
    }
    /* R2-P1-37 & R3-P1-36: Propagate MemoryError and raising @property exceptions untouched! */
    return -1;
}

/* --- update_parity(updates, parity_shards, workspace=None) (C-27 unified 24B CheetahParityUpdate) ---
   Each entry in `updates` may be a `ParityUpdate` object (`.original_index`, `.old_data`, `.new_data`),
   a 3-tuple `(original_index, old_data, new_data)`, or a 2-tuple `(original_index, delta)`. */
static PyObject* Plan_update_parity(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"updates", "parity_shards", "workspace"};
    PyObject* vals[3] = {NULL, NULL, Py_None};
    if (parse_fastcall_args(args, nargs, kwnames, "update_parity", params, 2, 3, vals) != 0) {
        return NULL;
    }
    PyObject* updates_obj = vals[0];
    PyObject* parity_obj = vals[1];
    PyObject* ws_obj = vals[2];

    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;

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
    int free_upds = 0, free_uviews = 0, free_pviews = 0, free_pptrs = 0;
    size_t n_uviews = 0u;
    uint32_t n_pviews = 0u;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (PyMemoryView_Check(updates_obj)) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "updates must be a sequence of update descriptors");
        goto cleanup;
    }
    if (seq_snapshot_acquire_ws(parity_obj, R, 1, R, CHEETAH_INVALID_COUNTS, "parity_shards", &ws, 1, &par_snap) != 0) goto cleanup;

    if (R > 0u) {
        pviews = ws_alloc_views_b(&ws, R, st_pviews, &free_pviews);
        pptrs = ws_alloc_ptrs_b(&ws, R, st_pptrs, &free_pptrs);
        if (!pviews || !pptrs) goto cleanup;
    }

    /* Validate parity_shards & shard_bytes BEFORE checking U > K (matches C cheetah_plan_update_parity C-5 order). */
    size_t shard_bytes = 0u;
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

    if (seq_snapshot_acquire_ws(updates_obj, 0u, 0, K, CHEETAH_INVALID_ARGUMENT, "updates", &ws, 0, &upd_snap) != 0) goto cleanup;

    const uint32_t U = upd_snap.count;
    if (U > 0u) {
        c_upds = ws_alloc_updates(&ws, U, st_upds, &free_upds);
        if (!c_upds) goto cleanup;
        if (U > CHEETAH_PY_STACK_MAX) {
            uviews = ws_alloc_views_a(&ws, (size_t)U * 2u, st_uviews, &free_uviews);
            if (!uviews) goto cleanup;
        }
    }

    CheetahModState* mod_st = get_mod_state();
    PyObject* k_idx = (mod_st != NULL) ? mod_st->str_original_index : NULL;
    PyObject* k_old = (mod_st != NULL) ? mod_st->str_old_data : NULL;
    PyObject* k_new = (mod_st != NULL) ? mod_st->str_new_data : NULL;

    for (uint32_t i = 0u; i < U; ++i) {
        PyObject* item = upd_snap.items[i];
        PyObject* idx_obj = NULL;
        PyObject* old_obj = NULL;
        PyObject* new_obj = NULL;
        int owns_attrs = 0;

        if (PyTuple_CheckExact(item)) {
            const Py_ssize_t tlen = PyTuple_GET_SIZE(item);
            if (tlen == 3) {
                idx_obj = PyTuple_GET_ITEM(item, 0);
                old_obj = PyTuple_GET_ITEM(item, 1);
                new_obj = PyTuple_GET_ITEM(item, 2);
            } else if (tlen == 2) {
                idx_obj = PyTuple_GET_ITEM(item, 0);
                old_obj = Py_None;
                new_obj = PyTuple_GET_ITEM(item, 1);
            } else {
                raise_cheetah_error(
                    CHEETAH_INVALID_ARGUMENT,
                    "update tuple must be (original_index, old_data, new_data) or (original_index, delta)");
                goto cleanup;
            }
        } else if (PyTuple_Check(item)) {
            const Py_ssize_t tlen = PySequence_Size(item);
            if (tlen < 0) {
                goto cleanup;
            }
            if (tlen == 3) {
                idx_obj = PySequence_GetItem(item, 0);
                if (idx_obj == NULL) goto cleanup;
                old_obj = PySequence_GetItem(item, 1);
                if (old_obj == NULL) {
                    Py_DECREF(idx_obj);
                    goto cleanup;
                }
                new_obj = PySequence_GetItem(item, 2);
                if (new_obj == NULL) {
                    Py_DECREF(idx_obj);
                    Py_DECREF(old_obj);
                    goto cleanup;
                }
                owns_attrs = 1;
            } else if (tlen == 2) {
                idx_obj = PySequence_GetItem(item, 0);
                if (idx_obj == NULL) goto cleanup;
                new_obj = PySequence_GetItem(item, 1);
                if (new_obj == NULL) {
                    Py_DECREF(idx_obj);
                    goto cleanup;
                }
                Py_INCREF(Py_None);
                old_obj = Py_None;
                owns_attrs = 1;
            } else {
                raise_cheetah_error(
                    CHEETAH_INVALID_ARGUMENT,
                    "update tuple must be (original_index, old_data, new_data) or (original_index, delta)");
                goto cleanup;
            }
        } else {
            if (get_update_attr_or_invalid(item, k_idx, "original_index", &idx_obj) != 0) {
                goto cleanup;
            }
            if (get_update_attr_or_invalid(item, k_old, "old_data", &old_obj) != 0) {
                Py_DECREF(idx_obj);
                goto cleanup;
            }
            if (get_update_attr_or_invalid(item, k_new, "new_data", &new_obj) != 0) {
                Py_DECREF(idx_obj);
                Py_DECREF(old_obj);
                goto cleanup;
            }
            owns_attrs = 1;
        }

        uint32_t orig_idx = 0u;
        int idx_rc = parse_u32_strict(idx_obj, &orig_idx, K - 1u,
                                      CHEETAH_INVALID_ARGUMENT, "original_index");
        if (idx_rc != 0) {
            if (owns_attrs) {
                Py_DECREF(idx_obj);
                Py_DECREF(old_obj);
                Py_DECREF(new_obj);
            }
            goto cleanup;
        }
        if (new_obj == Py_None) {
            if (owns_attrs) {
                Py_DECREF(idx_obj);
                Py_DECREF(old_obj);
                Py_DECREF(new_obj);
            }
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "update new_data/delta buffer must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(new_obj, &uviews[n_uviews], PyBUF_SIMPLE) != 0) {
            if (owns_attrs) {
                Py_DECREF(idx_obj);
                Py_DECREF(old_obj);
                Py_DECREF(new_obj);
            }
            goto cleanup;
        }
        const size_t new_len = (uviews[n_uviews].len > 0) ? (size_t)uviews[n_uviews].len : 0u;
        const void* new_ptr = uviews[n_uviews].buf;
        n_uviews++;

        if (shard_bytes == 0u) {
            if (new_len == 0u || new_len > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (new_len % self->granularity) != 0u)) {
                if (owns_attrs) {
                    Py_DECREF(idx_obj);
                    Py_DECREF(old_obj);
                    Py_DECREF(new_obj);
                }
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid update shard byte length");
                goto cleanup;
            }
            shard_bytes = new_len;
        } else if (new_len != shard_bytes) {
            if (owns_attrs) {
                Py_DECREF(idx_obj);
                Py_DECREF(old_obj);
                Py_DECREF(new_obj);
            }
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched update new_data byte length");
            goto cleanup;
        }

        const void* old_ptr = NULL;
        if (old_obj != Py_None) {
            if (PyObject_GetBuffer(old_obj, &uviews[n_uviews], PyBUF_SIMPLE) != 0) {
                if (owns_attrs) {
                    Py_DECREF(idx_obj);
                    Py_DECREF(old_obj);
                    Py_DECREF(new_obj);
                }
                goto cleanup;
            }
            const size_t old_len = (uviews[n_uviews].len > 0) ? (size_t)uviews[n_uviews].len : 0u;
            old_ptr = uviews[n_uviews].buf;
            n_uviews++;
            if (old_len != shard_bytes) {
                if (owns_attrs) {
                    Py_DECREF(idx_obj);
                    Py_DECREF(old_obj);
                    Py_DECREF(new_obj);
                }
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched update old_data byte length");
                goto cleanup;
            }
        }

        if (owns_attrs) {
            /* Safe: uviews[*] retain their own strong references to the underlying buffer exporters. */
            Py_DECREF(idx_obj);
            Py_DECREF(old_obj);
            Py_DECREF(new_obj);
        }

        c_upds[i].old_data = old_ptr;
        c_upds[i].new_data = new_ptr;
        c_upds[i].original_index = orig_idx;
    }

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    if (U == 0u && R == 0u) {
        /* Empty update on R == 0 plan: validate workspace alignment only and return cleanly. */
        Py_INCREF(Py_None);
        ret = Py_None;
        goto cleanup;
    }

    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scratch_bytes(raw_plan, shard_bytes, CHEETAH_OP_UPDATE, U, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scratch_bytes(UPDATE) failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;

    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_update_parity(
        raw_plan, shard_bytes, (U > 0u) ? c_upds : NULL, U,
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
    if (free_upds) PyMem_RawFree(c_upds);
    if (free_uviews) PyMem_RawFree(uviews);
    if (free_pviews) PyMem_RawFree(pviews);
    if (free_pptrs) PyMem_RawFree(pptrs);
    seq_snapshot_release(&upd_snap);
    seq_snapshot_release(&par_snap);
    workspace_holder_release(&ws);
    plan_release_op(self);
    return ret;
}

static int parse_u64_strict(PyObject* obj, uint64_t* out, const char* name) {
    if (PyBool_Check(obj)) {
        PyErr_Format(PyExc_TypeError, "%s must be an integer, not bool", name);
        return -1;
    }
    PyObject* idx = PyNumber_Index(obj);
    if (idx == NULL) return -1;
    unsigned long long v = PyLong_AsUnsignedLongLong(idx);
    Py_DECREF(idx);
    if (v == (unsigned long long)-1 && PyErr_Occurred()) {
        PyErr_Clear();
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "stripe_id must be in [0, 2^64 - 1]");
        return -1;
    }
    *out = (uint64_t)v;
    return 0;
}

static int parse_scrub_block_bytes(PyObject* obj, size_t* out) {
    if (obj == NULL || obj == Py_None) {
        *out = 0u;
        return 0;
    }
    if (PyBool_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "block_bytes must be an integer, not bool");
        return -1;
    }
    PyObject* idx = PyNumber_Index(obj);
    if (idx == NULL) return -1;
    size_t v = PyLong_AsSize_t(idx);
    Py_DECREF(idx);
    if (v == (size_t)-1 && PyErr_Occurred()) {
        PyErr_Clear();
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid block_bytes");
        return -1;
    }
    *out = v;
    return 0;
}

static int compute_scrub_tag_bytes(uint32_t N, size_t granularity, size_t shard_bytes, size_t block_bytes, size_t* out_tag_bytes) {
    const size_t eff_blk = (block_bytes == 0u) ? CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES : block_bytes;
    if (shard_bytes == 0u || eff_blk < CHEETAH_SCRUB_MIN_BLOCK_BYTES ||
        eff_blk > CHEETAH_SCRUB_MAX_BLOCK_BYTES || (eff_blk & (eff_blk - 1u)) != 0u ||
        (granularity > 1u && (eff_blk % granularity) != 0u) ||
        eff_blk > shard_bytes || (shard_bytes % eff_blk) != 0u) {
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid shard_bytes / block_bytes for scrub");
        return -1;
    }
    const size_t num_blocks = shard_bytes / eff_blk;
    if (N > 0u && num_blocks > (SIZE_MAX / (size_t)N)) {
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "total scrub blocks overflow");
        return -1;
    }
    const size_t total_tags = (size_t)N * num_blocks;
    if (total_tags > (SIZE_MAX / sizeof(CheetahWitness128)) ||
        (total_tags * sizeof(CheetahWitness128)) > (size_t)PY_SSIZE_T_MAX) {
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "witness tag buffer size overflow");
        return -1;
    }
    *out_tag_bytes = total_tags * sizeof(CheetahWitness128);
    return 0;
}

static PyObject* Plan_scrub_scratch_bytes(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"shard_bytes", "block_bytes", "flags"};
    PyObject* vals[3] = {NULL, NULL, NULL};
    if (parse_fastcall_args(args, nargs, kwnames, "scrub_scratch_bytes", params, 1, 3, vals) != 0) {
        return NULL;
    }
    size_t sb = 0u;
    if (parse_shard_bytes_gran(vals[0], self->granularity, &sb) != 0) return NULL;
    size_t bb = 0u;
    if (parse_scrub_block_bytes(vals[1], &bb) != 0) return NULL;
    uint32_t flags = 0u;
    if (vals[2] != NULL && vals[2] != Py_None) {
        if (parse_u32_strict(vals[2], &flags, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "flags") != 0) {
            return NULL;
        }
    }
    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;
    size_t out_bytes = 0u;
    CheetahResult rc = CHEETAH_INTERNAL_ERROR;
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_scrub_scratch_bytes(raw_plan, sb, bb, flags, &out_bytes);
    Py_END_ALLOW_THREADS
    plan_release_op(self);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scrub_scratch_bytes failed");
        return NULL;
    }
    return PyLong_FromSize_t(out_bytes);
}

static PyObject* Plan_witness_generate(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"stripe_id", "shards", "block_bytes", "out_tags", "workspace"};
    PyObject* vals[5] = {NULL, NULL, Py_None, Py_None, Py_None};
    if (parse_fastcall_args(args, nargs, kwnames, "witness_generate", params, 2, 5, vals) != 0) {
        return NULL;
    }
    uint64_t stripe_id = 0u;
    if (parse_u64_strict(vals[0], &stripe_id, "stripe_id") != 0) return NULL;
    size_t block_bytes = 0u;
    if (parse_scrub_block_bytes(vals[2], &block_bytes) != 0) return NULL;
    PyObject* shards_obj = vals[1];
    PyObject* out_tags_obj = vals[3];
    PyObject* ws_obj = vals[4];

    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;

    const uint32_t N = self->k + self->r;
    SeqSnapshot sh_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&sh_snap);
    workspace_holder_init(&ws);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    const void* st_ptrs[CHEETAH_PY_STACK_MAX];
    Py_buffer* views = st_views;
    const void** ptrs = st_ptrs;
    int free_views = 0, free_ptrs = 0;
    uint32_t n_views = 0u;
    Py_buffer tag_view;
    int has_tag_view = 0;
    PyObject* tags_bytes = NULL;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire_ws(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &ws, 0, &sh_snap) != 0) goto cleanup;
    views = ws_alloc_views_a(&ws, N, st_views, &free_views);
    ptrs = ws_alloc_c_ptrs_a(&ws, N, st_ptrs, &free_ptrs);
    if (!views || !ptrs) goto cleanup;

    size_t shard_bytes = 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        if (sh_snap.items[i] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "shards entries must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(sh_snap.items[i], &views[i], PyBUF_SIMPLE) != 0) goto cleanup;
        n_views = i + 1u;
        const size_t ulen = (views[i].len > 0) ? (size_t)views[i].len : 0u;
        if (i == 0u) {
            if (ulen == 0u || ulen > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (ulen % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid shards[0] byte length");
                goto cleanup;
            }
            shard_bytes = ulen;
        } else if (ulen != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched shard byte length");
            goto cleanup;
        }
        ptrs[i] = views[i].buf;
    }

    if (self->r == 0u) {
        raise_cheetah_error(CHEETAH_UNSUPPORTED, "scrub/witness operation requires r > 0");
        goto cleanup;
    }
    size_t tag_bytes = 0u;
    if (compute_scrub_tag_bytes(N, self->granularity, shard_bytes, block_bytes, &tag_bytes) != 0) goto cleanup;

    CheetahWitness128* tag_ptr = NULL;
    if (out_tags_obj != NULL && out_tags_obj != Py_None) {
        if (PyObject_GetBuffer(out_tags_obj, &tag_view, PyBUF_WRITABLE) != 0) goto cleanup;
        has_tag_view = 1;
        if ((size_t)tag_view.len < tag_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "out_tags buffer smaller than N * num_blocks * 16");
            goto cleanup;
        }
        tag_ptr = (CheetahWitness128*)tag_view.buf;
    } else {
        tags_bytes = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)tag_bytes);
        if (tags_bytes == NULL) goto cleanup;
        tag_ptr = (CheetahWitness128*)PyBytes_AS_STRING(tags_bytes);
    }

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    CheetahResult rc = CHEETAH_INTERNAL_ERROR;
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_witness_generate(raw_plan, stripe_id, shard_bytes, block_bytes,
                                       ptrs, tag_ptr, NULL, 0u);
    Py_END_ALLOW_THREADS
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_witness_generate failed");
        goto cleanup;
    }
    if (tags_bytes != NULL) {
        ret = tags_bytes;
        tags_bytes = NULL;
    } else {
        Py_INCREF(Py_None);
        ret = Py_None;
    }

cleanup:
    Py_XDECREF(tags_bytes);
    if (has_tag_view) PyBuffer_Release(&tag_view);
    for (uint32_t i = n_views; i-- > 0u; ) PyBuffer_Release(&views[i]);
    if (free_views) PyMem_RawFree(views);
    if (free_ptrs) PyMem_RawFree((void*)ptrs);
    seq_snapshot_release(&sh_snap);
    workspace_holder_release(&ws);
    plan_release_op(self);
    return ret;
}

static PyObject* Plan_scrub_extents(PlanObject* self, PyObject* const* args, Py_ssize_t nargs, PyObject* kwnames) {
    if (ensure_plan_open(self) != 0) return NULL;
    static const char* const params[] = {"stripe_id", "shards", "tags_inout", "block_bytes", "flags", "workspace"};
    PyObject* vals[6] = {NULL, NULL, Py_None, Py_None, NULL, Py_None};
    if (parse_fastcall_args(args, nargs, kwnames, "scrub_extents", params, 2, 6, vals) != 0) {
        return NULL;
    }
    uint64_t stripe_id = 0u;
    if (parse_u64_strict(vals[0], &stripe_id, "stripe_id") != 0) return NULL;
    size_t block_bytes = 0u;
    if (parse_scrub_block_bytes(vals[3], &block_bytes) != 0) return NULL;
    uint32_t flags = 0u;
    if (vals[4] != NULL && vals[4] != Py_None) {
        if (parse_u32_strict(vals[4], &flags, UINT32_MAX, CHEETAH_INVALID_ARGUMENT, "flags") != 0) {
            return NULL;
        }
    }
    const uint32_t allowed_scrub_flags =
        CHEETAH_SCRUB_VERIFY_ONLY | CHEETAH_SCRUB_DATA_ONLY | CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION;
    if ((flags & ~allowed_scrub_flags) != 0u) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "invalid scrub flags");
        return NULL;
    }
    PyObject* shards_obj = vals[1];
    PyObject* tags_obj = vals[2];
    PyObject* ws_obj = vals[5];

    CheetahPlan* raw_plan = NULL;
    if (plan_acquire_op(self, &raw_plan) != 0) return NULL;

    const uint32_t N = self->k + self->r;
    SeqSnapshot sh_snap;
    WorkspaceHolder ws;
    seq_snapshot_init(&sh_snap);
    workspace_holder_init(&ws);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    void* st_ptrs[CHEETAH_PY_STACK_MAX];
    Py_buffer* views = st_views;
    void** ptrs = st_ptrs;
    int free_views = 0, free_ptrs = 0;
    uint32_t n_views = 0u;
    Py_buffer tag_view;
    int has_tag_view = 0;
    PyObject* ret = NULL;

    if (workspace_holder_pin_caller(ws_obj, &ws) != 0) goto cleanup;
    if (seq_snapshot_acquire_ws(shards_obj, N, 1, N, CHEETAH_INVALID_COUNTS, "shards", &ws, 0, &sh_snap) != 0) goto cleanup;
    views = ws_alloc_views_a(&ws, N, st_views, &free_views);
    ptrs = ws_alloc_ptrs_a(&ws, N, st_ptrs, &free_ptrs);
    if (!views || !ptrs) goto cleanup;

    const int writable_req = ((flags & CHEETAH_SCRUB_VERIFY_ONLY) == 0u) ? PyBUF_WRITABLE : PyBUF_SIMPLE;
    size_t shard_bytes = 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        if (sh_snap.items[i] == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "shards entries must not be None");
            goto cleanup;
        }
        if (PyObject_GetBuffer(sh_snap.items[i], &views[i], writable_req) != 0) goto cleanup;
        n_views = i + 1u;
        const size_t ulen = (views[i].len > 0) ? (size_t)views[i].len : 0u;
        if (i == 0u) {
            if (ulen == 0u || ulen > (SIZE_MAX / 4u) ||
                (self->granularity > 1u && (ulen % self->granularity) != 0u)) {
                raise_cheetah_error(CHEETAH_INVALID_SIZE, "invalid shards[0] byte length");
                goto cleanup;
            }
            shard_bytes = ulen;
        } else if (ulen != shard_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "mismatched shard byte length");
            goto cleanup;
        }
        ptrs[i] = views[i].buf;
    }

    if (self->r == 0u) {
        raise_cheetah_error(CHEETAH_UNSUPPORTED, "scrub/witness operation requires r > 0");
        goto cleanup;
    }
    size_t tag_bytes = 0u;
    if (compute_scrub_tag_bytes(N, self->granularity, shard_bytes, block_bytes, &tag_bytes) != 0) goto cleanup;

    CheetahWitness128* tag_ptr = NULL;
    if (tags_obj != NULL && tags_obj != Py_None) {
        if (PyObject_GetBuffer(tags_obj, &tag_view, writable_req) != 0) goto cleanup;
        has_tag_view = 1;
        if ((size_t)tag_view.len < tag_bytes) {
            raise_cheetah_error(CHEETAH_INVALID_SIZE, "tags_inout buffer smaller than N * num_blocks * 16");
            goto cleanup;
        }
        tag_ptr = (CheetahWitness128*)tag_view.buf;
    }

    if (ensure_not_forked_before_c(self) != 0) goto cleanup;
    size_t req_ws = 0u;
    CheetahResult rc = cheetah_plan_scrub_scratch_bytes(raw_plan, shard_bytes, block_bytes, flags, &req_ws);
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_scrub_scratch_bytes failed");
        goto cleanup;
    }
    if (workspace_holder_ensure_size(&ws, req_ws) != 0) goto cleanup;
    if (ensure_not_forked_before_c(self) != 0) goto cleanup;

    CheetahScrubReport rep;
    memset(&rep, 0, sizeof(rep));
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_scrub_extents(raw_plan, stripe_id, shard_bytes, block_bytes,
                                    ptrs, tag_ptr, flags, &rep, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS
    PyObject* rep_tup = Py_BuildValue("(nnnnnKKII)",
                                      (Py_ssize_t)rep.blocks_total,
                                      (Py_ssize_t)rep.blocks_verified_clean,
                                      (Py_ssize_t)rep.blocks_healed,
                                      (Py_ssize_t)rep.tags_regenerated,
                                      (Py_ssize_t)rep.uncorrectable_blocks,
                                      (unsigned long long)rep.bytes_rewritten,
                                      (unsigned long long)rep.culprit_shard_mask_lo,
                                      (unsigned int)rep.culprit_shard_count,
                                      (unsigned int)rep.witness_mode);
    if (rep_tup == NULL) goto cleanup;
    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error_with_raw_report(
            rc,
            "cheetah_plan_scrub_extents failed",
            (rc == CHEETAH_UNCORRECTABLE) ? rep_tup : NULL);
        Py_DECREF(rep_tup);
        goto cleanup;
    }
    ret = rep_tup;

cleanup:
    if (has_tag_view) PyBuffer_Release(&tag_view);
    for (uint32_t i = n_views; i-- > 0u; ) PyBuffer_Release(&views[i]);
    if (free_views) PyMem_RawFree(views);
    if (free_ptrs) PyMem_RawFree(ptrs);
    seq_snapshot_release(&sh_snap);
    workspace_holder_release(&ws);
    plan_release_op(self);
    return ret;
}

static PyMethodDef Plan_methods[] = {
    {"close", (PyCFunction)(void (*)(void))Plan_close, METH_NOARGS,
     "Release native CheetahPlan handle (defers C destruction until active operations finish)."},
    {"scratch_bytes", (PyCFunction)(void (*)(void))Plan_scratch_bytes, METH_FASTCALL | METH_KEYWORDS,
     "Exact scratch workspace bytes required for op_mask and max_updates at shard_bytes."},
    {"encode_into", (PyCFunction)(void (*)(void))Plan_encode_into, METH_FASTCALL | METH_KEYWORDS,
     "Direct zero-copy systematic encode into preallocated writable parity buffers."},
    {"encode_bytes", (PyCFunction)(void (*)(void))Plan_encode_bytes, METH_FASTCALL | METH_KEYWORDS,
     "Systematic encode returning a list of r parity bytes objects."},
    {"verify", (PyCFunction)(void (*)(void))Plan_verify, METH_FASTCALL | METH_KEYWORDS,
     "Intact-stripe parity verification returning True if valid, False if corrupted."},
    {"recover_into", (PyCFunction)(void (*)(void))Plan_recover_into, METH_FASTCALL | METH_KEYWORDS,
     "Unified zero-copy erasure recovery over shards[0..K+R] and erased[0..K+R]."},
    {"recover_bytes", (PyCFunction)(void (*)(void))Plan_recover_bytes, METH_FASTCALL | METH_KEYWORDS,
     "Unified erasure recovery returning recovered bytes objects."},
    {"locate", (PyCFunction)(void (*)(void))Plan_locate, METH_FASTCALL | METH_KEYWORDS,
     "Unified read-only error location returning (error_indices, num_errors, num_erasures, truncated)."},
    {"correct_into", (PyCFunction)(void (*)(void))Plan_correct_into, METH_FASTCALL | METH_KEYWORDS,
     "Unified atomic Verify-Then-Commit in-place shard error correction and erasure recovery."},
    {"correct_bytes", (PyCFunction)(void (*)(void))Plan_correct_bytes, METH_FASTCALL | METH_KEYWORDS,
     "Unified atomic errors-and-erasures correction returning (shards_out, report_tuple)."},
    {"update_parity", (PyCFunction)(void (*)(void))Plan_update_parity, METH_FASTCALL | METH_KEYWORDS,
     "Unified auto-sorting/coalescing incremental parity update across replacement & delta entries."},
    {"scrub_scratch_bytes", (PyCFunction)(void (*)(void))Plan_scrub_scratch_bytes, METH_FASTCALL | METH_KEYWORDS,
     "Exact workspace bytes required by scrub_extents(shard_bytes, block_bytes, flags)."},
    {"witness_generate", (PyCFunction)(void (*)(void))Plan_witness_generate, METH_FASTCALL | METH_KEYWORDS,
     "Generate 128-bit domain-separated sub-block witness tags across all K + R shards."},
    {"scrub_extents", (PyCFunction)(void (*)(void))Plan_scrub_extents, METH_FASTCALL | METH_KEYWORDS,
     "Scrub and heal sub-block silent bit-rot across all K + R shards (Mode A with tags or Mode B without)."},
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
    .tp_doc = "Immutable, lock-free reusable Cheetah-RS codec plan (CHEETAH_2.0 / CHEETAH_2.1).",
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
        CHEETAH_ISA_WASM_SIMD128,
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
        Py_VISIT(st->str_original_index);
        Py_VISIT(st->str_old_data);
        Py_VISIT(st->str_new_data);
        Py_VISIT(st->str_code);
        for (size_t i = 0u; i < CHEETAH_MOD_IDX_CACHE_LEN; ++i) {
            Py_VISIT(st->idx_cache[i]);
        }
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
        Py_CLEAR(st->str_original_index);
        Py_CLEAR(st->str_old_data);
        Py_CLEAR(st->str_new_data);
        Py_CLEAR(st->str_code);
        for (size_t i = 0u; i < CHEETAH_MOD_IDX_CACHE_LEN; ++i) {
            Py_CLEAR(st->idx_cache[i]);
        }
    }
    return 0;
}

static void cheetah_mod_free(void* mod) {
    (void)cheetah_mod_clear((PyObject*)mod);
}

static struct PyModuleDef cheetah_module = {
    PyModuleDef_HEAD_INIT,
    "_cheetah_rs",
    "Native C11 CPython extension for Cheetah-RS (CHEETAH_2.0 / CHEETAH_2.1).",
    sizeof(CheetahModState),
    module_methods,
    NULL,
    cheetah_mod_traverse,
    cheetah_mod_clear,
    cheetah_mod_free,
};

/* P2 #19: Populate default `.code` class attribute on every CheetahError subclass so
   Python-raised exceptions (e.g. `InvalidArgumentError("...")`) always carry `.code`. */
static int add_exception(PyObject* mod, const char* qualname, const char* attr,
                         PyObject* base, CheetahResult default_code, PyObject** out_exc) {
    PyObject* dict = PyDict_New();
    if (dict == NULL) return -1;
    PyObject* code_obj = PyLong_FromLong((long)default_code);
    if (code_obj == NULL || PyDict_SetItemString(dict, "code", code_obj) < 0) {
        Py_XDECREF(code_obj);
        Py_DECREF(dict);
        return -1;
    }
    Py_DECREF(code_obj);

    PyObject* exc = PyErr_NewException(qualname, base, dict);
    Py_DECREF(dict);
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

static int add_type_object(PyObject* mod, const char* name, PyTypeObject* type) {
    Py_INCREF(type);
    if (PyModule_AddObject(mod, name, (PyObject*)type) < 0) {
        Py_DECREF(type);
        return -1;
    }
    return 0;
}

PyMODINIT_FUNC PyInit__cheetah_rs(void) {
    if (PyType_Ready(&AlignedBufferType) < 0) return NULL;
    if (PyType_Ready(&ScratchType) < 0) return NULL;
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
                      PyExc_RuntimeError, CHEETAH_INTERNAL_ERROR, &st->exc_cheetah) < 0) goto fail;
    if (add_exception(mod, "cheetah_rs.NeedMoreDataError", "NeedMoreDataError",
                      st->exc_cheetah, CHEETAH_NEED_MORE_DATA, &st->exc_need_more_data) < 0) goto fail;
    if (add_exception(mod, "cheetah_rs.UncorrectableError", "UncorrectableError",
                      st->exc_cheetah, CHEETAH_UNCORRECTABLE, &st->exc_uncorrectable) < 0) goto fail;
    if (add_exception(mod, "cheetah_rs.UnsupportedError", "UnsupportedError",
                      st->exc_cheetah, CHEETAH_UNSUPPORTED, &st->exc_unsupported) < 0) goto fail;
    {
        PyObject* bases = PyTuple_Pack(2, st->exc_cheetah, PyExc_ValueError);
        if (bases == NULL) goto fail;
        int rc = add_exception(mod, "cheetah_rs.InvalidArgumentError", "InvalidArgumentError",
                               bases, CHEETAH_INVALID_ARGUMENT, &st->exc_invalid_arg);
        Py_DECREF(bases);
        if (rc < 0) goto fail;
    }

    st->str_original_index = PyUnicode_InternFromString("original_index");
    st->str_old_data = PyUnicode_InternFromString("old_data");
    st->str_new_data = PyUnicode_InternFromString("new_data");
    st->str_code = PyUnicode_InternFromString("code");
    if (st->str_original_index == NULL || st->str_old_data == NULL ||
        st->str_new_data == NULL || st->str_code == NULL) {
        goto fail;
    }
    for (size_t i = 0u; i < CHEETAH_MOD_IDX_CACHE_LEN; ++i) {
        st->idx_cache[i] = PyLong_FromSize_t(i);
        if (st->idx_cache[i] == NULL) {
            goto fail;
        }
    }

    if (add_type_object(mod, "AlignedBuffer", &AlignedBufferType) < 0) goto fail;
    if (add_type_object(mod, "_Scratch", &ScratchType) < 0) goto fail;
    if (add_type_object(mod, "_ThreadPool", &ThreadPoolType) < 0) goto fail;
    if (add_type_object(mod, "_Plan", &PlanType) < 0) goto fail;

    if (PyModule_AddIntMacro(mod, CHEETAH_VERSION_MAJOR) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_VERSION_MINOR) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_VERSION_PATCH) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_API_VERSION) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_HAS_SHARD_EC) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_MAX_SHARDS) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_ALIGNMENT) < 0) goto fail;
    {
        /* P2 #19: Avoid leaking PyLong ref when PyModule_AddObject fails. */
        PyObject* spin_off_obj = PyLong_FromUnsignedLong((unsigned long)CHEETAH_SPIN_HOLD_OFF);
        if (spin_off_obj == NULL) goto fail;
        if (PyModule_AddObject(mod, "CHEETAH_SPIN_HOLD_OFF", spin_off_obj) < 0) {
            Py_DECREF(spin_off_obj);
            goto fail;
        }
    }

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
    if (PyModule_AddIntConstant(mod, "CHEETAH_ISA_WASM_SIMD128", (long)CHEETAH_ISA_WASM_SIMD128) < 0) goto fail;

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

    if (PyModule_AddIntMacro(mod, CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_SCRUB_MIN_BLOCK_BYTES) < 0) goto fail;
    {
        PyObject* max_blk_obj = PyLong_FromSize_t((size_t)CHEETAH_SCRUB_MAX_BLOCK_BYTES);
        if (max_blk_obj == NULL) goto fail;
        if (PyModule_AddObject(mod, "CHEETAH_SCRUB_MAX_BLOCK_BYTES", max_blk_obj) < 0) {
            Py_DECREF(max_blk_obj);
            goto fail;
        }
    }
    if (PyModule_AddIntMacro(mod, CHEETAH_SCRUB_VERIFY_ONLY) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_SCRUB_DATA_ONLY) < 0) goto fail;
    if (PyModule_AddIntMacro(mod, CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION) < 0) goto fail;

    return mod;

fail:
    Py_DECREF(mod);
    return NULL;
}
