/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Pure-C11 CPython C-API extension for Cheetah-RS:
      - Zero external dependencies (Python.h + libcheetah.a only)
      - Compiled at strict baseline ISA (zero AVX/AVX2/AVX-512 leakage)
      - Releases the GIL around every C codec & staging operation
      - Zero-copy fast path for 64-byte aligned PEP 3118 buffers (AlignedBuffer,
        mmap, 64B-aligned NumPy arrays) with transparent 64B staging fallback
      - Thread-safe stack fast-path (K + R <= 64, 0 wrapper heap mallocs)
      - O(M log M) range-overlap checker preventing C aliasing UB
      - Atomic Verify-Then-Commit preservation across all Shard-EC operations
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
    PyObject* exc_data_corrupted;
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
        case CHEETAH_DATA_CORRUPTED:
            return st->exc_data_corrupted ? st->exc_data_corrupted : PyExc_RuntimeError;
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
   Helpers: Strict Integer Parsing, Overflow-Safe Math & Overlap Validation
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
        char msg[160];
        snprintf(msg, sizeof(msg), "%s out of range (must be in 0..%u)", name, max_val);
        raise_cheetah_error(err_code, msg);
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int parse_shard_bytes_strict(PyObject* obj, size_t* out) {
    if (PyBool_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "shard_bytes must be an integer, not bool");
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
    const size_t max_sb = SIZE_MAX / 4u;
    if (overflow != 0 || v <= 0 ||
        (unsigned long long)v > (unsigned long long)max_sb ||
        ((size_t)v & 63u) != 0u) {
        raise_cheetah_error(
            CHEETAH_INVALID_SIZE,
            "shard_bytes must be > 0, <= SIZE_MAX/4, and a multiple of 64");
        return -1;
    }
    *out = (size_t)v;
    return 0;
}

/* Parse optional max_locations argument (None or -1 => default; >= 0 clamped to R / 2u).
   Because bounded-distance RS decoding satisfies 2*e + s <= R, any successful call has
   num_errors <= R / 2u, so clamping to R / 2u preserves exact report & truncation
   semantics while preventing 64 MiB DoS allocations from huge max_locations requests. */
static int parse_max_locations_strict(PyObject* obj, uint32_t R, uint32_t* out_max_loc) {
    const uint32_t limit = R / 2u;
    if (obj == NULL || obj == Py_None) {
        *out_max_loc = limit;
        return 0;
    }
    if (PyBool_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "max_locations must be an integer, not bool");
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
    if (overflow < 0 || (overflow == 0 && v < -1)) {
        raise_cheetah_error(
            CHEETAH_INVALID_ARGUMENT,
            "max_locations must be >= 0 (or -1 for default)");
        return -1;
    }
    if (overflow > 0 || v == -1 || (unsigned long long)v > (unsigned long long)limit) {
        *out_max_loc = limit;
    } else {
        *out_max_loc = (uint32_t)v;
    }
    return 0;
}

static int mul_size_overflow(size_t a, size_t b, size_t* out) {
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int add_size_overflow(size_t a, size_t b, size_t* out) {
    if (b > SIZE_MAX - a) {
        return 1;
    }
    *out = a + b;
    return 0;
}

static int is_aligned64(const void* ptr) {
    return (((uintptr_t)ptr) & (uintptr_t)63u) == 0u;
}

typedef struct {
    uintptr_t start;
    uintptr_t end;
    uint8_t writable;
} MemInterval;

static int mem_interval_lt(const MemInterval* a, const MemInterval* b) {
    if (a->start != b->start) return a->start < b->start;
    if (a->writable != b->writable) return a->writable != 0u;
    return a->end < b->end;
}

static int cmp_mem_interval(const void* lhs, const void* rhs) {
    const MemInterval* a = (const MemInterval*)lhs;
    const MemInterval* b = (const MemInterval*)rhs;
    if (a->start < b->start) return -1;
    if (a->start > b->start) return 1;
    /* Place writable intervals before read-only intervals at the same start address
       so same-address writable+readonly pairs immediately trigger overlap detection. */
    if (a->writable != b->writable) {
        return a->writable ? -1 : 1;
    }
    if (a->end < b->end) return -1;
    if (a->end > b->end) return 1;
    return 0;
}

static int check_intervals_no_write_overlap_ex(MemInterval* ivs,
                                               size_t count,
                                               int reject_partial_ro_overlap,
                                               int* out_has_ro_dedup) {
    if (out_has_ro_dedup != NULL) {
        *out_has_ro_dedup = 0;
    }
    if (count <= 1u) {
        return 0;
    }
    if (count <= 32u) {
        for (size_t i = 1u; i < count; ++i) {
            MemInterval key = ivs[i];
            size_t j = i;
            while (j > 0u && mem_interval_lt(&key, &ivs[j - 1u])) {
                ivs[j] = ivs[j - 1u];
                --j;
            }
            ivs[j] = key;
        }
    } else {
        qsort(ivs, count, sizeof(MemInterval), cmp_mem_interval);
    }
    uintptr_t max_end = 0u;
    uintptr_t max_w_end = 0u;
    int has_ro = 0;
    uintptr_t prev_ro_s = 0u;
    uintptr_t prev_ro_e = 0u;
    uintptr_t max_ro_end = 0u;
    for (size_t i = 0u; i < count; ++i) {
        const uintptr_t s = ivs[i].start;
        const uintptr_t e = ivs[i].end;
        if (ivs[i].writable) {
            if (i > 0u && s < max_end) {
                raise_cheetah_error(
                    CHEETAH_INVALID_ARGUMENT,
                    "writable shard or workspace buffers must not overlap each other or input buffers");
                return -1;
            }
            if (e > max_w_end) {
                max_w_end = e;
            }
        } else {
            if (s < max_w_end) {
                raise_cheetah_error(
                    CHEETAH_INVALID_ARGUMENT,
                    "input shard buffers must not overlap writable output or workspace buffers");
                return -1;
            }
            if (reject_partial_ro_overlap && has_ro) {
                if (s == prev_ro_s && e == prev_ro_e) {
                    if (out_has_ro_dedup != NULL) {
                        *out_has_ro_dedup = 1;
                    }
                } else if (s < max_ro_end) {
                    raise_cheetah_error(
                        CHEETAH_INVALID_ARGUMENT,
                        "surviving shard buffers must not partially overlap");
                    return -1;
                }
            }
            prev_ro_s = s;
            prev_ro_e = e;
            if (e > max_ro_end) {
                max_ro_end = e;
            }
            has_ro = 1;
        }
        if (e > max_end) {
            max_end = e;
        }
    }
    return 0;
}

static int check_intervals_no_write_overlap(MemInterval* ivs, size_t count) {
    return check_intervals_no_write_overlap_ex(ivs, count, 0, NULL);
}

static int push_interval(MemInterval* ivs, size_t* idx, const void* ptr, size_t len, uint8_t writable) {
    if (ptr == NULL || len == 0u) {
        return 0;
    }
    const uintptr_t s = (uintptr_t)ptr;
    if (len > UINTPTR_MAX - s) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "buffer address range overflows address space");
        return -1;
    }
    ivs[*idx].start = s;
    ivs[*idx].end = s + (uintptr_t)len;
    ivs[*idx].writable = writable;
    (*idx)++;
    return 0;
}

/* ============================================================================
   Helpers: Safe PEP 3118 Buffer Sequence Pinning & Workspace Acquisition
   ============================================================================ */

typedef struct {
    uint32_t count;
    Py_buffer* views;
    uint8_t* present;
    int heap_owned;
} BufferList;

static void buffer_list_init(BufferList* bl) {
    bl->count = 0u;
    bl->views = NULL;
    bl->present = NULL;
    bl->heap_owned = 0;
}

static void buffer_list_release(BufferList* bl) {
    if (bl->views != NULL && bl->present != NULL) {
        for (uint32_t i = 0u; i < bl->count; ++i) {
            if (bl->present[i]) {
                PyBuffer_Release(&bl->views[i]);
            }
        }
    }
    if (bl->heap_owned) {
        free(bl->views);
        free(bl->present);
    }
    bl->views = NULL;
    bl->present = NULL;
    bl->count = 0u;
    bl->heap_owned = 0;
}

/* Acquire a Python sequence of `expected_count` buffer-like objects (or None when allowed).
   If `need_mask != NULL`, only slots with `need_mask[i] != 0` are acquired (other slots are
   ignored without touching the corresponding Python object, matching cheetah.h unread-slot rules).
   Uses caller-provided stack arrays when `expected_count <= stack_cap` for zero wrapper mallocs. */
static int buffer_list_acquire_ex(PyObject* seq_obj,
                                  uint32_t expected_count,
                                  int writable,
                                  int allow_none,
                                  const uint8_t* need_mask,
                                  const char* arg_name,
                                  BufferList* out,
                                  size_t* io_shard_bytes,
                                  Py_buffer* stack_views,
                                  uint8_t* stack_present,
                                  uint32_t stack_cap) {
    buffer_list_init(out);

    PyObject* tup = NULL;
    PyObject* stack_items[CHEETAH_PY_STACK_MAX];
    int use_stack_snap = 0;
    int use_direct_tuple = 0;
    Py_ssize_t seq_len = 0;

    if (PyTuple_CheckExact(seq_obj)) {
        use_direct_tuple = 1;
        seq_len = PyTuple_GET_SIZE(seq_obj);
    } else if (PyList_CheckExact(seq_obj) && expected_count <= CHEETAH_PY_STACK_MAX) {
        seq_len = PyList_GET_SIZE(seq_obj);
        if (seq_len == (Py_ssize_t)expected_count) {
            /* Snapshot strong refs into C stack BEFORE any __buffer__ callback can execute
               and mutate/reallocate the caller's list mid-iteration. */
            use_stack_snap = 1;
            for (uint32_t i = 0u; i < expected_count; ++i) {
                if (need_mask != NULL && !need_mask[i]) {
                    stack_items[i] = NULL;
                } else {
                    PyObject* it = PyList_GET_ITEM(seq_obj, (Py_ssize_t)i);
                    Py_INCREF(it);
                    stack_items[i] = it;
                }
            }
        }
    } else {
        /* General sequence: snapshot into an immutable tuple for reentrant __buffer__ safety. */
        tup = PySequence_Tuple(seq_obj);
        if (tup == NULL) {
            return -1;
        }
        seq_len = PyTuple_GET_SIZE(tup);
    }

    if (seq_len != (Py_ssize_t)expected_count) {
        Py_XDECREF(tup);
        char msg[160];
        snprintf(msg, sizeof(msg), "%s length must be %u (got %zd)", arg_name, expected_count, seq_len);
        raise_cheetah_error(CHEETAH_INVALID_COUNTS, msg);
        return -1;
    }

    if (expected_count == 0u) {
        Py_XDECREF(tup);
        return 0;
    }

    if (stack_views != NULL && stack_present != NULL && expected_count <= stack_cap) {
        out->views = stack_views;
        out->present = stack_present;
        memset(out->present, 0, expected_count);
        out->heap_owned = 0;
    } else {
        out->views = (Py_buffer*)calloc(expected_count, sizeof(Py_buffer));
        out->present = (uint8_t*)calloc(expected_count, sizeof(uint8_t));
        out->heap_owned = 1;
        if (out->views == NULL || out->present == NULL) {
            if (use_stack_snap) {
                for (uint32_t i = 0u; i < expected_count; ++i) Py_XDECREF(stack_items[i]);
            }
            Py_XDECREF(tup);
            buffer_list_release(out);
            PyErr_NoMemory();
            return -1;
        }
    }
    out->count = expected_count;

    const int buf_flags = writable ? PyBUF_WRITABLE : PyBUF_SIMPLE;
    const size_t max_shard_bytes = SIZE_MAX / 4u;
    int status = 0;

    for (uint32_t i = 0u; i < expected_count; ++i) {
        if (need_mask != NULL && !need_mask[i]) {
            continue;
        }
        PyObject* item = use_stack_snap
                             ? stack_items[i]
                             : PyTuple_GET_ITEM(use_direct_tuple ? seq_obj : tup, (Py_ssize_t)i);
        if (item == Py_None) {
            if (!allow_none) {
                char msg[160];
                snprintf(msg, sizeof(msg), "%s[%u] must not be None", arg_name, i);
                raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, msg);
                status = -1;
                break;
            }
            continue;
        }
        if (PyObject_GetBuffer(item, &out->views[i], buf_flags) != 0) {
            status = -1;
            break;
        }
        out->present[i] = 1u;

        const Py_ssize_t blen = out->views[i].len;
        if (blen <= 0 || (size_t)blen > max_shard_bytes || ((size_t)blen & 63u) != 0u) {
            char msg[160];
            snprintf(msg, sizeof(msg),
                     "%s[%u] size (%zd) must be > 0 and a multiple of 64 bytes",
                     arg_name, i, blen);
            raise_cheetah_error(CHEETAH_INVALID_SIZE, msg);
            status = -1;
            break;
        }
        const size_t ulen = (size_t)blen;
        if (*io_shard_bytes == 0u) {
            *io_shard_bytes = ulen;
        } else if (ulen != *io_shard_bytes) {
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "%s[%u] size (%zu) does not match expected shard_bytes (%zu)",
                     arg_name, i, ulen, *io_shard_bytes);
            raise_cheetah_error(CHEETAH_INVALID_SIZE, msg);
            status = -1;
            break;
        }
    }

    if (use_stack_snap) {
        for (uint32_t i = 0u; i < expected_count; ++i) {
            Py_XDECREF(stack_items[i]);
        }
    }
    Py_XDECREF(tup);
    if (status != 0) {
        buffer_list_release(out);
    }
    return status;
}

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

static int workspace_holder_acquire(PyObject* ws_obj, size_t req_bytes, WorkspaceHolder* ws) {
    workspace_holder_init(ws);
    if (ws_obj == NULL || ws_obj == Py_None) {
        if (req_bytes == 0u) {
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
    if (ulen < req_bytes) {
        workspace_holder_release(ws);
        char msg[160];
        snprintf(msg, sizeof(msg), "workspace size (%zu) is smaller than required %zu bytes", ulen, req_bytes);
        raise_cheetah_error(CHEETAH_WORKSPACE_TOO_SMALL, msg);
        return -1;
    }
    if (req_bytes > 0u && !is_aligned64(ws->view.buf)) {
        workspace_holder_release(ws);
        raise_cheetah_error(CHEETAH_BAD_ALIGNMENT,
                            "workspace buffer must be 64-byte aligned (use cheetah_rs.AlignedBuffer)");
        return -1;
    }
    ws->ptr = (req_bytes > 0u) ? ws->view.buf : NULL;
    ws->size = (req_bytes > 0u) ? ulen : 0u;
    ws->owned = 0;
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
    PyObject* out = Py_BuildValue("(NKKO)",
                                  idx_tuple,
                                  (unsigned long long)rep->num_errors,
                                  (unsigned long long)rep->num_erasures,
                                  truncated);
    return out;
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
    void* data;
    size_t size;
    Py_ssize_t exports;
} AlignedBufferObject;

static PyTypeObject AlignedBufferType;

static void AlignedBuffer_dealloc(AlignedBufferObject* self) {
    if (self->data != NULL) {
        cheetah_free_aligned(self->data);
        self->data = NULL;
    }
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static int AlignedBuffer_init(AlignedBufferObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"size", "fill", NULL};
    PyObject* size_obj = NULL;
    PyObject* fill_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|O", kwlist, &size_obj, &fill_obj)) {
        return -1;
    }
    if (PyBool_Check(size_obj)) {
        PyErr_SetString(PyExc_TypeError, "size must be an integer, not bool");
        return -1;
    }
    Py_ssize_t req_size = PyNumber_AsSsize_t(size_obj, PyExc_OverflowError);
    if (req_size == -1 && PyErr_Occurred()) {
        return -1;
    }
    int fill = 0;
    if (fill_obj != NULL) {
        if (PyBool_Check(fill_obj)) {
            PyErr_SetString(PyExc_TypeError, "fill must be an integer, not bool");
            return -1;
        }
        PyObject* fill_idx = PyNumber_Index(fill_obj);
        if (fill_idx == NULL) {
            return -1;
        }
        int overflow = 0;
        long fill_v = PyLong_AsLongAndOverflow(fill_idx, &overflow);
        Py_DECREF(fill_idx);
        if (fill_v == -1 && PyErr_Occurred()) {
            return -1;
        }
        if (overflow != 0 || fill_v < 0 || fill_v > 255) {
            PyErr_SetString(PyExc_ValueError, "fill byte must be in range 0..255");
            return -1;
        }
        fill = (int)fill_v;
    }
    if (req_size < 0) {
        PyErr_SetString(PyExc_ValueError, "size must be >= 0");
        return -1;
    }
    if (self->exports > 0) {
        PyErr_SetString(PyExc_BufferError, "cannot reinitialize AlignedBuffer while exported");
        return -1;
    }
    /* Transactional reallocation (BUG-22): acquire replacement storage BEFORE freeing old buffer. */
    void* new_data = NULL;
    if (req_size > 0) {
        new_data = cheetah_alloc_aligned((size_t)req_size);
        if (new_data == NULL) {
            PyErr_NoMemory();
            return -1;
        }
        memset(new_data, fill, (size_t)req_size);
    }
    if (self->data != NULL) {
        cheetah_free_aligned(self->data);
    }
    self->data = new_data;
    self->size = (size_t)req_size;
    return 0;
}

static int AlignedBuffer_getbuffer(AlignedBufferObject* self, Py_buffer* view, int flags) {
    void* ptr = (self->size > 0u) ? self->data : (void*)g_empty_aligned_dummy;
    if (PyBuffer_FillInfo(view, (PyObject*)self, ptr, (Py_ssize_t)self->size, 0, flags) != 0) {
        return -1;
    }
    self->exports++;
    return 0;
}

static void AlignedBuffer_releasebuffer(AlignedBufferObject* self, Py_buffer* view) {
    (void)view;
    if (self->exports > 0) {
        self->exports--;
    }
}

static Py_ssize_t AlignedBuffer_length(AlignedBufferObject* self) {
    return (Py_ssize_t)self->size;
}

static PyObject* AlignedBuffer_from_bytes(PyTypeObject* type, PyObject* arg) {
    Py_buffer view;
    if (PyObject_GetBuffer(arg, &view, PyBUF_SIMPLE) != 0) {
        return NULL;
    }
    AlignedBufferObject* obj = (AlignedBufferObject*)type->tp_alloc(type, 0);
    if (obj == NULL) {
        PyBuffer_Release(&view);
        return NULL;
    }
    if (view.len > 0) {
        obj->data = cheetah_alloc_aligned((size_t)view.len);
        if (obj->data == NULL) {
            PyBuffer_Release(&view);
            Py_DECREF(obj);
            return PyErr_NoMemory();
        }
        memcpy(obj->data, view.buf, (size_t)view.len);
        obj->size = (size_t)view.len;
    }
    PyBuffer_Release(&view);
    return (PyObject*)obj;
}

static PyObject* AlignedBuffer_tobytes(AlignedBufferObject* self, PyObject* ignored) {
    (void)ignored;
    const char* ptr = (self->size > 0u) ? (const char*)self->data : "";
    return PyBytes_FromStringAndSize(ptr, (Py_ssize_t)self->size);
}

static PyObject* AlignedBuffer_fill(AlignedBufferObject* self, PyObject* arg) {
    if (PyBool_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "fill byte must be an integer, not bool");
        return NULL;
    }
    PyObject* idx = PyNumber_Index(arg);
    if (idx == NULL) {
        return NULL;
    }
    long val = PyLong_AsLong(idx);
    Py_DECREF(idx);
    if (val == -1 && PyErr_Occurred()) {
        return NULL;
    }
    if (val < 0 || val > 255) {
        PyErr_SetString(PyExc_ValueError, "fill byte must be in range 0..255");
        return NULL;
    }
    if (self->size > 0u && self->data != NULL) {
        memset(self->data, (int)val, self->size);
    }
    Py_RETURN_NONE;
}

static PyObject* AlignedBuffer_get_address(AlignedBufferObject* self, void* closure) {
    (void)closure;
    void* ptr = (self->size > 0u) ? self->data : (void*)g_empty_aligned_dummy;
    return PyLong_FromUnsignedLongLong((unsigned long long)(uintptr_t)ptr);
}

static PyObject* AlignedBuffer_get_nbytes(AlignedBufferObject* self, void* closure) {
    (void)closure;
    return PyLong_FromSize_t(self->size);
}

static PyObject* AlignedBuffer_get_is_aligned(AlignedBufferObject* self, void* closure) {
    (void)closure;
    void* ptr = (self->size > 0u) ? self->data : (void*)g_empty_aligned_dummy;
    return PyBool_FromLong(is_aligned64(ptr));
}

static PyObject* AlignedBuffer_repr(AlignedBufferObject* self) {
    void* ptr = (self->size > 0u) ? self->data : (void*)g_empty_aligned_dummy;
    return PyUnicode_FromFormat("AlignedBuffer(size=%zu, address=%p)",
                                self->size,
                                ptr);
}

static PyBufferProcs AlignedBuffer_as_buffer = {
    .bf_getbuffer = (getbufferproc)AlignedBuffer_getbuffer,
    .bf_releasebuffer = (releasebufferproc)AlignedBuffer_releasebuffer,
};

static PySequenceMethods AlignedBuffer_as_sequence = {
    .sq_length = (lenfunc)AlignedBuffer_length,
};

static PyMethodDef AlignedBuffer_methods[] = {
    {"from_bytes", (PyCFunction)AlignedBuffer_from_bytes, METH_O | METH_CLASS,
     "Create a 64-byte aligned buffer initialized from any readable bytes-like object."},
    {"tobytes", (PyCFunction)AlignedBuffer_tobytes, METH_NOARGS,
     "Copy buffer contents into a Python bytes object."},
    {"fill", (PyCFunction)AlignedBuffer_fill, METH_O,
     "Fill every byte of the buffer with an integer in 0..255."},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef AlignedBuffer_getset[] = {
    {"address", (getter)AlignedBuffer_get_address, NULL, "Memory address of the 64-byte aligned backing allocation.", NULL},
    {"nbytes", (getter)AlignedBuffer_get_nbytes, NULL, "Size of the buffer in bytes.", NULL},
    {"is_aligned", (getter)AlignedBuffer_get_is_aligned, NULL, "Always True (64-byte aligned).", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject AlignedBufferType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cheetah_rs._cheetah_rs.AlignedBuffer",
    .tp_doc = "64-byte aligned writable buffer implementing the PEP 3118 buffer protocol.",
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
   _Plan: Thread-Safe Wrapper Around CheetahPlan*
   ============================================================================ */

typedef struct {
    PyObject_HEAD
    CheetahPlan* plan;
    uint32_t k;
    uint32_t r;
} PlanObject;

static void Plan_dealloc(PlanObject* self) {
    if (self->plan != NULL) {
        cheetah_plan_destroy(self->plan);
        self->plan = NULL;
    }
    Py_TYPE(self)->tp_free((PyObject*)self);
}

static PyObject* Plan_new(PyTypeObject* type, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"k", "r", "shard_bytes", "engine", "cpu_isa", "num_threads", NULL};
    PyObject* k_obj = NULL;
    PyObject* r_obj = NULL;
    PyObject* sb_obj = NULL;
    PyObject* engine_obj = NULL;
    PyObject* isa_obj = NULL;
    PyObject* threads_obj = NULL;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|OOOO", kwlist,
                                     &k_obj, &r_obj, &sb_obj,
                                     &engine_obj, &isa_obj, &threads_obj)) {
        return NULL;
    }
    uint32_t k_u32 = 0u;
    uint32_t r_u32 = 0u;
    size_t shard_bytes = 4096u;
    uint32_t engine_u32 = (uint32_t)CHEETAH_ENGINE_AUTO;
    uint32_t isa_u32 = (uint32_t)CHEETAH_ISA_AUTO;
    uint32_t threads_u32 = 1u;

    if (parse_u32_strict(k_obj, &k_u32, CHEETAH_MAX_SHARDS, CHEETAH_INVALID_COUNTS, "k") != 0) {
        return NULL;
    }
    if (parse_u32_strict(r_obj, &r_u32, CHEETAH_MAX_SHARDS, CHEETAH_INVALID_COUNTS, "r") != 0) {
        return NULL;
    }
    if (sb_obj != NULL) {
        if (parse_shard_bytes_strict(sb_obj, &shard_bytes) != 0) {
            return NULL;
        }
    }
    if (engine_obj != NULL) {
        if (parse_u32_strict(engine_obj, &engine_u32, (uint32_t)CHEETAH_ENGINE_TOWER_LCH,
                             CHEETAH_INVALID_ARGUMENT, "engine") != 0) {
            return NULL;
        }
    }
    if (isa_obj != NULL) {
        if (parse_u32_strict(isa_obj, &isa_u32, (uint32_t)CHEETAH_ISA_AVX512,
                             CHEETAH_INVALID_ARGUMENT, "cpu_isa") != 0) {
            return NULL;
        }
    }
    if (threads_obj != NULL) {
        if (parse_u32_strict(threads_obj, &threads_u32, UINT32_MAX,
                             CHEETAH_INVALID_ARGUMENT, "num_threads") != 0) {
            return NULL;
        }
    }
    if (k_u32 == 0u || (uint64_t)k_u32 + (uint64_t)r_u32 > (uint64_t)CHEETAH_MAX_SHARDS) {
        raise_cheetah_error(CHEETAH_INVALID_COUNTS,
                            "require 1 <= k and k + r <= 16777216");
        return NULL;
    }

    CheetahOptions opts = cheetah_options_default();
    opts.engine = (CheetahEngine)engine_u32;
    opts.cpu_isa = (CheetahCpuIsa)isa_u32;
    opts.num_threads = threads_u32;

    CheetahPlan* plan = NULL;
    CheetahResult rc = CHEETAH_SUCCESS;
    Py_BEGIN_ALLOW_THREADS
    rc = cheetah_plan_create(k_u32, r_u32, shard_bytes, &opts, &plan);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_create failed");
        return NULL;
    }

    PlanObject* self = (PlanObject*)type->tp_alloc(type, 0);
    if (self == NULL) {
        cheetah_plan_destroy(plan);
        return NULL;
    }
    self->plan = plan;
    self->k = k_u32;
    self->r = r_u32;
    return (PyObject*)self;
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
    return PyLong_FromUnsignedLong((unsigned long)cheetah_plan_engine(self->plan));
}

static PyObject* Plan_get_engine_detail(PlanObject* self, void* closure) {
    (void)closure;
    return PyUnicode_FromString(cheetah_plan_engine_detail(self->plan));
}

static PyObject* Plan_get_isa(PlanObject* self, void* closure) {
    (void)closure;
    return PyLong_FromUnsignedLong((unsigned long)cheetah_plan_isa(self->plan));
}

static PyObject* Plan_get_num_threads(PlanObject* self, void* closure) {
    (void)closure;
    return PyLong_FromUnsignedLong((unsigned long)cheetah_plan_num_threads(self->plan));
}

static PyObject* Plan_workspace_bytes(PlanObject* self, PyObject* arg) {
    size_t sb = 0u;
    if (parse_shard_bytes_strict(arg, &sb) != 0) return NULL;
    const size_t res = cheetah_plan_workspace_bytes(self->plan, sb);
    if (self->r > 0u && res == 0u) {
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "workspace size overflow");
        return NULL;
    }
    return PyLong_FromSize_t(res);
}

static PyObject* Plan_verify_workspace_bytes(PlanObject* self, PyObject* arg) {
    size_t sb = 0u;
    if (parse_shard_bytes_strict(arg, &sb) != 0) return NULL;
    return PyLong_FromSize_t(cheetah_plan_verify_workspace_bytes(self->plan, sb));
}

static PyObject* Plan_correct_workspace_bytes(PlanObject* self, PyObject* arg) {
    size_t sb = 0u;
    if (parse_shard_bytes_strict(arg, &sb) != 0) return NULL;
    const size_t res = cheetah_plan_correct_workspace_bytes(self->plan, sb);
    if (self->r > 0u && res == 0u) {
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "correct workspace size overflow");
        return NULL;
    }
    return PyLong_FromSize_t(res);
}

/* --- encode_into(data_shards, parity_out, workspace=None) --- */
static PyObject* Plan_encode_into(PlanObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"data_shards", "parity_out", "workspace", NULL};
    PyObject* data_obj = NULL;
    PyObject* parity_obj = NULL;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|O", kwlist, &data_obj, &parity_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const int use_stack = ((uint64_t)K + (uint64_t)R <= (uint64_t)CHEETAH_PY_STACK_MAX);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_pres[CHEETAH_PY_STACK_MAX];
    MemInterval st_ivs[CHEETAH_PY_STACK_MAX + 1u];
    const void* st_orig_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_rec_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_unaligned_in[CHEETAH_PY_STACK_MAX];
    uint32_t st_unaligned_out[CHEETAH_PY_STACK_MAX];

    BufferList data_bl, par_bl;
    WorkspaceHolder ws;
    buffer_list_init(&data_bl);
    buffer_list_init(&par_bl);
    workspace_holder_init(&ws);

    const void** orig_ptrs = NULL;
    void** rec_ptrs = NULL;
    uint8_t* stage_slab = NULL;
    uint32_t* unaligned_in = NULL;
    uint32_t* unaligned_out = NULL;
    MemInterval* ivs = NULL;
    PyObject* ret = NULL;

    size_t S = 0u;
    if (buffer_list_acquire_ex(data_obj, K, 0, 0, NULL, "data_shards", &data_bl, &S,
                               use_stack ? st_views : NULL,
                               use_stack ? st_pres : NULL,
                               use_stack ? K : 0u) != 0) goto cleanup;
    if (buffer_list_acquire_ex(parity_obj, R, 1, 0, NULL, "parity_out", &par_bl, &S,
                               use_stack ? (st_views + K) : NULL,
                               use_stack ? (st_pres + K) : NULL,
                               use_stack ? R : 0u) != 0) goto cleanup;

    if (R == 0u) {
        Py_INCREF(Py_None);
        ret = Py_None;
        goto cleanup;
    }

    const size_t req_ws = cheetah_plan_workspace_bytes(self->plan, S);
    if (workspace_holder_acquire(ws_obj, req_ws, &ws) != 0) goto cleanup;

    const size_t max_iv = (size_t)K + (size_t)R + (ws.has_view ? 1u : 0u);
    if (use_stack) {
        ivs = st_ivs;
    } else {
        ivs = (MemInterval*)malloc(max_iv * sizeof(MemInterval));
        if (ivs == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }
    size_t iv_n = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (push_interval(ivs, &iv_n, data_bl.views[i].buf, S, 0u) != 0) goto cleanup;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (push_interval(ivs, &iv_n, par_bl.views[r].buf, S, 1u) != 0) goto cleanup;
    }
    if (ws.has_view && ws.ptr != NULL) {
        if (push_interval(ivs, &iv_n, ws.ptr, ws.size, 1u) != 0) goto cleanup;
    }
    if (check_intervals_no_write_overlap(ivs, iv_n) != 0) goto cleanup;

    if (use_stack) {
        orig_ptrs = st_orig_ptrs;
        rec_ptrs = st_rec_ptrs;
    } else {
        orig_ptrs = (const void**)malloc((size_t)K * sizeof(const void*));
        rec_ptrs = (void**)malloc((size_t)R * sizeof(void*));
        if (orig_ptrs == NULL || rec_ptrs == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }

    size_t n_stage_in = 0u;
    size_t n_stage_out = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (!is_aligned64(data_bl.views[i].buf)) n_stage_in++;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (!is_aligned64(par_bl.views[r].buf)) n_stage_out++;
    }

    if (n_stage_in + n_stage_out > 0u) {
        size_t total_stage = 0u;
        if (mul_size_overflow(n_stage_in + n_stage_out, S, &total_stage)) {
            PyErr_NoMemory();
            goto cleanup;
        }
        stage_slab = (uint8_t*)cheetah_alloc_aligned(total_stage);
        if (stage_slab == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
        if (n_stage_in > 0u) {
            unaligned_in = use_stack ? st_unaligned_in : (uint32_t*)malloc(n_stage_in * sizeof(uint32_t));
            if (unaligned_in == NULL) {
                PyErr_NoMemory();
                goto cleanup;
            }
        }
        if (n_stage_out > 0u) {
            unaligned_out = use_stack ? st_unaligned_out : (uint32_t*)malloc(n_stage_out * sizeof(uint32_t));
            if (unaligned_out == NULL) {
                PyErr_NoMemory();
                goto cleanup;
            }
        }
    }

    size_t slot = 0u;
    size_t ui = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (is_aligned64(data_bl.views[i].buf)) {
            orig_ptrs[i] = data_bl.views[i].buf;
        } else {
            orig_ptrs[i] = stage_slab + slot * S;
            unaligned_in[ui++] = i;
            slot++;
        }
    }
    size_t uo = 0u;
    for (uint32_t r = 0u; r < R; ++r) {
        if (is_aligned64(par_bl.views[r].buf)) {
            rec_ptrs[r] = par_bl.views[r].buf;
        } else {
            rec_ptrs[r] = stage_slab + slot * S;
            unaligned_out[uo++] = r;
            slot++;
        }
    }

    CheetahResult rc = CHEETAH_SUCCESS;
    Py_BEGIN_ALLOW_THREADS
    for (size_t t = 0u; t < n_stage_in; ++t) {
        const uint32_t idx = unaligned_in[t];
        memcpy((void*)orig_ptrs[idx], data_bl.views[idx].buf, S);
    }
    rc = cheetah_plan_encode(self->plan, S, orig_ptrs, rec_ptrs, ws.ptr, ws.size);
    if (rc == CHEETAH_SUCCESS) {
        for (size_t t = 0u; t < n_stage_out; ++t) {
            const uint32_t idx = unaligned_out[t];
            memcpy(par_bl.views[idx].buf, rec_ptrs[idx], S);
        }
    }
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_encode failed");
        goto cleanup;
    }
    Py_INCREF(Py_None);
    ret = Py_None;

cleanup:
    if (ivs != NULL && ivs != st_ivs) free(ivs);
    if (unaligned_in != NULL && unaligned_in != st_unaligned_in) free(unaligned_in);
    if (unaligned_out != NULL && unaligned_out != st_unaligned_out) free(unaligned_out);
    if (stage_slab != NULL) cheetah_free_aligned(stage_slab);
    if (orig_ptrs != NULL && orig_ptrs != st_orig_ptrs) free(orig_ptrs);
    if (rec_ptrs != NULL && rec_ptrs != st_rec_ptrs) free(rec_ptrs);
    workspace_holder_release(&ws);
    buffer_list_release(&par_bl);
    buffer_list_release(&data_bl);
    return ret;
}

/* --- encode_bytes(data_shards, workspace=None) -> list[bytes] --- */
static PyObject* Plan_encode_bytes(PlanObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"data_shards", "workspace", NULL};
    PyObject* data_obj = NULL;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|O", kwlist, &data_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const int use_stack = ((uint64_t)K + (uint64_t)R <= (uint64_t)CHEETAH_PY_STACK_MAX);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_pres[CHEETAH_PY_STACK_MAX];
    MemInterval st_ivs[CHEETAH_PY_STACK_MAX + 1u];
    const void* st_orig_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_rec_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_unaligned_in[CHEETAH_PY_STACK_MAX];

    BufferList data_bl;
    WorkspaceHolder ws;
    buffer_list_init(&data_bl);
    workspace_holder_init(&ws);

    const void** orig_ptrs = NULL;
    void** rec_ptrs = NULL;
    uint8_t* slab = NULL;
    uint32_t* unaligned_in = NULL;
    MemInterval* ivs = NULL;
    PyObject* ret = NULL;

    size_t S = 0u;
    if (buffer_list_acquire_ex(data_obj, K, 0, 0, NULL, "data_shards", &data_bl, &S,
                               use_stack ? st_views : NULL,
                               use_stack ? st_pres : NULL,
                               use_stack ? K : 0u) != 0) goto cleanup;

    if (R == 0u) {
        ret = PyList_New(0);
        goto cleanup;
    }

    const size_t req_ws = cheetah_plan_workspace_bytes(self->plan, S);
    if (workspace_holder_acquire(ws_obj, req_ws, &ws) != 0) goto cleanup;

    if (ws.has_view && ws.ptr != NULL) {
        if (use_stack) {
            ivs = st_ivs;
        } else {
            ivs = (MemInterval*)malloc(((size_t)K + 1u) * sizeof(MemInterval));
            if (ivs == NULL) {
                PyErr_NoMemory();
                goto cleanup;
            }
        }
        size_t iv_n = 0u;
        for (uint32_t i = 0u; i < K; ++i) {
            if (push_interval(ivs, &iv_n, data_bl.views[i].buf, S, 0u) != 0) goto cleanup;
        }
        if (push_interval(ivs, &iv_n, ws.ptr, ws.size, 1u) != 0) goto cleanup;
        if (check_intervals_no_write_overlap(ivs, iv_n) != 0) goto cleanup;
    }

    size_t n_stage_in = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (!is_aligned64(data_bl.views[i].buf)) n_stage_in++;
    }
    size_t total_slots = 0u;
    size_t slab_bytes = 0u;
    if (add_size_overflow((size_t)R, n_stage_in, &total_slots) ||
        mul_size_overflow(total_slots, S, &slab_bytes)) {
        PyErr_NoMemory();
        goto cleanup;
    }
    slab = (uint8_t*)cheetah_alloc_aligned(slab_bytes);
    if (use_stack) {
        orig_ptrs = st_orig_ptrs;
        rec_ptrs = st_rec_ptrs;
    } else {
        orig_ptrs = (const void**)malloc((size_t)K * sizeof(const void*));
        rec_ptrs = (void**)malloc((size_t)R * sizeof(void*));
    }
    if (slab == NULL || orig_ptrs == NULL || rec_ptrs == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }
    if (n_stage_in > 0u) {
        unaligned_in = use_stack ? st_unaligned_in : (uint32_t*)malloc(n_stage_in * sizeof(uint32_t));
        if (unaligned_in == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }

    for (uint32_t r = 0u; r < R; ++r) {
        rec_ptrs[r] = slab + (size_t)r * S;
    }
    size_t slot = (size_t)R;
    size_t ui = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (is_aligned64(data_bl.views[i].buf)) {
            orig_ptrs[i] = data_bl.views[i].buf;
        } else {
            orig_ptrs[i] = slab + slot * S;
            unaligned_in[ui++] = i;
            slot++;
        }
    }

    CheetahResult rc = CHEETAH_SUCCESS;
    Py_BEGIN_ALLOW_THREADS
    for (size_t t = 0u; t < n_stage_in; ++t) {
        const uint32_t idx = unaligned_in[t];
        memcpy((void*)orig_ptrs[idx], data_bl.views[idx].buf, S);
    }
    rc = cheetah_plan_encode(self->plan, S, orig_ptrs, rec_ptrs, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_encode failed");
        goto cleanup;
    }

    ret = PyList_New((Py_ssize_t)R);
    if (ret == NULL) goto cleanup;
    for (uint32_t r = 0u; r < R; ++r) {
        PyObject* b = PyBytes_FromStringAndSize((const char*)(slab + (size_t)r * S), (Py_ssize_t)S);
        if (b == NULL) {
            Py_DECREF(ret);
            ret = NULL;
            goto cleanup;
        }
        PyList_SET_ITEM(ret, (Py_ssize_t)r, b);
    }

cleanup:
    if (ivs != NULL && ivs != st_ivs) free(ivs);
    if (unaligned_in != NULL && unaligned_in != st_unaligned_in) free(unaligned_in);
    if (orig_ptrs != NULL && orig_ptrs != st_orig_ptrs) free(orig_ptrs);
    if (rec_ptrs != NULL && rec_ptrs != st_rec_ptrs) free(rec_ptrs);
    if (slab != NULL) cheetah_free_aligned(slab);
    workspace_holder_release(&ws);
    buffer_list_release(&data_bl);
    return ret;
}

/* --- decode_into(data_shards, parity_shards, recovered_data, recovered_parity=None, decode_all=False, workspace=None) --- */
static PyObject* Plan_decode_into(PlanObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {
        "data_shards", "parity_shards", "recovered_data",
        "recovered_parity", "decode_all", "workspace", NULL
    };
    PyObject* data_obj = NULL;
    PyObject* par_obj = NULL;
    PyObject* rec_data_obj = NULL;
    PyObject* rec_par_obj = Py_None;
    int decode_all = 0;
    PyObject* ws_obj = Py_None;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOO|OpO", kwlist,
                                     &data_obj, &par_obj, &rec_data_obj,
                                     &rec_par_obj, &decode_all, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const int use_stack = ((uint64_t)K + (uint64_t)R <= (uint64_t)CHEETAH_PY_STACK_MAX);

    Py_buffer st_views_in[CHEETAH_PY_STACK_MAX];
    uint8_t st_pres_in[CHEETAH_PY_STACK_MAX];
    Py_buffer st_views_out[CHEETAH_PY_STACK_MAX];
    uint8_t st_pres_out[CHEETAH_PY_STACK_MAX];
    uint8_t st_need_data[CHEETAH_PY_STACK_MAX];
    uint8_t st_need_par[CHEETAH_PY_STACK_MAX];
    MemInterval st_ivs[2u * CHEETAH_PY_STACK_MAX + 1u];
    const void* st_orig_ptrs[CHEETAH_PY_STACK_MAX];
    const void* st_par_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_rec_orig_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_rec_par_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_in_d_buf[CHEETAH_PY_STACK_MAX];
    uint32_t st_in_p_buf[CHEETAH_PY_STACK_MAX];
    uint32_t st_out_d_buf[CHEETAH_PY_STACK_MAX];
    uint32_t st_out_p_buf[CHEETAH_PY_STACK_MAX];

    BufferList data_bl, par_bl, out_data_bl, out_par_bl;
    WorkspaceHolder ws;
    buffer_list_init(&data_bl);
    buffer_list_init(&par_bl);
    buffer_list_init(&out_data_bl);
    buffer_list_init(&out_par_bl);
    workspace_holder_init(&ws);

    uint8_t* need_data = NULL;
    uint8_t* need_par = NULL;
    const void** orig_ptrs = NULL;
    const void** par_ptrs = NULL;
    void** rec_orig_ptrs = NULL;
    void** rec_par_ptrs = NULL;
    uint8_t* stage_slab = NULL;
    uint32_t* st_in_d = NULL;
    uint32_t* st_in_p = NULL;
    uint32_t* st_out_d = NULL;
    uint32_t* st_out_p = NULL;
    MemInterval* ivs = NULL;
    PyObject* ret = NULL;

    size_t S = 0u;
    if (buffer_list_acquire_ex(data_obj, K, 0, 1, NULL, "data_shards", &data_bl, &S,
                               use_stack ? st_views_in : NULL,
                               use_stack ? st_pres_in : NULL,
                               use_stack ? K : 0u) != 0) goto cleanup;
    if (buffer_list_acquire_ex(par_obj, R, 0, 1, NULL, "parity_shards", &par_bl, &S,
                               use_stack ? (st_views_in + K) : NULL,
                               use_stack ? (st_pres_in + K) : NULL,
                               use_stack ? R : 0u) != 0) goto cleanup;

    uint32_t lost_d = 0u;
    uint32_t lost_p = 0u;
    if (use_stack) {
        need_data = st_need_data;
        memset(need_data, 0, K);
    } else {
        need_data = (uint8_t*)calloc(K, 1u);
        if (need_data == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }
    for (uint32_t i = 0u; i < K; ++i) {
        if (!data_bl.present[i]) {
            need_data[i] = 1u;
            lost_d++;
        }
    }
    if (R > 0u) {
        if (use_stack) {
            need_par = st_need_par;
            memset(need_par, 0, R);
        } else {
            need_par = (uint8_t*)calloc(R, 1u);
            if (need_par == NULL) {
                PyErr_NoMemory();
                goto cleanup;
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (!par_bl.present[r]) {
                need_par[r] = 1u;
                lost_p++;
            }
        }
    }

    if ((uint64_t)lost_d + (uint64_t)lost_p > (uint64_t)R) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "more than r shards are missing");
        goto cleanup;
    }
    if (S == 0u) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "no surviving shards provided");
        goto cleanup;
    }

    if (lost_d > 0u) {
        if (rec_data_obj == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT,
                                "recovered_data must be provided when original shards are missing");
            goto cleanup;
        }
        if (buffer_list_acquire_ex(rec_data_obj, K, 1, 0, need_data, "recovered_data", &out_data_bl, &S,
                                   use_stack ? st_views_out : NULL,
                                   use_stack ? st_pres_out : NULL,
                                   use_stack ? K : 0u) != 0) {
            goto cleanup;
        }
    }
    if (decode_all && lost_p > 0u) {
        if (rec_par_obj == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT,
                                "recovered_parity must be provided when decode_all=True and parity shards are missing");
            goto cleanup;
        }
        if (buffer_list_acquire_ex(rec_par_obj, R, 1, 0, need_par, "recovered_parity", &out_par_bl, &S,
                                   use_stack ? (st_views_out + K) : NULL,
                                   use_stack ? (st_pres_out + K) : NULL,
                                   use_stack ? R : 0u) != 0) {
            goto cleanup;
        }
    }

    if (lost_d == 0u && (!decode_all || lost_p == 0u)) {
        Py_INCREF(Py_None);
        ret = Py_None;
        goto cleanup;
    }

    const size_t req_ws = cheetah_plan_workspace_bytes(self->plan, S);
    if (workspace_holder_acquire(ws_obj, req_ws, &ws) != 0) goto cleanup;

    const size_t max_iv = (size_t)K + (size_t)R + (size_t)lost_d + (decode_all ? (size_t)lost_p : 0u) + 1u;
    if (use_stack) {
        ivs = st_ivs;
    } else {
        ivs = (MemInterval*)malloc(max_iv * sizeof(MemInterval));
        if (ivs == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }
    size_t iv_n = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (data_bl.present[i]) {
            if (push_interval(ivs, &iv_n, data_bl.views[i].buf, S, 0u) != 0) goto cleanup;
        } else if (out_data_bl.present != NULL && out_data_bl.present[i]) {
            if (push_interval(ivs, &iv_n, out_data_bl.views[i].buf, S, 1u) != 0) goto cleanup;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (par_bl.present[r]) {
            if (push_interval(ivs, &iv_n, par_bl.views[r].buf, S, 0u) != 0) goto cleanup;
        } else if (decode_all && out_par_bl.present != NULL && out_par_bl.present[r]) {
            if (push_interval(ivs, &iv_n, out_par_bl.views[r].buf, S, 1u) != 0) goto cleanup;
        }
    }
    if (ws.has_view && ws.ptr != NULL) {
        if (push_interval(ivs, &iv_n, ws.ptr, ws.size, 1u) != 0) goto cleanup;
    }
    if (check_intervals_no_write_overlap(ivs, iv_n) != 0) goto cleanup;

    if (use_stack) {
        orig_ptrs = st_orig_ptrs;
        rec_orig_ptrs = st_rec_orig_ptrs;
        memset(orig_ptrs, 0, (size_t)K * sizeof(const void*));
        memset(rec_orig_ptrs, 0, (size_t)K * sizeof(void*));
        if (R > 0u) {
            par_ptrs = st_par_ptrs;
            rec_par_ptrs = st_rec_par_ptrs;
            memset(par_ptrs, 0, (size_t)R * sizeof(const void*));
            memset(rec_par_ptrs, 0, (size_t)R * sizeof(void*));
        }
    } else {
        orig_ptrs = (const void**)calloc(K, sizeof(const void*));
        rec_orig_ptrs = (void**)calloc(K, sizeof(void*));
        if (R > 0u) {
            par_ptrs = (const void**)calloc(R, sizeof(const void*));
            rec_par_ptrs = (void**)calloc(R, sizeof(void*));
        }
        if (orig_ptrs == NULL || rec_orig_ptrs == NULL ||
            (R > 0u && (par_ptrs == NULL || rec_par_ptrs == NULL))) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }

    size_t n_in_d = 0u, n_in_p = 0u, n_out_d = 0u, n_out_p = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (data_bl.present[i] && !is_aligned64(data_bl.views[i].buf)) n_in_d++;
        if (lost_d > 0u && out_data_bl.present[i] && !is_aligned64(out_data_bl.views[i].buf)) n_out_d++;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (par_bl.present[r] && !is_aligned64(par_bl.views[r].buf)) n_in_p++;
        if (decode_all && lost_p > 0u && out_par_bl.present[r] && !is_aligned64(out_par_bl.views[r].buf)) n_out_p++;
    }

    const size_t total_st = n_in_d + n_in_p + n_out_d + n_out_p;
    if (total_st > 0u) {
        size_t stage_bytes = 0u;
        if (mul_size_overflow(total_st, S, &stage_bytes)) {
            PyErr_NoMemory();
            goto cleanup;
        }
        stage_slab = (uint8_t*)cheetah_alloc_aligned(stage_bytes);
        if (stage_slab == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
        if (n_in_d > 0u) {
            st_in_d = use_stack ? st_in_d_buf : (uint32_t*)malloc(n_in_d * sizeof(uint32_t));
            if (st_in_d == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
        if (n_in_p > 0u) {
            st_in_p = use_stack ? st_in_p_buf : (uint32_t*)malloc(n_in_p * sizeof(uint32_t));
            if (st_in_p == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
        if (n_out_d > 0u) {
            st_out_d = use_stack ? st_out_d_buf : (uint32_t*)malloc(n_out_d * sizeof(uint32_t));
            if (st_out_d == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
        if (n_out_p > 0u) {
            st_out_p = use_stack ? st_out_p_buf : (uint32_t*)malloc(n_out_p * sizeof(uint32_t));
            if (st_out_p == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
    }

    size_t slot = 0u, ci_d = 0u, ci_p = 0u, co_d = 0u, co_p = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (data_bl.present[i]) {
            if (is_aligned64(data_bl.views[i].buf)) {
                orig_ptrs[i] = data_bl.views[i].buf;
            } else {
                orig_ptrs[i] = stage_slab + slot * S;
                st_in_d[ci_d++] = i;
                slot++;
            }
        } else if (lost_d > 0u && out_data_bl.present[i]) {
            if (is_aligned64(out_data_bl.views[i].buf)) {
                rec_orig_ptrs[i] = out_data_bl.views[i].buf;
            } else {
                rec_orig_ptrs[i] = stage_slab + slot * S;
                st_out_d[co_d++] = i;
                slot++;
            }
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (par_bl.present[r]) {
            if (is_aligned64(par_bl.views[r].buf)) {
                par_ptrs[r] = par_bl.views[r].buf;
            } else {
                par_ptrs[r] = stage_slab + slot * S;
                st_in_p[ci_p++] = r;
                slot++;
            }
        } else if (decode_all && lost_p > 0u && out_par_bl.present[r]) {
            if (is_aligned64(out_par_bl.views[r].buf)) {
                rec_par_ptrs[r] = out_par_bl.views[r].buf;
            } else {
                rec_par_ptrs[r] = stage_slab + slot * S;
                st_out_p[co_p++] = r;
                slot++;
            }
        }
    }

    const uint32_t dflags = decode_all ? CHEETAH_DECODE_ALL : CHEETAH_DECODE_DATA_ONLY;
    CheetahResult rc = CHEETAH_SUCCESS;
    Py_BEGIN_ALLOW_THREADS
    for (size_t t = 0u; t < n_in_d; ++t) {
        const uint32_t idx = st_in_d[t];
        memcpy((void*)orig_ptrs[idx], data_bl.views[idx].buf, S);
    }
    for (size_t t = 0u; t < n_in_p; ++t) {
        const uint32_t idx = st_in_p[t];
        memcpy((void*)par_ptrs[idx], par_bl.views[idx].buf, S);
    }
    rc = cheetah_plan_decode_ex(self->plan, S, orig_ptrs, par_ptrs,
                                rec_orig_ptrs, decode_all ? rec_par_ptrs : NULL,
                                dflags, ws.ptr, ws.size);
    if (rc == CHEETAH_SUCCESS) {
        for (size_t t = 0u; t < n_out_d; ++t) {
            const uint32_t idx = st_out_d[t];
            memcpy(out_data_bl.views[idx].buf, rec_orig_ptrs[idx], S);
        }
        for (size_t t = 0u; t < n_out_p; ++t) {
            const uint32_t idx = st_out_p[t];
            memcpy(out_par_bl.views[idx].buf, rec_par_ptrs[idx], S);
        }
    }
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_decode_ex failed");
        goto cleanup;
    }
    Py_INCREF(Py_None);
    ret = Py_None;

cleanup:
    if (ivs != NULL && ivs != st_ivs) free(ivs);
    if (st_in_d != NULL && st_in_d != st_in_d_buf) free(st_in_d);
    if (st_in_p != NULL && st_in_p != st_in_p_buf) free(st_in_p);
    if (st_out_d != NULL && st_out_d != st_out_d_buf) free(st_out_d);
    if (st_out_p != NULL && st_out_p != st_out_p_buf) free(st_out_p);
    if (stage_slab != NULL) cheetah_free_aligned(stage_slab);
    if (orig_ptrs != NULL && orig_ptrs != st_orig_ptrs) free(orig_ptrs);
    if (par_ptrs != NULL && par_ptrs != st_par_ptrs) free(par_ptrs);
    if (rec_orig_ptrs != NULL && rec_orig_ptrs != st_rec_orig_ptrs) free(rec_orig_ptrs);
    if (rec_par_ptrs != NULL && rec_par_ptrs != st_rec_par_ptrs) free(rec_par_ptrs);
    if (need_data != NULL && need_data != st_need_data) free(need_data);
    if (need_par != NULL && need_par != st_need_par) free(need_par);
    workspace_holder_release(&ws);
    buffer_list_release(&out_par_bl);
    buffer_list_release(&out_data_bl);
    buffer_list_release(&par_bl);
    buffer_list_release(&data_bl);
    return ret;
}

/* --- decode_bytes(data_shards, parity_shards, decode_all=False, workspace=None) --- */
static PyObject* Plan_decode_bytes(PlanObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"data_shards", "parity_shards", "decode_all", "workspace", NULL};
    PyObject* data_obj = NULL;
    PyObject* par_obj = NULL;
    int decode_all = 0;
    PyObject* ws_obj = Py_None;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|pO", kwlist,
                                     &data_obj, &par_obj, &decode_all, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    const int use_stack = ((uint64_t)K + (uint64_t)R <= (uint64_t)CHEETAH_PY_STACK_MAX);

    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_pres[CHEETAH_PY_STACK_MAX];
    MemInterval st_ivs[CHEETAH_PY_STACK_MAX + 1u];
    const void* st_orig_ptrs[CHEETAH_PY_STACK_MAX];
    const void* st_par_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_rec_orig_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_rec_par_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_in_d_buf[CHEETAH_PY_STACK_MAX];
    uint32_t st_in_p_buf[CHEETAH_PY_STACK_MAX];

    BufferList data_bl, par_bl;
    WorkspaceHolder ws;
    buffer_list_init(&data_bl);
    buffer_list_init(&par_bl);
    workspace_holder_init(&ws);

    const void** orig_ptrs = NULL;
    const void** par_ptrs = NULL;
    void** rec_orig_ptrs = NULL;
    void** rec_par_ptrs = NULL;
    uint8_t* slab = NULL;
    uint32_t* st_in_d = NULL;
    uint32_t* st_in_p = NULL;
    MemInterval* ivs = NULL;
    PyObject* ret = NULL;

    size_t S = 0u;
    if (buffer_list_acquire_ex(data_obj, K, 0, 1, NULL, "data_shards", &data_bl, &S,
                               use_stack ? st_views : NULL,
                               use_stack ? st_pres : NULL,
                               use_stack ? K : 0u) != 0) goto cleanup;
    if (buffer_list_acquire_ex(par_obj, R, 0, 1, NULL, "parity_shards", &par_bl, &S,
                               use_stack ? (st_views + K) : NULL,
                               use_stack ? (st_pres + K) : NULL,
                               use_stack ? R : 0u) != 0) goto cleanup;

    uint32_t lost_d = 0u, lost_p = 0u;
    size_t n_in_d = 0u, n_in_p = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (!data_bl.present[i]) lost_d++;
        else if (!is_aligned64(data_bl.views[i].buf)) n_in_d++;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (!par_bl.present[r]) lost_p++;
        else if (!is_aligned64(par_bl.views[r].buf)) n_in_p++;
    }

    if ((uint64_t)lost_d + (uint64_t)lost_p > (uint64_t)R) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "more than r shards are missing");
        goto cleanup;
    }
    if (S == 0u) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "no surviving shards provided");
        goto cleanup;
    }

    const uint32_t need_out_p = decode_all ? lost_p : 0u;
    if (lost_d > 0u || need_out_p > 0u) {
        const size_t req_ws = cheetah_plan_workspace_bytes(self->plan, S);
        if (workspace_holder_acquire(ws_obj, req_ws, &ws) != 0) goto cleanup;

        if (ws.has_view && ws.ptr != NULL) {
            if (use_stack) {
                ivs = st_ivs;
            } else {
                ivs = (MemInterval*)malloc(((size_t)K + (size_t)R + 1u) * sizeof(MemInterval));
                if (ivs == NULL) {
                    PyErr_NoMemory();
                    goto cleanup;
                }
            }
            size_t iv_n = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                if (data_bl.present[i] && push_interval(ivs, &iv_n, data_bl.views[i].buf, S, 0u) != 0) goto cleanup;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                if (par_bl.present[r] && push_interval(ivs, &iv_n, par_bl.views[r].buf, S, 0u) != 0) goto cleanup;
            }
            if (push_interval(ivs, &iv_n, ws.ptr, ws.size, 1u) != 0) goto cleanup;
            if (check_intervals_no_write_overlap(ivs, iv_n) != 0) goto cleanup;
        }

        const size_t total_slots = (size_t)lost_d + (size_t)need_out_p + n_in_d + n_in_p;
        size_t slab_bytes = 0u;
        if (mul_size_overflow(total_slots, S, &slab_bytes)) {
            PyErr_NoMemory();
            goto cleanup;
        }
        slab = (uint8_t*)cheetah_alloc_aligned(slab_bytes);
        if (use_stack) {
            orig_ptrs = st_orig_ptrs;
            rec_orig_ptrs = st_rec_orig_ptrs;
            memset(orig_ptrs, 0, (size_t)K * sizeof(const void*));
            memset(rec_orig_ptrs, 0, (size_t)K * sizeof(void*));
            if (R > 0u) {
                par_ptrs = st_par_ptrs;
                rec_par_ptrs = st_rec_par_ptrs;
                memset(par_ptrs, 0, (size_t)R * sizeof(const void*));
                memset(rec_par_ptrs, 0, (size_t)R * sizeof(void*));
            }
        } else {
            orig_ptrs = (const void**)calloc(K, sizeof(const void*));
            rec_orig_ptrs = (void**)calloc(K, sizeof(void*));
            if (R > 0u) {
                par_ptrs = (const void**)calloc(R, sizeof(const void*));
                rec_par_ptrs = (void**)calloc(R, sizeof(void*));
            }
        }
        if (slab == NULL || orig_ptrs == NULL || rec_orig_ptrs == NULL ||
            (R > 0u && (par_ptrs == NULL || rec_par_ptrs == NULL))) {
            PyErr_NoMemory();
            goto cleanup;
        }
        if (n_in_d > 0u) {
            st_in_d = use_stack ? st_in_d_buf : (uint32_t*)malloc(n_in_d * sizeof(uint32_t));
            if (st_in_d == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
        if (n_in_p > 0u) {
            st_in_p = use_stack ? st_in_p_buf : (uint32_t*)malloc(n_in_p * sizeof(uint32_t));
            if (st_in_p == NULL) { PyErr_NoMemory(); goto cleanup; }
        }

        size_t slot = 0u, ci_d = 0u, ci_p = 0u;
        for (uint32_t i = 0u; i < K; ++i) {
            if (data_bl.present[i]) {
                if (is_aligned64(data_bl.views[i].buf)) {
                    orig_ptrs[i] = data_bl.views[i].buf;
                } else {
                    orig_ptrs[i] = slab + slot * S;
                    st_in_d[ci_d++] = i;
                    slot++;
                }
            } else {
                rec_orig_ptrs[i] = slab + slot * S;
                slot++;
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (par_bl.present[r]) {
                if (is_aligned64(par_bl.views[r].buf)) {
                    par_ptrs[r] = par_bl.views[r].buf;
                } else {
                    par_ptrs[r] = slab + slot * S;
                    st_in_p[ci_p++] = r;
                    slot++;
                }
            } else if (decode_all) {
                rec_par_ptrs[r] = slab + slot * S;
                slot++;
            }
        }

        const uint32_t dflags = decode_all ? CHEETAH_DECODE_ALL : CHEETAH_DECODE_DATA_ONLY;
        CheetahResult rc = CHEETAH_SUCCESS;
        Py_BEGIN_ALLOW_THREADS
        for (size_t t = 0u; t < n_in_d; ++t) {
            const uint32_t idx = st_in_d[t];
            memcpy((void*)orig_ptrs[idx], data_bl.views[idx].buf, S);
        }
        for (size_t t = 0u; t < n_in_p; ++t) {
            const uint32_t idx = st_in_p[t];
            memcpy((void*)par_ptrs[idx], par_bl.views[idx].buf, S);
        }
        rc = cheetah_plan_decode_ex(self->plan, S, orig_ptrs, par_ptrs,
                                    rec_orig_ptrs, decode_all ? rec_par_ptrs : NULL,
                                    dflags, ws.ptr, ws.size);
        Py_END_ALLOW_THREADS

        if (rc != CHEETAH_SUCCESS) {
            raise_cheetah_error(rc, "cheetah_plan_decode_ex failed");
            goto cleanup;
        }
    }

    PyObject* data_list = PyList_New((Py_ssize_t)K);
    if (data_list == NULL) goto cleanup;
    for (uint32_t i = 0u; i < K; ++i) {
        const char* src = data_bl.present[i]
                              ? (const char*)data_bl.views[i].buf
                              : (const char*)rec_orig_ptrs[i];
        PyObject* b = PyBytes_FromStringAndSize(src, (Py_ssize_t)S);
        if (b == NULL) {
            Py_DECREF(data_list);
            goto cleanup;
        }
        PyList_SET_ITEM(data_list, (Py_ssize_t)i, b);
    }

    if (!decode_all) {
        ret = data_list;
    } else {
        PyObject* par_list = PyList_New((Py_ssize_t)R);
        if (par_list == NULL) {
            Py_DECREF(data_list);
            goto cleanup;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            const char* src = par_bl.present[r]
                                  ? (const char*)par_bl.views[r].buf
                                  : (const char*)rec_par_ptrs[r];
            PyObject* b = PyBytes_FromStringAndSize(src, (Py_ssize_t)S);
            if (b == NULL) {
                Py_DECREF(par_list);
                Py_DECREF(data_list);
                goto cleanup;
            }
            PyList_SET_ITEM(par_list, (Py_ssize_t)r, b);
        }
        ret = PyTuple_Pack(2, data_list, par_list);
        Py_DECREF(data_list);
        Py_DECREF(par_list);
    }

cleanup:
    if (ivs != NULL && ivs != st_ivs) free(ivs);
    if (st_in_d != NULL && st_in_d != st_in_d_buf) free(st_in_d);
    if (st_in_p != NULL && st_in_p != st_in_p_buf) free(st_in_p);
    if (orig_ptrs != NULL && orig_ptrs != st_orig_ptrs) free(orig_ptrs);
    if (par_ptrs != NULL && par_ptrs != st_par_ptrs) free(par_ptrs);
    if (rec_orig_ptrs != NULL && rec_orig_ptrs != st_rec_orig_ptrs) free(rec_orig_ptrs);
    if (rec_par_ptrs != NULL && rec_par_ptrs != st_rec_par_ptrs) free(rec_par_ptrs);
    if (slab != NULL) cheetah_free_aligned(slab);
    workspace_holder_release(&ws);
    buffer_list_release(&par_bl);
    buffer_list_release(&data_bl);
    return ret;
}

/* --- verify(data_shards, parity_shards, workspace=None) -> bool --- */
static PyObject* Plan_verify(PlanObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"data_shards", "parity_shards", "workspace", NULL};
    PyObject* data_obj = NULL;
    PyObject* par_obj = NULL;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|O", kwlist, &data_obj, &par_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    if (R == 0u) {
        raise_cheetah_error(CHEETAH_UNSUPPORTED, "verify requires r >= 1");
        return NULL;
    }

    const int use_stack = ((uint64_t)K + (uint64_t)R <= (uint64_t)CHEETAH_PY_STACK_MAX);
    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_pres[CHEETAH_PY_STACK_MAX];
    MemInterval st_ivs[CHEETAH_PY_STACK_MAX + 1u];
    const void* st_orig_ptrs[CHEETAH_PY_STACK_MAX];
    const void* st_par_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_d_buf[CHEETAH_PY_STACK_MAX];
    uint32_t st_p_buf[CHEETAH_PY_STACK_MAX];

    BufferList data_bl, par_bl;
    WorkspaceHolder ws;
    buffer_list_init(&data_bl);
    buffer_list_init(&par_bl);
    workspace_holder_init(&ws);

    const void** orig_ptrs = NULL;
    const void** par_ptrs = NULL;
    uint8_t* stage_slab = NULL;
    uint32_t* st_d = NULL;
    uint32_t* st_p = NULL;
    MemInterval* ivs = NULL;
    PyObject* ret = NULL;

    size_t S = 0u;
    if (buffer_list_acquire_ex(data_obj, K, 0, 0, NULL, "data_shards", &data_bl, &S,
                               use_stack ? st_views : NULL,
                               use_stack ? st_pres : NULL,
                               use_stack ? K : 0u) != 0) goto cleanup;
    if (buffer_list_acquire_ex(par_obj, R, 0, 0, NULL, "parity_shards", &par_bl, &S,
                               use_stack ? (st_views + K) : NULL,
                               use_stack ? (st_pres + K) : NULL,
                               use_stack ? R : 0u) != 0) goto cleanup;

    const size_t req_ws = cheetah_plan_verify_workspace_bytes(self->plan, S);
    if (workspace_holder_acquire(ws_obj, req_ws, &ws) != 0) goto cleanup;

    if (ws.has_view && ws.ptr != NULL) {
        if (use_stack) {
            ivs = st_ivs;
        } else {
            ivs = (MemInterval*)malloc(((size_t)K + (size_t)R + 1u) * sizeof(MemInterval));
            if (ivs == NULL) {
                PyErr_NoMemory();
                goto cleanup;
            }
        }
        size_t iv_n = 0u;
        for (uint32_t i = 0u; i < K; ++i) {
            if (push_interval(ivs, &iv_n, data_bl.views[i].buf, S, 0u) != 0) goto cleanup;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (push_interval(ivs, &iv_n, par_bl.views[r].buf, S, 0u) != 0) goto cleanup;
        }
        if (push_interval(ivs, &iv_n, ws.ptr, ws.size, 1u) != 0) goto cleanup;
        if (check_intervals_no_write_overlap(ivs, iv_n) != 0) goto cleanup;
    }

    size_t n_d = 0u, n_p = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (!is_aligned64(data_bl.views[i].buf)) n_d++;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (!is_aligned64(par_bl.views[r].buf)) n_p++;
    }
    if (n_d + n_p > 0u) {
        size_t stage_bytes = 0u;
        if (mul_size_overflow(n_d + n_p, S, &stage_bytes)) {
            PyErr_NoMemory();
            goto cleanup;
        }
        stage_slab = (uint8_t*)cheetah_alloc_aligned(stage_bytes);
        if (stage_slab == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
        if (n_d > 0u) {
            st_d = use_stack ? st_d_buf : (uint32_t*)malloc(n_d * sizeof(uint32_t));
            if (st_d == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
        if (n_p > 0u) {
            st_p = use_stack ? st_p_buf : (uint32_t*)malloc(n_p * sizeof(uint32_t));
            if (st_p == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
    }

    if (use_stack) {
        orig_ptrs = st_orig_ptrs;
        par_ptrs = st_par_ptrs;
    } else {
        orig_ptrs = (const void**)malloc((size_t)K * sizeof(const void*));
        par_ptrs = (const void**)malloc((size_t)R * sizeof(const void*));
        if (orig_ptrs == NULL || par_ptrs == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }
    size_t slot = 0u, cd = 0u, cp = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (is_aligned64(data_bl.views[i].buf)) {
            orig_ptrs[i] = data_bl.views[i].buf;
        } else {
            orig_ptrs[i] = stage_slab + slot * S;
            st_d[cd++] = i;
            slot++;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (is_aligned64(par_bl.views[r].buf)) {
            par_ptrs[r] = par_bl.views[r].buf;
        } else {
            par_ptrs[r] = stage_slab + slot * S;
            st_p[cp++] = r;
            slot++;
        }
    }

    CheetahResult rc = CHEETAH_SUCCESS;
    Py_BEGIN_ALLOW_THREADS
    for (size_t t = 0u; t < n_d; ++t) {
        const uint32_t idx = st_d[t];
        memcpy((void*)orig_ptrs[idx], data_bl.views[idx].buf, S);
    }
    for (size_t t = 0u; t < n_p; ++t) {
        const uint32_t idx = st_p[t];
        memcpy((void*)par_ptrs[idx], par_bl.views[idx].buf, S);
    }
    rc = cheetah_plan_verify(self->plan, S, orig_ptrs, par_ptrs, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc == CHEETAH_SUCCESS) {
        Py_INCREF(Py_True);
        ret = Py_True;
    } else if (rc == CHEETAH_DATA_CORRUPTED) {
        Py_INCREF(Py_False);
        ret = Py_False;
    } else {
        raise_cheetah_error(rc, "cheetah_plan_verify failed");
    }

cleanup:
    if (ivs != NULL && ivs != st_ivs) free(ivs);
    if (st_d != NULL && st_d != st_d_buf) free(st_d);
    if (st_p != NULL && st_p != st_p_buf) free(st_p);
    if (stage_slab != NULL) cheetah_free_aligned(stage_slab);
    if (orig_ptrs != NULL && orig_ptrs != st_orig_ptrs) free(orig_ptrs);
    if (par_ptrs != NULL && par_ptrs != st_par_ptrs) free(par_ptrs);
    workspace_holder_release(&ws);
    buffer_list_release(&par_bl);
    buffer_list_release(&data_bl);
    return ret;
}

/* --- locate(data_shards, parity_shards, max_locations=-1, workspace=None) --- */
static PyObject* Plan_locate(PlanObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {"data_shards", "parity_shards", "max_locations", "workspace", NULL};
    PyObject* data_obj = NULL;
    PyObject* par_obj = NULL;
    PyObject* max_loc_obj = NULL;
    PyObject* ws_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|OO", kwlist,
                                     &data_obj, &par_obj, &max_loc_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    if (R == 0u) {
        raise_cheetah_error(CHEETAH_UNSUPPORTED, "locate requires r >= 1");
        return NULL;
    }
    uint32_t max_loc = 0u;
    if (parse_max_locations_strict(max_loc_obj, R, &max_loc) != 0) {
        return NULL;
    }

    const int use_stack = ((uint64_t)K + (uint64_t)R <= (uint64_t)CHEETAH_PY_STACK_MAX);
    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_pres[CHEETAH_PY_STACK_MAX];
    MemInterval st_ivs[CHEETAH_PY_STACK_MAX + 1u];
    const void* st_orig_ptrs[CHEETAH_PY_STACK_MAX];
    const void* st_par_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_d_buf[CHEETAH_PY_STACK_MAX];
    uint32_t st_p_buf[CHEETAH_PY_STACK_MAX];
    uint32_t st_err_idx[CHEETAH_PY_STACK_MAX / 2u];

    BufferList data_bl, par_bl;
    WorkspaceHolder ws;
    buffer_list_init(&data_bl);
    buffer_list_init(&par_bl);
    workspace_holder_init(&ws);

    const void** orig_ptrs = NULL;
    const void** par_ptrs = NULL;
    uint8_t* stage_slab = NULL;
    uint32_t* st_d = NULL;
    uint32_t* st_p = NULL;
    uint32_t* err_idx = NULL;
    MemInterval* ivs = NULL;
    PyObject* ret = NULL;

    size_t S = 0u;
    if (buffer_list_acquire_ex(data_obj, K, 0, 1, NULL, "data_shards", &data_bl, &S,
                               use_stack ? st_views : NULL,
                               use_stack ? st_pres : NULL,
                               use_stack ? K : 0u) != 0) goto cleanup;
    if (buffer_list_acquire_ex(par_obj, R, 0, 1, NULL, "parity_shards", &par_bl, &S,
                               use_stack ? (st_views + K) : NULL,
                               use_stack ? (st_pres + K) : NULL,
                               use_stack ? R : 0u) != 0) goto cleanup;

    uint32_t lost = 0u;
    size_t n_d = 0u, n_p = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (!data_bl.present[i]) lost++;
        else if (!is_aligned64(data_bl.views[i].buf)) n_d++;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (!par_bl.present[r]) lost++;
        else if (!is_aligned64(par_bl.views[r].buf)) n_p++;
    }
    if (lost > R || S == 0u) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "more than r shards are missing");
        goto cleanup;
    }

    const size_t req_ws = cheetah_plan_correct_workspace_bytes(self->plan, S);
    if (req_ws == 0u) {
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "correct workspace sizing failed or overflowed");
        goto cleanup;
    }
    if (workspace_holder_acquire(ws_obj, req_ws, &ws) != 0) goto cleanup;

    if (ws.has_view && ws.ptr != NULL) {
        if (use_stack) {
            ivs = st_ivs;
        } else {
            ivs = (MemInterval*)malloc(((size_t)K + (size_t)R + 1u) * sizeof(MemInterval));
            if (ivs == NULL) {
                PyErr_NoMemory();
                goto cleanup;
            }
        }
        size_t iv_n = 0u;
        for (uint32_t i = 0u; i < K; ++i) {
            if (data_bl.present[i] && push_interval(ivs, &iv_n, data_bl.views[i].buf, S, 0u) != 0) goto cleanup;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (par_bl.present[r] && push_interval(ivs, &iv_n, par_bl.views[r].buf, S, 0u) != 0) goto cleanup;
        }
        if (push_interval(ivs, &iv_n, ws.ptr, ws.size, 1u) != 0) goto cleanup;
        if (check_intervals_no_write_overlap(ivs, iv_n) != 0) goto cleanup;
    }

    if (n_d + n_p > 0u) {
        size_t stage_bytes = 0u;
        if (mul_size_overflow(n_d + n_p, S, &stage_bytes)) {
            PyErr_NoMemory();
            goto cleanup;
        }
        stage_slab = (uint8_t*)cheetah_alloc_aligned(stage_bytes);
        if (stage_slab == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
        if (n_d > 0u) {
            st_d = use_stack ? st_d_buf : (uint32_t*)malloc(n_d * sizeof(uint32_t));
            if (st_d == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
        if (n_p > 0u) {
            st_p = use_stack ? st_p_buf : (uint32_t*)malloc(n_p * sizeof(uint32_t));
            if (st_p == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
    }

    if (use_stack) {
        orig_ptrs = st_orig_ptrs;
        par_ptrs = st_par_ptrs;
        memset(orig_ptrs, 0, (size_t)K * sizeof(const void*));
        memset(par_ptrs, 0, (size_t)R * sizeof(const void*));
    } else {
        orig_ptrs = (const void**)calloc(K, sizeof(const void*));
        par_ptrs = (const void**)calloc(R, sizeof(const void*));
        if (orig_ptrs == NULL || par_ptrs == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }
    if (max_loc > 0u) {
        if (use_stack && max_loc <= (CHEETAH_PY_STACK_MAX / 2u)) {
            err_idx = st_err_idx;
            memset(err_idx, 0, (size_t)max_loc * sizeof(uint32_t));
        } else {
            err_idx = (uint32_t*)calloc(max_loc, sizeof(uint32_t));
            if (err_idx == NULL) {
                PyErr_NoMemory();
                goto cleanup;
            }
        }
    }

    size_t slot = 0u, cd = 0u, cp = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (data_bl.present[i]) {
            if (is_aligned64(data_bl.views[i].buf)) {
                orig_ptrs[i] = data_bl.views[i].buf;
            } else {
                orig_ptrs[i] = stage_slab + slot * S;
                st_d[cd++] = i;
                slot++;
            }
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (par_bl.present[r]) {
            if (is_aligned64(par_bl.views[r].buf)) {
                par_ptrs[r] = par_bl.views[r].buf;
            } else {
                par_ptrs[r] = stage_slab + slot * S;
                st_p[cp++] = r;
                slot++;
            }
        }
    }

    CheetahErrorReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = (uint32_t)sizeof(CheetahErrorReport);
    rep.max_locations = max_loc;
    rep.error_indices = err_idx;

    CheetahResult rc = CHEETAH_SUCCESS;
    Py_BEGIN_ALLOW_THREADS
    for (size_t t = 0u; t < n_d; ++t) {
        const uint32_t idx = st_d[t];
        memcpy((void*)orig_ptrs[idx], data_bl.views[idx].buf, S);
    }
    for (size_t t = 0u; t < n_p; ++t) {
        const uint32_t idx = st_p[t];
        memcpy((void*)par_ptrs[idx], par_bl.views[idx].buf, S);
    }
    rc = cheetah_plan_locate(self->plan, S, orig_ptrs, par_ptrs, &rep, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_locate failed");
        goto cleanup;
    }
    ret = build_error_report_tuple(err_idx, max_loc, &rep);

cleanup:
    if (ivs != NULL && ivs != st_ivs) free(ivs);
    if (err_idx != NULL && err_idx != st_err_idx) free(err_idx);
    if (st_d != NULL && st_d != st_d_buf) free(st_d);
    if (st_p != NULL && st_p != st_p_buf) free(st_p);
    if (stage_slab != NULL) cheetah_free_aligned(stage_slab);
    if (orig_ptrs != NULL && orig_ptrs != st_orig_ptrs) free(orig_ptrs);
    if (par_ptrs != NULL && par_ptrs != st_par_ptrs) free(par_ptrs);
    workspace_holder_release(&ws);
    buffer_list_release(&par_bl);
    buffer_list_release(&data_bl);
    return ret;
}

/* --- correct_into(data_shards, parity_shards, recovered_data=None, recovered_parity=None, flags=0, max_locations=-1, workspace=None) --- */
static PyObject* Plan_correct_into(PlanObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {
        "data_shards", "parity_shards", "recovered_data",
        "recovered_parity", "flags", "max_locations", "workspace", NULL
    };
    PyObject* data_obj = NULL;
    PyObject* par_obj = NULL;
    PyObject* rec_data_obj = Py_None;
    PyObject* rec_par_obj = Py_None;
    PyObject* flags_obj = NULL;
    PyObject* max_loc_obj = NULL;
    PyObject* ws_obj = Py_None;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|OOOOO", kwlist,
                                     &data_obj, &par_obj, &rec_data_obj,
                                     &rec_par_obj, &flags_obj, &max_loc_obj, &ws_obj)) {
        return NULL;
    }
    uint32_t flags = CHEETAH_CORRECT_DATA_ONLY;
    if (flags_obj != NULL) {
        if (parse_u32_strict(flags_obj, &flags, UINT32_MAX,
                             CHEETAH_INVALID_ARGUMENT, "flags") != 0) {
            return NULL;
        }
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    if (R == 0u) {
        raise_cheetah_error(CHEETAH_UNSUPPORTED, "correct requires r >= 1");
        return NULL;
    }
    if ((flags & ~(CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_LOCATE_ONLY)) != 0u) {
        raise_cheetah_error(CHEETAH_INVALID_ARGUMENT, "invalid correct_flags bitmask");
        return NULL;
    }
    uint32_t max_loc = 0u;
    if (parse_max_locations_strict(max_loc_obj, R, &max_loc) != 0) {
        return NULL;
    }

    const int locate_only = ((flags & CHEETAH_CORRECT_LOCATE_ONLY) != 0u);
    const int correct_all = (!locate_only && (flags & CHEETAH_CORRECT_ALL) != 0u);
    const int data_writable = !locate_only;
    const int par_writable = correct_all;

    const int use_stack = ((uint64_t)K + (uint64_t)R <= (uint64_t)CHEETAH_PY_STACK_MAX);
    Py_buffer st_views_in[CHEETAH_PY_STACK_MAX];
    uint8_t st_pres_in[CHEETAH_PY_STACK_MAX];
    Py_buffer st_views_out[CHEETAH_PY_STACK_MAX];
    uint8_t st_pres_out[CHEETAH_PY_STACK_MAX];
    uint8_t st_need_data[CHEETAH_PY_STACK_MAX];
    uint8_t st_need_par[CHEETAH_PY_STACK_MAX];
    MemInterval st_ivs[2u * CHEETAH_PY_STACK_MAX + 1u];
    void* st_orig_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_par_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_rec_orig_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_rec_par_ptrs[CHEETAH_PY_STACK_MAX];
    typedef struct {
        void* py_buf;
        uint8_t* staged;
        uint8_t writable;
    } StagedUnalignedSurv;
    StagedUnalignedSurv st_surv_buf[CHEETAH_PY_STACK_MAX];
    uint32_t st_out_d_buf[CHEETAH_PY_STACK_MAX];
    uint32_t st_out_p_buf[CHEETAH_PY_STACK_MAX];
    uint32_t st_err_idx[CHEETAH_PY_STACK_MAX / 2u];

    BufferList data_bl, par_bl, out_data_bl, out_par_bl;
    WorkspaceHolder ws;
    buffer_list_init(&data_bl);
    buffer_list_init(&par_bl);
    buffer_list_init(&out_data_bl);
    buffer_list_init(&out_par_bl);
    workspace_holder_init(&ws);

    uint8_t* need_data = NULL;
    uint8_t* need_par = NULL;
    void** orig_ptrs = NULL;
    void** par_ptrs = NULL;
    void** rec_orig_ptrs = NULL;
    void** rec_par_ptrs = NULL;
    uint8_t* stage_slab = NULL;
    StagedUnalignedSurv* st_surv = NULL;
    uint32_t* st_out_d = NULL;
    uint32_t* st_out_p = NULL;
    uint32_t* err_idx = NULL;
    MemInterval* ivs = NULL;
    PyObject* ret = NULL;

    size_t S = 0u;
    if (buffer_list_acquire_ex(data_obj, K, data_writable, 1, NULL, "data_shards", &data_bl, &S,
                               use_stack ? st_views_in : NULL,
                               use_stack ? st_pres_in : NULL,
                               use_stack ? K : 0u) != 0) goto cleanup;
    if (buffer_list_acquire_ex(par_obj, R, par_writable, 1, NULL, "parity_shards", &par_bl, &S,
                               use_stack ? (st_views_in + K) : NULL,
                               use_stack ? (st_pres_in + K) : NULL,
                               use_stack ? R : 0u) != 0) goto cleanup;

    uint32_t lost_d = 0u, lost_p = 0u;
    if (use_stack) {
        need_data = st_need_data;
        need_par = st_need_par;
        memset(need_data, 0, K);
        memset(need_par, 0, R);
    } else {
        need_data = (uint8_t*)calloc(K, 1u);
        need_par = (uint8_t*)calloc(R, 1u);
        if (need_data == NULL || need_par == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }
    for (uint32_t i = 0u; i < K; ++i) {
        if (!data_bl.present[i]) {
            need_data[i] = 1u;
            lost_d++;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (!par_bl.present[r]) {
            need_par[r] = 1u;
            lost_p++;
        }
    }
    if ((uint64_t)lost_d + (uint64_t)lost_p > (uint64_t)R || S == 0u) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "more than r shards are missing");
        goto cleanup;
    }

    if (!locate_only && lost_d > 0u) {
        if (rec_data_obj == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT,
                                "recovered_data must be provided when original shards are missing");
            goto cleanup;
        }
        if (buffer_list_acquire_ex(rec_data_obj, K, 1, 0, need_data, "recovered_data", &out_data_bl, &S,
                                   use_stack ? st_views_out : NULL,
                                   use_stack ? st_pres_out : NULL,
                                   use_stack ? K : 0u) != 0) {
            goto cleanup;
        }
    }
    if (correct_all && lost_p > 0u) {
        if (rec_par_obj == Py_None) {
            raise_cheetah_error(CHEETAH_INVALID_ARGUMENT,
                                "recovered_parity must be provided when flags includes CORRECT_ALL and parity shards are missing");
            goto cleanup;
        }
        if (buffer_list_acquire_ex(rec_par_obj, R, 1, 0, need_par, "recovered_parity", &out_par_bl, &S,
                                   use_stack ? (st_views_out + K) : NULL,
                                   use_stack ? (st_pres_out + K) : NULL,
                                   use_stack ? R : 0u) != 0) {
            goto cleanup;
        }
    }

    const size_t req_ws = cheetah_plan_correct_workspace_bytes(self->plan, S);
    if (req_ws == 0u) {
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "correct workspace sizing failed or overflowed");
        goto cleanup;
    }
    if (workspace_holder_acquire(ws_obj, req_ws, &ws) != 0) goto cleanup;

    const size_t max_iv = (size_t)K + (size_t)R + (size_t)lost_d + (size_t)lost_p + 1u;
    if (use_stack) {
        ivs = st_ivs;
    } else {
        ivs = (MemInterval*)malloc(max_iv * sizeof(MemInterval));
        if (ivs == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }
    size_t iv_n = 0u;
    /* Surviving shards may share exact backing storage (zero-page deduplication, include/cheetah.h:64-66):
       treat surviving shards as read-only against writable outputs/workspace while rejecting partial
       non-identical overlaps among surviving shards; C's cheetah_plan_correct atomically rejects any
       aliased shard that actually requires in-place repair. */
    for (uint32_t i = 0u; i < K; ++i) {
        if (data_bl.present[i]) {
            if (push_interval(ivs, &iv_n, data_bl.views[i].buf, S, 0u) != 0) goto cleanup;
        } else if (!locate_only && out_data_bl.present != NULL && out_data_bl.present[i]) {
            if (push_interval(ivs, &iv_n, out_data_bl.views[i].buf, S, 1u) != 0) goto cleanup;
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (par_bl.present[r]) {
            if (push_interval(ivs, &iv_n, par_bl.views[r].buf, S, 0u) != 0) goto cleanup;
        } else if (correct_all && out_par_bl.present != NULL && out_par_bl.present[r]) {
            if (push_interval(ivs, &iv_n, out_par_bl.views[r].buf, S, 1u) != 0) goto cleanup;
        }
    }
    if (ws.has_view && ws.ptr != NULL) {
        if (push_interval(ivs, &iv_n, ws.ptr, ws.size, 1u) != 0) goto cleanup;
    }
    int has_ro_dedup = 0;
    if (check_intervals_no_write_overlap_ex(ivs, iv_n, 1, &has_ro_dedup) != 0) goto cleanup;

    if (use_stack) {
        orig_ptrs = st_orig_ptrs;
        par_ptrs = st_par_ptrs;
        rec_orig_ptrs = st_rec_orig_ptrs;
        rec_par_ptrs = st_rec_par_ptrs;
        memset(orig_ptrs, 0, (size_t)K * sizeof(void*));
        memset(par_ptrs, 0, (size_t)R * sizeof(void*));
        memset(rec_orig_ptrs, 0, (size_t)K * sizeof(void*));
        memset(rec_par_ptrs, 0, (size_t)R * sizeof(void*));
    } else {
        orig_ptrs = (void**)calloc(K, sizeof(void*));
        par_ptrs = (void**)calloc(R, sizeof(void*));
        rec_orig_ptrs = (void**)calloc(K, sizeof(void*));
        rec_par_ptrs = (void**)calloc(R, sizeof(void*));
        if (orig_ptrs == NULL || par_ptrs == NULL || rec_orig_ptrs == NULL || rec_par_ptrs == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }
    if (max_loc > 0u) {
        if (use_stack && max_loc <= (CHEETAH_PY_STACK_MAX / 2u)) {
            err_idx = st_err_idx;
            memset(err_idx, 0, (size_t)max_loc * sizeof(uint32_t));
        } else {
            err_idx = (uint32_t*)calloc(max_loc, sizeof(uint32_t));
            if (err_idx == NULL) {
                PyErr_NoMemory();
                goto cleanup;
            }
        }
    }

    size_t n_in_d = 0u, n_in_p = 0u, n_out_d = 0u, n_out_p = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (data_bl.present[i] && !is_aligned64(data_bl.views[i].buf)) n_in_d++;
        if (!locate_only && lost_d > 0u && out_data_bl.present[i] && !is_aligned64(out_data_bl.views[i].buf)) n_out_d++;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (par_bl.present[r] && !is_aligned64(par_bl.views[r].buf)) n_in_p++;
        if (correct_all && lost_p > 0u && out_par_bl.present[r] && !is_aligned64(out_par_bl.views[r].buf)) n_out_p++;
    }

    const size_t n_in_surv = n_in_d + n_in_p;
    const size_t total_st = n_in_surv + n_out_d + n_out_p;
    if (total_st > 0u) {
        size_t stage_bytes = 0u;
        if (mul_size_overflow(total_st, S, &stage_bytes)) {
            PyErr_NoMemory();
            goto cleanup;
        }
        stage_slab = (uint8_t*)cheetah_alloc_aligned(stage_bytes);
        if (stage_slab == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
        if (n_in_surv > 0u) {
            st_surv = use_stack ? st_surv_buf
                                : (StagedUnalignedSurv*)malloc(n_in_surv * sizeof(StagedUnalignedSurv));
            if (st_surv == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
        if (n_out_d > 0u) {
            st_out_d = use_stack ? st_out_d_buf : (uint32_t*)malloc(n_out_d * sizeof(uint32_t));
            if (st_out_d == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
        if (n_out_p > 0u) {
            st_out_p = use_stack ? st_out_p_buf : (uint32_t*)malloc(n_out_p * sizeof(uint32_t));
            if (st_out_p == NULL) { PyErr_NoMemory(); goto cleanup; }
        }
    }

    /* Deduplicate identical unaligned surviving addresses onto one shared staged slot so C's
       cheetah_plan_correct sees identical pointers and atomically rejects corrupted aliases. */
    size_t slot = 0u, n_surv_unique = 0u, co_d = 0u, co_p = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (data_bl.present[i]) {
            void* buf = data_bl.views[i].buf;
            if (is_aligned64(buf)) {
                orig_ptrs[i] = buf;
            } else {
                uint8_t* staged_ptr = NULL;
                if (has_ro_dedup) {
                    for (size_t u = 0u; u < n_surv_unique; ++u) {
                        if (st_surv[u].py_buf == buf) {
                            staged_ptr = st_surv[u].staged;
                            st_surv[u].writable |= (uint8_t)data_writable;
                            break;
                        }
                    }
                }
                if (staged_ptr == NULL) {
                    staged_ptr = stage_slab + slot * S;
                    slot++;
                    st_surv[n_surv_unique].py_buf = buf;
                    st_surv[n_surv_unique].staged = staged_ptr;
                    st_surv[n_surv_unique].writable = (uint8_t)data_writable;
                    n_surv_unique++;
                }
                orig_ptrs[i] = staged_ptr;
            }
        } else if (!locate_only && lost_d > 0u && out_data_bl.present[i]) {
            if (is_aligned64(out_data_bl.views[i].buf)) {
                rec_orig_ptrs[i] = out_data_bl.views[i].buf;
            } else {
                rec_orig_ptrs[i] = stage_slab + slot * S;
                st_out_d[co_d++] = i;
                slot++;
            }
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (par_bl.present[r]) {
            void* buf = par_bl.views[r].buf;
            if (is_aligned64(buf)) {
                par_ptrs[r] = buf;
            } else {
                uint8_t* staged_ptr = NULL;
                if (has_ro_dedup) {
                    for (size_t u = 0u; u < n_surv_unique; ++u) {
                        if (st_surv[u].py_buf == buf) {
                            staged_ptr = st_surv[u].staged;
                            st_surv[u].writable |= (uint8_t)par_writable;
                            break;
                        }
                    }
                }
                if (staged_ptr == NULL) {
                    staged_ptr = stage_slab + slot * S;
                    slot++;
                    st_surv[n_surv_unique].py_buf = buf;
                    st_surv[n_surv_unique].staged = staged_ptr;
                    st_surv[n_surv_unique].writable = (uint8_t)par_writable;
                    n_surv_unique++;
                }
                par_ptrs[r] = staged_ptr;
            }
        } else if (correct_all && lost_p > 0u && out_par_bl.present[r]) {
            if (is_aligned64(out_par_bl.views[r].buf)) {
                rec_par_ptrs[r] = out_par_bl.views[r].buf;
            } else {
                rec_par_ptrs[r] = stage_slab + slot * S;
                st_out_p[co_p++] = r;
                slot++;
            }
        }
    }

    CheetahErrorReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = (uint32_t)sizeof(CheetahErrorReport);
    rep.max_locations = max_loc;
    rep.error_indices = err_idx;

    CheetahResult rc = CHEETAH_SUCCESS;
    Py_BEGIN_ALLOW_THREADS
    for (size_t u = 0u; u < n_surv_unique; ++u) {
        memcpy(st_surv[u].staged, st_surv[u].py_buf, S);
    }
    rc = cheetah_plan_correct(self->plan, S, orig_ptrs, par_ptrs,
                              (!locate_only && lost_d > 0u) ? rec_orig_ptrs : NULL,
                              (correct_all && lost_p > 0u) ? rec_par_ptrs : NULL,
                              flags, &rep, ws.ptr, ws.size);
    if (rc == CHEETAH_SUCCESS) {
        if (rep.num_errors > 0u) {
            for (size_t u = 0u; u < n_surv_unique; ++u) {
                if (st_surv[u].writable && memcmp(st_surv[u].py_buf, st_surv[u].staged, S) != 0) {
                    memcpy(st_surv[u].py_buf, st_surv[u].staged, S);
                }
            }
        }
        for (size_t t = 0u; t < n_out_d; ++t) {
            const uint32_t idx = st_out_d[t];
            memcpy(out_data_bl.views[idx].buf, rec_orig_ptrs[idx], S);
        }
        for (size_t t = 0u; t < n_out_p; ++t) {
            const uint32_t idx = st_out_p[t];
            memcpy(out_par_bl.views[idx].buf, rec_par_ptrs[idx], S);
        }
    }
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_correct failed");
        goto cleanup;
    }
    ret = build_error_report_tuple(err_idx, max_loc, &rep);

cleanup:
    if (ivs != NULL && ivs != st_ivs) free(ivs);
    if (err_idx != NULL && err_idx != st_err_idx) free(err_idx);
    if (st_surv != NULL && st_surv != st_surv_buf) free(st_surv);
    if (st_out_d != NULL && st_out_d != st_out_d_buf) free(st_out_d);
    if (st_out_p != NULL && st_out_p != st_out_p_buf) free(st_out_p);
    if (stage_slab != NULL) cheetah_free_aligned(stage_slab);
    if (orig_ptrs != NULL && orig_ptrs != st_orig_ptrs) free(orig_ptrs);
    if (par_ptrs != NULL && par_ptrs != st_par_ptrs) free(par_ptrs);
    if (rec_orig_ptrs != NULL && rec_orig_ptrs != st_rec_orig_ptrs) free(rec_orig_ptrs);
    if (rec_par_ptrs != NULL && rec_par_ptrs != st_rec_par_ptrs) free(rec_par_ptrs);
    if (need_data != NULL && need_data != st_need_data) free(need_data);
    if (need_par != NULL && need_par != st_need_par) free(need_par);
    workspace_holder_release(&ws);
    buffer_list_release(&out_par_bl);
    buffer_list_release(&out_data_bl);
    buffer_list_release(&par_bl);
    buffer_list_release(&data_bl);
    return ret;
}

/* --- correct_bytes(data_shards, parity_shards, correct_parity=False, max_locations=-1, workspace=None) --- */
static PyObject* Plan_correct_bytes(PlanObject* self, PyObject* args, PyObject* kwds) {
    static char* kwlist[] = {
        "data_shards", "parity_shards", "correct_parity", "max_locations", "workspace", NULL
    };
    PyObject* data_obj = NULL;
    PyObject* par_obj = NULL;
    int correct_parity = 0;
    PyObject* max_loc_obj = NULL;
    PyObject* ws_obj = Py_None;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|pOO", kwlist,
                                     &data_obj, &par_obj, &correct_parity, &max_loc_obj, &ws_obj)) {
        return NULL;
    }

    const uint32_t K = self->k;
    const uint32_t R = self->r;
    if (R == 0u) {
        raise_cheetah_error(CHEETAH_UNSUPPORTED, "correct requires r >= 1");
        return NULL;
    }
    uint32_t max_loc = 0u;
    if (parse_max_locations_strict(max_loc_obj, R, &max_loc) != 0) {
        return NULL;
    }

    const int use_stack = ((uint64_t)K + (uint64_t)R <= (uint64_t)CHEETAH_PY_STACK_MAX);
    Py_buffer st_views[CHEETAH_PY_STACK_MAX];
    uint8_t st_pres[CHEETAH_PY_STACK_MAX];
    MemInterval st_ivs[CHEETAH_PY_STACK_MAX + 1u];
    void* st_orig_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_par_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_rec_orig_ptrs[CHEETAH_PY_STACK_MAX];
    void* st_rec_par_ptrs[CHEETAH_PY_STACK_MAX];
    uint32_t st_err_idx[CHEETAH_PY_STACK_MAX / 2u];

    BufferList data_bl, par_bl;
    WorkspaceHolder ws;
    buffer_list_init(&data_bl);
    buffer_list_init(&par_bl);
    workspace_holder_init(&ws);

    void** orig_ptrs = NULL;
    void** par_ptrs = NULL;
    void** rec_orig_ptrs = NULL;
    void** rec_par_ptrs = NULL;
    uint8_t* slab = NULL;
    uint32_t* err_idx = NULL;
    MemInterval* ivs = NULL;
    PyObject* ret = NULL;

    size_t S = 0u;
    if (buffer_list_acquire_ex(data_obj, K, 0, 1, NULL, "data_shards", &data_bl, &S,
                               use_stack ? st_views : NULL,
                               use_stack ? st_pres : NULL,
                               use_stack ? K : 0u) != 0) goto cleanup;
    if (buffer_list_acquire_ex(par_obj, R, 0, 1, NULL, "parity_shards", &par_bl, &S,
                               use_stack ? (st_views + K) : NULL,
                               use_stack ? (st_pres + K) : NULL,
                               use_stack ? R : 0u) != 0) goto cleanup;

    uint32_t lost_d = 0u, lost_p = 0u;
    size_t n_unaligned_ro_p = 0u;
    for (uint32_t i = 0u; i < K; ++i) {
        if (!data_bl.present[i]) lost_d++;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (!par_bl.present[r]) lost_p++;
        else if (!correct_parity && !is_aligned64(par_bl.views[r].buf)) n_unaligned_ro_p++;
    }
    if ((uint64_t)lost_d + (uint64_t)lost_p > (uint64_t)R || S == 0u) {
        raise_cheetah_error(CHEETAH_NEED_MORE_DATA, "more than r shards are missing");
        goto cleanup;
    }

    const size_t req_ws = cheetah_plan_correct_workspace_bytes(self->plan, S);
    if (req_ws == 0u) {
        raise_cheetah_error(CHEETAH_INVALID_SIZE, "correct workspace sizing failed or overflowed");
        goto cleanup;
    }
    if (workspace_holder_acquire(ws_obj, req_ws, &ws) != 0) goto cleanup;

    if (ws.has_view && ws.ptr != NULL) {
        if (use_stack) {
            ivs = st_ivs;
        } else {
            ivs = (MemInterval*)malloc(((size_t)K + (size_t)R + 1u) * sizeof(MemInterval));
            if (ivs == NULL) {
                PyErr_NoMemory();
                goto cleanup;
            }
        }
        size_t iv_n = 0u;
        for (uint32_t i = 0u; i < K; ++i) {
            if (data_bl.present[i] && push_interval(ivs, &iv_n, data_bl.views[i].buf, S, 0u) != 0) goto cleanup;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (par_bl.present[r] && push_interval(ivs, &iv_n, par_bl.views[r].buf, S, 0u) != 0) goto cleanup;
        }
        if (push_interval(ivs, &iv_n, ws.ptr, ws.size, 1u) != 0) goto cleanup;
        if (check_intervals_no_write_overlap(ivs, iv_n) != 0) goto cleanup;
    }

    /* Allocate writable 64B-aligned slots for all K data shards, plus either all R parity
       shards (if correct_parity) or only unaligned surviving parity shards (read-only staging). */
    const size_t slab_slots = (size_t)K + (correct_parity ? (size_t)R : n_unaligned_ro_p);
    size_t slab_bytes = 0u;
    if (mul_size_overflow(slab_slots, S, &slab_bytes)) {
        PyErr_NoMemory();
        goto cleanup;
    }
    slab = (uint8_t*)cheetah_alloc_aligned(slab_bytes);
    if (use_stack) {
        orig_ptrs = st_orig_ptrs;
        par_ptrs = st_par_ptrs;
        rec_orig_ptrs = st_rec_orig_ptrs;
        rec_par_ptrs = st_rec_par_ptrs;
        memset(orig_ptrs, 0, (size_t)K * sizeof(void*));
        memset(par_ptrs, 0, (size_t)R * sizeof(void*));
        memset(rec_orig_ptrs, 0, (size_t)K * sizeof(void*));
        memset(rec_par_ptrs, 0, (size_t)R * sizeof(void*));
    } else {
        orig_ptrs = (void**)calloc(K, sizeof(void*));
        par_ptrs = (void**)calloc(R, sizeof(void*));
        rec_orig_ptrs = (void**)calloc(K, sizeof(void*));
        rec_par_ptrs = (void**)calloc(R, sizeof(void*));
    }
    if (slab == NULL || orig_ptrs == NULL || par_ptrs == NULL ||
        rec_orig_ptrs == NULL || rec_par_ptrs == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }
    if (max_loc > 0u) {
        if (use_stack && max_loc <= (CHEETAH_PY_STACK_MAX / 2u)) {
            err_idx = st_err_idx;
            memset(err_idx, 0, (size_t)max_loc * sizeof(uint32_t));
        } else {
            err_idx = (uint32_t*)calloc(max_loc, sizeof(uint32_t));
            if (err_idx == NULL) {
                PyErr_NoMemory();
                goto cleanup;
            }
        }
    }

    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* dst = slab + (size_t)i * S;
        if (data_bl.present[i]) {
            orig_ptrs[i] = dst;
        } else {
            rec_orig_ptrs[i] = dst;
        }
    }
    size_t pslot = (size_t)K;
    for (uint32_t r = 0u; r < R; ++r) {
        if (correct_parity) {
            uint8_t* dst = slab + pslot * S;
            pslot++;
            if (par_bl.present[r]) par_ptrs[r] = dst;
            else rec_par_ptrs[r] = dst;
        } else if (par_bl.present[r]) {
            if (is_aligned64(par_bl.views[r].buf)) {
                par_ptrs[r] = par_bl.views[r].buf;
            } else {
                par_ptrs[r] = slab + pslot * S;
                pslot++;
            }
        }
    }

    CheetahErrorReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.struct_size = (uint32_t)sizeof(CheetahErrorReport);
    rep.max_locations = max_loc;
    rep.error_indices = err_idx;

    const uint32_t flags = correct_parity ? CHEETAH_CORRECT_ALL : CHEETAH_CORRECT_DATA_ONLY;
    CheetahResult rc = CHEETAH_SUCCESS;
    Py_BEGIN_ALLOW_THREADS
    for (uint32_t i = 0u; i < K; ++i) {
        if (data_bl.present[i]) {
            memcpy(orig_ptrs[i], data_bl.views[i].buf, S);
        }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (par_bl.present[r] && par_ptrs[r] != par_bl.views[r].buf) {
            memcpy(par_ptrs[r], par_bl.views[r].buf, S);
        }
    }
    rc = cheetah_plan_correct(self->plan, S, orig_ptrs, par_ptrs,
                              lost_d > 0u ? rec_orig_ptrs : NULL,
                              (correct_parity && lost_p > 0u) ? rec_par_ptrs : NULL,
                              flags, &rep, ws.ptr, ws.size);
    Py_END_ALLOW_THREADS

    if (rc != CHEETAH_SUCCESS) {
        raise_cheetah_error(rc, "cheetah_plan_correct failed");
        goto cleanup;
    }

    PyObject* data_list = PyList_New((Py_ssize_t)K);
    if (data_list == NULL) {
        goto cleanup;
    }
    PyObject* par_list = PyList_New((Py_ssize_t)R);
    if (par_list == NULL) {
        Py_DECREF(data_list);
        goto cleanup;
    }
    PyObject* rep_tuple = build_error_report_tuple(err_idx, max_loc, &rep);
    if (rep_tuple == NULL) {
        Py_DECREF(data_list);
        Py_DECREF(par_list);
        goto cleanup;
    }
    for (uint32_t i = 0u; i < K; ++i) {
        PyObject* b = PyBytes_FromStringAndSize((const char*)(slab + (size_t)i * S), (Py_ssize_t)S);
        if (b == NULL) {
            Py_DECREF(data_list);
            Py_DECREF(par_list);
            Py_DECREF(rep_tuple);
            goto cleanup;
        }
        PyList_SET_ITEM(data_list, (Py_ssize_t)i, b);
    }
    for (uint32_t r = 0u; r < R; ++r) {
        PyObject* item = NULL;
        if (correct_parity) {
            const char* src = par_bl.present[r]
                                  ? (const char*)par_ptrs[r]
                                  : (const char*)rec_par_ptrs[r];
            item = PyBytes_FromStringAndSize(src, (Py_ssize_t)S);
        } else if (par_bl.present[r]) {
            item = PyBytes_FromStringAndSize((const char*)par_bl.views[r].buf, (Py_ssize_t)S);
        } else {
            Py_INCREF(Py_None);
            item = Py_None;
        }
        if (item == NULL) {
            Py_DECREF(data_list);
            Py_DECREF(par_list);
            Py_DECREF(rep_tuple);
            goto cleanup;
        }
        PyList_SET_ITEM(par_list, (Py_ssize_t)r, item);
    }

    ret = PyTuple_Pack(3, data_list, par_list, rep_tuple);
    Py_DECREF(data_list);
    Py_DECREF(par_list);
    Py_DECREF(rep_tuple);

cleanup:
    if (ivs != NULL && ivs != st_ivs) free(ivs);
    if (err_idx != NULL && err_idx != st_err_idx) free(err_idx);
    if (orig_ptrs != NULL && orig_ptrs != st_orig_ptrs) free(orig_ptrs);
    if (par_ptrs != NULL && par_ptrs != st_par_ptrs) free(par_ptrs);
    if (rec_orig_ptrs != NULL && rec_orig_ptrs != st_rec_orig_ptrs) free(rec_orig_ptrs);
    if (rec_par_ptrs != NULL && rec_par_ptrs != st_rec_par_ptrs) free(rec_par_ptrs);
    if (slab != NULL) cheetah_free_aligned(slab);
    workspace_holder_release(&ws);
    buffer_list_release(&par_bl);
    buffer_list_release(&data_bl);
    return ret;
}

static PyMethodDef Plan_methods[] = {
    {"workspace_bytes", (PyCFunction)(void (*)(void))Plan_workspace_bytes, METH_O,
     "Minimum workspace size in bytes for encode/decode at shard_bytes."},
    {"verify_workspace_bytes", (PyCFunction)(void (*)(void))Plan_verify_workspace_bytes, METH_O,
     "Minimum workspace size in bytes for verify at shard_bytes (may be 0 for stack/XOR fastpaths)."},
    {"correct_workspace_bytes", (PyCFunction)(void (*)(void))Plan_correct_workspace_bytes, METH_O,
     "Minimum workspace size in bytes for locate/correct at shard_bytes."},
    {"encode_into", (PyCFunction)(void (*)(void))Plan_encode_into, METH_VARARGS | METH_KEYWORDS,
     "Zero-copy (when 64B-aligned) systematic encode into preallocated writable parity buffers."},
    {"encode_bytes", (PyCFunction)(void (*)(void))Plan_encode_bytes, METH_VARARGS | METH_KEYWORDS,
     "Systematic encode returning a list of r parity bytes objects."},
    {"decode_into", (PyCFunction)(void (*)(void))Plan_decode_into, METH_VARARGS | METH_KEYWORDS,
     "Zero-copy (when 64B-aligned) systematic decode into preallocated writable output buffers."},
    {"decode_bytes", (PyCFunction)(void (*)(void))Plan_decode_bytes, METH_VARARGS | METH_KEYWORDS,
     "Systematic decode returning recovered bytes objects."},
    {"verify", (PyCFunction)(void (*)(void))Plan_verify, METH_VARARGS | METH_KEYWORDS,
     "Fast fused intact-stripe parity verification returning True if clean, False if corrupted."},
    {"locate", (PyCFunction)(void (*)(void))Plan_locate, METH_VARARGS | METH_KEYWORDS,
     "Read-only shard-level error location returning (error_indices, num_errors, num_erasures, truncated)."},
    {"correct_into", (PyCFunction)(void (*)(void))Plan_correct_into, METH_VARARGS | METH_KEYWORDS,
     "Atomic Verify-Then-Commit in-place shard error correction and erasure recovery."},
    {"correct_bytes", (PyCFunction)(void (*)(void))Plan_correct_bytes, METH_VARARGS | METH_KEYWORDS,
     "Atomic errors-and-erasures correction returning (data_bytes, parity_bytes, report_tuple)."},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef Plan_getset[] = {
    {"k", (getter)Plan_get_k, NULL, "Original data shard count K.", NULL},
    {"r", (getter)Plan_get_r, NULL, "Recovery parity shard count R.", NULL},
    {"engine", (getter)Plan_get_engine, NULL, "Resolved CheetahEngine enum value.", NULL},
    {"engine_detail", (getter)Plan_get_engine_detail, NULL, "Human-readable internal engine name.", NULL},
    {"isa", (getter)Plan_get_isa, NULL, "Resolved CheetahCpuIsa enum value.", NULL},
    {"num_threads", (getter)Plan_get_num_threads, NULL, "Resolved worker thread count.", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject PlanType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "cheetah_rs._cheetah_rs._Plan",
    .tp_doc = "Immutable, thread-safe reusable Cheetah-RS codec plan.",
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
   Module-Level Diagnostic Functions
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
    *out_overflow = 0;
    *out = PyLong_AsLongLongAndOverflow(idx, out_overflow);
    Py_DECREF(idx);
    if (*out == -1 && PyErr_Occurred()) {
        return -1;
    }
    return 0;
}

static PyObject* mod_is_supported(PyObject* self, PyObject* ignored) {
    (void)self;
    (void)ignored;
    return PyBool_FromLong(cheetah_is_supported() != 0);
}

static PyObject* mod_detected_isa(PyObject* self, PyObject* ignored) {
    (void)self;
    (void)ignored;
    return PyLong_FromUnsignedLong((unsigned long)cheetah_detected_isa());
}

static PyObject* mod_isa_name(PyObject* self, PyObject* arg) {
    (void)self;
    int overflow = 0;
    long long v = 0;
    if (parse_enum_int_strict(arg, &v, &overflow, "isa") != 0) return NULL;
    if (overflow != 0 || v < (long long)INT_MIN || v > (long long)INT_MAX) {
        return PyUnicode_FromString(cheetah_isa_name((CheetahCpuIsa)-1));
    }
    return PyUnicode_FromString(cheetah_isa_name((CheetahCpuIsa)(int)v));
}

static PyObject* mod_engine_name(PyObject* self, PyObject* arg) {
    (void)self;
    int overflow = 0;
    long long v = 0;
    if (parse_enum_int_strict(arg, &v, &overflow, "engine") != 0) return NULL;
    if (overflow != 0 || v < (long long)INT_MIN || v > (long long)INT_MAX) {
        return PyUnicode_FromString(cheetah_engine_name((CheetahEngine)-1));
    }
    return PyUnicode_FromString(cheetah_engine_name((CheetahEngine)(int)v));
}

static PyObject* mod_result_string(PyObject* self, PyObject* arg) {
    (void)self;
    int overflow = 0;
    long long v = 0;
    if (parse_enum_int_strict(arg, &v, &overflow, "code") != 0) return NULL;
    if (overflow != 0 || v < (long long)INT_MIN || v > (long long)INT_MAX) {
        return PyUnicode_FromString(cheetah_result_string((CheetahResult)INT_MIN));
    }
    return PyUnicode_FromString(cheetah_result_string((CheetahResult)(int)v));
}

static PyObject* mod_supported_isas(PyObject* self, PyObject* ignored) {
    (void)self;
    (void)ignored;
    static const CheetahCpuIsa kAllIsas[] = {
        CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_AVX512,
        CHEETAH_ISA_AVX2,
        CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_NEON,
        CHEETAH_ISA_SCALAR,
    };
    PyObject* list = PyList_New(0);
    if (list == NULL) return NULL;
    for (size_t i = 0u; i < sizeof(kAllIsas) / sizeof(kAllIsas[0]); ++i) {
        CheetahOptions opts = cheetah_options_default();
        opts.cpu_isa = kAllIsas[i];
        opts.num_threads = 1u;
        CheetahPlan* probe = NULL;
        CheetahResult rc = cheetah_plan_create(8u, 4u, 64u, &opts, &probe);
        if (rc == CHEETAH_SUCCESS) {
            cheetah_plan_destroy(probe);
            PyObject* v = PyLong_FromUnsignedLong((unsigned long)kAllIsas[i]);
            if (v == NULL) {
                Py_DECREF(list);
                return NULL;
            }
            if (PyList_Append(list, v) != 0) {
                Py_DECREF(v);
                Py_DECREF(list);
                return NULL;
            }
            Py_DECREF(v);
        } else if (rc != CHEETAH_PLATFORM_UNSUPPORTED) {
            /* BUG-24: propagate unexpected probe errors (e.g. OOM/internal) instead of swallowing. */
            Py_DECREF(list);
            raise_cheetah_error(rc, "supported_isas probe failed");
            return NULL;
        }
    }
    PyObject* tup = PyList_AsTuple(list);
    Py_DECREF(list);
    return tup;
}

static PyMethodDef module_methods[] = {
    {"is_supported", mod_is_supported, METH_NOARGS, "Return True if Cheetah-RS is supported on this host."},
    {"detected_isa", mod_detected_isa, METH_NOARGS, "Return the fastest CheetahCpuIsa detected on this host."},
    {"supported_isas", mod_supported_isas, METH_NOARGS, "Return tuple of all CheetahCpuIsa backends supported on this host."},
    {"isa_name", mod_isa_name, METH_O, "Return canonical string name for a CheetahCpuIsa value."},
    {"engine_name", mod_engine_name, METH_O, "Return canonical string name for a CheetahEngine value."},
    {"result_string", mod_result_string, METH_O, "Return canonical string name for a CheetahResult value."},
    {NULL, NULL, 0, NULL}
};

static int cheetah_mod_traverse(PyObject* mod, visitproc visit, void* arg) {
    CheetahModState* st = (CheetahModState*)PyModule_GetState(mod);
    if (st != NULL) {
        Py_VISIT(st->exc_cheetah);
        Py_VISIT(st->exc_need_more_data);
        Py_VISIT(st->exc_data_corrupted);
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
        Py_CLEAR(st->exc_data_corrupted);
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
    "Native C11 CPython extension for Cheetah-RS.",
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
    CheetahResult init_rc = cheetah_init();
    if (init_rc != CHEETAH_SUCCESS) {
        PyErr_Format(PyExc_RuntimeError, "cheetah_init() failed: %s", cheetah_result_string(init_rc));
        return NULL;
    }

    if (PyType_Ready(&AlignedBufferType) < 0) return NULL;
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
    if (add_exception(mod, "cheetah_rs.DataCorruptedError", "DataCorruptedError",
                      st->exc_cheetah, &st->exc_data_corrupted) < 0) goto fail;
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
    if (PyModule_AddIntMacro(mod, CHEETAH_GRANULARITY) < 0) goto fail;

    return mod;

fail:
    Py_DECREF(mod);
    return NULL;
}
