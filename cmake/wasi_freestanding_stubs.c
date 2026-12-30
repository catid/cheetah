/*
 * Freestanding zero-import WASI reactor stubs for browser / Web Worker / Node V8 deployment.
 * Satisfies unused libc++abi / dlmalloc fallback references so the linked .wasm reactor
 * requires literally ZERO host imports (`WebAssembly.Module.imports(mod).length === 0`).
 */
#include <stdint.h>

__attribute__((weak))
int32_t __imported_wasi_snapshot_preview1_fd_close(int32_t fd) {
    (void)fd;
    return 8; /* __WASI_ERRNO_BADF */
}

__attribute__((weak))
int32_t __imported_wasi_snapshot_preview1_fd_seek(
    int32_t fd, int64_t offset, int32_t whence, int32_t *newoffset) {
    (void)fd;
    (void)offset;
    (void)whence;
    if (newoffset) {
        *newoffset = 0;
    }
    return 8;
}

__attribute__((weak))
int32_t __imported_wasi_snapshot_preview1_fd_write(
    int32_t fd, int32_t iovs, int32_t iovs_len, int32_t *nwritten) {
    (void)fd;
    (void)iovs;
    (void)iovs_len;
    if (nwritten) {
        *nwritten = 0;
    }
    return 8;
}

__attribute__((weak))
int32_t __imported_wasi_snapshot_preview1_fd_read(
    int32_t fd, int32_t iovs, int32_t iovs_len, int32_t *nread) {
    (void)fd;
    (void)iovs;
    (void)iovs_len;
    if (nread) {
        *nread = 0;
    }
    return 8;
}

__attribute__((weak))
int32_t __imported_wasi_snapshot_preview1_environ_sizes_get(
    int32_t *argc, int32_t *argv_buf_size) {
    if (argc) {
        *argc = 0;
    }
    if (argv_buf_size) {
        *argv_buf_size = 0;
    }
    return 0;
}

__attribute__((weak))
int32_t __imported_wasi_snapshot_preview1_environ_get(
    int32_t environ_ptrs, int32_t environ_buf) {
    (void)environ_ptrs;
    (void)environ_buf;
    return 0;
}

__attribute__((weak))
int32_t __imported_wasi_snapshot_preview1_clock_time_get(
    int32_t clock_id, int64_t precision, int64_t *time_out) {
    (void)clock_id;
    (void)precision;
    if (time_out) {
        *time_out = 0;
    }
    return 0;
}

__attribute__((weak, noreturn))
void __imported_wasi_snapshot_preview1_proc_exit(int32_t code) {
    (void)code;
    __builtin_trap();
}

__attribute__((weak))
int32_t __imported_wasi_snapshot_preview1_sched_yield(void) {
    return 0;
}

__attribute__((weak))
int32_t __imported_wasi_snapshot_preview1_poll_oneoff(
    int32_t in_ptr, int32_t out_ptr, int32_t nsubscriptions, int32_t *nevents) {
    (void)in_ptr;
    (void)out_ptr;
    (void)nsubscriptions;
    if (nevents) {
        *nevents = 0;
    }
    return 0;
}
