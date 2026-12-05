#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <memory>
#include <pthread.h>
#include <thread>
#include <vector>

namespace fafft {

// ============================================================================
// Live Hardware Topology Discovery (CCD / L3 domain / physical core / SMT / NUMA)
// ============================================================================

struct PhysicalCoreInfo {
    int physical_core_id = 0;  // Linux topology core_id (unique within socket)
    int ccd_id = 0;            // 0-based L3 domain / CCD index
    int numa_node = 0;
    int primary_cpu = 0;       // First hardware thread on this core
    int smt_sibling_cpu = -1;  // Second hardware thread on this core (-1 if none)
};

struct CcdDomain {
    int ccd_id = 0;
    int numa_node = 0;
    size_t l3_bytes = 0;
    std::vector<int> physical_core_indices;  // Indices into HardwareTopology::cores
    std::vector<int> primary_cpus;           // 1T/core logical CPU IDs in this CCD
    std::vector<int> smt_cpus;               // SMT sibling CPU IDs in this CCD
    std::vector<int> all_cpus;               // primary_cpus followed by smt_cpus
};

struct CacheSummary {
    size_t l1d_bytes = 0;
    size_t l1i_bytes = 0;
    size_t l2_bytes = 0;
    size_t l3_bytes_per_ccd = 0;
    size_t cache_line_bytes = 64;
};

enum class PinningPolicy : uint8_t {
    PhysicalPackedByCcd = 0,   // Fill physical cores CCD 0, CCD 1, ..., then SMT siblings CCD 0, ...
    PhysicalSpreadAcrossCcds,  // Round-robin physical cores across CCDs, then SMT siblings
    SmtPackedByCcd,            // Fill both SMT threads per core in CCD 0, then CCD 1, ...
    SmtSpreadAcrossCcds,       // Round-robin across CCDs using both SMT threads per core
};

struct HardwareTopology {
    int num_logical_cpus = 1;
    int num_physical_cores = 1;
    int num_ccds = 1;
    int num_numa_nodes = 1;
    bool smt_enabled = false;
    CacheSummary caches{};
    std::vector<PhysicalCoreInfo> cores;
    std::vector<CcdDomain> ccds;

    // Select an ordered list of logical CPU IDs for `num_threads` according to `policy`.
    // Supports {1, 16, 32, 64, 96, 128} and any 1..num_logical_cpus cleanly.
    std::vector<int> select_cpus(int num_threads, PinningPolicy policy) const;

    // Map any logical CPU ID back to its hardware CCD index (0..num_ccds-1).
    int cpu_to_ccd(int cpu_id) const noexcept;
};

// Probe live Linux sysfs topology (cached or fresh).
HardwareTopology discover_topology();

// Parse a Linux CPU list string such as "0-7,64-71" into sorted logical CPU IDs.
std::vector<int> parse_cpu_list(const char* text);

// Pin the calling pthread to a specific logical CPU ID via pthread_setaffinity_np.
bool pin_current_thread_to_cpu(int cpu_id) noexcept;

// Query the logical CPU currently running the calling thread (-1 on error).
int current_cpu_id() noexcept;

// ============================================================================
// 64-Byte Aligned Buffer Allocator with MAP_POPULATE & MADV_HUGEPAGE
// ============================================================================

struct AlignedBuffer {
    uint8_t* ptr = nullptr;
    size_t size = 0;
    size_t capacity = 0;
    void* raw_mapping = nullptr;
    size_t raw_mapping_bytes = 0;
    bool mmap_backed = false;
    bool hugepage_advised = false;

    AlignedBuffer() noexcept = default;
    ~AlignedBuffer();

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept;
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept;

    void reset() noexcept;
    explicit operator bool() const noexcept { return ptr != nullptr; }
};

// Allocate a 64-byte (and page / 2 MiB THP when >= 2 MiB & use_hugepage) aligned buffer.
// On THP=madvise Linux kernels, buffers >= 2 MiB are aligned to 2 MiB and advised with
// MADV_HUGEPAGE before prefaulting when populate=true; smaller buffers use MAP_POPULATE.
AlignedBuffer allocate_aligned_buffer(size_t size_bytes,
                                      bool use_hugepage = true,
                                      bool populate = true);

// ============================================================================
// Cache-Line-Padded Sense-Reversing Spin Barrier (race-free C++20 atomics)
// ============================================================================

class alignas(64) SpinBarrier {
public:
    explicit SpinBarrier(uint32_t expected_threads = 1) noexcept
        : expected_(expected_threads == 0 ? 1u : expected_threads) {}

    SpinBarrier(const SpinBarrier&) = delete;
    SpinBarrier& operator=(const SpinBarrier&) = delete;

    uint32_t expected() const noexcept { return expected_; }

    void arrive_and_wait() noexcept {
        if (expected_ <= 1u) {
            return;
        }
        const uint32_t gen = generation_.load(std::memory_order_relaxed);
        if (arrived_.fetch_add(1u, std::memory_order_acq_rel) + 1u == expected_) {
            arrived_.store(0u, std::memory_order_relaxed);
            generation_.store(gen + 1u, std::memory_order_release);
        } else {
            while (generation_.load(std::memory_order_acquire) == gen) {
                _mm_pause();
            }
        }
    }

private:
    uint32_t expected_;
    alignas(64) std::atomic<uint32_t> arrived_{0};
    alignas(64) std::atomic<uint32_t> generation_{0};
};

// ============================================================================
// Low-Overhead Pinned Thread Pool
//
// Thread 0 executes inline on the calling thread (avoiding oversubscription at
// 128 threads on a 128-CPU machine and eliminating wakeup latency at 1 thread),
// while threads 1..N-1 are dedicated workers pinned via pthread_setaffinity_np.
// Supports:
//   - Zero-barrier Shard-Chunk-Parallel dispatch
//   - Fast intra-CCD spin-barrier Butterfly-Parallel dispatch
//   - 2D-CCD-Hybrid dispatch (disjoint chunk slabs across CCDs, spin-barrier within CCD)
// ============================================================================

struct ThreadContext {
    uint32_t global_tid = 0;       // 0 .. num_threads - 1
    uint32_t num_threads = 1;
    uint32_t ccd_index = 0;        // 0 .. num_active_ccds - 1 (contiguous pool CCD rank)
    uint32_t num_active_ccds = 1;
    int hardware_ccd_id = 0;       // Hardware CCD ID (0..7 on TR 9980X)
    uint32_t local_tid = 0;        // 0 .. ccd_team_size - 1 within this CCD
    uint32_t ccd_team_size = 1;
    int cpu_id = 0;                // Pinned logical CPU ID
    SpinBarrier* ccd_barrier = nullptr;
    SpinBarrier* global_barrier = nullptr;
};

class PinnedThreadPool {
public:
    PinnedThreadPool(int num_threads,
                     PinningPolicy policy = PinningPolicy::PhysicalPackedByCcd,
                     const HardwareTopology* topo = nullptr,
                     bool pin_caller_thread = true);

    explicit PinnedThreadPool(const std::vector<int>& explicit_cpus,
                              const HardwareTopology* topo = nullptr,
                              bool pin_caller_thread = true);

    ~PinnedThreadPool();

    PinnedThreadPool(const PinnedThreadPool&) = delete;
    PinnedThreadPool& operator=(const PinnedThreadPool&) = delete;

    uint32_t num_threads() const noexcept { return num_threads_; }
    uint32_t num_active_ccds() const noexcept { return num_active_ccds_; }
    const std::vector<int>& assigned_cpus() const noexcept { return assigned_cpus_; }
    const ThreadContext& thread_context(uint32_t tid) const noexcept { return contexts_[tid]; }

    // Low-level parallel launch invoking fn(const ThreadContext&) on all threads.
    template <typename Fn>
    void dispatch_all(Fn&& fn) {
        if (num_threads_ <= 1u) {
            fn(contexts_[0]);
            return;
        }
        auto trampoline = [](void* raw_fn, const ThreadContext& ctx) {
            (*static_cast<Fn*>(raw_fn))(ctx);
        };
        dispatch_erased(trampoline, &fn);
    }

    // (1) Zero-barrier Shard-Chunk-Parallel dispatch:
    //     Partitions [0, total_chunks) contiguously across all threads.
    //     Invokes fn(ctx, chunk_begin, chunk_end) on threads with chunk_begin < chunk_end.
    template <typename Fn>
    void dispatch_shard_chunk_parallel(size_t total_chunks, Fn&& fn) {
        if (total_chunks == 0) {
            return;
        }
        if (num_threads_ <= 1u) {
            fn(contexts_[0], size_t{0}, total_chunks);
            return;
        }
        dispatch_all([total_chunks, &fn](const ThreadContext& ctx) {
            const size_t t = ctx.num_threads;
            const size_t id = ctx.global_tid;
            const size_t base = total_chunks / t;
            const size_t rem = total_chunks % t;
            const size_t begin = id * base + (id < rem ? id : rem);
            const size_t end = begin + base + (id < rem ? 1u : 0u);
            if (begin < end) {
                fn(ctx, begin, end);
            }
        });
    }

    // (2) Fast spin-barrier Butterfly-Parallel dispatch:
    //     Every thread executes fn(ctx) with ctx.ccd_barrier & ctx.global_barrier ready.
    template <typename Fn>
    void dispatch_butterfly_parallel(Fn&& fn) {
        dispatch_all(std::forward<Fn>(fn));
    }

    // (3) 2D-CCD-Hybrid dispatch:
    //     Outer parallelism partitions [0, total_chunks) across active CCDs (weighted by
    //     each CCD's team size so heterogeneous pools stay load-balanced, zero cross-CCD
    //     synchronization). Every thread inside a CCD receives the same [slab_begin, slab_end)
    //     and synchronizes via ctx.ccd_barrier.
    //     NOTE: ctx.global_barrier is intentionally cleared to nullptr inside `fn` because
    //     CCDs with empty slabs (when total_chunks < num_active_ccds) do not enter `fn`.
    template <typename Fn>
    void dispatch_2d_ccd_hybrid(size_t total_chunks, Fn&& fn) {
        if (total_chunks == 0) {
            return;
        }
        if (num_threads_ <= 1u) {
            ThreadContext local_ctx = contexts_[0];
            local_ctx.global_barrier = nullptr;
            fn(local_ctx, size_t{0}, total_chunks);
            return;
        }
        dispatch_all([this, total_chunks, &fn](const ThreadContext& ctx) {
            // Compute weighted slab boundaries per CCD so all cores stay balanced even if
            // CCD team sizes differ slightly.
            const uint32_t total_t = num_threads_;
            const uint32_t prefix_t = ccd_thread_prefix_[ctx.ccd_index];
            const uint32_t team_t = ctx.ccd_team_size;
            const size_t slab_begin = static_cast<size_t>(
                (static_cast<unsigned __int128>(total_chunks) * prefix_t) / total_t);
            const size_t slab_end = static_cast<size_t>(
                (static_cast<unsigned __int128>(total_chunks) * (prefix_t + team_t)) / total_t);
            if (slab_begin < slab_end) {
                ThreadContext local_ctx = ctx;
                local_ctx.global_barrier = nullptr;
                fn(local_ctx, slab_begin, slab_end);
            }
        });
    }

private:
    using ErasedTaskFn = void (*)(void*, const ThreadContext&);

    void init_pool(const std::vector<int>& cpus,
                   const HardwareTopology& topo,
                   bool pin_caller_thread);
    void dispatch_erased(ErasedTaskFn fn, void* user_data);
    void worker_loop(uint32_t tid);

    uint32_t num_threads_ = 1;
    uint32_t num_active_ccds_ = 1;
    std::vector<int> assigned_cpus_;
    std::vector<uint32_t> ccd_thread_prefix_;
    std::vector<std::unique_ptr<SpinBarrier>> ccd_barriers_;
    std::unique_ptr<SpinBarrier> global_barrier_;
    std::vector<ThreadContext> contexts_;
    std::vector<std::thread> workers_;

    bool caller_affinity_saved_ = false;
    pthread_t owner_pthread_{};
    cpu_set_t saved_caller_cpuset_{};

    ErasedTaskFn current_fn_ = nullptr;
    void* current_data_ = nullptr;

    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<uint32_t> completed_{0};
    alignas(64) std::atomic<uint32_t> sleeping_workers_{0};
    alignas(64) std::atomic<bool> stop_{false};
};

}  // namespace fafft
