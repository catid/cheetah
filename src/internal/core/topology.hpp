#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#if !defined(__wasm__)
# include <thread>
#endif
#include <type_traits>
#include <utility>
#include <vector>

#include "core/nothrow_vec.hpp"

#if defined(__linux__)
# include <pthread.h>
# include <sched.h>
#elif !defined(_WIN32) && !defined(__wasm__)
# include <pthread.h>
#endif

#if defined(_MSC_VER)
# include <intrin.h>
#endif

namespace cheetah_core {

#if defined(__APPLE__) && (defined(__aarch64__) || defined(_M_ARM64))
inline constexpr size_t kCacheLineBytes = 128u;
#else
inline constexpr size_t kCacheLineBytes = 64u;
#endif

// ============================================================================
// Portable CPU Spin-Wait Relax & Overflow-Safe 64/32-bit Scaling Helpers
// ============================================================================

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
# if defined(_MSC_VER)
    _mm_pause();
# else
    __builtin_ia32_pause();
# endif
#elif defined(__aarch64__) || (defined(__arm__) && defined(__ARM_ARCH) && __ARM_ARCH >= 7)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(_M_ARM64)
    __yield();
#elif defined(__wasm__)
    ((void)0);
#else
    std::this_thread::yield();
#endif
}

inline size_t mul_div_size(size_t total, uint32_t num, uint32_t den) noexcept {
    const size_t q = total / den;
    const size_t r = total % den;
    return q * static_cast<size_t>(num) + (r * static_cast<size_t>(num)) / static_cast<size_t>(den);
}

// ============================================================================
// Live Hardware Topology Discovery (CCD / L3 domain / physical core / SMT / NUMA)
// ============================================================================

struct PhysicalCoreInfo {
    int physical_core_id = 0;          // Linux topology core_id (unique within socket)
    int ccd_id = 0;                    // 0-based L3 domain / CCD index
    int numa_node = 0;
    int primary_cpu = 0;               // First hardware thread on this core
    int smt_sibling_cpu = -1;          // First SMT sibling on this core (-1 if none)
    std::vector<int> smt_sibling_cpus; // All SMT sibling CPUs on this core (supports SMT2/4/8)
#if defined(__linux__) && (defined(__aarch64__) || defined(__arm__))
    int cpu_capacity = 0;             // Linux scheduler scale, zero when unavailable
#endif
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
    PhysicalCallerCcdFirst,    // Opt-in: prefer caller's own CCD first, then fullest remaining CCDs
};

struct HardwareTopology {
    int num_logical_cpus = 1;
    int num_physical_cores = 1;
    int num_fast_cores = 0;  // Non-Efficiency physical cores on AMP chips (0 = homogeneous)
    int num_ccds = 1;
    int num_numa_nodes = 1;
    bool smt_enabled = false;
    CacheSummary caches{};
    std::vector<PhysicalCoreInfo> cores;
    std::vector<CcdDomain> ccds;

    std::vector<int> select_cpus(int num_threads, PinningPolicy policy) const;
    std::vector<int> select_cpus_for_caller(int num_threads,
                                            PinningPolicy policy,
                                            int caller_cpu) const;
    [[nodiscard]] bool try_select_cpus(int num_threads,
                                       PinningPolicy policy,
                                       NothrowVec<int>& out) const noexcept;
    [[nodiscard]] bool try_select_cpus_for_caller(int num_threads,
                                                  PinningPolicy policy,
                                                  int caller_cpu,
                                                  NothrowVec<int>& out) const noexcept;
    int cpu_to_ccd(int cpu_id) const noexcept;
};

// Discover UNFILTERED online hardware topology (BUG-04: never intersects with the
// calling thread's current affinity mask, so immortal caches remain affinity-independent).
HardwareTopology discover_online_topology();
// Discover hardware topology filtered by the calling thread's current affinity mask.
HardwareTopology discover_topology();
HardwareTopology filter_topology_by_affinity(const HardwareTopology& base);
std::vector<int> parse_cpu_list(const char* text);
bool pin_current_thread_to_cpu(int cpu_id) noexcept;
bool pin_current_thread_to_cpus(const std::vector<int>& cpu_ids) noexcept;
int current_cpu_id() noexcept;
uint32_t current_process_id() noexcept;

class PinnedThreadPool;

namespace detail {
inline constexpr uint64_t kAtforkRegistered = 2ull;
inline constexpr uint32_t kWipeMarkerWiped = 0u;
inline constexpr uint32_t kWipeMarkerArmed = 1u;
inline constexpr uint32_t kWipeMarkerRearming = 2u;
static_assert(std::atomic<uint32_t>::is_always_lock_free,
              "MADV_WIPEONFORK marker requires lock-free 32-bit atomics");
extern constinit std::atomic<uint64_t> g_fork_epoch;
extern constinit std::atomic<uint64_t> g_atfork_state;
extern constinit std::atomic<uint64_t> g_fork_epoch_pid;
extern constinit std::atomic<std::atomic<uint32_t>*> g_wipe_marker;
bool rearm_wipe_marker(std::atomic<uint32_t>* marker, uint64_t wait_limit_ms = 50u) noexcept;
bool sync_fork_epoch_for_pid(std::atomic<uint64_t>& epoch_pid_state,
                             std::atomic<uint64_t>& fork_epoch,
                             uint32_t cur_pid,
                             uint64_t wait_limit_ms = 50u) noexcept;
inline bool is_pid_fallback_owned(uint32_t owner_pid,
                                  uint64_t owner_fork_epoch,
                                  uint32_t cur_pid,
                                  uint64_t epoch_pid_state,
                                  uint64_t cur_fork_epoch) noexcept {
    return epoch_pid_state == (static_cast<uint64_t>(cur_pid) << 1u) &&
           cur_pid == owner_pid &&
           cur_fork_epoch == owner_fork_epoch;
}
bool ensure_fork_tracking_registered_slow() noexcept;
#if defined(__linux__)
using AffinityQueryFn = int (*)(size_t set_sz, cpu_set_t* set, void* user) noexcept;
std::optional<std::vector<int>> query_allowed_cpus_with_fn(
    int max_cpu_hint, AffinityQueryFn fn, void* user);
#endif
using ForkAtforkRegisterFn = int (*)(void* user) noexcept;
using ForkTrackingCheckFn = bool (*)(void* user) noexcept;
bool ensure_fork_tracking_registered_with_state(
    std::atomic<uint64_t>& state,
    uint32_t cur_pid,
    uint64_t cur_epoch,
    ForkAtforkRegisterFn register_fn,
    void* user,
    uint64_t wait_limit_ms = 50u) noexcept;
std::unique_ptr<PinnedThreadPool> make_pinned_thread_pool_with_fork_tracker(
    const std::vector<int>& explicit_cpus,
    const HardwareTopology& topo,
    bool pin_caller_thread,
    ForkTrackingCheckFn fork_tracking_fn,
    void* user);
HardwareTopology make_single_thread_fallback_topology(const CacheSummary* caches = nullptr);
HardwareTopology filter_topology_with_optional_affinity(
    const HardwareTopology& base,
    const std::optional<std::vector<int>>& allowed);
}  // namespace detail

inline uint64_t current_fork_epoch() noexcept {
    return detail::g_fork_epoch.load(std::memory_order_acquire);
}

inline bool ensure_fork_tracking_registered() noexcept {
#if defined(_WIN32)
    return true;
#else
    if (detail::g_atfork_state.load(std::memory_order_acquire) == detail::kAtforkRegistered) {
        const std::atomic<uint32_t>* marker =
            detail::g_wipe_marker.load(std::memory_order_acquire);
        if (marker != nullptr) {
            if (marker->load(std::memory_order_acquire) == detail::kWipeMarkerArmed) {
                return true;
            }
        } else if (detail::g_fork_epoch_pid.load(std::memory_order_acquire) ==
                   (static_cast<uint64_t>(current_process_id()) << 1u)) {
            return true;
        }
    }
    return detail::ensure_fork_tracking_registered_slow();
#endif
}

#if defined(CHEETAH_ENABLE_POOL_DIAG)
struct PoolDiagCounters {
    uint64_t dispatch_calls = 0u;
    uint64_t worker_wakeups = 0u;
    uint64_t futex_wakeups = 0u;
    uint64_t evictions = 0u;
    uint64_t ccd0_team_dispatches = 0u;
};
struct PoolRankTimestamp {
    uint32_t rank = 0u;
    uint32_t tid = 0u;
    int cpu_id = -1;
    uint8_t futex_woke = 0u;
    uint64_t wake_send_ns = 0u;
    uint64_t start_ns = 0u;
    uint64_t done_ns = 0u;
    uint64_t join_seen_ns = 0u;
};
struct PoolDispatchTrace {
    uint32_t active_threads = 0u;
    int caller_cpu = -1;
    uint64_t dispatch_start_ns = 0u;
    uint64_t join_complete_ns = 0u;
    std::vector<PoolRankTimestamp> ranks;
};
PoolDiagCounters get_pool_diag() noexcept;
void reset_pool_diag() noexcept;
void set_pool_trace_enabled(bool enabled) noexcept;
PoolDispatchTrace get_last_pool_dispatch_trace();
#endif

// ============================================================================
// 64-Byte Aligned Buffer Allocator (Linux THP/mmap + Portable POSIX/Win32)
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

AlignedBuffer allocate_aligned_buffer(size_t size_bytes,
                                      bool use_hugepage = true,
                                      bool populate = true);

// ============================================================================
// Cache-Line-Padded Sense-Reversing Spin Barrier (race-free C++20 atomics)
// ============================================================================

class alignas(kCacheLineBytes) SpinBarrier {
public:
    explicit SpinBarrier(uint32_t expected_threads = 1) noexcept
        : expected_(expected_threads == 0 ? 1u : expected_threads) {}

    SpinBarrier(const SpinBarrier&) = delete;
    SpinBarrier& operator=(const SpinBarrier&) = delete;

    uint32_t expected() const noexcept { return expected_; }

    // Observable arrival and futex-waiter counts for deterministic synchronization tests.
    [[nodiscard]] uint32_t arrived_count() const noexcept {
        return arrived_.load(std::memory_order_acquire) & ~kAbortedBit;
    }
    [[nodiscard]] uint32_t waiting_threads() const noexcept {
        return waiters_.load(std::memory_order_acquire);
    }

    // Out-of-line in topology.cpp so all TUs share one single ODR definition
    // and identical Dekker waiters_/generation_ protocol across sanitizer configs.
    // Returns true if the barrier phase completed normally, false if aborted.
    [[nodiscard]] bool try_arrive_and_wait() noexcept;

    // Returns true if abort() has been signaled on this barrier since the last reset().
    [[nodiscard]] bool is_aborted() const noexcept {
        return (generation_.load(std::memory_order_acquire) & kAbortedBit) != 0u;
    }

    // Waits for the barrier phase and returns false when aborted so callers skip dependent phases.
    [[nodiscard]] bool arrive_and_wait() noexcept { return try_arrive_and_wait(); }

    // Unblock all threads currently or subsequently calling try_arrive_and_wait() until
    // reset() is called (propagates across all barriers of owner_pool_ when bound).
    void abort() noexcept;

    // Clear aborted state and arrival count once no participants remain in the barrier.
    void reset() noexcept;

private:
    friend class PinnedThreadPool;

    // Bind an owning PinnedThreadPool so abort() propagates across all pool barriers (global + CCDs),
    // preventing cross-barrier deadlocks when one CCD aborts while sibling CCDs wait on global_barrier.
    void set_owner_pool(PinnedThreadPool* pool) noexcept { owner_pool_ = pool; }

    // Unblock this barrier only (private to PinnedThreadPool::abort_barriers() so external callers
    // cannot abort one CCD barrier while leaving sibling CCDs stranded on global_barrier).
    void abort_local() noexcept;
    static constexpr uint32_t kAbortedBit = 0x80000000u;
    uint32_t expected_;
    PinnedThreadPool* owner_pool_ = nullptr;
    alignas(kCacheLineBytes) std::atomic<uint32_t> arrived_{0};
    alignas(kCacheLineBytes) std::atomic<uint32_t> generation_{0};
    alignas(kCacheLineBytes) std::atomic<uint32_t> waiters_{0};
};

// ============================================================================
// Low-Overhead Pinned Thread Pool
// ============================================================================

struct ThreadContext {
    uint32_t global_tid = 0;       // 0 .. num_threads - 1
    uint32_t num_threads = 1;
    uint32_t ccd_index = 0;        // 0 .. num_active_ccds - 1 (contiguous pool CCD rank)
    uint32_t num_active_ccds = 1;
    int hardware_ccd_id = 0;       // Hardware CCD ID
    uint32_t local_tid = 0;        // 0 .. ccd_team_size - 1 within this CCD
    uint32_t ccd_team_size = 1;
    int cpu_id = 0;                // Pinned logical CPU ID
    SpinBarrier* ccd_barrier = nullptr;
    SpinBarrier* global_barrier = nullptr;
};

class PinnedThreadPool {
public:
    // Note: when pin_caller_thread == true on Linux, the constructor saves and narrows
    // the creating thread's affinity mask and ~PinnedThreadPool() restores it only on
    // that creating thread (avoiding UB on a potentially exited pthread_t). Destroy
    // caller-pinned pools on the creating thread, or pass pin_caller_thread == false
    // (the default used by the Cheetah C/C++ library) for cross-thread ownership.
    PinnedThreadPool(int num_threads,
                     PinningPolicy policy = PinningPolicy::PhysicalPackedByCcd,
                     const HardwareTopology* topo = nullptr,
                     bool pin_caller_thread = true,
                     uint32_t spin_hold_us = 0u);

    explicit PinnedThreadPool(const std::vector<int>& explicit_cpus,
                              const HardwareTopology* topo = nullptr,
                              bool pin_caller_thread = true,
                              uint32_t spin_hold_us = 0u);

    ~PinnedThreadPool();

    PinnedThreadPool(const PinnedThreadPool&) = delete;
    PinnedThreadPool& operator=(const PinnedThreadPool&) = delete;

    // Hot-path kernel-verified fork detection (0 syscalls on Linux 4.14+ via MADV_WIPEONFORK):
    // Acquire load of g_wipe_marker BEFORE acquire load of g_fork_epoch establishes happens-before
    // with any re-arm (g_fork_epoch++ -> marker.store(1, release)), catching even glibc overlapping
    // fork() where cheetah_atfork_child() is skipped (CH-R6-P1-01). Falls back to PID check when
    // MADV_WIPEONFORK is unavailable (non-Linux / pre-4.14).
    bool is_forked_child() const noexcept {
#if defined(_WIN32)
        return false;
#else
        if (const std::atomic<uint32_t>* marker =
                detail::g_wipe_marker.load(std::memory_order_acquire)) {
            if (marker->load(std::memory_order_acquire) != detail::kWipeMarkerArmed) {
                return true;
            }
            return detail::g_fork_epoch.load(std::memory_order_acquire) != owner_fork_epoch_;
        }
        const uint32_t cur_pid = current_process_id();
        const uint64_t pid_st = detail::g_fork_epoch_pid.load(std::memory_order_acquire);
        const uint64_t cur_ep = detail::g_fork_epoch.load(std::memory_order_acquire);
        return !detail::is_pid_fallback_owned(
            owner_pid_, owner_fork_epoch_, cur_pid, pid_st, cur_ep);
#endif
    }

    // Belt-and-suspenders cold teardown check (destructor / affinity restore only).
    bool is_forked_child_cold() const noexcept {
#if defined(_WIN32)
        return false;
#else
        return is_forked_child() || current_process_id() != owner_pid_;
#endif
    }

    [[nodiscard]] static std::unique_ptr<PinnedThreadPool> create_nothrow(
        const int* explicit_cpus,
        size_t num_cpus,
        const HardwareTopology& topo,
        bool pin_caller_thread,
        uint32_t spin_hold_us) noexcept;
    [[nodiscard]] bool init_valid() const noexcept { return init_ok_; }

    uint32_t num_threads() const noexcept { return (!init_ok_ || is_forked_child()) ? 1u : num_threads_; }
    uint32_t num_active_ccds() const noexcept { return (!init_ok_ || is_forked_child()) ? 1u : num_active_ccds_; }
    uint32_t ccd0_team_size() const noexcept {
        return (!init_ok_ || is_forked_child() || contexts_.empty()) ? 1u : contexts_[0].ccd_team_size;
    }
    int slot0_hw_ccd() const noexcept { return slot0_hw_ccd_; }
    bool caller_on_slot0_ccd() const noexcept;
    bool pinning_ok() const noexcept { return pinning_ok_.load(std::memory_order_relaxed); }
    const NothrowVec<int>& assigned_cpus() const noexcept { return assigned_cpus_; }
    const ThreadContext& thread_context(uint32_t tid) const noexcept {
        return (tid < contexts_.size()) ? contexts_[tid] : fallback_ctx0_;
    }

#if defined(__GNUC__) || defined(__clang__)
# define CHEETAH_POOL_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
# define CHEETAH_POOL_INLINE __forceinline
#else
# define CHEETAH_POOL_INLINE inline
#endif

    template <typename Fn>
        requires std::is_nothrow_invocable_v<std::remove_reference_t<Fn>&, const ThreadContext&>
    [[nodiscard]] CHEETAH_POOL_INLINE bool dispatch_all(Fn&& fn) noexcept {
        if (!init_ok_) {
            return false;
        }
        if (num_threads_ <= 1u || is_forked_child()) {
            const bool outermost = begin_serial_dispatch();
            ThreadContext local_ctx = make_single_thread_context();
            fn(std::as_const(local_ctx));
            return end_serial_dispatch(outermost);
        }
        using FnObj = std::remove_reference_t<Fn>;
        auto trampoline = [](void* raw_fn, uint32_t, uint32_t, const ThreadContext& ctx) noexcept {
            (*static_cast<FnObj*>(raw_fn))(std::as_const(ctx));
        };
        return dispatch_subset_erased(num_threads_, trampoline,
                                      const_cast<void*>(static_cast<const void*>(std::addressof(fn))));
    }

    // CCD-aware true subset dispatch: wakes and joins ONLY `active_t - 1` helper threads
    // ordered by `ccd_local_order_` (slot 0's CCD first, then remaining CCDs contiguously),
    // leaving non-participating workers completely asleep/idle with zero wakeup or join traffic.
    // Sanitizes barrier pointers on a ThreadContext copy so callers NEVER receive an unusable
    // barrier: `global_barrier` is nulled whenever `nt < num_threads_`, and `ccd_barrier` is
    // nulled whenever `nt` does not cover the full CCD team of `ctx.ccd_index`.
    template <typename Fn>
        requires std::is_nothrow_invocable_v<std::remove_reference_t<Fn>&,
                                             uint32_t,
                                             uint32_t,
                                             const ThreadContext&>
    [[nodiscard]] CHEETAH_POOL_INLINE bool dispatch_subset(uint32_t active_t, Fn&& fn) noexcept {
        if (!init_ok_) {
            return false;
        }
        const bool forked = is_forked_child();
        const uint32_t eff_cap = forked ? 1u : num_threads_;
        const uint32_t nt = (active_t <= 1u) ? 1u : std::min<uint32_t>(active_t, eff_cap);
        if (nt <= 1u) {
            const bool outermost = begin_serial_dispatch();
            ThreadContext local_ctx = (forked || num_threads_ <= 1u || contexts_.empty())
                                          ? make_single_thread_context()
                                          : sanitize_subset_context(contexts_[0], 1u);
            fn(uint32_t{0}, uint32_t{1}, std::as_const(local_ctx));
            return end_serial_dispatch(outermost);
        }
        using FnObj = std::remove_reference_t<Fn>;
        struct Adapter {
            const PinnedThreadPool* pool;
            FnObj* fn_ptr;
        } adapter{this, std::addressof(fn)};
        auto trampoline = [](void* raw, uint32_t rank, uint32_t count, const ThreadContext& ctx) noexcept {
            auto* ad = static_cast<Adapter*>(raw);
            ThreadContext local_ctx = ad->pool->sanitize_subset_context(ctx, count);
            (*ad->fn_ptr)(uint32_t{rank}, uint32_t{count}, std::as_const(local_ctx));
        };
        return dispatch_subset_erased(nt, trampoline, static_cast<void*>(&adapter));
    }

    template <typename Fn>
        requires std::is_nothrow_invocable_v<std::remove_reference_t<Fn>&, uint32_t, size_t, size_t>
    [[nodiscard]] CHEETAH_POOL_INLINE bool dispatch_subset_chunks(size_t total_chunks,
                                                                  uint32_t active_t,
                                                                  Fn&& fn) noexcept {
        if (!init_ok_) {
            return false;
        }
        if (total_chunks == 0u) {
            complete_empty_dispatch();
            return true;
        }
        const uint32_t max_t = (active_t <= 1u) ? 1u : std::min<uint32_t>(active_t, num_threads_);
        const uint32_t nt = static_cast<uint32_t>(
            std::min<size_t>(static_cast<size_t>(max_t), total_chunks));
        return dispatch_subset(
            nt, [total_chunks, &fn](uint32_t rank, uint32_t count, const ThreadContext&) noexcept {
                const size_t t = static_cast<size_t>(count);
                const size_t id = static_cast<size_t>(rank);
                const size_t base = total_chunks / t;
                const size_t rem = total_chunks % t;
                const size_t begin = id * base + (id < rem ? id : rem);
                const size_t end = begin + base + (id < rem ? 1u : 0u);
                if (begin < end) {
                    fn(uint32_t{rank}, size_t{begin}, size_t{end});
                }
            });
    }

    // Wake ONLY slot 0's CCD team (matching contexts_[0].ccd_index, NEVER hardcoded 0u)
    // so cooperative single-CCD transforms never wake remote CCDs and never deadlock on
    // ccd_barrier when an unpinned caller starts on hardware CCD c != 0 (POLISH-02).
    // `ctx.global_barrier` is nulled whenever `team < num_threads_`; `ctx.ccd_barrier` is
    // nulled when `team <= 1u || num_threads_ <= 1u` and valid for complete multi-thread teams.
    template <typename Fn>
        requires std::is_nothrow_invocable_v<std::remove_reference_t<Fn>&, const ThreadContext&>
    [[nodiscard]] CHEETAH_POOL_INLINE bool dispatch_ccd0_team(Fn&& fn) noexcept {
        if (!init_ok_) {
            return false;
        }
#if defined(CHEETAH_ENABLE_POOL_DIAG)
        record_ccd0_team_dispatch();
#endif
        const uint32_t team = ccd0_team_size();
        return dispatch_subset(
            team, [this, &fn](uint32_t, uint32_t count, const ThreadContext& ctx) noexcept {
                if (count <= 1u) {
                    ThreadContext local_ctx = make_single_thread_context();
                    fn(std::as_const(local_ctx));
                    return;
                }
                fn(std::as_const(ctx));
            });
    }

    template <typename Fn>
        requires std::is_nothrow_invocable_v<std::remove_reference_t<Fn>&,
                                             const ThreadContext&,
                                             size_t,
                                             size_t>
    [[nodiscard]] CHEETAH_POOL_INLINE bool dispatch_shard_chunk_parallel(size_t total_chunks,
                                                                         Fn&& fn) noexcept {
        if (!init_ok_) {
            return false;
        }
        if (total_chunks == 0) {
            complete_empty_dispatch();
            return true;
        }
        const uint32_t nt = static_cast<uint32_t>(
            std::min<size_t>(static_cast<size_t>(num_threads_), total_chunks));
        return dispatch_subset(
            nt, [this, total_chunks, &fn](uint32_t rank, uint32_t count, const ThreadContext& ctx) noexcept {
                if (count <= 1u) {
                    ThreadContext local_ctx = make_single_thread_context();
                    fn(std::as_const(local_ctx), size_t{0}, size_t{total_chunks});
                    return;
                }
                const size_t t = static_cast<size_t>(count);
                const size_t id = static_cast<size_t>(rank);
                const size_t base = total_chunks / t;
                const size_t rem = total_chunks % t;
                const size_t begin = id * base + (id < rem ? id : rem);
                const size_t end = begin + base + (id < rem ? 1u : 0u);
                if (begin < end) {
                    ThreadContext local_ctx = ctx;
                    local_ctx.global_tid = rank;
                    local_ctx.num_threads = count;
                    local_ctx.ccd_barrier = nullptr;
                    local_ctx.global_barrier = nullptr;
                    fn(std::as_const(local_ctx), size_t{begin}, size_t{end});
                }
            });
    }

    template <typename Fn>
        requires std::is_nothrow_invocable_v<std::remove_reference_t<Fn>&, const ThreadContext&>
    [[nodiscard]] CHEETAH_POOL_INLINE bool dispatch_butterfly_parallel(Fn&& fn) noexcept {
        return dispatch_all(std::forward<Fn>(fn));
    }

    template <typename Fn>
        requires std::is_nothrow_invocable_v<std::remove_reference_t<Fn>&,
                                             const ThreadContext&,
                                             size_t,
                                             size_t>
    [[nodiscard]] CHEETAH_POOL_INLINE bool dispatch_2d_ccd_hybrid(size_t total_chunks, Fn&& fn) noexcept {
        if (!init_ok_) {
            return false;
        }
        if (total_chunks == 0) {
            complete_empty_dispatch();
            return true;
        }
        if (total_chunks < static_cast<size_t>(num_active_ccds_)) {
            const uint32_t active_ccds = static_cast<uint32_t>(total_chunks);
            const uint32_t active_t =
                (num_threads_ <= 1u) ? 1u : ccd_local_prefix_threads_[active_ccds];
            return dispatch_subset(
                active_t,
                [this, total_chunks, &fn](uint32_t, uint32_t count, const ThreadContext& ctx) noexcept {
                    if (count <= 1u) {
                        ThreadContext local_ctx = make_single_thread_context();
                        fn(std::as_const(local_ctx), size_t{0}, size_t{total_chunks});
                        return;
                    }
                    const size_t ccd_rank = static_cast<size_t>(ccd_local_ccd_rank_[ctx.ccd_index]);
                    ThreadContext local_ctx = ctx;
                    local_ctx.global_barrier = nullptr;
                    fn(std::as_const(local_ctx), size_t{ccd_rank}, size_t{ccd_rank + size_t{1u}});
                });
        }
        return dispatch_all([this, total_chunks, &fn](const ThreadContext& ctx) noexcept {
            if (ctx.num_threads <= 1u) {
                fn(std::as_const(ctx), size_t{0}, size_t{total_chunks});
                return;
            }
            const uint32_t total_t = num_threads_;
            const uint32_t prefix_t = ccd_thread_prefix_[ctx.ccd_index];
            const uint32_t team_t = ctx.ccd_team_size;
            const size_t slab_begin = mul_div_size(total_chunks, prefix_t, total_t);
            const size_t slab_end = mul_div_size(total_chunks, prefix_t + team_t, total_t);
            if (slab_begin < slab_end) {
                ThreadContext local_ctx = ctx;
                local_ctx.global_barrier = nullptr;
                fn(std::as_const(local_ctx), size_t{slab_begin}, size_t{slab_end});
            }
        });
    }

#undef CHEETAH_POOL_INLINE

    // Propagate barrier abort across global_barrier_ and every ccd_barriers_[i] so cross-barrier
    // pipelines (e.g. one CCD aborts its ccd_barrier while sibling CCDs wait on global_barrier)
    // unblock immediately without hanging.
    void abort_barriers() noexcept;

private:
    using ErasedSubsetTaskFn = void (*)(void*, uint32_t, uint32_t, const ThreadContext&) noexcept;

    ThreadContext make_single_thread_context() const noexcept {
        ThreadContext out = contexts_.empty() ? fallback_ctx0_ : contexts_[0];
        out.global_tid = 0u;
        out.num_threads = 1u;
        out.ccd_index = 0u;
        out.num_active_ccds = 1u;
        out.local_tid = 0u;
        out.ccd_team_size = 1u;
        out.ccd_barrier = nullptr;
        out.global_barrier = nullptr;
        return out;
    }

    ThreadContext sanitize_subset_context(const ThreadContext& ctx, uint32_t active_nt) const noexcept {
        ThreadContext out = ctx;
        if (!init_ok_ || active_nt <= 1u) {
            out.ccd_barrier = nullptr;
            out.global_barrier = nullptr;
            return out;
        }
        if (active_nt < num_threads_) {
            out.global_barrier = nullptr;
            const uint32_t rank = ccd_local_ccd_rank_[ctx.ccd_index];
            if (active_nt < ccd_local_prefix_threads_[rank + 1u]) {
                out.ccd_barrier = nullptr;
            }
        }
        return out;
    }

    friend std::unique_ptr<PinnedThreadPool> detail::make_pinned_thread_pool_with_fork_tracker(
        const std::vector<int>& explicit_cpus,
        const HardwareTopology& topo,
        bool pin_caller_thread,
        detail::ForkTrackingCheckFn fork_tracking_fn,
        void* user);

    PinnedThreadPool(const int* explicit_cpus,
                     size_t num_cpus,
                     const HardwareTopology& topo,
                     bool pin_caller_thread,
                     uint32_t spin_hold_us) noexcept;

    PinnedThreadPool(const std::vector<int>& explicit_cpus,
                     const HardwareTopology& topo,
                     bool pin_caller_thread,
                     detail::ForkTrackingCheckFn fork_tracking_fn,
                     void* fork_tracking_user);

    void init_pool_nothrow(const int* cpus,
                           size_t num_cpus,
                           const HardwareTopology& topo,
                           bool pin_caller_thread,
                           detail::ForkTrackingCheckFn fork_tracking_fn = nullptr,
                           void* fork_tracking_user = nullptr) noexcept;
    void reset_to_failed_1t() noexcept;
    void restore_caller_affinity() noexcept;
    void reset_barriers() noexcept;
    [[nodiscard]] bool has_aborted_barriers() const noexcept;
    [[nodiscard]] bool consume_aborted_barriers() noexcept;
    void complete_empty_dispatch() noexcept;
    [[nodiscard]] bool begin_serial_dispatch() noexcept;
    [[nodiscard]] bool end_serial_dispatch(bool outermost) noexcept;
    [[nodiscard]] bool dispatch_subset_erased(uint32_t active_t, ErasedSubsetTaskFn fn, void* user_data) noexcept;
    void worker_loop(uint32_t tid,
                     bool pin_caller_thread,
                     std::atomic<uint32_t>& ready) noexcept;
#if defined(_WIN32)
    static unsigned __stdcall worker_thread_entry(void* arg) noexcept;
#else
    static void* worker_thread_entry(void* arg) noexcept;
#endif
#if defined(CHEETAH_ENABLE_POOL_DIAG)
    static void record_ccd0_team_dispatch() noexcept;
#endif

    bool init_ok_ = true;
    uint32_t num_threads_ = 1;
    uint64_t spin_hold_ns_ = 1500000ULL;
    [[maybe_unused]] bool explicit_spin_hold_ = false;
    uint32_t num_active_ccds_ = 1;
    uint32_t online_cpus_ = 1;
    int slot0_hw_ccd_ = -1;
    int max_pin_cpu_ = 0;
    bool pin_caller_thread_ = false;
    std::atomic<bool> pinning_ok_{false};
    alignas(kCacheLineBytes) std::atomic<int> vacant_cpu_{-1};
    alignas(kCacheLineBytes) std::atomic<uint32_t> active_dispatches_{0};
    ThreadContext fallback_ctx0_{};
    NothrowVec<int> assigned_cpus_;
    NothrowVec<int> cpu_to_ccd_lut_;
    NothrowVec<int> cpu_to_core_lut_;
    NothrowVec<uint32_t> ccd_thread_prefix_;
    NothrowVec<uint32_t> ccd_local_order_;
    NothrowVec<uint32_t> ccd_local_ccd_rank_;
    NothrowVec<uint32_t> ccd_local_prefix_threads_;
    std::unique_ptr<std::unique_ptr<SpinBarrier>[]> ccd_barriers_;
    std::unique_ptr<SpinBarrier> global_barrier_;
    struct WorkerThreadSlot {
        PinnedThreadPool* pool = nullptr;
        std::atomic<uint32_t>* ready = nullptr;
        uint32_t tid = 0u;
        bool pin_caller = false;
        bool started = false;
#if defined(_WIN32) || defined(__wasm__)
        uintptr_t handle = 0u;
#else
        pthread_t handle{};
#endif
    };

    NothrowVec<ThreadContext> contexts_;
    std::unique_ptr<WorkerThreadSlot[]> workers_;
    uint32_t launched_workers_ = 0u;
    uint32_t owner_pid_ = 0u;
    uint64_t owner_fork_epoch_ = 0ull;

#if defined(__linux__)
    bool caller_affinity_saved_ = false;
    pthread_t owner_pthread_{};
    cpu_set_t* saved_caller_cpuset_ = nullptr;
    size_t saved_caller_cpuset_bytes_ = 0;
#endif

    ErasedSubsetTaskFn current_fn_ = nullptr;
    void* current_data_ = nullptr;

    struct alignas(kCacheLineBytes) WorkerSlot {
        std::atomic<uint32_t> wake_epoch{0};
        std::atomic<uint32_t> sleeping{0};
        std::atomic<uint32_t> done_epoch{0};
        std::atomic<uint32_t> caller_waiting{0};
        std::atomic<int> evict_cpu{-1};
        std::atomic<int> last_cpu{-1};
        std::atomic<uint8_t> pinning_ok{0};
        uint32_t target_epoch = 0;            // Dispatcher-private monotonic per-worker epoch (mod 2^32)
        uint32_t task_rank = 0;               // Synchronized via wake_epoch -> done_epoch
        uint32_t task_count = 1;              // Synchronized via wake_epoch -> done_epoch
#if defined(CHEETAH_ENABLE_POOL_DIAG)
        uint64_t diag_start_ns = 0u;          // Synchronized via done_epoch release/acquire
        uint64_t diag_done_ns = 0u;           // Synchronized via done_epoch release/acquire
        int diag_exec_cpu = -1;               // Synchronized via done_epoch release/acquire
        bool diag_trace_active = false;       // Snapshotted before wake_epoch publish
#endif
    };
    std::unique_ptr<WorkerSlot[]> worker_slots_;

    alignas(kCacheLineBytes) std::atomic<bool> stop_{false};
};

}  // namespace cheetah_core
