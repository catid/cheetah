/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Modern C++20 Zero-Allocation RAII Wrapper for Cheetah-RS (CHEETAH_2.0 / CHEETAH_2.1)
*/

#ifndef CHEETAH_RS_HPP
#define CHEETAH_RS_HPP

#include "cheetah.h"
#include "cheetah/scrub.h"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
#define CHEETAH_HPP_HAS_EXCEPTIONS 1
#else
#define CHEETAH_HPP_HAS_EXCEPTIONS 0
#endif

namespace cheetah {

// Distinct inline ABI namespaces isolate exception-enabled vs -fno-exceptions
// inline template/function instantiations across mixed-flag TUs (0 ODR collisions),
// while keeping `cheetah::*` source syntax 100% transparent.
#if CHEETAH_HPP_HAS_EXCEPTIONS
inline namespace v2_exc {
#else
inline namespace v2_noexc {
#endif

namespace detail {
[[noreturn]] inline void throw_runtime_or_abort(const char* prefix, CheetahResult rc) {
#if CHEETAH_HPP_HAS_EXCEPTIONS
    throw std::runtime_error(std::string(prefix) + cheetah_result_string(rc));
#else
    (void)prefix;
    (void)rc;
    std::abort();
#endif
}

[[noreturn]] inline void throw_bad_alloc_or_abort() {
#if CHEETAH_HPP_HAS_EXCEPTIONS
    throw std::bad_alloc();
#else
    std::abort();
#endif
}

[[noreturn]] inline void throw_out_of_range_or_abort(const char* msg) {
#if CHEETAH_HPP_HAS_EXCEPTIONS
    throw std::out_of_range(msg);
#else
    (void)msg;
    std::abort();
#endif
}

// Non-throwing inline-SBO + std::realloc-backed staging array (0 hot-path allocations!).
template <typename T, size_t InlineCap = 64u>
class StageArray {
    static_assert(std::is_trivially_copyable_v<T>, "StageArray requires trivial element");

public:
    StageArray() noexcept = default;

    ~StageArray() noexcept {
        std::free(heap_);
    }

    StageArray(const StageArray&) = delete;
    StageArray& operator=(const StageArray&) = delete;

    StageArray(StageArray&& other) noexcept {
        if (other.heap_ != nullptr) {
            heap_ = std::exchange(other.heap_, nullptr);
            heap_cap_ = std::exchange(other.heap_cap_, 0u);
        } else {
            inline_ = other.inline_;
        }
    }

    StageArray& operator=(StageArray&& other) noexcept {
        if (this != &other) {
            std::free(heap_);
            heap_ = nullptr;
            heap_cap_ = 0u;
            if (other.heap_ != nullptr) {
                heap_ = std::exchange(other.heap_, nullptr);
                heap_cap_ = std::exchange(other.heap_cap_, 0u);
            } else {
                inline_ = other.inline_;
            }
        }
        return *this;
    }

    [[nodiscard]] bool try_ensure(size_t need) noexcept {
        const size_t old_cap = capacity();
        if (need <= old_cap) {
            return true;
        }
        if (need > std::numeric_limits<size_t>::max() / sizeof(T)) {
            return false;
        }
        const bool was_inline = (heap_ == nullptr);
        void* next = std::realloc(heap_, need * sizeof(T));
        if (!next) {
            return false;
        }
        T* typed = static_cast<T*>(next);
        if (was_inline) {
            std::memcpy(static_cast<void*>(typed), static_cast<const void*>(inline_.data()),
                        InlineCap * sizeof(T));
        }
        std::memset(static_cast<void*>(typed + old_cap), 0, (need - old_cap) * sizeof(T));
        heap_ = typed;
        heap_cap_ = need;
        return true;
    }

    [[nodiscard]] size_t capacity() const noexcept {
        return (heap_ != nullptr) ? heap_cap_ : InlineCap;
    }

    [[nodiscard]] T* data() noexcept {
        return (heap_ != nullptr) ? heap_ : inline_.data();
    }

    [[nodiscard]] const T* data() const noexcept {
        return (heap_ != nullptr) ? heap_ : inline_.data();
    }

    T& operator[](size_t i) noexcept { return data()[i]; }
    const T& operator[](size_t i) const noexcept { return data()[i]; }

private:
    std::array<T, InlineCap> inline_{};
    T* heap_ = nullptr;
    size_t heap_cap_ = 0u;
};

inline bool addr_spans_overlap(const void* a, size_t a_len, const void* b, size_t b_len) noexcept {
    if (!a || !b || a_len == 0u || b_len == 0u) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = a0 + a_len;
    const uintptr_t b1 = b0 + b_len;
    if (a1 < a0 || b1 < b0) {
        return true;
    }
    return (a0 < b1) && (b0 < a1);
}


}  // namespace detail

using Result = CheetahResult;
using Engine = CheetahEngine;
using CpuIsa = CheetahCpuIsa;
using NtPolicy = CheetahNtPolicy;
using ErrorReport = CheetahErrorReport;
using ParityUpdate = CheetahParityUpdate;
using Witness128 = CheetahWitness128;
using ScrubReport = CheetahScrubReport;

static_assert(sizeof(Result) == 4u && sizeof(Engine) == 4u &&
                  sizeof(CpuIsa) == 4u && sizeof(NtPolicy) == 4u,
              "cheetah C++ ABI enum aliases must match 32-bit cheetah.h ABI");

[[nodiscard]] inline ErrorReport make_error_report(uint32_t* error_indices = nullptr,
                                                   uint32_t max_locations = 0u) noexcept {
    ErrorReport rep{};
    rep.error_indices = error_indices;
    rep.max_locations = max_locations;
    rep.num_errors = 0u;
    rep.num_erasures = 0u;
    rep.flags_out = 0u;
    return rep;
}

// Construct a replacement parity-update descriptor (requires non-null old_data & new_data;
// passing old_data == nullptr poisons the descriptor so update_parity fails closed with
// CHEETAH_INVALID_ARGUMENT instead of silently reinterpreting the replacement as a delta).
[[nodiscard]] inline ParityUpdate make_replace_update(uint32_t original_index,
                                                      const void* old_data,
                                                      const void* new_data) noexcept {
    ParityUpdate u{};
    if (!old_data || !new_data) {
        u.old_data = nullptr;
        u.new_data = nullptr;
        u.original_index = std::numeric_limits<uint32_t>::max();
        return u;
    }
    u.old_data = old_data;
    u.new_data = new_data;
    u.original_index = original_index;
    return u;
}

[[nodiscard]] inline ParityUpdate make_delta_update(uint32_t original_index,
                                                    const void* delta) noexcept {
    ParityUpdate u{};
    u.old_data = nullptr;
    u.new_data = delta;
    u.original_index = original_index;
    return u;
}

[[nodiscard]] inline CpuIsa detected_isa() noexcept {
    return cheetah_detected_isa();
}

[[nodiscard]] inline const char* result_string(Result r) noexcept {
    return cheetah_result_string(r);
}

[[nodiscard]] inline const char* engine_name(Engine e) noexcept {
    return cheetah_engine_name(e);
}

[[nodiscard]] inline const char* isa_name(CpuIsa isa) noexcept {
    return cheetah_isa_name(isa);
}

[[nodiscard]] inline constexpr size_t alignment() noexcept {
    return CHEETAH_ALIGNMENT;
}

// ============================================================================
// RAII Shared Worker Thread Pool (shareable across many cheetah::Plan objects)
// ============================================================================

class ThreadPool {
public:
    ThreadPool() noexcept = default;

    explicit ThreadPool(uint32_t num_threads, uint32_t spin_hold_us = 0u) {
        CheetahThreadPool* raw = nullptr;
        const Result rc = cheetah_thread_pool_create(num_threads, spin_hold_us, &raw);
        if (rc != CHEETAH_SUCCESS) {
            detail::throw_runtime_or_abort("cheetah::ThreadPool create failed: ", rc);
        }
        pool_.reset(raw);
    }

    static Result create(uint32_t num_threads,
                         uint32_t spin_hold_us,
                         ThreadPool& out_pool) noexcept {
        out_pool.reset();
        CheetahThreadPool* raw = nullptr;
        const Result rc = cheetah_thread_pool_create(num_threads, spin_hold_us, &raw);
        if (rc != CHEETAH_SUCCESS) {
            return rc;
        }
        out_pool.pool_.reset(raw);
        return CHEETAH_SUCCESS;
    }

    void reset() noexcept { pool_.reset(); }
    [[nodiscard]] explicit operator bool() const noexcept { return pool_ != nullptr; }
    [[nodiscard]] CheetahThreadPool* handle() const noexcept { return pool_.get(); }
    [[nodiscard]] uint32_t num_threads() const noexcept {
        return cheetah_thread_pool_num_threads(pool_.get());
    }

private:
    struct PoolDeleter {
        void operator()(CheetahThreadPool* p) const noexcept { cheetah_thread_pool_destroy(p); }
    };
    std::unique_ptr<CheetahThreadPool, PoolDeleter> pool_;
};

// Plan configuration options:
// - WARNING (wire format): `engine` selects the mathematical generator matrix. Explicit overrides
//   (DIRECT, GF256_LCH, PHILCH16, PHILCH32) are NOT wire-interchangeable for R >= 3 (or R == 2,
//   K >= 2); cooperating encoders/decoders must resolve to the same engine and exact shard_bytes.
// - NOTE (auto-threading): setting `num_threads = 0` with `pool == nullptr` and
//   `hint_shard_bytes == 0` permanently caps the plan-owned worker pool assuming 4 KiB shards;
//   set `hint_shard_bytes` to the max target shard size or share a `cheetah::ThreadPool`.
struct Options {
    Engine engine = CHEETAH_ENGINE_AUTO;
    CpuIsa cpu_isa = CHEETAH_ISA_AUTO;
    uint32_t num_threads = 1u;
    uint32_t spin_hold_us = 0u;
    NtPolicy nt_policy = CHEETAH_NT_AUTO;
    uint32_t hint_shard_bytes = 0u;
    CheetahThreadPool* pool = nullptr;

    [[nodiscard]] CheetahOptions to_c() const noexcept {
        CheetahOptions out{};
        out.engine = engine;
        out.cpu_isa = cpu_isa;
        out.num_threads = num_threads;
        out.spin_hold_us = spin_hold_us;
        out.nt_policy = nt_policy;
        out.hint_shard_bytes = hint_shard_bytes;
        out.pool = pool;
        return out;
    }
};

// ============================================================================
// Pure 16-Byte (64-bit) / 8-Byte (32-bit) RAII 64-Byte Aligned Buffer
// ============================================================================

class AlignedBuffer {
public:
    AlignedBuffer() noexcept = default;

    explicit AlignedBuffer(size_t bytes) {
        allocate(bytes);
    }

    ~AlignedBuffer() noexcept {
        reset();
    }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)),
          size_(std::exchange(other.size_, 0u)) {}

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0u);
        }
        return *this;
    }

    [[nodiscard]] bool try_allocate(size_t bytes) noexcept {
        if (bytes == 0u) {
            reset();
            return true;
        }
        void* p = cheetah_alloc_aligned(bytes);
        if (!p) {
            return false;
        }
        if (ptr_) {
            cheetah_free_aligned(ptr_);
        }
        ptr_ = static_cast<uint8_t*>(p);
        size_ = bytes;
        return true;
    }

    [[nodiscard]] bool try_ensure(size_t required_bytes) noexcept {
        if (required_bytes > size_) {
            return try_allocate(required_bytes);
        }
        return true;
    }

    void allocate(size_t bytes) {
        if (!try_allocate(bytes)) {
            detail::throw_bad_alloc_or_abort();
        }
    }

    void ensure(size_t required_bytes) {
        if (!try_ensure(required_bytes)) {
            detail::throw_bad_alloc_or_abort();
        }
    }

    void zero() noexcept {
        if (ptr_ && size_ > 0u) {
            std::memset(ptr_, 0, size_);
        }
    }

    void reset() noexcept {
        if (ptr_) {
            cheetah_free_aligned(ptr_);
            ptr_ = nullptr;
            size_ = 0u;
        }
    }

    [[nodiscard]] uint8_t* data() noexcept { return ptr_; }
    [[nodiscard]] const uint8_t* data() const noexcept { return ptr_; }
    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0u; }
    [[nodiscard]] explicit operator bool() const noexcept { return ptr_ != nullptr; }

    [[nodiscard]] std::span<uint8_t> span() noexcept { return {ptr_, size_}; }
    [[nodiscard]] std::span<const uint8_t> span() const noexcept { return {ptr_, size_}; }
    [[nodiscard]] std::span<uint8_t> first(size_t n) {
        if (n > size_) detail::throw_out_of_range_or_abort("cheetah::AlignedBuffer::first out of range");
        return {ptr_, n};
    }
    [[nodiscard]] std::span<const uint8_t> first(size_t n) const {
        if (n > size_) detail::throw_out_of_range_or_abort("cheetah::AlignedBuffer::first out of range");
        return {ptr_, n};
    }

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0u;
};

static_assert(sizeof(AlignedBuffer) == 2u * sizeof(void*),
              "cheetah::AlignedBuffer must be a pure 2-word (ptr, size) value");

class Plan;

namespace detail {
struct MutSpanEntry {
    uintptr_t lo;
    uintptr_t hi;
    size_t mut_idx;
};
}  // namespace detail

// ============================================================================
// Reusable Per-Caller Scratch Workspace + Typed Range Staging
// ============================================================================

class Scratch {
public:
    Scratch() noexcept = default;

    explicit Scratch(size_t workspace_bytes)
        : workspace_(workspace_bytes) {}

    Scratch(const Plan& plan,
            size_t shard_bytes,
            uint32_t op_mask = CHEETAH_OP_ALL,
            uint32_t max_updates = 0u);

    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;

    Scratch(Scratch&& other) noexcept
        : workspace_(std::move(other.workspace_)),
          stage_const_(std::move(other.stage_const_)),
          stage_mut_(std::move(other.stage_mut_)),
          stage_erased_(std::move(other.stage_erased_)),
          error_indices_(std::move(other.error_indices_)),
          stage_spans_(std::move(other.stage_spans_)),
          last_reported_errors_(std::exchange(other.last_reported_errors_, 0u)) {}

    Scratch& operator=(Scratch&& other) noexcept {
        if (this == &other) {
            last_reported_errors_ = 0u;
            return *this;
        }
        workspace_ = std::move(other.workspace_);
        stage_const_ = std::move(other.stage_const_);
        stage_mut_ = std::move(other.stage_mut_);
        stage_erased_ = std::move(other.stage_erased_);
        error_indices_ = std::move(other.error_indices_);
        stage_spans_ = std::move(other.stage_spans_);
        last_reported_errors_ = std::exchange(other.last_reported_errors_, 0u);
        return *this;
    }

    ~Scratch() noexcept = default;

    void ensure_workspace(size_t min_bytes) {
        workspace_.ensure(min_bytes);
    }

    Result ensure_for(const Plan& plan,
                      size_t shard_bytes,
                      uint32_t op_mask = CHEETAH_OP_ALL,
                      uint32_t max_updates = 0u) noexcept;

    Result ensure_for_scrub(const Plan& plan,
                            size_t shard_bytes,
                            size_t block_bytes = CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES,
                            uint32_t flags = 0u) noexcept;

    [[nodiscard]] uint8_t* data() noexcept { return workspace_.data(); }
    [[nodiscard]] const uint8_t* data() const noexcept { return workspace_.data(); }
    [[nodiscard]] size_t size() const noexcept { return workspace_.size(); }
    [[nodiscard]] AlignedBuffer& buffer() noexcept { return workspace_; }
    [[nodiscard]] const AlignedBuffer& buffer() const noexcept { return workspace_; }

    // Borrowed slice of the most recent zero-alloc locate() / correct() error indices.
    [[nodiscard]] std::span<const uint32_t> error_indices() const noexcept {
        const size_t n = std::min<size_t>(last_reported_errors_, error_indices_.capacity());
        return {n > 0u ? error_indices_.data() : nullptr, n};
    }

private:
    friend class Plan;
    AlignedBuffer workspace_;
    detail::StageArray<const void*, 64u> stage_const_{};
    detail::StageArray<void*, 64u> stage_mut_{};
    detail::StageArray<uint8_t, 64u> stage_erased_{};
    detail::StageArray<uint32_t, 64u> error_indices_{};
    detail::StageArray<detail::MutSpanEntry, 64u> stage_spans_{};
    size_t last_reported_errors_ = 0u;
};

namespace detail {

// True strictly for raw pointer types or nullptr_t — NEVER fixed C arrays (`T[N]`).
template <typename T>
concept RawPtrLike =
    (std::is_pointer_v<std::remove_cvref_t<T>> && !std::is_array_v<std::remove_reference_t<T>>) ||
    std::is_same_v<std::remove_cvref_t<T>, std::nullptr_t>;

template <typename T, typename PtrType>
concept ExactPtrArg = RawPtrLike<T> && std::convertible_to<T, PtrType>;

template <typename T>
struct is_inline_byte_array : std::false_type {};

template <typename B, size_t M>
    requires (sizeof(B) == 1u && !std::is_pointer_v<B>)
struct is_inline_byte_array<B[M]> : std::true_type {};

template <typename B, size_t M>
    requires (sizeof(B) == 1u && !std::is_pointer_v<B>)
struct is_inline_byte_array<std::array<B, M>> : std::true_type {};

template <typename T>
struct is_optional_inline_byte_array : std::false_type {};

template <typename Inner>
struct is_optional_inline_byte_array<std::optional<Inner>>
    : is_inline_byte_array<std::remove_cvref_t<Inner>> {};

template <typename T>
struct is_borrowed_optional : std::false_type {};

template <typename Inner>
struct is_borrowed_optional<std::optional<Inner>>
    : std::bool_constant<std::is_pointer_v<std::remove_cvref_t<Inner>> ||
                         std::same_as<std::remove_cvref_t<Inner>, std::nullptr_t> ||
                         std::ranges::borrowed_range<std::remove_cvref_t<Inner>>> {};

// Requires multi-pass forward_range + sized_range and rejects range adaptors yielding temporary
// by-value owning containers (e.g. `views::transform` returning a prvalue `std::vector<uint8_t>`),
// while allowing all lvalue-reference containers plus borrowed views/spans/pointers.
template <typename R>
concept BorrowableShardRange =
    std::ranges::forward_range<R> &&
    std::ranges::sized_range<R> &&
    !RawPtrLike<R> &&
    (std::is_lvalue_reference_v<std::ranges::range_reference_t<R>> ||
     std::is_pointer_v<std::remove_cvref_t<std::ranges::range_reference_t<R>>> ||
     std::is_same_v<std::remove_cvref_t<std::ranges::range_reference_t<R>>, std::nullptr_t> ||
     std::ranges::borrowed_range<std::remove_cvref_t<std::ranges::range_reference_t<R>>> ||
     is_borrowed_optional<std::remove_cvref_t<std::ranges::range_reference_t<R>>>::value);

// Constrains the actual `const R` range iterated by const-input operations (`encode`, `verify`, `locate`).
template <typename R>
concept BorrowableConstShardRange =
    BorrowableShardRange<const std::remove_reference_t<R>>;

template <typename R>
concept BorrowableErasedRange =
    std::ranges::forward_range<const std::remove_reference_t<R>> &&
    std::ranges::sized_range<const std::remove_reference_t<R>> &&
    !RawPtrLike<R>;

inline Result validate_shard_bytes(size_t shard_bytes, size_t gran) noexcept {
    constexpr size_t kMaxShardBytes = std::numeric_limits<size_t>::max() / size_t{4u};
    if (shard_bytes == 0u || shard_bytes > kMaxShardBytes ||
        (gran > 1u && (shard_bytes % gran) != 0u)) {
        return CHEETAH_INVALID_SIZE;
    }
    return CHEETAH_SUCCESS;
}

template <typename SpanEntry>
inline bool build_sorted_mut_spans(void* const* mut_ptrs,
                                   size_t mut_count,
                                   size_t shard_bytes,
                                   const uint8_t* mut_active_mask,
                                   SpanEntry* out_spans,
                                   size_t& out_count) noexcept {
    size_t m = 0u;
    for (size_t i = 0u; i < mut_count; ++i) {
        if ((mut_active_mask != nullptr && mut_active_mask[i] == 0u) || mut_ptrs[i] == nullptr) {
            continue;
        }
        const uintptr_t lo = reinterpret_cast<uintptr_t>(mut_ptrs[i]);
        if (lo > std::numeric_limits<uintptr_t>::max() - shard_bytes) {
            return false;
        }
        out_spans[m++] = SpanEntry{lo, lo + shard_bytes, i};
    }
    out_count = m;
    if (m <= 1u) {
        return true;
    }
    auto sift_down = [&](size_t start, size_t end) noexcept {
        size_t root = start;
        for (;;) {
            const size_t child = 2u * root + 1u;
            if (child >= end) break;
            size_t swap_idx = root;
            if (out_spans[swap_idx].lo < out_spans[child].lo) swap_idx = child;
            if (child + 1u < end && out_spans[swap_idx].lo < out_spans[child + 1u].lo) {
                swap_idx = child + 1u;
            }
            if (swap_idx == root) break;
            const SpanEntry tmp = out_spans[root];
            out_spans[root] = out_spans[swap_idx];
            out_spans[swap_idx] = tmp;
            root = swap_idx;
        }
    };
    for (size_t start = m / 2u; start > 0u; --start) {
        sift_down(start - 1u, m);
    }
    for (size_t end = m - 1u; end > 0u; --end) {
        const SpanEntry tmp = out_spans[end];
        out_spans[end] = out_spans[0];
        out_spans[0] = tmp;
        sift_down(0u, end);
    }
    for (size_t i = 1u; i < m; ++i) {
        if (out_spans[i].lo < out_spans[i - 1u].hi) {
            return false;
        }
    }
    return true;
}

template <typename SpanEntry>
inline bool sorted_mut_spans_overlap_elem(const SpanEntry* spans,
                                          size_t num_spans,
                                          uintptr_t e_lo,
                                          uintptr_t e_hi,
                                          size_t skip_mut_idx) noexcept {
    if (num_spans == 0u || e_lo >= e_hi) {
        return false;
    }
    size_t lo = 0u;
    size_t hi = num_spans;
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1u);
        if (spans[mid].lo < e_hi) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    size_t checked = 0u;
    while (lo > 0u && checked < 2u) {
        --lo;
        ++checked;
        if (spans[lo].mut_idx == skip_mut_idx) {
            continue;
        }
        if (spans[lo].hi > e_lo) {
            return true;
        }
        break;
    }
    return false;
}

// Validates every glvalue (lvalue & xvalue) descriptor object against scratch, writable shards,
// and optional output metadata spans in O(M) for contiguous ranges and O((N + M) log M) for
// arbitrary non-contiguous forward views (0 hot-path heap allocations, supporting engaged and
// disengaged std::optional<std::array<uint8_t, M>> inline shard storage).
template <typename R, typename SpanEntry = MutSpanEntry>
inline bool validate_range_descriptors(R&& rng,
                                       const void* ws_ptr,
                                       size_t ws_bytes,
                                       void* const* mut_ptrs,
                                       size_t mut_count,
                                       size_t shard_bytes,
                                       const uint8_t* mut_active_mask = nullptr,
                                       const void* extra0 = nullptr,
                                       size_t extra0_bytes = 0u,
                                       const void* extra1 = nullptr,
                                       size_t extra1_bytes = 0u,
                                       SpanEntry* span_scratch = nullptr,
                                       size_t span_scratch_cap = 0u,
                                       bool is_self_mut_range = false,
                                       bool allow_inline_shard_slice = true) noexcept {
    using RangeRef = std::ranges::range_reference_t<R>;
    using Bare = std::remove_cvref_t<RangeRef>;
    constexpr bool kIsInlineArr = is_inline_byte_array<Bare>::value;
    constexpr bool kIsOptInlineArr = is_optional_inline_byte_array<Bare>::value;
    constexpr size_t kNoSelfSkip = std::numeric_limits<size_t>::max();

    if constexpr (!std::is_reference_v<RangeRef>) {
        return true;
    } else if constexpr (std::ranges::contiguous_range<R>) {
        const size_t cnt = std::ranges::size(rng);
        if (cnt == 0u) {
            return true;
        }
        if (cnt > std::numeric_limits<size_t>::max() / sizeof(Bare)) {
            return false;
        }
        const size_t total_b = cnt * sizeof(Bare);
        const Bare* base_elems = std::ranges::data(rng);
        const void* base = static_cast<const void*>(base_elems);
        const uintptr_t base_u = reinterpret_cast<uintptr_t>(base);
        if (base_u > std::numeric_limits<uintptr_t>::max() - total_b) {
            return false;
        }
        const uintptr_t end_u = base_u + total_b;

        if (!(allow_inline_shard_slice && (kIsInlineArr || kIsOptInlineArr))) {
            if (addr_spans_overlap(base, total_b, ws_ptr, ws_bytes) ||
                addr_spans_overlap(base, total_b, extra0, extra0_bytes) ||
                addr_spans_overlap(base, total_b, extra1, extra1_bytes)) {
                return false;
            }
            for (size_t i = 0u; i < mut_count; ++i) {
                if ((mut_active_mask != nullptr && mut_active_mask[i] == 0u) || mut_ptrs[i] == nullptr) {
                    continue;
                }
                if (addr_spans_overlap(base, total_b, mut_ptrs[i], shard_bytes)) {
                    return false;
                }
            }
            return true;
        }

        if constexpr (kIsInlineArr) {
            if (sizeof(Bare) == shard_bytes) {
                if (addr_spans_overlap(base, total_b, ws_ptr, ws_bytes) ||
                    addr_spans_overlap(base, total_b, extra0, extra0_bytes) ||
                    addr_spans_overlap(base, total_b, extra1, extra1_bytes)) {
                    return false;
                }
                if (!is_self_mut_range) {
                    for (size_t i = 0u; i < mut_count; ++i) {
                        if ((mut_active_mask != nullptr && mut_active_mask[i] == 0u) ||
                            mut_ptrs[i] == nullptr) {
                            continue;
                        }
                        if (addr_spans_overlap(base, total_b, mut_ptrs[i], shard_bytes)) {
                            return false;
                        }
                    }
                    return true;
                }
                for (size_t i = 0u; i < mut_count; ++i) {
                    if ((mut_active_mask != nullptr && mut_active_mask[i] == 0u) ||
                        mut_ptrs[i] == nullptr) {
                        continue;
                    }
                    if (i < cnt) {
                        const uintptr_t slot_lo = base_u + i * sizeof(Bare);
                        const uintptr_t slot_hi = slot_lo + sizeof(Bare);
                        const uintptr_t p_lo = reinterpret_cast<uintptr_t>(mut_ptrs[i]);
                        if (p_lo >= slot_lo && p_lo < slot_hi &&
                            shard_bytes <= (slot_hi - p_lo)) {
                            continue;
                        }
                    }
                    if (addr_spans_overlap(base, total_b, mut_ptrs[i], shard_bytes)) {
                        return false;
                    }
                }
                return true;
            }
        }

        // O(1)-per-span / O(M) linear contiguous validation for oversized inline byte arrays
        // and std::optional<std::array<Byte, M>> (0 heap-sorts, 0 binary searches!).
        auto elem_protected_overlaps = [&](size_t idx,
                                           const void* q_ptr,
                                           size_t q_len,
                                           size_t skip_self_idx) noexcept -> bool {
            const Bare& elem = base_elems[idx];
            const uintptr_t e_lo = base_u + idx * sizeof(Bare);
            const uintptr_t e_hi = e_lo + sizeof(Bare);
            auto sub_ov = [&](uintptr_t lo, uintptr_t hi) noexcept -> bool {
                return (lo < hi) &&
                       addr_spans_overlap(reinterpret_cast<const void*>(lo),
                                          static_cast<size_t>(hi - lo),
                                          q_ptr, q_len);
            };
            if constexpr (kIsInlineArr) {
                const size_t act_b = (shard_bytes <= sizeof(Bare)) ? shard_bytes : sizeof(Bare);
                if (idx == skip_self_idx) {
                    const uintptr_t p_lo = reinterpret_cast<uintptr_t>(q_ptr);
                    const uintptr_t act_hi = e_lo + act_b;
                    if (p_lo >= e_lo && p_lo < act_hi && q_len <= (act_hi - p_lo)) {
                        return false;
                    }
                }
                return sub_ov(e_lo, e_lo + act_b);
            } else if constexpr (kIsOptInlineArr) {
                if (!elem.has_value()) {
                    return sub_ov(e_lo, e_hi);
                }
                const auto& arr = *elem;
                const uintptr_t arr_lo = reinterpret_cast<uintptr_t>(arr.data());
                constexpr size_t arr_cap = sizeof(arr);
                const size_t act_b = (shard_bytes <= arr_cap) ? shard_bytes : arr_cap;
                const uintptr_t act_hi = arr_lo + act_b;
                if (sub_ov(e_lo, arr_lo) || sub_ov(arr_lo + arr_cap, e_hi)) {
                    return true;
                }
                if (idx == skip_self_idx) {
                    const uintptr_t p_lo = reinterpret_cast<uintptr_t>(q_ptr);
                    if (p_lo >= arr_lo && p_lo < act_hi && q_len <= (act_hi - p_lo)) {
                        return false;
                    }
                }
                return sub_ov(arr_lo, act_hi);
            } else {
                return sub_ov(e_lo, e_hi);
            }
        };

        auto span_hits_protected = [&](const void* q_ptr,
                                       size_t q_len,
                                       size_t skip_self_idx) noexcept -> bool {
            if (q_ptr == nullptr || q_len == 0u ||
                !addr_spans_overlap(base, total_b, q_ptr, q_len)) {
                return false;
            }
            const uintptr_t q_lo = reinterpret_cast<uintptr_t>(q_ptr);
            if (q_lo > std::numeric_limits<uintptr_t>::max() - q_len) {
                return true;
            }
            const uintptr_t q_hi = q_lo + q_len;
            const uintptr_t inter_lo = (q_lo > base_u) ? q_lo : base_u;
            const uintptr_t inter_hi = (q_hi < end_u) ? q_hi : end_u;
            const size_t i_first = static_cast<size_t>((inter_lo - base_u) / sizeof(Bare));
            const size_t i_last = static_cast<size_t>((inter_hi - 1u - base_u) / sizeof(Bare));
            const size_t i_cap =
                (shard_bytes > 0u || kIsOptInlineArr)
                    ? std::min<size_t>(i_last, i_first + 2u)
                    : i_last;
            for (size_t k = i_first; k <= i_cap; ++k) {
                if (elem_protected_overlaps(k, q_ptr, q_len, skip_self_idx)) {
                    return true;
                }
            }
            return false;
        };

        if (span_hits_protected(ws_ptr, ws_bytes, kNoSelfSkip) ||
            span_hits_protected(extra0, extra0_bytes, kNoSelfSkip) ||
            span_hits_protected(extra1, extra1_bytes, kNoSelfSkip)) {
            return false;
        }
        for (size_t i = 0u; i < mut_count; ++i) {
            if ((mut_active_mask != nullptr && mut_active_mask[i] == 0u) ||
                mut_ptrs[i] == nullptr) {
                continue;
            }
            const size_t self_skip = (is_self_mut_range && i < cnt) ? i : kNoSelfSkip;
            if (span_hits_protected(mut_ptrs[i], shard_bytes, self_skip)) {
                return false;
            }
        }
        return true;
    } else {
        size_t sorted_m = 0u;
        const bool use_sorted =
            (mut_count > 16u && span_scratch != nullptr && span_scratch_cap >= mut_count);
        if (use_sorted) {
            if (!build_sorted_mut_spans(
                    mut_ptrs, mut_count, shard_bytes, mut_active_mask, span_scratch, sorted_m)) {
                return false;
            }
        }
        auto check_active_span = [&](uintptr_t lo, uintptr_t hi, size_t skip_i) noexcept -> bool {
            if (lo >= hi) {
                return true;
            }
            const void* sp_ptr = reinterpret_cast<const void*>(lo);
            const size_t sp_len = static_cast<size_t>(hi - lo);
            if (addr_spans_overlap(sp_ptr, sp_len, ws_ptr, ws_bytes) ||
                addr_spans_overlap(sp_ptr, sp_len, extra0, extra0_bytes) ||
                addr_spans_overlap(sp_ptr, sp_len, extra1, extra1_bytes)) {
                return false;
            }
            if (use_sorted) {
                if (sorted_mut_spans_overlap_elem(span_scratch, sorted_m, lo, hi, skip_i)) {
                    return false;
                }
            } else {
                for (size_t i = 0u; i < mut_count; ++i) {
                    if (i == skip_i) continue;
                    if ((mut_active_mask == nullptr || mut_active_mask[i] != 0u) &&
                        mut_ptrs[i] != nullptr &&
                        addr_spans_overlap(sp_ptr, sp_len, mut_ptrs[i], shard_bytes)) {
                        return false;
                    }
                }
            }
            return true;
        };
        size_t elem_idx = 0u;
        for (auto&& elem : rng) {
            const size_t cur_idx = elem_idx++;
            const void* ep = static_cast<const void*>(std::addressof(elem));
            constexpr size_t eb = sizeof(Bare);
            const uintptr_t e_lo = reinterpret_cast<uintptr_t>(ep);
            if (e_lo > std::numeric_limits<uintptr_t>::max() - eb) {
                return false;
            }
            const size_t self_skip =
                (allow_inline_shard_slice && (kIsInlineArr || kIsOptInlineArr) &&
                 is_self_mut_range && cur_idx < mut_count)
                    ? cur_idx
                    : kNoSelfSkip;
            if constexpr (kIsInlineArr) {
                const size_t act_b =
                    (allow_inline_shard_slice && shard_bytes <= eb) ? shard_bytes : eb;
                if (!check_active_span(e_lo, e_lo + act_b, self_skip)) {
                    return false;
                }
            } else if constexpr (kIsOptInlineArr) {
                if (allow_inline_shard_slice && elem.has_value()) {
                    const auto& arr = *elem;
                    const uintptr_t arr_lo = reinterpret_cast<uintptr_t>(arr.data());
                    constexpr size_t arr_cap = sizeof(arr);
                    const size_t act_b = (shard_bytes <= arr_cap) ? shard_bytes : arr_cap;
                    if (!check_active_span(e_lo, arr_lo, kNoSelfSkip) ||
                        !check_active_span(arr_lo, arr_lo + act_b, self_skip) ||
                        !check_active_span(arr_lo + arr_cap, e_lo + eb, kNoSelfSkip)) {
                        return false;
                    }
                } else {
                    if (!check_active_span(e_lo, e_lo + eb, kNoSelfSkip)) {
                        return false;
                    }
                }
            } else {
                if (!check_active_span(e_lo, e_lo + eb, kNoSelfSkip)) {
                    return false;
                }
            }
        }
        return true;
    }
}

template <typename WideOutT>
inline Result verify_wide_bool_impl(const CheetahPlan* plan,
                                    size_t shard_bytes,
                                    const void* const* original_data,
                                    const void* const* recovery_data,
                                    WideOutT& out_valid,
                                    void* workspace,
                                    size_t workspace_bytes) noexcept {
    if (plan == nullptr) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const auto ov_bytes =
        std::as_writable_bytes(std::span<WideOutT, 1u>(std::addressof(out_valid), 1u));
    const uintptr_t ov_lo = reinterpret_cast<uintptr_t>(ov_bytes.data());
    if (ov_lo == 0u || ov_lo > std::numeric_limits<uintptr_t>::max() - sizeof(WideOutT)) {
        return CHEETAH_INVALID_ARGUMENT;
    }
    const size_t k = cheetah_plan_original_count(plan);
    const size_t r = cheetah_plan_recovery_count(plan);
    if (validate_shard_bytes(shard_bytes, cheetah_plan_granularity(plan)) ==
            CHEETAH_SUCCESS &&
        (k == 0u || original_data != nullptr) &&
        (r == 0u || recovery_data != nullptr) &&
        (workspace_bytes == 0u || workspace != nullptr)) {
        size_t req_ws = 0u;
        const Result sws = cheetah_plan_scratch_bytes(
            plan, shard_bytes, CHEETAH_OP_VERIFY, 0u, &req_ws);
        if (sws != CHEETAH_SUCCESS) {
            return sws;
        }
        if (workspace_bytes < req_ws) {
            return CHEETAH_WORKSPACE_TOO_SMALL;
        }
        for (size_t b = 0u; b < ov_bytes.size(); ++b) {
            uint8_t* const byte_probe =
                reinterpret_cast<uint8_t*>(std::addressof(ov_bytes[b]));
            const uint8_t saved = *byte_probe;
            const Result brc = cheetah_plan_verify(
                plan, shard_bytes, original_data, recovery_data, byte_probe, workspace, workspace_bytes);
            *byte_probe = saved;
            if (brc != CHEETAH_SUCCESS) {
                return brc;
            }
        }
    }
    uint8_t v = 0u;
    const Result rc = cheetah_plan_verify(
        plan, shard_bytes, original_data, recovery_data, &v, workspace, workspace_bytes);
    if (rc == CHEETAH_SUCCESS) {
        out_valid = static_cast<WideOutT>(v != 0u);
    }
    return rc;
}

template <typename B>
concept ReadableByteRange =
    std::ranges::contiguous_range<B> &&
    std::ranges::sized_range<B> &&
    (sizeof(std::ranges::range_value_t<B>) == 1u) &&
    !std::is_pointer_v<std::remove_cvref_t<B>>;

template <typename B>
concept WritableByteRange =
    ReadableByteRange<B> &&
    !std::is_const_v<std::remove_reference_t<std::ranges::range_reference_t<B>>>;

template <typename E>
concept MutableShardElem =
    std::same_as<std::remove_cvref_t<E>, std::nullptr_t> ||
    (std::is_pointer_v<std::remove_cvref_t<E>> &&
     !std::is_const_v<std::remove_pointer_t<std::remove_cvref_t<E>>>) ||
    WritableByteRange<E>;

template <typename R>
concept MutableShardRange =
    BorrowableShardRange<R> &&
    MutableShardElem<std::ranges::range_reference_t<R>>;

template <typename E>
inline bool extract_const_shard(const E& elem, size_t need_bytes, const void*& out_ptr, bool& is_null) noexcept {
    using U = std::remove_cvref_t<E>;
    if constexpr (std::is_same_v<U, std::nullptr_t>) {
        out_ptr = nullptr;
        is_null = true;
        return true;
    } else if constexpr (std::is_pointer_v<U>) {
        if (elem == nullptr) {
            out_ptr = nullptr;
            is_null = true;
            return true;
        }
        out_ptr = static_cast<const void*>(elem);
        is_null = false;
        return true;
    } else if constexpr (ReadableByteRange<E>) {
        if (std::ranges::size(elem) < need_bytes) return false;
        out_ptr = static_cast<const void*>(std::ranges::data(elem));
        is_null = false;
        return true;
    } else {
        if (!static_cast<bool>(elem)) {
            out_ptr = nullptr;
            is_null = true;
            return true;
        }
        return extract_const_shard(*elem, need_bytes, out_ptr, is_null);
    }
}

template <typename E>
inline bool extract_mut_shard(E&& elem, size_t need_bytes, void*& out_ptr, bool& is_null) noexcept {
    using U = std::remove_cvref_t<E>;
    if constexpr (std::is_same_v<U, std::nullptr_t>) {
        out_ptr = nullptr;
        is_null = true;
        return true;
    } else if constexpr (std::is_pointer_v<U>) {
        static_assert(!std::is_const_v<std::remove_pointer_t<U>>,
                      "Writable shard pointer must not be const");
        if (elem == nullptr) {
            out_ptr = nullptr;
            is_null = true;
            return true;
        }
        out_ptr = static_cast<void*>(elem);
        is_null = false;
        return true;
    } else if constexpr (WritableByteRange<E>) {
        if (std::ranges::size(elem) < need_bytes) return false;
        out_ptr = static_cast<void*>(std::ranges::data(elem));
        is_null = false;
        return true;
    } else {
        if (!static_cast<bool>(elem)) {
            out_ptr = nullptr;
            is_null = true;
            return true;
        }
        return extract_mut_shard(*elem, need_bytes, out_ptr, is_null);
    }
}



}  // namespace detail

// ============================================================================
// Immutable Lock-Free RAII Plan (cheetah::Plan / cheetah::Codec)
// ============================================================================

class Plan {
public:
    Plan() noexcept = default;

    Plan(uint32_t original_count,
         uint32_t recovery_count,
         const CheetahOptions& c_opts) {
        CheetahPlan* raw = nullptr;
        const Result rc = cheetah_plan_create(original_count, recovery_count, &c_opts, &raw);
        if (rc != CHEETAH_SUCCESS) {
            detail::throw_runtime_or_abort("cheetah::Plan create failed: ", rc);
        }
        plan_.reset(raw);
    }

    Plan(uint32_t original_count,
         uint32_t recovery_count,
         const Options& opts = {}) {
        const CheetahOptions c_opts = opts.to_c();
        CheetahPlan* raw = nullptr;
        const Result rc = cheetah_plan_create(original_count, recovery_count, &c_opts, &raw);
        if (rc != CHEETAH_SUCCESS) {
            detail::throw_runtime_or_abort("cheetah::Plan create failed: ", rc);
        }
        plan_.reset(raw);
    }

    static Result create(uint32_t original_count,
                         uint32_t recovery_count,
                         Plan& out_plan,
                         const Options& opts = {}) noexcept {
        out_plan.plan_.reset();
        const CheetahOptions c_opts = opts.to_c();
        CheetahPlan* raw = nullptr;
        const Result rc = cheetah_plan_create(original_count, recovery_count, &c_opts, &raw);
        if (rc != CHEETAH_SUCCESS) {
            return rc;
        }
        out_plan.plan_.reset(raw);
        return CHEETAH_SUCCESS;
    }

    Plan(const Plan&) = delete;
    Plan& operator=(const Plan&) = delete;
    Plan(Plan&&) noexcept = default;
    Plan& operator=(Plan&&) noexcept = default;
    ~Plan() noexcept = default;

    [[nodiscard]] explicit operator bool() const noexcept { return plan_ != nullptr; }
    [[nodiscard]] const CheetahPlan* handle() const noexcept { return plan_.get(); }

    [[nodiscard]] Engine engine() const noexcept { return cheetah_plan_engine(plan_.get()); }
    [[nodiscard]] CpuIsa isa() const noexcept { return cheetah_plan_isa(plan_.get()); }
    [[nodiscard]] const char* engine_detail() const noexcept { return cheetah_plan_engine_detail(plan_.get()); }
    [[nodiscard]] uint32_t original_count() const noexcept { return cheetah_plan_original_count(plan_.get()); }
    [[nodiscard]] uint32_t recovery_count() const noexcept { return cheetah_plan_recovery_count(plan_.get()); }
    [[nodiscard]] uint32_t total_count() const noexcept {
        return original_count() + recovery_count();
    }
    [[nodiscard]] uint32_t num_threads() const noexcept { return cheetah_plan_num_threads(plan_.get()); }
    [[nodiscard]] size_t granularity() const noexcept { return cheetah_plan_granularity(plan_.get()); }

    Result scratch_bytes(size_t shard_bytes,
                         uint32_t op_mask,
                         uint32_t max_updates,
                         size_t& out_bytes) const noexcept {
        return cheetah_plan_scratch_bytes(plan_.get(), shard_bytes, op_mask, max_updates, &out_bytes);
    }

    [[nodiscard]] size_t scratch_bytes(size_t shard_bytes,
                                       uint32_t op_mask = CHEETAH_OP_ALL,
                                       uint32_t max_updates = 0u) const {
        size_t out = 0u;
        const Result rc = cheetah_plan_scratch_bytes(plan_.get(), shard_bytes, op_mask, max_updates, &out);
        if (rc != CHEETAH_SUCCESS) {
            detail::throw_runtime_or_abort("cheetah::Plan::scratch_bytes failed: ", rc);
        }
        return out;
    }

    [[nodiscard]] Scratch make_scratch(size_t shard_bytes,
                                       uint32_t op_mask = CHEETAH_OP_ALL,
                                       uint32_t max_updates = 0u) const {
        return Scratch(*this, shard_bytes, op_mask, max_updates);
    }

    Result scrub_scratch_bytes(size_t shard_bytes,
                               size_t block_bytes,
                               uint32_t flags,
                               size_t& out_bytes) const noexcept {
        return cheetah_plan_scrub_scratch_bytes(plan_.get(), shard_bytes, block_bytes, flags, &out_bytes);
    }

    [[nodiscard]] size_t scrub_scratch_bytes(size_t shard_bytes,
                                             size_t block_bytes = CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES,
                                             uint32_t flags = 0u) const {
        size_t out = 0u;
        const Result rc = cheetah_plan_scrub_scratch_bytes(
            plan_.get(), shard_bytes, block_bytes, flags, &out);
        if (rc != CHEETAH_SUCCESS) {
            detail::throw_runtime_or_abort("cheetah::Plan::scrub_scratch_bytes failed: ", rc);
        }
        return out;
    }

    [[nodiscard]] Scratch make_scrub_scratch(size_t shard_bytes,
                                             size_t block_bytes = CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES,
                                             uint32_t flags = 0u) const {
        Scratch sc;
        const Result rc = sc.ensure_for_scrub(*this, shard_bytes, block_bytes, flags);
        if (rc != CHEETAH_SUCCESS) {
            if (rc == CHEETAH_OUT_OF_MEMORY) detail::throw_bad_alloc_or_abort();
            detail::throw_runtime_or_abort("cheetah::Plan::make_scrub_scratch failed: ", rc);
        }
        return sc;
    }

    // ---- Raw-pointer zero-overhead entry points (fixed C arrays excluded from decay!) ----

    template <typename OrigPtr, typename RecPtr>
        requires (detail::ExactPtrArg<OrigPtr, const void* const*> &&
                  detail::ExactPtrArg<RecPtr, void* const*>)
    Result encode(size_t shard_bytes,
                  OrigPtr&& original_data,
                  RecPtr&& recovery_data,
                  void* workspace = nullptr,
                  size_t workspace_bytes = 0u) const noexcept {
        return cheetah_plan_encode(plan_.get(), shard_bytes, original_data, recovery_data,
                                   workspace, workspace_bytes);
    }

    template <typename OrigPtr, typename RecPtr>
        requires (detail::ExactPtrArg<OrigPtr, const void* const*> &&
                  detail::ExactPtrArg<RecPtr, void* const*>)
    Result encode(size_t shard_bytes,
                  OrigPtr&& original_data,
                  RecPtr&& recovery_data,
                  Scratch& scratch) const noexcept {
        scratch.last_reported_errors_ = 0u;
        return cheetah_plan_encode(plan_.get(), shard_bytes, original_data, recovery_data,
                                   scratch.data(), scratch.size());
    }

    template <typename ShardsPtr, typename ErasedPtr>
        requires (detail::ExactPtrArg<ShardsPtr, void* const*> &&
                  detail::ExactPtrArg<ErasedPtr, const uint8_t*>)
    Result recover(size_t shard_bytes,
                   ShardsPtr&& shards,
                   ErasedPtr&& erased,
                   uint32_t recover_flags = CHEETAH_RECOVER_DATA_ONLY,
                   void* workspace = nullptr,
                   size_t workspace_bytes = 0u) const noexcept {
        return cheetah_plan_recover(plan_.get(), shard_bytes, shards, erased, recover_flags,
                                    workspace, workspace_bytes);
    }

    template <typename ShardsPtr, typename ErasedPtr>
        requires (detail::ExactPtrArg<ShardsPtr, void* const*> &&
                  detail::ExactPtrArg<ErasedPtr, const uint8_t*>)
    Result recover(size_t shard_bytes,
                   ShardsPtr&& shards,
                   ErasedPtr&& erased,
                   Scratch& scratch,
                   uint32_t recover_flags = CHEETAH_RECOVER_DATA_ONLY) const noexcept {
        scratch.last_reported_errors_ = 0u;
        return cheetah_plan_recover(plan_.get(), shard_bytes, shards, erased, recover_flags,
                                    scratch.data(), scratch.size());
    }

    template <typename OrigPtr, typename RecPtr>
        requires (detail::ExactPtrArg<OrigPtr, const void* const*> &&
                  detail::ExactPtrArg<RecPtr, const void* const*>)
    Result verify(size_t shard_bytes,
                  OrigPtr&& original_data,
                  RecPtr&& recovery_data,
                  bool& out_valid,
                  void* workspace = nullptr,
                  size_t workspace_bytes = 0u) const noexcept {
        if constexpr (sizeof(bool) == 1u) {
            return cheetah_plan_verify(plan_.get(), shard_bytes, original_data, recovery_data,
                                       reinterpret_cast<uint8_t*>(std::addressof(out_valid)),
                                       workspace, workspace_bytes);
        } else {
            return detail::verify_wide_bool_impl(plan_.get(), shard_bytes, original_data,
                                                 recovery_data, out_valid,
                                                 workspace, workspace_bytes);
        }
    }

    template <typename OrigPtr, typename RecPtr>
        requires (detail::ExactPtrArg<OrigPtr, const void* const*> &&
                  detail::ExactPtrArg<RecPtr, const void* const*>)
    Result verify(size_t shard_bytes,
                  OrigPtr&& original_data,
                  RecPtr&& recovery_data,
                  bool& out_valid,
                  Scratch& scratch) const noexcept {
        scratch.last_reported_errors_ = 0u;
        return verify(shard_bytes, original_data, recovery_data, out_valid,
                      scratch.data(), scratch.size());
    }

    template <typename ShardsPtr, typename ErasedPtr>
        requires (detail::ExactPtrArg<ShardsPtr, const void* const*> &&
                  detail::ExactPtrArg<ErasedPtr, const uint8_t*>)
    Result locate(size_t shard_bytes,
                  ShardsPtr&& shards,
                  ErasedPtr&& erased,
                  ErrorReport& out_report,
                  void* workspace,
                  size_t workspace_bytes) const noexcept {
        return cheetah_plan_locate(plan_.get(), shard_bytes, shards, erased, &out_report,
                                   workspace, workspace_bytes);
    }

    template <typename ShardsPtr, typename ErasedPtr>
        requires (detail::ExactPtrArg<ShardsPtr, const void* const*> &&
                  detail::ExactPtrArg<ErasedPtr, const uint8_t*>)
    Result locate(size_t shard_bytes,
                  ShardsPtr&& shards,
                  ErasedPtr&& erased,
                  ErrorReport& out_report,
                  Scratch& scratch) const noexcept {
        scratch.last_reported_errors_ = 0u;
        return cheetah_plan_locate(plan_.get(), shard_bytes, shards, erased, &out_report,
                                   scratch.data(), scratch.size());
    }

    template <typename ShardsPtr, typename ErasedPtr>
        requires (detail::ExactPtrArg<ShardsPtr, void* const*> &&
                  detail::ExactPtrArg<ErasedPtr, const uint8_t*>)
    Result correct(size_t shard_bytes,
                   ShardsPtr&& shards,
                   ErasedPtr&& erased,
                   uint32_t correct_flags,
                   ErrorReport* out_report,
                   void* workspace,
                   size_t workspace_bytes) const noexcept {
        return cheetah_plan_correct(plan_.get(), shard_bytes, shards, erased, correct_flags,
                                    out_report, workspace, workspace_bytes);
    }

    template <typename ShardsPtr, typename ErasedPtr>
        requires (detail::ExactPtrArg<ShardsPtr, void* const*> &&
                  detail::ExactPtrArg<ErasedPtr, const uint8_t*>)
    Result correct(size_t shard_bytes,
                   ShardsPtr&& shards,
                   ErasedPtr&& erased,
                   uint32_t correct_flags,
                   ErrorReport* out_report,
                   Scratch& scratch) const noexcept {
        scratch.last_reported_errors_ = 0u;
        return cheetah_plan_correct(plan_.get(), shard_bytes, shards, erased, correct_flags,
                                    out_report, scratch.data(), scratch.size());
    }

    template <typename UpdPtr, typename RecPtr>
        requires (detail::ExactPtrArg<UpdPtr, const ParityUpdate*> &&
                  detail::ExactPtrArg<RecPtr, void* const*>)
    Result update_parity(size_t shard_bytes,
                         UpdPtr&& updates,
                         uint32_t num_updates,
                         RecPtr&& recovery_data,
                         void* workspace = nullptr,
                         size_t workspace_bytes = 0u) const noexcept {
        return cheetah_plan_update_parity(plan_.get(), shard_bytes, updates, num_updates,
                                          recovery_data, workspace, workspace_bytes);
    }

    template <typename UpdPtr, typename RecPtr>
        requires (detail::ExactPtrArg<UpdPtr, const ParityUpdate*> &&
                  detail::ExactPtrArg<RecPtr, void* const*>)
    Result update_parity(size_t shard_bytes,
                         UpdPtr&& updates,
                         uint32_t num_updates,
                         RecPtr&& recovery_data,
                         Scratch& scratch) const noexcept {
        scratch.last_reported_errors_ = 0u;
        return cheetah_plan_update_parity(plan_.get(), shard_bytes, updates, num_updates,
                                          recovery_data, scratch.data(), scratch.size());
    }

    template <typename RecPtr>
        requires detail::ExactPtrArg<RecPtr, void* const*>
    Result update_parity(size_t shard_bytes,
                         uint32_t original_index,
                         const void* old_data,
                         const void* new_data,
                         RecPtr&& recovery_data,
                         void* workspace = nullptr,
                         size_t workspace_bytes = 0u) const noexcept {
        if (!old_data || !new_data) return CHEETAH_INVALID_ARGUMENT;
        const ParityUpdate u = make_replace_update(original_index, old_data, new_data);
        return cheetah_plan_update_parity(plan_.get(), shard_bytes, &u, 1u,
                                          recovery_data, workspace, workspace_bytes);
    }

    template <typename RecPtr>
        requires detail::ExactPtrArg<RecPtr, void* const*>
    Result update_parity_delta(size_t shard_bytes,
                               uint32_t original_index,
                               const void* delta,
                               RecPtr&& recovery_data,
                               void* workspace = nullptr,
                               size_t workspace_bytes = 0u) const noexcept {
        if (!delta) return CHEETAH_INVALID_ARGUMENT;
        const ParityUpdate u = make_delta_update(original_index, delta);
        return cheetah_plan_update_parity(plan_.get(), shard_bytes, &u, 1u,
                                          recovery_data, workspace, workspace_bytes);
    }

    template <typename ShardsPtr>
        requires detail::ExactPtrArg<ShardsPtr, const void* const*>
    Result witness_generate(uint64_t stripe_id,
                            size_t shard_bytes,
                            size_t block_bytes,
                            ShardsPtr&& shards,
                            Witness128* out_tags,
                            void* workspace = nullptr,
                            size_t workspace_bytes = 0u) const noexcept {
        return cheetah_plan_witness_generate(plan_.get(), stripe_id, shard_bytes, block_bytes,
                                             shards, out_tags, workspace, workspace_bytes);
    }

    template <typename ShardsPtr>
        requires detail::ExactPtrArg<ShardsPtr, void* const*>
    Result scrub_extents(uint64_t stripe_id,
                         size_t shard_bytes,
                         size_t block_bytes,
                         ShardsPtr&& shards,
                         Witness128* tags_inout,
                         uint32_t flags,
                         ScrubReport* out_report,
                         void* workspace,
                         size_t workspace_bytes) const noexcept {
        return cheetah_plan_scrub_extents(plan_.get(), stripe_id, shard_bytes, block_bytes,
                                          shards, tags_inout, flags, out_report,
                                          workspace, workspace_bytes);
    }

    // ---- Typed range overloads (strictly zero hot-path allocations!) ----

    template <detail::BorrowableConstShardRange OrigRange, detail::BorrowableShardRange RecRange>
    Result encode(size_t shard_bytes,
                  const OrigRange& originals,
                  RecRange&& recovery,
                  Scratch& scratch) const {
        scratch.last_reported_errors_ = 0u;
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        if (const Result src = detail::validate_shard_bytes(shard_bytes, granularity());
            src != CHEETAH_SUCCESS) {
            return src;
        }
        const size_t k = original_count();
        const size_t r = recovery_count();
        if (std::ranges::size(originals) != k || std::ranges::size(recovery) != r) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_const_.capacity() < k || scratch.stage_mut_.capacity() < r) {
            return CHEETAH_WORKSPACE_TOO_SMALL;
        }
        size_t idx = 0u;
        for (const auto& s : originals) {
            const void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_const_shard(s, shard_bytes, p, is_null) || is_null) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_const_[idx++] = p;
        }
        idx = 0u;
        for (auto&& s : recovery) {
            void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_mut_shard(s, shard_bytes, p, is_null) || is_null) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_mut_[idx++] = p;
        }
        if (!detail::validate_range_descriptors(
                originals, scratch.data(), scratch.size(),
                scratch.stage_mut_.data(), r, shard_bytes, nullptr,
                nullptr, 0u, nullptr, 0u,
                scratch.stage_spans_.data(), scratch.stage_spans_.capacity(), false) ||
            !detail::validate_range_descriptors(
                recovery, scratch.data(), scratch.size(),
                scratch.stage_mut_.data(), r, shard_bytes, nullptr,
                nullptr, 0u, nullptr, 0u,
                scratch.stage_spans_.data(), scratch.stage_spans_.capacity(), true)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return cheetah_plan_encode(plan_.get(), shard_bytes,
                                   k > 0u ? scratch.stage_const_.data() : nullptr,
                                   r > 0u ? scratch.stage_mut_.data() : nullptr,
                                   scratch.data(), scratch.size());
    }

    template <detail::BorrowableShardRange ShardRange, detail::BorrowableErasedRange ErasedRange>
    Result recover(size_t shard_bytes,
                   ShardRange&& shards,
                   const ErasedRange& erased,
                   Scratch& scratch,
                   uint32_t recover_flags = CHEETAH_RECOVER_DATA_ONLY) const {
        scratch.last_reported_errors_ = 0u;
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        if ((recover_flags & ~uint32_t{CHEETAH_RECOVER_ALL | CHEETAH_FLAG_PREVALIDATED}) != 0u) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (const Result src = detail::validate_shard_bytes(shard_bytes, granularity());
            src != CHEETAH_SUCCESS) {
            return src;
        }
        const size_t k = original_count();
        const size_t r = recovery_count();
        const size_t n = k + r;
        if (std::ranges::size(shards) != n || std::ranges::size(erased) != n) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_mut_.capacity() < n || scratch.stage_erased_.capacity() < n) {
            return CHEETAH_WORKSPACE_TOO_SMALL;
        }
        size_t idx = 0u;
        for (const auto& e : erased) {
            scratch.stage_erased_[idx++] = static_cast<bool>(e) ? uint8_t{1u} : uint8_t{0u};
        }
        const bool rec_all = (recover_flags & CHEETAH_RECOVER_ALL) != 0u;
        idx = 0u;
        for (auto&& s : shards) {
            const bool is_er = (scratch.stage_erased_[idx] != 0u);
            const bool ignored_parity = is_er && (idx >= k) && !rec_all;
            void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_mut_shard(s, shard_bytes, p, is_null)) {
                if (!ignored_parity) return CHEETAH_INVALID_ARGUMENT;
                p = nullptr;
            } else if (is_null && !ignored_parity) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_mut_[idx++] = p;
        }
        const size_t w_lim = rec_all ? n : k;
        if (!detail::validate_range_descriptors(
                shards, scratch.data(), scratch.size(),
                scratch.stage_mut_.data(), w_lim, shard_bytes,
                scratch.stage_erased_.data(), nullptr, 0u, nullptr, 0u,
                scratch.stage_spans_.data(), scratch.stage_spans_.capacity(), true) ||
            !detail::validate_range_descriptors(
                erased, scratch.data(), scratch.size(),
                scratch.stage_mut_.data(), w_lim, shard_bytes,
                scratch.stage_erased_.data(), nullptr, 0u, nullptr, 0u,
                scratch.stage_spans_.data(), scratch.stage_spans_.capacity(),
                /*is_self_mut_range=*/false, /*allow_inline_shard_slice=*/false)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return cheetah_plan_recover(plan_.get(), shard_bytes,
                                    scratch.stage_mut_.data(),
                                    scratch.stage_erased_.data(),
                                    recover_flags,
                                    scratch.data(), scratch.size());
    }

    template <detail::BorrowableConstShardRange OrigRange, detail::BorrowableConstShardRange RecRange>
    Result verify(size_t shard_bytes,
                  const OrigRange& originals,
                  const RecRange& recovery,
                  bool& out_valid,
                  Scratch& scratch) const {
        scratch.last_reported_errors_ = 0u;
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        if (const Result src = detail::validate_shard_bytes(shard_bytes, granularity());
            src != CHEETAH_SUCCESS) {
            return src;
        }
        const size_t k = original_count();
        const size_t r = recovery_count();
        if (r == 0u) {
            return CHEETAH_UNSUPPORTED;
        }
        if (std::ranges::size(originals) != k || std::ranges::size(recovery) != r) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_const_.capacity() < (k + r)) {
            return CHEETAH_WORKSPACE_TOO_SMALL;
        }
        size_t idx = 0u;
        for (const auto& s : originals) {
            const void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_const_shard(s, shard_bytes, p, is_null) || is_null) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_const_[idx++] = p;
        }
        for (const auto& s : recovery) {
            const void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_const_shard(s, shard_bytes, p, is_null) || is_null) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_const_[idx++] = p;
        }
        if (!detail::validate_range_descriptors(
                originals, scratch.data(), scratch.size(), nullptr, 0u, shard_bytes, nullptr,
                &out_valid, sizeof(out_valid)) ||
            !detail::validate_range_descriptors(
                recovery, scratch.data(), scratch.size(), nullptr, 0u, shard_bytes, nullptr,
                &out_valid, sizeof(out_valid))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return verify(shard_bytes,
                      k > 0u ? scratch.stage_const_.data() : nullptr,
                      r > 0u ? (scratch.stage_const_.data() + k) : nullptr,
                      out_valid, scratch.data(), scratch.size());
    }

    template <detail::BorrowableConstShardRange ShardRange>
    Result locate(size_t shard_bytes,
                  const ShardRange& shards,
                  std::span<const uint8_t> erased,
                  Scratch& scratch,
                  ErrorReport* out_report = nullptr) const {
        scratch.last_reported_errors_ = 0u;
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        if (const Result src = detail::validate_shard_bytes(shard_bytes, granularity());
            src != CHEETAH_SUCCESS) {
            return src;
        }
        const size_t n = total_count();
        const size_t r = recovery_count();
        if (std::ranges::size(shards) != n || (!erased.empty() && erased.size() != n)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_const_.capacity() < n || scratch.error_indices_.capacity() < r) {
            return CHEETAH_WORKSPACE_TOO_SMALL;
        }
        size_t idx = 0u;
        for (const auto& s : shards) {
            const bool is_er = (!erased.empty() && erased[idx] != 0u);
            const void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_const_shard(s, shard_bytes, p, is_null)) {
                if (!is_er) return CHEETAH_INVALID_ARGUMENT;
                p = nullptr;
            } else if (is_null && !is_er) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_const_[idx++] = p;
        }
        const void* rep_hdr = out_report;
        const size_t rep_hdr_b = out_report ? sizeof(ErrorReport) : 0u;
        const void* rep_idx =
            (out_report && out_report->max_locations > 0u) ? out_report->error_indices : nullptr;
        const size_t rep_idx_b =
            (rep_idx != nullptr) ? (static_cast<size_t>(out_report->max_locations) * sizeof(uint32_t)) : 0u;
        if (!detail::validate_range_descriptors(
                shards, scratch.data(), scratch.size(), nullptr, 0u, shard_bytes, nullptr,
                rep_hdr, rep_hdr_b, rep_idx, rep_idx_b)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        ErrorReport local_rep = make_error_report(
            r > 0u ? scratch.error_indices_.data() : nullptr,
            static_cast<uint32_t>(r));
        ErrorReport& rep = out_report ? *out_report : local_rep;
        const Result rc = cheetah_plan_locate(plan_.get(), shard_bytes,
                                              scratch.stage_const_.data(),
                                              erased.empty() ? nullptr : erased.data(),
                                              &rep, scratch.data(), scratch.size());
        if (rc == CHEETAH_SUCCESS && !out_report) {
            scratch.last_reported_errors_ = std::min<size_t>(rep.num_errors, r);
        }
        return rc;
    }

    template <detail::BorrowableShardRange ShardRange>
    Result correct(size_t shard_bytes,
                   ShardRange&& shards,
                   std::span<const uint8_t> erased,
                   uint32_t correct_flags,
                   Scratch& scratch,
                   ErrorReport* out_report = nullptr) const {
        scratch.last_reported_errors_ = 0u;
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        if (const Result src = detail::validate_shard_bytes(shard_bytes, granularity());
            src != CHEETAH_SUCCESS) {
            return src;
        }
        constexpr uint32_t kAllowedCorrectFlags =
            CHEETAH_CORRECT_ALL | CHEETAH_CORRECT_COLLABORATIVE_IRS | CHEETAH_FLAG_PREVALIDATED;
        if ((correct_flags & ~kAllowedCorrectFlags) != 0u) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        const size_t k = original_count();
        const size_t r = recovery_count();
        const size_t n = k + r;
        if (std::ranges::size(shards) != n || (!erased.empty() && erased.size() != n)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_mut_.capacity() < n || scratch.error_indices_.capacity() < r) {
            return CHEETAH_WORKSPACE_TOO_SMALL;
        }
        const bool corr_all = (correct_flags & CHEETAH_CORRECT_ALL) != 0u;
        size_t idx = 0u;
        for (auto&& s : shards) {
            const bool is_er = (!erased.empty() && erased[idx] != 0u);
            const bool ignored_parity = is_er && (idx >= k) && !corr_all;
            void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_mut_shard(s, shard_bytes, p, is_null)) {
                if (!ignored_parity) return CHEETAH_INVALID_ARGUMENT;
                p = nullptr;
            } else if (is_null && !ignored_parity) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_mut_[idx++] = p;
        }
        const size_t w_lim = corr_all ? n : k;
        const void* rep_hdr = out_report;
        const size_t rep_hdr_b = out_report ? sizeof(ErrorReport) : 0u;
        const void* rep_idx =
            (out_report && out_report->max_locations > 0u) ? out_report->error_indices : nullptr;
        const size_t rep_idx_b =
            (rep_idx != nullptr) ? (static_cast<size_t>(out_report->max_locations) * sizeof(uint32_t)) : 0u;
        if (!detail::validate_range_descriptors(
                shards, scratch.data(), scratch.size(),
                scratch.stage_mut_.data(), w_lim, shard_bytes, nullptr,
                rep_hdr, rep_hdr_b, rep_idx, rep_idx_b,
                scratch.stage_spans_.data(), scratch.stage_spans_.capacity(), true)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        ErrorReport local_rep = make_error_report(
            r > 0u ? scratch.error_indices_.data() : nullptr,
            static_cast<uint32_t>(r));
        ErrorReport* rep_ptr = out_report ? out_report : &local_rep;
        const Result rc = cheetah_plan_correct(plan_.get(), shard_bytes,
                                               scratch.stage_mut_.data(),
                                               erased.empty() ? nullptr : erased.data(),
                                               correct_flags, rep_ptr,
                                               scratch.data(), scratch.size());
        if (rc == CHEETAH_SUCCESS && !out_report) {
            scratch.last_reported_errors_ = std::min<size_t>(local_rep.num_errors, r);
        }
        return rc;
    }

    template <detail::BorrowableShardRange RecRange>
    Result update_parity(size_t shard_bytes,
                         std::span<const ParityUpdate> updates,
                         RecRange&& recovery,
                         Scratch& scratch) const {
        scratch.last_reported_errors_ = 0u;
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        if (const Result src = detail::validate_shard_bytes(shard_bytes, granularity());
            src != CHEETAH_SUCCESS) {
            return src;
        }
        const size_t r = recovery_count();
        if (updates.size() > std::numeric_limits<uint32_t>::max() ||
            std::ranges::size(recovery) != r) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_mut_.capacity() < r) {
            return CHEETAH_WORKSPACE_TOO_SMALL;
        }
        size_t idx = 0u;
        for (auto&& s : recovery) {
            void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_mut_shard(s, shard_bytes, p, is_null) || is_null) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_mut_[idx++] = p;
        }
        if (!detail::validate_range_descriptors(
                recovery, scratch.data(), scratch.size(),
                scratch.stage_mut_.data(), r, shard_bytes, nullptr,
                nullptr, 0u, nullptr, 0u,
                scratch.stage_spans_.data(), scratch.stage_spans_.capacity(), true)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return cheetah_plan_update_parity(plan_.get(), shard_bytes,
                                          updates.empty() ? nullptr : updates.data(),
                                          static_cast<uint32_t>(updates.size()),
                                          r > 0u ? scratch.stage_mut_.data() : nullptr,
                                          scratch.data(), scratch.size());
    }

    template <detail::BorrowableConstShardRange ShardRange>
    Result witness_generate(uint64_t stripe_id,
                            size_t shard_bytes,
                            size_t block_bytes,
                            const ShardRange& shards,
                            std::span<Witness128> out_tags,
                            Scratch& scratch) const {
        scratch.last_reported_errors_ = 0u;
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t n = total_count();
        if (std::ranges::size(shards) != n) return CHEETAH_INVALID_COUNTS;
        if (recovery_count() == 0u) return CHEETAH_UNSUPPORTED;
        const size_t gran = granularity();
        if (const Result src = detail::validate_shard_bytes(shard_bytes, gran);
            src != CHEETAH_SUCCESS) {
            return src;
        }
        const size_t eff_blk = (block_bytes == 0u) ? CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES : block_bytes;
        if (eff_blk < CHEETAH_SCRUB_MIN_BLOCK_BYTES ||
            eff_blk > CHEETAH_SCRUB_MAX_BLOCK_BYTES ||
            (eff_blk & (eff_blk - 1u)) != 0u ||
            (gran > 1u && (eff_blk % gran) != 0u) ||
            eff_blk > shard_bytes ||
            (shard_bytes % eff_blk) != 0u) {
            return CHEETAH_INVALID_SIZE;
        }
        const size_t num_blocks = shard_bytes / eff_blk;
        if (n > 0u && num_blocks > (std::numeric_limits<size_t>::max() / n)) {
            return CHEETAH_INVALID_SIZE;
        }
        const size_t need_tags = n * num_blocks;
        if (out_tags.size() < need_tags) return CHEETAH_INVALID_SIZE;
        if (scratch.stage_const_.capacity() < n) return CHEETAH_WORKSPACE_TOO_SMALL;
        size_t idx = 0u;
        for (const auto& s : shards) {
            const void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_const_shard(s, shard_bytes, p, is_null) || is_null) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_const_[idx++] = p;
        }
        if (!detail::validate_range_descriptors(
                shards, nullptr, 0u, nullptr, 0u, shard_bytes, nullptr,
                out_tags.data(), need_tags * sizeof(Witness128))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return cheetah_plan_witness_generate(plan_.get(), stripe_id, shard_bytes, block_bytes,
                                             scratch.stage_const_.data(), out_tags.data(),
                                             nullptr, 0u);
    }

    template <detail::MutableShardRange ShardRange>
    Result scrub_extents(uint64_t stripe_id,
                         size_t shard_bytes,
                         size_t block_bytes,
                         ShardRange&& shards,
                         std::span<Witness128> tags_inout,
                         Scratch& scratch,
                         uint32_t flags = 0u,
                         ScrubReport* out_report = nullptr) const {
        scratch.last_reported_errors_ = 0u;
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        constexpr uint32_t kAllowedScrubFlags =
            CHEETAH_SCRUB_VERIFY_ONLY | CHEETAH_SCRUB_DATA_ONLY |
            CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION;
        if ((flags & ~kAllowedScrubFlags) != 0u) return CHEETAH_INVALID_ARGUMENT;
        const size_t k = original_count();
        const size_t n = total_count();
        if (std::ranges::size(shards) != n) return CHEETAH_INVALID_COUNTS;
        if (recovery_count() == 0u) return CHEETAH_UNSUPPORTED;
        const size_t gran = granularity();
        if (const Result src = detail::validate_shard_bytes(shard_bytes, gran);
            src != CHEETAH_SUCCESS) {
            return src;
        }
        const size_t eff_blk = (block_bytes == 0u) ? CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES : block_bytes;
        if (eff_blk < CHEETAH_SCRUB_MIN_BLOCK_BYTES ||
            eff_blk > CHEETAH_SCRUB_MAX_BLOCK_BYTES ||
            (eff_blk & (eff_blk - 1u)) != 0u ||
            (gran > 1u && (eff_blk % gran) != 0u) ||
            eff_blk > shard_bytes ||
            (shard_bytes % eff_blk) != 0u) {
            return CHEETAH_INVALID_SIZE;
        }
        const size_t num_blocks = shard_bytes / eff_blk;
        size_t need_tags = 0u;
        if (!tags_inout.empty()) {
            if (n > 0u && num_blocks > (std::numeric_limits<size_t>::max() / n)) {
                return CHEETAH_INVALID_SIZE;
            }
            need_tags = n * num_blocks;
            if (tags_inout.size() < need_tags) return CHEETAH_INVALID_SIZE;
        }
        if (scratch.stage_mut_.capacity() < n || scratch.stage_spans_.capacity() < n) {
            return CHEETAH_WORKSPACE_TOO_SMALL;
        }
        size_t idx = 0u;
        for (auto&& s : shards) {
            void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_mut_shard(s, shard_bytes, p, is_null) || is_null) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_mut_[idx++] = p;
        }
        const bool verify_only = (flags & CHEETAH_SCRUB_VERIFY_ONLY) != 0u;
        const size_t mut_lim = verify_only ? 0u : (((flags & CHEETAH_SCRUB_DATA_ONLY) != 0u) ? k : n);
        Witness128* tags_ptr = tags_inout.empty() ? nullptr : tags_inout.data();
        const void* tags_mut_extra = (!verify_only && tags_ptr != nullptr) ? tags_ptr : nullptr;
        const size_t tags_mut_bytes = (tags_mut_extra != nullptr) ? (need_tags * sizeof(Witness128)) : 0u;
        if (!detail::validate_range_descriptors(
                shards, scratch.data(), scratch.size(),
                mut_lim > 0u ? scratch.stage_mut_.data() : nullptr, mut_lim, shard_bytes, nullptr,
                tags_mut_extra, tags_mut_bytes,
                out_report, out_report ? sizeof(ScrubReport) : 0u,
                scratch.stage_spans_.data(), scratch.stage_spans_.capacity(),
                /*is_self_mut_range=*/(mut_lim > 0u))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return cheetah_plan_scrub_extents(plan_.get(), stripe_id, shard_bytes, block_bytes,
                                          scratch.stage_mut_.data(), tags_ptr, flags, out_report,
                                          scratch.data(), scratch.size());
    }

    template <detail::BorrowableConstShardRange ShardRange>
        requires (!detail::MutableShardRange<ShardRange>)
    Result scrub_extents(uint64_t stripe_id,
                         size_t shard_bytes,
                         size_t block_bytes,
                         const ShardRange& shards,
                         std::span<const Witness128> tags_in,
                         Scratch& scratch,
                         uint32_t flags,
                         ScrubReport* out_report = nullptr) const {
        scratch.last_reported_errors_ = 0u;
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        constexpr uint32_t kAllowedScrubFlags =
            CHEETAH_SCRUB_VERIFY_ONLY | CHEETAH_SCRUB_DATA_ONLY |
            CHEETAH_SCRUB_ALLOW_UNVERIFIED_R_PROMOTION;
        if ((flags & ~kAllowedScrubFlags) != 0u ||
            (flags & CHEETAH_SCRUB_VERIFY_ONLY) == 0u) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        const size_t n = total_count();
        if (std::ranges::size(shards) != n) return CHEETAH_INVALID_COUNTS;
        if (recovery_count() == 0u) return CHEETAH_UNSUPPORTED;
        const size_t gran = granularity();
        if (const Result src = detail::validate_shard_bytes(shard_bytes, gran);
            src != CHEETAH_SUCCESS) {
            return src;
        }
        const size_t eff_blk = (block_bytes == 0u) ? CHEETAH_SCRUB_DEFAULT_BLOCK_BYTES : block_bytes;
        if (eff_blk < CHEETAH_SCRUB_MIN_BLOCK_BYTES ||
            eff_blk > CHEETAH_SCRUB_MAX_BLOCK_BYTES ||
            (eff_blk & (eff_blk - 1u)) != 0u ||
            (gran > 1u && (eff_blk % gran) != 0u) ||
            eff_blk > shard_bytes ||
            (shard_bytes % eff_blk) != 0u) {
            return CHEETAH_INVALID_SIZE;
        }
        const size_t num_blocks = shard_bytes / eff_blk;
        if (!tags_in.empty()) {
            if (n > 0u && num_blocks > (std::numeric_limits<size_t>::max() / n)) {
                return CHEETAH_INVALID_SIZE;
            }
            if (tags_in.size() < n * num_blocks) return CHEETAH_INVALID_SIZE;
        }
        if (scratch.stage_mut_.capacity() < n) return CHEETAH_WORKSPACE_TOO_SMALL;
        size_t idx = 0u;
        for (const auto& s : shards) {
            const void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_const_shard(s, shard_bytes, p, is_null) || is_null) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_mut_[idx++] = const_cast<void*>(p);
        }
        if (!detail::validate_range_descriptors(
                shards, scratch.data(), scratch.size(), nullptr, 0u, shard_bytes, nullptr,
                out_report, out_report ? sizeof(ScrubReport) : 0u)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        Witness128* tags_ptr = tags_in.empty() ? nullptr : const_cast<Witness128*>(tags_in.data());
        return cheetah_plan_scrub_extents(plan_.get(), stripe_id, shard_bytes, block_bytes,
                                          scratch.stage_mut_.data(), tags_ptr, flags, out_report,
                                          scratch.data(), scratch.size());
    }

private:
    struct PlanDeleter {
        void operator()(CheetahPlan* p) const noexcept { cheetah_plan_destroy(p); }
    };
    std::unique_ptr<CheetahPlan, PlanDeleter> plan_;
};

using Codec = Plan;
using Workspace = Scratch;

namespace detail {
template <typename SpanEntry>
inline bool presize_scratch_vectors(const Plan& plan,
                                    uint32_t op_mask,
                                    StageArray<const void*, 64u>& stage_const,
                                    StageArray<void*, 64u>& stage_mut,
                                    StageArray<uint8_t, 64u>& stage_erased,
                                    StageArray<uint32_t, 64u>& error_indices,
                                    StageArray<SpanEntry, 64u>& stage_spans) noexcept {
    const size_t k = plan.original_count();
    const size_t r = plan.recovery_count();
    const size_t n = k + r;
    if (!stage_const.try_ensure(n)) return false;
    if ((op_mask & (CHEETAH_OP_RECOVER | CHEETAH_OP_CORRECT)) != 0u) {
        if (!stage_mut.try_ensure(n)) return false;
        if (!stage_spans.try_ensure(n)) return false;
    } else if ((op_mask & (CHEETAH_OP_ENCODE | CHEETAH_OP_UPDATE)) != 0u) {
        if (!stage_mut.try_ensure(r)) return false;
        if (!stage_spans.try_ensure(r)) return false;
    }
    if ((op_mask & CHEETAH_OP_RECOVER) != 0u) {
        if (!stage_erased.try_ensure(n)) return false;
    }
    if ((op_mask & (CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT)) != 0u) {
        if (!error_indices.try_ensure(r)) return false;
    }
    return true;
}
}  // namespace detail

inline Scratch::Scratch(const Plan& plan,
                        size_t shard_bytes,
                        uint32_t op_mask,
                        uint32_t max_updates) {
    const size_t req = plan.scratch_bytes(shard_bytes, op_mask, max_updates);
    workspace_.allocate(req);
    if (!detail::presize_scratch_vectors(
            plan, op_mask, stage_const_, stage_mut_, stage_erased_, error_indices_, stage_spans_)) {
        detail::throw_bad_alloc_or_abort();
    }
}

inline Result Scratch::ensure_for(const Plan& plan,
                                  size_t shard_bytes,
                                  uint32_t op_mask,
                                  uint32_t max_updates) noexcept {
    size_t req = 0u;
    const Result rc = plan.scratch_bytes(shard_bytes, op_mask, max_updates, req);
    if (rc != CHEETAH_SUCCESS) {
        return rc;
    }
    if (!workspace_.try_ensure(req)) {
        return CHEETAH_OUT_OF_MEMORY;
    }
    if (!detail::presize_scratch_vectors(
            plan, op_mask, stage_const_, stage_mut_, stage_erased_, error_indices_, stage_spans_)) {
        return CHEETAH_OUT_OF_MEMORY;
    }
    return CHEETAH_SUCCESS;
}

inline Result Scratch::ensure_for_scrub(const Plan& plan,
                                        size_t shard_bytes,
                                        size_t block_bytes,
                                        uint32_t flags) noexcept {
    size_t req = 0u;
    const Result rc = plan.scrub_scratch_bytes(shard_bytes, block_bytes, flags, req);
    if (rc != CHEETAH_SUCCESS) {
        return rc;
    }
    if (!workspace_.try_ensure(req)) {
        return CHEETAH_OUT_OF_MEMORY;
    }
    const size_t n = plan.total_count();
    if (!stage_const_.try_ensure(n) || !stage_mut_.try_ensure(n) || !stage_spans_.try_ensure(n)) {
        return CHEETAH_OUT_OF_MEMORY;
    }
    return CHEETAH_SUCCESS;
}

}  // inline namespace v2_exc / v2_noexc
}  // namespace cheetah

#endif /* CHEETAH_RS_HPP */
