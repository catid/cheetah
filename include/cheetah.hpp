/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
    BSD-3-Clause License — see License.md.

    Modern C++20 Zero-Allocation RAII Wrapper for Cheetah-RS (CHEETAH_2.0)
*/

#ifndef CHEETAH_RS_HPP
#define CHEETAH_RS_HPP

#include "cheetah.h"

#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
#define CHEETAH_HPP_HAS_EXCEPTIONS 1
#else
#define CHEETAH_HPP_HAS_EXCEPTIONS 0
#endif

namespace cheetah {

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
}  // namespace detail

using Result = CheetahResult;
using Engine = CheetahEngine;
using CpuIsa = CheetahCpuIsa;
using NtPolicy = CheetahNtPolicy;
using ErrorReport = CheetahErrorReport;
using ParityUpdate = CheetahParityUpdate;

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

[[nodiscard]] inline ParityUpdate make_replace_update(uint32_t original_index,
                                                      const void* old_data,
                                                      const void* new_data) noexcept {
    ParityUpdate u{};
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

    void ensure_workspace(size_t min_bytes) {
        workspace_.ensure(min_bytes);
    }

    Result ensure_for(const Plan& plan,
                      size_t shard_bytes,
                      uint32_t op_mask = CHEETAH_OP_ALL,
                      uint32_t max_updates = 0u) noexcept;

    [[nodiscard]] uint8_t* data() noexcept { return workspace_.data(); }
    [[nodiscard]] const uint8_t* data() const noexcept { return workspace_.data(); }
    [[nodiscard]] size_t size() const noexcept { return workspace_.size(); }
    [[nodiscard]] AlignedBuffer& buffer() noexcept { return workspace_; }
    [[nodiscard]] const AlignedBuffer& buffer() const noexcept { return workspace_; }

    // Borrowed slice of the most recent zero-alloc locate() / correct() error indices.
    [[nodiscard]] std::span<const uint32_t> error_indices() const noexcept {
        return {error_indices_.data(), last_reported_errors_};
    }

private:
    friend class Plan;
    AlignedBuffer workspace_;
    std::vector<const void*> stage_const_;
    std::vector<void*> stage_mut_;
    std::vector<uint8_t> stage_erased_;
    std::vector<uint32_t> error_indices_;
    size_t last_reported_errors_ = 0u;
};

namespace detail {

template <typename T>
concept RawPtrLike =
    (std::is_pointer_v<std::remove_cvref_t<T>> && !std::is_array_v<std::remove_reference_t<T>>) ||
    std::is_same_v<std::remove_cvref_t<T>, std::nullptr_t>;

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
        // Reject empty or under-sized destination ranges cleanly!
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

    // ---- Raw-pointer zero-overhead entry points ----

    Result encode(size_t shard_bytes,
                  const void* const* original_data,
                  void* const* recovery_data,
                  void* workspace = nullptr,
                  size_t workspace_bytes = 0u) const noexcept {
        return cheetah_plan_encode(plan_.get(), shard_bytes, original_data, recovery_data,
                                   workspace, workspace_bytes);
    }

    Result encode(size_t shard_bytes,
                  const void* const* original_data,
                  void* const* recovery_data,
                  Scratch& scratch) const noexcept {
        return cheetah_plan_encode(plan_.get(), shard_bytes, original_data, recovery_data,
                                   scratch.data(), scratch.size());
    }

    Result recover(size_t shard_bytes,
                   void* const* shards,
                   const uint8_t* erased,
                   uint32_t recover_flags = CHEETAH_RECOVER_DATA_ONLY,
                   void* workspace = nullptr,
                   size_t workspace_bytes = 0u) const noexcept {
        return cheetah_plan_recover(plan_.get(), shard_bytes, shards, erased, recover_flags,
                                    workspace, workspace_bytes);
    }

    Result recover(size_t shard_bytes,
                   void* const* shards,
                   const uint8_t* erased,
                   Scratch& scratch,
                   uint32_t recover_flags = CHEETAH_RECOVER_DATA_ONLY) const noexcept {
        return cheetah_plan_recover(plan_.get(), shard_bytes, shards, erased, recover_flags,
                                    scratch.data(), scratch.size());
    }

    Result verify(size_t shard_bytes,
                  const void* const* original_data,
                  const void* const* recovery_data,
                  bool& out_valid,
                  void* workspace = nullptr,
                  size_t workspace_bytes = 0u) const noexcept {
        uint8_t v = 0u;
        const Result rc = cheetah_plan_verify(plan_.get(), shard_bytes, original_data, recovery_data,
                                              &v, workspace, workspace_bytes);
        if (rc == CHEETAH_SUCCESS) {
            out_valid = (v != 0u);
        }
        return rc;
    }

    Result verify(size_t shard_bytes,
                  const void* const* original_data,
                  const void* const* recovery_data,
                  bool& out_valid,
                  Scratch& scratch) const noexcept {
        return verify(shard_bytes, original_data, recovery_data, out_valid,
                      scratch.data(), scratch.size());
    }

    Result locate(size_t shard_bytes,
                  const void* const* shards,
                  const uint8_t* erased,
                  ErrorReport& out_report,
                  void* workspace,
                  size_t workspace_bytes) const noexcept {
        return cheetah_plan_locate(plan_.get(), shard_bytes, shards, erased, &out_report,
                                   workspace, workspace_bytes);
    }

    Result locate(size_t shard_bytes,
                  const void* const* shards,
                  const uint8_t* erased,
                  ErrorReport& out_report,
                  Scratch& scratch) const noexcept {
        return cheetah_plan_locate(plan_.get(), shard_bytes, shards, erased, &out_report,
                                   scratch.data(), scratch.size());
    }

    Result correct(size_t shard_bytes,
                   void* const* shards,
                   const uint8_t* erased,
                   uint32_t correct_flags,
                   ErrorReport* out_report,
                   void* workspace,
                   size_t workspace_bytes) const noexcept {
        return cheetah_plan_correct(plan_.get(), shard_bytes, shards, erased, correct_flags,
                                    out_report, workspace, workspace_bytes);
    }

    Result correct(size_t shard_bytes,
                   void* const* shards,
                   const uint8_t* erased,
                   uint32_t correct_flags,
                   ErrorReport* out_report,
                   Scratch& scratch) const noexcept {
        return cheetah_plan_correct(plan_.get(), shard_bytes, shards, erased, correct_flags,
                                    out_report, scratch.data(), scratch.size());
    }

    Result update_parity(size_t shard_bytes,
                         const ParityUpdate* updates,
                         uint32_t num_updates,
                         void* const* recovery_data,
                         void* workspace = nullptr,
                         size_t workspace_bytes = 0u) const noexcept {
        return cheetah_plan_update_parity(plan_.get(), shard_bytes, updates, num_updates,
                                          recovery_data, workspace, workspace_bytes);
    }

    Result update_parity(size_t shard_bytes,
                         const ParityUpdate* updates,
                         uint32_t num_updates,
                         void* const* recovery_data,
                         Scratch& scratch) const noexcept {
        return cheetah_plan_update_parity(plan_.get(), shard_bytes, updates, num_updates,
                                          recovery_data, scratch.data(), scratch.size());
    }

    Result update_parity(size_t shard_bytes,
                         uint32_t original_index,
                         const void* old_data,
                         const void* new_data,
                         void* const* recovery_data,
                         void* workspace = nullptr,
                         size_t workspace_bytes = 0u) const noexcept {
        if (!old_data || !new_data) return CHEETAH_INVALID_ARGUMENT;
        const ParityUpdate u = make_replace_update(original_index, old_data, new_data);
        return cheetah_plan_update_parity(plan_.get(), shard_bytes, &u, 1u,
                                          recovery_data, workspace, workspace_bytes);
    }

    Result update_parity_delta(size_t shard_bytes,
                               uint32_t original_index,
                               const void* delta,
                               void* const* recovery_data,
                               void* workspace = nullptr,
                               size_t workspace_bytes = 0u) const noexcept {
        if (!delta) return CHEETAH_INVALID_ARGUMENT;
        const ParityUpdate u = make_delta_update(original_index, delta);
        return cheetah_plan_update_parity(plan_.get(), shard_bytes, &u, 1u,
                                          recovery_data, workspace, workspace_bytes);
    }

    // ---- Typed range overloads (zero hot-path allocations when Scratch is pre-sized) ----

    template <std::ranges::sized_range OrigRange, std::ranges::sized_range RecRange>
        requires (!detail::RawPtrLike<OrigRange> && !detail::RawPtrLike<RecRange>)
    Result encode(size_t shard_bytes,
                  const OrigRange& originals,
                  RecRange&& recovery,
                  Scratch& scratch) const {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t k = original_count();
        const size_t r = recovery_count();
        if (std::ranges::size(originals) != k || std::ranges::size(recovery) != r) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_const_.size() < k) scratch.stage_const_.resize(k);
        if (scratch.stage_mut_.size() < r) scratch.stage_mut_.resize(r);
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
        return cheetah_plan_encode(plan_.get(), shard_bytes,
                                   k > 0u ? scratch.stage_const_.data() : nullptr,
                                   r > 0u ? scratch.stage_mut_.data() : nullptr,
                                   scratch.data(), scratch.size());
    }

    template <std::ranges::sized_range ShardRange, std::ranges::sized_range ErasedRange>
        requires (!detail::RawPtrLike<ShardRange> && !detail::RawPtrLike<ErasedRange>)
    Result recover(size_t shard_bytes,
                   ShardRange&& shards,
                   const ErasedRange& erased,
                   Scratch& scratch,
                   uint32_t recover_flags = CHEETAH_RECOVER_DATA_ONLY) const {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t k = original_count();
        const size_t r = recovery_count();
        const size_t n = k + r;
        if (std::ranges::size(shards) != n || std::ranges::size(erased) != n) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_mut_.size() < n) scratch.stage_mut_.resize(n);
        if (scratch.stage_erased_.size() < n) scratch.stage_erased_.resize(n);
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
        return cheetah_plan_recover(plan_.get(), shard_bytes,
                                    scratch.stage_mut_.data(),
                                    scratch.stage_erased_.data(),
                                    recover_flags,
                                    scratch.data(), scratch.size());
    }

    template <std::ranges::sized_range OrigRange, std::ranges::sized_range RecRange>
        requires (!detail::RawPtrLike<OrigRange> && !detail::RawPtrLike<RecRange>)
    Result verify(size_t shard_bytes,
                  const OrigRange& originals,
                  const RecRange& recovery,
                  bool& out_valid,
                  Scratch& scratch) const {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t k = original_count();
        const size_t r = recovery_count();
        if (std::ranges::size(originals) != k || std::ranges::size(recovery) != r) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_const_.size() < k + r) scratch.stage_const_.resize(k + r);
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
        return verify(shard_bytes,
                      k > 0u ? scratch.stage_const_.data() : nullptr,
                      r > 0u ? (scratch.stage_const_.data() + k) : nullptr,
                      out_valid, scratch.data(), scratch.size());
    }

    template <std::ranges::sized_range ShardRange>
        requires (!detail::RawPtrLike<ShardRange>)
    Result locate(size_t shard_bytes,
                  const ShardRange& shards,
                  std::span<const uint8_t> erased,
                  Scratch& scratch,
                  ErrorReport* out_report = nullptr) const {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t n = total_count();
        const size_t r = recovery_count();
        if (std::ranges::size(shards) != n || (!erased.empty() && erased.size() != n)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_const_.size() < n) scratch.stage_const_.resize(n);
        if (scratch.error_indices_.size() < r) scratch.error_indices_.resize(r);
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

    template <std::ranges::sized_range ShardRange>
        requires (!detail::RawPtrLike<ShardRange>)
    Result correct(size_t shard_bytes,
                   ShardRange&& shards,
                   std::span<const uint8_t> erased,
                   uint32_t correct_flags,
                   Scratch& scratch,
                   ErrorReport* out_report = nullptr) const {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t k = original_count();
        const size_t r = recovery_count();
        const size_t n = k + r;
        if (std::ranges::size(shards) != n || (!erased.empty() && erased.size() != n)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_mut_.size() < n) scratch.stage_mut_.resize(n);
        if (scratch.error_indices_.size() < r) scratch.error_indices_.resize(r);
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

    template <std::ranges::sized_range RecRange>
        requires (!detail::RawPtrLike<RecRange>)
    Result update_parity(size_t shard_bytes,
                         std::span<const ParityUpdate> updates,
                         RecRange&& recovery,
                         Scratch& scratch) const {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t r = recovery_count();
        if (updates.size() > std::numeric_limits<uint32_t>::max() ||
            std::ranges::size(recovery) != r) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (scratch.stage_mut_.size() < r) scratch.stage_mut_.resize(r);
        size_t idx = 0u;
        for (auto&& s : recovery) {
            void* p = nullptr;
            bool is_null = false;
            if (!detail::extract_mut_shard(s, shard_bytes, p, is_null) || is_null) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            scratch.stage_mut_[idx++] = p;
        }
        return cheetah_plan_update_parity(plan_.get(), shard_bytes,
                                          updates.empty() ? nullptr : updates.data(),
                                          static_cast<uint32_t>(updates.size()),
                                          r > 0u ? scratch.stage_mut_.data() : nullptr,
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

inline Scratch::Scratch(const Plan& plan,
                        size_t shard_bytes,
                        uint32_t op_mask,
                        uint32_t max_updates) {
    const size_t req = plan.scratch_bytes(shard_bytes, op_mask, max_updates);
    workspace_.allocate(req);
    const size_t n = plan.total_count();
    const size_t r = plan.recovery_count();
    if (n <= 65536u) {
        stage_const_.reserve(n);
        stage_mut_.reserve(n);
        stage_erased_.reserve(n);
    }
    if (r <= 65536u) {
        error_indices_.reserve(r);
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
    return CHEETAH_SUCCESS;
}

}  // namespace cheetah

#endif /* CHEETAH_RS_HPP */
