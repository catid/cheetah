/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.
    * Neither the name of Cheetah-RS nor the names of its contributors may be
      used to endorse or promote products derived from this software without
      specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
    AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
    ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
    LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
    CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
    SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
    INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
    CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
    ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
    POSSIBILITY OF SUCH DAMAGE.
*/

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cheetah.h"

namespace cheetah {

namespace detail {
template <typename P>
concept ByteOrVoidPointer =
    std::is_pointer_v<P> &&
    !std::is_volatile_v<std::remove_pointer_t<P>> &&
    (std::is_same_v<std::remove_const_t<std::remove_pointer_t<P>>, void> ||
     std::is_same_v<std::remove_const_t<std::remove_pointer_t<P>>, uint8_t> ||
     std::is_same_v<std::remove_const_t<std::remove_pointer_t<P>>, char> ||
     std::is_same_v<std::remove_const_t<std::remove_pointer_t<P>>, unsigned char> ||
     std::is_same_v<std::remove_const_t<std::remove_pointer_t<P>>, std::byte>);

template <typename R>
using RangeElemPtr = std::remove_cvref_t<decltype(*std::data(std::declval<const R&>()))>;

template <typename R>
concept ContiguousPointerRange = requires(const R& r) {
    { std::data(r) } -> std::convertible_to<const RangeElemPtr<R>*>;
    { std::size(r) } -> std::convertible_to<size_t>;
} && ByteOrVoidPointer<RangeElemPtr<R>>;

template <typename R>
concept ContiguousMutPointerRange =
    ContiguousPointerRange<R> &&
    !std::is_const_v<std::remove_pointer_t<RangeElemPtr<R>>>;

template <typename R>
concept OptionalMutPointerRange =
    std::is_same_v<std::remove_cvref_t<R>, std::nullptr_t> ||
    ContiguousMutPointerRange<R>;

// Constrain raw pointer overloads to non-array pointers or nullptr so fixed-extent C-arrays
// (e.g. `const void* const orig[1]`) NEVER silently decay past range-length validation.
template <typename T, typename TargetPtr>
concept RawPointerArg =
    !std::is_array_v<std::remove_reference_t<T>> &&
    (std::is_same_v<std::remove_cvref_t<T>, std::nullptr_t> ||
     (std::is_pointer_v<std::remove_cvref_t<T>> &&
      std::is_convertible_v<std::remove_cvref_t<T>, TargetPtr>));

template <typename R>
inline constexpr bool kIsDirectConstVoidRange =
    std::is_same_v<RangeElemPtr<R>, const void*> || std::is_same_v<RangeElemPtr<R>, void*>;

template <typename R>
inline constexpr bool kIsDirectMutVoidRange =
    std::is_same_v<RangeElemPtr<R>, void*>;

template <typename R>
struct OptionalRangeElemPtr {
    using type = RangeElemPtr<R>;
};
template <>
struct OptionalRangeElemPtr<std::nullptr_t> {
    using type = void*;
};
template <typename R>
using OptionalRangeElemPtr_t = typename OptionalRangeElemPtr<std::remove_cvref_t<R>>::type;

inline bool cpp_span_valid(const void* p, size_t n) noexcept {
    if (n == 0u) return true;
    const uintptr_t base = reinterpret_cast<uintptr_t>(p);
    return base <= std::numeric_limits<uintptr_t>::max() - n;
}

template <ContiguousPointerRange R>
inline bool extract_range_view(const R& r,
                               const RangeElemPtr<R>*& out_ptr,
                               size_t& out_size) noexcept {
    if constexpr (noexcept(out_ptr = std::data(r)) &&
                  noexcept(out_size = static_cast<size_t>(std::size(r)))) {
        out_ptr = std::data(r);
        out_size = static_cast<size_t>(std::size(r));
    } else {
        try {
            out_ptr = std::data(r);
            out_size = static_cast<size_t>(std::size(r));
        } catch (...) {
            out_ptr = nullptr;
            out_size = 0u;
            return false;
        }
    }
    constexpr size_t kElemBytes = sizeof(RangeElemPtr<R>);
    if (out_size > 0u &&
        (out_ptr == nullptr ||
         out_size > std::numeric_limits<size_t>::max() / kElemBytes ||
         !cpp_span_valid(out_ptr, out_size * kElemBytes))) {
        out_ptr = nullptr;
        out_size = 0u;
        return false;
    }
    return true;
}

inline bool cpp_aligned64(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t{63u}) == 0u;
}

inline bool cpp_spans_overlap(const void* a, size_t an, const void* b, size_t bn) noexcept {
    if (an == 0u || bn == 0u) return false;
    const uintptr_t ab = reinterpret_cast<uintptr_t>(a);
    const uintptr_t bb = reinterpret_cast<uintptr_t>(b);
    return (ab < bb) ? ((bb - ab) < an) : ((ab - bb) < bn);
}

struct RawSpan {
    const void* ptr = nullptr;
    size_t bytes = 0u;
};

inline bool span_overlaps_any(const void* p,
                              size_t n,
                              const RawSpan* spans,
                              size_t span_count) noexcept {
    if (p == nullptr || n == 0u || !cpp_span_valid(p, n)) return false;
    for (size_t i = 0u; i < span_count; ++i) {
        if (spans[i].ptr != nullptr && spans[i].bytes > 0u &&
            cpp_spans_overlap(p, n, spans[i].ptr, spans[i].bytes)) {
            return true;
        }
    }
    return false;
}

// Check whether a valid `out_report` or `out_report->error_indices` overlaps a caller
// pointer-array backing span [arr_ptr, arr_ptr + arr_bytes) WITHOUT dereferencing any
// element of `arr_ptr` (preserves 0-alloc and PROT_NONE unread-entry behavior on s > R).
inline bool report_overlaps_caller_array(const CheetahErrorReport* out_report,
                                         const void* arr_ptr,
                                         size_t arr_bytes) noexcept {
    if (out_report == nullptr || arr_ptr == nullptr || arr_bytes == 0u) return false;
    if (!cpp_span_valid(out_report, sizeof(CheetahErrorReport)) ||
        out_report->struct_size != static_cast<uint32_t>(sizeof(CheetahErrorReport))) {
        return false;
    }
    if (!cpp_span_valid(arr_ptr, arr_bytes)) {
        return true;
    }
    if (cpp_spans_overlap(out_report, sizeof(CheetahErrorReport), arr_ptr, arr_bytes)) {
        return true;
    }
    if (out_report->max_locations > 0u && out_report->error_indices != nullptr) {
        const size_t max_loc = static_cast<size_t>(out_report->max_locations);
        if (max_loc > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
            return false;
        }
        const size_t idx_bytes = max_loc * sizeof(uint32_t);
        if (!cpp_span_valid(out_report->error_indices, idx_bytes)) {
            return false;
        }
        if (cpp_spans_overlap(out_report->error_indices, idx_bytes, arr_ptr, arr_bytes)) {
            return true;
        }
    }
    return false;
}
}  // namespace detail

using Result = CheetahResult;
using Engine = CheetahEngine;
using CpuIsa = CheetahCpuIsa;
using ErrorReport = CheetahErrorReport;

static_assert(sizeof(Result) == 4u && sizeof(Engine) == 4u && sizeof(CpuIsa) == 4u,
              "cheetah C++ ABI enum aliases must match 32-bit cheetah.h ABI");
static_assert(static_cast<uint32_t>(CHEETAH_ISA_AUTO) == 0u &&
              static_cast<uint32_t>(CHEETAH_ISA_SCALAR) == 1u &&
              static_cast<uint32_t>(CHEETAH_ISA_SSSE3) == 2u &&
              static_cast<uint32_t>(CHEETAH_ISA_AVX2) == 3u &&
              static_cast<uint32_t>(CHEETAH_ISA_AVX2_GFNI) == 4u &&
              static_cast<uint32_t>(CHEETAH_ISA_NEON) == 5u &&
              static_cast<uint32_t>(CHEETAH_ISA_AVX512_GFNI) == 6u &&
              static_cast<uint32_t>(CHEETAH_ISA_AVX512) == 7u,
              "cheetah::CpuIsa values must match cheetah.h including CHEETAH_ISA_AVX512 = 7");
static_assert(static_cast<uint32_t>(CHEETAH_ENGINE_AUTO) == 0u &&
              static_cast<uint32_t>(CHEETAH_ENGINE_DIRECT) == 1u &&
              static_cast<uint32_t>(CHEETAH_ENGINE_GF256_LCH) == 2u &&
              static_cast<uint32_t>(CHEETAH_ENGINE_TOWER_LCH) == 3u,
              "cheetah::Engine values must match cheetah.h");

// Helper creating a properly sized CheetahErrorReport for locate() / correct().
[[nodiscard]] inline ErrorReport make_error_report(uint32_t* error_indices = nullptr,
                                                   uint32_t max_locations = 0u) noexcept {
    ErrorReport rep{};
    rep.struct_size = static_cast<uint32_t>(sizeof(CheetahErrorReport));
    rep.max_locations = max_locations;
    rep.error_indices = error_indices;
    rep.num_errors = 0u;
    rep.num_erasures = 0u;
    rep.flags_out = 0u;
    return rep;
}

struct Options {
    Engine engine = CHEETAH_ENGINE_AUTO;
    uint32_t num_threads = 1u;
    uint32_t flags = 0u;
    CpuIsa cpu_isa = CHEETAH_ISA_AUTO;

    [[nodiscard]] CheetahOptions to_c() const noexcept {
        CheetahOptions out{};
        out.struct_size = static_cast<uint32_t>(sizeof(CheetahOptions));
        out.engine = engine;
        out.num_threads = num_threads;
        out.flags = flags;
        out.cpu_isa = cpu_isa;
        return out;
    }
};

inline Result init() noexcept {
    return cheetah_init();
}

[[nodiscard]] inline bool is_supported() noexcept {
    return cheetah_is_supported() != 0;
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

[[nodiscard]] inline constexpr size_t granularity() noexcept {
    return CHEETAH_GRANULARITY;
}

// ============================================================================
// RAII 64-Byte Aligned Buffer (usable for shards or reusable scratch workspace)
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
          size_(std::exchange(other.size_, 0u)),
          stage_const_ptrs_(std::move(other.stage_const_ptrs_)),
          stage_mut_ptrs_(std::move(other.stage_mut_ptrs_)) {}

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0u);
            stage_const_ptrs_ = std::move(other.stage_const_ptrs_);
            stage_mut_ptrs_ = std::move(other.stage_mut_ptrs_);
        }
        return *this;
    }

    void allocate(size_t bytes) {
        if (bytes == 0u) {
            reset();
            return;
        }
        // Acquire new buffer before releasing existing allocation (strong exception safety).
        void* p = cheetah_alloc_aligned(bytes);
        if (!p) {
            throw std::bad_alloc();
        }
        if (ptr_) {
            cheetah_free_aligned(ptr_);
        }
        ptr_ = static_cast<uint8_t*>(p);
        size_ = bytes;
    }

    void ensure(size_t required_bytes) {
        if (required_bytes > size_) {
            allocate(required_bytes);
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

    // Pre-size reusable pointer-staging arrays for zero-allocation C++ range overloads
    // (automatically invoked by Codec::make_workspace()).
    void reserve_pointer_staging(size_t const_ptr_count, size_t mut_ptr_count) {
        if (stage_const_ptrs_.size() < const_ptr_count) {
            stage_const_ptrs_.resize(const_ptr_count);
        }
        if (stage_mut_ptrs_.size() < mut_ptr_count) {
            stage_mut_ptrs_.resize(mut_ptr_count);
        }
    }

private:
    friend class Codec;

    bool ensure_pointer_staging_noexcept(size_t const_ptr_count, size_t mut_ptr_count) noexcept {
        if (stage_const_ptrs_.size() >= const_ptr_count &&
            stage_mut_ptrs_.size() >= mut_ptr_count) {
            return true;
        }
        try {
            if (stage_const_ptrs_.size() < const_ptr_count) {
                stage_const_ptrs_.resize(const_ptr_count);
            }
            if (stage_mut_ptrs_.size() < mut_ptr_count) {
                stage_mut_ptrs_.resize(mut_ptr_count);
            }
            return true;
        } catch (...) {
            return false;
        }
    }

    uint8_t* ptr_ = nullptr;
    size_t size_ = 0u;
    std::vector<const void*> stage_const_ptrs_;
    std::vector<void*> stage_mut_ptrs_;
};

using Workspace = AlignedBuffer;
using UpdateKind = CheetahUpdateKind;
using ParityUpdate = CheetahParityUpdate;

// ============================================================================
// RAII Reusable Reed-Solomon Codec (Zero Hot-Path Heap Allocations)
//
// Thread-safety & workspace ownership:
//   - A const Codec instance may be shared concurrently across threads.
//   - Every concurrent call MUST supply its own exclusive Workspace, ErrorReport,
//     and disjoint writable shard buffers; all readable inputs must remain
//     byte-stable for the full duration of the call.
// ============================================================================

class Codec {
public:
    Codec() noexcept = default;

    // Construct a codec plan; throws std::runtime_error on failure.
    Codec(uint32_t original_count,
          uint32_t recovery_count,
          size_t buffer_bytes,
          Options opts = {}) {
        const Result init_rc = cheetah_init();
        if (init_rc != CHEETAH_SUCCESS) {
            throw std::runtime_error(std::string("cheetah_init failed: ") +
                                     cheetah_result_string(init_rc));
        }
        const CheetahOptions c_opts = opts.to_c();
        CheetahPlan* raw = nullptr;
        const Result rc =
            cheetah_plan_create(original_count, recovery_count, buffer_bytes, &c_opts, &raw);
        if (rc != CHEETAH_SUCCESS) {
            throw std::runtime_error(std::string("cheetah_plan_create failed: ") +
                                     cheetah_result_string(rc));
        }
        plan_.reset(raw);
    }

    // Non-throwing factory returning Result code.
    static Result create(uint32_t original_count,
                         uint32_t recovery_count,
                         size_t buffer_bytes,
                         Options opts,
                         Codec& out) noexcept {
        const Result init_rc = cheetah_init();
        if (init_rc != CHEETAH_SUCCESS) {
            return init_rc;
        }
        const CheetahOptions c_opts = opts.to_c();
        CheetahPlan* raw = nullptr;
        const Result rc =
            cheetah_plan_create(original_count, recovery_count, buffer_bytes, &c_opts, &raw);
        if (rc != CHEETAH_SUCCESS) {
            return rc;
        }
        out.plan_.reset(raw);
        return CHEETAH_SUCCESS;
    }

    Codec(const Codec&) = delete;
    Codec& operator=(const Codec&) = delete;
    Codec(Codec&&) noexcept = default;
    Codec& operator=(Codec&&) noexcept = default;
    ~Codec() noexcept = default;

    [[nodiscard]] explicit operator bool() const noexcept { return plan_ != nullptr; }
    [[nodiscard]] const CheetahPlan* handle() const noexcept { return plan_.get(); }

    [[nodiscard]] Engine engine() const noexcept {
        return cheetah_plan_engine(plan_.get());
    }
    [[nodiscard]] CpuIsa isa() const noexcept {
        return cheetah_plan_isa(plan_.get());
    }
    [[nodiscard]] const char* engine_detail() const noexcept {
        return cheetah_plan_engine_detail(plan_.get());
    }
    [[nodiscard]] uint32_t original_count() const noexcept {
        return cheetah_plan_original_count(plan_.get());
    }
    [[nodiscard]] uint32_t recovery_count() const noexcept {
        return cheetah_plan_recovery_count(plan_.get());
    }
    [[nodiscard]] uint32_t num_threads() const noexcept {
        return cheetah_plan_num_threads(plan_.get());
    }
    [[nodiscard]] size_t workspace_bytes(size_t buffer_bytes) const noexcept {
        return cheetah_plan_workspace_bytes(plan_.get(), buffer_bytes);
    }
    [[nodiscard]] size_t verify_workspace_bytes(size_t buffer_bytes) const noexcept {
        return cheetah_plan_verify_workspace_bytes(plan_.get(), buffer_bytes);
    }
    [[nodiscard]] size_t correct_workspace_bytes(size_t buffer_bytes) const noexcept {
        return cheetah_plan_correct_workspace_bytes(plan_.get(), buffer_bytes);
    }
    [[nodiscard]] size_t granularity() const noexcept {
        return cheetah_plan_granularity(plan_.get());
    }
    [[nodiscard]] size_t update_workspace_bytes(size_t buffer_bytes,
                                                uint32_t num_updates = 1u) const noexcept {
        return cheetah_plan_update_workspace_bytes(plan_.get(), buffer_bytes, num_updates);
    }
    [[nodiscard]] Workspace make_update_workspace(size_t buffer_bytes,
                                                  uint32_t num_updates = 1u) const {
        validate_workspace_query_common(buffer_bytes);
        if (num_updates > original_count()) {
            throw std::invalid_argument("cheetah::Codec::make_update_workspace: num_updates > original_count");
        }
        Workspace ws(update_workspace_bytes(buffer_bytes, num_updates));
        ws.reserve_pointer_staging(0u, recovery_count());
        return ws;
    }

    [[nodiscard]] Workspace make_workspace(size_t buffer_bytes) const {
        validate_workspace_query_common(buffer_bytes);
        const size_t req = workspace_bytes(buffer_bytes);
        if (recovery_count() > 0u && req == 0u) {
            throw std::overflow_error("cheetah::Codec::make_workspace: workspace sizing overflow");
        }
        Workspace ws(req);
        const size_t total =
            static_cast<size_t>(original_count()) + static_cast<size_t>(recovery_count());
        ws.reserve_pointer_staging(total, total);
        return ws;
    }

    [[nodiscard]] Workspace make_verify_workspace(size_t buffer_bytes) const {
        validate_verify_workspace_query(buffer_bytes);
        Workspace ws(verify_workspace_bytes(buffer_bytes));
        const size_t total =
            static_cast<size_t>(original_count()) + static_cast<size_t>(recovery_count());
        ws.reserve_pointer_staging(total, 0u);
        return ws;
    }

    [[nodiscard]] Workspace make_correct_workspace(size_t buffer_bytes) const {
        const size_t req = validate_correct_workspace_query(buffer_bytes);
        Workspace ws(req);
        const size_t total =
            static_cast<size_t>(original_count()) + static_cast<size_t>(recovery_count());
        ws.reserve_pointer_staging(total, 2u * total);
        return ws;
    }

    // Raw-pointer workspace factories omitting C++ typed-range pointer staging
    // (saves O(N) staging memory at multi-million-shard counts when calling raw-pointer overloads).
    [[nodiscard]] Workspace make_verify_workspace_raw(size_t buffer_bytes) const {
        validate_verify_workspace_query(buffer_bytes);
        return Workspace(verify_workspace_bytes(buffer_bytes));
    }

    [[nodiscard]] Workspace make_correct_workspace_raw(size_t buffer_bytes) const {
        const size_t req = validate_correct_workspace_query(buffer_bytes);
        return Workspace(req);
    }

    // Raw pointer overloads (zero allocations, zero copies; non-array pointers / nullptr only so
    // fixed-extent C-arrays route to the size-checked range overloads below).
    template <typename OrigPtr, typename RecPtr>
        requires detail::RawPointerArg<OrigPtr, const void* const*> &&
                 detail::RawPointerArg<RecPtr, void* const*>
    Result encode(size_t buffer_bytes,
                  OrigPtr&& original_data,
                  RecPtr&& recovery_data,
                  Workspace& workspace) const noexcept {
        return cheetah_plan_encode(plan_.get(), buffer_bytes,
                                   static_cast<const void* const*>(original_data),
                                   static_cast<void* const*>(recovery_data),
                                   workspace.data(), workspace.size());
    }

    template <typename OrigPtr, typename RecPtr, typename OutOrigPtr>
        requires detail::RawPointerArg<OrigPtr, const void* const*> &&
                 detail::RawPointerArg<RecPtr, const void* const*> &&
                 detail::RawPointerArg<OutOrigPtr, void* const*>
    Result decode(size_t buffer_bytes,
                  OrigPtr&& original_data,
                  RecPtr&& recovery_data,
                  OutOrigPtr&& recovered_original,
                  Workspace& workspace) const noexcept {
        return cheetah_plan_decode(plan_.get(), buffer_bytes,
                                   static_cast<const void* const*>(original_data),
                                   static_cast<const void* const*>(recovery_data),
                                   static_cast<void* const*>(recovered_original),
                                   workspace.data(), workspace.size());
    }

    template <typename OrigPtr, typename RecPtr, typename OutOrigPtr, typename OutRecPtr>
        requires detail::RawPointerArg<OrigPtr, const void* const*> &&
                 detail::RawPointerArg<RecPtr, const void* const*> &&
                 detail::RawPointerArg<OutOrigPtr, void* const*> &&
                 detail::RawPointerArg<OutRecPtr, void* const*>
    Result decode_all(size_t buffer_bytes,
                      OrigPtr&& original_data,
                      RecPtr&& recovery_data,
                      OutOrigPtr&& recovered_original,
                      OutRecPtr&& recovered_recovery,
                      Workspace& workspace) const noexcept {
        return cheetah_plan_decode_ex(plan_.get(), buffer_bytes,
                                      static_cast<const void* const*>(original_data),
                                      static_cast<const void* const*>(recovery_data),
                                      static_cast<void* const*>(recovered_original),
                                      static_cast<void* const*>(recovered_recovery),
                                      CHEETAH_DECODE_ALL,
                                      workspace.data(), workspace.size());
    }

    template <typename OrigPtr, typename RecPtr>
        requires detail::RawPointerArg<OrigPtr, const void* const*> &&
                 detail::RawPointerArg<RecPtr, const void* const*>
    Result verify(size_t buffer_bytes,
                  OrigPtr&& original_data,
                  RecPtr&& recovery_data,
                  Workspace& workspace) const noexcept {
        return cheetah_plan_verify(plan_.get(), buffer_bytes,
                                   static_cast<const void* const*>(original_data),
                                   static_cast<const void* const*>(recovery_data),
                                   workspace.data(), workspace.size());
    }

    template <typename OrigPtr, typename RecPtr>
        requires detail::RawPointerArg<OrigPtr, const void* const*> &&
                 detail::RawPointerArg<RecPtr, const void* const*>
    Result locate(size_t buffer_bytes,
                  OrigPtr&& original_data,
                  RecPtr&& recovery_data,
                  ErrorReport* out_report,
                  Workspace& workspace) const noexcept {
        return cheetah_plan_locate(plan_.get(), buffer_bytes,
                                   static_cast<const void* const*>(original_data),
                                   static_cast<const void* const*>(recovery_data),
                                   out_report, workspace.data(), workspace.size());
    }

    // Full raw-pointer errors-and-erasures correction overload.
    template <typename OrigPtr, typename RecPtr, typename OutOrigPtr, typename OutRecPtr>
        requires detail::RawPointerArg<OrigPtr, void* const*> &&
                 detail::RawPointerArg<RecPtr, void* const*> &&
                 detail::RawPointerArg<OutOrigPtr, void* const*> &&
                 detail::RawPointerArg<OutRecPtr, void* const*>
    Result correct(size_t buffer_bytes,
                   OrigPtr&& original_data,
                   RecPtr&& recovery_data,
                   OutOrigPtr&& recovered_original,
                   OutRecPtr&& recovered_recovery,
                   uint32_t correct_flags,
                   ErrorReport* out_report,
                   Workspace& workspace) const noexcept {
        return cheetah_plan_correct(plan_.get(), buffer_bytes,
                                    static_cast<void* const*>(original_data),
                                    static_cast<void* const*>(recovery_data),
                                    static_cast<void* const*>(recovered_original),
                                    static_cast<void* const*>(recovered_recovery),
                                    correct_flags, out_report,
                                    workspace.data(), workspace.size());
    }

    // DATA_ONLY raw-pointer overload accepting strictly read-only `const void* const* recovery_data`.
    template <typename OrigPtr, typename RecPtr, typename OutOrigPtr>
        requires detail::RawPointerArg<OrigPtr, void* const*> &&
                 detail::RawPointerArg<RecPtr, const void* const*> &&
                 detail::RawPointerArg<OutOrigPtr, void* const*>
    Result correct(size_t buffer_bytes,
                   OrigPtr&& original_data,
                   RecPtr&& recovery_data,
                   OutOrigPtr&& recovered_original,
                   ErrorReport* out_report,
                   Workspace& workspace) const noexcept {
        return cheetah_plan_correct(plan_.get(), buffer_bytes,
                                    static_cast<void* const*>(original_data),
                                    const_cast<void* const*>(static_cast<const void* const*>(recovery_data)),
                                    static_cast<void* const*>(recovered_original),
                                    nullptr, CHEETAH_CORRECT_DATA_ONLY, out_report,
                                    workspace.data(), workspace.size());
    }

    // C++20 contiguous range overloads (accepts std::vector/array/span and fixed-extent C-arrays
    // of void*, const void*, uint8_t*, const uint8_t*, char*, const char*, std::byte*, const std::byte*).
    // Direct zero-copy pass-through for void*/const void* ranges; strict-aliasing-safe
    // element-by-element staging into `workspace` (zero hot-path allocs with make_workspace)
    // for byte-pointer ranges.
    template <detail::ContiguousPointerRange OrigRange, detail::ContiguousMutPointerRange RecRange>
    Result encode(size_t buffer_bytes,
                  const OrigRange& original_data,
                  const RecRange& recovery_data,
                  Workspace& workspace) const noexcept {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t K = original_count();
        const size_t R = recovery_count();
        const detail::RangeElemPtr<OrigRange>* orig_raw = nullptr;
        const detail::RangeElemPtr<RecRange>* rec_raw = nullptr;
        size_t orig_sz = 0u, rec_sz = 0u;
        if (!detail::extract_range_view(original_data, orig_raw, orig_sz) ||
            !detail::extract_range_view(recovery_data, rec_raw, rec_sz) ||
            orig_sz != K || rec_sz != R) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        detail::RawSpan staged_spans[2]{};
        size_t n_staged = 0u;
        if constexpr (!detail::kIsDirectConstVoidRange<OrigRange>) {
            staged_spans[n_staged++] = {orig_raw, K * sizeof(detail::RangeElemPtr<OrigRange>)};
        }
        if constexpr (!detail::kIsDirectMutVoidRange<RecRange>) {
            if (R > 0u) {
                staged_spans[n_staged++] = {rec_raw, R * sizeof(detail::RangeElemPtr<RecRange>)};
            }
        }
        if (n_staged > 0u && R > 0u && is_valid_buffer_size_cpp(buffer_bytes)) {
            bool arr_overlap = detail::span_overlaps_any(
                workspace.data(), workspace.size(), staged_spans, n_staged);
            if (!arr_overlap) {
                for (size_t r = 0u; r < R; ++r) {
                    if (detail::span_overlaps_any(rec_raw[r], buffer_bytes, staged_spans, n_staged)) {
                        arr_overlap = true;
                        break;
                    }
                }
            }
            if (arr_overlap) {
                return resolve_encode_staged_overlap(buffer_bytes, orig_raw, K, rec_raw, R, workspace);
            }
        }
        const size_t need_const = detail::kIsDirectConstVoidRange<OrigRange> ? 0u : K;
        const size_t need_mut = detail::kIsDirectMutVoidRange<RecRange> ? 0u : R;
        if ((need_const > 0u || need_mut > 0u) &&
            !workspace.ensure_pointer_staging_noexcept(need_const, need_mut)) {
            return CHEETAH_OUT_OF_MEMORY;
        }

        const void* const* orig_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<OrigRange>) {
            orig_c = orig_raw;
        } else {
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_const_ptrs_[i] = static_cast<const void*>(orig_raw[i]);
            }
            orig_c = workspace.stage_const_ptrs_.data();
        }

        void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectMutVoidRange<RecRange>) {
            rec_c = rec_raw;
        } else {
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_mut_ptrs_[r] = static_cast<void*>(rec_raw[r]);
            }
            rec_c = (R > 0u) ? workspace.stage_mut_ptrs_.data() : nullptr;
        }

        return cheetah_plan_encode(plan_.get(), buffer_bytes, orig_c, rec_c,
                                   workspace.data(), workspace.size());
    }

    template <detail::ContiguousPointerRange OrigRange,
              detail::ContiguousPointerRange RecRange,
              detail::ContiguousMutPointerRange OutRange>
    Result decode(size_t buffer_bytes,
                  const OrigRange& original_data,
                  const RecRange& recovery_data,
                  const OutRange& recovered_original,
                  Workspace& workspace) const noexcept {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t K = original_count();
        const size_t R = recovery_count();
        const detail::RangeElemPtr<OrigRange>* orig_raw = nullptr;
        const detail::RangeElemPtr<RecRange>* rec_raw = nullptr;
        const detail::RangeElemPtr<OutRange>* out_raw = nullptr;
        size_t orig_sz = 0u, rec_sz = 0u, out_sz = 0u;
        if (!detail::extract_range_view(original_data, orig_raw, orig_sz) ||
            !detail::extract_range_view(recovery_data, rec_raw, rec_sz) ||
            !detail::extract_range_view(recovered_original, out_raw, out_sz) ||
            orig_sz != K || rec_sz != R || out_sz != K) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        // Only stage recovered_original entries for genuinely erased original slots when s <= R
        // (never read caller-uninitialized destination slots for surviving shards!).
        size_t s_D = 0u, s_P = 0u;
        for (size_t i = 0u; i < K; ++i) {
            if (orig_raw[i] == nullptr) ++s_D;
        }
        if (s_D > 0u && s_D <= R) {
            for (size_t r = 0u; r < R; ++r) {
                if (rec_raw[r] == nullptr) ++s_P;
            }
        }
        const bool need_out_orig = (s_D > 0u) && (s_D <= R) && (s_D + s_P <= R);
        const bool stage_out_orig = need_out_orig && !detail::kIsDirectMutVoidRange<OutRange>;
        detail::RawSpan staged_spans[3]{};
        size_t n_staged = 0u;
        if constexpr (!detail::kIsDirectConstVoidRange<OrigRange>) {
            staged_spans[n_staged++] = {orig_raw, K * sizeof(detail::RangeElemPtr<OrigRange>)};
        }
        if constexpr (!detail::kIsDirectConstVoidRange<RecRange>) {
            if (R > 0u) {
                staged_spans[n_staged++] = {rec_raw, R * sizeof(detail::RangeElemPtr<RecRange>)};
            }
        }
        if (stage_out_orig) {
            staged_spans[n_staged++] = {out_raw, K * sizeof(detail::RangeElemPtr<OutRange>)};
        }
        if (n_staged > 0u && R > 0u && (s_D <= R && s_D + s_P <= R) &&
            is_valid_buffer_size_cpp(buffer_bytes)) {
            bool arr_overlap = detail::span_overlaps_any(
                workspace.data(), workspace.size(), staged_spans, n_staged);
            if (!arr_overlap && need_out_orig) {
                for (size_t i = 0u; i < K; ++i) {
                    if (orig_raw[i] == nullptr &&
                        detail::span_overlaps_any(out_raw[i], buffer_bytes, staged_spans, n_staged)) {
                        arr_overlap = true;
                        break;
                    }
                }
            }
            if (arr_overlap) {
                return resolve_decode_staged_overlap(
                    buffer_bytes, orig_raw, K, rec_raw, R,
                    out_raw, need_out_orig, static_cast<void* const*>(nullptr), false, workspace);
            }
        }
        const size_t need_const =
            (detail::kIsDirectConstVoidRange<OrigRange> ? 0u : K) +
            (detail::kIsDirectConstVoidRange<RecRange> ? 0u : R);
        const size_t need_mut = stage_out_orig ? K : 0u;
        if ((need_const > 0u || need_mut > 0u) &&
            !workspace.ensure_pointer_staging_noexcept(need_const, need_mut)) {
            return CHEETAH_OUT_OF_MEMORY;
        }

        size_t const_off = 0u;
        const void* const* orig_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<OrigRange>) {
            orig_c = orig_raw;
        } else {
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_const_ptrs_[const_off + i] = static_cast<const void*>(orig_raw[i]);
            }
            orig_c = workspace.stage_const_ptrs_.data() + const_off;
            const_off += K;
        }

        const void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<RecRange>) {
            rec_c = rec_raw;
        } else {
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_const_ptrs_[const_off + r] = static_cast<const void*>(rec_raw[r]);
            }
            rec_c = (R > 0u) ? (workspace.stage_const_ptrs_.data() + const_off) : nullptr;
            const_off += R;
        }

        void* const* out_c = nullptr;
        if (need_out_orig) {
            if constexpr (detail::kIsDirectMutVoidRange<OutRange>) {
                out_c = out_raw;
            } else {
                for (size_t i = 0u; i < K; ++i) {
                    workspace.stage_mut_ptrs_[i] =
                        (orig_c[i] == nullptr) ? static_cast<void*>(out_raw[i]) : nullptr;
                }
                out_c = workspace.stage_mut_ptrs_.data();
            }
        }

        return cheetah_plan_decode(plan_.get(), buffer_bytes, orig_c, rec_c, out_c,
                                   workspace.data(), workspace.size());
    }

    template <detail::ContiguousPointerRange OrigRange,
              detail::ContiguousPointerRange RecRange,
              detail::ContiguousMutPointerRange OutOrigRange,
              detail::ContiguousMutPointerRange OutRecRange>
    Result decode_all(size_t buffer_bytes,
                      const OrigRange& original_data,
                      const RecRange& recovery_data,
                      const OutOrigRange& recovered_original,
                      const OutRecRange& recovered_recovery,
                      Workspace& workspace) const noexcept {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t K = original_count();
        const size_t R = recovery_count();
        const detail::RangeElemPtr<OrigRange>* orig_raw = nullptr;
        const detail::RangeElemPtr<RecRange>* rec_raw = nullptr;
        const detail::RangeElemPtr<OutOrigRange>* out_orig_raw = nullptr;
        const detail::RangeElemPtr<OutRecRange>* out_rec_raw = nullptr;
        size_t orig_sz = 0u, rec_sz = 0u, out_orig_sz = 0u, out_rec_sz = 0u;
        if (!detail::extract_range_view(original_data, orig_raw, orig_sz) ||
            !detail::extract_range_view(recovery_data, rec_raw, rec_sz) ||
            !detail::extract_range_view(recovered_original, out_orig_raw, out_orig_sz) ||
            !detail::extract_range_view(recovered_recovery, out_rec_raw, out_rec_sz) ||
            orig_sz != K || rec_sz != R || out_orig_sz != K || out_rec_sz != R) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        size_t s_D = 0u, s_P = 0u;
        for (size_t i = 0u; i < K; ++i) {
            if (orig_raw[i] == nullptr) ++s_D;
        }
        if (s_D <= R) {
            for (size_t r = 0u; r < R; ++r) {
                if (rec_raw[r] == nullptr) ++s_P;
            }
        }
        const bool eras_ok = (s_D <= R) && (s_D + s_P <= R);
        const bool need_out_orig = eras_ok && (s_D > 0u);
        const bool need_out_rec = eras_ok && (s_P > 0u);
        const bool stage_out_orig = need_out_orig && !detail::kIsDirectMutVoidRange<OutOrigRange>;
        const bool stage_out_rec = need_out_rec && !detail::kIsDirectMutVoidRange<OutRecRange>;

        detail::RawSpan staged_spans[4]{};
        size_t n_staged = 0u;
        if constexpr (!detail::kIsDirectConstVoidRange<OrigRange>) {
            staged_spans[n_staged++] = {orig_raw, K * sizeof(detail::RangeElemPtr<OrigRange>)};
        }
        if constexpr (!detail::kIsDirectConstVoidRange<RecRange>) {
            if (R > 0u) {
                staged_spans[n_staged++] = {rec_raw, R * sizeof(detail::RangeElemPtr<RecRange>)};
            }
        }
        if (stage_out_orig) {
            staged_spans[n_staged++] = {out_orig_raw, K * sizeof(detail::RangeElemPtr<OutOrigRange>)};
        }
        if (stage_out_rec) {
            staged_spans[n_staged++] = {out_rec_raw, R * sizeof(detail::RangeElemPtr<OutRecRange>)};
        }
        if (n_staged > 0u && R > 0u && eras_ok && is_valid_buffer_size_cpp(buffer_bytes)) {
            bool arr_overlap = detail::span_overlaps_any(
                workspace.data(), workspace.size(), staged_spans, n_staged);
            if (!arr_overlap && need_out_orig) {
                for (size_t i = 0u; i < K; ++i) {
                    if (orig_raw[i] == nullptr &&
                        detail::span_overlaps_any(out_orig_raw[i], buffer_bytes, staged_spans, n_staged)) {
                        arr_overlap = true;
                        break;
                    }
                }
            }
            if (!arr_overlap && need_out_rec) {
                for (size_t r = 0u; r < R; ++r) {
                    if (rec_raw[r] == nullptr &&
                        detail::span_overlaps_any(out_rec_raw[r], buffer_bytes, staged_spans, n_staged)) {
                        arr_overlap = true;
                        break;
                    }
                }
            }
            if (arr_overlap) {
                return resolve_decode_staged_overlap(
                    buffer_bytes, orig_raw, K, rec_raw, R,
                    out_orig_raw, need_out_orig, out_rec_raw, need_out_rec, workspace);
            }
        }

        const size_t need_const =
            (detail::kIsDirectConstVoidRange<OrigRange> ? 0u : K) +
            (detail::kIsDirectConstVoidRange<RecRange> ? 0u : R);
        const size_t need_mut = (stage_out_orig ? K : 0u) + (stage_out_rec ? R : 0u);
        if ((need_const > 0u || need_mut > 0u) &&
            !workspace.ensure_pointer_staging_noexcept(need_const, need_mut)) {
            return CHEETAH_OUT_OF_MEMORY;
        }

        size_t const_off = 0u;
        const void* const* orig_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<OrigRange>) {
            orig_c = orig_raw;
        } else {
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_const_ptrs_[const_off + i] = static_cast<const void*>(orig_raw[i]);
            }
            orig_c = workspace.stage_const_ptrs_.data() + const_off;
            const_off += K;
        }

        const void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<RecRange>) {
            rec_c = rec_raw;
        } else {
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_const_ptrs_[const_off + r] = static_cast<const void*>(rec_raw[r]);
            }
            rec_c = (R > 0u) ? (workspace.stage_const_ptrs_.data() + const_off) : nullptr;
            const_off += R;
        }

        size_t mut_off = 0u;
        void* const* out_orig_c = nullptr;
        if (need_out_orig) {
            if constexpr (detail::kIsDirectMutVoidRange<OutOrigRange>) {
                out_orig_c = out_orig_raw;
            } else {
                for (size_t i = 0u; i < K; ++i) {
                    workspace.stage_mut_ptrs_[mut_off + i] =
                        (orig_c[i] == nullptr) ? static_cast<void*>(out_orig_raw[i]) : nullptr;
                }
                out_orig_c = workspace.stage_mut_ptrs_.data() + mut_off;
                mut_off += K;
            }
        }

        void* const* out_rec_c = nullptr;
        if (need_out_rec) {
            if constexpr (detail::kIsDirectMutVoidRange<OutRecRange>) {
                out_rec_c = out_rec_raw;
            } else {
                for (size_t r = 0u; r < R; ++r) {
                    workspace.stage_mut_ptrs_[mut_off + r] =
                        (rec_c[r] == nullptr) ? static_cast<void*>(out_rec_raw[r]) : nullptr;
                }
                out_rec_c = (R > 0u) ? (workspace.stage_mut_ptrs_.data() + mut_off) : nullptr;
                mut_off += R;
            }
        }

        return cheetah_plan_decode_ex(plan_.get(), buffer_bytes, orig_c, rec_c,
                                      out_orig_c, out_rec_c, CHEETAH_DECODE_ALL,
                                      workspace.data(), workspace.size());
    }

    template <detail::ContiguousPointerRange OrigRange, detail::ContiguousPointerRange RecRange>
    Result verify(size_t buffer_bytes,
                  const OrigRange& original_data,
                  const RecRange& recovery_data,
                  Workspace& workspace) const noexcept {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t K = original_count();
        const size_t R = recovery_count();
        const detail::RangeElemPtr<OrigRange>* orig_raw = nullptr;
        const detail::RangeElemPtr<RecRange>* rec_raw = nullptr;
        size_t orig_sz = 0u, rec_sz = 0u;
        if (!detail::extract_range_view(original_data, orig_raw, orig_sz) ||
            !detail::extract_range_view(recovery_data, rec_raw, rec_sz) ||
            orig_sz != K || rec_sz != R) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        detail::RawSpan staged_spans[2]{};
        size_t n_staged = 0u;
        if constexpr (!detail::kIsDirectConstVoidRange<OrigRange>) {
            staged_spans[n_staged++] = {orig_raw, K * sizeof(detail::RangeElemPtr<OrigRange>)};
        }
        if constexpr (!detail::kIsDirectConstVoidRange<RecRange>) {
            if (R > 0u) {
                staged_spans[n_staged++] = {rec_raw, R * sizeof(detail::RangeElemPtr<RecRange>)};
            }
        }
        if (n_staged > 0u && R > 0u && is_valid_buffer_size_cpp(buffer_bytes) &&
            detail::span_overlaps_any(workspace.data(), workspace.size(), staged_spans, n_staged)) {
            return resolve_verify_staged_overlap(buffer_bytes, orig_raw, K, rec_raw, R, workspace);
        }
        const size_t need_const =
            (detail::kIsDirectConstVoidRange<OrigRange> ? 0u : K) +
            (detail::kIsDirectConstVoidRange<RecRange> ? 0u : R);
        if (need_const > 0u && !workspace.ensure_pointer_staging_noexcept(need_const, 0u)) {
            return CHEETAH_OUT_OF_MEMORY;
        }

        size_t const_off = 0u;
        const void* const* orig_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<OrigRange>) {
            orig_c = orig_raw;
        } else {
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_const_ptrs_[const_off + i] = static_cast<const void*>(orig_raw[i]);
            }
            orig_c = workspace.stage_const_ptrs_.data() + const_off;
            const_off += K;
        }

        const void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<RecRange>) {
            rec_c = rec_raw;
        } else {
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_const_ptrs_[const_off + r] = static_cast<const void*>(rec_raw[r]);
            }
            rec_c = (R > 0u) ? (workspace.stage_const_ptrs_.data() + const_off) : nullptr;
            const_off += R;
        }

        return cheetah_plan_verify(plan_.get(), buffer_bytes, orig_c, rec_c,
                                   workspace.data(), workspace.size());
    }

    template <detail::ContiguousPointerRange OrigRange, detail::ContiguousPointerRange RecRange>
    Result locate(size_t buffer_bytes,
                  const OrigRange& original_data,
                  const RecRange& recovery_data,
                  ErrorReport* out_report,
                  Workspace& workspace) const noexcept {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        const size_t K = original_count();
        const size_t R = recovery_count();
        const detail::RangeElemPtr<OrigRange>* orig_raw = nullptr;
        const detail::RangeElemPtr<RecRange>* rec_raw = nullptr;
        size_t orig_sz = 0u, rec_sz = 0u;
        if (!detail::extract_range_view(original_data, orig_raw, orig_sz) ||
            !detail::extract_range_view(recovery_data, rec_raw, rec_sz) ||
            orig_sz != K || rec_sz != R) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if (out_report != nullptr && is_valid_buffer_size_cpp(buffer_bytes)) {
            const bool staged_overlap =
                (!detail::kIsDirectConstVoidRange<OrigRange> &&
                 detail::report_overlaps_caller_array(
                     out_report, orig_raw, K * sizeof(detail::RangeElemPtr<OrigRange>))) ||
                (!detail::kIsDirectConstVoidRange<RecRange> && R > 0u &&
                 detail::report_overlaps_caller_array(
                     out_report, rec_raw, R * sizeof(detail::RangeElemPtr<RecRange>)));
            if (staged_overlap) {
                size_t dummy_sd = 0u, dummy_sp = 0u;
                bool dummy_complete = false;
                return resolve_report_array_overlap(
                    out_report, buffer_bytes, orig_raw, K, rec_raw, R,
                    /*is_dest_only=*/false, dummy_sd, dummy_sp, dummy_complete);
            }
        }
        {
            detail::RawSpan staged_spans[2]{};
            size_t n_staged = 0u;
            if constexpr (!detail::kIsDirectConstVoidRange<OrigRange>) {
                staged_spans[n_staged++] = {orig_raw, K * sizeof(detail::RangeElemPtr<OrigRange>)};
            }
            if constexpr (!detail::kIsDirectConstVoidRange<RecRange>) {
                if (R > 0u) {
                    staged_spans[n_staged++] = {rec_raw, R * sizeof(detail::RangeElemPtr<RecRange>)};
                }
            }
            if (n_staged > 0u && is_valid_buffer_size_cpp(buffer_bytes) &&
                detail::span_overlaps_any(workspace.data(), workspace.size(), staged_spans, n_staged)) {
                Result st = CHEETAH_SUCCESS;
                if (resolve_correct_staged_overlap(
                        buffer_bytes, orig_raw, K, rec_raw, R,
                        static_cast<void* const*>(nullptr), 0u,
                        static_cast<void* const*>(nullptr), 0u,
                        /*locate_only=*/true, /*correct_all=*/false,
                        out_report, workspace, st)) {
                    return st;
                }
            }
        }
        const size_t need_const =
            (detail::kIsDirectConstVoidRange<OrigRange> ? 0u : K) +
            (detail::kIsDirectConstVoidRange<RecRange> ? 0u : R);
        if (need_const > 0u && !workspace.ensure_pointer_staging_noexcept(need_const, 0u)) {
            return CHEETAH_OUT_OF_MEMORY;
        }

        size_t const_off = 0u;
        const void* const* orig_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<OrigRange>) {
            orig_c = orig_raw;
        } else {
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_const_ptrs_[const_off + i] = static_cast<const void*>(orig_raw[i]);
            }
            orig_c = workspace.stage_const_ptrs_.data() + const_off;
            const_off += K;
        }

        const void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<RecRange>) {
            rec_c = rec_raw;
        } else {
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_const_ptrs_[const_off + r] = static_cast<const void*>(rec_raw[r]);
            }
            rec_c = (R > 0u) ? (workspace.stage_const_ptrs_.data() + const_off) : nullptr;
            const_off += R;
        }

        return cheetah_plan_locate(plan_.get(), buffer_bytes, orig_c, rec_c,
                                   out_report, workspace.data(), workspace.size());
    }

    // C++20 contiguous range overload for DATA_ONLY (accepts read-only recovery_data range!).
    // `recovered_original` may be empty (or nullptr) whenever no original shards are erased.
    template <detail::ContiguousMutPointerRange OrigRange,
              detail::ContiguousPointerRange RecRange,
              detail::OptionalMutPointerRange OutOrigRange>
    Result correct(size_t buffer_bytes,
                   const OrigRange& original_data,
                   const RecRange& recovery_data,
                   const OutOrigRange& recovered_original,
                   ErrorReport* out_report,
                   Workspace& workspace) const noexcept {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        if (!is_valid_buffer_size_cpp(buffer_bytes)) return CHEETAH_INVALID_SIZE;
        const size_t K = original_count();
        const size_t R = recovery_count();
        const detail::RangeElemPtr<OrigRange>* orig_raw = nullptr;
        const detail::RangeElemPtr<RecRange>* rec_raw = nullptr;
        size_t orig_sz = 0u, rec_sz = 0u;
        if (!detail::extract_range_view(original_data, orig_raw, orig_sz) ||
            !detail::extract_range_view(recovery_data, rec_raw, rec_sz) ||
            orig_sz != K || rec_sz != R) {
            return CHEETAH_INVALID_ARGUMENT;
        }

        size_t out_orig_sz = 0u;
        constexpr bool kOutOrigIsNull = std::is_same_v<std::remove_cvref_t<OutOrigRange>, std::nullptr_t>;
        using OutOrigPtrT = detail::OptionalRangeElemPtr_t<OutOrigRange>;
        const OutOrigPtrT* out_orig_raw = nullptr;
        if constexpr (!kOutOrigIsNull) {
            if (!detail::extract_range_view(recovered_original, out_orig_raw, out_orig_sz) ||
                (out_orig_sz != 0u && out_orig_sz != K)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }

        // Guard caller backing pointer tables against `out_report` / `error_indices` WITHOUT
        // dereferencing any destination element (covers s > R, R == 0, and staged typed ranges).
        if (out_report != nullptr) {
            bool dest_overlap = false;
            bool in_overlap = false;
            if constexpr (!kOutOrigIsNull) {
                if (out_orig_sz == K &&
                    detail::report_overlaps_caller_array(
                        out_report, out_orig_raw, out_orig_sz * sizeof(OutOrigPtrT))) {
                    dest_overlap = true;
                }
            }
            if (!detail::kIsDirectMutVoidRange<OrigRange> &&
                detail::report_overlaps_caller_array(
                    out_report, orig_raw, K * sizeof(detail::RangeElemPtr<OrigRange>))) {
                in_overlap = true;
            }
            if (!in_overlap && !detail::kIsDirectConstVoidRange<RecRange> && R > 0u &&
                detail::report_overlaps_caller_array(
                    out_report, rec_raw, R * sizeof(detail::RangeElemPtr<RecRange>))) {
                in_overlap = true;
            }
            if (in_overlap || dest_overlap) {
                size_t dummy_sd = 0u, dummy_sp = 0u;
                bool dummy_complete = false;
                return resolve_report_array_overlap(
                    out_report, buffer_bytes, orig_raw, K, rec_raw, R,
                    /*is_dest_only=*/!in_overlap, dummy_sd, dummy_sp, dummy_complete);
            }
        }

        size_t s_D = 0u;
        size_t s_P = 0u;
        for (size_t i = 0u; i < K; ++i) {
            if (orig_raw[i] == nullptr) ++s_D;
        }
        if (s_D <= R) {
            for (size_t r = 0u; r < R; ++r) {
                if (rec_raw[r] == nullptr) ++s_P;
            }
        }
        const bool eras_within_cap = (s_D <= R) && (s_D + s_P <= R);
        const bool has_erased_d = (out_orig_sz == K) && (s_D > 0u) && eras_within_cap;
        bool stage_out_orig = false;
        if constexpr (!kOutOrigIsNull) {
            stage_out_orig = has_erased_d && !detail::kIsDirectMutVoidRange<OutOrigRange>;
        }
        {
            detail::RawSpan staged_spans[3]{};
            size_t n_staged = 0u;
            if constexpr (!detail::kIsDirectMutVoidRange<OrigRange>) {
                staged_spans[n_staged++] = {orig_raw, K * sizeof(detail::RangeElemPtr<OrigRange>)};
            }
            if constexpr (!detail::kIsDirectConstVoidRange<RecRange>) {
                if (R > 0u) {
                    staged_spans[n_staged++] = {rec_raw, R * sizeof(detail::RangeElemPtr<RecRange>)};
                }
            }
            if constexpr (!kOutOrigIsNull) {
                if (stage_out_orig) {
                    staged_spans[n_staged++] = {out_orig_raw, K * sizeof(OutOrigPtrT)};
                }
            }
            if (n_staged > 0u) {
                bool arr_overlap = detail::span_overlaps_any(
                    workspace.data(), workspace.size(), staged_spans, n_staged);
                if (!arr_overlap && R > 0u && eras_within_cap) {
                    for (size_t i = 0u; i < K; ++i) {
                        if (orig_raw[i] != nullptr) {
                            if (detail::span_overlaps_any(orig_raw[i], buffer_bytes, staged_spans, n_staged)) {
                                arr_overlap = true;
                                break;
                            }
                        } else if (has_erased_d) {
                            if constexpr (!kOutOrigIsNull) {
                                if (detail::span_overlaps_any(out_orig_raw[i], buffer_bytes, staged_spans, n_staged)) {
                                    arr_overlap = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (arr_overlap) {
                    Result st = CHEETAH_SUCCESS;
                    if (resolve_correct_staged_overlap(
                            buffer_bytes, orig_raw, K, rec_raw, R,
                            out_orig_raw, out_orig_sz,
                            static_cast<void* const*>(nullptr), 0u,
                            /*locate_only=*/false, /*correct_all=*/false,
                            out_report, workspace, st)) {
                        return st;
                    }
                }
            }
        }
        const size_t need_const = detail::kIsDirectConstVoidRange<RecRange> ? 0u : R;
        const size_t need_mut =
            (detail::kIsDirectMutVoidRange<OrigRange> ? 0u : K) +
            (stage_out_orig ? K : 0u);
        if ((need_const > 0u || need_mut > 0u) &&
            !workspace.ensure_pointer_staging_noexcept(need_const, need_mut)) {
            return CHEETAH_OUT_OF_MEMORY;
        }

        size_t mut_off = 0u;
        void* const* orig_c = nullptr;
        if constexpr (detail::kIsDirectMutVoidRange<OrigRange>) {
            orig_c = orig_raw;
        } else {
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_mut_ptrs_[mut_off + i] = static_cast<void*>(orig_raw[i]);
            }
            orig_c = workspace.stage_mut_ptrs_.data() + mut_off;
            mut_off += K;
        }

        const void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<RecRange>) {
            rec_c = rec_raw;
        } else {
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_const_ptrs_[r] = static_cast<const void*>(rec_raw[r]);
            }
            rec_c = (R > 0u) ? workspace.stage_const_ptrs_.data() : nullptr;
        }

        void* const* out_orig_c = nullptr;
        if constexpr (!kOutOrigIsNull) {
            if (has_erased_d) {
                if constexpr (detail::kIsDirectMutVoidRange<OutOrigRange>) {
                    out_orig_c = out_orig_raw;
                } else {
                    for (size_t i = 0u; i < K; ++i) {
                        workspace.stage_mut_ptrs_[mut_off + i] =
                            (orig_c[i] == nullptr) ? static_cast<void*>(out_orig_raw[i]) : nullptr;
                    }
                    out_orig_c = workspace.stage_mut_ptrs_.data() + mut_off;
                    mut_off += K;
                }
            }
        }

        return cheetah_plan_correct(plan_.get(), buffer_bytes, orig_c,
                                    const_cast<void* const*>(rec_c), out_orig_c, nullptr,
                                    CHEETAH_CORRECT_DATA_ONLY, out_report,
                                    workspace.data(), workspace.size());
    }

    // C++20 contiguous range overload for full correct() (DATA_ONLY / ALL / LOCATE_ONLY).
    // Optional destination ranges may be empty (or nullptr) whenever unused by mode/erasures;
    // ignored destination entries are never read or staged.
    template <detail::ContiguousMutPointerRange OrigRange,
              detail::ContiguousMutPointerRange RecRange,
              detail::OptionalMutPointerRange OutOrigRange,
              detail::OptionalMutPointerRange OutRecRange>
    Result correct(size_t buffer_bytes,
                   const OrigRange& original_data,
                   const RecRange& recovery_data,
                   const OutOrigRange& recovered_original,
                   const OutRecRange& recovered_recovery,
                   uint32_t correct_flags,
                   ErrorReport* out_report,
                   Workspace& workspace) const noexcept {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        if (!is_valid_buffer_size_cpp(buffer_bytes)) return CHEETAH_INVALID_SIZE;
        if ((correct_flags & ~uint32_t{3u}) != 0u) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        const size_t K = original_count();
        const size_t R = recovery_count();
        const detail::RangeElemPtr<OrigRange>* orig_raw = nullptr;
        const detail::RangeElemPtr<RecRange>* rec_raw = nullptr;
        size_t orig_sz = 0u, rec_sz = 0u;
        if (!detail::extract_range_view(original_data, orig_raw, orig_sz) ||
            !detail::extract_range_view(recovery_data, rec_raw, rec_sz) ||
            orig_sz != K || rec_sz != R) {
            return CHEETAH_INVALID_ARGUMENT;
        }

        size_t out_orig_sz = 0u;
        constexpr bool kOutOrigIsNull = std::is_same_v<std::remove_cvref_t<OutOrigRange>, std::nullptr_t>;
        using OutOrigPtrT = detail::OptionalRangeElemPtr_t<OutOrigRange>;
        const OutOrigPtrT* out_orig_raw = nullptr;
        if constexpr (!kOutOrigIsNull) {
            if (!detail::extract_range_view(recovered_original, out_orig_raw, out_orig_sz) ||
                (out_orig_sz != 0u && out_orig_sz != K)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }

        size_t out_rec_sz = 0u;
        constexpr bool kOutRecIsNull = std::is_same_v<std::remove_cvref_t<OutRecRange>, std::nullptr_t>;
        using OutRecPtrT = detail::OptionalRangeElemPtr_t<OutRecRange>;
        const OutRecPtrT* out_rec_raw = nullptr;
        if constexpr (!kOutRecIsNull) {
            if (!detail::extract_range_view(recovered_recovery, out_rec_raw, out_rec_sz) ||
                (out_rec_sz != 0u && out_rec_sz != R)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }

        const bool locate_only = (correct_flags & CHEETAH_CORRECT_LOCATE_ONLY) != 0u;
        const bool correct_all = (correct_flags & CHEETAH_CORRECT_ALL) != 0u;

        // Guard caller backing pointer tables against `out_report` / `error_indices` WITHOUT
        // dereferencing any destination element (covers s > R, R == 0, and staged typed ranges).
        if (out_report != nullptr) {
            bool orig_dest_overlap = false;
            bool rec_dest_overlap = false;
            bool in_overlap = false;
            if (!locate_only) {
                if constexpr (!kOutOrigIsNull) {
                    if (out_orig_sz == K &&
                        detail::report_overlaps_caller_array(
                            out_report, out_orig_raw, out_orig_sz * sizeof(OutOrigPtrT))) {
                        orig_dest_overlap = true;
                    }
                }
                if constexpr (!kOutRecIsNull) {
                    if (correct_all && out_rec_sz == R && R > 0u &&
                        detail::report_overlaps_caller_array(
                            out_report, out_rec_raw, out_rec_sz * sizeof(OutRecPtrT))) {
                        rec_dest_overlap = true;
                    }
                }
            }
            if (!detail::kIsDirectMutVoidRange<OrigRange> &&
                detail::report_overlaps_caller_array(
                    out_report, orig_raw, K * sizeof(detail::RangeElemPtr<OrigRange>))) {
                in_overlap = true;
            }
            if (!in_overlap && !detail::kIsDirectMutVoidRange<RecRange> && R > 0u &&
                detail::report_overlaps_caller_array(
                    out_report, rec_raw, R * sizeof(detail::RangeElemPtr<RecRange>))) {
                in_overlap = true;
            }
            if (in_overlap || orig_dest_overlap || rec_dest_overlap) {
                size_t ov_sd = 0u, ov_sp = 0u;
                bool counts_complete = false;
                const Result st = resolve_report_array_overlap(
                    out_report, buffer_bytes, orig_raw, K, rec_raw, R,
                    /*is_dest_only=*/!in_overlap, ov_sd, ov_sp, counts_complete);
                if (st != CHEETAH_INVALID_ARGUMENT) {
                    return st;
                }
                // Match C Step-6 order (shard_ec.cpp): ONLY when both survivor loops completed
                // cleanly (so `ov_sd + ov_sp` is exact, preserving cheetah.h:511-521 unread
                // destination guarantee) and s <= R with s_D > 0, erased original destination
                // alignment runs before checking the parity destination table overlap.
                if constexpr (!kOutOrigIsNull) {
                    if (counts_complete && !in_overlap && !orig_dest_overlap && rec_dest_overlap &&
                        ov_sd > 0u && ov_sd + ov_sp <= R && out_orig_sz == K) {
                        for (size_t i = 0u; i < K; ++i) {
                            if (orig_raw[i] == nullptr) {
                                if (out_orig_raw[i] == nullptr) {
                                    return CHEETAH_INVALID_ARGUMENT;
                                }
                                if (!detail::cpp_span_valid(out_orig_raw[i], buffer_bytes)) {
                                    return CHEETAH_INVALID_ARGUMENT;
                                }
                            }
                        }
                    }
                }
                return CHEETAH_INVALID_ARGUMENT;
            }
        }

        size_t s_D = 0u;
        size_t s_P = 0u;
        const bool may_need_out_orig = !locate_only && (out_orig_sz == K);
        const bool may_need_out_rec = !locate_only && correct_all && (out_rec_sz == R);
        for (size_t i = 0u; i < K; ++i) {
            if (orig_raw[i] == nullptr) ++s_D;
        }
        if (s_D <= R) {
            for (size_t r = 0u; r < R; ++r) {
                if (rec_raw[r] == nullptr) ++s_P;
            }
        }
        const bool eras_within_cap = (s_D <= R) && (s_D + s_P <= R);
        const bool has_erased_d = may_need_out_orig && eras_within_cap && (s_D > 0u);
        const bool has_erased_p = may_need_out_rec && eras_within_cap && (s_P > 0u);

        bool stage_out_orig = false;
        bool stage_out_rec = false;
        if constexpr (!kOutOrigIsNull) {
            stage_out_orig = has_erased_d && !detail::kIsDirectMutVoidRange<OutOrigRange>;
        }
        if constexpr (!kOutRecIsNull) {
            stage_out_rec = has_erased_p && !detail::kIsDirectMutVoidRange<OutRecRange>;
        }
        {
            detail::RawSpan staged_spans[4]{};
            size_t n_staged = 0u;
            if constexpr (!detail::kIsDirectMutVoidRange<OrigRange>) {
                staged_spans[n_staged++] = {orig_raw, K * sizeof(detail::RangeElemPtr<OrigRange>)};
            }
            if constexpr (!detail::kIsDirectMutVoidRange<RecRange>) {
                if (R > 0u) {
                    staged_spans[n_staged++] = {rec_raw, R * sizeof(detail::RangeElemPtr<RecRange>)};
                }
            }
            if constexpr (!kOutOrigIsNull) {
                if (stage_out_orig) {
                    staged_spans[n_staged++] = {out_orig_raw, K * sizeof(OutOrigPtrT)};
                }
            }
            if constexpr (!kOutRecIsNull) {
                if (stage_out_rec) {
                    staged_spans[n_staged++] = {out_rec_raw, R * sizeof(OutRecPtrT)};
                }
            }
            if (n_staged > 0u) {
                bool arr_overlap = detail::span_overlaps_any(
                    workspace.data(), workspace.size(), staged_spans, n_staged);
                if (!arr_overlap && !locate_only && R > 0u && eras_within_cap) {
                    for (size_t i = 0u; i < K; ++i) {
                        if (orig_raw[i] != nullptr) {
                            if (detail::span_overlaps_any(orig_raw[i], buffer_bytes, staged_spans, n_staged)) {
                                arr_overlap = true;
                                break;
                            }
                        } else if (has_erased_d) {
                            if constexpr (!kOutOrigIsNull) {
                                if (detail::span_overlaps_any(out_orig_raw[i], buffer_bytes, staged_spans, n_staged)) {
                                    arr_overlap = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (!arr_overlap && correct_all) {
                        for (size_t r = 0u; r < R; ++r) {
                            if (rec_raw[r] != nullptr) {
                                if (detail::span_overlaps_any(rec_raw[r], buffer_bytes, staged_spans, n_staged)) {
                                    arr_overlap = true;
                                    break;
                                }
                            } else if (has_erased_p) {
                                if constexpr (!kOutRecIsNull) {
                                    if (detail::span_overlaps_any(out_rec_raw[r], buffer_bytes, staged_spans, n_staged)) {
                                        arr_overlap = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if (arr_overlap) {
                    Result st = CHEETAH_SUCCESS;
                    if (resolve_correct_staged_overlap(
                            buffer_bytes, orig_raw, K, rec_raw, R,
                            out_orig_raw, out_orig_sz,
                            out_rec_raw, out_rec_sz,
                            locate_only, correct_all,
                            out_report, workspace, st)) {
                        return st;
                    }
                }
            }
        }
        const size_t need_mut =
            (detail::kIsDirectMutVoidRange<OrigRange> ? 0u : K) +
            (detail::kIsDirectMutVoidRange<RecRange> ? 0u : R) +
            (stage_out_orig ? K : 0u) +
            (stage_out_rec ? R : 0u);
        if (need_mut > 0u && !workspace.ensure_pointer_staging_noexcept(0u, need_mut)) {
            return CHEETAH_OUT_OF_MEMORY;
        }

        size_t mut_off = 0u;
        void* const* orig_c = nullptr;
        if constexpr (detail::kIsDirectMutVoidRange<OrigRange>) {
            orig_c = orig_raw;
        } else {
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_mut_ptrs_[mut_off + i] = static_cast<void*>(orig_raw[i]);
            }
            orig_c = workspace.stage_mut_ptrs_.data() + mut_off;
            mut_off += K;
        }

        void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectMutVoidRange<RecRange>) {
            rec_c = rec_raw;
        } else {
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_mut_ptrs_[mut_off + r] = static_cast<void*>(rec_raw[r]);
            }
            rec_c = (R > 0u) ? (workspace.stage_mut_ptrs_.data() + mut_off) : nullptr;
            mut_off += R;
        }

        void* const* out_orig_c = nullptr;
        if constexpr (!kOutOrigIsNull) {
            if (has_erased_d) {
                if constexpr (detail::kIsDirectMutVoidRange<OutOrigRange>) {
                    out_orig_c = out_orig_raw;
                } else {
                    for (size_t i = 0u; i < K; ++i) {
                        workspace.stage_mut_ptrs_[mut_off + i] =
                            (orig_c[i] == nullptr) ? static_cast<void*>(out_orig_raw[i]) : nullptr;
                    }
                    out_orig_c = workspace.stage_mut_ptrs_.data() + mut_off;
                    mut_off += K;
                }
            }
        }

        void* const* out_rec_c = nullptr;
        if constexpr (!kOutRecIsNull) {
            if (has_erased_p) {
                if constexpr (detail::kIsDirectMutVoidRange<OutRecRange>) {
                    out_rec_c = out_rec_raw;
                } else {
                    for (size_t r = 0u; r < R; ++r) {
                        workspace.stage_mut_ptrs_[mut_off + r] =
                            (rec_c[r] == nullptr) ? static_cast<void*>(out_rec_raw[r]) : nullptr;
                    }
                    out_rec_c = (R > 0u) ? (workspace.stage_mut_ptrs_.data() + mut_off) : nullptr;
                    mut_off += R;
                }
            }
        }

        return cheetah_plan_correct(plan_.get(), buffer_bytes, orig_c, rec_c,
                                    out_orig_c, out_rec_c, correct_flags, out_report,
                                    workspace.data(), workspace.size());
    }

    // CHEETAH_1.1 incremental parity update methods (raw pointer + C++20 contiguous range overloads).
    template <typename RecPtr>
        requires detail::RawPointerArg<RecPtr, void* const*>
    Result update_parity(size_t buffer_bytes,
                         uint32_t original_index,
                         const void* old_data,
                         const void* new_data,
                         RecPtr&& recovery_data,
                         Workspace& workspace) const noexcept {
        return cheetah_plan_update_parity(
            plan_.get(), buffer_bytes, original_index, old_data, new_data,
            static_cast<void* const*>(recovery_data), workspace.data(), workspace.size());
    }

    Result update_parity(size_t buffer_bytes,
                         uint32_t original_index,
                         const void* old_data,
                         const void* new_data,
                         void* const* recovery_data) const noexcept {
        return cheetah_plan_update_parity(
            plan_.get(), buffer_bytes, original_index, old_data, new_data,
            recovery_data, nullptr, 0u);
    }

    template <detail::ContiguousMutPointerRange RecRange>
    Result update_parity(size_t buffer_bytes,
                         uint32_t original_index,
                         const void* old_data,
                         const void* new_data,
                         const RecRange& recovery_data,
                         Workspace& workspace) const noexcept {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        if (!is_valid_buffer_size_cpp(buffer_bytes)) return CHEETAH_INVALID_SIZE;
        const size_t R = recovery_count();
        const detail::RangeElemPtr<RecRange>* rec_raw = nullptr;
        size_t rec_sz = 0u;
        if (!detail::extract_range_view(recovery_data, rec_raw, rec_sz) || rec_sz != R) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if constexpr (detail::kIsDirectMutVoidRange<RecRange>) {
            return cheetah_plan_update_parity(
                plan_.get(), buffer_bytes, original_index, old_data, new_data,
                rec_raw, workspace.data(), workspace.size());
        } else {
            ParityUpdate single{};
            single.struct_size = sizeof(ParityUpdate);
            single.original_index = original_index;
            single.kind = CHEETAH_UPDATE_REPLACE;
            single.old_data = old_data;
            single.new_data = new_data;
            single.delta = nullptr;
            if (R > 0u && check_update_staged_rec_overlap(buffer_bytes, rec_raw, R, workspace)) {
                return resolve_update_staged_overlap(buffer_bytes, 1u, &single, rec_raw, R, workspace);
            }
            if (R > 0u && !workspace.ensure_pointer_staging_noexcept(0u, R)) {
                return CHEETAH_OUT_OF_MEMORY;
            }
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_mut_ptrs_[r] = static_cast<void*>(rec_raw[r]);
            }
            void* const* rec_c = (R > 0u) ? workspace.stage_mut_ptrs_.data() : nullptr;
            return cheetah_plan_update_parity(
                plan_.get(), buffer_bytes, original_index, old_data, new_data,
                rec_c, workspace.data(), workspace.size());
        }
    }

    template <typename RecPtr>
        requires detail::RawPointerArg<RecPtr, void* const*>
    Result update_parity_delta(size_t buffer_bytes,
                               uint32_t original_index,
                               const void* delta,
                               RecPtr&& recovery_data,
                               Workspace& workspace) const noexcept {
        return cheetah_plan_update_parity_delta(
            plan_.get(), buffer_bytes, original_index, delta,
            static_cast<void* const*>(recovery_data), workspace.data(), workspace.size());
    }

    Result update_parity_delta(size_t buffer_bytes,
                               uint32_t original_index,
                               const void* delta,
                               void* const* recovery_data) const noexcept {
        return cheetah_plan_update_parity_delta(
            plan_.get(), buffer_bytes, original_index, delta,
            recovery_data, nullptr, 0u);
    }

    template <detail::ContiguousMutPointerRange RecRange>
    Result update_parity_delta(size_t buffer_bytes,
                               uint32_t original_index,
                               const void* delta,
                               const RecRange& recovery_data,
                               Workspace& workspace) const noexcept {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        if (!is_valid_buffer_size_cpp(buffer_bytes)) return CHEETAH_INVALID_SIZE;
        const size_t R = recovery_count();
        const detail::RangeElemPtr<RecRange>* rec_raw = nullptr;
        size_t rec_sz = 0u;
        if (!detail::extract_range_view(recovery_data, rec_raw, rec_sz) || rec_sz != R) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if constexpr (detail::kIsDirectMutVoidRange<RecRange>) {
            return cheetah_plan_update_parity_delta(
                plan_.get(), buffer_bytes, original_index, delta,
                rec_raw, workspace.data(), workspace.size());
        } else {
            ParityUpdate single{};
            single.struct_size = sizeof(ParityUpdate);
            single.original_index = original_index;
            single.kind = CHEETAH_UPDATE_DELTA;
            single.old_data = nullptr;
            single.new_data = nullptr;
            single.delta = delta;
            if (R > 0u && check_update_staged_rec_overlap(buffer_bytes, rec_raw, R, workspace)) {
                return resolve_update_staged_overlap(buffer_bytes, 1u, &single, rec_raw, R, workspace);
            }
            if (R > 0u && !workspace.ensure_pointer_staging_noexcept(0u, R)) {
                return CHEETAH_OUT_OF_MEMORY;
            }
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_mut_ptrs_[r] = static_cast<void*>(rec_raw[r]);
            }
            void* const* rec_c = (R > 0u) ? workspace.stage_mut_ptrs_.data() : nullptr;
            return cheetah_plan_update_parity_delta(
                plan_.get(), buffer_bytes, original_index, delta,
                rec_c, workspace.data(), workspace.size());
        }
    }

    template <typename RecPtr>
        requires detail::RawPointerArg<RecPtr, void* const*>
    Result update_parity_batch(size_t buffer_bytes,
                               uint32_t num_updates,
                               const ParityUpdate* updates,
                               RecPtr&& recovery_data,
                               Workspace& workspace) const noexcept {
        return cheetah_plan_update_parity_batch(
            plan_.get(), buffer_bytes, num_updates, updates,
            static_cast<void* const*>(recovery_data), workspace.data(), workspace.size());
    }

    template <detail::ContiguousMutPointerRange RecRange>
    Result update_parity_batch(size_t buffer_bytes,
                               uint32_t num_updates,
                               const ParityUpdate* updates,
                               const RecRange& recovery_data,
                               Workspace& workspace) const noexcept {
        if (!plan_) return CHEETAH_INVALID_ARGUMENT;
        if (!is_valid_buffer_size_cpp(buffer_bytes)) return CHEETAH_INVALID_SIZE;
        const size_t R = recovery_count();
        const detail::RangeElemPtr<RecRange>* rec_raw = nullptr;
        size_t rec_sz = 0u;
        if (!detail::extract_range_view(recovery_data, rec_raw, rec_sz) || rec_sz != R) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        if constexpr (detail::kIsDirectMutVoidRange<RecRange>) {
            return cheetah_plan_update_parity_batch(
                plan_.get(), buffer_bytes, num_updates, updates,
                rec_raw, workspace.data(), workspace.size());
        } else {
            if (R > 0u && check_update_staged_rec_overlap(buffer_bytes, rec_raw, R, workspace)) {
                return resolve_update_staged_overlap(
                    buffer_bytes, num_updates, updates, rec_raw, R, workspace);
            }
            if (R > 0u && !workspace.ensure_pointer_staging_noexcept(0u, R)) {
                return CHEETAH_OUT_OF_MEMORY;
            }
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_mut_ptrs_[r] = static_cast<void*>(rec_raw[r]);
            }
            void* const* rec_c = (R > 0u) ? workspace.stage_mut_ptrs_.data() : nullptr;
            return cheetah_plan_update_parity_batch(
                plan_.get(), buffer_bytes, num_updates, updates,
                rec_c, workspace.data(), workspace.size());
        }
    }

private:
    template <typename RecPtrT>
    static bool check_update_staged_rec_overlap(size_t buffer_bytes,
                                                const RecPtrT* rec_raw,
                                                size_t R,
                                                const Workspace& workspace) noexcept {
        if (R == 0u || rec_raw == nullptr) return false;
        const detail::RawSpan staged_spans[1] = {{rec_raw, R * sizeof(RecPtrT)}};
        if (detail::span_overlaps_any(workspace.data(), workspace.size(), staged_spans, 1u)) {
            return true;
        }
        for (size_t r = 0u; r < R; ++r) {
            if (detail::span_overlaps_any(rec_raw[r], buffer_bytes, staged_spans, 1u)) {
                return true;
            }
        }
        return false;
    }

    template <typename RecPtrT>
    Result resolve_update_staged_overlap(size_t buffer_bytes,
                                         uint32_t num_updates,
                                         const ParityUpdate* updates,
                                         const RecPtrT* rec_raw,
                                         size_t R,
                                         const Workspace& workspace) const noexcept {
        const size_t g = granularity();
        if (g == 0u || buffer_bytes == 0u || buffer_bytes > (std::numeric_limits<size_t>::max() / 4u) ||
            (buffer_bytes % g) != 0u) {
            return CHEETAH_INVALID_SIZE;
        }
        const size_t K = original_count();
        if (num_updates > K) return CHEETAH_INVALID_ARGUMENT;
        if (num_updates == 0u) {
            for (size_t r = 0u; r < R; ++r) {
                if (rec_raw[r] == nullptr || !detail::cpp_span_valid(rec_raw[r], buffer_bytes)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            }
            if (!workspace.data() && workspace.size() > 0u) return CHEETAH_INVALID_ARGUMENT;
            if (workspace.data() != nullptr && !detail::cpp_aligned64(workspace.data())) {
                return CHEETAH_BAD_ALIGNMENT;
            }
            if (workspace.data() != nullptr && !detail::cpp_span_valid(workspace.data(), workspace.size())) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            // When num_updates == 0, recovery_data is not written and workspace is unused.
            return CHEETAH_SUCCESS;
        }
        if (!updates ||
            static_cast<size_t>(num_updates) > (std::numeric_limits<size_t>::max() / sizeof(ParityUpdate)) ||
            !detail::cpp_span_valid(updates, static_cast<size_t>(num_updates) * sizeof(ParityUpdate))) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        for (uint32_t u = 0u; u < num_updates; ++u) {
            const ParityUpdate& d = updates[u];
            if (d.struct_size != sizeof(ParityUpdate) || d.flags != 0u || d.reserved != 0u) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            if (d.original_index >= K || (u > 0u && d.original_index <= updates[u - 1u].original_index)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_REPLACE)) {
                if (!d.old_data || !d.new_data || d.delta != nullptr ||
                    !detail::cpp_span_valid(d.old_data, buffer_bytes) ||
                    !detail::cpp_span_valid(d.new_data, buffer_bytes)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            } else if (d.kind == static_cast<uint32_t>(CHEETAH_UPDATE_DELTA)) {
                if (!d.delta || d.old_data != nullptr || d.new_data != nullptr ||
                    !detail::cpp_span_valid(d.delta, buffer_bytes)) {
                    return CHEETAH_INVALID_ARGUMENT;
                }
            } else {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        for (size_t r = 0u; r < R; ++r) {
            if (rec_raw[r] == nullptr || !detail::cpp_span_valid(rec_raw[r], buffer_bytes)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        const size_t req_ws = update_workspace_bytes(buffer_bytes, num_updates);
        if (req_ws > 0u) {
            if (!workspace.data() || workspace.size() < req_ws) return CHEETAH_WORKSPACE_TOO_SMALL;
            if (!detail::cpp_aligned64(workspace.data())) return CHEETAH_BAD_ALIGNMENT;
            if (!detail::cpp_span_valid(workspace.data(), workspace.size())) return CHEETAH_INVALID_ARGUMENT;
        } else {
            if (!workspace.data() && workspace.size() > 0u) return CHEETAH_INVALID_ARGUMENT;
            if (workspace.data() != nullptr && !detail::cpp_aligned64(workspace.data())) {
                return CHEETAH_BAD_ALIGNMENT;
            }
            if (workspace.data() != nullptr && !detail::cpp_span_valid(workspace.data(), workspace.size())) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        return CHEETAH_INVALID_ARGUMENT;
    }
    // Cold-path exact status resolvers when a staged typed caller pointer array overlaps
    // `workspace` or writable shard storage (matches C API validation precedence with 0 allocs).
    template <typename OrigPtrT, typename RecPtrT>
    Result resolve_encode_staged_overlap(size_t buffer_bytes,
                                         const OrigPtrT* orig_raw,
                                         size_t K,
                                         const RecPtrT* rec_raw,
                                         size_t R,
                                         const Workspace& workspace) const noexcept {
        const size_t req_ws = workspace_bytes(buffer_bytes);
        if (req_ws == 0u) return CHEETAH_INVALID_SIZE;
        for (size_t i = 0u; i < K; ++i) {
            if (orig_raw[i] == nullptr) return CHEETAH_INVALID_ARGUMENT;
            if (!detail::cpp_span_valid(orig_raw[i], buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
        }
        for (size_t r = 0u; r < R; ++r) {
            if (rec_raw[r] == nullptr) return CHEETAH_INVALID_ARGUMENT;
            if (!detail::cpp_span_valid(rec_raw[r], buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
        }
        if (workspace.data() == nullptr) return CHEETAH_INVALID_ARGUMENT;
        if (!detail::cpp_aligned64(workspace.data())) return CHEETAH_BAD_ALIGNMENT;
        if (!detail::cpp_span_valid(workspace.data(), workspace.size())) return CHEETAH_INVALID_ARGUMENT;
        if (workspace.size() < req_ws) return CHEETAH_WORKSPACE_TOO_SMALL;
        return CHEETAH_INVALID_ARGUMENT;
    }

    template <typename OrigPtrT, typename RecPtrT, typename OutOrigPtrT, typename OutRecPtrT>
    Result resolve_decode_staged_overlap(size_t buffer_bytes,
                                         const OrigPtrT* orig_raw,
                                         size_t K,
                                         const RecPtrT* rec_raw,
                                         size_t R,
                                         const OutOrigPtrT* out_orig_raw,
                                         bool need_out_orig,
                                         const OutRecPtrT* out_rec_raw,
                                         bool need_out_rec,
                                         const Workspace& workspace) const noexcept {
        for (size_t i = 0u; i < K; ++i) {
            if (orig_raw[i] != nullptr) {
                if (!detail::cpp_span_valid(orig_raw[i], buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
            }
        }
        for (size_t r = 0u; r < R; ++r) {
            if (rec_raw[r] != nullptr) {
                if (!detail::cpp_span_valid(rec_raw[r], buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
            }
        }
        if (need_out_orig) {
            if (out_orig_raw == nullptr) return CHEETAH_INVALID_ARGUMENT;
            for (size_t i = 0u; i < K; ++i) {
                if (orig_raw[i] == nullptr) {
                    if (out_orig_raw[i] == nullptr) return CHEETAH_INVALID_ARGUMENT;
                    if (!detail::cpp_span_valid(out_orig_raw[i], buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
        if (need_out_rec) {
            if (out_rec_raw == nullptr) return CHEETAH_INVALID_ARGUMENT;
            for (size_t r = 0u; r < R; ++r) {
                if (rec_raw[r] == nullptr) {
                    if (out_rec_raw[r] == nullptr) return CHEETAH_INVALID_ARGUMENT;
                    if (!detail::cpp_span_valid(out_rec_raw[r], buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
                }
            }
        }
        const size_t req_ws = workspace_bytes(buffer_bytes);
        if (req_ws == 0u) return CHEETAH_INVALID_SIZE;
        if (workspace.data() == nullptr) return CHEETAH_INVALID_ARGUMENT;
        if (!detail::cpp_aligned64(workspace.data())) return CHEETAH_BAD_ALIGNMENT;
        if (!detail::cpp_span_valid(workspace.data(), workspace.size())) return CHEETAH_INVALID_ARGUMENT;
        if (workspace.size() < req_ws) return CHEETAH_WORKSPACE_TOO_SMALL;
        return CHEETAH_INVALID_ARGUMENT;
    }

    template <typename OrigPtrT, typename RecPtrT>
    Result resolve_verify_staged_overlap(size_t buffer_bytes,
                                         const OrigPtrT* orig_raw,
                                         size_t K,
                                         const RecPtrT* rec_raw,
                                         size_t R,
                                         const Workspace& workspace) const noexcept {
        for (size_t i = 0u; i < K; ++i) {
            if (orig_raw[i] == nullptr) return CHEETAH_INVALID_ARGUMENT;
            if (!detail::cpp_span_valid(orig_raw[i], buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
        }
        for (size_t r = 0u; r < R; ++r) {
            if (rec_raw[r] == nullptr) return CHEETAH_INVALID_ARGUMENT;
            if (!detail::cpp_span_valid(rec_raw[r], buffer_bytes)) return CHEETAH_INVALID_ARGUMENT;
        }
        const size_t req_ws = verify_workspace_bytes(buffer_bytes);
        if (!detail::cpp_aligned64(workspace.data())) return CHEETAH_BAD_ALIGNMENT;
        if (!detail::cpp_span_valid(workspace.data(), workspace.size())) return CHEETAH_INVALID_ARGUMENT;
        if (workspace.size() < req_ws) return CHEETAH_WORKSPACE_TOO_SMALL;
        return CHEETAH_INVALID_ARGUMENT;
    }

    template <typename OrigPtrT, typename RecPtrT, typename OutOrigPtrT, typename OutRecPtrT>
    bool resolve_correct_staged_overlap(size_t buffer_bytes,
                                        const OrigPtrT* orig_raw,
                                        size_t K,
                                        const RecPtrT* rec_raw,
                                        size_t R,
                                        const OutOrigPtrT* out_orig_raw,
                                        size_t out_orig_sz,
                                        const OutRecPtrT* out_rec_raw,
                                        size_t out_rec_sz,
                                        bool locate_only,
                                        bool correct_all,
                                        const ErrorReport* out_report,
                                        const Workspace& workspace,
                                        Result& out_status) const noexcept {
        // Step 4: report validation
        if (out_report != nullptr) {
            if (!detail::cpp_span_valid(out_report, sizeof(ErrorReport)) ||
                out_report->struct_size != static_cast<uint32_t>(sizeof(ErrorReport))) {
                out_status = CHEETAH_INVALID_ARGUMENT;
                return true;
            }
            if (out_report->max_locations > 0u) {
                if (out_report->error_indices == nullptr) {
                    out_status = CHEETAH_INVALID_ARGUMENT;
                    return true;
                }
                const size_t max_loc = static_cast<size_t>(out_report->max_locations);
                if (max_loc > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
                    out_status = CHEETAH_INVALID_ARGUMENT;
                    return true;
                }
                const size_t idx_bytes = max_loc * sizeof(uint32_t);
                if (!detail::cpp_span_valid(out_report->error_indices, idx_bytes) ||
                    detail::cpp_spans_overlap(out_report, sizeof(ErrorReport),
                                              out_report->error_indices, idx_bytes)) {
                    out_status = CHEETAH_INVALID_ARGUMENT;
                    return true;
                }
            }
        }
        // Step 5: R == 0 path (shard_ec.cpp:7769-7803)
        if (R == 0u) {
            for (size_t i = 0u; i < K; ++i) {
                if (orig_raw[i] != nullptr) {
                    if (!detail::cpp_span_valid(orig_raw[i], buffer_bytes)) {
                        out_status = CHEETAH_INVALID_ARGUMENT;
                        return true;
                    }
                }
            }
            if (workspace.data() != nullptr && !detail::cpp_aligned64(workspace.data())) {
                out_status = CHEETAH_BAD_ALIGNMENT;
                return true;
            }
            out_status = CHEETAH_INVALID_ARGUMENT;
            return true;
        }
        // Step 5/7 guard: if correct_workspace_bytes == 0, defer to C for UNSUPPORTED / INVALID_SIZE.
        const size_t req_ws = correct_workspace_bytes(buffer_bytes);
        if (req_ws == 0u) {
            return false;
        }
        // Step 6: surviving shards & erasure count
        size_t s_D = 0u;
        size_t s_P = 0u;
        for (size_t i = 0u; i < K; ++i) {
            if (orig_raw[i] == nullptr) {
                ++s_D;
            } else if (!detail::cpp_span_valid(orig_raw[i], buffer_bytes)) {
                out_status = CHEETAH_INVALID_ARGUMENT;
                return true;
            }
        }
        for (size_t r = 0u; r < R; ++r) {
            if (rec_raw[r] == nullptr) {
                ++s_P;
            } else if (!detail::cpp_span_valid(rec_raw[r], buffer_bytes)) {
                out_status = CHEETAH_INVALID_ARGUMENT;
                return true;
            }
        }
        if (s_D + s_P > R) {
            // Defer to C so s > R writes failure report and returns CHEETAH_NEED_MORE_DATA.
            return false;
        }
        if (!locate_only) {
            if (s_D > 0u) {
                if (out_orig_raw == nullptr || out_orig_sz != K) {
                    out_status = CHEETAH_INVALID_ARGUMENT;
                    return true;
                }
                for (size_t i = 0u; i < K; ++i) {
                    if (orig_raw[i] == nullptr) {
                        if (out_orig_raw[i] == nullptr) {
                            out_status = CHEETAH_INVALID_ARGUMENT;
                            return true;
                        }
                        if (!detail::cpp_span_valid(out_orig_raw[i], buffer_bytes)) {
                            out_status = CHEETAH_INVALID_ARGUMENT;
                            return true;
                        }
                    }
                }
            }
            if (correct_all && s_P > 0u) {
                if (out_rec_raw == nullptr || out_rec_sz != R) {
                    out_status = CHEETAH_INVALID_ARGUMENT;
                    return true;
                }
                for (size_t r = 0u; r < R; ++r) {
                    if (rec_raw[r] == nullptr) {
                        if (out_rec_raw[r] == nullptr) {
                            out_status = CHEETAH_INVALID_ARGUMENT;
                            return true;
                        }
                        if (!detail::cpp_span_valid(out_rec_raw[r], buffer_bytes)) {
                            out_status = CHEETAH_INVALID_ARGUMENT;
                            return true;
                        }
                    }
                }
            }
        }
        // Step 7: workspace checks
        if (workspace.data() == nullptr) {
            out_status = CHEETAH_INVALID_ARGUMENT;
            return true;
        }
        if (!detail::cpp_aligned64(workspace.data())) {
            out_status = CHEETAH_BAD_ALIGNMENT;
            return true;
        }
        if (!detail::cpp_span_valid(workspace.data(), workspace.size())) {
            out_status = CHEETAH_INVALID_ARGUMENT;
            return true;
        }
        if (workspace.size() < req_ws) {
            out_status = CHEETAH_WORKSPACE_TOO_SMALL;
            return true;
        }
        out_status = CHEETAH_INVALID_ARGUMENT;
        return true;
    }

    // Cold-path exact status resolver when `out_report` / `error_indices` overlaps a caller
    // backing pointer array: returns Step 4/5/6 precedence directly with ZERO staging allocs.
    template <typename OrigPtrT, typename RecPtrT>
    Result resolve_report_array_overlap(const ErrorReport* out_report,
                                        size_t buffer_bytes,
                                        const OrigPtrT* orig_raw,
                                        size_t K,
                                        const RecPtrT* rec_raw,
                                        size_t R,
                                        bool is_dest_only,
                                        size_t& out_sd,
                                        size_t& out_sp,
                                        bool& out_counts_complete) const noexcept {
        out_sd = 0u;
        out_sp = 0u;
        out_counts_complete = false;
        if (out_report != nullptr && out_report->max_locations > 0u) {
            if (out_report->error_indices == nullptr) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            const size_t max_loc = static_cast<size_t>(out_report->max_locations);
            if (max_loc > std::numeric_limits<size_t>::max() / sizeof(uint32_t)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
            const size_t idx_bytes = max_loc * sizeof(uint32_t);
            if (!detail::cpp_span_valid(out_report->error_indices, idx_bytes) ||
                detail::cpp_spans_overlap(out_report, sizeof(ErrorReport),
                                          out_report->error_indices, idx_bytes)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        for (size_t i = 0u; i < K; ++i) {
            if (orig_raw[i] == nullptr) {
                ++out_sd;
            } else if (!detail::cpp_span_valid(orig_raw[i], buffer_bytes)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        if (R == 0u) {
            return (out_sd == 0u && is_dest_only) ? CHEETAH_UNSUPPORTED : CHEETAH_INVALID_ARGUMENT;
        }
        for (size_t r = 0u; r < R; ++r) {
            if (rec_raw[r] == nullptr) {
                ++out_sp;
            } else if (!detail::cpp_span_valid(rec_raw[r], buffer_bytes)) {
                return CHEETAH_INVALID_ARGUMENT;
            }
        }
        out_counts_complete = true;
        return CHEETAH_INVALID_ARGUMENT;
    }

    bool is_valid_buffer_size_cpp(size_t buffer_bytes) const noexcept {
        const size_t g = granularity();
        return g > 0u &&
               buffer_bytes > 0u &&
               buffer_bytes <= (std::numeric_limits<size_t>::max() / size_t{4u}) &&
               (buffer_bytes % g) == 0u;
    }

    void validate_workspace_query_common(size_t buffer_bytes) const {
        if (!plan_) {
            throw std::logic_error("cheetah::Codec is empty or moved-from");
        }
        if (!is_valid_buffer_size_cpp(buffer_bytes)) {
            throw std::invalid_argument(
                "cheetah::Codec: buffer_bytes must be > 0, <= SIZE_MAX/4, and a multiple of plan granularity()");
        }
    }

    void validate_verify_workspace_query(size_t buffer_bytes) const {
        validate_workspace_query_common(buffer_bytes);
        if (recovery_count() == 0u) {
            throw std::runtime_error("cheetah::Codec: verify requires recovery_count > 0");
        }
    }

    size_t validate_correct_workspace_query(size_t buffer_bytes) const {
        validate_workspace_query_common(buffer_bytes);
        if (recovery_count() == 0u) {
            throw std::runtime_error("cheetah::Codec: locate/correct requires recovery_count > 0");
        }
        const size_t req = correct_workspace_bytes(buffer_bytes);
        if (req == 0u) {
            throw std::runtime_error(
                "cheetah::Codec: plan does not support correct or workspace size overflowed");
        }
        return req;
    }

    struct PlanDeleter {
        void operator()(CheetahPlan* p) const noexcept {
            cheetah_plan_destroy(p);
        }
    };

    std::unique_ptr<CheetahPlan, PlanDeleter> plan_;
};

}  // namespace cheetah
