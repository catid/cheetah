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
    (std::is_same_v<std::remove_cv_t<std::remove_pointer_t<P>>, void> ||
     std::is_same_v<std::remove_cv_t<std::remove_pointer_t<P>>, uint8_t> ||
     std::is_same_v<std::remove_cv_t<std::remove_pointer_t<P>>, char> ||
     std::is_same_v<std::remove_cv_t<std::remove_pointer_t<P>>, unsigned char> ||
     std::is_same_v<std::remove_cv_t<std::remove_pointer_t<P>>, std::byte>);

template <typename R>
using RangeElemPtr = std::remove_cvref_t<decltype(*std::data(std::declval<const R&>()))>;

template <typename R>
concept ContiguousPointerRange = requires(const R& r) {
    { std::data(r) };
    { std::size(r) } -> std::convertible_to<size_t>;
} && ByteOrVoidPointer<RangeElemPtr<R>>;

template <typename R>
concept ContiguousMutPointerRange =
    ContiguousPointerRange<R> &&
    !std::is_const_v<std::remove_pointer_t<RangeElemPtr<R>>>;

template <typename R>
inline constexpr bool kIsDirectConstVoidRange =
    std::is_same_v<RangeElemPtr<R>, const void*> || std::is_same_v<RangeElemPtr<R>, void*>;

template <typename R>
inline constexpr bool kIsDirectMutVoidRange =
    std::is_same_v<RangeElemPtr<R>, void*>;
}  // namespace detail

using Result = CheetahResult;
using Engine = CheetahEngine;
using CpuIsa = CheetahCpuIsa;
using ErrorReport = CheetahErrorReport;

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
        reset();
        if (bytes == 0u) return;
        void* p = cheetah_alloc_aligned(bytes);
        if (!p) {
            throw std::bad_alloc();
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

// ============================================================================
// RAII Reusable Reed-Solomon Codec (Zero Hot-Path Heap Allocations)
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

    [[nodiscard]] Workspace make_workspace(size_t buffer_bytes) const {
        Workspace ws(workspace_bytes(buffer_bytes));
        const size_t total =
            static_cast<size_t>(original_count()) + static_cast<size_t>(recovery_count());
        ws.reserve_pointer_staging(total, total);
        return ws;
    }

    [[nodiscard]] Workspace make_verify_workspace(size_t buffer_bytes) const {
        Workspace ws(verify_workspace_bytes(buffer_bytes));
        const size_t total =
            static_cast<size_t>(original_count()) + static_cast<size_t>(recovery_count());
        ws.reserve_pointer_staging(total, 0u);
        return ws;
    }

    [[nodiscard]] Workspace make_correct_workspace(size_t buffer_bytes) const {
        Workspace ws(correct_workspace_bytes(buffer_bytes));
        const size_t total =
            static_cast<size_t>(original_count()) + static_cast<size_t>(recovery_count());
        ws.reserve_pointer_staging(total, 2u * total);
        return ws;
    }

    // Raw-pointer workspace factories omitting C++ typed-range pointer staging
    // (saves O(N) staging memory at multi-million-shard counts when calling raw-pointer overloads).
    [[nodiscard]] Workspace make_verify_workspace_raw(size_t buffer_bytes) const {
        return Workspace(verify_workspace_bytes(buffer_bytes));
    }

    [[nodiscard]] Workspace make_correct_workspace_raw(size_t buffer_bytes) const {
        return Workspace(correct_workspace_bytes(buffer_bytes));
    }

    // Raw pointer overloads (zero allocations, zero copies).
    Result encode(size_t buffer_bytes,
                  const void* const* original_data,
                  void* const* recovery_data,
                  Workspace& workspace) const noexcept {
        return cheetah_plan_encode(plan_.get(), buffer_bytes, original_data, recovery_data,
                                   workspace.data(), workspace.size());
    }

    Result decode(size_t buffer_bytes,
                  const void* const* original_data,
                  const void* const* recovery_data,
                  void* const* recovered_original,
                  Workspace& workspace) const noexcept {
        return cheetah_plan_decode(plan_.get(), buffer_bytes, original_data, recovery_data,
                                   recovered_original, workspace.data(), workspace.size());
    }

    Result decode_all(size_t buffer_bytes,
                      const void* const* original_data,
                      const void* const* recovery_data,
                      void* const* recovered_original,
                      void* const* recovered_recovery,
                      Workspace& workspace) const noexcept {
        return cheetah_plan_decode_ex(plan_.get(), buffer_bytes, original_data, recovery_data,
                                      recovered_original, recovered_recovery, CHEETAH_DECODE_ALL,
                                      workspace.data(), workspace.size());
    }

    Result verify(size_t buffer_bytes,
                  const void* const* original_data,
                  const void* const* recovery_data,
                  Workspace& workspace) const noexcept {
        return cheetah_plan_verify(plan_.get(), buffer_bytes, original_data, recovery_data,
                                   workspace.data(), workspace.size());
    }

    Result locate(size_t buffer_bytes,
                  const void* const* original_data,
                  const void* const* recovery_data,
                  ErrorReport* out_report,
                  Workspace& workspace) const noexcept {
        return cheetah_plan_locate(plan_.get(), buffer_bytes, original_data, recovery_data,
                                   out_report, workspace.data(), workspace.size());
    }

    // Full raw-pointer errors-and-erasures correction overload.
    Result correct(size_t buffer_bytes,
                   void* const* original_data,
                   void* const* recovery_data,
                   void* const* recovered_original,
                   void* const* recovered_recovery,
                   uint32_t correct_flags,
                   ErrorReport* out_report,
                   Workspace& workspace) const noexcept {
        return cheetah_plan_correct(plan_.get(), buffer_bytes, original_data, recovery_data,
                                    recovered_original, recovered_recovery, correct_flags,
                                    out_report, workspace.data(), workspace.size());
    }

    // DATA_ONLY raw-pointer overload accepting strictly read-only `const void* const* recovery_data`.
    Result correct(size_t buffer_bytes,
                   void* const* original_data,
                   const void* const* recovery_data,
                   void* const* recovered_original,
                   ErrorReport* out_report,
                   Workspace& workspace) const noexcept {
        return cheetah_plan_correct(plan_.get(), buffer_bytes, original_data,
                                    const_cast<void* const*>(recovery_data), recovered_original,
                                    nullptr, CHEETAH_CORRECT_DATA_ONLY, out_report,
                                    workspace.data(), workspace.size());
    }

    // C++20 contiguous range overloads (accepts std::vector/array/span of void*, const void*,
    // uint8_t*, const uint8_t*, char*, const char*, std::byte*, const std::byte*).
    // Direct zero-copy pass-through for void*/const void* ranges; strict-aliasing-safe
    // element-by-element staging into `workspace` (zero hot-path allocs with make_workspace)
    // for byte-pointer ranges.
    template <detail::ContiguousPointerRange OrigRange, detail::ContiguousMutPointerRange RecRange>
    Result encode(size_t buffer_bytes,
                  const OrigRange& original_data,
                  const RecRange& recovery_data,
                  Workspace& workspace) const noexcept {
        const size_t K = original_count();
        const size_t R = recovery_count();
        if (std::size(original_data) != K || std::size(recovery_data) != R) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        const size_t need_const = detail::kIsDirectConstVoidRange<OrigRange> ? 0u : K;
        const size_t need_mut = detail::kIsDirectMutVoidRange<RecRange> ? 0u : R;
        if ((need_const > 0u || need_mut > 0u) &&
            !workspace.ensure_pointer_staging_noexcept(need_const, need_mut)) {
            return CHEETAH_OUT_OF_MEMORY;
        }

        const void* const* orig_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<OrigRange>) {
            orig_c = std::data(original_data);
        } else {
            const auto* src = std::data(original_data);
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_const_ptrs_[i] = static_cast<const void*>(src[i]);
            }
            orig_c = workspace.stage_const_ptrs_.data();
        }

        void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectMutVoidRange<RecRange>) {
            rec_c = std::data(recovery_data);
        } else {
            const auto* src = std::data(recovery_data);
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_mut_ptrs_[r] = static_cast<void*>(src[r]);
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
        const size_t K = original_count();
        const size_t R = recovery_count();
        if (std::size(original_data) != K ||
            std::size(recovery_data) != R ||
            std::size(recovered_original) != K) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        const size_t need_const =
            (detail::kIsDirectConstVoidRange<OrigRange> ? 0u : K) +
            (detail::kIsDirectConstVoidRange<RecRange> ? 0u : R);
        const size_t need_mut = detail::kIsDirectMutVoidRange<OutRange> ? 0u : K;
        if ((need_const > 0u || need_mut > 0u) &&
            !workspace.ensure_pointer_staging_noexcept(need_const, need_mut)) {
            return CHEETAH_OUT_OF_MEMORY;
        }

        size_t const_off = 0u;
        const void* const* orig_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<OrigRange>) {
            orig_c = std::data(original_data);
        } else {
            const auto* src = std::data(original_data);
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_const_ptrs_[const_off + i] = static_cast<const void*>(src[i]);
            }
            orig_c = workspace.stage_const_ptrs_.data() + const_off;
            const_off += K;
        }

        const void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<RecRange>) {
            rec_c = std::data(recovery_data);
        } else {
            const auto* src = std::data(recovery_data);
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_const_ptrs_[const_off + r] = static_cast<const void*>(src[r]);
            }
            rec_c = (R > 0u) ? (workspace.stage_const_ptrs_.data() + const_off) : nullptr;
            const_off += R;
        }

        void* const* out_c = nullptr;
        if constexpr (detail::kIsDirectMutVoidRange<OutRange>) {
            out_c = std::data(recovered_original);
        } else {
            const auto* src = std::data(recovered_original);
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_mut_ptrs_[i] = static_cast<void*>(src[i]);
            }
            out_c = workspace.stage_mut_ptrs_.data();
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
        const size_t K = original_count();
        const size_t R = recovery_count();
        if (std::size(original_data) != K ||
            std::size(recovery_data) != R ||
            std::size(recovered_original) != K ||
            std::size(recovered_recovery) != R) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        const size_t need_const =
            (detail::kIsDirectConstVoidRange<OrigRange> ? 0u : K) +
            (detail::kIsDirectConstVoidRange<RecRange> ? 0u : R);
        const size_t need_mut =
            (detail::kIsDirectMutVoidRange<OutOrigRange> ? 0u : K) +
            (detail::kIsDirectMutVoidRange<OutRecRange> ? 0u : R);
        if ((need_const > 0u || need_mut > 0u) &&
            !workspace.ensure_pointer_staging_noexcept(need_const, need_mut)) {
            return CHEETAH_OUT_OF_MEMORY;
        }

        size_t const_off = 0u;
        const void* const* orig_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<OrigRange>) {
            orig_c = std::data(original_data);
        } else {
            const auto* src = std::data(original_data);
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_const_ptrs_[const_off + i] = static_cast<const void*>(src[i]);
            }
            orig_c = workspace.stage_const_ptrs_.data() + const_off;
            const_off += K;
        }

        const void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<RecRange>) {
            rec_c = std::data(recovery_data);
        } else {
            const auto* src = std::data(recovery_data);
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_const_ptrs_[const_off + r] = static_cast<const void*>(src[r]);
            }
            rec_c = (R > 0u) ? (workspace.stage_const_ptrs_.data() + const_off) : nullptr;
            const_off += R;
        }

        size_t mut_off = 0u;
        void* const* out_orig_c = nullptr;
        if constexpr (detail::kIsDirectMutVoidRange<OutOrigRange>) {
            out_orig_c = std::data(recovered_original);
        } else {
            const auto* src = std::data(recovered_original);
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_mut_ptrs_[mut_off + i] = static_cast<void*>(src[i]);
            }
            out_orig_c = workspace.stage_mut_ptrs_.data() + mut_off;
            mut_off += K;
        }

        void* const* out_rec_c = nullptr;
        if constexpr (detail::kIsDirectMutVoidRange<OutRecRange>) {
            out_rec_c = std::data(recovered_recovery);
        } else {
            const auto* src = std::data(recovered_recovery);
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_mut_ptrs_[mut_off + r] = static_cast<void*>(src[r]);
            }
            out_rec_c = (R > 0u) ? (workspace.stage_mut_ptrs_.data() + mut_off) : nullptr;
            mut_off += R;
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
        const size_t K = original_count();
        const size_t R = recovery_count();
        if (std::size(original_data) != K || std::size(recovery_data) != R) {
            return CHEETAH_INVALID_ARGUMENT;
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
            orig_c = std::data(original_data);
        } else {
            const auto* src = std::data(original_data);
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_const_ptrs_[const_off + i] = static_cast<const void*>(src[i]);
            }
            orig_c = workspace.stage_const_ptrs_.data() + const_off;
            const_off += K;
        }

        const void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<RecRange>) {
            rec_c = std::data(recovery_data);
        } else {
            const auto* src = std::data(recovery_data);
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_const_ptrs_[const_off + r] = static_cast<const void*>(src[r]);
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
        const size_t K = original_count();
        const size_t R = recovery_count();
        if (std::size(original_data) != K || std::size(recovery_data) != R) {
            return CHEETAH_INVALID_ARGUMENT;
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
            orig_c = std::data(original_data);
        } else {
            const auto* src = std::data(original_data);
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_const_ptrs_[const_off + i] = static_cast<const void*>(src[i]);
            }
            orig_c = workspace.stage_const_ptrs_.data() + const_off;
            const_off += K;
        }

        const void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<RecRange>) {
            rec_c = std::data(recovery_data);
        } else {
            const auto* src = std::data(recovery_data);
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_const_ptrs_[const_off + r] = static_cast<const void*>(src[r]);
            }
            rec_c = (R > 0u) ? (workspace.stage_const_ptrs_.data() + const_off) : nullptr;
            const_off += R;
        }

        return cheetah_plan_locate(plan_.get(), buffer_bytes, orig_c, rec_c,
                                   out_report, workspace.data(), workspace.size());
    }

    // C++20 contiguous range overload for DATA_ONLY (accepts read-only recovery_data range!).
    // `recovered_original` may be empty (passed as nullptr) when no original shards are erased.
    template <detail::ContiguousMutPointerRange OrigRange,
              detail::ContiguousPointerRange RecRange,
              detail::ContiguousMutPointerRange OutOrigRange>
    Result correct(size_t buffer_bytes,
                   const OrigRange& original_data,
                   const RecRange& recovery_data,
                   const OutOrigRange& recovered_original,
                   ErrorReport* out_report,
                   Workspace& workspace) const noexcept {
        const size_t K = original_count();
        const size_t R = recovery_count();
        const size_t out_orig_sz = std::size(recovered_original);
        if (std::size(original_data) != K ||
            std::size(recovery_data) != R ||
            (out_orig_sz != 0u && out_orig_sz != K)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        size_t s_D = 0u;
        size_t s_P = 0u;
        if (out_orig_sz == K) {
            const auto* orig_raw = std::data(original_data);
            for (size_t i = 0u; i < K; ++i) {
                if (orig_raw[i] == nullptr) ++s_D;
            }
            if (s_D > 0u && s_D <= R) {
                const auto* rec_raw = std::data(recovery_data);
                for (size_t r = 0u; r < R; ++r) {
                    if (rec_raw[r] == nullptr) ++s_P;
                }
            }
        }
        const bool has_erased_d = (out_orig_sz == K) && (s_D > 0u) && (s_D <= R) && (s_D + s_P <= R);
        const bool stage_out_orig =
            has_erased_d && !detail::kIsDirectMutVoidRange<OutOrigRange>;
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
            orig_c = std::data(original_data);
        } else {
            const auto* src = std::data(original_data);
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_mut_ptrs_[mut_off + i] = static_cast<void*>(src[i]);
            }
            orig_c = workspace.stage_mut_ptrs_.data() + mut_off;
            mut_off += K;
        }

        const void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectConstVoidRange<RecRange>) {
            rec_c = std::data(recovery_data);
        } else {
            const auto* src = std::data(recovery_data);
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_const_ptrs_[r] = static_cast<const void*>(src[r]);
            }
            rec_c = (R > 0u) ? workspace.stage_const_ptrs_.data() : nullptr;
        }

        void* const* out_orig_c = nullptr;
        if (has_erased_d) {
            if constexpr (detail::kIsDirectMutVoidRange<OutOrigRange>) {
                out_orig_c = std::data(recovered_original);
            } else {
                const auto* src = std::data(recovered_original);
                for (size_t i = 0u; i < K; ++i) {
                    workspace.stage_mut_ptrs_[mut_off + i] =
                        (orig_c[i] == nullptr) ? static_cast<void*>(src[i]) : nullptr;
                }
                out_orig_c = workspace.stage_mut_ptrs_.data() + mut_off;
                mut_off += K;
            }
        }

        return cheetah_plan_correct(plan_.get(), buffer_bytes, orig_c,
                                    const_cast<void* const*>(rec_c), out_orig_c, nullptr,
                                    CHEETAH_CORRECT_DATA_ONLY, out_report,
                                    workspace.data(), workspace.size());
    }

    // C++20 contiguous range overload for full correct() (DATA_ONLY / ALL / LOCATE_ONLY).
    // Optional destination ranges may be empty (passed as nullptr) whenever unused by mode/erasures;
    // ignored destination entries are never read or staged.
    template <detail::ContiguousMutPointerRange OrigRange,
              detail::ContiguousMutPointerRange RecRange,
              detail::ContiguousMutPointerRange OutOrigRange,
              detail::ContiguousMutPointerRange OutRecRange>
    Result correct(size_t buffer_bytes,
                   const OrigRange& original_data,
                   const RecRange& recovery_data,
                   const OutOrigRange& recovered_original,
                   const OutRecRange& recovered_recovery,
                   uint32_t correct_flags,
                   ErrorReport* out_report,
                   Workspace& workspace) const noexcept {
        const size_t K = original_count();
        const size_t R = recovery_count();
        const size_t out_orig_sz = std::size(recovered_original);
        const size_t out_rec_sz = std::size(recovered_recovery);
        if (std::size(original_data) != K ||
            std::size(recovery_data) != R ||
            (out_orig_sz != 0u && out_orig_sz != K) ||
            (out_rec_sz != 0u && out_rec_sz != R)) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        const bool valid_flags = (correct_flags & ~uint32_t{3u}) == 0u;
        const bool locate_only = (correct_flags & CHEETAH_CORRECT_LOCATE_ONLY) != 0u;
        const bool correct_all = (correct_flags & CHEETAH_CORRECT_ALL) != 0u;

        size_t s_D = 0u;
        size_t s_P = 0u;
        const bool may_need_out_orig = valid_flags && !locate_only && (out_orig_sz == K);
        const bool may_need_out_rec = valid_flags && !locate_only && correct_all && (out_rec_sz == R);
        if (may_need_out_orig || may_need_out_rec) {
            const auto* orig_raw = std::data(original_data);
            for (size_t i = 0u; i < K; ++i) {
                if (orig_raw[i] == nullptr) ++s_D;
            }
            if (s_D <= R) {
                const auto* rec_raw = std::data(recovery_data);
                for (size_t r = 0u; r < R; ++r) {
                    if (rec_raw[r] == nullptr) ++s_P;
                }
            }
        }
        const bool eras_within_cap = (s_D <= R) && (s_D + s_P <= R);
        const bool has_erased_d = may_need_out_orig && eras_within_cap && (s_D > 0u);
        const bool has_erased_p = may_need_out_rec && eras_within_cap && (s_P > 0u);

        const bool stage_out_orig =
            has_erased_d && !detail::kIsDirectMutVoidRange<OutOrigRange>;
        const bool stage_out_rec =
            has_erased_p && !detail::kIsDirectMutVoidRange<OutRecRange>;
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
            orig_c = std::data(original_data);
        } else {
            const auto* src = std::data(original_data);
            for (size_t i = 0u; i < K; ++i) {
                workspace.stage_mut_ptrs_[mut_off + i] = static_cast<void*>(src[i]);
            }
            orig_c = workspace.stage_mut_ptrs_.data() + mut_off;
            mut_off += K;
        }

        void* const* rec_c = nullptr;
        if constexpr (detail::kIsDirectMutVoidRange<RecRange>) {
            rec_c = std::data(recovery_data);
        } else {
            const auto* src = std::data(recovery_data);
            for (size_t r = 0u; r < R; ++r) {
                workspace.stage_mut_ptrs_[mut_off + r] = static_cast<void*>(src[r]);
            }
            rec_c = (R > 0u) ? (workspace.stage_mut_ptrs_.data() + mut_off) : nullptr;
            mut_off += R;
        }

        void* const* out_orig_c = nullptr;
        if (has_erased_d) {
            if constexpr (detail::kIsDirectMutVoidRange<OutOrigRange>) {
                out_orig_c = std::data(recovered_original);
            } else {
                const auto* src = std::data(recovered_original);
                for (size_t i = 0u; i < K; ++i) {
                    workspace.stage_mut_ptrs_[mut_off + i] =
                        (orig_c[i] == nullptr) ? static_cast<void*>(src[i]) : nullptr;
                }
                out_orig_c = workspace.stage_mut_ptrs_.data() + mut_off;
                mut_off += K;
            }
        }

        void* const* out_rec_c = nullptr;
        if (has_erased_p) {
            if constexpr (detail::kIsDirectMutVoidRange<OutRecRange>) {
                out_rec_c = std::data(recovered_recovery);
            } else {
                const auto* src = std::data(recovered_recovery);
                for (size_t r = 0u; r < R; ++r) {
                    workspace.stage_mut_ptrs_[mut_off + r] =
                        (rec_c[r] == nullptr) ? static_cast<void*>(src[r]) : nullptr;
                }
                out_rec_c = (R > 0u) ? (workspace.stage_mut_ptrs_.data() + mut_off) : nullptr;
                mut_off += R;
            }
        }

        return cheetah_plan_correct(plan_.get(), buffer_bytes, orig_c, rec_c,
                                    out_orig_c, out_rec_c, correct_flags, out_report,
                                    workspace.data(), workspace.size());
    }

private:
    struct PlanDeleter {
        void operator()(CheetahPlan* p) const noexcept {
            cheetah_plan_destroy(p);
        }
    };

    std::unique_ptr<CheetahPlan, PlanDeleter> plan_;
};

}  // namespace cheetah
