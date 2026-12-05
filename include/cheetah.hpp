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

#include "cheetah.h"

namespace cheetah {

namespace detail {
template <typename R>
concept ContiguousPointerRange = requires(const R& r) {
    { std::data(r) };
    { std::size(r) } -> std::convertible_to<size_t>;
} && std::is_pointer_v<std::remove_cvref_t<decltype(*std::data(std::declval<const R&>()))>>;

template <typename R>
concept ContiguousMutPointerRange =
    ContiguousPointerRange<R> &&
    !std::is_const_v<std::remove_pointer_t<
        std::remove_cvref_t<decltype(*std::data(std::declval<const R&>()))>>>;
}  // namespace detail

using Result = CheetahResult;
using Engine = CheetahEngine;
using CpuIsa = CheetahCpuIsa;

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
          size_(std::exchange(other.size_, 0u)) {}

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = std::exchange(other.ptr_, nullptr);
            size_ = std::exchange(other.size_, 0u);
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

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0u;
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

    [[nodiscard]] Workspace make_workspace(size_t buffer_bytes) const {
        return Workspace(workspace_bytes(buffer_bytes));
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

    // C++20 contiguous range overloads (accepts std::vector<uint8_t*>, std::vector<const uint8_t*>,
    // std::array<...>, std::span<...>, etc.).
    template <detail::ContiguousPointerRange OrigRange, detail::ContiguousMutPointerRange RecRange>
    Result encode(size_t buffer_bytes,
                  const OrigRange& original_data,
                  const RecRange& recovery_data,
                  Workspace& workspace) const noexcept {
        if (std::size(original_data) != original_count() ||
            std::size(recovery_data) != recovery_count()) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return cheetah_plan_encode(
            plan_.get(), buffer_bytes,
            reinterpret_cast<const void* const*>(std::data(original_data)),
            reinterpret_cast<void* const*>(
                const_cast<std::remove_cvref_t<decltype(*std::data(recovery_data))>*>(
                    std::data(recovery_data))),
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
        if (std::size(original_data) != original_count() ||
            std::size(recovery_data) != recovery_count() ||
            std::size(recovered_original) != original_count()) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return cheetah_plan_decode(
            plan_.get(), buffer_bytes,
            reinterpret_cast<const void* const*>(std::data(original_data)),
            reinterpret_cast<const void* const*>(std::data(recovery_data)),
            reinterpret_cast<void* const*>(
                const_cast<std::remove_cvref_t<decltype(*std::data(recovered_original))>*>(
                    std::data(recovered_original))),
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
        if (std::size(original_data) != original_count() ||
            std::size(recovery_data) != recovery_count() ||
            std::size(recovered_original) != original_count() ||
            std::size(recovered_recovery) != recovery_count()) {
            return CHEETAH_INVALID_ARGUMENT;
        }
        return cheetah_plan_decode_ex(
            plan_.get(), buffer_bytes,
            reinterpret_cast<const void* const*>(std::data(original_data)),
            reinterpret_cast<const void* const*>(std::data(recovery_data)),
            reinterpret_cast<void* const*>(
                const_cast<std::remove_cvref_t<decltype(*std::data(recovered_original))>*>(
                    std::data(recovered_original))),
            reinterpret_cast<void* const*>(
                const_cast<std::remove_cvref_t<decltype(*std::data(recovered_recovery))>*>(
                    std::data(recovered_recovery))),
            CHEETAH_DECODE_ALL,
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
