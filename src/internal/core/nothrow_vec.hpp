#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <type_traits>
#include <utility>

namespace cheetah_core {

template <typename T>
inline constexpr bool kNothrowVecElement =
    std::is_trivially_copyable_v<T> &&
    std::is_trivially_copy_constructible_v<T> &&
    std::is_trivially_destructible_v<T> &&
    std::is_nothrow_default_constructible_v<T> &&
    std::is_nothrow_copy_constructible_v<T> &&
    std::is_nothrow_copy_assignable_v<T> &&
    (alignof(T) <= alignof(std::max_align_t));

// Non-throwing trivially-copyable dynamic array backed by std::malloc/std::realloc/std::free.
// Never invokes throwing ::operator new or std::allocator, returning bool on OOM.
template <typename T>
    requires kNothrowVecElement<T>
class NothrowVec {
    static_assert(kNothrowVecElement<T>,
                  "NothrowVec requires trivially-copyable, trivially-destructible, "
                  "nothrow-default/copy element type with alignment <= max_align_t");

public:
    NothrowVec() noexcept = default;

    ~NothrowVec() noexcept {
        std::free(data_);
    }

    NothrowVec(const NothrowVec&) = delete;
    NothrowVec& operator=(const NothrowVec&) = delete;

    NothrowVec(NothrowVec&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0u)),
          cap_(std::exchange(other.cap_, 0u)) {}

    NothrowVec& operator=(NothrowVec&& other) noexcept {
        if (this != &other) {
            std::free(data_);
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0u);
            cap_ = std::exchange(other.cap_, 0u);
        }
        return *this;
    }

    [[nodiscard]] bool try_reserve(size_t want_cap) noexcept {
        if (want_cap <= cap_) {
            return true;
        }
        if (want_cap > std::numeric_limits<size_t>::max() / sizeof(T)) {
            return false;
        }
        void* next = std::realloc(data_, want_cap * sizeof(T));
        if (!next) {
            return false;
        }
        data_ = static_cast<T*>(next);
        cap_ = want_cap;
        return true;
    }

    [[nodiscard]] bool try_resize(size_t new_size) noexcept {
        if (new_size > cap_) {
            if (!try_reserve(new_size)) {
                return false;
            }
        }
        if (new_size > size_) {
            if constexpr (std::is_trivial_v<T>) {
                std::memset(static_cast<void*>(data_ + size_), 0, (new_size - size_) * sizeof(T));
            } else {
                for (size_t i = size_; i < new_size; ++i) {
                    ::new (static_cast<void*>(data_ + i)) T();
                }
            }
        }
        size_ = new_size;
        return true;
    }

    [[nodiscard]] bool try_assign(size_t new_size, const T& val) noexcept {
        const T val_copy(val);
        if (new_size > cap_) {
            if (!try_reserve(new_size)) {
                return false;
            }
        }
        for (size_t i = 0u; i < new_size; ++i) {
            ::new (static_cast<void*>(data_ + i)) T(val_copy);
        }
        size_ = new_size;
        return true;
    }

    [[nodiscard]] bool try_push_back(const T& val) noexcept {
        const T val_copy(val);
        if (size_ == cap_) {
            const size_t next_cap =
                (cap_ == 0u)
                    ? size_t{8u}
                    : ((cap_ <= std::numeric_limits<size_t>::max() / 2u) ? (cap_ * 2u) : (cap_ + 1u));
            if (next_cap <= cap_ || !try_reserve(next_cap)) {
                return false;
            }
        }
        ::new (static_cast<void*>(data_ + size_)) T(val_copy);
        ++size_;
        return true;
    }

    [[nodiscard]] bool copy_from(const NothrowVec& other) noexcept {
        if (this == &other) {
            return true;
        }
        return copy_from_span(other.data_, other.size_);
    }

    [[nodiscard]] bool copy_from_span(const T* src, size_t n) noexcept {
        if (n == 0u) {
            size_ = 0u;
            return true;
        }
        if (!src) {
            return false;
        }
        std::ptrdiff_t self_byte_off = -1;
        if (data_ != nullptr) {
            const uintptr_t s_addr = reinterpret_cast<uintptr_t>(src);
            const uintptr_t d_addr = reinterpret_cast<uintptr_t>(data_);
            if (s_addr >= d_addr && (s_addr - d_addr) < cap_ * sizeof(T)) {
                if ((s_addr - d_addr) + n * sizeof(T) > size_ * sizeof(T)) {
                    return false;
                }
                self_byte_off = static_cast<std::ptrdiff_t>(s_addr - d_addr);
            }
        }
        if (n > cap_) {
            if (!try_reserve(n)) {
                return false;
            }
        }
        const void* eff_src =
            (self_byte_off >= 0)
                ? static_cast<const void*>(reinterpret_cast<const uint8_t*>(data_) + self_byte_off)
                : static_cast<const void*>(src);
        std::memmove(static_cast<void*>(data_), eff_src, n * sizeof(T));
        size_ = n;
        return true;
    }

    [[nodiscard]] bool copy_from_span(std::span<const T> sp) noexcept {
        return copy_from_span(sp.data(), sp.size());
    }

    void clear() noexcept { size_ = 0u; }

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t capacity() const noexcept { return cap_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0u; }
    [[nodiscard]] std::span<T> span() noexcept { return {data_, size_}; }
    [[nodiscard]] std::span<const T> span() const noexcept { return {data_, size_}; }

    T& operator[](size_t i) noexcept { return data_[i]; }
    const T& operator[](size_t i) const noexcept { return data_[i]; }

    T* begin() noexcept { return data_; }
    T* end() noexcept { return data_ + size_; }
    const T* begin() const noexcept { return data_; }
    const T* end() const noexcept { return data_ + size_; }

private:
    T* data_ = nullptr;
    size_t size_ = 0u;
    size_t cap_ = 0u;
};

}  // namespace cheetah_core
