#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace cheetah_core {

// Non-throwing trivially-copyable dynamic array backed by std::malloc/std::realloc/std::free.
// Never invokes throwing ::operator new or std::allocator, returning bool on OOM.
template <typename T>
class NothrowVec {
    static_assert(std::is_trivially_copyable_v<T>,
                  "NothrowVec requires trivially copyable element type");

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
            std::memset(static_cast<void*>(data_ + size_), 0, (new_size - size_) * sizeof(T));
        }
        size_ = new_size;
        return true;
    }

    [[nodiscard]] bool try_assign(size_t new_size, const T& val) noexcept {
        if (new_size > cap_) {
            if (!try_reserve(new_size)) {
                return false;
            }
        }
        size_ = new_size;
        for (size_t i = 0u; i < new_size; ++i) {
            data_[i] = val;
        }
        return true;
    }

    [[nodiscard]] bool try_push_back(const T& val) noexcept {
        if (size_ == cap_) {
            const size_t next_cap =
                (cap_ == 0u)
                    ? size_t{8u}
                    : ((cap_ <= std::numeric_limits<size_t>::max() / 2u) ? (cap_ * 2u) : (cap_ + 1u));
            if (next_cap <= cap_ || !try_reserve(next_cap)) {
                return false;
            }
        }
        data_[size_++] = val;
        return true;
    }

    [[nodiscard]] bool copy_from(const NothrowVec& other) noexcept {
        if (this == &other) {
            return true;
        }
        if (other.size_ == 0u) {
            size_ = 0u;
            return true;
        }
        if (!try_reserve(other.size_)) {
            return false;
        }
        std::memcpy(static_cast<void*>(data_), static_cast<const void*>(other.data_),
                    other.size_ * sizeof(T));
        size_ = other.size_;
        return true;
    }

    [[nodiscard]] bool copy_from_span(const T* src, size_t n) noexcept {
        if (n == 0u) {
            size_ = 0u;
            return true;
        }
        if (!src || !try_reserve(n)) {
            return false;
        }
        std::memcpy(static_cast<void*>(data_), static_cast<const void*>(src), n * sizeof(T));
        size_ = n;
        return true;
    }

    void clear() noexcept { size_ = 0u; }

    [[nodiscard]] T* data() noexcept { return data_; }
    [[nodiscard]] const T* data() const noexcept { return data_; }
    [[nodiscard]] size_t size() const noexcept { return size_; }
    [[nodiscard]] size_t capacity() const noexcept { return cap_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0u; }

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
