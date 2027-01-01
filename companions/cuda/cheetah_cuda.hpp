#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace cheetah_cuda {
enum class Kernel { shared, constant, bitslice, fused, split, tma };
struct Result {
    bool decodable;
    std::vector<unsigned> errors; // sorted, excludes caller-declared erasures
};

// Plan owns scratch for one stream at a time. All stripe arguments are aligned
// device buffers of (k+r)*bytes, data shards followed by parity shards.
// Keep the creation device current. Exceptions signal argument or CUDA errors.
class Plan {
    struct Impl;
    std::unique_ptr<Impl> p;

  public:
    Plan(unsigned k, unsigned r, unsigned bytes, Kernel kernel = Kernel::shared);
    ~Plan();
    // Enqueue only. Synchronize the stream before consuming output on the host.
    void encode(void* stripe, cudaStream_t stream = nullptr);
    // Optional device residual receives r*bytes of encoded parity XOR received parity.
    // Stripe, residual and mismatch must be disjoint. Use 16-byte alignment
    // for stripe and residual and 4-byte alignment for mismatch.
    // The device flag is 0 on a valid stripe, nonzero otherwise.
    void verify(const void* stripe, unsigned* mismatch, void* residual = nullptr,
                cudaStream_t stream = nullptr);

    // Synchronous. Erased slots must be addressable and may contain arbitrary bytes.
    // Recover accepts s <= r. Locate/correct guarantee s + 2e <= min(64,r).
    bool recover(void* stripe, const std::vector<unsigned>& erased, cudaStream_t stream = nullptr);
    Result locate(const void* stripe, const std::vector<unsigned>& erased = {},
                  cudaStream_t stream = nullptr);
    Result correct(void* stripe, const std::vector<unsigned>& erased = {}, cudaStream_t stream = nullptr);
};
} // namespace cheetah_cuda
