// Pure portable C++20 Scalar leaf kernels (ZERO SIMD flags, ZERO STL, ZERO COMDAT).

#include "vec_ops_scalar.hpp"
#include "portable_kernels_template.hpp"

namespace fafft::portable {

const PortableKernelTable& get_portable_kernels_scalar() noexcept {
    return PortableKernelImpl<ScalarOps>::portable_table();
}

}  // namespace fafft::portable
