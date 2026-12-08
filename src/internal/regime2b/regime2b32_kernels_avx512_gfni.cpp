#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
#include "r2b32_kernel_table.hpp"
namespace cheetah_core::r2b32 {
const R2B32KernelTable& r2b32_kernels_avx512_gfni() noexcept {
    static const R2B32KernelTable kTable = []() {
        R2B32KernelTable t = r2b32_kernels_avx2_gfni();
        t.isa_name = "AVX512_GFNI";
        return t;
    }();
    return kTable;
}
}  // namespace cheetah_core::r2b32
#endif
