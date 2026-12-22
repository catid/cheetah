// Pure WebAssembly SIMD128 leaf kernels (-msimd128 -fno-exceptions -fno-rtti).
// ZERO STL headers -> ZERO COMDAT symbol poisoning, ZERO float ops!

#if defined(__wasm__) && (defined(CHEETAH_HAS_WASM_SIMD128) || defined(__wasm_simd128__))

#if !defined(__wasm_simd128__)
# error "src/internal/portable/kernels_wasm_simd128.cpp must be compiled with -msimd128"
#endif

#define CHEETAH_PK_IMPL_WASM_SIMD128 1
#include "vec_ops_wasm_simd128.hpp"
#include "portable_kernels_template.hpp"

namespace cheetah_core::portable {

const PortableKernelTable& get_portable_kernels_wasm_simd128() noexcept {
    return PortableKernelImpl<WasmSimd128Ops>::portable_table();
}

void gf8_mac_rmw_4out_wasm_simd128(uint8_t* const dsts[4], uint32_t num_dst,
                                   const uint8_t* const* srcs, uint32_t num_src,
                                   const uint8_t* row_major_mat, bool row0_is_ones, size_t len) noexcept {
    PortableKernelImpl<WasmSimd128Ops>::gf8_mac_rmw_4out(
        dsts, num_dst, srcs, num_src, row_major_mat, row0_is_ones, len);
}

}  // namespace cheetah_core::portable

namespace cheetah_core::shard_ec {

const ShardECKernelTable& get_shard_ec_kernels_wasm_simd128() noexcept {
    return PortableKernelImpl<WasmSimd128Ops>::shard_ec_table();
}

}  // namespace cheetah_core::shard_ec

#endif  // defined(__wasm__)
