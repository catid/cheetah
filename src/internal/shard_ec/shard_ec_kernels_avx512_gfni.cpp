#if defined(CHEETAH_HAS_AVX512_GFNI) && (defined(__x86_64__) || defined(_M_X64))
#include "shard_ec_kernels.hpp"
namespace cheetah_core::shard_ec {
const ShardECKernelTable& get_shard_ec_kernels_avx512_gfni() noexcept {
    static const ShardECKernelTable kTable = []() {
        ShardECKernelTable t = get_shard_ec_kernels_gfni();
        t.isa_name = "AVX512_GFNI";
        return t;
    }();
    return kTable;
}
}  // namespace cheetah_core::shard_ec
#endif
