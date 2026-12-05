#pragma once

// Factory for Cheetah's portable multi-ISA codec backends (Scalar, SSSE3,
// AVX2 without GFNI, and ARM NEON). Compiled with ZERO non-baseline SIMD flags.

#include <cstdint>
#include <memory>

#include "cheetah.h"
#include "fafft/codec_api.hpp"
#include "portable_kernels.hpp"

namespace fafft::portable {

// Return the PortableKernelTable for a resolved non-GFNI ISA.
// Returns nullptr if `isa` is unsupported on this architecture/build.
const PortableKernelTable* get_portable_kernels_for_isa(CheetahCpuIsa isa) noexcept;

// Instantiate a wire-exact IErasureCodec for any engine family using the
// specified portable ISA kernel table (Scalar / SSSE3 / AVX2 / NEON).
std::unique_ptr<IErasureCodec> make_portable_codec(const ScheduleConfig& sc,
                                                   uint8_t variant_tag,
                                                   CheetahCpuIsa isa);

}  // namespace fafft::portable
