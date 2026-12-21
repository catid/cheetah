#pragma once

// Factory for Cheetah's portable multi-ISA codec backends (Scalar, SSSE3,
// AVX2 without GFNI, and ARM NEON). Compiled with ZERO non-baseline SIMD flags.

#include <cstdint>
#include <memory>

#include "cheetah.h"
#include "core/codec_api.hpp"
#include "portable_kernels.hpp"

namespace cheetah_core::portable {

// Return the PortableKernelTable for a resolved non-GFNI ISA.
// Returns nullptr if `isa` is unsupported on this architecture/build.
const PortableKernelTable* get_portable_kernels_for_isa(CheetahCpuIsa isa) noexcept;

// Instantiate a wire-exact IErasureCodec for any engine family using the
// specified portable ISA kernel table (Scalar / SSSE3 / AVX2 / NEON).
std::unique_ptr<IErasureCodec> make_portable_codec(const ScheduleConfig& sc,
                                                   CheetahCpuIsa isa,
                                                   bool* out_oom = nullptr,
                                                   bool* out_invalid = nullptr);

}  // namespace cheetah_core::portable
