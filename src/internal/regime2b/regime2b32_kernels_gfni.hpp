#pragma once

// Isolated VEX AVX2 + VEX GFNI leaf kernel getter for PhiLCH32.
// Compiled with -mavx2 -mgfni -mbmi -mbmi2 -mpopcnt -mno-avx512* -fno-exceptions
// in regime2b32_kernels_gfni.cpp (zero STL, zero COMDATs, zero EVEX, zero YMM spills).

#include "regime2b/r2b32_kernel_table.hpp"
