#!/usr/bin/env python3
# Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
# BSD-3-Clause License — see License.md.

"""Zero-dependency x86-64 & ARM64 ELF & Mach-O ISA purity, spill, COMDAT/init_array, Diag-OFF & 30-symbol CHEETAH_2.0/2.1 ABI auditor.

Scope: Audits POSIX ELF (Linux/BSD) and Apple Mach-O (single-arch & universal2) objects and
shared libraries; Windows PE/COFF binaries are outside the scope of this auditor.

Reads the build-configured ``cheetah_isa_manifest.json`` emitted by ``CMakeLists.txt``
(BUG-30) and verifies every object and linked ELF artifact against Cheetah's strict
per-TU ISA isolation and public C ABI contracts (BUG-28, BUG-29, BUG-30):

1. Manifest-driven classification of 100% of ``CMakeFiles/cheetah.dir/**/*.o``
   (supports single-config and Ninja Multi-Config via ``--config``):
   - Zero unclassified object files, zero duplicate tier assignments, zero missing
     manifested objects, zero NEON objects in an x86-64 build.
2. Strict per-tier x86-64 instruction + raw-byte purity (BUG-29):
   - Rejects slim LTO bitcode (``.gnu.lto_*`` / ``.llvm.lto``) and 0-instruction objects.
   - Rejects ``.init_array`` / ``.ctors`` static constructors in all library objects.
   - Rejects executable ``.text`` COMDAT groups and defined ``WEAK``/``UNIQUE`` ``FUNC``
     symbols in every SIMD leaf object.
   - Enforces expanded baseline denylist: zero VEX (0xC4/0xC5), EVEX (0x62), 0F 38/0F 3A,
     SSE3/SSSE3/SSE4/SSE4a/AVX/AVX2/FMA/F16C/GFNI/AVX-512/BMI1/BMI2/LZCNT/POPCNT/
     CMPXCHG16B/AES/VAES/PCLMUL/VPCLMULQDQ/ADX/MOVBE/SHA/RDRND/RDSEED/LAHF/SAHF/
     FSGSBASE/MONITOR/MWAIT (retaining the narrowly verified REP-BSF ``f3 [66] [REX] 0f bc``
     encoding emitted by GCC/Clang ``-mno-bmi`` for nonzero-guarded ``std::countr_zero``).
   - Enforces strict tier ceilings on ``ssse3``, ``avx2``, ``avx2_gfni``, ``avx512``
     (zero GFNI/BMI/POPCNT/FMA/F16C/AVX512CD/VBMI*/VNNI/IFMA/BF16/FP16/VAES/VPCLMULQDQ),
     and ``avx512_gfni`` (zero FMA/F16C/AVX512CD/VBMI*/VNNI/IFMA/BF16/FP16/VAES/VPCLMULQDQ;
     runtime CPUID uniformly gates AVX-512 tiers on ``AVX512F+DQ+BW+VL`` across compilers).
3. Exact 30/30 public C ABI symbol audit (27 CHEETAH_2.0 + 3 CHEETAH_2.1):
   - Cross-checks ``include/cheetah.h`` + ``include/cheetah/scrub.h`` ``CHEETAH_EXPORT`` declarations against
     ``CMakeLists.txt`` ``_cheetah_exported_symbols`` (exact 30 symbols).
   - When ``libcheetah.so`` is present (or ``--require-shared``), verifies dynamic exports
     match 1-to-1 with zero extra/non-``cheetah_*`` exports and zero GNU IFUNC leaks.
4. Hooks-OFF / Pool-Diag-OFF symbol hygiene (auto-detected from ``CMakeCache.txt`` or
   ``--hooks-off``): ensures zero ``pool_diag`` instrumentation symbols when
   ``CHEETAH_ENABLE_POOL_DIAG=OFF``.
5. Linked-ELF verification (``--check-linked-elfs`` / ``--linked-elf``): verifies zero
   SIMD/EVEX leakage outside manifested SIMD leaf functions in linked binaries and ``.so``
   artifacts.

Usage:
    python3 -B tests/audit_isa.py <build_dir> [options]
    python3 -B tests/audit_isa.py --build-dir <build_dir> [options]
    python3 -B tests/audit_isa.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

_REPO_ROOT_DEFAULT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT_DEFAULT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_DEFAULT / "scripts"))
import verify_simd_spills  # type: ignore[import-not-found]

# ---------------------------------------------------------------------------
# x86-64 Instruction & Raw-Byte Decoding Helpers
# ---------------------------------------------------------------------------

INSN_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s*([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s*\t(.*)$"
)
SYM_HDR_RE = re.compile(r"^[0-9a-fA-F]+ <(.+)>:$")
MACHO_SYM_HDR_RE = re.compile(r"^([A-Za-z_.$][A-Za-z0-9_.$]*):$")

ASM_PREFIXES = frozenset({
    "lock", "rep", "repe", "repz", "repne", "repnz",
    "data16", "data32", "addr32", "addr16",
    "rex", "rex.w", "rex.r", "rex.x", "rex.b",
    "rex.wr", "rex.wx", "rex.wb", "rex.rx", "rex.rb", "rex.xb",
    "rex.wrx", "rex.wrb", "rex.wxb", "rex.rxb", "rex.wrxb",
    "bnd", "notrack", "{vex}", "{vex2}", "{vex3}", "{evex}",
    "{disp8}", "{disp32}", "cs", "ds", "es", "fs", "gs", "ss",
})

SEG_ADDR_PREFIXES = frozenset({0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x67})
LEGACY_PREFIXES = frozenset({0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3})

EVEX_OPERAND_RE = re.compile(
    r"%zmm\d+|%k[0-7]\b|\{k[0-7]\}|\{z\}|\{evex\}|%[xy]mm(?:1[6-9]|2\d|3[01])\b"
)
YMM_OPERAND_RE = re.compile(r"%ymm\d+")
KMASK_MNEM_RE = re.compile(r"^k(?:mov|and|andn|or|xor|xnor|not|add|shift[lr]|test|unpck)[bwdq]*$")

# BMI1/BMI2 (excluding REP-BSF-encoded tzcnt, handled separately) + LZCNT / POPCNT
BMI_NO_TZCNT_RE = re.compile(
    r"^(?:andn|bextr|blsi|blsmsk|blsr|bzhi|"
    r"mulx|pdep|pext|rorx|sarx|shlx|shrx)[bwlq]?$"
)
LZCNT_RE = re.compile(r"^lzcnt[wlq]?$")
TZCNT_RE = re.compile(r"^tzcnt[wlq]?$")
POPCNT_RE = re.compile(r"^popcnt[wlq]?$")
AESNI_MNEM_RE = re.compile(r"^aes(?:enc|enclast|dec|declast|imc|keygenassist)$")
VAES_MNEM_RE = re.compile(r"^vaes(?:enc|enclast|dec|declast)$")
ARM64_AES_ONLY_MNEM_RE = re.compile(r"^(?:aese|aesd|aesmc|aesimc)$")

# Optional legacy/misc extensions forbidden across EVERY x86-64 Cheetah tier (BUG-29)
MISC_FORBIDDEN_ALL_RE = re.compile(
    r"^(?:cmpxchg16b|movbe[wlq]?|adcx[lq]?|adox[lq]?|"
    r"rdrand[wlq]?|rdseed[wlq]?|sha[0-9a-z]+|"
    r"v?aes[a-z0-9]+|v?pclmul[a-z0-9]*|"
    r"extrq|insertq|movntss|movntsd|"
    r"rdfsbase[lq]?|rdgsbase[lq]?|wrfsbase[lq]?|wrgsbase[lq]?|"
    r"clflushopt|clwb|clzero|cldemote|rdpid|rdpru|invpcid|"
    r"xbegin|xend|xtest|xabort|movdiri|movdir64b|"
    r"prefetchwt1|prefetchw|pconfig|enclu|encls|enclv|"
    r"wbnoinvd|tpause|umwait|umonitor|serialize|enqcmd|enqcmds|"
    r"rdssp[dq]|incssp[dq]|monitorx|mwaitx)$"
)

# Extra instructions forbidden specifically on strict x86-64 baseline
BASELINE_EXTRA_FORBIDDEN_RE = re.compile(r"^(?:lahf|sahf|monitor|mwait)$")

SSE3_RE = re.compile(
    r"^(?:movddup|movshdup|movsldup|addsubp[sd]|haddp[sd]|hsubp[sd]|"
    r"lddqu|fisttp(?:s|l|ll|q)?|monitor|mwait)$"
)
SSSE3_RE = re.compile(
    r"^(?:pshufb|palignr|phadd(?:w|d|sw)|phsub(?:w|d|sw)|"
    r"pmaddubsw|pmulhrsw|psign[bwd]|pabs[bwd])$"
)
SSE4_RE = re.compile(
    r"^(?:movntdqa|pblendvb|pblendw|blendp[sd]|blendvp[sd]|ptest|pcmpeqq|pcmpgtq|packusdw|"
    r"pmov[sz]x(?:bw|bd|bq|wd|wq|dq)|pextr[bdq]|pinsr[bdq]|"
    r"pmax(?:sb|sd|uw|ud)|pmin(?:sb|sd|uw|ud)|pmuldq|pmulld|phminposuw|mpsadbw|"
    r"dpp[sd]|round[ps][sd]|insertps|extractps|crc32[bwlq]?|pcmp[ei]str[im])$"
)
GFNI_RE = re.compile(r"^v?gf2p8(?:mulb|affineqb|affineinvqb)$")
FMA_F16C_RE = re.compile(
    r"^(?:v?fmadd[0-9a-z]*|v?fmsub[0-9a-z]*|v?fnmadd[0-9a-z]*|v?fnmsub[0-9a-z]*|"
    r"v?fmaddsub[0-9a-z]*|v?fmsubadd[0-9a-z]*|vcvtph2ps|vcvtps2ph)$"
)

# Unauthorized AVX/AVX-512 subsets outside AVX512F + AVX512BW + AVX512VL + AVX512DQ
# (+ GFNI on avx512_gfni): note GCC 13.3 emits EVEX.256 vextracti64x2 (AVX512DQ+VL) even
# under -mno-avx512dq, so cheetah_cpu.cpp gates AVX-512 tiers on AVX512DQ as well.
# Strictly forbids: AVX512CD, VBMI, VBMI2, BITALG, VPOPCNTDQ, VNNI / AVX-VNNI, IFMA,
# BF16, AVX-NE-CONVERT, VP2INTERSECT, VAES, VPCLMULQDQ, AVX512-FP16.
FORBIDDEN_EXTENDED_SIMD_RE = re.compile(
    r"^(?:"
    # VBMI / VBMI2 / BITALG / VPOPCNTDQ
    r"vperm[ti]2b|vpermb|vpmultishiftqb|vpshufbitqmb|vpcompress[bw]|vpexpand[bw]|"
    r"vpshld[wdq]?|vpshrd[wdq]?|vpshldv[wdq]|vpshrdv[wdq]|vpopcnt[bwdq]|"
    # VNNI / BF16 / IFMA / NE-CONVERT / VP2INTERSECT
    r"vpdp(?:busd|wssd|bsud|buud|bssd|wusd|wsud|wuud)s?|"
    r"vdpbf16ps|vcvtne[a-z0-9]*|vbcstne[a-z0-9]*|vpmadd52[hl]uq|vp2intersect[dq]|"
    # AVX512CD (explicitly disabled via -mno-avx512cd on GCC/Clang)
    r"vpconflict[dq]|vplzcnt[dq]|vpbroadcastm(?:b2q|w2d)|"
    # AVX512-FP16 (all FP16 arithmetic, predicate-aliased compares, FMA, complex FMA/mul,
    # moves, and conversions incl. truncating vcvttsh2si/vcvttsh2usi)
    r"vmov(?:w|sh)|"
    r"v(?:add|sub|mul|div|sqrt|min|max|cmp[a-z]*|comi|ucomi|"
    r"rcp|rsqrt|reduce|rndscale|scalef|getexp|getmant|fpclass)[ps]h|"
    r"v(?:fmadd|fmsub|fnmadd|fnmsub|fmaddsub|fmsubadd)(?:132|213|231)[ps]h|"
    r"vf(?:c|nc)?(?:madd|mul)c[ps]h|"
    r"vcvt(?:t?ph2[a-z0-9]+|[a-z0-9]+2phx|"
    r"w2ph|uw2ph|dq2ph|udq2ph|qq2ph|uqq2ph|pd2ph|"
    r"sd2sh|ss2sh|si2sh|usi2sh|t?sh2[a-z0-9]+)"
    r")$"
)

# Opt-in diagnostic / test-only instrumentation symbols forbidden when Hooks/Diag is OFF
POOL_DIAG_SYMBOL_RE = re.compile(
    r"(?:pool_diag|PoolDiag|reset_pool_diag|get_pool_diag|g_pool_diag|record_ccd0_team_dispatch)"
)

# Narrow linked-ELF-only allowlists for static-linked GCC runtime helpers (-static-libgcc
# -static-libstdc++ in release.yml):
#   1) libstdc++.a CPUID-gated std::random_device helpers using rdrand/rdseed.
#   2) libgcc_eh.a DWARF unwinder helpers using CET rdsspd/rdsspq/incsspd/incsspq (NOP space
#      on pre-CET / CR4.CET==0 CPUs).
# Both remain 100% FORBIDDEN in audit_object() and in all Cheetah functions!
LIBSTDCPP_RNG_SYM_RE = re.compile(
    r"^std::\(anonymous namespace\)::__x86_(?:rdrand|rdseed|rdseed_rdrand)\(void\*\)$"
)
LIBGCC_UNWIND_SYM_RE = re.compile(
    r"^_Unwind_(?:RaiseException(?:_Phase2)?|ForcedUnwind(?:_Phase2)?|Resume(?:_or_Rethrow)?|Backtrace)$"
)
LIBGCC_AARCH64_LSE_STUB_RE = re.compile(
    r"^__aarch64_(?:cas|swp|ldadd|ldclr|ldeor|ldset)(?:1|2|4|8|16)_(?:relax|acq|rel|acq_rel)$"
)

# ARM64 disassembly instruction line (`   1040: 6e221c20   eor v0.16b, v1.16b, v2.16b`)
# Trailing mnemonic group is optional so raw-only hex lines (`0: 0ee2e020`) fail closed (CH-P1-06).
ARM64_INSN_WORD_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]{8})(?:\s+(.*))?$"
)
ARM64_INSN_BYTES_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2}){3})(?:\s+(.*))?$"
)
ARM64_DIRECTIVE_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+(\.(?:long|word|inst|short|hword|byte|quad)\b.*)$",
    re.IGNORECASE,
)
X86_DIRECTIVE_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+(\.(?:byte|short|word|long|quad|value)\b.*)$",
    re.IGNORECASE,
)

# Genuinely x86-only baseline orchestration TUs guarded by `#if defined(__x86_64__) || defined(_M_X64)`
# (NOTE: `src/internal/regime2b/regime2b_tower_lch32.cpp` is cross-platform and MUST be audited on ARM64!).
X86_ONLY_BASELINE_SOURCES = frozenset({
    "src/internal/regime0/regime0_direct.cpp",
    "src/internal/regime1/regime1_gf256_lch.cpp",
    "src/internal/regime2b/regime2b_tower_lch.cpp",
    "src/internal/regime0/regime0_direct_avx512.cpp",
    "src/internal/regime1/regime1_gf256_lch_avx512.cpp",
    "src/internal/regime2b/regime2b_tower_lch_avx512.cpp",
})

# Strictly forbidden extensions in ARMv8.0-A (+simd+nosve+nocrypto+nosha3) baseline & NEON TUs:
# Reject both suffixed (z0.b, p0/z, p0.b) and bare (ldr z0, [x0]; ldr p0, [x0]) SVE/SME registers!
# SME registers/mnemonics remain forbidden across EVERY ARM64 tier (including sve2).
ARM64_SME_REG_RE = re.compile(
    r"\b(?:za[0-9]*[hv]?(?:\.[bhsdq])?|zt0|svcr[a-z0-9_]*)\b", re.IGNORECASE
)
ARM64_SME_MNEM_RE = re.compile(
    r"^(?:smstart|smstop|rdsvl|addsvl|addspl|"
    r"fmopa|fmops|bfmopa|bfmops|smopa|smops|umopa|umops|"
    r"sumopa|sumops|usmopa|usmops|bmopa|bmops|zero|mova)$"
)
ARM64_SVE_REG_RE = re.compile(
    r"\bz(?:[0-9]|[12][0-9]|3[01])(?:\.[bhsdq])?\b|\bp(?:[0-9]|1[0-5])(?:/[zm]|\.[bhsdq])?\b|\bffr\b",
    re.IGNORECASE,
)
ARM64_SVE_MNEM_RE = re.compile(
    r"^(?:cnt[bhwdp]|inc[bhwdp]|dec[bhwdp]|[su]q(?:inc|dec)[bhwdp]|"
    r"rdvl|addvl|addpl|setffr|wrffr|rdffr|ctermeq|ctermne|"
    r"ptrue|ptrues|pfalse|pfirst|pnext|ptest|"
    r"while(?:lt|le|lo|ls|gt|ge|hi|hs)|ld[1-4](?:rq?)?[bhwd]|st[1-4][bhwd]|ldff1[bhwd]|ldnf1[bhwd])$"
)
ARM64_SVE_PMULL128_OPERAND_RE = re.compile(r"\.q\b", re.IGNORECASE)
# Optional ARMv8.2-A FEAT_FP16 / FEAT_FHM / FEAT_FCMA scalar (h0..h31) and vector (.4h/.8h/.h[lane]) FP arithmetic
# (note: ARMv8.0-A permits only FP16<->FP32/FP64 conversions fcvt/fcvtn/fcvtn2/fcvtl/fcvtl2 and scalar h-reg loads/stores).
ARM64_FP_ARITH_MNEM_RE = re.compile(
    r"^(?:f(?:add|addp|sub|abd|mul|mulx|mla|mls|nmla|nmls|nmul|"
    r"madd|msub|nmadd|nmsub|mlal2?|mlsl2?|cadd|cmla|div|abs|neg|sqrt|"
    r"max|min|maxnm|minnm|maxp|minp|maxnmp|minnmp|maxv|minv|maxnmv|minnmv|"
    r"cmp|cmpe|ccmp|ccmpe|cmeq|cmge|cmgt|cmle|cmlt|acge|acgt|csel|"
    r"recpe|recps|recpx|rsqrte|rsqrts|rint[a-z0-9]*|"
    r"cvt[azmnp][su]|mov)|[su]cvtf)$"
)
ARM64_FP16_VEC_OPERAND_RE = re.compile(r"\.(?:4h|8h|h)\b|\.h\s*\[", re.IGNORECASE)
ARM64_FP16_SCALAR_HREG_RE = re.compile(r"\bh(?:[0-9]|[12][0-9]|3[01])\b", re.IGNORECASE)
ARM64_SHA3_MNEM_RE = re.compile(r"^(?:eor3|bcax|rax1|xar)$")
ARM64_CRYPTO_MNEM_RE = re.compile(
    r"^(?:aese|aesd|aesmc|aesimc|"
    r"sha1(?:c|p|m|h|su0|su1)|sha256(?:h|h2|su0|su1)|sha512(?:h|h2|su0|su1)|"
    r"sm3(?:ss1|tt1a|tt1b|tt2a|tt2b|partw1|partw2)|sm4(?:e|ekey))$"
)
ARM64_PMULL64_OPERAND_RE = re.compile(r"\.(?:1q|1d|2d)\b", re.IGNORECASE)
ARM64_CRC32_MNEM_RE = re.compile(r"^crc32c?[bhwx]$")
ARM64_LSE_MNEM_RE = re.compile(
    r"^(?:cas|casa|casal|casl|casb|cash|casab|casalb|caslb|casah|casalh|caslh|"
    r"casp|caspa|caspal|caspl|"
    r"swp|swpa|swpal|swpl|swpb|swph|swpab|swpalb|swplb|swpah|swpalh|swplh|"
    r"ld(?:add|clr|eor|set|smax|smin|umax|umin)(?:a|al|l)?[bh]?|"
    r"st(?:add|clr|eor|set|smax|smin|umax|umin)l?[bh]?)$"
)
ARM64_V81PLUS_SIMD_MNEM_RE = re.compile(
    r"^(?:sqrdmlah|sqrdmlsh|udot|sdot|usdot|sudot|smmla|ummla|usmmla|"
    r"fmlal|fmlal2|fmlsl|fmlsl2|fcadd|fcmla|"
    r"bfdot|bfmmla|bfmlalb|bfmlalt|bfcvt|bfcvtn|bfcvtn2|fjcvtzs|"
    r"frint32z|frint32x|frint64z|frint64x)$"
)
# ARMv8.3+ RCpc / RCpc2 / RCpc3 weak-acquire / release-offset atomics (FEAT_LRCPC, FEAT_LRCPC2, FEAT_LRCPC3):
ARM64_RCPC_MNEM_RE = re.compile(
    r"^(?:ldapr[bh]?|ldapur(?:b|h|sb|sh|sw)?|stlur[bh]?|ldap1|stl1|ldiapp|stilp)$"
)
# ARMv8.4+/v8.5+ FlagM / FlagM2, SB, WFxT, MTE, MOPS, HBC, SPECRES/PREDRES2/ITE/BRBE/GCS, raw SYS/SYSL, and non-NOP PAuth:
ARM64_POST_V80_SYS_AND_MISC_MNEM_RE = re.compile(
    r"^(?:cfinv|rmif|setf8|setf16|axflag|xaflag|sb|wfet|wfit|"
    r"sys|sysl|at|tlbi|cfp|dvp|cpp|cosp|trcit|brb|gcsb|gcspushm|gcspopm|gcsss1|gcsss2|gcspushx|gcspopcx|gcspopx|"
    r"irg|gmi|subp|subps|addg|subg|stg|stzg|st2g|stz2g|stgp|ldg|ldgm|stgm|stzgm|"
    r"cpyf?(?:p|m|e)[a-z]*|setg?(?:p|m|e)[a-z]*|bc\.[a-z]{2}|"
    r"pacd[ab]|paci[ab]|pacga|autd[ab]|auti[ab]|reta[ab]|bra[ab]z?|blra[ab]z?)$"
)
# Strict ARMv8.0-A user-space EL0 `dc` / `ic` maintenance operations (excludes CCPP `cvap`, CCDP `cvadp`, MTE `gva`/`gzva`, etc.):
ARM64_V80_ALLOWED_DC_OPS = frozenset({"zva", "civac", "cvac", "cvau"})
ARM64_V80_ALLOWED_IC_OPS = frozenset({"ivau"})
# Exact 5 permitted ARMv8.0-A EL0 cache maintenance 32-bit `SYS` encodings (with Rt[4:0] masked via `& 0xFFFFFFE0`),
# closing all 65,536 `SYS`/`SYSL` (`(word & 0xFFD80000) == 0xD5080000`) encodings across every ARM64 tier:
ARM64_V80_EL0_CACHE_SYS_WORDS = frozenset({
    0xD50B7420,  # dc zva, Xt
    0xD50B7A20,  # dc cvac, Xt
    0xD50B7B20,  # dc cvau, Xt
    0xD50B7E20,  # dc civac, Xt
    0xD50B7520,  # ic ivau, Xt
})
ARM64_UNNAMED_SYSREG_RE = re.compile(r"\bS[0-3]_[0-7]_C\d+_C\d+_[0-7]\b", re.IGNORECASE)

def is_allowed_static_runtime_insn(base_sym: str, mnem: str) -> bool:
    if mnem in ("rdrand", "rdseed") and LIBSTDCPP_RNG_SYM_RE.match(base_sym):
        return True
    if mnem in ("rdsspd", "rdsspq", "incsspd", "incsspq") and LIBGCC_UNWIND_SYM_RE.match(base_sym):
        return True
    if ARM64_LSE_MNEM_RE.match(mnem) and LIBGCC_AARCH64_LSE_STUB_RE.match(base_sym):
        return True
    return False


IGNORED_LINKER_DYNSYMS = frozenset({"_init", "_fini", "_edata", "_end", "__bss_start"})

VALID_TIERS = frozenset({
    "baseline", "ssse3", "aesni", "avx2", "avx2_gfni", "avx512", "avx512_gfni", "avx512_vaes",
    "neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2", "wasm_simd128",
})

MACHO_MH_MAGIC_32 = 0xFEEDFACE
MACHO_MH_CIGAM_32 = 0xCEFAEDFE
MACHO_MH_MAGIC_64 = 0xFEEDFACF
MACHO_MH_CIGAM_64 = 0xCFFAEDFE
MACHO_FAT_MAGIC = 0xCAFEBABE
MACHO_FAT_CIGAM = 0xBEBAFECA
MACHO_CPU_TYPE_X86_64 = 0x01000007
MACHO_CPU_TYPE_ARM64 = 0x0100000C

EXPECTED_PUBLIC_EXPORT_COUNT = 30
CHEETAH_2_1_EXPORTS = frozenset({
    "cheetah_plan_scrub_scratch_bytes",
    "cheetah_plan_witness_generate",
    "cheetah_plan_scrub_extents",
})


def run_cmd(cmd: Sequence[str]) -> str:
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)


def parse_mnemonic(code_str: str) -> str:
    toks = code_str.split()
    i = 0
    while i < len(toks) and toks[i].lower() in ASM_PREFIXES:
        i += 1
    return toks[i].lower() if i < len(toks) else ""


def strip_seg_addr(raw: List[int]) -> int:
    i = 0
    while i < len(raw) and raw[i] in SEG_ADDR_PREFIXES:
        i += 1
    return i


def has_vex_prefix(raw: List[int]) -> bool:
    i = strip_seg_addr(raw)
    return i < len(raw) and raw[i] in (0xC4, 0xC5)


def has_evex_prefix(raw: List[int]) -> bool:
    i = strip_seg_addr(raw)
    return i < len(raw) and raw[i] == 0x62


def is_rep_bsf(raw: List[int]) -> bool:
    """Strictly match F3 [66] [REX] 0F BC (REP BSF == TZCNT, safe on pre-BMI for nonzero args)."""
    i = 0
    if i >= len(raw) or raw[i] != 0xF3:
        return False
    i += 1
    if i < len(raw) and raw[i] == 0x66:
        i += 1
    if i < len(raw) and 0x40 <= raw[i] <= 0x4F:
        i += 1
    return (i + 1) < len(raw) and raw[i] == 0x0F and raw[i + 1] == 0xBC


def has_raw_f3_0f_opcode(raw: List[int], opcode: int) -> bool:
    """Match F3 [66] [REX] 0F <opcode> (e.g. 0xBD=lzcnt, 0xB8=popcnt)."""
    has_f3 = False
    i = 0
    while i < len(raw) and raw[i] in LEGACY_PREFIXES:
        if raw[i] == 0xF3:
            has_f3 = True
        i += 1
    if not has_f3:
        return False
    if i < len(raw) and 0x40 <= raw[i] <= 0x4F:
        i += 1
    return (i + 1) < len(raw) and raw[i] == 0x0F and raw[i + 1] == opcode


def has_three_byte_escape(raw: List[int]) -> bool:
    """Detect legacy 0F 38 / 0F 3A opcodes (all SSSE3 or newer, never baseline SSE2)."""
    if has_vex_prefix(raw) or has_evex_prefix(raw):
        return False
    i = 0
    while i < len(raw) and raw[i] in LEGACY_PREFIXES:
        i += 1
    if i < len(raw) and 0x40 <= raw[i] <= 0x4F:
        i += 1
    return (i + 1) < len(raw) and raw[i] == 0x0F and raw[i + 1] in (0x38, 0x3A)


def is_sse4_pextrw(raw: List[int]) -> bool:
    """SSE4.1 memory-destination pextrw is 66 [REX] 0F 3A 15; SSE2 reg-dest is 66 [REX] 0F C5."""
    if has_vex_prefix(raw) or has_evex_prefix(raw):
        return False
    i = 0
    while i < len(raw) and raw[i] in LEGACY_PREFIXES:
        i += 1
    if i < len(raw) and 0x40 <= raw[i] <= 0x4F:
        i += 1
    return (i + 2) < len(raw) and raw[i] == 0x0F and raw[i + 1] == 0x3A and raw[i + 2] == 0x15


# ---------------------------------------------------------------------------
# Per-Instruction Tier Validator (BUG-29)
# ---------------------------------------------------------------------------

def check_instruction(
    tier: str, raw: List[int], mnem: str, code: str, allow_xgetbv: bool = False
) -> Optional[str]:
    is_vex = has_vex_prefix(raw)
    is_evex = has_evex_prefix(raw) or bool(EVEX_OPERAND_RE.search(code))
    has_ymm = bool(YMM_OPERAND_RE.search(code))
    has_lzcnt_raw = has_raw_f3_0f_opcode(raw, 0xBD)
    has_popcnt_raw = has_raw_f3_0f_opcode(raw, 0xB8)

    # Forbidden across ALL Cheetah x86-64 tiers (never probed or enabled)
    if LZCNT_RE.match(mnem) or has_lzcnt_raw:
        return f"forbidden lzcnt instruction '{mnem}'"
    if MISC_FORBIDDEN_ALL_RE.match(mnem):
        if tier == "aesni" and AESNI_MNEM_RE.match(mnem) and (not is_vex) and (not is_evex) and (not has_ymm):
            pass
        elif tier == "avx512_vaes" and (VAES_MNEM_RE.match(mnem) or AESNI_MNEM_RE.match(mnem)):
            pass
        else:
            return f"forbidden non-baseline extension '{mnem}'"
    if FORBIDDEN_EXTENDED_SIMD_RE.match(mnem):
        return f"forbidden unauthorized SIMD extension '{mnem}' in {tier} TU"

    if tier == "baseline":
        if mnem == "xgetbv" and not allow_xgetbv:
            return "forbidden xgetbv outside src/cheetah_cpu.cpp in baseline TU"
        if is_evex or KMASK_MNEM_RE.match(mnem):
            return f"forbidden EVEX/AVX-512 instruction '{mnem}' in baseline TU"
        if is_vex or has_ymm or mnem.startswith("v"):
            return f"forbidden VEX/AVX instruction '{mnem}' in baseline TU"
        if TZCNT_RE.match(mnem):
            if is_rep_bsf(raw):
                return None
            return f"forbidden non-REP-BSF tzcnt encoding in baseline TU ('{mnem}')"
        if BMI_NO_TZCNT_RE.match(mnem):
            return f"forbidden BMI instruction '{mnem}' in baseline TU"
        if POPCNT_RE.match(mnem) or has_popcnt_raw:
            return f"forbidden popcnt instruction '{mnem}' in baseline TU"
        if BASELINE_EXTRA_FORBIDDEN_RE.match(mnem):
            return f"forbidden non-baseline instruction '{mnem}' in baseline TU"
        if has_three_byte_escape(raw):
            return f"forbidden 0F 38/0F 3A (SSSE3+) opcode '{mnem}' in baseline TU"
        if (
            SSE3_RE.match(mnem)
            or SSSE3_RE.match(mnem)
            or SSE4_RE.match(mnem)
            or GFNI_RE.match(mnem)
            or FMA_F16C_RE.match(mnem)
            or (mnem == "pextrw" and is_sse4_pextrw(raw))
        ):
            return f"forbidden SSE3+/SIMD instruction '{mnem}' in baseline TU"
        return None

    if tier == "ssse3":
        if is_evex or KMASK_MNEM_RE.match(mnem):
            return f"forbidden EVEX instruction '{mnem}' in ssse3 TU"
        if is_vex or has_ymm or mnem.startswith("v"):
            return f"forbidden VEX/AVX instruction '{mnem}' in ssse3 TU"
        if TZCNT_RE.match(mnem):
            if is_rep_bsf(raw):
                return None
            return f"forbidden non-REP-BSF tzcnt in ssse3 TU ('{mnem}')"
        if BMI_NO_TZCNT_RE.match(mnem) or POPCNT_RE.match(mnem) or has_popcnt_raw:
            return f"forbidden BMI/POPCNT instruction '{mnem}' in ssse3 TU"
        if GFNI_RE.match(mnem) or SSE4_RE.match(mnem) or FMA_F16C_RE.match(mnem):
            return f"forbidden SSE4+/GFNI/FMA instruction '{mnem}' in ssse3 TU"
        if mnem == "pextrw" and is_sse4_pextrw(raw):
            return "forbidden SSE4.1 pextrw in ssse3 TU"
        return None

    if tier == "avx2":
        if is_evex or KMASK_MNEM_RE.match(mnem):
            return f"forbidden EVEX instruction '{mnem}' in avx2 TU"
        if TZCNT_RE.match(mnem):
            if is_rep_bsf(raw):
                return None
            return f"forbidden non-REP-BSF tzcnt in avx2 TU ('{mnem}')"
        if BMI_NO_TZCNT_RE.match(mnem) or POPCNT_RE.match(mnem) or has_popcnt_raw:
            return f"forbidden BMI/POPCNT instruction '{mnem}' in avx2 TU"
        if GFNI_RE.match(mnem) or FMA_F16C_RE.match(mnem):
            return f"forbidden GFNI/FMA/F16C instruction '{mnem}' in avx2 TU"
        return None

    if tier == "avx2_gfni":
        if is_evex or KMASK_MNEM_RE.match(mnem):
            return f"forbidden EVEX instruction '{mnem}' in avx2_gfni TU"
        if FMA_F16C_RE.match(mnem):
            return f"forbidden FMA/F16C instruction '{mnem}' in avx2_gfni TU"
        return None

    if tier == "avx512":
        if GFNI_RE.match(mnem):
            return f"forbidden GFNI instruction '{mnem}' in plain avx512 TU"
        if TZCNT_RE.match(mnem):
            if is_rep_bsf(raw):
                return None
            return f"forbidden non-REP-BSF tzcnt in plain avx512 TU ('{mnem}')"
        if BMI_NO_TZCNT_RE.match(mnem) or POPCNT_RE.match(mnem) or has_popcnt_raw:
            return f"forbidden BMI/POPCNT instruction '{mnem}' in plain avx512 TU"
        if FMA_F16C_RE.match(mnem):
            return f"forbidden FMA/F16C instruction '{mnem}' in plain avx512 TU"
        return None

    if tier == "aesni":
        if is_evex or KMASK_MNEM_RE.match(mnem):
            return f"forbidden EVEX instruction '{mnem}' in aesni TU"
        if is_vex or has_ymm or mnem.startswith("v"):
            return f"forbidden VEX/AVX instruction '{mnem}' in aesni TU"
        if TZCNT_RE.match(mnem):
            if is_rep_bsf(raw):
                return None
            return f"forbidden non-REP-BSF tzcnt in aesni TU ('{mnem}')"
        if BMI_NO_TZCNT_RE.match(mnem) or POPCNT_RE.match(mnem) or has_popcnt_raw:
            return f"forbidden BMI/POPCNT instruction '{mnem}' in aesni TU"
        if (
            SSE3_RE.match(mnem)
            or SSSE3_RE.match(mnem)
            or SSE4_RE.match(mnem)
            or GFNI_RE.match(mnem)
            or FMA_F16C_RE.match(mnem)
            or (mnem == "pextrw" and is_sse4_pextrw(raw))
        ):
            return f"forbidden SSE3+/GFNI/FMA instruction '{mnem}' in aesni TU"
        if has_three_byte_escape(raw) and not AESNI_MNEM_RE.match(mnem):
            return f"forbidden non-AES 0F 38/0F 3A opcode '{mnem}' in aesni TU"
        return None

    if tier == "avx512_gfni":
        if FMA_F16C_RE.match(mnem):
            return f"forbidden FMA/F16C instruction '{mnem}' in avx512_gfni TU"
        return None

    if tier == "avx512_vaes":
        if GFNI_RE.match(mnem):
            return f"forbidden GFNI instruction '{mnem}' in avx512_vaes TU"
        if TZCNT_RE.match(mnem):
            if is_rep_bsf(raw):
                return None
            return f"forbidden non-REP-BSF tzcnt in avx512_vaes TU ('{mnem}')"
        if BMI_NO_TZCNT_RE.match(mnem) or POPCNT_RE.match(mnem) or has_popcnt_raw:
            return f"forbidden BMI/POPCNT instruction '{mnem}' in avx512_vaes TU"
        if FMA_F16C_RE.match(mnem):
            return f"forbidden FMA/F16C instruction '{mnem}' in avx512_vaes TU"
        return None

    return f"unsupported audit tier '{tier}'"


# ---------------------------------------------------------------------------
# Manifest & Export Extraction (BUG-28, BUG-30)
# ---------------------------------------------------------------------------

def check_arm64_instruction(
    tier: str, raw_word: Optional[int], mnem: str, code: str
) -> Optional[str]:
    """Enforce strict per-tier ARM64 ISA ceilings across baseline, neon, neon_sha3, and sve2 TUs."""
    if tier not in ("baseline", "neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2"):
        return f"invalid tier '{tier}' for ARM64 object"
    low_mnem = mnem.strip().lower()
    if (
        not low_mnem
        or low_mnem.startswith(("<", "."))
        or low_mnem in ("udf", "(bad)", "undefined")
    ):
        return f"undecodable/undefined ARM64 instruction '{mnem}'"
    # Check raw 32-bit machine word for 64x64->128 FEAT_PMULL (`0 Q 001110 11 1 Rm[20:16] 111000 Rn Rd`)
    # unconditionally across ALL ARM64 tiers (excludes Rm bits [20:16] via mask 0xBFE0FC00, CH-P1-06).
    if tier != "neon_pmull" and raw_word is not None and (raw_word & 0xBFE0FC00) == 0x0EE0E000:
        return f"forbidden +crypto 64-bit '{mnem}' (.1q/.1d/.2d FEAT_PMULL) in {tier} ARM64 TU"
    # Raw 32-bit check for SME SVCR access (`MRS/MSR SVCR` 0xD51B4240/0xD53B4240 and
    # `MSR SVCRSM/SVCRZA/SVCRSMZA, #imm` op1=3, CRn=4, op2 in {3,4,5}, Rt=31 -> smstart/smstop),
    # catching SME mode transitions even when older objdump prints raw `s3_3_c4_c2_2` sysregs.
    if raw_word is not None and (
        (raw_word & 0xFFDFFFE0) == 0xD51B4240
        or ((raw_word & 0xFFFFF01F) == 0xD503401F and ((raw_word >> 5) & 0x7) in (3, 4, 5))
    ):
        return f"forbidden SME SVCR instruction '{mnem}' in {tier} ARM64 TU"
    # Raw 32-bit gate across the entire 65,536-encoding SYS/SYSL space (`(word & 0xFFD80000) == 0xD5080000`)
    # across ALL ARM64 tiers (baseline, neon, neon_sha3, and sve2): permit ONLY the 5 ARMv8.0-A EL0 cache ops.
    if raw_word is not None and (raw_word & 0xFFD80000) == 0xD5080000:
        if (raw_word & 0xFFFFFFE0) not in ARM64_V80_EL0_CACHE_SYS_WORDS:
            return (
                f"forbidden non-ARMv8.0-A-EL0 SYS/SYSL instruction '{mnem}' "
                f"(0x{raw_word:08x}) in {tier} ARM64 TU"
            )
    toks = code.split(None, 1)
    ops = toks[1] if len(toks) > 1 else ""
    # Normalize Apple/LLVM Mach-O mnemonic arrangement suffixes (`eor3.16b`, `fadd.8h`, `aese.16b`,
    # `pmull.1q`, `xar.2d`) while preserving the arrangement token in `ops` for FP16/PMULL64 checks.
    m_arr = re.match(r"^([a-z][a-z0-9_]*)\.(16b|8b|8h|4h|4s|2s|2d|1d|1q|b|h|s|d|q)$", low_mnem)
    if m_arr:
        low_mnem = m_arr.group(1)
        arr_suf = m_arr.group(2)
        ops = f".{arr_suf} {ops}" if ops else f".{arr_suf}"
    if ARM64_SME_MNEM_RE.match(low_mnem) or ARM64_SME_REG_RE.search(ops):
        return f"forbidden SME instruction '{mnem}' in {tier} ARM64 TU"
    if tier != "sve2":
        if ARM64_SVE_MNEM_RE.match(low_mnem) or ARM64_SVE_REG_RE.search(ops):
            return f"forbidden SVE/SVE2 instruction '{mnem}' in {tier} TU"
    elif low_mnem in ("pmullb", "pmullt") and ARM64_SVE_PMULL128_OPERAND_RE.search(ops):
        return f"forbidden FEAT_SVE_PMULL128 64-bit '{mnem}' (.q) in {tier} TU"
    if tier not in ("neon_sha3", "sve2") and ARM64_SHA3_MNEM_RE.match(low_mnem):
        return f"forbidden ARMv8.2-A +sha3 instruction '{mnem}' in {tier} ARMv8.0-A TU"
    if ARM64_CRYPTO_MNEM_RE.match(low_mnem):
        if not (tier == "neon_aes" and ARM64_AES_ONLY_MNEM_RE.match(low_mnem)):
            return f"forbidden +crypto (AES/SHA/SM3/SM4) instruction '{mnem}' in {tier} ARM64 TU"
    if tier != "neon_pmull" and low_mnem in ("pmull", "pmull2") and ARM64_PMULL64_OPERAND_RE.search(ops):
        return f"forbidden +crypto 64-bit '{mnem}' (.1q/.1d/.2d FEAT_PMULL) in {tier} ARM64 TU"
    if ARM64_FP_ARITH_MNEM_RE.match(low_mnem):
        if ARM64_FP16_VEC_OPERAND_RE.search(ops) or ARM64_FP16_SCALAR_HREG_RE.search(ops):
            return f"forbidden ARMv8.2-A FEAT_FP16 instruction '{mnem}' in {tier} ARM64 TU"
    if ARM64_CRC32_MNEM_RE.match(low_mnem):
        return f"forbidden optional CRC32 instruction '{mnem}' in {tier} ARM64 TU"
    if ARM64_LSE_MNEM_RE.match(low_mnem):
        return f"forbidden ARMv8.1-A LSE atomic instruction '{mnem}' in {tier} ARM64 TU"
    if ARM64_RCPC_MNEM_RE.match(low_mnem):
        return f"forbidden ARMv8.3+ RCpc atomic instruction '{mnem}' in {tier} ARM64 TU"
    if ARM64_POST_V80_SYS_AND_MISC_MNEM_RE.match(low_mnem):
        return f"forbidden post-ARMv8.0-A extension '{mnem}' in {tier} ARM64 TU"
    if ARM64_V81PLUS_SIMD_MNEM_RE.match(low_mnem):
        return f"forbidden ARMv8.1+ SIMD/FP extension '{mnem}' in {tier} ARM64 TU"
    if low_mnem == "dc":
        dc_op = ops.split(",", 1)[0].strip().lower()
        if dc_op not in ARM64_V80_ALLOWED_DC_OPS:
            return f"forbidden post-ARMv8.0-A data-cache operation 'dc {dc_op}' in {tier} ARM64 TU"
    if low_mnem == "ic":
        ic_op = ops.split(",", 1)[0].strip().lower()
        if ic_op not in ARM64_V80_ALLOWED_IC_OPS:
            return f"forbidden non-EL0/post-ARMv8.0-A instruction-cache operation 'ic {ic_op}' in {tier} ARM64 TU"
    if low_mnem in ("msr", "mrs") and ARM64_UNNAMED_SYSREG_RE.search(ops):
        return f"forbidden post-ARMv8.0-A unnamed system-register access '{code}' in {tier} ARM64 TU"
    return None


def load_isa_manifest(manifest_path: Path) -> Tuple[str, Dict[str, str]]:
    """Load build-generated cheetah_isa_manifest.json -> (arch, {rel_src_path: tier})."""
    if not manifest_path.is_file():
        raise RuntimeError(f"ISA manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    arch = str(data.get("arch", ""))
    tiers_obj = data.get("tiers")
    if not isinstance(tiers_obj, dict):
        raise RuntimeError(f"Malformed ISA manifest (missing 'tiers' dict): {manifest_path}")
    src_to_tier: Dict[str, str] = {}
    for tier, srcs in tiers_obj.items():
        if tier not in VALID_TIERS:
            raise RuntimeError(f"Unknown tier '{tier}' in {manifest_path}")
        if not isinstance(srcs, list):
            raise RuntimeError(f"Malformed tier '{tier}' list in {manifest_path}")
        for raw_src in srcs:
            norm = Path(str(raw_src)).as_posix().lstrip("./")
            if norm in src_to_tier:
                raise RuntimeError(
                    f"Duplicate source '{norm}' in manifest tiers '{src_to_tier[norm]}' and '{tier}'"
                )
            src_to_tier[norm] = tier
    return arch, src_to_tier


def parse_header_exports(header_path: Path) -> List[str]:
    text = header_path.read_text(encoding="utf-8")
    scrub_hdr = header_path.parent / "cheetah" / "scrub.h"
    if header_path.name == "cheetah.h" and scrub_hdr.is_file():
        text = text + "\n" + scrub_hdr.read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\r\n]*", "", text)
    text = re.sub(r"(?m)^[ \t]*#[^\n]*", "", text)
    syms: List[str] = []
    for m in re.finditer(
        r"\bCHEETAH_EXPORT\b[^;{}]*?[\s*](cheetah_[A-Za-z0-9_]+)\s*\([^()]*\)\s*;",
        text,
        flags=re.S,
    ):
        syms.append(m.group(1))
    if len(syms) != len(set(syms)):
        dups = sorted(s for s in set(syms) if syms.count(s) > 1)
        raise RuntimeError(f"Duplicate CHEETAH_EXPORT declarations in {header_path}: {dups}")
    return sorted(syms)


def parse_cmake_exports(cmake_path: Path) -> List[str]:
    text = cmake_path.read_text(encoding="utf-8")
    text = re.sub(r"#.*$", "", text, flags=re.M)
    syms: List[str] = []
    for pat in (
        r"set\s*\(\s*_cheetah_exported_symbols\b(.*?)\)",
        r"list\s*\(\s*APPEND\s+_cheetah_exported_symbols\b(.*?)\)",
    ):
        for m in re.finditer(pat, text, flags=re.S):
            syms.extend(re.findall(r"\b(cheetah_[A-Za-z0-9_]+)\b", m.group(1)))
    if not syms:
        raise RuntimeError(f"Could not find _cheetah_exported_symbols in {cmake_path}")
    return sorted(set(syms))


def detect_pool_diag_off(build_dir: Path) -> Optional[bool]:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return None
    text = cache.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^CHEETAH_ENABLE_POOL_DIAG:BOOL=(\w+)\s*$", text, re.M)
    if not m:
        return True
    return m.group(1).upper() in {"OFF", "FALSE", "0", "NO"}


def find_artifact(build_dir: Path, name: str, config: Optional[str]) -> Optional[Path]:
    if config:
        cand = build_dir / config / name
        return cand if cand.is_file() else None
    cand = build_dir / name
    if cand.is_file():
        return cand
    matches = sorted(p for p in build_dir.glob(f"*/{name}") if p.is_file())
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple multi-config copies of {name} found under {build_dir}: "
            f"{[str(m.relative_to(build_dir)) for m in matches]}; pass --config <CFG>"
        )
    return None


BANNED_EXC_RTTI_NORM_SYM_RE = re.compile(
    r"^(?:__cxa_(?:throw|rethrow|begin_catch|end_catch|allocate_exception|free_exception|"
    r"call_unexpected|bad_cast|bad_typeid)|__gxx_personality_[^\s@]+|__dynamic_cast|"
    r"_ZT[IS][^\s@]+)$"
)


def normalize_platform_exc_rtti_symbol(sym: str, is_macho: bool = False) -> str:
    """Strip ELF `@VERSION` suffixes and Mach-O leading `_` ABI prefix before exc/RTTI matching."""
    base = sym.strip().split("@", 1)[0]
    if is_macho and base.startswith("_"):
        return base[1:]
    return base


BANNED_EXC_SECTION_RE = re.compile(r"(?:__gcc_except_tab|\.gcc_except_table(?:\.\S*)?)\b")


def _scan_raw_elf64_exc_rtti_py(raw: bytes) -> Optional[Tuple[List[str], List[str]]]:
    """Pure-Python ELF64 section + `.symtab`/`.dynsym` scanner so ELF64 RTTI/exception checks run on all hosts."""
    if len(raw) < 64 or raw[:5] != b"\x7fELF\x02":
        return None
    end = "<" if raw[5] == 1 else (">" if raw[5] == 2 else "")
    if not end:
        return None
    e_shoff = struct.unpack_from(f"{end}Q", raw, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{end}HHH", raw, 58)
    if e_shoff == 0 or e_shentsize < 64 or e_shoff + e_shentsize > len(raw):
        return ([], [])
    if e_shnum == 0:
        e_shnum = struct.unpack_from(f"{end}Q", raw, e_shoff + 32)[0]
    if e_shstrndx == 0xFFFF:
        e_shstrndx = struct.unpack_from(f"{end}I", raw, e_shoff + 40)[0]
    if e_shoff + e_shnum * e_shentsize > len(raw):
        return None
    shdrs = [
        struct.unpack_from(f"{end}IIQQQQIIQQ", raw, e_shoff + i * e_shentsize)
        for i in range(e_shnum)
    ]
    shstr = b""
    if e_shstrndx < e_shnum:
        s_off, s_sz = shdrs[e_shstrndx][4], shdrs[e_shstrndx][5]
        if s_off + s_sz <= len(raw):
            shstr = raw[s_off : s_off + s_sz]

    def _cstr(blob: bytes, off: int) -> str:
        if off < 0 or off >= len(blob):
            return ""
        z = blob.find(b"\x00", off)
        b_s = blob[off:] if z == -1 else blob[off:z]
        return b_s.decode("utf-8", errors="replace")

    sec_names: List[str] = [_cstr(shstr, sh[0]) for sh in shdrs]
    sym_names: List[str] = []
    for sh in shdrs:
        _, sh_type, _, _, sh_off, sh_sz, sh_link, _, _, sh_entsize = sh
        if sh_type not in (2, 11):  # SHT_SYMTAB, SHT_DYNSYM
            continue
        ent_sz = sh_entsize if sh_entsize >= 24 else 24
        if sh_link >= e_shnum or sh_off + sh_sz > len(raw):
            continue
        st_off, st_sz = shdrs[sh_link][4], shdrs[sh_link][5]
        if st_off + st_sz > len(raw):
            continue
        strtab = raw[st_off : st_off + st_sz]
        for pos in range(sh_off, sh_off + sh_sz - ent_sz + 1, ent_sz):
            st_name = struct.unpack_from(f"{end}I", raw, pos)[0]
            if st_name:
                nm = _cstr(strtab, st_name)
                if nm:
                    sym_names.append(nm)
    return (sec_names, sym_names)


def _scan_raw_macho64_exc_rtti_py(raw: bytes) -> Optional[Tuple[List[str], List[str]]]:
    """Pure-Python Mach-O 64-bit `LC_SEGMENT_64` + `LC_SYMTAB` scanner for host-independent self-testing."""
    if len(raw) < 32:
        return None
    magic = struct.unpack_from("<I", raw, 0)[0]
    if magic == 0xFEEDFACF:
        end = "<"
    elif magic == 0xCFFAEDFE:
        end = ">"
    else:
        return None
    ncmds = struct.unpack_from(f"{end}I", raw, 16)[0]
    sec_names: List[str] = []
    sym_names: List[str] = []
    pos = 32
    for _ in range(ncmds):
        if pos + 8 > len(raw):
            break
        cmd, cmdsize = struct.unpack_from(f"{end}II", raw, pos)
        if cmdsize < 8 or pos + cmdsize > len(raw):
            break
        if cmd == 0x19 and cmdsize >= 72:  # LC_SEGMENT_64
            nsects = struct.unpack_from(f"{end}I", raw, pos + 64)[0]
            s_pos = pos + 72
            for _ in range(nsects):
                if s_pos + 80 > pos + cmdsize:
                    break
                sect_raw = raw[s_pos : s_pos + 16].split(b"\x00", 1)[0]
                sec_names.append(sect_raw.decode("utf-8", errors="replace"))
                s_pos += 80
        elif cmd == 0x2 and cmdsize >= 24:  # LC_SYMTAB
            symoff, nsyms, stroff, strsize = struct.unpack_from(f"{end}IIII", raw, pos + 8)
            if symoff + nsyms * 16 <= len(raw) and stroff + strsize <= len(raw):
                strtab = raw[stroff : stroff + strsize]
                for i in range(nsyms):
                    n_strx = struct.unpack_from(f"{end}I", raw, symoff + i * 16)[0]
                    if 0 < n_strx < len(strtab):
                        z = strtab.find(b"\x00", n_strx)
                        b_s = strtab[n_strx:] if z == -1 else strtab[n_strx:z]
                        nm = b_s.decode("utf-8", errors="replace")
                        if nm:
                            sym_names.append(nm)
        pos += cmdsize
    return (sec_names, sym_names)


def audit_no_exceptions_rtti_artifact(
    art_path: Path, label: str, errors: List[str], arch: str = "x86_64"
) -> None:
    """Fail closed if an object, archive, or shared library contains C++ exception tables or exc/RTTI symbols."""
    if not art_path.is_file():
        return
    raw_bytes = art_path.read_bytes()
    art_macho = is_macho_binary(art_path)
    m_arch = macho_arch_args(arch, art_macho)

    found_exc_sec = False
    candidate_syms: List[str] = []

    py_scan = _scan_raw_macho64_exc_rtti_py(raw_bytes) if art_macho else _scan_raw_elf64_exc_rtti_py(raw_bytes)
    if py_scan is not None:
        py_secs, py_syms = py_scan
        if any(BANNED_EXC_SECTION_RE.search(sn) for sn in py_secs):
            found_exc_sec = True
        candidate_syms.extend(py_syms)

    if art_macho:
        try:
            objdump_bin = verify_simd_spills.find_objdump_for_target(art_path)
            sec = run_cmd([objdump_bin, *m_arch, "-h", str(art_path)])
            if BANNED_EXC_SECTION_RE.search(sec):
                found_exc_sec = True
        except RuntimeError:
            if py_scan is None:
                raise
        if found_exc_sec:
            errors.append(f"{label}: contains banned C++ exception table (__gcc_except_tab)")
    else:
        try:
            readelf_bin = find_readelf_tool(arch)
            sec = run_cmd([readelf_bin, "-SW", str(art_path)])
            if BANNED_EXC_SECTION_RE.search(sec):
                found_exc_sec = True
        except RuntimeError:
            if py_scan is None or sys.platform.startswith("linux"):
                raise
        if found_exc_sec:
            errors.append(f"{label}: contains banned C++ exception table (.gcc_except_table)")

    try:
        nm_bin = find_nm_tool(arch, is_macho=art_macho)
        nm_out = run_cmd([nm_bin, *m_arch, str(art_path)])
        if (art_path.suffix == ".so" or ".so." in art_path.name) and not art_macho:
            nm_out += "\n" + run_cmd([nm_bin, "-D", str(art_path)])
        for raw_ln in nm_out.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.endswith(":"):
                continue
            cols = ln.split()
            if cols:
                candidate_syms.append(cols[-1])
    except RuntimeError:
        if py_scan is None or (not art_macho and sys.platform.startswith("linux")):
            raise

    bad_syms: List[str] = []
    for sym in candidate_syms:
        norm_sym = normalize_platform_exc_rtti_symbol(sym, is_macho=art_macho)
        if BANNED_EXC_RTTI_NORM_SYM_RE.match(norm_sym):
            if sym not in bad_syms:
                bad_syms.append(sym)
    if bad_syms:
        errors.append(
            f"{label}: contains banned C++ exception/RTTI symbol(s) (-fno-exceptions -fno-rtti violation): "
            f"{bad_syms[:6]}"
        )


def discover_optional_target_objects(
    build_dir: Path, target_dir_name: str, config: Optional[str]
) -> Optional[Tuple[Path, List[Path]]]:
    base_dir = build_dir / "CMakeFiles" / target_dir_name
    if not base_dir.is_dir():
        return None
    search_root = base_dir
    if config:
        cfg_dir = base_dir / config
        if not cfg_dir.is_dir():
            return None
        search_root = cfg_dir
    objs = sorted([*search_root.rglob("*.o"), *search_root.rglob("*.obj")])
    return (search_root, objs) if objs else None


def discover_cheetah_objects(build_dir: Path, config: Optional[str]) -> Tuple[Path, List[Path]]:
    """Locate CMakeFiles/cheetah.dir (or /<config>) and return (root, sorted .o paths)."""
    base_dir = build_dir / "CMakeFiles" / "cheetah.dir"
    if not base_dir.is_dir():
        raise RuntimeError(f"CMake object directory not found: {base_dir}")
    search_root = base_dir
    if config:
        cfg_dir = base_dir / config
        if not cfg_dir.is_dir():
            raise RuntimeError(
                f"Requested --config '{config}' object directory not found: {cfg_dir}"
            )
        search_root = cfg_dir
    objs = sorted([*search_root.rglob("*.o"), *search_root.rglob("*.obj")])
    return search_root, objs


def object_rel_source(search_root: Path, obj_path: Path) -> str:
    rel = obj_path.relative_to(search_root).as_posix()
    if rel.endswith(".o"):
        rel = rel[:-2]
    elif rel.endswith(".obj"):
        rel = rel[:-4]
    return rel


def find_readelf_tool(arch: str = "x86_64") -> str:
    cands = (
        ("aarch64-linux-gnu-readelf", "readelf", "llvm-readelf-20", "llvm-readelf")
        if arch == "arm64"
        else ("readelf", "llvm-readelf-20", "llvm-readelf")
    )
    for c in cands:
        p = shutil.which(c)
        if p:
            return p
    raise RuntimeError(f"Required readelf tool not found (tried {cands})")


def find_nm_tool(arch: str = "x86_64", is_macho: bool = False) -> str:
    if is_macho:
        cands: Tuple[str, ...] = (
            "llvm-nm-20",
            "llvm-nm-19",
            "llvm-nm-18",
            "llvm-nm-17",
            "llvm-nm",
            "nm",
        )
    elif arch == "arm64":
        cands = ("aarch64-linux-gnu-nm", "nm", "llvm-nm-20", "llvm-nm")
    else:
        cands = ("nm", "llvm-nm-20", "llvm-nm")
    for c in cands:
        p = shutil.which(c)
        if p:
            return p
    raise RuntimeError(f"Required nm tool not found (tried {cands})")


def detect_macho_cputypes_bytes(raw: bytes) -> Optional[Set[int]]:
    """Extract Mach-O cputype(s) from a 32/64-bit Mach-O binary, fat universal binary, or `.a` archive."""
    if len(raw) >= 8:
        magic_le = struct.unpack("<I", raw[:4])[0]
        if magic_le in (MACHO_MH_MAGIC_64, MACHO_MH_MAGIC_32):
            return {struct.unpack("<I", raw[4:8])[0]}
        if magic_le in (MACHO_MH_CIGAM_64, MACHO_MH_CIGAM_32):
            return {struct.unpack(">I", raw[4:8])[0]}
        magic_be = struct.unpack(">I", raw[:4])[0]
        if magic_be in (MACHO_FAT_MAGIC, 0xCAFEBABF):
            esize = 32 if magic_be == 0xCAFEBABF else 20
            nfat = struct.unpack(">I", raw[4:8])[0]
            if 0 < nfat <= 16 and len(raw) >= 8 + nfat * esize:
                return {
                    struct.unpack(">I", raw[8 + i * esize : 12 + i * esize])[0]
                    for i in range(nfat)
                }
            return set()
        if magic_be in (MACHO_FAT_CIGAM, 0xBFBAFECA):
            esize = 32 if magic_be == 0xBFBAFECA else 20
            nfat = struct.unpack("<I", raw[4:8])[0]
            if 0 < nfat <= 16 and len(raw) >= 8 + nfat * esize:
                return {
                    struct.unpack("<I", raw[8 + i * esize : 12 + i * esize])[0]
                    for i in range(nfat)
                }
            return set()
    if raw[:8] == b"!<arch>\n":
        le_sig = struct.pack("<I", MACHO_MH_MAGIC_64)
        idx = raw.find(le_sig, 8)
        if idx >= 0 and idx + 8 <= len(raw):
            return {struct.unpack("<I", raw[idx + 4 : idx + 8])[0]}
    return None


def detect_macho_cputypes(path: Path) -> Optional[Set[int]]:
    try:
        with path.open("rb") as f:
            head = f.read(2 * 1024 * 1024)
        return detect_macho_cputypes_bytes(head)
    except OSError:
        return None


def is_macho_binary(path: Path) -> bool:
    return detect_macho_cputypes(path) is not None


def macho_arch_args(arch: str, is_macho: bool) -> List[str]:
    if not is_macho:
        return []
    return ["--arch=arm64"] if arch == "arm64" else ["--arch=x86_64"]


def find_llvm_objdump_optional() -> Optional[str]:
    for cand in ("llvm-objdump-20", "llvm-objdump-19", "llvm-objdump-18", "llvm-objdump-17", "llvm-objdump"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def arm64_tier_strict_decode_flags(tier: str) -> List[str]:
    if tier == "sve2":
        return ["--mcpu=cortex-a53", "--mattr=-crc,-crypto,+sha3,+sve,+sve2"]
    if tier == "neon_pmull":
        return ["--mcpu=cortex-a53", "--mattr=-crc,+crypto"]
    if tier == "neon_sha3":
        return ["--mcpu=cortex-a53", "--mattr=-crc,-crypto,+sha3"]
    return ["--mcpu=cortex-a53", "--mattr=-crc,-crypto"]


def _match_disasm_func_header(
    line: str, is_macho: bool, in_exec_section: bool = True, obj_name: str = ""
) -> Optional[str]:
    mh = SYM_HDR_RE.match(line)
    if mh:
        return mh.group(1)
    if is_macho and in_exec_section:
        return verify_simd_spills._is_macho_func_header(line, obj_name=obj_name)
    return None


def disassemble_arm64_binary_with_meta(
    objdump_bin: str,
    target_path: Path,
    demangle: bool = False,
    decode_flags: Optional[Sequence[str]] = None,
    preserve_decode_flags: bool = False,
) -> Tuple[str, List[Tuple[str, str]], Optional[int], Set[str], List[str]]:
    eff_flags = list(decode_flags) if decode_flags is not None else ["--mattr=+all"]
    if is_macho_binary(target_path):
        return verify_simd_spills.disassemble_macho_slice(
            objdump_bin,
            target_path,
            "arm64",
            decode_flags=eff_flags,
            demangle=demangle,
            preserve_decode_flags=preserve_decode_flags,
        )
    extra = ["-C"] if demangle else []
    if "llvm-objdump" in Path(objdump_bin).name or preserve_decode_flags:
        cmd = [objdump_bin, *eff_flags, "-d", *extra, str(target_path)]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout, [], None, set(), []
        if preserve_decode_flags:
            return "", [], None, set(), [
                f"`{' '.join(cmd)}` failed (rc={proc.returncode}): {proc.stderr.strip()}"
            ]
    out = run_cmd([objdump_bin, "-d", *extra, str(target_path)])
    return out, [], None, set(), []


def disassemble_x86_binary_with_meta(
    objdump_bin: str, target_path: Path, demangle: bool = False
) -> Tuple[str, List[Tuple[str, str]], Optional[int], Set[str], List[str]]:
    if is_macho_binary(target_path):
        return verify_simd_spills.disassemble_macho_slice(
            objdump_bin, target_path, "x86_64", decode_flags=(), demangle=demangle
        )
    extra = ["-C"] if demangle else []
    if "llvm-objdump" in Path(objdump_bin).name:
        out = run_cmd([objdump_bin, "-d", *extra, "--show-raw-insn", str(target_path)])
    else:
        out = run_cmd([objdump_bin, "-d", *extra, "--show-raw-insn", "--insn-width=16", str(target_path)])
    return out, [], None, set(), []


def verify_x86_64_elf(path: Path) -> bool:
    mc = detect_macho_cputypes(path)
    if mc is not None:
        return MACHO_CPU_TYPE_X86_64 in mc
    em = verify_simd_spills.detect_elf_machine(path)
    if em is not None:
        return em == verify_simd_spills.EM_X86_64
    hdr = run_cmd([find_readelf_tool("x86_64"), "-h", str(path)])
    return "Advanced Micro Devices X86-64" in hdr or "X86-64" in hdr


def verify_arm64_elf(path: Path) -> bool:
    mc = detect_macho_cputypes(path)
    if mc is not None:
        return MACHO_CPU_TYPE_ARM64 in mc
    em = verify_simd_spills.detect_elf_machine(path)
    if em is not None:
        return em == verify_simd_spills.EM_AARCH64
    hdr = run_cmd([find_readelf_tool("arm64"), "-h", str(path)])
    return "AArch64" in hdr


def parse_arm64_disasm_line(line: str) -> Optional[Tuple[int, str, str]]:
    """Parse an ARM64 objdump/llvm-objdump line -> (raw_u32_word, mnem, clean_code).

    Preserves `<unknown>` / `<undefined>` / `.inst` / empty mnemonics fail-closed rather than
    stripping leading `<...>` tokens into empty strings (CH-P1-06).
    """
    mw = ARM64_INSN_WORD_RE.match(line)
    if mw:
        raw_word = int(mw.group(1), 16)
        rest = mw.group(2) or ""
    else:
        mb = ARM64_INSN_BYTES_RE.match(line)
        if mb:
            b = [int(x, 16) for x in mb.group(1).split()]
            raw_word = struct.unpack("<I", bytes(b))[0]
            rest = mb.group(2) or ""
        else:
            md = ARM64_DIRECTIVE_RE.match(line)
            if not md:
                return None
            no_cmt_d = md.group(1).split("//")[0].split(";")[0].strip()
            dtoks = no_cmt_d.split()
            dmnem = dtoks[0].lower() if dtoks else ".long"
            m_hex = re.search(r"0x([0-9a-fA-F]{1,8})\b", no_cmt_d)
            dword = int(m_hex.group(1), 16) if m_hex else 0
            return (dword, dmnem, no_cmt_d)
    no_cmt = rest.split("//")[0].split(";")[0].strip()
    if not no_cmt or no_cmt.startswith("<"):
        tok = no_cmt.split()[0].lower() if no_cmt else "<empty>"
        return (raw_word, tok, no_cmt or "<empty>")
    # Strip trailing branch target symbol annotation (`b.ne 8398 <fn+0x128>`) while preserving mnemonic
    code = re.sub(r"\s+<[^<>]+>\s*$", "", no_cmt).strip()
    toks = code.split()
    mnem = toks[0].lower() if toks else "<empty>"
    return (raw_word, mnem, code)


# ---------------------------------------------------------------------------
# Audit Routines
# ---------------------------------------------------------------------------

def audit_object(
    obj_path: Path,
    rel_src: str,
    tier: str,
    errors: List[str],
    verbose: bool,
    arch: str = "x86_64",
    allow_empty_slice: bool = False,
) -> Tuple[int, int]:
    if arch == "arm64":
        if not verify_arm64_elf(obj_path):
            errors.append(f"{rel_src}: expected ARM64 (AArch64) ELF/Mach-O object")
            return 0, 0
    else:
        if not verify_x86_64_elf(obj_path):
            errors.append(f"{rel_src}: expected x86-64 ELF/Mach-O object")
            return 0, 0

    objdump_bin = verify_simd_spills.find_objdump_for_target(obj_path)
    is_macho_obj = is_macho_binary(obj_path)
    m_arch = macho_arch_args(arch, is_macho_obj)
    audit_no_exceptions_rtti_artifact(obj_path, f"{rel_src} ({tier})", errors, arch=arch)
    if is_macho_obj:
        sec = run_cmd([objdump_bin, *m_arch, "-h", str(obj_path)])
        if re.search(r"(?:__bitcode|\.(?:gnu\.lto_|llvm\.lto)\S*)", sec):
            errors.append(f"{rel_src} ({tier}): contains LTO bitcode section (__bitcode/.llvm.lto)")
        if re.search(r"(?:__mod_init_func|\.(?:init_array|ctors))\b", sec):
            errors.append(f"{rel_src} ({tier}): contains static constructor (__mod_init_func/.init_array/.ctors)")
        if tier != "baseline":
            exec_pairs_m, _, _, _ = verify_simd_spills.enumerate_macho_exec_sections(
                objdump_bin, obj_path, arch
            )
            exec_tags = {f"({seg},{sect})" for (seg, sect) in exec_pairs_m} or {"(__TEXT,__text)"}
            nm_bin = find_nm_tool(arch, is_macho=True)
            nm_m = run_cmd([nm_bin, *m_arch, "-m", str(obj_path)])
            for line in nm_m.splitlines():
                if any(tag in line for tag in exec_tags) and " weak " in line and "(undefined)" not in line:
                    errors.append(f"{rel_src} ({tier}): weak executable Mach-O function symbol: {line.strip()}")
                    break
    else:
        readelf_bin = find_readelf_tool(arch)
        sec = run_cmd([readelf_bin, "-SW", str(obj_path)])
        if re.search(r"\.(?:gnu\.lto_|llvm\.lto)\S*", sec):
            errors.append(f"{rel_src} ({tier}): contains LTO bitcode section (.gnu.lto_/.llvm.lto)")
        if re.search(r"\.(?:init_array|ctors)\b", sec):
            errors.append(f"{rel_src} ({tier}): contains static constructor (.init_array/.ctors)")

        if tier != "baseline":
            grp = run_cmd([readelf_bin, "-gW", str(obj_path)])
            for line in grp.splitlines():
                if ".text" in line:
                    errors.append(f"{rel_src} ({tier}): executable .text COMDAT group: {line.strip()}")
                    break
            syms = run_cmd([readelf_bin, "-Ws", str(obj_path)])
            for line in syms.splitlines():
                parts = line.split()
                if len(parts) >= 8 and parts[3] == "FUNC" and parts[4] in ("WEAK", "UNIQUE") and parts[6] != "UND":
                    errors.append(f"{rel_src} ({tier}): weak/unique FUNC symbol: {line.strip()}")
                    break

    func_count = 0
    cur_sym = ""
    in_exec_sec = not is_macho_obj
    cur_sec_lbl: Optional[str] = None
    sec_funcs = 0
    sec_insns = 0
    seen_secs = 0

    def _close_obj_sec() -> None:
        nonlocal cur_sym, cur_sec_lbl, bad_count
        cur_sym = ""
        if cur_sec_lbl is not None:
            if sec_funcs == 0 or sec_insns == 0:
                bad_count += 1
                errors.append(
                    f"{rel_src} ({tier}) [{arch}]: executable section ({cur_sec_lbl}) "
                    f"has funcs={sec_funcs}, insns={sec_insns}"
                )
            cur_sec_lbl = None

    if arch == "arm64":
        dis, _, exp_secs, _, dis_errs = disassemble_arm64_binary_with_meta(
            objdump_bin, obj_path, demangle=False
        )
        insn_count = 0
        bad_count = 0
        if dis_errs:
            bad_count += len(dis_errs)
            errors.extend(f"{rel_src} ({tier}) [arm64]: {e}" for e in dis_errs)
        for line in dis.splitlines():
            if verify_simd_spills.ARCHIVE_OR_FILE_BANNER_RE.match(line):
                _close_obj_sec()
                if is_macho_obj:
                    in_exec_sec = False
                continue
            s_lbl = verify_simd_spills.match_section_banner(line)
            if s_lbl is not None:
                _close_obj_sec()
                in_exec_sec = True
                cur_sec_lbl = s_lbl
                seen_secs += 1
                sec_funcs = 0
                sec_insns = 0
                continue
            fn_hdr = _match_disasm_func_header(
                line, is_macho_obj, in_exec_section=in_exec_sec, obj_name=obj_path.name
            )
            if fn_hdr is not None:
                cur_sym = fn_hdr
                in_exec_sec = True
                func_count += 1
                sec_funcs += 1
                continue
            parsed = parse_arm64_disasm_line(line)
            if parsed is None:
                continue
            if not cur_sym:
                bad_count += 1
                if bad_count <= 5:
                    errors.append(
                        f"{rel_src} ({tier}) [arm64]: instruction outside recognized function header: {line.strip()}"
                    )
                continue
            if (not is_macho_obj) and cur_sym.startswith("$d"):
                sec_insns += 1
                continue
            raw_word, mnem, code = parsed
            if not mnem or mnem.startswith(("<", ".")) or mnem in ("(bad)", "udf", "undefined"):
                bad_count += 1
                if bad_count <= 5:
                    errors.append(f"{rel_src} ({tier}): undecodable ARM64 instruction '{mnem}': {line.strip()}")
                continue
            insn_count += 1
            sec_insns += 1
            reason = check_arm64_instruction(tier, raw_word, mnem, code)
            if reason is not None:
                bad_count += 1
                if bad_count <= 5:
                    errors.append(f"{rel_src} ({tier}): {reason}: {line.strip()}")
        _close_obj_sec()
        if exp_secs is not None and seen_secs != exp_secs:
            bad_count += 1
            errors.append(
                f"{rel_src} ({tier}) [arm64]: disassembled {seen_secs}/{exp_secs} executable sections"
            )

        # Structural tier-scoped ARMv8.0-A baseline-feature decoding gate (P1-6):
        llvm_od = (
            objdump_bin
            if "llvm-objdump" in Path(objdump_bin).name
            else find_llvm_objdump_optional()
        )
        if llvm_od and insn_count > 0 and bad_count == 0:
            strict_dis, _, _, _, strict_errs = disassemble_arm64_binary_with_meta(
                llvm_od,
                obj_path,
                demangle=False,
                decode_flags=arm64_tier_strict_decode_flags(tier),
                preserve_decode_flags=True,
            )
            if strict_errs:
                bad_count += len(strict_errs)
                errors.extend(f"{rel_src} ({tier}) [arm64 strict decode]: {e}" for e in strict_errs)
            else:
                st_in_sec = not is_macho_obj
                st_sym = ""
                for sline in strict_dis.splitlines():
                    if verify_simd_spills.ARCHIVE_OR_FILE_BANNER_RE.match(sline):
                        st_sym = ""
                        if is_macho_obj:
                            st_in_sec = False
                        continue
                    if verify_simd_spills.match_section_banner(sline) is not None:
                        st_sym = ""
                        st_in_sec = True
                        continue
                    shdr = _match_disasm_func_header(
                        sline, is_macho_obj, in_exec_section=st_in_sec, obj_name=obj_path.name
                    )
                    if shdr is not None:
                        st_sym = shdr
                        st_in_sec = True
                        continue
                    if (not is_macho_obj) and st_sym.startswith("$d"):
                        continue
                    sparsed = parse_arm64_disasm_line(sline)
                    if sparsed is None:
                        continue
                    _, smnem, scode = sparsed
                    if (
                        not smnem
                        or smnem.startswith(("<", "."))
                        or smnem in ("(bad)", "udf", "undefined", "sys", "sysl")
                        or ARM64_UNNAMED_SYSREG_RE.search(scode)
                    ):
                        bad_count += 1
                        if bad_count <= 5:
                            errors.append(
                                f"{rel_src} ({tier}): instruction exceeds {tier} ARMv8.0-A ISA ceiling "
                                f"under strict tier decoder ('{smnem}'): {sline.strip()}"
                            )
    else:
        dis, _, exp_secs, _, dis_errs = disassemble_x86_binary_with_meta(
            objdump_bin, obj_path, demangle=False
        )
        insn_count = 0
        bad_count = 0
        if dis_errs:
            bad_count += len(dis_errs)
            errors.extend(f"{rel_src} ({tier}) [x86_64]: {e}" for e in dis_errs)
        for line in dis.splitlines():
            if verify_simd_spills.ARCHIVE_OR_FILE_BANNER_RE.match(line):
                _close_obj_sec()
                if is_macho_obj:
                    in_exec_sec = False
                continue
            s_lbl = verify_simd_spills.match_section_banner(line)
            if s_lbl is not None:
                _close_obj_sec()
                in_exec_sec = True
                cur_sec_lbl = s_lbl
                seen_secs += 1
                sec_funcs = 0
                sec_insns = 0
                continue
            fn_hdr = _match_disasm_func_header(
                line, is_macho_obj, in_exec_section=in_exec_sec, obj_name=obj_path.name
            )
            if fn_hdr is not None:
                cur_sym = fn_hdr
                in_exec_sec = True
                func_count += 1
                sec_funcs += 1
                continue
            m = INSN_RE.match(line)
            if not m:
                md = X86_DIRECTIVE_RE.match(line)
                if md:
                    dmnem = md.group(1).split()[0].lower()
                    bad_count += 1
                    if bad_count <= 5:
                        errors.append(f"{rel_src} ({tier}): undecodable instruction '{dmnem}': {line.strip()}")
                continue
            if "@ KIND_" in m.group(2):
                continue
            if not cur_sym:
                bad_count += 1
                if bad_count <= 5:
                    errors.append(
                        f"{rel_src} ({tier}) [x86_64]: instruction outside recognized function header: {line.strip()}"
                    )
                continue
            raw = [int(b, 16) for b in m.group(1).split()]
            raw_code = m.group(2).split("#")[0].strip()
            if raw_code.startswith("<unknown>"):
                code = "<unknown>"
                mnem = "(bad)"
            else:
                code = raw_code.split("<")[0].strip()
                mnem = parse_mnemonic(code)
            if not mnem:
                continue
            if mnem in ("(bad)", ".byte") or mnem.startswith("."):
                bad_count += 1
                if bad_count <= 5:
                    errors.append(f"{rel_src} ({tier}): undecodable instruction '{mnem}': {line.strip()}")
                continue
            insn_count += 1
            sec_insns += 1
            reason = check_instruction(
                tier, raw, mnem, code, allow_xgetbv=(rel_src.split(":", 1)[-1] == "src/cheetah_cpu.cpp")
            )
            if reason is not None:
                bad_count += 1
                if bad_count <= 5:
                    errors.append(f"{rel_src} ({tier}): {reason}: {line.strip()}")
        _close_obj_sec()
        if exp_secs is not None and seen_secs != exp_secs:
            bad_count += 1
            errors.append(
                f"{rel_src} ({tier}) [x86_64]: disassembled {seen_secs}/{exp_secs} executable sections"
            )

    if allow_empty_slice and insn_count == 0 and func_count == 0 and bad_count == 0:
        return 0, 0
    if func_count == 0:
        errors.append(f"{rel_src} ({tier}) [{arch}]: recognized 0 function headers in disassembly")
    if insn_count == 0:
        errors.append(f"{rel_src} ({tier}): decoded 0 machine instructions (empty/corrupt/slim-LTO object?)")

    if verbose:
        print(f"  [{tier:11s}] {rel_src:54s} insns={insn_count:7d} violations={bad_count}")
    return insn_count, bad_count


def audit_diag_off_symbols(artifacts: Iterable[Path], errors: List[str], arch: str = "x86_64") -> int:
    checked = 0
    for art in artifacts:
        if not art.is_file():
            continue
        checked += 1
        art_macho = is_macho_binary(art)
        nm_bin = find_nm_tool(arch, is_macho=art_macho)
        out = run_cmd([nm_bin, *macho_arch_args(arch, art_macho), "-C", str(art)])
        if (art.suffix == ".so" or ".so." in art.name) and not art_macho:
            out += "\n" + run_cmd([nm_bin, "-D", "-C", str(art)])
        hits = [ln.strip() for ln in out.splitlines() if POOL_DIAG_SYMBOL_RE.search(ln)]
        for h in hits[:5]:
            errors.append(f"Pool-Diag-OFF violation in {art.name}: {h}")
    return checked


def audit_shared_library(
    so_path: Path,
    header_exports: List[str],
    cmake_exports: List[str],
    errors: List[str],
    verbose: bool,
    arch: str = "x86_64",
) -> int:
    if arch == "arm64":
        if not verify_arm64_elf(so_path):
            errors.append(f"{so_path.name}: expected ARM64 (AArch64) ELF/Mach-O shared library")
            return 0
    else:
        if not verify_x86_64_elf(so_path):
            errors.append(f"{so_path.name}: expected x86-64 ELF/Mach-O shared library")
            return 0
    if header_exports != cmake_exports:
        only_hdr = sorted(set(header_exports) - set(cmake_exports))
        only_cm = sorted(set(cmake_exports) - set(header_exports))
        errors.append(
            f"include/cheetah.h ({len(header_exports)}) vs CMakeLists.txt ({len(cmake_exports)}) "
            f"export drift! only_hdr={only_hdr[:5]} only_cmake={only_cm[:5]}"
        )
    if len(header_exports) != EXPECTED_PUBLIC_EXPORT_COUNT:
        errors.append(
            f"Expected exactly {EXPECTED_PUBLIC_EXPORT_COUNT} CHEETAH_EXPORT symbols in "
            f"include/cheetah.h, found {len(header_exports)}"
        )

    is_macho_so = is_macho_binary(so_path)
    nm_bin = find_nm_tool(arch, is_macho=is_macho_so)
    defined_cheetah: List[str] = []
    non_cheetah: List[str] = []
    version_errors: List[str] = []
    if is_macho_so:
        nm_dyn = run_cmd([nm_bin, *macho_arch_args(arch, True), "-gU", str(so_path)])
        for line in nm_dyn.splitlines():
            cols = line.split()
            if len(cols) >= 3 and cols[1] in ("T", "D", "S", "B", "I"):
                raw_sym = cols[2]
                sym = raw_sym[1:] if raw_sym.startswith("_") else raw_sym
                if cols[1] == "T" and sym.startswith("cheetah_"):
                    defined_cheetah.append(sym)
                else:
                    non_cheetah.append(f"{cols[1]} {raw_sym}")
    else:
        nm_dyn = run_cmd([nm_bin, "-D", "--with-symbol-versions", "--defined-only", str(so_path)])
        for line in nm_dyn.splitlines():
            cols = line.split()
            if len(cols) >= 3 and cols[1] in ("T", "W", "D", "R", "B", "V", "u", "i", "I"):
                raw_sym = cols[2]
                sym = raw_sym.split("@")[0]
                ver = raw_sym.split("@@")[1] if "@@" in raw_sym else ""
                if cols[1] in ("i", "I"):
                    non_cheetah.append(f"{cols[1]} {sym}")
                    continue
                if sym in IGNORED_LINKER_DYNSYMS:
                    continue
                if cols[1] == "T" and sym.startswith("cheetah_"):
                    defined_cheetah.append(sym)
                    exp_ver = "CHEETAH_2.1" if sym in CHEETAH_2_1_EXPORTS else "CHEETAH_2.0"
                    if ver != exp_ver:
                        version_errors.append(f"{raw_sym} (expected @@{exp_ver})")
                else:
                    non_cheetah.append(f"{cols[1]} {sym}")
    if version_errors:
        errors.append(f"{so_path.name}: ELF symbol version mismatch: {version_errors[:8]}")

    defined_cheetah.sort()
    if defined_cheetah != header_exports:
        missing = sorted(set(header_exports) - set(defined_cheetah))
        extra = sorted(set(defined_cheetah) - set(header_exports))
        errors.append(
            f"{so_path.name}: export mismatch (got {len(defined_cheetah)}, expected {len(header_exports)}); "
            f"missing={missing[:5]} extra={extra[:5]}"
        )
    if non_cheetah:
        errors.append(f"{so_path.name}: unexpected non-cheetah/IFUNC dynamic exports: {non_cheetah[:10]}")

    if verbose:
        print(
            f"  [SHARED ABI ] {so_path.name:54s} exports={len(defined_cheetah)}/{len(header_exports)} "
            f"non_cheetah={len(non_cheetah)}"
        )
    return len(defined_cheetah)


def audit_linked_elf(
    elf_path: Path,
    simd_objs_by_tier: Dict[str, List[Path]],
    xgetbv_objs: Sequence[Path],
    errors: List[str],
    verbose: bool,
    arch: str = "x86_64",
) -> int:
    if arch == "arm64":
        if not verify_arm64_elf(elf_path):
            errors.append(f"{elf_path.name}: expected ARM64 (AArch64) ELF/Mach-O binary")
            return 0
    else:
        if not verify_x86_64_elf(elf_path):
            errors.append(f"{elf_path.name}: expected x86-64 ELF/Mach-O binary")
            return 0

    is_macho_elf = is_macho_binary(elf_path)
    nm_bin = find_nm_tool(arch, is_macho=is_macho_elf)
    objdump_bin = verify_simd_spills.find_objdump_for_target(elf_path)
    if arch == "arm64" and "llvm-objdump" not in Path(objdump_bin).name:
        opt_llvm = find_llvm_objdump_optional()
        if opt_llvm:
            objdump_bin = opt_llvm
    nm_bins: List[str] = [nm_bin]
    if "llvm-objdump" in Path(objdump_bin).name:
        sibling_nm = shutil.which(Path(objdump_bin).name.replace("llvm-objdump", "llvm-nm"))
        if sibling_nm and sibling_nm not in nm_bins:
            nm_bins.insert(0, sibling_nm)
        else:
            for cand_nm in ("llvm-nm-20", "llvm-nm-19", "llvm-nm-18", "llvm-nm-17", "llvm-nm"):
                fnm = shutil.which(cand_nm)
                if fnm and fnm not in nm_bins:
                    nm_bins.insert(0, fnm)
                    break
    nm_flag_sets = (["--defined-only"], ["-C", "--defined-only"]) if is_macho_elf else (["-C", "--defined-only"],)

    def _add_norm_sym(target_set: Set[str], sym_name: str) -> None:
        target_set.add(sym_name)
        if sym_name.startswith("_"):
            target_set.add(sym_name[1:])

    if arch == "arm64":
        allowed_arm64_pmull_syms: Set[str] = set()
        allowed_arm64_sha3_syms: Set[str] = set()
        allowed_arm64_sve2_syms: Set[str] = set()
        allowed_arm64_aes_syms: Set[str] = set()
        for obj in simd_objs_by_tier.get("neon_pmull", []):
            obj_m = macho_arch_args("arm64", is_macho_binary(obj))
            for cur_nm in nm_bins:
                for nm_flags in nm_flag_sets:
                    nm_out = run_cmd([cur_nm, *obj_m, *nm_flags, str(obj)])
                    for line in nm_out.splitlines():
                        parts = line.split(None, 2)
                        if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                            _add_norm_sym(allowed_arm64_pmull_syms, parts[2])
        for obj in simd_objs_by_tier.get("neon_aes", []):
            obj_m = macho_arch_args("arm64", is_macho_binary(obj))
            for cur_nm in nm_bins:
                for nm_flags in nm_flag_sets:
                    nm_out = run_cmd([cur_nm, *obj_m, *nm_flags, str(obj)])
                    for line in nm_out.splitlines():
                        parts = line.split(None, 2)
                        if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                            _add_norm_sym(allowed_arm64_aes_syms, parts[2])
        for obj in simd_objs_by_tier.get("neon_sha3", []):
            obj_m = macho_arch_args("arm64", is_macho_binary(obj))
            for cur_nm in nm_bins:
                for nm_flags in nm_flag_sets:
                    nm_out = run_cmd([cur_nm, *obj_m, *nm_flags, str(obj)])
                    for line in nm_out.splitlines():
                        parts = line.split(None, 2)
                        if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                            _add_norm_sym(allowed_arm64_sha3_syms, parts[2])
        for obj in simd_objs_by_tier.get("sve2", []):
            obj_m = macho_arch_args("arm64", is_macho_binary(obj))
            for cur_nm in nm_bins:
                for nm_flags in nm_flag_sets:
                    nm_out = run_cmd([cur_nm, *obj_m, *nm_flags, str(obj)])
                    for line in nm_out.splitlines():
                        parts = line.split(None, 2)
                        if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                            _add_norm_sym(allowed_arm64_sve2_syms, parts[2])

        dis, _, exp_secs, stub_secs, dis_errs = disassemble_arm64_binary_with_meta(
            objdump_bin, elf_path, demangle=True
        )
        cur_sym = ""
        in_exec_sec = not is_macho_elf
        cur_sec_lbl: Optional[str] = None
        sec_funcs = 0
        sec_insns = 0
        seen_secs = 0
        func_count = 0
        insn_count = 0
        leaks = 0
        if dis_errs:
            leaks += len(dis_errs)
            errors.extend(f"{elf_path.name}: {e}" for e in dis_errs)

        def _close_arm_linked_sec() -> None:
            nonlocal cur_sym, cur_sec_lbl, leaks
            cur_sym = ""
            if cur_sec_lbl is not None:
                if sec_funcs == 0 or sec_insns == 0:
                    leaks += 1
                    errors.append(
                        f"{elf_path.name}: executable section ({cur_sec_lbl}) "
                        f"has funcs={sec_funcs}, insns={sec_insns}"
                    )
                cur_sec_lbl = None

        crt_skip_syms = {
            "_init", "_fini", "_start",
            "__libc_csu_init", "__libc_csu_fini",
            "deregister_tm_clones", "register_tm_clones", "__do_global_dtors_aux",
            "frame_dummy", "call_weak_fn", "_dl_relocate_static_pie",
        }

        for line in dis.splitlines():
            if verify_simd_spills.ARCHIVE_OR_FILE_BANNER_RE.match(line):
                _close_arm_linked_sec()
                if is_macho_elf:
                    in_exec_sec = False
                continue
            s_lbl = verify_simd_spills.match_section_banner(line)
            if s_lbl is not None:
                _close_arm_linked_sec()
                in_exec_sec = True
                cur_sec_lbl = s_lbl
                seen_secs += 1
                sec_funcs = 0
                sec_insns = 0
                if s_lbl in stub_secs:
                    cur_sym = s_lbl.split(",")[-1]
                    func_count += 1
                    sec_funcs += 1
                continue
            fn_hdr = _match_disasm_func_header(
                line, is_macho_elf, in_exec_section=in_exec_sec, obj_name=elf_path.name
            )
            if fn_hdr is not None:
                cur_sym = fn_hdr
                in_exec_sec = True
                func_count += 1
                sec_funcs += 1
                continue
            if (not is_macho_elf) and (
                cur_sym.endswith("@plt") or cur_sym.startswith("$d") or cur_sym in crt_skip_syms
            ):
                sec_insns += 1
                continue
            parsed = parse_arm64_disasm_line(line)
            if parsed is None:
                continue
            if not cur_sym:
                leaks += 1
                if leaks <= 5:
                    errors.append(f"{elf_path.name}: ARM64 instruction outside recognized function header: {line.strip()}")
                continue
            raw_word, mnem, code = parsed
            # `ld.lld` pads inter-section `.text` alignment gaps in linked ELFs with architectural
            # `0x00000000` (`udf #0x0`, ARMv8.0-A trap padding analogous to x86-64 `int3`).
            if raw_word == 0 and mnem == "udf":
                sec_insns += 1
                continue
            if not mnem or mnem.startswith(("<", ".")) or mnem in ("(bad)", "udf", "undefined"):
                leaks += 1
                if leaks <= 5:
                    errors.append(f"{elf_path.name}: undecodable ARM64 instruction '{mnem}' in <{cur_sym}>: {line.strip()}")
                continue
            insn_count += 1
            sec_insns += 1
            base_sym = re.sub(r"\.(?:cold|part|isra|constprop).*$", "", cur_sym)
            norm_sym = base_sym[1:] if base_sym.startswith("_") else base_sym
            if (not is_macho_elf) and (
                is_allowed_static_runtime_insn(base_sym, mnem) or is_allowed_static_runtime_insn(norm_sym, mnem)
            ):
                continue
            if (
                cur_sym in allowed_arm64_sve2_syms
                or base_sym in allowed_arm64_sve2_syms
                or norm_sym in allowed_arm64_sve2_syms
            ):
                eff_tier = "sve2"
            elif (
                cur_sym in allowed_arm64_sha3_syms
                or base_sym in allowed_arm64_sha3_syms
                or norm_sym in allowed_arm64_sha3_syms
            ):
                eff_tier = "neon_sha3"
            elif (
                cur_sym in allowed_arm64_pmull_syms
                or base_sym in allowed_arm64_pmull_syms
                or norm_sym in allowed_arm64_pmull_syms
            ):
                eff_tier = "neon_pmull"
            elif (
                cur_sym in allowed_arm64_aes_syms
                or base_sym in allowed_arm64_aes_syms
                or norm_sym in allowed_arm64_aes_syms
            ):
                eff_tier = "neon_aes"
            else:
                eff_tier = "baseline"
            reason = check_arm64_instruction(eff_tier, raw_word, mnem, code)
            if reason is not None:
                leaks += 1
                if leaks <= 5:
                    errors.append(f"{elf_path.name}: {reason} in <{cur_sym}>: {line.strip()}")
        _close_arm_linked_sec()
        if exp_secs is not None and seen_secs != exp_secs:
            leaks += 1
            errors.append(
                f"{elf_path.name}: disassembled {seen_secs}/{exp_secs} executable ARM64 sections"
            )

        # Structural tier-scoped feature decoding pass across baseline, neon_sha3, and sve2 functions (P1-6):
        llvm_od = (
            objdump_bin
            if "llvm-objdump" in Path(objdump_bin).name
            else find_llvm_objdump_optional()
        )
        if llvm_od and insn_count > 0 and leaks == 0:
            active_linked_tiers = ["baseline"]
            if allowed_arm64_pmull_syms:
                active_linked_tiers.append("neon_pmull")
            if allowed_arm64_aes_syms:
                active_linked_tiers.append("neon_aes")
            if allowed_arm64_sha3_syms:
                active_linked_tiers.append("neon_sha3")
            if allowed_arm64_sve2_syms:
                active_linked_tiers.append("sve2")
            for chk_tier in active_linked_tiers:
                if leaks > 0:
                    break
                s_dis, _, _, s_stubs, s_errs = disassemble_arm64_binary_with_meta(
                    llvm_od,
                    elf_path,
                    demangle=True,
                    decode_flags=arm64_tier_strict_decode_flags(chk_tier),
                    preserve_decode_flags=True,
                )
                if s_errs:
                    leaks += len(s_errs)
                    errors.extend(f"{elf_path.name} [strict {chk_tier} decode]: {e}" for e in s_errs)
                    break
                st_in_sec = not is_macho_elf
                st_sym = ""
                for sline in s_dis.splitlines():
                    if verify_simd_spills.ARCHIVE_OR_FILE_BANNER_RE.match(sline):
                        st_sym = ""
                        if is_macho_elf:
                            st_in_sec = False
                        continue
                    slbl = verify_simd_spills.match_section_banner(sline)
                    if slbl is not None:
                        st_sym = slbl.split(",")[-1] if slbl in s_stubs else ""
                        st_in_sec = True
                        continue
                    shdr = _match_disasm_func_header(
                        sline, is_macho_elf, in_exec_section=st_in_sec, obj_name=elf_path.name
                    )
                    if shdr is not None:
                        st_sym = shdr
                        st_in_sec = True
                        continue
                    if not st_sym:
                        continue
                    if (not is_macho_elf) and (
                        st_sym.endswith("@plt")
                        or st_sym.startswith("$d")
                        or st_sym in crt_skip_syms
                    ):
                        continue
                    b_sym = re.sub(r"\.(?:cold|part|isra|constprop).*$", "", st_sym)
                    n_sym = b_sym[1:] if b_sym.startswith("_") else b_sym
                    if (not is_macho_elf) and (
                        LIBGCC_AARCH64_LSE_STUB_RE.match(b_sym)
                        or LIBGCC_AARCH64_LSE_STUB_RE.match(n_sym)
                    ):
                        continue
                    if (
                        st_sym in allowed_arm64_sve2_syms
                        or b_sym in allowed_arm64_sve2_syms
                        or n_sym in allowed_arm64_sve2_syms
                    ):
                        sym_tier = "sve2"
                    elif (
                        st_sym in allowed_arm64_sha3_syms
                        or b_sym in allowed_arm64_sha3_syms
                        or n_sym in allowed_arm64_sha3_syms
                    ):
                        sym_tier = "neon_sha3"
                    elif (
                        st_sym in allowed_arm64_pmull_syms
                        or b_sym in allowed_arm64_pmull_syms
                        or n_sym in allowed_arm64_pmull_syms
                    ):
                        sym_tier = "neon_pmull"
                    elif (
                        st_sym in allowed_arm64_aes_syms
                        or b_sym in allowed_arm64_aes_syms
                        or n_sym in allowed_arm64_aes_syms
                    ):
                        sym_tier = "neon_aes"
                    else:
                        sym_tier = "baseline"
                    if sym_tier != chk_tier:
                        continue
                    sparsed = parse_arm64_disasm_line(sline)
                    if sparsed is None:
                        continue
                    sword, smnem, scode = sparsed
                    if sword == 0 and smnem == "udf":
                        continue
                    if (
                        not smnem
                        or smnem.startswith(("<", "."))
                        or smnem in ("(bad)", "udf", "undefined", "sys", "sysl")
                        or ARM64_UNNAMED_SYSREG_RE.search(scode)
                    ):
                        leaks += 1
                        if leaks <= 5:
                            errors.append(
                                f"{elf_path.name}: instruction in {chk_tier} <{st_sym}> exceeds "
                                f"ARMv8.0-A tier ISA ceiling ('{smnem}'): {sline.strip()}"
                            )

        if func_count == 0:
            errors.append(f"{elf_path.name}: recognized 0 function headers in linked ARM64 binary")
        if insn_count == 0:
            errors.append(f"{elf_path.name}: decoded 0 machine instructions in linked ARM64 binary")
        if verbose:
            print(f"  [LINKED ELF ] {elf_path.name:54s} insns={insn_count:7d} leaks={leaks}")
        return insn_count

    allowed_simd_syms: Set[str] = set()
    allowed_evex_syms: Set[str] = set()
    allowed_xgetbv_syms: Set[str] = set()
    for tier, objs in simd_objs_by_tier.items():
        for obj in objs:
            obj_m = macho_arch_args("x86_64", is_macho_binary(obj))
            for cur_nm in nm_bins:
                for nm_flags in nm_flag_sets:
                    nm_out = run_cmd([cur_nm, *obj_m, *nm_flags, str(obj)])
                    for line in nm_out.splitlines():
                        parts = line.split(None, 2)
                        if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                            _add_norm_sym(allowed_simd_syms, parts[2])
                            if tier in ("avx512", "avx512_gfni", "avx512_vaes"):
                                _add_norm_sym(allowed_evex_syms, parts[2])
    for obj in xgetbv_objs:
        obj_m = macho_arch_args("x86_64", is_macho_binary(obj))
        for cur_nm in nm_bins:
            for nm_flags in nm_flag_sets:
                nm_out = run_cmd([cur_nm, *obj_m, *nm_flags, str(obj)])
                for line in nm_out.splitlines():
                    parts = line.split(None, 2)
                    if len(parts) == 3 and parts[1] in ("T", "t", "W", "w"):
                        _add_norm_sym(allowed_xgetbv_syms, parts[2])

    dis, _, x_exp_secs, x_stub_secs, x_dis_errs = disassemble_x86_binary_with_meta(
        objdump_bin, elf_path, demangle=True
    )
    cur_sym = ""
    in_exec_sec = not is_macho_elf
    x_cur_sec: Optional[str] = None
    x_sec_funcs = 0
    x_sec_insns = 0
    x_seen_secs = 0
    func_count = 0
    insn_count = 0
    leaks = 0
    if x_dis_errs:
        leaks += len(x_dis_errs)
        errors.extend(f"{elf_path.name}: {e}" for e in x_dis_errs)

    def _close_x86_linked_sec() -> None:
        nonlocal cur_sym, x_cur_sec, leaks
        cur_sym = ""
        if x_cur_sec is not None:
            if x_sec_funcs == 0 or x_sec_insns == 0:
                leaks += 1
                errors.append(
                    f"{elf_path.name}: executable section ({x_cur_sec}) "
                    f"has funcs={x_sec_funcs}, insns={x_sec_insns}"
                )
            x_cur_sec = None

    for line in dis.splitlines():
        if verify_simd_spills.ARCHIVE_OR_FILE_BANNER_RE.match(line):
            _close_x86_linked_sec()
            if is_macho_elf:
                in_exec_sec = False
            continue
        s_lbl = verify_simd_spills.match_section_banner(line)
        if s_lbl is not None:
            _close_x86_linked_sec()
            in_exec_sec = True
            x_cur_sec = s_lbl
            x_seen_secs += 1
            x_sec_funcs = 0
            x_sec_insns = 0
            if s_lbl in x_stub_secs:
                cur_sym = s_lbl.split(",")[-1]
                func_count += 1
                x_sec_funcs += 1
            continue
        fn_hdr = _match_disasm_func_header(
            line, is_macho_elf, in_exec_section=in_exec_sec, obj_name=elf_path.name
        )
        if fn_hdr is not None:
            cur_sym = fn_hdr
            in_exec_sec = True
            func_count += 1
            x_sec_funcs += 1
            continue
        if (not is_macho_elf) and (
            cur_sym.endswith("@plt")
            or cur_sym in (
                "_init", "_fini", "_start",
                "deregister_tm_clones", "register_tm_clones", "__do_global_dtors_aux", "frame_dummy",
            )
        ):
            x_sec_insns += 1
            continue
        m = INSN_RE.match(line)
        if not m:
            md = X86_DIRECTIVE_RE.match(line)
            if md:
                dmnem = md.group(1).split()[0].lower()
                leaks += 1
                if leaks <= 5:
                    errors.append(f"{elf_path.name}: undecodable instruction '{dmnem}' in <{cur_sym}>: {line.strip()}")
            continue
        if "@ KIND_" in m.group(2):
            continue
        if not cur_sym:
            leaks += 1
            if leaks <= 5:
                errors.append(f"{elf_path.name}: x86-64 instruction outside recognized function header: {line.strip()}")
            continue
        raw = [int(b, 16) for b in m.group(1).split()]
        raw_code = m.group(2).split("#")[0].strip()
        if raw_code.startswith("<unknown>"):
            code = "<unknown>"
            mnem = "(bad)"
        else:
            code = raw_code.split("<")[0].strip()
            mnem = parse_mnemonic(code)
        if not mnem:
            continue
        if mnem in ("(bad)", ".byte"):
            leaks += 1
            if leaks <= 5:
                errors.append(f"{elf_path.name}: undecodable instruction '{mnem}' in <{cur_sym}>: {line.strip()}")
            continue
        insn_count += 1
        x_sec_insns += 1
        base_sym = re.sub(r"\.(?:cold|part|isra|constprop).*$", "", cur_sym)
        norm_sym = base_sym[1:] if base_sym.startswith("_") else base_sym
        if has_evex_prefix(raw) or EVEX_OPERAND_RE.search(code):
            if (
                cur_sym not in allowed_evex_syms
                and base_sym not in allowed_evex_syms
                and norm_sym not in allowed_evex_syms
            ):
                leaks += 1
                if leaks <= 5:
                    errors.append(
                        f"{elf_path.name}: EVEX leaked outside AVX-512 leaf in <{cur_sym}>: {line.strip()}"
                    )
            continue
        if (
            cur_sym in allowed_simd_syms
            or base_sym in allowed_simd_syms
            or norm_sym in allowed_simd_syms
        ):
            continue
        if (not is_macho_elf) and (
            is_allowed_static_runtime_insn(base_sym, mnem) or is_allowed_static_runtime_insn(norm_sym, mnem)
        ):
            continue
        reason = check_instruction(
            "baseline", raw, mnem, code,
            allow_xgetbv=(
                cur_sym in allowed_xgetbv_syms
                or base_sym in allowed_xgetbv_syms
                or norm_sym in allowed_xgetbv_syms
            ),
        )
        if reason is not None:
            leaks += 1
            if leaks <= 5:
                errors.append(f"{elf_path.name}: {reason} in <{cur_sym}>: {line.strip()}")

    if insn_count == 0:
        errors.append(f"{elf_path.name}: decoded 0 machine instructions in linked ELF")
    _close_x86_linked_sec()
    if x_exp_secs is not None and x_seen_secs != x_exp_secs:
        leaks += 1
        errors.append(
            f"{elf_path.name}: disassembled {x_seen_secs}/{x_exp_secs} executable x86-64 sections"
        )
    if func_count == 0:
        errors.append(f"{elf_path.name}: recognized 0 function headers in linked x86-64 binary")
    if insn_count == 0:
        errors.append(f"{elf_path.name}: decoded 0 machine instructions in linked x86-64 binary")
    if verbose:
        print(f"  [LINKED ELF ] {elf_path.name:54s} insns={insn_count:7d} leaks={leaks}")
    return insn_count


# ---------------------------------------------------------------------------
# Built-in Classifier Self-Test Fixtures (BUG-29)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    # Positive (must PASS: reason is None)
    must_pass = [
        ("baseline", [0x66, 0x0F, 0xEF, 0xC0], "pxor", "pxor   %xmm0,%xmm0"),
        ("baseline", [0x66, 0x0F, 0xC5, 0xC0, 0x01], "pextrw", "pextrw $0x1,%xmm0,%eax"),
        ("baseline", [0xF3, 0x0F, 0xBC, 0xC2], "tzcnt", "tzcnt  %edx,%eax"),
        ("baseline", [0xF3, 0x48, 0x0F, 0xBC, 0xC0], "tzcnt", "tzcnt  %rax,%rax"),
        ("ssse3", [0x66, 0x0F, 0x38, 0x00, 0xC1], "pshufb", "pshufb %xmm1,%xmm0"),
        ("avx2", [0xC4, 0xE2, 0x7D, 0x00, 0xC1], "vpshufb", "vpshufb %ymm1,%ymm0,%ymm0"),
        ("avx2_gfni", [0xC4, 0xE2, 0x7D, 0xCF, 0xC1], "vgf2p8mulb", "vgf2p8mulb %ymm1,%ymm0,%ymm0"),
        ("avx2_gfni", [0xC4, 0xE2, 0x78, 0xF2, 0xC1], "andn", "andn   %ecx,%eax,%eax"),
        ("avx512", [0x62, 0xF2, 0x7D, 0x48, 0x00, 0xC1], "vpshufb", "vpshufb %zmm1,%zmm0,%zmm0"),
        ("avx512", [0x62, 0xF3, 0x75, 0x48, 0x25, 0xC2, 0x96], "vpternlogd", "vpternlogd $0x96,%zmm2,%zmm1,%zmm0"),
        ("avx512_gfni", [0x62, 0xF2, 0x7D, 0x48, 0xCF, 0xC1], "vgf2p8mulb", "vgf2p8mulb %zmm1,%zmm0,%zmm0"),
        ("aesni", [0x66, 0x0F, 0x38, 0xDC, 0xC1], "aesenc", "aesenc %xmm1,%xmm0"),
        ("avx512_vaes", [0x62, 0xF2, 0x7D, 0x48, 0xDC, 0xC1], "vaesenc", "vaesenc %zmm1,%zmm0,%zmm0"),
    ]
    # Negative (must FAIL: reason is not None)
    must_fail = [
        ("baseline", [0xC5, 0xF9, 0xEF, 0xC0], "vpxor", "vpxor  %xmm0,%xmm0,%xmm0"),
        ("baseline", [0x62, 0xF1, 0xFD, 0x48, 0xEF, 0xC0], "vpxorq", "vpxorq %zmm0,%zmm0,%zmm0"),
        ("baseline", [0x66, 0x0F, 0x38, 0x00, 0xC1], "pshufb", "pshufb %xmm1,%xmm0"),
        ("baseline", [0x66, 0x0F, 0x3A, 0x15, 0x00, 0x01], "pextrw", "pextrw $0x1,%xmm0,(%rax)"),
        ("baseline", [0x48, 0x0F, 0xC7, 0x08], "cmpxchg16b", "cmpxchg16b (%rax)"),
        ("baseline", [0x66, 0x0F, 0x38, 0xDC, 0xC1], "aesenc", "aesenc %xmm1,%xmm0"),
        ("baseline", [0x66, 0x0F, 0x3A, 0x44, 0xC1, 0x00], "pclmulqdq", "pclmulqdq $0x0,%xmm1,%xmm0"),
        ("baseline", [0x66, 0x0F, 0x38, 0xF6, 0xC1], "adcx", "adcx   %ecx,%eax"),
        ("baseline", [0xF3, 0x0F, 0x38, 0xF6, 0xC1], "adox", "adox   %ecx,%eax"),
        ("baseline", [0x0F, 0x38, 0xF0, 0x00], "movbe", "movbe  (%rax),%eax"),
        ("baseline", [0x0F, 0xC7, 0xF0], "rdrand", "rdrand %eax"),
        ("baseline", [0xF3, 0x0F, 0xB8, 0xC0], "popcnt", "popcnt %eax,%eax"),
        ("baseline", [0xF3, 0x0F, 0xBD, 0xC0], "lzcnt", "lzcnt  %eax,%eax"),
        ("baseline", [0x9F], "lahf", "lahf"),
        ("baseline", [0x9E], "sahf", "sahf"),
        ("baseline", [0xF3, 0x0F, 0xAE, 0xC0], "rdfsbase", "rdfsbase %eax"),
        ("baseline", [0x0F, 0x01, 0xC8], "monitor", "monitor"),
        ("baseline", [0xC4, 0xE2, 0x79, 0x98, 0xC1], "vfmadd132pd", "vfmadd132pd %xmm1,%xmm0,%xmm0"),
        ("ssse3", [0xC5, 0xF9, 0xEF, 0xC0], "vpxor", "vpxor  %xmm0,%xmm0,%xmm0"),
        ("ssse3", [0x66, 0x0F, 0x3A, 0x15, 0x00, 0x01], "pextrw", "pextrw $0x1,%xmm0,(%rax)"),
        ("avx2", [0xC4, 0xE2, 0x7D, 0xCF, 0xC1], "vgf2p8mulb", "vgf2p8mulb %ymm1,%ymm0,%ymm0"),
        ("avx2", [0xC4, 0xE2, 0x78, 0xF2, 0xC1], "andn", "andn   %ecx,%eax,%eax"),
        ("avx2", [0x62, 0xF2, 0x7D, 0x48, 0x00, 0xC1], "vpshufb", "vpshufb %zmm1,%zmm0,%zmm0"),
        ("avx2_gfni", [0x62, 0xF2, 0x7D, 0x48, 0xCF, 0xC1], "vgf2p8mulb", "vgf2p8mulb %zmm1,%zmm0,%zmm0"),
        ("avx2_gfni", [0xC5, 0xF8, 0x92, 0xC8], "kmovw", "kmovw  %eax,%k1"),
        ("avx512", [0x62, 0xF2, 0x7D, 0x48, 0xCF, 0xC1], "vgf2p8mulb", "vgf2p8mulb %zmm1,%zmm0,%zmm0"),
        ("avx512", [0xC4, 0xE2, 0x78, 0xF2, 0xC1], "andn", "andn   %ecx,%eax,%eax"),
        ("avx512", [0xF3, 0x0F, 0xB8, 0xC0], "popcnt", "popcnt %eax,%eax"),
        ("avx512", [0x62, 0xF2, 0x7D, 0x48, 0x8D, 0xC1], "vpermb", "vpermb %zmm1,%zmm0,%zmm0"),
        ("avx512", [0x62, 0xF2, 0xFD, 0x48, 0xC4, 0xC1], "vpconflictq", "vpconflictq %zmm1,%zmm0"),
        ("avx512_gfni", [0x62, 0xF2, 0x7D, 0x48, 0x8D, 0xC1], "vpermb", "vpermb %zmm1,%zmm0,%zmm0"),
        ("avx512_gfni", [0x62, 0xF2, 0x7D, 0x48, 0x50, 0xC1], "vpdpbusd", "vpdpbusd %zmm1,%zmm0,%zmm0"),
        ("avx512_gfni", [0x62, 0xF2, 0xFD, 0x48, 0xC4, 0xC1], "vpconflictq", "vpconflictq %zmm1,%zmm0"),
        ("avx512_gfni", [0x62, 0xF5, 0x7C, 0x48, 0x58, 0xC1], "vaddph", "vaddph %zmm1,%zmm0,%zmm0"),
        ("avx512_gfni", [0x62, 0xF6, 0x75, 0x48, 0x98, 0xC1], "vfmadd132ph", "vfmadd132ph %zmm1,%zmm1,%zmm0"),
        ("avx512_gfni", [0x62, 0xF6, 0x77, 0x48, 0x56, 0xC1], "vfcmaddcph", "vfcmaddcph %zmm1,%zmm1,%zmm0"),
        ("avx512_gfni", [0x62, 0xF5, 0x7C, 0x48, 0x5B, 0xC1], "vcvtph2dq", "vcvtph2dq %ymm1,%zmm0"),
        ("avx512_gfni", [0x62, 0xF5, 0x7D, 0x48, 0x1D, 0xC1], "vcvtps2phx", "vcvtps2phx %zmm1,%ymm0"),
        ("avx512_gfni", [0x62, 0xF3, 0x7C, 0x48, 0xC2, 0xC9, 0x00], "vcmpeqph", "vcmpeqph %zmm1,%zmm0,%k1"),
        ("avx512_gfni", [0x62, 0xF5, 0x7E, 0x08, 0x2C, 0xC0], "vcvttsh2si", "vcvttsh2si %xmm0,%eax"),
        ("avx512_gfni", [0x62, 0xF5, 0x7E, 0x08, 0x78, 0xC0], "vcvttsh2usi", "vcvttsh2usi %xmm0,%eax"),
        ("avx512_gfni", [0xC4, 0xE3, 0x79, 0x1D, 0xC1, 0x00], "vcvtps2ph", "vcvtps2ph $0x0,%xmm0,%xmm1"),
        ("avx512", [0xC4, 0xE2, 0x79, 0x13, 0xC1], "vcvtph2ps", "vcvtph2ps %xmm1,%xmm0"),
        ("baseline", [0x0F, 0x01, 0xD0], "xgetbv", "xgetbv"),
    ]
    failures: List[str] = []
    if check_instruction("baseline", [0x0F, 0x01, 0xD0], "xgetbv", "xgetbv", allow_xgetbv=True) is not None:
        failures.append("FALSE POSITIVE (baseline allow_xgetbv=True, xgetbv)")
    if not is_allowed_static_runtime_insn("std::(anonymous namespace)::__x86_rdrand(void*)", "rdrand"):
        failures.append("FALSE POSITIVE (libstdc++ __x86_rdrand allowlist)")
    if not is_allowed_static_runtime_insn("_Unwind_RaiseException", "rdsspq"):
        failures.append("FALSE POSITIVE (libgcc_eh _Unwind_RaiseException rdsspq allowlist)")
    if is_allowed_static_runtime_insn("cheetah_plan_encode", "rdrand"):
        failures.append("FALSE NEGATIVE (cheetah_plan_encode must never allow rdrand)")
    if is_allowed_static_runtime_insn("cheetah_plan_encode", "rdsspq"):
        failures.append("FALSE NEGATIVE (cheetah_plan_encode must never allow rdsspq)")
    if is_allowed_static_runtime_insn("_Unwind_RaiseException", "vpxor"):
        failures.append("FALSE NEGATIVE (_Unwind_RaiseException must never allow vpxor)")
    for tier, raw, mnem, code in must_pass:
        r = check_instruction(tier, raw, mnem, code)
        if r is not None:
            failures.append(f"FALSE POSITIVE ({tier}, {mnem}): {r}")
    for tier, raw, mnem, code in must_fail:
        r = check_instruction(tier, raw, mnem, code)
        if r is None:
            failures.append(f"FALSE NEGATIVE ({tier}, {mnem}): escaped audit!")

    macho_x86_line = "       4: 62 f3 fd 48 ce 87 56 34 12 00 5a     \tvgf2p8affineqb\t$0x5a, 0x123456(%rdi), %zmm0, %zmm0"
    m_macho = INSN_RE.match(macho_x86_line)
    if not m_macho:
        failures.append("X86 MACHO INSN_RE PARSE FAIL on space-after-colon objdump line")
    else:
        raw_m = [int(b, 16) for b in m_macho.group(1).split()]
        code_m = m_macho.group(2).strip()
        mnem_m = parse_mnemonic(code_m)
        if check_instruction("avx512_gfni", raw_m, mnem_m, code_m) is not None:
            failures.append("X86 MACHO FALSE POSITIVE (avx512_gfni, vgf2p8affineqb)")
        if check_instruction("baseline", raw_m, mnem_m, code_m) is None:
            failures.append("X86 MACHO FALSE NEGATIVE (baseline, vgf2p8affineqb)")

    le_macho_arm64 = struct.pack("<II", MACHO_MH_MAGIC_64, MACHO_CPU_TYPE_ARM64)
    le_macho_x86 = struct.pack("<II", MACHO_MH_MAGIC_64, MACHO_CPU_TYPE_X86_64)
    if detect_macho_cputypes_bytes(le_macho_arm64) != {MACHO_CPU_TYPE_ARM64}:
        failures.append("MACHO HEADER PARSE FAIL (64-bit arm64 Mach-O)")
    if detect_macho_cputypes_bytes(le_macho_x86) != {MACHO_CPU_TYPE_X86_64}:
        failures.append("MACHO HEADER PARSE FAIL (64-bit x86_64 Mach-O)")

    arm64_must_pass = [
        ("baseline", "   0: 6e221c20 	eor	v0.16b, v1.16b, v2.16b"),
        ("neon",     "   4: 4e020020 	tbl	v0.16b, { v1.16b }, v2.16b"),
        ("neon",     "   8: 0e22e023 	pmull	v3.8h, v1.8b, v2.8b"),
        ("neon",     "   c: 4e22e024 	pmull2	v4.8h, v1.16b, v2.16b"),
        ("neon",     "  10: 4e628420 	add	v0.8h, v1.8h, v2.8h"),
        ("baseline", "  14: 1ee24020 	fcvt	s0, h1"),
        ("baseline", "  18: 54fffa21 	b.ne	8398 <fn+0x128>"),
        ("baseline", "  1c: d65f03c0 	ret"),
        ("neon_pmull", "  1c: 0ee2e020 	pmull	v0.1q, v1.1d, v2.1d"),
        ("neon_aes", "  be: 4e284820 	aese	v0.16b, v1.16b"),
        ("neon_aes", "  bf: 4e286820 	aesmc	v0.16b, v1.16b"),
        ("neon_sha3", "  20: ce020820 	eor3	v0.16b, v1.16b, v2.16b, v3.16b"),
        ("neon_sha3", "  24: ce220820 	bcax	v0.16b, v1.16b, v2.16b, v3.16b"),
        ("neon_sha3", "  28: ce820420 	xar	v0.2d, v1.2d, v2.2d, #1"),
        ("sve2",      "  2c: ce020820 	eor3	v0.16b, v1.16b, v2.16b, v3.16b"),
        ("sve2",      "  30: 2518e3e0 	ptrue	p0.b"),
        ("sve2",      "  34: 04203000 	eor	z0.d, z0.d, z1.d"),
        ("sve2",      "  38: a4002000 	ld1rqb	{z0.b}, p0/z, [x0]"),
        ("sve2",      "  3c: 45216820 	pmullb	z0.h, z1.b, z2.b"),
        # Darwin / Apple llvm-objdump mnemonic-suffixed ARMv8.0-A & +sha3 forms:
        ("baseline",  "  40: 6e221c20 	eor.16b	v0, v1, v2"),
        ("neon",      "  44: 4e020020 	tbl.16b	v0, { v1 }, v2"),
        ("neon",      "  48: 0e22e023 	pmull.8h	v3, v1, v2"),
        ("neon",      "  4c: 4e628420 	add.8h	v0, v1, v2"),
        ("neon_sha3", "  50: ce020820 	eor3.16b	v0, v1, v2, v3"),
        ("neon_sha3", "  54: ce220820 	bcax.16b	v0, v1, v2, v3"),
        ("neon_sha3", "  58: ce820420 	xar.2d	v0, v1, v2, #1"),
    ]
    arm64_must_fail = [
        ("baseline", "   0: 0ee2e020 	pmull	v0.1q, v1.1d, v2.1d"),
        ("neon",     "   4: 4ee2e020 	pmull2	v0.1q, v1.2d, v2.2d"),
        # Raw-word PMULL64 with Rm=v2 != v0 and stripped operand suffixes (CH-P1-06d):
        ("neon",     "   8: 0ee2e020 	pmull	v0, v1, v2"),
        # <unknown> and .inst undecoded lines (CH-P1-06a):
        ("baseline", "   c: 20 e0 e2 0e 	<unknown>"),
        ("neon",     "  10: 0ee2e020 	.inst	0x0ee2e020 ; undefined"),
        # Bare SVE z0..z31 / p0..p15 loads/stores without .b/.d or /z suffix (CH-P1-06c):
        ("neon",     "  14: 85804000 	ldr	z0, [x0]"),
        ("baseline", "  18: 85800000 	ldr	p0, [x0]"),
        # ARMv8.2-A FEAT_FP16 scalar & vector half-precision arithmetic (CH-P1-06b):
        ("baseline", "  1c: 1ee22820 	fadd	h0, h1, h2"),
        ("neon",     "  20: 4e42d420 	fadd	v0.8h, v1.8h, v2.8h"),
        ("neon",     "  24: 0e421420 	fmla	v0.4h, v1.4h, v2.4h"),
        ("baseline", "  28: 1ee60020 	fmov	h0, w1"),
        ("neon",     "  2c: 4e284820 	aese	v0.16b, v1.16b"),
        ("neon",     "  30: 5e024020 	sha256h	q0, q1, v2.4s"),
        ("neon",     "  34: ce020820 	eor3	v0.16b, v1.16b, v2.16b, v3.16b"),
        ("neon",     "  38: ce220820 	bcax	v0.16b, v1.16b, v2.16b, v3.16b"),
        ("neon",     "  3c: ce820420 	xar	v0.2d, v1.2d, v2.2d, #1"),
        ("neon",     "  40: 04203000 	eor	z0.d, z0.d, z1.d"),
        ("baseline", "  44: 2518e3e0 	ptrue	p0.b"),
        ("baseline", "  48: 1ac15000 	crc32cb	w0, w0, w1"),
        ("baseline", "  4c: c8e1fc20 	casal	x1, x0, [x1]"),
        ("baseline", "  50: f8e10020 	ldaddal	x1, x0, [x1]"),
        ("neon",     "  54: 6e829420 	udot	v0.4s, v1.16b, v2.16b"),
        ("neon",     "  58: 4e82a420 	smmla	v0.4s, v1.16b, v2.16b"),
        ("neon",     "  5c: 6e42ec20 	bfmmla	v0.4s, v1.8h, v2.8h"),
        # R3 CH-P1-06 10+ mechanically reproduced escapes (FEAT_FP16/FHM/FCMA, reg-free/GP SVE, raw-only hex):
        ("baseline", "  60: 1fc20c20 	fmadd	h0, h1, h2, h3"),
        ("baseline", "  64: 1fc28c20 	fmsub	h0, h1, h2, h3"),
        ("baseline", "  68: 1fe20c20 	fnmadd	h0, h1, h2, h3"),
        ("baseline", "  6c: 1fe28c20 	fnmsub	h0, h1, h2, h3"),
        ("neon",     "  70: 6ec2d420 	fabd	v0.8h, v1.8h, v2.8h"),
        ("neon",     "  74: 6e30f820 	fmaxv	h0, v1.8h"),
        ("neon",     "  78: 6eb0f820 	fminv	h0, v1.8h"),
        ("neon",     "  7c: 6e30c820 	fmaxnmv	h0, v1.8h"),
        ("neon",     "  80: 6eb0c820 	fminnmv	h0, v1.8h"),
        ("neon",     "  84: 0e22ec20 	fmlal	v0.4s, v1.4h, v2.4h"),
        ("neon",     "  88: 6e82c420 	fcmla	v0.4s, v1.4s, v2.4s, #0"),
        ("baseline", "  8c: 252c9000 	setffr"),
        ("baseline", "  90: 25289000 	wrffr	p0.b"),
        ("baseline", "  94: 2519f000 	rdffr	p0.b"),
        ("baseline", "  98: 0430f400 	sqincb	x0"),
        ("baseline", "  9c: 04e0fc01 	uqdecd	x1"),
        ("baseline", "  a0: 25208000 	cntp	x0, p0, p1.b"),
        # Darwin / Apple llvm-objdump mnemonic-suffixed forbidden forms:
        ("baseline", "  a4: ce020820 	eor3.16b	v0, v1, v2, v3"),
        ("neon",     "  a8: ce020820 	eor3.16b	v0, v1, v2, v3"),
        ("neon",     "  ac: ce220820 	bcax.16b	v0, v1, v2, v3"),
        ("neon",     "  b0: ce820420 	xar.2d	v0, v1, v2, #1"),
        ("baseline", "  b4: 4e42d420 	fadd.8h	v0, v1, v2"),
        ("neon",     "  b8: 0e421420 	fmla.4h	v0, v1, v2"),
        ("neon",     "  bc: 4e284820 	aese.16b	v0, v1"),
        ("neon",     "  c0: 0ee2e020 	pmull.1q	v0, v1, v2"),
        ("neon",     "  c4: 6e829420 	udot.4s	v0, v1, v2"),
        # SME SVCR system-register accesses (named & raw sysreg spellings across all ARM64 tiers):
        ("baseline", "  c8: d53b4240 	mrs	x0, svcr"),
        ("sve2",     "  cc: d51b4241 	msr	svcr, x1"),
        ("sve2",     "  d0: d503477f 	msr	s0_3_c4_c7_3, xzr"),
        ("neon",     "  d4: d503437f 	msr	svcrsm, #1"),
        ("baseline", "  a4: 04bf5820 	rdsvl	x0, #1"),
        ("baseline", "  a8: 04215820 	addsvl	x0, x1, #1"),
        ("baseline", "  ac: 04615820 	addspl	x0, x1, #1"),
        ("neon",     "   0: 0ee2e020"),
        ("baseline", "   4: 20 e0 e2 0e"),
        ("neon_sha3", "  b0: 2518e3e0 	ptrue	p0.b"),
        ("neon_sha3", "  b4: 04203000 	eor	z0.d, z0.d, z1.d"),
        ("neon_sha3", "  b8: 85804000 	ldr	z0, [x0]"),
        ("neon_sha3", "  bc: 4e284820 	aese	v0.16b, v1.16b"),
        ("neon_pmull", "  bf: ce020820 	eor3	v0.16b, v1.16b, v2.16b, v3.16b"),
        ("neon_pmull", "  be: 4e284820 	aese	v0.16b, v1.16b"),
        ("neon_sha3", "  c0: 0ee2e020 	pmull	v0.1q, v1.1d, v2.1d"),
        ("neon_sha3", "  c4: c8e1fc20 	casal	x1, x0, [x1]"),
        ("neon_sha3", "  c8: 1ac15000 	crc32cb	w0, w0, w1"),
        ("sve2",      "  cc: 4e284820 	aese	v0.16b, v1.16b"),
        ("sve2",      "  d0: 0ee2e020 	pmull	v0.1q, v1.1d, v2.1d"),
        ("sve2",      "  d4: 45e16820 	pmullb	z0.q, z1.d, z2.d"),
        ("sve2",      "  d8: 04bf5820 	rdsvl	x0, #1"),
        ("sve2",      "  dc: d503477f 	smstart"),
        ("sve2",      "  e0: c8e1fc20 	casal	x1, x0, [x1]"),
        ("sve2",      "  e4: 1ac15000 	crc32cb	w0, w0, w1"),
        ("sve2",      "  e8: 1ee22820 	fadd	h0, h1, h2"),
        ("sve2",      "  ec: 4e82a420 	smmla	v0.4s, v1.16b, v2.16b"),
        ("sve2",      "  f0: 6e42ec20 	bfmmla	v0.4s, v1.8h, v2.8h"),
        ("sve2",      "  f4: 80812000 	fmopa	za0.s, p0/m, p1/m, z0.s, z1.s"),
        ("sve2",      "  f8: a0812001 	smopa	za1.s, p0/m, p1/m, z0.b, z1.b"),
        ("sve2",      "  fc: c0820000 	mova	z0.s, p0/m, za0h.s[w12, 0]"),
        ("sve2",      " 100: c00800ff 	zero	{za0.d}"),
        # Truncated / bare-mnemonic SVE ld1..ld4 without operand registers (Astra P2-4):
        ("baseline",  " 104: a400a000 	ld1b"),
        ("neon",      " 108: a400a000 	ld1b"),
        ("neon_sha3", " 10c: a540a000 	ld2h"),
        ("baseline",  " 110: e400a000 	st1b"),
        # P1-6 post-ARMv8.0-A RCpc, RCpc-immo, FlagM, SB, and FRINT3264 extensions:
        ("baseline",  " 114: b8bfc000 	ldapr	w0, [x0]"),
        ("neon",      " 118: b8bfc000 	ldapr	w0, [x0]"),
        ("baseline",  " 11c: 99404000 	ldapur	w0, [x0, #4]"),
        ("neon",      " 120: 99004000 	stlur	w0, [x0, #4]"),
        ("baseline",  " 124: d500401f 	cfinv"),
        ("neon",      " 128: ba008403 	rmif	x0, #1, #3"),
        ("baseline",  " 12c: d50330ff 	sb"),
        ("baseline",  " 130: 6e21e820 	frint32x.4s	v0, v1"),
        ("neon",      " 134: 4e21e820 	frint32z	v0.4s, v1.4s"),
        ("baseline",  " 138: d500401f 	msr	S0_0_C4_C0_0, xzr"),
        ("baseline",  " 13c: d50330ff 	msr	S0_3_C3_C0_7, xzr"),
        # P1-6 R5 optional cache maintenance (`dc cvap/cvadp/gva/gzva`) and raw `sys`/`sysl` encodings:
        ("baseline",  " 140: d50b7c20 	dc	cvap, x0"),
        ("neon",      " 144: d50b7c20 	dc	cvap, x0"),
        ("baseline",  " 148: d50b7d20 	dc	cvadp, x0"),
        ("neon",      " 14c: d50b7d20 	dc	cvadp, x0"),
        ("baseline",  " 150: d50b7460 	dc	gva, x0"),
        ("neon",      " 154: d50b7480 	dc	gzva, x0"),
        ("baseline",  " 158: d50b7c20 	sys	#0x3, c7, c12, #0x1, x0"),
        ("neon",      " 15c: d50b7d20 	sys	#0x3, c7, c13, #0x1, x0"),
        ("baseline",  " 160: d50b7460 	sys	#0x3, c7, c4, #0x3, x0"),
        ("baseline",  " 164: d50b7480 	sys	#0x3, c7, c4, #0x4, x0"),
        ("baseline",  " 168: d5280000 	sysl	x0, #0x0, c0, c0, #0x0"),
        # P1-6 R6 `trcit` (FEAT_ITE) and `cosp` (FEAT_PREDRES2) across all ARM64 tiers:
        ("baseline",  " 16c: d50b72e0 	trcit	x0"),
        ("neon_sha3", " 170: d50b72e0 	trcit	x0"),
        ("sve2",      " 174: d50b72e0 	trcit	x0"),
        ("baseline",  " 178: d50b73c0 	cosp	rctx, x0"),
        ("neon_sha3", " 17c: d50b73c0 	cosp	rctx, x0"),
        ("sve2",      " 180: d50b73c0 	cosp	rctx, x0"),
    ]
    for tier, line in arm64_must_pass:
        parsed = parse_arm64_disasm_line(line)
        if parsed is None:
            failures.append(f"ARM64 PARSE FAIL on positive fixture: {line!r}")
            continue
        word, mnem, code = parsed
        r = check_arm64_instruction(tier, word, mnem, code)
        if r is not None:
            failures.append(f"ARM64 FALSE POSITIVE ({tier}, {mnem}): {r}")
    for tier, line in arm64_must_fail:
        parsed = parse_arm64_disasm_line(line)
        if parsed is None:
            failures.append(f"ARM64 PARSE FAIL on negative fixture: {line!r}")
            continue
        word, mnem, code = parsed
        r = check_arm64_instruction(tier, word, mnem, code)
        if r is None:
            failures.append(f"ARM64 FALSE NEGATIVE ({tier}, {line.strip()}): escaped audit!")
    # Exhaustive 65,536-encoding SYS/SYSL proof (`(L in {0,1}) x (16,384 op1/CRn/CRm/op2) x (Rt in {0, 31})`):
    # Exactly the 10 `{x0, xzr}` encodings of `{dc zva, dc cvac, dc cvau, dc civac, ic ivau}` are permitted!
    sys_accepted = 0
    for l_bit in (0, 1):
        base_w = 0xD5080000 | (l_bit << 21)
        for sys_idx in range(1 << 14):
            w_no_rt = base_w | (sys_idx << 5)
            for rt in (0, 31):
                w_full = w_no_rt | rt
                r_b = check_arm64_instruction("baseline", w_full, "nop", "nop")
                r_n = check_arm64_instruction("neon", w_full, "nop", "nop")
                r_sh = check_arm64_instruction("neon_sha3", w_full, "nop", "nop")
                r_sv = check_arm64_instruction("sve2", w_full, "nop", "nop")
                acc_set = {r_b is None, r_n is None, r_sh is None, r_sv is None}
                if len(acc_set) != 1:
                    failures.append(
                        f"SYS/SYSL tier mismatch at 0x{w_full:08x}: base={r_b}, neon={r_n}, sha3={r_sh}, sve2={r_sv}"
                    )
                    break
                if r_b is None:
                    sys_accepted += 1
    if sys_accepted != 10:
        failures.append(f"SYS/SYSL 65,536-word sweep accepted {sys_accepted} words (expected exact 10)")

    if not is_allowed_static_runtime_insn("__aarch64_ldadd4_acq_rel", "ldaddal"):
        failures.append("ARM64 FALSE POSITIVE (__aarch64_ldadd4_acq_rel outline-atomics stub)")
    if is_allowed_static_runtime_insn("cheetah_plan_encode", "ldaddal"):
        failures.append("ARM64 FALSE NEGATIVE (cheetah_plan_encode must never allow LSE ldaddal)")

    # Verify non-vmov* EVEX ZMM spill/reload detection (vpcompressb store + vpxorq reload inside hot loop)
    evex_non_vmov_spill_asm = """
cheetah_avx512.o:     file format elf64-x86-64
0000000000001000 <non_vmov_zmm_spill_loop>:
    1000: 62 f2 7d 48 63 44 24 01  vpcompressb %zmm0,0x40(%rsp)
    1008: 62 f1 75 48 ef 4c 24 01  vpxorq 0x40(%rsp),%zmm1,%zmm1
    1010: 48 ff c9                 dec    %rcx
    1013: 75 eb                    jne    1000 <non_vmov_zmm_spill_loop>
    1015: c3                       ret
"""
    if len(verify_simd_spills.analyze_disassembly_text(evex_non_vmov_spill_asm, "cheetah_avx512.o")) < 2:
        failures.append("SPILL FALSE NEGATIVE (non-vmov* vpcompressb + vpxorq %zmm spill loop)")
    evex_vcompresspd_spill_asm = """
cheetah_avx512.o:     file format elf64-x86-64
0000000000001020 <vcompresspd_zmm_spill_loop>:
    1020: 62 f2 fd 48 8a 44 24 01  vcompresspd %zmm0,0x40(%rsp)
    1028: 62 f1 75 48 ef 4c 24 01  vpxorq 0x40(%rsp),%zmm1,%zmm1
    1030: 48 ff c9                 dec    %rcx
    1033: 75 eb                    jne    1020 <vcompresspd_zmm_spill_loop>
    1035: c3                       ret
"""
    if len(verify_simd_spills.analyze_disassembly_text(evex_vcompresspd_spill_asm, "cheetah_avx512.o")) < 2:
        failures.append("SPILL FALSE NEGATIVE (vcompresspd + vpxorq %zmm spill loop)")

    # Unconditional platform-independent exception/RTTI symbol & raw-object negative/positive checks
    import tempfile

    def _mk_macho64(cputype: int, cpusub: int, code: bytes, sym: bytes) -> bytes:
        hdr_sz, seg_sz, sym_sz = 32, 152, 24
        text_off = (hdr_sz + seg_sz + sym_sz + 15) & ~15
        sym_off = (text_off + len(code) + 7) & ~7
        strtab = b"\x00" + sym + b"\x00"
        str_off = sym_off + 16
        hdr = struct.pack("<IIIIIIII", MACHO_MH_MAGIC_64, cputype, cpusub, 1, 2, seg_sz + sym_sz, 0, 0)
        seg = struct.pack("<II16sQQQQIIII", 0x19, seg_sz, b"\x00" * 16, 0, len(code), text_off, len(code), 7, 7, 1, 0)
        sect = struct.pack("<16s16sQQIIIIIIII", b"__text".ljust(16, b"\x00"), b"__TEXT".ljust(16, b"\x00"), 0, len(code), text_off, 4, 0, 0, 0x80000400, 0, 0, 0)
        symc = struct.pack("<IIIIII", 0x02, sym_sz, sym_off, 1, str_off, len(strtab))
        nl = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0)
        b_arr = bytearray(hdr + seg + sect + symc)
        b_arr.extend(b"\x00" * (text_off - len(b_arr)))
        b_arr.extend(code)
        b_arr.extend(b"\x00" * (sym_off - len(b_arr)))
        b_arr.extend(nl + strtab)
        return bytes(b_arr)

    def _mk_elf64_rel(
        e_machine: int, global_syms: Sequence[bytes], extra_sec_name: Optional[bytes] = None
    ) -> bytes:
        shstr = bytearray(b"\x00")
        def _add_sh_name(nm: bytes) -> int:
            off = len(shstr)
            shstr.extend(nm + b"\x00")
            return off

        nm_shstr = _add_sh_name(b".shstrtab")
        nm_rodata = _add_sh_name(b".rodata")
        nm_extra = _add_sh_name(extra_sec_name) if extra_sec_name else 0
        nm_symtab = _add_sh_name(b".symtab")
        nm_strtab = _add_sh_name(b".strtab")

        strtab = bytearray(b"\x00")
        sym_entries = bytearray(struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0))
        for gsym in global_syms:
            s_off = len(strtab)
            strtab.extend(gsym + b"\x00")
            sym_entries.extend(struct.pack("<IBBHQQ", s_off, (1 << 4) | 1, 0, 2, 0, 8))

        buf = bytearray(64)  # placeholder for Elf64_Ehdr
        def _append_aligned(payload: bytes, align: int) -> Tuple[int, int]:
            if align > 1:
                pad = (-len(buf)) & (align - 1)
                if pad:
                    buf.extend(b"\x00" * pad)
            off = len(buf)
            buf.extend(payload)
            return off, len(payload)

        off_shstr, sz_shstr = _append_aligned(bytes(shstr), 1)
        off_rodata, sz_rodata = _append_aligned(b"\x00" * 8, 8)
        off_extra, sz_extra = (0, 0)
        if extra_sec_name:
            off_extra, sz_extra = _append_aligned(b"\x00" * 8, 4)
        off_symtab, sz_symtab = _append_aligned(bytes(sym_entries), 8)
        off_strtab, sz_strtab = _append_aligned(bytes(strtab), 1)
        shoff, _ = _append_aligned(b"", 8)

        shdrs: List[bytes] = [
            struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            struct.pack("<IIQQQQIIQQ", nm_shstr, 3, 0, 0, off_shstr, sz_shstr, 0, 0, 1, 0),
            struct.pack("<IIQQQQIIQQ", nm_rodata, 1, 2, 0, off_rodata, sz_rodata, 0, 0, 8, 0),
        ]
        if extra_sec_name:
            shdrs.append(struct.pack("<IIQQQQIIQQ", nm_extra, 1, 2, 0, off_extra, sz_extra, 0, 0, 4, 0))
        strtab_shndx = len(shdrs) + 1
        shdrs.append(
            struct.pack("<IIQQQQIIQQ", nm_symtab, 2, 0, 0, off_symtab, sz_symtab, strtab_shndx, 1, 8, 24)
        )
        shdrs.append(struct.pack("<IIQQQQIIQQ", nm_strtab, 3, 0, 0, off_strtab, sz_strtab, 0, 0, 1, 0))
        for sh in shdrs:
            buf.extend(sh)

        e_ident = b"\x7fELF\x02\x01\x01" + (b"\x00" * 9)
        buf[:64] = struct.pack(
            "<16sHHIQQQIHHHHHH",
            e_ident,
            1,
            e_machine,
            1,
            0,
            0,
            shoff,
            0,
            64,
            0,
            0,
            64,
            len(shdrs),
            1,
        )
        return bytes(buf)

    for elf_bad_sym in (
        "_ZTIZ3foovE3$_0",
        "_ZTSZ3foovE3$_0.llvm.42",
        "_ZTSZ3foovE3$_0.part.0",
        "_ZTIN12_GLOBAL__N_14ImplE.0@CXXABI_1.3",
        "__cxa_throw@CXXABI_1.3",
        "__gxx_personality_v0",
        "__dynamic_cast",
    ):
        if not BANNED_EXC_RTTI_NORM_SYM_RE.match(
            normalize_platform_exc_rtti_symbol(elf_bad_sym, is_macho=False)
        ):
            failures.append(f"EXC/RTTI REGEX FALSE NEGATIVE (ELF symbol {elf_bad_sym!r} missed)")
    for macho_bad_sym in (
        "___cxa_throw",
        "__ZTI3Foo",
        "__ZTIZ3foovE3$_0",
        "__ZTSZ3foovE3$_0.llvm.12345",
        "__ZTIN12_GLOBAL__N_17AnonClsE.0",
    ):
        if not BANNED_EXC_RTTI_NORM_SYM_RE.match(
            normalize_platform_exc_rtti_symbol(macho_bad_sym, is_macho=True)
        ):
            failures.append(f"EXC/RTTI REGEX FALSE NEGATIVE (Mach-O symbol {macho_bad_sym!r} missed)")
    if BANNED_EXC_RTTI_NORM_SYM_RE.match(
        normalize_platform_exc_rtti_symbol("_ZTI_c_ident", is_macho=True)
    ):
        failures.append("EXC/RTTI REGEX FALSE POSITIVE (Mach-O C symbol _ZTI_c_ident falsely flagged as RTTI)")
    if BANNED_EXC_RTTI_NORM_SYM_RE.match(
        normalize_platform_exc_rtti_symbol("cheetah_plan_encode", is_macho=False)
    ):
        failures.append("EXC/RTTI REGEX FALSE POSITIVE (ELF C symbol cheetah_plan_encode falsely flagged)")

    host_mach = platform.machine().lower()
    host_arch = "arm64" if host_mach in ("aarch64", "arm64") else "x86_64"
    host_elf_machine = 183 if host_arch == "arm64" else 62
    has_elf_rtti_tools = True
    try:
        _ = find_readelf_tool(host_arch)
        _ = find_nm_tool(host_arch, is_macho=False)
    except RuntimeError:
        has_elf_rtti_tools = False
        if sys.platform.startswith("linux"):
            failures.append(f"Required ELF readelf/nm tools missing on Linux ({host_arch})")

    with tempfile.TemporaryDirectory() as td_rtti:
        # Unconditional synthetic ELF64 positive + negative RTTI & `.gcc_except_table` checks on ALL hosts
        # (backed by `_scan_raw_elf64_exc_rtti_py`, plus native `readelf`/`nm` integration when available):
        clean_elf_p = Path(td_rtti) / "rtti_clean.o"
        clean_elf_p.write_bytes(_mk_elf64_rel(host_elf_machine, [b"cheetah_clean_sym"]))
        clean_elf_errs: List[str] = []
        audit_no_exceptions_rtti_artifact(clean_elf_p, "rtti_clean.o", clean_elf_errs, arch=host_arch)
        if clean_elf_errs:
            failures.append(f"ELF RTTI FALSE POSITIVE (clean synthetic ELF64 failed): {clean_elf_errs}")

        bad_elf_p = Path(td_rtti) / "rtti_lambda_bad.o"
        bad_elf_p.write_bytes(
            _mk_elf64_rel(
                host_elf_machine,
                [
                    b"_ZTIZ3foovE3$_0",
                    b"_ZTSZ3foovE3$_0.part.0",
                    b"_ZTIN12_GLOBAL__N_14ImplE.0",
                ],
            )
        )
        bad_elf_errs: List[str] = []
        audit_no_exceptions_rtti_artifact(bad_elf_p, "rtti_lambda_bad.o", bad_elf_errs, arch=host_arch)
        if (
            not bad_elf_errs
            or "_ZTIZ3foovE3$_0" not in bad_elf_errs[0]
            or "_ZTSZ3foovE3$_0.part.0" not in bad_elf_errs[0]
            or "_ZTIN12_GLOBAL__N_14ImplE.0" not in bad_elf_errs[0]
        ):
            failures.append(
                f"ELF RTTI FALSE NEGATIVE (synthetic ELF64 lambda/dotted RTTI escaped): {bad_elf_errs}"
            )

        exc_sec_elf_p = Path(td_rtti) / "exc_table_bad.o"
        exc_sec_elf_p.write_bytes(
            _mk_elf64_rel(host_elf_machine, [b"cheetah_clean_sym"], extra_sec_name=b".gcc_except_table")
        )
        exc_sec_errs: List[str] = []
        audit_no_exceptions_rtti_artifact(exc_sec_elf_p, "exc_table_bad.o", exc_sec_errs, arch=host_arch)
        if not exc_sec_errs or ".gcc_except_table" not in exc_sec_errs[0]:
            failures.append(
                f"ELF EXC TABLE FALSE NEGATIVE (synthetic ELF64 .gcc_except_table escaped): {exc_sec_errs}"
            )

        # Also exercise pure-Python ELF64 scanner directly without external tools:
        py_elf_sec_only = _scan_raw_elf64_exc_rtti_py(exc_sec_elf_p.read_bytes())
        py_elf_sym_only = _scan_raw_elf64_exc_rtti_py(bad_elf_p.read_bytes())
        if py_elf_sec_only is None or ".gcc_except_table" not in py_elf_sec_only[0]:
            failures.append(f"PURE-PY ELF64 EXC TABLE SCAN FAILED: {py_elf_sec_only}")
        if py_elf_sym_only is None or "_ZTIZ3foovE3$_0" not in py_elf_sym_only[1]:
            failures.append(f"PURE-PY ELF64 RTTI SYM SCAN FAILED: {py_elf_sym_only}")

        # Unconditional synthetic Mach-O64 RTTI check on ALL hosts via `_scan_raw_macho64_exc_rtti_py`
        # (plus native `objdump`/`nm` on Darwin):
        macho_cputype = MACHO_CPU_TYPE_ARM64 if host_arch == "arm64" else MACHO_CPU_TYPE_X86_64
        macho_code = struct.pack("<I", 0xD65F03C0) if host_arch == "arm64" else b"\xc3"
        bad_macho_p = Path(td_rtti) / "rtti_lambda_macho.o"
        bad_macho_p.write_bytes(_mk_macho64(macho_cputype, 0, macho_code, b"__ZTIZ3foovE3$_0"))
        py_macho_res = _scan_raw_macho64_exc_rtti_py(bad_macho_p.read_bytes())
        if py_macho_res is None or "__ZTIZ3foovE3$_0" not in py_macho_res[1]:
            failures.append(f"PURE-PY MACHO64 RTTI SYM SCAN FAILED: {py_macho_res}")
        if sys.platform == "darwin":
            bad_macho_errs: List[str] = []
            audit_no_exceptions_rtti_artifact(bad_macho_p, "rtti_lambda_macho.o", bad_macho_errs, arch=host_arch)
            if not bad_macho_errs or "__ZTIZ3foovE3$_0" not in bad_macho_errs[0]:
                failures.append(
                    f"MACHO RTTI FALSE NEGATIVE (synthetic Mach-O lambda RTTI escaped): {bad_macho_errs}"
                )

    # Universal Mach-O 2-slice object-map test (clean x86_64 slice + spilling/leaking ARM64 slice)
    has_llvm_objdump = any(
        shutil.which(c) for c in ("llvm-objdump-20", "llvm-objdump-19", "llvm-objdump-18", "llvm-objdump-17", "llvm-objdump")
    )
    if has_llvm_objdump:

        x86_sl = _mk_macho64(MACHO_CPU_TYPE_X86_64, 3, b"\xc3", b"_x86_ok")
        arm_spill_code = struct.pack("<6I", 0xD2800008, 0x3D8003E0, 0x3DC003E0, 0x91000508, 0x54FFFFA1, 0xD65F03C0)
        arm_sl = _mk_macho64(MACHO_CPU_TYPE_ARM64, 0, arm_spill_code, b"_arm_spill")
        o1, o2 = 64, (64 + len(x86_sl) + 63) & ~63
        fat = bytearray(
            struct.pack(">II", MACHO_FAT_MAGIC, 2)
            + struct.pack(">IIIII", MACHO_CPU_TYPE_X86_64, 3, o1, len(x86_sl), 4)
            + struct.pack(">IIIII", MACHO_CPU_TYPE_ARM64, 0, o2, len(arm_sl), 4)
        )
        fat.extend(b"\x00" * (o1 - len(fat)) + x86_sl)
        fat.extend(b"\x00" * (o2 - len(fat)) + arm_sl)
        def _mk_fat2(x86_b: bytes, arm_b: bytes) -> bytes:
            a1, a2 = 64, (64 + len(x86_b) + 63) & ~63
            fb = bytearray(
                struct.pack(">II", MACHO_FAT_MAGIC, 2)
                + struct.pack(">IIIII", MACHO_CPU_TYPE_X86_64, 3, a1, len(x86_b), 4)
                + struct.pack(">IIIII", MACHO_CPU_TYPE_ARM64, 0, a2, len(arm_b), 4)
            )
            fb.extend(b"\x00" * (a1 - len(fb)) + x86_b)
            fb.extend(b"\x00" * (a2 - len(fb)) + arm_b)
            return bytes(fb)

        def _mk_macho64_nosym(cputype: int, cpusub: int, code: bytes) -> bytes:
            hdr_sz, seg_sz = 32, 152
            text_off = (hdr_sz + seg_sz + 15) & ~15
            hdr = struct.pack("<IIIIIIII", MACHO_MH_MAGIC_64, cputype, cpusub, 1, 1, seg_sz, 0, 0)
            seg = struct.pack("<II16sQQQQIIII", 0x19, seg_sz, b"\x00" * 16, 0, len(code), text_off, len(code), 7, 7, 1, 0)
            sect = struct.pack("<16s16sQQIIIIIIII", b"__text".ljust(16, b"\x00"), b"__TEXT".ljust(16, b"\x00"), 0, len(code), text_off, 4, 0, 0, 0x80000400, 0, 0, 0)
            b_arr = bytearray(hdr + seg + sect)
            b_arr.extend(b"\x00" * (text_off - len(b_arr)) + code)
            return bytes(b_arr)

        # Direct parser check for Mach-O `.long` directive line without raw bytes (P1-4)
        p_long = parse_arm64_disasm_line("      10:\t\t.long\t0xce130ce3")
        if p_long is None or not p_long[1].startswith(".") or check_arm64_instruction("baseline", *p_long) is None:
            failures.append("ARM64 .long DIRECTIVE PARSER FALSE NEGATIVE")

        with tempfile.TemporaryDirectory() as td:
            import io, contextlib
            fp = Path(td) / "kernels_neon.cpp.o"
            fp.write_bytes(bytes(fat))
            tsv = Path(td) / "map.tsv"
            tsv.write_text(f"{fp}\tneon\tsrc/internal/portable/kernels_neon.cpp\n", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                rc_om = run_object_map_audit(tsv, verbose=False)
            if rc_om == 0:
                failures.append("UNIVERSAL MACHO SPILL FALSE NEGATIVE (numeric ARM64 Q-spill slice)")

            # P1-2a: Symbolic ARM64 backward branch targeting _arm (0x0)
            arm_sym_spill = _mk_macho64(
                MACHO_CPU_TYPE_ARM64,
                0,
                struct.pack("<5I", 0x3D800BE6, 0x3DC00BE7, 0xF1000400, 0x54FFFFA1, 0xD65F03C0),
                b"_arm",
            )
            fp_sym_arm = Path(td) / "sym_arm_neon.o"
            fp_sym_arm.write_bytes(_mk_fat2(x86_sl, arm_sym_spill))
            tsv_sa = Path(td) / "map_sa.tsv"
            tsv_sa.write_text(f"{fp_sym_arm}\tneon\tsrc/internal/portable/kernels_neon.cpp\n", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                if run_object_map_audit(tsv_sa, verbose=False) == 0:
                    failures.append("P1-2 FALSE NEGATIVE (symbolic ARM64 Mach-O Q-spill loop)")

            # P1-2b: Symbolic x86-64 backward branch targeting _x86 (0x0)
            x86_sym_spill = _mk_macho64(
                MACHO_CPU_TYPE_X86_64,
                3,
                bytes.fromhex("62f1fe487f442401 62f1fe486f4c2401 48ffc9 75eb c3"),
                b"_x86",
            )
            arm_clean_sl = _mk_macho64(MACHO_CPU_TYPE_ARM64, 0, struct.pack("<I", 0xD65F03C0), b"_arm_ok")
            fp_sym_x86 = Path(td) / "sym_x86_avx512.o"
            fp_sym_x86.write_bytes(_mk_fat2(x86_sym_spill, arm_clean_sl))
            tsv_sx = Path(td) / "map_sx.tsv"
            tsv_sx.write_text(f"{fp_sym_x86}\tavx512\tsrc/internal/portable/kernels_avx512.cpp\n", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                if run_object_map_audit(tsv_sx, verbose=False) == 0:
                    failures.append("P1-2 FALSE NEGATIVE (symbolic x86-64 Mach-O ZMM-spill loop)")

            # P1-4a: Mixed valid ret + forbidden SHA3 eor3 in universal baseline, NEON, and linked binary
            arm_eor3_ret = _mk_macho64(
                MACHO_CPU_TYPE_ARM64,
                0,
                struct.pack("<2I", 0xCE130CE3, 0xD65F03C0),
                b"_arm",
            )
            fp_eor3 = Path(td) / "eor3_univ.o"
            fp_eor3.write_bytes(_mk_fat2(x86_sl, arm_eor3_ret))
            for bad_tier in ("baseline", "neon"):
                tsv_e3 = Path(td) / f"map_eor3_{bad_tier}.tsv"
                tsv_e3.write_text(f"{fp_eor3}\t{bad_tier}\tsrc/internal/portable/portable_codecs.cpp\n", encoding="utf-8")
                with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                    if run_object_map_audit(tsv_e3, verbose=False) == 0:
                        failures.append(f"P1-4 FALSE NEGATIVE (universal {bad_tier} Mach-O mixed eor3 + ret)")
            le_errs: List[str] = []
            audit_linked_elf(fp_eor3, {}, [], le_errs, verbose=False, arch="arm64")
            if not le_errs:
                failures.append("P1-4 FALSE NEGATIVE (universal linked ARM64 Mach-O mixed eor3 + ret)")

            # P1-4b: Mixed valid ret + genuinely undecoded .long 0xffffffff in universal ARM64 slice
            arm_undef_ret = _mk_macho64(
                MACHO_CPU_TYPE_ARM64,
                0,
                struct.pack("<2I", 0xFFFFFFFF, 0xD65F03C0),
                b"_arm",
            )
            fp_undef = Path(td) / "undef_univ.o"
            fp_undef.write_bytes(_mk_fat2(x86_sl, arm_undef_ret))
            tsv_ud = Path(td) / "map_undef.tsv"
            tsv_ud.write_text(f"{fp_undef}\tbaseline\tsrc/internal/portable/portable_codecs.cpp\n", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                if run_object_map_audit(tsv_ud, verbose=False) == 0:
                    failures.append("P1-4 FALSE NEGATIVE (universal baseline Mach-O mixed .long 0xffffffff + ret)")

            # P1-4c: Universal baseline slice with valid instruction bytes but 0 function headers
            arm_nosym = _mk_macho64_nosym(MACHO_CPU_TYPE_ARM64, 0, struct.pack("<I", 0xD65F03C0))
            fp_nosym = Path(td) / "nosym_univ.o"
            fp_nosym.write_bytes(_mk_fat2(x86_sl, arm_nosym))
            tsv_ns = Path(td) / "map_nosym.tsv"
            tsv_ns.write_text(f"{fp_nosym}\tbaseline\tsrc/internal/portable/portable_codecs.cpp\n", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                if run_object_map_audit(tsv_ns, verbose=False) == 0:
                    failures.append("P1-4 FALSE NEGATIVE (universal baseline Mach-O functionless slice)")

            # P1-3: Universal manifest run_audit() MUST audit regime2b_tower_lch32.cpp on ARM64
            ub_dir = Path(td) / "univ_build"
            obj_root = ub_dir / "CMakeFiles" / "cheetah.dir"
            r2b32_rel = "src/internal/regime2b/regime2b_tower_lch32.cpp"
            univ_base_srcs = [
                "src/cheetah_cpu.cpp",
                "src/cheetah.cpp",
                "src/internal/core/topology.cpp",
                r2b32_rel,
                "src/internal/portable/portable_codecs.cpp",
                "src/internal/portable/kernels_scalar.cpp",
                "src/internal/shard_ec/shard_ec.cpp",
                "src/internal/shard_ec/parity_update.cpp",
                "src/internal/shard_ec/parity_update_cantor_gf16.cpp",
                "src/internal/regime0/regime0_direct.cpp",
                "src/internal/regime1/regime1_gf256_lch.cpp",
                "src/internal/regime2b/regime2b_tower_lch.cpp",
            ]
            ub_dir.mkdir(parents=True, exist_ok=True)
            (ub_dir / "cheetah_isa_manifest.json").write_text(
                json.dumps(
                    {
                        "arch": "macos_universal",
                        "tiers": {
                            "baseline": univ_base_srcs,
                            "neon": ["src/internal/portable/kernels_neon.cpp"],
                            "ssse3": ["src/internal/portable/kernels_ssse3.cpp"],
                        },
                    }
                ),
                encoding="utf-8",
            )
            arm_pmull64_ret = _mk_macho64(
                MACHO_CPU_TYPE_ARM64,
                0,
                struct.pack("<2I", 0x0EE1E000, 0xD65F03C0),  # pmull v0.1q, v0.1d, v1.1d; ret
                b"_r2b32",
            )
            arm_empty_sl = _mk_macho64_nosym(MACHO_CPU_TYPE_ARM64, 0, b"")
            clean_fat = _mk_fat2(x86_sl, arm_clean_sl)
            x86_only_fat = _mk_fat2(x86_sl, arm_empty_sl)
            for s_rel in univ_base_srcs + [
                "src/internal/portable/kernels_neon.cpp",
                "src/internal/portable/kernels_ssse3.cpp",
            ]:
                op = obj_root / f"{s_rel}.o"
                op.parent.mkdir(parents=True, exist_ok=True)
                op.write_bytes(x86_only_fat if s_rel in X86_ONLY_BASELINE_SOURCES else clean_fat)

            # First verify the clean universal build passes run_audit() (rc == 0)
            err_ok, out_ok = io.StringIO(), io.StringIO()
            with contextlib.redirect_stderr(err_ok), contextlib.redirect_stdout(out_ok):
                rc_p13_ok = main([str(ub_dir)])
            if rc_p13_ok != 0:
                failures.append(
                    f"P1-3 FALSE POSITIVE (clean macos_universal failed: {err_ok.getvalue().strip()})"
                )

            # Now inject ARM64 pmull.1q into regime2b_tower_lch32.cpp.o and assert rejection specifically on it
            (obj_root / f"{r2b32_rel}.o").write_bytes(_mk_fat2(x86_sl, arm_pmull64_ret))
            err_bad, out_bad = io.StringIO(), io.StringIO()
            with contextlib.redirect_stderr(err_bad), contextlib.redirect_stdout(out_bad):
                rc_p13_bad = main([str(ub_dir)])
            if rc_p13_bad == 0 or "regime2b_tower_lch32.cpp" not in err_bad.getvalue():
                failures.append(
                    "P1-3 FALSE NEGATIVE (macos_universal skipped ARM64 pmull.1q in regime2b_tower_lch32.cpp)"
                )
            # Restore clean cheetah.dir, then verify R2-P0-06 negative checks:
            # (a) Banned __cxa_throw & _ZTI3Foo RTTI symbols in cheetah.dir -> FAIL CLOSED
            (obj_root / f"{r2b32_rel}.o").write_bytes(clean_fat)
            for bad_sym_b in (
                b"___cxa_throw",
                b"__ZTI3Foo",
                b"__ZTIZ3foovE3$_0",
                b"__ZTSZ3foovE3$_0.llvm.12345",
                b"__ZTIN12_GLOBAL__N_17AnonClsE.0",
            ):
                arm_exc_sl = _mk_macho64(
                    MACHO_CPU_TYPE_ARM64,
                    0,
                    struct.pack("<I", 0xD65F03C0),
                    bad_sym_b,
                )
                (obj_root / "src/cheetah.cpp.o").write_bytes(_mk_fat2(x86_sl, arm_exc_sl))
                err_exc = io.StringIO()
                with contextlib.redirect_stderr(err_exc), contextlib.redirect_stdout(io.StringIO()):
                    rc_exc = main([str(ub_dir)])
                if rc_exc == 0 or "exception/RTTI" not in err_exc.getvalue():
                    failures.append(
                        f"R2-P0-06 FALSE NEGATIVE (banned symbol {bad_sym_b!r} escaped audit_isa.py)"
                    )
            (obj_root / "src/cheetah.cpp.o").write_bytes(clean_fat)

            # (b) Violation inside CMakeFiles/cheetah_internal_static.dir when cheetah.dir is clean -> FAIL CLOSED
            int_obj_root = ub_dir / "CMakeFiles" / "cheetah_internal_static.dir"
            for s_rel in univ_base_srcs + [
                "src/internal/portable/kernels_neon.cpp",
                "src/internal/portable/kernels_ssse3.cpp",
            ]:
                iop = int_obj_root / f"{s_rel}.o"
                iop.parent.mkdir(parents=True, exist_ok=True)
                iop.write_bytes(x86_only_fat if s_rel in X86_ONLY_BASELINE_SOURCES else clean_fat)
            arm_rtti_sl = _mk_macho64(
                MACHO_CPU_TYPE_ARM64, 0, struct.pack("<I", 0xD65F03C0), b"__ZTIZ7bad_lamvE3$_0"
            )
            (int_obj_root / "src/cheetah.cpp.o").write_bytes(_mk_fat2(x86_sl, arm_rtti_sl))
            err_int = io.StringIO()
            with contextlib.redirect_stderr(err_int), contextlib.redirect_stdout(io.StringIO()):
                rc_int = main([str(ub_dir)])
            if rc_int == 0 or "cheetah_internal_static" not in err_int.getvalue():
                failures.append(
                    "R2-P0-06 FALSE NEGATIVE (RTTI symbol in cheetah_internal_static.dir escaped audit_isa.py)"
                )

            # P1-4d: Bare-filename (`nosym.o`) symbol-free universal Mach-O in cwd across ARM64 object-map,
            # ARM64 linked analyzer, and x86-64 object-map MUST all fail closed!
            x86_nosym = _mk_macho64_nosym(MACHO_CPU_TYPE_X86_64, 3, b"\xc3")
            bare_dir = Path(td) / "bare_audit_cwd"
            bare_dir.mkdir(parents=True, exist_ok=True)
            (bare_dir / "nosym.o").write_bytes(_mk_fat2(x86_sl, arm_nosym))
            (bare_dir / "nosym_x86.o").write_bytes(_mk_fat2(x86_nosym, arm_clean_sl))
            (bare_dir / "map_arm_bare.tsv").write_text(
                "nosym.o\tbaseline\tsrc/internal/portable/portable_codecs.cpp\n", encoding="utf-8"
            )
            (bare_dir / "map_x86_bare.tsv").write_text(
                "nosym_x86.o\tssse3\tsrc/internal/portable/kernels_ssse3.cpp\n", encoding="utf-8"
            )
            prev_cwd = os.getcwd()
            try:
                os.chdir(bare_dir)
                with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                    if run_object_map_audit(Path("map_arm_bare.tsv"), verbose=False) == 0:
                        failures.append("P1-4 FALSE NEGATIVE (bare filename nosym.o ARM64 object-map audit)")
                    if run_object_map_audit(Path("map_x86_bare.tsv"), verbose=False) == 0:
                        failures.append("P1-4 FALSE NEGATIVE (bare filename nosym_x86.o x86-64 object-map audit)")
                bare_le_errs: List[str] = []
                audit_linked_elf(Path("nosym.o"), {}, [], bare_le_errs, verbose=False, arch="arm64")
                if not bare_le_errs:
                    failures.append("P1-4 FALSE NEGATIVE (bare filename nosym.o ARM64 linked analyzer)")
            finally:
                os.chdir(prev_cwd)

            # P1-5: Secondary executable Mach-O section (`__TEXT,__text_cold`) with forbidden ARM64 eor3
            def _mk_macho64_2sec(
                cputype: int, cpusub: int, code1: bytes, code2: bytes, sym1: bytes, sym2: Optional[bytes]
            ) -> bytes:
                hdr_sz, seg_sz = 32, 72 + 160
                nsyms = 2 if sym2 else 1
                sym_sz = 24
                off1 = (hdr_sz + seg_sz + sym_sz + 15) & ~15
                off2 = (off1 + len(code1) + 15) & ~15
                addr2 = (len(code1) + 15) & ~15
                tot_filesz = (off2 - off1) + len(code2)
                tot_vmsz = addr2 + len(code2)
                sym_off = (off2 + len(code2) + 7) & ~7
                strtab = bytearray(b"\x00" + sym1 + b"\x00")
                nlists = bytearray(struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0))
                if sym2 is not None:
                    s2_stroff = len(strtab)
                    strtab.extend(sym2 + b"\x00")
                    nlists.extend(struct.pack("<IBBHQ", s2_stroff, 0x0F, 2, 0, addr2))
                str_off = sym_off + len(nlists)
                hdr = struct.pack("<IIIIIIII", MACHO_MH_MAGIC_64, cputype, cpusub, 1, 2, seg_sz + sym_sz, 0, 0)
                seg = struct.pack("<II16sQQQQIIII", 0x19, seg_sz, b"\x00" * 16, 0, tot_vmsz, off1, tot_filesz, 7, 7, 2, 0)
                sc1 = struct.pack("<16s16sQQIIIIIIII", b"__text".ljust(16, b"\x00"), b"__TEXT".ljust(16, b"\x00"), 0, len(code1), off1, 4, 0, 0, 0x80000400, 0, 0, 0)
                sc2 = struct.pack("<16s16sQQIIIIIIII", b"__text_cold".ljust(16, b"\x00"), b"__TEXT".ljust(16, b"\x00"), addr2, len(code2), off2, 4, 0, 0, 0x80000400, 0, 0, 0)
                symc = struct.pack("<IIIIII", 0x02, sym_sz, sym_off, nsyms, str_off, len(strtab))
                b_arr = bytearray(hdr + seg + sc1 + sc2 + symc)
                b_arr.extend(b"\x00" * (off1 - len(b_arr)) + code1)
                b_arr.extend(b"\x00" * (off2 - len(b_arr)) + code2)
                b_arr.extend(b"\x00" * (sym_off - len(b_arr)) + nlists + strtab)
                return bytes(b_arr)

            arm_cold_eor3 = _mk_macho64_2sec(
                MACHO_CPU_TYPE_ARM64,
                0,
                struct.pack("<I", 0xD65F03C0),
                struct.pack("<2I", 0xCE130CE3, 0xD65F03C0),
                b"_warm_ok",
                b"_cold_eor3",
            )
            fp_cold_e3 = Path(td) / "cold_eor3_univ.o"
            fp_cold_e3.write_bytes(_mk_fat2(x86_sl, arm_cold_eor3))
            tsv_ce3 = Path(td) / "map_cold_eor3.tsv"
            tsv_ce3.write_text(
                f"{fp_cold_e3}\tbaseline\tsrc/internal/portable/portable_codecs.cpp\n",
                encoding="utf-8",
            )
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                if run_object_map_audit(tsv_ce3, verbose=False) == 0:
                    failures.append("P1-5 FALSE NEGATIVE (baseline ARM64 eor3 in __TEXT,__text_cold)")
            cold_le_errs: List[str] = []
            audit_linked_elf(fp_cold_e3, {}, [], cold_le_errs, verbose=False, arch="arm64")
            if not cold_le_errs:
                failures.append("P1-5 FALSE NEGATIVE (linked ARM64 eor3 in __TEXT,__text_cold)")
            # Also verify universal manifest run_audit() rejects __TEXT,__text_cold eor3 in PhiLCH32
            (obj_root / f"{r2b32_rel}.o").write_bytes(_mk_fat2(x86_sl, arm_cold_eor3))
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                if main([str(ub_dir)]) == 0:
                    failures.append("P1-5 FALSE NEGATIVE (universal manifest missed __TEXT,__text_cold eor3 in PhiLCH32)")

            # P1-6: Binary Mach-O verification for ldapr, ldapur, cfinv, rmif, sb, frint32x.4s
            # (+ positive control for ARMv8.0-A `ldar w0, [x0]`)
            arm_ldar_ok = _mk_macho64(
                MACHO_CPU_TYPE_ARM64,
                0,
                struct.pack("<2I", 0x88DFFC00, 0xD65F03C0),  # ldar w0, [x0]; ret
                b"_ldar_ok",
            )
            fp_ldar = Path(td) / "ldar_ok_univ.o"
            fp_ldar.write_bytes(_mk_fat2(x86_sl, arm_ldar_ok))
            tsv_ldar = Path(td) / "map_ldar_ok.tsv"
            tsv_ldar.write_text(
                f"{fp_ldar}\tbaseline\tsrc/internal/portable/portable_codecs.cpp\n",
                encoding="utf-8",
            )
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                if run_object_map_audit(tsv_ldar, verbose=False) != 0:
                    failures.append("P1-6 FALSE POSITIVE (ARMv8.0-A ldar w0, [x0] rejected)")

            p16_bad_words = [
                ("ldapr", 0xB8BFC000),
                ("ldapur", 0x99404000),
                ("cfinv", 0xD500401F),
                ("rmif", 0xBA008403),
                ("sb", 0xD50330FF),
                ("frint32x.4s", 0x6E21E820),
                ("dc_cvap", 0xD50B7C20),
                ("dc_cvadp", 0xD50B7D20),
                ("dc_gva", 0xD50B7460),
                ("dc_gzva", 0xD50B7480),
            ]
            for label_p16, w32 in p16_bad_words:
                sl_bad = _mk_macho64(
                    MACHO_CPU_TYPE_ARM64,
                    0,
                    struct.pack("<2I", w32, 0xD65F03C0),
                    b"_p16_fn",
                )
                fp_p16 = Path(td) / f"p16_{label_p16}.o"
                fp_p16.write_bytes(_mk_fat2(x86_sl, sl_bad))
                for t_p16 in ("baseline", "neon"):
                    tsv_p16 = Path(td) / f"map_p16_{label_p16}_{t_p16}.tsv"
                    tsv_p16.write_text(
                        f"{fp_p16}\t{t_p16}\tsrc/internal/portable/portable_codecs.cpp\n",
                        encoding="utf-8",
                    )
                    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                        if run_object_map_audit(tsv_p16, verbose=False) == 0:
                            failures.append(f"P1-6 FALSE NEGATIVE ({label_p16} accepted in {t_p16} object-map)")
                p16_le: List[str] = []
                audit_linked_elf(fp_p16, {}, [], p16_le, verbose=False, arch="arm64")
                if not p16_le:
                    failures.append(f"P1-6 FALSE NEGATIVE ({label_p16} accepted in linked ARM64 binary)")

            # P1-6b: Compiler-backed Clang `-march=armv8-a` (ldar -> PASS) vs `-march=armv8-a+rcpc` (ldapr -> FAIL)
            clang_bin = next(
                (shutil.which(c) for c in ("clang-20", "clang-19", "clang-18", "clang") if shutil.which(c)),
                None,
            )
            if clang_bin:
                acq_c = Path(td) / "acq_probe.c"
                acq_c.write_text(
                    "int cheetah_acq_load(const int *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }\n",
                    encoding="utf-8",
                )
                o_v80 = Path(td) / "acq_v80.o"
                o_rcpc = Path(td) / "acq_rcpc.o"
                p_v80 = subprocess.run(
                    [
                        clang_bin,
                        "--target=arm64-apple-macos11",
                        "-O2",
                        "-march=armv8-a+simd+nosve+nocrypto+nosha3",
                        "-mcpu=generic+nosve+nocrypto+nosha3",
                        "-c",
                        str(acq_c),
                        "-o",
                        str(o_v80),
                    ],
                    capture_output=True,
                )
                p_rcpc = subprocess.run(
                    [
                        clang_bin,
                        "--target=arm64-apple-macos11",
                        "-O2",
                        "-march=armv8-a+rcpc",
                        "-mcpu=generic+rcpc",
                        "-c",
                        str(acq_c),
                        "-o",
                        str(o_rcpc),
                    ],
                    capture_output=True,
                )
                if p_v80.returncode == 0 and p_rcpc.returncode == 0:
                    e_v80: List[str] = []
                    audit_object(o_v80, "src/cheetah.cpp", "baseline", e_v80, verbose=False, arch="arm64")
                    if e_v80:
                        failures.append(f"P1-6b FALSE POSITIVE (Clang -march=armv8-a acquire load rejected: {e_v80})")
                    e_rcpc: List[str] = []
                    audit_object(o_rcpc, "src/cheetah.cpp", "baseline", e_rcpc, verbose=False, arch="arm64")
                    if not e_rcpc:
                        failures.append("P1-6b FALSE NEGATIVE (Clang -march=armv8-a+rcpc ldapr acquire load escaped baseline audit)")
                    le_rcpc: List[str] = []
                    audit_linked_elf(o_rcpc, {}, [], le_rcpc, verbose=False, arch="arm64")
                    if not le_rcpc:
                        failures.append("P1-6b FALSE NEGATIVE (Clang -march=armv8-a+rcpc ldapr acquire load escaped linked audit)")

                # P1-7: Genuine linked Mach-O dylibs (int f(void){return 1;} & string-returning function with
                # __TEXT,__unwind_info / __TEXT,__cstring / __TEXT,__const) for BOTH arm64 and x86_64!
                ld64_bin = next(
                    (shutil.which(c) for c in ("ld64.lld-20", "ld64.lld-19", "ld64.lld-18", "ld64.lld") if shutil.which(c)),
                    None,
                )
                if ld64_bin:
                    for case_nm, c_body in (
                        ("int_ret", "int f(void) { return 1; }\n"),
                        ("str_ret", 'int f(void) { return 1; }\nconst char *g(void) { return "cheetah-dylib"; }\n'),
                    ):
                        dc_src = Path(td) / f"p17_{case_nm}.c"
                        dc_src.write_text(c_body, encoding="utf-8")
                        for m_arch, c_tgt, c_fl in (
                            (
                                "arm64",
                                "arm64-apple-macos11",
                                ["-march=armv8-a+simd+nosve+nocrypto+nosha3", "-mcpu=generic+nosve+nocrypto+nosha3"],
                            ),
                            ("x86_64", "x86_64-apple-macos11", ["-march=x86-64"]),
                        ):
                            do_p = Path(td) / f"p17_{case_nm}_{m_arch}.o"
                            dd_p = Path(td) / f"libp17_{case_nm}_{m_arch}.dylib"
                            subprocess.run(
                                [clang_bin, f"--target={c_tgt}", "-O2", *c_fl, "-c", str(dc_src), "-o", str(do_p)],
                                check=True,
                            )
                            subprocess.run(
                                [ld64_bin, "-arch", m_arch, "-platform_version", "macos", "11.0", "11.0", "-dylib", str(do_p), "-o", str(dd_p)],
                                check=True,
                            )
                            d_errs: List[str] = []
                            audit_linked_elf(dd_p, {}, [], d_errs, verbose=False, arch=m_arch)
                            if d_errs:
                                failures.append(
                                    f"P1-7 FALSE POSITIVE (clean {m_arch} linked Mach-O dylib {case_nm} failed: {d_errs})"
                                )

                    # P1-6c: `trcit x0` (0xd50b72e0) and `cosp rctx, x0` (0xd50b73c0) linked inside
                    # `neon_sha3` and `sve2` functions MUST be rejected by `audit_linked_elf`!
                    for sys_nm, sys_asm in (
                        ("trcit", "sys #3, c7, c2, #7, x0"),
                        ("cosp", "sys #3, c7, c3, #6, x0"),
                    ):
                        s_sys = Path(td) / f"p16c_{sys_nm}.s"
                        s_sys.write_text(
                            f".text\n.globl _leaf_fn\n_leaf_fn:\n  {sys_asm}\n  ret\n",
                            encoding="utf-8",
                        )
                        o_sys = Path(td) / f"p16c_{sys_nm}.o"
                        d_sys = Path(td) / f"libp16c_{sys_nm}.dylib"
                        subprocess.run([clang_bin, "--target=arm64-apple-macos11", "-c", str(s_sys), "-o", str(o_sys)], check=True)
                        subprocess.run(
                            [ld64_bin, "-arch", "arm64", "-platform_version", "macos", "11.0", "11.0", "-dylib", str(o_sys), "-o", str(d_sys)],
                            check=True,
                        )
                        for leaf_t in ("neon_sha3", "sve2"):
                            le_sys: List[str] = []
                            audit_linked_elf(d_sys, {leaf_t: [o_sys]}, [], le_sys, verbose=False, arch="arm64")
                            if not le_sys:
                                failures.append(f"P1-6c FALSE NEGATIVE ({sys_nm} escaped linked {leaf_t} Mach-O dylib)")
                        lipo_bin = shutil.which("llvm-lipo-20") or shutil.which("llvm-lipo") or shutil.which("lipo")
                        if lipo_bin:
                            sx_clean = Path(td) / f"p16c_{sys_nm}_x86.s"
                            sx_clean.write_text(".text\n.globl _leaf_fn\n_leaf_fn:\n  ret\n", encoding="utf-8")
                            ox_clean = Path(td) / f"p16c_{sys_nm}_x86.o"
                            dx_clean = Path(td) / f"libp16c_{sys_nm}_x86.dylib"
                            du_sys = Path(td) / f"libp16c_{sys_nm}_univ.dylib"
                            subprocess.run([clang_bin, "--target=x86_64-apple-macos11", "-c", str(sx_clean), "-o", str(ox_clean)], check=True)
                            subprocess.run(
                                [ld64_bin, "-arch", "x86_64", "-platform_version", "macos", "11.0", "11.0", "-dylib", str(ox_clean), "-o", str(dx_clean)],
                                check=True,
                            )
                            subprocess.run([lipo_bin, "-create", "-output", str(du_sys), str(d_sys), str(dx_clean)], check=True)
                            for leaf_t in ("neon_sha3", "sve2"):
                                leu_sys: List[str] = []
                                audit_linked_elf(du_sys, {leaf_t: [o_sys]}, [], leu_sys, verbose=False, arch="arm64")
                                if not leu_sys:
                                    failures.append(f"P1-6c FALSE NEGATIVE ({sys_nm} escaped universal[{leaf_t}] Mach-O dylib)")

                    # P1-7d: Unattributed `S_COALESCED` `__text_cold` / `__unk_coal` and `__objc_code` /
                    # `__literal_code` / `__swift5_code` in linked Mach-O dylibs MUST fail closed!
                    for bad_sec_spec, bad_tag in (
                        ("__TEXT,__text_cold,coalesced", "coal_cold"),
                        ("__TEXT,__unk_coal,coalesced", "coal_unk"),
                        ("__TEXT,__objc_code,regular", "objc_code"),
                        ("__TEXT,__literal_code,regular", "lit_code"),
                        ("__TEXT,__swift5_code,regular", "swift5_code"),
                    ):
                        sa_p = Path(td) / f"p17d_{bad_tag}_arm.s"
                        sa_p.write_text(
                            ".text\n.globl _hot\n_hot:\n  b _cold\n"
                            f".section {bad_sec_spec}\n_cold:\n  .long 0xce020c20\n  .long 0xd65f03c0\n",
                            encoding="utf-8",
                        )
                        oa_p = Path(td) / f"p17d_{bad_tag}_arm.o"
                        da_p = Path(td) / f"libp17d_{bad_tag}_arm.dylib"
                        subprocess.run([clang_bin, "--target=arm64-apple-macos11", "-c", str(sa_p), "-o", str(oa_p)], check=True)
                        subprocess.run(
                            [ld64_bin, "-arch", "arm64", "-platform_version", "macos", "11.0", "11.0", "-dylib", str(oa_p), "-o", str(da_p)],
                            check=True,
                        )
                        ea_p: List[str] = []
                        audit_linked_elf(da_p, {}, [], ea_p, verbose=False, arch="arm64")
                        if not ea_p:
                            failures.append(f"P1-7d FALSE NEGATIVE (ARM64 {bad_sec_spec} escaped linked audit)")

                        sx_p = Path(td) / f"p17d_{bad_tag}_x86.s"
                        sx_p.write_text(
                            ".text\n.globl _hot\n_hot:\n  jmp _cold\n"
                            f".section {bad_sec_spec}\n_cold:\n  .byte 0xc5,0xf8,0x77,0xc3\n",
                            encoding="utf-8",
                        )
                        ox_p = Path(td) / f"p17d_{bad_tag}_x86.o"
                        dx_p = Path(td) / f"libp17d_{bad_tag}_x86.dylib"
                        subprocess.run([clang_bin, "--target=x86_64-apple-macos11", "-c", str(sx_p), "-o", str(ox_p)], check=True)
                        subprocess.run(
                            [ld64_bin, "-arch", "x86_64", "-platform_version", "macos", "11.0", "11.0", "-dylib", str(ox_p), "-o", str(dx_p)],
                            check=True,
                        )
                        ex_p: List[str] = []
                        audit_linked_elf(dx_p, {}, [], ex_p, verbose=False, arch="x86_64")
                        if not ex_p:
                            failures.append(f"P1-7d FALSE NEGATIVE (x86-64 {bad_sec_spec} escaped linked audit)")

                        eo_a: List[str] = []
                        audit_object(oa_p, f"p17d_{bad_tag}_arm.s", "baseline", eo_a, verbose=False, arch="arm64")
                        if not eo_a:
                            failures.append(f"P1-7d FALSE NEGATIVE (ARM64 MH_OBJECT {bad_sec_spec} escaped object audit)")
                        eo_x: List[str] = []
                        audit_object(ox_p, f"p17d_{bad_tag}_x86.s", "baseline", eo_x, verbose=False, arch="x86_64")
                        if not eo_x:
                            failures.append(f"P1-7d FALSE NEGATIVE (x86-64 MH_OBJECT {bad_sec_spec} escaped object audit)")

                        lipo_bin = shutil.which("llvm-lipo-20") or shutil.which("llvm-lipo") or shutil.which("lipo")
                        if lipo_bin:
                            du_p = Path(td) / f"libp17d_{bad_tag}_univ.dylib"
                            subprocess.run([lipo_bin, "-create", "-output", str(du_p), str(da_p), str(dx_p)], check=True)
                            for u_arch in ("arm64", "x86_64"):
                                eu_p: List[str] = []
                                audit_linked_elf(du_p, {}, [], eu_p, verbose=False, arch=u_arch)
                                if not eu_p:
                                    failures.append(
                                        f"P1-7d FALSE NEGATIVE (universal[{u_arch}] {bad_sec_spec} escaped linked audit)"
                                    )

                    # P1-8: Linked Mach-O C functions named `init`, `fini`, and `start` MUST NOT inherit ELF CRT skips!
                    for fn_nm in ("init", "fini", "start"):
                        ca_p = Path(td) / f"p18_{fn_nm}_arm.c"
                        ca_p.write_text(
                            f'void {fn_nm}(void) {{ __asm__ volatile("dc cvap, x0"); }}\n'
                            'const char *w(void) { return "test"; }\n',
                            encoding="utf-8",
                        )
                        oa18 = Path(td) / f"p18_{fn_nm}_arm.o"
                        da18 = Path(td) / f"libp18_{fn_nm}_arm.dylib"
                        subprocess.run(
                            [clang_bin, "--target=arm64-apple-macos11", "-march=armv8.5-a", "-O2", "-c", str(ca_p), "-o", str(oa18)],
                            check=True,
                        )
                        subprocess.run(
                            [ld64_bin, "-arch", "arm64", "-platform_version", "macos", "11.0", "11.0", "-dylib", str(oa18), "-o", str(da18)],
                            check=True,
                        )
                        ea18: List[str] = []
                        audit_linked_elf(da18, {}, [], ea18, verbose=False, arch="arm64")
                        if not ea18:
                            failures.append(f"P1-8 FALSE NEGATIVE (ARM64 Mach-O C function `{fn_nm}` escaped linked audit)")

                        cx_p = Path(td) / f"p18_{fn_nm}_x86.c"
                        cx_p.write_text(
                            f'void {fn_nm}(void) {{ __asm__ volatile("vzeroupper"); }}\n'
                            'const char *w(void) { return "test"; }\n',
                            encoding="utf-8",
                        )
                        ox18 = Path(td) / f"p18_{fn_nm}_x86.o"
                        dx18 = Path(td) / f"libp18_{fn_nm}_x86.dylib"
                        subprocess.run(
                            [clang_bin, "--target=x86_64-apple-macos11", "-mavx", "-O2", "-c", str(cx_p), "-o", str(ox18)],
                            check=True,
                        )
                        subprocess.run(
                            [ld64_bin, "-arch", "x86_64", "-platform_version", "macos", "11.0", "11.0", "-dylib", str(ox18), "-o", str(dx18)],
                            check=True,
                        )
                        ex18: List[str] = []
                        audit_linked_elf(dx18, {}, [], ex18, verbose=False, arch="x86_64")
                        if not ex18:
                            failures.append(f"P1-8 FALSE NEGATIVE (x86-64 Mach-O C function `{fn_nm}` escaped linked audit)")

                        lipo_bin = shutil.which("llvm-lipo-20") or shutil.which("llvm-lipo") or shutil.which("lipo")
                        if lipo_bin:
                            du18 = Path(td) / f"libp18_{fn_nm}_univ.dylib"
                            subprocess.run([lipo_bin, "-create", "-output", str(du18), str(da18), str(dx18)], check=True)
                            for u_arch in ("arm64", "x86_64"):
                                eu18: List[str] = []
                                audit_linked_elf(du18, {}, [], eu18, verbose=False, arch=u_arch)
                                if not eu18:
                                    failures.append(
                                        f"P1-8 FALSE NEGATIVE (universal[{u_arch}] Mach-O C function `{fn_nm}` escaped linked audit)"
                                    )

    if failures:
        print("FAIL: audit_isa.py self-test failed:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    tot_pos = len(must_pass) + len(arm64_must_pass)
    tot_neg = len(must_fail) + len(arm64_must_fail)
    print(f"PASS: audit_isa.py self-test ({tot_pos} positive + {tot_neg} negative x86-64/ARM64 fixtures + spill check)")
    return 0


def run_audit(args: argparse.Namespace) -> int:
    build_dir = args.build_dir.resolve()
    source_dir = args.source_dir.resolve()
    if not build_dir.is_dir():
        print(f"ERROR: build directory does not exist: {build_dir}", file=sys.stderr)
        return 2

    manifest_path = (
        args.manifest.resolve() if args.manifest else (build_dir / "cheetah_isa_manifest.json")
    )
    arch, src_to_tier = load_isa_manifest(manifest_path)
    if arch == "aarch64":
        arch = "arm64"
    if arch == "wasm32":
        return run_wasm_audit(args, build_dir, source_dir, src_to_tier)
    if arch not in ("x86_64", "arm64", "macos_universal"):
        print(
            f"ERROR: manifest arch is '{arch}' (this ELF/Mach-O ISA auditor targets x86_64, arm64, and macos_universal builds)",
            file=sys.stderr,
        )
        return 2
    manifest_arches: List[str] = ["x86_64", "arm64"] if arch == "macos_universal" else [arch]

    search_root, objs = discover_cheetah_objects(build_dir, args.config)
    if not objs:
        print(f"ERROR: no library .o files found under {search_root}", file=sys.stderr)
        return 2

    any_non_macho = any(not is_macho_binary(o) for o in objs)
    for ma in manifest_arches:
        _ = find_nm_tool(ma, is_macho=(not any_non_macho))
        if any_non_macho:
            _ = find_readelf_tool(ma)

    expected_by_tier: Dict[str, Set[str]] = {}
    for rel_src, tier in src_to_tier.items():
        expected_by_tier.setdefault(tier, set()).add(rel_src)

    min_baseline = 8 if arch == "arm64" else 10
    if len(expected_by_tier.get("baseline", set())) < min_baseline:
        print(
            f"ERROR: expected >={min_baseline} baseline TUs in {manifest_path}, got "
            f"{len(expected_by_tier.get('baseline', set()))}",
            file=sys.stderr,
        )
        return 2
    if arch in ("arm64", "macos_universal") and len(expected_by_tier.get("neon", set())) < 1:
        print(f"ERROR: expected >=1 neon TU in {arch} manifest {manifest_path}", file=sys.stderr)
        return 2
    if arch == "x86_64" and (
        expected_by_tier.get("neon")
        or expected_by_tier.get("neon_pmull") or expected_by_tier.get("neon_aes")
        or expected_by_tier.get("neon_sha3")
        or expected_by_tier.get("sve2")
    ):
        arm_present = {
            t: sorted(expected_by_tier[t])
            for t in ("neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2")
            if expected_by_tier.get(t)
        }
        print(
            f"ERROR: unexpected ARM/NEON TUs in x86_64 manifest: {arm_present}",
            file=sys.stderr,
        )
        return 2
    if arch == "arm64":
        x86_tiers_present = {
            t: sorted(expected_by_tier[t])
            for t in ("ssse3", "aesni", "avx2", "avx2_gfni", "avx512", "avx512_gfni", "avx512_vaes")
            if expected_by_tier.get(t)
        }
        if x86_tiers_present:
            print(
                f"ERROR: unexpected x86-64 SIMD TUs in arm64 manifest: {x86_tiers_present}",
                file=sys.stderr,
            )
            return 2

    errors: List[str] = []
    seen_sources: Set[str] = set()
    simd_objs_by_tier: Dict[str, List[Path]] = {}
    xgetbv_objs: List[Path] = []
    counts_by_tier: Dict[str, int] = {}
    total_insns = 0

    for obj in objs:
        rel_src = object_rel_source(search_root, obj)
        tier = src_to_tier.get(rel_src)
        if tier is None:
            errors.append(f"Unclassified library object file (not in cheetah_isa_manifest.json): {rel_src}")
            continue
        if arch == "x86_64" and tier in ("neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2"):
            errors.append(f"Unexpected ARM/NEON object ({tier}) in x86_64 build: {rel_src}")
            continue
        if arch == "arm64" and tier not in ("baseline", "neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2"):
            errors.append(f"Unexpected x86-64 SIMD object ({tier}) in arm64 build: {rel_src}")
            continue
        if arch == "macos_universal":
            if tier in ("neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2"):
                obj_arch_specs: List[Tuple[str, bool]] = [("arm64", False)]
            elif tier in ("ssse3", "aesni", "avx2", "avx2_gfni", "avx512", "avx512_gfni", "avx512_vaes"):
                obj_arch_specs = [("x86_64", False)]
            elif rel_src in X86_ONLY_BASELINE_SOURCES:
                # x86-only baseline regime orchestrators guarded by `#if defined(__x86_64__)`:
                # still audit the ARM64 slice for any stray instructions while allowing an empty ARM64 slice.
                obj_arch_specs = [("x86_64", False), ("arm64", True)]
            else:
                obj_arch_specs = [("x86_64", False), ("arm64", False)]
        else:
            obj_arch_specs = [(arch, False)]
        for obj_arch, allow_empty_sl in obj_arch_specs:
            insns, _ = audit_object(
                obj,
                rel_src,
                tier,
                errors,
                args.verbose,
                arch=obj_arch,
                allow_empty_slice=allow_empty_sl,
            )
            total_insns += insns
        seen_sources.add(rel_src)
        counts_by_tier[tier] = counts_by_tier.get(tier, 0) + 1
        if rel_src == "src/cheetah_cpu.cpp":
            xgetbv_objs.append(obj)
        if tier != "baseline":
            simd_objs_by_tier.setdefault(tier, []).append(obj)

    expected_all = set(src_to_tier.keys())
    if arch == "x86_64":
        for arm_t in ("neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2"):
            expected_all -= expected_by_tier.get(arm_t, set())
    missing_objs = sorted(expected_all - seen_sources)
    if missing_objs:
        errors.append(f"Missing expected manifested objects in {search_root}: {missing_objs}")

    # Hot-loop SIMD vector stack-spill gate (%zmm on AVX-512, q0..q31 on ARM64 leaf TUs)
    x86_spill_targets: List[Path] = []
    for stier in ("avx512", "avx512_gfni", "avx512_vaes"):
        x86_spill_targets.extend(simd_objs_by_tier.get(stier, []))
    if x86_spill_targets:
        sp_ok, _, sp_errs, _ = verify_simd_spills.audit_targets(
            x86_spill_targets, required_arches=["x86_64"]
        )
        if not sp_ok:
            errors.extend(sp_errs)
    arm_spill_targets: List[Path] = []
    for stier in ("neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2"):
        arm_spill_targets.extend(simd_objs_by_tier.get(stier, []))
    if arm_spill_targets:
        sp_ok, _, sp_errs, _ = verify_simd_spills.audit_targets(
            arm_spill_targets, required_arches=["arm64"]
        )
        if not sp_ok:
            errors.extend(sp_errs)

    # Pool-Diag-OFF symbol hygiene check across every declared architecture slice
    diag_off = args.hooks_off or (detect_pool_diag_off(build_dir) is True)
    diag_checked = 0
    internal_target = discover_optional_target_objects(
        build_dir, "cheetah_internal_static.dir", args.config
    )
    internal_objs: List[Path] = []
    if internal_target is not None:
        int_root, internal_objs = internal_target
        int_seen: Set[str] = set()
        for iobj in internal_objs:
            irel = object_rel_source(int_root, iobj)
            itier = src_to_tier.get(irel)
            if itier is None:
                errors.append(
                    f"Unclassified cheetah_internal_static object file (not in cheetah_isa_manifest.json): {irel}"
                )
                continue
            if arch == "macos_universal":
                if itier in ("neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2"):
                    i_specs: List[Tuple[str, bool]] = [("arm64", False)]
                elif itier in ("ssse3", "aesni", "avx2", "avx2_gfni", "avx512", "avx512_gfni", "avx512_vaes"):
                    i_specs = [("x86_64", False)]
                elif irel in X86_ONLY_BASELINE_SOURCES:
                    i_specs = [("x86_64", False), ("arm64", True)]
                else:
                    i_specs = [("x86_64", False), ("arm64", False)]
            else:
                i_specs = [(arch, False)]
            for i_arch, i_allow_empty in i_specs:
                audit_object(
                    iobj,
                    f"cheetah_internal_static:{irel}",
                    itier,
                    errors,
                    args.verbose,
                    arch=i_arch,
                    allow_empty_slice=i_allow_empty,
                )
            int_seen.add(irel)
        missing_int = sorted(expected_all - int_seen)
        if missing_int:
            errors.append(
                f"Missing expected manifested objects in {int_root}: {missing_int}"
            )

    so_path = find_artifact(build_dir, "libcheetah.so", args.config) or find_artifact(
        build_dir, "libcheetah.dylib", args.config
    )
    a_path = find_artifact(build_dir, "libcheetah.a", args.config)
    internal_a_path = find_artifact(build_dir, "libcheetah_internal_static.a", args.config)
    for lib_art in (so_path, a_path, internal_a_path):
        if lib_art is not None:
            for ma in manifest_arches:
                audit_no_exceptions_rtti_artifact(lib_art, lib_art.name, errors, arch=ma)
    if diag_off:
        arts: List[Path] = list(objs) + list(internal_objs)
        for p in (a_path, internal_a_path, so_path):
            if p is not None:
                arts.append(p)
        for ma in manifest_arches:
            diag_checked = audit_diag_off_symbols(arts, errors, arch=ma)

    # Exact 27/27 public C ABI header/CMake + libcheetah.so/.dylib audit across every slice
    header_exports = parse_header_exports(source_dir / "include" / "cheetah.h")
    cmake_exports = parse_cmake_exports(source_dir / "CMakeLists.txt")
    if header_exports != cmake_exports:
        only_hdr = sorted(set(header_exports) - set(cmake_exports))
        only_cm = sorted(set(cmake_exports) - set(header_exports))
        errors.append(
            f"include/cheetah.h ({len(header_exports)}) vs CMakeLists.txt ({len(cmake_exports)}) "
            f"export drift! only_hdr={only_hdr[:5]} only_cmake={only_cm[:5]}"
        )
    if len(header_exports) != EXPECTED_PUBLIC_EXPORT_COUNT:
        errors.append(
            f"Expected {EXPECTED_PUBLIC_EXPORT_COUNT} public exports in include/cheetah.h, "
            f"found {len(header_exports)}"
        )

    shared_export_count = 0
    if so_path is not None:
        for ma in manifest_arches:
            shared_export_count = audit_shared_library(
                so_path, header_exports, cmake_exports, errors, args.verbose, arch=ma
            )
    elif args.require_shared:
        errors.append(f"Required shared library libcheetah.so/.dylib not found under {build_dir}")

    # Linked-ELF/Mach-O audit across every declared architecture slice
    linked_targets: List[Path] = []
    if args.linked_elf:
        for raw_p in args.linked_elf:
            p = Path(raw_p)
            if not p.is_absolute() and not p.is_file():
                cand = find_artifact(build_dir, raw_p, args.config)
                if cand is not None:
                    p = cand
            if not p.is_file():
                errors.append(f"Requested --linked-elf target not found: {raw_p}")
            else:
                linked_targets.append(p)
    elif args.check_linked_elfs:
        for cand_name in (
            "libcheetah.so",
            "libcheetah.dylib",
            "cheetah_tests",
            "cheetah_internal_tests",
            "cheetah_c11_api_test",
            "cheetah_c11_short_enums_test",
            "test_runtime",
            "cheetah",
        ):
            p = find_artifact(build_dir, cand_name, args.config)
            if p is not None:
                linked_targets.append(p)
        if not linked_targets:
            errors.append(f"--check-linked-elfs requested, but no linked ELF/Mach-O targets found in {build_dir}")

    linked_audited = 0
    for elf in linked_targets:
        for ma in manifest_arches:
            audit_linked_elf(elf, simd_objs_by_tier, xgetbv_objs, errors, args.verbose, arch=ma)
        linked_audited += 1

    arch_label = (
        "macOS Universal (x86-64 + ARM64)"
        if arch == "macos_universal"
        else ("ARM64 (ARMv8.0-A)" if arch == "arm64" else "x86-64")
    )
    if errors:
        print(f"FAIL: Cheetah {arch_label} ELF ISA audit found {len(errors)} violation(s) in {build_dir}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    tier_summary = ", ".join(
        f"{t}={counts_by_tier.get(t, 0)}"
        for t in ("baseline", "ssse3", "aesni", "avx2", "avx2_gfni", "avx512", "avx512_gfni", "avx512_vaes", "neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2")
        if counts_by_tier.get(t, 0) > 0
    )
    abi_msg = (
        f"{so_path.name}={shared_export_count}/{len(header_exports)} exports"
        if so_path is not None
        else f"header/cmake={len(header_exports)}/{EXPECTED_PUBLIC_EXPORT_COUNT} exports"
    )
    diag_msg = f"diag_off=verified({diag_checked} arts)" if diag_off else "diag_off=skipped(diag_on)"
    print(
        f"PASS: Cheetah {arch_label} ELF ISA audit clean ({build_dir}) — "
        f"tiers[{tier_summary}], 0 .text COMDAT, 0 weak FUNC, 0 .init_array, 0 hot-loop spills, "
        f"{diag_msg}, {abi_msg}, linked_elfs={linked_audited}, {total_insns:,} insns scanned."
    )
    return 0




WASM_SIMD_MNEM_RE = re.compile(
    r"^(?:v128\.|i8x16\.|u8x16\.|i16x8\.|u16x8\.|i32x4\.|u32x4\.|i64x2\.|u64x2\.|f32x4\.|f64x2\.)"
)
WASM_FLOAT_MNEM_RE = re.compile(
    r"^(?:f32\.|f64\.|f32x4\.|f64x2\.|i32\.trunc_.*f(?:32|64)|i64\.trunc_.*f(?:32|64)|"
    r"i32\.reinterpret_f32|i64\.reinterpret_f64|f32\.reinterpret_i32|f64\.reinterpret_i64)"
)
WASM_DISASM_INSN_RE = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+([0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*)\s+([A-Za-z][A-Za-z0-9_.]*)"
)


def _find_wasm_llvm_tool(base: str) -> str:
    for cand in (f"{base}-20", f"{base}-19", f"{base}-18", base):
        if shutil.which(cand) is not None:
            return cand
    raise RuntimeError(f"Required LLVM WASM tool {base!r} not found on PATH")


def _wasm_uleb128(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7


def _wasm_linking_init_funcs(data: bytes) -> int:
    pos = 8
    init_count = 0
    while pos < len(data):
        sec_id = data[pos]
        pos += 1
        sec_len, pos = _wasm_uleb128(data, pos)
        sec_end = pos + sec_len
        if sec_id == 0:
            p = pos
            nlen, p = _wasm_uleb128(data, p)
            name = data[p:p + nlen].decode("utf-8", errors="replace")
            p += nlen
            if name == "linking" and p < sec_end:
                _ver, p = _wasm_uleb128(data, p)
                while p < sec_end:
                    sub_id = data[p]
                    p += 1
                    sub_len, p = _wasm_uleb128(data, p)
                    sub_end = p + sub_len
                    if sub_id == 6:
                        cnt, _ = _wasm_uleb128(data, p)
                        init_count += cnt
                    p = sub_end
        pos = sec_end
    return init_count


def _is_wasm_relaxed_simd(raw_hex: str, mnem: str) -> bool:
    if "relaxed" in mnem:
        return True
    bs = [int(x, 16) for x in raw_hex.split()]
    if bs and bs[0] == 0xFD and len(bs) > 1:
        val = 0
        shift = 0
        for b in bs[1:]:
            val |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                return 0x100 <= val <= 0x11F
            shift += 7
    return False


def _parse_wasm_imports_exports(wasm_path: Path) -> Tuple[List[Tuple[str, str, int]], Dict[str, int]]:
    data = wasm_path.read_bytes()
    if len(data) < 8 or data[:8] != b"\x00asm\x01\x00\x00\x00":
        raise RuntimeError(f"Invalid WebAssembly magic/version in {wasm_path}")
    pos = 8
    imports: List[Tuple[str, str, int]] = []
    exports: Dict[str, int] = {}
    while pos < len(data):
        sec_id = data[pos]
        pos += 1
        sec_len, pos = _wasm_uleb128(data, pos)
        sec_end = pos + sec_len
        p = pos
        if sec_id == 2:
            cnt, p = _wasm_uleb128(data, p)
            for _ in range(cnt):
                mlen, p = _wasm_uleb128(data, p)
                mname = data[p:p + mlen].decode("utf-8", errors="replace")
                p += mlen
                flen, p = _wasm_uleb128(data, p)
                fname = data[p:p + flen].decode("utf-8", errors="replace")
                p += flen
                kind = data[p]
                p += 1
                if kind == 0:
                    _, p = _wasm_uleb128(data, p)
                elif kind == 1:
                    p += 1
                    flags, p = _wasm_uleb128(data, p)
                    _, p = _wasm_uleb128(data, p)
                    if flags & 1:
                        _, p = _wasm_uleb128(data, p)
                elif kind == 2:
                    flags, p = _wasm_uleb128(data, p)
                    _, p = _wasm_uleb128(data, p)
                    if flags & 1:
                        _, p = _wasm_uleb128(data, p)
                elif kind == 3:
                    p += 2
                imports.append((mname, fname, kind))
        elif sec_id == 7:
            cnt, p = _wasm_uleb128(data, p)
            for _ in range(cnt):
                nlen, p = _wasm_uleb128(data, p)
                name = data[p:p + nlen].decode("utf-8", errors="replace")
                p += nlen
                kind = data[p]
                p += 1
                _, p = _wasm_uleb128(data, p)
                exports[name] = kind
        pos = sec_end
    return imports, exports


def run_wasm_audit(args: argparse.Namespace, build_dir: Path, source_dir: Path, src_to_tier: Dict[str, str]) -> int:
    objdump = _find_wasm_llvm_tool("llvm-objdump")
    nm_bin = _find_wasm_llvm_tool("llvm-nm")
    search_root, objs = discover_cheetah_objects(build_dir, args.config)
    if not objs:
        print(f"ERROR: no library .o/.obj files found under {search_root}", file=sys.stderr)
        return 2

    errors: List[str] = []
    seen_sources: Set[str] = set()
    counts_by_tier: Dict[str, int] = {}
    total_insns = 0

    for obj in objs:
        rel_src = object_rel_source(search_root, obj)
        tier = src_to_tier.get(rel_src)
        if tier is None:
            errors.append(f"Unclassified library object file (not in cheetah_isa_manifest.json): {rel_src}")
            continue
        if tier not in ("baseline", "wasm_simd128"):
            errors.append(f"Unexpected non-WASM tier {tier!r} in wasm32 build: {rel_src}")
            continue
        obj_bytes = obj.read_bytes()
        if obj_bytes[:8] != b"\x00asm\x01\x00\x00\x00":
            errors.append(f"Non-WASM/LTO-bitcode object in wasm32 build: {obj}")
            continue
        n_init = _wasm_linking_init_funcs(obj_bytes)
        if n_init > 0:
            errors.append(f"Forbidden WASM_INIT_FUNCS ({n_init}) in WASM {tier} object {obj.name}")
        ht_out = run_cmd([objdump, "-h", "-t", str(obj)])
        for ln in ht_out.splitlines():
            if ".init_array" in ln or "__wasm_call_ctors" in ln:
                errors.append(f"Static constructor in WASM {tier} object {obj.name}: {ln.strip()}")
            if tier != "baseline":
                m_sym = re.match(r"^[0-9a-fA-F]+\s+([lwg! ])([w ])\s+([A-Za-z ]*F)\s+CODE\s+[0-9a-fA-F]+\s+(\S+)", ln)
                if m_sym and ("w" in (m_sym.group(1) + m_sym.group(2))):
                    errors.append(f"Weak/COMDAT FUNC {m_sym.group(4)!r} in WASM {tier} object {obj.name}")
        nm_out = run_cmd([nm_bin, str(obj)])
        for ln in nm_out.splitlines():
            if BANNED_EXC_RTTI_NORM_SYM_RE.search(ln):
                errors.append(f"Exception/RTTI symbol in {obj.name}: {ln.strip()}")
                break
            if args.hooks_off and POOL_DIAG_SYMBOL_RE.search(ln):
                errors.append(f"Hooks-OFF pool-diag leak in {obj.name}: {ln.strip()}")
                break
        dis_out = run_cmd([objdump, "-d", str(obj)])
        insns = 0
        simd_cnt = 0
        swiz_cnt = 0
        float_cnt = 0
        leak_cnt = 0
        for ln in dis_out.splitlines():
            m_in = WASM_DISASM_INSN_RE.match(ln)
            if not m_in:
                continue
            raw_hex, mnem = m_in.group(1), m_in.group(2)
            fb = int(raw_hex.split()[0], 16)
            insns += 1
            if "kernels_" in obj.name and fb != 0x1B and WASM_FLOAT_MNEM_RE.match(mnem):
                float_cnt += 1
                if float_cnt <= 5:
                    errors.append(f"Unexpected float instruction {mnem!r} in integer-only kernel TU {obj.name}")
            if (fb == 0xFD) or WASM_SIMD_MNEM_RE.match(mnem):
                simd_cnt += 1
                if mnem in ("i8x16.swizzle", "i8x16.relaxed_swizzle"):
                    swiz_cnt += 1
                if _is_wasm_relaxed_simd(raw_hex, mnem) and not (
                    tier == "wasm_simd128" and getattr(args, "allow_wasm_relaxed_simd", False)
                ):
                    errors.append(f"Unexpected Relaxed-SIMD opcode {mnem!r} ({raw_hex}) in default WASM {tier} object {obj.name}")
                if tier == "baseline":
                    leak_cnt += 1
                    if leak_cnt <= 5:
                        errors.append(f"WASM baseline SIMD128 leak {mnem!r} in {obj.name}")
        if insns == 0:
            errors.append(f"Decoded 0 instructions in {obj.name}")
        if tier == "wasm_simd128" and (simd_cnt == 0 or swiz_cnt == 0):
            errors.append(f"wasm_simd128 leaf {obj.name} missing SIMD128/swizzle (simd={simd_cnt}, swizzle={swiz_cnt})")
        if args.verbose:
            print(f"  [WASM-{tier:12s}] {obj.name:36s} insns={insns:7d} simd={simd_cnt:6d} swizzle={swiz_cnt:4d}")
        total_insns += insns
        seen_sources.add(rel_src)
        counts_by_tier[tier] = counts_by_tier.get(tier, 0) + 1

    missing_objs = sorted(set(src_to_tier.keys()) - seen_sources)
    if missing_objs:
        errors.append(f"Missing expected manifested objects in {search_root}: {missing_objs}")

    header_exports = parse_header_exports(source_dir / "include" / "cheetah.h")
    if len(header_exports) != EXPECTED_PUBLIC_EXPORT_COUNT:
        errors.append(f"Expected {EXPECTED_PUBLIC_EXPORT_COUNT} C ABI exports in cheetah.h, found {len(header_exports)}")

    for wasm_mod, exp_simd in [
        *((m, True) for m in getattr(args, "wasm_simd_module", [])),
        *((m, False) for m in getattr(args, "wasm_scalar_module", [])),
    ]:
        wp = Path(wasm_mod).resolve()
        if not wp.is_file():
            errors.append(f"WASM module not found: {wp}")
            continue
        imports, exports = _parse_wasm_imports_exports(wp)
        if imports:
            errors.append(f"{wp.name}: expected 0 host imports, found {len(imports)}: {imports[:5]}")
        fn_exports = sorted(k for k, kind in exports.items() if kind == 0)
        cheetah_fns = sorted(k for k in fn_exports if k not in {"malloc", "free", "_initialize"})
        exp_sorted = sorted(header_exports)
        if cheetah_fns != exp_sorted:
            missing = sorted(set(exp_sorted) - set(cheetah_fns))
            extra = sorted(set(cheetah_fns) - set(exp_sorted))
            errors.append(f"{wp.name}: C ABI export mismatch (got {len(cheetah_fns)}, expected {len(exp_sorted)}; missing={missing[:5]}, extra={extra[:5]})")
        for req_fn in ("malloc", "free"):
            if exports.get(req_fn) != 0:
                errors.append(f"{wp.name}: missing exported {req_fn!r}")
        if exports.get("memory") != 2:
            errors.append(f"{wp.name}: missing exported linear memory")
        dis_out = run_cmd([objdump, "-d", str(wp)])
        m_insns = 0
        m_simd = 0
        m_swiz = 0
        m_flt = 0
        for ln in dis_out.splitlines():
            m_in = WASM_DISASM_INSN_RE.match(ln)
            if not m_in:
                continue
            raw_hex, mnem = m_in.group(1), m_in.group(2)
            fb = int(raw_hex.split()[0], 16)
            m_insns += 1
            if (fb == 0xFD) or WASM_SIMD_MNEM_RE.match(mnem):
                m_simd += 1
                if mnem in ("i8x16.swizzle", "i8x16.relaxed_swizzle"):
                    m_swiz += 1
                if _is_wasm_relaxed_simd(raw_hex, mnem) and not (
                    exp_simd and getattr(args, "allow_wasm_relaxed_simd", False)
                ):
                    errors.append(f"{wp.name}: unexpected Relaxed-SIMD opcode {mnem!r} ({raw_hex}) in baseline SIMD128 module")
        if exp_simd and (m_simd == 0 or m_swiz == 0):
            errors.append(f"{wp.name}: expected SIMD128+swizzle, got simd={m_simd}, swizzle={m_swiz}")
        if (not exp_simd) and m_simd != 0:
            errors.append(f"{wp.name}: scalar WASM module leaked {m_simd} SIMD128 instructions")
        if args.verbose:
            print(f"  [WASM-MODULE ] {wp.name:36s} size={wp.stat().st_size}B imports={len(imports)} c_exports={len(cheetah_fns)} insns={m_insns} simd={m_simd} swizzle={m_swiz}")
        total_insns += m_insns

    if errors:
        print(f"FAIL: Cheetah wasm32 ISA audit found {len(errors)} violation(s) in {build_dir}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    tier_summary = ", ".join(f"{t}={counts_by_tier[t]}" for t in ("baseline", "wasm_simd128") if counts_by_tier.get(t, 0) > 0)
    print(
        f"PASS: Cheetah wasm32 ISA audit clean ({build_dir}) — tiers[{tier_summary}], "
        f"0 baseline SIMD128 leaks, 0 float ops, 0 COMDAT/weak/.init_array, "
        f"abi={len(header_exports)}/{EXPECTED_PUBLIC_EXPORT_COUNT}, {total_insns:,} insns scanned."
    )
    return 0


def run_object_map_audit(tsv_path: Path, verbose: bool) -> int:
    if not tsv_path.is_file():
        print(f"ERROR: --object-map TSV not found: {tsv_path}", file=sys.stderr)
        return 2
    errors: List[str] = []
    total_insns = 0
    counts_by_tier: Dict[str, int] = {}
    for raw_ln in tsv_path.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split("\t")
        if len(parts) < 2:
            errors.append(f"Malformed --object-map line: {ln}")
            continue
        obj_path = Path(parts[0])
        tier = parts[1].strip()
        rel_src = parts[2].strip() if len(parts) >= 3 else obj_path.name
        if tier not in VALID_TIERS:
            errors.append(f"Unknown tier '{tier}' in --object-map for {rel_src}")
            continue
        if not obj_path.is_file():
            errors.append(f"Missing object file in --object-map: {obj_path}")
            continue
        if tier in ("neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2"):
            target_arches = ["arm64"]
        elif tier in ("ssse3", "aesni", "avx2", "avx2_gfni", "avx512", "avx512_gfni", "avx512_vaes"):
            target_arches = ["x86_64"]
        else:
            mc = detect_macho_cputypes(obj_path)
            if mc is not None:
                target_arches = []
                if MACHO_CPU_TYPE_ARM64 in mc:
                    target_arches.append("arm64")
                if MACHO_CPU_TYPE_X86_64 in mc:
                    target_arches.append("x86_64")
                if not target_arches:
                    target_arches = ["arm64"]
            else:
                target_arches = ["arm64" if verify_arm64_elf(obj_path) else "x86_64"]
        for obj_arch in target_arches:
            insns, _ = audit_object(
                obj_path,
                rel_src,
                tier,
                errors,
                verbose,
                arch=obj_arch,
                allow_empty_slice=(
                    obj_arch == "arm64"
                    and len(target_arches) > 1
                    and rel_src in X86_ONLY_BASELINE_SOURCES
                ),
            )
            total_insns += insns
        counts_by_tier[tier] = counts_by_tier.get(tier, 0) + 1
        if tier in ("avx512", "avx512_gfni", "avx512_vaes", "neon", "neon_pmull", "neon_aes", "neon_sha3", "sve2"):
            sp_ok, _, sp_errs, _ = verify_simd_spills.audit_targets(
                [obj_path], required_arches=target_arches
            )
            if not sp_ok:
                errors.extend(sp_errs)
    if errors:
        print(f"FAIL: Object-map ISA audit found {len(errors)} violation(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    tier_summary = ", ".join(f"{t}={c}" for t, c in sorted(counts_by_tier.items()))
    print(f"PASS: Object-map ISA audit clean ({tsv_path}) — tiers[{tier_summary}], {total_insns:,} insns scanned.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Manifest-driven x86-64 & ARM64 ELF/Mach-O ISA purity, spill & 30/30 C ABI symbol auditor for Cheetah (POSIX ELF & Apple Mach-O scope)."
    )
    parser.add_argument(
        "build_dir_pos",
        nargs="?",
        type=Path,
        default=None,
        help="CMake build directory containing cheetah_isa_manifest.json.",
    )
    parser.add_argument(
        "--build-dir",
        dest="build_dir_opt",
        type=Path,
        default=None,
        help="CMake build directory (alternative to positional build_dir).",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Cheetah repository root (default: parent of tests/).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to cheetah_isa_manifest.json (default: <build_dir>/cheetah_isa_manifest.json).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional configuration name (e.g. Release, Debug) for Ninja Multi-Config builds.",
    )
    parser.add_argument(
        "--hooks-off",
        action="store_true",
        help="Require zero pool-diag instrumentation symbols across .o/.a/.so artifacts.",
    )
    parser.add_argument(
        "--require-shared",
        action="store_true",
        help="Fail if libcheetah.so is absent from build directory.",
    )
    parser.add_argument(
        "--check-linked-elfs",
        action="store_true",
        help="Disassemble built executables/libcheetah.so and verify zero SIMD/EVEX leaks outside leaf functions.",
    )
    parser.add_argument("--wasm-simd-module", action="append", default=[], help="Linked Cheetah SIMD128 .wasm module to audit.")
    parser.add_argument("--wasm-scalar-module", action="append", default=[], help="Linked Cheetah Scalar .wasm module to audit.")
    parser.add_argument(
        "--allow-wasm-relaxed-simd",
        action="store_true",
        help="Permit Relaxed-SIMD opcodes inside wasm_simd128 leaf TU and --wasm-simd-module.",
    )
    parser.add_argument(
        "--linked-elf",
        action="append",
        default=[],
        help="Explicit linked ELF binary/.so path(s) to check for SIMD/EVEX leaks (repeatable).",
    )
    parser.add_argument(
        "--object-map",
        type=Path,
        default=None,
        help="Audit explicit <obj_path>\\t<tier>[\\t<rel_src>] TSV (e.g. Cargo cheetah-sys build).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in positive/negative instruction classifier fixture tests and exit.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Print per-object details.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if args.object_map is not None:
        return run_object_map_audit(args.object_map, args.verbose)

    if args.build_dir_pos is not None and args.build_dir_opt is not None:
        parser.error("Specify either positional build_dir or --build-dir, not both.")
    build_dir = args.build_dir_opt or args.build_dir_pos
    if build_dir is None:
        parser.error("build_dir is required (or pass --self-test).")
    args.build_dir = build_dir

    try:
        return run_audit(args)
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: command failed ({exc.returncode}): {' '.join(exc.cmd)}", file=sys.stderr)
        if exc.output:
            print(exc.output.strip(), file=sys.stderr)
        return 2
    except (RuntimeError, OSError, ValueError, UnicodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
