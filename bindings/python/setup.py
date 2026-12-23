"""Build script for the cheetah-rs PyPI package.

Builds the static C/C++ library ``libcheetah`` through the repository's CMake
configuration (preserving per-file SIMD ISA isolation so the wheel never leaks
AVX/AVX2/AVX-512 instructions into baseline code), then compiles the pure-C11
CPython extension ``cheetah_rs._cheetah_rs`` against ``libcheetah``.
"""

from __future__ import annotations

import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import List, Mapping, Optional, Sequence, Tuple

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.sdist import sdist as _sdist


PKG_DIR = Path(__file__).resolve().parent


def _resolve_csrc_root() -> Path:
    """Resolve C/C++ source root: bundled `_csrc/` inside an sdist, or repo root `../../` in git."""
    staged = PKG_DIR / "_csrc"
    if (staged / "CMakeLists.txt").is_file() and (staged / "include" / "cheetah.h").is_file():
        return staged
    if len(PKG_DIR.parents) >= 2:
        repo_root = PKG_DIR.parents[1]
        if (repo_root / "CMakeLists.txt").is_file() and (repo_root / "include" / "cheetah.h").is_file():
            return repo_root
    if (PKG_DIR / "CMakeLists.txt").is_file() and (PKG_DIR / "include" / "cheetah.h").is_file():
        return PKG_DIR
    raise RuntimeError(
        f"Could not locate Cheetah CMakeLists.txt + include/cheetah.h under {staged} or repository root"
    )


ROOT_DIR = _resolve_csrc_root()

_X86_BASELINE_FLAGS: Tuple[str, ...] = (
    "-march=x86-64",
    "-mtune=generic",
    "-mno-sse3",
    "-mno-ssse3",
    "-mno-sse4.1",
    "-mno-sse4.2",
    "-mno-sse4a",
    "-mno-pclmul",
    "-mno-vpclmulqdq",
    "-mno-aes",
    "-mno-vaes",
    "-mno-sha",
    "-mno-adx",
    "-mno-rdrnd",
    "-mno-rdseed",
    "-mno-avx",
    "-mno-avx2",
    "-mno-avx512f",
    "-mno-avx512vl",
    "-mno-avx512bw",
    "-mno-avx512dq",
    "-mno-avx512cd",
    "-mno-avx512vbmi",
    "-mno-avx512vbmi2",
    "-mno-gfni",
    "-mno-lzcnt",
    "-mno-bmi",
    "-mno-bmi2",
    "-mno-movbe",
    "-mno-popcnt",
    "-mno-fma",
    "-mno-f16c",
    "-mno-cx16",
    "-mno-sahf",
    "-mno-sse2avx",
)


def _normalize_arch(raw: str) -> str:
    s = raw.strip().lower()
    if s in ("x86_64", "amd64", "x64", "win_amd64", "win-amd64"):
        return "x86_64"
    if s in ("aarch64", "arm64", "win_arm64", "win-arm64"):
        return "arm64"
    if s in ("i386", "i686", "x86", "win32"):
        return "x86"
    if "x86_64" in s or "amd64" in s:
        return "x86_64"
    if "aarch64" in s or "arm64" in s:
        return "arm64"
    return s


def _verify_version_parity() -> None:
    """Assert version consistency across include/cheetah.h, CMakeLists.txt, and pyproject.toml."""
    csrc_root = _resolve_csrc_root()
    hdr = (csrc_root / "include" / "cheetah.h").read_text(encoding="utf-8")
    maj = re.search(r"#define\s+CHEETAH_VERSION_MAJOR\s+(\d+)u?", hdr)
    min_ = re.search(r"#define\s+CHEETAH_VERSION_MINOR\s+(\d+)u?", hdr)
    pat = re.search(r"#define\s+CHEETAH_VERSION_PATCH\s+(\d+)u?", hdr)
    if not (maj and min_ and pat):
        raise RuntimeError("Could not parse CHEETAH_VERSION_{MAJOR,MINOR,PATCH} from include/cheetah.h")
    hdr_ver = f"{maj.group(1)}.{min_.group(1)}.{pat.group(1)}"

    cmake_txt = (csrc_root / "CMakeLists.txt").read_text(encoding="utf-8")
    cm = re.search(r"project\s*\(\s*cheetah\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)", cmake_txt)
    if not cm:
        raise RuntimeError("Could not parse project(cheetah VERSION ...) from CMakeLists.txt")
    if cm.group(1) != hdr_ver:
        raise RuntimeError(
            f"Version mismatch: include/cheetah.h has {hdr_ver} but CMakeLists.txt has {cm.group(1)}"
        )

    pyproj = (PKG_DIR / "pyproject.toml").read_text(encoding="utf-8")
    pm = re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproj)
    if not pm:
        raise RuntimeError("Could not parse package version from pyproject.toml")
    if pm.group(1) != hdr_ver:
        raise RuntimeError(
            f"Version mismatch: include/cheetah.h has {hdr_ver} but pyproject.toml has {pm.group(1)}"
        )


def _reject_assembler_sse2avx(
    extra_cmds: Sequence[Sequence[str]] = (),
    environ: Optional[Mapping[str, str]] = None,
) -> None:
    """Reject inherited assembler SSE-to-VEX flags that bypass compiler -mno-avx fencing."""
    env = os.environ if environ is None else environ
    flag_sources = [
        env.get("CC", ""),
        env.get("CXX", ""),
        env.get("CFLAGS", ""),
        env.get("CXXFLAGS", ""),
        env.get("CPPFLAGS", ""),
        env.get("OPT", ""),
        env.get("LDFLAGS", ""),
        env.get("LDSHARED", ""),
        env.get("LDCXXSHARED", ""),
    ]
    if environ is None:
        flag_sources.extend([
            str(sysconfig.get_config_var("CC") or ""),
            str(sysconfig.get_config_var("CXX") or ""),
            str(sysconfig.get_config_var("CFLAGS") or ""),
            str(sysconfig.get_config_var("LDSHARED") or ""),
            str(sysconfig.get_config_var("LDCXXSHARED") or ""),
        ])
    token_streams: List[List[str]] = []
    for raw in flag_sources:
        if not raw:
            continue
        try:
            token_streams.append(shlex.split(raw))
        except ValueError:
            token_streams.append(raw.split())
    for cmd in extra_cmds:
        if cmd:
            token_streams.append([str(tok) for tok in cmd])

    sse2_re = re.compile(r"^--?msse2avx(?:=.*)?$")
    for_asm_eq_re = re.compile(r"^--for-a[a-z]*=(.*)$")
    for_asm_re = re.compile(r"^--for-a(?:s(?:s(?:e(?:m(?:b(?:l(?:er?)?)?)?)?)?)?)?$")
    for toks in token_streams:
        expect_asm_arg = False
        for tok in toks:
            if expect_asm_arg:
                if sse2_re.match(tok):
                    raise RuntimeError(
                        f"Refusing assembler SSE-to-VEX option {tok!r} in x86-64 baseline build"
                    )
                expect_asm_arg = False
                continue
            if sse2_re.match(tok):
                raise RuntimeError(f"Refusing {tok!r} in x86-64 baseline extension build")
            if tok.startswith("-Wa,"):
                for sub in tok[4:].split(","):
                    if sse2_re.match(sub):
                        raise RuntimeError(
                            f"Refusing assembler SSE-to-VEX option {tok!r} in x86-64 baseline build"
                        )
            elif (m := for_asm_eq_re.match(tok)) is not None:
                if sse2_re.match(m.group(1)):
                    raise RuntimeError(
                        f"Refusing assembler SSE-to-VEX option {tok!r} in x86-64 baseline build"
                    )
            elif tok == "-Xassembler" or for_asm_re.match(tok):
                expect_asm_arg = True


def _reject_windows_avx_env(environ: Optional[Mapping[str, str]] = None) -> None:
    """Reject inherited MSVC CL/_CL_ /arch:AVX* overrides in baseline Windows x86-64 builds."""
    env = os.environ if environ is None else environ
    avx_re = re.compile(r"^[/\-]arch:avx", re.IGNORECASE)
    for var in ("CL", "_CL_"):
        raw = env.get(var, "")
        if not raw:
            continue
        for tok in raw.split():
            cleaned = tok.strip("\"'")
            if avx_re.match(cleaned):
                raise RuntimeError(
                    f"Refusing inherited {var} option {tok!r} in x86-64 baseline extension build"
                )


def _validate_macosx_deployment_target(raw: str) -> str:
    """Validate MACOSX_DEPLOYMENT_TARGET syntax and enforce minimum 11.0 for std::atomic::wait."""
    deploy_target = (raw or "").strip() or "11.0"
    parts = deploy_target.split(".")
    if not parts or any((not p) or (not p.isascii()) or (not p.isdigit()) for p in parts):
        raise RuntimeError(f"Invalid MACOSX_DEPLOYMENT_TARGET={raw!r}")
    ver_tuple = (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
    if ver_tuple < (11, 0):
        raise RuntimeError(
            f"MACOSX_DEPLOYMENT_TARGET={deploy_target!r} is below minimum required 11.0"
        )
    return deploy_target


_COMPILER_WRAPPERS = frozenset({"ccache", "sccache", "distcc", "icecc", "env"})


def _split_compiler_prefix(compiler_cmd: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Split a compiler/linker argv into (wrapper(s) + executable, remaining flags)."""
    toks = [str(t) for t in compiler_cmd]
    if not toks:
        return [], []
    head: List[str] = []
    idx = 0
    while idx < len(toks):
        tok = toks[idx]
        base = Path(tok).name.lower()
        head.append(tok)
        idx += 1
        if base == "env":
            while idx < len(toks):
                t = toks[idx]
                if t == "--":
                    head.append(t)
                    idx += 1
                    break
                if t in ("-u", "--unset", "-C", "--chdir", "-S", "--split-string") and idx + 1 < len(toks):
                    head.extend([t, toks[idx + 1]])
                    idx += 2
                elif (
                    t in ("-i", "-", "--ignore-environment")
                    or t.startswith("--unset=")
                    or t.startswith("--chdir=")
                    or (t.startswith("-u") and len(t) > 2)
                    or ("=" in t and not t.startswith("-"))
                ):
                    head.append(t)
                    idx += 1
                else:
                    break
            continue
        if base in _COMPILER_WRAPPERS:
            continue
        break
    return head, toks[idx:]


def _extract_compiler_probe_cmd(
    compiler_cmd: Sequence[str],
    *,
    strip_arch: bool = False,
) -> List[str]:
    """Preserve compiler wrapper(s), executable, and target-selection flags without raw CFLAGS."""
    head, tail = _split_compiler_prefix(compiler_cmd)
    if not head:
        return []
    out: List[str] = list(head)
    idx = 0
    while idx < len(tail):
        tok = tail[idx]
        if tok == "-arch" and idx + 1 < len(tail):
            if not strip_arch:
                out.extend([tok, tail[idx + 1]])
            idx += 2
        elif tok in ("-target", "--target", "-isysroot", "--sysroot", "-B") and idx + 1 < len(tail):
            out.extend([tok, tail[idx + 1]])
            idx += 2
        elif (
            tok.startswith("--target=")
            or tok.startswith("-target=")
            or tok.startswith("--sysroot=")
            or tok.startswith("-isysroot=")
            or (tok.startswith("-isysroot") and len(tok) > len("-isysroot"))
            or (tok.startswith("-B") and len(tok) > 2)
            or tok in ("-m64", "-m32")
        ):
            out.append(tok)
            idx += 1
        else:
            idx += 1
    return out


def _resolve_cxx_linker_so(
    orig_linker_so: Sequence[str],
    cxx_linker: Optional[Sequence[str]],
    environ: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Choose the C++ shared-library link command while honoring LDCXXSHARED/CXX/CC/CFLAGS."""
    env = os.environ if environ is None else environ
    ldcxxshared_env = env.get("LDCXXSHARED", "").strip()
    if ldcxxshared_env:
        if cxx_linker:
            return [str(t) for t in cxx_linker]
        return shlex.split(ldcxxshared_env)

    cxx_env = env.get("CXX", "").strip()
    if cxx_env:
        _, tail = _split_compiler_prefix(orig_linker_so)
        return [*shlex.split(cxx_env), *tail]

    cc_env = env.get("CC", "").strip()
    ldshared_env = env.get("LDSHARED", "").strip()
    cflags_env = env.get("CFLAGS", "").strip()
    if cxx_linker and not (cc_env or ldshared_env or cflags_env):
        return [str(t) for t in cxx_linker]

    _, tail = _split_compiler_prefix(orig_linker_so)
    if cxx_linker:
        cxx_head, _ = _split_compiler_prefix(cxx_linker)
    else:
        cxx_head = []
    if not cxx_head:
        cxx_head = [shutil.which("g++") or shutil.which("c++") or "c++"]
    return [*cxx_head, *tail]


def _probe_compiler_machine(compiler_cmd: Sequence[str]) -> str:
    probe_cmd = _extract_compiler_probe_cmd(compiler_cmd)
    if not probe_cmd:
        return ""
    try:
        out = subprocess.check_output(
            [*probe_cmd, "-dumpmachine"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        return _normalize_arch(out)
    except Exception:
        return ""


def _probe_supported_c_flags(
    compiler_cmd: Sequence[str],
    flags: Sequence[str],
    scratch_dir: Path,
    arch_prefix: Sequence[str] = (),
    required_flags: Sequence[str] = (),
    all_or_nothing: bool = False,
) -> List[str]:
    """Return subset of `flags` cleanly accepted by `compiler_cmd` under `-Werror`.

    Fail-closed: runs a control compile with no extra flags first and requires all
    `required_flags` to be accepted so baseline x86-64 fencing can never be silently stripped.
    """
    probe_cmd = _extract_compiler_probe_cmd(
        compiler_cmd,
        strip_arch=("-arch" in arch_prefix),
    )
    if not probe_cmd:
        raise RuntimeError("No C compiler command available for baseline ISA flag probe")
    src = scratch_dir / "_cheetah_flag_probe.c"
    obj = scratch_dir / "_cheetah_flag_probe.o"
    src.write_text("int cheetah_flag_probe(void) { return 0; }\n", encoding="utf-8")

    def _try_flags(flag_subset: Sequence[str]) -> bool:
        cmd = [*probe_cmd, "-std=c11", "-Werror", *arch_prefix, *flag_subset, "-c", str(src), "-o", str(obj)]
        try:
            res = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
            return res.returncode == 0
        except Exception:
            return False

    try:
        if not _try_flags(()):
            raise RuntimeError(
                f"Baseline C compiler control probe failed for {probe_cmd!r} (arch_prefix={arch_prefix!r})"
            )
        if not flags:
            return []
        # Fast path: single subprocess when compiler supports every flag (e.g. GCC 13+).
        if _try_flags(flags):
            supported = list(flags)
        elif all_or_nothing:
            supported = []
        else:
            supported = [flag for flag in flags if _try_flags([flag])]
        missing_req = [f for f in required_flags if f not in supported]
        if missing_req:
            raise RuntimeError(
                f"Compiler {probe_cmd!r} rejected mandatory baseline x86-64 flags: {missing_req}"
            )
        return supported
    finally:
        for p in (src, obj):
            try:
                p.unlink()
            except OSError:
                pass


def _darwin_export_link_args(build_temp: Path) -> List[str]:
    """Write a Mach-O export allowlist so only _PyInit__cheetah_rs is exported on macOS."""
    exp_list = build_temp / "cheetah_py_exports_darwin.txt"
    exp_list.write_text("_PyInit__cheetah_rs\n", encoding="utf-8")
    return [
        f"-Wl,-exported_symbols_list,{exp_list}",
        "-lc++",
        "-lpthread",
    ]


class CheetahBuildExt(build_ext):
    """Build libcheetah via CMake, then compile & link _cheetah_rs."""

    def _detect_target_arches(self) -> List[str]:
        if sys.platform == "darwin":
            archflags = os.environ.get("ARCHFLAGS", "")
            toks = archflags.split()
            archs: List[str] = []
            for i, tok in enumerate(toks):
                if tok == "-arch" and i + 1 < len(toks):
                    a = _normalize_arch(toks[i + 1])
                    if a not in archs:
                        archs.append(a)
            if archs:
                return archs
            plat = (getattr(self, "plat_name", "") or "").lower()
            if "universal2" in plat:
                return ["arm64", "x86_64"]
            if "arm64" in plat or "aarch64" in plat:
                return ["arm64"]
            if "x86_64" in plat or "intel" in plat:
                return ["x86_64"]
            return [_normalize_arch(platform.machine())]

        if os.name == "nt":
            plat = (getattr(self, "plat_name", "") or "").lower()
            if "arm64" in plat:
                return ["arm64"]
            if "amd64" in plat or "x86_64" in plat:
                return ["x86_64"]
            if plat == "win32":
                return ["x86"]
            return [_normalize_arch(platform.machine())]

        # Linux / POSIX: prefer configured cross-compiler target or explicit plat_name over host!
        compiler_so = list(getattr(self.compiler, "compiler_so", None) or [])
        cc_env = os.environ.get("CC", "")
        cc_cmd = compiler_so if compiler_so else (shlex.split(cc_env) if cc_env.strip() else [])
        cc_arch = _probe_compiler_machine(cc_cmd)
        if cc_arch:
            return [cc_arch]

        plat = getattr(self, "plat_name", "") or sysconfig.get_platform() or ""
        plat_arch = _normalize_arch(plat)
        if plat_arch in ("x86_64", "arm64", "x86"):
            return [plat_arch]
        return [_normalize_arch(platform.machine())]

    def build_extension(self, ext: Extension) -> None:
        _verify_version_parity()

        build_temp = Path(self.build_temp).resolve()
        cmake_build_dir = build_temp / "cmake_cheetah"
        cmake_build_dir.mkdir(parents=True, exist_ok=True)

        target_arches = self._detect_target_arches()
        host_arch = _normalize_arch(platform.machine())

        cfg = "Debug" if self.debug else "Release"
        cmake_args = [
            f"-DCMAKE_BUILD_TYPE={cfg}",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DCHEETAH_BUILD_CLI=OFF",
            "-DCHEETAH_BUILD_TESTS=OFF",
            "-DCHEETAH_BUILD_EXAMPLES=OFF",
            "-DCHEETAH_WARNINGS_AS_ERRORS=ON",
        ]

        # On macOS, honor ARCHFLAGS (universal2/arm64/x86_64) and require >= 11.0 for std::atomic::wait.
        if sys.platform == "darwin":
            deploy_target = _validate_macosx_deployment_target(
                os.environ.get("MACOSX_DEPLOYMENT_TARGET", "")
            )
            if not os.environ.get("MACOSX_DEPLOYMENT_TARGET", "").strip():
                os.environ["MACOSX_DEPLOYMENT_TARGET"] = deploy_target
            cmake_args.append(f"-DCMAKE_OSX_DEPLOYMENT_TARGET={deploy_target}")
            if target_arches:
                cmake_args.append(f"-DCMAKE_OSX_ARCHITECTURES={';'.join(target_arches)}")
        elif os.name == "nt":
            # Propagate explicit Windows target platform to Visual Studio CMake generators (BUG-12/15).
            win_arch_map = {"arm64": "ARM64", "x86_64": "x64", "x86": "Win32"}
            vs_plat = win_arch_map.get(target_arches[0]) if target_arches else None
            cmake_gen = os.environ.get("CMAKE_GENERATOR", "")
            is_vs_gen = (not cmake_gen) or ("visual studio" in cmake_gen.lower())
            if vs_plat and is_vs_gen and (target_arches[0] != host_arch):
                cmake_args.extend(["-A", vs_plat])
        else:
            # Propagate POSIX cross-compilation target processor if cross-building without toolchain file.
            if target_arches and target_arches[0] != host_arch and not os.environ.get("CMAKE_TOOLCHAIN_FILE"):
                cmake_proc = "aarch64" if target_arches[0] == "arm64" else target_arches[0]
                cmake_args.append(f"-DCMAKE_SYSTEM_NAME={platform.system()}")
                cmake_args.append(f"-DCMAKE_SYSTEM_PROCESSOR={cmake_proc}")

        if shutil.which("ninja") and os.name != "nt":
            cmake_args.extend(["-G", "Ninja"])

        subprocess.check_call(
            ["cmake", "-S", str(_resolve_csrc_root()), "-B", str(cmake_build_dir), *cmake_args]
        )

        jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or str(os.cpu_count() or 2)
        build_cmd = ["cmake", "--build", str(cmake_build_dir), "--target", "cheetah", "-j", jobs]
        if os.name == "nt":
            build_cmd.extend(["--config", cfg])
        subprocess.check_call(build_cmd)

        # Locate built static library.
        candidates = [
            cmake_build_dir / "libcheetah.a",
            cmake_build_dir / cfg / "cheetah.lib",
            cmake_build_dir / "cheetah.lib",
        ]
        lib_path = next((p for p in candidates if p.is_file()), None)
        if lib_path is None:
            raise RuntimeError(
                f"Could not find built static library libcheetah in {cmake_build_dir}"
            )

        # Configure extension compilation & link flags cleanly (fresh lists per build).
        ext.include_dirs = [str(_resolve_csrc_root() / "include")]
        ext.extra_objects = [str(lib_path)]
        ext.depends = [str(lib_path), str(_resolve_csrc_root() / "include" / "cheetah.h")]
        ext.extra_compile_args = []
        ext.extra_link_args = []
        ext.libraries = []

        if os.name == "nt":
            if "x86_64" in target_arches:
                _reject_windows_avx_env()
            ext.extra_compile_args.extend([
                "/O2",
                "/std:c11",
                "/W4",
                "/WX",
                "/external:anglebrackets",
                "/external:W0",
            ])
        else:
            ext.extra_compile_args.extend([
                "-std=c11",
                "-O3",
                "-fvisibility=hidden",
                "-Wall",
                "-Wextra",
                "-Werror",
            ])
            # Pin the C extension wrapper itself to strict baseline x86-64 SSE2 when targeting x86_64.
            if "x86_64" in target_arches:
                compiler_so = list(getattr(self.compiler, "compiler_so", None) or [])
                cc_env = os.environ.get("CC", "")
                probe_compiler_cmd = (
                    compiler_so
                    if compiler_so
                    else (shlex.split(cc_env) if cc_env.strip() else ["cc"])
                )
                extra_cmds = [
                    cmd
                    for cmd in (
                        compiler_so,
                        list(getattr(self.compiler, "linker_so", None) or []),
                        list(getattr(self.compiler, "linker_so_cxx", None) or []),
                    )
                    if cmd
                ]
                _reject_assembler_sse2avx(extra_cmds=extra_cmds)
                req_x86 = ("-march=x86-64", "-mno-avx")
                if sys.platform == "darwin" and len(target_arches) > 1:
                    # Universal2 macOS build: scope x86-64 baseline flags strictly to the x86_64 slice.
                    probed = _probe_supported_c_flags(
                        probe_compiler_cmd,
                        _X86_BASELINE_FLAGS,
                        build_temp,
                        arch_prefix=("-arch", "x86_64"),
                        required_flags=req_x86,
                    )
                    for flag in probed:
                        ext.extra_compile_args.extend(["-Xarch_x86_64", flag])
                else:
                    arch_prefix = ("-arch", "x86_64") if sys.platform == "darwin" else ()
                    probed = _probe_supported_c_flags(
                        probe_compiler_cmd,
                        _X86_BASELINE_FLAGS,
                        build_temp,
                        arch_prefix=arch_prefix,
                        required_flags=req_x86,
                    )
                    ext.extra_compile_args.extend(probed)
            if "arm64" in target_arches:
                # Pin the C extension wrapper on POSIX/Apple ARM64 to strict ARMv8.0-A baseline
                # (matching CMakeLists.txt so inherited -march=native or AppleClang -mcpu=apple-m1
                # cannot leak SVE/SHA3/LSE).
                compiler_so = list(getattr(self.compiler, "compiler_so", None) or [])
                cc_env = os.environ.get("CC", "")
                probe_compiler_cmd = (
                    compiler_so
                    if compiler_so
                    else (shlex.split(cc_env) if cc_env.strip() else ["cc"])
                )
                if sys.platform == "darwin":
                    probed_arm = _probe_supported_c_flags(
                        probe_compiler_cmd,
                        (
                            "-march=armv8-a+simd+nosve+nocrypto+nosha3",
                            "-mcpu=generic+nosve+nocrypto+nosha3",
                        ),
                        build_temp,
                        arch_prefix=("-arch", "arm64"),
                        all_or_nothing=True,
                    )
                    if not probed_arm:
                        probed_arm = _probe_supported_c_flags(
                            probe_compiler_cmd,
                            ("-mcpu=generic+nosve+nocrypto+nosha3",),
                            build_temp,
                            arch_prefix=("-arch", "arm64"),
                        )
                    if not probed_arm:
                        probed_arm = _probe_supported_c_flags(
                            probe_compiler_cmd,
                            ("-mcpu=generic",),
                            build_temp,
                            arch_prefix=("-arch", "arm64"),
                        )
                    if len(target_arches) > 1:
                        for flag in probed_arm:
                            ext.extra_compile_args.extend(["-Xarch_arm64", flag])
                    else:
                        ext.extra_compile_args.extend(probed_arm)
                else:
                    probed_arm = _probe_supported_c_flags(
                        probe_compiler_cmd,
                        ("-march=armv8-a+simd+nosve+nocrypto+nosha3", "-mtune=generic"),
                        build_temp,
                    )
                    if not any(f.startswith("-march=") for f in probed_arm):
                        probed_arm = [
                            *_probe_supported_c_flags(probe_compiler_cmd, ("-march=armv8-a",), build_temp),
                            *probed_arm,
                        ]
                    ext.extra_compile_args.extend(probed_arm)

            if sys.platform == "darwin":
                ext.extra_link_args.extend(_darwin_export_link_args(build_temp))
            else:
                # Hide all statically linked libcheetah / libstdc++ symbols so only
                # PyInit__cheetah_rs is exported from the shared object.
                ver_script = build_temp / "cheetah_py_exports.map"
                ver_script.write_text(
                    "{\n  global:\n    PyInit__cheetah_rs;\n  local:\n    *;\n};\n",
                    encoding="utf-8",
                )
                ext.extra_link_args.extend([
                    f"-Wl,--version-script={ver_script}",
                    "-Wl,--exclude-libs,ALL",
                ])
                if os.environ.get("CHEETAH_PYTHON_STATIC_STDCPP", "0") == "1":
                    ext.extra_link_args.extend([
                        "-static-libstdc++",
                        "-static-libgcc",
                        "-lpthread",
                        "-lm",
                    ])
                else:
                    ext.libraries.extend(["stdc++", "pthread", "m"])

        # Compile _cheetah_rs.c as pure C11, but link with the C++ driver on Linux
        # so -static-libstdc++ reliably links libstdc++.a (+ libstdc++_nonshared.a on manylinux).
        orig_linker_so = getattr(self.compiler, "linker_so", None)
        use_cxx_linker = (
            os.name != "nt"
            and sys.platform != "darwin"
            and orig_linker_so is not None
            and os.environ.get("CHEETAH_PYTHON_STATIC_STDCPP", "0") == "1"
        )
        if use_cxx_linker:
            cxx_linker = getattr(self.compiler, "linker_so_cxx", None)
            self.compiler.linker_so = _resolve_cxx_linker_so(orig_linker_so, cxx_linker)
        try:
            super().build_extension(ext)
        finally:
            if use_cxx_linker and orig_linker_so is not None:
                self.compiler.linker_so = orig_linker_so


def _stage_csrc_for_sdist(repo_root: Path, stage_dir: Path) -> None:
    """Copy C/C++ build inputs into bindings/python/_csrc so sdists build self-contained."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns("*.o", "*.a", "*.so", "*.dylib", "*.dll", "*.pyc", "__pycache__")

    for fname in ("CMakeLists.txt", "License.md", "README.md"):
        src = repo_root / fname
        if src.is_file():
            shutil.copy2(src, stage_dir / fname)
    for dname in ("cmake", "include", "src"):
        src_dir = repo_root / dname
        if src_dir.is_dir():
            shutil.copytree(src_dir, stage_dir / dname, ignore=ignore)
    wv = repo_root / "tests" / "wire_vectors.json"
    if wv.is_file():
        (stage_dir / "tests").mkdir(parents=True, exist_ok=True)
        shutil.copy2(wv, stage_dir / "tests" / "wire_vectors.json")


class CheetahSdist(_sdist):
    """Stage C/C++ library sources into `_csrc/` during sdist generation, then clean up."""

    def run(self) -> None:
        _verify_version_parity()
        stage_dir = PKG_DIR / "_csrc"
        created_stage = False
        if not (stage_dir / "CMakeLists.txt").is_file():
            csrc_root = _resolve_csrc_root()
            if csrc_root != stage_dir:
                _stage_csrc_for_sdist(csrc_root, stage_dir)
                created_stage = True
        try:
            super().run()
        finally:
            if created_stage and stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)


ext_modules = [
    Extension(
        name="cheetah_rs._cheetah_rs",
        sources=["cheetah_rs/_cheetah_rs.c"],
        language="c",
    )
]

if __name__ == "__main__":
    setup(
        ext_modules=ext_modules,
        cmdclass={"build_ext": CheetahBuildExt, "sdist": CheetahSdist},
    )
