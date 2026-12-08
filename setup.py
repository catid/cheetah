"""Build script for the cheetah-rs PyPI package.

Builds the static C/C++ library ``libcheetah`` through the repository's CMake
configuration (preserving per-file SIMD ISA isolation so the wheel never leaks
AVX/AVX2/AVX-512 instructions into baseline code), then compiles the pure-C11
CPython extension ``cheetah_rs._cheetah_rs`` against ``libcheetah``.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


ROOT_DIR = Path(__file__).resolve().parent


def _is_x86_64() -> bool:
    m = platform.machine().lower()
    return m in ("x86_64", "amd64")


class CheetahBuildExt(build_ext):
    """Build libcheetah via CMake, then compile & link _cheetah_rs."""

    def build_extension(self, ext: Extension) -> None:
        build_temp = Path(self.build_temp).resolve()
        cmake_build_dir = build_temp / "cmake_cheetah"
        cmake_build_dir.mkdir(parents=True, exist_ok=True)

        cfg = "Debug" if self.debug else "Release"
        cmake_args = [
            f"-DCMAKE_BUILD_TYPE={cfg}",
            "-DCHEETAH_BUILD_SHARED=OFF",
            "-DCHEETAH_BUILD_CLI=OFF",
            "-DCHEETAH_BUILD_TESTS=OFF",
            "-DCHEETAH_BUILD_EXAMPLES=OFF",
            "-DCHEETAH_WARNINGS_AS_ERRORS=ON",
        ]

        # On macOS, honor ARCHFLAGS if set (e.g. cibuildwheel universal2 / arm64).
        if sys.platform == "darwin":
            archflags = os.environ.get("ARCHFLAGS", "")
            archs = []
            toks = archflags.split()
            for i, tok in enumerate(toks):
                if tok == "-arch" and i + 1 < len(toks):
                    archs.append(toks[i + 1])
            if archs:
                cmake_args.append(f"-DCMAKE_OSX_ARCHITECTURES={';'.join(archs)}")

        if shutil.which("ninja") and os.name != "nt":
            cmake_args.extend(["-G", "Ninja"])

        subprocess.check_call(
            ["cmake", "-S", str(ROOT_DIR), "-B", str(cmake_build_dir), *cmake_args]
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
        ext.include_dirs = [str(ROOT_DIR / "include")]
        ext.extra_objects = [str(lib_path)]
        ext.extra_compile_args = []
        ext.extra_link_args = []
        ext.libraries = []

        if os.name == "nt":
            ext.extra_compile_args.extend(["/O2", "/W4", "/WX"])
        else:
            ext.extra_compile_args.extend([
                "-std=c11",
                "-O3",
                "-fvisibility=hidden",
                "-Wall",
                "-Wextra",
                "-Werror",
            ])
            # Pin the C extension wrapper itself to strict baseline x86-64 SSE2.
            if _is_x86_64() and sys.platform != "darwin":
                ext.extra_compile_args.extend([
                    "-march=x86-64",
                    "-mtune=generic",
                    "-mno-sse3",
                    "-mno-ssse3",
                    "-mno-sse4.1",
                    "-mno-sse4.2",
                    "-mno-avx",
                    "-mno-avx2",
                    "-mno-avx512f",
                    "-mno-avx512vl",
                    "-mno-avx512bw",
                    "-mno-avx512dq",
                    "-mno-avx512cd",
                    "-mno-gfni",
                ])

            if sys.platform == "darwin":
                ext.extra_link_args.extend(["-lc++", "-lpthread"])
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

        # Avoid leaking -Wstrict-prototypes or C++-only flags from sysconfig if any.
        super().build_extension(ext)


ext_modules = [
    Extension(
        name="cheetah_rs._cheetah_rs",
        sources=["python/cheetah_rs/_cheetah_rs.c"],
        language="c",
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": CheetahBuildExt},
)
