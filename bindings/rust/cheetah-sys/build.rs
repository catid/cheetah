use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// B0: Common baseline TUs (9 files, strict baseline ISA, no exceptions/RTTI/LTO).
const GROUP_B0: &[&str] = &[
    "src/cheetah_cpu.cpp",
    "src/cheetah.cpp",
    "src/cheetah_scrub.cpp",
    "src/internal/core/topology.cpp",
    "src/internal/regime2b/regime2b_tower_lch32.cpp",
    "src/internal/portable/portable_codecs.cpp",
    "src/internal/portable/kernels_scalar.cpp",
    "src/internal/shard_ec/shard_ec.cpp",
    "src/internal/shard_ec/parity_update.cpp",
    "src/internal/shard_ec/parity_update_cantor_gf16.cpp",
];

/// B1: x86-64 baseline orchestration TUs (3 files, strict SSE2 baseline, no exceptions/RTTI/LTO).
const GROUP_B1_X86: &[&str] = &[
    "src/internal/regime0/regime0_direct.cpp",
    "src/internal/regime1/regime1_gf256_lch.cpp",
    "src/internal/regime2b/regime2b_tower_lch.cpp",
];

/// B2: x86-64 AVX-512 orchestration wrapper TUs (3 files, strict SSE2 baseline despite filename!).
const GROUP_B2_X86: &[&str] = &[
    "src/internal/regime0/regime0_direct_avx512.cpp",
    "src/internal/regime1/regime1_gf256_lch_avx512.cpp",
    "src/internal/regime2b/regime2b_tower_lch_avx512.cpp",
];

/// S: Pure SSSE3 leaf TU (1 file, -fno-exceptions).
const GROUP_S_SSSE3: &[&str] = &[
    "src/internal/portable/kernels_ssse3.cpp",
];

/// AE: Pure SSE2 + AES-NI scrub witness leaf TU (1 file, -fno-exceptions).
const GROUP_AE_AESNI: &[&str] = &[
    "src/internal/scrub/scrub_kernels_aesni.cpp",
];

/// A: Pure AVX2 leaf TU (1 file, no GFNI/BMI/POPCNT/FMA/F16C/AVX-512, -fno-exceptions).
const GROUP_A_AVX2: &[&str] = &[
    "src/internal/portable/kernels_avx2.cpp",
];

/// G: VEX AVX2 + GFNI leaf TUs (5 files, zero EVEX/AVX-512, -fno-exceptions).
const GROUP_G_AVX2_GFNI: &[&str] = &[
    "src/internal/regime0/regime0_kernels_gfni.cpp",
    "src/internal/regime1/regime1_kernels_gfni.cpp",
    "src/internal/regime2b/regime2b_kernels_gfni.cpp",
    "src/internal/regime2b/regime2b32_kernels_gfni.cpp",
    "src/internal/shard_ec/shard_ec_kernels_gfni.cpp",
];

/// Z: Plain AVX-512F/BW/VL portable leaf TU (1 file, no GFNI, -fno-exceptions).
const GROUP_Z_AVX512: &[&str] = &[
    "src/internal/portable/kernels_avx512.cpp",
];

/// ZV: AVX-512F/BW/VL + VAES scrub witness leaf TU (1 file, no GFNI, -fno-exceptions).
const GROUP_ZV_AVX512_VAES: &[&str] = &[
    "src/internal/scrub/scrub_kernels_vaes.cpp",
];

/// ZG: AVX-512F/BW/VL + GFNI leaf TUs (5 files, -fno-exceptions).
const GROUP_ZG_AVX512_GFNI: &[&str] = &[
    "src/internal/regime0/regime0_kernels_avx512_gfni.cpp",
    "src/internal/regime1/regime1_kernels_avx512_gfni.cpp",
    "src/internal/regime2b/regime2b_kernels_avx512_gfni.cpp",
    "src/internal/regime2b/regime2b32_kernels_avx512_gfni.cpp",
    "src/internal/shard_ec/shard_ec_kernels_avx512_gfni.cpp",
];

/// Pre-Clang-20 split of GROUP_ZG_AVX512_GFNI matching CMakeLists.txt:632-648:
/// Regime 0/1 compile with standard AVX-512 GFNI flags; Regime 2b/2b32/Shard-EC add -fno-unroll-loops.
const GROUP_ZG_AVX512_GFNI_CORE: &[&str] = &[
    "src/internal/regime0/regime0_kernels_avx512_gfni.cpp",
    "src/internal/regime1/regime1_kernels_avx512_gfni.cpp",
];
const GROUP_ZG_AVX512_GFNI_NO_UNROLL: &[&str] = &[
    "src/internal/regime2b/regime2b_kernels_avx512_gfni.cpp",
    "src/internal/regime2b/regime2b32_kernels_avx512_gfni.cpp",
    "src/internal/shard_ec/shard_ec_kernels_avx512_gfni.cpp",
];

/// N: ARMv8.0-A / ARM32 NEON leaf TU (1 file, -fno-exceptions).
const GROUP_N_NEON: &[&str] = &[
    "src/internal/portable/kernels_neon.cpp",
];

/// NP: ARMv8 Crypto PMULL64 leaf TU (1 file, -fno-exceptions).
const GROUP_NP_NEON_PMULL: &[&str] = &[
    "src/internal/portable/kernels_neon_pmull.cpp",
];

/// NA: ARMv8 FEAT_AES scrub witness leaf TU (1 file, -fno-exceptions).
const GROUP_NA_NEON_AES: &[&str] = &[
    "src/internal/scrub/scrub_kernels_arm64_aes.cpp",
];

/// NS: ARMv8.2-A FEAT_SHA3 (EOR3) NEON leaf TU (1 file, -fno-exceptions).
const GROUP_NS_NEON_SHA3: &[&str] = &[
    "src/internal/portable/kernels_neon_sha3.cpp",
];

/// SV: ARM64 SVE2 + FEAT_SHA3 leaf TU (1 file, -fno-exceptions).
const GROUP_SV_SVE2: &[&str] = &[
    "src/internal/portable/kernels_sve2.cpp",
];

/// W: WebAssembly SIMD128 leaf TU (1 file, -msimd128 -mno-relaxed-simd -fno-exceptions).
const GROUP_W_WASM_SIMD128: &[&str] = &[
    "src/internal/portable/kernels_wasm_simd128.cpp",
];

const X86_BASELINE_COMMON: &[&str] = &[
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
];

const X86_SIMD_EXTRA_NEG: &[&str] = &[
    "-mno-sse4a",
    "-mno-pclmul",
    "-mno-vpclmulqdq",
    "-mno-aes",
    "-mno-vaes",
    "-mno-sha",
    "-mno-adx",
    "-mno-rdrnd",
    "-mno-rdseed",
    "-mno-movbe",
    "-mno-cx16",
    "-mno-lzcnt",
];

const X86_SSSE3_FLAGS: &[&str] = &[
    "-march=x86-64",
    "-mssse3",
    "-mno-sse4.1",
    "-mno-sse4.2",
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
    "-mno-bmi",
    "-mno-bmi2",
    "-mno-popcnt",
    "-mno-fma",
    "-mno-f16c",
];

const X86_AVX2_ONLY_FLAGS: &[&str] = &[
    "-march=x86-64",
    "-mavx2",
    "-mno-gfni",
    "-mno-bmi",
    "-mno-bmi2",
    "-mno-popcnt",
    "-mno-avx512f",
    "-mno-avx512vl",
    "-mno-avx512bw",
    "-mno-avx512dq",
    "-mno-avx512cd",
    "-mno-avx512vbmi",
    "-mno-avx512vbmi2",
    "-mno-fma",
    "-mno-f16c",
];

const X86_AVX2_GFNI_FLAGS: &[&str] = &[
    "-march=x86-64",
    "-mavx2",
    "-mgfni",
    "-mbmi",
    "-mbmi2",
    "-mpopcnt",
    "-mno-avx512f",
    "-mno-avx512vl",
    "-mno-avx512bw",
    "-mno-avx512dq",
    "-mno-avx512cd",
    "-mno-avx512vbmi",
    "-mno-avx512vbmi2",
    "-mno-fma",
    "-mno-f16c",
];

// Keep -mno-fma and -mno-f16c OFF AVX-512 leaf TUs so Clang 20 retains __AVX512F__.
const X86_AVX512_PORTABLE_FLAGS: &[&str] = &[
    "-march=x86-64",
    "-mavx2",
    "-mavx512f",
    "-mavx512bw",
    "-mavx512vl",
    "-mno-gfni",
    "-mno-bmi",
    "-mno-bmi2",
    "-mno-popcnt",
    "-mno-avx512dq",
    "-mno-avx512cd",
    "-mno-avx512vbmi",
    "-mno-avx512vbmi2",
];

const X86_AVX512_GFNI_FLAGS: &[&str] = &[
    "-march=x86-64",
    "-mavx2",
    "-mavx512f",
    "-mavx512bw",
    "-mavx512vl",
    "-mgfni",
    "-mbmi",
    "-mbmi2",
    "-mpopcnt",
    "-mno-avx512dq",
    "-mno-avx512cd",
    "-mno-avx512vbmi",
    "-mno-avx512vbmi2",
];

const X86_AESNI_ONLY_FLAGS: &[&str] = &[
    "-march=x86-64",
    "-msse2",
    "-maes",
    "-mno-sse3",
    "-mno-ssse3",
    "-mno-sse4.1",
    "-mno-sse4.2",
    "-mno-sse4a",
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
    "-mno-pclmul",
    "-mno-vpclmulqdq",
    "-mno-vaes",
    "-mno-sha",
    "-mno-bmi",
    "-mno-bmi2",
    "-mno-popcnt",
    "-mno-lzcnt",
    "-mno-fma",
    "-mno-f16c",
    "-mno-adx",
    "-mno-movbe",
    "-mno-cx16",
    "-mno-sahf",
];

const X86_AVX512_VAES_FLAGS: &[&str] = &[
    "-march=x86-64",
    "-mavx2",
    "-mavx512f",
    "-mavx512bw",
    "-mavx512vl",
    "-mvaes",
    "-maes",
    "-mno-gfni",
    "-mno-pclmul",
    "-mno-vpclmulqdq",
    "-mno-sha",
    "-mno-bmi",
    "-mno-bmi2",
    "-mno-popcnt",
    "-mno-lzcnt",
    "-mno-avx512dq",
    "-mno-avx512cd",
    "-mno-avx512vbmi",
    "-mno-avx512vbmi2",
    "-mno-adx",
    "-mno-movbe",
    "-mno-cx16",
    "-mno-sahf",
];

fn locate_source_root(manifest_dir: &Path) -> PathBuf {
    try_locate_source_root(manifest_dir).unwrap_or_else(|| {
        let staged = manifest_dir.join("_csrc");
        panic!(
            "Could not locate include/cheetah.h under {} or repository root ../../../              (for standalone crates, run bindings/rust/stage_csrc.sh before `cargo package`              or enable feature `system-cheetah`)",
            staged.display()
        )
    })
}

fn emit_rerun_for_tree(dir: &Path) {
    if !dir.is_dir() {
        return;
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", dir.display(), e))
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            emit_rerun_for_tree(&path);
        } else if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
            if matches!(ext, "h" | "hpp" | "c" | "cpp") {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
}

include!("build_env_guard.rs");

fn check_unsafe_env_flags(target: &str) {
    println!("cargo:rerun-if-env-changed=CHEETAH_SYS_ALLOW_UNSAFE_ENV_FLAGS");
    if env::var_os("CHEETAH_SYS_ALLOW_UNSAFE_ENV_FLAGS").as_deref()
        == Some(std::ffi::OsStr::new("1"))
    {
        return;
    }
    let host = env::var("HOST").ok();
    for var in watched_env_vars(target, host.as_deref()) {
        println!("cargo:rerun-if-env-changed={var}");
    }
    if let Some((var, bad_tok)) =
        find_first_unsafe_env_flag_os(target, host.as_deref(), |k| env::var_os(k))
    {
        panic!(
            "cheetah-sys: {var} contains {bad_tok}, which violates Cheetah per-TU ISA \
             isolation (baseline TUs must remain strict SSE2 / ARMv8.0-A and LTO must \
             stay OFF). Remove {bad_tok} from {var} or set \
             CHEETAH_SYS_ALLOW_UNSAFE_ENV_FLAGS=1 to override at your own risk."
        );
    }
}

fn probe_pkg_config_cheetah() -> Option<String> {
    let pkg_cfg = env::var("PKG_CONFIG").unwrap_or_else(|_| "pkg-config".to_string());
    let out = std::process::Command::new(pkg_cfg)
        .args(["--libs-only-L", "--libs-only-l", "cheetah"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8(out.stdout).ok()
}

fn link_system_cheetah(manifest_dir: &Path) {
    println!("cargo:rerun-if-env-changed=CHEETAH_LIB_DIR");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    let env_lib_dir = env::var_os("CHEETAH_LIB_DIR");
    let pkg_out = if env_lib_dir.as_ref().is_none_or(|v| v.is_empty()) {
        probe_pkg_config_cheetah()
    } else {
        None
    };

    match resolve_system_cheetah_plan(manifest_dir, env_lib_dir.as_deref(), pkg_out.as_deref()) {
        SystemCheetahResolution::ExplicitDir(lib_dir) => {
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
            let has_shared = lib_dir.join("libcheetah.so").exists()
                || lib_dir.join("libcheetah.dylib").exists()
                || lib_dir.join("cheetah.dll").exists();
            let has_static =
                lib_dir.join("libcheetah.a").exists() || lib_dir.join("cheetah.lib").exists();

            if has_static && !has_shared {
                println!("cargo:rustc-link-lib=static=cheetah");
                let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
                if target_arch == "wasm32" || target_arch == "wasm64" {
                    // Freestanding WASM target links neither libstdc++ nor libpthread.
                } else if target_os == "macos" || target_os == "ios" {
                    println!("cargo:rustc-link-lib=c++");
                } else if target_os == "android" {
                    println!("cargo:rustc-link-lib=c++_shared");
                } else if target_env != "msvc" && target_os != "windows" {
                    println!("cargo:rustc-link-lib=stdc++");
                    println!("cargo:rustc-link-lib=pthread");
                }
            } else {
                println!("cargo:rustc-link-lib=cheetah");
                println!("cargo:lib_dir={}", lib_dir.display());
                if target_os == "linux" || target_os == "freebsd" || target_os == "macos" {
                    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
                }
            }
        }
        SystemCheetahResolution::PkgConfig { search_dirs, libs } => {
            for dir in &search_dirs {
                println!("cargo:rustc-link-search=native={}", dir.display());
                if target_os == "linux" || target_os == "freebsd" || target_os == "macos" {
                    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
                }
            }
            if let Some(first) = search_dirs.first() {
                println!("cargo:lib_dir={}", first.display());
            }
            for lib in &libs {
                println!("cargo:rustc-link-lib={lib}");
            }
        }
        SystemCheetahResolution::SystemDefault => {
            println!("cargo:rustc-link-lib=cheetah");
        }
    }
}

fn push_wrapped_x86_flag(build: &mut cc::Build, flag: &str, is_clang_cl: bool) {
    if is_clang_cl {
        build.flag(format!("/clang:{flag}"));
    } else {
        build.flag(flag);
    }
}

fn new_group_build(
    src_root: &Path,
    group_out_dir: &Path,
    isa_defines: &[(&str, &str)],
    is_msvc_cl: bool,
    is_clang_cl: bool,
) -> cc::Build {
    let mut b = cc::Build::new();
    b.cpp(true)
        .opt_level(3)
        .inherit_rustflags(false)
        .out_dir(group_out_dir)
        .include(src_root.join("include"))
        .include(src_root.join("src/internal"))
        .warnings(true);

    for &(k, v) in isa_defines {
        b.define(k, v);
    }

    for &(k, v) in common_cxx_group_defines(is_msvc_cl || is_clang_cl) {
        b.define(k, v);
    }
    for &f in common_cxx_group_flags(is_msvc_cl, is_clang_cl) {
        b.flag(f);
    }
    b
}

fn probe_cxx_flags(
    src_root: &Path,
    out_dir: &Path,
    flags: &[&str],
    is_clang_cl: bool,
) -> bool {
    let probe_dir = out_dir.join("cheetah_flag_probe");
    if fs::create_dir_all(&probe_dir).is_err() {
        return false;
    }
    let src_path = probe_dir.join("flag_probe.cpp");
    let obj_path = probe_dir.join("flag_probe.o");
    if fs::write(&src_path, "int cheetah_flag_probe_fn() { return 0; }\n").is_err() {
        return false;
    }
    let _ = fs::remove_file(&obj_path);
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .opt_level(3)
        .inherit_rustflags(false)
        .out_dir(&probe_dir)
        .include(src_root.join("include"));
    if is_clang_cl {
        build.flag("/std:c++20");
        build.flag("/WX");
    } else {
        build.flag("-std=c++20");
        build.flag("-Werror");
    }
    for &f in flags {
        if is_clang_cl {
            build.flag(format!("/clang:{f}"));
        } else {
            build.flag(f);
        }
    }
    let compiler = build.get_compiler();
    let mut cmd = compiler.to_command();
    cmd.arg("-c").arg(&src_path);
    if is_clang_cl {
        cmd.arg(format!("/Fo{}", obj_path.display()));
    } else {
        cmd.arg("-o").arg(&obj_path);
    }
    match cmd.output() {
        Ok(out) => out.status.success() && obj_path.is_file(),
        Err(_) => false,
    }
}

fn probe_arm64_aes_compile(
    src_root: &Path,
    out_dir: &Path,
    flags: &[&str],
    is_msvc_cl: bool,
    is_clang_cl: bool,
) -> bool {
    if !is_msvc_cl && !probe_cxx_flags(src_root, out_dir, flags, is_clang_cl) {
        return false;
    }
    let probe_dir = out_dir.join("cheetah_arm64_aes_probe");
    if fs::create_dir_all(&probe_dir).is_err() {
        return false;
    }
    let src_path = probe_dir.join("arm64_aes_probe.cpp");
    let obj_path = probe_dir.join(if is_msvc_cl || is_clang_cl {
        "arm64_aes_probe.obj"
    } else {
        "arm64_aes_probe.o"
    });
    let _ = fs::remove_file(&obj_path);
    let snippet = concat!(
        "#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_ARM64)\n",
        "# include <arm64_neon.h>\n",
        "#else\n",
        "# include <arm_neon.h>\n",
        "#endif\n",
        "int cheetah_arm64_aes_probe_fn() {\n",
        "    uint8x16_t z = vdupq_n_u8(0);\n",
        "    return static_cast<int>(vgetq_lane_u8(vaesmcq_u8(vaeseq_u8(z, z)), 0));\n",
        "}\n",
    );
    if fs::write(&src_path, snippet).is_err() {
        return false;
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .opt_level(3)
        .inherit_rustflags(false)
        .out_dir(&probe_dir)
        .include(src_root.join("include"));
    if is_msvc_cl || is_clang_cl {
        build.flag("/std:c++20");
    } else {
        build.flag("-std=c++20");
    }
    for &f in flags {
        if is_clang_cl {
            build.flag(format!("/clang:{f}"));
        } else {
            build.flag(f);
        }
    }
    let compiler = build.get_compiler();
    let mut cmd = compiler.to_command();
    cmd.arg("-c").arg(&src_path);
    if is_msvc_cl || is_clang_cl {
        cmd.arg(format!("/Fo{}", obj_path.display()));
    } else {
        cmd.arg("-o").arg(&obj_path);
    }
    match cmd.output() {
        Ok(out) => out.status.success() && obj_path.is_file(),
        Err(_) => false,
    }
}

fn probe_arm64_pmull_compile(
    src_root: &Path,
    out_dir: &Path,
    flags: &[&str],
    is_clang_cl: bool,
) -> bool {
    if !probe_cxx_flags(src_root, out_dir, flags, is_clang_cl) {
        return false;
    }
    let probe_dir = out_dir.join("cheetah_pmull_probe");
    if fs::create_dir_all(&probe_dir).is_err() {
        return false;
    }
    let src_path = probe_dir.join("pmull_probe.cpp");
    let obj_path = probe_dir.join("pmull_probe.o");
    let _ = fs::remove_file(&obj_path);
    let snippet = concat!(
        "#include <arm_neon.h>
",
        "int cheetah_pmull_probe_fn() {
",
        "    return static_cast<int>(vgetq_lane_u64(vreinterpretq_u64_p128(vmull_p64(1u, 2u)), 0));
",
        "}
",
    );
    if fs::write(&src_path, snippet).is_err() {
        return false;
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .opt_level(3)
        .inherit_rustflags(false)
        .out_dir(&probe_dir)
        .include(src_root.join("include"));
    if is_clang_cl {
        build.flag("/std:c++20");
    } else {
        build.flag("-std=c++20");
    }
    for &f in flags {
        if is_clang_cl {
            build.flag(format!("/clang:{f}"));
        } else {
            build.flag(f);
        }
    }
    let compiler = build.get_compiler();
    let mut cmd = compiler.to_command();
    cmd.arg("-c").arg(&src_path);
    if is_clang_cl {
        cmd.arg(format!("/Fo{}", obj_path.display()));
    } else {
        cmd.arg("-o").arg(&obj_path);
    }
    match cmd.output() {
        Ok(out) => out.status.success() && obj_path.is_file(),
        Err(_) => false,
    }
}

fn probe_wasm_cxx_snippet(
    src_root: &Path,
    out_dir: &Path,
    probe_name: &str,
    snippet: &str,
    extra_flags: &[String],
) -> bool {
    let probe_dir = out_dir.join(format!("cheetah_{probe_name}"));
    if fs::create_dir_all(&probe_dir).is_err() {
        return false;
    }
    let src_path = probe_dir.join(format!("{probe_name}.cpp"));
    let obj_path = probe_dir.join(format!("{probe_name}.o"));
    let _ = fs::remove_file(&obj_path);
    if fs::write(&src_path, snippet).is_err() {
        return false;
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .opt_level(3)
        .inherit_rustflags(false)
        .out_dir(&probe_dir)
        .include(src_root.join("include"))
        .flag("-std=c++20")
        .flag("-fno-exceptions")
        .flag("-fno-rtti");
    for f in extra_flags {
        build.flag(f);
    }
    let compiler = build.get_compiler();
    let mut cmd = compiler.to_command();
    cmd.arg("-c").arg(&src_path).arg("-o").arg(&obj_path);
    match cmd.output() {
        Ok(out) => out.status.success() && obj_path.is_file(),
        Err(_) => false,
    }
}

fn probe_arm64_sve2_compile(
    src_root: &Path,
    out_dir: &Path,
    flags: &[&str],
    is_clang_cl: bool,
) -> bool {
    if !probe_cxx_flags(src_root, out_dir, flags, is_clang_cl) {
        return false;
    }
    let probe_dir = out_dir.join("cheetah_sve2_probe");
    if fs::create_dir_all(&probe_dir).is_err() {
        return false;
    }
    let src_path = probe_dir.join("sve2_probe.cpp");
    let obj_path = probe_dir.join("sve2_probe.o");
    let snippet = concat!(
        "#include <arm_sve.h>\n",
        "#if defined(__ARM_FEATURE_SVE_BITS) && (__ARM_FEATURE_SVE_BITS != 0)\n",
        "# error \"SVE2 leaf requires scalable VLA SVE (__ARM_FEATURE_SVE_BITS == 0)\"\n",
        "#endif\n",
        "int cheetah_sve2_probe_fn() {\n",
        "    svuint8_t a = svdup_u8(1u), b = svdup_u8(2u), c = svdup_u8(4u);\n",
        "    svuint8_t r = sveor3_u8(a, b, c);\n",
        "    return static_cast<int>(svcntb()) + static_cast<int>(svlastb_u8(svptrue_b8(), r));\n",
        "}\n",
    );
    if fs::write(&src_path, snippet).is_err() {
        return false;
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .opt_level(3)
        .inherit_rustflags(false)
        .out_dir(&probe_dir)
        .include(src_root.join("include"));
    if is_clang_cl {
        build.flag("/std:c++20");
    } else {
        build.flag("-std=c++20");
    }
    for &f in flags {
        if is_clang_cl {
            build.flag(format!("/clang:{f}"));
        } else {
            build.flag(f);
        }
    }
    let compiler = build.get_compiler();
    let mut cmd = compiler.to_command();
    cmd.arg("-c").arg(&src_path);
    if is_clang_cl {
        cmd.arg(format!("/Fo{}", obj_path.display()));
    } else {
        cmd.arg("-o").arg(&obj_path);
    }
    match cmd.output() {
        Ok(out) => out.status.success() && obj_path.is_file(),
        Err(_) => false,
    }
}

fn probe_x86_pre_clang20(
    src_root: &Path,
    out_dir: &Path,
    is_clang_cl: bool,
    has_znver5: bool,
) -> bool {
    let probe_dir = out_dir.join("cheetah_pre_clang20_probe");
    if fs::create_dir_all(&probe_dir).is_err() {
        return false;
    }
    let src_path = probe_dir.join("pre_clang20_probe.cpp");
    let obj_path = probe_dir.join("pre_clang20_probe.o");
    let _ = fs::remove_file(&obj_path);
    let apple_cond = if has_znver5 {
        "(defined(__apple_build_version__) && (__clang_major__ <= 17))"
    } else {
        "defined(__apple_build_version__)"
    };
    let snippet = format!(
        "#if defined(__clang__) && ({apple_cond} || (!defined(__apple_build_version__) && (__clang_major__ < 20)))\n\
         int cheetah_pre_clang20_fn() {{ return 1; }}\n\
         #else\n\
         #error \"not pre-Clang-20\"\n\
         #endif\n"
    );
    if fs::write(&src_path, snippet).is_err() {
        return false;
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .opt_level(0)
        .inherit_rustflags(false)
        .out_dir(&probe_dir)
        .include(src_root.join("include"));
    if is_clang_cl {
        build.flag("/std:c++20");
    } else {
        build.flag("-std=c++20");
    }
    let compiler = build.get_compiler();
    let mut cmd = compiler.to_command();
    cmd.arg("-c").arg(&src_path);
    if is_clang_cl {
        cmd.arg(format!("/Fo{}", obj_path.display()));
    } else {
        cmd.arg("-o").arg(&obj_path);
    }
    match cmd.output() {
        Ok(out) => out.status.success() && obj_path.is_file(),
        Err(_) => false,
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build_env_guard.rs");

    if env::var_os("CARGO_FEATURE_SYSTEM_CHEETAH").is_some() {
        link_system_cheetah(&manifest_dir);
        return;
    }

    let target = env::var("TARGET").unwrap();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    check_unsafe_env_flags(&target);

    let src_root = locate_source_root(&manifest_dir);
    emit_rerun_for_tree(&src_root.join("include"));
    emit_rerun_for_tree(&src_root.join("src"));

    let probe_compiler = cc::Build::new().cpp(true).inherit_rustflags(false).get_compiler();
    let is_msvc = probe_compiler.is_like_msvc();
    let is_clang = probe_compiler.is_like_clang();
    let is_gnu = probe_compiler.is_like_gnu();
    let is_msvc_cl = is_msvc && !is_clang;
    let is_clang_cl = is_msvc && is_clang;

    // Probe optional ISA support matching CMakeLists.txt verbatim.
    let mut isa_defines: Vec<(&str, &str)> = Vec::new();
    let mut has_avx512_gfni = false;
    let mut has_avx512_portable = false;
    let mut has_x86_aesni = false;
    let mut has_x86_vaes = false;
    let mut has_prefer_vw512 = false;
    let mut is_x86_pre_clang20 = false;
    let mut tune_flag: Option<&str> = None;
    let mut arm64_base_flags: Vec<&str> = Vec::new();
    let mut arm64_pmull_flags: Vec<&str> = Vec::new();
    let mut arm64_aes_flags: Vec<&str> = Vec::new();
    let mut arm64_sha3_flags: Vec<&str> = Vec::new();
    let mut arm64_has_mtune_generic = false;
    let mut arm64_has_sve_scalable = false;
    let mut has_arm64_pmull = false;
    let mut has_arm64_aes = false;
    let mut has_arm64_sha3 = false;
    let mut has_arm64_sve2 = false;
    let mut arm32_has_neon = false;
    let mut wasm_extra_flags: Vec<String> = Vec::new();
    let mut has_wasm_simd128 = false;

    if target_arch == "x86_64" {
        isa_defines.push(("CHEETAH_HAS_X86_SIMD", "1"));
        if is_msvc_cl {
            // Native MSVC cl.exe: probe /arch:AVX512 support.
            let msvc_avx512 = cc::Build::new()
                .cpp(true)
                .inherit_rustflags(false)
                .is_flag_supported("/arch:AVX512")
                .unwrap_or(false);
            has_x86_aesni = src_root
                .join("src/internal/scrub/scrub_kernels_aesni.cpp")
                .is_file();
            if msvc_avx512 {
                has_avx512_gfni = true;
                has_avx512_portable = src_root
                    .join("src/internal/portable/kernels_avx512.cpp")
                    .is_file();
                has_x86_vaes = src_root
                    .join("src/internal/scrub/scrub_kernels_vaes.cpp")
                    .is_file();
            }
        } else {
            has_x86_aesni = src_root
                .join("src/internal/scrub/scrub_kernels_aesni.cpp")
                .is_file()
                && probe_cxx_flags(&src_root, &out_dir, &["-msse2", "-maes"], is_clang_cl);
            has_x86_vaes = src_root
                .join("src/internal/scrub/scrub_kernels_vaes.cpp")
                .is_file()
                && probe_cxx_flags(
                    &src_root,
                    &out_dir,
                    &["-mavx512f", "-mavx512bw", "-mavx512vl", "-mvaes", "-maes"],
                    is_clang_cl,
                );
            has_avx512_gfni = probe_cxx_flags(
                &src_root,
                &out_dir,
                &["-mavx512f", "-mavx512bw", "-mavx512vl", "-mgfni"],
                is_clang_cl,
            );
            has_avx512_portable = src_root
                .join("src/internal/portable/kernels_avx512.cpp")
                .is_file()
                && probe_cxx_flags(
                    &src_root,
                    &out_dir,
                    &["-mavx512f", "-mavx512bw", "-mavx512vl"],
                    is_clang_cl,
                );
            has_prefer_vw512 =
                probe_cxx_flags(&src_root, &out_dir, &["-mprefer-vector-width=512"], is_clang_cl);

            if !is_clang_cl {
                for cand in ["-mtune=znver5", "-mtune=znver4", "-mtune=znver3", "-mtune=generic"] {
                    if probe_cxx_flags(&src_root, &out_dir, &[cand], false) {
                        tune_flag = Some(cand);
                        break;
                    }
                }
            }
            if is_clang {
                is_x86_pre_clang20 = probe_x86_pre_clang20(
                    &src_root,
                    &out_dir,
                    is_clang_cl,
                    tune_flag == Some("-mtune=znver5"),
                );
            }
        }
        if has_avx512_gfni {
            isa_defines.push(("CHEETAH_HAS_AVX512_GFNI", "1"));
        }
        if has_avx512_portable {
            isa_defines.push(("CHEETAH_HAS_AVX512_PORTABLE", "1"));
        }
        if has_x86_aesni {
            isa_defines.push(("CHEETAH_HAS_X86_AESNI", "1"));
        }
        if has_x86_vaes {
            isa_defines.push(("CHEETAH_HAS_X86_VAES", "1"));
        }
    } else if target_arch == "aarch64" {
        isa_defines.push(("CHEETAH_HAS_NEON", "1"));
        isa_defines.push(("CHEETAH_BASELINE_ARMV80_ONLY", "1"));
        if !is_msvc_cl {
            let is_apple_os = matches!(
                target_os.as_str(),
                "macos" | "ios" | "tvos" | "watchos" | "visionos"
            );
            if is_apple_os {
                if is_clang
                    && probe_cxx_flags(
                        &src_root,
                        &out_dir,
                        &[
                            "-march=armv8-a+simd+nosve+nocrypto+nosha3",
                            "-mcpu=generic+nosve+nocrypto+nosha3",
                        ],
                        is_clang_cl,
                    )
                {
                    arm64_base_flags.push("-march=armv8-a+simd+nosve+nocrypto+nosha3");
                    arm64_base_flags.push("-mcpu=generic+nosve+nocrypto+nosha3");
                } else if probe_cxx_flags(
                    &src_root,
                    &out_dir,
                    &["-mcpu=generic+nosve+nocrypto+nosha3"],
                    is_clang_cl,
                ) {
                    arm64_base_flags.push("-mcpu=generic+nosve+nocrypto+nosha3");
                } else if probe_cxx_flags(&src_root, &out_dir, &["-mcpu=generic"], is_clang_cl) {
                    arm64_base_flags.push("-mcpu=generic");
                }
            } else {
                if probe_cxx_flags(
                    &src_root,
                    &out_dir,
                    &["-march=armv8-a+simd+nosve+nocrypto+nosha3"],
                    is_clang_cl,
                ) {
                    arm64_base_flags.push("-march=armv8-a+simd+nosve+nocrypto+nosha3");
                } else if probe_cxx_flags(&src_root, &out_dir, &["-march=armv8-a"], is_clang_cl) {
                    arm64_base_flags.push("-march=armv8-a");
                }
                if probe_cxx_flags(&src_root, &out_dir, &["-mtune=generic"], is_clang_cl) {
                    arm64_base_flags.push("-mtune=generic");
                    arm64_has_mtune_generic = true;
                }
            }
            if src_root
                .join("src/internal/portable/kernels_neon_pmull.cpp")
                .is_file()
            {
                if is_apple_os {
                    let apple_pair = [
                        "-march=armv8-a+simd+nosve+nosha3+nolse+crypto",
                        "-mcpu=generic+nosve+nosha3+nolse+crypto",
                    ];
                    let apple_mcpu = ["-mcpu=generic+nosve+nosha3+nolse+crypto"];
                    if is_clang
                        && probe_arm64_pmull_compile(&src_root, &out_dir, &apple_pair, is_clang_cl)
                    {
                        has_arm64_pmull = true;
                        arm64_pmull_flags.extend_from_slice(&apple_pair);
                    } else if probe_arm64_pmull_compile(
                        &src_root,
                        &out_dir,
                        &apple_mcpu,
                        is_clang_cl,
                    ) {
                        has_arm64_pmull = true;
                        arm64_pmull_flags.extend_from_slice(&apple_mcpu);
                    }
                } else if probe_arm64_pmull_compile(
                    &src_root,
                    &out_dir,
                    &["-march=armv8-a+simd+crypto+nosve+nosha3"],
                    is_clang_cl,
                ) {
                    has_arm64_pmull = true;
                    arm64_pmull_flags.push("-march=armv8-a+simd+crypto+nosve+nosha3");
                    if arm64_has_mtune_generic {
                        arm64_pmull_flags.push("-mtune=generic");
                    }
                }
                if has_arm64_pmull {
                    isa_defines.push(("CHEETAH_HAS_ARM64_PMULL", "1"));
                    isa_defines.push(("CHEETAH_HAS_NEON_PMULL", "1"));
                }
            }
            if src_root
                .join("src/internal/scrub/scrub_kernels_arm64_aes.cpp")
                .is_file()
            {
                if is_apple_os {
                    let apple_aes_pair = [
                        "-march=armv8-a+simd+nosve+nosha3+nolse+aes",
                        "-mcpu=generic+nosve+nosha3+nolse+aes",
                    ];
                    let apple_crypto_mcpu = ["-mcpu=generic+nosve+nosha3+nolse+crypto"];
                    if is_clang
                        && probe_arm64_aes_compile(
                            &src_root,
                            &out_dir,
                            &apple_aes_pair,
                            false,
                            is_clang_cl,
                        )
                    {
                        has_arm64_aes = true;
                        arm64_aes_flags.extend_from_slice(&apple_aes_pair);
                    } else if probe_arm64_aes_compile(
                        &src_root,
                        &out_dir,
                        &apple_crypto_mcpu,
                        false,
                        is_clang_cl,
                    ) {
                        has_arm64_aes = true;
                        arm64_aes_flags.extend_from_slice(&apple_crypto_mcpu);
                    }
                } else {
                    let aes_only = ["-march=armv8-a+simd+aes+nosve+nosha3"];
                    let crypto_aes = ["-march=armv8-a+simd+crypto+nosve+nosha3"];
                    if probe_arm64_aes_compile(&src_root, &out_dir, &aes_only, false, is_clang_cl) {
                        has_arm64_aes = true;
                        arm64_aes_flags.extend_from_slice(&aes_only);
                    } else if probe_arm64_aes_compile(
                        &src_root,
                        &out_dir,
                        &crypto_aes,
                        false,
                        is_clang_cl,
                    ) {
                        has_arm64_aes = true;
                        arm64_aes_flags.extend_from_slice(&crypto_aes);
                    }
                    if has_arm64_aes && arm64_has_mtune_generic {
                        arm64_aes_flags.push("-mtune=generic");
                    }
                }
                if has_arm64_aes {
                    isa_defines.push(("CHEETAH_HAS_ARM64_AES", "1"));
                }
            }
            if src_root
                .join("src/internal/portable/kernels_neon_sha3.cpp")
                .is_file()
            {
                if is_apple_os {
                    if is_clang
                        && probe_cxx_flags(
                            &src_root,
                            &out_dir,
                            &[
                                "-march=armv8-a+simd+nosve+nocrypto+sha3",
                                "-mcpu=generic+nosve+nocrypto+sha3",
                            ],
                            is_clang_cl,
                        )
                    {
                        has_arm64_sha3 = true;
                        arm64_sha3_flags.push("-march=armv8-a+simd+nosve+nocrypto+sha3");
                        arm64_sha3_flags.push("-mcpu=generic+nosve+nocrypto+sha3");
                    } else if probe_cxx_flags(
                        &src_root,
                        &out_dir,
                        &["-mcpu=generic+nosve+nocrypto+sha3"],
                        is_clang_cl,
                    ) {
                        has_arm64_sha3 = true;
                        arm64_sha3_flags.push("-mcpu=generic+nosve+nocrypto+sha3");
                    }
                } else if probe_cxx_flags(
                    &src_root,
                    &out_dir,
                    &["-march=armv8-a+simd+sha3+nosve"],
                    is_clang_cl,
                ) {
                    has_arm64_sha3 = true;
                    arm64_sha3_flags.push("-march=armv8-a+simd+sha3+nosve");
                    if arm64_has_mtune_generic {
                        arm64_sha3_flags.push("-mtune=generic");
                    }
                }
                if has_arm64_sha3 {
                    isa_defines.push(("CHEETAH_HAS_ARM64_SHA3", "1"));
                    isa_defines.push(("CHEETAH_HAS_NEON_SHA3", "1"));
                }
            }
            if src_root
                .join("src/internal/portable/kernels_sve2.cpp")
                .is_file()
            {
                let has_scalable = probe_cxx_flags(
                    &src_root,
                    &out_dir,
                    &["-march=armv8-a+sve2+sha3", "-msve-vector-bits=scalable"],
                    is_clang_cl,
                );
                let probe_flags: &[&str] = if has_scalable {
                    &["-march=armv8-a+sve2+sha3", "-msve-vector-bits=scalable"]
                } else {
                    &["-march=armv8-a+sve2+sha3"]
                };
                if probe_arm64_sve2_compile(&src_root, &out_dir, probe_flags, is_clang_cl) {
                    has_arm64_sve2 = true;
                    arm64_has_sve_scalable = has_scalable;
                    isa_defines.push(("CHEETAH_HAS_ARM64_SVE2", "1"));
                }
            }
        } else if src_root
            .join("src/internal/scrub/scrub_kernels_arm64_aes.cpp")
            .is_file()
            && probe_arm64_aes_compile(&src_root, &out_dir, &[], true, false)
        {
            has_arm64_aes = true;
            isa_defines.push(("CHEETAH_HAS_ARM64_AES", "1"));
        }
    } else if target_arch == "arm"
        && !is_msvc_cl
        && probe_cxx_flags(&src_root, &out_dir, &["-mfpu=neon"], is_clang_cl)
    {
        isa_defines.push(("CHEETAH_HAS_NEON", "1"));
        arm32_has_neon = true;
    } else if target_arch == "wasm32" || target_arch == "wasm64" {
        println!("cargo:rerun-if-env-changed=CHEETAH_ENABLE_WASM_SIMD128");
        println!("cargo:rerun-if-env-changed=WASI_SYSROOT");
        println!("cargo:rerun-if-env-changed=WASI_SDK_PATH");
        println!("cargo:rerun-if-env-changed=WASM_CLANG_RESOURCE_DIR");

        if let Ok(res_dir) = env::var("WASM_CLANG_RESOURCE_DIR") {
            if !res_dir.is_empty() && Path::new(&res_dir).exists() {
                wasm_extra_flags.push(format!("-resource-dir={res_dir}"));
            }
        }
        let std_snippet = "#include <cstdint>
#include <cstring>
int w_std_fn() { return 0; }
";
        if !probe_wasm_cxx_snippet(&src_root, &out_dir, "wasm_std_probe", std_snippet, &wasm_extra_flags) {
            let mut cands: Vec<PathBuf> = Vec::new();
            if let Ok(s) = env::var("WASI_SYSROOT") {
                if !s.is_empty() {
                    cands.push(PathBuf::from(s));
                }
            }
            if let Ok(sdk) = env::var("WASI_SDK_PATH") {
                if !sdk.is_empty() {
                    cands.push(PathBuf::from(sdk).join("share/wasi-sysroot"));
                }
            }
            cands.push(PathBuf::from("/opt/wasi-sdk/share/wasi-sysroot"));
            cands.push(PathBuf::from("/usr/share/wasi-sysroot"));
            for cand in cands {
                if cand.is_dir() {
                    let mut try_flags = wasm_extra_flags.clone();
                    if target == "wasm32-unknown-unknown" {
                        try_flags.push("--target=wasm32-wasi".to_string());
                    }
                    try_flags.push(format!("--sysroot={}", cand.display()));
                    if probe_wasm_cxx_snippet(&src_root, &out_dir, "wasm_sysroot_probe", std_snippet, &try_flags) {
                        wasm_extra_flags = try_flags;
                        break;
                    }
                }
            }
        }

        let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        let rust_has_simd128 = target_features.split(',').any(|f| f.trim() == "simd128");
        let env_force_simd128 = env::var("CHEETAH_ENABLE_WASM_SIMD128")
            .ok()
            .map(|v| cc_env_bool_is_true(&v));
        let want_simd128 = env_force_simd128.unwrap_or(rust_has_simd128);
        if want_simd128
            && src_root
                .join("src/internal/portable/kernels_wasm_simd128.cpp")
                .is_file()
        {
            let mut simd_probe_flags = wasm_extra_flags.clone();
            simd_probe_flags.push("-msimd128".to_string());
            simd_probe_flags.push("-mno-relaxed-simd".to_string());
            let simd_snippet = concat!(
                "#include <wasm_simd128.h>
",
                "int w_simd_fn() {
",
                "    v128_t z = wasm_i8x16_splat(1);
",
                "    return wasm_i8x16_extract_lane(z, 0);
",
                "}
",
            );
            if probe_wasm_cxx_snippet(
                &src_root,
                &out_dir,
                "wasm_simd128_probe",
                simd_snippet,
                &simd_probe_flags,
            ) {
                has_wasm_simd128 = true;
                isa_defines.push(("CHEETAH_HAS_WASM_SIMD128", "1"));
            }
        }
    }

    let obj_root = out_dir.join("cheetah_obj");
    let mut all_objects: Vec<PathBuf> = Vec::new();
    let mut object_map_lines: Vec<String> = Vec::new();

    let mut compile_group = |group_name: &str,
                             tier: &str,
                             rel_sources: &[&str],
                             configure: &dyn Fn(&mut cc::Build)| {
        if rel_sources.is_empty() {
            return;
        }
        let gdir = obj_root.join(group_name);
        fs::create_dir_all(&gdir)
            .unwrap_or_else(|e| panic!("failed to create {}: {}", gdir.display(), e));
        let mut b = new_group_build(&src_root, &gdir, &isa_defines, is_msvc_cl, is_clang_cl);
        configure(&mut b);
        for &rel in rel_sources {
            b.file(src_root.join(rel));
        }
        let objs = b.compile_intermediates();
        assert_eq!(
            objs.len(),
            rel_sources.len(),
            "group {group_name}: object count mismatch"
        );
        for (obj, &rel) in objs.into_iter().zip(rel_sources.iter()) {
            let abs_obj = fs::canonicalize(&obj).unwrap_or(obj);
            object_map_lines.push(format!("{}\t{}\t{}", abs_obj.display(), tier, rel));
            all_objects.push(abs_obj);
        }
    };

    let apply_x86_baseline = |b: &mut cc::Build| {
        if target_arch == "x86_64" {
            if is_msvc_cl {
                // Native MSVC x64 defaults to baseline SSE2.
            } else {
                for &f in X86_BASELINE_COMMON {
                    push_wrapped_x86_flag(b, f, is_clang_cl);
                }
                if is_gnu {
                    push_wrapped_x86_flag(b, "-mno-sse2avx", is_clang_cl);
                }
            }
        } else if target_arch == "aarch64" {
            for &f in &arm64_base_flags {
                b.flag(f);
            }
        } else if target_arch == "wasm32" || target_arch == "wasm64" {
            for f in &wasm_extra_flags {
                b.flag(f);
            }
            b.flag("-mno-simd128");
            b.flag("-mno-relaxed-simd");
            b.flag("-ffunction-sections");
            b.flag("-fdata-sections");
        }
    };

    // Group B0: Common baseline (9 TUs, no exceptions/RTTI/LTO).
    compile_group("b0_baseline", "baseline", GROUP_B0, &apply_x86_baseline);

    if target_arch == "x86_64" {
        // Group B1: x86-64 baseline engines (3 TUs, strict SSE2, no exceptions/RTTI/LTO).
        compile_group("b1_x86_baseline", "baseline", GROUP_B1_X86, &apply_x86_baseline);

        // Group B2: x86-64 AVX-512 wrappers (3 TUs, strict SSE2 baseline despite filename!).
        if has_avx512_gfni {
            compile_group(
                "b2_x86_avx512_wrappers",
                "baseline",
                GROUP_B2_X86,
                &apply_x86_baseline,
            );
        }

        // Group S: Pure SSSE3 leaf (1 TU, -fno-exceptions).
        compile_group("s_ssse3", "ssse3", GROUP_S_SSSE3, &|b| {
            if !is_msvc_cl {
                for &f in X86_SSSE3_FLAGS.iter().chain(X86_SIMD_EXTRA_NEG.iter()) {
                    push_wrapped_x86_flag(b, f, is_clang_cl);
                }
                if is_gnu {
                    push_wrapped_x86_flag(b, "-mno-sse2avx", is_clang_cl);
                }
                if !is_clang_cl {
                    b.flag("-fno-exceptions");
                }
            }
        });

        // Group AE: Pure SSE2 + AES-NI scrub witness leaf (1 TU, -fno-exceptions).
        if has_x86_aesni {
            compile_group("ae_aesni", "aesni", GROUP_AE_AESNI, &|b| {
                if !is_msvc_cl {
                    for &f in X86_AESNI_ONLY_FLAGS {
                        push_wrapped_x86_flag(b, f, is_clang_cl);
                    }
                    if is_gnu {
                        push_wrapped_x86_flag(b, "-mno-sse2avx", is_clang_cl);
                    }
                    if !is_clang_cl {
                        b.flag("-fno-exceptions");
                    }
                }
            });
        }

        // Group A: Pure AVX2 leaf (1 TU, -fno-exceptions).
        compile_group("a_avx2", "avx2", GROUP_A_AVX2, &|b| {
            if is_msvc_cl {
                b.flag("/arch:AVX2");
            } else {
                for &f in X86_AVX2_ONLY_FLAGS.iter().chain(X86_SIMD_EXTRA_NEG.iter()) {
                    push_wrapped_x86_flag(b, f, is_clang_cl);
                }
                if !is_clang_cl {
                    b.flag("-fno-exceptions");
                }
            }
        });

        // Group G: AVX2 + GFNI leaves (5 TUs, -fno-exceptions).
        compile_group("g_avx2_gfni", "avx2_gfni", GROUP_G_AVX2_GFNI, &|b| {
            if is_msvc_cl {
                b.flag("/arch:AVX2");
                b.define("CHEETAH_ENABLE_GFNI", "1");
            } else {
                for &f in X86_AVX2_GFNI_FLAGS.iter().chain(X86_SIMD_EXTRA_NEG.iter()) {
                    push_wrapped_x86_flag(b, f, is_clang_cl);
                }
                if let Some(tf) = tune_flag {
                    push_wrapped_x86_flag(b, tf, is_clang_cl);
                }
                if !is_clang_cl {
                    b.flag("-fno-exceptions");
                }
            }
        });

        // Group Z: Plain AVX-512F/BW/VL portable leaf (1 TU, -fno-exceptions).
        if has_avx512_portable {
            compile_group("z_avx512", "avx512", GROUP_Z_AVX512, &|b| {
                b.define("CHEETAH_ALLOW_AVX512_LEAF", "1");
                if is_msvc_cl {
                    b.flag("/arch:AVX512");
                } else {
                    for &f in X86_AVX512_PORTABLE_FLAGS
                        .iter()
                        .chain(X86_SIMD_EXTRA_NEG.iter())
                    {
                        push_wrapped_x86_flag(b, f, is_clang_cl);
                    }
                    if has_prefer_vw512 {
                        push_wrapped_x86_flag(b, "-mprefer-vector-width=512", is_clang_cl);
                    }
                    if let Some(tf) = tune_flag {
                        push_wrapped_x86_flag(b, tf, is_clang_cl);
                    }
                    if is_x86_pre_clang20 {
                        push_wrapped_x86_flag(b, "-fno-vectorize", is_clang_cl);
                    }
                    if !is_clang_cl {
                        b.flag("-fno-exceptions");
                    }
                }
            });
        }

        // Group ZV: AVX-512F/BW/VL + VAES scrub witness leaf (1 TU, -fno-exceptions).
        if has_x86_vaes {
            compile_group("zv_avx512_vaes", "avx512_vaes", GROUP_ZV_AVX512_VAES, &|b| {
                b.define("CHEETAH_ALLOW_AVX512_LEAF", "1");
                if is_msvc_cl {
                    b.flag("/arch:AVX512");
                } else {
                    for &f in X86_AVX512_VAES_FLAGS {
                        push_wrapped_x86_flag(b, f, is_clang_cl);
                    }
                    if let Some(tf) = tune_flag {
                        push_wrapped_x86_flag(b, tf, is_clang_cl);
                    }
                    if !is_clang_cl {
                        b.flag("-fno-exceptions");
                    }
                }
            });
        }

        // Group ZG: AVX-512F/BW/VL + GFNI leaves (5 TUs, -fno-exceptions).
        if has_avx512_gfni {
            let apply_zg_common = |b: &mut cc::Build, no_unroll: bool| {
                b.define("CHEETAH_ALLOW_AVX512_LEAF", "1");
                if is_msvc_cl {
                    b.flag("/arch:AVX512");
                    b.define("CHEETAH_ENABLE_GFNI", "1");
                    b.define("CHEETAH_ENABLE_AVX512_GFNI", "1");
                } else {
                    for &f in X86_AVX512_GFNI_FLAGS
                        .iter()
                        .chain(X86_SIMD_EXTRA_NEG.iter())
                    {
                        push_wrapped_x86_flag(b, f, is_clang_cl);
                    }
                    if let Some(tf) = tune_flag {
                        push_wrapped_x86_flag(b, tf, is_clang_cl);
                    }
                    if no_unroll {
                        push_wrapped_x86_flag(b, "-fno-unroll-loops", is_clang_cl);
                    }
                    if !is_clang_cl {
                        b.flag("-fno-exceptions");
                    }
                }
            };
            if is_x86_pre_clang20 && !is_msvc_cl {
                compile_group(
                    "zg_avx512_gfni",
                    "avx512_gfni",
                    GROUP_ZG_AVX512_GFNI_CORE,
                    &|b| apply_zg_common(b, false),
                );
                compile_group(
                    "zg_avx512_gfni_no_unroll",
                    "avx512_gfni",
                    GROUP_ZG_AVX512_GFNI_NO_UNROLL,
                    &|b| apply_zg_common(b, true),
                );
            } else {
                compile_group(
                    "zg_avx512_gfni",
                    "avx512_gfni",
                    GROUP_ZG_AVX512_GFNI,
                    &|b| apply_zg_common(b, false),
                );
            }
        }
    } else if target_arch == "aarch64" {
        // Group N: ARMv8.0-A NEON leaf (1 TU, -fno-exceptions).
        compile_group("n_neon", "neon", GROUP_N_NEON, &|b| {
            for &f in &arm64_base_flags {
                b.flag(f);
            }
            if !is_msvc_cl && !is_clang_cl {
                b.flag("-fno-exceptions");
            }
        });
        if has_arm64_pmull {
            compile_group("np_neon_pmull", "neon_pmull", GROUP_NP_NEON_PMULL, &|b| {
                for &f in &arm64_pmull_flags {
                    b.flag(f);
                }
                if !is_msvc_cl && !is_clang_cl {
                    b.flag("-fno-exceptions");
                }
            });
        }
        if has_arm64_aes {
            compile_group("na_neon_aes", "neon_aes", GROUP_NA_NEON_AES, &|b| {
                for &f in &arm64_aes_flags {
                    b.flag(f);
                }
                if !is_msvc_cl && !is_clang_cl {
                    b.flag("-fno-exceptions");
                }
            });
        }
        if has_arm64_sha3 {
            compile_group("ns_neon_sha3", "neon_sha3", GROUP_NS_NEON_SHA3, &|b| {
                for &f in &arm64_sha3_flags {
                    b.flag(f);
                }
                if !is_msvc_cl && !is_clang_cl {
                    b.flag("-fno-exceptions");
                }
            });
        }
        if has_arm64_sve2 {
            compile_group("sv_sve2", "sve2", GROUP_SV_SVE2, &|b| {
                b.flag("-march=armv8-a+sve2+sha3");
                if arm64_has_sve_scalable {
                    b.flag("-msve-vector-bits=scalable");
                }
                if arm64_has_mtune_generic {
                    b.flag("-mtune=generic");
                }
                if !is_msvc_cl && !is_clang_cl {
                    b.flag("-fno-exceptions");
                }
            });
        }
    } else if target_arch == "arm" && arm32_has_neon {
        compile_group("n_neon_arm32", "neon", GROUP_N_NEON, &|b| {
            b.flag("-mfpu=neon");
            if !is_msvc_cl && !is_clang_cl {
                b.flag("-fno-exceptions");
            }
        });
    } else if (target_arch == "wasm32" || target_arch == "wasm64") && has_wasm_simd128 {
        compile_group("w_wasm_simd128", "wasm_simd128", GROUP_W_WASM_SIMD128, &|b| {
            for f in &wasm_extra_flags {
                b.flag(f);
            }
            b.flag("-msimd128");
            b.flag("-mno-relaxed-simd");
            b.flag("-fno-exceptions");
            b.flag("-ffunction-sections");
            b.flag("-fdata-sections");
        });
    }

    // Emit OUT_DIR/cheetah_objects.tsv for `python3 tests/audit_isa.py --object-map`.
    let tsv_path = out_dir.join("cheetah_objects.tsv");
    let mut tsv_body = String::from("# obj_path\ttier\trel_src\n");
    for line in &object_map_lines {
        tsv_body.push_str(line);
        tsv_body.push('\n');
    }
    fs::write(&tsv_path, tsv_body)
        .unwrap_or_else(|e| panic!("failed to write {}: {}", tsv_path.display(), e));
    println!("cargo:objects_tsv={}", tsv_path.display());

    // Archive all compiled objects into one unified libcheetah.a so static link order never breaks.
    let mut archiver = cc::Build::new();
    archiver.cpp(true).inherit_rustflags(false).out_dir(&out_dir);
    if target_arch == "wasm32" || target_arch == "wasm64" {
        archiver.cpp_link_stdlib(None);
    }
    for obj in &all_objects {
        archiver.object(obj);
    }
    archiver.compile("cheetah");

    if target_arch != "wasm32"
        && target_arch != "wasm64"
        && target_os != "android"
        && target_os != "macos"
        && target_os != "ios"
        && target_os != "windows"
        && target_env != "msvc"
    {
        println!("cargo:rustc-link-lib=pthread");
    }
}
