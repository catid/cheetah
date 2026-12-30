use std::collections::HashMap;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[allow(dead_code)]
mod guard {
    include!("../build_env_guard.rs");
}

#[test]
fn rejects_disallowed_arm64_and_x86_env_overrides_including_cppflags() {
    let target = "aarch64-unknown-linux-gnu";
    let host = Some("aarch64-unknown-linux-gnu");
    let bad_cases: &[(&[(&str, &str)], &str)] = &[
        (&[("CXXFLAGS", "-O3 -march=armv8.2-a+sha3")], "march armv8.2"),
        (&[("CPPFLAGS", "-march=armv8.2-a+sha3")], "cppflags march"),
        (&[("TARGET_CPPFLAGS", "-mcpu=apple-m1")], "target_cppflags mcpu"),
        (&[("CXXFLAGS_aarch64_unknown_linux_gnu", "-mcpu=neoverse-v2")], "target_us mcpu"),
        (&[("CPPFLAGS_aarch64-unknown-linux-gnu", "-march=armv9-a")], "target_dash march"),
        (&[("HOST_CXXFLAGS", "-msve2")], "host msve2"),
        (&[("CFLAGS", "-msha3")], "msha3"),
        (&[("CXXFLAGS", "-mcrypto")], "mcrypto"),
        (&[("CXXFLAGS", "/clang:-march=armv8.2-a+sha3")], "clang-cl march"),
        (&[("CXXFLAGS", "/clang:-Xclang -target-feature")], "clang-cl Xclang"),
        (&[("CXXFLAGS", "-Xarch_arm64 -march=armv8.2-a+sha3")], "Xarch_arm64"),
        (&[("CXXFLAGS", "-march armv8.2-a+sha3")], "space-sep march"),
        (&[("CXXFLAGS", "-mcpu apple-m4")], "space-sep mcpu"),
        (&[("CXXFLAGS", "-flto=thin")], "flto=thin"),
        (&[("CXXFLAGS", "-mavx2")], "mavx2"),
        // Additional compiler driver forwarding and flag-syntax checks:
        (&[("CXXFLAGS", "-Xclang -target-feature -Xclang +sha3")], "Xclang space +sha3"),
        (&[("CXXFLAGS", "-Xclang=-target-feature -Xclang=+sha3")], "Xclang eq +sha3"),
        (&[("CXXFLAGS", "-Xclang -target-cpu -Xclang apple-m1")], "Xclang target-cpu"),
        (&[("CXXFLAGS", "-mllvm -unroll-threshold=400")], "mllvm"),
        (&[("CXXFLAGS", "--machine=avx2")], "--machine=avx2"),
        (&[("CXXFLAGS", "--machine-avx2")], "--machine-avx2"),
        (&[("CXXFLAGS", "--machine avx2")], "--machine space avx2"),
        (&[("CXXFLAGS", "--for-assembler=-msse2avx")], "--for-assembler=-msse2avx"),
        (&[("CXXFLAGS", "--for-assembler -msse2avx")], "--for-assembler space"),
        (&[("CXXFLAGS", "--config=/tmp/custom_driver.cfg")], "--config="),
        (&[("CXXFLAGS", "-Wa,-msse2av")], "-Wa,-msse2av"),
        (&[("CXXFLAGS", "-Wa,-march=armv8.2-a+sha3")], "-Wa,-march"),
        (&[("CXXFLAGS", "-Xassembler -msse2avx")], "-Xassembler"),
        (&[("CPPFLAGS", "-Wp,-D_SOMETHING")], "-Wp,"),
        (&[("CXXFLAGS", "-Wl,--plugin-opt=O3")], "-Wl,"),
        (&[("CXXFLAGS", "-mfma4")], "-mfma4"),
        (&[("CXXFLAGS", "-mxop")], "-mxop"),
        (&[("CXXFLAGS", "-mamx-tile")], "-mamx-tile"),
        (&[("CXXFLAGS", "-moutline-atomics")], "-moutline-atomics"),
        (&[("CXXFLAGS", "-mlse")], "-mlse"),
        (&[("CXXFLAGS", "@/tmp/extra_options.rsp")], "@response-file"),
        (&[("CPPFLAGS", "-D__ARM_FEATURE_SHA3=1")], "predefined macro arm sha3"),
        (&[("CPPFLAGS", "-D__AVX2__=1")], "predefined macro avx2"),
        (
            &[("CC_SHELL_ESCAPED_FLAGS", "1"), ("CXXFLAGS", "\"-flto=thin\"")],
            "CC_SHELL_ESCAPED_FLAGS quoted -flto=thin",
        ),
        (
            &[
                ("CC_SHELL_ESCAPED_FLAGS", "1"),
                ("CXXFLAGS", "'-Xclang' '-target-feature' '-Xclang' '+sha3'"),
            ],
            "CC_SHELL_ESCAPED_FLAGS single-quoted -Xclang +sha3",
        ),
        (
            &[("CC_SHELL_ESCAPED_FLAGS", "1"), ("CXXFLAGS", "\"-O3")],
            "CC_SHELL_ESCAPED_FLAGS unclosed quote fail-closed",
        ),
        (
            &[("CXX", "clang++ -Xclang -target-feature -Xclang +sha3")],
            "CXX compiler trailing target-feature flags",
        ),
        (
            &[("CARGO_ENCODED_RUSTFLAGS", "-C\x1ftarget-feature=+sha3")],
            "CARGO_ENCODED_RUSTFLAGS +sha3",
        ),
        (
            &[("CARGO_ENCODED_RUSTFLAGS", "-Clinker-plugin-lto")],
            "CARGO_ENCODED_RUSTFLAGS linker-plugin-lto",
        ),
        // Tokenizer and two-token synchronization regression checks:
        (
            &[("CXXFLAGS", "-I -mtune -mavx2")],
            "two-token -I -mtune -mavx2 desync",
        ),
        (
            &[("CXXFLAGS", "-I -mtune -flto")],
            "two-token -I -mtune -flto desync",
        ),
        (
            &[("CXXFLAGS", "-mtune=-mavx2")],
            "hyphen-prefixed -mtune value",
        ),
        (
            &[("CXXFLAGS", "-I -arch -mavx2")],
            "two-token -I -arch -mavx2 desync",
        ),
        (
            &[
                ("CC_SHELL_ESCAPED_FLAGS", "1"),
                ("CXX", "clang++-20 -I' -Xclang -target-feature -Xclang +sha3 -I'"),
            ],
            "CXX ignores CC_SHELL_ESCAPED_FLAGS single-quote grouping",
        ),
        (
            &[
                ("CC_SHELL_ESCAPED_FLAGS", "1"),
                ("CXX", "g++-13 -I' -Wa,-msse2av -I'"),
            ],
            "CXX ignores CC_SHELL_ESCAPED_FLAGS assembler flag grouping",
        ),
        (
            &[
                ("CC_SHELL_ESCAPED_FLAGS", "1"),
                ("CXXFLAGS", "-Ifoo\r# -Xclang -target-feature -Xclang +sha3"),
            ],
            "carriage-return before hash under CC_SHELL_ESCAPED_FLAGS",
        ),
        (
            &[
                ("CC_SHELL_ESCAPED_FLAGS", "1"),
                ("CXXFLAGS", "\\\n# -mavx2"),
            ],
            "escaped-newline before hash under CC_SHELL_ESCAPED_FLAGS",
        ),
        (
            &[("RUSTFLAGS", "-L -C -Clinker-plugin-lto")],
            "RUSTFLAGS two-token -L -C desync",
        ),
        (
            &[("CARGO_ENCODED_RUSTFLAGS", "-L\x1f-C\x1f-Ctarget-feature=+avx2")],
            "CARGO_ENCODED_RUSTFLAGS two-token -L -C desync",
        ),
        (
            &[("CXX", "clang++-20\u{00a0}-mavx2")],
            "non-ASCII whitespace separator in CXX",
        ),
        (
            &[("CCC_OVERRIDE_OPTIONS", "+-mavx2")],
            "Clang CCC_OVERRIDE_OPTIONS driver override",
        ),
        (
            &[("CL", "/arch:AVX2")],
            "MSVC CL environment flag",
        ),
        (
            &[("CL", "/EHsc")],
            "MSVC CL /EHsc exception flag disallowed",
        ),
        (
            &[("_CL_", "/EHa")],
            "MSVC _CL_ /EHa async exception flag disallowed",
        ),
        (
            &[("_CL_", "/D_HAS_EXCEPTIONS")],
            "MSVC _CL_ bare /D_HAS_EXCEPTIONS implicit-1 bypass disallowed",
        ),
        (
            &[("_CL_", "/D_HAS_EXCEPTIONS=1")],
            "MSVC _CL_ /D_HAS_EXCEPTIONS=1 disallowed",
        ),
        (
            &[("CL", "/D_HAS_EXCEPTIONS")],
            "MSVC CL bare /D_HAS_EXCEPTIONS disallowed",
        ),
        (
            &[("CL", "-D_HAS_EXCEPTIONS=1")],
            "MSVC CL -D_HAS_EXCEPTIONS=1 disallowed",
        ),
        (
            &[("_CL_", "/D _HAS_EXCEPTIONS")],
            "MSVC _CL_ separate /D _HAS_EXCEPTIONS disallowed",
        ),
        (
            &[("CL", "/D _HAS_EXCEPTIONS=1")],
            "MSVC CL separate /D _HAS_EXCEPTIONS=1 disallowed",
        ),
        (
            &[("_CL_", "/U_HAS_EXCEPTIONS")],
            "MSVC _CL_ /U_HAS_EXCEPTIONS undefine bypass disallowed",
        ),
        (
            &[("_CL_", "/U _HAS_EXCEPTIONS")],
            "MSVC _CL_ separate /U _HAS_EXCEPTIONS undefine bypass disallowed",
        ),
        (
            &[("_CL_", "/U_HAS_EXCEPTIONS/**/")],
            "clang-cl _CL_ /U_HAS_EXCEPTIONS/**/ comment suffix bypass disallowed",
        ),
        (
            &[("_CL_", "/D_HAS_EXCEPTIONS/**/=1")],
            "clang-cl _CL_ /D_HAS_EXCEPTIONS/**/=1 comment suffix bypass disallowed",
        ),
        (
            &[("_CL_", "/D_HAS_EXCEPTIONS/**/=0")],
            "clang-cl _CL_ /D_HAS_EXCEPTIONS/**/=0 comment suffix fail-closed",
        ),
        (
            &[("CXXFLAGS", "-D_HAS_EXCEPTIONS(x)=1")],
            "function-like -D_HAS_EXCEPTIONS(x)=1 bypass disallowed",
        ),
        (
            &[("CL", "/D_HAS_EXCEPTIONS#1")],
            "MSVC CL /D_HAS_EXCEPTIONS#1 hash-equals disallowed",
        ),
        (
            &[("_CL_", "/clang:-D_HAS_EXCEPTIONS")],
            "clang-cl _CL_ /clang:-D_HAS_EXCEPTIONS disallowed",
        ),
        (
            &[("CXXFLAGS", "-D_HAS_EXCEPTIONS")],
            "CXXFLAGS bare -D_HAS_EXCEPTIONS disallowed",
        ),
        (
            &[("CXXFLAGS", "-D _HAS_EXCEPTIONS=1")],
            "CXXFLAGS separate -D _HAS_EXCEPTIONS=1 disallowed",
        ),
        (
            &[("CXXFLAGS", "--define-macro=_HAS_EXCEPTIONS")],
            "CXXFLAGS --define-macro=_HAS_EXCEPTIONS disallowed",
        ),
        (
            &[("CXXFLAGS", "--define-macro _HAS_EXCEPTIONS=1")],
            "CXXFLAGS separate --define-macro _HAS_EXCEPTIONS=1 disallowed",
        ),
        (
            &[("CXXFLAGS", "-U_HAS_EXCEPTIONS")],
            "CXXFLAGS -U_HAS_EXCEPTIONS disallowed",
        ),
        (
            &[("CXXFLAGS", "-U _HAS_EXCEPTIONS")],
            "CXXFLAGS separate -U _HAS_EXCEPTIONS disallowed",
        ),
        (
            &[("CXXFLAGS", "--undefine-macro=_HAS_EXCEPTIONS")],
            "CXXFLAGS --undefine-macro=_HAS_EXCEPTIONS disallowed",
        ),
        (
            &[("CXXFLAGS", "--undefine-macro _HAS_EXCEPTIONS")],
            "CXXFLAGS separate --undefine-macro _HAS_EXCEPTIONS disallowed",
        ),
        (
            &[("CL", "/GR")],
            "MSVC CL /GR RTTI flag disallowed",
        ),
        (
            &[("CL", "/GL")],
            "MSVC CL /GL LTO flag disallowed",
        ),
        (
            &[("CXXFLAGS", "-fexceptions")],
            "CXXFLAGS -fexceptions disallowed",
        ),
        (
            &[("CXXFLAGS", "-frtti")],
            "CXXFLAGS -frtti disallowed",
        ),
        // clang-cl CL / _CL_ `#` -> `=` normalization and quoting checks:
        (
            &[("CL", "-Xclang#-target-feature -Xclang#+sha3")],
            "clang-cl CL hash-equals +sha3",
        ),
        (
            &[("_CL_", "-Xclang#-target-feature -Xclang#+sha3")],
            "clang-cl _CL_ hash-equals +sha3",
        ),
        (
            &[("CL", "-Xclang#-target-feature -Xclang#+avx2")],
            "clang-cl CL hash-equals +avx2",
        ),
        (
            &[("CL", "-flto#thin")],
            "clang-cl CL hash-equals -flto#thin",
        ),
        (
            &[("_CL_", "/clang:-march#armv8.2-a+sha3")],
            "clang-cl _CL_ /clang: hash-equals march",
        ),
        (
            &[("CL", "\"/clang:-march=armv8.2-a+sha3\"")],
            "clang-cl CL double-quoted /clang: march",
        ),
        (
            &[("CL", "\"/W4")],
            "clang-cl CL unclosed double quote fail-closed",
        ),
        // Rustc `-C` / `--codegen` underscore aliases and explicit `-Clto` checks:
        (
            &[("RUSTFLAGS", "-Ctarget_feature=+avx2")],
            "RUSTFLAGS underscore -Ctarget_feature=+avx2",
        ),
        (
            &[("CARGO_ENCODED_RUSTFLAGS", "-C\x1ftarget_feature=+sha3")],
            "CARGO_ENCODED_RUSTFLAGS underscore target_feature=+sha3",
        ),
        (
            &[("RUSTFLAGS", "-Ctarget_cpu=native")],
            "RUSTFLAGS underscore -Ctarget_cpu=native",
        ),
        (
            &[("RUSTFLAGS", "-Clinker_plugin_lto")],
            "RUSTFLAGS underscore -Clinker_plugin_lto",
        ),
        (
            &[("RUSTFLAGS", "-Cembed_bitcode=yes")],
            "RUSTFLAGS underscore -Cembed_bitcode=yes",
        ),
        (
            &[("RUSTFLAGS", "-Clto=thin")],
            "RUSTFLAGS -Clto=thin",
        ),
        (
            &[("RUSTFLAGS", "-Clto")],
            "RUSTFLAGS bare -Clto",
        ),
        (
            &[("CARGO_ENCODED_RUSTFLAGS", "--codegen=lto=fat")],
            "CARGO_ENCODED_RUSTFLAGS --codegen=lto=fat",
        ),
        (
            &[("RUSTFLAGS", "-Zcross_lang_lto")],
            "RUSTFLAGS -Zcross_lang_lto",
        ),
    ];
    for (pairs, label) in bad_cases {
        let mut m = HashMap::new();
        for (k, v) in *pairs {
            m.insert((*k).to_string(), (*v).to_string());
        }
        let hit = guard::find_first_unsafe_env_flag(target, host, |k| m.get(k).cloned());
        assert!(
            hit.is_some(),
            "expected disallowed case [{label}] ({pairs:?}) to be rejected, but it passed"
        );
    }

    // Direct shlex compatibility check when tokenize_cc_flags is invoked directly:
    let cr_hash_toks = guard::tokenize_cc_flags(
        "-Ifoo\r# -Xclang -target-feature -Xclang +sha3",
        true,
    )
    .expect("shlex tokenize cr-hash");
    assert_eq!(
        cr_hash_toks,
        vec!["-Ifoo\r#", "-Xclang", "-target-feature", "-Xclang", "+sha3"]
    );
    assert!(guard::find_unsafe_token_in_args(&cr_hash_toks).is_some());

    let safe_cases: &[(&[(&str, &str)], &str)] = &[
        (&[("CXXFLAGS", "-O3 -DNDEBUG -Wall -fno-omit-frame-pointer")], "standard O3"),
        (&[("_CL_", "/D_HAS_EXCEPTIONS=0")], "MSVC _CL_ explicit /D_HAS_EXCEPTIONS=0 allowed"),
        (&[("CL", "/D _HAS_EXCEPTIONS=0 /EHs-c- /GR- /GL-")], "MSVC CL separate /D _HAS_EXCEPTIONS=0 allowed"),
        (&[("CXXFLAGS", "-D_HAS_EXCEPTIONS=0 -D _HAS_EXCEPTIONS=0")], "CXXFLAGS explicit _HAS_EXCEPTIONS=0 allowed"),
        (&[("CPPFLAGS", "-D_FORTIFY_SOURCE=2 -I/usr/local/include")], "fortify cppflags"),
        (
            &[(
                "CXXFLAGS",
                "-march=armv8-a+simd+nosve+nocrypto+nosha3 -mcpu=generic+nosve+nocrypto+nosha3 -mtune=generic",
            )],
            "explicit ARMv8.0-A baseline",
        ),
        (&[("CFLAGS", "-march=x86-64 -mtune=znver4 -m64 -mno-red-zone")], "explicit x86-64 baseline"),
        (&[("CXXFLAGS", "-arch arm64 -mmacosx-version-min=11.0")], "macOS arm64 baseline"),
        (&[("CXX", "ccache /usr/bin/clang++")], "ccache compiler wrapper"),
        (
            &[
                ("CC_SHELL_ESCAPED_FLAGS", "1"),
                ("CXXFLAGS", "\"-O3\" \"-DFOO=bar baz\" '-mtune=generic'"),
            ],
            "CC_SHELL_ESCAPED_FLAGS safe quoted flags",
        ),
        (&[("CL", "/W4 /EHs-c- /GR- /GL- /D_HAS_EXCEPTIONS=0")], "MSVC CL safe no-exc/no-rtti/no-lto baseline flags"),
        (
            &[(
                "RUSTFLAGS",
                "-Clto=off -Clinker_plugin_lto=no -Cembed_bitcode=no -Ctarget_cpu=generic -Ctarget_feature=+crt-static",
            )],
            "RUSTFLAGS explicit disabled LTO and baseline target_cpu",
        ),
    ];
    for (pairs, label) in safe_cases {
        let mut m = HashMap::new();
        for (k, v) in *pairs {
            m.insert((*k).to_string(), (*v).to_string());
        }
        let hit = guard::find_first_unsafe_env_flag(target, host, |k| m.get(k).cloned());
        assert!(
            hit.is_none(),
            "expected safe case [{label}] ({pairs:?}) to pass, got {hit:?}"
        );
    }
}

#[cfg(unix)]
#[test]
fn rejects_non_utf8_osstr_env_values_fail_closed() {
    use std::os::unix::ffi::OsStringExt;

    let target = "x86_64-unknown-linux-gnu";
    let host = Some("x86_64-unknown-linux-gnu");

    for var_name in [
        "CXXFLAGS",
        "CFLAGS",
        "CPPFLAGS",
        "CXX",
        "CL",
        "_CL_",
        "CC_SHELL_ESCAPED_FLAGS",
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
    ] {
        let mut m: HashMap<String, OsString> = HashMap::new();
        m.insert(
            var_name.to_string(),
            OsString::from_vec(b"-I\xff -mavx2".to_vec()),
        );
        let hit = guard::find_first_unsafe_env_flag_os(target, host, |k| m.get(k).cloned());
        assert!(
            hit.is_some(),
            "expected non-UTF-8 OsString in {var_name} to fail closed, but it passed"
        );
    }

    // Unrelated non-UTF-8 environment variables must not disturb clean builds.
    let mut clean_m: HashMap<String, OsString> = HashMap::new();
    clean_m.insert(
        "UNRELATED_SESSION_COOKIE".to_string(),
        OsString::from_vec(b"raw\xffbytes".to_vec()),
    );
    clean_m.insert("CXXFLAGS".to_string(), OsString::from("-O3 -DNDEBUG"));
    assert!(
        guard::find_first_unsafe_env_flag_os(target, host, |k| clean_m.get(k).cloned()).is_none(),
        "unrelated non-UTF-8 env var should not fail a clean build"
    );
}

fn find_executable(candidates: &[&str]) -> Option<String> {
    for bin in candidates {
        if Command::new(bin)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return Some((*bin).to_string());
        }
    }
    None
}

fn newest_host_libstdcxx_ver() -> Option<String> {
    let entries = fs::read_dir("/usr/include/c++").ok()?;
    let mut dirs: Vec<String> = entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    dirs.sort_by(|a, b| {
        let pa: Vec<u32> = a.split('.').map(|x| x.parse().unwrap_or(0)).collect();
        let pb: Vec<u32> = b.split('.').map(|x| x.parse().unwrap_or(0)).collect();
        pa.cmp(&pb)
    });
    dirs.pop()
}

fn count_arm64_eor3_in_asm(asm_text: &str) -> usize {
    asm_text
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            t.starts_with("eor3\t")
                || t.starts_with("eor3 ")
                || t.starts_with("eor3.")
        })
        .count()
}

fn probe_arm64_compiler(prog: &str, base_args: &[String], temp_dir: &Path) -> bool {
    let probe_src = temp_dir.join("arm64_neon_probe.cpp");
    if fs::write(
        &probe_src,
        concat!(
            "#include <cstddef>\n",
            "#include <cstdint>\n",
            "#include <arm_neon.h>\n",
            "static_assert(sizeof(void*) == 8, \"expected 64-bit AArch64 target\");\n",
            "uint8x16_t cheetah_probe(uint8x16_t a, uint8x16_t b) { return veorq_u8(a, b); }\n",
        ),
    )
    .is_err()
    {
        return false;
    }
    let out = Command::new(prog)
        .args(base_args)
        .args(["-O2", "-std=c++20", "-S", "-o", "-"])
        .arg(&probe_src)
        .output();
    let _ = fs::remove_file(&probe_src);
    matches!(out, Ok(o) if o.status.success() && !o.stdout.is_empty())
}

fn resolve_configured_arm64_cxx() -> Option<(String, Vec<String>)> {
    let keys: &[&str] = if cfg!(target_arch = "aarch64") {
        &[
            "CHEETAH_TEST_AARCH64_CXX",
            "CXX_aarch64_unknown_linux_gnu",
            "CXX_aarch64-unknown-linux-gnu",
            "CXX_aarch64_apple_darwin",
            "CXX_aarch64-apple-darwin",
            "CXX",
        ]
    } else {
        &[
            "CHEETAH_TEST_AARCH64_CXX",
            "CXX_aarch64_unknown_linux_gnu",
            "CXX_aarch64-unknown-linux-gnu",
            "CXX_aarch64_apple_darwin",
            "CXX_aarch64-apple-darwin",
        ]
    };
    for key in keys {
        if let Some(val) = env::var(key).ok().filter(|s| !s.trim().is_empty()) {
            let mut parts = val.split_whitespace();
            if let Some(prog) = parts.next() {
                let mut args: Vec<String> = parts.map(ToString::to_string).collect();
                if let Some(sysroot) = env::var("CHEETAH_TEST_AARCH64_SYSROOT")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
                {
                    args.push(format!("--sysroot={sysroot}"));
                }
                return Some((prog.to_string(), args));
            }
        }
    }
    None
}

#[test]
fn real_arm64_baseline_neon_source_emits_zero_eor3_unless_overridden() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("repo root");
    let neon_cpp = repo_root.join("src/internal/portable/kernels_neon.cpp");
    assert!(neon_cpp.is_file(), "missing {}", neon_cpp.display());

    let require_asm_test = env::var_os("CHEETAH_REQUIRE_ARM64_ASM_TEST").as_deref()
        == Some(OsStr::new("1"))
        || cfg!(target_arch = "aarch64");

    let work_dir = env::temp_dir().join(format!("cheetah_arm64_probe_{}", std::process::id()));
    fs::create_dir_all(&work_dir).expect("mkdir temp arm64 probe dir");

    // 1. Configured AArch64 C++ compiler, native aarch64 compiler, or AArch64 cross-g++.
    let mut direct_candidates: Vec<(String, Vec<String>, Vec<String>)> = Vec::new();
    if let Some((cfg_prog, cfg_args)) = resolve_configured_arm64_cxx() {
        let pos_flag = if cfg_prog.contains("clang") {
            vec![
                "-Xclang".to_string(),
                "-target-feature".to_string(),
                "-Xclang".to_string(),
                "+sha3".to_string(),
            ]
        } else {
            vec!["-march=armv8.2-a+simd+sha3+nosve".to_string()]
        };
        direct_candidates.push((cfg_prog, cfg_args, pos_flag));
    }
    if let Some(aarch64_gxx) =
        find_executable(&["aarch64-linux-gnu-g++-13", "aarch64-linux-gnu-g++"])
    {
        direct_candidates.push((
            aarch64_gxx,
            Vec::new(),
            vec!["-march=armv8.2-a+simd+sha3+nosve".to_string()],
        ));
    }
    if cfg!(target_arch = "aarch64") {
        if let Some(native_cxx) = find_executable(&["clang++-20", "clang++", "g++-13", "g++", "c++"])
        {
            let pos_flag = if native_cxx.contains("clang") {
                vec![
                    "-Xclang".to_string(),
                    "-target-feature".to_string(),
                    "-Xclang".to_string(),
                    "+sha3".to_string(),
                ]
            } else {
                vec!["-march=armv8.2-a+simd+sha3+nosve".to_string()]
            };
            direct_candidates.push((native_cxx, Vec::new(), pos_flag));
        }
    }

    for (prog, prefix_args, sha3_override_args) in &direct_candidates {
        let mut probe_args = prefix_args.clone();
        probe_args.push("-march=armv8-a+simd+nosve+nocrypto+nosha3".to_string());
        if !probe_arm64_compiler(prog, &probe_args, &work_dir) {
            continue;
        }
        let run_direct = |extra_flags: &[String]| -> String {
            let out = Command::new(prog)
                .args(prefix_args)
                .args([
                    "-O3",
                    "-DNDEBUG",
                    "-std=c++20",
                    "-fno-exceptions",
                    "-fno-rtti",
                    "-march=armv8-a+simd+nosve+nocrypto+nosha3",
                ])
                .arg("-I")
                .arg(repo_root.join("include"))
                .arg("-I")
                .arg(repo_root.join("src/internal"))
                .args(extra_flags)
                .args(["-S", "-o", "-"])
                .arg(&neon_cpp)
                .output()
                .expect("compile kernels_neon.cpp with AArch64 C++ compiler");
            assert!(
                out.status.success(),
                "{prog} compile failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            String::from_utf8_lossy(&out.stdout).into_owned()
        };

        let base_asm = run_direct(&[]);
        let sha3_asm = run_direct(sha3_override_args);
        let _ = fs::remove_dir_all(&work_dir);

        assert!(base_asm.lines().count() > 1000, "unexpectedly short ARM64 assembly");
        let base_eor3 = count_arm64_eor3_in_asm(&base_asm);
        let sha3_eor3 = count_arm64_eor3_in_asm(&sha3_asm);
        assert_eq!(
            base_eor3, 0,
            "baseline ARMv8.0-A NEON emitted {base_eor3} disallowed eor3 instructions"
        );
        assert!(
            sha3_eor3 > 0,
            "positive control ({sha3_override_args:?}) should emit eor3 instructions (got 0)"
        );
        return;
    }

    // 2. Cross-compile fallback via clang++ if AArch64-compatible headers/sysroot are usable.
    if let Some(clangxx) = find_executable(&["clang++-20", "clang++-19", "clang++-18", "clang++"]) {
        let mut candidate_flag_sets: Vec<Vec<String>> = Vec::new();

        if let Some(sysroot) = env::var("CHEETAH_TEST_AARCH64_SYSROOT")
            .ok()
            .filter(|s| !s.trim().is_empty())
        {
            candidate_flag_sets.push(vec![
                "--target=aarch64-linux-gnu".to_string(),
                format!("--sysroot={sysroot}"),
            ]);
        }
        if let Some(sdkroot) = env::var("SDKROOT").ok().filter(|s| !s.trim().is_empty()) {
            candidate_flag_sets.push(vec![
                "--target=arm64-apple-macos11".to_string(),
                "-isysroot".to_string(),
                sdkroot,
            ]);
        }
        if Path::new("/usr/aarch64-linux-gnu/include").is_dir()
            || Path::new("/usr/include/aarch64-linux-gnu").is_dir()
        {
            let mut a64_flags = vec!["--target=aarch64-linux-gnu".to_string()];
            if let Some(ver) = newest_host_libstdcxx_ver() {
                for p in [
                    format!("/usr/aarch64-linux-gnu/include/c++/{ver}"),
                    format!("/usr/aarch64-linux-gnu/include/c++/{ver}/aarch64-linux-gnu"),
                    format!("/usr/include/c++/{ver}"),
                    format!("/usr/include/aarch64-linux-gnu/c++/{ver}"),
                ] {
                    if Path::new(&p).is_dir() {
                        a64_flags.push("-isystem".to_string());
                        a64_flags.push(p);
                    }
                }
            }
            for sys in [
                "/usr/aarch64-linux-gnu/include",
                "/usr/include/aarch64-linux-gnu",
                "/usr/include",
            ] {
                if Path::new(sys).is_dir() {
                    a64_flags.push("-isystem".to_string());
                    a64_flags.push(sys.to_string());
                }
            }
            candidate_flag_sets.push(a64_flags);
        }

        // Freestanding-friendly host header fallback (probed with 64-bit pointer static_assert
        // and `__LP64__` / `__WORDSIZE=64` so 32-bit wordsize fallback headers cannot misconfigure uintptr_t).
        let gnu_dir = work_dir.join("gnu");
        let _ = fs::create_dir_all(&gnu_dir);
        let _ = fs::write(gnu_dir.join("stubs-32.h"), b"/* cross -S syntax probe stub */\n");
        let _ = fs::write(gnu_dir.join("stubs-lp64.h"), b"/* cross -S syntax probe stub */\n");
        let mut host_fallback = vec![
            "--target=aarch64-linux-gnu".to_string(),
            "-D__WORDSIZE=64".to_string(),
            "-isystem".to_string(),
            work_dir.to_string_lossy().into_owned(),
        ];
        if let Some(ver) = newest_host_libstdcxx_ver() {
            for p in [
                format!("/usr/include/c++/{ver}"),
                format!("/usr/include/aarch64-linux-gnu/c++/{ver}"),
                format!("/usr/include/x86_64-linux-gnu/c++/{ver}"),
            ] {
                if Path::new(&p).is_dir() {
                    host_fallback.push("-isystem".to_string());
                    host_fallback.push(p);
                }
            }
        }
        for sys in [
            "/usr/include/aarch64-linux-gnu",
            "/usr/include/x86_64-linux-gnu",
            "/usr/include",
        ] {
            if Path::new(sys).is_dir() {
                host_fallback.push("-isystem".to_string());
                host_fallback.push(sys.to_string());
            }
        }
        candidate_flag_sets.push(host_fallback);

        for flag_set in &candidate_flag_sets {
            let mut probe_args = flag_set.clone();
            probe_args.push("-march=armv8-a+simd+nosve+nocrypto+nosha3".to_string());
            if !probe_arm64_compiler(&clangxx, &probe_args, &work_dir) {
                continue;
            }
            let run_clang_arm64 = |extra_flags: &[&str]| -> String {
                let out = Command::new(&clangxx)
                    .args(flag_set)
                    .args([
                        "-O3",
                        "-DNDEBUG",
                        "-std=c++20",
                        "-fno-exceptions",
                        "-fno-rtti",
                        "-march=armv8-a+simd+nosve+nocrypto+nosha3",
                    ])
                    .arg("-I")
                    .arg(repo_root.join("include"))
                    .arg("-I")
                    .arg(repo_root.join("src/internal"))
                    .args(extra_flags)
                    .args(["-S", "-o", "-"])
                    .arg(&neon_cpp)
                    .output()
                    .expect("invoke clang++ for ARM64 assembly isolation check");
                assert!(
                    out.status.success(),
                    "clang++ ARM64 compile failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                String::from_utf8_lossy(&out.stdout).into_owned()
            };

            let base_asm = run_clang_arm64(&[]);
            let sha3_asm = run_clang_arm64(&["-Xclang", "-target-feature", "-Xclang", "+sha3"]);
            let _ = fs::remove_dir_all(&work_dir);

            assert!(base_asm.lines().count() > 1000, "unexpectedly short ARM64 assembly");
            let base_eor3 = count_arm64_eor3_in_asm(&base_asm);
            let sha3_eor3 = count_arm64_eor3_in_asm(&sha3_asm);
            assert_eq!(
                base_eor3, 0,
                "baseline ARMv8.0-A NEON emitted {base_eor3} disallowed eor3 instructions"
            );
            assert!(
                sha3_eor3 > 0,
                "positive control (-Xclang +sha3) should emit eor3 instructions (got 0)"
            );
            return;
        }
    }

    let _ = fs::remove_dir_all(&work_dir);
    assert!(
        !require_asm_test,
        "CHEETAH_REQUIRE_ARM64_ASM_TEST=1 (or native aarch64), but no usable AArch64 C++ compiler/sysroot was found"
    );
    eprintln!(
        "note: skipping compiler-backed ARM64 assembly check (no AArch64 C++ toolchain/sysroot provisioned on host; set CHEETAH_REQUIRE_ARM64_ASM_TEST=1 in CI to require)"
    );
}

#[test]
fn shlex_2_0_1_exact_tokenization_equivalence_and_rustflags_non_shadowing() {
    let ok_vectors: &[(&str, &[&str])] = &[
        ("foo$baz", &["foo$baz"]),
        ("foo baz", &["foo", "baz"]),
        ("foo\"bar\"baz", &["foobarbaz"]),
        ("foo \"bar\"baz", &["foo", "barbaz"]),
        ("   foo \nbar", &["foo", "bar"]),
        ("foo\\\nbar", &["foobar"]),
        ("\"foo\\\nbar\"", &["foobar"]),
        ("'baz\\$b'", &["baz\\$b"]),
        ("foo #bar\nbaz", &["foo", "baz"]),
        ("foo #bar", &["foo"]),
        ("foo#bar", &["foo#bar"]),
        ("'\\n'", &["\\n"]),
        ("'\\\\n'", &["\\\\n"]),
        ("-Ifoo\r# -Xclang +sha3", &["-Ifoo\r#", "-Xclang", "+sha3"]),
        ("\\\n# -mavx2", &["#", "-mavx2"]),
    ];
    for (input, expected) in ok_vectors {
        let got = guard::tokenize_cc_flags(input, true)
            .unwrap_or_else(|e| panic!("expected Ok on {input:?}, got Err({e})"));
        let exp: Vec<String> = expected.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(got, exp, "shlex mismatch on {input:?}");
    }

    for err_input in ["'baz\\''", "\\", "\"\\", "'\\", "\"", "'", "foo\"#bar"] {
        assert!(
            guard::tokenize_cc_flags(err_input, true).is_err(),
            "expected Err on malformed shell input {err_input:?}"
        );
    }

    // Empty CARGO_ENCODED_RUSTFLAGS must not shadow a disallowed RUSTFLAGS value.
    let target = "x86_64-unknown-linux-gnu";
    let mut m = HashMap::new();
    m.insert("CARGO_ENCODED_RUSTFLAGS".to_string(), String::new());
    m.insert("RUSTFLAGS".to_string(), "-C target-feature=+avx2".to_string());
    assert!(
        guard::find_first_unsafe_env_flag(target, Some(target), |k| m.get(k).cloned()).is_some(),
        "empty CARGO_ENCODED_RUSTFLAGS should not mask disallowed RUSTFLAGS"
    );
}

#[test]
fn msvc_and_clang_cl_flags_enforce_no_exceptions_no_rtti_no_lto() {
    for (is_msvc_cl, is_clang_cl) in [(true, false), (false, true)] {
        let defs = guard::common_cxx_group_defines(is_msvc_cl || is_clang_cl);
        assert!(
            defs.contains(&("_HAS_EXCEPTIONS", "0")),
            "MSVC/clang-cl defines must include _HAS_EXCEPTIONS=0: got {defs:?}"
        );
        let flags = guard::common_cxx_group_flags(is_msvc_cl, is_clang_cl);
        assert!(flags.contains(&"/GR-"), "missing /GR- in {flags:?}");
        assert!(flags.contains(&"/GL-"), "missing /GL- in {flags:?}");
        assert!(flags.contains(&"/EHs-c-"), "missing /EHs-c- in {flags:?}");
        for banned in ["/EHsc", "-EHsc", "/EHa", "-EHa", "/EHs", "-EHs", "/GL", "-GL", "/GR", "-GR"] {
            assert!(
                !flags.contains(&banned),
                "MSVC/clang-cl flags must omit {banned}: got {flags:?}"
            );
        }
    }

    let posix_defs = guard::common_cxx_group_defines(false);
    assert!(posix_defs.is_empty());
    let posix_flags = guard::common_cxx_group_flags(false, false);
    assert!(posix_flags.contains(&"-fno-exceptions"));
    assert!(posix_flags.contains(&"-fno-rtti"));
    assert!(posix_flags.contains(&"-fno-lto"));

    let build_rs = fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("build.rs"))
        .expect("read build.rs");
    assert!(!build_rs.contains("/EHsc"), "build.rs must never pass /EHsc");
    assert!(!build_rs.contains("/EHa"), "build.rs must never pass /EHa");
    assert!(
        build_rs.contains("common_cxx_group_defines") && build_rs.contains("common_cxx_group_flags"),
        "build.rs must configure groups via common_cxx_group_defines + common_cxx_group_flags"
    );
}


#[test]
fn system_cheetah_resolution_falls_back_cleanly_without_cheetah_lib_dir_or_monorepo() {
    let uniq = format!(
        "cheetah_sys_standalone_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let tmp_root = env::temp_dir().join(uniq);
    let standalone_manifest = tmp_root.join("deep/unpacked/crate/cheetah-sys");
    fs::create_dir_all(&standalone_manifest).expect("create temp standalone dir");

    // 1. Standalone unpacked crate with unset/empty CHEETAH_LIB_DIR and no pkg-config must NEVER panic
    //    and must fall back to SystemDefault (`cargo:rustc-link-lib=cheetah`).
    assert!(guard::try_locate_source_root(&standalone_manifest).is_none());
    assert_eq!(
        guard::resolve_system_cheetah_plan(&standalone_manifest, None, None),
        guard::SystemCheetahResolution::SystemDefault
    );
    assert_eq!(
        guard::resolve_system_cheetah_plan(&standalone_manifest, Some(OsStr::new("")), None),
        guard::SystemCheetahResolution::SystemDefault
    );

    // 2. pkg-config fallback parses -L and -l tokens when CHEETAH_LIB_DIR is unset.
    assert_eq!(
        guard::resolve_system_cheetah_plan(
            &standalone_manifest,
            None,
            Some("-L/opt/cheetah/lib -lcheetah
"),
        ),
        guard::SystemCheetahResolution::PkgConfig {
            search_dirs: vec![PathBuf::from("/opt/cheetah/lib")],
            libs: vec!["cheetah".to_string()],
        }
    );

    // 3. Explicit CHEETAH_LIB_DIR wins unconditionally.
    let custom_dir = tmp_root.join("custom_lib");
    assert_eq!(
        guard::resolve_system_cheetah_plan(
            &standalone_manifest,
            Some(custom_dir.as_os_str()),
            Some("-L/opt/cheetah/lib -lcheetah"),
        ),
        guard::SystemCheetahResolution::ExplicitDir(custom_dir)
    );

    // 4. Inside a monorepo layout, <repo>/build is used ONLY when a built libcheetah artifact exists;
    //    an empty build/ directory still falls back cleanly instead of failing the link search.
    let fake_repo = tmp_root.join("repo");
    let repo_manifest = fake_repo.join("bindings/rust/cheetah-sys");
    fs::create_dir_all(fake_repo.join("include")).unwrap();
    fs::create_dir_all(fake_repo.join("build")).unwrap();
    fs::create_dir_all(&repo_manifest).unwrap();
    fs::write(fake_repo.join("include/cheetah.h"), "/* stub */
").unwrap();
    assert_eq!(
        guard::try_locate_source_root(&repo_manifest),
        Some(fake_repo.clone())
    );
    assert_eq!(
        guard::resolve_system_cheetah_plan(&repo_manifest, None, None),
        guard::SystemCheetahResolution::SystemDefault
    );
    fs::write(fake_repo.join("build/libcheetah.so"), b"").unwrap();
    assert_eq!(
        guard::resolve_system_cheetah_plan(&repo_manifest, None, None),
        guard::SystemCheetahResolution::ExplicitDir(fake_repo.join("build"))
    );

    // 5. Staged `_csrc/include/cheetah.h` inside standalone crate is discovered by try_locate_source_root.
    fs::create_dir_all(standalone_manifest.join("_csrc/include")).unwrap();
    fs::write(standalone_manifest.join("_csrc/include/cheetah.h"), "/* staged */
").unwrap();
    assert_eq!(
        guard::try_locate_source_root(&standalone_manifest),
        Some(standalone_manifest.join("_csrc"))
    );

    let _ = fs::remove_dir_all(&tmp_root);
}

#[test]
fn msvc_compiled_tus_contain_zero_unguarded_gnu_builtins_or_inline_asm() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = guard::try_locate_source_root(&manifest_dir).expect("locate cheetah source root");
    let mut stack = vec![
        repo_root.join("include"),
        repo_root.join("src"),
        repo_root.join("tools"),
    ];
    let mut checked_files = 0usize;
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if !matches!(ext, "c" | "cpp" | "h" | "hpp") {
                continue;
            }
            let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            // ARM/NEON/SVE2/WASM-only TUs are never compiled on MSVC x64.
            if fname.contains("neon") || fname.contains("sve2") || fname.contains("wasm") {
                continue;
            }
            checked_files += 1;
            let text = fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
            let lines: Vec<&str> = text.lines().collect();
            for (idx, line) in lines.iter().enumerate() {
                let trimmed = line.trim_start();
                if trimmed.starts_with("//") || trimmed.starts_with('*') {
                    continue;
                }
                if line.contains("__builtin_") || line.contains("__asm__") {
                    // Verify an enclosing preprocessor guard within 25 lines above excludes native _MSC_VER.
                    let win_start = idx.saturating_sub(25);
                    let window = lines[win_start..=idx].join("
");
                    let guarded = window.contains("_MSC_VER")
                        || window.contains("__GNUC__")
                        || window.contains("__clang__")
                        || window.contains("__linux__")
                        || window.contains("__aarch64__");
                    assert!(
                        guarded,
                        "unguarded GNU builtin / inline asm on MSVC-compiled TU {}:{}: {}",
                        path.display(),
                        idx + 1,
                        line
                    );
                }
            }
        }
    }
    assert!(checked_files >= 40, "expected >= 40 C/C++ files scanned, got {checked_files}");
}
