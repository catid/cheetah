use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[allow(dead_code)]
mod guard {
    include!("../build_env_guard.rs");
}

#[test]
fn rejects_unsafe_arm64_and_x86_env_overrides_including_cppflags() {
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
        // Astra R2 P0-3 demonstrated bypasses:
        (&[("CXXFLAGS", "-Xclang -target-feature -Xclang +sha3")], "Xclang space +sha3"),
        (&[("CXXFLAGS", "-Xclang=-target-feature -Xclang=+sha3")], "Xclang eq +sha3"),
        (&[("CXXFLAGS", "-Xclang -target-cpu -Xclang apple-m1")], "Xclang target-cpu"),
        (&[("CXXFLAGS", "-mllvm -unroll-threshold=400")], "mllvm"),
        (&[("CXXFLAGS", "--machine=avx2")], "--machine=avx2"),
        (&[("CXXFLAGS", "--machine-avx2")], "--machine-avx2"),
        (&[("CXXFLAGS", "--machine avx2")], "--machine space avx2"),
        (&[("CXXFLAGS", "--for-assembler=-msse2avx")], "--for-assembler=-msse2avx"),
        (&[("CXXFLAGS", "--for-assembler -msse2avx")], "--for-assembler space"),
        (&[("CXXFLAGS", "--config=/tmp/evil.cfg")], "--config="),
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
        (&[("CXXFLAGS", "@/tmp/injected_flags.rsp")], "@response-file"),
        (&[("CPPFLAGS", "-D__ARM_FEATURE_SHA3=1")], "macro spoof arm sha3"),
        (&[("CPPFLAGS", "-D__AVX2__=1")], "macro spoof avx2"),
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
            "CXX wrapper injected flags",
        ),
        (
            &[("CARGO_ENCODED_RUSTFLAGS", "-C\x1ftarget-feature=+sha3")],
            "CARGO_ENCODED_RUSTFLAGS +sha3",
        ),
        (
            &[("CARGO_ENCODED_RUSTFLAGS", "-Clinker-plugin-lto")],
            "CARGO_ENCODED_RUSTFLAGS linker-plugin-lto",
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
            "expected unsafe case [{label}] ({pairs:?}) to be rejected, but it passed"
        );
    }

    let safe_cases: &[(&[(&str, &str)], &str)] = &[
        (&[("CXXFLAGS", "-O3 -DNDEBUG -Wall -fno-omit-frame-pointer")], "standard O3"),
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

    // Prefer native/cross AArch64 g++, otherwise cross-compile via clang++ --target=aarch64-linux-gnu
    if let Some(aarch64_gxx) = find_executable(&["aarch64-linux-gnu-g++-13", "aarch64-linux-gnu-g++"]) {
        let base_out = Command::new(&aarch64_gxx)
            .args([
                "-O3",
                "-DNDEBUG",
                "-std=c++20",
                "-fno-exceptions",
                "-fno-rtti",
                "-march=armv8-a+simd+nosve+nocrypto+nosha3",
                "-I",
            ])
            .arg(repo_root.join("include"))
            .arg("-I")
            .arg(repo_root.join("src/internal"))
            .args(["-S", "-o", "-"])
            .arg(&neon_cpp)
            .output()
            .expect("compile baseline neon with aarch64 g++");
        assert!(
            base_out.status.success(),
            "aarch64 g++ baseline neon compile failed: {}",
            String::from_utf8_lossy(&base_out.stderr)
        );
        let base_asm = String::from_utf8_lossy(&base_out.stdout);
        assert!(base_asm.lines().count() > 1000, "unexpectedly short assembly output");
        assert_eq!(
            count_arm64_eor3_in_asm(&base_asm),
            0,
            "baseline ARMv8.0-A NEON emitted forbidden eor3 instructions"
        );
        return;
    }

    let clangxx = find_executable(&["clang++-20", "clang++-19", "clang++-18", "clang++"])
        .expect("neither aarch64-linux-gnu-g++ nor clang++ available for ARM64 baseline isolation test");

    let stub_dir = std::env::temp_dir().join(format!("cheetah_arm64_stub_{}", std::process::id()));
    let gnu_dir = stub_dir.join("gnu");
    fs::create_dir_all(&gnu_dir).expect("mkdir temp gnu stub dir");
    fs::write(gnu_dir.join("stubs-32.h"), b"/* stub for cross -S syntax/codegen test */\n")
        .expect("write stubs-32.h");

    let mut isystem_args: Vec<String> = vec![
        "-isystem".to_string(),
        stub_dir.to_string_lossy().into_owned(),
    ];
    if let Some(ver) = newest_host_libstdcxx_ver() {
        let p1 = format!("/usr/include/c++/{ver}");
        let p2 = format!("/usr/include/x86_64-linux-gnu/c++/{ver}");
        let p3 = format!("/usr/include/aarch64-linux-gnu/c++/{ver}");
        for p in [p1, p3, p2] {
            if Path::new(&p).is_dir() {
                isystem_args.push("-isystem".to_string());
                isystem_args.push(p);
            }
        }
    }
    for sys in ["/usr/include/aarch64-linux-gnu", "/usr/include/x86_64-linux-gnu", "/usr/include"] {
        if Path::new(sys).is_dir() {
            isystem_args.push("-isystem".to_string());
            isystem_args.push(sys.to_string());
        }
    }

    let run_clang_arm64 = |extra_flags: &[&str]| -> String {
        let out = Command::new(&clangxx)
            .args([
                "--target=aarch64-linux-gnu",
                "-O3",
                "-DNDEBUG",
                "-std=c++20",
                "-fno-exceptions",
                "-fno-rtti",
                "-march=armv8-a+simd+nosve+nocrypto+nosha3",
            ])
            .args(&isystem_args)
            .arg("-I")
            .arg(repo_root.join("include"))
            .arg("-I")
            .arg(repo_root.join("src/internal"))
            .args(extra_flags)
            .args(["-S", "-o", "-"])
            .arg(&neon_cpp)
            .output()
            .expect("invoke clang++ --target=aarch64-linux-gnu");
        assert!(
            out.status.success(),
            "clang++ --target=aarch64-linux-gnu failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    };

    let base_asm = run_clang_arm64(&[]);
    let leak_asm = run_clang_arm64(&["-Xclang", "-target-feature", "-Xclang", "+sha3"]);
    let _ = fs::remove_dir_all(&stub_dir);

    assert!(base_asm.lines().count() > 1000, "unexpectedly short ARM64 assembly");
    let base_eor3 = count_arm64_eor3_in_asm(&base_asm);
    let leak_eor3 = count_arm64_eor3_in_asm(&leak_asm);
    assert_eq!(
        base_eor3, 0,
        "baseline ARMv8.0-A NEON emitted {base_eor3} forbidden eor3 instructions"
    );
    assert!(
        leak_eor3 > 0,
        "positive control (-Xclang +sha3) should emit eor3 instructions (got 0)"
    );
}
