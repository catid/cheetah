use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;

#[allow(dead_code)]
mod guard {
    include!("../build_env_guard.rs");
}

#[test]
fn rejects_unsafe_arm64_and_x86_env_overrides_including_cppflags() {
    let target = "aarch64-unknown-linux-gnu";
    let host = Some("aarch64-unknown-linux-gnu");
    let bad_cases = [
        ("CXXFLAGS", "-O3 -march=armv8.2-a+sha3"),
        ("CPPFLAGS", "-march=armv8.2-a+sha3"),
        ("TARGET_CPPFLAGS", "-mcpu=apple-m1"),
        ("CXXFLAGS_aarch64_unknown_linux_gnu", "-mcpu=neoverse-v2"),
        ("CPPFLAGS_aarch64-unknown-linux-gnu", "-march=armv9-a"),
        ("HOST_CXXFLAGS", "-msve2"),
        ("CFLAGS", "-msha3"),
        ("CXXFLAGS", "-mcrypto"),
        ("CXXFLAGS", "/clang:-march=armv8.2-a+sha3"),
        ("CXXFLAGS", "-Xarch_arm64 -march=armv8.2-a+sha3"),
        ("CXXFLAGS", "-march armv8.2-a+sha3"),
        ("CXXFLAGS", "-mcpu apple-m4"),
        ("CXXFLAGS", "-flto=thin"),
        ("CXXFLAGS", "-mavx2"),
    ];
    for (var, val) in bad_cases {
        let mut m = HashMap::new();
        m.insert(var.to_string(), val.to_string());
        let hit = guard::find_first_unsafe_env_flag(target, host, |k| m.get(k).cloned());
        assert!(
            hit.is_some(),
            "expected ({var}={val}) to be rejected, but it passed"
        );
    }

    let safe_cases = [
        ("CXXFLAGS", "-O3 -DNDEBUG -Wall"),
        ("CPPFLAGS", "-D_FORTIFY_SOURCE=2"),
        ("CXXFLAGS", "-march=armv8-a+simd+nosve+nocrypto+nosha3 -mcpu=generic+nosve+nocrypto+nosha3"),
        ("CFLAGS", "-march=x86-64"),
    ];
    for (var, val) in safe_cases {
        let mut m = HashMap::new();
        m.insert(var.to_string(), val.to_string());
        let hit = guard::find_first_unsafe_env_flag(target, host, |k| m.get(k).cloned());
        assert!(
            hit.is_none(),
            "expected safe ({var}={val}) to pass, got {hit:?}"
        );
    }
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
    if !neon_cpp.is_file() {
        return;
    }
    let cxx = ["aarch64-linux-gnu-g++-13", "aarch64-linux-gnu-g++"]
        .into_iter()
        .find(|bin| {
            Command::new(bin)
                .arg("--version")
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false)
        });
    let Some(cxx_bin) = cxx else {
        return;
    };

    let base_out = Command::new(cxx_bin)
        .args([
            "-O3",
            "-DNDEBUG",
            "-std=c++20",
            "-fno-exceptions",
            "-march=armv8-a+simd+nosve+nocrypto+nosha3",
            "-I",
        ])
        .arg(repo_root.join("include"))
        .arg("-I")
        .arg(repo_root.join("src/internal"))
        .arg("-S")
        .arg("-o")
        .arg("-")
        .arg(&neon_cpp)
        .output()
        .expect("compile baseline neon");
    assert!(base_out.status.success(), "baseline neon compile failed");
    let base_asm = String::from_utf8_lossy(&base_out.stdout);
    let eor3_cnt = base_asm
        .lines()
        .filter(|l| l.trim_start().starts_with("eor3	") || l.trim_start().starts_with("eor3 "))
        .count();
    assert_eq!(eor3_cnt, 0, "baseline ARMv8.0-A NEON emitted {eor3_cnt} eor3 instructions");
}
