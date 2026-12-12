use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn watch_tree(dir: &Path) {
    if !dir.exists() {
        return;
    }
    println!("cargo:rerun-if-changed={}", dir.display());
    if let Ok(entries) = fs::read_dir(dir) {
        let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.is_dir() {
                watch_tree(&p);
            } else {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }
}

fn non_empty_env(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn resolve_parallelism() -> String {
    if let Some(raw) = non_empty_env("CMAKE_BUILD_PARALLEL_LEVEL") {
        if raw.parse::<usize>().map(|n| n > 0).unwrap_or(false) {
            return raw;
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().to_string())
        .unwrap_or_else(|_| "4".to_string())
}

fn find_built_archive_dir(build_dir: &Path) -> PathBuf {
    let rel_dir = build_dir.join("Release");
    if rel_dir.join("cheetah.lib").is_file() || rel_dir.join("libcheetah.a").is_file() {
        return rel_dir;
    }
    if build_dir.join("cheetah.lib").is_file() || build_dir.join("libcheetah.a").is_file() {
        return build_dir.to_path_buf();
    }
    panic!(
        "libcheetah static archive not found in {} or {}",
        build_dir.display(),
        rel_dir.display()
    );
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("examples/rust must live inside cheetah repo")
        .to_path_buf();

    println!(
        "cargo:rerun-if-changed={}",
        repo_root.join("CMakeLists.txt").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        repo_root.join("include/cheetah.h").display()
    );
    watch_tree(&repo_root.join("cmake"));
    watch_tree(&repo_root.join("src"));

    for var in [
        "CHEETAH_LIB_DIR",
        "CMAKE_TOOLCHAIN_FILE",
        "CMAKE_GENERATOR",
        "CMAKE_BUILD_PARALLEL_LEVEL",
        "CMAKE_OSX_ARCHITECTURES",
        "CC",
        "CXX",
        "CFLAGS",
        "CXXFLAGS",
        "LDFLAGS",
        "HOST",
        "TARGET",
        "CARGO_CFG_TARGET_OS",
        "CARGO_CFG_TARGET_ARCH",
        "CARGO_CFG_TARGET_ENV",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let host = env::var("HOST").unwrap_or_default();
    let target = env::var("TARGET").unwrap_or_default();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let is_cross = !host.is_empty() && !target.is_empty() && host != target;

    let lib_dir = if let Some(prebuilt) = non_empty_env("CHEETAH_LIB_DIR") {
        let p = PathBuf::from(&prebuilt);
        assert!(
            p.is_dir(),
            "CHEETAH_LIB_DIR={} does not exist or is not a directory",
            p.display()
        );
        let static_unix = p.join("libcheetah.a");
        let static_win = p.join("cheetah.lib");
        if static_unix.is_file() {
            println!("cargo:rerun-if-changed={}", static_unix.display());
        } else if static_win.is_file() {
            println!("cargo:rerun-if-changed={}", static_win.display());
        } else {
            println!("cargo:rerun-if-changed={}", p.display());
        }
        p
    } else {
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
        let target_tag = if target.is_empty() { "host" } else { target.as_str() };
        let build_dir = out_dir.join(format!("cheetah_cmake_build_{target_tag}"));

        let mut cfg = Command::new("cmake");
        cfg.args([
            "-S",
            repo_root
                .to_str()
                .expect("repo_root path must be valid UTF-8"),
            "-B",
            build_dir
                .to_str()
                .expect("build_dir path must be valid UTF-8"),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=OFF",
            "-DCHEETAH_BUILD_CLI=OFF",
            "-DCHEETAH_BUILD_TESTS=OFF",
            "-DCHEETAH_BUILD_EXAMPLES=OFF",
        ]);

        let toolchain = non_empty_env("CMAKE_TOOLCHAIN_FILE");
        if let Some(ref tc) = toolchain {
            cfg.arg(format!("-DCMAKE_TOOLCHAIN_FILE={tc}"));
        }
        if let Some(osx_arches) = non_empty_env("CMAKE_OSX_ARCHITECTURES") {
            cfg.arg(format!("-DCMAKE_OSX_ARCHITECTURES={osx_arches}"));
        }

        if is_cross && toolchain.is_none() {
            if target_os == "macos" && host.contains("apple-darwin") {
                let osx_arch = match target_arch.as_str() {
                    "aarch64" => "arm64",
                    "x86_64" => "x86_64",
                    other => panic!(
                        "unsupported macOS cross-target architecture '{other}'; set CHEETAH_LIB_DIR or CMAKE_TOOLCHAIN_FILE"
                    ),
                };
                if non_empty_env("CMAKE_OSX_ARCHITECTURES").is_none() {
                    cfg.arg(format!("-DCMAKE_OSX_ARCHITECTURES={osx_arch}"));
                }
            } else if target_os == "windows"
                && target_env == "msvc"
                && host.contains("windows")
                && non_empty_env("CMAKE_GENERATOR")
                    .map(|g| g.starts_with("Visual Studio"))
                    .unwrap_or(true)
            {
                let vs_arch = match target_arch.as_str() {
                    "aarch64" => "ARM64",
                    "x86_64" => "x64",
                    "x86" => "Win32",
                    other => panic!(
                        "unsupported Windows MSVC cross-target architecture '{other}'; set CHEETAH_LIB_DIR or CMAKE_TOOLCHAIN_FILE"
                    ),
                };
                cfg.args(["-A", vs_arch]);
            } else {
                panic!(
                    "cross-compiling Cheetah-RS from host '{host}' to target '{target}' requires either \
                     CHEETAH_LIB_DIR pointing to a prebuilt target libcheetah archive or \
                     CMAKE_TOOLCHAIN_FILE pointing to a target CMake toolchain file"
                );
            }
        }

        let status = cfg
            .status()
            .expect("failed to invoke cmake; install CMake or set CHEETAH_LIB_DIR");
        assert!(status.success(), "cmake configure failed");

        let jobs = resolve_parallelism();
        let status = Command::new("cmake")
            .args([
                "--build",
                build_dir.to_str().unwrap(),
                "--config",
                "Release",
                "--target",
                "cheetah",
                "-j",
                &jobs,
            ])
            .status()
            .expect("failed to invoke cmake --build");
        assert!(status.success(), "cmake build failed");

        find_built_archive_dir(&build_dir)
    };

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=cheetah");

    // Link the target's C++ runtime library according to both OS and ABI environment (BUG-16).
    match (target_os.as_str(), target_env.as_str()) {
        ("macos" | "ios", _) => {
            println!("cargo:rustc-link-lib=c++");
        }
        ("freebsd" | "openbsd" | "netbsd" | "dragonfly", _) => {
            println!("cargo:rustc-link-lib=c++");
            println!("cargo:rustc-link-lib=pthread");
            println!("cargo:rustc-link-lib=m");
        }
        ("windows", "msvc") => {
            // MSVC links C++ runtime symbols through the MSVC CRT toolchain.
        }
        ("windows", "gnu") => {
            println!("cargo:rustc-link-lib=stdc++");
        }
        ("windows", _) => {
            println!("cargo:rustc-link-lib=c++");
        }
        ("android", _) => {
            println!("cargo:rustc-link-lib=c++_shared");
            println!("cargo:rustc-link-lib=m");
        }
        _ => {
            println!("cargo:rustc-link-lib=stdc++");
            println!("cargo:rustc-link-lib=pthread");
            println!("cargo:rustc-link-lib=m");
        }
    }
}
