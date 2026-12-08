use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn watch_tree(dir: &Path) {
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
    watch_tree(&repo_root.join("src"));
    println!("cargo:rerun-if-env-changed=CHEETAH_LIB_DIR");

    let lib_dir = if let Ok(prebuilt) = env::var("CHEETAH_LIB_DIR") {
        let p = PathBuf::from(prebuilt);
        println!("cargo:rerun-if-changed={}", p.display());
        p
    } else {
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
        let build_dir = out_dir.join("cheetah_cmake_build");

        let status = Command::new("cmake")
            .args([
                "-S",
                repo_root.to_str().unwrap(),
                "-B",
                build_dir.to_str().unwrap(),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_SHARED_LIBS=OFF",
                "-DCHEETAH_BUILD_CLI=OFF",
                "-DCHEETAH_BUILD_TESTS=OFF",
                "-DCHEETAH_BUILD_EXAMPLES=OFF",
            ])
            .status()
            .expect("failed to invoke cmake; install CMake or set CHEETAH_LIB_DIR");
        assert!(status.success(), "cmake configure failed");

        let jobs = std::thread::available_parallelism()
            .map(|n| n.get().to_string())
            .unwrap_or_else(|_| "4".to_string());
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

        let rel_dir = build_dir.join("Release");
        if rel_dir.join("cheetah.lib").is_file() || rel_dir.join("libcheetah.a").is_file() {
            rel_dir
        } else {
            build_dir
        }
    };

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=cheetah");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "macos" => {
            println!("cargo:rustc-link-lib=c++");
        }
        "windows" => {}
        _ => {
            println!("cargo:rustc-link-lib=stdc++");
            println!("cargo:rustc-link-lib=pthread");
            println!("cargo:rustc-link-lib=m");
        }
    }
}
