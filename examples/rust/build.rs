use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("examples/rust must live inside cheetah repo")
        .to_path_buf();

    println!(
        "cargo:rerun-if-changed={}",
        repo_root.join("include/cheetah.h").display()
    );
    println!("cargo:rerun-if-env-changed=CHEETAH_LIB_DIR");

    let lib_dir = if let Ok(prebuilt) = env::var("CHEETAH_LIB_DIR") {
        PathBuf::from(prebuilt)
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
                "-DCHEETAH_BUILD_SHARED=OFF",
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
                "--target",
                "cheetah",
                "-j",
                &jobs,
            ])
            .status()
            .expect("failed to invoke cmake --build");
        assert!(status.success(), "cmake build failed");

        build_dir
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
