use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DEP_CHEETAH_LIB_DIR");
    if let Ok(lib_dir) = env::var("DEP_CHEETAH_LIB_DIR") {
        let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if !lib_dir.is_empty()
            && (target_os == "linux" || target_os == "freebsd" || target_os == "macos")
        {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
        }
    }
}
