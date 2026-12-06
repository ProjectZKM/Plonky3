fn main() {
    if std::env::var_os("CARGO_FEATURE_GPU_GRIND").is_some() {
        println!("cargo:rerun-if-env-changed=ZKM_GRIND_LIB_DIR");
        let directory =
            std::env::var("ZKM_GRIND_LIB_DIR").expect("ZKM_GRIND_LIB_DIR must contain libzkmgrind");
        println!("cargo:rustc-link-search=native={directory}");
        println!("cargo:rustc-link-lib=dylib=zkmgrind");
    }
}
