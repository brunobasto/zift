fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        // Objective-C++ shim that runs the embedding model on the Apple Neural
        // Engine via CoreML.
        cc::Build::new()
            .cpp(true)
            .file("src/embedding/coreml_shim.mm")
            .flag("-fobjc-arc")
            .flag("-fmodules")
            .compile("zift_coreml_shim");
        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rerun-if-changed=src/embedding/coreml_shim.mm");
    }
}
