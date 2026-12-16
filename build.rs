fn main() {
    println!("cargo:rerun-if-changed=assets/icon.ico");
    #[cfg(windows)]
    if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico")
            .set("ProductName", "JawShift")
            .set(
                "FileDescription",
                "Explore jaw movements in 3D from a binary bone volume",
            )
            .set("OriginalFilename", "jawshift.exe")
            .set("InternalName", "jawshift")
            .set("LegalCopyright", "Copyright David Kaufmann");
        res.compile()
            .expect("failed to compile Windows icon and version resources");
    }
}
