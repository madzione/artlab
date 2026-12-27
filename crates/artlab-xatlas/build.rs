fn main() {
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .define("NDEBUG", None)
        // xatlas prints warnings and asserts to stdout; the caller reports what matters.
        .define("XA_PRINT(...)", Some(""))
        .define("XA_PRINT_WARNING(...)", Some(""))
        .warnings(false)
        .file("vendor/xatlas.cpp")
        .file("vendor/wrapper.cpp")
        .include("vendor")
        .compile("xatlas");
    println!("cargo:rerun-if-changed=vendor/wrapper.cpp");
    println!("cargo:rerun-if-changed=vendor/xatlas.cpp");
    println!("cargo:rerun-if-changed=vendor/xatlas.h");
}
