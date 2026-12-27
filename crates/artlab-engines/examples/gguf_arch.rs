fn main() {
    for a in std::env::args().skip(1) {
        println!("{:?}\t{a}", artlab_engines::gguf::architecture(std::path::Path::new(&a)));
    }
}
