use memmap2::MmapOptions;
use safetensors::SafeTensors;
use std::fs::File;

fn main() {
    let filename = "model.safetensors";
    let file = File::open(filename).unwrap();
    let buffer = unsafe { MmapOptions::new().map(&file).unwrap() };
    let tensors = SafeTensors::deserialize(&buffer).unwrap();
    let mut names = tensors.names();
    names.sort();
    for name in names {
        let tensor = tensors.tensor(name).unwrap();
        println!("{}\t{:?}\t{:?}", name, tensor.dtype(), tensor.shape());
    }
}
