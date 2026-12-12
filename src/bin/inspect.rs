use memmap2::MmapOptions;
use safetensors::SafeTensors;
use std::fs::File;

fn main() {
    let filename = "model.safetensors";
    let file = File::open(filename).unwrap();
    let buffer = unsafe { MmapOptions::new().map(&file).unwrap() };
    let tensors = SafeTensors::deserialize(&buffer).unwrap();
    for (name, tensor) in tensors.iter() {
        println!("{}\n  {:?}\t{:?}", name, tensor.dtype(), tensor.shape());
    }
}
