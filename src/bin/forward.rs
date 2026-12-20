use gpt2::Gpt2;
use memmap2::MmapOptions;
use ndarray::{Axis, s};
use safetensors::SafeTensors;
use std::fs::File;

fn main() {
    let filename = "model.safetensors";
    let file = File::open(filename).unwrap();
    let buffer = unsafe { MmapOptions::new().map(&file).unwrap() };
    let tensors = SafeTensors::deserialize(&buffer).unwrap();

    let gpt2 = Gpt2::new(&tensors);
    let x = gpt2.sample("Hello World");

    println!("{:?}", x)
}
