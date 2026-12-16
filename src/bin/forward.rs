use gpt2::{Gpt2, tokenizer::Tokenizer};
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
    let tokenizer = Tokenizer::from_file("tokenizer.json");
    let input = "Hello World";
    let ids: Vec<usize> = tokenizer
        .encode(input)
        .iter()
        .map(|&t| t as usize)
        .collect();
    let x = gpt2.wte.select(Axis(0), &ids) + &gpt2.wpe.slice(s![..ids.len(), ..]);

    println!("{:?}", x)
}
