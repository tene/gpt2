use gpt2::Gpt2;
use memmap2::MmapOptions;
use safetensors::SafeTensors;
use std::{
    fs::File,
    io::{Write, stdout},
};

fn main() {
    let filename = "model.safetensors";
    let file = File::open(filename).unwrap();
    let buffer = unsafe { MmapOptions::new().map(&file).unwrap() };
    let tensors = SafeTensors::deserialize(&buffer).unwrap();

    let gpt2 = Gpt2::new(&tensors);
    let mut input = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Hello world!\n".to_string());

    print!("{input}");
    loop {
        let next = gpt2.sample(&input);
        print!("{next}");
        stdout().flush().unwrap();
        input.push_str(&next);
    }
}
