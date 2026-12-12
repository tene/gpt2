use memmap2::MmapOptions;
use ndarray::{Array, Array1, Array2};
use safetensors::{
    SafeTensors,
    tensor::{Dtype, TensorView},
};
use std::fs::File;

/// GPT-2's "Conv1D": a linear layer with weight stored [in, out], so y = x·W + b
#[derive(Debug)]
struct Linear {
    weight: Array2<f32>, // [in, out]
    bias: Array1<f32>,   // [out]
}

impl Linear {
    fn load(tensors: &SafeTensors, prefix: &str) -> Self {
        let weight = load_arr2(tensors, &format!("{}.weight", prefix));
        let bias = load_arr1(tensors, &format!("{}.bias", prefix));
        Self { weight, bias }
    }
}

#[derive(Debug)]
struct LayerNorm {
    weight: Array1<f32>, // [768] (aka gamma)
    bias: Array1<f32>,   // [768] (aka beta)
}

impl LayerNorm {
    fn load(tensors: &SafeTensors, prefix: &str) -> Self {
        let weight = load_arr1(tensors, &format!("{}.weight", prefix));
        let bias = load_arr1(tensors, &format!("{}.bias", prefix));
        Self { weight, bias }
    }
}

#[derive(Debug)]
struct Attention {
    c_attn: Linear, // 768 -> 2304 (Q, K, V fused)
    c_proj: Linear, // 768 -> 768
}

impl Attention {
    fn load(tensors: &SafeTensors, prefix: &str) -> Self {
        let c_attn = Linear::load(tensors, &format!("{}.attn.c_attn", prefix));
        let c_proj = Linear::load(tensors, &format!("{}.attn.c_proj", prefix));
        Self { c_attn, c_proj }
    }
}

#[derive(Debug)]
struct Mlp {
    c_fc: Linear,   // 768 -> 3072
    c_proj: Linear, // 3072 -> 768
}

impl Mlp {
    fn load(tensors: &SafeTensors, prefix: &str) -> Self {
        let c_fc = Linear::load(tensors, &format!("{}.mlp.c_fc", prefix));
        let c_proj = Linear::load(tensors, &format!("{}.mlp.c_proj", prefix));
        Self { c_fc, c_proj }
    }
}

#[derive(Debug)]
struct Block {
    ln_1: LayerNorm,
    ln_2: LayerNorm,
    attn: Attention,
    mlp: Mlp,
}

impl Block {
    fn load(tensors: &SafeTensors, prefix: &str) -> Self {
        let ln_1 = LayerNorm::load(tensors, &format!("{}.ln_1", prefix));
        let ln_2 = LayerNorm::load(tensors, &format!("{}.ln_2", prefix));
        let attn = Attention::load(tensors, prefix);
        let mlp = Mlp::load(tensors, prefix);
        Self {
            ln_1,
            ln_2,
            attn,
            mlp,
        }
    }
}

#[derive(Debug)]
struct Gpt2 {
    wte: Array2<f32>,
    wpe: Array2<f32>,
    blocks: Vec<Block>,
    ln_f: LayerNorm,
}

impl Gpt2 {
    fn new(tensors: &SafeTensors) -> Self {
        let wte = load_arr2(tensors, "wte.weight");
        let wpe = load_arr2(tensors, "wpe.weight");
        let ln_f = LayerNorm::load(tensors, "ln_f");
        let blocks: Vec<Block> = (0..12)
            .map(|i| Block::load(tensors, &format!("h.{}", i)))
            .collect();
        Self {
            wte,
            wpe,
            blocks,
            ln_f,
        }
    }
}

fn load_bytes_shape(tensor: TensorView<'_>) -> (Vec<f32>, Vec<usize>) {
    assert_eq!(tensor.dtype(), Dtype::F32);

    let vec_f32 = tensor
        .data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect::<Vec<f32>>();

    return (vec_f32, tensor.shape().into());
}

fn load_arr1(tensors: &SafeTensors, name: &str) -> Array1<f32> {
    let tensor = tensors.tensor(name).unwrap();

    let (vec_f32, shape) = load_bytes_shape(tensor);

    assert_eq!(shape.len(), 1);

    let arr = Array::from_vec(vec_f32);
    return arr;
}

fn load_arr2(tensors: &SafeTensors, name: &str) -> Array2<f32> {
    let tensor = tensors.tensor(name).unwrap();

    let (vec_f32, shape) = load_bytes_shape(tensor);

    assert_eq!(shape.len(), 2);

    let arr = Array::from_shape_vec((shape[0], shape[1]), vec_f32).unwrap();
    return arr;
}

fn main() {
    let filename = "model.safetensors";
    let file = File::open(filename).unwrap();
    let buffer = unsafe { MmapOptions::new().map(&file).unwrap() };
    let tensors = SafeTensors::deserialize(&buffer).unwrap();

    let gpt2 = Gpt2::new(&tensors);

    println!("{:?}", gpt2)
}
