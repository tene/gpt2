use memmap2::MmapOptions;
use ndarray::{Array, Array1, Array2};
use safetensors::{
    SafeTensors,
    tensor::{Dtype, TensorView},
};
use std::fs::File;

#[derive(Debug)]
struct Gpt2 {
    wte: Array2<f32>,
    wpe: Array2<f32>,
    ln_f_bias: Array1<f32>,
    ln_f_weight: Array1<f32>,
}

impl Gpt2 {
    fn new(tensors: &SafeTensors) -> Self {
        let wte = load_arr2(tensors, "wte.weight");
        let wpe = load_arr2(tensors, "wpe.weight");
        let ln_f_bias = load_arr1(tensors, "ln_f.bias");
        let ln_f_weight = load_arr1(tensors, "ln_f.weight");
        Self {
            wte,
            wpe,
            ln_f_bias,
            ln_f_weight,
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
