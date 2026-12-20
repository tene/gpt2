pub mod tokenizer;
use std::f32::consts::FRAC_2_PI;

use tokenizer::Tokenizer;

use ndarray::{Array, Array1, Array2, Axis, s};
use safetensors::{
    SafeTensors,
    tensor::{Dtype, TensorView},
};

fn softmax(s: &Array2<f32>) -> Array2<f32> {
    let max = s
        .map_axis(Axis(1), |row| row.fold(f32::NEG_INFINITY, |a, &b| a.max(b)))
        .insert_axis(Axis(1));
    let exp = (s - &max).mapv(f32::exp);
    let sum = exp.sum_axis(Axis(1)).insert_axis(Axis(1));
    exp / &sum
}

/// GPT-2's "Conv1D": a linear layer with weight stored [in, out], so y = x·W + b
#[derive(Debug)]
pub struct Linear {
    pub weight: Array2<f32>, // [in, out]
    pub bias: Array1<f32>,   // [out]
}

impl Linear {
    pub fn load(tensors: &SafeTensors, prefix: &str) -> Self {
        let weight = load_arr2(tensors, &format!("{}.weight", prefix));
        let bias = load_arr1(tensors, &format!("{}.bias", prefix));
        assert_eq!(bias.len(), weight.ncols());
        Self { weight, bias }
    }
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        x.dot(&self.weight) + &self.bias
    }
}

#[derive(Debug)]
pub struct LayerNorm {
    pub weight: Array1<f32>, // [768] (aka gamma)
    pub bias: Array1<f32>,   // [768] (aka beta)
}

impl LayerNorm {
    pub fn load(tensors: &SafeTensors, prefix: &str) -> Self {
        let weight = load_arr1(tensors, &format!("{prefix}.weight"));
        let bias = load_arr1(tensors, &format!("{prefix}.bias"));
        Self { weight, bias }
    }

    // LN(x) = g ⊙ (x − μ)/√(σ² + 1e-5) + b,
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        let mean = x.mean_axis(Axis(1)).unwrap().insert_axis(Axis(1));
        let variance = x.var_axis(Axis(1), 0.0).insert_axis(Axis(1));
        let epsilon = 1e-5;
        let x = (x - mean) / (variance + epsilon).sqrt();
        let x = &self.weight * x;
        let x = x + &self.bias;
        x
    }
}

#[derive(Debug)]
pub struct Attention {
    pub c_attn: Linear, // 768 -> 2304 (Q, K, V fused)
    pub c_proj: Linear, // 768 -> 768
}

impl Attention {
    pub fn load(tensors: &SafeTensors, prefix: &str) -> Self {
        let c_attn = Linear::load(tensors, &format!("{prefix}.c_attn"));
        let c_proj = Linear::load(tensors, &format!("{prefix}.c_proj"));
        Self { c_attn, c_proj }
    }
    /*
    [Q K V] = a·c_attn.weight + c_attn.bias. The result is T×2304, and you split its columns into three T×768 pieces.
    Split each of Q, K and V into 12 heads, using columns 64h through 64h+63 for head h. For each head:
    • Scores S = Q_h K_hᵀ / √64, which is T×T. S[i][j] says how much token i cares about token j.
    • Causal mask: set S[i][j] = −∞ wherever j > i, so a token can't see the future.
    • Turn each row into weights with softmax: softmax(s)_j = e^(s_j − max s) / Σ_k e^(s_k − max s).
    • Output for this head: softmax(S)·V_h, which is T×64.
    Concatenate the 12 head outputs back into T×768, then apply c_proj (a Linear).
     */
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        let qkv = self.c_attn.forward(x);
        let qkv: Vec<Array2<f32>> = qkv
            .axis_chunks_iter(Axis(1), 768)
            .map(|x| x.into_owned())
            .collect();
        assert_eq!(qkv.len(), 3);
        let [q, k, v] = qkv.try_into().unwrap();
        let q: Vec<Array2<f32>> = q
            .axis_chunks_iter(Axis(1), 64)
            .map(|x| x.into_owned())
            .collect();
        let k: Vec<Array2<f32>> = k
            .axis_chunks_iter(Axis(1), 64)
            .map(|x| x.into_owned())
            .collect();
        let v: Vec<Array2<f32>> = v
            .axis_chunks_iter(Axis(1), 64)
            .map(|x| x.into_owned())
            .collect();
        let mut per_head: Vec<Array2<f32>> = Vec::new();
        for h in 0..(q.len()) {
            let (qh, kh, vh) = (&q[h], &k[h], &v[h]);
            let mut s = qh.dot(&kh.t()) / (64.0f32).sqrt();
            for ((i, j), item) in s.indexed_iter_mut() {
                if j > i {
                    *item = f32::NEG_INFINITY;
                }
            }
            let softmaxed = softmax(&s);
            per_head.push(softmaxed.dot(vh));
        }
        let head_views: Vec<_> = per_head.iter().map(|x| x.view()).collect();
        let all_heads = ndarray::concatenate(Axis(1), &head_views).unwrap();
        self.c_proj.forward(&all_heads)
    }
}

#[derive(Debug)]
pub struct Mlp {
    pub c_fc: Linear,   // 768 -> 3072
    pub c_proj: Linear, // 3072 -> 768
}

impl Mlp {
    pub fn load(tensors: &SafeTensors, prefix: &str) -> Self {
        let c_fc = Linear::load(tensors, &format!("{prefix}.c_fc"));
        let c_proj = Linear::load(tensors, &format!("{prefix}.c_proj"));
        Self { c_fc, c_proj }
    }
    // given m = LN₂(x):
    // h = GELU(m·c_fc + b), which is T×3072.
    // Then output h·mlp.c_proj + b, which is back to T×768.
    // GELU is the tanh form:
    // GELU(z) = 0.5·z·(1 + tanh(√(2/π)·(z + 0.044715·z³))).
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        fn gelu(z: &Array2<f32>) -> Array2<f32> {
            let sqrt_2_over_pi = FRAC_2_PI.sqrt();
            z.mapv(|v| {
                let inner = sqrt_2_over_pi * (v + 0.044715 * v.powi(3));
                0.5 * v * (1.0 + inner.tanh())
            })
        }
        let h = gelu(&self.c_fc.forward(x));
        self.c_proj.forward(&h)
    }
}

#[derive(Debug)]
pub struct Block {
    pub ln_1: LayerNorm,
    pub attn: Attention,
    pub ln_2: LayerNorm,
    pub mlp: Mlp,
}

impl Block {
    pub fn load(tensors: &SafeTensors, prefix: &str) -> Self {
        let ln_1 = LayerNorm::load(tensors, &format!("{prefix}.ln_1"));
        let ln_2 = LayerNorm::load(tensors, &format!("{prefix}.ln_2"));
        let attn = Attention::load(tensors, &format!("{prefix}.attn"));
        let mlp = Mlp::load(tensors, &format!("{prefix}.mlp"));
        Self {
            ln_1,
            attn,
            ln_2,
            mlp,
        }
    }

    // x ← x + Attn(LN₁(x))
    // x ← x + MLP(LN₂(x))
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        let x1 = self.ln_1.forward(x);
        let x = x + self.attn.forward(&x1);
        let x2 = self.ln_2.forward(&x);
        let x = x + self.mlp.forward(&x2);
        x
    }
}

#[derive(Debug)]
pub struct Gpt2 {
    pub wte: Array2<f32>,
    pub wpe: Array2<f32>,
    pub blocks: Vec<Block>,
    pub ln_f: LayerNorm,
}

impl Gpt2 {
    pub fn new(tensors: &SafeTensors) -> Self {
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
    pub fn sample(&self, input: &str) -> String {
        let tokenizer = Tokenizer::from_file("tokenizer.json");
        let ids: Vec<usize> = tokenizer
            .encode(input)
            .iter()
            .map(|&t| t as usize)
            .collect();
        let mut x = self.wte.select(Axis(0), &ids) + &self.wpe.slice(s![..ids.len(), ..]);
        for block in self.blocks.iter() {
            x = block.forward(&x);
        }
        // x ← LN_f(x), then logits = x·wteᵀ.
        let x = self.ln_f.forward(&x);
        let logits = x.dot(&self.wte.t());
        // The weights are tied, so the token embedding matrix is reused in reverse, and logits is T×50257.
        // Row t scores every possible next token after position t.
        // To generate text, take the last row, pick the largest value (or sample from its softmax), append that token, and run again.

        // Keep only the last row (1×50257): the scores for the token after the whole input.
        let last = logits.slice(s![-1.., ..]).to_owned();
        // Reuse softmax: it subtracts the row max before exp, so nothing overflows.
        let probs = softmax(&last);
        // Inverse-CDF sampling: draw r in [0, 1) and walk the running total of
        // probabilities until it passes r. Token i is picked with probability probs[i].
        let r: f32 = rand::random();
        let mut cumulative = 0.0;
        let mut next = probs.len() - 1; // if f32 rounding leaves the total just under r
        for (i, &p) in probs.iter().enumerate() {
            cumulative += p;
            if r < cumulative {
                next = i;
                break;
            }
        }
        tokenizer.decode(&[next as u32])
    }
}

fn load_bytes_shape(tensor: TensorView<'_>) -> (Vec<f32>, Vec<usize>) {
    assert_eq!(tensor.dtype(), Dtype::F32);

    let vec_f32 = tensor
        .data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect::<Vec<f32>>();

    (vec_f32, tensor.shape().into())
}

fn load_arr1(tensors: &SafeTensors, name: &str) -> Array1<f32> {
    let tensor = tensors
        .tensor(name)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));

    let (vec_f32, shape) = load_bytes_shape(tensor);

    assert_eq!(shape.len(), 1);

    Array::from_vec(vec_f32)
}

fn load_arr2(tensors: &SafeTensors, name: &str) -> Array2<f32> {
    let tensor = tensors
        .tensor(name)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));

    let (vec_f32, shape) = load_bytes_shape(tensor);

    assert_eq!(shape.len(), 2);

    Array::from_shape_vec((shape[0], shape[1]), vec_f32).unwrap()
}
