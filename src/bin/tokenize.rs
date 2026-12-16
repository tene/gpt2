use gpt2::tokenizer::Tokenizer;

/// Usage: cargo run --bin tokenize -- "Hello world!"
/// Prints each token's id and vocab string, then decodes the ids back.
fn main() {
    let text = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Hello world! It's 2026.<|endoftext|>".to_string());

    let tok = Tokenizer::from_file("tokenizer.json");
    println!("vocab size: {}", tok.vocab_size());

    let ids = tok.encode(&text);
    for &id in &ids {
        println!("{id:>6}  {:?}", tok.token_str(id));
    }
    println!("ids: {ids:?}");

    let round_trip = tok.decode(&ids);
    println!("decoded: {round_trip:?}");
    assert_eq!(round_trip, text);
}
