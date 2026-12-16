//! GPT-2's byte-level BPE tokenizer, loaded from Hugging Face's `tokenizer.json`.
//!
//! Encoding happens in four steps:
//!
//! 1. Split out special tokens (`<|endoftext|>`) so they become a single id.
//! 2. Pre-tokenize: a regex chops the text into "words" such as `"Hello"`,
//!    `" world"` and `"!"`. A word keeps its leading space, and BPE never
//!    merges across two words.
//! 3. Byte-level mapping: each UTF-8 byte of a word becomes one printable
//!    char (a space becomes `Ġ`, a newline `Ċ`). Every vocab entry and merge
//!    is written in this alphabet, so all 256 byte values have a token and
//!    nothing is ever "unknown".
//! 4. BPE: start from one symbol per byte, then keep merging the adjacent pair
//!    with the lowest rank in `merges` (rank = line number, earlier = learned
//!    first = more common) until no adjacent pair is in the merge list. Each
//!    remaining symbol is looked up in `vocab` to get its id.
//!
//! Decoding is the reverse: ids -> vocab strings -> chars -> bytes -> UTF-8.

use fancy_regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

/// GPT-2's pre-tokenizer pattern. `\s+(?!\S)` takes a run of whitespace but
/// leaves its last space to start the next word, so `"a   b"` splits as
/// `"a"`, `"  "`, `" b"`. The look-ahead is why we need `fancy_regex`: the
/// plain `regex` crate doesn't support it.
const PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

// ---- The parts of tokenizer.json we use ----

#[derive(Deserialize)]
struct TokenizerJson {
    added_tokens: Vec<AddedToken>,
    model: BpeJson,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct BpeJson {
    vocab: HashMap<String, u32>,
    merges: Vec<Merge>,
}

/// Older files write a merge as `"Ġ t"`, newer ones as `["Ġ", "t"]`.
#[derive(Deserialize)]
#[serde(untagged)]
enum Merge {
    Joined(String),
    Pair(String, String),
}

impl Merge {
    fn into_pair(self) -> (String, String) {
        match self {
            Merge::Pair(a, b) => (a, b),
            Merge::Joined(s) => {
                let (a, b) = s.split_once(' ').expect("merge without a space");
                (a.to_string(), b.to_string())
            }
        }
    }
}

// ---- The tokenizer ----

pub struct Tokenizer {
    /// token string (in the byte-level alphabet) -> id
    encoder: HashMap<String, u32>,
    /// id -> token string
    decoder: Vec<String>,
    /// (left, right) -> rank; lower rank merges first
    merge_ranks: HashMap<(String, String), usize>,
    /// special token text -> id, e.g. "<|endoftext|>" -> 50256
    special: Vec<(String, u32)>,
    /// byte -> printable char
    byte_to_char: [char; 256],
    /// printable char -> byte
    char_to_byte: HashMap<char, u8>,
    pre_tokenizer: Regex,
}

impl Tokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Self {
        let text = std::fs::read_to_string(path).expect("read tokenizer.json");
        let json: TokenizerJson = serde_json::from_str(&text).expect("parse tokenizer.json");

        let mut encoder = json.model.vocab;
        let special: Vec<(String, u32)> = json
            .added_tokens
            .into_iter()
            .map(|t| (t.content, t.id))
            .collect();
        // <|endoftext|> is in GPT-2's vocab already, but be safe.
        for (s, id) in &special {
            encoder.insert(s.clone(), *id);
        }

        let mut decoder = vec![String::new(); encoder.len()];
        for (s, &id) in &encoder {
            decoder[id as usize] = s.clone();
        }

        let merge_ranks = json
            .model
            .merges
            .into_iter()
            .enumerate()
            .map(|(rank, m)| (m.into_pair(), rank))
            .collect();

        let byte_to_char = bytes_to_unicode();
        let char_to_byte = byte_to_char
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();

        Self {
            encoder,
            decoder,
            merge_ranks,
            special,
            byte_to_char,
            char_to_byte,
            pre_tokenizer: Regex::new(PATTERN).unwrap(),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    /// Id of a special token such as `"<|endoftext|>"`.
    pub fn special_id(&self, text: &str) -> Option<u32> {
        self.special.iter().find(|(s, _)| s == text).map(|&(_, id)| id)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        // Step 1: peel off special tokens, encoding the ordinary text between them.
        while let Some((pos, s, id)) = self.find_special(rest) {
            self.encode_ordinary(&rest[..pos], &mut ids);
            ids.push(id);
            rest = &rest[pos + s.len()..];
        }
        self.encode_ordinary(rest, &mut ids);
        ids
    }

    /// The earliest special token in `text`, if any.
    fn find_special<'a>(&'a self, text: &str) -> Option<(usize, &'a str, u32)> {
        self.special
            .iter()
            .filter_map(|(s, id)| text.find(s.as_str()).map(|pos| (pos, s.as_str(), *id)))
            .min_by_key(|&(pos, _, _)| pos)
    }

    fn encode_ordinary(&self, text: &str, ids: &mut Vec<u32>) {
        // Step 2: pre-tokenize into words.
        for word in self.pre_tokenizer.find_iter(text) {
            let word = word.expect("regex error").as_str();
            // Step 3: bytes -> printable chars, one symbol per byte.
            let symbols: Vec<String> = word
                .bytes()
                .map(|b| self.byte_to_char[b as usize].to_string())
                .collect();
            // Step 4: merge, then look up ids.
            for sym in self.bpe(symbols) {
                ids.push(self.encoder[&sym]);
            }
        }
    }

    /// Repeatedly merge the best-ranked adjacent pair until none can merge.
    fn bpe(&self, mut symbols: Vec<String>) -> Vec<String> {
        loop {
            // Find the adjacent pair with the lowest merge rank.
            let best = symbols
                .windows(2)
                .filter_map(|w| self.merge_ranks.get(&(w[0].clone(), w[1].clone())))
                .min();
            let Some(&rank) = best else { break };

            // Merge every occurrence of that pair, left to right.
            let mut merged = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len()
                    && self.merge_ranks.get(&(symbols[i].clone(), symbols[i + 1].clone()))
                        == Some(&rank)
                {
                    merged.push(format!("{}{}", symbols[i], symbols[i + 1]));
                    i += 2;
                } else {
                    merged.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = merged;
        }
        symbols
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let tok = &self.decoder[id as usize];
            if self.special.iter().any(|&(_, sid)| sid == id) {
                // Special tokens are stored as plain text, not byte-level chars.
                bytes.extend_from_slice(tok.as_bytes());
            } else {
                bytes.extend(tok.chars().map(|c| self.char_to_byte[&c]));
            }
        }
        // A token can end in the middle of a multi-byte UTF-8 char, so a slice
        // of ids may not be valid UTF-8 on its own.
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The token's string as stored in the vocab (with `Ġ` for space etc.).
    pub fn token_str(&self, id: u32) -> &str {
        &self.decoder[id as usize]
    }
}

/// GPT-2's map from each byte to a printable unicode char.
///
/// The 188 bytes that are already printable (`!`..`~`, `¡`..`¬`, `®`..`ÿ`)
/// map to themselves. The other 68 (control chars, space, DEL, ...) map, in
/// order, to U+0100, U+0101, ... So space (0x20, the 33rd of them) becomes
/// U+0120 `Ġ`, and newline (0x0A) becomes U+010A `Ċ`.
fn bytes_to_unicode() -> [char; 256] {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..=255u8 {
        table[b as usize] = if printable(b) {
            b as char
        } else {
            let c = char::from_u32(next).unwrap();
            next += 1;
            c
        };
    }
    table
}
