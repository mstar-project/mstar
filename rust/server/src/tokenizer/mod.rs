//! The checkpoint's tokenizer: what encodes a prompt the server renders to ids
//! and writes a reply's ids as bytes ([`ByteTable`]), off the GIL.
//!
//! The modules below are vLLM's `vllm-tokenizer` crate (`rust/src/tokenizer`
//! at vLLM 01aeb8a5, Apache-2.0, copyright contributors to the vLLM project;
//! each file keeps its SPDX header), ported as is but for what the server
//! never calls. What differs here:
//! - `crate::` paths name this module, as the crate root is the server's;
//! - logs go to stderr as the server's own do, where vLLM's go through `tracing`;
//! - the tiktoken, tekken and `--skip-tokenizer-init` backends are left out: no
//!   checkpoint M* serves ships a tiktoken or tekken file, and the server
//!   never runs without the tokenizer of a model it renders for;
//! - decoding is left out (`decode`, `decode_token`, the incremental
//!   `DecodeStream` with its token attribution, `decode_byte_level`), with
//!   special-id lookups. The server joins byte-level replies from their
//!   ids ([`ByteTable`]). For other decoders the model keeps writing text.
//! - Inkling encodes payloads with the base vocabulary alone. Matching added
//!   tokens is only needed to check the distinction in tests.
//!
//! [`load`] reads `tokenizer.json` (plus `tokenizer_config.json`'s extra added
//! tokens) with fastokens and falls back to Hugging Face `tokenizers` with
//! a warning for a file fastokens refuses.
//!
//! Memory: fastokens caches the ids of the pieces it has seen per thread, each
//! cache capped by a constant (fastokens 0.3.7, `models/bpe.rs`: a pretoken
//! table of at most 2^21 entries, a long-piece arena of 32 MiB, a flat cache of
//! 2^16 slots) and one shared cache of 64 shards that clears at 3/4 load. So
//! the bound is per thread: the threads that encode bound the memory.

use std::path::Path;
use std::sync::Arc;

mod byte_level_decode;
mod checkpoint_json;
#[macro_use]
mod error;
mod hf;

pub use checkpoint_json::parse_checkpoint_json;
pub use error::{Result, TokenizerError};
pub use hf::HuggingFaceTokenizer;

pub trait Tokenizer: Send + Sync {
    /// Encode payload text without matching any added or control tokens.
    fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>>;

    /// Compare payload encoding against the tokenizer's normal token matching.
    #[cfg(test)]
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>>;

    /// Convert one token string into a token ID, returning `None` if the token
    /// is not in the tokenizer vocabulary.
    fn token_to_id(&self, token: &str) -> Option<u32>;

    /// Return the vocabulary size. Backends that cannot report it fall back to
    /// `usize::MAX`, an effectively unbounded value used only by test stubs.
    fn vocab_size(&self) -> usize {
        usize::MAX
    }
}

pub type DynTokenizer = Arc<dyn Tokenizer>;

/// The tokenizer of the checkpoint in `dir`: its `tokenizer.json`, through
/// fastokens, or through `tokenizers` if fastokens refuses the file
/// ([`HuggingFaceTokenizer::new`] says so on stderr).
pub fn load(dir: &Path) -> Result<Arc<HuggingFaceTokenizer>> {
    HuggingFaceTokenizer::new(&dir.join("tokenizer.json")).map(Arc::new)
}

/// The bytes each token id decodes to, for a tokenizer whose decoder is
/// byte-level alone ([`HuggingFaceTokenizer::byte_table`]): what the server
/// writes for a reply the model sends as ids. A reply's bytes are its ids'
/// bytes in order, so they join to `decode(ids, false)` but for the ids the
/// model's text leaves out (`prompt::Facts::reply_drops`), as the bytes the
/// Python data worker writes do (`ByteLevelDetokenizer`); a character split
/// across ids is whole once the reply's text chunks join (`utf8::Utf8Stream`).
/// One lookup per id.
pub struct ByteTable {
    /// where each id's bytes end in `bytes`
    ends: Vec<u32>,
    bytes: Vec<u8>,
}

impl ByteTable {
    /// The table of `tokens`, each id's token string (None for an id the
    /// vocabulary skips, which writes nothing).
    pub(crate) fn new<S: AsRef<str>>(tokens: impl IntoIterator<Item = Option<S>>) -> Self {
        let mut bytes = Vec::new();
        let ends = tokens
            .into_iter()
            .map(|token| {
                if let Some(token) = token {
                    byte_level_decode::push_token_bytes(token.as_ref(), &mut bytes);
                }
                bytes.len() as u32
            })
            .collect();
        Self { ends, bytes }
    }

    /// The ids the table holds: `0..len`.
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// One u32 per vocabulary entry for the data worker's text byte counts.
    pub fn byte_lengths(&self) -> Vec<u8> {
        let mut start = 0;
        self.ends.iter().flat_map(|&end| {
            let len = end - start;
            start = end;
            len.to_le_bytes()
        }).collect()
    }

    /// The bytes of `ids` in order, appended to `out`; an id past the
    /// vocabulary adds none, as `decode` skips it.
    pub fn extend(&self, ids: impl IntoIterator<Item = u32>, out: &mut Vec<u8>) {
        for id in ids {
            let id = id as usize;
            if let Some(&end) = self.ends.get(id) {
                let start = if id == 0 { 0 } else { self.ends[id - 1] };
                out.extend_from_slice(&self.bytes[start as usize..end as usize]);
            }
        }
    }
}

/// A byte-level BPE with one token per byte and no merges, so every byte of a
/// multi-byte character is its own token, read by fastokens as a checkpoint's
/// `tokenizer.json` is; past a gap at 256, a special added token and a plain
/// one spelled with raw whitespace, which the byte map never writes.
#[cfg(test)]
pub(crate) fn byte_tok() -> Arc<HuggingFaceTokenizer> {
    use serde_json::json;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;

    let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let vocab: serde_json::Map<String, serde_json::Value> =
        alphabet.into_iter().enumerate().map(|(id, c)| (c.to_string(), json!(id))).collect();
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false
    });
    let added = |id: u32, content: &str, special: bool| {
        json!({
            "id": id, "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": false, "special": special
        })
    };
    let tokenizer = fastokens::Tokenizer::from_json(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [added(257, "<|end|>", true), added(258, "\n</x>", false)],
        "normalizer": null,
        "pre_tokenizer": byte_level,
        "post_processor": null,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": false, "vocab": vocab, "merges": []
        }
    }))
    .expect("a byte-level tokenizer.json");
    Arc::new(HuggingFaceTokenizer::from_fastokens_backend(tokenizer))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table writes a reply id by id as its text: each byte's token its
    /// byte, so a character split across ids is whole once they join, an added
    /// token its spelling, special or not, and an id in the gap or past the
    /// vocabulary nothing.
    #[test]
    fn a_replys_bytes_join_to_its_text() {
        let tok = byte_tok();
        let table = tok.byte_table(&[]).expect("byte-level");
        assert_eq!(table.len(), 259);
        let lengths = tok.byte_table(&[257]).unwrap().byte_lengths();
        assert_eq!(&lengths[255 * 4..], &[1u32, 0, 0, 5].map(u32::to_le_bytes).concat());
        let mut ids = tok.encode("a中😀b", false).unwrap();
        assert_eq!(ids.len(), 9);
        ids.extend([256, 257, 258, 9999]);
        let mut out = Vec::new();
        for &id in &ids {
            table.extend([id], &mut out);
        }
        assert_eq!(String::from_utf8(out).unwrap(), "a中😀b<|end|>\n</x>");
    }
}
