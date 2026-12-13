// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashSet;
use std::path::Path;
use std::sync::LazyLock;

use fastokens::decoders::Decoder as FastokensDecoder;
use fastokens::{AddedTokenPolicy, Tokenizer as FastokensTokenizer};
use thiserror_ext::AsReport as _;
use tokenizers::{
    AddedVocabulary, Model as _, OffsetType, PreTokenizer as _, Tokenizer as HfTokenizer,
};
use crate::tokenizer::hf::added_tokens::load_tokenizer_json_with_extra_tokens;
use crate::tokenizer::{ByteTable, Result, Tokenizer};

mod added_tokens;

static EMPTY_HF_ADDED_VOCABULARY: LazyLock<AddedVocabulary> = LazyLock::new(AddedVocabulary::new);

enum Backend {
    Hf(Box<HfTokenizer>),
    Fastokens(Box<FastokensTokenizer>),
    /// Fastokens tokenizer whose decoder is pure GPT-2 byte-level, so a
    /// reply's text is its ids' bytes ([`HuggingFaceTokenizer::byte_table`]).
    FastokensByteLevel(Box<FastokensTokenizer>),
}

/// True if `dec` is effectively a single `ByteLevel` stage — one `ByteLevel`
/// leaf in a tree of `Sequence`s, where `Fuse` is a no-op for our purposes.
fn is_byte_level_only(dec: &FastokensDecoder) -> bool {
    fn count_byte_level(dec: &FastokensDecoder) -> Option<usize> {
        match dec {
            FastokensDecoder::ByteLevel(_) => Some(1),
            FastokensDecoder::Fuse => Some(0),
            FastokensDecoder::Sequence(steps) => steps.iter().map(count_byte_level).sum(),
            FastokensDecoder::ByteFallback(_)
            | FastokensDecoder::Replace(_)
            | FastokensDecoder::Strip { .. } => None,
        }
    }
    count_byte_level(dec) == Some(1)
}

/// Run `tokenizer`'s encode pipeline with `added_vocabulary` in place of its
/// own.
fn encode_hf_with_added_vocabulary(
    tokenizer: &HfTokenizer,
    added_vocabulary: &AddedVocabulary,
    text: &str,
    add_special_tokens: bool,
) -> tokenizers::Result<Vec<u32>> {
    let mut pretokenized = added_vocabulary.extract_and_normalize(tokenizer.get_normalizer(), text);

    if let Some(pre_tokenizer) = tokenizer.get_pre_tokenizer() {
        pre_tokenizer.pre_tokenize(&mut pretokenized)?;
    }
    pretokenized.tokenize(|normalized| tokenizer.get_model().tokenize(normalized.get()))?;
    let encoding = pretokenized.into_encoding(None, 0, OffsetType::Byte)?;
    let encoding = tokenizer.post_process(encoding, None, add_special_tokens)?;
    Ok(encoding.get_ids().to_vec())
}

/// Tokenizer from `tokenizer.json` in HuggingFace format.
///
/// This tries to load with `fastokens` first for better performance, then falls
/// back to HuggingFace's `tokenizers` if the former fails (e.g. due to
/// unsupported tokenizer features or file formats).
pub struct HuggingFaceTokenizer {
    backend: Backend,
    added_vocab: Box<[(String, u32)]>,
    vocab_size: usize,
}

impl HuggingFaceTokenizer {
    fn from_hf_backend(tokenizer: HfTokenizer) -> Self {
        let added_vocab = {
            let mut vocab: Vec<_> = tokenizer
                .get_added_tokens_decoder()
                .iter()
                .map(|(&id, token)| (token.content.clone(), id))
                .collect();
            vocab.sort_unstable_by_key(|(_, id)| *id);
            vocab.into_boxed_slice()
        };
        // HF materializes the merged vocabulary to count it, so cache the result.
        let vocab_size = tokenizer.get_vocab_size(true);
        Self {
            backend: Backend::Hf(Box::new(tokenizer)),
            added_vocab,
            vocab_size,
        }
    }

    pub(super) fn from_fastokens_backend(tokenizer: FastokensTokenizer) -> Self {
        let added_vocab = {
            let mut vocab: Vec<_> = tokenizer
                .added_tokens()
                .into_iter()
                .flat_map(|added_tokens| added_tokens.iter())
                .map(|token| (token.content.to_string(), token.id))
                .collect();
            vocab.sort_unstable_by_key(|(_, id)| *id);
            vocab.into_boxed_slice()
        };
        let byte_level = tokenizer.decoder().is_some_and(is_byte_level_only);
        // Added tokens can also be present in the base vocabulary (e.g. Step-5).
        // Count the merged vocabulary, matching Hugging Face tokenizers.
        let vocab_size = tokenizer.model().vocab_size()
            + added_vocab
                .iter()
                .filter(|(token, _)| tokenizer.model().token_to_id(token).is_none())
                .count();
        let backend = if byte_level {
            Backend::FastokensByteLevel(Box::new(tokenizer))
        } else {
            Backend::Fastokens(Box::new(tokenizer))
        };
        Self {
            backend,
            added_vocab,
            vocab_size,
        }
    }

    /// Load from `tokenizer.json` with `fastokens`.
    pub fn new_fastokens(path: &Path) -> Result<Self> {
        eprintln!("loading tokenizer with fastokens from {}", path.display());
        let tokenizer_json = load_tokenizer_json_with_extra_tokens(path)?;
        let mut t = FastokensTokenizer::from_json(tokenizer_json)
            .map_err(|error| backend!("failed to load tokenizer: {}", error.as_report()))?;
        // fastokens applies `tokenizer.json`'s truncation and padding on encode, but
        // transformers resets both on every call, so the Python frontend never sees them.
        t.set_truncation(None);
        t.set_padding(None);
        Ok(Self::from_fastokens_backend(t))
    }

    /// Load from `tokenizer.json` with Hugging Face `tokenizers`.
    pub fn new_hf(path: &Path) -> Result<Self> {
        eprintln!("loading tokenizer with huggingface tokenizers from {}", path.display());
        let tokenizer_json = load_tokenizer_json_with_extra_tokens(path)?;
        let mut t = serde_json::from_value::<HfTokenizer>(tokenizer_json)
            .map_err(|error| backend!("failed to load tokenizer: {}", error.as_report()))?;
        // Like `new_fastokens`: the Python frontend never applies `tokenizer.json`'s
        // truncation and padding.
        t.with_truncation(None).expect("clearing truncation cannot fail");
        t.with_padding(None);
        Ok(Self::from_hf_backend(t))
    }

    /// Load from `tokenizer.json` via fastokens or HuggingFace tokenizers.
    pub fn new(path: &Path) -> Result<Self> {
        match Self::new_fastokens(path) {
            Ok(tokenizer) => Ok(tokenizer),
            Err(error) => {
                eprintln!(
                    "WARNING: {}: fastokens refused this tokenizer ({}); falling back to \
                     Hugging Face tokenizers for this deployment.",
                    path.display(),
                    error.as_report()
                );
                Self::new_hf(path)
            }
        }
    }

    /// The library that encodes: `"fastokens"`, or `"tokenizers"` after a fallback.
    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            Backend::Hf(_) => "tokenizers",
            Backend::Fastokens(_) | Backend::FastokensByteLevel(_) => "fastokens",
        }
    }

    /// M*: every id's bytes, as `decode` writes them with special tokens kept,
    /// but none for the ids in `drops`, when the decoder is byte-level alone;
    /// None for any other decoder.
    pub fn byte_table(&self, drops: &[u32]) -> Option<ByteTable> {
        let Backend::FastokensByteLevel(t) = &self.backend else {
            return None;
        };
        // ids run past the count when the vocabulary has gaps
        let end = self
            .added_vocab
            .iter()
            .map(|(_, id)| id + 1)
            .chain([self.vocab_size as u32])
            .max()
            .unwrap_or(0);
        let drops: HashSet<u32> = drops.iter().copied().collect();
        Some(ByteTable::new(
            (0..end).map(|id| t.id_to_token(id).filter(|_| !drops.contains(&id))),
        ))
    }

    /// The text of `ids`, special tokens kept, as the backend's own `decode`
    /// writes it: what a test checks rendered ids and byte tables against.
    #[cfg(test)]
    pub(crate) fn decode(&self, ids: &[u32]) -> String {
        match &self.backend {
            Backend::Hf(t) => t.decode(ids, false).expect("tokenizers decode"),
            Backend::Fastokens(t) | Backend::FastokensByteLevel(t) => {
                t.decode(ids, false).expect("fastokens decode")
            }
        }
    }
}

impl Tokenizer for HuggingFaceTokenizer {
    fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        match &self.backend {
            Backend::Hf(t) => encode_hf_with_added_vocabulary(t, &EMPTY_HF_ADDED_VOCABULARY, text, false)
                .map_err(|error| backend!("encoding failed: {}", error.as_report())),
            Backend::Fastokens(t) | Backend::FastokensByteLevel(t) => t
                .encode_with_policy(text, false, AddedTokenPolicy::None)
                .map_err(|error| backend!("encoding failed: {}", error.as_report())),
        }
    }

    #[cfg(test)]
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        match &self.backend {
            Backend::Hf(t) => t
                .encode(text, add_special_tokens)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| backend!("encoding failed: {}", error.as_report())),
            Backend::Fastokens(t) | Backend::FastokensByteLevel(t) => t
                .encode_with_policy(text, add_special_tokens, AddedTokenPolicy::All)
                .map_err(|error| backend!("encoding failed: {}", error.as_report())),
        }
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        match &self.backend {
            Backend::Hf(t) => t.token_to_id(token),
            Backend::Fastokens(t) | Backend::FastokensByteLevel(t) => t.token_to_id(token),
        }
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use serde_json::{Value, json};
    use tempfile::tempdir;
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    use tokenizers::{AddedToken, Tokenizer as HfTokenizer};

    use super::{HuggingFaceTokenizer, Tokenizer};

    const REGULAR_TOKEN: &str = "<|regular|>";
    const SPECIAL_TOKEN: &str = "<|special|>";

    fn tiny_bpe_tokenizer() -> HfTokenizer {
        let vocab = [
            ("<unk>".to_string(), 0),
            ("h".to_string(), 1),
            ("e".to_string(), 2),
            ("l".to_string(), 3),
            ("o".to_string(), 4),
            ("he".to_string(), 5),
            ("ll".to_string(), 6),
            ("hell".to_string(), 7),
            ("hello".to_string(), 8),
        ];
        let merges = vec![
            ("h".to_string(), "e".to_string()),
            ("l".to_string(), "l".to_string()),
            ("he".to_string(), "ll".to_string()),
            ("hell".to_string(), "o".to_string()),
        ];
        let model = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .unk_token("<unk>".to_string())
            .build()
            .expect("build bpe tokenizer");
        HfTokenizer::new(model)
    }

    fn ordinary_test_tokenizer_json(fused: bool, with_added_tokens: bool) -> Value {
        let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        let vocab = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, token)| (token.to_string(), json!(id)))
            .collect::<serde_json::Map<_, _>>();

        let pre_tokenizer = if fused {
            json!({
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": "\\S+|\\s+"},
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": true,
                        "use_regex": false
                    }
                ]
            })
        } else {
            json!({
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            })
        };
        let added_tokens = with_added_tokens.then(|| {
            json!([
                {
                    "id": 256,
                    "content": REGULAR_TOKEN,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": true,
                    "special": false
                },
                {
                    "id": 257,
                    "content": SPECIAL_TOKEN,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                }
            ])
        });

        json!({
            "version": "1.0",
            "truncation": {
                "direction": "Right",
                "max_length": 24,
                "strategy": "LongestFirst",
                "stride": 0
            },
            "padding": null,
            "added_tokens": added_tokens.unwrap_or_else(|| json!([])),
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": pre_tokenizer,
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        })
    }

    fn write_tokenizer_json(dir: &Path, name: &str, value: &Value) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(
            &path,
            serde_json::to_vec(value).expect("serialize tokenizer"),
        )
        .expect("write tokenizer");
        path
    }

    fn assert_ordinary_matches_added_empty(
        constructor: fn(&Path) -> crate::tokenizer::Result<HuggingFaceTokenizer>,
        fused: bool,
    ) {
        let dir = tempdir().expect("create temp dir");
        let added_path = write_tokenizer_json(
            dir.path(),
            "with-added.json",
            &ordinary_test_tokenizer_json(fused, true),
        );
        let empty_path = write_tokenizer_json(
            dir.path(),
            "added-empty.json",
            &ordinary_test_tokenizer_json(fused, false),
        );
        let tokenizer = constructor(&added_path).expect("load tokenizer with added tokens");
        let added_empty = constructor(&empty_path).expect("load tokenizer with empty added tokens");

        assert_eq!(
            tokenizer.encode(REGULAR_TOKEN, false).unwrap(),
            vec![tokenizer.token_to_id(REGULAR_TOKEN).unwrap()]
        );
        assert_eq!(
            tokenizer.encode(SPECIAL_TOKEN, false).unwrap(),
            vec![tokenizer.token_to_id(SPECIAL_TOKEN).unwrap()]
        );
        assert_eq!(
            tokenizer.added_vocab.as_ref(),
            vec![
                (REGULAR_TOKEN.to_string(), 256),
                (SPECIAL_TOKEN.to_string(), 257),
            ]
        );

        for text in [
            "",
            "hello",
            "Cafe\u{301}",
            REGULAR_TOKEN,
            SPECIAL_TOKEN,
            "hello <|regular|> Cafe\u{301} <|special|> tail",
        ] {
            assert_eq!(
                tokenizer.encode_ordinary(text).unwrap(),
                added_empty.encode(text, false).unwrap(),
                "fused={fused}, text={text:?}",
            );
        }
        assert!(
            tokenizer
                .encode_ordinary("hello <|regular|> Cafe\u{301} <|special|> tail")
                .unwrap()
                .len()
                > 24,
            "configured truncation must be ignored, like the Python frontend",
        );
    }

    #[test]
    fn hf_ordinary_matches_original_encode_with_added_empty() {
        for fused in [false, true] {
            assert_ordinary_matches_added_empty(HuggingFaceTokenizer::new_hf, fused);
        }
    }

    #[test]
    fn fastokens_ordinary_matches_original_encode_with_added_empty() {
        for fused in [false, true] {
            assert_ordinary_matches_added_empty(HuggingFaceTokenizer::new_fastokens, fused);
        }
    }

    /// `All` matches every added token and `None` none, identically on both
    /// backends.
    #[test]
    fn added_token_policies_agree_across_backends() {
        let dir = tempdir().expect("create temp dir");
        let text = format!("{REGULAR_TOKEN}{SPECIAL_TOKEN}");
        for fused in [false, true] {
            let path = write_tokenizer_json(
                dir.path(),
                &format!("fused-{fused}.json"),
                &ordinary_test_tokenizer_json(fused, true),
            );
            let backends = [
                HuggingFaceTokenizer::new_hf,
                HuggingFaceTokenizer::new_fastokens,
            ]
            .map(|constructor| constructor(&path).expect("load tokenizer"));
            let encodings = backends.each_ref().map(|tokenizer| {
                [tokenizer.encode(&text, false).unwrap(), tokenizer.encode_ordinary(&text).unwrap()]
            });
            assert_eq!(encodings[0], encodings[1], "fused={fused}");

            let [all, none] = &encodings[0];
            let regular_pieces = backends[0].encode_ordinary(REGULAR_TOKEN).unwrap();
            let special_pieces = backends[0].encode_ordinary(SPECIAL_TOKEN).unwrap();
            assert_eq!(*all, vec![256, 257], "fused={fused}");
            assert_eq!(
                *none,
                [regular_pieces, special_pieces].concat(),
                "fused={fused}"
            );
        }
    }

    /// Added tokens store raw text, including whitespace that the GPT-2 byte
    /// table never emits, so the byte table must write it verbatim, along with
    /// characters the table does emit in the same token (`é`).
    #[test]
    fn added_tokens_with_raw_whitespace_write_verbatim() {
        const OPEN: &str = "<parameter name=\"";
        const CLOSE: &str = "\n</parameter>";
        const MIXED: &str = "\ncafé";

        let mut value = ordinary_test_tokenizer_json(false, false);
        value["added_tokens"] = json!(
            [OPEN, CLOSE, MIXED]
                .iter()
                .enumerate()
                .map(|(i, content)| {
                    json!({
                        "id": 256 + i,
                        "content": content,
                        "single_word": false,
                        "lstrip": false,
                        "rstrip": false,
                        "normalized": false,
                        "special": false
                    })
                })
                .collect::<Vec<_>>()
        );
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);
        let text = format!("{OPEN}city\">\nParis{CLOSE}{MIXED}");

        let fastokens = HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper");
        assert!(matches!(
            fastokens.backend,
            super::Backend::FastokensByteLevel(_)
        ));
        let ids = fastokens.encode(&text, false).expect("encode");
        assert!((256..=258).all(|id| ids.contains(&id)), "ids={ids:?}");
        let mut out = Vec::new();
        fastokens.byte_table(&[]).expect("byte-level").extend(ids.iter().copied(), &mut out);
        assert_eq!(String::from_utf8(out).unwrap(), text);
        let hf = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");
        assert_eq!(hf.decode(&hf.encode(&text, false).expect("encode")), text);
    }

    /// fastokens reuses regex matches from the previous input on the same thread
    /// when the two share a long prefix. A whitespace match ending in the shared
    /// prefix can still depend on the next byte (`\s+(?!\S)` before `x`, or
    /// `\s*[\r\n]+` absorbing the spaces before `\n`), so it must not be reused.
    #[test]
    fn fastokens_encode_does_not_depend_on_previous_input() {
        let mut value = ordinary_test_tokenizer_json(true, false);
        value["truncation"] = Value::Null;
        value["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
            json!(r"\s*[\r\n]+|\s+(?!\S)|\s+|\S+");
        value["model"]["vocab"]["ĠĠ"] = json!(256);
        value["model"]["merges"] = json!(["Ġ Ġ"]);
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);
        let fastokens = HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper");
        let hf = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");

        let spaces = " ".repeat(5000);
        let previous = format!("{spaces}x");
        let text = format!("{spaces}\n");
        let expected = hf.encode(&text, false).unwrap();

        fastokens.encode(&previous, false).unwrap();
        assert_eq!(fastokens.encode(&text, false).unwrap(), expected);
        fastokens.encode_ordinary(&previous).unwrap();
        assert_eq!(fastokens.encode_ordinary(&text).unwrap(), expected);
    }

    /// tencent/Hy3's byte-level vocab has no token for `\r` (ByteLevel's `č`). Hugging Face drops
    /// it, and the bytes on either side may then merge.
    #[test]
    fn fastokens_matches_hf_when_a_byte_has_no_token() {
        for fused in [false, true] {
            let mut value = ordinary_test_tokenizer_json(fused, false);
            let vocab = value["model"]["vocab"].as_object_mut().unwrap();
            vocab.remove("\u{10d}").expect("ByteLevel maps `\\r` to `č`");
            for (id, token_id) in vocab.values_mut().enumerate() {
                *token_id = json!(id);
            }
            let pair = vocab.len() as u32;
            vocab.insert("ĠĠ".to_string(), json!(pair));
            vocab.insert("ĠĠĊ".to_string(), json!(pair + 1));
            value["model"]["merges"] = json!(["Ġ Ġ", "ĠĠ Ċ"]);
            let dir = tempdir().expect("create temp dir");
            let path = write_tokenizer_json(dir.path(), "tokenizer.json", &value);
            let fastokens =
                HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper");
            let hf = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");

            if fused {
                // `\S+|\s+` keeps "  \r\n" in one piece: HF merges across the dropped byte.
                assert_eq!(hf.encode("  \r\n", false).unwrap(), vec![pair + 1]);
            }
            for text in [
                "\r",
                "a\rb",
                "  \r\n",
                "line one.\r\nline two",
                "x  \r\n  y",
                "é\r中",
            ] {
                let expected = hf.encode(text, false).unwrap();
                assert_eq!(fastokens.encode(text, false).unwrap(), expected, "{text:?}");
                assert_eq!(
                    fastokens.encode_ordinary(text).unwrap(),
                    expected,
                    "{text:?}"
                );
            }
        }
    }

    #[test]
    fn hf_vocab_size_counts_added_tokens() {
        let mut tokenizer = tiny_bpe_tokenizer();
        tokenizer.add_special_tokens(&[AddedToken::from("<|im_end|>", true)]);
        let expected = tokenizer.get_vocab_size(true);

        let dir = tempdir().expect("create temp dir");
        let path = dir.path().join("tokenizer.json");
        tokenizer.save(&path, false).expect("save tokenizer json");

        let wrapper = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");
        assert_eq!(wrapper.vocab_size(), expected);
    }

    #[test]
    fn fastokens_vocab_size_counts_overlapping_added_tokens_once() {
        let mut tokenizer = tiny_bpe_tokenizer();
        tokenizer.add_special_tokens(&[
            AddedToken::from("<unk>", true),
            AddedToken::from("<|im_end|>", true),
        ]);
        tokenizer.add_tokens(&[AddedToken::from("hello", false)]);
        let dir = tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        tokenizer.save(&path, false).unwrap();

        let hf = HuggingFaceTokenizer::new_hf(&path).unwrap();
        let fast = HuggingFaceTokenizer::new_fastokens(&path).unwrap();
        assert_eq!(fast.vocab_size(), hf.vocab_size());
        assert_eq!(fast.vocab_size(), 10);
        assert_eq!(
            fast.encode("hello<|im_end|>", false).unwrap(),
            hf.encode("hello<|im_end|>", false).unwrap()
        );
    }

    #[test]
    fn hf_constructor_resolves_added_token_ids() {
        let mut tokenizer = tiny_bpe_tokenizer();
        tokenizer.add_special_tokens(&[AddedToken::from("<|im_end|>", true)]);

        let dir = tempdir().expect("create temp dir");
        let path = dir.path().join("tokenizer.json");
        tokenizer.save(&path, false).expect("save tokenizer json");

        let wrapper = HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper");
        let special_id = wrapper.token_to_id("<|im_end|>").expect("resolve added special token id");
        assert_eq!(wrapper.encode("<|im_end|>", false).unwrap(), vec![special_id]);
    }

    #[test]
    fn new_fastokens_resolves_added_token_ids() {
        let mut tokenizer = tiny_bpe_tokenizer();
        tokenizer.add_special_tokens(&[AddedToken::from("<|im_end|>", true)]);

        let dir = tempdir().expect("create temp dir");
        let path = dir.path().join("tokenizer.json");
        tokenizer.save(&path, false).expect("save tokenizer json");

        let wrapper = HuggingFaceTokenizer::new_fastokens(&path)
            .expect("load wrapper with fastokens backend");
        assert!(matches!(
            wrapper.backend,
            super::Backend::Fastokens(_) | super::Backend::FastokensByteLevel(_),
        ));
        let special_id = wrapper.token_to_id("<|im_end|>").expect("resolve added special token id");
        assert_eq!(wrapper.encode("<|im_end|>", false).unwrap(), vec![special_id]);
    }

    #[test]
    fn constructors_merge_extra_added_tokens_from_tokenizer_config() {
        let tokenizer = tiny_bpe_tokenizer();

        let dir = tempdir().expect("create temp dir");
        let path = dir.path().join("tokenizer.json");
        tokenizer.save(&path, false).expect("save tokenizer json");
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{
                "added_tokens_decoder": {
                    "9": {
                        "content": "<|image_pad|>",
                        "special": true,
                        "normalized": false
                    }
                }
            }"#,
        )
        .expect("write tokenizer config");

        for wrapper in [
            HuggingFaceTokenizer::new_fastokens(&path).expect("load fastokens wrapper"),
            HuggingFaceTokenizer::new_hf(&path).expect("load hf wrapper"),
        ] {
            assert_eq!(wrapper.token_to_id("<|image_pad|>"), Some(9));
            assert!(wrapper.added_vocab.contains(&("<|image_pad|>".to_string(), 9)));
            assert_eq!(wrapper.encode("<|image_pad|>", false).unwrap(), vec![9]);
        }
    }

    /// BPE tokenizer that round-trips through fastokens with a genuine
    /// `ByteLevel` decoder; vocab covers both GPT-2 (Ġ U+0120) and non-GPT-2
    /// (｜ U+FF5C) codepoints.
    fn tiny_byte_level_bpe() -> fastokens::Tokenizer {
        let raw = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "<|endoftext|>", "single_word": false,
                 "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                              "trim_offsets": true, "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                        "trim_offsets": true, "use_regex": true},
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": {
                    "<|endoftext|>": 0,
                    "H": 1, "e": 2, "l": 3, "o": 4, "w": 5, "r": 6, "d": 7,
                    "Ġ": 8, "!": 9,
                    "｜": 10
                },
                "merges": []
            }
        }"#;
        let value: serde_json::Value = serde_json::from_str(raw).expect("parse tokenizer json");
        fastokens::Tokenizer::from_json(value).expect("build fastokens tokenizer")
    }

    #[test]
    fn byte_level_detected_direct() {
        let t = tiny_byte_level_bpe();
        assert!(super::is_byte_level_only(t.decoder().expect("decoder")));
    }

    #[test]
    fn byte_level_detected_inside_sequence() {
        let raw = r#"{
            "type": "Sequence",
            "decoders": [
                {"type": "ByteLevel", "add_prefix_space": false,
                 "trim_offsets": true, "use_regex": true},
                {"type": "Fuse"}
            ]
        }"#;
        let config: fastokens::DecoderConfig =
            serde_json::from_str(raw).expect("parse decoder config");
        let dec =
            fastokens::decoders::Decoder::from_config(config).expect("build decoder from config");
        assert!(super::is_byte_level_only(&dec));
    }

    /// The byte table writes what fastokens' own decode writes, the special
    /// tokens kept, or skipped when they are the ids it leaves out.
    #[test]
    fn the_byte_table_matches_fastokens_decode() {
        let t = tiny_byte_level_bpe();
        let wrapper = HuggingFaceTokenizer::from_fastokens_backend(tiny_byte_level_bpe());
        let cases: &[&[u32]] = &[
            &[],
            &[1, 2, 3, 3, 4],                   // "Hello"
            &[1, 2, 3, 3, 4, 8, 5, 4, 6, 3, 7], // "Hello world"
            &[0, 1, 2, 3, 3, 4, 0, 9, 0],       // specials interleaved
            &[10, 1, 2, 3, 3, 4, 10],           // ｜Hello｜ (non-GPT2 chars)
        ];
        for ids in cases {
            for (skip, drops) in [(false, &[][..]), (true, &[0][..])] {
                let mut out = Vec::new();
                wrapper.byte_table(drops).expect("byte-level").extend(ids.iter().copied(), &mut out);
                let expected = t.decode(ids, skip).expect("fastokens decode");
                assert_eq!(String::from_utf8(out).unwrap(), expected, "ids={ids:?} skip={skip}");
            }
        }
    }

    #[test]
    fn the_byte_table_skips_undefined_ids() {
        let wrapper = HuggingFaceTokenizer::from_fastokens_backend(tiny_byte_level_bpe());
        let table = wrapper.byte_table(&[]).expect("byte-level");
        let written = |ids: &[u32]| {
            let mut out = Vec::new();
            table.extend(ids.iter().copied(), &mut out);
            out
        };
        assert_eq!(written(&[1, 2, 999, 3, 3, 4]), written(&[1, 2, 3, 3, 4]));
    }

    /// M*: the byte table writes each id as `decode` keeps it, but nothing for
    /// the ids the model's text leaves out; a tokenizer fastokens does not
    /// decode byte-level alone has none.
    #[test]
    fn the_byte_table_leaves_out_the_ids_it_is_given() {
        let dir = tempdir().expect("create temp dir");
        let path = write_tokenizer_json(
            dir.path(),
            "tokenizer.json",
            &ordinary_test_tokenizer_json(false, true),
        );
        let tokenizer = HuggingFaceTokenizer::new_fastokens(&path).expect("load tokenizer");
        let ids = tokenizer
            .encode(&format!("é {REGULAR_TOKEN}{SPECIAL_TOKEN}"), false)
            .unwrap();
        let written = |drops: &[u32]| {
            let mut out = Vec::new();
            tokenizer.byte_table(drops).expect("byte-level").extend(ids.iter().copied(), &mut out);
            String::from_utf8(out).unwrap()
        };
        assert_eq!(written(&[]), tokenizer.decode(&ids));
        assert_eq!(written(&[]), format!("é {REGULAR_TOKEN}{SPECIAL_TOKEN}"));
        assert_eq!(written(&[257]), format!("é {REGULAR_TOKEN}"));
        let hf = HuggingFaceTokenizer::new_hf(&path).expect("load tokenizer");
        assert!(hf.byte_table(&[]).is_none());
    }
}
