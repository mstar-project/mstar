//! Request/response models for the OpenAI-compatible endpoints.
//!
//! Ported from mstar's `api_server/openai/protocol.py`. Requests validate the
//! standard OpenAI fields and keep every unknown field as passthrough
//! `model_kwargs` (pydantic's `extra="allow"`) — here that's a `#[serde(flatten)]`
//! catch-all map, so the OpenAI client's `extra_body` flows through to the
//! model verbatim. Responses are built as plain JSON in the serving handlers to
//! keep the multimodal shapes (audio in `message.audio`, images as data URLs)
//! flexible, exactly as the Python side does.

use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

/// Pydantic-style lax coercion for the *declared* numeric/bool fields. FastAPI
/// accepts string- and integral-float-encoded scalars (`"16"`, `16.0`,
/// `"true"`) that serde would reject with a hard 422 — anything routed through
/// a form, env var, YAML config, or loosely-typed SDK sends strings. These
/// `deserialize_with` helpers accept those forms on the declared fields (the
/// passthrough `extra` map stays verbatim). An absent field never reaches the
/// helper (`#[serde(default)]` yields `None`); a present `null` maps to `None`.
mod flex {
    use serde::{de::Error, Deserialize, Deserializer};
    use serde_json::Value;

    /// `f` as an i64 when integral and in range; `as` alone would saturate `1e20` to `i64::MAX`.
    fn float_to_i64(f: f64) -> Option<i64> {
        const BOUND: f64 = 9_223_372_036_854_775_808.0; // 2^63
        (f.is_finite() && f.fract() == 0.0 && (-BOUND..BOUND).contains(&f)).then_some(f as i64)
    }

    /// An integer literal with an optional zero fraction (`"5"`, `"-3"`, `"5.0"`);
    /// no exponent, as pydantic.
    fn parse_integral(t: &str) -> Option<i64> {
        let (int, frac) = t.split_once('.').unwrap_or((t, ""));
        if frac.bytes().all(|b| b == b'0') {
            int.parse::<i64>().ok()
        } else {
            None
        }
    }

    pub fn opt_i64<'de, D: Deserializer<'de>>(d: D) -> Result<Option<i64>, D::Error> {
        match Option::<Value>::deserialize(d)? {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Number(n)) => n
                .as_i64()
                .or_else(|| n.as_f64().and_then(float_to_i64))
                .map(Some)
                .ok_or_else(|| Error::custom(format!("expected an integer, got {n}"))),
            Some(Value::String(s)) => {
                parse_integral(s.trim())
                    .map(Some)
                    .ok_or_else(|| Error::custom(format!("expected an integer, got {s:?}")))
            }
            Some(other) => Err(Error::custom(format!("expected an integer, got {other}"))),
        }
    }

    pub fn opt_f64<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
        match Option::<Value>::deserialize(d)? {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Number(n)) => {
                n.as_f64().map(Some).ok_or_else(|| Error::custom("invalid number"))
            }
            Some(Value::String(s)) => s
                .trim()
                .parse::<f64>()
                .map(Some)
                .map_err(|_| Error::custom(format!("expected a number, got {s:?}"))),
            Some(other) => Err(Error::custom(format!("expected a number, got {other}"))),
        }
    }

    /// [`opt_f64`] for a field whose presence matters: serde calls this only
    /// for a field the request sent, so an absent one stays `None` (the default).
    pub fn sent_f64<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Option<f64>>, D::Error> {
        opt_f64(d).map(Some)
    }

    pub fn opt_bool<'de, D: Deserializer<'de>>(d: D) -> Result<Option<bool>, D::Error> {
        match Option::<Value>::deserialize(d)? {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(b)),
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "t" | "yes" | "y" | "on" | "1" => Ok(Some(true)),
                "false" | "f" | "no" | "n" | "off" | "0" => Ok(Some(false)),
                _ => Err(Error::custom(format!("expected a boolean, got {s:?}"))),
            },
            // pydantic takes 0 and 1, and 0.0 and 1.0
            Some(Value::Number(n)) => match n.as_i64().or_else(|| n.as_f64().and_then(float_to_i64)) {
                Some(0) => Ok(Some(false)),
                Some(1) => Ok(Some(true)),
                _ => Err(Error::custom(format!("expected a boolean, got {n}"))),
            },
            Some(other) => Err(Error::custom(format!("expected a boolean, got {other}"))),
        }
    }
}

/// A chat's `stream_options`; `include_usage` is a bool as pydantic reads one,
/// matching Python's `StreamOptions`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default, deserialize_with = "flex::opt_bool")]
    pub include_usage: Option<bool>,
}

/// One chat message. `content` is either a plain string or an array of
/// multimodal content parts (`text` / `image_url` / `audio_url` / `input_audio`
/// / `video_url`); both are accepted, matching `str | list[dict] | None`.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    // Required, matching Python's pydantic `ChatMessage` (a message with no
    // `role` is a 422 there).
    pub role: String,
    #[serde(default)]
    pub content: Option<Content>,
    /// The other fields, in the client's order (`extra="allow"`): an
    /// assistant turn's `tool_calls`, a tool turn's `tool_call_id`.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Value>,
}

/// `content` may be a bare string or a list of content-part objects.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<Value>),
}

/// A field declared here is one `DECLARED_CHAT_FIELDS` lists, which a chat
/// refuses under `chat_template_kwargs`.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub messages: Vec<ChatMessage>,
    /// A LoRA adapter's name runs that adapter (`ServedModels`); the base model's, or none, runs it.
    #[serde(default)]
    pub model: Option<String>,
    /// Passed on as sent; the server's normalize_generation_kwargs holds the rules.
    #[serde(default)]
    pub temperature: Option<Value>,
    #[serde(default)]
    pub top_p: Option<Value>,
    #[serde(default, deserialize_with = "flex::opt_i64")]
    pub max_tokens: Option<i64>,
    #[serde(default, deserialize_with = "flex::opt_i64")]
    pub max_completion_tokens: Option<i64>,
    /// Single-choice responses only: anything but 1 is refused.
    #[serde(default, deserialize_with = "flex::opt_i64")]
    pub n: Option<i64>,
    /// A string or a list of them, checked by the adapter (`stop_strings`); the
    /// chat route ends the answer at the first to appear.
    #[serde(default)]
    pub stop: Option<Value>, // str | [str]
    /// The stop string that ends the answer goes out as its end (vLLM's
    /// `include_stop_str_in_output`). Absent / null / false cut it off.
    #[serde(default, deserialize_with = "flex::opt_bool")]
    pub include_stop_str_in_output: Option<bool>,
    #[serde(default, deserialize_with = "flex::opt_i64")]
    pub seed: Option<i64>,
    /// `bool | None` in Python (default False); accept an explicit `null`
    /// instead of hard-erroring. Absent / null / false all mean non-streaming.
    #[serde(default, deserialize_with = "flex::opt_bool")]
    pub stream: Option<bool>,
    /// `{"include_usage": true}` ends a stream with a chunk that carries `usage`.
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,

    // Multimodal output (vllm-omni / sglang-omni style).
    #[serde(default)]
    pub modalities: Option<Vec<String>>,
    #[serde(default)]
    pub audio: Option<Value>, // {"voice": ..., "format": "wav"}

    /// Unknown fields flow through verbatim as model_kwargs (extra_body).
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
    /// The first integer past 64 bits the body wrote in `messages`, `tools`
    /// or `functions`, which serde reads as a float (`wide_integer`): the chat
    /// route sets it from the body's text, for an adapter that reads it
    /// (`OpenAIAdapter::reads_wide_integer`). Not a request field.
    #[serde(skip)]
    pub wide_integer: Option<String>,
}

/// The first integer literal past 64 bits in the chat body `json` (which
/// parsed) under `messages`, `tools` or `functions`: serde reads one as a
/// float, where Python keeps it whole, so an adapter that renders them refuses
/// it (`glm_chat.check_numbers`). A float, however large, is a float on both.
pub fn chat_wide_integer(json: &[u8]) -> Option<String> {
    #[derive(Deserialize)]
    struct Rendered<'a> {
        #[serde(borrow, default)]
        messages: Option<&'a serde_json::value::RawValue>,
        #[serde(borrow, default)]
        tools: Option<&'a serde_json::value::RawValue>,
        #[serde(borrow, default)]
        functions: Option<&'a serde_json::value::RawValue>,
    }
    let rendered: Rendered = serde_json::from_slice(json).ok()?;
    [rendered.messages, rendered.tools, rendered.functions]
        .into_iter()
        .flatten()
        .find_map(|raw| wide_integer(raw.get().as_bytes()))
        .map(str::to_string)
}

/// The first integer literal past 64 bits in `json`, which parsed: serde
/// reads one as a float, where Python keeps it whole. Digits in a string are
/// text.
pub fn wide_integer(json: &[u8]) -> Option<&str> {
    first_number(json, is_wide)
}

/// Whether the number literal `token` is an integer (Python's json reads it with `int`).
pub fn is_integer(token: &str) -> bool {
    !token.contains(['.', 'e', 'E'])
}

/// Whether the number literal `token` is an integer past 64 bits.
pub fn is_wide(token: &str) -> bool {
    is_integer(token) && token.parse::<i64>().is_err() && token.parse::<u64>().is_err()
}

/// Whether the number literal `token` is a float past a double (`1e400`):
/// serde reads none, Python's json reads infinity, which `router._json_body`
/// refuses in the same words as an integer past 64 bits.
pub fn is_past_double(token: &str) -> bool {
    !is_integer(token) && !token.parse::<f64>().is_ok_and(f64::is_finite)
}

/// The first number literal in `json`, which parsed, that `pick` picks.
pub fn first_number(json: &[u8], pick: impl Fn(&str) -> bool) -> Option<&str> {
    let mut i = 0;
    while i < json.len() {
        match json[i] {
            b'"' => {
                // a string, its escapes skipped
                i += 1;
                while i < json.len() && json[i] != b'"' {
                    i += if json[i] == b'\\' { 2 } else { 1 };
                }
                i += 1;
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                while i < json.len()
                    && matches!(json[i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                {
                    i += 1;
                }
                let token = std::str::from_utf8(&json[start..i]).ok()?;
                if pick(token) {
                    return Some(token);
                }
            }
            _ => i += 1,
        }
    }
    None
}

/// OpenAI `/v1/audio/speech` (text-to-speech).
#[derive(Debug, Clone, Deserialize)]
pub struct SpeechRequest {
    pub input: String,
    /// A LoRA adapter's name runs that adapter (`ServedModels`); the base model's, or none, runs it.
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default = "default_wav")]
    pub response_format: String,
    /// Kept out of `extra`. `None` when the request did not send it,
    /// `Some(None)` for an explicit `null`: `audio_speech` forwards a sent
    /// speed (pydantic's `model_fields_set`) and leaves an unsent one out.
    #[serde(default, deserialize_with = "flex::sent_f64")]
    pub speed: Option<Option<f64>>,
    /// `bool | None` in Python (default False); accept an explicit `null`
    /// instead of hard-erroring. Absent / null / false all mean non-streaming.
    #[serde(default, deserialize_with = "flex::opt_bool")]
    pub stream: Option<bool>,
    /// OpenAI's own streaming switch (`"audio"` | `"sse"`), which its SDK — and
    /// so LiveKit's TTS plugin — sends instead of `stream`. Declared, so it is
    /// kept out of `extra` and never reaches the engine as a model kwarg, as
    /// `create_speech` pops it out of pydantic's `model_extra`. Held as a
    /// `Value`, not a `String`: absent and an explicit `null` both read as
    /// "not sent", and any other value is the handler's 400 naming or quoting
    /// it, not a schema rejection — which is what `stream_format not in (None,
    /// "audio", "sse")` answers on the Python side.
    #[serde(default)]
    pub stream_format: Option<Value>,
    /// Passed on as sent; the server's normalize_generation_kwargs holds the rules.
    #[serde(default)]
    pub temperature: Option<Value>,
    #[serde(default)]
    pub top_p: Option<Value>,
    #[serde(default, deserialize_with = "flex::opt_i64")]
    pub seed: Option<i64>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// OpenAI `/v1/images/generations`.
#[derive(Debug, Clone, Deserialize)]
pub struct ImageGenerationRequest {
    pub prompt: String,
    /// A LoRA adapter's name runs that adapter (`ServedModels`); the base model's, or none, runs it.
    #[serde(default)]
    pub model: Option<String>,
    /// OpenAI `n`: number of images to generate (submitted as n engine requests).
    #[serde(default, deserialize_with = "flex::opt_i64")]
    pub n: Option<i64>,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default, deserialize_with = "flex::opt_i64")]
    pub seed: Option<i64>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// `/v1/videos/generations` (text/image/video-to-video). Not an OpenAI-standard
/// surface; modeled on the image endpoint, mirroring `VideoGenerationRequest`.
/// `image` conditions image-to-video, `video` conditions video-to-video (URL or
/// data URI). Extra knobs (guidance_scale, num_inference_steps, negative_prompt,
/// condition_frame_indexes_vision, condition_video_keep …) flow through `extra`.
#[derive(Debug, Clone, Deserialize)]
pub struct VideoGenerationRequest {
    pub prompt: String,
    /// A LoRA adapter's name runs that adapter (`ServedModels`); the base model's, or none, runs it.
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default, deserialize_with = "flex::opt_i64")]
    pub n: Option<i64>,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default, deserialize_with = "flex::opt_i64")]
    pub seed: Option<i64>,
    /// First-class video fields (not passed through `extra`), as in mstar.
    #[serde(default, deserialize_with = "flex::opt_i64")]
    pub num_frames: Option<i64>,
    #[serde(default, deserialize_with = "flex::opt_f64")]
    pub fps: Option<f64>,
    /// URL or data URI conditioning frame (image-to-video).
    #[serde(default)]
    pub image: Option<String>,
    /// URL or data URI conditioning clip (video-to-video).
    #[serde(default)]
    pub video: Option<String>,

    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

fn default_wav() -> String {
    "wav".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chat(body: &str) -> ChatCompletionRequest {
        serde_json::from_str(body).unwrap()
    }

    #[test]
    fn a_wide_integer_is_found_where_a_template_reads_values_only() {
        let found = |json: &str| chat_wide_integer(json.as_bytes());
        // a float is a float on both frontends, however large; a 64-bit integer fits
        assert_eq!(found(r#"{"messages": [], "tools": [{"maximum": 1e30, "minimum": -9223372036854775808}]}"#), None);
        // text arguments are text, and other fields are not rendered
        let text = r#"{"messages": [{"tool_calls": [{"function": {"arguments": "{\"a\": 18446744073709551617}"}}]}]}"#;
        assert_eq!(found(text), None);
        assert_eq!(found(r#"{"messages": [], "seed": 18446744073709551617}"#), None);
        assert_eq!(
            found(r#"{"messages": [], "tools": [{"maximum": 18446744073709551616}]}"#).as_deref(),
            Some("18446744073709551616")
        );
        let object = r#"{"messages": [{"tool_calls": [{"function": {"arguments": {"a": -9223372036854775809}}}]}]}"#;
        assert_eq!(found(object).as_deref(), Some("-9223372036854775809"));
        assert_eq!(found(r#"{"messages": [], "functions": [{"x": 1e2, "y": 99999999999999999999}]}"#).as_deref(), Some("99999999999999999999"));
    }

    #[test]
    fn coerces_stringy_scalars_like_pydantic() {
        // String- and integral-float-encoded scalars are accepted (forms / env
        // vars / YAML / loosely-typed SDKs send strings), matching FastAPI.
        let r = chat(
            r#"{"messages":[{"role":"user","content":"hi"}],
                "stream":"true","temperature":"0.5","top_p":"0.9",
                "max_tokens":"16","n":"2","seed":"7"}"#,
        );
        assert_eq!(r.stream, Some(true));
        assert_eq!(r.temperature, Some(json!("0.5")));
        assert_eq!(r.top_p, Some(json!("0.9")));
        assert_eq!(r.max_tokens, Some(16));
        assert_eq!(r.n, Some(2));
        assert_eq!(r.seed, Some(7));
        // An integral float coerces to the int field.
        assert_eq!(chat(r#"{"messages":[],"max_tokens":16.0}"#).max_tokens, Some(16));
    }

    #[test]
    fn still_accepts_native_types_and_null_and_absent() {
        let r = chat(
            r#"{"messages":[],"stream":true,"temperature":0.5,"max_tokens":16,
                "seed":null}"#,
        );
        assert_eq!(r.stream, Some(true));
        assert_eq!(r.temperature, Some(json!(0.5)));
        assert_eq!(r.max_tokens, Some(16));
        assert_eq!(r.seed, None); // explicit null
        let r = chat(r#"{"messages":[]}"#);
        assert_eq!(r.stream, None); // absent
        assert_eq!(r.temperature, None);
    }

    #[test]
    fn include_stop_str_in_output_is_a_declared_bool() {
        let include = |v: &str| {
            let r = chat(&format!(r#"{{"messages":[],"include_stop_str_in_output":{v}}}"#));
            assert!(!r.extra.contains_key("include_stop_str_in_output"), "{v}");
            r.include_stop_str_in_output
        };
        assert_eq!(include("true"), Some(true));
        assert_eq!(include(r#""false""#), Some(false));
        assert_eq!(include("null"), None);
        assert_eq!(chat(r#"{"messages":[]}"#).include_stop_str_in_output, None);
        assert!(serde_json::from_str::<ChatCompletionRequest>(
            r#"{"messages":[],"include_stop_str_in_output":"maybe"}"#
        )
        .is_err());
    }

    /// The values test_openai_adapters.py's `_LAX_BOOLS` gives pydantic, read
    /// to the same bool on every declared switch, and the ones both refuse.
    #[test]
    fn bool_switches_read_numbers_as_pydantic_does() {
        let body = |v: &str| {
            format!(
                r#"{{"messages":[],"include_stop_str_in_output":{v},"stream":{v},"stream_options":{{"include_usage":{v}}}}}"#
            )
        };
        for (v, want) in [
            ("1", Some(true)),
            ("1.0", Some(true)),
            (r#""yes""#, Some(true)),
            ("0", Some(false)),
            ("0.0", Some(false)),
            ("-0.0", Some(false)),
            (r#""off""#, Some(false)),
            ("null", None),
        ] {
            let r = chat(&body(v));
            let usage = r.stream_options.as_ref().and_then(|o| o.include_usage);
            assert_eq!((r.include_stop_str_in_output, r.stream, usage), (want, want, want), "{v}");
        }
        for v in ["2", "1.5", "2.0", r#""1.0""#] {
            for field in ["include_stop_str_in_output", "stream"] {
                let body = format!(r#"{{"messages":[],"{field}":{v}}}"#);
                assert!(serde_json::from_str::<ChatCompletionRequest>(&body).is_err(), "{field}={v}");
            }
            let body = format!(r#"{{"messages":[],"stream_options":{{"include_usage":{v}}}}}"#);
            assert!(serde_json::from_str::<ChatCompletionRequest>(&body).is_err(), "include_usage={v}");
        }
    }

    #[test]
    fn include_usage_reads_a_bool_as_pydantic_does() {
        let usage = |v: &str| {
            chat(&format!(r#"{{"messages":[],"stream":true,"stream_options":{{"include_usage":{v}}}}}"#))
                .stream_options
                .and_then(|o| o.include_usage)
        };
        assert_eq!(usage("true"), Some(true));
        assert_eq!(usage(r#""false""#), Some(false));
        assert_eq!(usage("1"), Some(true));
        assert_eq!(usage("null"), None);
        assert!(serde_json::from_str::<ChatCompletionRequest>(
            r#"{"messages":[],"stream_options":{"include_usage":"maybe"}}"#
        )
        .is_err());
    }

    #[test]
    fn rejects_genuinely_invalid_scalars() {
        // A non-integral value for an int field is still an error.
        assert!(serde_json::from_str::<ChatCompletionRequest>(
            r#"{"messages":[],"max_tokens":"1.5"}"#
        )
        .is_err());
        assert!(serde_json::from_str::<ChatCompletionRequest>(
            r#"{"messages":[],"stream":"maybe"}"#
        )
        .is_err());
    }

    #[test]
    fn int_fields_refuse_what_python_refuses() {
        let max_tokens = |v: &str| {
            let body = format!(r#"{{"messages":[],"max_tokens":{v}}}"#);
            serde_json::from_str::<ChatCompletionRequest>(&body).map(|r| r.max_tokens)
        };
        assert_eq!(max_tokens(r#"" -3 ""#).unwrap(), Some(-3));
        assert_eq!(max_tokens(r#""5.000""#).unwrap(), Some(5));
        assert_eq!(max_tokens(r#""9007199254740993.0""#).unwrap(), Some(9007199254740993));
        // an exponent string, as pydantic refuses it
        assert!(max_tokens(r#""5e0""#).is_err());
        assert!(max_tokens(r#""1e20""#).is_err());
        // out of i64: refused, not saturated to i64::MAX
        assert!(max_tokens("1e20").is_err());
        assert!(max_tokens("-1e20").is_err());
        assert!(max_tokens("9223372036854775808.0").is_err());
        assert_eq!(max_tokens("-9223372036854775808.0").unwrap(), Some(i64::MIN));
        let seed = r#"{"messages":[],"seed":1e20}"#;
        assert!(serde_json::from_str::<ChatCompletionRequest>(seed).is_err());
    }

    #[test]
    fn speech_speed_tells_unsent_from_null() {
        let speed = |body: &str| serde_json::from_str::<SpeechRequest>(body).unwrap().speed;
        assert_eq!(speed(r#"{"input":"x"}"#), None);
        assert_eq!(speed(r#"{"input":"x","speed":null}"#), Some(None));
        assert_eq!(speed(r#"{"input":"x","speed":"1.5"}"#), Some(Some(1.5)));
        assert!(serde_json::from_str::<SpeechRequest>(r#"{"input":"x","speed":"fast"}"#).is_err());
    }

    /// `stream_format` parses as a declared field, so it stays out of `extra`
    /// and never reaches the engine as a model kwarg — `create_speech` pops it
    /// out of `model_extra` for the same reason. Any JSON type parses; the
    /// handler is what refuses a value that is not `"audio"` or `"sse"`.
    #[test]
    fn speech_stream_format_parses_and_stays_out_of_extra() {
        let speech = |body: &str| serde_json::from_str::<SpeechRequest>(body).unwrap();
        for body in [
            r#"{"input":"x"}"#,
            r#"{"input":"x","stream_format":null}"#,
            r#"{"input":"x","stream_format":"sse"}"#,
            r#"{"input":"x","stream_format":"audio"}"#,
            r#"{"input":"x","stream_format":"nonsense"}"#,
            r#"{"input":"x","stream_format":17}"#,
        ] {
            assert!(!speech(body).extra.contains_key("stream_format"), "{body}");
        }
        assert_eq!(speech(r#"{"input":"x"}"#).stream_format, None);
        assert_eq!(speech(r#"{"input":"x","stream_format":null}"#).stream_format, None);
        assert_eq!(speech(r#"{"input":"x","stream_format":"sse"}"#).stream_format, Some(json!("sse")));
        assert_eq!(speech(r#"{"input":"x","stream_format":17}"#).stream_format, Some(json!(17)));
        // the neighbouring unknown field still flows through as a model kwarg
        let r = speech(r#"{"input":"x","stream_format":"sse","sentence_chunking":false}"#);
        assert_eq!(r.extra.get("sentence_chunking"), Some(&json!(false)));
    }

    #[test]
    fn coercion_covers_image_and_video_fields() {
        let img: ImageGenerationRequest =
            serde_json::from_str(r#"{"prompt":"x","n":"2","seed":"3"}"#).unwrap();
        assert_eq!(img.n, Some(2));
        assert_eq!(img.seed, Some(3));
        let vid: VideoGenerationRequest =
            serde_json::from_str(r#"{"prompt":"x","fps":"12","num_frames":"24"}"#).unwrap();
        assert_eq!(vid.fps, Some(12.0));
        assert_eq!(vid.num_frames, Some(24));
    }
}
