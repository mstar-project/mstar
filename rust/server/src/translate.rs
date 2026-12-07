//! What `/v1/messages` (`crate::anthropic`) and `/v1/responses`
//! (`crate::responses`) share in translating their requests onto a chat for the
//! model's adapter; each answers in its own [`WireFormat`].

use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::http::StatusCode;
use axum::response::Response;
use serde_json::{Map, Value};

use crate::adapters::{py_value_repr, OpenAIAdapter};
use crate::reply::WireFormat;

/// The length of `body[key]` when it is a list.
pub fn listed(body: &Map<String, Value>, key: &str) -> Option<usize> {
    body.get(key).and_then(Value::as_array).map(Vec::len)
}

/// The adapter and the body `parse` reads, or the error to answer with: a body
/// over the limit is a 413 before the route is known, as the body limit answers
/// it, then `resolve` refuses a model without the route, then the body must
/// parse (`json`, or the route's own reading of it).
// the error is the response to send, as main.rs's resolve returns it
#[allow(clippy::result_large_err)]
pub fn read<F: WireFormat, B>(
    body: Result<Bytes, BytesRejection>,
    resolve: impl FnOnce() -> Result<&'static dyn OpenAIAdapter, Response>,
    parse: impl FnOnce(&[u8]) -> Result<B, String>,
) -> Result<(&'static dyn OpenAIAdapter, B), Response> {
    if body
        .as_ref()
        .is_err_and(|rej| rej.status() == StatusCode::PAYLOAD_TOO_LARGE)
    {
        return Err(F::error(413, &crate::body_too_large()));
    }
    let adapter = resolve()?;
    let bytes = body.map_err(|rej| F::error(400, &rej.body_text()))?;
    let body = parse(&bytes).map_err(|e| F::error(400, &format!("the request body is not JSON: {e}")))?;
    Ok((adapter, body))
}

/// The body as JSON, or what is wrong with it: an integer past 64 bits is
/// refused too, as the Python route refuses it (`router._json_body`), which
/// serde would read as a float.
pub fn json(bytes: &[u8]) -> Result<Value, String> {
    // in JSON's grammar (a RawValue reads no number), what the Python route refuses in its words: a number past
    // a double, which Python's json reads as infinity, then an integer past 64 bits
    if let Some(token) = grammatical(bytes).and_then(numbers_refused) {
        return Err(token);
    }
    serde_json::from_slice(bytes).map_err(|e| e.to_string())
}

/// `bytes`, if they are JSON's grammar.
pub fn grammatical(bytes: &[u8]) -> Option<&[u8]> {
    let text = std::str::from_utf8(bytes).ok()?;
    serde_json::from_str::<&serde_json::value::RawValue>(text).ok().map(|_| bytes)
}

/// `router._json_body`'s refusal of a number in JSON `json`, if any: the first
/// past a double (`1e400`, Python's json reads infinity), else the first
/// integer past 64 bits (serde reads a float).
pub fn numbers_refused(json: &[u8]) -> Option<String> {
    if let Some(token) = crate::protocol::past_double(json) {
        return Some(format!("{token} is out of range"));
    }
    crate::protocol::wide_integer(json).map(out_of_range)
}

/// `router._json_body`'s refusal of the integer `token`, past 64 bits: Python's
/// `int` refuses one past 4300 digits first.
pub fn out_of_range(token: &str) -> String {
    too_many_digits(token).unwrap_or_else(|| format!("{token} is out of range"))
}

/// Python's `int` refusal of the integer `token` past its 4300 digits.
pub fn too_many_digits(token: &str) -> Option<String> {
    let digits = token.trim_start_matches('-').len();
    (digits > 4300).then(|| {
        format!(
            "Exceeds the limit (4300 digits) for integer string conversion: value has {digits} digits; \
             use sys.set_int_max_str_digits() to increase the limit"
        )
    })
}

/// A boolean is no number in these fields (`reply.refuse_bool_numbers`), where
/// Python's chat request model would take `true` as 1.
pub fn refuse_bool_numbers(body: &Map<String, Value>, keys: &[&str]) -> Result<(), String> {
    for key in keys {
        if let Some(v @ Value::Bool(_)) = body.get(*key) {
            return Err(format!(
                "{key} must be a number, not a boolean; got {}",
                py_value_repr(v)
            ));
        }
    }
    Ok(())
}

/// Refuses a field outside `fields`, listed as Python lists `sorted(set(body) - fields)`.
pub fn refuse_unknown(body: &Map<String, Value>, fields: &[&str]) -> Result<(), String> {
    let mut unknown: Vec<&String> = body
        .keys()
        .filter(|k| !fields.contains(&k.as_str()))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort();
    let listed = Value::Array(
        unknown
            .into_iter()
            .map(|k| Value::from(k.as_str()))
            .collect(),
    );
    Err(format!("unsupported field(s) {}", py_value_repr(&listed)))
}

/// M*'s per-request prefix cache opt-out, as on chat completions.
pub fn prefix_cache(
    body: &Map<String, Value>,
    chat: &mut Map<String, Value>,
) -> Result<(), String> {
    if let Some(v) = body.get("prefix_cache") {
        if !v.is_boolean() {
            return Err(format!(
                "prefix_cache must be a boolean; got {}",
                py_value_repr(v)
            ));
        }
        chat.insert("prefix_cache".into(), v.clone());
    }
    Ok(())
}

/// How hard an agent asks the model to think.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Effort {
    Low,
    Medium,
    High,
    /// The client's top level (`xhigh`, `max`).
    Top,
}

/// The template's `reasoning_effort` for `effort`, by GLM's level names, or the
/// template's lowest where it has no such level. High stays high: GLM's `max`
/// nearly doubles an agent's output tokens. `asked` names the field in a refusal.
pub fn template_level(
    effort: Effort,
    adapter: &dyn OpenAIAdapter,
    asked: &str,
) -> Result<Map<String, Value>, String> {
    let levels = adapter.reasoning_efforts();
    let Some(lowest) = levels.first() else {
        return Err(format!("{asked}: this model has no reasoning levels"));
    };
    let wanted = match effort {
        Effort::Low => "low",
        Effort::Medium | Effort::High => "high",
        Effort::Top => "max",
    };
    let level = if levels.iter().any(|l| l == wanted) {
        wanted
    } else {
        lowest.as_str()
    };
    Ok(Map::from_iter([(
        "reasoning_effort".to_string(),
        Value::from(level),
    )]))
}

/// What an image or a document (`kind`) in an agent request reads as. The
/// agent routes serve text chats, so one in an earlier turn or in a tool's
/// result (a PNG Claude Code reads, Codex's `view_image`) is a placeholder that
/// says so: the model knows something was there that it can't see. One in the
/// last user message (`last`), which asks about it, is a 400.
pub fn media_text(kind: &str, last: bool) -> Result<String, String> {
    let (article, unread) = match kind {
        "image" => ("an", "this model can't view images"),
        _ => ("a", "this model can't read documents"),
    };
    if last {
        return Err(format!("the last user message sends {article} {kind}, and {unread}"));
    }
    Ok(format!("[{kind} removed: {unread}]"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_integer_past_64_bits_is_found_outside_strings_only() {
        let found = |json: &str| json_found(json.as_bytes());
        fn json_found(bytes: &[u8]) -> Option<String> {
            json(bytes).err()
        }
        assert_eq!(found(r#"{"a": 18446744073709551615, "b": -9223372036854775808}"#), None);
        assert_eq!(found(r#"{"a": [1, 18446744073709551617]}"#).as_deref(), Some("18446744073709551617 is out of range"));
        assert_eq!(found(r#"{"a": -9223372036854775809}"#).as_deref(), Some("-9223372036854775809 is out of range"));
        // a float, however large, is a float; digits in a string are text
        assert_eq!(found(r#"{"a": 1e300, "b": 123456789012345678901.5}"#), None);
        assert_eq!(found(r#"{"a": "99999999999999999999 \" 99999999999999999999"}"#), None);
        let digits = format!(r#"{{"a": {}}}"#, "9".repeat(5000));
        assert!(found(&digits).unwrap().contains("value has 5000 digits"));
    }
}
