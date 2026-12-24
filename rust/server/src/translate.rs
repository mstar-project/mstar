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

/// The body as JSON, or what is wrong with it: a number serde holds no double
/// of, or would read an integer past 64 bits of as a float, is refused as the
/// Python route refuses it (`router._json_body`), in its words.
pub fn json(bytes: &[u8]) -> Result<Value, String> {
    // in JSON's grammar (a RawValue reads no number)
    if let Some(refused) = grammatical(bytes).and_then(|text| read_refusal(text, false)) {
        return Err(refused);
    }
    serde_json::from_slice(bytes).map_err(|e| e.to_string())
}

/// `bytes` as text, if they are JSON's grammar.
pub fn grammatical(bytes: &[u8]) -> Option<&str> {
    let text = std::str::from_utf8(bytes).ok()?;
    serde_json::from_str::<&serde_json::value::RawValue>(text).ok().map(|_| text)
}

/// What `router._json_body` refuses in the body `text` (JSON's grammar), in
/// its words. First what Python's json refuses as it reads the text, at the
/// first such number in it, wherever it is (in a value a key written twice
/// drops too): an integer past 4300 digits (`int` refuses it), and but in a
/// Messages body (`inputs`) a number past a double (`1e400`, infinity to
/// Python). Then, but in a Messages body, which `anthropic::body` reads apart
/// around each call's input (`kept_refusal`), what `router._first_wide`
/// refuses: an integer past 64 bits, which serde would read as a float, the
/// first in the text, where a key is written twice too.
pub fn read_refusal(text: &str, inputs: bool) -> Option<String> {
    use crate::protocol::{first_number, is_integer, is_past_double, is_wide};
    let b = text.as_bytes();
    if inputs && !digits_past_4300(b) {
        return None;
    }
    let too_long = |t: &str| too_many_digits(t).filter(|_| is_integer(t));
    // one pass: where the first integer past 64 bits is, while one Python refuses as it reads is looked for
    let wide = std::cell::Cell::new(None);
    let read = first_number(b, |t| {
        if !long(t) {
            return false;
        }
        if too_long(t).is_some() || (!inputs && is_past_double(t)) {
            return true;
        }
        if !inputs && wide.get().is_none() && is_wide(t) {
            wide.set(Some((t.as_ptr() as usize - b.as_ptr() as usize, t.len())));
        }
        false
    });
    let token = read.or_else(|| wide.get().map(|(at, n)| &text[at..at + n]))?;
    Some(too_long(token).unwrap_or_else(|| format!("{token} is out of range")))
}

/// What `router._first_wide` refuses in the JSON value `json`, a value of a
/// Messages body other than a call's input (`anthropic::body`): the first
/// integer past 64 bits, which serde would read as a float, or number past a
/// double. Python walks the body as a dict keeps it, which is the text's order
/// but where a key is written twice: a value the key drops is read here too,
/// and refused where Python reads the body.
pub fn kept_refusal(json: &str) -> Option<String> {
    use crate::protocol::{first_number, is_past_double, is_wide};
    first_number(json.as_bytes(), |t| long(t) && (is_wide(t) || is_past_double(t)))
        .map(|token| format!("{token} is out of range"))
}

/// Whether `b` holds more than 4300 digits in a row, which an integer `int`
/// refuses needs: such a run holds a byte at a multiple of 4300.
fn digits_past_4300(b: &[u8]) -> bool {
    const LIMIT: usize = 4300;
    (0..b.len()).step_by(LIMIT).any(|at| {
        let ahead = b[at..].iter().take_while(|c| c.is_ascii_digit()).count();
        ahead > 0 && ahead + b[..at].iter().rev().take_while(|c| c.is_ascii_digit()).count() > LIMIT
    })
}

/// Whether the number literal `token` may be past 64 bits or a double: one of
/// 18 characters with no exponent is within both.
fn long(token: &str) -> bool {
    token.len() > 18 || token.contains(['e', 'E'])
}

/// Python's `int` refusal of the integer literal `token` past its 4300 digits.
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

    #[test]
    fn a_number_is_refused_first_as_pythons_json_reads_it_then_in_the_text() {
        let (w, v) = ("18446744073709551617", "18446744073709551618");
        let refused = |json: &str| json_refused(json.replace('W', w).replace('V', v));
        fn json_refused(text: String) -> Option<String> {
            json(text.as_bytes()).err()
        }
        let out = |token: &str| Some(format!("{token} is out of range"));
        // the text's order: an array's earliest, past a large and a deep value
        assert_eq!(refused(r#"{"a": [1, -W], "b": V}"#), out(&format!("-{w}")));
        let deep = format!(r#"{{"z": [{}], "o": {}1{}, "n": W}}"#, "0,".repeat(1 << 16) + "0", r#"{"a":"#.repeat(1 << 16), "}".repeat(1 << 16));
        assert_eq!(refused(&deep), out(w));
        let empty = r#"{"e": {}, "f": [], "g": [[{}]], "t": true, "n": null, "s": "W", "x": false, "v": V}"#;
        assert_eq!(refused(empty), out(v));
        // a key holding what a value holds is text
        for key in [":", ":{", "[", "{\\\":[", "\\\"", "\\\\", "W", "1e400"] {
            assert_eq!(refused(&format!(r#"{{"{key}": 1, "{key}": [{{"{key}": V}}]}}"#)), out(v), "{key}");
        }
        // what Python's json refuses as it reads, before an integer past 64 bits earlier in the text, in a value a
        // key written twice drops too: a number past a double, an integer past 4300 digits (not a float of as many)
        assert_eq!(refused(r#"{"n": W, "m": [1e400]}"#), out("1e400"));
        assert_eq!(refused(r#"{"m": 1e400, "m": 1}"#), out("1e400"));
        let digits = format!(r#"{{"n": W, "t": {}, "t": 0}}"#, "9".repeat(4301));
        assert!(refused(&digits).unwrap().starts_with("Exceeds the limit (4300 digits)"), "{digits}");
        let long = "1".repeat(5000) + ".0e400";
        assert_eq!(refused(&format!(r#"{{"n": W, "m": {long}}}"#)), out(&long));
        // a key written twice: the value it drops is read too, which Python's dict does not read
        assert_eq!(refused(r#"{"a": W, "a": 1}"#), out(w));
        assert_eq!(refused(r#"{"a": 1, "b": W, "a": V}"#), out(w));
        // in a Messages body's values, a number past a double is read with an integer past 64 bits, in the text's
        // order; the body is read whole for an integer past 4300 digits only, wherever its digits begin
        assert_eq!(kept_refusal(&format!("[{w}, 1e400]")), out(w));
        assert_eq!(kept_refusal(&format!("[1e400, {w}]")), out("1e400"));
        assert_eq!(read_refusal(&format!("[1e400, {w}]"), true), None);
        for at in [0, 1, 4299, 4300, 4301, 8599] {
            let digits = format!(r#"{{"{}": [{}]}}"#, "k".repeat(at), "9".repeat(4301));
            assert!(read_refusal(&digits, true).is_some_and(|r| r.contains("value has 4301 digits")), "{at}");
            assert_eq!(read_refusal(&digits.replace(&"9".repeat(4301), &"9".repeat(4300)), true), None, "{at}");
            assert_eq!(read_refusal(&digits.replace('[', "[\"").replace(']', "\"]"), true), None, "{at}");
        }
    }
}
