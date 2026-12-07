//! What `/v1/messages` (`crate::anthropic`) and `/v1/responses`
//! (`crate::responses`) share in translating their requests onto a chat for the
//! model's adapter; each answers in its own [`WireFormat`].

use std::borrow::Cow;
use std::collections::HashMap;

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
    // in JSON's grammar (a RawValue reads no number), what the Python route refuses in its words
    let Some(text) = grammatical(bytes) else {
        return serde_json::from_slice(bytes).map_err(|e| e.to_string());
    };
    serde_json::from_str(&numbers_read(text, false)?).map_err(|e| e.to_string())
}

/// `bytes` as text, if they are JSON's grammar.
pub fn grammatical(bytes: &[u8]) -> Option<&str> {
    let text = std::str::from_utf8(bytes).ok()?;
    serde_json::from_str::<&serde_json::value::RawValue>(text).ok().map(|_| text)
}

/// The body `text`, JSON's grammar, as serde is to read it to read what
/// `router._json_body` reads, or its refusal of a number in the body, in its
/// words and order. First what Python's json refuses as it reads the text, at
/// the first such number in it, in a value a key written twice drops too: an
/// integer past 4300 digits (`int` refuses it), and but in a Messages body
/// (`inputs`) a number past a double (`1e400`, infinity to Python). Then what
/// `router._first_wide` refuses in the body as a dict keeps it (`tree`), in
/// its order: an integer past 64 bits, which serde would read as a float, and
/// in a Messages body a number past a double, past each message's
/// `content[*].input` object, which is a call's (`anthropic::body`). A number
/// serde reads no double of (`1e400`, an integer of 310 digits) that a dropped
/// value holds, which a dict never reads, is a 0 in the copy serde reads,
/// padded to its length so that serde places an error where it is in the body.
pub fn numbers_read(text: &str, inputs: bool) -> Result<Cow<'_, str>, String> {
    use crate::protocol::{first_number, is_integer, is_past_double, is_wide};
    let too_long = |t: &str| too_many_digits(t).filter(|_| is_integer(t));
    let read = first_number(text.as_bytes(), |t| too_long(t).is_some() || (!inputs && is_past_double(t)));
    if let Some(token) = read {
        return Err(too_long(token).unwrap_or_else(|| format!("{token} is out of range")));
    }
    // the body as a dict keeps it is read only when it holds a number serde reads otherwise or not at all, and
    // not past serde's 128 levels, where it refuses the body, which only a call's input may nest past
    let unread = |t: &str| !t.parse::<f64>().is_ok_and(f64::is_finite);
    if first_number(text.as_bytes(), |t| is_wide(t) || unread(t)).is_none() || (!inputs && nests_past(text, 128)) {
        return Ok(Cow::Borrowed(text));
    }
    let nodes = tree(text);
    // each value with where it is, as `_first_wide` walks the body: the body, its messages list, a message, its
    // content list, a block
    #[derive(Clone, Copy, PartialEq)]
    enum At {
        Body,
        Messages,
        Message,
        Content,
        Block,
        Other,
    }
    let mut stack = vec![(0, if inputs { At::Body } else { At::Other })];
    while let Some((n, at)) = stack.pop() {
        match &nodes[n] {
            Node::Leaf(t) => {
                let number = t.starts_with(|c: char| c == '-' || c.is_ascii_digit());
                if number && (is_wide(t) || (inputs && is_past_double(t))) {
                    return Err(format!("{t} is out of range"));
                }
            }
            Node::Array(items) => {
                let inner = match at {
                    At::Messages => At::Message,
                    At::Content => At::Block,
                    _ => At::Other,
                };
                stack.extend(items.iter().rev().map(|&item| (item, inner)));
            }
            Node::Object(members) => {
                for (key, item) in members.iter().rev() {
                    if at == At::Block && key == "\"input\"" && matches!(nodes[*item], Node::Object(_)) {
                        continue;
                    }
                    let inner = match (at, key.as_str()) {
                        (At::Body, "\"messages\"") => At::Messages,
                        (At::Message, "\"content\"") => At::Content,
                        _ => At::Other,
                    };
                    stack.push((*item, inner));
                }
            }
        }
    }
    // the nodes the body holds; any other a value a key written twice drops
    let mut held = vec![false; nodes.len()];
    let mut stack = vec![0];
    while let Some(n) = stack.pop() {
        held[n] = true;
        match &nodes[n] {
            Node::Leaf(_) => {}
            Node::Array(items) => stack.extend(items),
            Node::Object(members) => stack.extend(members.iter().map(|(_, item)| *item)),
        }
    }
    let number = |t: &str| t.starts_with(|c: char| c == '-' || c.is_ascii_digit());
    let mut copy: Option<Vec<u8>> = None;
    for (node, held) in nodes.iter().zip(held) {
        if let Node::Leaf(t) = node {
            if !held && number(t) && unread(t) {
                let b = copy.get_or_insert_with(|| text.as_bytes().to_vec());
                let at = t.as_ptr() as usize - text.as_ptr() as usize;
                b[at..at + t.len()].fill(b' ');
                b[at] = b'0';
            }
        }
    }
    Ok(match copy {
        None => Cow::Borrowed(text),
        Some(b) => Cow::Owned(String::from_utf8(b).expect("ASCII written over an ASCII number")),
    })
}

/// Whether the JSON text `text` nests past `levels` arrays and objects.
fn nests_past(text: &str, levels: usize) -> bool {
    let b = text.as_bytes();
    let (mut depth, mut i) = (0usize, 0);
    while i < b.len() {
        match b[i] {
            b'"' => {
                i += 1;
                while b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
            }
            b'[' | b'{' => {
                depth += 1;
                if depth > levels {
                    return true;
                }
            }
            b']' | b'}' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    false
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

/// One value of a JSON text, read by `tree`.
pub enum Node<'a> {
    /// A string, number, `true`, `false` or `null`, as written.
    Leaf(&'a str),
    Array(Vec<usize>),
    /// The members in order, each key as `string` writes it.
    Object(Vec<(String, usize)>),
}

/// The JSON text `text` (JSON's grammar) as Python's json reads it, its first
/// node the whole: an object's members in order, a key written twice once, at
/// its first place with its last value, as a dict keeps them. Keys equal as
/// read are equal as `string` writes them; the value a key written twice drops
/// is a node no other node holds. Read without recursion, as deep as the text
/// goes.
pub fn tree(text: &str) -> Vec<Node<'_>> {
    let b = text.as_bytes();
    let mut nodes = Vec::new();
    // each open container: its node, the key read for its next member, and where each of its keys is
    let mut open = Vec::<Open>::new();
    let mut i = 0;
    while i < b.len() {
        let start = i;
        match b[i] {
            b' ' | b'\t' | b'\n' | b'\r' | b',' | b':' => {
                i += 1;
                continue;
            }
            b']' | b'}' => {
                open.pop();
                i += 1;
                continue;
            }
            b'[' | b'{' => {
                nodes.push(if b[i] == b'[' { Node::Array(Vec::new()) } else { Node::Object(Vec::new()) });
                attach(&mut nodes, &mut open);
                open.push((nodes.len() - 1, None, None));
                i += 1;
                continue;
            }
            b'"' => {
                i += 1;
                while b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                i += 1;
                // an object's string with no key before it is its next key
                if let Some((top, key @ None, _)) = open.last_mut() {
                    if matches!(nodes[*top], Node::Object(_)) {
                        *key = Some(string(&text[start..i]));
                        continue;
                    }
                }
            }
            b't' | b'n' => i += 4,
            b'f' => i += 5,
            _ => {
                while i < b.len() && matches!(b[i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    i += 1;
                }
            }
        }
        nodes.push(Node::Leaf(&text[start..i]));
        attach(&mut nodes, &mut open);
    }
    nodes
}

/// An open container in `tree`: its node, the key read for its next member,
/// and past a few members where each of its keys is.
type Open = (usize, Option<String>, Option<Box<HashMap<String, usize>>>);

/// The last node into the open container, under its pending key in an object.
fn attach(nodes: &mut [Node], open: &mut [Open]) {
    const FEW: usize = 8;
    let id = nodes.len() - 1;
    let Some((parent, key, at)) = open.last_mut() else { return };
    match &mut nodes[*parent] {
        Node::Array(items) => items.push(id),
        Node::Object(members) => {
            let key = key.take().unwrap_or_default();
            let found = match at {
                Some(at) => at.get(&key).copied(),
                None => members.iter().position(|(k, _)| *k == key),
            };
            match found {
                Some(k) => members[k].1 = id,
                None => {
                    if let Some(at) = at {
                        at.insert(key.clone(), members.len());
                    }
                    members.push((key, id));
                    if at.is_none() && members.len() > FEW {
                        *at = Some(Box::new(members.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect()));
                    }
                }
            }
        }
        Node::Leaf(_) => {}
    }
}

/// The JSON string literal `literal` as `serving_messages._input_text` writes
/// it back: as Python's json writes the string it reads, with
/// `ensure_ascii=False`, but a lone surrogate as its `\udxxx` escape. Strings
/// equal as read are written alike.
pub fn string(literal: &str) -> String {
    let b = literal.as_bytes();
    let (mut out, mut i, mut run) = (String::from('"'), 1, 1);
    let unit = |at: usize| u32::from_str_radix(&literal[at..at + 4], 16).unwrap_or(0xfffd);
    while b[i] != b'"' {
        if b[i] != b'\\' {
            // JSON's text in a string needs no escape
            i += 1;
            continue;
        }
        out.push_str(&literal[run..i]);
        let (c, len) = match b[i + 1] {
            b'b' => (Some('\u{8}'), 2),
            b'f' => (Some('\u{c}'), 2),
            b'n' => (Some('\n'), 2),
            b'r' => (Some('\r'), 2),
            b't' => (Some('\t'), 2),
            b'u' => {
                let high = unit(i + 2);
                let low = (b.get(i + 6..i + 8) == Some(b"\\u")).then(|| unit(i + 8));
                match (high, low) {
                    (0xd800..=0xdbff, Some(low @ 0xdc00..=0xdfff)) => {
                        (char::from_u32(0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00)), 12)
                    }
                    // None: a lone surrogate, which is no char
                    _ => (char::from_u32(high), 6),
                }
            }
            other => (Some(other as char), 2), // `"`, `\`, `/`
        };
        match c {
            Some(c) => push_char(&mut out, c),
            None => out.push_str(&format!("\\u{:04x}", unit(i + 2))),
        }
        i += len;
        run = i;
    }
    out.push_str(&literal[run..i]);
    out.push('"');
    out
}

/// `c` as Python's json writes it in a string with `ensure_ascii=False`.
fn push_char(out: &mut String, c: char) {
    match c {
        '"' => out.push_str("\\\""),
        '\\' => out.push_str("\\\\"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        '\u{8}' => out.push_str("\\b"),
        '\u{c}' => out.push_str("\\f"),
        c if c < ' ' => out.push_str(&format!("\\u{:04x}", c as u32)),
        c => out.push(c),
    }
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
