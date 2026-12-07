//! What `/v1/messages` (`crate::anthropic`) and `/v1/responses`
//! (`crate::responses`) share in translating their requests onto a chat for the
//! model's adapter; each answers in its own [`WireFormat`].

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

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
/// `router._first_wide` refuses in the body as a dict keeps it, in its order,
/// which is the text's (`scan`) but where an object writes a key twice around
/// such a number (`tree`): an integer past 64 bits, which serde would read as
/// a float, and in a Messages body a number past a double, past each message's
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
    // only a number serde reads otherwise or not at all is refused, or kept from serde in a dropped value
    let unread = |t: &str| !t.parse::<f64>().is_ok_and(f64::is_finite);
    // a number of 18 characters with no exponent is within 64 bits and a double, read as written
    let apart = |t: &str| (t.len() > 18 || t.contains(['e', 'E'])) && (is_wide(t) || unread(t));
    if first_number(text.as_bytes(), apart).is_none() {
        return Ok(Cow::Borrowed(text));
    }
    let refused = |t: &str| is_wide(t) || (inputs && is_past_double(t));
    let root = if inputs { At::Body } else { At::Other };
    // the body as a dict keeps it is its text, in order, but in an object that writes a key twice
    let (first, twice) = scan(text, root, refused, apart);
    if !twice {
        return first.map_or(Ok(Cow::Borrowed(text)), |t| Err(format!("{t} is out of range")));
    }
    // serde refuses a Responses body past its 128 levels, which only a call's input may nest past in Messages
    if !inputs && nests_past(text, 128) {
        return Ok(Cow::Borrowed(text));
    }
    let nodes = tree(text);
    let mut stack = vec![(0, root)];
    while let Some((n, at)) = stack.pop() {
        match &nodes[n] {
            Node::Leaf(t) => {
                if t.starts_with(|c: char| c == '-' || c.is_ascii_digit()) && refused(t) {
                    return Err(format!("{t} is out of range"));
                }
            }
            Node::Array(items) => stack.extend(items.iter().rev().map(|&item| (item, at.inner(None)))),
            Node::Object(members) => {
                for (key, item) in members.iter().rev() {
                    if !(at.holds_inputs(key) && matches!(nodes[*item], Node::Object(_))) {
                        stack.push((*item, at.inner(Some(key))));
                    }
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

/// Where a value is, as `router._first_wide` walks a body: the body, its
/// messages list, a message, its content list, a block, or anywhere else (all
/// of a Responses body).
#[derive(Clone, Copy, PartialEq)]
enum At {
    Body,
    Messages,
    Message,
    Content,
    Block,
    Other,
}

impl At {
    /// Where a container here holds its member under `key` (as `string`
    /// writes it), or its item.
    fn inner(self, key: Option<&str>) -> At {
        match (self, key) {
            (At::Body, Some("\"messages\"")) => At::Messages,
            (At::Messages, None) => At::Message,
            (At::Message, Some("\"content\"")) => At::Content,
            (At::Content, None) => At::Block,
            _ => At::Other,
        }
    }

    /// Whether an object here holds a call's input under `key`, which
    /// `_first_wide` passes over when it is an object.
    fn holds_inputs(self, key: &str) -> bool {
        self == At::Block && key == "\"input\""
    }
}

/// The body `text` (JSON's grammar) read once in its order, its whole at
/// `root`, but an object a block holds as its input, which `_first_wide`
/// passes over: the first number `refused` picks, and whether an object that
/// writes a key twice holds a number `apart` picks. Only there is the body as
/// a dict keeps it not its text: the value a key written twice drops is not
/// read, and the one it keeps is read at the key's first place. The reading
/// stops at such an object's end.
fn scan<'a>(text: &'a str, root: At, refused: impl Fn(&str) -> bool, apart: impl Fn(&str) -> bool) -> (Option<&'a str>, bool) {
    const FEW: usize = 8;
    // in `keys`, where an object opens, and where one that writes a key twice is
    const OPEN: usize = usize::MAX;
    const TWICE: usize = usize::MAX - 1;
    let b = text.as_bytes();
    let literal = |at: usize| &text[at..string_end(b, at)];
    let as_read = |literal: &'a str| {
        if literal.contains('\\') {
            Cow::Owned(string(literal))
        } else {
            Cow::Borrowed(literal)
        }
    };
    let same = |a: &'a str, b: &'a str| if a.contains('\\') || b.contains('\\') { as_read(a) == as_read(b) } else { a == b };
    // where each open container is: those in the body's frame, then how many within them are elsewhere (all of
    // whose own are elsewhere too)
    let (mut ats, mut elsewhere) = (Vec::<At>::new(), 0usize);
    // each open object's mark, then where its keys are; past a few keys, which object it is (how many are open),
    // where its first key is and its keys as read, in `many`
    let (mut keys, mut objects) = (Vec::<usize>::new(), 0usize);
    let mut many = Vec::<(usize, usize, HashSet<Cow<'a, str>>)>::new();
    // the key before a value, the first number refused, and where the last number apart is
    let (mut key, mut first, mut last, mut i) = (None::<&'a str>, None, None::<usize>, 0);
    while i < b.len() {
        let start = i;
        let parent = if elsewhere > 0 { Some(At::Other) } else { ats.last().copied() };
        match b[i] {
            b' ' | b'\t' | b'\n' | b'\r' | b',' | b':' => i += 1,
            b']' | b'}' => {
                if elsewhere > 0 {
                    elsewhere -= 1;
                } else {
                    ats.pop();
                }
                if b[i] == b'}' {
                    let mark = keys.iter().rposition(|&k| k >= TWICE).expect("an object closes");
                    let set = many.pop_if(|(object, _, _)| *object == objects);
                    // the object holds a number apart if one is past its first key
                    let first_key = set.map_or_else(|| keys.get(mark + 1).copied(), |(_, at, _)| Some(at));
                    if keys[mark] == TWICE && last > first_key {
                        return (first, true);
                    }
                    keys.truncate(mark);
                    objects -= 1;
                }
                i += 1;
            }
            b'"' => {
                i = string_end(b, i);
                let j = i + b[i..].iter().take_while(|c| matches!(c, b' ' | b'\t' | b'\n' | b'\r')).count();
                if b.get(j) != Some(&b':') {
                    key = None; // a string value
                    continue;
                }
                let k = &text[start..i];
                let mark = keys.iter().rposition(|&k| k >= TWICE).expect("a key is in an object");
                let twice = match many.last_mut().filter(|(object, _, _)| *object == objects) {
                    Some((_, _, set)) => !set.insert(as_read(k)),
                    None if keys[mark + 1..].iter().any(|&seen| same(literal(seen), k)) => true,
                    None => {
                        keys.push(start);
                        if keys.len() - mark - 1 > FEW {
                            let first_key = keys[mark + 1];
                            many.push((objects, first_key, keys.drain(mark + 1..).map(|at| as_read(literal(at))).collect()));
                        }
                        false
                    }
                };
                if twice {
                    keys[mark] = TWICE;
                }
                key = Some(k);
            }
            b'[' | b'{' => {
                let k = key.map(as_read);
                if b[i] == b'{' && parent.zip(k.as_deref()).is_some_and(|(p, k)| p.holds_inputs(k)) {
                    i = value_end(b, i);
                } else {
                    match parent.map_or(root, |p| p.inner(k.as_deref())) {
                        At::Other => elsewhere += 1,
                        here => ats.push(here),
                    }
                    if b[i] == b'{' {
                        keys.push(OPEN);
                        objects += 1;
                    }
                    i += 1;
                }
                key = None;
            }
            b't' | b'n' => (i, key) = (i + 4, None),
            b'f' => (i, key) = (i + 5, None),
            _ => {
                while i < b.len() && matches!(b[i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    i += 1;
                }
                let number = &text[start..i];
                if apart(number) {
                    last = Some(start);
                    if first.is_none() && refused(number) {
                        first = Some(number);
                    }
                }
                key = None;
            }
        }
    }
    (first, false)
}

/// The index past the JSON string literal at `b[start]`.
fn string_end(b: &[u8], start: usize) -> usize {
    let mut i = start + 1;
    while b[i] != b'"' {
        i += if b[i] == b'\\' { 2 } else { 1 };
    }
    i + 1
}

/// The index past the JSON array or object at `b[start]`.
fn value_end(b: &[u8], start: usize) -> usize {
    let (mut depth, mut i) = (0usize, start);
    loop {
        match b[i] {
            b'"' => {
                i = string_end(b, i);
                continue;
            }
            b'[' | b'{' => depth += 1,
            b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
}

/// Whether the JSON text `text` nests past `levels` arrays and objects.
fn nests_past(text: &str, levels: usize) -> bool {
    let b = text.as_bytes();
    let (mut depth, mut i) = (0usize, 0);
    while i < b.len() {
        match b[i] {
            b'"' => {
                i = string_end(b, i);
                continue;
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
                i = string_end(b, i);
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

    #[test]
    fn a_body_is_read_in_one_pass_but_an_object_that_writes_a_key_twice_around_a_number() {
        fn scanned(json: &str, root: At) -> (Option<&str>, bool) {
            let apart = |t: &str| crate::protocol::is_wide(t) || !t.parse::<f64>().is_ok_and(f64::is_finite);
            scan(json, root, crate::protocol::is_wide, apart)
        }
        let w = "18446744073709551617";
        let at = |json: &str| json.replace('W', w);
        // the first number refused in the text's order, a wide one next to a large and a deep value
        assert_eq!(scanned(&at(r#"{"a": [1, -W], "b": W}"#), At::Other), (Some(&*format!("-{w}")), false));
        let deep = format!(r#"{{"z": [{}], "n": {w}, "o": {}1{}}}"#, "0,".repeat(1 << 16) + "0", r#"{"a":"#.repeat(1 << 16), "}".repeat(1 << 16));
        assert_eq!(scanned(&deep, At::Other), (Some(w), false));
        // an object that writes a key twice with no number apart in it is read on, before or after one
        assert_eq!(scanned(&at(r#"{"x": {"a": 1, "a": 1e400}, "b": W}"#), At::Other).1, true);
        assert_eq!(scanned(&at(r#"{"x": {"a": 1, "a": 2}, "b": W}"#), At::Other), (Some(w), false));
        assert_eq!(scanned(&at(r#"{"b": W, "x": {"a": 1, "a": 2}}"#), At::Other), (Some(w), false));
        // one around a number apart is not: the key written as escapes, past a few keys, the number deeper in
        let many: String = (0..12).map(|n| format!(r#""k{n}": 0, "#)).collect();
        for twice in [
            r#"{"a": W, "a": 1}"#.to_string(),
            "{\"a\": 1, \"\\u0061\": W}".to_string(),
            r#"{"a": {"b": [W]}, "a": 1}"#.to_string(),
            format!(r#"{{{many}"k3": W}}"#),
            format!("{{{many}\"w\": W, \"k\\u0033\": 1}}"),
        ] {
            assert_eq!(scanned(&at(&twice), At::Other).1, true, "{twice}");
        }
        assert_eq!(scanned(&at(&format!(r#"{{"b": W, "x": {{{many}"k3": 1}}}}"#)), At::Other), (Some(w), false));
        // keys of objects apart, one in another or after another, are apart
        assert_eq!(scanned(&at(r#"{"a": {"a": W}, "b": {"a": 1}, "c": {"a": 2}}"#), At::Other), (Some(w), false));
        // a call's input is passed over in a Messages body, with its keys
        let sent = at(r#"{"messages": [{"content": [{"input": {"a": W, "a": 1}}, {"input": [W]}]}]}"#);
        assert_eq!(scanned(&sent, At::Body), (Some(w), false));
        assert_eq!(scanned(&sent.replacen(&format!("[{w}]"), "{}", 1), At::Body), (None, false));
        assert_eq!(scanned(&sent, At::Other), (Some(w), true));
    }
}
