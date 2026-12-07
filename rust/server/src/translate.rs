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
/// `router._first_wide` refuses in the body as a dict keeps it, in its order
/// (`walk`): an integer past 64 bits, which serde would read as a float, and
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
    // only a number serde reads otherwise or not at all is refused, or kept from serde in a dropped value; one of
    // 18 characters with no exponent is within 64 bits and a double
    let long = |t: &str| t.len() > 18 || t.contains(['e', 'E']);
    let unread = |t: &str| long(t) && !t.parse::<f64>().is_ok_and(f64::is_finite);
    let b = text.as_bytes();
    if first_number(b, |t| unread(t) || (long(t) && is_wide(t))).is_none() {
        return Ok(Cow::Borrowed(text));
    }
    let refused = |t: &str| long(t) && (is_wide(t) || (inputs && is_past_double(t)));
    let (first, mut dropped) = walk(text, if inputs { At::Body } else { At::Other }, refused);
    if let Some(t) = first {
        return Err(format!("{t} is out of range"));
    }
    // each dropped value but one in another, its numbers serde reads no double of written over
    dropped.sort_unstable();
    let (mut copy, mut past) = (None::<Vec<u8>>, 0);
    for start in dropped {
        if start < past {
            continue;
        }
        past = match b[start] {
            b'[' | b'{' => value_end(b, start),
            b'"' => string_end(b, start),
            _ => start + b[start..].iter().take_while(|c| !matches!(c, b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r')).count(),
        };
        let mut at = start;
        while let Some(t) = first_number(&b[at..past], unread) {
            at = t.as_ptr() as usize - b.as_ptr() as usize;
            let c = copy.get_or_insert_with(|| b.to_vec());
            c[at..at + t.len()].fill(b' ');
            c[at] = b'0';
            at += t.len();
        }
    }
    Ok(match copy {
        None => Cow::Borrowed(text),
        Some(c) => Cow::Owned(String::from_utf8(c).expect("ASCII written over an ASCII number")),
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

/// No number refused, in `Walk`.
const NONE: usize = usize::MAX;
/// On a member's key in `Walk::members`: it is its object's first.
const FIRST: usize = 1 << (usize::BITS - 1);

/// Where `walk` is: in each open array run (an array and the arrays in it)
/// and object member, the first number refused in what is read of it.
struct Walk<'a> {
    /// Whether each open container is an array, a bit each.
    arrays: Vec<u64>,
    open: usize,
    /// Each open array run's first.
    runs: Vec<usize>,
    /// The members of each open object of a few, in the order of their first
    /// places: where its key last is, and the first of the value it wrote.
    members: Vec<(usize, usize)>,
    many: Vec<Many<'a>>,
    /// Each member of a few whose key is written again, by object, its value read.
    again: Vec<(usize, usize)>,
    objects: usize,
    /// The body's first.
    first: usize,
}

/// An open object past a few members, in `Walk`.
struct Many<'a> {
    /// Which object it is, by how many are open.
    object: usize,
    /// The member whose value is read.
    member: usize,
    /// Its members as in `Walk::members`, and each one's place by key as read.
    members: Vec<(usize, usize)>,
    keys: HashMap<Cow<'a, str>, usize>,
}

impl Walk<'_> {
    fn in_array(&self) -> Option<bool> {
        let at = self.open.checked_sub(1)?;
        Some(self.arrays[at / 64] >> (at % 64) & 1 == 1)
    }

    fn opened(&mut self, array: bool) {
        if self.open.is_multiple_of(64) {
            self.arrays.push(0);
        }
        self.arrays[self.open / 64] |= (array as u64) << (self.open % 64);
        self.open += 1;
    }

    fn closed(&mut self) {
        self.open -= 1;
        if self.open.is_multiple_of(64) {
            self.arrays.pop();
        } else {
            self.arrays[self.open / 64] &= !(1 << (self.open % 64));
        }
    }

    /// A value read whole, `first` the first number refused in it.
    fn read(&mut self, first: usize) {
        let objects = self.objects;
        match self.in_array() {
            Some(true) => {
                let run = self.runs.last_mut().expect("an array run");
                *run = (*run).min(first);
            }
            Some(false) => {
                if let Some(many) = self.many.last_mut().filter(|m| m.object == objects) {
                    many.members[many.member].1 = first;
                } else if let Some((_, j)) = self.again.pop_if(|(object, _)| *object == objects) {
                    self.members[j].1 = first;
                } else {
                    self.members.last_mut().expect("a member").1 = first;
                }
            }
            None => self.first = first,
        }
    }
}

/// The body `text` (JSON's grammar) read once, as `router._first_wide` walks
/// the body as a dict keeps it, its whole at `root`: the first number
/// `refused` picks in that order, passing over an object a block holds as its
/// input, and where each value a key written twice drops starts. An object's
/// first is that of its first member, in the order of each key's first place,
/// with a first in the value the key last wrote; an array's is its earliest
/// item's.
fn walk<'a>(text: &'a str, root: At, refused: impl Fn(&str) -> bool) -> (Option<&'a str>, Vec<usize>) {
    const FEW: usize = 8;
    let b = text.as_bytes();
    let blank = |c: &u8| matches!(c, b' ' | b'\t' | b'\n' | b'\r');
    let literal = |at: usize| &text[at..string_end(b, at)];
    let as_read = |literal: &'a str| {
        if literal.contains('\\') {
            Cow::Owned(string(literal))
        } else {
            Cow::Borrowed(literal)
        }
    };
    let same = |a: &'a str, b: &'a str| if a.contains('\\') || b.contains('\\') { as_read(a) == as_read(b) } else { a == b };
    // where the value of the key at `key` starts
    let value_at = |key: usize| {
        let colon = key + b[key..].iter().position(|&c| c == b':').expect("a key's colon");
        colon + 1 + b[colon + 1..].iter().take_while(|c| blank(c)).count()
    };
    let mut w = Walk { arrays: Vec::new(), open: 0, runs: Vec::new(), members: Vec::new(), many: Vec::new(), again: Vec::new(), objects: 0, first: NONE };
    // where each open container is: those in the body's frame, then how many within them are elsewhere (all of
    // whose own are elsewhere too)
    let (mut ats, mut elsewhere) = (Vec::<At>::new(), 0usize);
    // the key before a value, whether the next key is an object's first, the dropped values
    let (mut key, mut fresh, mut dropped, mut i) = (None::<&'a str>, false, Vec::new(), 0);
    while i < b.len() {
        let start = i;
        let parent = if elsewhere > 0 { Some(At::Other) } else { ats.last().copied() };
        match b[i] {
            b' ' | b'\t' | b'\n' | b'\r' | b',' | b':' => i += 1,
            b']' | b'}' => {
                i += 1;
                if elsewhere > 0 {
                    elsewhere -= 1;
                } else {
                    ats.pop();
                }
                w.closed();
                let first = if b[start] == b']' {
                    if w.in_array() == Some(true) {
                        continue; // an array in an array: its run goes on
                    }
                    w.runs.pop().expect("an array run")
                } else {
                    let objects = w.objects;
                    w.objects -= 1;
                    let first = |members: &[(usize, usize)]| members.iter().map(|m| m.1).find(|&f| f != NONE).unwrap_or(NONE);
                    match w.many.pop_if(|m| m.object == objects) {
                        Some(many) => first(&many.members),
                        None => {
                            let at = w.members.iter().rposition(|m| m.0 & FIRST != 0).expect("an object's first member");
                            let found = first(&w.members[at..]);
                            w.members.truncate(at);
                            found
                        }
                    }
                };
                w.read(first);
            }
            b'"' => {
                i = string_end(b, i);
                let colon = i + b[i..].iter().take_while(|c| blank(c)).count();
                if b.get(colon) != Some(&b':') {
                    key = None;
                    w.read(NONE); // a string value
                    continue;
                }
                let k = &text[start..i];
                key = Some(k);
                let objects = w.objects;
                if fresh {
                    fresh = false;
                    w.members.push((start | FIRST, NONE));
                } else if let Some(many) = w.many.last_mut().filter(|m| m.object == objects) {
                    many.member = *many.keys.entry(as_read(k)).or_insert(many.members.len());
                    if many.member < many.members.len() {
                        dropped.push(value_at(many.members[many.member].0));
                        many.members[many.member] = (start, NONE);
                    } else {
                        many.members.push((start, NONE));
                    }
                } else {
                    let at = w.members.iter().rposition(|m| m.0 & FIRST != 0).expect("an object's first member");
                    if let Some(j) = (at..w.members.len()).find(|&j| same(literal(w.members[j].0 & !FIRST), k)) {
                        dropped.push(value_at(w.members[j].0 & !FIRST));
                        w.members[j] = (start | (w.members[j].0 & FIRST), NONE);
                        w.again.push((objects, j));
                    } else {
                        w.members.push((start, NONE));
                        if w.members.len() - at > FEW {
                            let members: Vec<_> = w.members.drain(at..).map(|(k, f)| (k & !FIRST, f)).collect();
                            let keys = members.iter().enumerate().map(|(n, m)| (as_read(literal(m.0)), n)).collect();
                            w.many.push(Many { object: objects, member: members.len() - 1, members, keys });
                        }
                    }
                }
            }
            b'[' | b'{' => {
                i += 1;
                let k = key.take().map(as_read);
                if b[start] == b'{' {
                    let end = i + b[i..].iter().take_while(|c| blank(c)).count();
                    let input = parent.zip(k.as_deref()).is_some_and(|(p, k)| p.holds_inputs(k));
                    if b[end] == b'}' || input {
                        // an empty object, or a call's input, passed over
                        i = if input { value_end(b, start) } else { end + 1 };
                        w.read(NONE);
                        continue;
                    }
                }
                match parent.map_or(root, |p| p.inner(k.as_deref())) {
                    At::Other => elsewhere += 1,
                    here => ats.push(here),
                }
                if b[start] == b'[' {
                    if w.in_array() != Some(true) {
                        w.runs.push(NONE);
                    }
                    w.opened(true);
                } else {
                    w.opened(false);
                    w.objects += 1;
                    fresh = true;
                }
            }
            b't' | b'n' | b'f' => {
                i += if b[i] == b'f' { 5 } else { 4 };
                key = None;
                w.read(NONE);
            }
            _ => {
                while i < b.len() && matches!(b[i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    i += 1;
                }
                key = None;
                w.read(if refused(&text[start..i]) { start } else { NONE });
            }
        }
    }
    let first = (w.first != NONE).then(|| {
        let n = b[w.first..].iter().take_while(|c| matches!(c, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')).count();
        &text[w.first..w.first + n]
    });
    (first, dropped)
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
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    /// The test binary's allocator: the system's, counting the bytes each
    /// thread holds and the most it has held since `held_from_now`.
    struct Counting;

    thread_local! {
        static HELD: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    }

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let _ = HELD.try_with(|h| {
                let (now, most) = h.get();
                h.set((now + layout.size(), most.max(now + layout.size())));
            });
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            let _ = HELD.try_with(|h| h.set((h.get().0.saturating_sub(layout.size()), h.get().1)));
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static COUNTING: Counting = Counting;

    /// A function that tells the most bytes this thread has held past what it
    /// holds now.
    fn held_from_now() -> impl Fn() -> usize {
        let now = HELD.with(|h| {
            h.set((h.get().0, h.get().0));
            h.get().0
        });
        move || HELD.with(|h| h.get().1) - now
    }

    #[test]
    fn reading_a_bodys_numbers_holds_little_past_its_text() {
        // a key written twice around a wide integer, next to a deep or a large value, on either route
        let w = "18446744073709551617";
        let n = 4 << 20;
        let deep = "[".repeat(n) + &"]".repeat(n);
        let zeros = format!("[{}0]", "0,".repeat(n));
        for value in [deep, zeros] {
            for (inputs, nested) in [(true, "metadata"), (false, "metadata"), (true, "messages")] {
                let body = format!(r#"{{"{nested}": {{"n": {w}, "n": 1, "m": [{w}], "d": {value}}}}}"#);
                let held = held_from_now();
                let read = numbers_read(&body, inputs);
                let most = held();
                assert_eq!(read.err(), Some(format!("{w} is out of range")));
                // a bit for each open array, as a stack of words that grows by doubling
                assert!(most < body.len() / 4, "{most} bytes held for {} of text", body.len());
            }
        }
    }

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
    fn a_body_is_read_once_in_the_order_a_dict_keeps_it() {
        let (w, v) = ("18446744073709551617", "18446744073709551618");
        let at = |json: &str| json.replace('W', w).replace('V', v);
        let first = |json: &str, root| walk(&at(json), root, crate::protocol::is_wide).0.map(str::to_string);
        let dropped = |json: &str| walk(&at(json), At::Other, crate::protocol::is_wide).1.len();
        // the text's order with no key written twice: an array's earliest, past a large and a deep value
        assert_eq!(first(r#"{"a": [1, -W], "b": V}"#, At::Other), Some(format!("-{w}")));
        let deep = format!(r#"{{"z": [{}], "o": {}1{}, "n": W}}"#, "0,".repeat(1 << 16) + "0", r#"{"a":"#.repeat(1 << 16), "}".repeat(1 << 16));
        assert_eq!(first(&deep, At::Other).as_deref(), Some(w));
        let empty = r#"{"e": {}, "f": [], "g": [[{}]], "t": true, "n": null, "s": "W", "x": false, "v": V}"#;
        assert_eq!(first(empty, At::Other).as_deref(), Some(v));
        // a key written again: its last value at its first place, the one before dropped, the key as read
        for (json, kept, drops) in [
            (r#"{"a": 1, "b": W, "a": V}"#, Some(v), 1),
            (r#"{"a": W, "a": 1}"#, None, 1),
            ("{\"a\": W, \"\\u0061\": 1}", None, 1),
            (r#"{"a": W, "b": 1, "a": 2, "a": V}"#, Some(v), 2),
            (r#"{"x": {"a": W, "a": 1}, "y": V}"#, Some(v), 1),
            (r#"[{"a": W, "b": 1, "a": 2}, V]"#, Some(v), 1),
            (r#"[[[{"a": 1, "a": W}]], V]"#, Some(w), 1),
            (r#"{"a": {"b": [W]}, "c": V, "a": {"d": 1, "d": {}}}"#, Some(v), 2),
            (r#"{"a": {"a": W}, "b": {"a": 1}}"#, Some(w), 0),
        ] {
            assert_eq!(first(json, At::Other).as_deref(), kept, "{json}");
            assert_eq!(dropped(json), drops, "{json}");
        }
        let json = at(r#"{"a": 1, "b": W, "a": V}"#);
        assert_eq!(walk(&json, At::Other, crate::protocol::is_wide).1, vec![json.find(": 1").unwrap() + 2]);
        // past a few keys, in a set, as read
        let many: String = (0..12).map(|n| format!(r#""k{n}": 0, "#)).collect();
        assert_eq!(first(&format!(r#"{{{many}"m": W, "k3": V}}"#), At::Other).as_deref(), Some(v));
        assert_eq!(first(&format!("{{{many}\"m\": W, \"k\\u0033\": V}}"), At::Other).as_deref(), Some(v));
        assert_eq!(first(&format!(r#"{{"k3": W, {many}"k3": 1}}"#), At::Other), None);
        // past serde's levels, a key written again
        let levels = format!(r#"{{"n": W, "n": 1, "m": V, "d": {}{}}}"#, "[".repeat(300), "]".repeat(300));
        assert_eq!(first(&levels, At::Other).as_deref(), Some(v));
        // a call's input is passed over in a Messages body, the value its key last wrote
        let sent = |blocks: &str| format!(r#"{{"messages": [{{"content": [{blocks}]}}]}}"#);
        assert_eq!(first(&sent(r#"{"input": {"a": W}}, {"input": [V]}"#), At::Body).as_deref(), Some(v));
        assert_eq!(first(&sent(r#"{"input": {"a": W}}, {"input": [V]}"#), At::Other).as_deref(), Some(w));
        assert_eq!(first(&sent(r#"{"input": {"a": 1}, "input": [W]}"#), At::Body).as_deref(), Some(w));
        assert_eq!(first(&sent(r#"{"input": [W], "input": {"a": V}}"#), At::Body), None);
        assert_eq!(first(&sent("{\"\\u0069nput\": {\"a\": W}}"), At::Body), None);
    }
}
