//! A Messages body as the Python route reads it (`router._json_body`), with
//! each `tool_use` input read from the body's own text: it is a call the model
//! wrote, sent back, and as a `Value` a number past 64 bits in it would read as
//! a float, and a value nested past serde's 128 levels not at all.

use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;

use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use crate::adapters::py_float_repr;

/// A Messages body: `json`, with each message's `content[*].input` object in
/// `inputs` by (message, block) as `serving_messages._assistant` passes it on
/// as a call's arguments (`canonical`), and `{}` in its place in `json`.
pub struct Body {
    pub json: Value,
    pub inputs: HashMap<(usize, usize), String>,
}

/// The body `bytes` as JSON, or what is wrong with it, in the Python route's
/// words where they are not serde's: an integer past 64 bits is refused but in
/// a `content[*].input` object, which `router._first_wide` passes over too.
pub fn parse(bytes: &[u8]) -> Result<Body, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| crate::translate::json(bytes).err().unwrap_or_default())?;
    let raw: &RawValue = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let read = Read(text);
    let mut inputs = HashMap::new();
    let Some(top) = read.members(raw)? else {
        return Ok(Body { json: read.value(raw)?, inputs });
    };
    let mut body = Map::new();
    for (key, raw) in top {
        let v = if key == "messages" { read.messages(raw, &mut inputs)? } else { read.value(raw)? };
        body.insert(key, v);
    }
    Ok(Body { json: Value::Object(body), inputs })
}

type Inputs = HashMap<(usize, usize), String>;

/// The body's text, each of its values read apart, an error in one placed in
/// the body as serde places one in the whole.
struct Read<'a>(&'a str);

impl<'a> Read<'a> {
    fn messages(&self, raw: &'a RawValue, inputs: &mut Inputs) -> Result<Value, String> {
        let Some(items) = self.items(raw)? else { return self.value(raw) };
        let mut out = Vec::with_capacity(items.len());
        for (i, raw) in items.into_iter().enumerate() {
            let Some(fields) = self.members(raw)? else {
                out.push(self.value(raw)?);
                continue;
            };
            let mut message = Map::new();
            for (key, raw) in fields {
                let v = if key == "content" { self.content(i, raw, inputs)? } else { self.value(raw)? };
                message.insert(key, v);
            }
            out.push(Value::Object(message));
        }
        Ok(Value::Array(out))
    }

    fn content(&self, i: usize, raw: &'a RawValue, inputs: &mut Inputs) -> Result<Value, String> {
        let Some(blocks) = self.items(raw)? else { return self.value(raw) };
        let mut out = Vec::with_capacity(blocks.len());
        for (j, raw) in blocks.into_iter().enumerate() {
            let Some(fields) = self.members(raw)? else {
                out.push(self.value(raw)?);
                continue;
            };
            let mut block = Map::new();
            for (key, raw) in fields {
                let v = if key == "input" && raw.get().starts_with('{') {
                    inputs.insert((i, j), canonical(raw.get())?);
                    Value::Object(Map::new())
                } else {
                    self.value(raw)?
                };
                block.insert(key, v);
            }
            out.push(Value::Object(block));
        }
        Ok(Value::Array(out))
    }

    /// `raw` as a `Value`, refused as `translate::json` refuses a body.
    fn value(&self, raw: &RawValue) -> Result<Value, String> {
        if let Some(refusal) = crate::translate::numbers_refused(raw.get().as_bytes()) {
            return Err(refusal);
        }
        serde_json::from_str(raw.get()).map_err(|e| self.placed(raw, e))
    }

    fn items(&self, raw: &'a RawValue) -> Result<Option<Vec<&'a RawValue>>, String> {
        if !raw.get().starts_with('[') {
            return Ok(None);
        }
        serde_json::from_str(raw.get()).map(Some).map_err(|e| self.placed(raw, e))
    }

    fn members(&self, raw: &'a RawValue) -> Result<Option<Vec<(String, &'a RawValue)>>, String> {
        if !raw.get().starts_with('{') {
            return Ok(None);
        }
        serde_json::from_str::<Members>(raw.get()).map(|m| Some(m.0)).map_err(|e| self.placed(raw, e))
    }

    /// `e`, serde's error reading `raw`, at its line and column in the body.
    fn placed(&self, raw: &RawValue, e: serde_json::Error) -> String {
        let message = e.to_string();
        let at = format!(" at line {} column {}", e.line(), e.column());
        let Some(what) = message.strip_suffix(&at).filter(|_| e.line() > 0) else {
            return message;
        };
        // raw is a slice of the body, which starts on the body's line `line` after `column` bytes
        let before = &self.0[..raw.get().as_ptr() as usize - self.0.as_ptr() as usize];
        let line = before.matches('\n').count() + e.line();
        let column = e.column() + if e.line() == 1 { before.len() - before.rfind('\n').map_or(0, |n| n + 1) } else { 0 };
        format!("{what} at line {line} column {column}")
    }
}

/// An object's members in order, a key written twice once, at its first place
/// with its last value, as a dict reads them.
struct Members<'a>(Vec<(String, &'a RawValue)>);

impl<'a> Deserialize<'a> for Members<'a> {
    fn deserialize<D: Deserializer<'a>>(d: D) -> Result<Self, D::Error> {
        struct Read<'a>(PhantomData<&'a ()>);
        impl<'a> Visitor<'a> for Read<'a> {
            type Value = Members<'a>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'a>>(self, mut map: A) -> Result<Members<'a>, A::Error> {
                let (mut out, mut at) = (Vec::<(String, &'a RawValue)>::new(), HashMap::<String, usize>::new());
                while let Some((key, v)) = map.next_entry::<String, &'a RawValue>()? {
                    match at.get(&key) {
                        Some(&k) => out[k].1 = v,
                        None => {
                            at.insert(key.clone(), out.len());
                            out.push((key, v));
                        }
                    }
                }
                Ok(Members(out))
            }
        }
        d.deserialize_map(Read(PhantomData))
    }
}

/// One JSON value read apart in `canonical`, each string and key as written
/// back.
enum Node {
    Leaf(String),
    Array(Vec<usize>),
    /// The members in order, and where each key is among them.
    Object(Vec<(String, usize)>, HashMap<String, usize>),
}

/// The JSON object `text` as `serving_messages._input_text` writes an input
/// back: as `json.dumps(json.loads(text), ensure_ascii=False)` does, but a
/// lone surrogate as its `\udxxx` escape (no text, which a call the model
/// wrote may hold escaped) and a number past a double as written (Python
/// reads it as infinity). A key written twice is read as a dict reads it, and
/// an integer past Python's 4300 digits refused as `router._json_body`
/// refuses it. Read without recursion, as deep as the text goes.
pub fn canonical(text: &str) -> Result<String, String> {
    let b = text.as_bytes();
    let (mut nodes, mut open) = (Vec::<Node>::new(), Vec::<(usize, Option<String>)>::new());
    let mut i = 0;
    while i < b.len() {
        let leaf = match b[i] {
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
                let node = if b[i] == b'[' { Node::Array(Vec::new()) } else { Node::Object(Vec::new(), HashMap::new()) };
                nodes.push(node);
                attach(&mut nodes, &mut open);
                open.push((nodes.len() - 1, None));
                i += 1;
                continue;
            }
            b'"' => {
                let (s, end) = string(text, i);
                i = end;
                // an object's string with no key before it is the next key: one written back
                // as one Python string is written, so keys equal as written equal as read
                if let Some((top, key @ None)) = open.last_mut() {
                    if matches!(nodes[*top], Node::Object(..)) {
                        *key = Some(s);
                        continue;
                    }
                }
                s
            }
            b't' | b'f' | b'n' => {
                let word = match b[i] {
                    b't' => "true",
                    b'f' => "false",
                    _ => "null",
                };
                i += word.len();
                word.to_string()
            }
            _ => {
                let start = i;
                while i < b.len() && matches!(b[i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    i += 1;
                }
                number(&text[start..i])?
            }
        };
        nodes.push(Node::Leaf(leaf));
        attach(&mut nodes, &mut open);
    }
    Ok(written(&nodes))
}

/// The last node into the open container, under its pending key in an object.
fn attach(nodes: &mut [Node], open: &mut [(usize, Option<String>)]) {
    let id = nodes.len() - 1;
    let Some((parent, key)) = open.last_mut() else { return };
    match &mut nodes[*parent] {
        Node::Array(items) => items.push(id),
        Node::Object(members, at) => {
            let key = key.take().unwrap_or_default();
            match at.get(&key) {
                Some(&k) => members[k].1 = id,
                None => {
                    at.insert(key.clone(), members.len());
                    members.push((key, id));
                }
            }
        }
        Node::Leaf(_) => {}
    }
}

/// The nodes from the first as `json.dumps` writes them: `", "` and `": "`.
fn written(nodes: &[Node]) -> String {
    enum Work<'a> {
        Node(usize),
        Text(&'a str),
        Key(&'a str),
    }
    let mut out = String::new();
    let mut work = vec![Work::Node(0)];
    while let Some(w) = work.pop() {
        match w {
            Work::Text(t) => out.push_str(t),
            Work::Key(k) => {
                out.push_str(k);
                out.push_str(": ");
            }
            Work::Node(n) => match &nodes[n] {
                Node::Leaf(text) => out.push_str(text),
                Node::Array(items) => {
                    out.push('[');
                    work.push(Work::Text("]"));
                    for (k, &item) in items.iter().enumerate().rev() {
                        work.push(Work::Node(item));
                        if k > 0 {
                            work.push(Work::Text(", "));
                        }
                    }
                }
                Node::Object(members, _) => {
                    out.push('{');
                    work.push(Work::Text("}"));
                    for (k, (key, item)) in members.iter().enumerate().rev() {
                        work.push(Work::Node(*item));
                        work.push(Work::Key(key));
                        if k > 0 {
                            work.push(Work::Text(", "));
                        }
                    }
                }
            },
        }
    }
    out
}

/// The JSON string at `text[start]` as `_input_text` writes it back, and the
/// index past it: as Python's json writes the string it reads, with
/// `ensure_ascii=False`, but a lone surrogate as its `\udxxx` escape.
fn string(text: &str, start: usize) -> (String, usize) {
    let b = text.as_bytes();
    let (mut out, mut i, mut run) = (String::from('"'), start + 1, start + 1);
    let unit = |at: usize| u32::from_str_radix(&text[at..at + 4], 16).unwrap_or(0xfffd);
    while b[i] != b'"' {
        if b[i] != b'\\' {
            // JSON's text in a string needs no escape
            i += 1;
            continue;
        }
        out.push_str(&text[run..i]);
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
    out.push_str(&text[run..i]);
    out.push('"');
    (out, i + 1)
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

/// A number as Python's json reads and writes it, one past a double as
/// written, or `_json_body`'s refusal.
fn number(token: &str) -> Result<String, String> {
    if token.contains(['.', 'e', 'E']) {
        let x: f64 = token.parse().map_err(|_| format!("{token} is not a number"))?;
        if !x.is_finite() {
            return Ok(token.to_string());
        }
        return Ok(py_float_repr(x));
    }
    if let Some(refusal) = crate::translate::too_many_digits(token) {
        return Err(refusal);
    }
    Ok(if token == "-0" { "0" } else { token }.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_input_reads_back_as_pythons_json_writes_it() {
        let deep = format!("{}{}", "[".repeat(3000), "]".repeat(3000));
        for (text, back) in [
            (r#"{"a":[1,2.50],"b":{"c":"é\n\u0001\/"}}"#, r#"{"a": [1, 2.5], "b": {"c": "é\n\u0001/"}}"#),
            (r#"{"x": 6.02e23, "y": 1e5, "z": -0, "w": -0.0, "v": 1e-400, "u": 123456789012345678901234567890.0}"#,
             r#"{"x": 6.02e+23, "y": 100000.0, "z": 0, "w": -0.0, "v": 0.0, "u": 1.2345678901234568e+29}"#),
            (r#"{"id": 18446744073709551617, "n": -9223372036854775809}"#, r#"{"id": 18446744073709551617, "n": -9223372036854775809}"#),
            (r#"{"k": 1, "j": [], "k": {"a": 2}, "e": {}}"#, r#"{"k": {"a": 2}, "j": [], "e": {}}"#),
            (r#"{"s": "😀 \"q\" \\ \t"}"#, r#"{"s": "😀 \"q\" \\ \t"}"#),
            (r#" { "t" : true , "f" : false , "n" : null } "#, r#"{"t": true, "f": false, "n": null}"#),
        ] {
            assert_eq!(canonical(text), Ok(back.to_string()), "{text}");
        }
        let text = format!(r#"{{"deep": {deep}}}"#);
        assert_eq!(canonical(&text), Ok(format!(r#"{{"deep": {deep}}}"#)));
        // what Python's json can't write back as written: a lone surrogate as its escape, a number past a
        // double as written; keys equal as read are one key
        for (text, back) in [
            (r#"{"s": "\ud800"}"#, r#"{"s": "\ud800"}"#),
            (r#"{"s": "\uDC00\ud800x😀", "\uD800": 1, "\ud800": [-1E+999]}"#,
             r#"{"s": "\udc00\ud800x😀", "\ud800": [-1E+999]}"#),
            (r#"{"x": 1e400, "y": "A\u0000é\/\""}"#, r#"{"x": 1e400, "y": "A\u0000é/\""}"#),
        ] {
            assert_eq!(canonical(text), Ok(back.to_string()), "{text}");
        }
        let digits = format!(r#"{{"x": {}}}"#, "9".repeat(4301));
        assert!(canonical(&digits).unwrap_err().starts_with("Exceeds the limit (4300 digits)"));
    }

    #[test]
    fn a_body_reads_each_tool_use_input_apart_and_refuses_a_wide_integer_elsewhere() {
        let deep = format!("{}{}", "[".repeat(300), "]".repeat(300));
        let text = format!(
            r#"{{"model": "m", "messages": [{{"role": "user", "content": "go"}}, {{"role": "assistant", "content": [
                {{"type": "text", "text": "x"}}, {{"type": "tool_use", "id": "t", "name": "f", "input": {{"n": 18446744073709551617, "d": {deep}}}}}]}}]}}"#
        );
        let body = parse(text.as_bytes()).unwrap();
        assert_eq!(body.json["messages"][1]["content"][1]["input"], serde_json::json!({}));
        assert_eq!(
            body.inputs,
            HashMap::from([((1, 1), format!(r#"{{"n": 18446744073709551617, "d": {deep}}}"#))])
        );
        let wide = r#"{"messages": [], "metadata": {"n": 18446744073709551617}}"#;
        assert_eq!(parse(wide.as_bytes()).err().as_deref(), Some("18446744073709551617 is out of range"));
        // an input that is no object is read as a Value, and refused as one
        let wide = r#"{"messages": [{"role": "assistant", "content": [{"type": "tool_use", "input": [18446744073709551617]}]}]}"#;
        assert_eq!(parse(wide.as_bytes()).err().as_deref(), Some("18446744073709551617 is out of range"));
        // a key written twice is read as a dict reads it
        let twice = r#"{"messages": 1, "model": "a", "messages": [{"content": [{"input": {"a": 1}}]}]}"#;
        let body = parse(twice.as_bytes()).unwrap();
        assert_eq!((body.json["model"].clone(), body.inputs[&(0, 0)].clone()), (serde_json::json!("a"), r#"{"a": 1}"#.into()));
        assert!(parse(b"{\"messages\": [}").is_err());
    }

    #[test]
    fn an_error_in_a_value_read_apart_is_placed_in_the_body_as_serde_places_it() {
        for text in [
            "{\"model\": \"m\", \"stop_sequences\": [\"\\udc00\"], \"messages\": []}",
            "{\"model\": \"m\",\n  \"messages\": [{\"role\": \"user\",\n \"content\": \"\\ud800 x\"}]}",
            "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\",\n\n   \"text\": [1, \"\\ud800\"]}]}]}",
            "{\"messages\": [{\"role\": \"assistant\", \"content\": [{\"type\": \"tool_use\", \"input\": [\n \"\\udfff\"]}]}]}",
        ] {
            let whole = serde_json::from_str::<Value>(text).unwrap_err().to_string();
            assert_eq!(parse(text.as_bytes()).err(), Some(whole), "{text}");
        }
        // a number past a double, refused in the Python route's words, but in an input object, where it is
        // the call's (canonical), and in a value a key written twice drops, which neither route reads
        for (text, want) in [
            ("{\"model\": \"m\", \"temperature\": 1e400, \"messages\": []}", Some("1e400 is out of range")),
            ("{\"messages\": [{\"content\": [{\"type\": \"tool_use\", \"input\": [\n -2E+999]}]}]}", Some("-2E+999 is out of range")),
            ("{\"temperature\": 1e400, \"temperature\": 1, \"messages\": [{\"content\": [{\"input\": {\"x\": 1e400}}]}]}", None),
        ] {
            assert_eq!(parse(text.as_bytes()).err().as_deref(), want, "{text}");
        }
    }
}
