//! A Messages body as the Python route reads it (`router._json_body`), with
//! each `tool_use` input read from the body's own text: it is a call the model
//! wrote, sent back, and as a `Value` a number past 64 bits in it would read as
//! a float, and a value nested past serde's 128 levels not at all.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;

use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use serde_json::value::RawValue;
use serde_json::{Map, Value};

use crate::adapters::py_float_repr;
use crate::translate::Node;

/// A Messages body: `json`, with each message's `content[*].input` object in
/// `inputs` by (message, block) as `serving_messages._assistant` passes it on
/// as a call's arguments (`canonical`), and `{}` in its place in `json`.
pub struct Body {
    pub json: Value,
    pub inputs: HashMap<(usize, usize), String>,
}

/// The body `bytes` as JSON, or what is wrong with it, in the Python route's
/// words where they are not serde's: an integer past 64 bits or a number past
/// a double is refused but in a `content[*].input` object, which
/// `router._first_wide` passes over too (`translate::numbers_read`).
pub fn parse(bytes: &[u8]) -> Result<Body, String> {
    let text = std::str::from_utf8(bytes).map_err(|_| crate::translate::json(bytes).err().unwrap_or_default())?;
    let raw: &RawValue = serde_json::from_str(text).map_err(|e| e.to_string())?;
    // a number serde reads no double of is now only in a tool_use input, read from its own text (a RawValue
    // reads no number), or in a value a key written twice drops, which serde reads a 0 for
    let read_text = crate::translate::numbers_read(text, true)?;
    let raw = match &read_text {
        Cow::Borrowed(_) => raw,
        Cow::Owned(copy) => serde_json::from_str(copy).map_err(|e| e.to_string())?,
    };
    let read = Read(&read_text);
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
                    inputs.insert((i, j), canonical(raw.get()));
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

    /// `raw` as a `Value`, as serde reads it.
    fn value(&self, raw: &RawValue) -> Result<Value, String> {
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

/// The JSON object `text` as `serving_messages._input_text` writes an input
/// back: as `json.dumps(json.loads(text), ensure_ascii=False)` does, but a
/// lone surrogate as its `\udxxx` escape (no text, which a call the model
/// wrote may hold escaped) and a number past a double as written (Python
/// reads it as infinity). A key written twice is read as a dict reads it
/// (`translate::tree`); an integer past Python's 4300 digits is refused
/// before (`translate::numbers_read`). Read without recursion, as deep as
/// the text goes.
pub fn canonical(text: &str) -> String {
    written(&crate::translate::tree(text))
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
                Node::Leaf(leaf) => match leaf.as_bytes()[0] {
                    b'"' => out.push_str(&crate::translate::string(leaf)),
                    b't' | b'f' | b'n' => out.push_str(leaf),
                    _ => out.push_str(&number(leaf)),
                },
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
                Node::Object(members) => {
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

/// The number literal `token` as Python's json reads and writes it, one past a
/// double as written.
fn number(token: &str) -> String {
    if !crate::protocol::is_integer(token) {
        // JSON's grammar, which a float reads
        let x: f64 = token.parse().unwrap_or(f64::INFINITY);
        return if x.is_finite() { py_float_repr(x) } else { token.to_string() };
    }
    if token == "-0" { "0" } else { token }.to_string()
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
            assert_eq!(canonical(text), back, "{text}");
        }
        let text = format!(r#"{{"deep": {deep}}}"#);
        assert_eq!(canonical(&text), format!(r#"{{"deep": {deep}}}"#));
        // keys written twice before and after an object has many
        let many: Vec<String> = (0..12).map(|i| format!(r#""k{i}": {i}"#)).collect();
        let text = format!(r#"{{{}, "k0": "a", "k11": "b", "k5": "c"}}"#, many.join(", "));
        let back = many.iter().enumerate().map(|(i, m)| match i {
            0 => r#""k0": "a""#.to_string(),
            5 => r#""k5": "c""#.to_string(),
            11 => r#""k11": "b""#.to_string(),
            _ => m.clone(),
        });
        assert_eq!(canonical(&text), format!("{{{}}}", back.collect::<Vec<_>>().join(", ")));
        // what Python's json can't write back as written: a lone surrogate as its escape, a number past a
        // double as written; keys equal as read are one key
        for (text, back) in [
            (r#"{"s": "\ud800"}"#, r#"{"s": "\ud800"}"#),
            (r#"{"s": "\uDC00\ud800x😀", "\uD800": 1, "\ud800": [-1E+999]}"#,
             r#"{"s": "\udc00\ud800x😀", "\ud800": [-1E+999]}"#),
            (r#"{"x": 1e400, "y": "A\u0000é\/\""}"#, r#"{"x": 1e400, "y": "A\u0000é/\""}"#),
        ] {
            assert_eq!(canonical(text), back, "{text}");
        }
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
    }

    #[test]
    fn numbers_are_refused_in_the_python_routes_words_and_order() {
        let digits = "9".repeat(4301);
        let exceeds = "Exceeds the limit (4300 digits) for integer string conversion: value has 4301 digits; \
                       use sys.set_int_max_str_digits() to increase the limit";
        for (text, want) in [
            // a number past a double, refused but in an input object, where it is the call's (canonical)
            ("{\"model\": \"m\", \"temperature\": 1e400, \"messages\": []}".to_string(), Some("1e400 is out of range")),
            ("{\"messages\": [{\"content\": [{\"type\": \"tool_use\", \"input\": [\n -2E+999]}]}]}".into(),
             Some("-2E+999 is out of range")),
            // a value a key written twice drops is not read, at any depth, keys equal as read
            ("{\"temperature\": 1e400, \"temperature\": 1, \"messages\": [{\"content\": [{\"input\": {\"x\": 1e400}}]}]}".into(), None),
            ("{\"metadata\": {\"user_id\": 1e400, \"user_id\": \"u\"}, \"messages\": []}".into(), None),
            ("{\"metadata\": {\"\\u00e9\": [1e400], \"\\u00E9\": \"u\", \"n\": 18446744073709551617, \"n\": 1}}".into(), None),
            ("{\"messages\": [{\"content\": [{\"cache_control\": {\"t\": -1e999, \"t\": 2}, \"input\": {}}]}]}".into(), None),
            ("{\"metadata\": {\"a\": [1e400, {\"b\": 2e400, \"b\": 1}, 3e400], \"a\": 1}}".into(), None),
            // an integer serde reads no double of, which Python's int reads
            (format!("{{\"metadata\": {{\"a\": {{\"b\": [-{}], \"b\": 0}}}}, \"messages\": []}}", "9".repeat(310)), None),
            // the first in the body as a dict keeps it, of either kind: a key at its first place
            ("{\"metadata\": {\"a\": 18446744073709551617, \"b\": 1e400}}".into(), Some("18446744073709551617 is out of range")),
            ("{\"metadata\": {\"b\": 1e400, \"a\": 18446744073709551617}}".into(), Some("1e400 is out of range")),
            ("{\"b\": 1, \"a\": 18446744073709551617, \"b\": 18446744073709551618}".into(),
             Some("18446744073709551618 is out of range")),
            ("{\"messages\": [{\"content\": [{\"input\": [18446744073709551617, 1e400]}]}]}".into(),
             Some("18446744073709551617 is out of range")),
            // but Python's int refuses an integer past 4300 digits as it reads, wherever it is
            (format!("{{\"metadata\": {{\"user_id\": 1e400}}, \"messages\": [{{\"content\": [{{\"input\": {{\"x\": {digits}}}}}]}}]}}"),
             Some(exceeds)),
            (format!("{{\"temperature\": {digits}, \"temperature\": 0, \"messages\": []}}"), Some(exceeds)),
        ] {
            assert_eq!(parse(text.as_bytes()).err().as_deref(), want, "{text}");
        }
        let body = parse(b"{\"metadata\": {\"user_id\": [1e400], \"user_id\": \"u\"}, \"messages\": []}").unwrap();
        assert_eq!(body.json["metadata"], serde_json::json!({"user_id": "u"}));
        // serde reads the body once, past the dropped number: 126 levels around 16 MB are read in time
        let pad = "p".repeat(16 << 20);
        let text = format!(
            "{{\"metadata\": {}{{\"pad\": \"{pad}\", \"x\": -1E+999, \"x\": 1}}{}, \"messages\": []}}",
            "{\"a\": ".repeat(126),
            "}".repeat(126)
        );
        let start = std::time::Instant::now();
        let body = parse(text.as_bytes()).unwrap();
        assert!(start.elapsed() < std::time::Duration::from_secs(10), "{:?}", start.elapsed());
        let deepest = (0..126).fold(&body.json["metadata"], |v, _| &v["a"]);
        assert_eq!((deepest["x"].clone(), deepest["pad"].as_str().map(str::len)), (serde_json::json!(1), Some(16 << 20)));
        // a Responses body (no inputs): Python's json refuses a number past a double as it reads, before an
        // integer past 64 bits, and in a value a key written twice drops
        for (text, want) in [
            ("{\"a\": 18446744073709551617, \"b\": 1e400}", Some("1e400 is out of range")),
            ("{\"b\": 1e400, \"b\": 1}", Some("1e400 is out of range")),
            ("{\"a\": 18446744073709551617, \"a\": 1}", None),
            ("{\"input\": [{\"input\": {\"a\": 18446744073709551617}}]}", Some("18446744073709551617 is out of range")),
        ] {
            assert_eq!(crate::translate::json(text.as_bytes()).err().as_deref(), want, "{text}");
        }
        let text = format!("{{\"temperature\": {}, \"temperature\": 0.5}}", "9".repeat(310));
        assert_eq!(crate::translate::json(text.as_bytes()), Ok(serde_json::json!({"temperature": 0.5})));
        // past serde's 128 levels: with no key written twice the first number refused, read in one pass, as
        // Python reads it; with one, serde's refusal, for which the body is read no further
        let deep = format!("{{\"a\": 18446744073709551617, \"d\": {}{}}}", "[".repeat(200), "]".repeat(200));
        assert_eq!(crate::translate::json(deep.as_bytes()).err().as_deref(), Some("18446744073709551617 is out of range"));
        let twice = deep.replacen("\"d\"", "\"a\": 1, \"d\"", 1);
        let whole = serde_json::from_str::<Value>(&twice).unwrap_err().to_string();
        assert_eq!(crate::translate::json(twice.as_bytes()).err(), Some(whole));
        // a float past 4300 digits is no integer `int` refuses
        let long = format!("1{}.0e400", "1".repeat(5000));
        let text = format!("{{\"a\": {long}}}");
        assert_eq!(crate::translate::json(text.as_bytes()).err(), Some(format!("{long} is out of range")));
    }
}
