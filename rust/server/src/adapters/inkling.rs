//! Inkling 2 chat: the port of `InklingChatAdapter` and `inkling_chat.py`. The
//! messages with their roles, past reasoning and calls, and `tools`, go to the
//! checkpoint's chat template, which the model's `process_prompt` renders behind
//! the bridge; the reply comes back through [`ReplyParser`], split into
//! reasoning, content and tool calls as vLLM's and SGLang's `inkling` parsers
//! split it.
//!
//! `tool_choice` is `"auto"` (default), `"none"` (the tools stay out of the
//! prompt, and a call the model writes anyway drops), `"required"` over one
//! tool or a named function. With no grammar,
//! the prompt forces the call: the reply opens with the call's header and its
//! payload up to the arguments ([`forced_prefix`]). `"required"` over several
//! tools is a 400, since the model would name the function and could name one
//! not offered. `parallel_tool_calls: false` ends the request at the end of its
//! first call, as does a named function.

use std::sync::OnceLock;

use regex::Regex;

use super::glm::{template_messages, tool_parameters, REQUIRED_OVER_SEVERAL};
use super::*;
use crate::generation_kwargs as gk;
use crate::reply::{CallHead, Delta, OutputParser};

pub const MESSAGE_MODEL: &str = "<|message_model|>";
pub const THINKING: &str = "<|content_thinking|>";
pub const TEXT: &str = "<|content_text|>";
pub const TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const TOOL_ERROR: &str = "<|content_tool_error|>";
pub const END_MESSAGE: &str = "<|end_message|>";
pub const END_SAMPLING: &str = "<|content_model_end_sampling|>";
const MARKERS: [&str; 8] = [
    MESSAGE_MODEL,
    THINKING,
    TEXT,
    TOOL_JSON,
    TOOL_TEXT,
    TOOL_ERROR,
    END_MESSAGE,
    END_SAMPLING,
];
/// JSON's whitespace, which a payload's may be.
const WS: &[char] = &[' ', '\t', '\r', '\n'];
/// A call's head must end within this many characters of its payload (`inkling_chat._HEAD_MAX`).
const HEAD_MAX: usize = 1024;

/// A call's payload up to its arguments: the template writes `{"name":NAME,"args":{...}}`.
fn call_head() -> &'static Regex {
    static HEAD: OnceLock<Regex> = OnceLock::new();
    HEAD.get_or_init(|| {
        Regex::new(
            r#"^[ \t\r\n]*\{[ \t\r\n]*"name"[ \t\r\n]*:[ \t\r\n]*("(?:[^"\\]|\\.)*")[ \t\r\n]*,[ \t\r\n]*"args"[ \t\r\n]*:[ \t\r\n]*"#,
        )
        .expect("the call head's pattern compiles")
    })
}

/// What a reply forced to call `name` opens with: the call's header and payload
/// up to its arguments, as the template writes a past call.
pub fn forced_prefix(name: &str) -> String {
    let quoted = serde_json::to_string(name).expect("a string serializes");
    format!("{MESSAGE_MODEL}{name}{TOOL_JSON}{{\"name\":{quoted},\"args\":")
}

pub struct InklingChat;

impl OpenAIAdapter for InklingChat {
    fn supports_chat(&self) -> bool {
        true
    }

    fn serves_tool_calls(&self) -> bool {
        true
    }

    fn reads_wide_integer(&self) -> bool {
        true
    }

    fn chat_args(
        &self,
        req: &ChatCompletionRequest,
        upload_dir: &Path,
        allow_remote: bool,
    ) -> Result<SubmitArgs, String> {
        // flatten_messages refuses a tool turn; the template takes each turn's role
        // from template_messages below, so the base checks read a tool result as user text
        let mut checked = req.clone();
        for m in checked.messages.iter_mut().filter(|m| m.role == "tool") {
            m.role = "user".to_string();
        }
        // images as the VLM chats take them (`InklingChatAdapter.media_modalities`)
        let mut args = llm_chat(&checked, upload_dir, &["image"], allow_remote)?;
        match template_kwargs(req, std::mem::take(&mut args.model_kwargs)) {
            Ok(mk) => {
                args.model_kwargs = mk;
                Ok(args)
            }
            Err(e) => {
                // a refused chat is never submitted, so nothing else removes the images it saved
                for path in args.file_paths.values().flatten() {
                    let _ = std::fs::remove_file(path);
                }
                Err(e)
            }
        }
    }

    fn output_parser(
        &self,
        req: &ChatCompletionRequest,
    ) -> Result<Option<Box<dyn OutputParser>>, String> {
        // normalized as chat_args reads them, so the parser and the prompt agree
        let kwargs = req
            .extra
            .clone()
            .into_iter()
            .map(|(k, v)| (k, gk::Kwarg::Json(v)))
            .collect();
        let mut mk = gk::into_map(gk::normalize(kwargs)?);
        let single_call = mk.get("parallel_tool_calls") == Some(&Value::Bool(false))
            || mk.get("tool_choice").is_some_and(Value::is_object);
        // tools sent with tool_choice none: a call the model writes anyway drops, as vLLM drops it
        let calls = !(mk.get("tool_choice") == Some(&Value::from("none"))
            && mk.get("tools").is_some_and(truthy));
        let (_, forced) = options(&mut mk)?;
        Ok(Some(Box::new(ReplyParser::new(forced, single_call, calls))))
    }
}

/// The model kwargs past `llm_chat`'s checks, in `InklingChatAdapter.chat_to_request`'s order: the
/// generation knobs normalized, images only in user and tool turns, the tool options, the template's
/// messages and tools, and a forced call's opening.
fn template_kwargs(
    req: &ChatCompletionRequest,
    model_kwargs: Map<String, Value>,
) -> Result<Map<String, Value>, String> {
    let kwargs = model_kwargs
        .into_iter()
        .map(|(k, v)| (k, gk::Kwarg::Json(v)))
        .collect();
    let mut mk = gk::into_map(gk::normalize(kwargs)?);
    check_images(req)?;
    let (tools, forced) = options(&mut mk)?;
    let messages = match template_messages(&req.messages)? {
        Value::Array(items) => Value::Array(items.into_iter().map(template_parts).collect()),
        other => other,
    };
    if req.wide_integer.is_some() {
        // `glm_chat.check_numbers`: serde read it as a float, where Python keeps the integer, so the two
        // frontends would render it differently
        return Err("integers in messages and tools must be within 64 bits".to_string());
    }
    mk.insert("messages".to_string(), messages);
    if let Some(tools) = tools {
        mk.insert("tools".to_string(), tools);
    }
    if let Some(name) = forced {
        mk.insert(
            "reply_prefix".to_string(),
            Value::from(forced_prefix(&name)),
        );
    }
    Ok(mk)
}

/// `inkling_chat.check_images`: an image outside a user or tool turn, in a part of another type than
/// `image_url` or with no URL, which would fail only once the request had been submitted.
fn check_images(req: &ChatCompletionRequest) -> Result<(), String> {
    for m in &req.messages {
        let Some(Content::Parts(parts)) = &m.content else {
            continue;
        };
        for part in parts {
            match part.get("type").and_then(Value::as_str) {
                Some(kind @ ("image" | "input_image")) => {
                    return Err(format!(
                        "images go in image_url parts; this chat has a part of type {kind}"
                    ));
                }
                Some("image_url") => {}
                _ => continue,
            }
            if m.role != "user" && m.role != "tool" {
                return Err(format!(
                    "images go in user and tool turns; this chat has one in a turn of role {}",
                    m.role
                ));
            }
            let url = part.pointer("/image_url/url").and_then(Value::as_str);
            if url.unwrap_or("").is_empty() {
                return Err("an image_url part needs a url".to_string());
            }
        }
    }
    Ok(())
}

/// A message with its content list as the chat template reads it (`inkling_chat.template_parts`): text
/// parts as `{"type", "text"}` and each image as the empty item the template writes the image token for.
fn template_parts(mut message: Value) -> Value {
    if let Some(Value::Array(content)) = message.get_mut("content") {
        for part in content.iter_mut() {
            let kind = part.get("type").and_then(Value::as_str).map(str::to_string);
            match kind.as_deref() {
                Some("image_url") => *part = serde_json::json!({"type": "image", "image": ""}),
                Some("text") => {
                    let text = part
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    *part = serde_json::json!({"type": "text", "text": text});
                }
                _ => {}
            }
        }
    }
    message
}

/// Takes `tools` and `tool_choice` out of `mk` (`InklingChatAdapter._options`);
/// the second is the function a forced `tool_choice` opens the reply's call to.
fn options(mk: &mut Map<String, Value>) -> Result<(Option<Value>, Option<String>), String> {
    if mk.contains_key("reply_prefix") {
        return Err(
            "reply_prefix is not served; tool_choice sets what the reply opens with".to_string(),
        );
    }
    let functions = mk.shift_remove("functions").unwrap_or(Value::Null);
    let function_call = mk.shift_remove("function_call").unwrap_or(Value::Null);
    let listed = !functions.is_null() && functions.as_array().is_none_or(|f| !f.is_empty());
    if listed || !(function_call.is_null() || function_call == "none" || function_call == "auto") {
        return Err(
            "functions and function_call are not served; send tools and tool_choice".to_string(),
        );
    }
    match mk.shift_remove("parallel_tool_calls") {
        None | Some(Value::Null) | Some(Value::Bool(_)) => {}
        Some(v) => {
            return Err(format!(
                "parallel_tool_calls must be a boolean, got {}",
                py_value_repr(&v)
            ))
        }
    }
    let mut tools = mk.shift_remove("tools").filter(truthy);
    let choice = mk.shift_remove("tool_choice").unwrap_or(Value::Null);
    let names = match &tools {
        Some(tools) => tool_parameters(tools)?.names,
        None => Vec::new(),
    };
    let mut forced = None;
    let required = choice == "required";
    if choice == "none" {
        tools = None;
    } else if required || choice.is_object() {
        if names.is_empty() {
            return Err(format!(
                "tool_choice {} needs tools",
                py_value_repr(&choice)
            ));
        }
        let name = if required {
            if names.len() > 1 {
                return Err(REQUIRED_OVER_SEVERAL.to_string());
            }
            names[0].clone()
        } else {
            let function = choice
                .get("function")
                .filter(|f| f.is_object() && choice.get("type") == Some(&Value::from("function")));
            match function.and_then(|f| f.get("name")).and_then(Value::as_str) {
                Some(name) if names.iter().any(|n| n == name) => name.to_string(),
                _ => {
                    let listed =
                        Value::Array(names.iter().map(|n| Value::from(n.as_str())).collect());
                    return Err(format!(
                        "tool_choice {} names no function in tools {}",
                        py_value_repr(&choice),
                        py_value_repr(&listed)
                    ));
                }
            }
        };
        forced = Some(name);
    } else if !(choice.is_null() || choice == "auto") {
        return Err(format!(
            "tool_choice takes 'auto', 'none', 'required' or {{'type': 'function', 'function': {{'name': ...}}}}; got {}",
            py_value_repr(&choice)
        ));
    }
    Ok((tools, forced))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Boundary,
    Header,
    Reasoning,
    Content,
    Call,
    /// a call block under `tool_choice: "none"` with tools sent: nothing of it goes out
    Dropped,
    Done,
}

/// `inkling_chat.InklingReplyParser`: splits a streamed Inkling reply into
/// reasoning, content and tool calls, holding back text that may begin a
/// marker. See the Python class for the rules; this one follows it delta for
/// delta.
pub struct ReplyParser {
    single_call: bool,
    calls_allowed: bool,
    done: bool,
    buf: String,
    calls: usize,
    cut: bool,
    header: String,
    payload: String,
    args_at: Option<usize>,
    sent: usize,
    headless: bool,
    /// Where the arguments' JSON value has been read to, its nesting there, and where it closes once it has.
    scan: Scan,
    pending: Vec<Delta>,
    state: State,
}

#[derive(Default)]
struct Scan {
    at: usize,
    depth: usize,
    in_string: bool,
    escape: bool,
    end: Option<usize>,
}

impl ReplyParser {
    pub fn new(forced_call: Option<String>, single_call: bool, calls: bool) -> Self {
        let mut parser = ReplyParser {
            single_call,
            calls_allowed: calls,
            done: false,
            buf: String::new(),
            calls: 0,
            cut: false,
            header: String::new(),
            payload: String::new(),
            args_at: None,
            sent: 0,
            headless: false,
            scan: Scan::default(),
            pending: Vec::new(),
            state: State::Boundary,
        };
        if let Some(name) = forced_call {
            parser.state = State::Call;
            parser.args_at = Some(0);
            let start = parser.call_start(&name);
            parser.pending.push(start);
        }
        parser
    }

    fn text(&mut self, text: &str, out: &mut Vec<Delta>) {
        if text.is_empty() {
            return;
        }
        match self.state {
            State::Reasoning => out.push(Delta::Reasoning(text.to_string())),
            // no header: the model's text, as both references read it
            State::Content | State::Boundary => out.push(Delta::Content(text.to_string())),
            State::Header => self.header.push_str(text),
            State::Call => {
                self.payload.push_str(text);
                self.stream_call(out);
            }
            State::Dropped | State::Done => {}
        }
    }

    fn marker(&mut self, marker: &str, out: &mut Vec<Delta>) {
        if marker == MESSAGE_MODEL {
            self.close(out);
            self.state = State::Header;
            self.header.clear();
        } else if let Some(kind) = kind_of(marker) {
            if self.state == State::Call {
                // a block opened inside a call's payload: the call ends there, as at its end marker
                self.close(out);
            }
            self.state = kind;
            self.header.clear();
            if kind == State::Call && !self.calls_allowed {
                self.state = State::Dropped;
            } else if kind == State::Call {
                self.payload.clear();
                self.args_at = None;
                self.sent = 0;
                self.headless = false;
                self.scan = Scan::default();
            }
        } else {
            // END_MESSAGE, or the model's stop token, which the engine ends the request at unless it ignores it
            self.close(out);
        }
    }

    /// Ends the open block as its kind.
    fn close(&mut self, out: &mut Vec<Delta>) {
        if self.state == State::Header && !self.header.is_empty() {
            out.push(Delta::Content(std::mem::take(&mut self.header)));
        } else if self.state == State::Call {
            match self.args_at {
                None => out.push(Delta::Content(self.payload.clone())),
                Some(_) => {
                    self.scan_args();
                    let at = self.args_at.expect("set above");
                    // a value that never closed: as far as it got
                    let args = match self.scan.end {
                        Some(end) => self.payload[at..end].to_string(),
                        None => self.payload[at..].trim_end_matches(WS).to_string(),
                    };
                    self.send_args(&args, out);
                    self.calls += 1;
                    if self.single_call {
                        self.done = true;
                    }
                }
            }
        }
        self.header.clear();
        self.state = State::Boundary;
    }

    fn stream_call(&mut self, out: &mut Vec<Delta>) {
        if self.args_at.is_none() {
            // the first HEAD_MAX characters, as Python's match(payload, 0, _HEAD_MAX) reads them
            let bound = self
                .payload
                .char_indices()
                .nth(HEAD_MAX)
                .map_or(self.payload.len(), |(i, _)| i);
            let head = if self.headless {
                None
            } else {
                call_head().captures(&self.payload[..bound])
            };
            let Some(head) = head else {
                self.headless = self.payload.chars().count() >= HEAD_MAX;
                return;
            };
            let Ok(name) = serde_json::from_str::<String>(&head[1]) else {
                return;
            };
            self.args_at = Some(head.get(0).expect("the whole match").end());
            let start = self.call_start(&name);
            out.push(start);
        }
        self.scan_args();
        let at = self.args_at.expect("set above");
        let args = self.payload[at..self.scan.end.unwrap_or(self.scan.at)].to_string();
        self.send_args(&args, out);
    }

    /// Reads the arguments' JSON value on from where the last read stopped (`inkling_chat._scan_args`); the
    /// scan's `end` is where it closes, once it has. Bytes: every byte the scan looks for is ASCII, which no
    /// multibyte character's bytes are.
    fn scan_args(&mut self) {
        let mut at = self.args_at.expect("a call's arguments have begun");
        let bytes = self.payload.as_bytes();
        let mut i = self.scan.at.max(at);
        let s = &mut self.scan;
        while i < bytes.len() && s.end.is_none() {
            let ch = bytes[i];
            if s.in_string {
                if s.escape {
                    s.escape = false;
                } else if ch == b'\\' {
                    s.escape = true;
                } else if ch == b'"' {
                    s.in_string = false;
                    if s.depth == 0 {
                        s.end = Some(i + 1);
                    }
                }
            } else if ch == b'"' {
                s.in_string = true;
            } else if ch == b'{' || ch == b'[' {
                s.depth += 1;
            } else if ch == b'}' || ch == b']' {
                if s.depth == 0 {
                    // a bare value, ended by the payload's own brace
                    s.end = Some(i);
                } else {
                    s.depth -= 1;
                    if s.depth == 0 {
                        s.end = Some(i + 1);
                    }
                }
            } else if s.depth == 0 && i == at && WS.contains(&(ch as char)) {
                // before the value: not part of it
                at += 1;
            } else if s.depth == 0 && (ch == b',' || WS.contains(&(ch as char))) {
                s.end = Some(i);
            }
            i += 1;
        }
        s.at = i;
        self.args_at = Some(at);
    }

    fn call_start(&self, name: &str) -> Delta {
        Delta::Call {
            index: self.calls,
            head: Some(CallHead {
                id: format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]),
                name: name.to_string(),
            }),
            arguments: String::new(),
        }
    }

    fn send_args(&mut self, args: &str, out: &mut Vec<Delta>) {
        if args.len() > self.sent {
            out.push(Delta::Call {
                index: self.calls,
                head: None,
                arguments: args[self.sent..].to_string(),
            });
            self.sent = args.len();
        }
    }
}

impl OutputParser for ReplyParser {
    fn feed(&mut self, text: &str) -> Vec<Delta> {
        let mut out = std::mem::take(&mut self.pending);
        if self.done || self.state == State::Done {
            return out;
        }
        self.buf.push_str(text);
        while !self.done && self.state != State::Done {
            match next_marker(&self.buf) {
                None => {
                    let keep = partial_marker(&self.buf);
                    let cut = self.buf.len() - keep;
                    let head = self.buf[..cut].to_string();
                    self.text(&head, &mut out);
                    self.buf.drain(..cut);
                    break;
                }
                Some((at, marker)) => {
                    let head = self.buf[..at].to_string();
                    self.text(&head, &mut out);
                    self.buf.drain(..at + marker.len());
                    self.marker(marker, &mut out);
                }
            }
        }
        out
    }

    fn finish(&mut self) -> Vec<Delta> {
        let mut out = self.feed("");
        if self.done || self.state == State::Done {
            return out;
        }
        let rest = std::mem::take(&mut self.buf);
        self.text(&rest, &mut out);
        match self.state {
            State::Call => match self.args_at {
                None => out.push(Delta::Content(self.payload.clone())),
                Some(_) => {
                    // cut off inside the arguments: what was written goes out, and the call is not whole
                    self.scan_args();
                    let at = self.args_at.expect("set above");
                    let end = self.scan.end.unwrap_or(self.payload.len());
                    let args = self.payload[at..end].to_string();
                    self.send_args(&args, &mut out);
                    self.cut = true;
                }
            },
            State::Header if !self.header.is_empty() => {
                out.push(Delta::Content(std::mem::take(&mut self.header)))
            }
            _ => {}
        }
        self.state = State::Done;
        out
    }

    fn reasoning(&self) -> bool {
        self.state == State::Reasoning
    }

    fn done(&self) -> bool {
        self.done
    }

    fn made_calls(&self) -> bool {
        self.calls > 0 && !self.cut
    }

    fn cut_call(&self) -> bool {
        self.cut
    }
}

fn kind_of(marker: &str) -> Option<State> {
    match marker {
        THINKING => Some(State::Reasoning),
        // a raw tool call or a tool error reads as visible text, as both references read it
        TEXT | TOOL_TEXT | TOOL_ERROR => Some(State::Content),
        TOOL_JSON => Some(State::Call),
        _ => None,
    }
}

/// The first marker in `text` and where it starts.
fn next_marker(text: &str) -> Option<(usize, &'static str)> {
    MARKERS
        .iter()
        .filter_map(|m| text.find(m).map(|at| (at, *m)))
        .min_by_key(|(at, _)| *at)
}

/// Length of the longest end of `text` that may begin a marker.
fn partial_marker(text: &str) -> usize {
    let longest = MARKERS.iter().map(|m| m.len()).max().unwrap_or(0);
    let from = text.len().saturating_sub(longest);
    let mut start = text[..].char_indices().map(|(i, _)| i).find(|&i| i >= from);
    while let Some(s) = start {
        let Some(lt) = text[s..].find('<') else {
            return 0;
        };
        let tail = &text[s + lt..];
        if MARKERS.iter().any(|m| m.starts_with(tail)) {
            return tail.len();
        }
        start = Some(s + lt + 1);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(
        reply: &str,
        chunk: Option<usize>,
        forced: Option<&str>,
        single: bool,
    ) -> (String, String, Vec<(String, String)>, bool) {
        split_by(
            reply,
            chunk,
            ReplyParser::new(forced.map(str::to_string), single, true),
        )
    }

    fn split_by(
        reply: &str,
        chunk: Option<usize>,
        mut parser: ReplyParser,
    ) -> (String, String, Vec<(String, String)>, bool) {
        let chars: Vec<char> = reply.chars().collect();
        let pieces: Vec<String> = match chunk {
            None => vec![reply.to_string()],
            Some(n) => chars.chunks(n).map(|c| c.iter().collect()).collect(),
        };
        let mut deltas = Vec::new();
        for piece in &pieces {
            deltas.extend(parser.feed(piece));
        }
        deltas.extend(parser.finish());
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut calls: Vec<(String, String)> = Vec::new();
        for d in deltas {
            match d {
                Delta::Reasoning(t) => reasoning.push_str(&t),
                Delta::Content(t) => content.push_str(&t),
                Delta::Call {
                    index,
                    head,
                    arguments,
                } => {
                    if let Some(head) = head {
                        assert_eq!(index, calls.len());
                        calls.push((head.name, String::new()));
                    }
                    calls[index].1.push_str(&arguments);
                }
                Delta::Dropped(_) => {}
            }
        }
        (reasoning, content, calls, parser.cut_call())
    }

    fn check(
        reply: &str,
        forced: Option<&str>,
        single: bool,
    ) -> (String, String, Vec<(String, String)>, bool) {
        let whole = split(reply, None, forced, single);
        for chunk in [1, 2, 3, 7, 64] {
            assert_eq!(
                split(reply, Some(chunk), forced, single),
                whole,
                "chunks of {chunk}"
            );
        }
        whole
    }

    fn tool_block(name: &str, args: &str) -> String {
        format!("{name}{TOOL_JSON}{{\"name\":\"{name}\",\"args\":{args}}}{END_MESSAGE}")
    }

    #[test]
    fn splits_reasoning_text_and_a_call() {
        let reply = format!(
            "{MESSAGE_MODEL}{THINKING}I should check.{END_MESSAGE}{MESSAGE_MODEL}{TEXT}Let me check.{END_MESSAGE}{MESSAGE_MODEL}{}",
            tool_block("get_weather", r#"{"city":"SF"}"#)
        );
        let (reasoning, content, calls, cut) = check(&reply, None, false);
        assert_eq!(reasoning, "I should check.");
        assert_eq!(content, "Let me check.");
        assert_eq!(
            calls,
            vec![("get_weather".to_string(), r#"{"city":"SF"}"#.to_string())]
        );
        assert!(!cut);
    }

    #[test]
    fn tool_choice_none_drops_calls() {
        let reply = format!(
            "{MESSAGE_MODEL}{THINKING}plan{END_MESSAGE}{MESSAGE_MODEL}{TEXT}visible{END_MESSAGE}{MESSAGE_MODEL}{}",
            tool_block("f", r#"{"a":1}"#)
        );
        let cut = format!(r#"{MESSAGE_MODEL}{TOOL_JSON}{{"name":"f","args":{{"a""#);
        for (reply, want) in [(reply, ("plan", "visible")), (cut, ("", ""))] {
            let whole = split_by(&reply, None, ReplyParser::new(None, false, false));
            for chunk in [1, 2, 3, 7, 64] {
                assert_eq!(
                    split_by(&reply, Some(chunk), ReplyParser::new(None, false, false)),
                    whole
                );
            }
            assert_eq!(
                (whole.0.as_str(), whole.1.as_str(), whole.2.len()),
                (want.0, want.1, 0)
            );
        }
    }

    #[test]
    fn whitespace_before_the_arguments_is_not_theirs() {
        let reply = format!(
            "{MESSAGE_MODEL}f{TOOL_JSON}{{\"name\":\"f\",\"args\":  \n {{\"a\": 1}} }}{END_MESSAGE}"
        );
        assert_eq!(check(&reply, None, false).2[0].1, r#"{"a": 1}"#);
        let forced = format!(r#"  {{"city":"Oslo"}}}}{END_MESSAGE}"#);
        assert_eq!(
            check(&forced, Some("get_weather"), false).2[0].1,
            r#"{"city":"Oslo"}"#
        );
        let bare = format!(r#"{MESSAGE_MODEL}f{TOOL_JSON}{{"name":"f","args": 5 }}{END_MESSAGE}"#);
        assert_eq!(check(&bare, None, false).2[0].1, "5");
    }

    #[test]
    fn a_payload_that_never_reaches_its_arguments_stays_text() {
        let payload = format!(r#"{{"name":"{}"#, "x".repeat(3000));
        let reply = format!("{MESSAGE_MODEL}{TOOL_JSON}{payload}{END_MESSAGE}");
        let (_, content, calls, _) = split_by(&reply, Some(7), ReplyParser::new(None, false, true));
        assert_eq!((content, calls.len()), (payload.clone(), 0));
        let mut parser = ReplyParser::new(None, false, true);
        for piece in reply.chars().collect::<Vec<_>>().chunks(7) {
            parser.feed(&piece.iter().collect::<String>());
        }
        assert!(parser.headless);
        // a head that ends past the bound is text in every chunking, whole too
        let long_head = format!(r#"{{"name":"{}","args":{{}}}}"#, "y".repeat(1100));
        let reply = format!("{MESSAGE_MODEL}{TOOL_JSON}{long_head}{END_MESSAGE}");
        let (_, content, calls, _) = check(&reply, None, false);
        assert_eq!((content, calls.len()), (long_head, 0));
    }

    #[test]
    fn what_follows_the_arguments_value_drops() {
        let reply = format!(
            r#"{MESSAGE_MODEL}f{TOOL_JSON}{{"name":"f","args":{{"a":"x}}","b":[1,{{"c":2}}]}}}} then more{END_MESSAGE}"#
        );
        let (_, content, calls, _) = check(&reply, None, false);
        assert_eq!(content, "");
        assert_eq!(
            calls,
            vec![("f".to_string(), r#"{"a":"x}","b":[1,{"c":2}]}"#.to_string())]
        );
        let forced = format!(r#"{{"city":"Oslo"}}}} and then I said{END_MESSAGE}"#);
        assert_eq!(
            check(&forced, Some("get_weather"), false).2[0].1,
            r#"{"city":"Oslo"}"#
        );
    }

    #[test]
    fn nested_arguments_go_out_as_written() {
        let args = r#"{"q":{"deep":{"list":[{"k":"v"}]}},"s":"a}b"}"#;
        let (_, _, calls, _) = check(
            &format!("{MESSAGE_MODEL}{}", tool_block("f", args)),
            None,
            false,
        );
        assert_eq!(calls[0].1, args);
    }

    #[test]
    fn bare_text_and_header_without_kind_are_content() {
        for suffix in ["", END_MESSAGE, END_SAMPLING] {
            let (_, content, calls, _) =
                check(&format!("{MESSAGE_MODEL}hello world{suffix}"), None, false);
            assert_eq!((content.as_str(), calls.len()), ("hello world", 0));
        }
        assert_eq!(check("just text", None, false).1, "just text");
    }

    #[test]
    fn tool_text_and_errors_are_content() {
        assert_eq!(
            check(
                &format!("{MESSAGE_MODEL}{TOOL_TEXT}do it{END_MESSAGE}"),
                None,
                false
            )
            .1,
            "do it"
        );
        assert_eq!(
            check(
                &format!("{MESSAGE_MODEL}{TOOL_ERROR}boom{END_MESSAGE}"),
                None,
                false
            )
            .1,
            "boom"
        );
    }

    #[test]
    fn a_cut_call_stays_a_call_and_an_unstarted_one_is_text() {
        let (_, _, calls, cut) = check(
            &format!(r#"{MESSAGE_MODEL}{TOOL_JSON}{{"name":"d","args":{{"k":"v""#),
            None,
            false,
        );
        assert_eq!(calls, vec![("d".to_string(), r#"{"k":"v""#.to_string())]);
        assert!(cut);
        let (_, content, calls, cut) =
            check(&format!(r#"{MESSAGE_MODEL}{TOOL_JSON}{{"nam"#), None, false);
        assert_eq!((content.as_str(), calls.len(), cut), (r#"{"nam"#, 0, false));
    }

    #[test]
    fn end_sampling_closes_its_block_and_forced_and_single_calls() {
        // read past, as under ignore_eos (`test_the_reply_reads_on_past_end_sampling`)
        let reply = format!(
            "{MESSAGE_MODEL}{TEXT}hi{END_SAMPLING}{MESSAGE_MODEL}{THINKING}more{END_MESSAGE}{MESSAGE_MODEL}{}tail",
            tool_block("f", r#"{"a":1}"#).replace(END_MESSAGE, END_SAMPLING)
        );
        let (reasoning, content, calls, _) = check(&reply, None, false);
        assert_eq!((reasoning.as_str(), content.as_str()), ("more", "hitail"));
        assert_eq!(calls, vec![("f".to_string(), r#"{"a":1}"#.to_string())]);
        let (_, _, calls, _) = check(
            &format!("{{\"city\":\"Paris\"}}}}{END_MESSAGE}"),
            Some("get_weather"),
            false,
        );
        assert_eq!(
            calls,
            vec![("get_weather".to_string(), r#"{"city":"Paris"}"#.to_string())]
        );
        let two = format!(
            "{MESSAGE_MODEL}{}{MESSAGE_MODEL}{}",
            tool_block("a", "{}"),
            tool_block("b", "{}")
        );
        assert_eq!(check(&two, None, true).2.len(), 1);
        assert_eq!(
            forced_prefix("get_weather"),
            format!(r#"{MESSAGE_MODEL}get_weather{TOOL_JSON}{{"name":"get_weather","args":"#)
        );
    }
}
