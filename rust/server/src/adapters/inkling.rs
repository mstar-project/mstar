//! Inkling 2 chat: the port of `InklingChatAdapter` and `inkling_chat.py`. The
//! messages with their roles, past reasoning and calls, and the tool fields go
//! to the model's prompt (`mstar/model/inkling2/prompt.py`), which renders them
//! to ids behind the bridge; the reply comes back through [`ReplyParser`], split
//! into reasoning, content and tool calls as vLLM's and SGLang's `inkling`
//! parsers split it.
//!
//! `tool_choice` is `"auto"` (default), `"none"` (the request's tools stay out
//! of the prompt, and a call the model writes anyway drops), `"required"` or a
//! named function, which the prompt asks for in the reference renderer's words,
//! the named function the only tool it declares. A named function, and
//! `"required"` where the request's `tools` hold one tool, always get that call:
//! the prompt ends inside it (`forced_call`), so no reasoning comes before it.
//! Nothing holds `"required"` over several tools to a call, as on vLLM
//! (`InklingChatAdapter` says what a client gets).
//! `parallel_tool_calls: false` ends the request at the end of its first call,
//! as does a named function. `stop` ends the answer at a stop string,
//! as on GLM's chat ([`chat_stop_strings`]).

use std::sync::OnceLock;

use regex::Regex;

use super::glm::{template_messages, tool_parameters};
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

/// A call's payload up to its arguments: the model writes `{"name":NAME,"args":{...}}`, as past calls render.
fn call_head() -> &'static Regex {
    static HEAD: OnceLock<Regex> = OnceLock::new();
    HEAD.get_or_init(|| {
        Regex::new(
            r#"^[ \t\r\n]*\{[ \t\r\n]*"name"[ \t\r\n]*:[ \t\r\n]*("(?:[^"\\]|\\.)*")[ \t\r\n]*,[ \t\r\n]*"args"[ \t\r\n]*:[ \t\r\n]*"#,
        )
        .expect("the call head's pattern compiles")
    })
}

/// Deployment facts set by the launcher. A client cannot switch a text server to vision.
fn serves_images() -> Result<bool, String> {
    #[derive(serde::Deserialize)]
    struct Facts {
        images: bool,
    }
    static IMAGES: OnceLock<Result<bool, String>> = OnceLock::new();
    IMAGES.get_or_init(|| match std::env::var("MSTAR_CHAT_TEMPLATE") {
        Ok(raw) => serde_json::from_str::<Facts>(&raw)
            .map(|f| f.images)
            .map_err(|e| format!("invalid Inkling chat template facts: {e}")),
        Err(_) => Ok(false),
    }).clone()
}

/// Only the image position belongs in the prompt. Never forward an encoded upload as model kwargs.
fn image_markers(messages: &mut Value) -> Result<(), String> {
    for message in messages.as_array_mut().into_iter().flatten() {
        let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else { continue };
        for part in parts {
            match part.get("type").and_then(Value::as_str) {
                Some("text") if part.get("text").is_some_and(|v| !v.is_null() && !v.is_string()) => {
                    return Err("a text part needs a string".to_string());
                }
                Some("image_url") => {
                    let url = part.pointer("/image_url/url").and_then(Value::as_str);
                    if !url.and_then(|url| url.get(..11)).is_some_and(|kind| kind.eq_ignore_ascii_case("data:image/")) {
                        return Err("image_url needs an image data URL".to_string());
                    }
                    *part = serde_json::json!({"type": "image"});
                }
                Some("image" | "input_image" | "image_pil" | "audio_url" | "video_url" | "input_audio") => {
                    return Err("Inkling chat takes images as image_url parts".to_string());
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// A part only Inkling's prompt reads (`_inkling_prompt_reads`).
fn prompt_reads(_role: &str, part: &Value) -> bool {
    part.as_object().is_some_and(|p| match p.get("type") {
        None | Some(Value::Null) => true,
        Some(kind) => ["input_text", "thinking", "tool_error"].iter().any(|k| kind == k),
    })
}

pub struct InklingChat;

impl OpenAIAdapter for InklingChat {
    fn check_startup(&self) -> Result<(), String> {
        serves_images().map(|_| ())
    }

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
        _allow_remote: bool,
    ) -> Result<SubmitArgs, String> {
        // the prompt takes each turn from template_messages below, so the base checks read a copy
        let checked = checked_request(req, prompt_reads);
        let images = serves_images()?;
        let mut args = llm_chat(&checked, upload_dir, images)?;
        let mut saved = crate::SavedUploads::new(upload_dir);
        saved.paths = std::mem::take(&mut args.file_paths);
        let kwargs = args
            .model_kwargs
            .into_iter()
            .map(|(k, v)| (k, gk::Kwarg::Json(v)))
            .collect();
        let mut mk = gk::into_map(gk::normalize(kwargs)?);
        tool_fields(&mut mk)?;
        let mut messages = template_messages(&req.messages, "developer")?;
        if images {
            image_markers(&mut messages)?;
        }
        if req.wide_integer.is_some() {
            // `glm_chat.check_numbers`: serde read it as a float, where Python keeps the integer, so the two
            // frontends would render it differently
            return Err("integers in messages and tools must be within 64 bits".to_string());
        }
        mk.insert("messages".to_string(), messages);
        args.file_paths = saved.keep();
        args.model_kwargs = mk;
        Ok(args)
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
        // Developer messages can declare tools even when the request has no top-level tools.
        let calls = mk.get("tool_choice").and_then(Value::as_str) != Some("none");
        tool_fields(&mut mk)?;
        let forced = mk
            .get("forced_call")
            .and_then(Value::as_str)
            .map(str::to_string);
        Ok(Some(Box::new(ReplyParser::new(forced, single_call, calls))))
    }
}

/// Refuses tool fields of a shape the prompt can't serve, and leaves in `mk` what changes the
/// prompt (`InklingChatAdapter._tool_fields`): unless `tool_choice` is `"none"`, the tools, a
/// `tool_choice` of `"required"` or a named function, the function whose call it forces
/// (`forced_call`), and `parallel_tool_calls: false`. What a choice needs of the tools declared,
/// which a developer message adds to, the prompt checks.
fn tool_fields(mk: &mut Map<String, Value>) -> Result<(), String> {
    for key in ["reply_prefix", "forced_call"] {
        if mk.contains_key(key) {
            return Err(format!(
                "{key} is not served; tool_choice sets what the reply opens with"
            ));
        }
    }
    let functions = mk.shift_remove("functions").unwrap_or(Value::Null);
    let function_call = mk.shift_remove("function_call").unwrap_or(Value::Null);
    let listed = !functions.is_null() && functions.as_array().is_none_or(|f| !f.is_empty());
    if listed || !(function_call.is_null() || function_call == "none" || function_call == "auto") {
        return Err(
            "functions and function_call are not served; send tools and tool_choice".to_string(),
        );
    }
    let parallel = mk
        .shift_remove("parallel_tool_calls")
        .filter(|v| !v.is_null());
    if let Some(v) = parallel.as_ref().filter(|v| !v.is_boolean()) {
        return Err(format!(
            "parallel_tool_calls must be a boolean, got {}",
            py_value_repr(v)
        ));
    }
    let tools = mk.shift_remove("tools").filter(truthy);
    let names = match &tools {
        Some(tools) => tool_parameters(tools)?.names,
        None => Vec::new(),
    };
    let choice = mk.shift_remove("tool_choice").filter(|v| !v.is_null());
    let named = |c: &Value| {
        c.get("type") == Some(&Value::from("function"))
            && c.get("function")
                .and_then(|f| f.get("name"))
                .is_some_and(Value::is_string)
    };
    match &choice {
        Some(c) if c == "none" => return Ok(()),
        Some(c) if !(c == "auto" || c == "required" || named(c)) => {
            return Err(format!(
                "tool_choice takes 'auto', 'none', 'required' or {{'type': 'function', 'function': {{'name': ...}}}}; got {}",
                py_value_repr(c)
            ))
        }
        _ => {}
    }
    if let Some(tools) = tools {
        mk.insert("tools".to_string(), tools);
    }
    if let Some(choice) = choice.filter(|c| c != "auto") {
        let forced = match names.as_slice() {
            _ if choice != "required" => Some(choice["function"]["name"].clone()),
            [only] => Some(Value::from(only.as_str())),
            _ => None,
        };
        mk.insert("tool_choice".to_string(), choice);
        if let Some(name) = forced {
            mk.insert("forced_call".to_string(), name);
        }
    }
    if parallel == Some(Value::Bool(false)) {
        mk.insert("parallel_tool_calls".to_string(), Value::Bool(false));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Boundary,
    Header,
    Reasoning,
    Content,
    Call,
    /// Drop the entire call block under `tool_choice: "none"`.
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
    /// Deltas due before the reply's first text: a forced call's start.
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
    /// `forced_call` is the function the prompt opened a call to, whose arguments the reply begins with.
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
        single: bool,
    ) -> (String, String, Vec<(String, String)>, bool) {
        split_by(reply, chunk, ReplyParser::new(None, single, true))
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
                Delta::Dropped(_) | Delta::Pending(_) => {}
            }
        }
        (reasoning, content, calls, parser.cut_call())
    }

    fn check(reply: &str, single: bool) -> (String, String, Vec<(String, String)>, bool) {
        let whole = split(reply, None, single);
        for chunk in [1, 2, 3, 7, 64] {
            assert_eq!(
                split(reply, Some(chunk), single),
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
        let (reasoning, content, calls, cut) = check(&reply, false);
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
        assert_eq!(check(&reply, false).2[0].1, r#"{"a": 1}"#);
        let bare = format!(r#"{MESSAGE_MODEL}f{TOOL_JSON}{{"name":"f","args": 5 }}{END_MESSAGE}"#);
        assert_eq!(check(&bare, false).2[0].1, "5");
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
        let (_, content, calls, _) = check(&reply, false);
        assert_eq!((content, calls.len()), (long_head, 0));
    }

    #[test]
    fn what_follows_the_arguments_value_drops() {
        let reply = format!(
            r#"{MESSAGE_MODEL}f{TOOL_JSON}{{"name":"f","args":{{"a":"x}}","b":[1,{{"c":2}}]}}}} then more{END_MESSAGE}"#
        );
        let (_, content, calls, _) = check(&reply, false);
        assert_eq!(content, "");
        assert_eq!(
            calls,
            vec![("f".to_string(), r#"{"a":"x}","b":[1,{"c":2}]}"#.to_string())]
        );
    }

    #[test]
    fn nested_arguments_go_out_as_written() {
        let args = r#"{"q":{"deep":{"list":[{"k":"v"}]}},"s":"a}b"}"#;
        let (_, _, calls, _) = check(&format!("{MESSAGE_MODEL}{}", tool_block("f", args)), false);
        assert_eq!(calls[0].1, args);
    }

    #[test]
    fn bare_text_and_header_without_kind_are_content() {
        for suffix in ["", END_MESSAGE, END_SAMPLING] {
            let (_, content, calls, _) =
                check(&format!("{MESSAGE_MODEL}hello world{suffix}"), false);
            assert_eq!((content.as_str(), calls.len()), ("hello world", 0));
        }
        assert_eq!(check("just text", false).1, "just text");
    }

    #[test]
    fn tool_text_and_errors_are_content() {
        for (kind, text) in [(TOOL_TEXT, "do it"), (TOOL_ERROR, "boom")] {
            let reply = format!("{MESSAGE_MODEL}{kind}{text}{END_MESSAGE}");
            assert_eq!(check(&reply, false).1, text);
        }
    }

    #[test]
    fn a_cut_call_stays_a_call_and_an_unstarted_one_is_text() {
        let (_, _, calls, cut) = check(
            &format!(r#"{MESSAGE_MODEL}{TOOL_JSON}{{"name":"d","args":{{"k":"v""#),
            false,
        );
        assert_eq!(calls, vec![("d".to_string(), r#"{"k":"v""#.to_string())]);
        assert!(cut);
        let (_, content, calls, cut) =
            check(&format!(r#"{MESSAGE_MODEL}{TOOL_JSON}{{"nam"#), false);
        assert_eq!((content.as_str(), calls.len(), cut), (r#"{"nam"#, 0, false));
    }

    #[test]
    fn a_forced_call_begins_inside_its_arguments() {
        for (reply, chunk) in [
            (format!("{{\"city\":\"Oslo\"}}}}{END_MESSAGE}"), None),
            (
                format!("  {{\"city\":\"Oslo\"}}}} and then I said{END_MESSAGE}"),
                Some(1),
            ),
        ] {
            let parser = ReplyParser::new(Some("get_weather".to_string()), false, true);
            let (reasoning, content, calls, cut) = split_by(&reply, chunk, parser);
            assert_eq!((reasoning.as_str(), content.as_str(), cut), ("", "", false));
            assert_eq!(
                calls,
                vec![("get_weather".to_string(), r#"{"city":"Oslo"}"#.to_string())]
            );
        }
    }

    #[test]
    fn end_sampling_closes_its_block_and_single_calls() {
        // read past, as under ignore_eos (`test_the_reply_reads_on_past_end_sampling`)
        let reply = format!(
            "{MESSAGE_MODEL}{TEXT}hi{END_SAMPLING}{MESSAGE_MODEL}{THINKING}more{END_MESSAGE}{MESSAGE_MODEL}{}tail",
            tool_block("f", r#"{"a":1}"#).replace(END_MESSAGE, END_SAMPLING)
        );
        let (reasoning, content, calls, _) = check(&reply, false);
        assert_eq!((reasoning.as_str(), content.as_str()), ("more", "hitail"));
        assert_eq!(calls, vec![("f".to_string(), r#"{"a":1}"#.to_string())]);
        let two = format!(
            "{MESSAGE_MODEL}{}{MESSAGE_MODEL}{}",
            tool_block("a", "{}"),
            tool_block("b", "{}")
        );
        assert_eq!(check(&two, true).2.len(), 1);
    }
}
