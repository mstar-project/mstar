//! A reply as an Anthropic message and its stream (`serving_messages.py`).

use std::time::Duration;

use axum::response::Response;
use serde_json::{json, Value};
use tokio::time::Instant;

use crate::reply::{runs, CallHead, Delta, Event, Finish, FinishReason, Run, SseEvent, WireFormat};

/// While a stream holds a `tool_use` block, a ping goes out each time it sends
/// nothing for this long (`serving_messages.PING_EVERY_S`): under the read
/// timeouts proxies set (60 s at nginx).
pub const PING_EVERY: Duration = Duration::from_secs(10);

/// The block a stream has open.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Block {
    Thinking,
    Text,
    ToolUse,
}

/// A reply in Anthropic's shape. `message_start` goes out with the first
/// block, not before it, as clients time the first token from the first event.
/// A thinking block ends in a `signature_delta`, as Anthropic's do, of an empty
/// signature.
pub struct MessageReply {
    request_id: String,
    model: String,
    /// `thinking.display: "omitted"`: thinking blocks go out empty.
    omit_thinking: bool,
    open: Option<Block>,
    /// The open block's index; `-1` before the first.
    index: i64,
    /// The open `tool_use` block's events, held until its call is whole: the next
    /// block, or a finish that did not cut it (`Finish::cut_call`). A client would
    /// run what it has of a cut call, so one never goes out. While one is held,
    /// each `PING_EVERY` the stream sends nothing is a `ping`, so a long call is
    /// not a silence a proxy or an idle watchdog cuts: the parser holds a value
    /// that is not a string whole, so a long one sends no batch at all.
    held: Vec<SseEvent>,
    /// A `tool_use` block went out (`stop`).
    called: bool,
    /// When the stream last sent something.
    sent_at: Instant,
}

impl MessageReply {
    pub fn new(request_id: String, model: String, omit_thinking: bool) -> Self {
        Self {
            request_id,
            model,
            omit_thinking,
            open: None,
            index: -1,
            held: Vec::new(),
            called: false,
            sent_at: Instant::now(),
        }
    }

    /// The open block's end, after its held events.
    fn close(&mut self, out: &mut Vec<SseEvent>) {
        out.append(&mut self.held);
        if let Some(block) = self.open.take() {
            self.called |= block == Block::ToolUse;
            if block == Block::Thinking {
                out.push(self.delta(json!({"type": "signature_delta", "signature": ""})));
            }
            out.push(event(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": self.index}),
            ));
        }
    }

    /// Opens a block of `kind` unless one is open; a call always opens its own.
    fn open(&mut self, out: &mut Vec<SseEvent>, kind: Block, block: Value) {
        if self.open == Some(kind) && kind != Block::ToolUse {
            return;
        }
        self.close(out);
        self.open = Some(kind);
        self.index += 1;
        let start =
            json!({"type": "content_block_start", "index": self.index, "content_block": block});
        let start = event("content_block_start", start);
        if kind == Block::ToolUse {
            self.held.push(start);
        } else {
            out.push(start);
        }
    }

    fn delta(&self, delta: Value) -> SseEvent {
        event(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": self.index, "delta": delta}),
        )
    }
}

fn event(name: &'static str, data: Value) -> SseEvent {
    SseEvent::named(name, &data)
}

/// `stop_reason` and `stop_sequence`: a stop sequence that ended the reply is
/// the reason, after a whole call too, as Anthropic gives a `stop_sequence`
/// with that reason only. A model that ended its reply inside a call, which
/// goes out in neither form (`Finish::cut_call`), after a whole one that went
/// out (`called`) stopped for that tool: Anthropic pairs a `tool_use` block
/// with that reason only, and a client runs tools on it. `_stop` in
/// `serving_messages.py`.
fn stop(finish: &Finish, called: bool) -> (&'static str, Value) {
    if let Some(sequence) = &finish.stop_string {
        return ("stop_sequence", Value::from(sequence.as_str()));
    }
    let reason = match finish.reason {
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Stop if finish.cut_call && called => "tool_use",
        FinishReason::Length => "max_tokens",
        FinishReason::Stop => "end_turn",
    };
    (reason, Value::Null)
}

/// A whole Messages reply: `Value` but for a `tool_use` block's `input`, which
/// goes out as the parser wrote it (`arg_json`), each value as the model wrote
/// it, as the Python route's `RawJSON` does. As a `Value` a number past 64 bits
/// would read as a float, and a value past serde's 128 levels not at all.
#[derive(serde::Serialize)]
pub struct MessageBody {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: Vec<ContentBlock>,
    stop_reason: &'static str,
    stop_sequence: Value,
    usage: Value,
}

#[derive(serde::Serialize)]
#[serde(untagged)]
pub enum ContentBlock {
    Json(Value),
    ToolUse {
        #[serde(rename = "type")]
        kind: &'static str,
        id: String,
        name: String,
        input: Box<serde_json::value::RawValue>,
    },
}

impl WireFormat for MessageReply {
    type Body = MessageBody;

    fn body(&mut self, events: &[Event]) -> MessageBody {
        let runs = runs(events);
        // the reply ended inside its last call (`Finish::cut_call`): a client would run what it has of it
        let cut = matches!(events.last(), Some(Event::Finish(f)) if f.cut_call)
            .then(|| runs.iter().rposition(|run| matches!(run, Run::Call { .. })))
            .flatten();
        let mut content = Vec::new();
        for (i, run) in runs.into_iter().enumerate() {
            if Some(i) == cut {
                continue;
            }
            match run {
                Run::Reasoning(t) => {
                    let t = if self.omit_thinking { String::new() } else { t };
                    content.push(ContentBlock::Json(json!({"type": "thinking", "thinking": t, "signature": ""})))
                }
                Run::Content(t) => content.push(ContentBlock::Json(json!({"type": "text", "text": t}))),
                Run::Call {
                    id,
                    name,
                    arguments,
                } => {
                    // a whole call's arguments are the JSON the parser wrote (`arg_json`)
                    let input = serde_json::value::RawValue::from_string(arguments)
                        .expect("a whole call's arguments are JSON");
                    content.push(ContentBlock::ToolUse { kind: "tool_use", id, name, input });
                }
            }
        }
        let called = content.iter().any(|block| matches!(block, ContentBlock::ToolUse { .. }));
        let (reason, sequence, usage) = match events.last() {
            Some(Event::Finish(f)) => {
                let (reason, sequence) = stop(f, called);
                (reason, sequence, f.usage)
            }
            _ => ("end_turn", Value::Null, Default::default()),
        };
        MessageBody {
            id: self.request_id.clone(),
            kind: "message",
            role: "assistant",
            model: self.model.clone(),
            content,
            stop_reason: reason,
            stop_sequence: sequence,
            usage: json!({"input_tokens": usage.prompt, "output_tokens": usage.completion}),
        }
    }

    fn stream(&mut self, batch: &[Event]) -> Vec<SseEvent> {
        let mut out = Vec::new();
        for e in batch {
            match e {
                Event::Start { prompt_tokens } => out.push(event("message_start", json!({"type": "message_start", "message": {
                    "id": self.request_id, "type": "message", "role": "assistant", "model": self.model, "content": [],
                    "stop_reason": null, "stop_sequence": null,
                    "usage": {"input_tokens": prompt_tokens, "output_tokens": 0},
                }}))),
                Event::Failure { status, message } => out.push(event("error", super::error_body(*status, message))),
                Event::Finish(f) => {
                    if f.cut_call && self.open == Some(Block::ToolUse) {
                        // the reply ended inside the call: it never goes out
                        self.held.clear();
                        self.open = None;
                    }
                    self.close(&mut out);
                    let (reason, sequence) = stop(f, self.called);
                    out.push(event("message_delta", json!({"type": "message_delta",
                        "delta": {"stop_reason": reason, "stop_sequence": sequence},
                        "usage": {"output_tokens": f.usage.completion}})));
                    out.push(event("message_stop", json!({"type": "message_stop"})));
                }
                Event::Delta(Delta::Reasoning(t)) => {
                    self.open(&mut out, Block::Thinking, json!({"type": "thinking", "thinking": "", "signature": ""}));
                    if !self.omit_thinking {
                        out.push(self.delta(json!({"type": "thinking_delta", "thinking": t})));
                    }
                }
                Event::Delta(Delta::Content(t)) => {
                    self.open(&mut out, Block::Text, json!({"type": "text", "text": ""}));
                    out.push(self.delta(json!({"type": "text_delta", "text": t})));
                }
                Event::Delta(Delta::Call { head, arguments, .. }) => {
                    if let Some(CallHead { id, name }) = head {
                        let block = json!({"type": "tool_use", "id": id, "name": name, "input": {}});
                        self.open(&mut out, Block::ToolUse, block);
                    }
                    if !arguments.is_empty() {
                        let piece = self.delta(json!({"type": "input_json_delta", "partial_json": arguments}));
                        self.held.push(piece);
                    }
                }
                // `passed` takes it before any writer
                Event::Delta(Delta::Dropped(_) | Delta::Pending(_)) => {}
                // the agent routes serve text models only (GLM), which send no media
                Event::Media { .. } => {}
            }
        }
        if !out.is_empty() {
            self.sent_at = Instant::now();
        }
        out
    }

    fn ping_due(&self) -> Option<Instant> {
        (self.open == Some(Block::ToolUse)).then(|| self.sent_at + PING_EVERY)
    }

    fn ping(&mut self) -> Vec<SseEvent> {
        self.sent_at = Instant::now();
        vec![event("ping", json!({"type": "ping"}))]
    }

    fn error(status: u16, message: &str) -> Response {
        super::error(status, message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reply::Usage;

    fn finish(reason: FinishReason) -> Event {
        let usage = Usage {
            prompt: 11,
            completion: 3,
            ..Usage::default()
        };
        Event::Finish(Finish {
            reason,
            usage,
            stop_string: None,
            cut_call: false,
        })
    }

    /// A finish inside the last call, as `Reader::finish` sends one after a cut.
    fn cut(reason: FinishReason) -> Event {
        match finish(reason) {
            Event::Finish(f) => Event::Finish(Finish { cut_call: true, ..f }),
            _ => unreachable!(),
        }
    }

    fn call(arguments: &str) -> Event {
        let head = CallHead {
            id: "call_1".into(),
            name: "f".into(),
        };
        Event::Delta(Delta::Call {
            index: 0,
            head: Some(head),
            arguments: arguments.into(),
        })
    }

    fn names(events: &[SseEvent]) -> Vec<&str> {
        events.iter().map(|e| e.name.unwrap_or_default()).collect()
    }

    fn reply() -> MessageReply {
        MessageReply::new("msg_1".into(), "glm52".into(), false)
    }

    /// The whole reply as a client reads it.
    fn whole(mut format: MessageReply, events: &[Event]) -> Value {
        serde_json::to_value(format.body(events)).unwrap()
    }

    #[test]
    fn a_call_goes_out_as_the_parser_wrote_it() {
        // past 64 bits, past serde's 128 levels, and in the model's own form
        let deep = format!("{}{}", "[".repeat(300), "]".repeat(300));
        let arguments = format!(r#"{{"id": 18446744073709551617, "x": 6.02e23, "deep": {deep}, "s": "é"}}"#);
        let events = [Event::Start { prompt_tokens: 11 }, call(&arguments), finish(FinishReason::ToolCalls)];
        let text = serde_json::to_string(&reply().body(&events)).unwrap();
        assert!(text.contains(&format!(r#""type":"tool_use","id":"call_1","name":"f","input":{arguments}}}"#)), "{text}");
    }

    /// The arguments' next piece, as the parser sends it while the call streams.
    fn more(arguments: &str) -> Event {
        Event::Delta(Delta::Call {
            index: 0,
            head: None,
            arguments: arguments.into(),
        })
    }

    /// The stream of a reply that sends `first`, then `then` 2.5 times
    /// `PING_EVERY` later. Meanwhile it sends nothing, as while the parser holds
    /// a value that is not a string, or `meanwhile`'s arguments each second, as
    /// while a string value streams.
    async fn after_a_silence(
        first: Vec<Event>,
        meanwhile: Option<&str>,
        then: Vec<Event>,
    ) -> Vec<SseEvent> {
        use futures::StreamExt;
        let silence = PING_EVERY * 5 / 2;
        let mut gaps = vec![(first, Duration::ZERO)];
        if let Some(arguments) = meanwhile {
            let each = Duration::from_secs(1);
            let n = silence.as_secs() - 1;
            gaps.extend((0..n).map(|_| (vec![more(arguments)], each)));
            gaps.push((then, each));
        } else {
            gaps.push((then, silence));
        }
        let batches = futures::stream::iter(gaps).then(|(events, gap)| async move {
            tokio::time::sleep(gap).await;
            events
        });
        crate::reply::streamed(batches, reply()).collect().await
    }

    #[tokio::test(start_paused = true)]
    async fn a_held_call_pings_each_ping_every_of_silence() {
        // serving_messages.py's test_a_held_call_pings_each_ping_every_of_silence has the same streams
        let start = [
            Event::Start { prompt_tokens: 11 },
            Event::Delta(Delta::Reasoning("x".into())),
        ];
        let first = [start.to_vec(), vec![call(r#"{"a": "#)]].concat();
        let last = vec![more("[1]}"), finish(FinishReason::ToolCalls)];
        for meanwhile in [None, Some(r#""x"#)] {
            let out = after_a_silence(first.clone(), meanwhile, last.clone()).await;
            // what arrived while the pings went out
            let held = if meanwhile.is_some() { 24 } else { 0 };
            // the thinking block ends as the call opens; the call goes out whole at the finish
            let mut want = vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "ping",
                "ping",
                "content_block_start",
                "content_block_delta",
            ];
            want.extend(vec!["content_block_delta"; held]);
            want.extend([
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]);
            assert_eq!(names(&out), want, "meanwhile {meanwhile:?}");
            assert_eq!(out[5].data, r#"{"type":"ping"}"#);
        }
        // a text block is never held
        let first = [
            start[..1].to_vec(),
            vec![Event::Delta(Delta::Content("a".into()))],
        ]
        .concat();
        let out = after_a_silence(first, None, vec![finish(FinishReason::Stop)]).await;
        assert!(!names(&out).contains(&"ping"));
    }

    #[test]
    fn a_call_cut_off_goes_out_in_neither_the_stream_nor_the_message() {
        let events = [
            Event::Start { prompt_tokens: 11 },
            Event::Delta(Delta::Reasoning("x".into())),
            call(r#"{"a": "#),
            cut(FinishReason::Length),
        ];
        let stream = reply().stream(&events);
        assert_eq!(
            names(&stream),
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        // the thinking block ends in its (empty) signature
        assert!(stream[3].data.contains(r#""delta":{"type":"signature_delta","signature":""}"#));
        assert!(stream.iter().all(|e| !e.data.contains("tool_use") && !e.data.contains("input_json_delta")));
        assert!(stream[5].data.contains(r#""stop_reason":"max_tokens""#));
        let body = whole(reply(), &events);
        assert_eq!(
            body["content"],
            json!([{"type": "thinking", "thinking": "x", "signature": ""}])
        );
        assert_eq!(
            body["usage"],
            json!({"input_tokens": 11, "output_tokens": 3})
        );
    }

    #[test]
    fn a_model_that_ends_inside_a_call_after_a_whole_one_stopped_for_the_tool() {
        // the whole call goes out, the cut one in neither form; the reason pairs with the tool_use block
        for (calls, reason) in [(2, "tool_use"), (1, "end_turn")] {
            let mut events = vec![Event::Start { prompt_tokens: 11 }];
            events.extend((0..calls).map(|_| call(r#"{"a": 1}"#)));
            events.push(cut(FinishReason::Stop));
            let stream = reply().stream(&events);
            let delta = stream.iter().find(|e| e.name == Some("message_delta")).unwrap();
            assert!(delta.data.contains(&format!(r#""stop_reason":"{reason}""#)), "{calls}: {}", delta.data);
            assert_eq!(whole(reply(), &events)["stop_reason"], reason, "{calls}");
        }
    }

    #[test]
    fn a_failure_is_an_error_event_and_nothing_after() {
        let mut format = reply();
        assert_eq!(
            names(&format.stream(&[Event::Failure {
                status: 500,
                message: "boom".into()
            }])),
            ["error"]
        );
        let mut format = reply();
        let mut stream = format.stream(&[
            Event::Start { prompt_tokens: 1 },
            Event::Delta(Delta::Content("a".into())),
        ]);
        stream.extend(format.stream(&[Event::Failure {
            status: 503,
            message: "busy".into(),
        }]));
        stream.extend(format.end());
        let last = stream.last().unwrap();
        assert_eq!(
            (last.name, last.data.contains("overloaded_error")),
            (Some("error"), true)
        );
        assert!(!names(&stream).contains(&"message_stop"));
    }

    #[test]
    fn an_empty_reply_is_a_message_with_no_blocks() {
        let events = [
            Event::Start { prompt_tokens: 11 },
            finish(FinishReason::Stop),
        ];
        assert_eq!(
            names(&reply().stream(&events)),
            ["message_start", "message_delta", "message_stop"]
        );
        let body = whole(reply(), &events);
        assert_eq!(
            (body["content"].clone(), body["stop_reason"].clone()),
            (json!([]), json!("end_turn"))
        );
    }

    #[test]
    fn omitted_thinking_goes_out_as_empty_blocks() {
        let events = [
            Event::Start { prompt_tokens: 11 },
            Event::Delta(Delta::Reasoning("secret".into())),
            Event::Delta(Delta::Content("Hi".into())),
            finish(FinishReason::Stop),
        ];
        let mut omitting = MessageReply::new("msg_1".into(), "glm52".into(), true);
        let stream = omitting.stream(&events);
        assert!(!stream.iter().any(|e| e.data.contains("secret") || e.data.contains("thinking_delta")));
        assert!(stream.iter().any(|e| e.data.contains("signature_delta")));
        let body = whole(MessageReply::new("msg_1".into(), "glm52".into(), true), &events);
        assert_eq!(
            body["content"],
            json!([{"type": "thinking", "thinking": "", "signature": ""}, {"type": "text", "text": "Hi"}])
        );
    }

    #[test]
    fn a_stop_sequence_after_a_whole_call_is_the_stop_reason() {
        let mut end = finish(FinishReason::ToolCalls);
        if let Event::Finish(f) = &mut end {
            f.stop_string = Some("END".into());
        }
        let events = [Event::Start { prompt_tokens: 11 }, call(r#"{"a": 1}"#), end];
        let body = whole(reply(), &events);
        assert_eq!(
            (&body["stop_reason"], &body["stop_sequence"], &body["content"][0]["type"]),
            (&json!("stop_sequence"), &json!("END"), &json!("tool_use"))
        );
        let stream = reply().stream(&events);
        let delta = stream.iter().find(|e| e.name == Some("message_delta")).unwrap();
        assert!(delta.data.contains(r#""stop_reason":"stop_sequence","stop_sequence":"END""#));
    }
}
