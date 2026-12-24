//! A reply as events, which each API writes in its own shape: OpenAI chat
//! ([`chat`]), Anthropic Messages (`crate::anthropic`) and OpenAI Responses
//! (`crate::responses`). [`events`] reads a submission's result stream once:
//! the adapter's [`OutputParser`] splits the text into reasoning, answer and
//! tool calls, the request's stop strings end the answer, and other modalities
//! pass as [`Event::Media`]. [`serve`] answers with a [`WireFormat`], whole or
//! as server-sent events. Every streamed chat goes through here, so a stream
//! ends one way whatever the model; a whole chat whose adapter parses nothing
//! and that sends no stop strings keeps the plain chat path, as on the Python route.

pub mod chat;
mod stop;

use std::convert::Infallible;

use axum::response::sse::{KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::{Stream, StreamExt};
use serde_json::Value;

use crate::adapters::SubmitArgs;
use crate::serving::{AppState, Out, OutStream, Outcome};
use crate::utf8::Utf8Stream;
use stop::StopMatcher;
pub use stop::{check_stops, Stops};

/// A tool call's id and name, on its first [`Delta::Call`].
#[derive(Debug, Clone, PartialEq)]
pub struct CallHead {
    pub id: String,
    pub name: String,
}

/// One piece of a reply, as the output parser writes it.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    /// A tool call: its head on its first piece, then more of its `arguments`.
    Call {
        index: usize,
        head: Option<CallHead>,
        arguments: String,
    },
    /// The space that ends the answer, before a call or at the end of the
    /// reply, which the parser drops: it never goes out ([`passed`] takes it),
    /// but a stop string may end in it.
    Dropped(String),
    /// Space the parser now holds at the end of the answer, which comes again
    /// at the start of the next `Content` or as a `Dropped`. It never goes out
    /// ([`passed`] takes it), but a stop string that ends in it ends the reply
    /// now, not when the next chunk arrives.
    Pending(String),
}

/// Splits a reply's text as it streams: an adapter's `output_parser`.
pub trait OutputParser: Send {
    fn feed(&mut self, text: &str) -> Vec<Delta>;
    /// Whatever it held back, at the end of the reply.
    fn finish(&mut self) -> Vec<Delta>;
    /// The text read so far leaves the reply inside its reasoning.
    fn reasoning(&self) -> bool;
    /// The reply is whole before the model stops (`parallel_tool_calls: false`
    /// after its first call).
    fn done(&self) -> bool;
    /// The reply made tool calls, every one of them whole.
    fn made_calls(&self) -> bool;
    /// The reply ended inside a call, whose arguments are not whole.
    fn cut_call(&self) -> bool;
}

/// A reply's token counts. Text chunks add up `completion` and carry `prompt`
/// (`num_tokens` and `prompt_tokens` on the bridge), so a reply ended at a stop
/// string has both; the `usage` chunk that closes a reply which ran to its end
/// restates them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Usage {
    pub prompt: u64,
    pub completion: u64,
    /// Of `completion`, the tokens of the chunks that began inside the reasoning.
    pub reasoning: u64,
    /// The engine ended the reply at its token budget.
    pub length: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FinishReason {
    /// A stop token or stop string.
    Stop,
    /// The token budget.
    Length,
    /// The reply made calls, all whole.
    ToolCalls,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Finish {
    pub reason: FinishReason,
    pub usage: Usage,
    /// The stop string that ended the reply.
    pub stop_string: Option<String>,
    /// The reply ended inside its last call's arguments, which are not whole,
    /// whatever ended it.
    pub cut_call: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// Before the first delta or finish: the prompt's token count, which
    /// Messages reports up front.
    Start {
        prompt_tokens: u64,
    },
    Delta(Delta),
    /// A chunk of another modality than text (audio, an image), in a batch of its own.
    Media { modality: String, data: Vec<u8> },
    /// The request failed after it was submitted; nothing follows.
    Failure {
        status: u16,
        message: String,
    },
    /// Last: why the reply ended and its usage.
    Finish(Finish),
}

/// Appends to `out` the deltas that may go out; returns the stop string that
/// ended the reply, if one did. Stops match the answer only: reasoning and tool
/// calls go out whole. Held answer text goes out before a delta of another
/// kind, so a stop matches within one stretch of answer. The space a parser
/// drops at the end of the answer ([`Delta::Dropped`]) never goes out, but a
/// stop may end in it, and an included stop then goes out through its end. The
/// same holds for the space a parser holds ([`Delta::Pending`]), which the
/// matcher checks as soon as it arrives.
fn passed(
    deltas: Vec<Delta>,
    matcher: Option<&mut StopMatcher>,
    out: &mut Vec<Event>,
) -> Option<String> {
    let Some(matcher) = matcher else {
        out.extend(
            deltas
                .into_iter()
                .filter(|d| !matches!(d, Delta::Dropped(_) | Delta::Pending(_)))
                .map(Event::Delta),
        );
        return None;
    };
    for delta in deltas {
        let (text, stop) = match delta {
            Delta::Content(content) => matcher.feed(&content),
            Delta::Pending(space) => matcher.space(&space),
            Delta::Dropped(space) => matcher.drop(&space),
            other => {
                let held = matcher.flush();
                if !held.is_empty() {
                    out.push(Event::Delta(Delta::Content(held)));
                }
                out.push(Event::Delta(other));
                continue;
            }
        };
        if !text.is_empty() {
            out.push(Event::Delta(Delta::Content(text)));
        }
        if stop.is_some() {
            return stop;
        }
    }
    None
}

/// The state [`events`] reads a result stream with.
struct Reader {
    stream: Option<OutStream>,
    outcome: Outcome,
    parser: Option<Box<dyn OutputParser>>,
    matcher: Option<StopMatcher>,
    text: Utf8Stream,
    usage: Usage,
    /// A call's head has gone out: a stop string can cut a call the parser read.
    calls_out: bool,
    /// The finish of a reply a stop string or a single call ended, which goes
    /// out in a batch of its own after that chunk's deltas.
    finish_next: Option<Event>,
    started: bool,
}

impl Reader {
    fn deltas(&mut self, piece: &str) -> Vec<Delta> {
        match &mut self.parser {
            Some(p) => p.feed(piece),
            None if piece.is_empty() => Vec::new(),
            None => vec![Delta::Content(piece.to_string())],
        }
    }

    /// [`passed`], noting a call that went out.
    fn pass(&mut self, deltas: Vec<Delta>, out: &mut Vec<Event>) -> Option<String> {
        let from = out.len();
        let stop = passed(deltas, self.matcher.as_mut(), out);
        let head = |e: &Event| matches!(e, Event::Delta(Delta::Call { head: Some(_), .. }));
        self.calls_out |= out[from..].iter().any(head);
        stop
    }

    fn finish(&self, stop_string: Option<String>) -> Event {
        // whole calls win over a stop string on `FinishReason`, matching vLLM's
        // finish reason precedence; Anthropic Messages checks `stop_string` first
        let reason = if self.calls_out && self.parser.as_ref().is_some_and(|p| p.made_calls()) {
            FinishReason::ToolCalls
        } else if stop_string.is_some() || !self.usage.length {
            FinishReason::Stop
        } else {
            FinishReason::Length
        };
        Event::Finish(Finish {
            reason,
            usage: self.usage,
            stop_string,
            cut_call: self.calls_out && self.parser.as_ref().is_some_and(|p| p.cut_call()),
        })
    }

    /// `events`, with [`Event::Start`] ahead of the reply's first.
    fn started(&mut self, mut events: Vec<Event>) -> Vec<Event> {
        if !self.started && !events.is_empty() {
            self.started = true;
            events.insert(
                0,
                Event::Start {
                    prompt_tokens: self.usage.prompt,
                },
            );
        }
        events
    }

    /// The events of the next chunk that makes any; `None` once the reply is told.
    async fn next(&mut self) -> Option<Vec<Event>> {
        if let Some(finish) = self.finish_next.take() {
            return Some(vec![finish]);
        }
        loop {
            let chunk = match self.stream.as_mut()?.next().await {
                Some(Out::Chunk(chunk)) => chunk,
                Some(Out::Error {
                    status, message, ..
                }) => {
                    self.stream = None;
                    return Some(vec![Event::Failure { status, message }]);
                }
                None => {
                    self.stream = None;
                    let tail = self.tail();
                    return Some(self.started(tail));
                }
            };
            match chunk.modality.as_str() {
                "text" => {}
                "usage" => {
                    let count =
                        |key: &str| chunk.metadata.get(key).and_then(Value::as_u64).unwrap_or(0);
                    self.usage.prompt = count("prompt_tokens");
                    self.usage.completion = count("completion_tokens");
                    self.usage.length = chunk.metadata.get("finish_reason").and_then(Value::as_str)
                        == Some("length");
                    continue;
                }
                // its own batch: a client's frame of text tokens stays one write
                _ => {
                    return Some(vec![Event::Media {
                        modality: chunk.modality,
                        data: chunk.data,
                    }])
                }
            }
            self.usage.completion += chunk.num_tokens;
            if let Some(prompt) = chunk.prompt_tokens {
                self.usage.prompt = prompt;
            }
            if self.parser.as_ref().is_some_and(|p| p.reasoning()) {
                self.usage.reasoning += chunk.num_tokens;
            }
            let piece = self.text.feed(&chunk.data);
            if piece.is_empty() {
                continue;
            }
            let deltas = self.deltas(&piece);
            let mut events = Vec::new();
            let stop = self.pass(deltas, &mut events);
            if stop.is_some() || self.parser.as_ref().is_some_and(|p| p.done()) {
                // the client has its whole reply: dropping the stream stops the
                // request in the engine, counted as a success
                self.outcome.served();
                self.stream = None;
                // in a batch of its own, as the Python route sends it however
                // its chunks were batched: only what the end of the reply
                // flushes rides on a chat's finish chunk
                let finish = self.finish(stop);
                if events.is_empty() {
                    return Some(self.started(vec![finish]));
                }
                self.finish_next = Some(finish);
                return Some(self.started(events));
            }
            if !events.is_empty() {
                return Some(self.started(events));
            }
        }
    }

    fn tail(&mut self) -> Vec<Event> {
        let rest = self.text.flush();
        let mut deltas = self.deltas(&rest);
        if let Some(p) = &mut self.parser {
            deltas.extend(p.finish());
        }
        let mut events = Vec::new();
        let stop = self.pass(deltas, &mut events);
        if stop.is_none() {
            if let Some(held) = self
                .matcher
                .as_mut()
                .map(StopMatcher::flush)
                .filter(|h| !h.is_empty())
            {
                events.push(Event::Delta(Delta::Content(held)));
            }
        }
        events.push(self.finish(stop));
        events
    }
}

/// A submitted chat's reply as events, one batch per chunk that makes any. A
/// stop string, or a parser that is `done`, ends the reply: [`Outcome`] marks
/// the request served and the stream drops, which stops it in the engine.
/// Usage counts every token read until then: the stop's own, as vLLM counts
/// them, and the rest of the chunk it ended in.
pub fn events(
    stream: OutStream,
    outcome: Outcome,
    parser: Option<Box<dyn OutputParser>>,
    stops: Stops,
) -> impl Stream<Item = Vec<Event>> + Send {
    let reader = Reader {
        stream: Some(stream),
        outcome,
        parser,
        matcher: (!stops.is_empty()).then(|| StopMatcher::new(stops)),
        text: Utf8Stream::default(),
        usage: Usage::default(),
        calls_out: false,
        finish_next: None,
        started: false,
    };
    futures::stream::unfold(reader, |mut r| async move {
        r.next().await.map(|events| (events, r))
    })
}

/// Every event of a reply, for a whole response; a failure is its `(status, message)`.
pub async fn collect(events: impl Stream<Item = Vec<Event>>) -> Result<Vec<Event>, (u16, String)> {
    let all: Vec<Event> = events.flat_map(futures::stream::iter).collect().await;
    match all.last() {
        Some(Event::Failure { status, message }) => Err((*status, message.clone())),
        _ => Ok(all),
    }
}

/// A stretch of one kind in a whole reply.
#[derive(Debug, Clone, PartialEq)]
pub enum Run {
    Reasoning(String),
    Content(String),
    Call {
        id: String,
        name: String,
        arguments: String,
    },
}

/// A whole reply's deltas as its stretches of reasoning, answer and calls, in order.
pub fn runs(events: &[Event]) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    // a call's index -> its run
    let mut calls: Vec<usize> = Vec::new();
    for event in events {
        let Event::Delta(delta) = event else { continue };
        match delta {
            Delta::Call {
                head: Some(CallHead { id, name }),
                arguments,
                ..
            } => {
                calls.push(out.len());
                out.push(Run::Call {
                    id: id.clone(),
                    name: name.clone(),
                    arguments: arguments.clone(),
                });
            }
            Delta::Call {
                index,
                head: None,
                arguments,
            } => {
                if let Some(Run::Call { arguments: all, .. }) =
                    calls.get(*index).and_then(|&i| out.get_mut(i))
                {
                    all.push_str(arguments);
                }
            }
            Delta::Reasoning(text) => match out.last_mut() {
                Some(Run::Reasoning(prev)) => prev.push_str(text),
                _ => out.push(Run::Reasoning(text.clone())),
            },
            Delta::Content(text) => match out.last_mut() {
                Some(Run::Content(prev)) => prev.push_str(text),
                _ => out.push(Run::Content(text.clone())),
            },
            Delta::Dropped(_) | Delta::Pending(_) => {}
        }
    }
    out
}

/// One server-sent event: its `event:` name, if the API names them, and its data.
#[derive(Debug, Clone, PartialEq)]
pub struct SseEvent {
    pub name: Option<&'static str>,
    pub data: String,
}

impl SseEvent {
    pub fn data(data: impl Into<String>) -> Self {
        Self {
            name: None,
            data: data.into(),
        }
    }

    pub fn named(name: &'static str, data: &Value) -> Self {
        Self {
            name: Some(name),
            data: data.to_string(),
        }
    }
}

/// One API's shape of a reply: its whole body, its stream, and its errors.
pub trait WireFormat: Send + 'static {
    /// The whole reply's JSON.
    type Body: serde::Serialize;
    /// The whole reply.
    fn body(&mut self, events: &[Event]) -> Self::Body;
    /// The stream's events for one batch of reply events. A failure arrives
    /// after the 200, so it travels in-band.
    fn stream(&mut self, batch: &[Event]) -> Vec<SseEvent>;
    /// What follows the last batch.
    fn end(&mut self) -> Vec<SseEvent> {
        Vec::new()
    }
    /// When the stream, if no batch arrives first, sends `ping`: `None`, the
    /// default, waits for the next batch however long it takes.
    fn ping_due(&self) -> Option<tokio::time::Instant> {
        None
    }
    /// What goes out when `ping_due` passes before the next batch.
    fn ping(&mut self) -> Vec<SseEvent> {
        Vec::new()
    }
    /// The error response before the 200, or for a whole reply that failed.
    fn error(status: u16, message: &str) -> Response
    where
        Self: Sized;
}

/// Submits `args` and answers with `format`, streamed or whole. The reply is
/// read as events, so the submission reports its usage.
pub async fn serve<F: WireFormat>(
    st: &AppState,
    mut args: SubmitArgs,
    request_id: &str,
    stream: bool,
    parser: Option<Box<dyn OutputParser>>,
    stops: Stops,
    mut format: F,
) -> Response {
    args.report_usage = true;
    crate::schedule_upload_cleanup(&st.upload_dir, &args);
    let (base, outcome) = crate::serving::ended_result_stream(st, &args, request_id, stream);
    if !stream {
        return match collect(events(base, outcome, parser, stops)).await {
            Ok(all) => Json(format.body(&all)).into_response(),
            Err((status, message)) => F::error(status, &message),
        };
    }
    let base = match crate::open_stream(base).await {
        Ok(base) => base,
        Err((status, message)) => return F::error(status, &message),
    };
    let batches = events(base, outcome, parser, stops);
    let sse = streamed(batches, format).map(|e| {
        let event = axum::response::sse::Event::default().data(e.data);
        Ok::<_, Infallible>(match e.name {
            Some(name) => event.event(name),
            None => event,
        })
    });
    Sse::new(sse)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// The stream's events for `batches`, in `format`, with its pings
/// (`WireFormat::ping_due`).
pub(crate) fn streamed<F: WireFormat>(
    batches: impl Stream<Item = Vec<Event>> + Send,
    format: F,
) -> impl Stream<Item = SseEvent> + Send {
    futures::stream::unfold(
        (Box::pin(batches), Some(format)),
        |(mut batches, format)| async move {
            let mut format = format?;
            let next = match format.ping_due() {
                // a ping drops the wait, not the batch: `next` is cancel-safe
                Some(due) => match tokio::time::timeout_at(due, batches.next()).await {
                    Ok(next) => next,
                    Err(_) => return Some((format.ping(), (batches, Some(format)))),
                },
                None => batches.next().await,
            };
            match next {
                Some(batch) => {
                    let out = format.stream(&batch);
                    Some((out, (batches, Some(format))))
                }
                None => Some((format.end(), (batches, None))),
            }
        },
    )
    .flat_map(futures::stream::iter)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::glm_reply::{ReplyParser, Tools};
    use crate::bridge::ResultChunk;

    fn bytes(data: &[u8], tokens: u64) -> Out {
        Out::Chunk(ResultChunk {
            modality: "text".into(),
            data: data.to_vec(),
            num_tokens: tokens,
            prompt_tokens: Some(11),
            ..Default::default()
        })
    }

    fn text(data: &str, tokens: u64) -> Out {
        bytes(data.as_bytes(), tokens)
    }

    /// `reply`'s bytes in chunks of `size`, a token each: a chunk may end
    /// inside a character.
    fn pieces(reply: &str, size: usize) -> Vec<Out> {
        reply.as_bytes().chunks(size).map(|b| bytes(b, 1)).collect()
    }

    fn glm(tools: Option<Tools>) -> Box<dyn OutputParser> {
        Box::new(ReplyParser::new(false, tools, None, false))
    }

    fn time_tool() -> Tools {
        Tools::from([("get_time".to_string(), serde_json::Map::new())])
    }

    fn usage(completion: u64, finish: &str) -> Out {
        Out::Chunk(ResultChunk {
            modality: "usage".into(),
            metadata: serde_json::json!({"prompt_tokens": 11, "completion_tokens": completion, "finish_reason": finish}),
            ..Default::default()
        })
    }

    fn stops(strings: &[&str], include: bool) -> Stops {
        Stops {
            strings: strings.iter().map(|s| s.to_string()).collect(),
            include,
        }
    }

    fn read(
        items: Vec<Out>,
        parser: Option<Box<dyn OutputParser>>,
        strings: &[&str],
    ) -> (Vec<Event>, bool) {
        read_with(items, parser, stops(strings, false))
    }

    fn read_with(
        items: Vec<Out>,
        parser: Option<Box<dyn OutputParser>>,
        stops: Stops,
    ) -> (Vec<Event>, bool) {
        let outcome = Outcome::default();
        let stream: OutStream = Box::pin(futures::stream::iter(items));
        let all = futures::executor::block_on(
            events(stream, outcome.clone(), parser, stops)
                .flat_map(futures::stream::iter)
                .collect::<Vec<_>>(),
        );
        (all, outcome.is_served())
    }

    fn finish(events: &[Event]) -> &Finish {
        match events.last() {
            Some(Event::Finish(f)) => f,
            other => panic!("no finish: {other:?}"),
        }
    }

    #[test]
    fn a_reply_that_runs_to_its_end_reports_the_usage_chunk_and_counts_its_reasoning() {
        let parser = Box::new(ReplyParser::new(true, None, None, false));
        let chunks = vec![
            text("hm", 1),
            text("m</think>", 1),
            text("Hi", 2),
            usage(4, "length"),
        ];
        let (events, served) = read(chunks, Some(parser), &[]);
        assert_eq!(events[0], Event::Start { prompt_tokens: 11 });
        // the chunk that closes the reasoning began inside it, so it counts
        let want = Usage {
            prompt: 11,
            completion: 4,
            reasoning: 2,
            length: true,
        };
        assert_eq!(
            (finish(&events).reason, finish(&events).usage),
            (FinishReason::Length, want)
        );
        assert!(!served);
    }

    #[test]
    fn a_stop_string_ends_the_reply_as_served_with_the_tokens_read() {
        let parser = Box::new(ReplyParser::new(false, None, None, false));
        let chunks = vec![
            text("abc", 1),
            text("ENDdef", 3),
            text("more", 1),
            usage(5, "length"),
        ];
        let (events, served) = read(chunks, Some(parser), &["END"]);
        let f = finish(&events);
        assert_eq!(
            (
                f.reason,
                f.stop_string.as_deref(),
                f.usage.completion,
                f.usage.prompt
            ),
            (FinishReason::Stop, Some("END"), 4, 11)
        );
        assert_eq!(runs(&events), vec![Run::Content("abc".into())]);
        assert!(served, "a whole reply's request counts as a success");
    }

    #[test]
    fn a_stop_drops_the_stream_before_returning_the_matching_batch() {
        for include in [false, true] {
            let outcome = Outcome::default();
            let (pulled, mut probe) = futures::channel::oneshot::channel();
            let chunks = futures::stream::iter([text("abcE", 1), text("NDdef", 2)]);
            let trailing = futures::stream::once(async move {
                let _ = pulled.send(());
                text("more", 1)
            });
            let stream: OutStream = Box::pin(chunks.chain(trailing));
            let batches = events(stream, outcome.clone(), None, stops(&["END"], include));
            let mut batches = Box::pin(batches);
            futures::executor::block_on(async {
                let mut all = batches.next().await.unwrap();
                assert_eq!(probe.try_recv(), Ok(None));
                assert!(!outcome.is_served());

                all.extend(batches.next().await.unwrap());
                // Only dropping the tail without polling it cancels the channel.
                assert!(
                    probe.try_recv().is_err(),
                    "the unpolled tail must already be dropped"
                );
                assert!(outcome.is_served());
                if include {
                    all.extend(batches.next().await.unwrap());
                }
                assert!(batches.next().await.is_none());
                let want = if include { "abcEND" } else { "abc" };
                assert_eq!(runs(&all), vec![Run::Content(want.into())]);
                let f = finish(&all);
                assert_eq!(
                    (f.reason, f.stop_string.as_deref(), f.usage.completion),
                    (FinishReason::Stop, Some("END"), 3)
                );
            });
        }
    }

    #[test]
    fn an_unmatched_stop_prefix_flushes_when_the_stream_ends() {
        for include in [false, true] {
            for reason in [FinishReason::Stop, FinishReason::Length] {
                let mut chunks = vec![text("abcE", 1), text("N", 1)];
                if reason == FinishReason::Length {
                    chunks.push(usage(2, "length"));
                }
                let (events, served) = read_with(chunks, None, stops(&["END"], include));
                assert_eq!(runs(&events), vec![Run::Content("abcEN".into())]);
                let f = finish(&events);
                assert_eq!((f.reason, f.stop_string.as_deref()), (reason, None));
                assert!(!served);
            }
        }
    }

    #[test]
    fn an_included_stop_string_ends_the_answer_with_it_as_served() {
        for parsed in [true, false] {
            let chunks = vec![
                text("abc", 1),
                text("ENDdef", 3),
                text("more", 1),
                usage(5, "length"),
            ];
            let parser = parsed.then(|| {
                Box::new(ReplyParser::new(false, None, None, false)) as Box<dyn OutputParser>
            });
            let (events, served) = read_with(chunks, parser, stops(&["END"], true));
            let f = finish(&events);
            assert_eq!(
                (f.reason, f.stop_string.as_deref(), f.usage.completion),
                (FinishReason::Stop, Some("END"), 4)
            );
            assert_eq!(runs(&events), vec![Run::Content("abcEND".into())]);
            assert!(served, "a whole reply's request counts as a success");
        }
        // a stop that ends in the space the parser drops before a call goes out
        // through its end, and the call does not
        let tools = Tools::from([("get_time".to_string(), serde_json::Map::new())]);
        let parser = Box::new(ReplyParser::new(false, Some(tools), None, false));
        let chunks = vec![text("Done.\n", 1), text("\n<tool_call>get_time</tool_call>", 2)];
        let (events, served) = read_with(chunks, Some(parser), stops(&["\n\n"], true));
        let f = finish(&events);
        assert_eq!(
            (f.reason, f.stop_string.as_deref()),
            (FinishReason::Stop, Some("\n\n"))
        );
        assert_eq!(runs(&events), vec![Run::Content("Done.\n\n".into())]);
        assert!(served);
    }

    #[test]
    fn a_call_a_stop_string_cut_off_makes_no_tool_calls_finish() {
        let tools = Tools::from([("get_time".to_string(), serde_json::Map::new())]);
        let parser = Box::new(ReplyParser::new(false, Some(tools), None, false));
        let chunks = vec![text("doneEND<tool_call>get_time</tool_call>", 3)];
        let (events, served) = read(chunks, Some(parser), &["END"]);
        let f = finish(&events);
        assert_eq!(
            (f.reason, f.stop_string.as_deref()),
            (FinishReason::Stop, Some("END"))
        );
        assert_eq!(runs(&events), vec![Run::Content("done".into())]);
        assert!(served);
    }

    #[test]
    fn a_stop_in_the_space_the_parser_drops_still_ends_the_reply() {
        // before a call: the space is held, then dropped when the call starts
        let tools = Tools::from([("get_time".to_string(), serde_json::Map::new())]);
        for chunks in [
            vec![text("Done.\n\n<tool_call>get_time</tool_call>", 3)],
            vec![text("Done.\n", 1), text("\n<tool_call>get_time</tool_call>", 2)],
        ] {
            let parser = Box::new(ReplyParser::new(false, Some(tools.clone()), None, false));
            let (events, served) = read(chunks, Some(parser), &["\n\n"]);
            let f = finish(&events);
            assert_eq!(
                (f.reason, f.stop_string.as_deref()),
                (FinishReason::Stop, Some("\n\n"))
            );
            assert_eq!(runs(&events), vec![Run::Content("Done.".into())]);
            assert!(served);
        }
        // at the end of a reply the budget cut: the stop came first
        let parser = Box::new(ReplyParser::new(false, None, None, false));
        let chunks = vec![text("Done.", 1), text("\n\n", 1), usage(2, "length")];
        let f = finish(&read(chunks, Some(parser), &["\n\n"]).0).clone();
        assert_eq!(
            (f.reason, f.stop_string.as_deref()),
            (FinishReason::Stop, Some("\n\n"))
        );
        // and a space no stop ends in still drops
        let parser = Box::new(ReplyParser::new(false, Some(tools), None, false));
        let chunks = vec![text("Done. \n<tool_call>get_time</tool_call>", 3)];
        let (events, _) = read(chunks, Some(parser), &["\n\n"]);
        assert_eq!(runs(&events)[0], Run::Content("Done.".into()));
        assert_eq!(finish(&events).reason, FinishReason::ToolCalls);
    }

    #[test]
    fn a_failure_ends_the_reply_without_a_finish() {
        let failure = Out::Error {
            status: 503,
            message: "busy".into(),
            refused: false,
        };
        let parser = Box::new(ReplyParser::new(false, None, None, false));
        let (events, served) = read(vec![text("x", 1), failure], Some(parser), &[]);
        assert_eq!(
            events.last(),
            Some(&Event::Failure {
                status: 503,
                message: "busy".into()
            })
        );
        assert!(!events.iter().any(|e| matches!(e, Event::Finish(_))) && !served);
    }

    #[test]
    fn an_empty_reply_still_starts_and_finishes() {
        let (events, _) = read(vec![text("", 1), usage(1, "stop")], None, &["END"]);
        let want = Usage {
            prompt: 11,
            completion: 1,
            ..Usage::default()
        };
        assert_eq!(
            events,
            vec![
                Event::Start { prompt_tokens: 11 },
                Event::Finish(Finish {
                    reason: FinishReason::Stop,
                    usage: want,
                    stop_string: None,
                    cut_call: false,
                })
            ]
        );
    }

    /// The chat stream's events for `items` and `stops`: each data line's
    /// delta and finish reason, or the line itself.
    fn chat_stream(items: Vec<Out>, strings: &[&str]) -> Vec<Value> {
        chat_stream_with(items, glm(None), stops(strings, false))
    }

    fn chat_stream_with(
        items: Vec<Out>,
        parser: Box<dyn OutputParser>,
        stops: Stops,
    ) -> Vec<Value> {
        let stream: OutStream = Box::pin(futures::stream::iter(items));
        let batches = futures::executor::block_on(
            events(stream, Outcome::default(), Some(parser), stops).collect::<Vec<_>>(),
        );
        let mut chat = chat::ChatReply::new("chatcmpl-0".into(), "glm52".into(), false);
        let mut out: Vec<SseEvent> = batches.iter().flat_map(|b| chat.stream(b)).collect();
        out.extend(chat.end());
        out.iter()
            .map(|e| match serde_json::from_str::<Value>(&e.data) {
                Ok(v) if v.get("choices").is_some() => serde_json::json!([
                    v["choices"][0]["delta"],
                    v["choices"][0]["finish_reason"]
                ]),
                Ok(v) => v,
                Err(_) => Value::from(e.data.clone()),
            })
            .collect()
    }

    #[test]
    fn a_stop_in_the_chunk_of_its_text_still_finishes_with_an_empty_chunk() {
        // as the Python route sends it however its chunks were drained
        let got = chat_stream(vec![text("OKEND", 2), usage(2, "stop")], &["END"]);
        let want = serde_json::json!([
            [{"role": "assistant", "content": "OK"}, null],
            [{}, "stop"],
            "[DONE]"
        ]);
        assert_eq!(Value::Array(got), want);
    }

    #[test]
    fn a_chat_stream_that_fails_ends_in_done_after_its_error() {
        let failure = Out::Error {
            status: 500,
            message: "engine failed".into(),
            refused: false,
        };
        let got = chat_stream(vec![text("OK", 1), failure], &[]);
        assert_eq!(got.len(), 3);
        assert_eq!(got[1]["error"]["code"], 500);
        assert_eq!(got[2], "[DONE]");
    }

    /// What a client makes of `chat_stream`'s lines: the content, the names
    /// of the calls, and the finish reason.
    fn folded(lines: &[Value]) -> (String, Vec<String>, Option<String>) {
        let (mut content, mut calls, mut reason) = (String::new(), Vec::new(), None);
        for line in lines {
            let Some([delta, end]) = line.as_array().map(Vec::as_slice) else {
                continue;
            };
            content.push_str(delta["content"].as_str().unwrap_or(""));
            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                if let Some(name) = call["function"]["name"].as_str() {
                    calls.push(name.to_string());
                }
            }
            if let Some(end) = end.as_str() {
                reason = Some(end.to_string());
            }
        }
        (content, calls, reason)
    }

    #[test]
    fn a_stop_after_whole_calls_finishes_as_tool_calls_and_keeps_the_calls() {
        let reply = "<tool_call>get_time</tool_call>Done.END more";
        for include in [false, true] {
            let want = if include { "Done.END" } else { "Done." };
            for size in [1, 4, reply.len()] {
                let (events, served) = read_with(
                    pieces(reply, size),
                    Some(glm(Some(time_tool()))),
                    stops(&["END"], include),
                );
                let f = finish(&events);
                assert_eq!(
                    (f.reason, f.stop_string.as_deref(), f.cut_call),
                    (FinishReason::ToolCalls, Some("END"), false),
                    "include={include} in {size}s"
                );
                assert!(served);
                let body = chat::ChatReply::new("chatcmpl-0".into(), "glm52".into(), false)
                    .body(&events);
                let choice = &body["choices"][0];
                assert_eq!(choice["finish_reason"], "tool_calls");
                assert_eq!(choice["message"]["content"], want);
                assert_eq!(
                    choice["message"]["tool_calls"][0]["function"],
                    serde_json::json!({"name": "get_time", "arguments": "{}"})
                );
                let lines = chat_stream_with(
                    pieces(reply, size),
                    glm(Some(time_tool())),
                    stops(&["END"], include),
                );
                assert_eq!(
                    folded(&lines),
                    (
                        want.to_string(),
                        vec!["get_time".to_string()],
                        Some("tool_calls".to_string())
                    ),
                    "include={include} in {size}s"
                );
            }
        }
    }

    #[test]
    fn a_stop_in_the_space_the_parser_holds_ends_the_reply_at_once() {
        for include in [false, true] {
            let want = if include { "Done.\n\n" } else { "Done." };
            let outcome = Outcome::default();
            let (pulled, mut probe) = futures::channel::oneshot::channel();
            let chunks = futures::stream::iter([text("Done.", 1), text("\n", 1), text("\n", 1)]);
            // the stream stays open past the stop: more text, then its usage
            let trailing = futures::stream::once(async move {
                let _ = pulled.send(());
                text("More", 1)
            });
            let stream: OutStream = Box::pin(
                chunks
                    .chain(trailing)
                    .chain(futures::stream::iter([usage(4, "stop")])),
            );
            let all = futures::executor::block_on(
                events(stream, outcome.clone(), Some(glm(None)), stops(&["\n\n"], include))
                    .flat_map(futures::stream::iter)
                    .collect::<Vec<_>>(),
            );
            assert!(
                probe.try_recv().is_err(),
                "the chunks after the stop must never be read"
            );
            assert!(outcome.is_served());
            assert_eq!(runs(&all), vec![Run::Content(want.into())]);
            let f = finish(&all);
            assert_eq!(
                (f.reason, f.stop_string.as_deref(), f.usage.completion),
                (FinishReason::Stop, Some("\n\n"), 3)
            );
            let chunks = vec![text("Done.", 1), text("\n", 1), text("\n", 1), text("More", 1)];
            let lines = chat_stream_with(chunks, glm(None), stops(&["\n\n"], include));
            assert_eq!(
                folded(&lines),
                (want.to_string(), Vec::new(), Some("stop".to_string()))
            );
        }
    }

    #[test]
    fn held_space_no_stop_ends_in_goes_out_once_or_drops_as_before() {
        for include in [false, true] {
            // space the answer goes on after goes out once, with the next text
            let chunks = vec![
                text("Done.", 1),
                text("\n", 1),
                text(" more", 1),
                usage(3, "stop"),
            ];
            let (events, served) = read_with(chunks, Some(glm(None)), stops(&["\n\n"], include));
            assert_eq!(runs(&events), vec![Run::Content("Done.\n more".into())]);
            let f = finish(&events);
            assert_eq!((f.reason, f.stop_string.as_deref()), (FinishReason::Stop, None));
            assert!(!served);
            // space at the end of the reply drops
            let chunks = vec![text("Done.", 1), text(" \n", 1), usage(2, "length")];
            let (events, served) = read_with(chunks, Some(glm(None)), stops(&["\n\n"], include));
            assert_eq!(runs(&events), vec![Run::Content("Done.".into())]);
            let f = finish(&events);
            assert_eq!((f.reason, f.stop_string.as_deref()), (FinishReason::Length, None));
            assert!(!served);
        }
    }

    #[test]
    fn a_stop_split_inside_its_characters_ends_the_reply() {
        let reply = "aé😀b";
        // the stop's last byte is the reply's 7th
        let stop_end = reply.find('b').unwrap();
        for include in [false, true] {
            let want = if include { "aé😀" } else { "a" };
            for size in [1, 2] {
                for parsed in [false, true] {
                    let parser = parsed.then(|| glm(None));
                    let (events, served) =
                        read_with(pieces(reply, size), parser, stops(&["é😀"], include));
                    let f = finish(&events);
                    assert_eq!(
                        (f.reason, f.stop_string.as_deref(), f.usage.completion),
                        (FinishReason::Stop, Some("é😀"), stop_end.div_ceil(size) as u64),
                        "include={include} parsed={parsed} in {size}s"
                    );
                    assert_eq!(runs(&events), vec![Run::Content(want.into())]);
                    assert!(served);
                }
                let lines = chat_stream_with(pieces(reply, size), glm(None), stops(&["é😀"], include));
                assert_eq!(
                    folded(&lines),
                    (want.to_string(), Vec::new(), Some("stop".to_string()))
                );
            }
        }
    }
}
