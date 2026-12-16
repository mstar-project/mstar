//! Shared serving state + the result-chunk source.
//!
//! `result_stream` is the single source both output surfaces draw from (as in
//! mstar's `iter_result_chunks`): the `/v1/*` handlers translate the chunks
//! into SSE / WAV / JSON, `/generate` into NDJSON. Two sources, selected at
//! startup by whether a conductor socket dir was given:
//!  * **real** — submit the flattened request to the Python conductor over the
//!    bridge, stream `ResultChunk`s back;
//!  * **mock** — a self-contained generator (echoes text, emits a short silent
//!    PCM for audio, a 1x1 PNG for image) that proves the HTTP/adapter/media/
//!    streaming layer standalone with no conductor.

use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures::stream::Stream;
use uuid::Uuid;

use crate::adapters::SubmitArgs;
use crate::bridge::{Bridge, ResultChunk, StreamItem};
use crate::refusals::{mark_submitted, Refusals};
use crate::tokenizer::ByteTable;

#[derive(Clone)]
pub struct AppState {
    pub model_name: String,
    /// The model's adapter class in Python's `ADAPTER_REGISTRY`
    /// (`MSTAR_OPENAI_ADAPTER`, set by the launcher); empty when it has none.
    pub python_adapter: String,
    pub upload_dir: PathBuf,
    /// Fetching arbitrary http(s) media is SSRF surface; off by default.
    pub allow_remote: bool,
    /// Output audio sample rate (mstar reads it from the model; the frontend
    /// has no model, so it's configured, default 24 kHz).
    pub sample_rate: u32,
    /// Total per-request budget (mstar's `timeout_seconds`, default 600 s):
    /// exceeded => a terminal error + an abort to the conductor.
    pub request_timeout: Duration,
    /// Largest `n` one `/v1/images/generations` request may ask for
    /// (`MSTAR_MAX_IMAGES_PER_REQUEST`, default 10).
    pub max_images_per_request: i64,
    /// The served model's renderer and tokenizer, when its prompts render here
    /// (`prompt::Facts`): a chat goes to the model as prompt ids, and a
    /// reply the model sends as ids is detokenized here.
    pub prompts: Option<Arc<crate::prompt::Prompts>>,
    /// Present when a conductor socket dir is given (real streaming); absent =
    /// the self-contained mock generator.
    pub bridge: Option<Arc<Bridge>>,
    /// Requests refused before submission; sent with each `/metrics` request.
    pub refusals: Arc<Refusals>,
    /// The names a request's `model` may carry, and the LoRA adapters among them.
    pub served: Arc<crate::served_models::ServedModels>,
}

/// One item of a request's result stream.
pub enum Out {
    Chunk(ResultChunk),
    /// Terminal backend failure (worker exception, bad input, timeout).
    /// `status` is the HTTP status to return (carried in-band from the error
    /// chunk's `metadata.status`; defaults to 500). `refused`: `submit_request`
    /// refused it, so it never had a request id.
    Error { status: u16, message: String, refused: bool },
}

pub type OutStream = Pin<Box<dyn Stream<Item = Out> + Send>>;

/// Aborts the request on drop unless it completed — covers both the client
/// disconnecting mid-stream (axum drops the body stream, dropping this) and
/// the timeout path (mstar's `abort_request` releases engine state).
struct AbortGuard {
    bridge: Arc<Bridge>,
    rid: String,
    sub: u64,
    done: bool,
    outcome: Outcome,
}

impl Drop for AbortGuard {
    fn drop(&mut self) {
        if !self.done {
            let served = self.outcome.0.load(Ordering::Relaxed);
            self.bridge.abort(&self.rid, self.sub, served);
        }
    }
}

/// Set by a handler that ends a reply once the client has all of it (at a stop
/// string): dropping the stream then stops the request as a success, not an abort.
#[derive(Clone, Default)]
pub struct Outcome(Arc<AtomicBool>);

impl Outcome {
    pub fn served(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn is_served(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// The unified result source: bridge to the conductor, or the mock generator.
/// For a model whose prompts render here with a byte-level tokenizer, the
/// model sends its text as ids (modality "token") and they become text HERE
/// ([`detokenize`]), so every handler downstream still sees text chunks.
pub fn result_stream(
    state: &AppState,
    args: &SubmitArgs,
    request_id: &str,
    streaming: bool,
) -> OutStream {
    try_result_stream(state, args, request_id, streaming).unwrap_or_else(|(status, message)| {
        Box::pin(futures::stream::once(async move { Out::Error { status, message, refused: false } }))
    })
}

/// How long `/generate` waits for a submission still in flight under a client's
/// `request_id` to end before refusing a new one (mstar's `DUPLICATE_ID_GRACE_S`).
pub const DUPLICATE_ID_GRACE: Duration = Duration::from_millis(500);

/// [`result_stream`], with a submission the bridge refused (its `request_id`
/// still in flight) returned as `Err((409, detail))` before any stream exists,
/// so a streaming handler can still answer with that status.
pub fn try_result_stream(
    state: &AppState,
    args: &SubmitArgs,
    request_id: &str,
    streaming: bool,
) -> Result<OutStream, (u16, String)> {
    raw_result_stream(state, args, request_id, streaming)
}

/// A reply the model sends as ids (modality "token", each id 4 bytes little
/// endian, any number of them to a chunk) as text chunks: each chunk's ids'
/// bytes ([`ByteTable`]), with its metadata and counts. A chunk may end inside
/// a character, as the bytes the model's own detokenizer writes do; the reply's
/// text joins them (`utf8::Utf8Stream`). One table lookup per id.
fn detokenize(base: OutStream, table: Arc<ByteTable>) -> OutStream {
    use futures::StreamExt;
    Box::pin(base.scan(false, move |ended, item| {
        if *ended {
            return futures::future::ready(None);
        }
        let out = match item {
            Out::Chunk(c) if c.modality == "token" && c.data.len() % 4 != 0 => {
                // the data worker's bug, not the client's: the reply ends here, a 500
                eprintln!("mstar-server: a reply chunk of ids is {} bytes, not 4 an id", c.data.len());
                *ended = true;
                Out::Error {
                    status: 500,
                    message: "internal error: the model's reply came malformed".to_string(),
                    refused: false,
                }
            }
            Out::Chunk(mut c) if c.modality == "token" => {
                let ids = c.data.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                let mut text = Vec::with_capacity(c.data.len());
                table.extend(ids, &mut text);
                c.modality = "text".to_string();
                c.data = text;
                Out::Chunk(c)
            }
            other => other,
        };
        futures::future::ready(Some(out))
    }))
}

fn raw_result_stream(
    state: &AppState,
    args: &SubmitArgs,
    request_id: &str,
    streaming: bool,
) -> Result<OutStream, (u16, String)> {
    let timeout = Some(state.request_timeout);
    submitted_stream(state, args, request_id, streaming, timeout, Outcome::default())
        .map(|(stream, _)| stream)
}

/// [`result_stream`] for a reply its handler may end once it is whole, with
/// the [`Outcome`] it marks before dropping the stream.
pub fn ended_result_stream(
    state: &AppState,
    args: &SubmitArgs,
    request_id: &str,
    streaming: bool,
) -> (OutStream, Outcome) {
    let outcome = Outcome::default();
    let timeout = Some(state.request_timeout);
    let submitted = submitted_stream(state, args, request_id, streaming, timeout, outcome.clone());
    let stream = match submitted {
        Ok((stream, _)) => stream,
        Err((status, message)) => {
            let refused = Out::Error { status, message, refused: false };
            Box::pin(futures::stream::once(async move { refused }))
        }
    };
    (stream, outcome)
}

/// A `/generate/ws` live call's result stream and its submission's `sub`, which
/// its appends name. It keeps no deadline of its own: the API server's stream
/// times out from the call's last input, which an append moves.
pub fn live_result_stream(state: &AppState, args: &SubmitArgs, request_id: &str) -> Result<(OutStream, Option<u64>), (u16, String)> {
    submitted_stream(state, args, request_id, true, None, Outcome::default())
}

fn submitted_stream(
    state: &AppState,
    args: &SubmitArgs,
    request_id: &str,
    streaming: bool,
    timeout: Option<Duration>,
    outcome: Outcome,
) -> Result<(OutStream, Option<u64>), (u16, String)> {
    let mut submission = None;
    // the model sends its text as ids when this server writes them (`detokenize`)
    let table = state.prompts.as_ref().and_then(|prompts| prompts.byte_table().cloned());
    let stream: OutStream = match &state.bridge {
        Some(b) => {
            let (sub, rx) = b
                .submit(args, request_id, streaming, table.is_some())
                .map_err(|message| (409, message))?;
            submission = Some(sub);
            let guard = AbortGuard {
                bridge: b.clone(),
                rid: request_id.to_string(),
                sub,
                done: false,
                outcome,
            };
            // no deadline of its own: ten years on
            let deadline = Instant::now() + timeout.unwrap_or(Duration::from_secs(10 * 365 * 86_400));
            // finished: a terminal item was yielded — end on the next poll.
            let st = (rx, guard, deadline, false);
            Box::pin(futures::stream::unfold(
                st,
                |(mut rx, mut guard, deadline, finished)| async move {
                    if finished {
                        return None;
                    }
                    let left = deadline.saturating_duration_since(Instant::now());
                    match tokio::time::timeout(left, rx.recv()).await {
                        Ok(Some(StreamItem::Chunk(c))) => {
                            Some((Out::Chunk(c), (rx, guard, deadline, false)))
                        }
                        Ok(Some(StreamItem::Error { status, message, refused })) => {
                            guard.done = true; // conductor already cleaned up
                            Some((
                                Out::Error { status, message, refused },
                                (rx, guard, deadline, true),
                            ))
                        }
                        Ok(Some(StreamItem::Done)) => {
                            guard.done = true;
                            drop(guard); // completed: Drop sees done and skips the abort
                            None
                        }
                        Ok(None) => None, // sender dropped; guard aborts
                        Err(_elapsed) => {
                            // Total budget exceeded — mstar raises 500
                            // "Request timed out" and aborts. The guard (still
                            // not done) sends the abort when the state drops.
                            Some((
                                Out::Error {
                                    status: 500,
                                    message: "Request timed out".to_string(),
                                    refused: false,
                                },
                                (rx, guard, deadline, true),
                            ))
                        }
                    }
                },
            ))
        }
        None => Box::pin(futures::stream::iter(
            mock_chunks(args, state.sample_rate).into_iter().map(Out::Chunk),
        )),
    };
    let stream = match table {
        Some(table) => detokenize(stream, table),
        None => stream,
    };
    mark_submitted();
    Ok((stream, submission))
}

/// Gather a non-streaming request's chunks; the first error wins (mstar's
/// `collect_results` raising into the handler). The error carries the HTTP
/// status to return `(status, message)`.
pub async fn collect(stream: OutStream) -> Result<Vec<ResultChunk>, (u16, String)> {
    use futures::StreamExt;
    let mut chunks = Vec::new();
    let mut s = stream;
    while let Some(item) = s.next().await {
        match item {
            Out::Chunk(c) => chunks.push(c),
            Out::Error { status, message, .. } => return Err((status, message)),
        }
    }
    Ok(chunks)
}

/// Mock output: one chunk per requested output modality.
fn mock_chunks(args: &SubmitArgs, sample_rate: u32) -> Vec<ResultChunk> {
    let mut out = Vec::new();
    let prompt = args.text.clone().unwrap_or_default();
    for modality in &args.output_modalities {
        match modality.as_str() {
            "text" => out.push(ResultChunk {
                modality: "text".to_string(),
                data: format!("[mock] {prompt}").into_bytes(),
                metadata: serde_json::Value::Null,
                ..Default::default()
            }),
            "audio" => out.push(ResultChunk {
                modality: "audio".to_string(),
                // 0.1 s of silence as 16-bit PCM at the model rate.
                data: vec![0u8; (sample_rate as usize / 10) * 2],
                metadata: serde_json::Value::Null,
                ..Default::default()
            }),
            "image" => out.push(ResultChunk {
                modality: "image".to_string(),
                data: ONE_PX_PNG.to_vec(),
                metadata: serde_json::Value::Null,
                ..Default::default()
            }),
            _ => {}
        }
    }
    out
}

/// A 1x1 opaque PNG, for the mock image path.
const ONE_PX_PNG: &[u8] = &[
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90, 0x77, 0x53,
    0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00,
    0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45,
    0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
];

/// Unix timestamp (seconds), for OpenAI `created` fields.
pub fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// `<prefix>-<uuid4-hex>`, matching mstar's request-id shape.
pub fn rid(prefix: &str) -> String {
    format!("{}-{}", prefix, Uuid::new_v4().simple())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    fn tokens(ids: &[u32], num_tokens: u64) -> Out {
        Out::Chunk(ResultChunk {
            modality: "token".to_string(),
            data: ids.iter().flat_map(|id| id.to_le_bytes()).collect(),
            metadata: serde_json::json!({"logprobs": [ids.len()]}),
            num_tokens,
            ..Default::default()
        })
    }

    fn table() -> (crate::tokenizer::DynTokenizer, Arc<ByteTable>) {
        let tok = crate::tokenizer::byte_tok();
        let table = tok.byte_table(&[]).expect("byte-level");
        (tok, Arc::new(table))
    }

    /// Each ids chunk is a text chunk of its ids' bytes, a character split
    /// across chunks included, with its metadata and counts; an empty one (a
    /// stop token the model dropped) stays, for its counts.
    #[test]
    fn detokenize_writes_each_chunks_ids_as_their_bytes() {
        let (tok, table) = table();
        let ids = tok.encode("中文 😀", false).unwrap();
        let items = vec![tokens(&ids[..2], 2), tokens(&ids[2..8], 1), tokens(&ids[8..], 3), tokens(&[], 1)];
        let base: OutStream = Box::pin(futures::stream::iter(items));
        let out = futures::executor::block_on(detokenize(base, table).collect::<Vec<_>>());
        let chunks: Vec<ResultChunk> = out
            .into_iter()
            .map(|o| match o {
                Out::Chunk(c) => c,
                Out::Error { message, .. } => panic!("{message}"),
            })
            .collect();
        assert!(chunks.iter().all(|c| c.modality == "text"));
        assert_eq!(chunks.iter().map(|c| c.num_tokens).collect::<Vec<_>>(), [2, 1, 3, 1]);
        assert_eq!(chunks[1].metadata, serde_json::json!({"logprobs": [6]}));
        assert_eq!(chunks[0].data, "中文 😀".as_bytes()[..2]);
        assert!(chunks[3].data.is_empty());
        let joined: Vec<u8> = chunks.into_iter().flat_map(|c| c.data).collect();
        assert_eq!(String::from_utf8(joined).unwrap(), "中文 😀");
    }

    fn seen(table: Arc<ByteTable>, items: Vec<Out>) -> Vec<String> {
        let base: OutStream = Box::pin(futures::stream::iter(items));
        let out = futures::executor::block_on(detokenize(base, table).collect::<Vec<_>>());
        out.into_iter()
            .map(|o| match o {
                Out::Chunk(c) => format!("{}: {}", c.modality, String::from_utf8(c.data).unwrap()),
                Out::Error { status, message, .. } => format!("error {status}: {message}"),
            })
            .collect()
    }

    /// Text, errors and other modalities pass as they are.
    #[test]
    fn detokenize_passes_what_is_not_ids() {
        let text = Out::Chunk(ResultChunk { modality: "text".to_string(), data: b"hi".to_vec(), ..Default::default() });
        let audio = Out::Chunk(ResultChunk { modality: "audio".to_string(), data: b"pcm".to_vec(), ..Default::default() });
        let error = Out::Error { status: 503, message: "boom".to_string(), refused: false };
        assert_eq!(seen(table().1, vec![text, audio, error]), ["text: hi", "audio: pcm", "error 503: boom"]);
    }

    /// A chunk whose bytes are no whole number of ids ends the reply with a
    /// 500: nothing after it reaches the client.
    #[test]
    fn a_malformed_chunk_of_ids_ends_the_reply() {
        // the table is the tokenizer's: byte_tok's ids differ from one call to the next
        let (tok, table) = table();
        let h = tok.encode("h", false).unwrap();
        let bad = Out::Chunk(ResultChunk { modality: "token".to_string(), data: vec![1, 0, 0], ..Default::default() });
        assert_eq!(
            seen(table, vec![tokens(&h, 1), bad, tokens(&h, 1)]),
            ["text: h", "error 500: internal error: the model's reply came malformed"],
        );
    }
}
