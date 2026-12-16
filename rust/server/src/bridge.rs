//! Bridge from the axum frontend to the Python bridge loop over the
//! Rust ZMQ transport (the `mstar_rust` library crate).
//!
//! Mirrors mstar's `APIServer.submit_request` / result-collection contract:
//! the frontend translates an OpenAI request into a submit (text + media file
//! paths + in/out modalities + model_kwargs, and a chat's ordered parts) and
//! receives a stream of
//! multimodal `ResultChunk`s ({modality, data, metadata}) back — which the
//! serving handlers translate into SSE / WAV / NDJSON. Media preprocessing and
//! the model run in the Python data plane; no Python touches the request/HTTP
//! hot path.
//!
//! Wire format is msgpack (the conductor speaks msgpack), sent as the
//! `ZmqCommunicator`'s opaque byte payload:
//!   frontend -> conductor: SubmitMsg {t:"submit", rid, sub, text, file_paths,
//!       input_modalities, output_modalities, model_kwargs, prompt_parts,
//!       prompt_ids, frontend_detok, streaming, accepts_chunks, report_usage}, `prompt_parts` present for a
//!       chat only, `report_usage` only when set
//!                        | {t:"reply_byte_lengths", rid, sub, data(bin)} once before submissions
//!                        | {t:"abort", rid, sub, outcome?}
//!                        | {t:"ping", rid, sub}
//!                        | {t:"metrics", rid, sub, refusals:{route, status, count}}
//!                        | {t:"check_ref_audio", rid, sub, path, decoder, bare}
//!                        | {t:"voices", rid, sub}
//!                        | {t:"windows", rid, sub, op, plan, ...}
//!                        | {t:"live", rid, sub, op, call, ...}
//!                        | {t:"count_tokens", rid, sub, text, input_modalities,
//!                           output_modalities, model_kwargs, prompt_parts}
//!   conductor -> frontend: {t:"chunk", rid, sub, modality, data(bin), metadata,
//!                           num_tokens, prompt_tokens}
//!                        | {t:"chunks", subs, modalities, payloads(bin), metadatas,
//!                           token_counts, prompt_counts?}
//!                        | {t:"done",  rid, sub}
//!                        | {t:"pong",  rid, sub}
//!                        | {t:"metrics", rid, sub, data(bin), metadata}
//!                        | {t:"checked", rid, sub, error?, status?}
//!                        | {t:"voices", rid, sub, metadata:{voices?}}
//!                        | {t:"windows", rid, sub, metadata:{duration, single, windows} | {error}}
//!                        | {t:"live", rid, sub, metadata:{taking | accepted | rejected | error, status}}
//!                        | {t:"count_tokens", rid, sub, metadata:{input_tokens} | {error:{status, message}}}
//!
//! A `metrics` request carries this frontend's cumulative refusal counts
//! (`refusals.rs`) as three parallel lists, for the API server to export. Its
//! reply carries the API server's rendered Prometheus text in `data` and its
//! `content_type` in `metadata`; `metadata` has no `content_type` when the
//! server runs without `--enable-metrics`.
//!
//! `chunks` is many submissions' non-error chunks as parallel lists, in
//! order: one message per pass of the API server's message thread rather than
//! one per request.
//!
//! A submission with `report_usage` ends with a `chunk` of modality `usage`
//! before its `done`: `metadata` holds `prompt_tokens`, `completion_tokens`
//! and `finish_reason`. Each chunk also carries its own token count and, on a
//! text chunk, the prompt's, for a reply that ends before that `usage` chunk;
//! its abort then says `outcome: "success"`.
//!
//! `sub` names one submission and is never reused; `rid` is the client's id,
//! which a client may reuse as soon as it drops a stream (that stream's `done`
//! can cross the retry), so routes and aborts go by `sub`. A `rid` with a
//! submission still in flight is refused (mstar's 409); a dropped stream's
//! abort is sent before its `rid` is freed, so it reaches the backend before
//! any retry's submit.

use crate::media::RefAudioCheck;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use mstar_rust::communicator::RawZmqCommunicator;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use crate::adapters::{Part, SubmitArgs};
use crate::refusals::Snapshot;

/// One chunk of generated output, matching mstar's `ResultChunk`.
#[derive(Debug, Clone, Default)]
pub struct ResultChunk {
    pub modality: String,
    pub data: Vec<u8>,
    pub metadata: Value,
    /// A text chunk's token count, and on a request's first one the prompt's
    /// (`ResultChunk.num_tokens` and `prompt_tokens`): a reply ended before the
    /// closing `usage` chunk counts its usage from them.
    pub num_tokens: u64,
    pub prompt_tokens: Option<u64>,
}

/// A result chunk, a backend error, or end-of-stream, delivered to a
/// request's serving task.
#[derive(Debug)]
pub enum StreamItem {
    Chunk(ResultChunk),
    /// The backend failed this request (worker exception, bad input);
    /// terminal — the route is removed. `status` is the HTTP status the
    /// frontend should return (from the error chunk's `metadata.status`);
    /// `refused`: `submit_request` refused it, so it never had a request id.
    Error { status: u16, message: String, refused: bool },
    Done,
}

// ---- wire messages ----

#[derive(Serialize)]
struct SubmitMsg<'a> {
    t: &'static str,
    rid: &'a str,
    sub: u64,
    text: Option<&'a str>,
    /// Server-rendered chat prompt. The legacy `tokens` field is refused.
    /// One bin of 4-byte little-endian ids, which Python reads as an array
    /// without decoding each id (at 128k ids, 0.7 ms against 7.9 ms for an
    /// int array made a tensor).
    prompt_ids: Option<serde_bytes::ByteBuf>,
    /// The frontend will detokenize: text emissions come back as raw token
    /// ids (modality "token", 4 bytes LE an id, any number to a chunk)
    /// instead of their bytes.
    frontend_detok: bool,
    /// This frontend takes `chunks` messages; a backend sends them only to a
    /// frontend that says so, so either side can be older than the other.
    accepts_chunks: bool,
    file_paths: &'a BTreeMap<String, Vec<String>>,
    input_modalities: &'a [String],
    output_modalities: &'a [String],
    model_kwargs: &'a serde_json::Map<String, Value>,
    /// `submit_request`'s `prompt_parts`, one map per part; left out when
    /// empty, so every other path's message is unchanged.
    #[serde(skip_serializing_if = "no_parts")]
    prompt_parts: &'a [Part],
    streaming: bool,
    /// `submit_request`'s `report_usage`; left out when false.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    report_usage: bool,
    /// `submit_request`'s `raw_inputs`, `end_input` and `file_streams`, each
    /// left out when unset.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    raw_inputs: &'a BTreeMap<String, Vec<crate::adapters::RawArray>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    end_input: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_streams: Option<&'a Value>,
}

fn no_parts(parts: &&[Part]) -> bool {
    parts.is_empty()
}

/// A single round trip with the bridge, including deployment setup.
#[derive(Default, Serialize)]
struct ProbeMsg<'a> {
    t: &'a str,
    rid: &'a str,
    sub: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    refusals: Option<&'a Snapshot>,
    #[serde(flatten)]
    check: Option<&'a RefAudioCheck>,
    /// A `windows` or `live` request's operation and its arguments.
    #[serde(flatten)]
    windows: Option<&'a serde_json::Map<String, Value>>,
    /// An `end_of_turn` request's or a conversation append's audio, float32 little-endian.
    #[serde(skip_serializing_if = "Option::is_none")]
    audio: Option<&'a serde_bytes::Bytes>,
    /// At startup, a little-endian u32 byte length per token ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<&'a serde_bytes::Bytes>,
}

/// What a probe carries besides its kind.
#[derive(Default, Clone, Copy)]
struct Extras<'a> {
    refusals: Option<&'a Snapshot>,
    check: Option<&'a RefAudioCheck>,
    op: Option<&'a serde_json::Map<String, Value>>,
    audio: Option<&'a [u8]>,
    data: Option<&'a [u8]>,
}

/// Inbound message; `t` selects chunk / err / done. `data` is msgpack binary.
#[derive(Deserialize)]
struct Inbound {
    t: String,
    #[serde(default)]
    sub: Option<u64>,
    #[serde(default)]
    modality: String,
    #[serde(default)]
    data: serde_bytes::ByteBuf,
    #[serde(default)]
    metadata: Value,
    #[serde(default)]
    msg: String, // error message for t == "err"
    // t == "checked": the refusal of a ref_audio clip, if it was refused
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    status: Option<u16>,
    // t == "chunks": one entry per chunk
    #[serde(default)]
    subs: Vec<u64>,
    #[serde(default)]
    modalities: Vec<String>,
    #[serde(default)]
    payloads: Vec<serde_bytes::ByteBuf>,
    #[serde(default)]
    metadatas: Vec<Value>,
    // t == "served": the API server's served LoRA adapters, after a change
    #[serde(default)]
    adapters: Option<Vec<String>>,
    // t == "chunk": a text chunk's token counts; t == "chunks": one entry per
    // chunk, or none from a backend that sends no counts, and no prompt counts
    // on a message whose chunks open no request's text
    #[serde(default)]
    num_tokens: u64,
    #[serde(default)]
    prompt_tokens: Option<u64>,
    #[serde(default)]
    token_counts: Vec<u64>,
    #[serde(default)]
    prompt_counts: Vec<Option<u64>>,
}

struct Route {
    tx: UnboundedSender<StreamItem>,
    /// The client's id; None for a ping.
    rid: Option<String>,
}

/// sub -> the serving task's route (the demux thread routes chunks here),
/// rid -> the sub in flight under it, and the rids a caller is waiting on in
/// [`Bridge::wait_for_request_id`].
#[derive(Default)]
struct Table {
    routes: HashMap<u64, Route>,
    live: HashMap<String, u64>,
    waiting: HashSet<String>,
}

impl Table {
    /// Route submission `sub` under `rid`, unless a submission under `rid` is
    /// still in flight (the 409 detail then).
    fn claim(&mut self, rid: &str, sub: u64, tx: UnboundedSender<StreamItem>) -> Result<(), String> {
        if self.live.contains_key(rid) {
            return Err(request_id_in_use(rid));
        }
        self.live.insert(rid.to_string(), sub);
        self.routes.insert(sub, Route { tx, rid: Some(rid.to_string()) });
        Ok(())
    }

    /// Drop submission `sub`'s route and free its rid.
    fn remove(&mut self, sub: u64) {
        let Some(route) = self.routes.remove(&sub) else {
            return;
        };
        if let Some(rid) = route.rid {
            if self.live.get(&rid) == Some(&sub) {
                self.live.remove(&rid);
            }
        }
    }
}

type Routes = Mutex<Table>;

/// The one caller waiting out a live rid's grace. Dropping it frees the slot,
/// also when the waiting request is cancelled mid-wait.
struct Waiter<'a> {
    routes: &'a Routes,
    rid: String,
}

impl<'a> Waiter<'a> {
    /// None when nothing is in flight under `rid`, or another caller is
    /// already waiting on it.
    fn start(routes: &'a Routes, rid: &str) -> Option<Self> {
        let mut table = routes.lock().expect("routes lock");
        if !table.live.contains_key(rid) || !table.waiting.insert(rid.to_string()) {
            return None;
        }
        Some(Self { routes, rid: rid.to_string() })
    }
}

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        self.routes.lock().expect("routes lock").waiting.remove(&self.rid);
    }
}

/// The 409 detail for a `request_id` that still has a request in flight
/// (mstar's `request_id_in_use`).
pub fn request_id_in_use(request_id: &str) -> String {
    format!(
        "request_id '{request_id}' already has a request in flight; \
         wait for it to finish or abort it first"
    )
}

pub struct Bridge {
    mbox: Arc<RawZmqCommunicator>,
    routes: Arc<Routes>,
    next_sub: AtomicU64,
    /// Where the API server's `served` pushes land (`Bridge::serve_models`).
    served: Arc<std::sync::OnceLock<Arc<crate::served_models::ServedModels>>>,
}

impl Bridge {
    /// Bind the frontend inbox and start the demux thread that fans inbound
    /// conductor messages out to per-request channels.
    pub fn new(socket_dir: &str) -> Result<Self, String> {
        let mbox = Arc::new(
            RawZmqCommunicator::bind("frontend", socket_dir).map_err(|e| e.to_string())?,
        );
        let routes: Arc<Routes> = Arc::new(Mutex::new(Table::default()));

        let mbox_r = mbox.clone();
        let routes_r = routes.clone();
        let served = Arc::new(std::sync::OnceLock::new());
        let served_r = served.clone();
        std::thread::spawn(move || Self::demux_loop(mbox_r, routes_r, served_r));

        Ok(Self { mbox, routes, next_sub: AtomicU64::new(1), served })
    }

    /// The bridge replies only after installing the worker's table.
    pub async fn install_reply_byte_lengths(&self, table: &crate::tokenizer::ByteTable) -> Result<(), String> {
        let lengths = table.byte_lengths();
        let extras = Extras { data: Some(&lengths), ..Extras::default() };
        match self.round_trip("reply_byte_lengths", extras, Duration::from_secs(30)).await {
            Some(StreamItem::Done) => Ok(()),
            Some(StreamItem::Error { message, .. }) => Err(message),
            _ => Err("the backend bridge did not acknowledge the table".into()),
        }
    }

    /// Keep `served` up to date with the API server's served LoRA adapters, which
    /// it pushes after every change: a runtime load or unload, and a conductor's
    /// answer that arrived after its request timed out.
    pub fn serve_models(&self, served: Arc<crate::served_models::ServedModels>) {
        let _ = self.served.set(served);
    }

    fn demux_loop(
        mbox: Arc<RawZmqCommunicator>,
        routes: Arc<Routes>,
        served: Arc<std::sync::OnceLock<Arc<crate::served_models::ServedModels>>>,
    ) {
        loop {
            let Some(payload) = mbox.recv_timeout(Duration::from_millis(500)) else {
                continue;
            };
            let msg = match rmp_serde::from_slice::<Inbound>(&payload) {
                Ok(m) => m,
                Err(e) => {
                    // A frame we can't decode is a bridge-protocol mismatch or a
                    // corrupt message; log it rather than dropping silently
                    // (otherwise a systematic mismatch looks like a hang).
                    eprintln!(
                        "mstar-server bridge: dropping undecodable message ({e}); {} bytes",
                        payload.len()
                    );
                    continue;
                }
            };
            if msg.t == "served" {
                if let (Some(adapters), Some(served)) = (msg.adapters, served.get()) {
                    served.set_adapters(adapters);
                }
                continue;
            }
            deliver(&routes, msg);
        }
    }

    /// Whether a submission under `request_id` is still in flight.
    pub fn in_flight(&self, request_id: &str) -> bool {
        self.routes.lock().expect("routes lock").live.contains_key(request_id)
    }

    /// Give a submission still in flight under `request_id` up to `grace` to
    /// end before [`Bridge::submit`] refuses a new one: a client that drops a
    /// stream and resubmits at once can arrive before the drop is noticed
    /// (mstar's `wait_for_request_id`). One caller per rid waits; another
    /// that arrives meanwhile returns at once and is refused while the rid is
    /// in flight, so N duplicates of a live rid cost one poll loop.
    pub async fn wait_for_request_id(&self, request_id: &str, grace: Duration) {
        let Some(_waiter) = Waiter::start(&self.routes, request_id) else {
            return;
        };
        let deadline = tokio::time::Instant::now() + grace;
        while self.in_flight(request_id) && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Submit a flattened request under `request_id`; returns its `sub` (for
    /// [`Bridge::abort`]) and a receiver that yields `ResultChunk`s until
    /// `Done`, or the 409 detail when a submission under `request_id` is
    /// still in flight. The `request_id` is caller-supplied
    /// (the serving handler mints `chatcmpl-…`/`speech-…`), matching mstar,
    /// whose per-request RNG seed derives from `hash(request_id)`. With
    /// `frontend_detok` the model sends its text as ids, which the caller
    /// writes as text.
    pub fn submit(
        &self,
        args: &SubmitArgs,
        request_id: &str,
        streaming: bool,
        frontend_detok: bool,
    ) -> Result<(u64, UnboundedReceiver<StreamItem>), String> {
        let (tx, rx) = unbounded_channel();
        let sub = self.next_sub.fetch_add(1, Ordering::Relaxed);
        self.routes.lock().expect("routes lock").claim(request_id, sub, tx.clone())?;
        let msg = SubmitMsg {
            t: "submit",
            rid: request_id,
            sub,
            text: args.text.as_deref(),
            prompt_ids: args.prompt_ids.as_deref().map(|ids| {
                serde_bytes::ByteBuf::from(ids.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<u8>>())
            }),
            frontend_detok,
            accepts_chunks: true,
            file_paths: &args.file_paths,
            input_modalities: &args.input_modalities,
            output_modalities: &args.output_modalities,
            model_kwargs: &args.model_kwargs,
            prompt_parts: &args.parts,
            streaming,
            report_usage: args.report_usage,
            raw_inputs: &args.raw_inputs,
            end_input: args.end_input.as_ref(),
            file_streams: args.file_streams.as_ref(),
        };
        let payload = rmp_serde::to_vec_named(&msg).expect("encode submit");
        if self.mbox.send("bridge", &payload).is_err() {
            // Backend bridge unreachable: fail the request now instead of
            // leaving the client hanging until request_timeout with no
            // signal. The receiver is already routed to `tx`.
            let _ = tx.send(StreamItem::Error {
                status: 500,
                message: "backend unreachable (bridge send failed)".to_string(),
                refused: false,
            });
            self.routes.lock().expect("routes lock").remove(sub);
        }
        Ok((sub, rx))
    }

    /// Send `{t}` to the bridge loop and wait for its one reply (routed like
    /// a completed request). None if the send fails or the bridge times out.
    async fn round_trip(&self, t: &str, extras: Extras<'_>, timeout: Duration) -> Option<StreamItem> {
        let rid = format!("{t}-{}", uuid::Uuid::new_v4());
        let (tx, mut rx) = unbounded_channel();
        let sub = self.next_sub.fetch_add(1, Ordering::Relaxed);
        self.routes.lock().expect("routes lock").routes.insert(sub, Route { tx, rid: None });
        let msg = ProbeMsg {
            t,
            rid: &rid,
            sub,
            refusals: extras.refusals,
            check: extras.check,
            windows: extras.op,
            audio: extras.audio.map(serde_bytes::Bytes::new),
            data: extras.data.map(serde_bytes::Bytes::new),
        };
        let sent = rmp_serde::to_vec_named(&msg).is_ok_and(|payload| self.mbox.send("bridge", &payload).is_ok());
        let item = if sent {
            tokio::time::timeout(timeout, rx.recv()).await.ok().flatten()
        } else {
            None
        };
        self.routes.lock().expect("routes lock").remove(sub);
        item
    }

    /// Liveness round-trip for the deep health check: send `{t:"ping"}` and
    /// wait for the backend's pong. False on timeout.
    pub async fn ping(&self, timeout: Duration) -> bool {
        self.round_trip("ping", Extras::default(), timeout).await.is_some()
    }

    /// The API server's `/metrics` reply, asked with this frontend's refusal
    /// counts: the rendered text in `data` and, when metrics are on, its
    /// `content_type` in `metadata`. None on timeout.
    pub async fn metrics(&self, refusals: &Snapshot, timeout: Duration) -> Option<ResultChunk> {
        match self.round_trip("metrics", Extras { refusals: Some(refusals), ..Extras::default() }, timeout).await? {
            StreamItem::Chunk(chunk) => Some(chunk),
            _ => None,
        }
    }

    /// `GET /v1/audio/voices`' body from the model, asked per request as the
    /// Python route asks it (a model's list can change while it serves): `Ok(None)`
    /// when the model publishes no list, `Err` on timeout or a failure there.
    pub async fn voices(&self, timeout: Duration) -> Result<Option<Value>, (u16, String)> {
        match self.round_trip("voices", Extras::default(), timeout).await {
            Some(StreamItem::Chunk(mut chunk)) => Ok(chunk.metadata.get_mut("voices").map(Value::take)),
            Some(StreamItem::Error { status, message, .. }) => Err((status, message)),
            _ => Err((503, "backend bridge unreachable".to_string())),
        }
    }

    /// `/v1/load_lora_adapter` (`op` "load", with `lora_path`) or
    /// `/v1/unload_lora_adapter` ("unload"): the API server's `LoraAdmin` call,
    /// its text or the `(status, message)` the Python route answers with.
    pub async fn lora(&self, op: &str, name: &Value, path: Option<&Value>, timeout: Duration) -> Result<String, (u16, String)> {
        let mut args = serde_json::Map::new();
        args.insert("op".into(), Value::from(op));
        args.insert("lora_name".into(), name.clone());
        if let Some(path) = path {
            args.insert("lora_path".into(), path.clone());
        }
        match self.round_trip("lora", Extras { op: Some(&args), ..Extras::default() }, timeout).await {
            Some(StreamItem::Chunk(chunk)) => match (chunk.metadata.get("text"), chunk.metadata.get("error")) {
                (Some(Value::String(text)), _) => Ok(text.clone()),
                (_, Some(error)) => Err((
                    error.get("status").and_then(Value::as_u64).unwrap_or(500) as u16,
                    error.get("message").and_then(Value::as_str).unwrap_or_default().to_string(),
                )),
                _ => Err((500, "the API server's LoRA admin gave no answer".to_string())),
            },
            Some(StreamItem::Error { status, message, .. }) => Err((status, message)),
            _ => Err((503, "backend bridge unreachable".to_string())),
        }
    }

    /// One operation on a transcription upload's `WindowPlanner` (`op` and its
    /// arguments): the reply's `metadata` carries the planner's `duration`,
    /// `single` and the `windows` it cut, or the `error` it raised. None on
    /// timeout.
    pub async fn windows(&self, op: &Value, timeout: Duration) -> Option<ResultChunk> {
        match self.round_trip("windows", Extras { op: op.as_object(), ..Extras::default() }, timeout).await? {
            StreamItem::Chunk(chunk) => Some(chunk),
            _ => None,
        }
    }

    /// One operation on a live call, the submission `call`: `taking`
    /// (`taking_input`), `append` (`stream_input`) or `reject`
    /// (`reject_input`), with its arguments. The reply's `metadata`, or `None`
    /// on timeout.
    pub async fn live(&self, call: u64, op: &str, args: serde_json::Map<String, Value>, timeout: Duration) -> Option<Value> {
        self.live_op(call, op, args, None, timeout).await
    }

    /// A `/v1/realtime` conversation's append: `samples` for the `ClientAudio`
    /// stream `stream`, at its rate, as `stream_input(samples=...)` takes them.
    pub async fn live_audio(&self, call: u64, stream: &str, samples: &[f32], timeout: Duration) -> Option<Value> {
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut args = serde_json::Map::new();
        args.insert("stream".into(), Value::from(stream));
        self.live_op(call, "append", args, Some(&bytes), timeout).await
    }

    async fn live_op(&self, call: u64, op: &str, mut args: serde_json::Map<String, Value>, audio: Option<&[u8]>, timeout: Duration) -> Option<Value> {
        args.insert("op".into(), Value::from(op));
        args.insert("call".into(), Value::from(call));
        match self.round_trip("live", Extras { op: Some(&args), audio, ..Extras::default() }, timeout).await? {
            StreamItem::Chunk(chunk) => Some(chunk.metadata),
            _ => None,
        }
    }

    /// `semantic_vad`'s end-of-turn probability of a turn's last audio, from the
    /// API server's Smart Turn (`realtime_vad.smart_turn`): the int8 model moves
    /// by tenths when its input features move by 1e-5, so only the reference's
    /// own feature extractor makes the same turns.
    pub async fn end_of_turn(&self, audio: &[f32], timeout: Duration) -> Result<f64, String> {
        let bytes: Vec<u8> = audio.iter().flat_map(|f| f.to_le_bytes()).collect();
        match self.round_trip("end_of_turn", Extras { audio: Some(&bytes), ..Extras::default() }, timeout).await {
            Some(StreamItem::Chunk(c)) => match c.metadata.get("p").and_then(Value::as_f64) {
                Some(p) => Ok(p),
                None => Err(c.metadata.get("error").and_then(Value::as_str).unwrap_or("no probability").to_string()),
            },
            _ => Err("the API server did not answer".to_string()),
        }
    }

    /// A route for a socket's notices (an append the model found late), open
    /// until [`Bridge::close_notices`].
    pub fn notices(&self) -> (u64, UnboundedReceiver<StreamItem>) {
        let (tx, rx) = unbounded_channel();
        let sub = self.next_sub.fetch_add(1, Ordering::Relaxed);
        self.routes.lock().expect("routes lock").routes.insert(sub, Route { tx, rid: None });
        (sub, rx)
    }

    pub fn close_notices(&self, sub: u64) {
        self.routes.lock().expect("routes lock").remove(sub);
    }

    /// Have the planner of `plan` delete the upload and its windows; the upload
    /// alone when the planner never existed. Nothing is awaited.
    pub fn close_windows(&self, plan: &str, path: &str) {
        let msg = serde_json::json!({"t": "windows", "rid": "", "sub": 0, "op": "close", "plan": plan, "path": path});
        if let Ok(payload) = rmp_serde::to_vec_named(&msg) {
            let _ = self.mbox.send("bridge", &payload);
        }
    }

    /// `/v1/messages/count_tokens`: how many tokens the model's own
    /// `process_prompt` renders the submission's prompt to, or the error the
    /// Python route answered (`exception_status_text`).
    pub async fn count_tokens(
        &self,
        args: &SubmitArgs,
        timeout: Duration,
    ) -> Result<u64, (u16, String)> {
        let mut op = serde_json::Map::new();
        op.insert("text".into(), args.text.as_deref().map_or(Value::Null, Value::from));
        op.insert("input_modalities".into(), Value::from(args.input_modalities.clone()));
        op.insert("output_modalities".into(), Value::from(args.output_modalities.clone()));
        op.insert("model_kwargs".into(), Value::Object(args.model_kwargs.clone()));
        let parts = serde_json::to_value(&args.parts).unwrap_or_default();
        op.insert("prompt_parts".into(), parts);
        let extras = Extras { op: Some(&op), ..Extras::default() };
        let chunk = match self.round_trip("count_tokens", extras, timeout).await {
            Some(StreamItem::Chunk(chunk)) => chunk,
            None => return Err((500, "Request timed out".to_string())),
            _ => return Err((503, "backend bridge unreachable".to_string())),
        };
        if let Some(n) = chunk.metadata.get("input_tokens").and_then(Value::as_u64) {
            return Ok(n);
        }
        let Some(error) = chunk.metadata.get("error") else {
            return Err((500, "the server could not count the prompt's tokens".to_string()));
        };
        let status = error.get("status").and_then(Value::as_u64).unwrap_or(500) as u16;
        let message = error.get("message").and_then(Value::as_str).unwrap_or_default();
        Err((status, message.to_string()))
    }

    /// Have the API server check a saved reference clip with the model's
    /// loader (`media_io.check_saved_ref_audio`): `Ok`, or the refusal's
    /// `(status, message)`, as the Python adapter refuses it. A refused clip is
    /// deleted there.
    pub async fn check_ref_audio(&self, check: &RefAudioCheck, timeout: Duration) -> Result<(), (u16, String)> {
        let start = std::time::Instant::now();
        match self.round_trip("check_ref_audio", Extras { check: Some(check), ..Extras::default() }, timeout).await {
            Some(StreamItem::Done) => Ok(()),
            Some(StreamItem::Error { status, message, .. }) => Err((status, message)),
            // the request's budget ran out, as the Python frontend's request would
            None if start.elapsed() >= timeout => Err((500, "Request timed out".to_string())),
            _ => Err((500, "the server could not check ref_audio".to_string())),
        }
    }

    /// Abort submission `sub` of `request_id` (client disconnected or timed
    /// out): tell the backend to release its state (a finished submission is
    /// a no-op there) and drop the local route. `served`: its handler ended a
    /// reply the client has whole (at a stop string), which the backend stops
    /// alike and counts as a success (`abort_submission`'s `outcome`).
    pub fn abort(&self, request_id: &str, sub: u64, served: bool) {
        let mut msg = serde_json::json!({"t": "abort", "rid": request_id, "sub": sub});
        if served {
            msg["outcome"] = serde_json::Value::from("success");
        }
        // Sent before the rid is freed, so a retry's submit (which needs the
        // rid free) goes out after it and the backend never refuses the
        // retry. Not under the routes lock: a send can block, and the demux
        // thread needs that lock to drain the replies that unblock it.
        if let Ok(payload) = rmp_serde::to_vec_named(&msg) {
            let _ = self.mbox.send("bridge", &payload);
        }
        self.routes.lock().expect("routes lock").remove(sub);
    }
}

/// Route one inbound message to its submission's serving task; a terminal one
/// (error, done, pong) also drops the route.
fn deliver(routes: &Routes, msg: Inbound) {
    if msg.t == "chunks" {
        return deliver_batch(routes, msg);
    }
    let (item, done) = match msg.t.as_str() {
        // A failed request is delivered in-band as a terminal chunk with
        // modality "error" (message in `data`, HTTP status in
        // `metadata.status`) that ends cleanly — the backend does NOT
        // raise. Surface it as a terminal Error so non-streaming handlers
        // return the real status instead of a 200 with the error chunk
        // buried in `outputs` (/generate) or silently filtered out
        // (chat/speech/images/videos).
        "chunk" if msg.modality == "error" => {
            let status = msg
                .metadata
                .get("status")
                .and_then(Value::as_u64)
                .unwrap_or(500) as u16;
            let refused = msg.metadata.get("refused").and_then(Value::as_bool).unwrap_or(false);
            let message = String::from_utf8_lossy(&msg.data.into_vec()).into_owned();
            (Some(StreamItem::Error { status, message, refused }), true)
        }
        "chunk" => (
            Some(StreamItem::Chunk(ResultChunk {
                modality: msg.modality,
                data: msg.data.into_vec(),
                metadata: msg.metadata,
                num_tokens: msg.num_tokens,
                prompt_tokens: msg.prompt_tokens,
            })),
            false,
        ),
        // Legacy out-of-band error (the bridge relay caught an exception
        // and sent `t="err"`); no status carried, default to 500.
        "err" => (
            Some(StreamItem::Error { status: 500, message: msg.msg, refused: false }),
            true,
        ),
        "done" => (Some(StreamItem::Done), true),
        // Liveness reply: completes the ping's route like a request.
        "pong" => (Some(StreamItem::Done), true),
        "checked" => match msg.error {
            Some(message) => (Some(StreamItem::Error { status: msg.status.unwrap_or(400), message, refused: false }), true),
            None => (Some(StreamItem::Done), true),
        },
        "metrics" | "voices" | "windows" | "live" | "end_of_turn" | "lora" | "count_tokens" => (
            Some(StreamItem::Chunk(ResultChunk {
                modality: msg.t,
                data: msg.data.into_vec(),
                metadata: msg.metadata,
                ..Default::default()
            })),
            true,
        ),
        _ => (None, false),
    };
    let (Some(item), Some(sub)) = (item, msg.sub) else {
        return;
    };
    let mut table = routes.lock().expect("routes lock");
    if let Some(route) = table.routes.get(&sub) {
        let _ = route.tx.send(item);
    }
    if done {
        table.remove(sub);
    }
}

/// Route a `chunks` message's chunks, each to its submission, under one lock.
/// The backend sends error chunks only as `chunk`, so none here is terminal.
fn deliver_batch(routes: &Routes, msg: Inbound) {
    let n = msg.subs.len();
    if msg.modalities.len() != n || msg.payloads.len() != n || msg.metadatas.len() != n {
        eprintln!("mstar-server bridge: dropping a chunks message with ragged lists");
        return;
    }
    let (counted, prompted) = (msg.token_counts.len() == n, msg.prompt_counts.len() == n);
    let (mut tokens, mut prompts) = (msg.token_counts.into_iter(), msg.prompt_counts.into_iter());
    let table = routes.lock().expect("routes lock");
    let items = msg.subs.into_iter().zip(msg.modalities).zip(msg.payloads).zip(msg.metadatas);
    for (((sub, modality), data), metadata) in items {
        let num_tokens = if counted { tokens.next().unwrap_or(0) } else { 0 };
        let prompt_tokens = if prompted { prompts.next().flatten() } else { None };
        if let Some(route) = table.routes.get(&sub) {
            let chunk = ResultChunk { modality, data: data.into_vec(), metadata, num_tokens, prompt_tokens };
            let _ = route.tx.send(StreamItem::Chunk(chunk));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn encoded(parts: &[Part]) -> Value {
        encoded_with(parts, false)
    }

    fn encoded_with(parts: &[Part], report_usage: bool) -> Value {
        let file_paths = BTreeMap::new();
        let model_kwargs = serde_json::Map::new();
        let raw_inputs = BTreeMap::new();
        let msg = SubmitMsg {
            t: "submit",
            rid: "r",
            sub: 1,
            text: Some("hi"),
            prompt_ids: None,
            frontend_detok: false,
            accepts_chunks: true,
            file_paths: &file_paths,
            input_modalities: &[],
            output_modalities: &[],
            model_kwargs: &model_kwargs,
            prompt_parts: parts,
            streaming: true,
            report_usage,
            raw_inputs: &raw_inputs,
            end_input: None,
            file_streams: None,
        };
        rmp_serde::from_slice(&rmp_serde::to_vec_named(&msg).unwrap()).unwrap()
    }

    #[test]
    fn a_submit_without_raw_inputs_or_streams_leaves_those_keys_out() {
        let sent = encoded(&[]);
        for key in ["raw_inputs", "end_input", "file_streams"] {
            assert!(sent.get(key).is_none(), "{key}");
        }
    }

    #[test]
    fn a_submit_with_no_parts_leaves_the_key_out() {
        assert!(
            encoded(&[]).get("prompt_parts").is_none(),
            "every non-chat submit gained a key the bridge did not have before"
        );
    }

    #[test]
    fn only_a_submit_that_reports_usage_carries_the_key() {
        assert_eq!(encoded_with(&[], true)["report_usage"], json!(true));
        assert!(encoded(&[]).get("report_usage").is_none());
    }

    #[test]
    fn a_chat_submit_carries_each_part_by_name() {
        let parts = [
            Part { modality: "image".into(), text: None, index: 0, role: Some("user".into()) },
            Part { modality: "text".into(), text: Some("what is it".into()), index: 0, role: Some("user".into()) },
        ];
        assert_eq!(
            encoded(&parts)["prompt_parts"],
            json!([
                {"modality": "image", "text": null, "index": 0, "role": "user"},
                {"modality": "text", "text": "what is it", "index": 0, "role": "user"},
            ]),
            "a part did not travel as a map of PromptPart's fields"
        );
    }

    fn inbound(t: &str, sub: u64) -> Inbound {
        let msg = json!({"t": t, "rid": "X", "sub": sub, "modality": "text"});
        rmp_serde::from_slice(&rmp_serde::to_vec_named(&msg).unwrap()).unwrap()
    }

    fn error_chunk(sub: u64) -> Inbound {
        let msg = json!({"t": "chunk", "rid": "X", "sub": sub, "modality": "error",
                         "metadata": {"status": 500}});
        rmp_serde::from_slice(&rmp_serde::to_vec_named(&msg).unwrap()).unwrap()
    }

    #[test]
    fn a_rid_in_flight_is_refused_and_the_running_submission_is_untouched() {
        let routes: Routes = Mutex::new(Table::default());
        let (tx, mut rx) = unbounded_channel();
        routes.lock().unwrap().claim("X", 1, tx).unwrap();

        let (dup_tx, _dup_rx) = unbounded_channel();
        let refused = routes.lock().unwrap().claim("X", 2, dup_tx);

        assert_eq!(refused, Err(request_id_in_use("X")));
        assert!(!routes.lock().unwrap().routes.contains_key(&2));
        deliver(&routes, inbound("chunk", 1));
        assert!(matches!(rx.try_recv(), Ok(StreamItem::Chunk(_))), "the running one lost its route");
        assert_eq!(routes.lock().unwrap().live.get("X"), Some(&1));
    }

    #[test]
    fn a_rid_is_free_once_its_submission_ends_fails_or_is_aborted() {
        let routes: Routes = Mutex::new(Table::default());
        let claim = |sub| routes.lock().unwrap().claim("X", sub, unbounded_channel().0);

        claim(1).unwrap();
        deliver(&routes, inbound("done", 1));
        claim(2).expect("refused after the previous one finished");
        deliver(&routes, error_chunk(2));
        claim(3).expect("refused after the previous one failed");
        routes.lock().unwrap().remove(3); // Bridge::abort
        claim(4).expect("refused after the previous one was aborted");
    }

    #[test]
    fn an_older_submission_s_end_does_not_reach_a_retry_under_its_id() {
        // The client dropped submission 1 of X and retried as submission 2;
        // 1's done arrives after 2's submit.
        let routes: Routes = Mutex::new(Table::default());
        let (old_tx, _old_rx) = unbounded_channel();
        let (new_tx, mut new_rx) = unbounded_channel();
        routes.lock().unwrap().claim("X", 1, old_tx).unwrap();
        routes.lock().unwrap().remove(1); // Bridge::abort
        routes.lock().unwrap().claim("X", 2, new_tx).unwrap();

        deliver(&routes, inbound("done", 1));
        deliver(&routes, inbound("chunk", 2));

        let table = routes.lock().unwrap();
        assert!(table.routes.contains_key(&2), "the retry's route was dropped");
        assert_eq!(table.live.get("X"), Some(&2), "the older end freed the retry's rid");
        assert!(matches!(new_rx.try_recv(), Ok(StreamItem::Chunk(_))));
        assert!(new_rx.try_recv().is_err(), "the retry got the older submission's end");
    }

    fn chunks_msg(subs: Vec<u64>, payloads: Vec<&[u8]>) -> Inbound {
        #[derive(Serialize)]
        struct Chunks {
            t: &'static str,
            subs: Vec<u64>,
            modalities: Vec<String>,
            payloads: Vec<serde_bytes::ByteBuf>,
            metadatas: Vec<Value>,
        }
        let n = payloads.len();
        let msg = Chunks {
            t: "chunks",
            subs,
            modalities: vec!["text".into(); n],
            payloads: payloads.into_iter().map(|p| serde_bytes::ByteBuf::from(p.to_vec())).collect(),
            metadatas: vec![json!({}); n],
        };
        rmp_serde::from_slice(&rmp_serde::to_vec_named(&msg).unwrap()).unwrap()
    }

    #[test]
    fn a_chunks_message_reaches_each_submission_in_order_and_ends_none() {
        let routes: Routes = Mutex::new(Table::default());
        let (tx1, mut rx1) = unbounded_channel();
        let (tx2, mut rx2) = unbounded_channel();
        routes.lock().unwrap().claim("A", 1, tx1).unwrap();
        routes.lock().unwrap().claim("B", 2, tx2).unwrap();

        // 9 is a submission already gone: its chunk is dropped
        deliver(&routes, chunks_msg(vec![1, 2, 9, 1], vec![b"a1", b"b1", b"x", b"a2"]));

        let data = |rx: &mut UnboundedReceiver<StreamItem>| -> Vec<Vec<u8>> {
            std::iter::from_fn(|| match rx.try_recv() {
                Ok(StreamItem::Chunk(c)) => Some(c.data),
                Ok(_) => panic!("a chunks message delivered a terminal item"),
                Err(_) => None,
            })
            .collect()
        };
        assert_eq!(data(&mut rx1), [b"a1".to_vec(), b"a2".to_vec()]);
        assert_eq!(data(&mut rx2), [b"b1".to_vec()]);
        let table = routes.lock().unwrap();
        assert!(table.routes.contains_key(&1) && table.routes.contains_key(&2));
    }

    #[test]
    fn a_chunks_message_without_prompt_counts_keeps_its_token_counts() {
        // only a request's first text chunk carries its prompt's count, so most messages send none
        let routes: Routes = Mutex::new(Table::default());
        let (tx, mut rx) = unbounded_channel();
        routes.lock().unwrap().claim("A", 1, tx).unwrap();
        let mut msg = chunks_msg(vec![1, 1], vec![b"a", b"b"]);
        msg.token_counts = vec![1, 2];
        deliver(&routes, msg);
        let mut opening = chunks_msg(vec![1], vec![b"c"]);
        (opening.token_counts, opening.prompt_counts) = (vec![1], vec![Some(11)]);
        deliver(&routes, opening);
        let counts: Vec<(u64, Option<u64>)> = std::iter::from_fn(|| match rx.try_recv() {
            Ok(StreamItem::Chunk(c)) => Some((c.num_tokens, c.prompt_tokens)),
            _ => None,
        })
        .collect();
        assert_eq!(counts, [(1, None), (2, None), (1, Some(11))]);
    }

    #[test]
    fn a_chunks_message_with_ragged_lists_is_dropped_whole() {
        let routes: Routes = Mutex::new(Table::default());
        let (tx, mut rx) = unbounded_channel();
        routes.lock().unwrap().claim("A", 1, tx).unwrap();
        let mut msg = chunks_msg(vec![1, 1], vec![b"a", b"b"]);
        msg.metadatas.pop();
        deliver(&routes, msg);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn a_metrics_reply_reaches_its_caller_and_ends_the_route() {
        #[derive(Serialize)]
        struct Reply {
            t: &'static str,
            sub: u64,
            #[serde(with = "serde_bytes")]
            data: Vec<u8>,
            metadata: Value,
        }
        let reply = Reply {
            t: "metrics",
            sub: 7,
            data: b"mstar_requests_in_flight{model_name=\"m\"} 2.0\n".to_vec(),
            metadata: json!({"content_type": "text/plain; version=1.0.0; charset=utf-8"}),
        };
        let routes: Routes = Mutex::new(Table::default());
        let (tx, mut rx) = unbounded_channel();
        routes.lock().unwrap().routes.insert(7, Route { tx, rid: None });

        deliver(&routes, rmp_serde::from_slice(&rmp_serde::to_vec_named(&reply).unwrap()).unwrap());

        let Ok(StreamItem::Chunk(chunk)) = rx.try_recv() else {
            panic!("the metrics reply did not reach its caller");
        };
        assert_eq!(chunk.data, reply.data);
        assert_eq!(chunk.metadata, reply.metadata);
        assert!(routes.lock().unwrap().routes.is_empty(), "the reply left its route behind");
    }

    #[test]
    fn only_a_metrics_request_carries_the_refusal_counts() {
        let encode = |msg: &ProbeMsg| -> Value {
            rmp_serde::from_slice(&rmp_serde::to_vec_named(msg).unwrap()).unwrap()
        };
        let snap = Snapshot { route: vec!["/generate".into()], status: vec![401], count: vec![3] };
        assert_eq!(
            encode(&ProbeMsg { t: "metrics", rid: "m", sub: 4, refusals: Some(&snap), ..Default::default() }),
            json!({"t": "metrics", "rid": "m", "sub": 4,
                   "refusals": {"route": ["/generate"], "status": [401], "count": [3]}})
        );
        assert_eq!(
            encode(&ProbeMsg { t: "ping", rid: "p", sub: 5, ..Default::default() }),
            json!({"t": "ping", "rid": "p", "sub": 5})
        );
        let check = RefAudioCheck { path: "/u/a.wav".into(), decoder: "soundfile", bare: true };
        assert_eq!(
            encode(&ProbeMsg { t: "check_ref_audio", rid: "c", sub: 6, check: Some(&check), ..Default::default() }),
            json!({"t": "check_ref_audio", "rid": "c", "sub": 6, "path": "/u/a.wav", "decoder": "soundfile", "bare": true})
        );
    }

    #[test]
    fn one_caller_at_a_time_waits_out_a_live_rid_s_grace() {
        let routes: Routes = Mutex::new(Table::default());
        assert!(Waiter::start(&routes, "X").is_none(), "waited on a rid with nothing in flight");
        routes.lock().unwrap().claim("X", 1, unbounded_channel().0).unwrap();

        let first = Waiter::start(&routes, "X").expect("the first caller did not wait");
        assert!(Waiter::start(&routes, "X").is_none(), "a second caller waited too");
        drop(first);
        assert!(Waiter::start(&routes, "X").is_some(), "the slot stayed taken after the wait");
    }
}
