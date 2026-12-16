//! The Inkling 2 chat renderer for text-only deployments. The launcher
//! supplies the checkpoint and thread limits in `MSTAR_PROMPT`. Without
//! those facts the model renders its own prompts behind the bridge.
//!
//! [`chat`] converts the adapter's messages to vLLM's native request.
//! [`inkling`] (vLLM `vllm-chat` at 01aeb8a5, Apache-2.0) writes framing
//! tokens by id and encodes client text with the base vocabulary. Spelling
//! a framing token inside a message cannot open or close a turn.

use std::path::PathBuf;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Map, Value};

use crate::tokenizer::{ByteTable, DynTokenizer};

mod chat;
mod error;
mod inkling;
mod request;

pub const FACTS_ENV: &str = "MSTAR_PROMPT";
/// fastokens' fan-out pool size, which it reads from the environment once
/// (`fanout.rs`); the launcher sets it to [`Facts::tokenizer_threads`].
pub const TOKENIZER_THREADS_ENV: &str = "FASTOKENS_BPE_THREADS";

/// `MSTAR_PROMPT`: every field but `reply_drops` is required.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Facts {
    /// The ids the model's text output writes nothing for (the special tokens
    /// it drops), where it writes every other id as its token's byte-mapped
    /// bytes (`mstar.model.utils.byte_level_drops`): then the model sends a
    /// reply's text as ids and the server writes it ([`ByteTable`]). None or
    /// absent: the model sends text.
    #[serde(default)]
    pub reply_drops: Option<Vec<u32>>,
    /// Metrics or request profiles need the byte count of each reply.
    pub account_reply_bytes: bool,
    /// The renderer selected by the model (`"inkling2"`).
    pub renderer: String,
    /// The checkpoint directory: its `tokenizer.json` is the served model's tokenizer.
    pub checkpoint: PathBuf,
    /// Chats rendered at once (`CpuPlan.prompt_render_threads`, or the config's
    /// `prompt_render_threads`).
    pub render_threads: usize,
    /// Threads one long text's encode fans out to, a pool all renders share
    /// (`CpuPlan.prompt_tokenizer_threads`, or the config's `prompt_tokenizer_threads`).
    pub tokenizer_threads: usize,
}

/// The launcher's facts, or `None` when it passed none.
pub fn facts() -> Result<Option<Facts>, String> {
    match std::env::var(FACTS_ENV) {
        Ok(s) => serde_json::from_str(&s)
            .map(Some)
            .map_err(|e| format!("{FACTS_ENV} is not the launcher's prompt facts: {e}")),
        Err(_) => Ok(None),
    }
}

/// A cheap handle to the renderer shared by the prompt threads.
#[derive(Clone)]
pub struct Renderer(Arc<inkling::InklingChatRenderer>);

impl Renderer {
    pub fn new(name: &str, tokenizer: DynTokenizer) -> Result<Self, String> {
        if name != "inkling2" {
            return Err(format!("{FACTS_ENV} names an unsupported renderer {name:?}"));
        }
        inkling::renderer(tokenizer)
            .map(Self)
            .map_err(|e| format!("the {name} renderer could not load: {e}"))
    }

    /// Bad chat fields give a 400. A tokenizer failure is a server error.
    pub fn render(&self, kwargs: &Map<String, Value>) -> Result<Vec<u32>, (u16, String)> {
        let messages = kwargs.get("messages").unwrap_or(&Value::Null);
        let request = chat::inkling2(messages, kwargs).map_err(|e| (400, e))?;
        self.0.render(&request).map_err(|e| {
            (if e.is_client_error() { 400 } else { 500 }, e.to_string())
        })
    }
}

/// Fields consumed by Inkling's prompt. Sampling and other model kwargs
/// continue across the bridge with the rendered ids.
const PROMPT_KWARGS: [&str; 8] = [
    "messages",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "continue_final_message",
    "reasoning_effort",
    "enable_thinking",
    "chat_template_kwargs",
];

/// The deployment's renderer and the threads it renders on, and the table
/// its replies' ids are written with.
pub struct Prompts {
    renderer: Renderer,
    pool: rayon::ThreadPool,
    byte_table: Option<Arc<ByteTable>>,
}

impl Prompts {
    /// The launcher's facts made into a renderer: the checkpoint's tokenizer,
    /// and [`Facts::render_threads`] threads, each of which has encoded once.
    pub fn load(facts: &Facts) -> Result<Self, String> {
        // fastokens reads its pool size once, from the environment, so the launcher sets it
        let want = facts.tokenizer_threads.to_string();
        match std::env::var(TOKENIZER_THREADS_ENV) {
            Ok(set) if set == want => {}
            set => {
                return Err(format!(
                    "{FACTS_ENV} names {want} tokenizer threads, but {TOKENIZER_THREADS_ENV} is {set:?}; \
                     the launcher sets both"
                ))
            }
        }
        let loaded = crate::tokenizer::load(&facts.checkpoint)
            .map_err(|e| format!("{}: {e}", facts.checkpoint.display()))?;
        eprintln!(
            "tokenizer: {} from {} ({} tokens), {want} threads per long encode",
            loaded.backend_name(),
            facts.checkpoint.display(),
            crate::tokenizer::Tokenizer::vocab_size(&*loaded)
        );
        let byte_table = facts
            .reply_drops
            .as_deref()
            .and_then(|drops| loaded.byte_table(drops))
            .map(Arc::new);
        let replies = match (&facts.reply_drops, &byte_table) {
            (_, Some(_)) => "replies come as ids, written as text here",
            (None, None) => "replies come as text (the model's text is not its ids' byte-level bytes)",
            (Some(_), None) => "replies come as text (the tokenizer's decoder is not byte-level alone)",
        };
        let tokenizer: DynTokenizer = loaded;
        let renderer = Renderer::new(&facts.renderer, tokenizer.clone())?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(facts.render_threads.max(1))
            .thread_name(|i| format!("prompt-{i}"))
            .build()
            .map_err(|e| format!("the prompt threads could not start: {e}"))?;
        // a first encode builds fastokens' tables (40-60 ms on the shipped checkpoints): here,
        // not in a client's request
        pool.broadcast(|_| {
            let _ = tokenizer.encode_ordinary("Warm up the prompt threads.");
        });
        eprintln!(
            "prompt: {} renders chats on {} threads; {replies}",
            facts.renderer,
            pool.current_num_threads(),
        );
        Ok(Self {
            renderer,
            pool,
            byte_table,
        })
    }

    /// The table a reply's ids are written with, when the model's text is its
    /// ids' byte-level bytes ([`Facts::reply_drops`]) and the tokenizer's
    /// decoder is byte-level alone: then the model sends its text as ids.
    pub fn byte_table(&self) -> Option<&Arc<ByteTable>> {
        self.byte_table.as_ref()
    }

    /// Render off the HTTP runtime, removing only the fields the prompt consumed.
    pub async fn render(&self, kwargs: &mut Map<String, Value>) -> Result<Vec<u32>, (u16, String)> {
        let read: Map<String, Value> = PROMPT_KWARGS
            .into_iter()
            .filter_map(|key| kwargs.shift_remove(key).map(|v| (key.to_owned(), v)))
            .collect();
        let (tx, rx) = tokio::sync::oneshot::channel();
        let renderer = self.renderer.clone();
        self.pool.spawn(move || {
            let _ = tx.send(renderer.render(&read));
        });
        rx.await
            .map_err(|_| (500, "the prompt renderer stopped".to_string()))?
    }
}
