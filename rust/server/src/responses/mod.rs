//! OpenAI's `POST /v1/responses`, stateless, for Codex: a port of
//! `serving_responses.py` (#813). The request becomes a chat for the model's
//! adapter ([`request`]), and the reply comes back as a response object or its
//! server-sent events ([`reply`]). What needs state or a server this does not
//! have (`previous_response_id`, `conversation`, `store: true`, built-in and
//! custom tools), constrained decoding (a `strict` schema, structured output),
//! an image or a file in the last user message, and audio are a 400, as are
//! unknown fields. `metadata` comes back in the response object and reaches
//! nothing else; `client_metadata`, `user`, `prompt_cache_key`,
//! `safety_identifier` and `stream_options` are hints and drop.
//!
//! Where the APIs differ:
//! * An image or a file in an earlier user message or a function call's output
//!   reads as a placeholder that says the model can't see it
//!   (`translate::media_text`), so a session goes on after Codex's `view_image`.
//! * Reasoning comes back as a `reasoning` item's `reasoning_text` content,
//!   which Codex reads and sends back. There is no summary, and
//!   `encrypted_content` stays unset: the reasoning is no secret.
//! * `reasoning.effort` asks the template for `low` (`minimal`, `low`), `high`
//!   (`medium`, `high`) or `max` (`xhigh`), or for its lowest level when it has
//!   no such one; `none` turns thinking off.
//! * A reply cut off by `max_output_tokens` is `incomplete`, and so is a call
//!   it cut, its `arguments` as far as they got. A reply the model ended inside
//!   a call's arguments is `incomplete` too, call and response, with no
//!   `incomplete_details`: OpenAI names no reason for it.
//! * `usage.input_tokens_details.cached_tokens` is 0: no prefix-cache hit count
//!   reaches the reply.

mod reply;
mod request;

use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::State;
use axum::response::Response;
use serde_json::Value;

use crate::adapters::OpenAIAdapter;
use crate::client_errors::scrub_paths;
use crate::reply::WireFormat;
use crate::serving::{rid, AppState};
use reply::ResponseReply;

#[allow(clippy::result_large_err)] // the error is the response to send
fn read(
    st: &AppState,
    body: Result<Bytes, BytesRejection>,
) -> Result<(&'static dyn OpenAIAdapter, Value), Response> {
    crate::translate::read::<ResponseReply, _>(body, || crate::resolve(st, crate::Surface::Responses), crate::translate::json)
}

/// A method the route does not take: its 405 in M*'s OpenAI envelope, in
/// FastAPI's words, as the Python route answers it.
pub async fn method_not_allowed() -> Response {
    let mut response = ResponseReply::error(405, "Method Not Allowed");
    let allow = axum::http::HeaderValue::from_static("POST");
    response.headers_mut().insert(axum::http::header::ALLOW, allow);
    response
}

/// `POST /v1/responses`.
pub async fn responses(
    State(st): State<AppState>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let (adapter, body) = match read(&st, body) {
        Ok(read) => read,
        Err(r) => return r,
    };
    // off the async workers, as the adapter builds a chat: at the caps it takes a while
    let (body, chat) = crate::blocking(move || {
        let chat = request::to_chat_request(&body, adapter);
        (body, chat)
    })
    .await;
    let chat = match chat {
        Ok(chat) => chat,
        Err(e) => return ResponseReply::error(400, &scrub_paths(&e)),
    };
    let sub = match crate::chat_submission(&st, adapter, chat).await {
        Ok(sub) => sub,
        Err((status, e)) => return ResponseReply::error(status, &scrub_paths(&e)),
    };
    let stream = sub.req.stream.unwrap_or(false);
    let request_id = rid("resp");
    let format = ResponseReply::new(request_id.clone(), sub.model, &body);
    crate::reply::serve(
        &st,
        sub.args,
        &request_id,
        stream,
        sub.parser,
        sub.stops,
        format,
    )
    .await
}
