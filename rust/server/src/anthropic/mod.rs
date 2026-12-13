//! Anthropic's `POST /v1/messages` and `/v1/messages/count_tokens`, for Claude
//! Code: a port of `serving_messages.py` (#813). The request becomes a chat for
//! the model's adapter ([`request`]), and the reply comes back as a message or
//! its server-sent events ([`reply`]). What the model cannot serve is a 400,
//! not dropped: an image or a document in the last user message, server tools,
//! a client tool's `strict` schema, redacted thinking, a final assistant turn
//! (prefill) and unknown fields. `metadata` and a block's `cache_control` are
//! hints and drop.
//!
//! Where the APIs differ:
//! * An image or a document in an earlier turn or a tool result reads as a
//!   placeholder that says the model can't see it (`translate::media_text`), so
//!   a session goes on after Claude Code reads a PNG.
//! * `thinking` absent leaves the model's default, where Anthropic does not
//!   think unless asked. `budget_tokens` is checked as Anthropic checks it but
//!   not enforced. `output_config.effort` picks the template's reasoning level.
//! * `context_management` is served for keeping every thinking block, which the
//!   template is told to do; other edits are a 400.
//! * A reply's `thinking` block carries an empty `signature` (a stream's ends in
//!   a `signature_delta` of one): the reasoning is not signed, and a past turn's
//!   thinking is read whatever its signature. `thinking.display` `omitted` sends
//!   the blocks empty; `summarized` and `updates` send the reasoning whole, as
//!   nothing summarizes it.
//! * A call the reply ended inside, by `max_tokens` or the model, is left out
//!   of the message and the stream, which holds a `tool_use` block until its
//!   call is whole: a client would run what it has of it. While it holds one, a
//!   `ping` goes out each `reply::PING_EVERY` of silence.
//! * Stop sequences match the answer's text, not the thinking or a call's input.
//!   One that ends the reply is its `stop_reason`, after a whole call too.

mod body;
mod reply;
mod request;

use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::adapters::OpenAIAdapter;
use crate::client_errors::scrub_paths;
use crate::serving::{rid, AppState};
use reply::MessageReply;
use request::Route;

/// Anthropic's error `type` for an HTTP status.
fn error_type(status: u16) -> &'static str {
    match status {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        400..=499 => "invalid_request_error",
        _ => "api_error",
    }
}

fn error_body(status: u16, message: &str) -> Value {
    json!({"type": "error", "error": {"type": error_type(status), "message": message}})
}

/// An error in Anthropic's shape.
pub fn error(status: u16, message: &str) -> Response {
    let code = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (code, Json(error_body(status, message))).into_response()
}

/// A method these routes do not take: their 405 in Anthropic's shape, in
/// FastAPI's words, as the Python routes answer it.
pub async fn method_not_allowed() -> Response {
    let mut response = error(405, "Method Not Allowed");
    let allow = axum::http::HeaderValue::from_static("POST");
    response.headers_mut().insert(axum::http::header::ALLOW, allow);
    response
}

#[allow(clippy::result_large_err)] // the error is the response to send
fn read(
    st: &AppState,
    body: Result<Bytes, BytesRejection>,
) -> Result<(&'static dyn OpenAIAdapter, body::Body), Response> {
    let resolve = || crate::resolve_message(st, crate::Surface::Messages).map_err(|message| error(404, &message));
    crate::translate::read::<MessageReply, _>(body, resolve, body::parse)
}

/// `POST /v1/messages`.
pub async fn messages(State(st): State<AppState>, body: Result<Bytes, BytesRejection>) -> Response {
    let (adapter, body) = match read(&st, body) {
        Ok(read) => read,
        Err(r) => return r,
    };
    // off the async workers, as the adapter builds a chat: at the caps it takes a while
    let translated = crate::blocking(move || request::to_chat_request(&body, Route::Messages, adapter)).await;
    let translated = match translated {
        Ok(translated) => translated,
        Err(e) => return error(400, &scrub_paths(&e)),
    };
    let sub = match crate::chat_submission(&st, adapter, translated.chat).await {
        Ok(sub) => sub,
        Err((status, e)) => return error(status, &scrub_paths(&e)),
    };
    let stream = sub.req.stream.unwrap_or(false);
    let request_id = rid("msg");
    let format = MessageReply::new(request_id.clone(), sub.model, translated.omit_thinking);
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

/// The most `count_tokens` calls worked on at once, as many as the Python
/// side's counting threads (`serving_messages.COUNT_THREADS`). Each renders its
/// prompt on the API server and generates nothing, so it runs outside the
/// admission cap; a flood waits here, before its body is read, instead of
/// queueing there.
static COUNTING: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(8);

/// `POST /v1/messages/count_tokens`: `input_tokens` of the prompt the request
/// renders, past the model's serving limit too, counted behind the bridge as
/// the Python route counts it (`serving_messages.prompt_tokens`).
pub async fn count_tokens(State(st): State<AppState>, request: axum::extract::Request) -> Response {
    // the semaphore is never closed, so this always holds a permit
    let _permit = COUNTING.acquire().await;
    let body = axum::extract::FromRequest::from_request(request, &st).await;
    let (adapter, body) = match read(&st, body) {
        Ok(read) => read,
        Err(r) => return r,
    };
    let (dir, remote) = (st.upload_dir.clone(), st.allow_remote);
    // translated and built off the async workers, as a chat is built
    let built = crate::blocking(move || {
        let req = request::to_chat_request(&body, Route::CountTokens, adapter)?.chat;
        let args = adapter.chat_to_request(&req, &dir, remote)?;
        Ok::<_, String>((req.model, args))
    })
    .await;
    let (model, args) = match built {
        Ok(built) => built,
        Err(e) => return error(400, &scrub_paths(&e)),
    };
    crate::schedule_upload_cleanup(&st.upload_dir, &args);
    // the LoRA adapter its model names is checked as generation checks it; the
    // count is the prompt's, whichever adapter would run it
    if let Err(e) = st.served.select(model.as_deref(), &mut args.model_kwargs.clone()) {
        return error(400, &scrub_paths(&e));
    }
    if let Some(prompts) = &st.prompts {
        // the prompt renders here, so it is counted here
        let mut kwargs = args.model_kwargs;
        return match prompts.render(&mut kwargs).await {
            Ok(ids) => Json(json!({"input_tokens": ids.len()})).into_response(),
            Err((status, message)) => error(status, &scrub_paths(&message)),
        };
    }
    let Some(bridge) = &st.bridge else {
        return error(
            503,
            "count_tokens needs the model, and this server has no backend",
        );
    };
    match bridge.count_tokens(&args, st.request_timeout).await {
        Ok(n) => Json(json!({"input_tokens": n})).into_response(),
        Err((status, message)) => error(status, &message),
    }
}
