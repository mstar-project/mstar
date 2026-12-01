//! A server ART started (`mstar/integrations/art`): `GET /art/capabilities`, and
//! chats that return their log-probs unless they say otherwise, as ART's own
//! runtime does. Both follow `MSTAR_ART_RUNTIME`, which ART's launch wrapper sets;
//! the Python frontend does the same (`mstar/integrations/art/__init__.py`).

use std::sync::OnceLock;

use axum::{response::IntoResponse, routing::get, Json, Router};

use crate::serving::AppState;

/// Whether the launch wrapper set `MSTAR_ART_RUNTIME=1` for this server.
pub fn art_runtime() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MSTAR_ART_RUNTIME").as_deref() == Ok("1"))
}

/// An OpenAI-compatible server with none of the optional features of ART's own
/// runtime; ART's one-GPU path refuses a 404 here. `CAPABILITIES` in Python.
pub fn capabilities() -> serde_json::Value {
    serde_json::json!({"runtime": "openai_compatible", "protocol_version": 0})
}

pub fn router() -> Router<AppState> {
    Router::new().route("/art/capabilities", get(|| async { Json(capabilities()).into_response() }))
}
