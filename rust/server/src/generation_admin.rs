//! Optional generation-control HTTP routes. Pause, continue and reload are
//! registered only with an API key and trusted checkpoint roots; the Python
//! bridge validates the canonical path again before sending the existing
//! conductor control message. `/sleep`, `/wake_up` and `/is_sleeping` are
//! registered with the `sleep_mode` knob (`MSTAR_SLEEP_MODE`), in the shapes of
//! ART's vLLM runtime; they answer like the Python frontend's
//! (`mstar/api_server/generation_routes.py`).

use axum::{
    body::Bytes,
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{Map, Value};

use crate::serving::AppState;

const BODY_LIMIT: usize = 4096;
/// The generation states of a sleeping deployment (`GenerationState`).
const SLEEP_STATES: [&str; 3] = ["releasing", "asleep", "restoring"];
const SLEEP_LEVEL_ERROR: &str = "only level 1 is served: the weights stay on the GPU";
const SLEEP_MODE_ERROR: &str = "mode must be 'wait' or 'abort'";

/// Whether the `sleep_mode` knob is on: the Python launcher sets
/// `MSTAR_SLEEP_MODE=1` when the config's `knobs:` block turns it on.
pub fn sleep_enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

pub fn sleep_router() -> Router<AppState> {
    Router::new()
        .route("/sleep", post(sleep))
        .route("/wake_up", post(wake_up))
        .route("/is_sleeping", get(is_sleeping))
}

pub fn enabled(key_enabled: bool, roots: Option<&str>) -> bool {
    key_enabled
        && roots.is_some_and(|value| {
            std::env::split_paths(value).any(|path| !path.as_os_str().is_empty())
        })
}

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/pause_generation", post(pause))
        .route("/update_weights_from_disk", post(update))
        .route("/continue_generation", post(resume))
        .route("/is_paused", get(state))
}

fn body(bytes: &Bytes) -> Result<Map<String, Value>, Response> {
    if bytes.len() > BODY_LIMIT {
        return Err((
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(serde_json::json!({"detail": "generation control body too large"})),
        )
            .into_response());
    }
    if bytes.is_empty() {
        return Ok(Map::new());
    }
    serde_json::from_slice::<Value>(bytes)
        .ok()
        .and_then(|v| v.as_object().cloned())
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"detail": "body must be a JSON object"})),
            )
                .into_response()
        })
}

fn validate_pause(fields: &Map<String, Value>) -> Result<(), Response> {
    match fields.get("mode").and_then(Value::as_str) {
        Some("abort" | "wait") => Ok(()),
        _ => Err((
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"detail": "mode must be 'abort' or 'wait'"})),
        )
            .into_response()),
    }
}

/// The conductor's answer to `op` and its status, or the response for a bridge
/// that isn't ready or failed.
async fn answer(st: &AppState, op: &str, fields: &Map<String, Value>) -> Result<(StatusCode, Value), Response> {
    let Some(bridge) = &st.bridge else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({"detail": "Server not ready"})),
        )
            .into_response());
    };
    let timeout = st.request_timeout + std::time::Duration::from_secs(30);
    match bridge.generation_admin(op, fields, timeout).await {
        Ok(result) => {
            let status = result
                .get("status")
                .and_then(Value::as_u64)
                .and_then(|n| u16::try_from(n).ok())
                .and_then(|n| StatusCode::from_u16(n).ok());
            match status {
                Some(status) => Ok((status, result)),
                None => Err(crate::error(500, "generation admin returned no status", "server_error")),
            }
        }
        Err((status, message)) => {
            let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            Err((status, Json(serde_json::json!({"detail": message}))).into_response())
        }
    }
}

async fn call(st: AppState, op: &str, fields: Map<String, Value>) -> Response {
    if op == "pause_generation" {
        if let Err(error) = validate_pause(&fields) {
            return error;
        }
    }
    match answer(&st, op, &fields).await {
        Ok((status, result)) => (status, Json(result)).into_response(),
        Err(response) => response,
    }
}

fn sleep_error(status: StatusCode, error: &str) -> Response {
    (status, Json(serde_json::json!({"error": error}))).into_response()
}

/// A refused sleep, wake or state call: the conductor's status, error and state.
fn refused(status: StatusCode, result: &Value) -> Response {
    let error = result.get("error_message").cloned().unwrap_or(Value::Null);
    let state = result.get("state").cloned().unwrap_or(Value::Null);
    (status, Json(serde_json::json!({"error": error, "state": state}))).into_response()
}

#[derive(serde::Deserialize)]
pub struct SleepQuery {
    level: Option<String>,
    mode: Option<String>,
}

async fn sleep(State(st): State<AppState>, Query(q): Query<SleepQuery>) -> Response {
    if q.level.as_deref().unwrap_or("1") != "1" {
        return sleep_error(StatusCode::BAD_REQUEST, SLEEP_LEVEL_ERROR);
    }
    let mode = q.mode.unwrap_or_else(|| "abort".to_string());
    if mode != "abort" && mode != "wait" {
        return sleep_error(StatusCode::BAD_REQUEST, SLEEP_MODE_ERROR);
    }
    let mut fields = Map::new();
    fields.insert("mode".into(), Value::String(mode.clone()));
    match answer(&st, "sleep", &fields).await {
        Ok((StatusCode::OK, _)) => {
            Json(serde_json::json!({"status": "sleeping", "level": 1, "mode": mode})).into_response()
        }
        Ok((status, result)) => refused(status, &result),
        Err(response) => response,
    }
}

async fn wake_up(State(st): State<AppState>) -> Response {
    match answer(&st, "wake_up", &Map::new()).await {
        Ok((StatusCode::OK, _)) => Json(serde_json::json!({"status": "awake"})).into_response(),
        Ok((status, result)) => refused(status, &result),
        Err(response) => response,
    }
}

async fn is_sleeping(State(st): State<AppState>) -> Response {
    match answer(&st, "is_sleeping", &Map::new()).await {
        Ok((StatusCode::OK, result)) => {
            let state = result.get("state").and_then(Value::as_str).unwrap_or("");
            Json(serde_json::json!({"is_sleeping": SLEEP_STATES.contains(&state)})).into_response()
        }
        Ok((status, result)) => refused(status, &result),
        Err(response) => response,
    }
}

async fn pause(State(st): State<AppState>, bytes: Bytes) -> Response {
    match body(&bytes) {
        Ok(fields) => call(st, "pause_generation", fields).await,
        Err(error) => error,
    }
}

async fn update(State(st): State<AppState>, bytes: Bytes) -> Response {
    match body(&bytes) {
        Ok(fields) => call(st, "update_weights_from_disk", fields).await,
        Err(error) => error,
    }
}

async fn resume(State(st): State<AppState>, bytes: Bytes) -> Response {
    match body(&bytes) {
        Ok(fields) => call(st, "continue_generation", fields).await,
        Err(error) => error,
    }
}

async fn state(State(st): State<AppState>) -> Response {
    call(st, "is_paused", Map::new()).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_large_and_non_object_bodies() {
        assert!(body(&Bytes::from(vec![b' '; BODY_LIMIT + 1])).is_err());
        assert!(body(&Bytes::from_static(b"[]")).is_err());
        assert!(body(&Bytes::from_static(b"{")).is_err());
        assert_eq!(body(&Bytes::from_static(b"{}")).unwrap(), Map::new());
    }

    #[test]
    fn sleep_routes_follow_the_knob() {
        assert!(sleep_enabled(Some("1")));
        assert!(!sleep_enabled(Some("0")));
        assert!(!sleep_enabled(Some("")));
        assert!(!sleep_enabled(None));
    }

    #[test]
    fn routes_require_both_key_and_checkpoint_roots() {
        assert!(!enabled(false, Some("/weights")));
        assert!(!enabled(true, None));
        assert!(!enabled(true, Some(":")));
        assert!(enabled(true, Some("/weights")));
    }

    #[tokio::test]
    async fn pause_requires_explicit_valid_mode() {
        use http_body_util::BodyExt;

        for raw in [
            "{}",
            r#"{"mode":null}"#,
            r#"{"mode":123}"#,
            r#"{"mode":"invalid"}"#,
            r#"{"mode":""}"#,
        ] {
            let fields: Map<String, Value> = serde_json::from_str(raw).unwrap();
            let err = validate_pause(&fields).expect_err(raw);
            assert_eq!(err.status(), StatusCode::BAD_REQUEST, "{raw}");
            let bytes = err.into_body().collect().await.unwrap().to_bytes();
            let json: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(
                json,
                serde_json::json!({"detail": "mode must be 'abort' or 'wait'"})
            );
        }
        for raw in [r#"{"mode":"abort"}"#, r#"{"mode":"wait"}"#] {
            let fields: Map<String, Value> = serde_json::from_str(raw).unwrap();
            assert!(validate_pause(&fields).is_ok(), "{raw}");
        }
    }
}
