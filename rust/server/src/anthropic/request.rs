//! A Messages request as the chat request it asks the model's adapter for
//! (`serving_messages.to_chat_request`).

use serde_json::{json, Map, Value};

use super::body::{self, Body};
use crate::adapters::{chat_caps, py_type_name, py_value_repr, truthy, OpenAIAdapter};
use crate::protocol::ChatCompletionRequest;
use crate::reply::check_stops;
use crate::translate::{self, Effort};

type Inputs = std::collections::HashMap<(usize, usize), Option<String>>;

const FIELDS: &[&str] = &[
    "model",
    "messages",
    "system",
    "max_tokens",
    "stop_sequences",
    "stream",
    "temperature",
    "top_p",
    "top_k",
    "tools",
    "tool_choice",
    "thinking",
    "metadata",
    "context_management",
    "output_config",
    "prefix_cache",
];
const COUNT_FIELDS: &[&str] = &[
    "model",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "thinking",
    "context_management",
    "output_config",
];
/// Which route's body is read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Route {
    Messages,
    /// `count_tokens`, whose body has no `max_tokens` and generates nothing.
    CountTokens,
}

/// A Messages request translated onto chat; its `stop_sequences` are the chat's `stop`.
pub struct Translated {
    pub chat: ChatCompletionRequest,
    /// `thinking.display: "omitted"`: the reply's thinking blocks go out empty.
    pub omit_thinking: bool,
}

/// The chat request a Messages body asks `adapter` for.
pub fn to_chat_request(
    read: &Body,
    route: Route,
    adapter: &dyn OpenAIAdapter,
) -> Result<Translated, String> {
    let Value::Object(body) = &read.json else {
        return Err("the request body must be a JSON object".to_string());
    };
    translate::refuse_unknown(
        body,
        if route == Route::CountTokens {
            COUNT_FIELDS
        } else {
            FIELDS
        },
    )?;
    check_counts(body)?;
    let get = |key: &str| body.get(key).filter(|v| !v.is_null());
    let mut messages = system(body.get("system"))?;
    messages.extend(turns(body.get("messages"), &read.inputs)?);
    // the model names a LoRA adapter as on chat completions; with none served any name runs the model
    let mut chat = Map::new();
    chat.insert(
        "model".into(),
        body.get("model").cloned().unwrap_or(Value::Null),
    );
    chat.insert("messages".into(), Value::Array(messages));
    if route == Route::Messages {
        let max_tokens = body.get("max_tokens").unwrap_or(&Value::Null);
        // as_i64 is None for a float, as Python refuses 5.0
        if !max_tokens.as_i64().is_some_and(|n| n >= 1) {
            return Err(format!(
                "max_tokens is required, a positive integer; got {}",
                py_value_repr(max_tokens)
            ));
        }
        chat.insert("max_tokens".into(), max_tokens.clone());
        translate::refuse_bool_numbers(body, &["temperature", "top_p", "top_k"])?;
        for key in ["temperature", "top_p", "top_k"] {
            if let Some(v) = get(key) {
                chat.insert(key.into(), v.clone());
            }
        }
        translate::prefix_cache(body, &mut chat)?;
        chat.insert(
            "stream".into(),
            get("stream")
                .filter(|s| truthy(s))
                .cloned()
                .unwrap_or(Value::Bool(false)),
        );
    }
    if let Some(t) = body.get("tools").filter(|t| truthy(t)) {
        chat.insert("tools".into(), tools(t)?);
    }
    if let Some(choice) = get("tool_choice") {
        chat.extend(tool_choice(choice)?);
    }
    if let Some(thinking) = thinking(get("thinking"), body.get("max_tokens"))? {
        chat.insert("enable_thinking".into(), Value::Bool(thinking));
    }
    if keeps_all_thinking(get("context_management"))? {
        chat.insert("clear_thinking".into(), Value::Bool(false));
    }
    chat.extend(output_config(get("output_config"), adapter)?);
    // the chat's stop, capped as the adapter caps it (`stop_strings`), with this field's name
    match body.get("stop_sequences").filter(|s| truthy(s)) {
        None => {}
        Some(Value::Array(items))
            if items
                .iter()
                .all(|s| s.as_str().is_some_and(|s| !s.is_empty())) =>
        {
            let stops: Vec<String> = items.iter().filter_map(Value::as_str).map(str::to_string).collect();
            check_stops(&stops, "stop_sequences")?;
            chat.insert("stop".into(), Value::Array(items.clone()));
        }
        Some(other) => {
            return Err(format!(
                "stop_sequences must be a list of non-empty strings; got {}",
                py_value_repr(other)
            ))
        }
    }
    let chat = serde_json::from_value(Value::Object(chat)).map_err(|e| e.to_string())?;
    let omit_thinking = get("thinking").is_some_and(|t| {
        t.get("type") != Some(&Value::from("disabled")) && t.get("display") == Some(&Value::from("omitted"))
    });
    Ok(Translated {
        chat,
        omit_thinking,
    })
}

/// Refuses a request past the chat's caps (`chat_caps`) before it is translated:
/// messages, tools, and content blocks in all, the blocks of tool results
/// included. A tool reference, which the template expands into a tool's
/// definition, is one of those blocks, so the cap holds them too.
fn check_counts(body: &Map<String, Value>) -> Result<(), String> {
    let ([max_messages, max_tools, max_blocks], why) = chat_caps();
    let empty = Vec::new();
    let messages = body.get("messages").and_then(Value::as_array).unwrap_or(&empty);
    if messages.len() > max_messages {
        return Err(format!(
            "messages takes at most {max_messages} messages{why}; got {}",
            messages.len()
        ));
    }
    if let Some(n) = translate::listed(body, "tools").filter(|&n| n > max_tools) {
        return Err(format!("tools takes at most {max_tools} tools{why}; got {n}"));
    }
    let mut blocks = 0;
    let contents = std::iter::once(body.get("system")).chain(messages.iter().map(|m| m.get("content")));
    for content in contents.filter_map(|c| c.and_then(Value::as_array)) {
        blocks += content.len();
        for block in content {
            if block.get("type") != Some(&Value::from("tool_result")) {
                continue;
            }
            if let Some(inner) = block.get("content").and_then(Value::as_array) {
                blocks += inner.len();
            }
        }
    }
    if blocks > max_blocks {
        return Err(format!(
            "a request takes at most {max_blocks} content blocks in all{why}; got {blocks}"
        ));
    }
    Ok(())
}

/// `kind`'s name for a block, as a refusal quotes it: its `type`, or Python's
/// name for what the block is when it has none.
fn block_kind(block: &Value) -> String {
    match block.get("type").filter(|k| truthy(k)) {
        Some(kind) => py_value_repr(kind),
        None => crate::media::py_repr(py_type_name(block)),
    }
}

fn reads_text(kind: Option<&Value>) -> &'static str {
    match kind.and_then(Value::as_str) {
        Some("image" | "document") => " (the model reads text)",
        _ => "",
    }
}

/// The text of a string or a list of text blocks, a block a line; with
/// `media`, an image or a document block reads as its placeholder
/// (`translate::media_text`).
fn text(blocks: &Value, place: &str, media: bool) -> Result<String, String> {
    let items = match blocks {
        Value::String(s) => return Ok(s.clone()),
        Value::Array(items) => items,
        _ => {
            return Err(format!(
                "{place} must be a string or a list of content blocks"
            ))
        }
    };
    let mut texts = Vec::new();
    for block in items {
        let kind = block.get("type");
        match (kind.and_then(Value::as_str), block.get("text")) {
            (Some(k @ ("image" | "document")), _) if media => texts.push(translate::media_text(k, false)?),
            (Some("text"), Some(Value::String(t))) => texts.push(t.clone()),
            _ => {
                return Err(format!(
                    "{place} takes text blocks only; got a {} block{}",
                    block_kind(block),
                    reads_text(kind)
                ))
            }
        }
    }
    Ok(texts.join("\n"))
}

fn system(system: Option<&Value>) -> Result<Vec<Value>, String> {
    let Some(system) = system.filter(|s| !s.is_null()) else {
        return Ok(Vec::new());
    };
    let text = text(system, "system", false)?;
    Ok(if text.is_empty() {
        Vec::new()
    } else {
        vec![json!({"role": "system", "content": text})]
    })
}

fn turns(messages: Option<&Value>, inputs: &Inputs) -> Result<Vec<Value>, String> {
    let Some(Value::Array(messages)) = messages.filter(|m| truthy(m)) else {
        return Err("messages must be a non-empty list".to_string());
    };
    let mut out = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        let role = m.get("role").unwrap_or(&Value::Null);
        let content = m.get("content").unwrap_or(&Value::Null);
        match role.as_str() {
            Some("system") => {
                out.extend(system(Some(content))?);
                continue;
            }
            Some("user" | "assistant") => {}
            _ => {
                return Err(format!(
                    "a message's role must be user, assistant or system, not {}",
                    py_value_repr(role)
                ))
            }
        }
        let blocks = match content {
            Value::String(s) => vec![json!({"type": "text", "text": s})],
            Value::Array(items) => items.clone(),
            _ => {
                return Err(format!(
                    "a message's content must be a string or a list of blocks; got {}",
                    py_value_repr(content)
                ))
            }
        };
        if role == "user" {
            out.extend(user(&blocks, i == messages.len() - 1)?);
        } else {
            out.push(assistant(&blocks, |j| inputs.get(&(i, j)))?);
        }
    }
    if messages.last().and_then(|m| m.get("role")) == Some(&Value::from("assistant")) {
        return Err(
            "a final assistant message (prefill) is not supported; end with a user turn"
                .to_string(),
        );
    }
    Ok(out)
}

/// A user turn: each tool result is a tool turn, text between them a user
/// turn, and an image or a document reads as `translate::media_text` does, the
/// last message's a 400.
fn user(blocks: &[Value], last: bool) -> Result<Vec<Value>, String> {
    let mut out = Vec::new();
    let mut texts: Vec<String> = Vec::new();
    for block in blocks {
        let kind = block.get("type");
        match kind.and_then(Value::as_str) {
            Some("text") => texts.push(text(&Value::Array(vec![block.clone()]), "a user message", false)?),
            Some(k @ ("image" | "document")) => texts.push(translate::media_text(k, last)?),
            Some("tool_result") => {
                if !texts.is_empty() {
                    out.push(json!({"role": "user", "content": texts.join("\n")}));
                    texts.clear();
                }
                let Some(id) = block.get("tool_use_id").and_then(Value::as_str) else {
                    return Err("a tool_result block needs its tool_use_id".to_string());
                };
                for content in tool_result(block)? {
                    out.push(json!({"role": "tool", "tool_call_id": id, "content": content}));
                }
            }
            _ => {
                let kind_repr = py_value_repr(kind.unwrap_or(&Value::Null));
                return Err(format!(
                    "a user message takes text, image, document and tool_result blocks; got {kind_repr}"
                ));
            }
        }
    }
    if !texts.is_empty() {
        out.push(json!({"role": "user", "content": texts.join("\n")}));
    }
    Ok(out)
}

/// A tool result's contents for the template, a tool turn each: its text (an
/// image or a document in it read as `translate::media_text` does, in any
/// message), and the tool references a tool search answers with, by name,
/// which the template expands into the tools' definitions. A result that mixes
/// the two is a turn per run of each, in order, so its references still
/// expand.
fn tool_result(block: &Value) -> Result<Vec<Value>, String> {
    let content = block
        .get("content")
        .filter(|c| truthy(c))
        .cloned()
        .unwrap_or(Value::from(""));
    let Value::Array(items) = &content else {
        return Ok(vec![result_text(block, &content)?]);
    };
    let is_ref = |b: &Value| b.get("type") == Some(&Value::from("tool_reference"));
    for r in items.iter().filter(|b| is_ref(b)) {
        if !r.get("tool_name").is_some_and(Value::is_string) {
            return Err(format!(
                "a tool_reference block needs its tool_name; got {}",
                py_value_repr(r)
            ));
        }
    }
    let mut out = Vec::new();
    for run in items.chunk_by(|a, b| is_ref(a) == is_ref(b)) {
        if is_ref(&run[0]) {
            let refs = run
                .iter()
                .map(|r| json!({"type": "tool_reference", "name": r["tool_name"]}));
            out.push(Value::Array(refs.collect()));
        } else {
            out.push(result_text(block, &Value::Array(run.to_vec()))?);
        }
    }
    Ok(out)
}

fn result_text(block: &Value, content: &Value) -> Result<Value, String> {
    let result = text(content, "a tool_result's content", true)?;
    // the template has no flag for it
    Ok(Value::from(if block.get("is_error").is_some_and(truthy) {
        format!("Error: {result}")
    } else {
        result
    }))
}

/// What is left of an input that is no JSON both frontends read, once the body
/// read as JSON (`serving_messages._NOT_TEXT`).
const NOT_TEXT: &str = "a tool_use block's input holds a lone surrogate, which is not text";

/// An assistant turn; `input(j)` is block `j`'s input as the body read it
/// (`body::Body::inputs`).
fn assistant<'a>(blocks: &[Value], input: impl Fn(usize) -> Option<&'a Option<String>>) -> Result<Value, String> {
    let (mut texts, mut thinking, mut calls) = (Vec::new(), Vec::new(), Vec::new());
    for (j, block) in blocks.iter().enumerate() {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => texts.push(text(
                &Value::Array(vec![block.clone()]),
                "an assistant message",
                false,
            )?),
            Some("thinking") => match block.get("thinking") {
                Some(Value::String(t)) => thinking.push(t.clone()),
                _ => return Err("a thinking block needs its thinking text".to_string()),
            },
            Some("tool_use") => {
                let (Some(id), Some(name)) = (
                    block.get("id").and_then(Value::as_str),
                    block.get("name").and_then(Value::as_str),
                ) else {
                    return Err("a tool_use block needs its id and name".to_string());
                };
                let value = block.get("input").unwrap_or(&Value::Null);
                // as text, which the renderer reads (`multimodal.glm_messages`), as Python's json writes the
                // input back, as the Python route passes it on: a number past 64 bits or a value past serde's
                // 128 levels we sent in a reply comes back whole (`body::canonical`)
                let arguments = match (value.is_object(), input(j)) {
                    (true, Some(Some(text))) => text.clone(),
                    (true, Some(None)) => return Err(NOT_TEXT.to_string()),
                    (true, None) => body::canonical(&value.to_string())?.ok_or(NOT_TEXT)?,
                    (false, _) => {
                        return Err(format!(
                            "a tool_use block's input must be an object; got {}",
                            py_value_repr(value)
                        ))
                    }
                };
                calls.push(json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}));
            }
            _ => {
                let kind = py_value_repr(block.get("type").unwrap_or(&Value::Null));
                return Err(format!(
                    "an assistant message takes text, thinking and tool_use blocks; got {kind}"
                ));
            }
        }
    }
    let joined = texts.join("\n");
    let mut message = json!({"role": "assistant", "content": if joined.is_empty() { Value::Null } else { Value::from(joined) }});
    if !thinking.is_empty() {
        message["reasoning_content"] = Value::from(thinking.join("\n"));
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    Ok(message)
}

fn tools(tools: &Value) -> Result<Value, String> {
    let Value::Array(tools) = tools else {
        return Err("tools must be a list".to_string());
    };
    let mut out = Vec::new();
    for tool in tools {
        let custom = tool
            .as_object()
            .is_some_and(|t| t.get("type").is_none_or(|k| k == "custom"));
        if !custom {
            let kind = if tool.is_object() {
                tool.get("type").unwrap_or(&Value::Null)
            } else {
                tool
            };
            return Err(format!(
                "tools take client tools with an input_schema; {} is a server tool",
                py_value_repr(kind)
            ));
        }
        let (Some(name), Some(schema)) = (
            tool.get("name").filter(|n| n.is_string()),
            tool.get("input_schema").filter(|s| s.is_object()),
        ) else {
            return Err(format!(
                "a tool needs a name and an input_schema object; got {}",
                py_value_repr(tool)
            ));
        };
        if tool.get("strict").is_some_and(truthy) {
            return Err(format!(
                "tool {}: strict schemas need constrained decoding; send strict: false",
                crate::media::py_repr(name.as_str().unwrap_or_default())
            ));
        }
        // the chat tool a chat client sends: its keys in the client's order, which the template renders it in
        let mut function = Map::new();
        for (key, value) in tool.as_object().into_iter().flatten() {
            match key.as_str() {
                "name" => {
                    function.insert("name".into(), name.clone());
                }
                "description" if truthy(value) => {
                    function.insert("description".into(), value.clone());
                }
                "input_schema" => {
                    function.insert("parameters".into(), schema.clone());
                }
                // listed once a tool_reference loads it
                "defer_loading" if truthy(value) => {
                    function.insert("defer_loading".into(), Value::Bool(true));
                }
                _ => {}
            }
        }
        out.push(json!({"type": "function", "function": function}));
    }
    Ok(Value::Array(out))
}

fn tool_choice(choice: &Value) -> Result<Map<String, Value>, String> {
    let kind = choice.get("type").and_then(Value::as_str);
    let chat = match kind {
        Some("auto") => Value::from("auto"),
        Some("any") => Value::from("required"),
        Some("none") => Value::from("none"),
        Some("tool") => match choice.get("name") {
            Some(Value::String(name)) => json!({"type": "function", "function": {"name": name}}),
            _ => return Err("tool_choice of type tool needs a name".to_string()),
        },
        _ => {
            return Err(format!(
                "tool_choice takes type auto, any, tool or none; got {}",
                py_value_repr(choice)
            ))
        }
    };
    let mut out = Map::new();
    out.insert("tool_choice".into(), chat);
    if choice.get("disable_parallel_tool_use").is_some_and(truthy) {
        out.insert("parallel_tool_calls".into(), Value::Bool(false));
    }
    Ok(out)
}

/// `context_management`: whether it asks to keep every thinking block. Other
/// edits would take content out of the prompt, which is not served.
fn keeps_all_thinking(config: Option<&Value>) -> Result<bool, String> {
    let Some(config) = config else {
        return Ok(false);
    };
    let edits = match config {
        Value::Object(c) if c.len() == 1 => c.get("edits").and_then(Value::as_array),
        _ => None,
    };
    let Some(edits) = edits else {
        return Err(format!(
            "context_management takes a list of edits; got {}",
            py_value_repr(config)
        ));
    };
    for edit in edits {
        let served = edit.as_object().is_some_and(|e| {
            e.len() == 2
                && e.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|k| k.starts_with("clear_thinking_"))
                && e.get("keep") == Some(&Value::from("all"))
        });
        if !served {
            return Err(format!(
                "context_management edit {} is not served; only clear_thinking with keep 'all' is",
                py_value_repr(edit)
            ));
        }
    }
    Ok(!edits.is_empty())
}

fn output_config(
    config: Option<&Value>,
    adapter: &dyn OpenAIAdapter,
) -> Result<Map<String, Value>, String> {
    let Some(config) = config else {
        return Ok(Map::new());
    };
    let Value::Object(c) = config else {
        return Err(format!(
            "output_config must be an object; got {}",
            py_value_repr(config)
        ));
    };
    if c.contains_key("format") {
        return Err("output_config.format (structured output) needs constrained decoding, which is not served".to_string());
    }
    if c.keys().any(|k| k != "effort") {
        let mut keys: Vec<Value> = c.keys().map(|k| Value::from(k.as_str())).collect();
        keys.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
        return Err(format!(
            "output_config takes effort only; got {}",
            py_value_repr(&Value::Array(keys))
        ));
    }
    let Some(effort) = c.get("effort").filter(|e| !e.is_null()) else {
        return Ok(Map::new());
    };
    let effort_level = match effort.as_str() {
        Some("low") => Effort::Low,
        Some("medium") => Effort::Medium,
        Some("high") => Effort::High,
        Some("xhigh" | "max") => Effort::Top,
        _ => {
            return Err(format!(
                "output_config.effort takes low, medium, high, xhigh or max; got {}",
                py_value_repr(effort)
            ))
        }
    };
    translate::template_level(
        effort_level,
        adapter,
        &format!("output_config.effort={}", py_value_repr(effort)),
    )
}

fn thinking(thinking: Option<&Value>, max_tokens: Option<&Value>) -> Result<Option<bool>, String> {
    let Some(thinking) = thinking else {
        return Ok(None);
    };
    let kind = thinking.get("type").and_then(Value::as_str);
    match kind {
        Some("disabled") => return Ok(Some(false)),
        Some("adaptive" | "enabled") => {}
        _ => {
            return Err(format!(
                "thinking takes type enabled, adaptive or disabled; got {}",
                py_value_repr(thinking)
            ))
        }
    }
    let display = thinking.get("display").unwrap_or(&Value::Null);
    let shown = display.is_null()
        || ["summarized", "omitted", "updates"]
            .iter()
            .any(|d| display == *d);
    if !shown {
        return Err(format!(
            "thinking.display takes summarized, omitted or updates; got {}",
            py_value_repr(display)
        ));
    }
    if kind == Some("adaptive") {
        return Ok(Some(true));
    }
    let budget = thinking.get("budget_tokens").unwrap_or(&Value::Null);
    let Some(n) = budget.as_i64().filter(|&n| n >= 1024) else {
        return Err(format!(
            "thinking.budget_tokens must be an integer of at least 1024; got {}",
            py_value_repr(budget)
        ));
    };
    if let Some(max) = max_tokens.and_then(Value::as_i64) {
        if n >= max {
            return Err(format!(
                "thinking.budget_tokens ({n}) must be less than max_tokens ({max})"
            ));
        }
    }
    // a target, not a bound: the model's reasoning is bounded by max_tokens only
    Ok(Some(true))
}
