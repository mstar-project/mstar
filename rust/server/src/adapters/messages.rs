//! Chat messages as a prompt (`flatten_messages`), and the chat translations
//! several adapters share: the tool-call refusal, the standard sampling fields, a
//! text-only model's refusals.

use super::*;

/// Flatten OpenAI chat `messages` into (text, file_paths, input_modalities, parts).
///
/// `parts` is the ordered sequence as written; the other three derive from
/// it: text newline-joined, attachments persisted under `upload_dir` and
/// grouped by modality, `input_modalities` the per-part modality sequence.
/// So an attachment's position and a repeated modality both survive. Each
/// text part carries its message's role, so a reply stays its own turn. The rules
/// are `flatten_messages` in `api_server/openai/adapters.py`, line for line.
pub fn flatten_messages(
    messages: &[crate::protocol::ChatMessage],
    upload_dir: &Path,
    allow_remote: bool,
) -> Result<(Option<String>, BTreeMap<String, Vec<String>>, Vec<String>, Vec<Part>), String> {
    let mut parts: Vec<Part> = Vec::new();
    // A refused chat is never submitted, so a refusal below drops `saved`
    // unkept, which deletes the attachments saved before it.
    let mut saved = crate::SavedUploads::new(upload_dir);

    for msg in messages {
        let role = match msg.role.as_str() {
            "developer" => "system", // OpenAI's newer name for system
            role @ ("system" | "user" | "assistant") => role,
            other => {
                return Err(format!(
                    "a message's role must be system, developer, user or assistant, not '{other}'"
                ))
            }
        };
        let content = match &msg.content {
            None => continue,
            Some(Content::Text(s)) => {
                if !s.is_empty() {
                    add_text(&mut parts, s, role);
                }
                continue;
            }
            Some(Content::Parts(content)) => content,
        };
        for part in content {
            let obj = match part.as_object() {
                Some(o) => o,
                None => return Err("a content part must be an object".to_string()),
            };
            let ptype = obj.get("type").and_then(Value::as_str).unwrap_or("");
            match ptype {
                // an assistant's refusal, sent back as OpenAI returned it, is read as its text
                "text" | "refusal" if ptype == "text" || role == "assistant" => {
                    if let Some(val) = obj.get(ptype) {
                        if !val.is_null() {
                            let t = val
                                .as_str()
                                .ok_or_else(|| format!("a {ptype} part needs a string"))?;
                            if !t.is_empty() {
                                add_text(&mut parts, t, role);
                            }
                        }
                    }
                }
                "image_url" | "video_url" | "audio_url" => {
                    let url = media_string(obj, ptype, "url", "a URL string")?;
                    let fallback = ptype.trim_end_matches("_url");
                    let (m, p) = media::resolve_media_ref(url, upload_dir, allow_remote)?;
                    let m = if m == "unknown" { fallback.to_string() } else { m };
                    add_file(&mut parts, &mut saved.paths, m, p);
                }
                "input_audio" => {
                    // OpenAI-native audio input: base64 + format.
                    let data = media_string(obj, ptype, "data", "a base64 data string")?;
                    let fmt = match obj[ptype].get("format") {
                        None | Some(Value::Null) => "wav",
                        Some(Value::String(fmt)) => fmt,
                        Some(_) => return Err("input_audio's format must be a string".to_string()),
                    };
                    let (m, p) = media::save_base64(data, fmt, "audio", upload_dir)?;
                    add_file(&mut parts, &mut saved.paths, m, p);
                }
                // dropped, the model would answer as if nothing was sent
                _ => {
                    return Err(
                        "a content part's type must be text, image_url, video_url, audio_url or input_audio"
                            .to_string(),
                    )
                }
            }
        }
    }

    let texts: Vec<&str> = parts.iter().filter_map(|p| p.text.as_deref()).collect();
    let text = if texts.is_empty() { None } else { Some(texts.join("\n")) };
    let input_modalities = parts.iter().map(|p| p.modality.clone()).collect();
    Ok((text, saved.keep(), input_modalities, parts))
}

/// `req` as [`flatten_messages`] checks it for a model whose prompt reads the messages
/// itself: a tool turn, which it refuses, as user text, and without the parts
/// `prompt_reads` (role, part) says only that prompt reads (`_checked_messages` in
/// `api_server/openai/adapters.py`).
pub(super) fn checked_request(
    req: &ChatCompletionRequest,
    prompt_reads: fn(&str, &Value) -> bool,
) -> ChatCompletionRequest {
    let mut checked = req.clone();
    for m in &mut checked.messages {
        if let Some(Content::Parts(parts)) = &mut m.content {
            parts.retain(|p| !prompt_reads(&m.role, p));
        }
        if m.role == "tool" {
            m.role = "user".to_string();
        }
    }
    checked
}

pub(super) fn add_file(
    parts: &mut Vec<Part>,
    file_paths: &mut BTreeMap<String, Vec<String>>,
    modality: String,
    path: String,
) {
    // shortcut: always a user turn, so the model can't tell an image it made from one it was
    // sent, and a reply that is only an image leaves no assistant turn; a feature like
    // multi-turn editing would give the turn break between two attachments a text slot
    let paths = file_paths.entry(modality.clone()).or_default();
    parts.push(Part {
        modality,
        text: None,
        index: paths.len(),
        role: Some("user".to_string()),
    });
    paths.push(path);
}

pub(super) fn add_text(parts: &mut Vec<Part>, text: &str, role: &str) {
    // Adjacent text parts were newline-joined before ordering was kept; merge
    // them here, across messages of one role too (the layout has no slot for
    // the boundary between them), so only text an attachment or a role change
    // separates gets its own part.
    if let Some(last) = parts.last_mut() {
        if last.modality == "text" && last.role.as_deref() == Some(role) {
            let merged = last.text.get_or_insert_with(String::new);
            merged.push('\n');
            merged.push_str(text);
            return;
        }
    }
    parts.push(Part {
        modality: "text".to_string(),
        text: Some(text.to_string()),
        index: 0,
        role: Some(role.to_string()),
    });
}

/// `part[ptype][field]`. A part without one is refused: dropped, the model would
/// answer as if nothing was sent.
fn media_string<'a>(
    part: &'a Map<String, Value>,
    ptype: &str,
    field: &str,
    needs: &str,
) -> Result<&'a str, String> {
    part.get(ptype)
        .and_then(|media| media.get(field))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| format!("{ptype} needs {needs}"))
}

/// `max_completion_tokens`, else `max_tokens`, as Python reads them: an
/// explicit 0 is kept, so validation refuses it.
pub(super) fn chat_max_tokens(req: &ChatCompletionRequest) -> Option<i64> {
    req.max_completion_tokens.or(req.max_tokens)
}

/// Text out of a chat's messages, with the standard sampling fields
/// (`BagelAdapter` / `Qwen3_5Adapter.chat_to_request`).
pub(super) fn text_chat(
    req: &ChatCompletionRequest,
    upload_dir: &Path,
    allow_remote: bool,
) -> Result<SubmitArgs, String> {
    let (text, file_paths, in_mods, parts) = flatten_messages(&req.messages, upload_dir, allow_remote)?;
    let mut mk: Map<String, Value> = req.extra.clone().into_iter().collect();
    apply_sampling(
        &mut mk,
        Sampling {
            temperature: req.temperature.clone(),
            top_p: req.top_p.clone(),
            seed: req.seed,
            max_tokens: chat_max_tokens(req),
            temperature_key: "temperature",
            top_p_key: "top_p",
            max_tokens_key: Some("max_output_tokens"),
        },
    );
    Ok(SubmitArgs {
        tokens: None,
        report_usage: false,
        text,
        file_paths,
        input_modalities: in_mods,
        output_modalities: vec!["text".to_string()],
        model_kwargs: mk,
        parts,
        ..SubmitArgs::default()
    })
}

/// A chat whose `chat_template_kwargs` keys are read as flat ones, as
/// `_flatten_template_kwargs` reads them (Qwen3.5, Cosmos3-Edge): how vLLM-style
/// clients send template variables. A flat key wins; a request field nested
/// there was refused. Read before the attachments are saved, since a malformed
/// value refuses the request.
pub(super) fn template_kwargs_chat(req: &ChatCompletionRequest, upload_dir: &Path, allow_remote: bool) -> Result<SubmitArgs, String> {
    let mut req = req.clone();
    let template_kwargs = template_kwargs_object(req.extra.remove("chat_template_kwargs"))?;
    let mut args = text_chat(&req, upload_dir, allow_remote)?;
    flatten_template_kwargs(&mut args.model_kwargs, template_kwargs);
    Ok(args)
}

/// A request's `chat_template_kwargs`: an object, or nothing where it is unset or falsy.
pub(super) fn template_kwargs_object(value: Option<Value>) -> Result<Map<String, Value>, String> {
    match value {
        Some(Value::Object(m)) => Ok(m),
        Some(v) if truthy(&v) => Err("chat_template_kwargs must be an object".to_string()),
        _ => Ok(Map::new()),
    }
}

/// `_flatten_template_kwargs`: each `chat_template_kwargs` key onto a flat one in `mk`, which
/// wins. Every chat that reads them goes through here, so all read them by one rule.
pub(super) fn flatten_template_kwargs(mk: &mut Map<String, Value>, template_kwargs: Map<String, Value>) {
    for (key, value) in template_kwargs {
        set_default(mk, &key, value);
    }
}

/// `TextChatAdapter.chat_to_request`: text-only LLMs, which refuse what they
/// cannot serve rather than dropping it. Remote media is never fetched.
pub(super) fn text_only_chat(req: &ChatCompletionRequest, upload_dir: &Path) -> Result<SubmitArgs, String> {
    llm_chat(req, upload_dir, false)
}

/// Chat with sampling controls and optional uploaded still images. The launcher decides which
/// modalities the model serves. The template keeps the original message and attachment order.
pub(super) fn llm_chat(
    req: &ChatCompletionRequest,
    upload_dir: &Path,
    images: bool,
) -> Result<SubmitArgs, String> {
    let (text, file_paths, in_mods, parts) = flatten_messages(&req.messages, upload_dir, false)?;
    let mut saved = crate::SavedUploads::new(upload_dir);
    saved.paths = file_paths;
    let other: std::collections::BTreeSet<&str> = in_mods.iter().map(String::as_str)
        .filter(|m| *m != "text" && !(images && *m == "image")).collect();
    if !other.is_empty() {
        let listed: Vec<String> = other.iter().map(|m| crate::media::py_repr(m)).collect();
        let takes = if images { "text and images" } else { "text only" };
        return Err(format!("this model takes {takes}; the messages carry [{}]", listed.join(", ")));
    }
    if text.as_deref().is_none_or(str::is_empty) && saved.paths.is_empty() {
        return Err("messages carry no text content".to_string());
    }
    for (name, value) in [("max_tokens", req.max_tokens), ("max_completion_tokens", req.max_completion_tokens)] {
        if let Some(v) = value.filter(|v| *v < 1) {
            return Err(format!("{name} must be at least 1, got {v}"));
        }
    }
    // n and the unserved fields were refused, or dropped, and stop checked, by refuse_unserved_chat
    let mut mk: Map<String, Value> = req.extra.clone().into_iter().collect();
    apply_sampling(
        &mut mk,
        Sampling {
            temperature: req.temperature.clone(),
            top_p: req.top_p.clone(),
            seed: req.seed,
            max_tokens: chat_max_tokens(req),
            temperature_key: "temperature",
            top_p_key: "top_p",
            max_tokens_key: Some("max_output_tokens"),
        },
    );
    Ok(SubmitArgs {
        tokens: None,
        report_usage: false,
        text,
        file_paths: saved.keep(),
        input_modalities: in_mods,
        output_modalities: vec!["text".to_string()],
        model_kwargs: mk,
        parts,
        ..SubmitArgs::default()
    })
}

/// Fields no chat adapter serves, refused when on (`best_of` and
/// `response_format` have their own off values).
const UNSERVED_CHAT_FIELDS: [&str; 6] =
    ["logprobs", "top_logprobs", "logit_bias", "presence_penalty", "frequency_penalty", "stop_token_ids"];

/// OpenAI request bookkeeping that changes no reply, dropped from a chat's
/// passthrough: `CHAT_ENVELOPE_KEYS` in `api_server/openai/adapters.py`.
const CHAT_ENVELOPE_FIELDS: [&str; 6] =
    ["stream_options", "parallel_tool_calls", "user", "store", "metadata", "service_tier"];

/// The tool fields, and the deprecated names of the first two.
const TOOL_FIELDS: [&str; 4] = ["tools", "tool_choice", "functions", "function_call"];

/// [`ChatCompletionRequest`]'s declared fields.
pub(super) const DECLARED_CHAT_FIELDS: [&str; 14] = [
    "messages", "model", "temperature", "top_p", "max_tokens", "max_completion_tokens", "n", "stop",
    "include_stop_str_in_output", "seed", "stream", "stream_options", "modalities", "audio",
];

/// `stop`, as OpenAI takes it: a string or up to 4 (`_chat_stop_strings` in
/// `api_server/openai/adapters.py`). The chat route matches them on the decoded
/// answer and ends the request at the first; their length is capped, as every
/// token is matched against each.
pub(super) fn chat_stop_strings(req: &ChatCompletionRequest) -> Result<Vec<String>, String> {
    let stops: Vec<String> = match &req.stop {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .map(|s| s.as_str().map(str::to_string))
            .collect::<Option<_>>()
            .ok_or("stop must be a string or a list of strings")?,
        Some(_) => return Err("stop must be a string or a list of strings".to_string()),
    };
    crate::reply::check_stops(&stops, "stop")?;
    Ok(stops)
}

/// Whether a chat's top level carries `field` for the server to read, or set
/// (`reply_prefix`, from tool_choice), itself: the declared fields and the ones the
/// chat refusal and the adapters read, a generation knob (`top_k`,
/// `talker_temperature`), or the LoRA adapter to run under. None is a template
/// variable. `_is_request_field` in `api_server/openai/adapters.py`.
pub(super) fn is_request_field(field: &str) -> bool {
    DECLARED_CHAT_FIELDS
        .iter()
        .chain(&UNSERVED_CHAT_FIELDS)
        .chain(&["best_of", "response_format", "reply_prefix", crate::served_models::LORA_ADAPTER_KWARG])
        .chain(&TOOL_FIELDS)
        .chain(&CHAT_ENVELOPE_FIELDS)
        .any(|f| *f == field)
        || crate::generation_kwargs::is_server_knob(field)
}

/// `_refuse_nested_request_fields`: a request field under `chat_template_kwargs`
/// is refused, naming it. The template's variables are read as flat keys, so a
/// nested field would be a second spelling of one the server reads at the top
/// level only (`tools` reaching the template but not the reply parser). The 400
/// gives no place to send it, since a field the server sets itself
/// (`reply_prefix` on GLM) is refused at the top level too.
fn refuse_nested_request_fields(mk: &BTreeMap<String, Value>) -> Result<(), String> {
    let Some(Value::Object(nested)) = mk.get("chat_template_kwargs") else {
        return Ok(());
    };
    match nested.keys().filter(|k| is_request_field(k)).min() {
        Some(field) => {
            Err(format!("{field} is a request field, not a template variable: chat_template_kwargs can't carry it"))
        }
        None => Ok(()),
    }
}

/// Refuse a chat that asks for more than one plain reply: more choices, log
/// probs, sampling penalties, a response format, or a tool call, or that sends
/// a request field under `chat_template_kwargs`; and check its `stop`, which
/// every chat takes. The rules are `_refuse_unserved_chat` in
/// `api_server/openai/adapters.py`. `mk` is the request's passthrough; an off
/// value of one of these fields (`logprobs: false`, `tools: []`) is dropped
/// from it. An adapter that serves tool calls keeps the tool fields and
/// `parallel_tool_calls` and checks them itself.
pub(super) fn refuse_unserved_chat(
    req: &ChatCompletionRequest,
    mk: &mut BTreeMap<String, Value>,
    serves_tool_calls: bool,
) -> Result<(), String> {
    refuse_nested_request_fields(mk)?;
    if let Some(n) = req.n.filter(|&n| n != 1) {
        return Err(format!("n={n}: this model returns one choice"));
    }
    if let Some(name) = UNSERVED_CHAT_FIELDS.iter().find(|&&f| mk.get(f).is_some_and(truthy)) {
        return Err(format!("{name} is not supported"));
    }
    // Python's `not in (None, 1)`, where 1.0 and True equal 1
    if let Some(v) = mk.get("best_of") {
        if !(v.is_null() || v.as_f64() == Some(1.0) || *v == Value::Bool(true)) {
            return Err("best_of is not supported; this model returns one choice".to_string());
        }
    }
    if let Some(v) = mk.get("response_format") {
        if !(v.is_null() || *v == serde_json::json!({"type": "text"})) {
            return Err(
                "response_format needs constrained decoding; only {'type': 'text'} is served".to_string(),
            );
        }
    }
    let listed = |field: &str| match mk.get(field) {
        None | Some(Value::Null) => false,
        Some(Value::Array(t)) => !t.is_empty(),
        Some(_) => true,
    };
    let says_none = |field: &str| mk.get(field).and_then(Value::as_str) == Some("none");
    let choice = match mk.get("tool_choice") {
        Some(Value::String(c)) => c == "required",
        Some(Value::Object(_)) => true,
        _ => false,
    };
    let function_call = match mk.get("function_call") {
        None | Some(Value::Null) => false,
        Some(Value::String(c)) => c != "none" && c != "auto",
        Some(_) => true,
    };
    if !serves_tool_calls
        && ((listed("tools") && !says_none("tool_choice"))
            || (listed("functions") && !says_none("function_call"))
            || choice
            || function_call)
    {
        return Err("tool calling is not supported for this model".to_string());
    }
    let tool_fields: &[&str] = if serves_tool_calls { &[] } else { &TOOL_FIELDS };
    for name in UNSERVED_CHAT_FIELDS.iter().chain(&["best_of", "response_format"]).chain(tool_fields) {
        mk.remove(*name);
    }
    for name in CHAT_ENVELOPE_FIELDS {
        if !(serves_tool_calls && name == "parallel_tool_calls") {
            mk.remove(name);
        }
    }
    chat_stop_strings(req)?;
    Ok(())
}

/// Chat `audio.voice` wins over a top-level `voice` (Qwen3-Omni).
pub(super) fn chat_voice(req: &ChatCompletionRequest) -> Option<String> {
    if let Some(Value::Object(a)) = &req.audio {
        if let Some(v) = a.get("voice").and_then(Value::as_str) {
            return Some(v.to_string());
        }
    }
    req.extra
        .get("voice")
        .and_then(Value::as_str)
        .map(str::to_string)
}
