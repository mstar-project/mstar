//! An Inkling chat as handed on by the adapter, converted to vLLM's
//! request: the messages as `template_messages` lists them (roles checked, past
//! calls' arguments checked to be JSON objects), and the request's fields.
//! This follows vLLM's OpenAI conversion (`routes/openai/chat_completions/
//! convert.rs` at 01aeb8a5: `convert_message`, `convert_tools`,
//! `convert_tool_choice`), from JSON rather than vLLM's typed request. Where
//! M* differs, it says so.

use std::collections::HashMap;

use serde_json::{Map, Value};

use super::request::{
    AssistantContentBlock, AssistantToolCall, ChatContent, ChatContentPart, ChatMessage,
    ChatOptions, ChatRequest, ChatTool, ChatToolChoice, EffortValue, GenerationPromptMode,
    ResolvedToolContext,
};
use crate::adapters::py_value_repr;

/// `template_messages`' list as vLLM's messages.
fn messages(list: &Value) -> Result<Vec<ChatMessage>, String> {
    let Value::Array(list) = list else {
        return Err("messages must be a list of chat messages".to_string());
    };
    list.iter().map(message).collect()
}

fn message(value: &Value) -> Result<ChatMessage, String> {
    let Some(m) = value.as_object() else {
        return Err(format!("a message must be an object, got {}", py_value_repr(value)));
    };
    let role = m.get("role").and_then(Value::as_str).unwrap_or_default();
    Ok(match role {
        "system" => ChatMessage::System {
            content: content(m.get("content"))?,
        },
        "developer" => ChatMessage::Developer {
            content: content(m.get("content"))?,
            tools: match m.get("tools") {
                None | Some(Value::Null) => None,
                Some(tools) => Some(self::tools(tools)?).filter(|tools| !tools.is_empty()),
            },
        },
        "user" => ChatMessage::User {
            content: content(m.get("content"))?,
        },
        "assistant" => ChatMessage::Assistant {
            content: assistant(m)?,
        },
        "tool" => ChatMessage::ToolResponse {
            content: content(m.get("content"))?,
            // A named tool result can be matched without a call id.
            tool_call_id: m.get("tool_call_id").filter(|id| !id.is_null()).map(text).unwrap_or_default(),
            name: m.get("name").and_then(Value::as_str).map(str::to_string),
        },
        "function" => return Err("Function messages are not supported.".to_string()),
        role => ChatMessage::Custom {
            role: role.to_string(),
            content: content(m.get("content"))?,
        },
    })
}

/// A message's `content` (vLLM's `convert_content`). M*: none is no content,
/// where vLLM requires it of every role but the assistant's, and a part may be
/// a bare string or an `input_text` part, as the Python frontend takes them.
fn content(value: Option<&Value>) -> Result<ChatContent, String> {
    let parts = match value {
        None | Some(Value::Null) => return Ok(ChatContent::Parts(Vec::new())),
        Some(Value::String(text)) => return Ok(ChatContent::Text(text.clone())),
        Some(Value::Array(parts)) => parts,
        Some(_) => return Err("message content must be a string or a list of parts".to_string()),
    };
    parts
        .iter()
        .map(|part| {
            if let Some(text) = part.as_str() {
                return Ok(ChatContentPart::text(text));
            }
            let block_text = |key: &str| {
                part[key].as_str().map(str::to_owned)
                    .ok_or_else(|| format!("a message's {key} must be a string, got {}", py_value_repr(&part[key])))
            };
            let url = |key: &str| {
                let url = &part[key];
                url.get("url").unwrap_or(url).as_str().unwrap_or_default().to_string()
            };
            Ok(match part_type(part) {
                "text" | "input_text" => ChatContentPart::text(part_text(part, "text")),
                "thinking" => ChatContentPart::Thinking {
                    text: block_text("thinking")?,
                },
                "tool_error" => ChatContentPart::ToolError {
                    text: block_text("text")?,
                },
                "image_url" => return Err("this model is served text only here; a message carries an image".into()),
                "video_url" => ChatContentPart::VideoUrl {
                    video_url: url("video_url"),
                },
                "audio_url" => ChatContentPart::AudioUrl {
                    audio_url: url("audio_url"),
                },
                "input_audio" => ChatContentPart::InputAudio {
                    data: part["input_audio"]["data"].as_str().unwrap_or_default().to_string(),
                },
                "tool_reference" => ChatContentPart::ToolReference {
                    name: part_text(part, "name"),
                },
                "refusal" => {
                    return Err(
                        "Only assistant messages can have a 'refusal' content type.".to_string()
                    )
                }
                _ => return Err(format!("unsupported content part {}", py_value_repr(part))),
            })
        })
        .collect::<Result<_, String>>()
        .map(ChatContent::Parts)
}

/// A part's `type`; none is text, as the Python frontend reads it.
fn part_type(part: &Value) -> &str {
    match part.get("type") {
        None | Some(Value::Null) => "text",
        Some(kind) => kind.as_str().unwrap_or("?"),
    }
}

fn part_text(part: &Value, key: &str) -> String {
    part.get(key).and_then(Value::as_str).unwrap_or_default().to_string()
}

/// A value as Python's `str` writes it, for an id.
fn text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// An assistant message's blocks (vLLM's `convert_message`): its reasoning,
/// its content, then its calls.
fn assistant(m: &Map<String, Value>) -> Result<Vec<AssistantContentBlock>, String> {
    let mut blocks = Vec::new();
    // InklingPrompt._reasoning prefers reasoning over reasoning_content.
    let fields = ["reasoning", "reasoning_content"];
    let reasoning = fields.iter().filter_map(|key| m.get(*key)).find(|v| !v.is_null());
    match reasoning {
        None => {}
        Some(Value::String(text)) if text.is_empty() => {}
        Some(Value::String(text)) => blocks.push(AssistantContentBlock::Reasoning { text: text.clone() }),
        Some(_) => return Err("an assistant message's reasoning_content must be a string".to_string()),
    }
    match m.get("content") {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => blocks.push(AssistantContentBlock::Text { text: text.clone() }),
        Some(value @ Value::Array(parts)) => {
            if !parts.is_empty() {
                blocks.push(AssistantContentBlock::InklingParts(content(Some(value))?));
            }
        }
        Some(_) => return Err("message content must be a string or a list of parts".to_string()),
    }
    if let Some(Value::Array(calls)) = m.get("tool_calls") {
        for call in calls {
            if call.get("type").is_some_and(|t| !t.is_null() && t != "function") {
                return Err("Only function tool calls are supported.".to_string());
            }
            // `call_for_template` checked the function, its name and its arguments
            let function = &call["function"];
            let arguments = match &function["arguments"] {
                Value::String(text) if text.is_empty() => "{}".to_string(),
                Value::String(text) => text.clone(),
                Value::Null => "{}".to_string(),
                // The Inkling renderer parses this JSON and writes the reference
                // spelling of floats and argument names.
                object => object.to_string(),
            };
            blocks.push(AssistantContentBlock::ToolCall(AssistantToolCall {
                id: call.get("id").filter(|id| !id.is_null()).map(text).unwrap_or_default(),
                name: function["name"].as_str().unwrap_or_default().to_string(),
                arguments,
            }));
        }
    }
    Ok(blocks)
}

/// A request's or developer message's tools (vLLM's convert_tools).
/// Keep the full schema and description for the Inkling template.
fn tools(value: &Value) -> Result<Vec<ChatTool>, String> {
    let Value::Array(tools) = value else {
        return Err("tools must be a list".to_string());
    };
    tools
        .iter()
        .map(|tool| {
            let (function, name) = crate::adapters::tool_function(tool)?;
            Ok(ChatTool {
                name: name.to_string(),
                function: Value::Object(function.clone()),
            })
        })
        .collect()
}

/// `tool_choice` (vLLM's `convert_tool_choice`), whose shape the adapters checked.
fn tool_choice(value: &Value) -> Result<ChatToolChoice, String> {
    match value {
        Value::String(choice) if choice == "auto" => Ok(ChatToolChoice::Auto),
        Value::String(choice) if choice == "none" => Ok(ChatToolChoice::None),
        Value::String(choice) if choice == "required" => Ok(ChatToolChoice::Required),
        Value::Object(choice) if choice.get("type") == Some(&Value::from("function")) => {
            match choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) {
                Some(name) => Ok(ChatToolChoice::Function {
                    name: name.to_string(),
                }),
                None => Err(format!("tool_choice names no function: {}", py_value_repr(value))),
            }
        }
        _ => Err(format!(
            "tool_choice takes 'auto', 'none', 'required' or {{'type': 'function', 'function': {{'name': ...}}}}; got {}",
            py_value_repr(value)
        )),
    }
}

/// A chat for Inkling 2's renderer. `kwargs` are the request's fields as the
/// adapter leaves them; like the Python frontend, each of `reasoning_effort`,
/// `enable_thinking`, `tools`, `tool_choice`, `parallel_tool_calls` and
/// `continue_final_message` may also come in `chat_template_kwargs`, the top
/// level winning. M*: `enable_thinking: false` with no effort is the effort
/// `none`, the nearest the model comes to it, where vLLM ignores the switch.
pub fn inkling2(list: &Value, kwargs: &Map<String, Value>) -> Result<ChatRequest, String> {
    let nested = match kwargs.get("chat_template_kwargs") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(nested)) => nested.clone(),
        Some(_) => return Err("chat_template_kwargs must be an object".to_string()),
    };
    let get = |key: &str| {
        kwargs
            .get(key)
            .filter(|v| !v.is_null())
            .or_else(|| nested.get(key).filter(|v| !v.is_null()))
    };
    let flag = |key: &str| match get(key) {
        None => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(other) => Err(format!("{key} must be a boolean, got {}", py_value_repr(other))),
    };
    let parallel_tool_calls = flag("parallel_tool_calls")?.unwrap_or(true);
    // A final user turn starts a new assistant turn. For a final assistant
    // the renderer continues only a single Text block. Arrays are InklingParts.
    let continue_final_message = flag("continue_final_message")?.unwrap_or(false);
    let effort = match get("reasoning_effort") {
        Some(effort) => Some(effort.clone()),
        None if get("enable_thinking") == Some(&Value::Bool(false)) => Some(Value::from("none")),
        None => None,
    };
    let messages = messages(list)?;
    let continue_final_message = continue_final_message
        && matches!(messages.last(), Some(ChatMessage::Assistant { .. }));
    let mut tool_context = ResolvedToolContext::new(
        &messages,
        get("tools").map(tools).transpose()?.unwrap_or_default(),
        get("tool_choice").map(tool_choice).transpose()?,
        parallel_tool_calls,
    )
    .map_err(|e| e.to_string())?;
    // `tool_choice: "none"` keeps the request's tools out of the prompt
    tool_context.exclude_initial_tools_if_none();
    Ok(ChatRequest {
        messages,
        chat_options: ChatOptions {
            generation_prompt_mode: if continue_final_message {
                GenerationPromptMode::ContinueFinalAssistant
            } else {
                GenerationPromptMode::StartNewAssistant
            },
            reasoning_effort: effort.map(EffortValue::try_from).transpose().map_err(|e| e.to_string())?,
            template_kwargs: nested.into_iter().collect::<HashMap<_, _>>(),
        },
        tool_context,
    })
}
