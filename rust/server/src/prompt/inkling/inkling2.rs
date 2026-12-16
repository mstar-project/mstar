// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Inkling2 rendering.
//!
//! Inkling2 keeps Inkling's block format, but its reference renderer differs:
//! no generation prefix (the model emits its own `<|message_model|>`), empty
//! string contents kept as empty blocks, payload text encoded without
//! special-token matching, effort quantized to integer milli-effort, and its
//! own canonical JSON spelling for floats.

use std::collections::HashMap;
use std::fmt::Write as _;

use serde_json::{Map, Value};

use super::super::error::{Error, Result};
use super::super::request::{
    AssistantContentBlock, ChatContent, ChatContentPart, ChatMessage, ChatRequest, ChatTool,
    ChatToolChoice, EffortValue,
};
use super::{compact_json, resolve_reasoning_effort, InklingChatRenderer, MAX_REASONING_EFFORT};
use crate::adapters::glm_reply::{json_space, member, number_end, string_end};

impl InklingChatRenderer {
    pub(super) fn render_inkling2(&self, request: &ChatRequest) -> Result<Vec<u32>> {
        let effort = self.inkling2_reasoning_effort(request)?;

        let mut messages = request.messages.as_slice();
        let mut assistant_prefix = None;
        if request.chat_options.continue_final_message() {
            if let Some((ChatMessage::Assistant { content }, rest)) = messages.split_last() {
                if let [AssistantContentBlock::Text { text }] = content.as_slice() {
                    assistant_prefix = Some(text.as_str());
                    messages = rest;
                }
            }
        }

        let mut out = Vec::new();
        let tools = inkling2_declared_tools(request);
        self.write_inkling2_tool_declarations(&mut out, &tools)?;

        let mut effort_text = Some(inkling2_effort_text(effort));
        let mut first_system_content = None;
        let instruction = if tools.is_empty() {
            None
        } else {
            tool_choice_instruction(request.tool_choice(), request.parallel_tool_calls())
        };
        if let Some(instruction) = instruction {
            match messages.first() {
                Some(ChatMessage::System { content } | ChatMessage::Developer { content, .. }) => {
                    first_system_content = Some(with_appended_text(content, &instruction));
                }
                _ => {
                    effort_text = effort_text.map(|text| format!("{text}\n\n{instruction}"));
                }
            }
        }

        let mut tool_call_id_to_name = HashMap::new();
        for (index, message) in messages.iter().enumerate() {
            if !matches!(
                message,
                ChatMessage::System { .. } | ChatMessage::Developer { .. }
            ) {
                if let Some(text) = effort_text.take() {
                    self.write_text_block(&mut out, self.special.message_system, None, &text)?;
                }
            }

            match message {
                ChatMessage::System { content } | ChatMessage::Developer { content, .. } => {
                    let content = match &first_system_content {
                        Some(first) if index == 0 => first,
                        _ => content,
                    };
                    self.write_inkling2_content(
                        &mut out,
                        self.special.message_system,
                        None,
                        content,
                    )?;
                }
                ChatMessage::User { content } => {
                    self.write_inkling2_content(
                        &mut out,
                        self.special.message_user,
                        None,
                        content,
                    )?;
                }
                ChatMessage::Assistant { content } => {
                    self.write_inkling2_assistant(&mut out, content, &mut tool_call_id_to_name)?;
                }
                ChatMessage::ToolResponse {
                    content,
                    tool_call_id,
                    name,
                } => {
                    // M*: the function the client names answers, as in the reference
                    // (`render_inkling2_messages`), else the call its id answers
                    let name = name
                        .as_deref()
                        .filter(|name| !name.is_empty())
                        .or_else(|| tool_call_id_to_name.get(tool_call_id).map(String::as_str));
                    self.write_inkling2_content(
                        &mut out,
                        self.special.message_tool,
                        name,
                        content,
                    )?;
                }
                ChatMessage::Custom { role, .. } => {
                    return Err(Error::UnsupportedChatRole { role: role.clone() });
                }
            }
        }
        if let Some(text) = effort_text {
            self.write_text_block(&mut out, self.special.message_system, None, &text)?;
        }

        if let Some(prefix) = assistant_prefix {
            out.push(self.special.message_model);
            out.push(self.special.content_text);
            self.write_text_tokens(&mut out, prefix)?;
        }

        Ok(out)
    }

    /// Resolve the effort as the reference does: the request's effort (or
    /// the deployment default) by name or number, numeric strings included;
    /// thinking toggles do not apply.
    fn inkling2_reasoning_effort(&self, request: &ChatRequest) -> Result<f64> {
        let kwarg = |kwargs: &HashMap<String, Value>| {
            kwargs.get("reasoning_effort").filter(|value| !value.is_null()).cloned()
        };
        let effort = match &request.chat_options.reasoning_effort {
            Some(effort) => Some(effort.clone()),
            None => kwarg(&request.chat_options.template_kwargs)
                .or_else(|| kwarg(&self.default_template_kwargs))
                .map(EffortValue::try_from)
                .transpose()?,
        };
        let value = match &effort {
            Some(EffortValue::String(text)) => {
                resolve_reasoning_effort(effort.as_ref()).or_else(|| text.parse().ok())
            }
            effort => resolve_reasoning_effort(effort.as_ref()),
        };
        value
            .filter(|value| (0.0..=MAX_REASONING_EFFORT).contains(value))
            .ok_or_else(|| {
                Error::InvalidReasoningEffort(format!(
                    "invalid Inkling reasoning_effort: {effort:?}"
                ))
            })
    }

    fn write_inkling2_tool_declarations(
        &self,
        out: &mut Vec<u32>,
        tools: &[&ChatTool],
    ) -> Result<()> {
        if tools.is_empty() {
            return Ok(());
        }
        let specs = tools
            .iter()
            .map(|tool| {
                let parameters = match &tool.function["parameters"] {
                    Value::Null => Value::Object(Map::new()),
                    parameters @ Value::Object(_) => parameters.clone(),
                    _ => {
                        return Err(Error::ChatTemplate(
                            "Inkling tool parameters must be a JSON object".to_string(),
                        ));
                    }
                };
                let mut spec = Map::new();
                spec.insert(
                    "description".to_string(),
                    match &tool.function["description"] {
                        Value::Null => Value::from(""),
                        description => description.clone(),
                    },
                );
                spec.insert("name".to_string(), Value::from(tool.name.clone()));
                spec.insert("parameters".to_string(), parameters);
                spec.insert("type".to_string(), Value::from("function"));
                Ok(Value::Object(spec))
            })
            .collect::<Result<Vec<_>>>()?;
        let payload = tml_json(&Value::Array(specs), false, true)?;

        self.write_message_start(out, self.special.message_system, Some("tool_declare"))?;
        out.push(self.special.content_xml);
        self.write_text_tokens(out, &payload)?;
        out.push(self.special.end_message);
        Ok(())
    }

    fn write_inkling2_content(
        &self,
        out: &mut Vec<u32>,
        role_token_id: u32,
        author_name: Option<&str>,
        content: &ChatContent,
    ) -> Result<()> {
        match content {
            ChatContent::Text(text) => self.write_text_block(out, role_token_id, author_name, text),
            ChatContent::Parts(parts) => {
                for part in parts {
                    match part {
                        ChatContentPart::Text { text } => {
                            self.write_text_block(out, role_token_id, author_name, text)?;
                        }
                        ChatContentPart::Thinking { text } | ChatContentPart::ToolError { text } => {
                            self.write_message_start(out, role_token_id, author_name)?;
                            out.push(if matches!(part, ChatContentPart::Thinking { .. }) {
                                self.special.content_thinking
                            } else {
                                self.special.content_tool_error
                            });
                            self.write_text_tokens(out, text)?;
                            out.push(self.special.end_message);
                        }
                        ChatContentPart::InputAudio { .. } => {
                            return Err(Error::UnsupportedMultimodalContent("input_audio"));
                        }
                        ChatContentPart::AudioUrl { .. } => {
                            return Err(Error::UnsupportedMultimodalContent("audio_url"));
                        }
                        ChatContentPart::VideoUrl { .. } => {
                            return Err(Error::UnsupportedMultimodalContent("video_url"));
                        }
                        ChatContentPart::ToolReference { .. } => {
                            return Err(Error::UnsupportedContentPart("tool_reference"));
                        }
                    }
                }
                Ok(())
            }
        }
    }

    fn write_inkling2_assistant(
        &self,
        out: &mut Vec<u32>,
        content: &[AssistantContentBlock],
        tool_call_id_to_name: &mut HashMap<String, String>,
    ) -> Result<()> {
        // An empty string answer beside reasoning or tool calls is no block.
        let num_text = content
            .iter()
            .filter(|block| matches!(block, AssistantContentBlock::Text { .. }))
            .count();
        let drop_empty_text = num_text == 1 && num_text < content.len();
        let mut wrote_block = false;
        for block in content {
            match block {
                AssistantContentBlock::InklingParts(parts) => {
                    self.write_inkling2_content(out, self.special.message_model, None, parts)?;
                }
                AssistantContentBlock::Reasoning { text } => {
                    out.push(self.special.message_model);
                    out.push(self.special.content_thinking);
                    self.write_text_tokens(out, text)?;
                    out.push(self.special.end_message);
                }
                AssistantContentBlock::Text { text } => {
                    if drop_empty_text && text.is_empty() {
                        continue;
                    }
                    self.write_text_block(out, self.special.message_model, None, text)?;
                }
                AssistantContentBlock::ToolCall(tool_call) => {
                    if !tool_call.id.is_empty() {
                        tool_call_id_to_name.insert(tool_call.id.clone(), tool_call.name.clone());
                    }
                    let payload = format!(
                        "{{\"name\":{},\"args\":{}}}",
                        compact_json(&Value::from(tool_call.name.as_str()))?,
                        tml_arguments(&tool_call.arguments)?
                    );
                    self.write_message_start(
                        out,
                        self.special.message_model,
                        Some(&tool_call.name),
                    )?;
                    out.push(self.special.content_invoke_tool_json);
                    self.write_text_tokens(out, &payload)?;
                    out.push(self.special.end_message);
                }
            }
            wrote_block = true;
        }
        if wrote_block {
            out.push(self.special.content_model_end_sampling);
        }
        Ok(())
    }
}

fn inkling2_effort_text(effort: f64) -> String {
    let millieffort = (effort * 1000.0).round_ties_even() as i64;
    let effort = ((millieffort as f64 / 1000.0) * 100.0).round_ties_even() / 100.0;
    format!("Thinking effort level: {effort}")
}

fn inkling2_declared_tools(request: &ChatRequest) -> Vec<&ChatTool> {
    match request.tool_choice() {
        ChatToolChoice::None => request
            .messages
            .iter()
            .filter_map(ChatMessage::declared_tools)
            .flatten()
            .collect(),
        ChatToolChoice::Function { name } => request.tool(name).into_iter().collect(),
        ChatToolChoice::Auto | ChatToolChoice::Required => request.tools().iter().collect(),
    }
}

fn tool_choice_instruction(
    tool_choice: &ChatToolChoice,
    parallel_tool_calls: bool,
) -> Option<String> {
    match tool_choice {
        ChatToolChoice::None => None,
        ChatToolChoice::Auto if parallel_tool_calls => None,
        ChatToolChoice::Auto => Some(
            "If you call a function, call at most one function in your next response.".to_string(),
        ),
        ChatToolChoice::Required => {
            let quantity = if parallel_tool_calls {
                "at least one"
            } else {
                "exactly one"
            };
            Some(format!(
                "Call {quantity} of the provided functions in your next response."
            ))
        }
        ChatToolChoice::Function { name } => {
            let once = if parallel_tool_calls {
                ""
            } else {
                " exactly once"
            };
            Some(format!(
                "Call the function named {}{once} in your next response.",
                ascii_json_string(name)
            ))
        }
    }
}

fn ascii_json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    for ch in Value::from(text).to_string().chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            for unit in ch.encode_utf16(&mut [0; 2]).iter() {
                write!(out, "\\u{unit:04x}").expect("writing to a String cannot fail");
            }
        }
    }
    out
}

fn with_appended_text(content: &ChatContent, text: &str) -> ChatContent {
    match content {
        ChatContent::Text(existing) if !existing.is_empty() => {
            ChatContent::Text(format!("{existing}\n\n{text}"))
        }
        ChatContent::Parts(parts) if !parts.is_empty() => {
            let mut parts = parts.clone();
            parts.push(ChatContentPart::text(text));
            ChatContent::Parts(parts)
        }
        ChatContent::Text(_) | ChatContent::Parts(_) => ChatContent::Text(text.to_string()),
    }
}

/// Compact JSON with the Inkling2 reference float spelling: Python's shortest
/// `repr`, positional for decimal exponents in `[-5, 16)`, and otherwise
/// scientific with an explicit `+` unless `legacy_floats`.
fn tml_json(value: &Value, legacy_floats: bool, sort_keys: bool) -> Result<String> {
    Ok(match value {
        Value::Object(map) => {
            let mut keys = map.keys().collect::<Vec<_>>();
            if sort_keys {
                keys.sort();
            }
            let items = keys
                .into_iter()
                .map(|key| {
                    Ok(format!(
                        "{}:{}",
                        compact_json(&Value::from(key.as_str()))?,
                        tml_json(&map[key], legacy_floats, sort_keys)?
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            format!("{{{}}}", items.join(","))
        }
        Value::Array(items) => {
            let items = items
                .iter()
                .map(|item| tml_json(item, legacy_floats, sort_keys))
                .collect::<Result<Vec<_>>>()?;
            format!("[{}]", items.join(","))
        }
        Value::Number(number) if number.is_f64() => {
            tml_float(number.as_f64().unwrap_or_default(), legacy_floats)
        }
        _ => compact_json(value)?,
    })
}

/// serde_json's zmij chooses the nearest shortest round-trip decimal, breaking
/// ties to even. It uses fixed notation for exponents in -5..16 and otherwise
/// writes a signed, unpadded exponent.
fn shortest_decimal(x: f64) -> String {
    let Some(number) = serde_json::Number::from_f64(x) else {
        return if x.is_nan() { "nan" } else if x > 0.0 { "inf" } else { "-inf" }.to_string();
    };
    number.to_string()
}

fn tml_float(value: f64, legacy_floats: bool) -> String {
    let mut decimal = shortest_decimal(value);
    // Inkling uses the same exponent range. Past calls omit the positive sign.
    if legacy_floats {
        if let Some(plus) = decimal.find('+') {
            decimal.remove(plus);
        }
    }
    decimal
}

/// A JSON value of a call's arguments, its values by their place in the arena.
enum Node {
    /// a string, number or literal, as written out
    Leaf(String),
    Array(Vec<usize>),
    /// each name once, where it was first written, with its last value; and
    /// each name's place
    Object(Vec<(String, usize)>, HashMap<String, usize>),
}

/// A past call's arguments, JSON text holding an object, as Inkling 2's Python
/// prompt writes them (`_dumps` of `_numbers(json.loads(text))`): compact, the
/// top-level names sorted and every other object's as written, a name given
/// twice there once, an integer as its digits within 64 bits and past them a
/// float, and each float as [`tml_float`] writes a call's. An integer past a
/// double is refused, as the Python prompt refuses it. M*: read with the GLM
/// reply parser's scanner into an arena and written from it, without
/// recursion, so arguments nested to any depth render as the Python prompt
/// renders them, where vLLM reads them with serde, which stops at 128 levels.
fn tml_arguments(text: &str) -> Result<String> {
    let not_json = || Error::ChatTemplateRender {
        message: "tool call arguments are not JSON".to_string(),
    };
    let b = text.as_bytes();
    let mut nodes = Vec::new();
    // the containers open around `i`, and the name an object's next value takes
    let mut open: Vec<(usize, Option<String>)> = Vec::new();
    let mut i = json_space(b, 0);
    let root = 'read: loop {
        // a value starts at i
        let mut done = nodes.len();
        match b.get(i) {
            Some(&c @ (b'{' | b'[')) => {
                let object = c == b'{';
                nodes.push(if object {
                    Node::Object(Vec::new(), HashMap::new())
                } else {
                    Node::Array(Vec::new())
                });
                i = json_space(b, i + 1);
                if b.get(i) == Some(if object { &b'}' } else { &b']' }) {
                    i += 1;
                } else {
                    let mut name = None;
                    if object {
                        let (first, start) = member(text, i).ok_or_else(not_json)?;
                        (name, i) = (Some(first), start);
                    }
                    open.push((done, name));
                    continue;
                }
            }
            Some(b'"') => {
                let end = string_end(text, i).ok_or_else(not_json)?;
                let value: String = serde_json::from_str(&text[i..end]).map_err(|_| not_json())?;
                nodes.push(Node::Leaf(compact_json(&Value::String(value))?));
                i = end;
            }
            Some(b'-' | b'0'..=b'9') => {
                let end = number_end(text, i).ok_or_else(not_json)?;
                nodes.push(Node::Leaf(tml_number(&text[i..end])?));
                i = end;
            }
            _ => {
                let literal = ["true", "false", "null"]
                    .into_iter()
                    .find(|literal| b[i..].starts_with(literal.as_bytes()))
                    .ok_or_else(not_json)?;
                nodes.push(Node::Leaf(literal.to_string()));
                i += literal.len();
            }
        }
        // the value ends at i, and with it each container it closes
        loop {
            let Some((parent, name)) = open.last_mut() else {
                break 'read done;
            };
            let parent = *parent;
            let object = match &mut nodes[parent] {
                Node::Array(values) => {
                    values.push(done);
                    false
                }
                Node::Object(members, places) => {
                    let name = name.take().expect("an object's value follows its name");
                    match places.get(&name) {
                        Some(&place) => members[place].1 = done,
                        None => {
                            places.insert(name.clone(), members.len());
                            members.push((name, done));
                        }
                    }
                    true
                }
                Node::Leaf(_) => unreachable!("only a container is open"),
            };
            i = json_space(b, i);
            match b.get(i) {
                Some(b',') => {
                    i = json_space(b, i + 1);
                    if object {
                        let (next, start) = member(text, i).ok_or_else(not_json)?;
                        (*name, i) = (Some(next), start);
                    }
                    break;
                }
                Some(b'}') if object => {}
                Some(b']') if !object => {}
                _ => return Err(not_json()),
            }
            i += 1;
            open.pop();
            done = parent;
        }
    };
    if json_space(b, i) != b.len() {
        return Err(not_json());
    }
    let Node::Object(members, _) = &mut nodes[root] else {
        return Err(Error::ChatTemplateRender {
            message: "tool call arguments must be a JSON object".to_string(),
        });
    };
    // only the top-level names sorted, as the reference writes a call
    members.sort_by(|a, b| a.0.cmp(&b.0));

    let mut out = String::with_capacity(text.len());
    // each value being written, and how many of its own are out
    let mut writing = vec![(root, 0)];
    while let Some((id, written)) = writing.pop() {
        let (opener, closer, len) = match &nodes[id] {
            Node::Leaf(text) => {
                out.push_str(text);
                continue;
            }
            Node::Array(values) => ('[', ']', values.len()),
            Node::Object(members, _) => ('{', '}', members.len()),
        };
        if written == 0 {
            out.push(opener);
        }
        if written == len {
            out.push(closer);
            continue;
        }
        if written > 0 {
            out.push(',');
        }
        let next = match &nodes[id] {
            Node::Array(values) => values[written],
            Node::Object(members, _) => {
                let (name, value) = &members[written];
                out.push_str(&compact_json(&Value::from(name.as_str()))?);
                out.push(':');
                *value
            }
            Node::Leaf(_) => unreachable!("a leaf is written whole"),
        };
        writing.push((id, written + 1));
        writing.push((next, 0));
    }
    Ok(out)
}

/// A JSON number of a call's arguments as Inkling 2's Python prompt reads and
/// writes it (`_numbers`, `_dumps`): an integer within 64 bits as its digits,
/// anything else as a float, refused past a double.
fn tml_number(text: &str) -> Result<String> {
    if !text.contains(['.', 'e', 'E']) {
        if let Ok(n) = text.parse::<i64>() {
            return Ok(n.to_string());
        }
        if let Ok(n) = text.parse::<u64>() {
            return Ok(n.to_string());
        }
    }
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() => Ok(tml_float(value, true)),
        _ => Err(Error::ChatTemplateRender {
            message: format!(
                "{} in a chat's tools or calls is past a double",
                &text[..text.len().min(32)]
            ),
        }),
    }
}

#[cfg(test)]
mod tests;
