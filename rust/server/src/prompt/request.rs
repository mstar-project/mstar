// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The chat request Inkling reads: the part of vLLM's `vllm-chat`
//! request types (`request.rs`, `event.rs`'s assistant blocks, `reasoning.rs`'s
//! `EffortValue`, `vllm-parser`'s `Tool`, at 01aeb8a5) used by Inkling 2. Left out: sampling, decode,
//! truncation, scheduling, LoRA and the media sources, which M* carries in its
//! own submission, and `allowed_tools`, which M* does not serve. M* keeps
//! the complete function mapping and a tool response's `name`, which Inkling 2's reference renderer
//! (vLLM's Python `render_inkling2_messages`) takes as the result's author
//! before the function its call id names.

use std::collections::{HashMap, HashSet};

use serde_json::{Number, Value};

use super::error::{bail_invalid_continue_final_message, invalid_reasoning_control, Error, Result};

/// One tool the model may call (vLLM's `vllm_parser::tool::Tool`).
#[derive(Debug, Clone, PartialEq)]
pub struct ChatTool {
    pub name: String,
    /// M*: preserve the function's fields and their order when rendering the declaration.
    pub function: Value,
}

/// One text-only chat content part in OpenAI-style block format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatContentPart {
    /// One plain-text content block.
    Text { text: String },
    Thinking { text: String },
    ToolError { text: String },
    /// One video URL/data URL content block.
    VideoUrl { video_url: String },
    /// One `input_audio` content block carrying base64-encoded audio bytes.
    InputAudio { data: String },
    /// One audio URL/data URL content block.
    AudioUrl { audio_url: String },
    /// A reference to a tool by name, as tool search returns it in a tool
    /// result. Renderers that support it expand or name the referenced tool;
    /// the others reject it.
    ToolReference { name: String },
}

impl ChatContentPart {
    /// Construct one text content part with plain string content.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

}

/// Text-only chat content.
///
/// This supports either a simple string or an OpenAI-style list of text blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatContent {
    /// Simple text content.
    Text(String),
    /// OpenAI-style blocks.
    Parts(Vec<ChatContentPart>),
}

impl ChatContent {
    /// Return the names of the tools this content references, in order.
    pub fn tool_references(&self) -> impl Iterator<Item = &str> {
        let parts = match self {
            Self::Text(_) => &[][..],
            Self::Parts(parts) => parts.as_slice(),
        };
        parts.iter().filter_map(|part| match part {
            ChatContentPart::ToolReference { name } => Some(name.as_str()),
            _ => None,
        })
    }
}

impl From<String> for ChatContent {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for ChatContent {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

impl From<Vec<ChatContentPart>> for ChatContent {
    fn from(value: Vec<ChatContentPart>) -> Self {
        Self::Parts(value)
    }
}

/// One finalized assistant tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssistantToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// One structured assistant output block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssistantContentBlock {
    /// Visible final-answer text.
    Text { text: String },
    /// M*: Inkling takes the same typed parts in every role.
    InklingParts(ChatContent),
    /// Extracted reasoning content.
    Reasoning { text: String },
    /// One finalized tool call.
    ToolCall(AssistantToolCall),
}

/// One chat message.
#[derive(Debug, Clone, PartialEq)]
pub enum ChatMessage {
    /// System message content.
    System { content: ChatContent },
    /// Developer message content plus optional message-local tools.
    Developer {
        content: ChatContent,
        tools: Option<Vec<ChatTool>>,
    },
    /// User message content.
    User { content: ChatContent },
    /// Assistant history content assembled from structured assistant blocks.
    Assistant { content: Vec<AssistantContentBlock> },
    /// Tool response content associated with one prior assistant tool call.
    /// `name` is M*'s: the function that answers, when the client names it.
    ToolResponse {
        content: ChatContent,
        tool_call_id: String,
        name: Option<String>,
    },
    /// Message content under a role outside the standard set, passed to chat
    /// templates unchanged.
    Custom { role: String, content: ChatContent },
}

// M*: the constructors vLLM's tests build chats with; the server builds its from JSON (`chat`)
#[cfg(test)]
impl ChatMessage {
    /// Construct one chat message with system role.
    pub fn system(content: impl Into<ChatContent>) -> Self {
        Self::System {
            content: content.into(),
        }
    }

    /// Construct one chat message with developer role.
    pub fn developer(content: impl Into<ChatContent>, tools: Option<Vec<ChatTool>>) -> Self {
        Self::Developer {
            content: content.into(),
            tools,
        }
    }

    /// Construct one chat message with user role.
    pub fn user(content: impl Into<ChatContent>) -> Self {
        Self::User {
            content: content.into(),
        }
    }

    /// Construct one chat message with assistant role and plain string content.
    pub fn assistant_text(text: impl Into<String>) -> Self {
        Self::Assistant {
            content: vec![AssistantContentBlock::Text { text: text.into() }],
        }
    }

    /// Construct one chat message with assistant role and structured content
    /// blocks.
    pub fn assistant_blocks(content: Vec<AssistantContentBlock>) -> Self {
        Self::Assistant { content }
    }

    /// Construct one tool-role message, unnamed.
    pub fn tool_response(content: impl Into<ChatContent>, tool_call_id: impl Into<String>) -> Self {
        Self::ToolResponse {
            content: content.into(),
            tool_call_id: tool_call_id.into(),
            name: None,
        }
    }
}

impl ChatMessage {
    /// Return message-scoped tool declarations carried by this message.
    pub fn declared_tools(&self) -> Option<&[ChatTool]> {
        match self {
            Self::Developer {
                tools: Some(tools), ..
            } if !tools.is_empty() => Some(tools),
            _ => None,
        }
    }

    /// Return the names of the tools this message references, in order.
    fn tool_references(&self) -> impl Iterator<Item = &str> {
        let content = match self {
            Self::System { content }
            | Self::Developer { content, .. }
            | Self::User { content }
            | Self::ToolResponse { content, .. }
            | Self::Custom { content, .. } => Some(content),
            Self::Assistant { .. } => None,
        };
        content.into_iter().flat_map(ChatContent::tool_references)
    }
}

/// Controls how prompt rendering should end after the existing chat history.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GenerationPromptMode {
    /// Append a generation prompt for a new assistant turn.
    #[default]
    StartNewAssistant,
    /// Leave the final assistant message open so generation continues it.
    ContinueFinalAssistant,
}

/// A model-specific reasoning effort: a level's name, or a number.
#[derive(Debug, Clone, PartialEq)]
pub enum EffortValue {
    String(String),
    Number(Number),
}

impl TryFrom<Value> for EffortValue {
    type Error = Error;

    fn try_from(value: Value) -> Result<Self> {
        match value {
            Value::String(value) => Ok(Self::String(value)),
            Value::Number(value) => Ok(Self::Number(value)),
            _ => Err(invalid_reasoning_control!(
                "reasoning effort must be a string or number, got {value}"
            )),
        }
    }
}

impl From<&str> for EffortValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_string())
    }
}

/// Chat-template-related request options.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatOptions {
    /// Controls whether rendering starts a new assistant turn, continues the
    /// final assistant message.
    pub generation_prompt_mode: GenerationPromptMode,
    /// Model-specific reasoning effort, typically `none`, `minimal`, `low`,
    /// `medium`, `high`, `xhigh`, or `max`. Supported names and numeric ranges
    /// are validated by the renderer.
    pub reasoning_effort: Option<EffortValue>,
    /// Additional keyword arguments exposed to the chat template.
    pub template_kwargs: HashMap<String, Value>,
}

impl ChatOptions {
    /// Whether to leave the final assistant message open so generation
    /// continues it.
    pub fn continue_final_message(&self) -> bool {
        matches!(self.generation_prompt_mode, GenerationPromptMode::ContinueFinalAssistant)
    }
}

/// Tool-choice semantics supported by `vllm-chat`, `allowed_tools` aside.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ChatToolChoice {
    #[default]
    None,
    Auto,
    Required,
    Function { name: String },
}

/// Resolved request-level and message-scoped tool behavior.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedToolContext {
    /// Request-level tools rendered before the ordered chat history.
    pub initial_tools: Vec<ChatTool>,
    /// Request-level and message-scoped tools available for this generation.
    pub effective_tools: Vec<ChatTool>,
    /// Resolved tool-choice behavior for this request.
    pub tool_choice: ChatToolChoice,
    /// Whether more than one parsed tool call may be surfaced northbound.
    pub parallel_tool_calls: bool,
}

impl ResolvedToolContext {
    /// Resolve one complete tool context from request and message declarations.
    pub fn new(
        messages: &[ChatMessage],
        initial_tools: Vec<ChatTool>,
        requested_tool_choice: Option<ChatToolChoice>,
        parallel_tool_calls: bool,
    ) -> Result<Self> {
        let dynamic_tool_count = messages
            .iter()
            .filter_map(ChatMessage::declared_tools)
            .map(<[ChatTool]>::len)
            .sum::<usize>();
        let mut effective_tools = Vec::with_capacity(initial_tools.len() + dynamic_tool_count);
        let mut names = HashSet::with_capacity(effective_tools.capacity());

        for tool in initial_tools
            .iter()
            .chain(messages.iter().filter_map(ChatMessage::declared_tools).flatten())
        {
            if !names.insert(tool.name.clone()) {
                return Err(Error::DuplicateToolName {
                    name: tool.name.clone(),
                });
            }
            effective_tools.push(tool.clone());
        }

        // Renderers look referenced tools up by name, so every reference must
        // name a request-level or message-scoped tool.
        if let Some(name) = messages
            .iter()
            .flat_map(ChatMessage::tool_references)
            .find(|name| !names.contains(*name))
        {
            return Err(Error::ToolReferenceNotFound {
                name: name.to_owned(),
            });
        }

        // With no tool available, `auto` (also the default) has nothing to
        // call and means `none`, while `required` cannot be satisfied.
        let tool_choice = match requested_tool_choice {
            None | Some(ChatToolChoice::Auto) if effective_tools.is_empty() => ChatToolChoice::None,
            None => ChatToolChoice::Auto,
            Some(tool_choice) => tool_choice,
        };

        match &tool_choice {
            ChatToolChoice::Required if effective_tools.is_empty() => {
                return Err(Error::ToolChoiceRequiresTools);
            }
            ChatToolChoice::Function { name } if !names.contains(name) => {
                return Err(Error::ToolChoiceFunctionNotFound { name: name.clone() });
            }
            ChatToolChoice::None
            | ChatToolChoice::Auto
            | ChatToolChoice::Required
            | ChatToolChoice::Function { .. } => {}
        }

        Ok(Self {
            initial_tools,
            effective_tools,
            tool_choice,
            parallel_tool_calls,
        })
    }

    /// Drop request-level tools when `tool_choice` is `none`, so they are not
    /// rendered into the prompt. Message-scoped tools stay, as they are part of
    /// the chat history.
    pub fn exclude_initial_tools_if_none(&mut self) {
        if matches!(self.tool_choice, ChatToolChoice::None) {
            // `new` places request-level tools first in `effective_tools`.
            self.effective_tools.drain(..self.initial_tools.len());
            self.initial_tools.clear();
        }
    }
}

impl Default for ResolvedToolContext {
    fn default() -> Self {
        Self {
            initial_tools: Vec::new(),
            effective_tools: Vec::new(),
            tool_choice: ChatToolChoice::None,
            parallel_tool_calls: true,
        }
    }
}

/// One chat request ready to be rendered into a prompt.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatRequest {
    /// Ordered chat history to render.
    pub messages: Vec<ChatMessage>,
    /// Chat-specific rendering options.
    pub chat_options: ChatOptions,
    /// Resolved request-level and message-scoped tool behavior.
    pub tool_context: ResolvedToolContext,
}

impl ChatRequest {
    /// A one-message request for tests.
    #[cfg(test)]
    pub fn for_test() -> Self {
        Self {
            messages: vec![ChatMessage::user("test")],
            ..Self::default()
        }
    }

    /// Validate prompt-independent request invariants before rendering.
    pub fn validate(&self) -> Result<()> {
        if self.messages.is_empty() {
            return Err(Error::EmptyMessages);
        }
        match (self.chat_options.generation_prompt_mode, self.messages.last()) {
            (GenerationPromptMode::ContinueFinalAssistant, Some(ChatMessage::Assistant { .. })) => {}
            (GenerationPromptMode::ContinueFinalAssistant, _) => {
                bail_invalid_continue_final_message!(
                    "cannot continue the final message when the last message is not from the \
                     assistant"
                );
            }
            (GenerationPromptMode::StartNewAssistant, _) => {}
        }
        Ok(())
    }

    /// Return every tool available for this generation.
    pub fn tools(&self) -> &[ChatTool] {
        &self.tool_context.effective_tools
    }

    /// Return the available tool with this name, as a tool reference names it.
    pub fn tool(&self, name: &str) -> Option<&ChatTool> {
        self.tools().iter().find(|tool| tool.name == name)
    }

    /// Return the resolved tool-choice behavior.
    pub fn tool_choice(&self) -> &ChatToolChoice {
        &self.tool_context.tool_choice
    }

    /// Return whether more than one parsed tool call may be surfaced.
    pub fn parallel_tool_calls(&self) -> bool {
        self.tool_context.parallel_tool_calls
    }
}
