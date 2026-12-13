// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! vLLM's native Inkling renderer (`renderer/inkling/mod.rs` at 01aeb8a5),
//! the part its Inkling 2 path ([`inkling2`]) renders with: the framing-token
//! ids, the block writers, the effort names and the JSON helpers. Left out:
//! the first Inkling's render (its reasoning control, tool declarations and
//! audio block), which no model M* serves uses.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::Value;
use thiserror_ext::AsReport as _;

use super::error::{Error, Result};
use super::request::{ChatRequest, EffortValue};
use crate::tokenizer::{DynTokenizer, Tokenizer};

const MESSAGE_USER: &str = "<|message_user|>";
const MESSAGE_MODEL: &str = "<|message_model|>";
const MESSAGE_SYSTEM: &str = "<|message_system|>";
const MESSAGE_TOOL: &str = "<|message_tool|>";
const CONTENT_TEXT: &str = "<|content_text|>";
const CONTENT_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";
const CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
const CONTENT_THINKING: &str = "<|content_thinking|>";
// Inkling renderer semantics use this slot for structured payloads such as tool
// declarations.
const CONTENT_XML: &str = "<|content_xml|>";
const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
const END_MESSAGE: &str = "<|end_message|>";
const MAX_REASONING_EFFORT: f64 = 0.99;

/// Native Inkling renderer that emits token IDs directly.
#[derive(Clone)]
pub struct InklingChatRenderer {
    tokenizer: DynTokenizer,
    special: InklingSpecialTokenIds,
    default_template_kwargs: HashMap<String, Value>,
}

#[derive(Debug, Clone, Copy)]
struct InklingSpecialTokenIds {
    message_user: u32,
    message_model: u32,
    message_system: u32,
    message_tool: u32,
    content_text: u32,
    content_model_end_sampling: u32,
    content_thinking: u32,
    content_tool_error: u32,
    content_xml: u32,
    content_invoke_tool_json: u32,
    end_message: u32,
}

impl InklingSpecialTokenIds {
    fn resolve(tokenizer: &dyn Tokenizer) -> Result<Self> {
        Ok(Self {
            message_user: resolve_special_token(tokenizer, MESSAGE_USER)?,
            message_model: resolve_special_token(tokenizer, MESSAGE_MODEL)?,
            message_system: resolve_special_token(tokenizer, MESSAGE_SYSTEM)?,
            message_tool: resolve_special_token(tokenizer, MESSAGE_TOOL)?,
            content_text: resolve_special_token(tokenizer, CONTENT_TEXT)?,
            content_model_end_sampling: resolve_special_token(
                tokenizer,
                CONTENT_MODEL_END_SAMPLING,
            )?,
            content_tool_error: resolve_special_token(tokenizer, CONTENT_TOOL_ERROR)?,
            content_thinking: resolve_special_token(tokenizer, CONTENT_THINKING)?,
            content_xml: resolve_special_token(tokenizer, CONTENT_XML)?,
            content_invoke_tool_json: resolve_special_token(tokenizer, CONTENT_INVOKE_TOOL_JSON)?,
            end_message: resolve_special_token(tokenizer, END_MESSAGE)?,
        })
    }
}

impl InklingChatRenderer {
    /// Create a renderer for Inkling2 checkpoints.
    pub fn new_inkling2(
        tokenizer: DynTokenizer,
        default_template_kwargs: HashMap<String, Value>,
    ) -> Result<Self> {
        let special = InklingSpecialTokenIds::resolve(tokenizer.as_ref())?;
        Ok(Self {
            tokenizer,
            special,
            default_template_kwargs,
        })
    }

    fn write_text_tokens(&self, out: &mut Vec<u32>, text: &str) -> Result<()> {
        // Payload text never encodes to framing tokens.
        out.extend(self.tokenizer.encode_ordinary(text)?);
        Ok(())
    }

    fn write_message_start(
        &self,
        out: &mut Vec<u32>,
        role_token_id: u32,
        author_name: Option<&str>,
    ) -> Result<()> {
        out.push(role_token_id);
        if let Some(author_name) = author_name.filter(|author_name| !author_name.is_empty()) {
            self.write_text_tokens(out, author_name)?;
        }
        Ok(())
    }

    fn write_text_block(
        &self,
        out: &mut Vec<u32>,
        role_token_id: u32,
        author_name: Option<&str>,
        text: &str,
    ) -> Result<()> {
        self.write_message_start(out, role_token_id, author_name)?;
        out.push(self.special.content_text);
        self.write_text_tokens(out, text)?;
        out.push(self.special.end_message);
        Ok(())
    }

    /// The request's prompt ids (vLLM's `ChatRenderer::render`, Inkling 2's branch).
    pub fn render(&self, request: &ChatRequest) -> Result<Vec<u32>> {
        request.validate()?;
        self.render_inkling2(request)
    }
}

fn resolve_reasoning_effort(value: Option<&EffortValue>) -> Option<f64> {
    let Some(value) = value else {
        return Some(0.9);
    };
    match value {
        EffortValue::String(name) => match name.as_str() {
            "none" => Some(0.0),
            "minimal" => Some(0.1),
            "low" => Some(0.2),
            "medium" => Some(0.7),
            "high" => Some(0.9),
            "xhigh" | "max" => Some(0.99),
            _ => None,
        },
        EffortValue::Number(number) => number.as_f64(),
    }
}

fn resolve_special_token(tokenizer: &dyn Tokenizer, token: &str) -> Result<u32> {
    tokenizer.token_to_id(token).ok_or_else(|| {
        Error::ChatTemplate(format!(
            "Inkling tokenizer is missing special token `{token}`"
        ))
    })
}

fn compact_json(value: &Value) -> Result<String> {
    serde_json::to_string(value).map_err(|error| Error::ChatTemplate(error.as_report().to_string()))
}

/// The renderer as the server holds it.
pub fn renderer(tokenizer: DynTokenizer) -> Result<Arc<InklingChatRenderer>> {
    InklingChatRenderer::new_inkling2(tokenizer, HashMap::new()).map(Arc::new)
}

mod inkling2;

#[cfg(test)]
mod tests;
