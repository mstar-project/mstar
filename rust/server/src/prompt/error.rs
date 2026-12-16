// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! The errors of the renderers' port: the variants of vLLM's `vllm-chat`
//! `Error` (`rust/src/chat/src/error.rs` at 01aeb8a5) they raise, with its
//! messages. Every one is the client's request the renderer cannot render, a
//! 400, but a tokenizer's.

use thiserror::Error;
use thiserror_ext::{Construct, Macro};

use crate::tokenizer::TokenizerError;

#[derive(Debug, Error, Construct, Macro)]
#[thiserror_ext(macro(path = "crate::prompt::error"))]
pub enum Error {
    #[error("chat request must contain at least one message")]
    EmptyMessages,
    #[error("chat template error: {0}")]
    ChatTemplate(String),
    #[error("{message}")]
    ChatTemplateRender { message: String },
    #[error("{message}")]
    InvalidContinueFinalMessage { message: String },
    #[error("{0}")]
    InvalidReasoningEffort(String),
    #[error("{message}")]
    InvalidReasoningControl { message: String },
    #[error("chat role `{role}` is not supported by this chat renderer")]
    UnsupportedChatRole { role: String },
    #[error("unsupported multimodal content: {0}")]
    UnsupportedMultimodalContent(&'static str),
    #[error("`{0}` content parts are not supported by this chat renderer")]
    UnsupportedContentPart(&'static str),
    #[error("duplicate tool name `{name}`")]
    DuplicateToolName { name: String },
    #[error("tool_choice requires at least one available tool")]
    ToolChoiceRequiresTools,
    #[error("tool_choice function `{name}` was not found in the available tools")]
    ToolChoiceFunctionNotFound { name: String },
    #[error("tool_reference `{name}` was not found in the available tools")]
    ToolReferenceNotFound { name: String },
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
}

impl Error {
    /// Whether the request is the client's to fix (a 400), not the server's.
    pub fn is_client_error(&self) -> bool {
        !matches!(self, Self::Tokenizer(_))
    }
}

pub type Result<T, E = Error> = std::result::Result<T, E>;
