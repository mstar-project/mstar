//! GLM-5.2 / GLM-5.3 chat: the port of `GlmChatAdapter` and the request side of
//! `glm_chat.py`. The messages with their roles, and `tools`, go to the
//! checkpoint's chat template, which the model's `process_prompt` renders
//! behind the bridge; the reply comes back through [`glm_reply::ReplyParser`].
//!
//! `tool_choice` is `"auto"` (default), `"none"` (the tools stay out of the
//! prompt), `"required"` over one tool or a named function. With no grammar,
//! the prompt forces the call: it ends in `<tool_call>` and the name.
//! `"required"` over several tools is a 400, since the model would name the
//! function and could name one not offered. The call opens the reply, so a
//! forced call does not reason, and `enable_thinking` with it is a 400.
//! `parallel_tool_calls: false` ends the request at the end of its first call,
//! as does a named function: it is the one call asked for.

use std::sync::OnceLock;

use serde::Deserialize;

use super::glm_reply::{self, ReplyParser, Tools};
use super::*;
use crate::generation_kwargs as gk;
use crate::reply::{OutputParser, MAX_STOP_CHARS};

const FACTS_ENV: &str = "MSTAR_CHAT_TEMPLATE";

/// What the launcher knows of the model's chat template, as
/// `MSTAR_CHAT_TEMPLATE` (`chat_template_facts`). Every field is required.
#[derive(Debug, Deserialize)]
pub struct TemplateFacts {
    /// GLM-5.3's template has no thinking switch: it always reasons.
    pub always_thinks: bool,
    /// The `chat_template_kwargs` keys the template reads (`GLM_TEMPLATE_KWARGS`).
    pub template_kwargs: Vec<String>,
    /// Its `reasoning_effort` levels, least first, which `/v1/messages` and
    /// `/v1/responses` map an effort onto.
    pub reasoning_efforts: Vec<String>,
    /// The served model's prompt limit, which caps what a chat lists (`ChatLimits`). The
    /// launcher refuses a GLM model that names none (`GlmChatAdapter.check_model`).
    pub max_items: usize,
}

fn load_facts() -> Result<TemplateFacts, String> {
    match std::env::var(FACTS_ENV) {
        Ok(s) => serde_json::from_str(&s).map_err(|e| format!("{FACTS_ENV} is not the launcher's facts: {e}")),
        // the unit tests' stand-in for the launcher: a model with a prompt limit
        Err(_) if cfg!(test) => Ok(TemplateFacts {
            always_thinks: false,
            template_kwargs: Vec::new(),
            reasoning_efforts: Vec::new(),
            max_items: 8192,
        }),
        Err(_) => Err(format!("GLM chat needs {FACTS_ENV}, which the launcher sets (chat_template_facts)")),
    }
}

fn facts() -> &'static Result<TemplateFacts, String> {
    static FACTS: OnceLock<Result<TemplateFacts, String>> = OnceLock::new();
    FACTS.get_or_init(load_facts)
}

pub fn template_facts() -> &'static TemplateFacts {
    facts().as_ref().expect("checked at startup (GlmChat::check_startup)")
}

/// `glm_chat.caps`: the caps on messages, tools, and content parts and past calls,
/// and the reason a refusal gives. Each is the served model's prompt limit
/// (`max_items`): every item renders to at least one token, so the work before the
/// prompt's token limit (translating, copying, flattening, the template's render) is
/// bounded by more than the body's size. A chat and the agent routes' requests are
/// held to them.
pub fn chat_caps() -> ([usize; 3], String) {
    let n = template_facts().max_items;
    ([n; 3], format!(", as each takes a token of the model's {n}-token prompt"))
}

/// Without a grammar the prompt can open a call but not hold its name to the
/// tools offered: a name the model made up would come back as text with a 200,
/// to a request that required a call (`_REQUIRED_OVER_SEVERAL`).
const REQUIRED_OVER_SEVERAL: &str = "tool_choice 'required' takes one tool, since the model would name \
    the function and could name one not offered; name it in tool_choice, or use 'auto'";

/// GLM-5.2 and GLM-5.3: chat with roles, tools and reasoning.
pub struct GlmChat;

/// `GlmChatAdapter._options`: what a request's tool and template fields ask for.
struct Options {
    tools: Option<Value>,
    template_kwargs: Map<String, Value>,
    /// The function a forced `tool_choice` opens the reply's call to.
    forced: Option<String>,
}

impl OpenAIAdapter for GlmChat {
    fn supports_chat(&self) -> bool {
        true
    }

    fn supports_messages(&self) -> bool {
        true
    }

    fn supports_responses(&self) -> bool {
        true
    }

    fn reasoning_efforts(&self) -> Vec<String> {
        template_facts().reasoning_efforts.clone()
    }

    fn serves_tool_calls(&self) -> bool {
        true
    }

    fn serves_stop_strings(&self) -> bool {
        true
    }

    /// The launcher's facts are there and whole, the prompt limit included.
    fn check_startup(&self) -> Result<(), String> {
        facts().as_ref().map(|_| ()).map_err(Clone::clone)
    }

    /// `glm_chat.check_counts`: each cap is the model's prompt limit, as every
    /// message, tool, content part and past call renders to at least one token.
    fn check_chat(&self, req: &ChatCompletionRequest) -> Result<(), String> {
        let ([max_messages, max_tools, max_parts], why) = chat_caps();
        if req.messages.len() > max_messages {
            return Err(format!(
                "a chat takes at most {max_messages} messages{why}; got {}",
                req.messages.len()
            ));
        }
        if let Some(Value::Array(tools)) = req.extra.get("tools") {
            if tools.len() > max_tools {
                return Err(format!(
                    "a chat takes at most {max_tools} tools{why}; got {}",
                    tools.len()
                ));
            }
        }
        let parts: usize = req
            .messages
            .iter()
            .map(|m| {
                let content = match &m.content {
                    Some(Content::Parts(parts)) => parts.len(),
                    _ => 0,
                };
                let calls = m
                    .extra
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                content + calls
            })
            .sum();
        if parts > max_parts {
            return Err(format!(
                "a chat takes at most {max_parts} content parts and past calls in all{why}; got {parts}"
            ));
        }
        Ok(())
    }

    fn chat_args(
        &self,
        req: &ChatCompletionRequest,
        upload_dir: &Path,
        _allow_remote: bool,
    ) -> Result<SubmitArgs, String> {
        self.stop_strings(req)?;
        // flatten_messages refuses a tool turn; the template takes each turn's role
        // from template_messages below, so the base checks read a tool result as user text
        let mut checked = req.clone();
        for m in checked.messages.iter_mut().filter(|m| m.role == "tool") {
            m.role = "user".to_string();
        }
        let mut args = text_only_chat(&checked, upload_dir)?;
        // as TextChatAdapter normalizes, before the template switches leave the
        // top level: a flat `enable_thinking: 0` is refused there
        let kwargs = args
            .model_kwargs
            .into_iter()
            .map(|(k, v)| (k, gk::Kwarg::Json(v)))
            .collect();
        let mut mk = gk::into_map(gk::normalize(kwargs)?);
        let Options {
            tools,
            template_kwargs,
            forced,
        } = options(&mut mk)?;
        let facts = template_facts();
        // a null switch is unset, as the Python adapter reads it
        let thinking = template_kwargs.get("enable_thinking").filter(|t| !t.is_null());
        if facts.always_thinks && thinking.is_some_and(|t| !truthy(t)) {
            // the template has no switch, so off would still reason
            return Err(
                "this model always reasons; enable_thinking cannot turn it off".to_string(),
            );
        }
        let messages = template_messages(&req.messages)?;
        check_numbers(&messages)?;
        mk.insert("messages".to_string(), messages);
        if let Some(tools) = tools {
            check_numbers(&tools)?;
            mk.insert("tools".to_string(), tools);
        }
        if let Some(name) = forced {
            // GLM-5.3's prompt ends inside <think>: an empty reasoning, as the template
            // renders a turn without one
            let think = if facts.always_thinks {
                glm_reply::THINK_END
            } else {
                ""
            };
            mk.insert(
                "reply_prefix".to_string(),
                Value::from(format!("{think}{}{name}", glm_reply::CALL_START)),
            );
        }
        mk.insert(
            "chat_template_kwargs".to_string(),
            Value::Object(template_kwargs),
        );
        args.model_kwargs = mk;
        Ok(args)
    }

    /// `stop`, as OpenAI takes it: a string or up to 4. The chat route matches
    /// them on the decoded answer and ends the request at the first; their
    /// length is capped, as every token is matched against each.
    fn stop_strings(&self, req: &ChatCompletionRequest) -> Result<Vec<String>, String> {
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
        if stops.len() > 4 {
            return Err(format!("stop takes at most 4 strings, got {}", stops.len()));
        }
        if stops.iter().any(String::is_empty) {
            return Err("a stop string cannot be empty".to_string());
        }
        if stops.iter().any(|s| s.chars().count() > MAX_STOP_CHARS) {
            return Err(format!(
                "a stop string takes at most {MAX_STOP_CHARS} characters"
            ));
        }
        Ok(stops)
    }

    fn output_parser(
        &self,
        req: &ChatCompletionRequest,
    ) -> Result<Option<Box<dyn OutputParser>>, String> {
        // normalized as chat_args reads them, so the parser and the prompt agree
        // (a null switch is unset in both)
        let kwargs = req
            .extra
            .clone()
            .into_iter()
            .map(|(k, v)| (k, gk::Kwarg::Json(v)))
            .collect();
        let mut mk = gk::into_map(gk::normalize(kwargs)?);
        // a named function is the one call asked for: the parser takes no other, so a
        // second call would come back as text
        let single_call = mk.get("parallel_tool_calls") == Some(&Value::Bool(false))
            || mk.get("tool_choice").is_some_and(Value::is_object);
        let Options {
            tools,
            template_kwargs,
            forced,
        } = options(&mut mk)?;
        // truthiness, as the GLM-5.2 template reads it
        let thinking = template_facts().always_thinks
            || template_kwargs.get("enable_thinking").is_none_or(truthy);
        let params = tools
            .as_ref()
            .map(tool_parameters)
            .transpose()?
            .map(|o| o.params);
        Ok(Some(Box::new(ReplyParser::new(
            thinking,
            params,
            forced,
            single_call,
        ))))
    }
}

/// Takes `tools`, `tool_choice` and the template's keys out of `mk`.
fn options(mk: &mut Map<String, Value>) -> Result<Options, String> {
    if mk.contains_key("reply_prefix") {
        return Err("reply_prefix is not served; tool_choice sets what the reply opens with".to_string());
    }
    // the deprecated names of tools and tool_choice: an off value drops
    let functions = mk.shift_remove("functions").unwrap_or(Value::Null);
    let function_call = mk.shift_remove("function_call").unwrap_or(Value::Null);
    let listed = !functions.is_null() && functions.as_array().is_none_or(|f| !f.is_empty());
    if listed || !(function_call.is_null() || function_call == "none" || function_call == "auto") {
        return Err(
            "functions and function_call are not served; send tools and tool_choice".to_string(),
        );
    }
    // false ends the reply at its first call; read, not sent on
    match mk.shift_remove("parallel_tool_calls") {
        None | Some(Value::Null) | Some(Value::Bool(_)) => {}
        Some(v) => {
            return Err(format!(
                "parallel_tool_calls must be a boolean, got {}",
                py_value_repr(&v)
            ))
        }
    }
    let mut tools = mk.shift_remove("tools").filter(truthy);
    let choice = mk.shift_remove("tool_choice").unwrap_or(Value::Null);
    let names = match &tools {
        Some(tools) => tool_parameters(tools)?.names,
        None => Vec::new(),
    };
    // each chat_template_kwargs key onto a flat one, by every chat's rule (no request field is
    // nested by now: refuse_unserved_chat); the template's keys then leave the top level, and
    // any other reaches the model flat
    let nested = template_kwargs_object(mk.shift_remove("chat_template_kwargs"))?;
    flatten_template_kwargs(mk, nested);
    let facts = template_facts();
    let mut template_kwargs: Map<String, Value> = facts
        .template_kwargs
        .iter()
        .filter_map(|key| mk.shift_remove(key.as_str()).map(|v| (key.clone(), v)))
        .collect();
    let mut forced = None;
    let required = choice == "required";
    if choice == "none" {
        tools = None;
    } else if required || choice.is_object() {
        if names.is_empty() {
            return Err(format!(
                "tool_choice {} needs tools",
                py_value_repr(&choice)
            ));
        }
        let name = if required {
            if names.len() > 1 {
                return Err(REQUIRED_OVER_SEVERAL.to_string());
            }
            names[0].clone()
        } else {
            let function = choice
                .get("function")
                .filter(|f| f.is_object() && choice.get("type") == Some(&Value::from("function")));
            match function.and_then(|f| f.get("name")).and_then(Value::as_str) {
                Some(name) if names.iter().any(|n| n == name) => name.to_string(),
                _ => {
                    let listed =
                        Value::Array(names.iter().map(|n| Value::from(n.as_str())).collect());
                    return Err(format!(
                        "tool_choice {} names no function in tools {}",
                        py_value_repr(&choice),
                        py_value_repr(&listed)
                    ));
                }
            }
        };
        if template_kwargs.get("enable_thinking").is_some_and(truthy) {
            return Err(
                "a forced tool call opens the reply, which leaves no room to reason; \
                        leave enable_thinking unset, or use tool_choice 'auto'"
                    .to_string(),
            );
        }
        if !facts.always_thinks {
            // the prompt ends in <think></think>, as a turn that does not reason
            template_kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
        }
        forced = Some(name);
    } else if !(choice.is_null() || choice == "auto") {
        return Err(format!(
            "tool_choice takes 'auto', 'none', 'required' or {{'type': 'function', 'function': {{'name': ...}}}}; got {}",
            py_value_repr(&choice)
        ));
    }
    Ok(Options {
        tools,
        template_kwargs,
        forced,
    })
}

/// The function tools a request offers (`glm_chat.tool_parameters`).
pub struct Offered {
    /// Each one's parameter properties, by name.
    pub params: Tools,
    /// Their names, in the order the request first gives each.
    pub names: Vec<String>,
}

pub fn tool_parameters(tools: &Value) -> Result<Offered, String> {
    let Value::Array(tools) = tools else {
        return Err(format!("tools must be a list, got {}", py_type_name(tools)));
    };
    let (mut params, mut names) = (Tools::new(), Vec::new());
    for tool in tools {
        let function = tool
            .as_object()
            .and_then(|t| t.get("function"))
            .and_then(Value::as_object);
        let typed = tool
            .as_object()
            .and_then(|t| t.get("type"))
            .is_none_or(|t| t == "function");
        let Some((fn_, name)) = function
            .filter(|_| typed)
            .and_then(|f| Some((f, f.get("name")?.as_str()?)))
            .filter(|(_, n)| !n.is_empty())
        else {
            return Err(format!(
                "tools take {{'type': 'function', 'function': {{'name': ...}}}}, got {}",
                py_value_repr(tool)
            ));
        };
        let properties = match fn_.get("parameters").filter(|p| truthy(p)) {
            None => Some(Map::new()),
            Some(Value::Object(p)) => match p.get("properties").filter(|v| truthy(v)) {
                None => Some(Map::new()),
                Some(Value::Object(props)) => Some(props.clone()),
                Some(_) => None,
            },
            Some(_) => None,
        };
        let Some(properties) = properties else {
            return Err(format!(
                "tool {}: parameters must be a JSON schema object with object properties",
                crate::media::py_repr(name)
            ));
        };
        if !params.contains_key(name) {
            names.push(name.to_string());
        }
        params.insert(name.to_string(), properties);
    }
    Ok(Offered { params, names })
}

/// The messages as the templates read them: a call's `arguments` as the
/// object the template iterates (clients send a JSON string), no null fields
/// (GLM-5.2's template prints `None`), and `developer` turns as `system`.
pub fn template_messages(messages: &[crate::protocol::ChatMessage]) -> Result<Value, String> {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let role = if m.role == "developer" {
            "system"
        } else {
            m.role.as_str()
        };
        if !matches!(role, "system" | "user" | "assistant" | "tool") {
            // the templates skip any other role: the model would answer without that turn
            return Err(format!(
                "role {} is not supported; use system, user, assistant or tool",
                crate::media::py_repr(&m.role)
            ));
        }
        let mut msg = Map::new();
        msg.insert("role".to_string(), Value::from(role));
        match &m.content {
            None => {}
            Some(Content::Text(s)) => {
                msg.insert("content".to_string(), Value::from(s.as_str()));
            }
            Some(Content::Parts(parts)) => {
                msg.insert("content".to_string(), Value::Array(parts.clone()));
            }
        }
        for (k, v) in m.extra.iter().filter(|(_, v)| !v.is_null()) {
            msg.insert(k.clone(), v.clone());
        }
        if let Some(calls) = msg.get("tool_calls").filter(|c| truthy(c)) {
            let calls = match calls {
                Value::Array(items) => items.clone(),
                // iterated as Python iterates it: a dict's keys
                Value::Object(m) => m.keys().map(|k| Value::from(k.as_str())).collect(),
                other => vec![other.clone()],
            };
            let calls = calls
                .iter()
                .map(call_for_template)
                .collect::<Result<Vec<_>, _>>()?;
            msg.insert("tool_calls".to_string(), Value::Array(calls));
        }
        out.push(Value::Object(msg));
    }
    Ok(Value::Array(out))
}

/// `glm_chat.check_numbers`: refuses a number past 64-bit integers in what the
/// template reads, which serde reads as a float and Python as the integer, so
/// the two frontends would render it differently.
pub(super) fn check_numbers(value: &Value) -> Result<(), String> {
    let mut stack = vec![value];
    while let Some(v) = stack.pop() {
        match v {
            Value::Object(m) => stack.extend(m.values()),
            Value::Array(items) => stack.extend(items),
            Value::Number(n) if n.as_i64().is_none() && n.as_u64().is_none() => {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if !(-9_223_372_036_854_775_808.0..18_446_744_073_709_551_616.0).contains(&f) {
                    return Err(
                        "numbers in messages and tools must be within 64-bit integers".to_string(),
                    );
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn call_for_template(call: &Value) -> Result<Value, String> {
    let (Some(obj), Some(Value::Object(function))) = (call.as_object(), call.get("function"))
    else {
        return Err(format!(
            "tool_calls entries need a function object, got {}",
            py_value_repr(call)
        ));
    };
    if function
        .get("name")
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
    {
        return Err(format!(
            "tool_calls entries need a function name, got {}",
            py_value_repr(call)
        ));
    }
    let mut function = function.clone();
    let arguments = match function.get("arguments") {
        Some(Value::String(s)) if py_strip(s).is_empty() => Value::Object(Map::new()),
        Some(Value::String(s)) => serde_json::from_str(s).map_err(|_| {
            format!(
                "tool call arguments are not JSON: {}",
                crate::media::py_repr(s)
            )
        })?,
        Some(v) => v.clone(),
        None => Value::Null,
    };
    if !arguments.is_object() {
        return Err(format!(
            "tool call arguments must be a JSON object, got {}",
            py_value_repr(&arguments)
        ));
    }
    function.insert("arguments".to_string(), arguments);
    let mut obj = obj.clone();
    obj.insert("function".to_string(), Value::Object(function));
    Ok(Value::Object(obj))
}
