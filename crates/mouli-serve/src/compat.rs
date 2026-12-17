//! The parts of the OpenAI chat API beyond plain messages: `stop` sequences, function calling
//! (`tools`, `tool_choice`, tool results), JSON mode and message content given as parts.
//!
//! Function calling works with any model, because it is done in the prompt: the functions are
//! described to the model, which is asked to answer with one JSON object when it wants to call one,
//! and the answer is read back. How well that works depends on the model; a small one will
//! sometimes answer in words instead, and then the reply is an ordinary message.

use mouli_systems::gateway::json::{self, Value};

/// One function the client offers.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolDef {
    /// Its name.
    pub name: String,
    /// What it does, if the client said.
    pub description: String,
    /// The JSON schema of its arguments, as JSON text (`{}` if none).
    pub parameters: String,
}

/// Whether and how the model may call functions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    /// The model decides.
    Auto,
    /// No calls, even if functions were given.
    None,
    /// The model must call some function.
    Required,
    /// The model must call this one.
    Named(String),
}

/// What a request asks for beyond the basics.
#[derive(Debug, Clone, PartialEq)]
pub struct Extras {
    /// Stop when any of these appears (it is not included in the answer).
    pub stop: Vec<String>,
    /// Functions the model may call.
    pub tools: Vec<ToolDef>,
    /// How they may be used.
    pub tool_choice: ToolChoice,
    /// Send a final usage chunk when streaming.
    pub include_usage: bool,
}

impl Extras {
    /// Whether the answer has to be read for a function call.
    pub fn calls_possible(&self) -> bool {
        !self.tools.is_empty() && self.tool_choice != ToolChoice::None
    }
}

impl Default for Extras {
    fn default() -> Self {
        Extras {
            stop: vec![],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            include_usage: false,
        }
    }
}

/// The text of a message's `content`: a string, or an array of `{"type":"text","text":...}` parts
/// (newer clients send that); `null` is empty.
pub fn content_text(m: &Value) -> Result<String, String> {
    match m.get("content") {
        Some(Value::Str(s)) => Ok(s.clone()),
        Some(Value::Null) | None => Ok(String::new()),
        Some(Value::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                match (p.str("type"), p.str("text")) {
                    (Some("text"), Some(t)) => out.push_str(t),
                    _ => return Err("only text content parts are supported".into()),
                }
            }
            Ok(out)
        }
        Some(_) => Err("content must be text".into()),
    }
}

/// Reads `stop` (a string or up to four strings).
pub fn parse_stop(v: &Value) -> Result<Vec<String>, String> {
    let list: Vec<&Value> = match v.get("stop") {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::Arr(a)) => a.iter().collect(),
        Some(s @ Value::Str(_)) => vec![s],
        Some(_) => return Err("stop must be a string or an array of strings".into()),
    };
    if list.len() > 4 {
        return Err("stop may hold at most 4 strings".into());
    }
    let mut out = Vec::new();
    for s in list {
        match s {
            Value::Str(t) if !t.is_empty() && t.len() <= 64 => out.push(t.clone()),
            _ => return Err("each stop string must be 1 to 64 bytes".into()),
        }
    }
    Ok(out)
}

/// Reads `tools` and `tool_choice`.
pub fn parse_tools(v: &Value) -> Result<(Vec<ToolDef>, ToolChoice), String> {
    let mut tools = Vec::new();
    match v.get("tools") {
        None | Some(Value::Null) => {}
        Some(Value::Arr(a)) => {
            if a.len() > 32 {
                return Err("tools may hold at most 32 functions".into());
            }
            for t in a {
                let f = match (t.str("type"), t.get("function")) {
                    (Some("function"), Some(f)) => f,
                    _ => {
                        return Err(
                            "each tool must be {\"type\":\"function\",\"function\":{...}}".into(),
                        )
                    }
                };
                let name = f.str("name").unwrap_or("");
                if name.is_empty()
                    || name.len() > 64
                    || !name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                {
                    return Err("a function name must be 1 to 64 letters, digits, _ or -".into());
                }
                tools.push(ToolDef {
                    name: name.to_string(),
                    description: f.str("description").unwrap_or("").to_string(),
                    parameters: f
                        .get("parameters")
                        .map_or_else(|| "{}".to_string(), Value::to_json),
                });
            }
        }
        Some(_) => return Err("tools must be an array".into()),
    }
    let choice = match v.get("tool_choice") {
        None | Some(Value::Null) => ToolChoice::Auto,
        Some(Value::Str(s)) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => return Err("tool_choice must be auto, none, required or a function".into()),
        },
        Some(o) => match o.get("function").and_then(|f| f.str("name")) {
            Some(n) if tools.iter().any(|t| t.name == n) => ToolChoice::Named(n.to_string()),
            _ => return Err("tool_choice names a function that was not given".into()),
        },
    };
    if choice != ToolChoice::None && choice != ToolChoice::Auto && tools.is_empty() {
        return Err("tool_choice needs tools".into());
    }
    Ok((tools, choice))
}

/// The instruction that describes the functions to the model.
pub fn tool_prompt(tools: &[ToolDef], choice: &ToolChoice) -> String {
    let mut s = String::from(
        "You can call functions. To call one, reply with ONLY one JSON object of the form \
         {\"name\": \"FUNCTION\", \"arguments\": {...}} and nothing else. Otherwise answer normally. \
         When the conversation already holds the result of a function call, use that result to answer \
         in words; call another function only if you still need something it does not give you.\n\
         Functions:\n",
    );
    for t in tools {
        s.push_str(&format!(
            "- {}: {} Arguments (JSON schema): {}\n",
            t.name, t.description, t.parameters
        ));
    }
    match choice {
        ToolChoice::Required => s.push_str("You must call a function now.\n"),
        ToolChoice::Named(n) => s.push_str(&format!("You must call the function {n} now.\n")),
        _ => {}
    }
    s
}

/// Turns an assistant message's `tool_calls` into the text the model would have written.
pub fn calls_as_text(m: &Value) -> Option<String> {
    let Some(Value::Arr(calls)) = m.get("tool_calls") else {
        return None;
    };
    let mut out = Vec::new();
    for c in calls {
        let f = c.get("function")?;
        let name = f.str("name")?;
        let args = f.str("arguments").unwrap_or("{}");
        out.push(format!(
            "{{\"name\": {}, \"arguments\": {args}}}",
            json::s(name).to_json()
        ));
    }
    Some(out.join("\n"))
}

/// A function call found in an answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Call {
    /// Which function.
    pub name: String,
    /// Its arguments as JSON text.
    pub arguments: String,
}

/// The `{...}` span that starts at the first `{` at or after `from`, skipping braces inside
/// strings. None when there is no `{` or it is never closed.
fn object_span(text: &str, from: usize) -> Option<(usize, usize)> {
    let at = from + text[from..].find('{')?;
    let (mut depth, mut in_str, mut esc) = (0i32, false, false);
    for (i, &b) in text.as_bytes()[at..].iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some((at, at + i + 1));
                }
            }
            _ => {}
        }
    }
    None
}

fn arguments_text(a: &Value) -> String {
    match a {
        Value::Str(s) => s.clone(),
        o @ Value::Obj(_) => o.to_json(),
        _ => "{}".to_string(),
    }
}

/// Looks for a call in the model's answer: a JSON object with a known `name` and an object under
/// `arguments` (or `parameters`), possibly inside a code fence or after a few words.
pub fn find_call(text: &str, tools: &[ToolDef]) -> Option<Call> {
    let mut start = 0;
    while let Some((at, end)) = object_span(text, start) {
        if let Ok(v) = json::parse(&text[at..end]) {
            let name = v
                .str("name")
                .or_else(|| v.get("function").and_then(|f| f.str("name")));
            let args = v.get("arguments").or_else(|| v.get("parameters"));
            if let (Some(n), Some(a)) = (name, args) {
                if tools.iter().any(|t| t.name == n) {
                    return Some(Call {
                        name: n.to_string(),
                        arguments: arguments_text(a),
                    });
                }
            }
        }
        start = at + 1;
    }
    None
}

/// For when the client forced one function and the model wrote the call badly (a small model
/// may spell the wrapper wrongly but still write the arguments): the first complete JSON object
/// that is not itself a wrapper naming a function is taken as the arguments.
pub fn salvage_forced(text: &str, tool: &ToolDef) -> Option<Call> {
    let mut start = 0;
    while let Some((at, end)) = object_span(text, start) {
        if let Ok(v @ Value::Obj(_)) = json::parse(&text[at..end]) {
            if let Some(a) = v.get("arguments").or_else(|| v.get("parameters")) {
                return Some(Call {
                    name: tool.name.clone(),
                    arguments: arguments_text(a),
                });
            }
            if v.get("name").is_none() && v.get("function").is_none() {
                return Some(Call {
                    name: tool.name.clone(),
                    arguments: v.to_json(),
                });
            }
        }
        start = at + 1;
    }
    None
}

/// Cuts an answer off at the first stop string, holding back just enough text to notice one that
/// arrives in pieces.
pub struct StopFilter {
    stops: Vec<String>,
    held: String,
    /// Whether a stop string was found.
    pub hit: bool,
}

impl StopFilter {
    /// A filter for these stop strings (none: everything passes).
    pub fn new(stops: Vec<String>) -> Self {
        StopFilter {
            stops,
            held: String::new(),
            hit: false,
        }
    }

    /// Takes the next piece; calls `out` with what is safe to show. Gives false when generation
    /// should stop (a stop string was found, or `out` said so).
    pub fn push(&mut self, piece: &str, out: &mut dyn FnMut(&str) -> bool) -> bool {
        if self.stops.is_empty() {
            return out(piece);
        }
        self.held.push_str(piece);
        let first = self
            .stops
            .iter()
            .filter_map(|s| self.held.find(s.as_str()))
            .min();
        if let Some(i) = first {
            self.hit = true;
            let head = self.held[..i].to_string();
            self.held.clear();
            if !head.is_empty() {
                out(&head);
            }
            return false;
        }
        // Everything except a tail that might begin a stop string.
        let keep = self.stops.iter().map(String::len).max().unwrap_or(1) - 1;
        let mut cut = self.held.len().saturating_sub(keep);
        while !self.held.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut == 0 {
            return true;
        }
        let ready: String = self.held.drain(..cut).collect();
        out(&ready)
    }

    /// Shows what is still held back (call when generation ended without a stop string).
    pub fn finish(&mut self, out: &mut dyn FnMut(&str) -> bool) {
        if !self.held.is_empty() && !self.hit {
            let rest = std::mem::take(&mut self.held);
            out(&rest);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_badly_written_forced_call_is_rescued_from_its_arguments() {
        let tool = ToolDef {
            name: "get_weather".into(),
            description: String::new(),
            parameters: "{}".into(),
        };
        // The wrapper is broken but the arguments object is whole.
        let c = salvage_forced(
            "{\"name\":\"get_weather\",\"\"}\n\n{\"city\":\"Pune\"}",
            &tool,
        )
        .unwrap();
        assert_eq!(
            (c.name.as_str(), c.arguments.as_str()),
            ("get_weather", "{\"city\":\"Pune\"}")
        );
        // A wrapper with arguments under a different spelling of the name still gives the arguments.
        let c = salvage_forced("{\"name\":\"x\",\"parameters\":{\"a\":1}}", &tool).unwrap();
        assert_eq!(c.arguments, "{\"a\":1}");
        // Plain words, or only a wrapper without arguments, give nothing.
        assert!(salvage_forced("I cannot do that.", &tool).is_none());
        assert!(salvage_forced("{\"name\":\"get_weather\"}", &tool).is_none());
        // Braces inside strings do not confuse the scan.
        let c = salvage_forced("see {\"q\":\"a } b\"}", &tool).unwrap();
        assert_eq!(c.arguments, "{\"q\":\"a } b\"}");
    }

    use super::*;

    fn p(s: &str) -> Value {
        json::parse(s).unwrap()
    }

    fn tools() -> Vec<ToolDef> {
        let (t, _) = parse_tools(&p(r#"{"tools":[{"type":"function","function":{"name":"get_weather","description":"Weather.","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}"#)).unwrap();
        t
    }

    #[test]
    fn content_may_be_text_parts_or_null() {
        assert_eq!(content_text(&p(r#"{"content":"hi"}"#)).unwrap(), "hi");
        assert_eq!(
            content_text(&p(
                r#"{"content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}"#
            ))
            .unwrap(),
            "ab"
        );
        assert_eq!(content_text(&p(r#"{"content":null}"#)).unwrap(), "");
        assert!(content_text(&p(r#"{"content":[{"type":"image_url"}]}"#)).is_err());
        assert!(content_text(&p(r#"{"content":5}"#)).is_err());
    }

    #[test]
    fn stop_and_tools_are_read_and_checked() {
        assert_eq!(parse_stop(&p(r#"{"stop":"x"}"#)).unwrap(), ["x"]);
        assert_eq!(parse_stop(&p(r#"{"stop":["a","b"]}"#)).unwrap(), ["a", "b"]);
        assert!(parse_stop(&p(r#"{"stop":["a","b","c","d","e"]}"#)).is_err());
        assert!(parse_stop(&p(r#"{"stop":[""]}"#)).is_err());
        assert!(parse_stop(&p(r#"{"stop":3}"#)).is_err());
        let t = tools();
        assert_eq!(t[0].name, "get_weather");
        assert!(t[0].parameters.contains("city"));
        assert!(parse_tools(&p(
            r#"{"tools":[{"type":"function","function":{"name":"bad name"}}]}"#
        ))
        .is_err());
        assert!(parse_tools(&p(r#"{"tools":[{"type":"retrieval"}]}"#)).is_err());
        assert!(parse_tools(&p(r#"{"tool_choice":"required"}"#)).is_err());
        assert_eq!(
            parse_tools(&p(r#"{"tool_choice":"none"}"#)).unwrap().1,
            ToolChoice::None
        );
        let named = r#"{"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function","function":{"name":"f"}}}"#;
        assert_eq!(
            parse_tools(&p(named)).unwrap().1,
            ToolChoice::Named("f".into())
        );
        let wrong = r#"{"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function","function":{"name":"g"}}}"#;
        assert!(parse_tools(&p(wrong)).is_err());
    }

    #[test]
    fn calls_are_found_in_messy_answers() {
        let t = tools();
        let want = Call {
            name: "get_weather".into(),
            arguments: r#"{"city":"Pune"}"#.into(),
        };
        assert_eq!(
            find_call(r#"{"name":"get_weather","arguments":{"city":"Pune"}}"#, &t),
            Some(want.clone())
        );
        assert_eq!(
            find_call(
                "```json\n{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Pune\"}}\n```",
                &t
            ),
            Some(want.clone())
        );
        assert_eq!(find_call("Sure! {\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Pune\\\"}\"} done", &t), Some(want));
        assert_eq!(find_call(r#"{"name":"other","arguments":{}}"#, &t), None);
        assert_eq!(find_call("It is sunny in {Pune}.", &t), None);
        assert_eq!(
            find_call(r#"{"name":"get_weather","arguments":{"city":"#, &t),
            None
        );
        // A first object that is not a call does not hide a later one.
        assert!(find_call(r#"{"note":1} {"name":"get_weather","arguments":{}}"#, &t).is_some());
    }

    #[test]
    fn earlier_calls_are_replayed_as_text() {
        let m = p(
            r#"{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Pune\"}"}}]}"#,
        );
        let text = calls_as_text(&m).unwrap();
        assert_eq!(
            find_call(&text, &tools()).unwrap().arguments,
            r#"{"city":"Pune"}"#
        );
        assert!(calls_as_text(&p(r#"{"role":"assistant","content":"hi"}"#)).is_none());
    }

    fn run(stops: &[&str], pieces: &[&str]) -> (String, bool) {
        let mut f = StopFilter::new(stops.iter().map(|s| s.to_string()).collect());
        let mut out = String::new();
        let mut keep = |s: &str| {
            out.push_str(s);
            true
        };
        for piece in pieces {
            if !f.push(piece, &mut keep) {
                break;
            }
        }
        f.finish(&mut keep);
        (out, f.hit)
    }

    #[test]
    fn stop_strings_cut_the_answer_wherever_they_fall() {
        assert_eq!(run(&[], &["a", "b"]), ("ab".into(), false));
        assert_eq!(run(&["END"], &["one ", "two"]), ("one two".into(), false));
        assert_eq!(run(&["END"], &["one E", "ND two"]), ("one ".into(), true));
        assert_eq!(run(&["END"], &["xEN", "Dy"]), ("x".into(), true));
        assert_eq!(run(&["END"], &["xEN", "Zy"]), ("xENZy".into(), false));
        assert_eq!(run(&["a", "bc"], &["xxbc"]), ("xx".into(), true));
        // Multi-byte text is never cut in the middle of a character.
        assert_eq!(
            run(&["STOP"], &["नमस्ते ", "दुनिया STOP rest"]),
            ("नमस्ते दुनिया ".into(), true)
        );
        assert_eq!(run(&["é"], &["caf", "é!"]), ("caf".into(), true));
    }
}
