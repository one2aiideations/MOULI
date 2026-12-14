//! JSON mode: makes the model's answer a valid JSON object by construction.
//!
//! [`Json`] reads text a byte at a time and says whether it is still the start of one JSON object
//! (objects, arrays, strings with escapes, numbers, `true`, `false`, `null`). While generating, a
//! token is allowed only if the text so far plus the token is still such a start; when the object
//! is complete the answer ends. The model keeps its choice among the tokens that are allowed, so
//! this changes how it says things, not what it knows.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Obj {
    KeyOrEnd,
    Key,
    Colon,
    Value,
    CommaOrEnd,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arr {
    ValueOrEnd,
    Value,
    CommaOrEnd,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ctx {
    Obj(Obj),
    Arr(Arr),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Num {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    E,
    ESign,
    Exp,
}

impl Num {
    fn complete(self) -> bool {
        matches!(self, Num::Zero | Num::Int | Num::Frac | Num::Exp)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Scalar {
    None,
    /// Inside a string; `key` says whether it is an object key; `esc` is 0 (plain), 1 (after a
    /// backslash) or 2..=5 (hex digits still owed, plus one).
    Str {
        key: bool,
        esc: u8,
    },
    Num(Num),
    /// Inside `true`, `false` or `null`: which word and how many letters were read.
    Word(&'static [u8], usize),
}

/// The state of an object being written.
#[derive(Clone, Debug)]
pub struct Json {
    stack: Vec<Ctx>,
    scalar: Scalar,
    started: bool,
    done: bool,
}

impl Default for Json {
    fn default() -> Self {
        Json::new()
    }
}

const MAX_DEPTH: usize = 64;

impl Json {
    /// Nothing written yet.
    pub fn new() -> Json {
        Json {
            stack: Vec::new(),
            scalar: Scalar::None,
            started: false,
            done: false,
        }
    }

    /// Whether a whole object has been written (only white space may follow).
    pub fn done(&self) -> bool {
        self.done
    }

    /// Whether `bytes` may follow what has been written. Leaves `self` unchanged either way.
    pub fn allows(&self, bytes: &[u8]) -> bool {
        let mut t = self.clone();
        bytes.iter().all(|&b| t.push(b))
    }

    /// Reads one more byte; false if it cannot be part of the object (the state is then unusable).
    pub fn push(&mut self, b: u8) -> bool {
        if self.done {
            return is_ws(b);
        }
        match self.scalar {
            Scalar::Str { key, esc } => return self.in_string(b, key, esc),
            Scalar::Word(w, n) => {
                if b == w[n] {
                    self.scalar = if n + 1 == w.len() {
                        Scalar::None
                    } else {
                        Scalar::Word(w, n + 1)
                    };
                    if n + 1 == w.len() {
                        self.value_finished();
                    }
                    return true;
                }
                return false;
            }
            Scalar::Num(n) => {
                if let Some(next) = num_step(n, b) {
                    self.scalar = Scalar::Num(next);
                    return true;
                }
                if !n.complete() {
                    return false;
                }
                self.scalar = Scalar::None;
                self.value_finished();
                // The byte that ended the number is read again as what follows it.
            }
            Scalar::None => {}
        }
        if is_ws(b) {
            return true;
        }
        if !self.started {
            if b != b'{' {
                return false;
            }
            self.started = true;
            self.stack.push(Ctx::Obj(Obj::KeyOrEnd));
            return true;
        }
        let Some(top) = self.stack.last().copied() else {
            return false;
        };
        match top {
            Ctx::Obj(Obj::KeyOrEnd) => match b {
                b'"' => self.begin_string(true),
                b'}' => self.close(),
                _ => false,
            },
            Ctx::Obj(Obj::Key) => b == b'"' && self.begin_string(true),
            Ctx::Obj(Obj::Colon) => {
                if b == b':' {
                    self.set_top(Ctx::Obj(Obj::Value));
                    true
                } else {
                    false
                }
            }
            Ctx::Obj(Obj::Value) | Ctx::Arr(Arr::Value) => self.begin_value(b),
            Ctx::Arr(Arr::ValueOrEnd) => {
                if b == b']' {
                    self.close()
                } else {
                    self.begin_value(b)
                }
            }
            Ctx::Obj(Obj::CommaOrEnd) => match b {
                b',' => {
                    self.set_top(Ctx::Obj(Obj::Key));
                    true
                }
                b'}' => self.close(),
                _ => false,
            },
            Ctx::Arr(Arr::CommaOrEnd) => match b {
                b',' => {
                    self.set_top(Ctx::Arr(Arr::Value));
                    true
                }
                b']' => self.close(),
                _ => false,
            },
        }
    }

    fn set_top(&mut self, c: Ctx) {
        if let Some(t) = self.stack.last_mut() {
            *t = c;
        }
    }

    fn begin_string(&mut self, key: bool) -> bool {
        self.scalar = Scalar::Str { key, esc: 0 };
        true
    }

    fn begin_value(&mut self, b: u8) -> bool {
        match b {
            b'"' => self.begin_string(false),
            b'{' | b'[' => {
                if self.stack.len() >= MAX_DEPTH {
                    return false;
                }
                self.stack.push(if b == b'{' {
                    Ctx::Obj(Obj::KeyOrEnd)
                } else {
                    Ctx::Arr(Arr::ValueOrEnd)
                });
                true
            }
            b'-' => {
                self.scalar = Scalar::Num(Num::Minus);
                true
            }
            b'0' => {
                self.scalar = Scalar::Num(Num::Zero);
                true
            }
            b'1'..=b'9' => {
                self.scalar = Scalar::Num(Num::Int);
                true
            }
            b't' => {
                self.scalar = Scalar::Word(b"true", 1);
                true
            }
            b'f' => {
                self.scalar = Scalar::Word(b"false", 1);
                true
            }
            b'n' => {
                self.scalar = Scalar::Word(b"null", 1);
                true
            }
            _ => false,
        }
    }

    fn in_string(&mut self, b: u8, key: bool, esc: u8) -> bool {
        let next = match esc {
            0 => match b {
                b'"' => {
                    self.scalar = Scalar::None;
                    if key {
                        self.set_top(Ctx::Obj(Obj::Colon));
                    } else {
                        self.value_finished();
                    }
                    return true;
                }
                b'\\' => 1,
                0..=0x1f => return false,
                _ => 0,
            },
            1 => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => 0,
                b'u' => 5,
                _ => return false,
            },
            n => {
                if b.is_ascii_hexdigit() {
                    if n == 2 {
                        0
                    } else {
                        n - 1
                    }
                } else {
                    return false;
                }
            }
        };
        self.scalar = Scalar::Str { key, esc: next };
        true
    }

    /// A value (string, number, word or closed container) ended inside the container on top.
    fn value_finished(&mut self) {
        match self.stack.last().copied() {
            Some(Ctx::Obj(_)) => self.set_top(Ctx::Obj(Obj::CommaOrEnd)),
            Some(Ctx::Arr(_)) => self.set_top(Ctx::Arr(Arr::CommaOrEnd)),
            None => {}
        }
    }

    fn close(&mut self) -> bool {
        self.stack.pop();
        if self.stack.is_empty() {
            self.done = true;
        } else {
            self.value_finished();
        }
        true
    }
}

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

fn num_step(n: Num, b: u8) -> Option<Num> {
    let digit = b.is_ascii_digit();
    match n {
        Num::Minus => match b {
            b'0' => Some(Num::Zero),
            b'1'..=b'9' => Some(Num::Int),
            _ => None,
        },
        Num::Zero => match b {
            b'.' => Some(Num::Dot),
            b'e' | b'E' => Some(Num::E),
            _ => None,
        },
        Num::Int => match b {
            b'.' => Some(Num::Dot),
            b'e' | b'E' => Some(Num::E),
            _ if digit => Some(Num::Int),
            _ => None,
        },
        Num::Dot => digit.then_some(Num::Frac),
        Num::Frac => match b {
            b'e' | b'E' => Some(Num::E),
            _ if digit => Some(Num::Frac),
            _ => None,
        },
        Num::E => match b {
            b'+' | b'-' => Some(Num::ESign),
            _ if digit => Some(Num::Exp),
            _ => None,
        },
        Num::ESign => digit.then_some(Num::Exp),
        Num::Exp => digit.then_some(Num::Exp),
    }
}

/// Among the `candidates` (token ids, best first), the first whose bytes may come next; when the
/// object is complete, `None` (the answer should end).
pub fn first_allowed(
    state: &Json,
    candidates: impl Iterator<Item = u32>,
    bytes_of: &dyn Fn(u32) -> Vec<u8>,
) -> Option<u32> {
    if state.done() {
        return None;
    }
    candidates.into_iter().find(|&id| {
        let b = bytes_of(id);
        !b.is_empty() && state.allows(&b)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(s: &str) -> bool {
        let mut j = Json::new();
        s.bytes().all(|b| j.push(b)) && j.done()
    }

    fn prefix(s: &str) -> bool {
        Json::new().allows(s.as_bytes())
    }

    #[test]
    fn valid_objects_are_accepted_whole() {
        for s in [
            "{}",
            " {\n} ",
            r#"{"a":1}"#,
            r#"{"a": -12.5e+3, "b": [1, 2, {"c": null}], "d": "x\"y\\z\né", "e": true, "f": false}"#,
            r#"{"k":[]}"#,
            r#"{"k":[[],[[]],{}]}"#,
            r#"{"n":0}"#,
            r#"{"n":0.5}"#,
            r#"{"n":10}"#,
            "{\"é\": \"नमस्ते\"}",
        ] {
            assert!(ok(s), "{s}");
        }
    }

    #[test]
    fn broken_text_is_refused_at_the_first_wrong_byte() {
        for s in [
            "[1]",
            "x",
            r#"{"a"}"#,
            r#"{"a":}"#,
            r#"{"a":1,}"#,
            r#"{a:1}"#,
            r#"{"a":01}"#,
            r#"{"a":1.}"#,
            r#"{"a":.5}"#,
            r#"{"a":-}"#,
            r#"{"a":1e}"#,
            r#"{"a":tru}"#,
            r#"{"a":nul1}"#,
            "{\"a\":\"line\nbreak\"}",
            r#"{"a":"\x"}"#,
            r#"{"a":"\u12g4"}"#,
            r#"{"a":[1,]}"#,
            r#"{"a":1}}"#,
            r#"{"a":1} x"#,
            r#"{"a":'b'}"#,
        ] {
            assert!(!ok(s), "{s}");
        }
        assert!(
            prefix(r#"{"a":[1,{"b":"x"#)
                && prefix(r#"{"a":1"#)
                && prefix(r#"{"a":-"#)
                && prefix(r#"{"a":"\u00"#)
        );
        assert!(!prefix(r#"{"a":1x"#));
    }

    #[test]
    fn a_finished_object_takes_only_white_space() {
        let mut j = Json::new();
        assert!(r#"{"a":1}"#.bytes().all(|b| j.push(b)) && j.done());
        assert!(j.allows(b" \n") && !j.allows(b"{") && !j.allows(b","));
        assert_eq!(
            first_allowed(&j, [1u32].into_iter(), &|_| b"x".to_vec()),
            None
        );
    }

    #[test]
    fn numbers_end_on_the_next_structural_byte() {
        assert!(ok(r#"{"a":12,"b":3.5e2}"#) && ok(r#"{"a":[1,2]}"#) && ok(r#"{"a":1 }"#));
        assert!(!ok(r#"{"a":1 2}"#));
    }

    #[test]
    fn depth_is_limited_and_allows_leaves_the_state_alone() {
        let deep = format!("{{\"a\":{}", "[".repeat(70));
        assert!(!prefix(&deep));
        let j = Json::new();
        assert!(j.allows(b"{\"a\":1}"));
        assert!(!j.done() && j.allows(b"{"));
    }

    #[test]
    fn the_first_allowed_token_is_chosen_in_order() {
        let mut j = Json::new();
        assert!(j.push(b'{'));
        let table: Vec<Vec<u8>> = vec![b"hello".to_vec(), b"}".to_vec(), vec![], b"\"k\"".to_vec()];
        let pick = first_allowed(&j, 0..4, &|id| table[id as usize].clone());
        assert_eq!(pick, Some(1));
        let pick = first_allowed(&j, [0u32, 2, 3].into_iter(), &|id| {
            table[id as usize].clone()
        });
        assert_eq!(pick, Some(3));
    }
}
