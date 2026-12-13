//! The calculator's arithmetic: a small hand-written parser, with no evaluation of arbitrary text.
//!
//! It reads numbers, `+ - * / % ^`, brackets, a trailing `%` (percent), `X% of Y`, the constants
//! `pi` and `ans` (the last result), and the functions `sqrt abs round floor ceil`. Numbers are
//! `f64`, so results are shown to 12 significant digits with trailing zeros removed (0.1 + 0.2
//! shows 0.3). Anything else is an error with a plain message.

use std::fmt;

/// What went wrong.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalcError {
    /// Nothing was typed.
    Empty,
    /// A character or word that is not part of the language.
    Unknown(String),
    /// The expression is not well formed (a missing number or bracket).
    Syntax(String),
    /// Division by zero.
    DivideByZero,
    /// The result is not a number or is too large.
    OutOfRange,
    /// Too deeply nested.
    TooDeep,
}

impl fmt::Display for CalcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "Type a sum first."),
            Self::Unknown(s) => write!(f, "I do not know \"{s}\"."),
            Self::Syntax(s) => write!(f, "{s}"),
            Self::DivideByZero => write!(f, "Cannot divide by zero."),
            Self::OutOfRange => write!(f, "That is not a number I can show."),
            Self::TooDeep => write!(f, "Too many brackets."),
        }
    }
}

const MAX_DEPTH: usize = 64;
const MAX_LEN: usize = 200;

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
    Op(char),
    Open,
    Close,
}

fn lex(src: &str) -> Result<Vec<Tok>, CalcError> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            ' ' | '\t' => i += 1,
            '0'..='9' | '.' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let n: f64 = s
                    .parse()
                    .map_err(|_| CalcError::Syntax(format!("\"{s}\" is not a number.")))?;
                out.push(Tok::Num(n));
            }
            'a'..='z' | 'A'..='Z' => {
                let start = i;
                while i < chars.len() && chars[i].is_ascii_alphabetic() {
                    i += 1;
                }
                out.push(Tok::Name(
                    chars[start..i].iter().collect::<String>().to_lowercase(),
                ));
            }
            '+' | '-' | '*' | '/' | '%' | '^' => {
                out.push(Tok::Op(c));
                i += 1;
            }
            '×' => {
                out.push(Tok::Op('*'));
                i += 1;
            }
            '÷' => {
                out.push(Tok::Op('/'));
                i += 1;
            }
            '(' => {
                out.push(Tok::Open);
                i += 1;
            }
            ')' => {
                out.push(Tok::Close);
                i += 1;
            }
            other => return Err(CalcError::Unknown(other.to_string())),
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    at: usize,
    ans: f64,
    depth: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.at)
    }

    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.at).cloned();
        self.at += 1;
        t
    }

    /// `+` and `-`.
    fn sum(&mut self) -> Result<f64, CalcError> {
        let mut v = self.product()?;
        while let Some(Tok::Op(c @ ('+' | '-'))) = self.peek().cloned() {
            self.at += 1;
            let r = self.product()?;
            v = if c == '+' { v + r } else { v - r };
        }
        Ok(v)
    }

    /// `*`, `/` and a binary `%` (remainder), where a `%` followed by nothing that starts a
    /// value is a percent sign handled one level down.
    fn product(&mut self) -> Result<f64, CalcError> {
        let mut v = self.power()?;
        loop {
            match self.peek().cloned() {
                Some(Tok::Op('*')) => {
                    self.at += 1;
                    v *= self.power()?;
                }
                Some(Tok::Op('/')) => {
                    self.at += 1;
                    let r = self.power()?;
                    if r == 0.0 {
                        return Err(CalcError::DivideByZero);
                    }
                    v /= r;
                }
                Some(Tok::Op('%')) if self.starts_value(self.at + 1) => {
                    self.at += 1;
                    let r = self.power()?;
                    if r == 0.0 {
                        return Err(CalcError::DivideByZero);
                    }
                    v %= r;
                }
                // A name directly after a value, such as `2 pi`, is not allowed.
                _ => return Ok(v),
            }
        }
    }

    fn starts_value(&self, at: usize) -> bool {
        match self.toks.get(at) {
            Some(Tok::Num(_) | Tok::Open) => true,
            Some(Tok::Name(n)) => n != "of",
            Some(Tok::Op('-' | '+')) => true,
            _ => false,
        }
    }

    /// `^`, right to left.
    fn power(&mut self) -> Result<f64, CalcError> {
        let base = self.unary()?;
        if let Some(Tok::Op('^')) = self.peek() {
            self.at += 1;
            let exp = self.power()?;
            return Ok(base.powf(exp));
        }
        Ok(base)
    }

    fn unary(&mut self) -> Result<f64, CalcError> {
        match self.peek() {
            Some(Tok::Op('-')) => {
                self.at += 1;
                Ok(-self.unary()?)
            }
            Some(Tok::Op('+')) => {
                self.at += 1;
                self.unary()
            }
            _ => self.postfix(),
        }
    }

    /// A value followed by `%` (percent) and perhaps `of` another value.
    fn postfix(&mut self) -> Result<f64, CalcError> {
        let mut v = self.atom()?;
        while let Some(Tok::Op('%')) = self.peek() {
            if self.starts_value(self.at + 1) {
                break; // a remainder, handled by `product`
            }
            self.at += 1;
            v /= 100.0;
            if matches!(self.peek(), Some(Tok::Name(n)) if n == "of") {
                self.at += 1;
                let whole = self.power()?;
                v *= whole;
            }
        }
        Ok(v)
    }

    fn atom(&mut self) -> Result<f64, CalcError> {
        match self.next() {
            Some(Tok::Num(n)) => Ok(n),
            Some(Tok::Open) => {
                self.depth += 1;
                if self.depth > MAX_DEPTH {
                    return Err(CalcError::TooDeep);
                }
                let v = self.sum()?;
                self.depth -= 1;
                match self.next() {
                    Some(Tok::Close) => Ok(v),
                    _ => Err(CalcError::Syntax("A bracket is not closed.".into())),
                }
            }
            Some(Tok::Name(n)) => match n.as_str() {
                "pi" => Ok(std::f64::consts::PI),
                "ans" => Ok(self.ans),
                "sqrt" | "abs" | "round" | "floor" | "ceil" => {
                    if self.next() != Some(Tok::Open) {
                        return Err(CalcError::Syntax(format!("{n} needs a bracket: {n}(4).")));
                    }
                    self.depth += 1;
                    if self.depth > MAX_DEPTH {
                        return Err(CalcError::TooDeep);
                    }
                    let v = self.sum()?;
                    self.depth -= 1;
                    if self.next() != Some(Tok::Close) {
                        return Err(CalcError::Syntax("A bracket is not closed.".into()));
                    }
                    Ok(match n.as_str() {
                        "sqrt" => {
                            if v < 0.0 {
                                return Err(CalcError::OutOfRange);
                            }
                            v.sqrt()
                        }
                        "abs" => v.abs(),
                        "round" => v.round(),
                        "floor" => v.floor(),
                        _ => v.ceil(),
                    })
                }
                _ => Err(CalcError::Unknown(n)),
            },
            Some(Tok::Op(c)) => Err(CalcError::Syntax(format!(
                "A number is missing before {c}."
            ))),
            Some(Tok::Close) => Err(CalcError::Syntax(
                "A bracket closes that was never opened.".into(),
            )),
            None => Err(CalcError::Syntax("The sum ends too soon.".into())),
        }
    }
}

/// Works out `src`; `ans` is the value of the word `ans`.
///
/// # Errors
/// A [`CalcError`] saying what is wrong.
pub fn evaluate(src: &str, ans: f64) -> Result<f64, CalcError> {
    if src.trim().is_empty() {
        return Err(CalcError::Empty);
    }
    if src.chars().count() > MAX_LEN {
        return Err(CalcError::Syntax("That sum is too long.".into()));
    }
    let toks = lex(src)?;
    let mut p = Parser {
        toks,
        at: 0,
        ans,
        depth: 0,
    };
    let v = p.sum()?;
    if p.at < p.toks.len() {
        return Err(match &p.toks[p.at] {
            Tok::Close => CalcError::Syntax("A bracket closes that was never opened.".into()),
            Tok::Name(n) => CalcError::Unknown(n.clone()),
            _ => CalcError::Syntax("That does not make sense after the number.".into()),
        });
    }
    if v.is_finite() {
        Ok(v)
    } else {
        Err(CalcError::OutOfRange)
    }
}

/// A result as text: 12 significant digits, no trailing zeros, no exponent for ordinary sizes.
#[must_use]
pub fn show(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let s = format!("{v:.11e}");
    // Round-trip through 12 significant digits, then print plainly.
    let rounded: f64 = s.parse().unwrap_or(v);
    let mag = rounded.abs().log10().floor() as i32;
    if !(-6..=15).contains(&mag) {
        let t = format!("{rounded:.11e}");
        let (m, e) = t.split_once('e').unwrap_or((&t, "0"));
        let m = m.trim_end_matches('0').trim_end_matches('.');
        return format!("{m}e{e}");
    }
    let decimals = (11 - mag).clamp(0, 17) as usize;
    let t = format!("{rounded:.decimals$}");
    if t.contains('.') {
        t.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calc(s: &str) -> String {
        match evaluate(s, 0.0) {
            Ok(v) => show(v),
            Err(e) => format!("error: {e}"),
        }
    }

    #[test]
    fn arithmetic_follows_the_usual_order_and_brackets() {
        assert_eq!(calc("1+2*3"), "7");
        assert_eq!(calc("(1+2)*3"), "9");
        assert_eq!(calc("10-4-3"), "3");
        assert_eq!(calc("100/8"), "12.5");
        assert_eq!(calc("2^3^2"), "512", "power goes right to left");
        assert_eq!(
            calc("-2^2"),
            "4",
            "a minus binds to the number first, as most calculators do"
        );
        assert_eq!(calc("7*365"), "2555");
        assert_eq!(calc("2 × 3 ÷ 4"), "1.5");
    }

    #[test]
    fn decimals_do_not_show_binary_noise() {
        assert_eq!(calc("0.1+0.2"), "0.3");
        assert_eq!(calc("1/3"), "0.333333333333");
        assert_eq!(calc("2/3"), "0.666666666667");
        assert_eq!(calc("1e"), "error: I do not know \"e\".");
        assert_eq!(calc("1000000*1000000"), "1000000000000");
        assert_eq!(calc("10^20"), "1e20");
        assert_eq!(calc("1/1000000000"), "1e-9");
    }

    #[test]
    fn percent_of_and_remainder_are_told_apart() {
        assert_eq!(calc("12.5% of 840"), "105");
        assert_eq!(calc("50%"), "0.5");
        assert_eq!(calc("200*10%"), "20");
        assert_eq!(
            calc("10 % 3"),
            "1",
            "a percent sign between two numbers is a remainder"
        );
        assert_eq!(calc("17 % (2+3)"), "2");
    }

    #[test]
    fn functions_constants_and_the_last_answer() {
        assert_eq!(calc("sqrt(144)"), "12");
        assert_eq!(calc("abs(0-5)"), "5");
        assert_eq!(calc("round(2.5)"), "3");
        assert_eq!(calc("floor(2.9)+ceil(2.1)"), "5");
        assert_eq!(calc("pi*2"), "6.28318530718");
        assert_eq!(show(evaluate("ans*2", 21.0).unwrap()), "42");
    }

    #[test]
    fn mistakes_get_plain_messages_and_never_panic() {
        assert_eq!(calc(""), "error: Type a sum first.");
        assert_eq!(calc("   "), "error: Type a sum first.");
        assert_eq!(calc("1/0"), "error: Cannot divide by zero.");
        assert_eq!(calc("5 % 0"), "error: Cannot divide by zero.");
        assert_eq!(calc("sqrt(0-1)"), "error: That is not a number I can show.");
        assert_eq!(calc("(1+2"), "error: A bracket is not closed.");
        assert_eq!(
            calc("1+2)"),
            "error: A bracket closes that was never opened."
        );
        assert_eq!(calc("1+"), "error: The sum ends too soon.");
        assert_eq!(calc("*3"), "error: A number is missing before *.");
        assert_eq!(
            calc("2 3"),
            "error: That does not make sense after the number."
        );
        assert_eq!(calc("abc"), "error: I do not know \"abc\".");
        assert_eq!(calc("1 $ 2"), "error: I do not know \"$\".");
        assert_eq!(calc("1.2.3"), "error: \"1.2.3\" is not a number.");
        assert_eq!(calc("sqrt 4"), "error: sqrt needs a bracket: sqrt(4).");
        assert_eq!(calc("10^1000"), "error: That is not a number I can show.");
        assert_eq!(calc(&"(".repeat(100)), "error: Too many brackets.");
        assert_eq!(calc(&"1+".repeat(150)), "error: That sum is too long.");
    }

    #[test]
    fn no_text_is_ever_run_as_code() {
        for evil in [
            "system('ls')",
            "__import__('os')",
            "1; rm -rf /",
            "`id`",
            "$(id)",
        ] {
            assert!(evaluate(evil, 0.0).is_err(), "{evil}");
        }
    }
}
