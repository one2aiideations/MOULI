//! Calculator: type a sum, press Enter. The arithmetic is in [`crate::calc`].
//!
//! The answers stay on the screen as a short history. `ans` in a new sum means the last answer,
//! Up and Down bring back earlier sums, and Copy takes the last answer.

use crate::calc::{evaluate, show};
use crate::grid::{theme, Grid, Rect};
use crate::key::Key;
use crate::screen::{Action, Screen};

/// Longest sum accepted, in characters.
pub const MAX_SUM: usize = 200;
const KEEP: usize = 100;

/// One line of the history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    /// What was typed.
    pub sum: String,
    /// The answer, or the reason there is none.
    pub result: Result<String, String>,
}

/// The Calculator screen.
#[derive(Debug, Clone, Default)]
pub struct CalculatorScreen {
    /// Earlier sums, oldest first.
    pub history: Vec<Line>,
    input: String,
    last: f64,
    /// Where Up/Down has got to in the history (counted back from the newest).
    recall: Option<usize>,
}

impl CalculatorScreen {
    /// The sum being typed.
    #[must_use]
    pub fn input(&self) -> &str {
        &self.input
    }

    fn enter(&mut self) {
        let sum = self.input.trim().to_string();
        if sum.is_empty() {
            return;
        }
        let result = match evaluate(&sum, self.last) {
            Ok(v) => {
                self.last = v;
                Ok(show(v))
            }
            Err(e) => Err(e.to_string()),
        };
        let ok = result.is_ok();
        self.history.push(Line { sum, result });
        if self.history.len() > KEEP {
            self.history.remove(0);
        }
        self.recall = None;
        if ok {
            self.input.clear();
        }
    }

    fn recall(&mut self, older: bool) {
        let n = self.history.len();
        if n == 0 {
            return;
        }
        let next = match (self.recall, older) {
            (None, true) => Some(0),
            (Some(i), true) => Some((i + 1).min(n - 1)),
            (Some(0), false) | (None, false) => None,
            (Some(i), false) => Some(i - 1),
        };
        self.recall = next;
        self.input = match next {
            Some(i) => self.history[n - 1 - i].sum.clone(),
            None => String::new(),
        };
    }

    fn accepts(c: char) -> bool {
        c.is_ascii_alphanumeric() || " +-*/%^().×÷".contains(c)
    }
}

impl Screen for CalculatorScreen {
    fn on_key(&mut self, key: Key) -> Action {
        match key {
            Key::Char(c) if Self::accepts(c) && self.input.chars().count() < MAX_SUM => {
                self.input.push(c);
                self.recall = None;
            }
            Key::Backspace => {
                self.input.pop();
                self.recall = None;
            }
            Key::Esc => {
                self.input.clear();
                self.recall = None;
            }
            Key::Enter => self.enter(),
            Key::Up => self.recall(true),
            Key::Down => self.recall(false),
            _ => {}
        }
        Action::None
    }

    fn draw(&self, g: &mut Grid, area: Rect) {
        g.boxed(area, Some("Calculator"), theme::accent(), theme::bg());
        let inner = area.inset(1);
        if inner.w < 20 || inner.h < 5 {
            return;
        }
        let rows = inner.h - 2;
        let shown = self.history.len().min(rows / 2);
        let first = self.history.len() - shown;
        for (n, line) in self.history[first..].iter().enumerate() {
            let y = inner.y + n * 2;
            g.text_fit(
                inner.x + 1,
                y,
                inner.w - 2,
                &line.sum,
                theme::dim(),
                theme::bg(),
            );
            match &line.result {
                Ok(v) => {
                    let text = format!("= {v}");
                    let w = text.chars().count();
                    let x = (inner.x + inner.w).saturating_sub(w + 2).max(inner.x + 1);
                    g.text_fit(x, y + 1, inner.w - 2, &text, theme::text(), theme::bg());
                }
                Err(e) => g.text_fit(
                    inner.x + 1,
                    y + 1,
                    inner.w - 2,
                    e,
                    theme::warn(),
                    theme::bg(),
                ),
            }
        }
        if self.history.is_empty() {
            g.text(
                inner.x + 1,
                inner.y,
                "Type a sum, for example 12.5% of 840",
                theme::dim(),
                theme::bg(),
            );
        }
        let y = inner.y + inner.h - 1;
        g.fill(Rect::new(inner.x, y, inner.w, 1), theme::select());
        let line = format!("> {}_", self.input);
        g.text_fit(
            inner.x + 1,
            y,
            inner.w - 2,
            &line,
            theme::text(),
            theme::select(),
        );
    }

    fn hints(&self) -> String {
        "Enter work out  Up/Down earlier sums  Esc clear  ans = last answer".into()
    }

    fn copy_text(&self) -> Option<String> {
        if !self.input.is_empty() {
            return Some(self.input.clone());
        }
        self.history
            .iter()
            .rev()
            .find_map(|l| l.result.as_ref().ok().cloned())
    }

    fn cut_text(&mut self) -> Option<String> {
        if self.input.is_empty() {
            return None;
        }
        self.recall = None;
        Some(std::mem::take(&mut self.input))
    }

    fn paste_text(&mut self, text: &str) {
        for c in text.chars().filter(|c| Self::accepts(*c)) {
            if self.input.chars().count() >= MAX_SUM {
                break;
            }
            self.input.push(c);
        }
        self.recall = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn type_text(s: &mut CalculatorScreen, t: &str) {
        for c in t.chars() {
            s.on_key(Key::Char(c));
        }
    }

    fn run(s: &mut CalculatorScreen, sum: &str) {
        type_text(s, sum);
        s.on_key(Key::Enter);
    }

    #[test]
    fn enter_works_out_the_sum_keeps_it_and_ans_is_the_last_answer() {
        let mut s = CalculatorScreen::default();
        run(&mut s, "12.5% of 840");
        assert_eq!(s.history[0].result, Ok("105".into()));
        assert_eq!(s.input(), "");
        run(&mut s, "ans*2");
        assert_eq!(s.history[1].result, Ok("210".into()));
    }

    #[test]
    fn a_mistake_is_shown_and_the_sum_stays_to_be_fixed() {
        let mut s = CalculatorScreen::default();
        run(&mut s, "1/0");
        assert_eq!(s.history[0].result, Err("Cannot divide by zero.".into()));
        assert_eq!(s.input(), "1/0");
        s.on_key(Key::Backspace);
        type_text(&mut s, "2");
        s.on_key(Key::Enter);
        assert_eq!(s.history[1].result, Ok("0.5".into()));
        // An empty line does nothing.
        s.on_key(Key::Enter);
        assert_eq!(s.history.len(), 2);
        // A failed sum does not change `ans`.
        run(&mut s, "sqrt(0-4)");
        s.on_key(Key::Esc);
        run(&mut s, "ans");
        assert_eq!(s.history.last().unwrap().result, Ok("0.5".into()));
    }

    #[test]
    fn up_and_down_bring_back_earlier_sums_and_escape_clears() {
        let mut s = CalculatorScreen::default();
        run(&mut s, "1+1");
        run(&mut s, "2+2");
        s.on_key(Key::Up);
        assert_eq!(s.input(), "2+2");
        s.on_key(Key::Up);
        assert_eq!(s.input(), "1+1");
        s.on_key(Key::Up);
        assert_eq!(s.input(), "1+1", "stops at the oldest");
        s.on_key(Key::Down);
        assert_eq!(s.input(), "2+2");
        s.on_key(Key::Down);
        assert_eq!(s.input(), "");
        type_text(&mut s, "9");
        s.on_key(Key::Esc);
        assert_eq!(s.input(), "");
    }

    #[test]
    fn only_sum_characters_are_accepted_and_the_length_and_history_are_capped() {
        let mut s = CalculatorScreen::default();
        type_text(&mut s, "1;`$#&2");
        assert_eq!(s.input(), "12");
        s.paste_text("+3\n*4");
        assert_eq!(s.input(), "12+3*4");
        let mut long = CalculatorScreen::default();
        long.paste_text(&"1".repeat(500));
        assert_eq!(long.input().chars().count(), MAX_SUM);
        let mut many = CalculatorScreen::default();
        for _ in 0..150 {
            run(&mut many, "1+1");
        }
        assert_eq!(many.history.len(), KEEP);
    }

    #[test]
    fn copy_takes_the_sum_or_the_last_answer_and_cut_takes_the_sum() {
        let mut s = CalculatorScreen::default();
        assert_eq!(s.copy_text(), None);
        run(&mut s, "6*7");
        assert_eq!(s.copy_text().as_deref(), Some("42"));
        type_text(&mut s, "1+");
        assert_eq!(s.copy_text().as_deref(), Some("1+"));
        assert_eq!(s.cut_text().as_deref(), Some("1+"));
        assert_eq!(s.cut_text(), None);
    }

    #[test]
    fn draws_at_small_and_large_sizes_without_panicking() {
        let mut s = CalculatorScreen::default();
        for (w, h) in [(80, 24), (20, 5), (10, 3), (200, 60)] {
            let mut g = Grid::new(w, h);
            s.draw(&mut g, Rect::new(0, 0, w, h));
        }
        run(&mut s, "12.5% of 840");
        run(&mut s, "1/0");
        let mut g = Grid::new(60, 12);
        s.draw(&mut g, Rect::new(0, 0, 60, 12));
        let t = g.to_text();
        assert!(
            t.contains("= 105") && t.contains("Cannot divide by zero.") && t.contains("> 1/0_"),
            "{t}"
        );
    }
}
