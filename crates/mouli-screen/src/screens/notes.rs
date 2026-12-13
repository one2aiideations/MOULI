//! Notes: short notes of a few lines each. `n` starts a new one, Enter edits the chosen one, Esc
//! finishes. With a data disk they are kept, otherwise they last until power-off and the screen
//! says so.
//!
//! Editing adds at the end of the note (type, Enter for a new line, Backspace). That is all it does
//! for now; for longer writing use Studio.

use crate::grid::{theme, Grid, Rect};
use crate::key::Key;
use crate::screen::{Action, Cursor, Screen};
use crate::textstore::{escape, unescape};

/// Most notes kept.
pub const MAX_NOTES: usize = 200;
/// Longest note, in characters.
pub const MAX_NOTE: usize = 8000;

/// The Notes screen.
#[derive(Debug, Clone, Default)]
pub struct NotesScreen {
    /// The notes, in the order made.
    pub notes: Vec<String>,
    cursor: Cursor,
    editing: bool,
    confirm: Option<usize>,
    /// Whether a data disk keeps the notes.
    pub kept: bool,
    dirty: bool,
    /// A message under the list.
    pub message: String,
}

fn title(note: &str) -> &str {
    let first = note.lines().next().unwrap_or("").trim();
    if first.is_empty() {
        "(empty)"
    } else {
        first
    }
}

impl NotesScreen {
    /// The notes as the text to keep: one line per note.
    #[must_use]
    pub fn to_text(&self) -> String {
        self.notes
            .iter()
            .map(|n| format!("{}\n", escape(n)))
            .collect()
    }

    /// Replaces the notes with what [`Self::to_text`] wrote.
    pub fn load(&mut self, text: &str) {
        self.notes = text
            .lines()
            .map(|l| unescape(l).chars().take(MAX_NOTE).collect::<String>())
            .filter(|n| !n.trim().is_empty())
            .take(MAX_NOTES)
            .collect();
        self.cursor = Cursor::default();
        self.editing = false;
        self.confirm = None;
        self.dirty = false;
    }

    /// True once after the notes changed, so the host knows to keep them.
    pub fn take_dirty(&mut self) -> bool {
        std::mem::take(&mut self.dirty)
    }

    /// Whether a note is being edited.
    #[must_use]
    pub fn editing(&self) -> bool {
        self.editing
    }

    fn current(&mut self) -> Option<&mut String> {
        self.notes.get_mut(self.cursor.selected)
    }

    fn finish(&mut self) {
        self.editing = false;
        let i = self.cursor.selected;
        if self.notes.get(i).is_some_and(|n| n.trim().is_empty()) {
            self.notes.remove(i);
            self.cursor.clamp(self.notes.len());
            self.dirty = true;
        }
    }
}

impl Screen for NotesScreen {
    fn on_key(&mut self, key: Key) -> Action {
        let len = self.notes.len();
        if self.editing {
            match key {
                Key::Char(c) if !c.is_control() => {
                    if let Some(n) = self.current().filter(|n| n.chars().count() < MAX_NOTE) {
                        n.push(c);
                        self.dirty = true;
                    }
                }
                Key::Enter => {
                    if let Some(n) = self.current().filter(|n| n.chars().count() < MAX_NOTE) {
                        n.push('\n');
                        self.dirty = true;
                    }
                }
                Key::Backspace => {
                    if let Some(n) = self.current() {
                        if n.pop().is_some() {
                            self.dirty = true;
                        }
                    }
                }
                Key::Esc => self.finish(),
                _ => {}
            }
            return Action::None;
        }
        match key {
            Key::Up => {
                self.cursor.step(-1, len);
                self.confirm = None;
            }
            Key::Down => {
                self.cursor.step(1, len);
                self.confirm = None;
            }
            Key::Home => self.cursor.jump(false, len),
            Key::End => self.cursor.jump(true, len),
            Key::Char('n' | 'N') => {
                if len >= MAX_NOTES {
                    self.message =
                        format!("There are {MAX_NOTES} notes already. Remove one first.");
                } else {
                    self.notes.push(String::new());
                    self.cursor.selected = self.notes.len() - 1;
                    self.editing = true;
                    self.confirm = None;
                    self.message.clear();
                }
            }
            Key::Enter if len > 0 => {
                self.editing = true;
                self.confirm = None;
            }
            Key::Char('d' | 'D') | Key::Delete => {
                let i = self.cursor.selected;
                if i < len {
                    if self.confirm == Some(i) {
                        self.confirm = None;
                        let gone = self.notes.remove(i);
                        self.cursor.clamp(self.notes.len());
                        self.dirty = true;
                        self.message = format!("Removed: {}", title(&gone));
                    } else {
                        self.confirm = Some(i);
                        self.message = format!(
                            "Press d again to remove \"{}\". Esc cancels.",
                            title(&self.notes[i])
                        );
                    }
                }
            }
            Key::Esc if self.confirm.is_some() => {
                self.confirm = None;
                self.message = "Not removed.".into();
            }
            _ => {}
        }
        Action::None
    }

    fn draw(&self, g: &mut Grid, area: Rect) {
        g.boxed(area, Some("Notes"), theme::accent(), theme::bg());
        let inner = area.inset(1);
        if inner.w < 24 || inner.h < 8 {
            return;
        }
        let keep = if self.kept {
            ""
        } else {
            "  (not kept after power-off: no data disk)"
        };
        g.text_fit(
            inner.x + 1,
            inner.y,
            inner.w - 2,
            &format!("{} notes{keep}", self.notes.len()),
            theme::dim(),
            theme::bg(),
        );
        let list_h = (inner.h / 3).clamp(3, 8);
        let list_top = inner.y + 2;
        if self.notes.is_empty() {
            g.text(
                inner.x + 2,
                list_top,
                "No notes. Press n to write one.",
                theme::dim(),
                theme::bg(),
            );
        } else {
            let top = self.cursor.window(list_h);
            for (i, note) in self.notes.iter().enumerate().skip(top).take(list_h) {
                let y = list_top + (i - top);
                let sel = i == self.cursor.selected;
                let bg = if sel { theme::select() } else { theme::bg() };
                g.fill(Rect::new(inner.x, y, inner.w, 1), bg);
                g.text_fit(inner.x + 2, y, inner.w - 3, title(note), theme::text(), bg);
            }
        }
        let body_top = list_top + list_h + 1;
        if let Some(note) = self.notes.get(self.cursor.selected) {
            let lines: Vec<&str> = note.split('\n').collect();
            let rows = (inner.y + inner.h).saturating_sub(body_top + 2);
            let start = lines.len().saturating_sub(rows.max(1));
            for (n, l) in lines.iter().enumerate().skip(start).take(rows) {
                let cursor = self.editing && n + 1 == lines.len();
                let text = if cursor {
                    format!("{l}_")
                } else {
                    (*l).to_string()
                };
                g.text_fit(
                    inner.x + 1,
                    body_top + (n - start),
                    inner.w - 2,
                    &text,
                    theme::text(),
                    theme::bg(),
                );
            }
        }
        if !self.message.is_empty() {
            g.text_fit(
                inner.x + 1,
                inner.y + inner.h - 1,
                inner.w - 2,
                &self.message,
                theme::warn(),
                theme::bg(),
            );
        }
    }

    fn hints(&self) -> String {
        if self.editing {
            "type to write  Enter new line  Backspace  Esc finish".into()
        } else {
            "n new  Enter edit  Up/Down choose  d remove (twice)".into()
        }
    }

    fn copy_text(&self) -> Option<String> {
        self.notes
            .get(self.cursor.selected)
            .filter(|n| !n.is_empty())
            .cloned()
    }

    fn cut_text(&mut self) -> Option<String> {
        if !self.editing {
            return None;
        }
        let n = self.current()?;
        if n.is_empty() {
            return None;
        }
        let text = std::mem::take(n);
        self.dirty = true;
        Some(text)
    }

    fn paste_text(&mut self, text: &str) {
        if !self.editing {
            return;
        }
        let text = text.replace("\r\n", "\n");
        let mut changed = false;
        if let Some(n) = self.current() {
            for c in text.chars().filter(|c| *c == '\n' || !c.is_control()) {
                if n.chars().count() >= MAX_NOTE {
                    break;
                }
                n.push(c);
                changed = true;
            }
        }
        self.dirty |= changed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn type_text(s: &mut NotesScreen, t: &str) {
        for c in t.chars() {
            s.on_key(if c == '\n' { Key::Enter } else { Key::Char(c) });
        }
    }

    fn write(s: &mut NotesScreen, t: &str) {
        s.on_key(Key::Char('n'));
        type_text(s, t);
        s.on_key(Key::Esc);
    }

    #[test]
    fn n_starts_a_note_typing_fills_it_and_escape_keeps_it() {
        let mut s = NotesScreen::default();
        write(&mut s, "Shopping\nmilk\neggs");
        assert_eq!(s.notes, vec!["Shopping\nmilk\neggs"]);
        assert!(!s.editing());
        assert!(s.take_dirty());
        // Backspace removes, Enter in the list edits the chosen note.
        s.on_key(Key::Enter);
        s.on_key(Key::Backspace);
        type_text(&mut s, "s!");
        s.on_key(Key::Esc);
        assert_eq!(s.notes[0], "Shopping\nmilk\neggs!");
    }

    #[test]
    fn an_empty_note_is_dropped_when_finished() {
        let mut s = NotesScreen::default();
        s.on_key(Key::Char('n'));
        s.on_key(Key::Esc);
        assert!(s.notes.is_empty());
        write(&mut s, "   ");
        assert!(s.notes.is_empty());
        s.on_key(Key::Enter);
        assert!(!s.editing(), "nothing to edit");
    }

    #[test]
    fn remove_needs_two_presses_and_escape_cancels() {
        let mut s = NotesScreen::default();
        write(&mut s, "one");
        write(&mut s, "two");
        s.on_key(Key::Char('d'));
        assert!(s.message.contains("again") && s.notes.len() == 2);
        s.on_key(Key::Esc);
        assert_eq!(s.message, "Not removed.");
        s.on_key(Key::Up);
        s.on_key(Key::Char('d'));
        s.on_key(Key::Char('d'));
        assert_eq!(s.notes, vec!["two"]);
        assert!(s.message.contains("Removed: one"));
        // Moving away cancels a pending removal.
        s.on_key(Key::Char('d'));
        s.on_key(Key::Down);
        s.on_key(Key::Char('d'));
        assert_eq!(s.notes.len(), 1, "a different first press asks again");
    }

    #[test]
    fn notes_are_kept_as_text_with_line_breaks_and_come_back_the_same() {
        let mut s = NotesScreen::default();
        write(&mut s, "A\\B\nline two");
        write(&mut s, "second");
        let text = s.to_text();
        assert_eq!(text.lines().count(), 2, "one line per note: {text:?}");
        let mut t = NotesScreen::default();
        t.load(&text);
        assert_eq!(t.notes, s.notes);
        assert!(!t.take_dirty());
        t.load(&format!("\n   \nok\n{}\n", "z".repeat(MAX_NOTE + 10)));
        assert_eq!(t.notes.len(), 2);
        assert_eq!(t.notes[1].chars().count(), MAX_NOTE);
    }

    #[test]
    fn typing_outside_edit_mode_does_nothing_and_limits_hold() {
        let mut s = NotesScreen::default();
        type_text(&mut s, "xyz");
        assert!(s.notes.is_empty() && !s.take_dirty());
        for i in 0..MAX_NOTES + 3 {
            write(&mut s, &format!("note {i}"));
        }
        assert_eq!(s.notes.len(), MAX_NOTES);
        assert!(s.message.contains("already"));
        s.on_key(Key::Enter);
        s.paste_text(&"q".repeat(MAX_NOTE * 2));
        assert_eq!(s.notes[s.cursor.selected].chars().count(), MAX_NOTE);
    }

    #[test]
    fn copy_cut_and_paste() {
        let mut s = NotesScreen::default();
        assert_eq!(s.copy_text(), None);
        write(&mut s, "alpha");
        assert_eq!(s.copy_text().as_deref(), Some("alpha"));
        s.paste_text("ignored while not editing");
        assert_eq!(s.notes[0], "alpha");
        assert_eq!(s.cut_text(), None, "cut only while editing");
        s.on_key(Key::Enter);
        s.paste_text("\r\nbeta\x07");
        assert_eq!(s.notes[0], "alpha\nbeta");
        assert_eq!(s.cut_text().as_deref(), Some("alpha\nbeta"));
        assert_eq!(s.notes[0], "");
    }

    #[test]
    fn draws_empty_editing_and_tiny_without_panicking_and_says_when_not_kept() {
        let mut s = NotesScreen::default();
        for (w, h) in [(80, 24), (24, 8), (10, 3), (200, 60)] {
            let mut g = Grid::new(w, h);
            s.draw(&mut g, Rect::new(0, 0, w, h));
        }
        write(&mut s, "Plan\nstep one");
        s.on_key(Key::Enter);
        let mut g = Grid::new(70, 20);
        s.draw(&mut g, Rect::new(0, 0, 70, 20));
        let t = g.to_text();
        assert!(
            t.contains("1 notes") && t.contains("not kept") && t.contains("step one_"),
            "{t}"
        );
        s.kept = true;
        let mut g = Grid::new(70, 20);
        s.draw(&mut g, Rect::new(0, 0, 70, 20));
        assert!(!g.to_text().contains("not kept"));
    }
}
