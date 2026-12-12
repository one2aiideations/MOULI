//! A grid of character cells: the one thing every screen draws into.

/// A colour as `0xRRGGBB`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Color(pub u32);

impl Color {
    /// Red, green and blue as bytes.
    pub fn rgb(self) -> (u8, u8, u8) {
        (
            ((self.0 >> 16) & 0xFF) as u8,
            ((self.0 >> 8) & 0xFF) as u8,
            (self.0 & 0xFF) as u8,
        )
    }
}

/// The palette, in two looks: Classic (the default) and Google's Material Design dark theme.
/// Every text colour keeps at least 4.5:1 contrast against the surfaces it is drawn on, in both
/// looks, which a test checks.
pub mod theme {
    // The look is chosen at run time with `set_mode`; every colour is read through a function so a
    // change shows on the next draw.
    use super::Color;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU8, Ordering};

    /// Which look is in use.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Mode {
        /// Black text on white, grey panels (the default).
        Classic,
        /// Material Design dark theme.
        Dark,
    }

    static MODE: AtomicU8 = AtomicU8::new(0);

    const NO_OVERRIDE: u8 = 255;

    thread_local! {
        static HERE: Cell<u8> = const { Cell::new(NO_OVERRIDE) };
    }

    /// The look in use now.
    pub fn mode() -> Mode {
        let here = HERE.with(Cell::get);
        let v = if here == NO_OVERRIDE {
            MODE.load(Ordering::Relaxed)
        } else {
            here
        };
        if v == 1 {
            Mode::Dark
        } else {
            Mode::Classic
        }
    }

    /// Chooses the look for the calling thread only (`None` goes back to the shared choice).
    /// This lets tests check both looks without disturbing tests running at the same time.
    pub fn set_mode_here(m: Option<Mode>) {
        HERE.with(|h| h.set(m.map_or(NO_OVERRIDE, |m| u8::from(m == Mode::Dark))));
    }

    /// Chooses the look; it applies from the next draw.
    pub fn set_mode(m: Mode) {
        MODE.store(u8::from(m == Mode::Dark), Ordering::Relaxed);
    }

    struct Palette {
        bg: u32,
        panel: u32,
        select: u32,
        text: u32,
        dim: u32,
        accent: u32,
        ok: u32,
        warn: u32,
        bad: u32,
    }

    const CLASSIC: Palette = Palette {
        bg: 0xFFFFFF,
        panel: 0xE0E0E0,
        select: 0xC4C4C4,
        text: 0x000000,
        dim: 0x4D4D4D,
        accent: 0x0D2C8C,
        ok: 0x1B5E20,
        warn: 0x7A5200,
        bad: 0xB71C1C,
    };

    const DARK: Palette = Palette {
        bg: 0x121212,
        panel: 0x1E1E1E,
        select: 0x1E3549,
        text: 0xE0E0E0,
        dim: 0x9E9E9E,
        accent: 0x90CAF9,
        ok: 0x81C784,
        warn: 0xFFD54F,
        bad: 0xE57373,
    };

    fn p() -> &'static Palette {
        match mode() {
            Mode::Classic => &CLASSIC,
            Mode::Dark => &DARK,
        }
    }

    /// Screen background (Dark: Material surface #121212).
    pub fn bg() -> Color {
        Color(p().bg)
    }
    /// A raised panel's background (title and hint strips).
    pub fn panel() -> Color {
        Color(p().panel)
    }
    /// A selected row's background.
    pub fn select() -> Color {
        Color(p().select)
    }
    /// Normal text.
    pub fn text() -> Color {
        Color(p().text)
    }
    /// Secondary text.
    pub fn dim() -> Color {
        Color(p().dim)
    }
    /// Accent (titles, focus, keywords).
    pub fn accent() -> Color {
        Color(p().accent)
    }
    /// Good / allowed / verified.
    pub fn ok() -> Color {
        Color(p().ok)
    }
    /// Needs attention.
    pub fn warn() -> Color {
        Color(p().warn)
    }
    /// Bad / denied / failed.
    pub fn bad() -> Color {
        Color(p().bad)
    }
}

/// One character cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cell {
    /// The character.
    pub ch: char,
    /// Text colour.
    pub fg: Color,
    /// Background colour.
    pub bg: Color,
}

/// A rectangle of cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    /// Left column.
    pub x: usize,
    /// Top row.
    pub y: usize,
    /// Width in cells.
    pub w: usize,
    /// Height in cells.
    pub h: usize,
}

impl Rect {
    /// A rectangle.
    pub const fn new(x: usize, y: usize, w: usize, h: usize) -> Self {
        Self { x, y, w, h }
    }

    /// The rectangle shrunk by `n` cells on every side (empty if too small).
    pub fn inset(self, n: usize) -> Self {
        Self {
            x: self.x + n,
            y: self.y + n,
            w: self.w.saturating_sub(2 * n),
            h: self.h.saturating_sub(2 * n),
        }
    }
}

/// A `cols` by `rows` grid of cells. Drawing outside it is silently clipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grid {
    cols: usize,
    rows: usize,
    cells: Vec<Cell>,
}

impl Grid {
    /// A grid filled with spaces.
    pub fn new(cols: usize, rows: usize) -> Self {
        let blank = Cell {
            ch: ' ',
            fg: theme::text(),
            bg: theme::bg(),
        };
        Self {
            cols,
            rows,
            cells: vec![blank; cols * rows],
        }
    }

    /// Width in cells.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Height in cells.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The whole grid as a rectangle.
    pub fn area(&self) -> Rect {
        Rect::new(0, 0, self.cols, self.rows)
    }

    /// The cell at (`col`, `row`), if inside the grid.
    pub fn get(&self, col: usize, row: usize) -> Option<Cell> {
        if col < self.cols && row < self.rows {
            self.cells.get(row * self.cols + col).copied()
        } else {
            None
        }
    }

    /// Sets one cell (ignored when outside the grid).
    pub fn put(&mut self, col: usize, row: usize, ch: char, fg: Color, bg: Color) {
        if col < self.cols && row < self.rows {
            if let Some(c) = self.cells.get_mut(row * self.cols + col) {
                *c = Cell { ch, fg, bg };
            }
        }
    }

    /// Fills a rectangle with spaces on `bg`.
    pub fn fill(&mut self, r: Rect, bg: Color) {
        for y in r.y..r.y.saturating_add(r.h) {
            for x in r.x..r.x.saturating_add(r.w) {
                self.put(x, y, ' ', theme::text(), bg);
            }
        }
    }

    /// Writes `s` starting at (`col`, `row`), clipped to the grid. Control characters become
    /// spaces. Returns how many cells were written.
    pub fn text(&mut self, col: usize, row: usize, s: &str, fg: Color, bg: Color) -> usize {
        let mut n = 0;
        for ch in s.chars() {
            let ch = if ch.is_control() { ' ' } else { ch };
            if col + n >= self.cols {
                break;
            }
            self.put(col + n, row, ch, fg, bg);
            n += 1;
        }
        n
    }

    /// Writes `s` into at most `width` cells; when it does not fit, the end is replaced by `..`.
    pub fn text_fit(
        &mut self,
        col: usize,
        row: usize,
        width: usize,
        s: &str,
        fg: Color,
        bg: Color,
    ) {
        let shown = fit(s, width);
        let n = self.text(col, row, &shown, fg, bg);
        for i in n..width {
            self.put(col + i, row, ' ', fg, bg);
        }
    }

    /// Draws a single-line box. When `title` is given it sits in the top edge.
    pub fn boxed(&mut self, r: Rect, title: Option<&str>, edge: Color, bg: Color) {
        if r.w < 2 || r.h < 2 {
            return;
        }
        let (x2, y2) = (r.x + r.w - 1, r.y + r.h - 1);
        for x in r.x + 1..x2 {
            self.put(x, r.y, '\u{2500}', edge, bg);
            self.put(x, y2, '\u{2500}', edge, bg);
        }
        for y in r.y + 1..y2 {
            self.put(r.x, y, '\u{2502}', edge, bg);
            self.put(x2, y, '\u{2502}', edge, bg);
        }
        self.put(r.x, r.y, '\u{250C}', edge, bg);
        self.put(x2, r.y, '\u{2510}', edge, bg);
        self.put(r.x, y2, '\u{2514}', edge, bg);
        self.put(x2, y2, '\u{2518}', edge, bg);
        if let Some(t) = title {
            // Corner, one line segment, a space, the title, a space, then the line again.
            let room = r.w.saturating_sub(6);
            if room > 0 {
                let label = fit(t, room);
                self.put(r.x + 2, r.y, ' ', edge, bg);
                let n = self.text(r.x + 3, r.y, &label, theme::text(), bg);
                self.put(r.x + 3 + n, r.y, ' ', edge, bg);
            }
        }
    }

    /// A horizontal bar of `width` cells starting at `at` (column, row), filled in proportion to
    /// `part` of `whole`.
    pub fn bar(
        &mut self,
        at: (usize, usize),
        width: usize,
        part: u64,
        whole: u64,
        fg: Color,
        bg: Color,
    ) {
        let (col, row) = at;
        let filled = if whole == 0 {
            0
        } else {
            ((u128::from(part.min(whole)) * width as u128) / u128::from(whole)) as usize
        };
        for i in 0..width {
            if i < filled {
                self.put(col + i, row, '\u{2588}', fg, bg);
            } else {
                self.put(col + i, row, '\u{2591}', theme::dim(), bg);
            }
        }
    }

    /// The grid as plain text, one line per row with trailing spaces removed (for tests).
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for row in 0..self.rows {
            let line: String = (0..self.cols)
                .filter_map(|c| self.get(c, row))
                .map(|c| c.ch)
                .collect();
            out.push_str(line.trim_end());
            out.push('\n');
        }
        out
    }

    /// The text of one row with trailing spaces removed.
    pub fn row_text(&self, row: usize) -> String {
        (0..self.cols)
            .filter_map(|c| self.get(c, row))
            .map(|c| c.ch)
            .collect::<String>()
            .trim_end()
            .to_string()
    }
}

/// Shortens `s` to at most `width` characters, ending in `..` when it was cut.
pub fn fit(s: &str, width: usize) -> String {
    let count = s.chars().count();
    if count <= width {
        return s
            .chars()
            .map(|c| if c.is_control() { ' ' } else { c })
            .collect();
    }
    if width <= 2 {
        return ".".repeat(width);
    }
    let mut out: String = s
        .chars()
        .take(width - 2)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    out.push_str("..");
    out
}

/// Breaks `text` into lines of at most `width` characters, at spaces where possible. Explicit
/// newlines are kept; a word longer than a line is split.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines = Vec::new();
    for para in text.split('\n') {
        let mut line = String::new();
        let mut len = 0;
        for word in para.split(' ') {
            let mut w: Vec<char> = word.chars().collect();
            // Split an over-long word across lines.
            while w.len() > width {
                if len > 0 {
                    lines.push(std::mem::take(&mut line));
                    len = 0;
                }
                let head: String = w.drain(..width).collect();
                lines.push(head);
            }
            let wl = w.len();
            if len > 0 && len + 1 + wl > width {
                lines.push(std::mem::take(&mut line));
                len = 0;
            }
            if len > 0 {
                line.push(' ');
                len += 1;
            }
            line.extend(w);
            len += wl;
        }
        lines.push(line);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawing_outside_the_grid_is_clipped_not_a_panic() {
        let mut g = Grid::new(5, 2);
        assert_eq!(g.text(3, 0, "abcdef", theme::text(), theme::bg()), 2);
        g.put(99, 99, 'x', theme::text(), theme::bg());
        g.fill(Rect::new(4, 1, 50, 50), theme::panel());
        assert_eq!(g.get(5, 0), None);
        assert_eq!(g.get(4, 1).map(|c| c.bg), Some(theme::panel()));
        assert_eq!(g.to_text(), "   ab\n\n");
    }

    #[test]
    fn control_characters_never_reach_the_screen() {
        let mut g = Grid::new(6, 1);
        g.text(0, 0, "a\tb\nc\u{1b}", theme::text(), theme::bg());
        assert_eq!(g.row_text(0), "a b c");
    }

    #[test]
    fn fit_shortens_with_dots() {
        assert_eq!(fit("hello", 10), "hello");
        assert_eq!(fit("hello world", 8), "hello ..");
        assert_eq!(fit("hello", 2), "..");
        assert_eq!(fit("hello", 0), "");
        assert_eq!(fit("ab\ncd", 5), "ab cd");
    }

    #[test]
    fn text_fit_pads_so_old_text_is_erased() {
        let mut g = Grid::new(10, 1);
        g.text(0, 0, "XXXXXXXXXX", theme::text(), theme::bg());
        g.text_fit(1, 0, 6, "hi", theme::text(), theme::bg());
        assert_eq!(g.row_text(0), "Xhi    XXX");
        assert_eq!(g.get(7, 0).map(|c| c.ch), Some('X'));
    }

    #[test]
    fn boxes_have_corners_and_a_title() {
        let mut g = Grid::new(12, 4);
        g.boxed(
            Rect::new(0, 0, 12, 4),
            Some("Chat"),
            theme::accent(),
            theme::bg(),
        );
        assert_eq!(g.to_text(), "\u{250c}\u{2500} Chat \u{2500}\u{2500}\u{2500}\u{2510}\n\u{2502}          \u{2502}\n\u{2502}          \u{2502}\n\u{2514}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2500}\u{2518}\n");
        // Degenerate boxes are ignored, and a long title is shortened.
        g.boxed(
            Rect::new(0, 0, 1, 1),
            Some("x"),
            theme::accent(),
            theme::bg(),
        );
        let mut small = Grid::new(14, 3);
        small.boxed(
            Rect::new(0, 0, 14, 3),
            Some("A very long title"),
            theme::accent(),
            theme::bg(),
        );
        assert_eq!(
            small.row_text(0),
            "\u{250c}\u{2500} A very.. \u{2500}\u{2510}"
        );
        // With almost no room the title shrinks to dots instead of overflowing the box.
        let mut tiny = Grid::new(8, 3);
        tiny.boxed(
            Rect::new(0, 0, 8, 3),
            Some("A very long title"),
            theme::accent(),
            theme::bg(),
        );
        assert_eq!(tiny.row_text(0), "\u{250c}\u{2500} .. \u{2500}\u{2510}");
    }

    #[test]
    fn bars_fill_in_proportion() {
        let mut g = Grid::new(10, 1);
        g.bar((0, 0), 10, 3, 10, theme::ok(), theme::bg());
        let full = (0..10)
            .filter(|c| g.get(*c, 0).map(|x| x.ch) == Some('\u{2588}'))
            .count();
        assert_eq!(full, 3);
        g.bar((0, 0), 10, 99, 10, theme::ok(), theme::bg());
        assert_eq!(
            (0..10)
                .filter(|c| g.get(*c, 0).map(|x| x.ch) == Some('\u{2588}'))
                .count(),
            10
        );
        g.bar((0, 0), 10, 5, 0, theme::ok(), theme::bg());
        assert_eq!(
            (0..10)
                .filter(|c| g.get(*c, 0).map(|x| x.ch) == Some('\u{2588}'))
                .count(),
            0
        );
    }

    #[test]
    fn wrapping_respects_width_newlines_and_long_words() {
        assert_eq!(
            wrap("the quick brown fox", 9),
            vec!["the quick", "brown fox"]
        );
        assert_eq!(wrap("a\n\nb", 5), vec!["a", "", "b"]);
        assert_eq!(wrap("abcdefghij", 4), vec!["abcd", "efgh", "ij"]);
        assert_eq!(wrap("hi abcdefghij", 4), vec!["hi", "abcd", "efgh", "ij"]);
        assert_eq!(wrap("", 5), vec![""]);
        for line in wrap("lorem ipsum dolor sit amet consectetur adipiscing elit", 11) {
            assert!(line.chars().count() <= 11, "{line:?}");
        }
        assert_eq!(wrap("x", 0), vec!["x"]);
    }

    /// WCAG relative luminance of a 0xRRGGBB colour.
    fn luminance(c: u32) -> f64 {
        let lin = |v: u32| {
            let s = f64::from(v) / 255.0;
            if s <= 0.03928 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * lin((c >> 16) & 0xFF) + 0.7152 * lin((c >> 8) & 0xFF) + 0.0722 * lin(c & 0xFF)
    }

    fn contrast(a: u32, b: u32) -> f64 {
        let (la, lb) = (luminance(a), luminance(b));
        (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
    }

    #[test]
    fn every_text_colour_is_readable_on_the_surfaces_it_is_used_on() {
        use super::theme::*;
        for m in [Mode::Classic, Mode::Dark] {
            set_mode_here(Some(m));
            for (name, fg) in [
                ("text", text()),
                ("dim", dim()),
                ("accent", accent()),
                ("ok", ok()),
                ("warn", warn()),
                ("bad", bad()),
            ] {
                for (surface, bg) in [("bg", bg()), ("panel", panel())] {
                    let ratio = contrast(fg.0, bg.0);
                    assert!(
                        ratio >= 4.5,
                        "{m:?}: {name} on {surface} is only {ratio:.2}:1"
                    );
                }
            }
            // Normal text must also stay readable on a selected row.
            assert!(contrast(text().0, select().0) >= 4.5, "{m:?}");
        }
        set_mode_here(None);
    }
}
