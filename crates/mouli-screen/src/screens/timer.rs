//! Timer: a stopwatch with laps, and a countdown.
//!
//! The screen never reads a clock itself. The host gives it the time in milliseconds
//! ([`TimerScreen::set_now`], and [`TimerScreen::tick`] while it is running), so everything here
//! can be tested with made-up times. When a countdown reaches zero it stops, says so on the
//! screen, and [`TimerScreen::take_alarm`] tells the host to tell the person.

use crate::grid::{theme, Grid, Rect};
use crate::key::Key;
use crate::screen::{Action, Screen};

/// Longest a countdown can be: 99 hours, 59 minutes, 59 seconds.
pub const MAX_MS: u64 = ((99 * 60 + 59) * 60 + 59) * 1000;
/// Laps kept.
pub const MAX_LAPS: usize = 50;
const DEFAULT_MS: u64 = 5 * 60 * 1000;

/// What the timer is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// Counts up from zero.
    #[default]
    Stopwatch,
    /// Counts down from a chosen time.
    Countdown,
}

/// The Timer screen.
#[derive(Debug, Clone)]
pub struct TimerScreen {
    mode: Mode,
    now: u64,
    running_since: Option<u64>,
    banked: u64,
    target: u64,
    finished: bool,
    alarm: bool,
    laps: Vec<u64>,
    shown: u64,
}

impl Default for TimerScreen {
    fn default() -> Self {
        Self {
            mode: Mode::Stopwatch,
            now: 0,
            running_since: None,
            banked: 0,
            target: DEFAULT_MS,
            finished: false,
            alarm: false,
            laps: Vec::new(),
            shown: 0,
        }
    }
}

/// `h:mm:ss` for a time in milliseconds, whole seconds rounded down.
#[must_use]
pub fn clock_text(ms: u64) -> String {
    let s = ms / 1000;
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

impl TimerScreen {
    /// The host's clock, in milliseconds since any fixed moment, before every key and every draw.
    pub fn set_now(&mut self, ms: u64) {
        self.now = ms;
    }

    /// Whether the host should wake up often enough to call [`Self::tick`].
    #[must_use]
    pub fn wants_ticks(&self) -> bool {
        self.running_since.is_some()
    }

    /// Moves time on to `ms`. True when what the screen shows has changed (a second passed, or a
    /// countdown finished), so the host knows to redraw.
    pub fn tick(&mut self, ms: u64) -> bool {
        self.now = ms;
        self.settle();
        let now_shown = self.display_ms() / 1000;
        let changed = now_shown != self.shown || self.alarm;
        self.shown = now_shown;
        changed
    }

    /// True once after a countdown finishes.
    pub fn take_alarm(&mut self) -> bool {
        std::mem::take(&mut self.alarm)
    }

    /// The mode.
    #[must_use]
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Time counted so far, in milliseconds.
    #[must_use]
    pub fn elapsed(&self) -> u64 {
        self.banked + self.running_since.map_or(0, |s| self.now.saturating_sub(s))
    }

    fn display_ms(&self) -> u64 {
        match self.mode {
            Mode::Stopwatch => self.elapsed(),
            // Round up, so 0:00:00 only shows when it is over.
            Mode::Countdown => {
                let left = self.target.saturating_sub(self.elapsed());
                left.div_ceil(1000) * 1000
            }
        }
    }

    /// The time as shown.
    #[must_use]
    pub fn text(&self) -> String {
        clock_text(self.display_ms())
    }

    /// Stops a countdown that has run out.
    fn settle(&mut self) {
        if self.mode == Mode::Countdown
            && self.running_since.is_some()
            && self.elapsed() >= self.target
        {
            self.banked = self.target;
            self.running_since = None;
            self.finished = true;
            self.alarm = true;
        }
    }

    fn toggle(&mut self) {
        if let Some(since) = self.running_since.take() {
            self.banked += self.now.saturating_sub(since);
            return;
        }
        if self.mode == Mode::Countdown {
            if self.finished {
                self.reset();
            }
            if self.target == 0 {
                return;
            }
        }
        self.running_since = Some(self.now);
    }

    fn reset(&mut self) {
        self.running_since = None;
        self.banked = 0;
        self.finished = false;
        self.alarm = false;
        self.laps.clear();
    }

    fn adjust(&mut self, delta_ms: i64) {
        if self.mode != Mode::Countdown || self.running_since.is_some() {
            return;
        }
        self.reset();
        let t = i128::from(self.target) + i128::from(delta_ms);
        self.target = u64::try_from(t.clamp(0, i128::from(MAX_MS))).unwrap_or(0);
    }
}

impl Screen for TimerScreen {
    fn on_key(&mut self, key: Key) -> Action {
        match key {
            Key::Char(' ') | Key::Enter => {
                self.toggle();
                self.settle();
            }
            Key::Char('r' | 'R') => self.reset(),
            Key::Char('l' | 'L') => {
                if self.mode == Mode::Stopwatch
                    && self.running_since.is_some()
                    && self.laps.len() < MAX_LAPS
                {
                    self.laps.push(self.elapsed());
                }
            }
            Key::Tab if self.running_since.is_none() => {
                self.reset();
                self.mode = match self.mode {
                    Mode::Stopwatch => Mode::Countdown,
                    Mode::Countdown => Mode::Stopwatch,
                };
            }
            Key::Up => self.adjust(60_000),
            Key::Down => self.adjust(-60_000),
            Key::PageUp => self.adjust(600_000),
            Key::PageDown => self.adjust(-600_000),
            Key::Right => self.adjust(10_000),
            Key::Left => self.adjust(-10_000),
            _ => {}
        }
        self.shown = self.display_ms() / 1000;
        Action::None
    }

    fn draw(&self, g: &mut Grid, area: Rect) {
        g.boxed(area, Some("Timer"), theme::accent(), theme::bg());
        let inner = area.inset(1);
        if inner.w < 24 || inner.h < 7 {
            return;
        }
        let mode = match self.mode {
            Mode::Stopwatch => "Stopwatch",
            Mode::Countdown => "Countdown",
        };
        g.text_fit(
            inner.x + 1,
            inner.y,
            inner.w - 2,
            mode,
            theme::dim(),
            theme::bg(),
        );
        let time = self.text();
        let x = inner.x + inner.w.saturating_sub(time.chars().count()) / 2;
        g.text(x, inner.y + 2, &time, theme::accent(), theme::bg());
        let state = if self.finished {
            ("Time is up.", theme::warn())
        } else if self.running_since.is_some() {
            ("Running", theme::text())
        } else if self.elapsed() > 0 {
            ("Stopped", theme::dim())
        } else {
            ("Ready", theme::dim())
        };
        g.text_fit(
            inner.x + 1,
            inner.y + 4,
            inner.w - 2,
            state.0,
            state.1,
            theme::bg(),
        );
        for (n, lap) in self
            .laps
            .iter()
            .rev()
            .enumerate()
            .take(inner.h.saturating_sub(8))
        {
            let line = format!("Lap {:>2}  {}", self.laps.len() - n, clock_text(*lap));
            g.text_fit(
                inner.x + 1,
                inner.y + 6 + n,
                inner.w - 2,
                &line,
                theme::text(),
                theme::bg(),
            );
        }
    }

    fn hints(&self) -> String {
        match self.mode {
            Mode::Stopwatch => "Space start/stop  L lap  R reset  Tab countdown".into(),
            Mode::Countdown => {
                "Space start/stop  Up/Down minute  Left/Right 10 s  R reset  Tab stopwatch".into()
            }
        }
    }

    fn copy_text(&self) -> Option<String> {
        Some(self.text())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn press(t: &mut TimerScreen, now: u64, key: Key) {
        t.set_now(now);
        t.on_key(key);
    }

    #[test]
    fn the_stopwatch_counts_stops_keeps_its_time_and_laps() {
        let mut t = TimerScreen::default();
        assert_eq!(t.text(), "0:00:00");
        assert!(!t.wants_ticks());
        press(&mut t, 1_000, Key::Char(' '));
        assert!(t.wants_ticks());
        t.tick(66_500);
        assert_eq!(t.text(), "0:01:05");
        press(&mut t, 66_500, Key::Char('l'));
        press(&mut t, 70_000, Key::Char('l'));
        assert_eq!(t.laps, vec![65_500, 69_000]);
        press(&mut t, 3_661_000, Key::Char(' '));
        assert!(!t.wants_ticks());
        assert_eq!(t.text(), "1:01:00");
        t.tick(9_999_999);
        assert_eq!(t.text(), "1:01:00", "stopped time does not move");
        press(&mut t, 10_000_000, Key::Char(' '));
        t.tick(11_000_000);
        assert_eq!(t.text(), "1:17:40", "it carries on from where it stopped");
        press(&mut t, 11_000_000, Key::Char('r'));
        assert_eq!((t.text().as_str(), t.laps.len()), ("0:00:00", 0));
    }

    #[test]
    fn a_countdown_is_set_with_the_arrow_keys_and_runs_down_to_an_alarm_once() {
        let mut t = TimerScreen::default();
        press(&mut t, 0, Key::Tab);
        assert_eq!(t.mode(), Mode::Countdown);
        assert_eq!(t.text(), "0:05:00");
        press(&mut t, 0, Key::Up);
        press(&mut t, 0, Key::Right);
        press(&mut t, 0, Key::PageUp);
        assert_eq!(t.text(), "0:16:10");
        press(&mut t, 0, Key::PageDown);
        press(&mut t, 0, Key::Left);
        for _ in 0..4 {
            press(&mut t, 0, Key::Down);
        }
        assert_eq!(t.text(), "0:02:00");
        press(&mut t, 5_000, Key::Char(' '));
        assert!(!t.tick(5_300), "same second on screen");
        assert!(t.tick(6_100), "a second passed");
        assert_eq!(t.text(), "0:01:59");
        // Settings are locked while it runs.
        press(&mut t, 6_200, Key::Up);
        assert_eq!(t.text(), "0:01:59");
        assert!(!t.take_alarm());
        assert!(t.tick(125_000));
        assert!(t.take_alarm());
        assert!(!t.take_alarm(), "only once");
        assert_eq!(t.text(), "0:00:00");
        assert!(!t.wants_ticks());
        // Starting again begins a fresh countdown.
        press(&mut t, 130_000, Key::Char(' '));
        t.tick(131_000);
        assert_eq!(t.text(), "0:01:59");
    }

    #[test]
    fn limits_hold_and_odd_inputs_do_nothing_harmful() {
        let mut t = TimerScreen::default();
        press(&mut t, 0, Key::Up);
        assert_eq!(t.text(), "0:00:00", "the arrows only set a countdown");
        press(&mut t, 0, Key::Tab);
        for _ in 0..10 {
            press(&mut t, 0, Key::Down);
            press(&mut t, 0, Key::PageDown);
        }
        assert_eq!(t.text(), "0:00:00");
        press(&mut t, 0, Key::Char(' '));
        assert!(!t.wants_ticks(), "zero cannot be started");
        for _ in 0..1200 {
            press(&mut t, 0, Key::PageUp);
        }
        assert_eq!(t.text(), "99:59:59");
        // Tab is refused while running; laps are for the stopwatch only.
        press(&mut t, 0, Key::Char(' '));
        press(&mut t, 1, Key::Tab);
        assert_eq!(t.mode(), Mode::Countdown);
        press(&mut t, 2, Key::Char('l'));
        assert!(t.laps.is_empty());
        // A clock that runs backwards never panics or counts negative.
        t.tick(0);
        t.set_now(0);
        assert!(t.elapsed() <= 1);
        let mut s = TimerScreen::default();
        press(&mut s, 5_000, Key::Char(' '));
        s.tick(1_000);
        assert_eq!(s.elapsed(), 0);
    }

    #[test]
    fn laps_are_capped() {
        let mut t = TimerScreen::default();
        press(&mut t, 0, Key::Char(' '));
        for i in 0..80 {
            press(&mut t, i * 10, Key::Char('l'));
        }
        assert_eq!(t.laps.len(), MAX_LAPS);
    }

    #[test]
    fn it_draws_every_state_at_small_and_large_sizes_and_copy_gives_the_time() {
        let mut t = TimerScreen::default();
        for (w, h) in [(80, 24), (24, 7), (10, 3), (200, 60)] {
            let mut g = Grid::new(w, h);
            t.draw(&mut g, Rect::new(0, 0, w, h));
        }
        press(&mut t, 0, Key::Char(' '));
        press(&mut t, 3_000, Key::Char('l'));
        t.tick(4_000);
        let mut g = Grid::new(60, 16);
        t.draw(&mut g, Rect::new(0, 0, 60, 16));
        let text = g.to_text();
        assert!(
            text.contains("0:00:04")
                && text.contains("Running")
                && text.contains("Lap  1  0:00:03"),
            "{text}"
        );
        assert_eq!(t.copy_text().as_deref(), Some("0:00:04"));
        let mut c = TimerScreen::default();
        press(&mut c, 0, Key::Tab);
        press(&mut c, 0, Key::Left);
        for _ in 0..30 {
            press(&mut c, 0, Key::Down);
        }
        press(&mut c, 0, Key::PageUp);
        press(&mut c, 0, Key::Char(' '));
        c.tick(1_000_000);
        let mut g = Grid::new(60, 16);
        c.draw(&mut g, Rect::new(0, 0, 60, 16));
        assert!(g.to_text().contains("Time is up."));
    }
}
