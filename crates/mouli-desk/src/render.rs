//! Drawing the desktop in Material Design style: flat dark surfaces that get lighter as they
//! rise, soft shadows, Roboto text.

use crate::art::*;
use crate::desktop::{Alert, Desktop};
use crate::geom::Rect;
use crate::paint::*;
use crate::theme::*;
use crate::wm::{Window, CELL_H, STATUS_H, TITLE_H};
use mouli_screen::grid::Grid;
use mouli_screen::raster::{render_text, Canvas};
use mouli_screen::screen::Tab;
use mouli_screen::shell::Shell;
use mouli_screen::typeface::{ui, ui_medium, ui_small};

/// The picture shown while the system starts: the name large in the middle of the wallpaper, a
/// line of text under it, and a thin bar showing `progress` (0 to 100) of the way through.
pub fn splash(width: usize, height: usize, line: &str, progress: u32) -> Canvas {
    let mut c = canvas(width, height, wallpaper());
    let (w, h) = (width as i32, height as i32);
    // The name, drawn small and enlarged so it stays sharp at any size.
    let face = ui_medium();
    let word = "MOULI";
    let mut small = canvas(
        (text_width(face, word) + 2) as usize,
        face.line_height as usize + 2,
        wallpaper(),
    );
    text(&mut small, face, 1, 1, word, on_surface());
    let k = (width / small.width.max(1) / 4).clamp(1, 8);
    let big = small.scaled(k);
    let (bw, bh) = (big.width as i32, big.height as i32);
    let (x, y) = ((w - bw) / 2, (h - bh) / 2 - 24);
    blit(&mut c, &big, x, y, Rect::new(0, 0, w, h));
    // The line of text.
    let lw = text_width(ui(), line);
    text(
        &mut c,
        ui(),
        (w - lw) / 2,
        y + bh + 20,
        line,
        on_surface_dim(),
    );
    // The bar.
    let bar_w = (w / 3).max(120);
    let bar = Rect::new(
        (w - bar_w) / 2,
        y + bh + 20 + ui().line_height + 14,
        bar_w,
        4,
    );
    fill(&mut c, bar, track());
    if classic() {
        outline(&mut c, bar, edge());
    }
    let done = (i64::from(bar_w) * i64::from(progress.min(100)) / 100) as i32;
    fill(&mut c, Rect::new(bar.x, bar.y, done, 4), primary_fill());
    c
}

/// A filled primary button with a centred label.
fn button(c: &mut Canvas, r: Rect, label: &str) {
    fill(c, r, primary_fill());
    let face = ui_medium();
    let w = text_width(face, label);
    text(
        c,
        face,
        r.x + (r.w - w) / 2,
        r.y + (r.h - face.line_height) / 2,
        label,
        on_primary(),
    );
}

fn draw_window(c: &mut Canvas, w: &Window, active: bool, shell: &Shell) {
    let o = w.outer();
    shadow(c, o);
    fill(c, o, surface());
    outline(c, o, if active { edge_active() } else { edge() });
    if classic() {
        // A second line just outside makes the 2-pixel border without moving the contents.
        outline(
            c,
            Rect::new(o.x - 1, o.y - 1, o.w + 2, o.h + 2),
            edge_active(),
        );
    }

    // Title bar: raised when it is the front window.
    let t = w.title_bar();
    fill(c, t, if active { title_active() } else { surface() });
    hline(c, t.x, t.bottom(), t.w, edge());
    let face = ui_medium();
    let title = w.tab.label();
    let tw = text_width(face, title);
    let colour = if active {
        on_title_active()
    } else {
        on_surface_dim()
    };
    text(
        c,
        face,
        t.x + (t.w - tw) / 2,
        t.y + (TITLE_H - face.line_height) / 2,
        title,
        colour,
    );
    if active {
        // Close: a cross. Zoom: a square, or two when the window is already enlarged.
        let b = w.close_box();
        let m = 4;
        line(
            c,
            (b.x + m, b.y + m),
            (b.right() - m - 1, b.bottom() - m - 1),
            on_title_active(),
        );
        line(
            c,
            (b.right() - m - 1, b.y + m),
            (b.x + m, b.bottom() - m - 1),
            on_title_active(),
        );
        let z = w.zoom_box();
        if w.zoomed {
            outline(c, Rect::new(z.x + 3, z.y + 5, 8, 8), on_title_active());
            hline(c, z.x + 6, z.y + 3, 7, on_title_active());
            vline(c, z.x + 12, z.y + 3, 7, on_title_active());
        } else {
            outline(c, Rect::new(z.x + 3, z.y + 3, 10, 10), on_title_active());
            hline(c, z.x + 3, z.y + 4, 10, on_title_active());
        }
    }

    // The screen inside the window, in Roboto Mono.
    let k = w.content();
    if w.tab == Tab::Preview {
        // The preview is a picture, not a grid of characters.
        fill(c, k, 0xFFFF_FFFF);
        let text = shell.editor.text();
        shell
            .preview
            .draw_pixels(c, (k.x, k.y, k.w, k.h), (shell.editor.path(), &text));
    } else if w.tab == Tab::Browser {
        // An address bar of characters over a picture of the page.
        fill(c, k, 0xFFFF_FFFF);
        let mut bar = Grid::new(w.cols as usize, 1);
        shell.browser.draw_bar(&mut bar);
        let bar_rect = Rect::new(k.x, k.y, k.w, CELL_H);
        blit(c, &render_text(&bar), k.x, k.y, bar_rect);
        shell
            .browser
            .draw_pixels(c, (k.x, k.y + CELL_H, k.w, k.h - CELL_H));
    } else {
        let mut grid = Grid::new(w.cols as usize, w.rows as usize);
        let area = grid.area();
        shell.screen(w.tab).draw(&mut grid, area);
        blit(c, &render_text(&grid), k.x, k.y, k);
    }

    // The strip under it: key hints, and the grow handle.
    let s = w.status_strip();
    fill(c, s, surface());
    hline(c, s.x, s.y, s.w, edge());
    let small = ui_small();
    let hints = shell.screen(w.tab).hints();
    let room = s.w - STATUS_H - 16;
    let mut shown = String::new();
    for ch in hints.chars() {
        if text_width(small, &shown) + small.glyph(ch).advance > room {
            break;
        }
        shown.push(ch);
    }
    text(
        c,
        small,
        s.x + 12,
        s.y + (STATUS_H - small.line_height) / 2,
        &shown,
        on_surface_dim(),
    );
    let g = w.grow_box();
    for i in 0..3 {
        let off = 5 + i * 4;
        line(
            c,
            (g.right() - 3, g.bottom() - off),
            (g.right() - off, g.bottom() - 3),
            on_surface_dim(),
        );
    }
}

fn draw_alert(c: &mut Canvas, d: &Desktop, alert: &Alert) {
    let (r, buttons) = d.alert_layout(alert);
    shadow(c, r);
    fill(c, r, surface_high());
    outline(c, r, edge_active());
    let (head, body) = (ui_medium(), ui());
    for (i, line) in alert.lines.iter().enumerate() {
        let face = if i == 0 && alert.lines.len() > 1 {
            head
        } else {
            body
        };
        let colour = if i == 0 && alert.lines.len() > 1 {
            primary()
        } else {
            on_surface()
        };
        text(c, face, r.x + 28, r.y + 24 + i as i32 * 22, line, colour);
    }
    for (rect, b) in buttons.iter().zip(&alert.buttons) {
        button(c, *rect, b.label);
    }
}

fn draw_icons(c: &mut Canvas, d: &Desktop) {
    let face = ui_small();
    for (i, spot) in d.icons.iter().enumerate() {
        let r = d.icon_rect(i);
        let art: &Icon = match spot.tab {
            None => &DISK,
            Some(Tab::Chat) => &CHAT,
            Some(Tab::Models) => &MODELS,
            Some(Tab::Approvals) => &APPROVALS,
            Some(Tab::Audit) => &AUDIT,
            Some(Tab::Security) => &SECURITY,
            Some(Tab::Review) => &REVIEW,
            Some(Tab::Sheet) => &SHEET,
            Some(Tab::Studio) => &STUDIO,
            Some(Tab::Editor) => &CODE,
            Some(Tab::Player) => &PLAYER,
            Some(Tab::Storage) => &DISK,
            Some(Tab::Preview) => &CODE,
            Some(Tab::Browser) => &BROWSER,
            Some(Tab::Settings)
            | Some(Tab::Wifi)
            | Some(Tab::Apps)
            | Some(Tab::Calculator)
            | Some(Tab::Timer)
            | Some(Tab::Notes)
            | Some(Tab::Todo)
            | Some(Tab::Project)
            | Some(Tab::Store) => &CODE,
        };
        let selected = d.selected_icon == Some(i);
        let ix = r.x + (r.w - 32) / 2;
        if selected {
            fill_alpha(c, Rect::new(ix - 5, r.y - 5, 42, 42), primary(), 60);
        }
        sprite(c, ix, r.y, art, &ICON_PALETTE, 2);
        let lw = text_width(face, spot.label);
        let lx = r.x + (r.w - lw) / 2;
        let ly = r.y + 40;
        if selected {
            fill(
                c,
                Rect::new(lx - 5, ly - 1, lw + 10, face.line_height + 2),
                primary_fill(),
            );
            text(c, face, lx, ly, spot.label, on_primary());
        } else {
            text(c, face, lx + 1, ly + 1, spot.label, BLACK);
            text(c, face, lx, ly, spot.label, on_surface());
        }
    }
}

impl Desktop {
    /// Draws the whole desktop: the wallpaper, icons, windows, menu bar, any open menu or dialog,
    /// and the pointer.
    pub fn render(&self, shell: &Shell) -> Canvas {
        let mut c = canvas(self.width as usize, self.height as usize, wallpaper());
        draw_icons(&mut c, self);
        let front = self.wm.top().map(|win| win.id);
        for win in self.wm.windows.iter().filter(|w| !w.hidden) {
            draw_window(&mut c, win, Some(win.id) == front, shell);
        }
        let right = crate::status::left_edge(self.width, &self.system);
        self.menu.draw_bar(&mut c, &self.status, right);
        crate::status::draw(&mut c, &self.system, self.pointer);
        self.menu.draw_dropdown(&mut c, self.wm.top().is_some());
        if let Some(alert) = &self.alert {
            draw_alert(&mut c, self, alert);
        }
        let (px, py) = self.pointer;
        sprite(&mut c, px, py, &POINTER, &POINTER_PALETTE, 1);
        c
    }
}

#[cfg(test)]
mod splash_tests {
    use super::*;

    #[test]
    fn the_splash_fills_the_screen_shows_the_name_and_the_progress() {
        use mouli_screen::grid::theme::{set_mode_here, Mode};
        for mode in [Mode::Classic, Mode::Dark] {
            set_mode_here(Some(mode));
            let c = splash(800, 600, "Starting", 50);
            assert_eq!((c.width, c.height), (800, 600));
            let at = |pct, colour| {
                let c = splash(800, 600, "Starting", pct);
                c.pixels.iter().filter(|&&p| p == colour).count()
            };
            assert!(at(50, on_surface()) > 100, "{mode:?}: the name is drawn");
            // The bar's fill grows with the progress, and is capped at 100.
            assert!(
                at(50, primary_fill()) > at(0, primary_fill())
                    && at(100, primary_fill()) > at(50, primary_fill()),
                "{mode:?}"
            );
            assert_eq!(
                at(500, primary_fill()),
                at(100, primary_fill()),
                "{mode:?}: progress is capped"
            );
            // A tiny screen does not panic.
            let _ = splash(10, 10, "x", 10);
        }
        set_mode_here(None);
    }
}
