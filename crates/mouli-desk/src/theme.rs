//! The colours of the desktop around the windows, in two looks that follow
//! [`mouli_screen::grid::theme`]: Classic (the default: black on white and grey, a black title bar,
//! hard shadows, in the spirit of early graphical desktops) and Dark (Material Design dark: a dark
//! surface that rises in lightness with elevation, white text at 87% and 60%, Blue 200 / Blue 700 as
//! the primary). The look is read on every call, so a change shows on the next draw.
use mouli_screen::grid::theme::{mode, Mode};

fn pick(classic: u32, dark: u32) -> u32 {
    match mode() {
        Mode::Classic => classic,
        Mode::Dark => dark,
    }
}

/// True when the Classic look is in use.
pub fn classic() -> bool {
    mode() == Mode::Classic
}

/// The desktop behind the windows.
pub fn wallpaper() -> u32 {
    pick(0xDDDDDD, 0x263238)
}
/// The base surface (menu bar, hint strip, windows behind).
pub fn surface() -> u32 {
    pick(0xFFFFFF, 0x1E1E1E)
}
/// A raised surface (menus, dialogs, the front window's strip in Dark).
pub fn surface_high() -> u32 {
    pick(0xFFFFFF, 0x2C2C2C)
}
/// Thin edges between surfaces.
pub fn edge() -> u32 {
    pick(0x000000, 0x3F3F3F)
}
/// Edge of the front window.
pub fn edge_active() -> u32 {
    pick(0x000000, 0x5A5A5A)
}
/// Text and icons on a surface.
pub fn on_surface() -> u32 {
    pick(0x000000, 0xE0E0E0)
}
/// Secondary text.
pub fn on_surface_dim() -> u32 {
    pick(0x4D4D4D, 0x9E9E9E)
}
/// Disabled text.
pub fn disabled() -> u32 {
    pick(0x8C8C8C, 0x6C6C6C)
}
/// The primary colour on surfaces.
pub fn primary() -> u32 {
    pick(0x000000, 0x90CAF9)
}
/// A filled primary control (the OK button, a selected icon); text on it is [`on_primary`].
pub fn primary_fill() -> u32 {
    pick(0x000000, 0x1976D2)
}
/// Text on a filled primary control.
pub fn on_primary() -> u32 {
    0xFFFFFF
}
/// A hovered or selected menu item.
pub fn hover() -> u32 {
    pick(0xC4C4C4, 0x1E3549)
}
/// The title bar of the front window.
pub fn title_active() -> u32 {
    pick(0x000000, 0x2C2C2C)
}
/// Text and buttons on the front window's title bar.
pub fn on_title_active() -> u32 {
    pick(0xFFFFFF, 0xE0E0E0)
}
/// The empty part of a progress bar.
pub fn track() -> u32 {
    pick(0xFFFFFF, 0x3F3F3F)
}
/// Pure black, for shadows and the pointer outline.
pub const BLACK: u32 = 0x000000;
