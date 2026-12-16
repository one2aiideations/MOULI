//! The workbook the Sheet application edits: the studio suite's, with the 0-based cell addressing
//! the applications and screens use (`A1` is row 0, column 0) laid over its 1-based one.

use mouli_studio_suite::spreadsheet::formula::parse_cellref;
pub use mouli_studio_suite::spreadsheet::{Value, Workbook};

/// A workbook with one empty sheet named `Sheet1`.
#[must_use]
pub fn new_book() -> Workbook {
    let mut book = Workbook::new();
    // A fresh workbook has no sheets, so the first one cannot clash.
    let _ = book.add_sheet("Sheet1");
    book
}

/// Column letters for a 0-based column (`0` -> `A`, `27` -> `AB`).
#[must_use]
pub fn col_name(mut n: u32) -> String {
    let mut s = Vec::new();
    loop {
        s.push(b'A' + (n % 26) as u8);
        if n < 26 {
            break;
        }
        n = n / 26 - 1;
    }
    s.reverse();
    String::from_utf8(s).unwrap_or_default()
}

/// Name of a 0-based cell (`(0, 0)` -> `A1`).
#[must_use]
pub fn cell_name(row: u32, col: u32) -> String {
    format!("{}{}", col_name(col), row + 1)
}

/// Parses `A1`, `$B$7`, ... into 0-based `(row, col)`.
#[must_use]
pub fn parse_cell_name(name: &str) -> Option<(u32, u32)> {
    parse_cellref(name).map(|r| (r.row, r.col))
}

/// Workbook access by 0-based row and column.
pub trait BookExt {
    /// The value of a cell (empty when there is none).
    fn get_cell(&self, sheet: usize, row: u32, col: u32) -> Value;
    /// What was typed into a cell, or `None` when it is empty.
    fn get_raw(&self, sheet: usize, row: u32, col: u32) -> Option<String>;
    /// Sets a cell from what a person typed, and recalculates.
    ///
    /// # Errors
    /// A message when the sheet or cell is not allowed.
    fn set_cell(&mut self, sheet: usize, row: u32, col: u32, raw: &str) -> Result<(), String>;
    /// As [`BookExt::set_cell`] without recalculating; call `recalculate` once afterwards. Used
    /// when loading many cells.
    ///
    /// # Errors
    /// A message when the sheet or cell is not allowed.
    fn set_cell_deferred(
        &mut self,
        sheet: usize,
        row: u32,
        col: u32,
        raw: &str,
    ) -> Result<(), String>;
}

impl BookExt for Workbook {
    fn get_cell(&self, sheet: usize, row: u32, col: u32) -> Value {
        self.value(sheet, row.saturating_add(1), col.saturating_add(1))
    }

    fn get_raw(&self, sheet: usize, row: u32, col: u32) -> Option<String> {
        self.raw(sheet, row.saturating_add(1), col.saturating_add(1))
    }

    fn set_cell(&mut self, sheet: usize, row: u32, col: u32, raw: &str) -> Result<(), String> {
        self.set_input(sheet, row.saturating_add(1), col.saturating_add(1), raw)
            .map_err(|e| e.to_string())
    }

    fn set_cell_deferred(
        &mut self,
        sheet: usize,
        row: u32,
        col: u32,
        raw: &str,
    ) -> Result<(), String> {
        let (row, col) = (row.saturating_add(1), col.saturating_add(1));
        let s = self
            .sheets
            .get_mut(sheet)
            .ok_or_else(|| format!("no sheet {sheet}"))?;
        if raw.trim().is_empty() {
            return Ok(());
        }
        if raw.starts_with('=') {
            s.set_formula(row, col, raw)
        } else {
            s.set(row, col, Value::from_input(raw))
        }
        .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_coordinates_agree() {
        assert_eq!(cell_name(0, 0), "A1");
        assert_eq!(cell_name(9, 27), "AB10");
        assert_eq!(parse_cell_name("B2"), Some((1, 1)));
        assert_eq!(parse_cell_name("$C$7"), Some((6, 2)));
        assert_eq!(parse_cell_name("A0"), None);
        assert_eq!(parse_cell_name("hello"), None);
        for (r, c) in [(0, 0), (4, 25), (99, 26), (1000, 701)] {
            assert_eq!(parse_cell_name(&cell_name(r, c)), Some((r, c)));
        }
    }

    #[test]
    fn a_new_book_has_one_sheet_and_cells_are_zero_based() {
        let mut b = new_book();
        assert_eq!(b.sheets.len(), 1);
        assert_eq!(b.sheets[0].name, "Sheet1");
        b.set_cell(0, 0, 0, "4").unwrap();
        b.set_cell(0, 1, 0, "=A1*2").unwrap();
        assert_eq!(b.get_cell(0, 1, 0), Value::Number(8.0));
        assert_eq!(b.get_raw(0, 1, 0).as_deref(), Some("=A1*2"));
        b.set_cell_deferred(0, 0, 0, "5").unwrap();
        assert_eq!(
            b.get_cell(0, 1, 0),
            Value::Number(8.0),
            "not recalculated yet"
        );
        b.recalculate().unwrap();
        assert_eq!(b.get_cell(0, 1, 0), Value::Number(10.0));
        assert!(b.set_cell(3, 0, 0, "1").is_err());
    }
}
