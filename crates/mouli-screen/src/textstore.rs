//! One-line-per-record text, for the small lists the screens keep on the data disk.
//!
//! A record may contain any characters; a backslash, a line break, a carriage return and a tab are
//! written as `\\`, `\n`, `\r` and `\t`, so every record is one line and reading it back gives the
//! same text. A stray backslash in a damaged file is kept as it is, never an error.

/// The text of one record on a single line.
#[must_use]
pub fn escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c => o.push(c),
        }
    }
    o
}

/// The record that [`escape`] wrote.
#[must_use]
pub fn unescape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            o.push(c);
            continue;
        }
        match chars.next() {
            Some('\\') => o.push('\\'),
            Some('n') => o.push('\n'),
            Some('r') => o.push('\r'),
            Some('t') => o.push('\t'),
            Some(other) => {
                o.push('\\');
                o.push(other);
            }
            None => o.push('\\'),
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_is_read_back_and_is_one_line() {
        for s in [
            "",
            "plain",
            "two\nlines",
            "tab\there",
            "a\\nb",
            "\\",
            "end\\",
            "é ü 日本\r\n",
            "\\\\n",
        ] {
            let e = escape(s);
            assert!(!e.contains(['\n', '\r']), "{e:?}");
            assert_eq!(unescape(&e), s, "{s:?}");
        }
    }

    #[test]
    fn a_damaged_file_is_read_without_error() {
        assert_eq!(unescape("a\\qb"), "a\\qb");
        assert_eq!(unescape("trailing\\"), "trailing\\");
    }
}
