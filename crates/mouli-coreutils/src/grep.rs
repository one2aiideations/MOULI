//! `grep`, with a small regular-expression matcher of its own (extended syntax: `. [] [^] * + ?
//! {n,m} | () ^ $` and `\` escapes). It backtracks, so it is meant for ordinary patterns, not for
//! hostile ones; a step budget stops runaway patterns.

use crate::{code, inputs, Io, Opts};
use std::cell::Cell;

enum Atom {
    Char(char),
    Any,
    Class(Vec<(char, char)>, bool),
    Bol,
    Eol,
    Group(Vec<Vec<Item>>),
}

struct Item {
    atom: Atom,
    min: usize,
    max: usize,
}

struct Parser {
    cs: Vec<char>,
    i: usize,
}

impl Parser {
    fn alt(&mut self, nested: bool) -> Result<Vec<Vec<Item>>, String> {
        let mut alts = vec![self.seq(nested)?];
        while self.cs.get(self.i) == Some(&'|') {
            self.i += 1;
            alts.push(self.seq(nested)?);
        }
        Ok(alts)
    }

    fn seq(&mut self, nested: bool) -> Result<Vec<Item>, String> {
        let mut items = Vec::new();
        while let Some(&c) = self.cs.get(self.i) {
            if c == '|' || (c == ')' && nested) {
                break;
            }
            self.i += 1;
            let atom = match c {
                '.' => Atom::Any,
                '^' => Atom::Bol,
                '$' => Atom::Eol,
                '(' => {
                    let g = self.alt(true)?;
                    if self.cs.get(self.i) != Some(&')') {
                        return Err("missing )".into());
                    }
                    self.i += 1;
                    Atom::Group(g)
                }
                '[' => self.class()?,
                '\\' => {
                    let e = *self.cs.get(self.i).ok_or("trailing \\")?;
                    self.i += 1;
                    match e {
                        'd' => Atom::Class(vec![('0', '9')], false),
                        'w' => {
                            Atom::Class(vec![('a', 'z'), ('A', 'Z'), ('0', '9'), ('_', '_')], false)
                        }
                        's' => Atom::Class(vec![(' ', ' '), ('\t', '\t')], false),
                        o => Atom::Char(o),
                    }
                }
                '*' | '+' | '?' => return Err(format!("nothing to repeat before {c}")),
                o => Atom::Char(o),
            };
            let (min, max) = self.quantifier()?;
            items.push(Item { atom, min, max });
        }
        Ok(items)
    }

    fn quantifier(&mut self) -> Result<(usize, usize), String> {
        let q = match self.cs.get(self.i) {
            Some('*') => (0, usize::MAX),
            Some('+') => (1, usize::MAX),
            Some('?') => (0, 1),
            Some('{') => {
                let end = self.cs[self.i..]
                    .iter()
                    .position(|&c| c == '}')
                    .ok_or("missing }")?
                    + self.i;
                let body: String = self.cs[self.i + 1..end].iter().collect();
                self.i = end;
                let num = |s: &str| {
                    s.parse::<usize>()
                        .map_err(|_| format!("bad count {{{body}}}"))
                };
                match body.split_once(',') {
                    None => (num(&body)?, num(&body)?),
                    Some((a, "")) => (num(a)?, usize::MAX),
                    Some((a, b)) => (num(a)?, num(b)?),
                }
            }
            _ => return Ok((1, 1)),
        };
        self.i += 1;
        Ok(q)
    }

    fn class(&mut self) -> Result<Atom, String> {
        let neg = self.cs.get(self.i) == Some(&'^');
        if neg {
            self.i += 1;
        }
        let mut r = Vec::new();
        let mut first = true;
        loop {
            let c = *self.cs.get(self.i).ok_or("missing ]")?;
            self.i += 1;
            if c == ']' && !first {
                break;
            }
            first = false;
            if self.cs.get(self.i) == Some(&'-')
                && self.cs.get(self.i + 1).is_some_and(|&e| e != ']')
            {
                r.push((c, self.cs[self.i + 1]));
                self.i += 2;
            } else {
                r.push((c, c));
            }
        }
        Ok(Atom::Class(r, neg))
    }
}

/// A compiled pattern.
pub(crate) struct Regex {
    alts: Vec<Vec<Item>>,
}

impl Regex {
    pub fn new(pat: &str) -> Result<Regex, String> {
        let mut p = Parser {
            cs: pat.chars().collect(),
            i: 0,
        };
        let alts = p.alt(false)?;
        if p.i < p.cs.len() {
            return Err("unmatched )".into());
        }
        Ok(Regex { alts })
    }

    /// Whether the pattern matches anywhere in `text`.
    pub fn is_match(&self, text: &[char]) -> bool {
        self.find_at(text, 0).is_some()
    }

    /// The first (leftmost, then longest-by-greed) match starting at or after `from`, as the
    /// start and end positions.
    pub fn find_at(&self, text: &[char], from: usize) -> Option<(usize, usize)> {
        let steps = Cell::new(200_000u32);
        (from..=text.len()).find_map(|s| {
            let mut end = None;
            m_alt(
                &self.alts,
                text,
                s,
                &mut |e| {
                    end = Some(e);
                    true
                },
                &steps,
            )
            .then(|| (s, end.unwrap_or(s)))
        })
    }
}

type Cont<'a> = &'a mut dyn FnMut(usize) -> bool;

fn m_alt(alts: &[Vec<Item>], t: &[char], p: usize, k: Cont, b: &Cell<u32>) -> bool {
    for a in alts {
        if m_seq(a, 0, t, p, k, b) {
            return true;
        }
    }
    false
}

fn m_seq(items: &[Item], i: usize, t: &[char], p: usize, k: Cont, b: &Cell<u32>) -> bool {
    let Some(item) = items.get(i) else {
        return k(p);
    };
    let mut next = |q: usize| m_seq(items, i + 1, t, q, k, b);
    m_rep(item, 0, t, p, &mut next, b)
}

fn m_rep(item: &Item, n: usize, t: &[char], p: usize, k: Cont, b: &Cell<u32>) -> bool {
    if b.get() == 0 {
        return false;
    }
    b.set(b.get() - 1);
    if n < item.max {
        let mut more = |q: usize| (q != p || n < item.min) && m_rep(item, n + 1, t, q, k, b);
        if m_atom(&item.atom, t, p, &mut more, b) {
            return true;
        }
    }
    n >= item.min && k(p)
}

fn m_atom(a: &Atom, t: &[char], p: usize, k: Cont, b: &Cell<u32>) -> bool {
    match a {
        Atom::Char(c) => t.get(p) == Some(c) && k(p + 1),
        Atom::Any => p < t.len() && k(p + 1),
        Atom::Class(r, neg) => {
            t.get(p)
                .is_some_and(|c| r.iter().any(|&(lo, hi)| *c >= lo && *c <= hi) != *neg)
                && k(p + 1)
        }
        Atom::Bol => p == 0 && k(p),
        Atom::Eol => p == t.len() && k(p),
        Atom::Group(alts) => m_alt(alts, t, p, k, b),
    }
}

pub(crate) fn grep(args: &[String], io: &mut Io) -> i32 {
    let o = match Opts::parse(args, "e") {
        Ok(o) => o,
        Err(e) => {
            let _ = writeln!(io.err, "grep: {e}");
            return 2;
        }
    };
    let mut ops = o.operands.clone();
    let pattern = match o.value('e') {
        Some(p) => p.to_string(),
        None if ops.is_empty() => {
            let _ = writeln!(io.err, "grep: usage: grep [-ivnclFE] PATTERN [FILE...]");
            return 2;
        }
        None => ops.remove(0),
    };
    let fold = o.has('i');
    let fixed = o.has('F');
    let pat: Vec<char> = if fold {
        pattern.to_lowercase().chars().collect()
    } else {
        pattern.chars().collect()
    };
    let re = if fixed {
        None
    } else {
        match Regex::new(&if fold {
            pattern.to_lowercase()
        } else {
            pattern.clone()
        }) {
            Ok(r) => Some(r),
            Err(e) => {
                let _ = writeln!(io.err, "grep: bad pattern: {e}");
                return 2;
            }
        }
    };
    let many = ops.len() > 1;
    let (invert, number, count_only, names_only) = (o.has('v'), o.has('n'), o.has('c'), o.has('l'));
    let mut any = false;
    let ok = inputs("grep", &ops, io, |name, b, io| {
        let text = String::from_utf8_lossy(&b);
        let mut hits = 0usize;
        for (n, line) in text.lines().enumerate() {
            let hay: Vec<char> = if fold {
                line.to_lowercase().chars().collect()
            } else {
                line.chars().collect()
            };
            let m = match &re {
                None => pat.is_empty() || hay.windows(pat.len()).any(|w| w == pat.as_slice()),
                Some(r) => r.is_match(&hay),
            };
            if m == invert {
                continue;
            }
            hits += 1;
            any = true;
            if count_only || names_only {
                continue;
            }
            if many {
                let _ = write!(io.out, "{name}:");
            }
            if number {
                let _ = write!(io.out, "{}:", n + 1);
            }
            let _ = writeln!(io.out, "{line}");
        }
        if count_only {
            if many {
                let _ = write!(io.out, "{name}:");
            }
            let _ = writeln!(io.out, "{hits}");
        } else if names_only && hits > 0 {
            let _ = writeln!(io.out, "{name}");
        }
    });
    // 0 = something matched, 1 = nothing matched, 2 = an error.
    if !ok {
        2
    } else {
        code(any)
    }
}

#[cfg(test)]
mod tests {
    use crate::testkit::sh;

    fn m(p: &str, t: &str) -> bool {
        super::Regex::new(p)
            .unwrap()
            .is_match(&t.chars().collect::<Vec<_>>())
    }

    #[test]
    fn the_matcher() {
        assert!(m("abc", "xxabcxx") && !m("abc", "ab"));
        assert!(m("^ab", "abc") && !m("^b", "abc") && m("c$", "abc") && !m("b$", "abc"));
        assert!(m("a.c", "abc") && m("a*", "") && m("ab+c", "abbbc") && !m("ab+c", "ac"));
        assert!(m("colou?r", "color") && m("colou?r", "colour"));
        assert!(m("^(cat|dog)s?$", "dogs") && !m("^(cat|dog)s?$", "birds"));
        assert!(m("[a-c]x", "bx") && !m("[^a-c]x", "bx") && m("[]]", "]"));
        assert!(m("^a{2,3}$", "aaa") && !m("^a{2,3}$", "aaaa") && m("^a{2}$", "aa"));
        assert!(m(r"\d+\.\d", "v12.5") && m(r"a\.b", "a.b") && !m(r"a\.b", "axb"));
        assert!(m("(a|b)*c", "ababc"));
    }

    #[test]
    fn bad_and_hostile_patterns_end() {
        for p in ["(a", "*a", "[a", "a{x}", "\\"] {
            assert!(super::Regex::new(p).is_err(), "{p}");
        }
        // Many nested stars on a long non-match: the step budget ends it quickly.
        let text: Vec<char> = "a".repeat(40).chars().chain(['b']).collect();
        let re = super::Regex::new("^(a*)*c").unwrap();
        assert!(!re.is_match(&text));
    }

    #[test]
    fn the_command() {
        assert_eq!(sh("grep b", "a\nb\nc\n").1, "b\n");
        assert_eq!(sh("grep -v b", "a\nb\nc\n").1, "a\nc\n");
        assert_eq!(sh("grep -n -i B", "a\nb\nc\n").1, "2:b\n");
        assert_eq!(sh("grep -c a", "a\nb\na\n").1, "2\n");
        assert_eq!(sh("grep -F a.c", "abc\na.c\n").1, "a.c\n");
        assert_eq!(sh("grep -e ^a -e", "a\n").0, 2);
        assert_eq!(sh("grep zzz", "a\n").0, 1);
        assert_eq!(sh("grep (", "a\n").0, 2);
        assert_eq!(sh("grep a /no/such", "").0, 2);
    }
}
