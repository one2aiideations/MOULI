//! The Studio application (documents) as capabilities.

use mouli_interface::{Application, Call, CapabilitySpec, Error, Output, Result, Risk};
use mouli_studio_suite::word::WordDocument;
use std::cell::RefCell;
use std::rc::Rc;

/// The document, shared between the adapter and the screen.
pub type SharedDoc = Rc<RefCell<WordDocument>>;

/// The document as text, one line per block led by `#` for a heading; two documents with the
/// same text are the same to the saver, so it can tell when there is something new to write.
#[must_use]
pub fn doc_text(doc: &WordDocument) -> String {
    use mouli_studio_suite::word::BlockKind;
    let mut out = String::new();
    for b in &doc.blocks {
        if matches!(b.kind, BlockKind::Heading { .. }) {
            out.push('#');
        }
        out.push_str(&WordDocument::block_text(b).replace('\n', "\\n"));
        out.push('\n');
    }
    out
}

/// A new, empty document.
#[must_use]
pub fn new_doc() -> WordDocument {
    // A short fixed title is always allowed.
    WordDocument::new("Untitled").unwrap_or_else(|_| unreachable!())
}

/// Longest text of one block, in bytes.
const MAX_BLOCK: usize = 4000;
/// Most blocks in the document.
const MAX_BLOCKS: usize = 2000;

/// The Studio application.
pub struct StudioApp {
    doc: SharedDoc,
}

impl StudioApp {
    /// An application editing `doc`.
    pub fn new(doc: SharedDoc) -> Self {
        Self { doc }
    }
}

impl Application for StudioApp {
    fn name(&self) -> &str {
        "studio"
    }

    fn capabilities(&self) -> Vec<CapabilitySpec> {
        vec![
            CapabilitySpec::new("studio.show", "show the document", Risk::Read),
            CapabilitySpec::new("studio.heading", "add a heading (text=...)", Risk::Write)
                .requires(&["text"]),
            CapabilitySpec::new(
                "studio.paragraph",
                "add a paragraph (text=...)",
                Risk::Write,
            )
            .requires(&["text"]),
            CapabilitySpec::new(
                "studio.clear",
                "erase the whole document; needs approval",
                Risk::Consequential,
            ),
        ]
    }

    fn invoke(&mut self, call: &Call) -> Result<Output> {
        let mut doc = self.doc.borrow_mut();
        let text = match call.capability.as_str() {
            "studio.show" => {
                let t = doc.plain_text();
                if t.trim().is_empty() {
                    "(the document is empty)".to_string()
                } else {
                    t
                }
            }
            cap @ ("studio.heading" | "studio.paragraph") => {
                let text = call.args.get("text").map_or("", String::as_str).trim();
                if text.is_empty() {
                    return Err(Error::Invalid("text is empty".into()));
                }
                if text.len() > MAX_BLOCK {
                    return Err(Error::Limit(format!(
                        "a block may be at most {MAX_BLOCK} bytes"
                    )));
                }
                if doc.blocks.len() >= MAX_BLOCKS {
                    return Err(Error::Limit(format!(
                        "the document is full ({MAX_BLOCKS} blocks)"
                    )));
                }
                if cap == "studio.heading" {
                    doc.insert_heading(1, text)
                } else {
                    doc.insert_paragraph(text)
                }
                .map_err(|e| Error::Invalid(e.to_string()))?;
                format!("added block {}", doc.blocks.len())
            }
            "studio.clear" => {
                let n = doc.blocks.len();
                *doc = new_doc();
                format!("removed {n} block(s)")
            }
            other => return Err(Error::NotFound(format!("capability {other}"))),
        };
        Ok(Output {
            text,
            artifacts: vec![],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mouli_studio_suite::word::BlockKind;
    use std::collections::BTreeMap;

    fn texts(d: &SharedDoc) -> Vec<String> {
        d.borrow()
            .blocks
            .iter()
            .map(WordDocument::block_text)
            .collect()
    }

    fn call(cap: &str, text: Option<&str>) -> Call {
        Call {
            capability: cap.into(),
            args: text
                .map(|t| ("text".to_string(), t.to_string()))
                .into_iter()
                .collect::<BTreeMap<_, _>>(),
        }
    }

    fn app() -> (StudioApp, SharedDoc) {
        let d: SharedDoc = Rc::new(RefCell::new(new_doc()));
        (StudioApp::new(d.clone()), d)
    }

    #[test]
    fn blocks_are_added_in_order_and_shown() {
        let (mut a, d) = app();
        assert_eq!(
            a.invoke(&call("studio.show", None)).unwrap().text,
            "(the document is empty)"
        );
        a.invoke(&call("studio.heading", Some("  Plan  "))).unwrap();
        a.invoke(&call("studio.paragraph", Some("First step.")))
            .unwrap();
        assert_eq!(texts(&d), ["Plan", "First step."]);
        assert!(matches!(
            d.borrow().blocks[0].kind,
            BlockKind::Heading { .. }
        ));
        let shown = a.invoke(&call("studio.show", None)).unwrap().text;
        assert!(
            shown.contains("Plan") && shown.contains("First step."),
            "{shown}"
        );
    }

    #[test]
    fn empty_and_oversized_text_is_refused() {
        let (mut a, d) = app();
        assert!(matches!(
            a.invoke(&call("studio.paragraph", Some("   "))),
            Err(Error::Invalid(_))
        ));
        let big = "x".repeat(MAX_BLOCK + 1);
        assert!(matches!(
            a.invoke(&call("studio.paragraph", Some(&big))),
            Err(Error::Limit(_))
        ));
        assert!(d.borrow().blocks.is_empty());
    }

    #[test]
    fn the_document_has_a_size_limit() {
        let (mut a, d) = app();
        for _ in 0..MAX_BLOCKS {
            d.borrow_mut().insert_paragraph("x").unwrap();
        }
        assert!(matches!(
            a.invoke(&call("studio.heading", Some("one more"))),
            Err(Error::Limit(_))
        ));
    }

    #[test]
    fn clear_is_consequential_and_reports_the_count() {
        let (mut a, d) = app();
        a.invoke(&call("studio.paragraph", Some("a"))).unwrap();
        a.invoke(&call("studio.paragraph", Some("b"))).unwrap();
        assert!(a
            .capabilities()
            .iter()
            .any(|c| c.name == "studio.clear" && c.risk == Risk::Consequential));
        assert_eq!(
            a.invoke(&call("studio.clear", None)).unwrap().text,
            "removed 2 block(s)"
        );
        assert!(d.borrow().blocks.is_empty());
    }
}
