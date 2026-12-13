//! The real backend: `mouli-llm` loading GGUF models from a folder.
//!
//! Every `*.gguf` file in the folder is a model, named by its file name without the extension.
//! The first name in sorted order is the default. One model is held in memory at a time; asking
//! for another loads it (and drops the first). A request can only name a model from that list,
//! never a path.
//!
//! The text pieces are cut at UTF-8 boundaries, so a character the model writes in several tokens
//! (Indic scripts, emoji) is sent whole.
//!
//! Not verified: no real model was run through this backend in CI. Its pure parts (model listing,
//! UTF-8 cutting) are tested; load, prefill and generation are exercised only when a real GGUF is
//! given on the command line.

use crate::api::{Backend, ChatRequest, Finish, Role};
use mouli_llm::chat::{Message, Role as ChatRole, Template};
use mouli_llm::gguf::parse_header_only;
use mouli_llm::tokenizer::Tokenizer;
use mouli_llm::{Model, Sampler, Session};
use std::io::Read;
use std::path::{Path, PathBuf};

/// How much of a model file is read to find its tokenizer and chat template.
const HEADER_BYTES: u64 = 48 << 20;

/// The models in `dir`, sorted. A file counts only if its name is plain (letters, digits, `_`,
/// `.`, `-`) so it can be listed and asked for safely.
///
/// # Errors
/// The I/O error from reading the folder.
pub fn list_models(dir: &Path) -> std::io::Result<Vec<String>> {
    let mut names = Vec::new();
    for e in std::fs::read_dir(dir)? {
        let p = e?.path();
        if p.extension().and_then(|x| x.to_str()) != Some("gguf") || !p.is_file() {
            continue;
        }
        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
            if !stem.is_empty()
                && stem
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
            {
                names.push(stem.to_string());
            }
        }
    }
    names.sort();
    Ok(names)
}

/// Removes and returns the text in `pending` that is complete UTF-8, keeping an unfinished
/// character at the end for the next call. Bytes that can never be valid become U+FFFD.
pub fn drain_utf8(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                return out;
            }
            Err(e) => {
                let ok = e.valid_up_to();
                out.push_str(&String::from_utf8_lossy(&pending[..ok]));
                match e.error_len() {
                    None => {
                        pending.drain(..ok);
                        return out;
                    }
                    Some(n) => {
                        out.push('\u{FFFD}');
                        pending.drain(..ok + n);
                    }
                }
            }
        }
    }
}

struct Loaded {
    name: String,
    model: Model,
    tok: Tokenizer,
    template: Template,
    stops: Vec<u32>,
}

/// Serves the models in a folder with `mouli-llm`.
pub struct Engine {
    dir: PathBuf,
    names: Vec<String>,
    loaded: Option<Loaded>,
}

impl Engine {
    /// Looks in `dir` for models.
    ///
    /// # Errors
    /// A message when the folder cannot be read or holds no model.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let names = list_models(dir).map_err(|e| format!("reading {}: {e}", dir.display()))?;
        if names.is_empty() {
            return Err(format!("no .gguf model in {}", dir.display()));
        }
        Ok(Engine {
            dir: dir.to_path_buf(),
            names,
            loaded: None,
        })
    }

    fn load(&mut self, name: &str) -> Result<(), String> {
        if self.loaded.as_ref().is_some_and(|l| l.name == name) {
            return Ok(());
        }
        self.loaded = None; // free the old one first
        let path = self.dir.join(format!("{name}.gguf"));
        let mut head = Vec::new();
        std::fs::File::open(&path)
            .and_then(|f| f.take(HEADER_BYTES).read_to_end(&mut head))
            .map_err(|e| format!("reading {}: {e}", path.display()))?;
        let g = parse_header_only(&head).map_err(|e| format!("{name}: header: {e:?}"))?;
        let tok = Tokenizer::from_gguf(&g).map_err(|e| format!("{name}: tokenizer: {e:?}"))?;
        let chat_template = g.get_str("tokenizer.chat_template").ok().map(str::to_owned);
        let template = Template::detect(chat_template.as_deref(), g.architecture().unwrap_or(""));
        let mut stops: Vec<u32> = tok.eos().into_iter().collect();
        for s in template.stop_strings() {
            let ids = tok.encode(s, false, true);
            if let [one] = ids[..] {
                stops.push(one);
            }
        }
        let model = Model::open(&path).map_err(|e| format!("{name}: model: {e:?}"))?;
        self.loaded = Some(Loaded {
            name: name.to_string(),
            model,
            tok,
            template,
            stops,
        });
        Ok(())
    }
}

impl Backend for Engine {
    fn models(&self) -> Vec<String> {
        self.names.clone()
    }

    fn chat(
        &mut self,
        req: &ChatRequest,
        model: &str,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Finish, String> {
        self.load(model)?;
        let l = self.loaded.as_ref().ok_or("no model loaded")?;
        let msgs: Vec<Message<'_>> = req
            .messages
            .iter()
            .map(|(r, t)| Message {
                role: match r {
                    Role::System => ChatRole::System,
                    Role::User => ChatRole::User,
                    Role::Assistant => ChatRole::Assistant,
                },
                content: t,
            })
            .collect();
        let ids = l.tok.encode(&l.template.render(&msgs, true), false, true);
        let n_ctx = l.model.config().n_ctx;
        if ids.is_empty() || ids.len() >= n_ctx {
            return Err(format!(
                "the prompt is {} tokens; the model holds {n_ctx}",
                ids.len()
            ));
        }
        let room = n_ctx - ids.len();
        let max_new = req.max_tokens.min(room);
        let mut session =
            Session::new(&l.model, ids.len() + max_new).map_err(|e| format!("{e:?}"))?;
        let mut sampler = Sampler::new(req.temperature, 0, req.top_p, req.seed);
        let mut logits = session
            .prefill(&ids)
            .map_err(|e| format!("{e:?}"))?
            .to_vec();
        let (mut pending, mut produced, mut reason) = (Vec::new(), 0usize, "length");
        while produced < max_new {
            let next = sampler.sample(&logits);
            if l.stops.contains(&next) {
                reason = "stop";
                break;
            }
            produced += 1;
            pending.extend_from_slice(&l.tok.decode_bytes(&[next]));
            let piece = drain_utf8(&mut pending);
            if !piece.is_empty() && !emit(&piece) {
                break;
            }
            if produced == max_new || session.remaining() == 0 {
                break;
            }
            logits = session
                .forward(next)
                .map_err(|e| format!("{e:?}"))?
                .to_vec();
        }
        let rest = String::from_utf8_lossy(&pending).into_owned();
        if !rest.is_empty() {
            emit(&rest);
        }
        Ok(Finish {
            reason,
            prompt_tokens: ids.len(),
            completion_tokens: produced,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_split_across_tokens_is_sent_whole() {
        // "नमस्ते" is 18 bytes; feed it three bytes shy of each boundary.
        let bytes = "नमस्ते 🙂".as_bytes();
        let mut pending = Vec::new();
        let mut out = String::new();
        for chunk in bytes.chunks(2) {
            pending.extend_from_slice(chunk);
            let piece = drain_utf8(&mut pending);
            assert!(std::str::from_utf8(piece.as_bytes()).is_ok());
            out.push_str(&piece);
        }
        assert!(pending.is_empty());
        assert_eq!(out, "नमस्ते 🙂");
    }

    #[test]
    fn invalid_bytes_become_a_replacement_character_and_do_not_stall() {
        let mut p = vec![b'a', 0xFF, b'b'];
        assert_eq!(drain_utf8(&mut p), "a\u{FFFD}b");
        assert!(p.is_empty());
        let mut p = vec![b'a', 0xE0, 0xA4]; // an unfinished three-byte character
        assert_eq!(drain_utf8(&mut p), "a");
        assert_eq!(p, vec![0xE0, 0xA4], "kept for the next piece");
    }

    #[test]
    fn models_are_the_plain_named_gguf_files_sorted() {
        let d = std::env::temp_dir().join(format!("mouli-serve-models-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for f in [
            "b-model.gguf",
            "a_model.gguf",
            "notes.txt",
            "bad name.gguf",
            "c.GGUF",
            ".gguf",
        ] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        std::fs::create_dir_all(d.join("dir.gguf")).unwrap();
        assert_eq!(list_models(&d).unwrap(), vec!["a_model", "b-model"]);
        assert!(Engine::open(&d).is_ok());
        let empty = d.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert!(Engine::open(&empty).is_err());
        assert!(Engine::open(&d.join("missing")).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
