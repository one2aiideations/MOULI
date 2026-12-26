//! `/apps`: the app store on the device.
//!
//! The list of apps is fetched over HTTPS with its signature and checked against the same keys
//! that sign OS updates (`mouli_update::apps::verify_list`): whoever may change the system may
//! choose its apps, and no one else; a program is downloaded only from
//! a checked list, and installed only when its size and SHA-256 match the list
//! (`mouli_update::apps::install`). A program may come from any HTTPS host, as the signed hash,
//! not the host, is what is trusted. Apps then run in their own sandbox ([`crate::apprun`]).
//!
//! The store lives on the `apps` release of the public release repository
//! ([`DEFAULT_STORE_URL`]): the list is the asset `apps`, its signature `apps.sig`, and programs
//! are further assets of that release. Two files on the data disk set it up:
//! - `apps/store.conf` (optional): `url https://host/path` for another store (the list is then
//!   `<url>/apps`, its signature `<url>/apps.sig`).
//! - `updates/trust.keys`: the OS update trust file ([`crate::updatecheck`]), which also says
//!   who may sign the app list.
//!
//! Commands: `/apps` (what the store offers and what is installed), `/apps install ID`,
//! `/apps update` (every installed app with a newer version on the list), `/apps run ID [ARGS]`
//! (starts it in its sandbox, its output going to `ID/last-run.log`), `/apps rollback ID`,
//! `/apps remove ID`, `/apps purge ID` (also its data).

use crate::fetch::{self, Fetcher};
use mouli_screen::screens::{StoreRow, StoreState};
use mouli_update::apps::{self, App, List, MAX_LIST_BYTES, MAX_PROGRAM_BYTES};
use mouli_update::{DetachedSig, TrustStore};
use std::io::{Read, Write};
use std::path::Path;

/// Where the store is when `apps/store.conf` names none: the `apps` release of the public
/// release repository (`<url>/apps` and `<url>/apps.sig` are its assets).
pub const DEFAULT_STORE_URL: &str = "https://github.com/yesmouli/MOULI/releases/download/apps";

/// 2024-01-01: a clock before this has not been set, and an expired list would look fresh.
const CLOCK_SET_AFTER: i64 = 1_704_067_200;

/// Where the store is: its base address, always `https://`.
///
/// # Errors
/// A message for a missing, unknown or non-HTTPS line.
pub fn parse_conf(text: &str) -> Result<String, String> {
    let mut url = None;
    for line in text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        match line.split_once(char::is_whitespace) {
            Some(("url", v)) => {
                let v = v.trim().trim_end_matches('/');
                if !v.starts_with("https://") || v.len() <= "https://".len() {
                    return Err("the store address must start with https://".into());
                }
                url = Some(v.to_string());
            }
            _ => return Err(format!("store.conf: cannot read the line \"{line}\"")),
        }
    }
    url.ok_or_else(|| "store.conf has no \"url\" line".into())
}

fn any_host(_: &str) -> bool {
    true
}

/// The rules for store downloads: HTTPS only, any host.
#[must_use]
pub fn policy() -> fetch::Policy {
    fetch::Policy {
        allow_host: any_host,
        allow_loopback_http: false,
    }
}

fn get_small<F: Fetcher>(
    f: &F,
    url: &str,
    policy: &fetch::Policy,
    limit: usize,
) -> Result<Vec<u8>, String> {
    let reply = fetch::open(f, url, &[], policy)?;
    if reply.status != 200 {
        return Err(format!("the store answered {} for {url}", reply.status));
    }
    let mut body = Vec::new();
    reply
        .body
        .take(limit as u64 + 1)
        .read_to_end(&mut body)
        .map_err(|e| format!("reading {url}: {e}"))?;
    if body.len() > limit {
        return Err(format!("{url} is larger than allowed"));
    }
    Ok(body)
}

/// Fetches the list and its signature from `url` and checks them.
///
/// # Errors
/// When the store cannot be reached or the list is refused (bad signature, expired, malformed):
/// such a list is not used at all.
pub fn fetch_list<F: Fetcher>(
    f: &F,
    url: &str,
    trust: &TrustStore,
    now: i64,
    policy: &fetch::Policy,
) -> Result<List, String> {
    let list = get_small(f, &format!("{url}/apps"), policy, MAX_LIST_BYTES)?;
    let sig = get_small(f, &format!("{url}/apps.sig"), policy, 4096)?;
    let sig = String::from_utf8(sig).map_err(|_| "the list's signature is not text")?;
    let sig =
        DetachedSig::parse(&sig).map_err(|e| format!("the list's signature is damaged ({e})"))?;
    apps::verify_list(&list, &[sig], trust, now)
        .map_err(|e| format!("the app list was refused ({e}); nothing from it was used"))
}

/// Downloads `app`'s program and installs it under `root`.
///
/// # Errors
/// When the download fails, is larger than the list says, or does not match; nothing is
/// installed then and the partial download is removed.
pub fn download_and_install<F: Fetcher>(
    f: &F,
    root: &Path,
    app: &App,
    policy: &fetch::Policy,
) -> Result<(), String> {
    if app.size > MAX_PROGRAM_BYTES {
        return Err(format!("{} is larger than an app may be", app.id));
    }
    std::fs::create_dir_all(root).map_err(|e| format!("{}: {e}", root.display()))?;
    let part = root.join(format!(".{}.download", app.id));
    let result = (|| {
        let reply = fetch::open(f, &app.url, &[], policy)?;
        if reply.status != 200 {
            return Err(format!(
                "the server answered {} for {}",
                reply.status, app.url
            ));
        }
        let mut out =
            std::fs::File::create(&part).map_err(|e| format!("{}: {e}", part.display()))?;
        let copied = std::io::copy(&mut reply.body.take(app.size + 1), &mut out)
            .map_err(|e| format!("downloading {}: {e}", app.id))?;
        out.flush().map_err(|e| e.to_string())?;
        if copied != app.size {
            return Err(format!(
                "{}: got {copied} bytes, the list says {}",
                app.id, app.size
            ));
        }
        apps::install(root, app, &part, false).map_err(|e| e.to_string())
    })();
    let _ = std::fs::remove_file(&part);
    result
}

/// Starts installed app `id` in its sandbox, in the background.
fn start(root: &Path, id: &str, args: &[&str]) -> String {
    if apps::current(root, id).is_none() {
        return format!("{id} is not installed.");
    }
    let log_path = root.join(id).join("last-run.log");
    let log = match std::fs::File::create(&log_path) {
        Ok(f) => f,
        Err(e) => return format!("{}: {e}.", log_path.display()),
    };
    let err = match log.try_clone() {
        Ok(f) => f,
        Err(e) => return format!("{}: {e}.", log_path.display()),
    };
    let args: Vec<String> = args.iter().map(|a| (*a).to_string()).collect();
    match crate::apprun::command(root, id, &args)
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(err)
        .spawn()
    {
        Ok(child) => format!(
            "{id} started in its sandbox (process {}); its output goes to {}.",
            child.id(),
            log_path.display()
        ),
        Err(e) => format!("{id} could not be started: {e}."),
    }
}

fn describe(list: &List, root: &Path) -> String {
    let mut out = String::new();
    if list.apps.is_empty() {
        out.push_str("The store offers no apps.");
    }
    for a in &list.apps {
        let state = match apps::current(root, &a.id) {
            Some(v) if v == a.version => "installed".to_string(),
            Some(v) if v < a.version => format!("{} installed, update available", v.render()),
            Some(v) => format!("{} installed", v.render()),
            None => "not installed".into(),
        };
        let net = if a.net.is_empty() {
            "no network".to_string()
        } else {
            // The sandbox can only allow or refuse the network, not choose hosts.
            format!("network: any address (names {})", a.net.join(", "))
        };
        out.push_str(&format!(
            "{} {} - {}: {} ({} MB, {net}; {state})\n",
            a.id,
            a.version.render(),
            a.name,
            a.summary,
            a.size.div_ceil(1 << 20),
        ));
    }
    out.trim_end().to_string()
}

/// Runs one `/apps` command with apps installed under `root` and the store set up from `conf`.
/// `list` gets the checked list when a command needs it.
#[must_use]
pub fn run_command<F: Fetcher>(
    f: &F,
    root: &Path,
    words: &[&str],
    list: impl FnOnce() -> Result<List, String>,
    policy: &fetch::Policy,
) -> String {
    let find = |l: &List, id: &str| l.apps.iter().find(|a| a.id == id).cloned();
    match words {
        [] => match list() {
            Ok(l) => describe(&l, root),
            Err(e) => format!("The store could not be read: {e}."),
        },
        ["install", id] => match list() {
            Ok(l) => match find(&l, id) {
                Some(a) => match download_and_install(f, root, &a, policy) {
                    Ok(()) => {
                        let note = if a.net.is_empty() {
                            ""
                        } else {
                            " It can reach any address on the network."
                        };
                        format!("{} {} installed.{note}", a.id, a.version.render())
                    }
                    Err(e) => format!("{id} was not installed: {e}."),
                },
                None => format!("The store has no app called {id}."),
            },
            Err(e) => format!("The store could not be read: {e}."),
        },
        ["update"] => match list() {
            Ok(l) => {
                let mut notes = Vec::new();
                for a in &l.apps {
                    match apps::current(root, &a.id) {
                        Some(v) if v < a.version => {
                            notes.push(match download_and_install(f, root, a, policy) {
                                Ok(()) => {
                                    let _ = apps::prune(root, &a.id);
                                    format!("{} {} -> {}", a.id, v.render(), a.version.render())
                                }
                                Err(e) => format!("{}: not updated ({e})", a.id),
                            });
                        }
                        _ => {}
                    }
                }
                if notes.is_empty() {
                    "Every installed app is up to date.".into()
                } else {
                    notes.join("\n")
                }
            }
            Err(e) => format!("The store could not be read: {e}."),
        },
        ["rollback", id] => match apps::rollback(root, id) {
            Ok(v) => format!("{id} is back on {}.", v.render()),
            Err(e) => format!("{id}: {e}."),
        },
        ["run", id, args @ ..] => start(root, id, args),
        ["remove" | "purge", id] => match apps::remove(root, id, words[0] == "purge") {
            Ok(()) if words[0] == "purge" => format!("{id} and its data were removed."),
            Ok(()) => format!("{id} was removed; its data was kept."),
            Err(e) => format!("{id}: {e}."),
        },
        _ => "Use /apps, /apps install ID, /apps update, /apps run ID [ARGS], /apps rollback ID, /apps remove ID or /apps purge ID.".into(),
    }
}

/// The whole `/apps` command for the desktop: reads the store's files under `data/apps`.
#[must_use]
pub fn command<F: Fetcher>(f: &F, data: Option<&Path>, now: i64, args: &str) -> String {
    let Some(data) = data else {
        return "No data disk, so there is nowhere to keep apps.".into();
    };
    let root = data.join("apps");
    let words: Vec<&str> = args.split_whitespace().collect();
    let policy = policy();
    let list = || checked_list(f, data, now, &policy);
    run_command(f, &root, &words, list, &policy)
}

/// The store's list, fetched and checked against the keys on the data disk.
fn checked_list<F: Fetcher>(
    f: &F,
    data: &Path,
    now: i64,
    policy: &fetch::Policy,
) -> Result<List, String> {
    let root = data.join("apps");
    if now < CLOCK_SET_AFTER {
        return Err("the clock is not set yet (connect to a network first)".to_string());
    }
    let url = match std::fs::read_to_string(root.join("store.conf")) {
        Ok(t) => parse_conf(&t)?,
        Err(_) => DEFAULT_STORE_URL.to_string(),
    };
    // The app list is signed with the OS update keys.
    let trust = std::fs::read_to_string(data.join("updates").join("trust.keys"))
        .map_err(|_| {
            "the OS update keys (updates/trust.keys) are missing, and they also sign the app list"
                .to_string()
        })
        .and_then(|t| TrustStore::parse_file(&t).map_err(|e| format!("updates/trust.keys: {e}")))?;
    if trust.keys.is_empty() {
        return Err("updates/trust.keys has no usable key".into());
    }
    fetch_list(f, &url, &trust, now, policy)
}

/// The rows of the Store screen: the checked list, with what is installed under `data`.
///
/// # Errors
/// A message when there is no data disk or the list cannot be read.
pub fn rows<F: Fetcher>(f: &F, data: Option<&Path>, now: i64) -> Result<Vec<StoreRow>, String> {
    let data = data.ok_or("No data disk, so there is nowhere to keep apps.")?;
    let list = checked_list(f, data, now, &policy())
        .map_err(|e| format!("The store could not be read: {e}."))?;
    Ok(rows_of(&list, &data.join("apps")))
}

fn rows_of(list: &List, root: &Path) -> Vec<StoreRow> {
    list.apps
        .iter()
        .map(|a| StoreRow {
            id: a.id.clone(),
            name: a.name.clone(),
            version: a.version.render(),
            summary: a.summary.clone(),
            size_mb: a.size.div_ceil(1 << 20),
            network: !a.net.is_empty(),
            state: match apps::current(root, &a.id) {
                Some(v) if v < a.version => StoreState::Update,
                Some(_) => StoreState::Installed,
                None => StoreState::Available,
            },
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fetch::Reply;
    use ed25519_dalek::{Signer, SigningKey};
    use mouli_update::{key_id, SemVer};
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use std::path::PathBuf;

    /// A canned answer: status, headers, body.
    type Canned = (u16, Vec<(String, String)>, Vec<u8>);
    struct Fake(HashMap<String, Canned>);
    impl Fetcher for Fake {
        fn get(&self, url: &str, _: &[(String, String)]) -> Result<Reply, String> {
            match self.0.get(url) {
                Some((status, headers, body)) => Ok(Reply {
                    status: *status,
                    headers: headers.clone(),
                    body: Box::new(std::io::Cursor::new(body.clone())),
                }),
                None => Err("connection failed".into()),
            }
        }
    }

    const NOW: i64 = 1_800_000_000;
    const URL: &str = "https://store.example/v1";

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("moulid-store-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn app(version: &str, program: &[u8]) -> App {
        App {
            id: "archive".into(),
            version: SemVer::parse(version).unwrap(),
            name: "Model Archive".into(),
            summary: "Keeps model repositories offline".into(),
            size: program.len() as u64,
            sha256: Sha256::digest(program).into(),
            url: format!("https://cdn.example/archive-{version}"),
            net: vec!["huggingface.co".into()],
            caps: Vec::new(),
        }
    }

    /// A store serving `apps` signed by `key`, with each program at its url (behind a redirect
    /// for the first).
    fn store(key: &SigningKey, apps: &[(App, Vec<u8>)]) -> (Fake, TrustStore) {
        let list = List {
            expires_at: NOW + 1000,
            apps: apps.iter().map(|(a, _)| a.clone()).collect(),
            signed_by: key_id(&key.verifying_key()),
        };
        let bytes = list.render();
        let sig_text = DetachedSig {
            header: "MOULI-SIG-1".into(),
            key_id: key_id(&key.verifying_key()),
            sig_bytes: key.sign(&bytes).to_bytes(),
        }
        .render();
        let mut m = HashMap::new();
        m.insert(format!("{URL}/apps"), (200, vec![], bytes));
        m.insert(
            format!("{URL}/apps.sig"),
            (200, vec![], sig_text.into_bytes()),
        );
        for (i, (a, program)) in apps.iter().enumerate() {
            if i == 0 {
                let real = format!("{}-real", a.url);
                m.insert(
                    a.url.clone(),
                    (302, vec![("location".into(), real.clone())], vec![]),
                );
                m.insert(real, (200, vec![], program.clone()));
            } else {
                m.insert(a.url.clone(), (200, vec![], program.clone()));
            }
        }
        let mut trust = TrustStore::new(1);
        trust.add_key("store", key.verifying_key());
        (Fake(m), trust)
    }

    fn cmd(f: &Fake, root: &Path, trust: &TrustStore, words: &[&str]) -> String {
        let p = policy();
        run_command(f, root, words, || fetch_list(f, URL, trust, NOW, &p), &p)
    }

    #[test]
    fn the_conf_needs_an_https_url() {
        assert_eq!(
            parse_conf("# s\nurl https://a.example/x/\n").unwrap(),
            "https://a.example/x"
        );
        assert!(parse_conf("url http://a.example").is_err());
        assert!(parse_conf("").is_err());
        assert!(parse_conf("server x").is_err());
    }

    #[test]
    fn install_update_rollback_remove_from_a_signed_list() {
        let key = SigningKey::from_bytes(&[3; 32]);
        let root = tmp("flow");
        let v1 = b"#!/bin/sh\necho one\n".to_vec();
        let (f, trust) = store(&key, &[(app("1.0.0", &v1), v1.clone())]);
        let listing = cmd(&f, &root, &trust, &[]);
        assert!(
            listing.contains("archive 1.0.0 - Model Archive"),
            "{listing}"
        );
        assert!(
            listing.contains("network: any address (names huggingface.co); not installed"),
            "{listing}"
        );
        assert_eq!(
            cmd(&f, &root, &trust, &["install", "archive"]),
            "archive 1.0.0 installed. It can reach any address on the network."
        );
        assert_eq!(
            std::fs::read(root.join("archive/1.0.0/archive")).unwrap(),
            v1
        );
        assert!(!root.join(".archive.download").exists());

        let v2 = b"#!/bin/sh\necho two\n".to_vec();
        let (f2, trust2) = store(&key, &[(app("1.1.0", &v2), v2.clone())]);
        assert!(cmd(&f2, &root, &trust2, &[]).contains("1.0.0 installed, update available"));
        assert_eq!(
            cmd(&f2, &root, &trust2, &["update"]),
            "archive 1.0.0 -> 1.1.0"
        );
        assert_eq!(
            cmd(&f2, &root, &trust2, &["update"]),
            "Every installed app is up to date."
        );
        assert_eq!(
            cmd(&f2, &root, &trust2, &["rollback", "archive"]),
            "archive is back on 1.0.0."
        );
        assert_eq!(
            cmd(&f2, &root, &trust2, &["remove", "archive"]),
            "archive was removed; its data was kept."
        );
        assert!(apps::current(&root, "archive").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_list_from_an_unknown_key_or_a_wrong_program_installs_nothing() {
        let key = SigningKey::from_bytes(&[3; 32]);
        let other = SigningKey::from_bytes(&[9; 32]);
        let root = tmp("refuse");
        let v1 = b"program".to_vec();
        let (f, _) = store(&other, &[(app("1.0.0", &v1), v1.clone())]);
        let (_, trust) = store(&key, &[]);
        let msg = cmd(&f, &root, &trust, &["install", "archive"]);
        assert!(msg.contains("was refused"), "{msg}");

        // Right signature, but the server hands out other bytes than the list names.
        let (mut f, trust) = store(&key, &[(app("1.0.0", &v1), v1.clone())]);
        let real = format!("{}-real", app("1.0.0", &v1).url);
        f.0.insert(real, (200, vec![], b"PROGRAM".to_vec()));
        let msg = cmd(&f, &root, &trust, &["install", "archive"]);
        assert!(msg.starts_with("archive was not installed"), "{msg}");
        assert!(apps::current(&root, "archive").is_none());
        assert!(!root.join(".archive.download").exists());
        // A program longer than the list says is cut off and refused.
        f.0.insert(
            format!("{}-real", app("1.0.0", &v1).url),
            (200, vec![], b"program and more".to_vec()),
        );
        let msg = cmd(&f, &root, &trust, &["install", "archive"]);
        assert!(msg.contains("the list says"), "{msg}");
        assert!(cmd(&f, &root, &trust, &["install", "nope"]).contains("no app called nope"));
        assert!(cmd(&f, &root, &trust, &["frobnicate"]).starts_with("Use /apps"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn without_set_up_files_the_store_says_what_to_add() {
        let data = tmp("nosetup");
        let f = Fake(HashMap::new());
        let msg = command(&f, Some(&data), NOW, "");
        assert!(msg.contains("updates/trust.keys"), "{msg}");
        assert!(command(&f, Some(&data), 0, "").contains("clock is not set"));
        assert!(command(&f, None, NOW, "").contains("No data disk"));
        std::fs::create_dir_all(data.join("apps")).unwrap();
        std::fs::write(data.join("apps/store.conf"), format!("url {URL}\n")).unwrap();
        let msg = command(&f, Some(&data), NOW, "");
        assert!(msg.contains("updates/trust.keys"), "{msg}");
        // A key in apps/trust.keys is not looked at: only the OS update keys count.
        let key = SigningKey::from_bytes(&[3; 32]);
        let hex: String = key
            .verifying_key()
            .to_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        std::fs::write(data.join("apps/trust.keys"), format!("key store {hex}\n")).unwrap();
        assert!(command(&f, Some(&data), NOW, "").contains("updates/trust.keys"));
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn the_list_is_checked_against_the_os_update_keys() {
        let data = tmp("oskeys");
        let key = SigningKey::from_bytes(&[3; 32]);
        let v1 = b"#!/bin/sh\necho one\n".to_vec();
        let (f, _) = store(&key, &[(app("1.0.0", &v1), v1.clone())]);
        std::fs::create_dir_all(data.join("apps")).unwrap();
        std::fs::create_dir_all(data.join("updates")).unwrap();
        std::fs::write(data.join("apps/store.conf"), format!("url {URL}\n")).unwrap();
        let hex = |k: &SigningKey| -> String {
            k.verifying_key()
                .to_bytes()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        };
        let other = SigningKey::from_bytes(&[9; 32]);
        std::fs::write(
            data.join("updates/trust.keys"),
            format!("key os {}\n", hex(&other)),
        )
        .unwrap();
        assert!(command(&f, Some(&data), NOW, "").contains("was refused"));
        std::fs::write(
            data.join("updates/trust.keys"),
            format!("key os {}\n", hex(&key)),
        )
        .unwrap();
        assert_eq!(
            command(&f, Some(&data), NOW, "install archive"),
            "archive 1.0.0 installed. It can reach any address on the network."
        );
        let shown = rows(&f, Some(&data), NOW).unwrap();
        assert_eq!(
            (shown[0].id.as_str(), shown[0].state, shown[0].network),
            ("archive", StoreState::Installed, true)
        );
        assert!(rows(&f, None, NOW).is_err());
        assert!(data.join("apps/archive/1.0.0/archive").is_file());
        // Without store.conf the public release store is asked.
        std::fs::remove_file(data.join("apps/store.conf")).unwrap();
        let mut g = HashMap::new();
        for (k, v) in &f.0 {
            g.insert(k.replace(URL, DEFAULT_STORE_URL), v.clone());
        }
        let g = Fake(g);
        assert!(command(&g, Some(&data), NOW, "").contains("archive 1.0.0 - Model Archive"));
        let _ = std::fs::remove_dir_all(&data);
    }
}
