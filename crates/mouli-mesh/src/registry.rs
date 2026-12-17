//! Announcements between machines: a profile as text, signed with a shared secret, in one UDP
//! datagram; and the table of machines heard from recently.

use crate::profile::Profile;
use mouli_crypto::hmac::hmac_sha256;
use std::collections::BTreeMap;
use std::net::IpAddr;
use std::time::{Duration, Instant};

const MAGIC: &[u8] = b"MOULIMESH1";
/// Largest datagram accepted.
pub const MAX_PACKET: usize = 1200;

/// Compares two tags without stopping at the first difference.
pub(crate) fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

/// How far a datagram's clock may be from ours before it is refused (replays older than this are
/// refused; within it, a replay can only repeat what was already announced).
pub const MAX_SKEW: u64 = 30;

/// Seconds since 1970.
#[must_use]
pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The datagram announcing `profile` now.
#[must_use]
pub fn seal(secret: &[u8], profile: &Profile) -> Vec<u8> {
    seal_at(secret, profile, unix_now())
}

/// The datagram announcing `profile` at time `ts`: magic, text with the time, then HMAC-SHA-256 of
/// both under `secret`.
#[must_use]
pub fn seal_at(secret: &[u8], profile: &Profile, ts: u64) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(format!("ts={ts}\n").as_bytes());
    out.extend_from_slice(profile.encode().as_bytes());
    let mac = hmac_sha256(secret, &out);
    out.extend_from_slice(&mac);
    out
}

const WHO: &[u8] = b"MOULIWHO1";

/// A signed question "who is there?": every machine running `mouli-meshd run` answers it with its
/// announcement, straight back to where it came from. The asker is not itself a machine.
#[must_use]
pub fn seal_who(secret: &[u8], ts: u64) -> Vec<u8> {
    let mut out = WHO.to_vec();
    out.extend_from_slice(&ts.to_le_bytes());
    let mac = hmac_sha256(secret, &out);
    out.extend_from_slice(&mac);
    out
}

/// Whether `packet` is a question signed with `secret` within [`MAX_SKEW`] of `now`.
#[must_use]
pub fn is_who(secret: &[u8], packet: &[u8], now: u64) -> bool {
    if packet.len() != WHO.len() + 8 + 32 || !packet.starts_with(WHO) {
        return false;
    }
    let (body, mac) = packet.split_at(packet.len() - 32);
    let Ok(ts) = <[u8; 8]>::try_from(&body[WHO.len()..]) else {
        return false;
    };
    same(&hmac_sha256(secret, body), mac) && u64::from_le_bytes(ts).abs_diff(now) <= MAX_SKEW
}

/// The profile and time in a datagram, if it is well formed, signed with `secret` and within
/// [`MAX_SKEW`] seconds of `now`.
#[must_use]
pub fn open_at(secret: &[u8], packet: &[u8], now: u64) -> Option<(Profile, u64)> {
    if packet.len() > MAX_PACKET || packet.len() < MAGIC.len() + 32 || !packet.starts_with(MAGIC) {
        return None;
    }
    let (body, mac) = packet.split_at(packet.len() - 32);
    if !same(&hmac_sha256(secret, body), mac) {
        return None;
    }
    let text = std::str::from_utf8(&body[MAGIC.len()..]).ok()?;
    let (first, rest) = text.split_once('\n')?;
    let ts: u64 = first.strip_prefix("ts=")?.parse().ok()?;
    if ts.abs_diff(now) > MAX_SKEW {
        return None;
    }
    Some((Profile::decode(rest)?, ts))
}

/// [`open_at`] with the clock of this machine.
#[must_use]
pub fn open(secret: &[u8], packet: &[u8]) -> Option<(Profile, u64)> {
    open_at(secret, packet, unix_now())
}

/// Machines heard from, newest announcement per id.
#[derive(Default)]
pub struct Registry {
    seen: BTreeMap<String, (Profile, IpAddr, Instant)>,
    /// The newest announcement time accepted from each machine.
    newest: BTreeMap<String, u64>,
}

impl Registry {
    /// Like [`Registry::update`], for an announcement made at `ts`: one older than the newest from
    /// that machine is a replay and is ignored (`false`).
    pub fn update_at(&mut self, p: Profile, ts: u64, from: IpAddr, now: Instant) -> bool {
        if self.newest.get(&p.id).is_some_and(|&n| ts < n) {
            return false;
        }
        self.newest.insert(p.id.clone(), ts);
        self.update(p, from, now)
    }

    /// Records an announcement from `from`. Returns whether this machine is new or changed
    /// (so a caller can print only changes).
    pub fn update(&mut self, p: Profile, from: IpAddr, now: Instant) -> bool {
        let changed = self.seen.get(&p.id).is_none_or(|(old, ip, _)| {
            old.ram_mb != p.ram_mb
                || old.gpus != p.gpus
                || old.stage_port != p.stage_port
                || *ip != from
        });
        self.seen.insert(p.id.clone(), (p, from, now));
        changed
    }

    /// Machines heard from within `max_age`, by id.
    #[must_use]
    pub fn live(&self, now: Instant, max_age: Duration) -> Vec<(&Profile, IpAddr)> {
        self.seen
            .values()
            .filter(|(_, _, at)| now.duration_since(*at) <= max_age)
            .map(|(p, ip, _)| (p, *ip))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(id: &str) -> Profile {
        Profile {
            id: id.into(),
            threads: 4,
            ram_mb: 8000,
            ram_free_mb: 5000,
            gpus: Vec::new(),
            mem_gbps: 20.0,
            gpu_gbps: 0.0,
            gflops: 100.0,
            stage_port: 8090,
        }
    }

    #[test]
    fn only_the_same_secret_opens_an_announcement() {
        let packet = seal(b"shared secret 123456", &profile("aa"));
        assert_eq!(open(b"shared secret 123456", &packet).unwrap().0.id, "aa");
        assert!(open(b"another secret 12345", &packet).is_none());
        let mut bent = packet.clone();
        bent[14] ^= 1;
        assert!(open(b"shared secret 123456", &bent).is_none());
        assert!(open(b"shared secret 123456", &packet[..packet.len() - 1]).is_none());
        assert!(open(b"shared secret 123456", b"MOULIMESH1").is_none());
    }

    #[test]
    fn an_old_announcement_is_refused_and_a_replay_does_not_roll_back() {
        let k = b"shared secret 123456";
        let old = seal_at(k, &profile("aa"), 1000);
        assert!(open_at(k, &old, 1000 + MAX_SKEW).is_some());
        assert!(open_at(k, &old, 1000 + MAX_SKEW + 1).is_none(), "too old");
        assert!(
            open_at(k, &old, 1000 - MAX_SKEW - 1).is_none(),
            "from the future"
        );
        let mut r = Registry::default();
        let ip: IpAddr = "192.0.2.7".parse().unwrap();
        let now = Instant::now();
        let mut newer = profile("aa");
        newer.ram_free_mb = 100;
        assert!(r.update_at(newer, 1010, ip, now));
        // The older announcement, replayed, changes nothing.
        let mut stale = profile("aa");
        stale.ram_mb = 99999;
        assert!(!r.update_at(stale, 1000, ip, now));
        assert_eq!(r.live(now, Duration::from_secs(1))[0].0.ram_free_mb, 100);
    }

    #[test]
    fn a_question_is_signed_and_fresh() {
        let k = b"shared secret 123456";
        let q = seal_who(k, 500);
        assert!(is_who(k, &q, 500));
        assert!(!is_who(b"another secret 12345", &q, 500));
        assert!(!is_who(k, &q, 500 + MAX_SKEW + 1));
        assert!(!is_who(k, &seal(k, &profile("aa")), 500));
    }

    #[test]
    fn machines_expire_and_changes_are_noticed() {
        let mut r = Registry::default();
        let t0 = Instant::now();
        let ip: IpAddr = "192.0.2.7".parse().unwrap();
        assert!(r.update(profile("aa"), ip, t0));
        assert!(!r.update(profile("aa"), ip, t0), "same announcement again");
        let mut bigger = profile("aa");
        bigger.ram_mb = 16000;
        assert!(r.update(bigger, ip, t0));
        assert!(r.update(profile("bb"), ip, t0 + Duration::from_secs(20)));
        let live = r.live(t0 + Duration::from_secs(21), Duration::from_secs(15));
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].0.id, "bb");
    }
}
