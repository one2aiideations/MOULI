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
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

/// The datagram announcing `profile`: magic, text, then HMAC-SHA-256 of both under `secret`.
#[must_use]
pub fn seal(secret: &[u8], profile: &Profile) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(profile.encode().as_bytes());
    let mac = hmac_sha256(secret, &out);
    out.extend_from_slice(&mac);
    out
}

/// The profile in a datagram, if it is well formed and signed with `secret`.
#[must_use]
pub fn open(secret: &[u8], packet: &[u8]) -> Option<Profile> {
    if packet.len() > MAX_PACKET || packet.len() < MAGIC.len() + 32 || !packet.starts_with(MAGIC) {
        return None;
    }
    let (body, mac) = packet.split_at(packet.len() - 32);
    if !same(&hmac_sha256(secret, body), mac) {
        return None;
    }
    Profile::decode(std::str::from_utf8(&body[MAGIC.len()..]).ok()?)
}

/// Machines heard from, newest announcement per id.
#[derive(Default)]
pub struct Registry {
    seen: BTreeMap<String, (Profile, IpAddr, Instant)>,
}

impl Registry {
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
            gflops: 100.0,
            stage_port: 8090,
        }
    }

    #[test]
    fn only_the_same_secret_opens_an_announcement() {
        let packet = seal(b"shared secret 123456", &profile("aa"));
        assert_eq!(open(b"shared secret 123456", &packet).unwrap().id, "aa");
        assert!(open(b"another secret 12345", &packet).is_none());
        let mut bent = packet.clone();
        bent[14] ^= 1;
        assert!(open(b"shared secret 123456", &bent).is_none());
        assert!(open(b"shared secret 123456", &packet[..packet.len() - 1]).is_none());
        assert!(open(b"shared secret 123456", b"MOULIMESH1").is_none());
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
