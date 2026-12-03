// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! A swarm owner's passphrase backup (fix plan I, D5): the owner record sealed with a key derived
//! from a passphrase by Argon2id (64 MiB, 3 passes, 1 lane), ChaCha20-Poly1305, the whole header
//! (format, parameters, salt, nonce) bound in as associated data so none of it can be changed.
//! Parameters read back are capped, so a crafted file can't make an import take minutes or gigabytes.
//! There is no way back from a lost passphrase.

use base64::Engine;
use openhydra_network::swarm_blob::{aead_open, aead_seal};
use rand::RngCore;
use serde::{Deserialize, Serialize};

const FORMAT: &str = "openhydra-swarm-backup-v1";
/// What a backup is made with: 64 MiB (argon2 counts memory in 1 KiB blocks: 65536 of them).
pub const M_KIB: u32 = 64 * 1024;
pub const T_COST: u32 = 3;
pub const P_COST: u32 = 1;
/// What an import accepts at most (and at least: a weaker file isn't one of ours).
/// 256 MiB: four times what a backup is made with, so a crafted file can't make an import take
/// more memory than that.
const MAX_M_KIB: u32 = 256 * 1024;
const MAX_T: u32 = 10;
const MAX_P: u32 = 4;
/// A passphrase this long at least.
pub const MIN_PASSPHRASE_CHARS: usize = 12;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Envelope {
    pub format: String,
    pub m_kib: u32,
    pub t_cost: u32,
    pub p_cost: u32,
    pub salt: String,
    pub nonce: String,
    pub ciphertext: String,
}

fn b64(b: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(b)
}
fn unb64(s: &str) -> Result<Vec<u8>, String> {
    base64::engine::general_purpose::STANDARD.decode(s).map_err(|e| format!("backup file: {e}"))
}

fn header(e: &Envelope) -> Vec<u8> {
    format!("{}\n{}\n{}\n{}\n{}\n{}", e.format, e.m_kib, e.t_cost, e.p_cost, e.salt, e.nonce).into_bytes()
}

fn derive(passphrase: &str, salt: &[u8], m: u32, t: u32, p: u32) -> Result<[u8; 32], String> {
    let params = argon2::Params::new(m, t, p, Some(32)).map_err(|e| format!("backup parameters: {e}"))?;
    let a = argon2::Argon2::new(argon2::Algorithm::Argon2id, argon2::Version::V0x13, params);
    let mut key = [0u8; 32];
    a.hash_password_into(passphrase.as_bytes(), salt, &mut key).map_err(|e| format!("derive the backup key: {e}"))?;
    Ok(key)
}

/// Whether `p` is strong enough for a backup that can't be recovered without it: 12 characters at
/// least, and not one repeated character or an obvious sequence. Why not, when not.
pub fn check_passphrase(p: &str) -> Result<(), String> {
    let chars: Vec<char> = p.chars().collect();
    if chars.len() < MIN_PASSPHRASE_CHARS {
        return Err(format!("use a passphrase of {MIN_PASSPHRASE_CHARS} characters or more (a few unrelated words work well)"));
    }
    let distinct: std::collections::BTreeSet<char> = chars.iter().copied().collect();
    if distinct.len() < 5 {
        return Err("that passphrase repeats too few characters; use a few unrelated words".into());
    }
    let lower = p.to_lowercase();
    for weak in ["password", "123456", "qwerty", "openhydra", "abcdef"] {
        if lower.contains(weak) {
            return Err("that passphrase contains a common word or sequence; use a few unrelated words".into());
        }
    }
    Ok(())
}

/// Seal `plain` (a swarm record's JSON) under `passphrase`.
pub fn seal(plain: &[u8], passphrase: &str) -> Result<String, String> {
    check_passphrase(passphrase)?;
    let mut salt = [0u8; 16];
    let mut nonce = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut salt);
    rand::thread_rng().fill_bytes(&mut nonce);
    let mut e = Envelope { format: FORMAT.into(), m_kib: M_KIB, t_cost: T_COST, p_cost: P_COST, salt: b64(&salt), nonce: b64(&nonce), ciphertext: String::new() };
    let key = derive(passphrase, &salt, M_KIB, T_COST, P_COST)?;
    let ct = aead_seal(key, &nonce, &header(&e), plain).map_err(|_| "seal the backup".to_string())?;
    e.ciphertext = b64(&ct);
    serde_json::to_string_pretty(&e).map_err(|e| e.to_string())
}

/// Open a backup made by [`seal`]: its parameters within bounds, its header untouched, the
/// passphrase right.
pub fn open(text: &str, passphrase: &str) -> Result<Vec<u8>, String> {
    if text.len() > 4 * 1024 * 1024 {
        return Err("that isn't an OpenHydra swarm backup (too large)".into());
    }
    let e: Envelope = serde_json::from_str(text).map_err(|_| "that isn't an OpenHydra swarm backup".to_string())?;
    if e.format != FORMAT {
        return Err("that isn't an OpenHydra swarm backup (another format)".into());
    }
    if !(M_KIB..=MAX_M_KIB).contains(&e.m_kib) || !(1..=MAX_T).contains(&e.t_cost) || !(1..=MAX_P).contains(&e.p_cost) {
        return Err("this backup's settings are outside what OpenHydra accepts".into());
    }
    let salt = unb64(&e.salt)?;
    let nonce: [u8; 12] = unb64(&e.nonce)?.try_into().map_err(|_| "backup file: nonce".to_string())?;
    if salt.len() < 16 {
        return Err("backup file: salt".into());
    }
    let key = derive(passphrase, &salt, e.m_kib, e.t_cost, e.p_cost)?;
    aead_open(key, &nonce, &header(&e), &unb64(&e.ciphertext)?).map_err(|_| "wrong passphrase, or the backup file was changed".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PASS: &str = "copper lantern orbit meadow";

    #[test]
    fn a_backup_opens_only_with_its_passphrase_and_untouched() {
        let b = seal(b"{\"swarm\":1}", PASS).unwrap();
        assert_eq!(open(&b, PASS).unwrap(), b"{\"swarm\":1}");
        assert!(open(&b, "copper lantern orbit meadoW").is_err(), "wrong passphrase");
        let e: Envelope = serde_json::from_str(&b).unwrap();
        assert_eq!((e.m_kib, e.t_cost, e.p_cost), (65536, 3, 1));
        // The header is bound in: changing the parameters (within bounds) or the salt fails.
        for change in 0..3 {
            let mut t = e.clone();
            match change {
                0 => t.t_cost = 4,
                1 => t.salt = b64(&[7u8; 16]),
                _ => t.m_kib = M_KIB * 2,
            }
            assert!(open(&serde_json::to_string(&t).unwrap(), PASS).is_err(), "change {change}");
        }
        // Parameters outside the bounds are refused before any work.
        for (m, t, p) in [(M_KIB * 32, 3, 1), (M_KIB, 100, 1), (M_KIB, 3, 64), (8 * 1024, 3, 1)] {
            let x = Envelope { m_kib: m, t_cost: t, p_cost: p, ..e.clone() };
            let err = open(&serde_json::to_string(&x).unwrap(), PASS).unwrap_err();
            assert!(err.contains("outside"), "{m} {t} {p}: {err}");
        }
        assert!(open("not a backup", PASS).is_err());
    }

    /// 64 MiB is 65536 one-KiB blocks; an import refuses a file asking for more than 256 MiB, more
    /// than 10 passes or 4 lanes, before deriving anything.
    #[test]
    fn the_memory_is_64_mib_and_a_hostile_header_is_refused_before_any_work() {
        assert_eq!(M_KIB, 65_536);
        let b = seal(b"x", PASS).unwrap();
        let e: Envelope = serde_json::from_str(&b).unwrap();
        assert_eq!(e.m_kib, 65_536);
        for (m, t) in [(MAX_M_KIB + 1, 3), (u32::MAX, 3), (M_KIB, MAX_T + 1), (M_KIB, u32::MAX)] {
            let x = Envelope { m_kib: m, t_cost: t, ..e.clone() };
            let start = std::time::Instant::now();
            let err = open(&serde_json::to_string(&x).unwrap(), PASS).unwrap_err();
            assert!(err.contains("outside"), "{m} {t}: {err}");
            assert!(start.elapsed() < std::time::Duration::from_millis(200), "refused before deriving");
        }
    }

    #[test]
    fn a_weak_passphrase_is_refused() {
        for weak in ["short", "aaaaaaaaaaaaaaaa", "mypassword1234", "123456789012abc"] {
            assert!(check_passphrase(weak).is_err(), "{weak}");
            assert!(seal(b"x", weak).is_err());
        }
        check_passphrase(PASS).unwrap();
    }
}
