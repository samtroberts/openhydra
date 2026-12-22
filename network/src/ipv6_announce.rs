// Copyright 2026 OpenHydra contributors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

//! Which IPv6 addresses of this device may be announced to other peers (hole-punch reliability
//! plan, work item F, phase 4, 20 Dec 2026; owner's decision 12 as amended the same day).
//!
//! Two rules ([`Ipv6Rule`]), both only for a global address the system still prefers (never
//! link-local, loopback, unique-local, Teredo or any other non-global address, never a deprecated,
//! tentative or duplicate one):
//! - **temporary only** (`--ipv6-temporary-only`; the desktop app always passes it to both helpers):
//!   only a **temporary** (privacy) address. Where the system has temporary addresses turned off there
//!   is none, so **no** IPv6 address is announced: the stable address is never used instead. A system
//!   whose address classes cannot be read announces none either.
//! - **global** (a command-line or headless node, by default): every global address, stable ones
//!   included, as before (servers need a predictable inbound address and usually have temporary
//!   addresses off).
//!
//! Both are part of `--punch-ipv6`: off, or the kill switch `--punch-legacy`, every address may be
//! announced, as before F.
//!
//! How each system says which address is temporary:
//! - Linux: the address flags (`IFA_F_TEMPORARY`, with `IFA_F_DEPRECATED`, `IFA_F_TENTATIVE`,
//!   `IFA_F_DADFAILED`) as `/proc/net/if_inet6` lists them;
//! - macOS: the address flags (`IN6_IFF_TEMPORARY`, with `IN6_IFF_DEPRECATED`, `IN6_IFF_TENTATIVE`,
//!   `IN6_IFF_DUPLICATED`, `IN6_IFF_DETACHED`, `IN6_IFF_ANYCAST`, `IN6_IFF_CLAT46`) from the
//!   `SIOCGIFAFLAG_IN6` request for each address `getifaddrs` lists;
//! - Windows: the address's origins from `GetUnicastIpAddressTable`: a prefix from a router
//!   advertisement with a random suffix is a temporary address (Microsoft's documentation of
//!   `NL_SUFFIX_ORIGIN`; Chromium reads it the same way), usable while its duplicate-address state is
//!   "preferred" and its preferred lifetime has not run out.
//!
//! Deprecated is judged by the flag AND the address's preferred lifetime (Linux: netlink
//! `IFA_CACHEINFO`; macOS: `SIOCGIFALIFETIME_IN6`; Windows: `PreferredLifetime`), and a temporary
//! address once seen deprecated stays deprecated while it is on this device ([`DeprecatedLatch`]; a
//! stable address goes by each read alone, owner's "Latch scope", 21 Dec): the router gate
//! (21 Dec) saw macOS drop the flag for about a second after each router advertisement.
//!
//! Where the rule applies: the verified address book's offers in a hole punch
//! ([`crate::own_addrs::ipv6_announceable`] calls [`announceable`]); and, through [`V6Announce`]
//! around identify, mDNS and DCUtR, the listen and external addresses identify sends every peer
//! (bootstraps included), the addresses mDNS announces on the local network, and DCUtR's own list
//! when the address book is off. Records carry no listen address (their `host` is an operator
//! setting). The bootstrap binary builds its own swarm and is not affected.
//!
//! The listener itself still accepts on every address (`[::]`); only what is announced is filtered.

use libp2p::core::transport::{ListenerId, PortUse};
use libp2p::core::{Endpoint, Multiaddr};
use libp2p::multiaddr::Protocol;
use libp2p::swarm::behaviour::ExternalAddrConfirmed;
use libp2p::swarm::{
    ConnectionDenied, ConnectionId, ExpiredListenAddr, ExternalAddrExpired, FromSwarm, NetworkBehaviour, NewListenAddr, THandler,
    THandlerInEvent, THandlerOutEvent, ToSwarm,
};
use libp2p::PeerId;
use serde::{Deserialize, Serialize};
use std::net::Ipv6Addr;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

/// How a system describes one of its IPv6 addresses, reduced to what the rule needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AddrClass {
    /// A temporary (privacy) address.
    pub temporary: bool,
    /// The system still prefers it for new use: not deprecated, tentative, a duplicate or detached.
    pub preferred: bool,
}

impl AddrClass {
    /// The desktop rule (decision 12): temporary and still preferred.
    pub fn announceable(self) -> bool {
        self.temporary && self.preferred
    }
}

/// Which of this device's global IPv6 addresses may be announced (decision 12, amended 20 Dec).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ipv6Rule {
    /// Preferred temporary addresses only; none when the system has them off (the desktop app,
    /// `--ipv6-temporary-only`).
    TemporaryOnly,
    /// Every preferred global address, stable ones included (a command-line node by default).
    Global,
}

impl Ipv6Rule {
    pub fn as_str(self) -> &'static str {
        match self {
            Ipv6Rule::TemporaryOnly => "temporary_only",
            Ipv6Rule::Global => "global",
        }
    }
}

/// The rule for one address: `global` = not a non-global address ([`crate::event_loop::is_non_global_ip`]);
/// `class` = what the system says of it (`None`: not one of its addresses, or unreadable).
pub fn announceable_by(rule: Ipv6Rule, global: bool, class: Option<AddrClass>) -> bool {
    global
        && match rule {
            Ipv6Rule::TemporaryOnly => class.is_some_and(AddrClass::announceable),
            // As before F, except that an address the system calls deprecated, tentative or a
            // duplicate is not announced.
            Ipv6Rule::Global => class.map_or(true, |c| c.preferred),
        }
}

static TEMPORARY_ONLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set the rule for every node of this process (the agent's `--ipv6-temporary-only`), like
/// [`crate::punch::set_config`].
pub fn set_temporary_only(on: bool) {
    TEMPORARY_ONLY.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    static RULE_HERE: std::cell::Cell<Option<Ipv6Rule>> = const { std::cell::Cell::new(None) };
}

/// Unit tests: the rule on this test's thread only (the process-wide one is shared by parallel tests).
#[cfg(test)]
pub(crate) fn set_rule_on_this_thread_for_tests(rule: Option<Ipv6Rule>) {
    RULE_HERE.with(|r| r.set(rule));
}

/// The rule in force.
pub fn rule() -> Ipv6Rule {
    #[cfg(test)]
    if let Some(r) = RULE_HERE.with(|r| r.get()) {
        return r;
    }
    if TEMPORARY_ONLY.load(std::sync::atomic::Ordering::Relaxed) {
        Ipv6Rule::TemporaryOnly
    } else {
        Ipv6Rule::Global
    }
}

// ── Linux: `include/uapi/linux/if_addr.h` ──
const IFA_F_TEMPORARY: u32 = 0x01;
const IFA_F_DADFAILED: u32 = 0x08;
const IFA_F_DEPRECATED: u32 = 0x20;
const IFA_F_TENTATIVE: u32 = 0x40;

/// Linux: the address flags as `/proc/net/if_inet6` gives them (its fifth column, the low 8 bits).
pub fn linux_class(flags: u32) -> AddrClass {
    AddrClass { temporary: flags & IFA_F_TEMPORARY != 0, preferred: flags & (IFA_F_DADFAILED | IFA_F_DEPRECATED | IFA_F_TENTATIVE) == 0 }
}

/// Linux: whether the flags carry `IFA_F_DEPRECATED`.
pub fn linux_flag_deprecated(flags: u32) -> bool {
    flags & IFA_F_DEPRECATED != 0
}

// ── macOS: `netinet6/in6_var.h` ──
const IN6_IFF_ANYCAST: u32 = 0x0001;
const IN6_IFF_TENTATIVE: u32 = 0x0002;
const IN6_IFF_DUPLICATED: u32 = 0x0004;
const IN6_IFF_DETACHED: u32 = 0x0008;
const IN6_IFF_DEPRECATED: u32 = 0x0010;
const IN6_IFF_TEMPORARY: u32 = 0x0080;
const IN6_IFF_CLAT46: u32 = 0x1000;

/// macOS: the flags `SIOCGIFAFLAG_IN6` returns for an address (`ifru_flags6`).
pub fn macos_class(flags6: u32) -> AddrClass {
    AddrClass {
        temporary: flags6 & IN6_IFF_TEMPORARY != 0,
        preferred: flags6 & (IN6_IFF_ANYCAST | IN6_IFF_TENTATIVE | IN6_IFF_DUPLICATED | IN6_IFF_DETACHED | IN6_IFF_DEPRECATED | IN6_IFF_CLAT46) == 0,
    }
}

/// macOS: whether the flags carry `IN6_IFF_DEPRECATED`.
pub fn macos_flag_deprecated(flags6: u32) -> bool {
    flags6 & IN6_IFF_DEPRECATED != 0
}

// ── Windows: `nldef.h` (the values `windows-sys` gives; a Windows test checks them) ──
const IP_PREFIX_ORIGIN_ROUTER_ADVERTISEMENT: i32 = 4;
const IP_SUFFIX_ORIGIN_RANDOM: i32 = 5;
const IP_DAD_STATE_DEPRECATED: i32 = 3;
const IP_DAD_STATE_PREFERRED: i32 = 4;

/// Windows: a row of `GetUnicastIpAddressTable`.
pub fn windows_class(prefix_origin: i32, suffix_origin: i32, dad_state: i32, preferred_lifetime: u32) -> AddrClass {
    AddrClass {
        temporary: prefix_origin == IP_PREFIX_ORIGIN_ROUTER_ADVERTISEMENT && suffix_origin == IP_SUFFIX_ORIGIN_RANDOM,
        preferred: dad_state == IP_DAD_STATE_PREFERRED && preferred_lifetime != 0,
    }
}

/// Windows: the row says deprecated (DAD state `IpDadStateDeprecated`, or no preferred lifetime left).
pub fn windows_deprecated(dad_state: i32, preferred_lifetime: u32) -> bool {
    dad_state == IP_DAD_STATE_DEPRECATED || preferred_lifetime == 0
}

// ── Preferred lifetimes and the deprecation latch (router gate's finding, 21 Dec 2026) ──
//
// The gate (`PHASE345-GATE.md`, "F") saw the Mac's deprecated temporary address listed as announced in
// 6.4 % of status samples: macOS drops its `IN6_IFF_DEPRECATED` flag for about a second after each
// router advertisement (the advertisement's processing clears it, the next ND timer sets it again).
// So the flag alone is not enough. Two layers (owner, 21 Dec):
// 1. the address's preferred lifetime is read too: run out = deprecated, whatever the flag says;
// 2. a TEMPORARY address once seen deprecated stays deprecated while it is still on this device
//    ([`DeprecatedLatch`]); a stable one goes by each read (owner, 21 Dec, "Latch scope").

/// An address's preferred lifetime, as one read of the system gave it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreferredLifetime {
    /// Seconds of preferred lifetime left (`None`: infinite).
    pub left: Option<u32>,
    /// The system itself says none is left (Linux: `ifa_prefered` 0, computed by the kernel on its own
    /// monotonic clock; macOS: `ia6t_pltime` 0; Windows: `PreferredLifetime` 0). Latched.
    pub zero_by_system: bool,
    /// Its end time has passed by this device's wall clock (macOS: `ia6t_preferred`, a calendar time).
    /// Deprecated for this read only, not latched: a wall-clock jump (or a wake from sleep before the
    /// next router advertisement) could make a preferred address look run out for a moment.
    pub run_out_by_clock: bool,
}

/// No preferred lifetime left: `0xffffffff` is infinite (Linux `INFINITY_LIFE_TIME`, macOS
/// `ND6_INFINITE_LIFETIME`, Windows `INFINITE`).
const INFINITE_LIFETIME: u32 = u32::MAX;

/// Linux: `ifa_cacheinfo.ifa_prefered` from an `RTM_NEWADDR` message (seconds left; the kernel
/// clamps it at 0).
pub fn linux_lifetime(prefered: u32) -> PreferredLifetime {
    PreferredLifetime { left: (prefered != INFINITE_LIFETIME).then_some(prefered), zero_by_system: prefered == 0, run_out_by_clock: false }
}

/// macOS: `SIOCGIFALIFETIME_IN6`'s `in6_addrlifetime` (`<netinet6/in6_var.h>`): `ia6t_preferred` is the
/// preferred lifetime's end as a calendar time (0: infinite), `ia6t_pltime` the preferred lifetime in
/// seconds (`0xffffffff`: infinite; 0 on a deprecated address). `now` = `time(NULL)`. Checked on this
/// Mac (21 Dec): `ifconfig -L` prints `pltime` = `ia6t_preferred - now`, "infty" for 0; a deprecated
/// temporary address read `ia6t_pltime` 0 and `ia6t_preferred` at or before `now` in 150 of 150 reads,
/// including the 13 that lacked the flag.
pub fn macos_lifetime(preferred: i64, pltime: u32, now: i64) -> PreferredLifetime {
    PreferredLifetime {
        left: (preferred != 0).then(|| (preferred - now).clamp(0, i64::from(u32::MAX - 1)) as u32),
        zero_by_system: pltime == 0,
        run_out_by_clock: preferred != 0 && preferred <= now,
    }
}

/// Windows: the row's `PreferredLifetime` (seconds; `0xffffffff` infinite).
pub fn windows_lifetime(preferred_lifetime: u32) -> PreferredLifetime {
    PreferredLifetime {
        left: (preferred_lifetime != INFINITE_LIFETIME).then_some(preferred_lifetime),
        zero_by_system: preferred_lifetime == 0,
        run_out_by_clock: false,
    }
}

/// One IPv6 address of this device as one read of the system reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SystemAddr {
    pub ip: Ipv6Addr,
    /// Its class from the flags (Windows: the origins); `None`: listed, but its flags could not be read.
    pub class: Option<AddrClass>,
    /// The system's deprecated flag (Windows: the DAD state, or no preferred lifetime left).
    pub flag_deprecated: bool,
    /// Its preferred lifetime (`None`: could not be read).
    pub lifetime: Option<PreferredLifetime>,
}

impl SystemAddr {
    /// Deprecated by the system's own word in this read: the flag, or a preferred lifetime the
    /// system says is 0.
    pub fn system_deprecated(&self) -> bool {
        self.flag_deprecated || self.lifetime.is_some_and(|l| l.zero_by_system)
    }

    /// Enters the latch: a TEMPORARY address the system calls deprecated (owner, 21 Dec, "Latch
    /// scope"; a deprecated temporary address is replaced, never renewed). A stable address is never
    /// latched: its current reading alone decides, so a router that briefly deprecates and then renews
    /// it can't leave a command-line node without IPv6. Clock-derived expiry never latches.
    pub fn latches(&self) -> bool {
        self.class.is_some_and(|c| c.temporary) && self.system_deprecated()
    }

    /// Deprecated in this read (the system's word, or its preferred lifetime's end has passed by the
    /// clock).
    pub fn deprecated_now(&self) -> bool {
        self.system_deprecated() || self.lifetime.is_some_and(|l| l.run_out_by_clock)
    }
}

/// The latch holds at most this many addresses (a safety net: entries leave as soon as their address
/// leaves the device, so a real device holds a handful).
pub const LATCH_CAP: usize = 64;

/// The TEMPORARY addresses seen deprecated, kept deprecated while they are still on this device, even
/// when a later read lacks the flag ([`SystemAddr::latches`]; stable addresses go by each read alone).
/// Applies under both rules: a deprecated address is never announced.
/// - An entry leaves as soon as its address is no longer listed (pruned on every complete read).
/// - A network change does not clear it: the addresses still present are checked again
///   ([`DeprecatedLatch::network_changed`]), so a still-present deprecated address is not
///   re-admitted on its next flag-less read.
/// - At most [`LATCH_CAP`] entries: beyond it the oldest absent entry goes first, then the oldest.
#[derive(Debug, Default)]
pub struct DeprecatedLatch {
    /// (address, order of entry).
    seen: Vec<(Ipv6Addr, u64)>,
    next: u64,
}

impl DeprecatedLatch {
    /// Whether `ip` is latched.
    pub fn holds(&self, ip: &Ipv6Addr) -> bool {
        self.seen.iter().any(|(a, _)| a == ip)
    }

    /// The number of addresses latched.
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    /// Whether nothing is latched.
    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }

    fn latch(&mut self, ip: Ipv6Addr, present: &[SystemAddr]) {
        if self.holds(&ip) {
            return;
        }
        while self.seen.len() >= LATCH_CAP {
            let absent = self.seen.iter().enumerate().filter(|(_, (a, _))| !present.iter().any(|p| p.ip == *a)).min_by_key(|(_, (_, n))| *n).map(|(i, _)| i);
            let oldest = self.seen.iter().enumerate().min_by_key(|(_, (_, n))| *n).map(|(i, _)| i);
            match absent.or(oldest) {
                Some(i) => {
                    self.seen.remove(i);
                }
                None => break,
            }
        }
        self.seen.push((ip, self.next));
        self.next += 1;
    }

    /// One complete read of the system: latch what it calls deprecated, drop what is no longer on the
    /// device, and give the classes the rule uses (a latched or now-deprecated address is not
    /// preferred; an address listed without a class is kept only if deprecated, as not preferred).
    pub fn apply(&mut self, read: &[SystemAddr]) -> Vec<(Ipv6Addr, AddrClass)> {
        for a in read {
            if a.latches() && !self.holds(&a.ip) {
                tracing::debug!(addr = %mask_v6(&a.ip), "IPv6: an address seen deprecated is held back while it remains on this device");
                self.latch(a.ip, read);
            }
        }
        self.seen.retain(|(ip, _)| read.iter().any(|a| a.ip == *ip));
        read.iter()
            .filter_map(|a| {
                let deprecated = self.holds(&a.ip) || a.deprecated_now();
                match a.class {
                    Some(c) => Some((a.ip, AddrClass { temporary: c.temporary, preferred: c.preferred && !deprecated })),
                    None if deprecated => Some((a.ip, AddrClass { temporary: false, preferred: false })),
                    None => None,
                }
            })
            .collect()
    }

    /// A local network change: the latch is kept; the addresses still present are checked again
    /// (those gone leave, those deprecated stay or enter). Never cleared: clearing would re-admit a
    /// still-present deprecated address on its next flag-less read.
    pub fn network_changed(&mut self, read: &[SystemAddr]) -> Vec<(Ipv6Addr, AddrClass)> {
        self.apply(read)
    }
}

/// An address for logs: its first two groups only.
fn mask_v6(ip: &Ipv6Addr) -> String {
    let s = ip.segments();
    format!("{:x}:{:x}:…", s[0], s[1])
}

/// `/proc/net/if_inet6`: `<32 hex digits> <ifindex> <prefix length> <scope> <flags> <name>`, all hex.
pub fn parse_proc_if_inet6(text: &str) -> Vec<(Ipv6Addr, u32)> {
    text.lines()
        .filter_map(|l| {
            let mut f = l.split_whitespace();
            let hex = f.next().filter(|h| h.len() == 32)?;
            let flags = u32::from_str_radix(f.nth(3)?, 16).ok()?;
            let bits = u128::from_str_radix(hex, 16).ok()?;
            Some((Ipv6Addr::from(bits), flags))
        })
        .collect()
}

// ── Linux netlink (`RTM_GETADDR` dump): the preferred lifetimes `/proc/net/if_inet6` does not give ──
const NLMSG_HDRLEN: usize = 16;
const NLMSG_ERROR: u16 = 2;
const NLMSG_DONE: u16 = 3;
const RTM_NEWADDR: u16 = 20;
const IFA_ADDRESS: u16 = 1;
const IFA_LOCAL: u16 = 2;
const IFA_CACHEINFO: u16 = 6;
const AF_INET6_LINUX: u8 = 10;

fn nl_align(n: usize) -> usize {
    (n + 3) & !3
}

/// Linux: the IPv6 addresses and `ifa_prefered` (`IFA_CACHEINFO`) of the `RTM_NEWADDR` messages in one
/// netlink receive buffer, appended to `out`. `Ok(true)` at the dump's end (`NLMSG_DONE`).
pub fn parse_netlink_addrs(buf: &[u8], out: &mut Vec<(Ipv6Addr, u32)>) -> Result<bool, String> {
    let u16_at = |b: &[u8], i: usize| u16::from_ne_bytes([b[i], b[i + 1]]);
    let u32_at = |b: &[u8], i: usize| u32::from_ne_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let mut off = 0;
    while off + NLMSG_HDRLEN <= buf.len() {
        let len = u32_at(buf, off) as usize;
        if len < NLMSG_HDRLEN || off + len > buf.len() {
            return Err(format!("netlink: a message of {len} bytes at {off} of {}", buf.len()));
        }
        let body = &buf[off + NLMSG_HDRLEN..off + len];
        match u16_at(buf, off + 4) {
            NLMSG_DONE => return Ok(true),
            NLMSG_ERROR => {
                let errno = if body.len() >= 4 { i32::from_ne_bytes([body[0], body[1], body[2], body[3]]) } else { -1 };
                if errno != 0 {
                    return Err(format!("netlink: error {}", -errno));
                }
            }
            // `struct ifaddrmsg` (8 bytes: family, prefix length, flags, scope, index), then attributes.
            RTM_NEWADDR if body.len() >= 8 && body[0] == AF_INET6_LINUX => {
                let (mut addr, mut local, mut prefered) = (None, None, None);
                let mut a = 8;
                while a + 4 <= body.len() {
                    let alen = u16_at(body, a) as usize;
                    if alen < 4 || a + alen > body.len() {
                        break;
                    }
                    let data = &body[a + 4..a + alen];
                    match u16_at(body, a + 2) {
                        IFA_ADDRESS if data.len() >= 16 => addr = Some(Ipv6Addr::from(<[u8; 16]>::try_from(&data[..16]).unwrap())),
                        IFA_LOCAL if data.len() >= 16 => local = Some(Ipv6Addr::from(<[u8; 16]>::try_from(&data[..16]).unwrap())),
                        // `struct ifa_cacheinfo`: ifa_prefered, ifa_valid, cstamp, tstamp (u32 each).
                        IFA_CACHEINFO if data.len() >= 4 => prefered = Some(u32_at(data, 0)),
                        _ => {}
                    }
                    a += nl_align(alen);
                }
                // IFA_LOCAL is this device's end of a point-to-point link; otherwise IFA_ADDRESS.
                if let (Some(ip), Some(p)) = (local.or(addr), prefered) {
                    out.push((ip, p));
                }
            }
            _ => {}
        }
        off += nl_align(len);
    }
    Ok(false)
}

/// Linux: every IPv6 address's `ifa_prefered`, from one `RTM_GETADDR` dump.
#[cfg(target_os = "linux")]
fn linux_lifetimes() -> Result<Vec<(Ipv6Addr, u32)>, String> {
    struct Fd(libc::c_int);
    impl Drop for Fd {
        fn drop(&mut self) {
            // SAFETY: the descriptor is this guard's own and closed once.
            unsafe { libc::close(self.0) };
        }
    }
    // SAFETY: plain socket calls on a descriptor this function owns; the buffers outlive the calls.
    unsafe {
        let fd = libc::socket(libc::AF_NETLINK, libc::SOCK_RAW | libc::SOCK_CLOEXEC, 0 /* NETLINK_ROUTE */);
        if fd < 0 {
            return Err(format!("netlink socket: {}", std::io::Error::last_os_error()));
        }
        let fd = Fd(fd);
        // nlmsghdr (len, type RTM_GETADDR, flags NLM_F_REQUEST | NLM_F_DUMP, seq, pid) + ifaddrmsg (AF_INET6).
        let mut req = [0u8; NLMSG_HDRLEN + 8];
        req[0..4].copy_from_slice(&((NLMSG_HDRLEN + 8) as u32).to_ne_bytes());
        req[4..6].copy_from_slice(&22u16.to_ne_bytes());
        req[6..8].copy_from_slice(&(0x0001u16 | 0x0300).to_ne_bytes());
        req[8..12].copy_from_slice(&1u32.to_ne_bytes());
        req[NLMSG_HDRLEN] = AF_INET6_LINUX;
        let mut to: libc::sockaddr_nl = std::mem::zeroed();
        to.nl_family = libc::AF_NETLINK as libc::sa_family_t;
        let sent = libc::sendto(
            fd.0,
            req.as_ptr() as *const libc::c_void,
            req.len(),
            0,
            &to as *const libc::sockaddr_nl as *const libc::sockaddr,
            std::mem::size_of::<libc::sockaddr_nl>() as libc::socklen_t,
        );
        if sent < 0 {
            return Err(format!("netlink send: {}", std::io::Error::last_os_error()));
        }
        let mut buf = vec![0u8; 64 * 1024];
        let mut out = Vec::new();
        for _ in 0..10_000 {
            let n = libc::recv(fd.0, buf.as_mut_ptr() as *mut libc::c_void, buf.len(), 0);
            if n < 0 {
                let e = std::io::Error::last_os_error();
                if e.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("netlink receive: {e}"));
            }
            if n == 0 || parse_netlink_addrs(&buf[..n as usize], &mut out)? {
                return Ok(out);
            }
        }
        Err("netlink: the dump did not end".into())
    }
}

/// This device's IPv6 addresses, as the system reports them now.
#[cfg(target_os = "linux")]
fn read_system() -> Result<Vec<SystemAddr>, String> {
    let flags = match std::fs::read_to_string("/proc/net/if_inet6") {
        Ok(t) => parse_proc_if_inet6(&t),
        // No IPv6 in this kernel (or turned off at boot): no address at all.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("/proc/net/if_inet6: {e}")),
    };
    // The lifetimes add to the flags; without them the flags alone decide, as before.
    let lifetimes = linux_lifetimes().unwrap_or_else(|e| {
        tracing::debug!(error = %e, "IPv6: the addresses' preferred lifetimes could not be read; their flags alone decide");
        Vec::new()
    });
    Ok(flags
        .into_iter()
        .map(|(ip, f)| SystemAddr {
            ip,
            class: Some(linux_class(f)),
            flag_deprecated: linux_flag_deprecated(f),
            lifetime: lifetimes.iter().find(|(a, _)| *a == ip).map(|(_, p)| linux_lifetime(*p)),
        })
        .collect())
}

/// `_IOWR('i', n, struct in6_ifreq)`.
#[cfg(target_os = "macos")]
const fn in6_ifreq_iowr(n: libc::c_ulong) -> libc::c_ulong {
    0xC000_0000 | (((std::mem::size_of::<libc::in6_ifreq>() as libc::c_ulong) & 0x1fff) << 16) | ((b'i' as libc::c_ulong) << 8) | n
}

/// `SIOCGIFAFLAG_IN6` = `_IOWR('i', 73, struct in6_ifreq)`.
#[cfg(target_os = "macos")]
const SIOCGIFAFLAG_IN6: libc::c_ulong = in6_ifreq_iowr(73);

/// `SIOCGIFALIFETIME_IN6` = `_IOWR('i', 81, struct in6_ifreq)` (`<netinet6/in6_var.h>`).
#[cfg(target_os = "macos")]
const SIOCGIFALIFETIME_IN6: libc::c_ulong = in6_ifreq_iowr(81);

#[cfg(target_os = "macos")]
fn read_system() -> Result<Vec<SystemAddr>, String> {
    let mut out = Vec::new();
    // SAFETY: getifaddrs' list is walked while held and freed once; each request is a zeroed
    // `in6_ifreq` with the interface's name (NUL-terminated, shorter than IFNAMSIZ) and the address.
    unsafe {
        let mut list: *mut libc::ifaddrs = std::ptr::null_mut();
        if libc::getifaddrs(&mut list) != 0 {
            return Err(format!("getifaddrs: {}", std::io::Error::last_os_error()));
        }
        let fd = libc::socket(libc::AF_INET6, libc::SOCK_DGRAM, 0);
        if fd < 0 {
            let e = std::io::Error::last_os_error();
            libc::freeifaddrs(list);
            return Err(format!("socket: {e}"));
        }
        let now = libc::time(std::ptr::null_mut()) as i64;
        let mut p = list;
        while !p.is_null() {
            let ifa = &*p;
            p = ifa.ifa_next;
            if ifa.ifa_addr.is_null() || i32::from((*ifa.ifa_addr).sa_family) != libc::AF_INET6 || ifa.ifa_name.is_null() {
                continue;
            }
            let sin6 = *(ifa.ifa_addr as *const libc::sockaddr_in6);
            let request = || {
                let mut req: libc::in6_ifreq = std::mem::zeroed();
                let name = std::ffi::CStr::from_ptr(ifa.ifa_name).to_bytes();
                for (d, s) in req.ifr_name.iter_mut().zip(name.iter().take(libc::IFNAMSIZ - 1)) {
                    *d = *s as libc::c_char;
                }
                req.ifr_ifru.ifru_addr = sin6;
                req
            };
            let mut req = request();
            // The flags; failing means the address went meanwhile, or the flags can't be read: it is
            // still listed (so a latched entry for it stays), without a class.
            let flags6 = (libc::ioctl(fd, SIOCGIFAFLAG_IN6, &mut req) == 0).then(|| req.ifr_ifru.ifru_flags6 as u32);
            let mut req = request();
            let lifetime = (libc::ioctl(fd, SIOCGIFALIFETIME_IN6, &mut req) == 0).then(|| {
                let lt = req.ifr_ifru.ifru_lifetime;
                macos_lifetime(lt.ia6t_preferred as i64, lt.ia6t_pltime, now)
            });
            out.push(SystemAddr {
                ip: Ipv6Addr::from(sin6.sin6_addr.s6_addr),
                class: flags6.map(macos_class),
                flag_deprecated: flags6.is_some_and(macos_flag_deprecated),
                lifetime,
            });
        }
        libc::close(fd);
        libc::freeifaddrs(list);
    }
    Ok(out)
}

#[cfg(windows)]
fn read_system() -> Result<Vec<SystemAddr>, String> {
    use windows_sys::Win32::NetworkManagement::IpHelper::{FreeMibTable, GetUnicastIpAddressTable, MIB_UNICASTIPADDRESS_TABLE};
    use windows_sys::Win32::Networking::WinSock::AF_INET6;
    let mut table: *mut MIB_UNICASTIPADDRESS_TABLE = std::ptr::null_mut();
    // SAFETY: on success the table holds `NumEntries` rows and is freed once with FreeMibTable.
    unsafe {
        let rc = GetUnicastIpAddressTable(AF_INET6, &mut table);
        if rc != 0 || table.is_null() {
            return Err(format!("GetUnicastIpAddressTable: error {rc}"));
        }
        let rows = std::slice::from_raw_parts((*table).Table.as_ptr(), (*table).NumEntries as usize);
        let out = rows
            .iter()
            .map(|r| SystemAddr {
                ip: Ipv6Addr::from(r.Address.Ipv6.sin6_addr.u.Byte),
                class: Some(windows_class(r.PrefixOrigin, r.SuffixOrigin, r.DadState, r.PreferredLifetime)),
                flag_deprecated: windows_deprecated(r.DadState, r.PreferredLifetime),
                lifetime: Some(windows_lifetime(r.PreferredLifetime)),
            })
            .collect();
        FreeMibTable(table as *const core::ffi::c_void);
        Ok(out)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn read_system() -> Result<Vec<SystemAddr>, String> {
    Err("this system's IPv6 address classes are not read".into())
}

/// The system is asked again at most this often (the rule is read for every offer and status).
const SNAPSHOT_TTL: Duration = Duration::from_secs(2);

type Snapshot = Result<Vec<(Ipv6Addr, AddrClass)>, String>;

/// The last read (after the latch) and the latch, under one lock.
struct Reads {
    last: Option<(Instant, Snapshot)>,
    latch: DeprecatedLatch,
}

static SNAPSHOT: std::sync::Mutex<Reads> = std::sync::Mutex::new(Reads { last: None, latch: DeprecatedLatch { seen: Vec::new(), next: 0 } });

/// Read the system now and pass the read through the latch (a failed read leaves the latch as it is).
fn read_now(r: &mut Reads, network_change: bool) -> Snapshot {
    let s = match read_system() {
        Ok(read) if network_change => Ok(r.latch.network_changed(&read)),
        Ok(read) => Ok(r.latch.apply(&read)),
        Err(e) => {
            tracing::debug!(error = %e, "IPv6: this system's address classes could not be read; no IPv6 address is announced");
            Err(e)
        }
    };
    r.last = Some((Instant::now(), s.clone()));
    s
}

fn snapshot() -> Snapshot {
    let mut g = SNAPSHOT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, s)) = g.last.as_ref() {
        if at.elapsed() < SNAPSHOT_TTL {
            return s.clone();
        }
    }
    read_now(&mut g, false)
}

/// A local network change (the event loop's rebuild): the addresses are read again at once. The
/// latch is NOT cleared: addresses gone leave it, those still present and deprecated stay held back.
pub fn network_changed() {
    let mut g = SNAPSHOT.lock().unwrap_or_else(|e| e.into_inner());
    let _ = read_now(&mut g, true);
}

/// The class the system gives `ip` now (`None`: not an address of this device, or unreadable).
pub fn class_of(ip: &Ipv6Addr) -> Option<AddrClass> {
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(c) = test_class(ip) {
        return Some(c);
    }
    snapshot().ok()?.into_iter().find(|(a, _)| a == ip).map(|(_, c)| c)
}

/// Whether the IPv6 address `ip` of this device may be announced under [`rule`]. With `--punch-ipv6
/// off` (or the kill switch) every address may, as before.
pub fn announceable(ip: &Ipv6Addr) -> bool {
    if !switched_on() {
        return true;
    }
    // A test mark stands for a global address of this device (`::1` in the loopback tests).
    #[cfg(any(test, feature = "test-hooks"))]
    if let Some(c) = test_class(ip) {
        return announceable_by(rule(), true, Some(c));
    }
    announceable_by(rule(), !crate::event_loop::is_non_global_ip((*ip).into()), class_of(ip))
}

/// Whether work item F is on for this process (`--punch-ipv6`, not overridden by the kill switch).
pub fn switched_on() -> bool {
    crate::punch::PunchSwitches::from_config(&crate::punch::config()).ipv6
}

/// Whether `addr` may be announced: an address of this device that is not IPv6 always may; a relay
/// circuit names the relay's address, not this device's, and always may.
pub fn addr_announceable(addr: &Multiaddr) -> bool {
    if addr.iter().any(|p| matches!(p, Protocol::P2pCircuit)) {
        return true;
    }
    match addr.iter().next() {
        Some(Protocol::Ip6(ip)) => announceable(&ip),
        _ => true,
    }
}

#[cfg(any(test, feature = "test-hooks"))]
static TEST_CLASSES: std::sync::Mutex<Vec<(Ipv6Addr, AddrClass)>> = std::sync::Mutex::new(Vec::new());

/// Tests (feature `test-hooks` only, never in a release build): addresses an agent built with it
/// treats as preferred temporary addresses of this device, comma-separated (the loopback rig's
/// `V6-punch` on `::1`; the router rig's K6 namespace, whose address the cloud network fixes).
#[cfg(feature = "test-hooks")]
pub const TEST_TEMPORARY_ENV: &str = "OPENHYDRA_TEST_TEMPORARY_V6";

/// The class a test gave `ip` (marks, then in a test-hooks build the environment variable).
#[cfg(any(test, feature = "test-hooks"))]
fn test_class(ip: &Ipv6Addr) -> Option<AddrClass> {
    if let Some((_, c)) = TEST_CLASSES.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(a, _)| a == ip) {
        return Some(*c);
    }
    #[cfg(feature = "test-hooks")]
    {
        static FROM_ENV: std::sync::OnceLock<Vec<Ipv6Addr>> = std::sync::OnceLock::new();
        let env = FROM_ENV.get_or_init(|| {
            std::env::var(TEST_TEMPORARY_ENV).unwrap_or_default().split(',').filter_map(|a| a.trim().parse().ok()).collect()
        });
        if env.contains(ip) {
            return Some(AddrClass { temporary: true, preferred: true });
        }
    }
    None
}

/// Tests (feature `test-hooks`): treat `ip` as a global address of this device with class `class`
/// (`None`: whatever the system says). Process-wide.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn mark_class_for_tests(ip: Ipv6Addr, class: Option<AddrClass>) {
    let mut g = TEST_CLASSES.lock().unwrap_or_else(|e| e.into_inner());
    g.retain(|(a, _)| *a != ip);
    if let Some(c) = class {
        g.push((ip, c));
    }
}

/// Tests (feature `test-hooks`): treat `ip` as a preferred temporary global address of this device
/// (`true`) or as whatever the system says (`false`). Process-wide.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn mark_temporary_for_tests(ip: Ipv6Addr, temporary: bool) {
    mark_class_for_tests(ip, temporary.then_some(AddrClass { temporary: true, preferred: true }));
}

// ── Address churn (P2 F.2.2) ──

fn v6_global(addr: &Multiaddr) -> Option<Ipv6Addr> {
    if addr.iter().any(|p| matches!(p, Protocol::P2pCircuit)) {
        return None;
    }
    match addr.iter().next() {
        Some(Protocol::Ip6(ip)) if !crate::event_loop::is_non_global_ip(ip.into()) => Some(ip),
        _ => None,
    }
}

fn another_in_same_64<'a>(ip: Ipv6Addr, others: impl Iterator<Item = &'a Multiaddr>) -> bool {
    let net = |a: Ipv6Addr| [a.segments()[0], a.segments()[1], a.segments()[2], a.segments()[3]];
    others.filter_map(v6_global).any(|o| o != ip && net(o) == net(ip))
}

/// A new listen address that is a global IPv6 address inside a /64 this node already listens in (a
/// temporary address the system added, daily on macOS and Linux): not a network change, so no
/// rebootstrap. Always `false` with the switch off (as before: every new address is one).
pub fn rotation_added<'a>(addr: &Multiaddr, listeners: impl Iterator<Item = &'a Multiaddr>) -> bool {
    switched_on() && v6_global(addr).is_some_and(|ip| another_in_same_64(ip, listeners))
}

/// An expired listen address that is a global IPv6 address while another of the same /64 remains:
/// the system dropped an old temporary address, not a network. `false` with the switch off.
pub fn rotation_gone<'a>(addr: &Multiaddr, remaining: impl Iterator<Item = &'a Multiaddr>) -> bool {
    rotation_added(addr, remaining)
}

/// Whether `addr` is a new global IPv6 QUIC listen address that may be announced (P1, the IPv6 QUIC
/// dial to a relay, is made again for it after a rotation).
pub fn announceable_v6_quic(addr: &Multiaddr) -> bool {
    v6_global(addr).is_some_and(|ip| announceable(&ip)) && addr.iter().any(|p| matches!(p, Protocol::QuicV1))
}

// ── Status (`network.punch.ipv6`) ──

/// The `punch.ipv6` status block: what this device announces over IPv6 and why.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ipv6Status {
    /// The rule: `temporary_only` (the desktop app, `--ipv6-temporary-only`) or `global` ([`Ipv6Rule`]).
    #[serde(default)]
    pub rule: String,
    /// `announcing` (an address is announced), `no_temporary_address` (temporary only: this device
    /// listens on IPv6 but has no preferred temporary global address, so none is announced),
    /// `no_global_address` (global: no preferred global address), `not_listening` (no IPv6 listen
    /// address, loopback aside), `unreadable` (temporary only: the system's address classes could not
    /// be read, so none is announced).
    pub state: String,
    /// The global IPv6 addresses of this device announced now.
    pub announced: Vec<String>,
    /// Global IPv6 listen addresses held back (stable, deprecated, …).
    pub withheld: usize,
}

/// The block for a node listening on `listeners` (`None` with the switch off).
pub fn status<'a>(listeners: impl Iterator<Item = &'a Multiaddr>) -> Option<Ipv6Status> {
    if !switched_on() {
        return None;
    }
    let mut listening = false;
    let mut global: Vec<Ipv6Addr> = Vec::new();
    for a in listeners {
        if a.iter().any(|p| matches!(p, Protocol::P2pCircuit)) {
            continue;
        }
        if let Some(Protocol::Ip6(ip)) = a.iter().next() {
            listening |= !ip.is_loopback();
            if v6_global(a).is_some() && !global.contains(&ip) {
                global.push(ip);
            }
        }
    }
    let (announced, withheld): (Vec<Ipv6Addr>, Vec<Ipv6Addr>) = global.into_iter().partition(announceable);
    let rule = rule();
    let state = if !listening {
        "not_listening"
    } else if !announced.is_empty() {
        "announcing"
    } else if rule == Ipv6Rule::Global {
        "no_global_address"
    } else if snapshot().is_err() {
        "unreadable"
    } else {
        "no_temporary_address"
    };
    Some(Ipv6Status { rule: rule.as_str().into(), state: state.into(), announced: announced.iter().map(|a| a.to_string()).collect(), withheld: withheld.len() })
}

// ── The announcing filter around identify, mDNS and DCUtR ──

/// How often the addresses already passed on or held back are judged again (a temporary address
/// becomes deprecated while it is still a listen address; a held-back one may become announceable).
const RECHECK: Duration = Duration::from_secs(30);
static RECHECK_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn recheck_period() -> Duration {
    match RECHECK_MS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => RECHECK,
        ms => Duration::from_millis(ms),
    }
}

/// Tests (feature `test-hooks`): the re-judging period of every [`V6Announce`] made from now on.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn set_recheck_for_tests(every: Duration) {
    RECHECK_MS.store(every.as_millis().max(1) as u64, std::sync::atomic::Ordering::Relaxed);
}

/// A behaviour as it was, except that it learns of this device's IPv6 listen and external addresses
/// only while [`addr_announceable`] lets them through ([`rule`]): identify then sends peers (and
/// bootstraps) only announceable IPv6 addresses, mDNS announces only those on the local network, and
/// DCUtR's own list (used when the address book is off) holds only those. With the switch off it passes every
/// event on unchanged. Dereferences to the behaviour inside.
pub struct V6Announce<B> {
    inner: B,
    on: bool,
    /// Listen addresses seen, and whether the behaviour inside was told of each.
    listen: Vec<(ListenerId, Multiaddr, bool)>,
    /// Confirmed external addresses seen, and whether it was told of each.
    external: Vec<(Multiaddr, bool)>,
    recheck: Option<tokio::time::Interval>,
}

impl<B> V6Announce<B> {
    /// `inner` behind the filter, on as `--punch-ipv6` says now.
    pub fn new(inner: B) -> Self {
        Self::with_switch(inner, switched_on())
    }

    /// `inner` behind the filter, on or off.
    pub fn with_switch(inner: B, on: bool) -> Self {
        V6Announce { inner, on, listen: Vec::new(), external: Vec::new(), recheck: None }
    }

    /// Whether the filter acts.
    pub fn is_on(&self) -> bool {
        self.on
    }
}

impl<B> std::ops::Deref for V6Announce<B> {
    type Target = B;
    fn deref(&self) -> &B {
        &self.inner
    }
}

impl<B> std::ops::DerefMut for V6Announce<B> {
    fn deref_mut(&mut self) -> &mut B {
        &mut self.inner
    }
}

impl<B: NetworkBehaviour> V6Announce<B> {
    /// Judge every address seen again; tell the behaviour inside of the changes.
    fn recheck_now(&mut self) {
        for i in 0..self.listen.len() {
            let (id, addr, told) = self.listen[i].clone();
            let ok = addr_announceable(&addr);
            if ok != told {
                self.listen[i].2 = ok;
                if ok {
                    self.inner.on_swarm_event(FromSwarm::NewListenAddr(NewListenAddr { listener_id: id, addr: &addr }));
                } else {
                    self.inner.on_swarm_event(FromSwarm::ExpiredListenAddr(ExpiredListenAddr { listener_id: id, addr: &addr }));
                }
            }
        }
        for i in 0..self.external.len() {
            let (addr, told) = self.external[i].clone();
            let ok = addr_announceable(&addr);
            if ok != told {
                self.external[i].1 = ok;
                if ok {
                    self.inner.on_swarm_event(FromSwarm::ExternalAddrConfirmed(ExternalAddrConfirmed { addr: &addr }));
                } else {
                    self.inner.on_swarm_event(FromSwarm::ExternalAddrExpired(ExternalAddrExpired { addr: &addr }));
                }
            }
        }
    }
}

impl<B: NetworkBehaviour> NetworkBehaviour for V6Announce<B> {
    type ConnectionHandler = B::ConnectionHandler;
    type ToSwarm = B::ToSwarm;

    fn handle_pending_inbound_connection(&mut self, connection_id: ConnectionId, local_addr: &Multiaddr, remote_addr: &Multiaddr) -> Result<(), ConnectionDenied> {
        self.inner.handle_pending_inbound_connection(connection_id, local_addr, remote_addr)
    }

    fn handle_established_inbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        local_addr: &Multiaddr,
        remote_addr: &Multiaddr,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        self.inner.handle_established_inbound_connection(connection_id, peer, local_addr, remote_addr)
    }

    fn handle_pending_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        maybe_peer: Option<PeerId>,
        addresses: &[Multiaddr],
        effective_role: Endpoint,
    ) -> Result<Vec<Multiaddr>, ConnectionDenied> {
        self.inner.handle_pending_outbound_connection(connection_id, maybe_peer, addresses, effective_role)
    }

    fn handle_established_outbound_connection(
        &mut self,
        connection_id: ConnectionId,
        peer: PeerId,
        addr: &Multiaddr,
        role_override: Endpoint,
        port_use: PortUse,
    ) -> Result<THandler<Self>, ConnectionDenied> {
        self.inner.handle_established_outbound_connection(connection_id, peer, addr, role_override, port_use)
    }

    fn on_swarm_event(&mut self, event: FromSwarm) {
        if !self.on {
            return self.inner.on_swarm_event(event);
        }
        match event {
            FromSwarm::NewListenAddr(e) => {
                let ok = addr_announceable(e.addr);
                self.listen.retain(|(id, a, _)| !(*id == e.listener_id && a == e.addr));
                self.listen.push((e.listener_id, e.addr.clone(), ok));
                if ok {
                    self.inner.on_swarm_event(event);
                }
            }
            FromSwarm::ExpiredListenAddr(e) => {
                let told = match self.listen.iter().position(|(id, a, _)| *id == e.listener_id && a == e.addr) {
                    Some(i) => self.listen.remove(i).2,
                    None => true,
                };
                if told {
                    self.inner.on_swarm_event(event);
                }
            }
            FromSwarm::ListenerClosed(e) => {
                self.listen.retain(|(id, _, _)| *id != e.listener_id);
                self.inner.on_swarm_event(event);
            }
            FromSwarm::NewExternalAddrCandidate(e) => {
                if addr_announceable(e.addr) {
                    self.inner.on_swarm_event(event);
                }
            }
            FromSwarm::ExternalAddrConfirmed(e) => {
                let ok = addr_announceable(e.addr);
                self.external.retain(|(a, _)| a != e.addr);
                self.external.push((e.addr.clone(), ok));
                if ok {
                    self.inner.on_swarm_event(event);
                }
            }
            FromSwarm::ExternalAddrExpired(e) => {
                let told = match self.external.iter().position(|(a, _)| a == e.addr) {
                    Some(i) => self.external.remove(i).1,
                    None => true,
                };
                if told {
                    self.inner.on_swarm_event(event);
                }
            }
            _ => self.inner.on_swarm_event(event),
        }
    }

    fn on_connection_handler_event(&mut self, peer_id: PeerId, connection_id: ConnectionId, event: THandlerOutEvent<Self>) {
        self.inner.on_connection_handler_event(peer_id, connection_id, event)
    }

    fn poll(&mut self, cx: &mut Context<'_>) -> Poll<ToSwarm<Self::ToSwarm, THandlerInEvent<Self>>> {
        if self.on {
            let every = recheck_period();
            let tick = self.recheck.get_or_insert_with(|| {
                let mut i = tokio::time::interval_at(tokio::time::Instant::now() + every, every);
                i.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                i
            });
            let mut due = false;
            while tick.poll_tick(cx).is_ready() {
                due = true;
            }
            if due {
                self.recheck_now();
            }
        }
        self.inner.poll(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libp2p::swarm::{dummy, ConnectionDenied};

    // ── the rule, on recorded flag sets ──

    #[test]
    fn linux_flags_temporary_and_preferred_only() {
        // Recorded with `cat /proc/net/if_inet6` / `ip -6 addr` (Ubuntu 24.04): a SLAAC address with
        // privacy extensions (temporary, dynamic), the stable one (`mngtmpaddr noprefixroute`, 0x00 in
        // the low byte), a deprecated temporary, a tentative temporary, a DAD-failed one, link-local
        // and a DHCPv6/static one (`permanent`, 0x80).
        assert!(linux_class(0x01).announceable(), "temporary dynamic");
        assert!(!linux_class(0x00).announceable(), "stable (mngtmpaddr shows only above the low byte)");
        assert!(!linux_class(0x21).announceable(), "temporary, deprecated");
        assert!(!linux_class(0x41).announceable(), "temporary, tentative");
        assert!(!linux_class(0x09).announceable(), "temporary, DAD failed");
        assert!(!linux_class(0x80).announceable(), "permanent (static or DHCPv6)");
        assert!(linux_class(0x05).announceable(), "temporary, optimistic DAD: preferred");
        assert_eq!(linux_class(0x21), AddrClass { temporary: true, preferred: false });
    }

    #[test]
    fn proc_if_inet6_is_parsed() {
        let text = "20010db8000100000a1b2c3d4e5f6071 02 40 00 01     eth0\n\
                    20010db80001000002163efffe00a1b2 02 40 00 00     eth0\n\
                    fe80000000000000021603fffe00a1b2 02 40 20 80     eth0\n\
                    00000000000000000000000000000001 01 80 10 80       lo\n\
                    garbage\n";
        let p = parse_proc_if_inet6(text);
        assert_eq!(p.len(), 4);
        assert_eq!(p[0], ("2001:db8:1:0:a1b:2c3d:4e5f:6071".parse().unwrap(), 0x01));
        assert_eq!(p[1].1, 0x00);
        assert_eq!(p[3], (Ipv6Addr::LOCALHOST, 0x80));
    }

    #[test]
    fn macos_flags_temporary_and_preferred_only() {
        // Recorded on macOS 26 (this project's Mac, 20 Dec 2026, `SIOCGIFAFLAG_IN6` per address):
        // en0's stable address `autoconf secured` 0x440, its temporary one `autoconf temporary` 0xc0,
        // link-local `secured` 0x400, lo0 0x0.
        assert!(macos_class(0x0c0).announceable(), "autoconf temporary");
        assert!(!macos_class(0x440).announceable(), "autoconf secured (stable, RFC 7217)");
        assert!(!macos_class(0x400).announceable(), "link-local");
        assert!(!macos_class(0x000).announceable(), "loopback / manual");
        assert!(!macos_class(0x0d0).announceable(), "temporary, deprecated");
        assert!(!macos_class(0x0c2).announceable(), "temporary, tentative");
        assert!(!macos_class(0x0c4).announceable(), "temporary, duplicated");
        assert!(!macos_class(0x0c8).announceable(), "temporary, detached");
        assert!(!macos_class(0x10c0).announceable(), "a CLAT46 address");
        assert!(macos_class(0x2c0).announceable(), "temporary, optimistic: preferred");
    }

    #[test]
    fn windows_origins_temporary_and_preferred_only() {
        // Values of NL_PREFIX_ORIGIN / NL_SUFFIX_ORIGIN / NL_DAD_STATE (nldef.h).
        let (ra, dhcp, manual, well_known) = (4, 3, 1, 2);
        let (random, link_layer, dhcp_s, manual_s) = (5, 4, 3, 1);
        let preferred = 4;
        assert!(windows_class(ra, random, preferred, 86_400).announceable(), "Temporary IPv6 Address");
        assert!(!windows_class(ra, link_layer, preferred, 86_400).announceable(), "the public (stable) address");
        assert!(!windows_class(dhcp, dhcp_s, preferred, 86_400).announceable(), "DHCPv6 (as on AWS)");
        assert!(!windows_class(manual, manual_s, preferred, u32::MAX).announceable(), "manual");
        assert!(!windows_class(well_known, link_layer, preferred, u32::MAX).announceable(), "link-local");
        assert!(!windows_class(ra, random, 3, 0).announceable(), "temporary, deprecated");
        assert!(!windows_class(ra, random, preferred, 0).announceable(), "temporary, preferred lifetime over");
        assert!(!windows_class(ra, random, 1, 86_400).announceable(), "temporary, tentative");
        assert!(!windows_class(ra, random, 2, 86_400).announceable(), "temporary, duplicate");
    }

    #[test]
    fn windows_10_home_network_recorded() {
        // Recorded on the owner's Windows 10 Pro 22H2 PC (build 19045) on a home Wi-Fi network with
        // IPv6, 22 Dec 2026 (release-gate WINDOWS-IPV6-CHECK). The real /64 is replaced by the
        // documentation prefix; the tails are the check's :A/:B labels. The provider's router
        // advertisements give lifetimes of about 5 minutes (294 s left at the read).
        // Get-NetIPAddress / netsh "Addr Type":
        //   2001:db8:1:2::a  RouterAdvertisement Link   Preferred 294 s  "Public"
        //   2001:db8:1:2::b  RouterAdvertisement Random Preferred 294 s  "Temporary"
        //   2001:0:…         RouterAdvertisement Link   Preferred infinite (Teredo) "Public"
        let (ra, link_layer, random, preferred) = (4, 4, 5, 4);
        assert!(!windows_class(ra, link_layer, preferred, 294).announceable(), "the stable (Public) address");
        assert!(windows_class(ra, random, preferred, 294).announceable(), "the Temporary address");
        assert!(!windows_deprecated(preferred, 294), "a temporary address with 294 s left is not deprecated");
        assert_eq!(windows_lifetime(294).left, Some(294));
        // Teredo: classed like a stable address, and never global anyway.
        assert!(!windows_class(ra, link_layer, preferred, u32::MAX).announceable(), "Teredo row");
        assert!(crate::event_loop::is_non_global_ip("2001:0:14c9:d700::1".parse().unwrap()), "Teredo is not global");
        // Part 2: with privacy turned off (`store=active`) the existing temporary address stayed listed
        // with the same origins and state, so it stays announced until it goes: no fallback to the
        // stable address.
        assert!(windows_class(ra, random, preferred, 288).announceable(), "temporary address after privacy off");
    }

    #[cfg(windows)]
    #[test]
    fn windows_constants_are_the_systems() {
        use windows_sys::Win32::Networking::WinSock::{IpDadStateDeprecated, IpDadStatePreferred, IpPrefixOriginRouterAdvertisement, IpSuffixOriginRandom};
        assert_eq!((IP_PREFIX_ORIGIN_ROUTER_ADVERTISEMENT, IP_SUFFIX_ORIGIN_RANDOM, IP_DAD_STATE_PREFERRED), (IpPrefixOriginRouterAdvertisement, IpSuffixOriginRandom, IpDadStatePreferred));
        assert_eq!(IP_DAD_STATE_DEPRECATED, IpDadStateDeprecated);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_request_number_is_the_systems() {
        // `SIOCGIFAFLAG_IN6` from <netinet6/in6_var.h>, printed by a C program on this Mac.
        assert_eq!(SIOCGIFAFLAG_IN6, 0xc120_6949);
        // `SIOCGIFALIFETIME_IN6` (`_IOWR('i', 81, struct in6_ifreq)`), printed by a C program on this
        // Mac (21 Dec; MacOSX26.5 SDK: `struct in6_addrlifetime` is 24 bytes, `ia6t_preferred` at 8,
        // `ia6t_pltime` at 20, as libc's).
        assert_eq!(SIOCGIFALIFETIME_IN6, 0xc120_6951);
        assert_eq!(std::mem::size_of::<libc::in6_addrlifetime>(), 24);
        assert_eq!(std::mem::offset_of!(libc::in6_addrlifetime, ia6t_preferred), 8);
        assert_eq!(std::mem::offset_of!(libc::in6_addrlifetime, ia6t_pltime), 20);
    }

    // ── the rule against the system's own tools (a real test on each system) ──

    /// What the system's own tool says of this device's IPv6 addresses, at one moment.
    #[derive(Debug, Default)]
    struct ToolView {
        /// Temporary and still preferred (the flags, and a preferred lifetime left).
        temp: Vec<Ipv6Addr>,
        /// Every address listed.
        all: Vec<Ipv6Addr>,
        /// Shown with the `deprecated` flag.
        flag_deprecated: Vec<Ipv6Addr>,
        /// Shown with no preferred lifetime left (`pltime 0`, `preferred_lft 0sec`).
        lifetime_zero: Vec<Ipv6Addr>,
        /// Seconds of preferred lifetime left as shown (`None`: infinite); not on Windows.
        lifetimes: Vec<(Ipv6Addr, Option<u64>)>,
    }

    /// `"forever"` / `"infty"` → `None`; `"293"` / `"293sec"` → 293.
    fn tool_seconds(w: &str) -> Option<Option<u64>> {
        if w == "forever" || w == "infty" {
            return Some(None);
        }
        let digits: String = w.chars().take_while(|c| c.is_ascii_digit()).collect();
        digits.parse().ok().map(Some)
    }

    fn tool_view() -> Option<ToolView> {
        let run = |cmd: &str, args: &[&str]| std::process::Command::new(cmd).args(args).output().ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
        let mut v = ToolView::default();
        let note = |v: &mut ToolView, ip: Ipv6Addr, w: &[&str], lifetime_word: &str, temporary: bool, not_preferred: &[&str]| {
            v.all.push(ip);
            let lt = w.iter().position(|x| *x == lifetime_word).and_then(|i| w.get(i + 1)).and_then(|x| tool_seconds(x));
            if let Some(lt) = lt {
                v.lifetimes.push((ip, lt));
            }
            let zero = lt == Some(Some(0));
            if zero {
                v.lifetime_zero.push(ip);
            }
            if w.contains(&"deprecated") {
                v.flag_deprecated.push(ip);
            }
            if temporary && !zero && !not_preferred.iter().any(|f| w.contains(f)) {
                v.temp.push(ip);
            }
        };
        if cfg!(target_os = "linux") {
            // `ip -6 -o addr`: "2: eth0    inet6 2001:db8::1/64 scope global temporary dynamic \    valid_lft 86385sec preferred_lft 14385sec"
            let out = run("ip", &["-6", "-o", "addr", "show"])?;
            for l in out.lines() {
                let w: Vec<&str> = l.split_whitespace().collect();
                let Some(i) = w.iter().position(|x| *x == "inet6") else { continue };
                let Some(ip) = w.get(i + 1).and_then(|a| a.split('/').next()).and_then(|a| a.parse::<Ipv6Addr>().ok()) else { continue };
                note(&mut v, ip, &w, "preferred_lft", w.contains(&"temporary"), &["deprecated", "tentative", "dadfailed"]);
            }
        } else if cfg!(target_os = "macos") {
            // `ifconfig -L`: "inet6 2001:db8::1 prefixlen 64 autoconf temporary pltime 293 vltime 293"
            let out = run("/sbin/ifconfig", &["-L"])?;
            for l in out.lines() {
                let w: Vec<&str> = l.split_whitespace().collect();
                if w.first() != Some(&"inet6") {
                    continue;
                }
                let Some(ip) = w.get(1).and_then(|a| a.split('%').next()).and_then(|a| a.parse::<Ipv6Addr>().ok()) else { continue };
                note(&mut v, ip, &w, "pltime", w.contains(&"temporary"), &["deprecated", "tentative", "duplicated", "detached"]);
            }
        } else if cfg!(windows) {
            let out = run(
                "powershell",
                &["-NoProfile", "-Command", "Get-NetIPAddress -AddressFamily IPv6 | ForEach-Object { \"$($_.IPAddress) $($_.PrefixOrigin) $($_.SuffixOrigin) $($_.AddressState)\" }"],
            )?;
            for l in out.lines() {
                let w: Vec<&str> = l.split_whitespace().collect();
                let Some(ip) = w.first().and_then(|a| a.split('%').next()).and_then(|a| a.parse::<Ipv6Addr>().ok()) else { continue };
                v.all.push(ip);
                if w.get(3) == Some(&"Deprecated") {
                    v.flag_deprecated.push(ip);
                }
                if w.get(1) == Some(&"RouterAdvertisement") && w.get(2) == Some(&"Random") && w.get(3) == Some(&"Preferred") {
                    v.temp.push(ip);
                }
            }
        } else {
            return None;
        }
        Some(v)
    }

    /// An address for the test's output: its first two groups only (no full address in logs).
    fn masked(ip: &Ipv6Addr) -> String {
        let s = ip.segments();
        format!("{:x}:{:x}:…", s[0], s[1])
    }

    /// macOS link-local addresses carry the interface in the address getifaddrs gives (KAME): the
    /// real tests compare global and unique-local ones only.
    fn comparable(ip: &Ipv6Addr) -> bool {
        !ip.is_loopback() && (ip.segments()[0] & 0xffc0) != 0xfe80
    }

    /// Temporary and preferred in one raw read (flags and lifetime, no latch).
    fn raw_announceable(a: &SystemAddr) -> bool {
        a.class.is_some_and(AddrClass::announceable) && !a.deprecated_now()
    }

    #[test]
    fn the_system_read_agrees_with_the_systems_own_tool() {
        let Ok(read) = read_system() else {
            assert!(!cfg!(any(target_os = "linux", target_os = "macos", windows)), "the system query failed: {:?}", read_system());
            return;
        };
        let Some(tool) = tool_view() else {
            eprintln!("the system's address tool is not available here: only the query itself was checked ({} addresses)", read.len());
            return;
        };
        let ours_temp: Vec<Ipv6Addr> = read.iter().filter(|a| comparable(&a.ip) && raw_announceable(a)).map(|a| a.ip).collect();
        let ours_all: Vec<Ipv6Addr> = read.iter().filter(|a| comparable(&a.ip)).map(|a| a.ip).collect();
        let tool_temp: Vec<Ipv6Addr> = tool.temp.into_iter().filter(comparable).collect();
        let tool_all: Vec<Ipv6Addr> = tool.all.into_iter().filter(comparable).collect();
        eprintln!(
            "system read: {} global/ULA addresses, temporary and preferred: {:?}; the tool: {} and {:?}",
            ours_all.len(),
            ours_temp.iter().map(masked).collect::<Vec<_>>(),
            tool_all.len(),
            tool_temp.iter().map(masked).collect::<Vec<_>>()
        );
        for ip in &tool_all {
            assert!(ours_all.contains(ip), "the tool lists {} and the query does not", masked(ip));
        }
        for ip in &ours_temp {
            assert!(tool_temp.contains(ip), "the query calls {} temporary and the tool does not", masked(ip));
        }
        for ip in &tool_temp {
            assert!(ours_temp.contains(ip), "the tool calls {} temporary and the query does not", masked(ip));
        }
        // Announceable now = what the (latched) snapshot says under each rule, unless a test marked it.
        let snap = snapshot().expect("read above");
        for rule in [Ipv6Rule::TemporaryOnly, Ipv6Rule::Global] {
            set_rule_on_this_thread_for_tests(Some(rule));
            for (ip, c) in &snap {
                if test_class(ip).is_none() && switched_on() {
                    let global = !crate::event_loop::is_non_global_ip((*ip).into());
                    assert_eq!(announceable(ip), announceable_by(rule, global, Some(*c)), "{} {rule:?}", masked(ip));
                }
            }
        }
        set_rule_on_this_thread_for_tests(None);
    }

    #[test]
    fn the_lifetimes_agree_with_the_systems_own_tool() {
        // macOS: `SIOCGIFALIFETIME_IN6` against `ifconfig -L`'s pltime; Linux: netlink's ifa_prefered
        // against `ip -6 addr`'s preferred_lft. Windows reads the lifetime from the same row as the
        // flags (nothing separate to compare).
        if !cfg!(any(target_os = "linux", target_os = "macos")) {
            return;
        }
        let Ok(read) = read_system() else { panic!("the system query failed: {:?}", read_system()) };
        let Some(tool) = tool_view() else {
            eprintln!("the system's address tool is not available here");
            return;
        };
        let mut compared = 0;
        for a in read.iter().filter(|a| comparable(&a.ip)) {
            let lt = a.lifetime.unwrap_or_else(|| panic!("no lifetime read for {}", masked(&a.ip)));
            eprintln!(
                "{} flags-class {:?} flag-deprecated {} lifetime left {:?} system-zero {} clock-run-out {}",
                masked(&a.ip),
                a.class,
                a.flag_deprecated,
                lt.left,
                lt.zero_by_system,
                lt.run_out_by_clock
            );
            let Some((_, shown)) = tool.lifetimes.iter().find(|(ip, _)| *ip == a.ip) else { continue };
            compared += 1;
            match (lt.left, shown) {
                (None, None) => {}
                (Some(ours), Some(theirs)) => assert!(u64::from(ours).abs_diff(*theirs) <= 2, "{}: {ours} s left, the tool {theirs} s", masked(&a.ip)),
                (ours, theirs) => panic!("{}: ours {ours:?}, the tool {theirs:?} (None = infinite)", masked(&a.ip)),
            }
            // A preferred lifetime the tool shows as 0 is deprecated for the rule, whatever the flag.
            if tool.lifetime_zero.contains(&a.ip) {
                assert!(a.deprecated_now(), "{}: the tool shows no preferred lifetime left", masked(&a.ip));
            }
        }
        eprintln!("compared {compared} lifetimes with the tool");
    }

    #[test]
    fn polling_the_rule_never_announces_a_deprecated_address() {
        // The gate's finding (21 Dec): macOS drops the deprecated flag for about a second after each
        // router advertisement. Polled `OPENHYDRA_TEST_V6_POLLS` times (default 5), 0.4 s apart, through
        // a latch of this test's own: an address the system's tool or a read ever showed deprecated is
        // never announceable, in either rule, while it is still listed.
        let polls: usize = std::env::var("OPENHYDRA_TEST_V6_POLLS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        let mut latch = DeprecatedLatch::default();
        let mut ever: Vec<Ipv6Addr> = Vec::new();
        let (mut flagless_but_deprecated, mut tool_flagless, mut withheld_reads) = (0usize, 0usize, 0usize);
        for i in 0..polls {
            if i > 0 {
                std::thread::sleep(Duration::from_millis(400));
            }
            let Ok(read) = read_system() else { return assert!(!cfg!(any(target_os = "linux", target_os = "macos", windows))) };
            // Only temporary addresses are latched (owner, "Latch scope"); a stable one goes by each read.
            let temporary = |ip: &Ipv6Addr| read.iter().any(|a| a.ip == *ip && a.class.is_some_and(|c| c.temporary));
            if let Some(tool) = tool_view() {
                for ip in tool.flag_deprecated.iter().chain(tool.lifetime_zero.iter()) {
                    if comparable(ip) && temporary(ip) && !ever.contains(ip) {
                        ever.push(*ip);
                    }
                }
                tool_flagless += ever.iter().filter(|ip| tool.all.contains(ip) && !tool.flag_deprecated.contains(ip)).count();
            }
            for a in read.iter().filter(|a| comparable(&a.ip)) {
                if a.deprecated_now() && temporary(&a.ip) && !ever.contains(&a.ip) {
                    ever.push(a.ip);
                }
                // Any address deprecated in this very read is withheld, temporary or not.
                if a.deprecated_now() {
                    let c = latch_view(&mut DeprecatedLatch::default(), a);
                    for rule in [Ipv6Rule::TemporaryOnly, Ipv6Rule::Global] {
                        assert!(!announceable_by(rule, true, c), "poll {i}: {} deprecated now, announceable under {rule:?}", masked(&a.ip));
                    }
                }
                if ever.contains(&a.ip) && !a.flag_deprecated {
                    flagless_but_deprecated += 1;
                }
            }
            let classes = latch.apply(&read);
            ever.retain(|ip| read.iter().any(|a| a.ip == *ip));
            for ip in &ever {
                let c = classes.iter().find(|(a, _)| a == ip).map(|(_, c)| *c);
                let global = !crate::event_loop::is_non_global_ip((*ip).into());
                for rule in [Ipv6Rule::TemporaryOnly, Ipv6Rule::Global] {
                    assert!(!announceable_by(rule, global, c), "poll {i}: deprecated {} announceable under {rule:?} ({c:?})", masked(ip));
                }
                withheld_reads += 1;
            }
        }
        eprintln!(
            "{polls} polls: {} deprecated address(es) seen; withheld in {withheld_reads} address-reads; our reads without the flag \
             but deprecated by lifetime or latch: {flagless_but_deprecated}; the tool without the flag: {tool_flagless}",
            ever.len()
        );
    }

    /// The class one read gives `a` through `latch`.
    fn latch_view(latch: &mut DeprecatedLatch, a: &SystemAddr) -> Option<AddrClass> {
        latch.apply(std::slice::from_ref(a)).first().map(|(_, c)| *c)
    }

    // ── preferred lifetimes and the latch, on recorded values ──

    #[test]
    fn lifetimes_on_recorded_values() {
        // macOS, this Mac's en0 (21 Dec, `SIOCGIFALIFETIME_IN6`): the stable and current temporary
        // addresses `ia6t_preferred` = now + 293, `ia6t_pltime` 300 (the router's advertised lifetime);
        // the deprecated temporary `ia6t_preferred` = now - 7, `ia6t_pltime` 0; lo0 / link-local 0 and
        // 0xffffffff (infinite).
        let now = 1_797_842_220;
        let fresh = macos_lifetime(now + 293, 300, now);
        assert_eq!(fresh, PreferredLifetime { left: Some(293), zero_by_system: false, run_out_by_clock: false });
        let dep = macos_lifetime(now - 7, 0, now);
        assert_eq!(dep, PreferredLifetime { left: Some(0), zero_by_system: true, run_out_by_clock: true });
        assert_eq!(macos_lifetime(0, u32::MAX, now), PreferredLifetime { left: None, zero_by_system: false, run_out_by_clock: false });
        // Read in the second the router advertisement set it (5 of the 13 flag-less reads): run out.
        assert!(macos_lifetime(now, 0, now).run_out_by_clock && macos_lifetime(now, 300, now).run_out_by_clock);
        assert!(!macos_lifetime(now + 1, 300, now).run_out_by_clock);
        // Linux ifa_prefered: seconds left, 0 when run out, 0xffffffff forever.
        assert_eq!(linux_lifetime(14_385), PreferredLifetime { left: Some(14_385), zero_by_system: false, run_out_by_clock: false });
        assert!(linux_lifetime(0).zero_by_system);
        assert_eq!(linux_lifetime(u32::MAX).left, None);
        // Windows: PreferredLifetime 0, or the DAD state Deprecated.
        assert!(windows_lifetime(0).zero_by_system && !windows_lifetime(600).zero_by_system && windows_lifetime(u32::MAX).left.is_none());
        assert!(windows_deprecated(3, 600) && windows_deprecated(4, 0) && !windows_deprecated(4, 600));
        assert!(linux_flag_deprecated(0x21) && !linux_flag_deprecated(0x01));
        assert!(macos_flag_deprecated(0xd0) && !macos_flag_deprecated(0xc0));
    }

    /// One recorded macOS read: flags `flags6`, lifetime (`ia6t_preferred` - now, `ia6t_pltime`).
    fn mac(ip: &str, flags6: u32, lifetime: Option<(i64, u32)>) -> SystemAddr {
        let now = 1_797_842_220;
        SystemAddr {
            ip: ip.parse().unwrap(),
            class: Some(macos_class(flags6)),
            flag_deprecated: macos_flag_deprecated(flags6),
            lifetime: lifetime.map(|(left, pl)| macos_lifetime(now + left, pl, now)),
        }
    }

    fn announced(classes: &[(Ipv6Addr, AddrClass)], ip: &str) -> bool {
        let ip: Ipv6Addr = ip.parse().unwrap();
        let c = classes.iter().find(|(a, _)| *a == ip).map(|(_, c)| *c);
        // Either rule: the desktop's needs temporary too; a deprecated address fails both.
        announceable_by(Ipv6Rule::TemporaryOnly, true, c)
    }

    const STABLE: &str = "2001:4860:4860:fbcc:1c4e:9fdb:1:1";
    const OLD_TEMP: &str = "2001:4860:4860:fbcc:f9c5:f602:2:2";
    const CUR_TEMP: &str = "2001:4860:4860:fbcc:2996:4660:3:3";

    #[test]
    fn a_flag_that_flickers_off_for_one_read_keeps_the_address_withheld() {
        // The gate's sequence: deprecated, then one read without the flag right after a router
        // advertisement, then deprecated again. Even with the lifetime unreadable in that read (the
        // flag alone), the latch keeps it withheld.
        let mut l = DeprecatedLatch::default();
        let r1 = [mac(STABLE, 0x440, Some((293, 300))), mac(OLD_TEMP, 0xd0, Some((-7, 0))), mac(CUR_TEMP, 0xc0, Some((293, 300)))];
        let c = l.apply(&r1);
        assert!(!announced(&c, OLD_TEMP) && announced(&c, CUR_TEMP) && !announced(&c, STABLE));
        let flicker = [mac(STABLE, 0x440, Some((300, 300))), mac(OLD_TEMP, 0xc0, None), mac(CUR_TEMP, 0xc0, Some((300, 300)))];
        let c = l.apply(&flicker);
        assert!(!announced(&c, OLD_TEMP), "flag gone for one read: still withheld");
        assert!(announced(&c, CUR_TEMP));
        assert!(announceable_by(Ipv6Rule::Global, true, c.iter().find(|(a, _)| *a == STABLE.parse::<Ipv6Addr>().unwrap()).map(|(_, c)| *c)));
        assert!(!announceable_by(Ipv6Rule::Global, true, c.iter().find(|(a, _)| *a == OLD_TEMP.parse::<Ipv6Addr>().unwrap()).map(|(_, c)| *c)), "the CLI's rule too");
        let c = l.apply(&r1);
        assert!(!announced(&c, OLD_TEMP));
        assert_eq!(l.len(), 1);
        // Without the latch (a fresh one) the flag-less read with its lifetime still withholds it.
        let mut fresh = DeprecatedLatch::default();
        let c = fresh.apply(&[mac(OLD_TEMP, 0xc0, Some((-1, 0)))]);
        assert!(!announced(&c, OLD_TEMP), "pltime 0, ia6t_preferred passed: deprecated by its lifetime");
    }

    #[test]
    fn an_expired_preferred_lifetime_alone_withholds_the_address() {
        let mut l = DeprecatedLatch::default();
        // The system's own zero (macOS ia6t_pltime 0; Linux ifa_prefered 0), no flag: withheld, latched.
        let c = l.apply(&[mac(OLD_TEMP, 0xc0, Some((5, 0)))]);
        assert!(!announced(&c, OLD_TEMP));
        assert!(l.holds(&OLD_TEMP.parse().unwrap()));
        let linux = SystemAddr { ip: CUR_TEMP.parse().unwrap(), class: Some(linux_class(0x01)), flag_deprecated: false, lifetime: Some(linux_lifetime(0)) };
        let c = l.apply(&[linux]);
        assert!(!announced(&c, CUR_TEMP) && l.holds(&CUR_TEMP.parse().unwrap()));
        // Only the wall clock says it ran out (ia6t_preferred passed, ia6t_pltime still 300): withheld
        // in that read, not latched (a clock jump must not hold a good address back for its lifetime).
        let mut l = DeprecatedLatch::default();
        let c = l.apply(&[mac(CUR_TEMP, 0xc0, Some((-3, 300)))]);
        assert!(!announced(&c, CUR_TEMP));
        assert!(l.is_empty());
        let c = l.apply(&[mac(CUR_TEMP, 0xc0, Some((297, 300)))]);
        assert!(announced(&c, CUR_TEMP), "refreshed by the next router advertisement");
        // A listed address whose flags can't be read: kept as not preferred only when deprecated.
        let c = l.apply(&[SystemAddr { ip: OLD_TEMP.parse().unwrap(), class: None, flag_deprecated: false, lifetime: Some(macos_lifetime(1, 0, 0)) }]);
        assert_eq!(c, vec![(OLD_TEMP.parse().unwrap(), AddrClass { temporary: false, preferred: false })]);
        let c = l.apply(&[SystemAddr { ip: STABLE.parse().unwrap(), class: None, flag_deprecated: false, lifetime: None }]);
        assert!(c.is_empty(), "no class, not deprecated: unknown, as before");
    }

    #[test]
    fn an_address_removed_from_the_interface_leaves_the_latch() {
        let mut l = DeprecatedLatch::default();
        l.apply(&[mac(OLD_TEMP, 0xd0, Some((-7, 0))), mac(CUR_TEMP, 0xc0, Some((293, 300)))]);
        assert_eq!(l.len(), 1);
        // The system removed the old temporary address (valid lifetime over): it leaves at once.
        let c = l.apply(&[mac(CUR_TEMP, 0xc0, Some((293, 300)))]);
        assert!(l.is_empty());
        assert!(announced(&c, CUR_TEMP));
        // Should that address ever come back fresh, it is judged anew.
        let c = l.apply(&[mac(OLD_TEMP, 0xc0, Some((86_000, 86_400)))]);
        assert!(announced(&c, OLD_TEMP));
        // An address listed without readable flags still counts as present (its entry stays).
        l.apply(&[mac(OLD_TEMP, 0xd0, Some((-7, 0)))]);
        l.apply(&[SystemAddr { ip: OLD_TEMP.parse().unwrap(), class: None, flag_deprecated: false, lifetime: None }]);
        assert!(l.holds(&OLD_TEMP.parse().unwrap()));
    }

    #[test]
    fn a_network_change_keeps_the_latch_for_present_addresses() {
        let mut l = DeprecatedLatch::default();
        let gone = "2001:4860:4860:fbcc:aaaa:bbbb:4:4";
        l.apply(&[mac(OLD_TEMP, 0xd0, Some((-7, 0))), mac(gone, 0xd0, Some((-9, 0))), mac(CUR_TEMP, 0xc0, Some((293, 300)))]);
        assert_eq!(l.len(), 2);
        // The network changed: OLD_TEMP still on the interface and read without its flag this time;
        // `gone` left with the old network; a new temporary address arrived.
        let new = "2001:4860:4861:1:2:3:5:5";
        let c = l.network_changed(&[mac(OLD_TEMP, 0xc0, None), mac(CUR_TEMP, 0xc0, Some((293, 300))), mac(new, 0xc0, Some((86_400, 86_400)))]);
        assert!(!announced(&c, OLD_TEMP), "still present: still withheld (the latch is not cleared)");
        assert!(!l.holds(&gone.parse().unwrap()), "gone: dropped");
        assert!(announced(&c, CUR_TEMP) && announced(&c, new));
        assert_eq!(l.len(), 1);
    }

    #[test]
    fn the_latch_cap_holds() {
        let ip = |i: usize| Ipv6Addr::new(0x2406, 0x7400, 0x56, 0xfbcc, 0, 0, 0, i as u16);
        let dep = |i: usize| SystemAddr { ip: ip(i), class: Some(macos_class(0xd0)), flag_deprecated: true, lifetime: None };
        let mut l = DeprecatedLatch::default();
        let read: Vec<SystemAddr> = (0..LATCH_CAP + 10).map(dep).collect();
        let c = l.apply(&read);
        assert_eq!(l.len(), LATCH_CAP);
        // Over the cap, everything present: the oldest go; the others latched; all withheld this read
        // anyway (each read's own flag).
        assert!(!l.holds(&ip(0)) && l.holds(&ip(LATCH_CAP + 9)));
        assert!(c.iter().all(|(_, c)| !c.preferred));
        // The oldest ABSENT entry goes before an older present one.
        let mut l = DeprecatedLatch::default();
        let first: Vec<SystemAddr> = (0..LATCH_CAP).map(dep).collect();
        l.apply(&first);
        let present: Vec<SystemAddr> = (0..LATCH_CAP).filter(|i| *i != 5).map(dep).chain([dep(1_000)]).collect();
        l.latch(ip(1_000), &present);
        assert_eq!(l.len(), LATCH_CAP);
        assert!(l.holds(&ip(0)) && !l.holds(&ip(5)) && l.holds(&ip(1_000)));
        // Many rounds never grow it.
        for round in 0..5 {
            let r: Vec<SystemAddr> = (0..LATCH_CAP * 2).map(|i| dep(i + round * 1_000)).collect();
            l.apply(&r);
            assert!(l.len() <= LATCH_CAP);
        }
    }

    #[test]
    fn a_stable_address_deprecated_once_and_then_renewed_is_announced_again() {
        // Owner, "Latch scope" (21 Dec): a router briefly advertises preferred lifetime 0 for the stable
        // address (macOS `autoconf secured` 0x440 + deprecated 0x10, ia6t_pltime 0), then renews it.
        let mut l = DeprecatedLatch::default();
        let global = |c: &[(Ipv6Addr, AddrClass)], ip: &str| {
            let ip: Ipv6Addr = ip.parse().unwrap();
            announceable_by(Ipv6Rule::Global, true, c.iter().find(|(a, _)| *a == ip).map(|(_, c)| *c))
        };
        let c = l.apply(&[mac(STABLE, 0x440, Some((293, 300)))]);
        assert!(global(&c, STABLE), "the command-line rule announces the stable address");
        let c = l.apply(&[mac(STABLE, 0x450, Some((0, 0)))]);
        assert!(!global(&c, STABLE), "deprecated in this read: withheld");
        assert!(l.is_empty(), "a stable address is never latched");
        // Deprecated by its lifetime only (no flag), then by the clock only: withheld each time, no latch.
        let c = l.apply(&[mac(STABLE, 0x440, Some((-1, 0)))]);
        assert!(!global(&c, STABLE) && l.is_empty());
        let c = l.apply(&[mac(STABLE, 0x440, Some((-1, 300)))]);
        assert!(!global(&c, STABLE) && l.is_empty());
        // Renewed by the next advertisement: announced again, without a restart.
        let c = l.apply(&[mac(STABLE, 0x440, Some((300, 300)))]);
        assert!(global(&c, STABLE), "renewed: announced again");
        // The desktop rule still never announces it (stable), renewed or not.
        assert!(!announced(&c, STABLE));
        // Same on Linux: a stable SLAAC address (0x00) with ifa_prefered 0 and the deprecated flag, then renewed.
        let lin = |flags, prefered| SystemAddr { ip: STABLE.parse().unwrap(), class: Some(linux_class(flags)), flag_deprecated: linux_flag_deprecated(flags), lifetime: Some(linux_lifetime(prefered)) };
        let c = l.apply(&[lin(0x20, 0)]);
        assert!(!global(&c, STABLE) && l.is_empty());
        let c = l.apply(&[lin(0x00, 14_400)]);
        assert!(global(&c, STABLE));
    }

    #[test]
    fn a_deprecated_temporary_address_stays_withheld_through_flag_less_reads_in_both_rules() {
        let mut l = DeprecatedLatch::default();
        let both = |c: &[(Ipv6Addr, AddrClass)], ip: &str| {
            let ip: Ipv6Addr = ip.parse().unwrap();
            let c = c.iter().find(|(a, _)| *a == ip).map(|(_, c)| *c);
            [Ipv6Rule::TemporaryOnly, Ipv6Rule::Global].map(|r| announceable_by(r, true, c))
        };
        l.apply(&[mac(OLD_TEMP, 0xd0, Some((-7, 0))), mac(STABLE, 0x440, Some((293, 300)))]);
        assert!(l.holds(&OLD_TEMP.parse().unwrap()) && !l.holds(&STABLE.parse().unwrap()));
        // Flag-less reads, even with a lifetime that looks renewed (the flicker after an advertisement
        // gives pltime 0; a renewed-looking one is the worst case): held back in both rules.
        for read in [mac(OLD_TEMP, 0xc0, None), mac(OLD_TEMP, 0xc0, Some((0, 0))), mac(OLD_TEMP, 0xc0, Some((300, 300)))] {
            let c = l.apply(&[read, mac(STABLE, 0x440, Some((293, 300)))]);
            assert_eq!(both(&c, OLD_TEMP), [false, false], "{read:?}");
            assert_eq!(both(&c, STABLE), [false, true], "the stable one: the command-line rule only");
        }
    }

    #[test]
    fn netlink_addresses_are_parsed() {
        // Two RTM_NEWADDR messages (one IPv6 with IFA_ADDRESS + IFA_CACHEINFO, one IPv4 that is
        // skipped), then NLMSG_DONE: the layout of `linux/netlink.h`, `if_addr.h` (native byte order).
        fn attr(ty: u16, data: &[u8]) -> Vec<u8> {
            let mut v = ((4 + data.len()) as u16).to_ne_bytes().to_vec();
            v.extend_from_slice(&ty.to_ne_bytes());
            v.extend_from_slice(data);
            while v.len() % 4 != 0 {
                v.push(0);
            }
            v
        }
        fn msg(ty: u16, body: &[u8]) -> Vec<u8> {
            let mut v = ((16 + body.len()) as u32).to_ne_bytes().to_vec();
            v.extend_from_slice(&ty.to_ne_bytes());
            v.extend_from_slice(&2u16.to_ne_bytes());
            v.extend_from_slice(&[0; 8]);
            v.extend_from_slice(body);
            v
        }
        let ip: Ipv6Addr = "2001:db8:1::a1b2".parse().unwrap();
        let mut cache = Vec::new();
        for x in [14_385u32, 86_385, 1, 2] {
            cache.extend_from_slice(&x.to_ne_bytes());
        }
        let mut v6 = vec![10, 64, 0x01, 0, 2, 0, 0, 0];
        v6.extend(attr(IFA_ADDRESS, &ip.octets()));
        v6.extend(attr(IFA_CACHEINFO, &cache));
        let mut v4 = vec![2, 24, 0, 0, 2, 0, 0, 0];
        v4.extend(attr(IFA_ADDRESS, &[192, 168, 1, 5]));
        let mut buf = msg(RTM_NEWADDR, &v6);
        buf.extend(msg(RTM_NEWADDR, &v4));
        let mut out = Vec::new();
        assert_eq!(parse_netlink_addrs(&buf, &mut out), Ok(false), "no DONE yet: read on");
        assert_eq!(out, vec![(ip, 14_385)]);
        let mut done = msg(NLMSG_DONE, &[0; 4]);
        let mut out = Vec::new();
        assert_eq!(parse_netlink_addrs(&done, &mut out), Ok(true));
        done.truncate(10);
        assert!(parse_netlink_addrs(&msg(NLMSG_ERROR, &(-1i32).to_ne_bytes()), &mut out).is_err());
        // A truncated header is ignored (no full message); a length past the end is an error.
        assert_eq!(parse_netlink_addrs(&done, &mut out), Ok(false));
        let mut bad = msg(RTM_NEWADDR, &v6);
        bad[0..4].copy_from_slice(&999u32.to_ne_bytes());
        assert!(parse_netlink_addrs(&bad, &mut out).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_netlink_lifetimes_cover_the_proc_addresses() {
        // Every address /proc/net/if_inet6 lists has a lifetime from the netlink dump (a real test).
        let Ok(text) = std::fs::read_to_string("/proc/net/if_inet6") else { return };
        let lifetimes = linux_lifetimes().expect("the netlink dump");
        for (ip, _) in parse_proc_if_inet6(&text) {
            assert!(lifetimes.iter().any(|(a, _)| *a == ip), "{} has no lifetime", masked(&ip));
        }
        assert!(read_system().unwrap().iter().all(|a| a.lifetime.is_some()));
    }

    #[test]
    fn the_two_rules_on_recorded_classes() {
        // Decision 12 as amended (20 Dec): the desktop announces preferred temporary addresses only;
        // a command-line node every preferred global address. Neither a deprecated, tentative or
        // duplicate one, nor a non-global one (link-local, loopback, unique-local, Teredo, …).
        let temp = Some(linux_class(0x01));
        let stable = Some(linux_class(0x00));
        let static_permanent = Some(linux_class(0x80)); // a server's fixed address (the rig's K6)
        let deprecated_temp = Some(linux_class(0x21));
        let deprecated_stable = Some(linux_class(0x20));
        let tentative = Some(linux_class(0x40));
        use Ipv6Rule::*;
        let t = |rule, global, c| announceable_by(rule, global, c);
        assert!(t(TemporaryOnly, true, temp) && t(Global, true, temp));
        assert!(!t(TemporaryOnly, true, stable) && t(Global, true, stable), "a stable address: the CLI only");
        assert!(!t(TemporaryOnly, true, static_permanent) && t(Global, true, static_permanent));
        for c in [deprecated_temp, deprecated_stable, tentative, Some(macos_class(0x0d0)), Some(windows_class(4, 5, 3, 0))] {
            assert!(!t(TemporaryOnly, true, c) && !t(Global, true, c), "{c:?}");
        }
        for c in [temp, stable, None] {
            assert!(!t(TemporaryOnly, false, c) && !t(Global, false, c), "non-global: never ({c:?})");
        }
        // The system could not say (unreadable, or not found): none for the desktop, as before for the CLI.
        assert!(!t(TemporaryOnly, true, None) && t(Global, true, None));
        // The address's own globality, as the rule reads it.
        for a in ["fe80::1", "::1", "fd00::1", "2001:0:4136:e378:8000:63bf:3fff:fdd2", "2001:db8::1", "::ffff:192.168.1.1"] {
            assert!(crate::event_loop::is_non_global_ip(a.parse().unwrap()), "{a}");
        }
        assert_eq!(Ipv6Rule::TemporaryOnly.as_str(), "temporary_only");
        // The process-wide rule: Global unless --ipv6-temporary-only (this thread's override aside).
        set_rule_on_this_thread_for_tests(Some(TemporaryOnly));
        assert_eq!(rule(), TemporaryOnly);
        set_rule_on_this_thread_for_tests(None);
    }

    #[test]
    fn an_address_the_system_does_not_list_is_announced_by_the_cli_only() {
        // A global address no interface here holds: the desktop rule needs the system's word that it is
        // temporary; the CLI's announces it as before (the book decides separately whether it is live).
        let ip: Ipv6Addr = "2001:4860:4860:9e97:dead::f00d".parse().unwrap();
        assert!(class_of(&ip).is_none());
        let on = switched_on();
        set_rule_on_this_thread_for_tests(Some(Ipv6Rule::TemporaryOnly));
        assert_eq!(announceable(&ip), !on);
        mark_temporary_for_tests(ip, true);
        assert!(announceable(&ip));
        mark_temporary_for_tests(ip, false);
        assert_eq!(announceable(&ip), !on);
        set_rule_on_this_thread_for_tests(Some(Ipv6Rule::Global));
        assert!(announceable(&ip));
        // A documentation address is not global: never, in either rule.
        let doc: Ipv6Addr = "2001:db8:ffff::f00d".parse().unwrap();
        assert_eq!(announceable(&doc), !on);
        set_rule_on_this_thread_for_tests(Some(Ipv6Rule::TemporaryOnly));
        assert_eq!(announceable(&doc), !on);
        assert!(!on || !addr_announceable(&"/ip6/2001:db8:ffff::f00d/tcp/4111".parse().unwrap()));
        set_rule_on_this_thread_for_tests(None);
        // IPv4 addresses and relay circuits are not this rule's business.
        assert!(addr_announceable(&"/ip4/49.36.1.2/tcp/4111".parse().unwrap()));
        assert!(addr_announceable(&format!("/ip6/2001:db8:ffff::f00d/udp/4001/quic-v1/p2p/{}/p2p-circuit", PeerId::random()).parse().unwrap()));
    }

    #[test]
    fn teredo_is_not_global() {
        // P2 F.2.3: a Windows host with only Teredo neither counts as having a global IPv6 listener
        // nor offers it (2001::/32); its neighbours stay global.
        for t in ["2001:0:4136:e378:8000:63bf:3fff:fdd2", "2001::1"] {
            assert!(crate::event_loop::is_non_global_ip(t.parse().unwrap()), "{t}");
        }
        for g in ["2001:4860:4860::8888", "2001:1::1", "2001:4860:4860:9e97::5"] {
            assert!(!crate::event_loop::is_non_global_ip(g.parse().unwrap()), "{g}");
        }
    }

    // ── churn and status ──

    #[test]
    fn a_new_address_in_a_known_64_is_a_rotation_and_a_new_64_is_not() {
        let l: Vec<Multiaddr> = ["/ip4/192.168.1.5/tcp/4111", "/ip6/2001:4860:4860:9e97::5/tcp/4111", "/ip6/2001:4860:4860:9e97::5/udp/4111/quic-v1", "/ip6/fe80::1/tcp/4111"]
            .iter()
            .map(|a| a.parse().unwrap())
            .collect();
        let rot: Multiaddr = "/ip6/2001:4860:4860:9e97:3c1a:9d2e:7f40:1b8c/tcp/4111".parse().unwrap();
        let other64: Multiaddr = "/ip6/2001:4860:4860:9e98::7/tcp/4111".parse().unwrap();
        let first: Multiaddr = "/ip6/2001:4860:4860:9e97::5/tcp/4111".parse().unwrap();
        let on = switched_on();
        assert_eq!(rotation_added(&rot, l.iter()), on, "same /64");
        assert!(!rotation_added(&other64, l.iter()), "a new /64 is a network change");
        assert!(!rotation_added(&first, l[..2].iter()), "its own entry does not count");
        assert!(!rotation_added(&"/ip4/192.168.1.6/tcp/4111".parse().unwrap(), l.iter()), "IPv4 as before");
        assert!(!rotation_added(&"/ip6/fe80::2/tcp/4111".parse().unwrap(), l.iter()), "link-local as before");
        // Gone: another of its /64 remains → rotation; the last of its /64 → network change.
        assert_eq!(rotation_gone(&first, [rot.clone()].iter()), on);
        assert!(!rotation_gone(&first, l[..1].iter()));
    }

    #[test]
    fn status_says_what_is_announced() {
        if !switched_on() {
            assert!(status(std::iter::empty()).is_none());
            return;
        }
        set_rule_on_this_thread_for_tests(Some(Ipv6Rule::TemporaryOnly));
        let none: Vec<Multiaddr> = vec!["/ip4/0.0.0.0/tcp/4111".parse().unwrap(), "/ip6/::1/tcp/4111".parse().unwrap()];
        assert_eq!(status(none.iter()).unwrap().state, "not_listening", "loopback aside");
        let temp: Ipv6Addr = "2001:db8:aaaa:1::1".parse().unwrap();
        mark_temporary_for_tests(temp, true);
        let l: Vec<Multiaddr> = vec![
            format!("/ip6/{temp}/tcp/4111").parse().unwrap(),
            format!("/ip6/{temp}/udp/4111/quic-v1").parse().unwrap(),
            "/ip6/2001:db8:aaaa:1::2/tcp/4111".parse().unwrap(),
            "/ip6/fe80::1/tcp/4111".parse().unwrap(),
        ];
        // 2001:db8::/32 is a documentation range, so not global: these count as listening only.
        let s = status(l.iter()).unwrap();
        assert_eq!((s.state.as_str(), s.announced.len(), s.withheld), ("no_temporary_address", 0, 0));
        mark_temporary_for_tests(temp, false);
        let g: Ipv6Addr = "2001:4860:4860:9e97:ffff::1".parse().unwrap();
        mark_temporary_for_tests(g, true);
        let l: Vec<Multiaddr> = vec![
            format!("/ip6/{g}/tcp/4111").parse().unwrap(),
            format!("/ip6/{g}/udp/4111/quic-v1").parse().unwrap(),
            "/ip6/2001:4860:4860:9e97:ffff::2/tcp/4111".parse().unwrap(),
        ];
        let s = status(l.iter()).unwrap();
        assert_eq!((s.state.as_str(), s.announced.clone(), s.withheld), ("announcing", vec![g.to_string()], 1), "{s:?}");
        assert_eq!(s.rule, "temporary_only");
        // The CLI's rule: the stable one too (its class here: a stable, preferred address).
        let stable: Ipv6Addr = "2001:4860:4860:9e97:ffff::2".parse().unwrap();
        mark_class_for_tests(stable, Some(linux_class(0x00)));
        set_rule_on_this_thread_for_tests(Some(Ipv6Rule::Global));
        let s = status(l.iter()).unwrap();
        assert_eq!((s.rule.as_str(), s.state.as_str(), s.announced.len(), s.withheld), ("global", "announcing", 2, 0), "{s:?}");
        // Deprecated: held back in either rule.
        mark_class_for_tests(stable, Some(linux_class(0x20)));
        mark_temporary_for_tests(g, false);
        mark_class_for_tests(g, Some(linux_class(0x21)));
        let s = status(l.iter()).unwrap();
        assert_eq!((s.state.as_str(), s.withheld), ("no_global_address", 2), "{s:?}");
        set_rule_on_this_thread_for_tests(Some(Ipv6Rule::TemporaryOnly));
        let s = status(l.iter()).unwrap();
        assert_eq!((s.state.as_str(), s.withheld), ("no_temporary_address", 2), "{s:?}");
        mark_class_for_tests(stable, None);
        mark_class_for_tests(g, None);
        set_rule_on_this_thread_for_tests(None);
    }

    // ── the filter ──

    /// A behaviour that records the address events it is told of.
    #[derive(Default)]
    struct Recorder {
        told: Vec<String>,
    }

    impl NetworkBehaviour for Recorder {
        type ConnectionHandler = dummy::ConnectionHandler;
        type ToSwarm = ();
        fn handle_established_inbound_connection(&mut self, _: ConnectionId, _: PeerId, _: &Multiaddr, _: &Multiaddr) -> Result<THandler<Self>, ConnectionDenied> {
            Ok(dummy::ConnectionHandler)
        }
        fn handle_established_outbound_connection(&mut self, _: ConnectionId, _: PeerId, _: &Multiaddr, _: Endpoint, _: PortUse) -> Result<THandler<Self>, ConnectionDenied> {
            Ok(dummy::ConnectionHandler)
        }
        fn on_swarm_event(&mut self, event: FromSwarm) {
            match event {
                FromSwarm::NewListenAddr(e) => self.told.push(format!("+listen {}", e.addr)),
                FromSwarm::ExpiredListenAddr(e) => self.told.push(format!("-listen {}", e.addr)),
                FromSwarm::NewExternalAddrCandidate(e) => self.told.push(format!("candidate {}", e.addr)),
                FromSwarm::ExternalAddrConfirmed(e) => self.told.push(format!("+external {}", e.addr)),
                FromSwarm::ExternalAddrExpired(e) => self.told.push(format!("-external {}", e.addr)),
                _ => {}
            }
        }
        fn on_connection_handler_event(&mut self, _: PeerId, _: ConnectionId, e: THandlerOutEvent<Self>) {
            match e {}
        }
        fn poll(&mut self, _: &mut Context<'_>) -> Poll<ToSwarm<(), THandlerInEvent<Self>>> {
            Poll::Pending
        }
    }

    #[test]
    fn the_filter_passes_on_temporary_ipv6_and_everything_else_only() {
        let temp: Ipv6Addr = "2001:4860:4860:9e97:aaaa::1".parse().unwrap();
        let stable = "/ip6/2001:4860:4860:9e97:aaaa::2/tcp/4111";
        mark_temporary_for_tests(temp, true);
        // The desktop's rule first (`--ipv6-temporary-only`).
        set_rule_on_this_thread_for_tests(Some(Ipv6Rule::TemporaryOnly));
        let mut f = V6Announce::with_switch(Recorder::default(), true);
        let id = ListenerId::next();
        let ev = |f: &mut V6Announce<Recorder>, kind: &str, a: &str| {
            let a: Multiaddr = a.parse().unwrap();
            match kind {
                "+l" => f.on_swarm_event(FromSwarm::NewListenAddr(NewListenAddr { listener_id: id, addr: &a })),
                "-l" => f.on_swarm_event(FromSwarm::ExpiredListenAddr(ExpiredListenAddr { listener_id: id, addr: &a })),
                "c" => f.on_swarm_event(FromSwarm::NewExternalAddrCandidate(libp2p::swarm::NewExternalAddrCandidate { addr: &a })),
                "+e" => f.on_swarm_event(FromSwarm::ExternalAddrConfirmed(ExternalAddrConfirmed { addr: &a })),
                _ => f.on_swarm_event(FromSwarm::ExternalAddrExpired(ExternalAddrExpired { addr: &a })),
            }
        };
        let circuit = format!("/ip6/2a01:4f8::7/udp/4001/quic-v1/p2p/{}/p2p-circuit", PeerId::random());
        ev(&mut f, "+l", "/ip4/0.0.0.0/tcp/4111");
        ev(&mut f, "+l", &format!("/ip6/{temp}/tcp/4111"));
        ev(&mut f, "+l", stable);
        ev(&mut f, "+l", "/ip6/::1/tcp/4111");
        ev(&mut f, "+l", &circuit);
        ev(&mut f, "c", stable);
        ev(&mut f, "c", &format!("/ip6/{temp}/tcp/4111"));
        ev(&mut f, "+e", stable);
        ev(&mut f, "-e", stable);
        ev(&mut f, "-l", stable);
        ev(&mut f, "-l", "/ip6/::1/tcp/4111");
        assert_eq!(
            f.told,
            vec![
                "+listen /ip4/0.0.0.0/tcp/4111".to_string(),
                format!("+listen /ip6/{temp}/tcp/4111"),
                format!("+listen {circuit}"),
                format!("candidate /ip6/{temp}/tcp/4111"),
            ],
            "never the stable, loopback or any non-temporary IPv6 address; nor their expiry"
        );
        // The temporary address is deprecated (here: no longer marked): the next check withdraws it;
        // marked again, it comes back.
        f.told.clear();
        mark_temporary_for_tests(temp, false);
        f.recheck_now();
        assert_eq!(f.told, vec![format!("-listen /ip6/{temp}/tcp/4111")]);
        f.told.clear();
        f.recheck_now();
        assert!(f.told.is_empty(), "once");
        mark_temporary_for_tests(temp, true);
        f.recheck_now();
        assert_eq!(f.told, vec![format!("+listen /ip6/{temp}/tcp/4111")]);
        mark_temporary_for_tests(temp, false);
        // Off: every event as it came.
        let mut off = V6Announce::with_switch(Recorder::default(), false);
        ev(&mut off, "+l", stable);
        ev(&mut off, "c", stable);
        ev(&mut off, "-l", stable);
        assert_eq!(off.told, vec![format!("+listen {stable}"), format!("candidate {stable}"), format!("-listen {stable}")]);
        // A command-line node's rule: the stable global address too; still never loopback, link-local
        // or a deprecated one.
        set_rule_on_this_thread_for_tests(Some(Ipv6Rule::Global));
        let dep: Ipv6Addr = "2001:4860:4860:9e97:aaaa::3".parse().unwrap();
        mark_class_for_tests(dep, Some(linux_class(0x20)));
        let mut cli = V6Announce::with_switch(Recorder::default(), true);
        ev(&mut cli, "+l", stable);
        ev(&mut cli, "+l", "/ip6/::1/tcp/4111");
        ev(&mut cli, "+l", "/ip6/fe80::1/tcp/4111");
        ev(&mut cli, "+l", &format!("/ip6/{dep}/tcp/4111"));
        assert_eq!(cli.told, vec![format!("+listen {stable}")]);
        mark_class_for_tests(dep, None);
        set_rule_on_this_thread_for_tests(None);
    }
}
