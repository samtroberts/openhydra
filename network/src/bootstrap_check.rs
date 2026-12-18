//! Settings › Network › "Check they answer" (9 Dec): a quiet one-shot check of bootstrap addresses.
//!
//! For each address, in parallel: dial it from a fresh, throwaway identity and wait for the
//! computer there to answer libp2p's identify handshake, within a limit. Nothing else is said: no
//! Kademlia, no announcement, no request, no relay reservation, no listening, and the throwaway
//! identity is never saved. A computer that answers under another peer id than the address names
//! didn't answer (it isn't that bootstrap).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use futures::StreamExt;
use libp2p::multiaddr::Protocol;
use libp2p::swarm::{dial_opts::DialOpts, ConnectionId, SwarmEvent};
use libp2p::{identify, Multiaddr, PeerId, Swarm};
use serde::Serialize;

/// The most addresses one check dials.
pub const MAX_ADDRESSES: usize = 40;
/// The longest an address is given (and the default).
pub const MAX_WITHIN: Duration = Duration::from_secs(10);

/// What became of one address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    /// It was dialled and answered the identify handshake as the peer it names.
    Answered,
    /// It couldn't be dialled, or didn't answer as that peer within the limit.
    NoAnswer,
    /// Not an address this check can dial (`/…/p2p/<peer id>`, no relay circuit).
    Unparsable,
}

/// One address's result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BootstrapCheck {
    pub address: String,
    pub status: CheckStatus,
    /// Milliseconds from the dial to the answer, or to giving up.
    pub ms: u64,
    /// Why it didn't answer, in a few words (none when it answered).
    pub detail: Option<String>,
}

/// The peer id an address names and the address to dial without it.
pub fn check_target(addr: &str) -> Result<(PeerId, Multiaddr), String> {
    let ma: Multiaddr = addr.trim().parse().map_err(|e| format!("{e}"))?;
    if ma.iter().any(|p| matches!(p, Protocol::P2pCircuit)) {
        return Err("a relay circuit, not a bootstrap's own address".into());
    }
    let Some(Protocol::P2p(peer)) = ma.iter().last() else {
        return Err("no /p2p/<peer id> at the end".into());
    };
    let base: Multiaddr = ma.iter().filter(|p| !matches!(p, Protocol::P2p(_))).collect();
    if base.is_empty() {
        return Err("no address before the peer id".into());
    }
    Ok((peer, base))
}

/// The answer for `peer` once a connection to it gave `info`: answered only as the named peer.
fn identified(address: &str, start: Instant, named: PeerId, peer: PeerId) -> BootstrapCheck {
    let ms = start.elapsed().as_millis() as u64;
    if peer == named {
        BootstrapCheck { address: address.into(), status: CheckStatus::Answered, ms, detail: None }
    } else {
        BootstrapCheck { address: address.into(), status: CheckStatus::NoAnswer, ms, detail: Some("another computer answered".into()) }
    }
}

/// Check `addrs` (at most [`MAX_ADDRESSES`]; the rest are left out), each within `within` (at most
/// [`MAX_WITHIN`]), all at once. Results are in the order given. TCP always; QUIC unless this
/// process is on a private network without QUIC; a private network key set in this process
/// ([`crate::transport::set_private_network_key`]) is used.
pub async fn check_bootstraps(addrs: &[String], within: Duration) -> Vec<BootstrapCheck> {
    let within = within.min(MAX_WITHIN);
    let addrs: Vec<&String> = addrs.iter().take(MAX_ADDRESSES).collect();
    let mut out: Vec<Option<BootstrapCheck>> = vec![None; addrs.len()];
    let key = libp2p::identity::Keypair::generate_ed25519();
    let transport = match crate::transport::build_tcp_transport(&key) {
        Ok(tcp) if crate::transport::quic_enabled() => match crate::transport::build_quic_transport(&key, None) {
            Ok(quic) => crate::transport::either_transport(quic, tcp),
            Err(_) => tcp,
        },
        Ok(tcp) => tcp,
        Err(e) => {
            return addrs
                .iter()
                .map(|a| BootstrapCheck { address: a.to_string(), status: CheckStatus::NoAnswer, ms: 0, detail: Some(format!("the check couldn't start ({})", short(&e.to_string()))) })
                .collect()
        }
    };
    let transport = crate::transport::with_setup_timeouts(transport, within, within);
    let identify = identify::Behaviour::new(identify::Config::new("openhydra/0.1.0".into(), key.public()).with_agent_version("openhydra-agent bootstrap-check".into()));
    let config = libp2p::swarm::Config::with_tokio_executor().with_idle_connection_timeout(within);
    let mut swarm = Swarm::new(transport, identify, key.public().to_peer_id(), config);

    let start = Instant::now();
    let mut pending: HashMap<ConnectionId, (usize, PeerId)> = HashMap::new();
    for (i, a) in addrs.iter().enumerate() {
        let (peer, base) = match check_target(a) {
            Ok(t) => t,
            Err(e) => {
                out[i] = Some(BootstrapCheck { address: a.to_string(), status: CheckStatus::Unparsable, ms: 0, detail: Some(e) });
                continue;
            }
        };
        // Not by peer id: a second address of the same bootstrap gets a connection of its own.
        let opts = DialOpts::unknown_peer_id().address(base).build();
        let id = opts.connection_id();
        match swarm.dial(opts) {
            Ok(()) => {
                pending.insert(id, (i, peer));
            }
            Err(e) => out[i] = Some(BootstrapCheck { address: a.to_string(), status: CheckStatus::NoAnswer, ms: 0, detail: Some(plain_reason(&e.to_string())) }),
        }
    }
    let deadline = tokio::time::Instant::now() + within;
    while !pending.is_empty() {
        let event = tokio::select! {
            e = swarm.select_next_some() => e,
            _ = tokio::time::sleep_until(deadline) => break,
        };
        match event {
            SwarmEvent::Behaviour(identify::Event::Received { connection_id, peer_id, .. }) => {
                if let Some((i, named)) = pending.remove(&connection_id) {
                    out[i] = Some(identified(addrs[i], start, named, peer_id));
                }
            }
            SwarmEvent::OutgoingConnectionError { connection_id, error, .. } => {
                if let Some((i, _)) = pending.remove(&connection_id) {
                    out[i] = Some(BootstrapCheck { address: addrs[i].to_string(), status: CheckStatus::NoAnswer, ms: start.elapsed().as_millis() as u64, detail: Some(plain_reason(&error.to_string())) });
                }
            }
            SwarmEvent::ConnectionClosed { connection_id, .. } => {
                if let Some((i, _)) = pending.remove(&connection_id) {
                    out[i] = Some(BootstrapCheck { address: addrs[i].to_string(), status: CheckStatus::NoAnswer, ms: start.elapsed().as_millis() as u64, detail: Some("closed the connection before answering".into()) });
                }
            }
            _ => {}
        }
    }
    let waited = start.elapsed().as_millis() as u64;
    out.into_iter()
        .enumerate()
        .map(|(i, r)| r.unwrap_or_else(|| BootstrapCheck { address: addrs[i].to_string(), status: CheckStatus::NoAnswer, ms: waited, detail: Some("no answer in time".into()) }))
        .collect()
}

/// An error in at most 200 characters, one line.
fn short(s: &str) -> String {
    let one: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    one.chars().take(200).collect()
}

/// The reason for a failed dial, as the app shows it (settings-network contract: a few words; live
/// run 10 Dec, defect 6: the transport's own text reached the app).
fn plain_reason(s: &str) -> String {
    let l = s.to_ascii_lowercase();
    let r = if l.contains("connection refused") || l.contains("actively refused") {
        "Connection refused"
    } else if l.contains("timed out") || l.contains("timeout") {
        "no answer in time"
    } else if l.contains("multiaddr is not supported") && (l.contains("/dns") || l.contains("/dnsaddr")) {
        "this address needs a name looked up, which the check doesn't do: give its IP address"
    } else if l.contains("no route to host") || l.contains("network is unreachable") || l.contains("host is unreachable") {
        "no route to that address"
    } else if l.contains("multiaddr is not supported") {
        "this kind of address can't be dialled"
    } else {
        "couldn't connect"
    };
    r.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_peers_own_address_is_a_target() {
        let peer = PeerId::random();
        let (p, base) = check_target(&format!("/ip4/127.0.0.1/tcp/4001/p2p/{peer}")).unwrap();
        assert_eq!((p, base.to_string()), (peer, "/ip4/127.0.0.1/tcp/4001".to_string()));
        assert!(check_target("/ip4/127.0.0.1/tcp/4001").is_err(), "no peer id");
        assert!(check_target(&format!("/ip4/127.0.0.1/tcp/4001/p2p/{peer}/p2p-circuit/p2p/{peer}")).is_err());
        assert!(check_target("not an address").is_err());
        assert!(check_target(&format!("/p2p/{peer}")).is_err());
    }

    /// A real node answers; a port nobody listens on and an unparsable address don't; a node
    /// answering under another peer id is not the bootstrap named. All within the limit, at once.
    #[tokio::test]
    async fn answered_no_answer_and_unparsable_are_told_apart() {
        let key = libp2p::identity::Keypair::generate_ed25519();
        let transport = crate::transport::build_tcp_transport(&key).unwrap();
        let identify = identify::Behaviour::new(identify::Config::new("openhydra/0.1.0".into(), key.public()));
        // Like a real node or bootstrap (300 s): libp2p's default (none) closes an idle connection
        // before identify has answered.
        let config = libp2p::swarm::Config::with_tokio_executor().with_idle_connection_timeout(Duration::from_secs(300));
        let mut node = Swarm::new(transport, identify, key.public().to_peer_id(), config);
        node.listen_on("/ip4/127.0.0.1/tcp/0".parse().unwrap()).unwrap();
        let listening = loop {
            if let SwarmEvent::NewListenAddr { address, .. } = node.select_next_some().await {
                break address;
            }
        };
        let id = *node.local_peer_id();
        tokio::spawn(async move {
            loop {
                node.select_next_some().await;
            }
        });
        // A port that was free a moment ago: nobody listens there.
        let closed = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let addrs = vec![
            format!("{listening}/p2p/{id}"),
            format!("/ip4/127.0.0.1/tcp/{closed}/p2p/{id}"),
            "garbage".to_string(),
            format!("{listening}/p2p/{}", PeerId::random()),
        ];
        let started = Instant::now();
        let r = check_bootstraps(&addrs, Duration::from_secs(5)).await;
        assert!(started.elapsed() < Duration::from_secs(7));
        let st: Vec<CheckStatus> = r.iter().map(|c| c.status).collect();
        assert_eq!(st, [CheckStatus::Answered, CheckStatus::NoAnswer, CheckStatus::Unparsable, CheckStatus::NoAnswer], "{r:?}");
        assert!(r[0].detail.is_none() && r[1].detail.is_some());
        // Live run 10 Dec, defect 6: the refused port's reason is the short plain one the app
        // expects, not the transport's text.
        assert_eq!(r[1].detail.as_deref(), Some("Connection refused"), "{r:?}");
        assert_eq!(r[3].detail.as_deref(), Some("another computer answered"));
        assert_eq!(r.iter().map(|c| c.address.as_str()).collect::<Vec<_>>(), addrs.iter().map(String::as_str).collect::<Vec<_>>());
    }

    /// The transport's errors as the few plain reasons the app shows.
    #[test]
    fn transport_errors_become_plain_reasons() {
        let peer = PeerId::random();
        for (raw, plain) in [
            (format!("Failed to negotiate transport protocol(s): [(/ip4/127.0.0.1/tcp/9/p2p/{peer}: : Connection refused (os error 61))]"), "Connection refused"),
            ("Failed to negotiate transport protocol(s): [(/ip4/10.255.255.1/tcp/4001: : Connection timed out (os error 60))]".to_string(), "no answer in time"),
            ("Failed to negotiate transport protocol(s): [(/dns4/boot.example/tcp/4001: : Multiaddr is not supported: /dns4/boot.example/tcp/4001)]".to_string(), "this address needs a name looked up, which the check doesn't do: give its IP address"),
            ("Failed to negotiate transport protocol(s): [(/ip4/192.0.2.1/tcp/4001: : No route to host (os error 65))]".to_string(), "no route to that address"),
            ("Failed to negotiate transport protocol(s): [(/ip4/192.0.2.1/tcp/4001: : Network is unreachable (os error 51))]".to_string(), "no route to that address"),
            ("something else entirely".to_string(), "couldn't connect"),
        ] {
            assert_eq!(plain_reason(&raw), plain, "{raw}");
        }
    }
}
