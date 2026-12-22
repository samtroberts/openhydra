#!/usr/bin/env bash
# ops/network_limits.sh — OpenHydra bootstrap node connection-stability hardening
#
# Applies iptables + ip6tables connection limits and sysctl TCP tuning for
# OpenHydra bootstrap nodes running the Rust openhydra-bootstrap binary.
#
# Ports managed:
#   22    SSH
#   4001  libp2p (Kademlia DHT + Circuit Relay v2 + QUIC) — TCP + UDP
#
# Usage:
#   sudo bash ops/network_limits.sh          # apply rules
#   sudo bash ops/network_limits.sh --check  # show current rules & sysctl values
#   sudo bash ops/network_limits.sh --flush  # remove OpenHydra rules only
#
# Rules are idempotent: re-running the script is safe — it removes every
# jump to the OpenHydra chain (a partial earlier run can leave more than one),
# flushes the chain and re-inserts it before applying. IPv6 stays at policy
# ACCEPT until its chain is complete, so a run that stops half-way never
# leaves IPv6 dropping everything behind an empty chain.

set -euo pipefail

# ── Colour helpers ────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
fatal() { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

# ── Root check ────────────────────────────────────────────────────────────────
[[ $EUID -eq 0 ]] || fatal "Must be run as root (use sudo)"

# Delete every INPUT → OPENHYDRA jump for $1 (iptables or ip6tables); prints how many. One -D
# removes one copy, and a partial earlier run (or two runs racing) can leave several: with one left,
# -X fails ("chain in use"), -N then fails, and set -e stopped the script with the chain flushed
# (adversarial review 29 Nov) — on IPv6, behind policy DROP, that cut the box off over IPv6.
remove_jumps() {
  local cmd="$1" n=0
  while "$cmd" -D INPUT -j OPENHYDRA 2>/dev/null; do
    n=$((n + 1))
    [[ $n -lt 100 ]] || break   # never spin if -D keeps "succeeding"
  done
  echo "$n"
}

# A fresh, empty OPENHYDRA chain for $1, however the last run ended.
fresh_chain() {
  local cmd="$1"
  remove_jumps "$cmd" > /dev/null
  "$cmd" -F OPENHYDRA 2>/dev/null || true
  "$cmd" -X OPENHYDRA 2>/dev/null || true
  # Still there (another chain jumps to it): reuse it, flushed, rather than fail.
  "$cmd" -N OPENHYDRA 2>/dev/null || "$cmd" -F OPENHYDRA
}

# ── Argument handling ─────────────────────────────────────────────────────────
ACTION="${1:-apply}"
case "$ACTION" in
  --check|-c)
    info "Current iptables INPUT chain:"
    iptables -L INPUT -n -v --line-numbers
    echo
    info "OpenHydra IPv4 chain (if present):"
    iptables -L OPENHYDRA -n -v --line-numbers 2>/dev/null || warn "Chain OPENHYDRA not found"
    echo
    info "OpenHydra IPv6 chain (if present):"
    ip6tables -L OPENHYDRA -n -v --line-numbers 2>/dev/null || warn "IPv6 chain OPENHYDRA not found"
    echo
    info "IPv6 INPUT default policy:"
    ip6tables -L INPUT -n | head -1
    echo
    info "Relevant sysctl values:"
    for key in \
      net.ipv4.tcp_syncookies \
      net.ipv4.tcp_max_syn_backlog \
      net.ipv4.conf.all.rp_filter \
      net.ipv4.conf.all.accept_redirects \
      net.ipv4.conf.all.send_redirects \
      net.ipv4.tcp_fin_timeout \
      net.ipv4.tcp_keepalive_time \
      net.core.somaxconn \
      net.netfilter.nf_conntrack_max \
      net.netfilter.nf_conntrack_buckets \
      net.netfilter.nf_conntrack_count \
      net.netfilter.nf_conntrack_tcp_timeout_established; do
      printf "  %-45s = %s\n" "$key" "$(sysctl -n "$key" 2>/dev/null || echo 'n/a')"
    done
    exit 0
    ;;
  --flush|-f)
    info "Removing OpenHydra iptables rules..."
    # Open IPv6 first: whatever fails below, it is not left dropping everything.
    ip6tables -P INPUT ACCEPT && info "Reset IPv6 INPUT policy to ACCEPT"
    n=$(remove_jumps iptables); info "Removed $n IPv4 jump rule(s)"
    iptables -F OPENHYDRA 2>/dev/null && info "Flushed IPv4 OPENHYDRA chain" || warn "IPv4 chain not present"
    iptables -X OPENHYDRA 2>/dev/null && info "Deleted IPv4 OPENHYDRA chain" || true
    n=$(remove_jumps ip6tables); info "Removed $n IPv6 jump rule(s)"
    ip6tables -F OPENHYDRA 2>/dev/null && info "Flushed IPv6 OPENHYDRA chain" || warn "IPv6 chain not present"
    ip6tables -X OPENHYDRA 2>/dev/null && info "Deleted IPv6 OPENHYDRA chain" || true
    info "Done. Kernel sysctl values are NOT reverted (persistent via /etc/sysctl.d/)."
    exit 0
    ;;
  apply|"")
    : # fall through to main logic
    ;;
  *)
    fatal "Unknown argument: $ACTION  (use --check, --flush, or no argument to apply)"
    ;;
esac

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — Kernel TCP hardening via sysctl
# ─────────────────────────────────────────────────────────────────────────────
info "Applying sysctl TCP hardening..."

SYSCTL_CONF=/etc/sysctl.d/60-openhydra.conf
cat > "$SYSCTL_CONF" <<'SYSCTL'
# OpenHydra TCP hardening — applied by ops/network_limits.sh
# Do not edit manually; re-run the script to update.

# SYN cookie protection against SYN flood attacks
net.ipv4.tcp_syncookies = 1

# Increase SYN backlog to handle connection bursts during peer storms
net.ipv4.tcp_max_syn_backlog = 4096

# Reverse path filtering — drop packets with spoofed source IPs
net.ipv4.conf.all.rp_filter = 1
net.ipv4.conf.default.rp_filter = 1

# Do not accept or send ICMP redirects (prevents routing attacks)
net.ipv4.conf.all.accept_redirects = 0
net.ipv4.conf.all.send_redirects = 0
net.ipv4.conf.default.accept_redirects = 0

# Shorten FIN_WAIT_2 timeout to reclaim sockets faster
net.ipv4.tcp_fin_timeout = 20

# Keepalive: detect dead connections after 10 min (default 2 h)
net.ipv4.tcp_keepalive_time = 600
net.ipv4.tcp_keepalive_intvl = 30
net.ipv4.tcp_keepalive_probes = 5

# Increase listen() backlog for libp2p under load
net.core.somaxconn = 1024

# Allow TIME_WAIT socket reuse for fast port recycling
net.ipv4.tcp_tw_reuse = 1
SYSCTL

sysctl -p "$SYSCTL_CONF" > /dev/null
info "sysctl values applied and persisted to $SYSCTL_CONF"

# ── Connection tracking table ─────────────────────────────────────────────────
# Every TCP connection and QUIC flow to 4001 is a conntrack entry (connlimit counts them there), and
# when the table is full the kernel drops new flows from everyone. The kernel sizes it from RAM: on a
# 1 GB box that is 65,536 entries, which the per-address limits as first raised (1,800 TCP + 1,800 QUIC
# = 3,600 flows per IPv4) let about 18 addresses fill (second adversarial review, 29 Nov; now 600 + 600). Sized here:
#   262,144 entries x about 350 bytes (struct nf_conn with its extensions, x86_64) = about 90 MB of
#   kernel memory, only when full. The box has 1 GB: the bootstrap is capped at 850 MB (MemoryMax)
#   and held about 660 MB at 1,500 users (load runs, 27 Nov), so a full table fits beside a busy
#   bootstrap but not much more; 4x the default, 72 full addresses' worth, each of which takes four
#   minutes to fill at the new-flow rate below. Honest load is far below it: the bootstrap holds at
#   most 2,048 incoming connections in all (behaviour.rs, measured 30 Nov).
#   Buckets: a quarter of the entries (65,536 x 8 bytes = 512 KB), so a lookup walks about 4.
#   Established TCP entries for peers that vanished without a FIN (a NAT that dropped them) were
#   kept 5 days (the default, 432,000 s); 2 hours is far past anything libp2p leaves idle (its pings
#   keep a live connection's entry fresh).
CONNTRACK_CONF=/etc/sysctl.d/61-openhydra-conntrack.conf
cat > "$CONNTRACK_CONF" <<'SYSCTL'
# OpenHydra conntrack sizing — applied by ops/network_limits.sh (see the arithmetic there).
net.netfilter.nf_conntrack_max = 262144
net.netfilter.nf_conntrack_buckets = 65536
net.netfilter.nf_conntrack_tcp_timeout_established = 7200
SYSCTL
# The sizing above applies at boot only if the module is loaded before systemd-sysctl runs: nothing
# loaded it, so a rebooted box came back with the kernel's default (EU ran on 8,192 entries; M4b,
# 19 Dec 2026). Load it at boot, with the bucket count as a module option (22 Dec 2026).
cat > /etc/modules-load.d/openhydra-conntrack.conf <<'MODS'
# OpenHydra (ops/network_limits.sh): load connection tracking at boot, so the nf_conntrack sysctls in
# /etc/sysctl.d/61-openhydra-conntrack.conf apply (systemd-sysctl runs after modules-load).
nf_conntrack
MODS
cat > /etc/modprobe.d/openhydra-conntrack.conf <<'MODS'
# OpenHydra (ops/network_limits.sh): hash buckets for a 262,144-entry table (4 entries a bucket).
options nf_conntrack hashsize=65536
MODS
# The keys exist once the module is loaded (the rules below load it too, but after this).
modprobe nf_conntrack 2>/dev/null || true
# A module already loaded keeps its bucket count until changed here (the module option applies at load).
echo 65536 > /sys/module/nf_conntrack/parameters/hashsize 2>/dev/null || true
if sysctl -p "$CONNTRACK_CONF" > /dev/null; then
  info "conntrack sized (max 262144, buckets 65536) and persisted to $CONNTRACK_CONF"
else
  warn "conntrack sysctls not applied (module not loaded?); they apply at the next boot from $CONNTRACK_CONF"
fi

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — iptables: IPv4 OPENHYDRA chain
# ─────────────────────────────────────────────────────────────────────────────
info "Setting up IPv4 iptables OPENHYDRA chain..."

# A dedicated chain, so rules are easy to audit and flush (any old one removed first).
fresh_chain iptables

# ── 2a. Always allow established / related traffic ────────────────────────────
iptables -A OPENHYDRA -m state --state ESTABLISHED,RELATED -j ACCEPT

# ── 2b. SSH (port 22) — always allow ─────────────────────────────────────────
iptables -A OPENHYDRA -p tcp --dport 22 -j ACCEPT
info "SSH (22): ALLOW all"

# ── 2c. Port 4001 — libp2p (Kademlia DHT + Circuit Relay + QUIC) ─────────────
# TCP: Kademlia, relay circuits, direct TCP connections.
# UDP: QUIC transport, AutoNAT probing, DCUtR hole-punching.
#
# Audit 4.2: cap connections PER SOURCE IP so a single host cannot exhaust
# relay circuit / connection slots (the single-host half of the Sybil DoS
# in bootstrap_bin.rs relay limits). connlimit bounds concurrent flows;
# hashlimit bounds the new-connection rate. Defaults are generous — a
# legitimate peer opens only a handful of connections — and env-tunable.
# IPv4: carrier-grade NAT puts many homes behind one address (load test L3, 31 Oct: 300 users behind
# one address, 256 let 56% connect). A user holds about 3 connections to a bootstrap (load runs, Oct),
# so 768 fitted only about 256 users behind one address; for about 600: 600 x 3 = 1,800
# (adversarial review 29 Nov; bootstrap scaling plan #6, starting values). TCP and QUIC are counted
# apart, each against its own limit, so this is generous for either. The bootstrap's own
# per-address cap (ip_limits::IpLimitsConfig::BOOTSTRAP) must be as high, or it binds first.
# 30 Nov: the bootstrap itself now allows 512 per IPv4 (a quarter of the 2,048 it was measured to
# hold); the firewall sits just above it so the bootstrap refuses first, with a proper close.
OH_TCP_CONNLIMIT="${OH_TCP_CONNLIMIT:-600}"  # max concurrent TCP conns / src IPv4
OH_UDP_CONNLIMIT="${OH_UDP_CONNLIMIT:-600}"  # max concurrent QUIC flows / src IPv4
# IPv6: a /64 is one home or host (the bootstrap allows 32 per /64; L2 passed).
OH_TCP6_CONNLIMIT="${OH_TCP6_CONNLIMIT:-64}" # max concurrent TCP conns / src /64
OH_UDP6_CONNLIMIT="${OH_UDP6_CONNLIMIT:-256}" # max concurrent QUIC flows / src /64 (22 Dec 2026: was 64;
#   an answered flow lingers 120 s in conntrack, and an office, campus or shared-hosting /64 with
#   30-60 devices reached 64; 256 stays above twice the bootstrap's own 32 per /64. M4b §4-5)
# New connections (TCP) and new flows (QUIC) per source. IPv4: a carrier-NAT address carries many
# homes, each opening a few connections and redialling after a drop (load test L3, 27 Nov: at 1 a
# second after 120, 300 users behind one address had 15,650 connection attempts dropped and 9% of
# their requests failed). IPv6: a /64 is one home or host. Starting values, like the limits above.
#   IPv4: 15 a second, 600 at once. After a bootstrap restart the ~600 users of one carrier-NAT
#   address (600 x 3 = 1,800 connections) reconnect over about 80 s (600 at once, then 15 a second;
#   agents redial with backoff over minutes anyway). It was 10 a second with a burst of 1,800 and a
#   5 s table expiry: a source that paused 5 s got its whole burst back, so one address could open
#   about 360 connections a second in bursts (second adversarial review, 29 Nov).
#   IPv6: TCP 1 a second, 60 at once, per /64. QUIC (22 Dec 2026, was the same): 5 a second, 120 at
#   once: the bootstraps ran 100 a minute (burst 20), and 60 carried only ~15 devices of one /64
#   dialling at the plan's peak; 300 carries ~75, or a router reboot of 100 devices within a minute
#   (M4b §5). The /64 stays the key: a /64 is cheaper to get than an IPv4 address.
OH_NEWCONN_RATE="${OH_NEWCONN_RATE:-900/min}"   # new TCP conns / src IPv4
OH_NEWCONN_BURST="${OH_NEWCONN_BURST:-600}"
OH_NEWCONN6_RATE="${OH_NEWCONN6_RATE:-60/min}"  # new TCP conns / src /64
OH_NEWCONN6_BURST="${OH_NEWCONN6_BURST:-60}"
# QUIC: the same, per new UDP flow (one per QUIC connection; QUIC wasn't rate-limited at all). Only
# a flow's packets before the bootstrap first answers count (conntrack NEW); a client may send a few
# Initials then, which the burst covers. Data on an answered flow is never limited.
OH_NEWFLOW_RATE="${OH_NEWFLOW_RATE:-900/min}"   # new QUIC flows / src IPv4
OH_NEWFLOW_BURST="${OH_NEWFLOW_BURST:-600}"
OH_NEWFLOW6_RATE="${OH_NEWFLOW6_RATE:-300/min}"  # new QUIC flows / src /64
OH_NEWFLOW6_BURST="${OH_NEWFLOW6_BURST:-120}"
# The rate tables themselves (one entry per source address, or per /64). Every SYN makes or renews an
# entry, spoofed ones too, and when the table is full a SYN from a source not in it is dropped: a
# spoofed SYN flood from random addresses could fill it and lock honest new peers out (adversarial
# review 29 Nov). An entry lasts OH_HTABLE_EXPIRE_MS after its source's last new connection, and
# then the source starts again with a full burst, so the expiry must be at least the time the bucket
# takes to refill from empty (burst / rate: 600 / 15 = 40 s for IPv4, 60 / 1 = 60 s for IPv6), or a
# source that pauses gets its burst back early: the 5 s it was let one address open ~360 TCP
# connections a second in bursts (second adversarial review, 29 Nov). 60 s covers both. The cost:
# the table holds what arrives in 60 s, so 65,536 entries absorb about 1,100 spoofed sources a
# second before a SYN (or QUIC Initial) from a source not in it is dropped (each entry is a couple of
# hundred bytes: about 13 MB per table at worst, four tables). SYN cookies and the conntrack sizing
# above carry a bigger spoofed flood. Explicit, so the box's memory size doesn't decide them.
OH_HTABLE_SIZE="${OH_HTABLE_SIZE:-16384}"       # hash buckets
OH_HTABLE_MAX="${OH_HTABLE_MAX:-65536}"         # entries at most
OH_HTABLE_EXPIRE_MS="${OH_HTABLE_EXPIRE_MS:-60000}"

# Reject excess concurrent TCP connections from one IP (/32).
iptables -A OPENHYDRA -p tcp --dport 4001 \
  -m connlimit --connlimit-above "$OH_TCP_CONNLIMIT" --connlimit-mask 32 \
  -j REJECT --reject-with tcp-reset
# Rate-limit NEW TCP connections per IP (SYN only — doesn't touch in-flight data).
iptables -A OPENHYDRA -p tcp --dport 4001 --syn \
  -m hashlimit --hashlimit-name oh4001tcp --hashlimit-mode srcip \
  --hashlimit-above "$OH_NEWCONN_RATE" --hashlimit-burst "$OH_NEWCONN_BURST" \
  --hashlimit-htable-size "$OH_HTABLE_SIZE" --hashlimit-htable-max "$OH_HTABLE_MAX" \
  --hashlimit-htable-expire "$OH_HTABLE_EXPIRE_MS" \
  -j DROP
iptables -A OPENHYDRA -p tcp --dport 4001 -j ACCEPT
# QUIC/UDP: cap concurrent flows per IP via UDP conntrack, and new flows' rate (see
# OH_NEWFLOW_RATE). We deliberately do NOT rate-limit UDP data packets on an answered flow (those
# are ESTABLISHED and accepted above) — that would throttle active inference traffic (a single
# circuit is ~200 pkt/s at 15 TPS).
iptables -A OPENHYDRA -p udp --dport 4001 \
  -m connlimit --connlimit-above "$OH_UDP_CONNLIMIT" --connlimit-mask 32 \
  -j DROP
iptables -A OPENHYDRA -p udp --dport 4001 -m conntrack --ctstate NEW \
  -m hashlimit --hashlimit-name oh4001udp --hashlimit-mode srcip \
  --hashlimit-above "$OH_NEWFLOW_RATE" --hashlimit-burst "$OH_NEWFLOW_BURST" \
  --hashlimit-htable-size "$OH_HTABLE_SIZE" --hashlimit-htable-max "$OH_HTABLE_MAX" \
  --hashlimit-htable-expire "$OH_HTABLE_EXPIRE_MS" \
  -j DROP
iptables -A OPENHYDRA -p udp --dport 4001 -j ACCEPT
info "Port 4001 (libp2p): per-IP caps — TCP concurrent=$OH_TCP_CONNLIMIT new=$OH_NEWCONN_RATE (burst $OH_NEWCONN_BURST), UDP concurrent=$OH_UDP_CONNLIMIT new=$OH_NEWFLOW_RATE (burst $OH_NEWFLOW_BURST)"

# ── 2d. ICMP rate limiting ────────────────────────────────────────────────────
iptables -A OPENHYDRA -p icmp \
  -m limit --limit 5/second --limit-burst 10 \
  -j ACCEPT
iptables -A OPENHYDRA -p icmp -j DROP
info "ICMP: rate-limited to 5/s (burst 10), excess dropped"

# ── 2e. Loopback — always allow ──────────────────────────────────────────────
iptables -A OPENHYDRA -i lo -j ACCEPT

# ── 2f. Jump INPUT → OPENHYDRA ───────────────────────────────────────────────
iptables -I INPUT 1 -j OPENHYDRA
info "IPv4 OPENHYDRA chain inserted at INPUT position 1"

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — ip6tables: IPv6 OPENHYDRA chain
# ─────────────────────────────────────────────────────────────────────────────
info "Setting up IPv6 ip6tables OPENHYDRA chain..."

# Open until the chain is complete (policy DROP is set last): a run that stops part-way through must
# not leave IPv6 dropping everything, SSH included, behind an empty chain.
ip6tables -P INPUT ACCEPT
fresh_chain ip6tables

# ── 3a. Always allow established / related traffic ────────────────────────────
ip6tables -A OPENHYDRA -m state --state ESTABLISHED,RELATED -j ACCEPT

# ── 3b. SSH (port 22) ────────────────────────────────────────────────────────
ip6tables -A OPENHYDRA -p tcp --dport 22 -j ACCEPT

# ── 3c. Port 4001 — libp2p (TCP + UDP) ───────────────────────────────────────
# Audit 4.2: per-source caps. For IPv6 a single host typically controls an
# entire /64, so limit per /64 (mask 64) rather than per /128 — otherwise an
# attacker just rotates addresses within their own prefix.
ip6tables -A OPENHYDRA -p tcp --dport 4001 \
  -m connlimit --connlimit-above "$OH_TCP6_CONNLIMIT" --connlimit-mask 64 \
  -j REJECT --reject-with tcp-reset
ip6tables -A OPENHYDRA -p tcp --dport 4001 --syn \
  -m hashlimit --hashlimit-name oh4001tcp6 --hashlimit-mode srcip \
  --hashlimit-srcmask 64 \
  --hashlimit-above "$OH_NEWCONN6_RATE" --hashlimit-burst "$OH_NEWCONN6_BURST" \
  --hashlimit-htable-size "$OH_HTABLE_SIZE" --hashlimit-htable-max "$OH_HTABLE_MAX" \
  --hashlimit-htable-expire "$OH_HTABLE_EXPIRE_MS" \
  -j DROP
ip6tables -A OPENHYDRA -p tcp --dport 4001 -j ACCEPT
ip6tables -A OPENHYDRA -p udp --dport 4001 \
  -m connlimit --connlimit-above "$OH_UDP6_CONNLIMIT" --connlimit-mask 64 \
  -j DROP
ip6tables -A OPENHYDRA -p udp --dport 4001 -m conntrack --ctstate NEW \
  -m hashlimit --hashlimit-name oh4001udp6 --hashlimit-mode srcip \
  --hashlimit-srcmask 64 \
  --hashlimit-above "$OH_NEWFLOW6_RATE" --hashlimit-burst "$OH_NEWFLOW6_BURST" \
  --hashlimit-htable-size "$OH_HTABLE_SIZE" --hashlimit-htable-max "$OH_HTABLE_MAX" \
  --hashlimit-htable-expire "$OH_HTABLE_EXPIRE_MS" \
  -j DROP
ip6tables -A OPENHYDRA -p udp --dport 4001 -j ACCEPT

# ── 3d. ICMPv6 — MUST allow fully (NDP, path MTU discovery) ──────────────────
# Unlike IPv4 ICMP, ICMPv6 carries Neighbor Discovery Protocol messages.
# Dropping NDP breaks IPv6 connectivity entirely.
ip6tables -A OPENHYDRA -p icmpv6 -j ACCEPT

# ── 3e. Loopback ─────────────────────────────────────────────────────────────
ip6tables -A OPENHYDRA -i lo -j ACCEPT

# ── 3f. Jump INPUT → OPENHYDRA + set default DROP ────────────────────────────
ip6tables -I INPUT 1 -j OPENHYDRA
ip6tables -P INPUT DROP
info "IPv6 OPENHYDRA chain applied, default INPUT policy DROP"

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — Persist rules across reboots
# ─────────────────────────────────────────────────────────────────────────────
if command -v netfilter-persistent &>/dev/null; then
  netfilter-persistent save
  info "Rules persisted via netfilter-persistent"
elif command -v iptables-save &>/dev/null; then
  RULES_FILE=/etc/iptables/rules.v4
  RULES6_FILE=/etc/iptables/rules.v6
  mkdir -p /etc/iptables
  iptables-save > "$RULES_FILE"
  ip6tables-save > "$RULES6_FILE"
  info "IPv4 rules saved to $RULES_FILE"
  info "IPv6 rules saved to $RULES6_FILE"
  warn "Install 'iptables-persistent' to auto-restore on reboot: apt install iptables-persistent"
else
  warn "Cannot auto-persist rules. Run 'iptables-save > /etc/iptables/rules.v4' manually."
fi

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — Summary
# ─────────────────────────────────────────────────────────────────────────────
echo
info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
info "OpenHydra network limits applied successfully."
info ""
info "  Layer 1: Linode Cloud Firewall (configure separately in Cloud Manager)"
info "  Layer 2: iptables + ip6tables OPENHYDRA chain — active now ✓"
info "  Layer 3: libp2p Noise (TCP) + TLS 1.3 (QUIC) encryption ✓"
info ""
info "  IPv4: SSH(22) + libp2p TCP+UDP(4001) + ICMP + loopback"
info "  IPv6: SSH(22) + libp2p TCP+UDP(4001) + ICMPv6 + loopback, default DROP"
info ""
info "To verify: sudo bash ops/network_limits.sh --check"
info "To remove: sudo bash ops/network_limits.sh --flush"
info "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
