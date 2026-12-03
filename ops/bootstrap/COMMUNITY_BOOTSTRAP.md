# Run a community bootstrap

A bootstrap is a node other OpenHydra nodes start from. It finds peers for them (the DHT), passes
announcements between them (gossip), and keeps a list of the models on offer and who serves them
(the registry), so a node can look a model up without asking the whole network. OpenHydra runs a few;
anyone can run another, and the more there are, the less the network depends on any one of them.

This guide sets up a **directory-only** bootstrap (`--no-relay`): it does all of the above but carries
no one's traffic. An ordinary bootstrap is also a relay: nodes behind home routers reach each other
through it, and every request and reply between them passes through your machine and your bandwidth.
A directory-only one never does that, which is why it is the one we suggest you run.

> `--no-relay` is in the source from 1 December 2026; it is not in a release yet.

## What you need

- A machine with a **public IP address** that stays the same. A small VPS (1 vCPU, 1 GB of RAM) is
  enough. It accepts at most 2,048 connections at once. Measured with the relay on, a bootstrap used
  about 660 MB at 1,500 users; a directory-only one does less work, but hasn't been measured. Linux is
  what we test on.
- **Port 4001 open** for TCP and UDP (QUIC), on the machine's firewall and, on a cloud provider, in
  its security group or firewall rules too (a separate setting). With `ufw`:

  ```bash
  sudo ufw allow 4001/tcp
  ```

  ```bash
  sudo ufw allow 4001/udp
  ```

- To build it: `git`, Rust 1.88 or newer (`rustup` installs it), and a C compiler with `make` (on
  Debian or Ubuntu, `sudo apt install build-essential`): on Linux it builds its memory allocator
  (jemalloc) from C. Building takes more than 1 GB of RAM; on a 1 GB machine, build on another Linux
  machine of the same architecture and copy the binary over.

## The two commands

Get the source and build it:

```bash
git clone https://github.com/samtroberts/openhydra && cd openhydra && cargo build --release -p openhydra-network --bin openhydra-bootstrap
```

Run it:

```bash
./target/release/openhydra-bootstrap --no-relay --identity ./bootstrap.key --state-dir ./state
```

The first run creates its identity key (`bootstrap.key`, readable only by you) and prints its
**peer ID** in the first lines of its log (`bootstrap node starting peer_id=12D3KooW…`). It listens on
port 4001 over TCP and QUIC, IPv4 and IPv6.

**If the machine has no IPv6** (turned off in the kernel), tell it to listen on IPv4 only, or it may
fail to start:

```bash
./target/release/openhydra-bootstrap --no-relay --identity ./bootstrap.key --state-dir ./state --listen /ip4/0.0.0.0/tcp/4001 --listen /ip4/0.0.0.0/udp/4001/quic-v1
```

**If the machine sits behind the provider's NAT** (AWS, Google Cloud and the like give the machine a
private address and map a public one onto it), also tell it the addresses others reach it at, one
`--external` for each transport and family you have:

```bash
./target/release/openhydra-bootstrap --no-relay --identity ./bootstrap.key --state-dir ./state --external /ip4/YOUR.PUBLIC.IP/tcp/4001 --external /ip4/YOUR.PUBLIC.IP/udp/4001/quic-v1
```

(Add `/ip6/…/tcp/4001` and `/ip6/…/udp/4001/quic-v1` the same way if it has IPv6.) A VPS whose public
address is on its own network interface needs none of this: the bootstrap finds those addresses
itself.

Its full address, the one people add, is your IP, the port and the peer ID together:

```
/ip4/YOUR.PUBLIC.IP/tcp/4001/p2p/12D3KooW…
```

## Using it

- **The app:** Settings → Network → Bootstrap peers: add the address on a line of its own, next to the
  ones already there.
- **The agent:** pass it with `--bootstrap` (repeatable), before the role, next to OpenHydra's
  bootstraps, for example
  `openhydra-agent --bootstrap /ip4/YOUR.PUBLIC.IP/tcp/4001/p2p/12D3KooW… --bootstrap <an OpenHydra bootstrap> serve`.

A node uses the nearest bootstrap it is given and moves to the next if that one goes away, so list
yours alongside the others, not instead of them. Three more things to know:

- **No relay here.** Reaching a provider behind a home router takes a relay. An agent whose
  bootstraps are all community ones is taken for a private deployment and uses none of OpenHydra's
  relays, so it can find such providers but not reach them; give it `--public-relays on` (before the
  role) to use OpenHydra's relays too. The app, and an agent that lists an OpenHydra bootstrap, do so
  already.
- **Your list holds only the providers connected to your bootstrap.** OpenHydra's bootstraps share
  their lists with each other; a community bootstrap isn't part of that until both sides add each other
  as `--peer`, which is a decision for each side to make.
- **When it is busy** (over `--soft-max-incoming` connections, 1,433 by default) it turns away new
  nodes that don't announce models, and their apps move on to their next-nearest bootstrap. Providers
  that announce to it are kept. You don't need to do anything.

## Keeping it running

Run it as a service so it comes back after a crash or a reboot. The unit in this folder,
[`libp2p-bootstrap.service`](libp2p-bootstrap.service), is a starting point. It expects:

- a system user `openhydra` (`sudo useradd --system --home /opt/openhydra --shell /usr/sbin/nologin openhydra`);
- the binary at `/opt/openhydra/bin/openhydra-bootstrap`;
- the identity key at `/opt/openhydra/.libp2p_identity.key`, owned by `openhydra` and readable only by
  it (move your `bootstrap.key` there and `sudo chown openhydra: …`; the unit can't read files in home
  folders);
- the state folder from systemd (`StateDirectory=`), so leave `--state-dir` out of it.

Add `--no-relay` (and any `--listen` or `--external` lines from above) to its `ExecStart`, then
`sudo systemctl daemon-reload` and `sudo systemctl enable --now libp2p-bootstrap`. The state folder
keeps which providers it has seen, so a restart doesn't treat every provider as new.

To watch it, add `--metrics-bind 127.0.0.1:9100` and read `http://127.0.0.1:9100`: connections, the
registry's size (`registry_providers`), and how many new connections it turned away when busy
(`shed`). Only a loopback address is accepted.

## Your key

The identity key **is** the bootstrap's address: keep a copy somewhere safe. If it is lost, a new one
means a new address, and everyone using yours has to change it. If it is stolen, someone else can
pose as your bootstrap: make a new key and tell your users the new address.

## Updating

Pull the source (`git pull`), build again, and restart. Keep the identity key and the state folder.

## What it costs you

- **Bandwidth:** announcements and lookups only, small JSON messages; no inference traffic.
- **Memory:** a few hundred MB at a thousand or so users (see above).
- **Privacy:** it sees which nodes connect to it and their IP addresses, the public announcements of
  the models they serve, and which models nodes look up. It never sees prompts or replies.
