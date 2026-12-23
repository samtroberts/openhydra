# OpenHydra — Architecture

> A pure-Rust, engine-agnostic peer-to-peer protocol for discovering, routing, verifying,
> and settling AI inference across untrusted machines. OpenHydra does **not** ship an
> inference engine — it wraps the engines you already run (Ollama, llama.cpp, vLLM, LM
> Studio, Exo, ComfyUI, hosted APIs) and turns your machine into a node on an open
> inference network. One binary, `openhydra-agent`, is the whole system.

This document describes the codebase as it exists on `main`. It is written for contributors
and operators. The **formal protocol specification** lives in `docs/protocol.md` (the code
references its section numbers, e.g. "§4 canonical id", "§5 routing", "§6 receipts",
"§7 verify"); this document is the *implementation* companion to that spec.

---

## 1. Design philosophy

Five decisions shape everything below.

1. **Bring-your-own-engine (BYO-engine).** OpenHydra is a *protocol*, not an engine. It never
   loads a model or owns a tensor. It speaks the OpenAI wire format to external engines over
   their local HTTP APIs and forwards those requests across the network. This is the result of
   the **2026-06-14 pivot** away from an in-process, Python/sharding inference stack toward a
   thin, pure-Rust coordination layer. (The request stream keeps its pre-pivot name,
   `/openhydra/tensor/1.0.0` — see §4.5 — but the request path is engine-agnostic proxying.)

2. **One binary, two roles.** `openhydra-agent` runs as either a **provider** (`provide` —
   wraps a local engine and offers it to the network) or a **gateway** (`serve` — exposes an
   OpenAI-compatible HTTP endpoint that routes requests out to providers). Same binary, same
   swarm, selected by subcommand.

3. **A pure core with an async shell.** All protocol logic — canonical model identity, the
   routing ranker, co-signed receipts, verification policy, the ledger, cryptographic agility —
   lives in `openhydra-protocol`, a crate with **no async runtime, no libp2p, no FFI**. The
   `network` crate is the async/libp2p shell that wires that pure core into a live swarm. This
   boundary means the protocol is unit-testable without standing up a network.

4. **Economic security without a token.** Trust is earned and metered, not bought. Every served
   request produces a **co-signed receipt**; providers accrue **earned reputation**; a
   **give-to-get credit** throttle rate-limits freeloaders; **redundant execution** audits catch
   liars. There is no coin — settlement is designed for fiat/off-chain.

5. **Cryptographic agility from day one.** Identities are Ed25519 today, but every signed wire
   format carries a versioned algorithm discriminant (`crypto_agility`), so a post-quantum
   migration is a protocol version bump, not a rewrite.

---

## 2. Repository layout

```
openhydra/
├── Cargo.toml                 # workspace: members = [network, protocol, agent]
├── network/                   # async libp2p shell (transport, DHT, relay, NAT, proxy)
├── protocol/                  # pure synchronous protocol core (id, router, receipts, verify…)
├── agent/                     # the openhydra-agent binary: provider + gateway roles + adapters
├── desktop/                   # Tauri v2 desktop app (standalone workspace) + engine installer
│   ├── src-tauri/             #   Rust backend (installer.rs, hostinfo.rs, main.rs)
│   └── ui/                    #   vanilla HTML/CSS/JS frontend
├── docs/                      # protocol.md + implementation plans (LOCAL / gitignored)
├── ops/                       # bootstrap deploy scripts, benchmarks
├── .github/workflows/         # release.yml (tag → build → sign/notarize → R2 → dl.openhydra.co)
└── benchmarks/, scripts/, tests/
```

The **three-crate Rust workspace** (`network`, `protocol`, `agent`) shares one lockfile. The
**desktop app is a separate workspace** on purpose: Tauri's GUI dependency tree is large and
GUI-only, so keeping it out of the root keeps the core protocol builds and CI lean. The desktop
crate path-depends on `openhydra-agent` as a *library* (for engine detection) and ships the
compiled `openhydra-agent` binary as a **sidecar** it supervises.

---

## 3. The four layers at a glance

```
┌──────────────────────────────────────────────────────────────────────┐
│  desktop/  — Tauri v2 GUI + one-click engine installer + host panel    │
│             (bundles & supervises the openhydra-agent sidecar)         │
├──────────────────────────────────────────────────────────────────────┤
│  agent/    — the openhydra-agent binary                                │
│   • roles:   provide (wrap an engine)  |  serve (OpenAI gateway)        │
│   • adapters: ollama, openai-compat, anthropic, gemini, llama.cpp,     │
│               exo, comfyui, embeddings   (+ tool/function calling)      │
│   • policy:  AUP, rate-limit, BYOK, receipts, reputation, metrics      │
├──────────────────────────────────────────────────────────────────────┤
│  network/  — async libp2p shell (Tokio)                                │
│   • transport: QUIC + TCP on :4001 · Kademlia DHT · Circuit Relay v2   │
│   • NAT:      DCUtR hole-punch · AutoNAT v2 · UPnP/NAT-PMP · PCP (v6)   │
│   • discovery: gossip announces · bootstrap registries · mDNS          │
│   • proxy:    request/response forwarding over /openhydra/tensor/1.0.0 │
├──────────────────────────────────────────────────────────────────────┤
│  protocol/ — pure synchronous core (no async, no libp2p, no FFI)       │
│   • model_id · router · receipts · credit · verify · store · crypto    │
└──────────────────────────────────────────────────────────────────────┘
                         │ depends on ▲ (re-exported at network's root)
```

`network` re-exports `openhydra_protocol::{model_id, receipts, router, store, verify}` at its own
root so call sites read `crate::router::…` — the network crate is literally "the async shell
around the pure core."

---

## 4. Networking layer — `network/`

The async, `rust-libp2p` transport shell. It owns the swarm, drives it through a **synchronous
handle** (`NetworkHandle`) that the agent host and the `openhydra-bootstrap` binary call, and
exposes an inbound queue of proxied requests.

### 4.1 Transport & swarm
- **Dual transport:** QUIC (`/udp/4001/quic-v1`) and TCP (`/tcp/4001`), dual-stack v4/v6.
  Patched copies of several libp2p crates (QUIC, mDNS, Kademlia, DCUtR, relay and others; the
  list is in the root `Cargo.toml`) are vendored under `network/patched-deps/` and consumed via a
  Cargo `[patch]`.
- `swarm.rs` / `behaviour.rs` assemble the libp2p `NetworkBehaviour`; `transport.rs` builds the
  transport stack; `event_loop.rs` (the heart) is the single-threaded swarm poll loop
  that reacts to every libp2p event and drives all the sub-protocols below.

### 4.2 Discovery — gossip announces + bootstrap registries + mDNS
- **Gossipsub announces** (`PROVIDER_ANNOUNCE`): since 1 Dec 2026 providers announce their
  signed, liveness-aware records (keyed by canonical model id) over a gossip topic only, not as
  DHT records. Records are signed and bound to a pubkey-derived peer id; ones that don't verify
  are dropped. Gossip alone is partial (a browse-list is *not* a liveness guarantee).
- **Bootstrap registries** (`registry.rs`, `/openhydra/registry/1.0.0`): each bootstrap keeps the
  verified records it hears, bounded and TTL-swept, and answers "who serves model X?"; a
  consumer's lookup asks its bootstraps and re-verifies every record before use.
- **Kademlia** (`/openhydra/kad/1.0.0`, `dht.rs`) is kept for peer routing; bootstraps store no
  model records (they refuse `PUT_RECORD` / `ADD_PROVIDER`).
- **mDNS** (`mdns.rs`): zero-config LAN discovery.
- `routing_cache.rs`: a persistent routing table so a node re-bootstraps fast after a restart.

### 4.3 NAT traversal (the hard part)
Home and hotspot nodes are behind NAT/CGNAT. The stack layers several escapes, coordinated in
`event_loop.rs`:
- **AutoNAT v2** (`nat.rs`): dial-back reachability probing; a node only promotes itself to a
  Kademlia *server* / relay once AutoNAT confirms it's publicly reachable.
- **Circuit Relay v2** (`relay.rs`): unreachable peers reserve a slot on a relay; requests flow
  relay → target until a direct path is punched.
- **DCUtR** hole-punching: upgrades a relayed connection to a direct one; IPv6-biased (a
  global v6 address often punches where v4 CGNAT won't).
- **UPnP / NAT-PMP**: opens the listen port on cooperative home routers.
- **PCP (RFC 6887)** (`pcp.rs`): explicit IPv6 firewall pinholing for CPEs that block unsolicited
  inbound v6 (home ACT/Airtel-style CPEs) so AutoNAT dial-back can succeed.
- **Roaming resilience**: a net-generation counter triggers re-bootstrap + provider re-announce
  on network change / wake, keeping the same stable peer id.

### 4.4 Identity
`identity.rs`: Ed25519 keypair, pinned to a file (`--identity <path>`; default
`~/.openhydra/…`). The libp2p peer id is derived from the public key; churning the key churns the
id, so operators pin it. (PQC migration is staged behind the `crypto_agility` registry.)

### 4.5 Request forwarding (the inference path)
When a gateway routes a request to a remote provider, it travels as a **request/response** over
the `/openhydra/tensor/1.0.0` stream (`proxy.rs`). Despite the legacy "tensor" name, the payload today is the engine request/
response (OpenAI-style JSON / streamed chunks), not raw tensors. `proxy.rs` selects the best
available connection (preferring a direct path over a relay once one exists);
`event_loop.rs` grace-closes a relay only after a direct path is confirmed, and sweeps leaked
pending forwards. Reads are bounded (`read_framed` alloc caps + per-peer stream caps) to resist
pre-auth memory abuse.

### 4.6 Legacy modules
The pre-pivot sharded-inference modules (`ring`, `batcher`, `sampler_bridge`, `tensor_stream`,
`dispatcher`, `forward_msg`, `ipc`) are gone from `network/src/`; only the stream's name remains.

### 4.7 The `openhydra-bootstrap` binary
`bootstrap_bin.rs` builds a headless, always-on relay/DHT-server node. Four are deployed —
`bootstrap-{us,eu,ap}.openhydra.co` + a DE/netcup node — on `:4001` dual-stack. New nodes join by
dialing one of these; release builds of the desktop app have them built in, and nodes on the
public network can refresh the list from a signed list on `dl.openhydra.co` (`--bootstrap-list-url`).

---

## 5. Protocol core — `protocol/`

Pure, synchronous, dependency-light. This is where the protocol's *rules* live, unit-tested
without a swarm.

- **`model_id.rs` (§4 — canonical identity).** Normalizes an engine's model reference (e.g.
  `qwen2.5:7b`, org-prefixed HF ids) into a canonical id + family, and resolves **equivalence**
  so a request for one name can match a provider announcing an equivalent one. This is what lets
  a heterogeneous fleet advertise "the same model."
- **`router.rs` (§5 — resolve → rank → route).** Given a canonical model id and the set of known
  providers, ranks candidates (liveness, load, reputation, capability, latency signals) and picks
  where to send a request. (A cache-affinity dimension is a planned addition.)
- **`receipts.rs` (§6 — co-signed receipts).** The settlement primitive: after a served request,
  consumer and provider **co-sign** a receipt attesting to what was served (model, token counts,
  timing). Receipts are the audit trail and the basis for reputation and (future) payment.
- **`credit.rs` — give-to-get.** A credit/throttle model: a node earns the right to *consume* by
  *providing*. Freeloaders hit a throttle; the small/free tier is supplied by give-to-get, while a
  paid frontier tier is a fast-follow (see the strategy docs).
- **`verify.rs` (§7 — verification policy).** Redundant-execution auditing: a fraction of requests
  are independently re-executed and compared to catch providers that return empty/echo-only or
  fabricated outputs (anti-laundering). Encodes the policy for *when* to re-verify and *what*
  counts as agreement.
- **`store.rs` — ledger.** Durable persistence (redb) for accepted receipts and earned reputation,
  survivable across restarts.
- **`crypto_agility.rs` (PQC0.1).** The algorithm registry: versioned wire discriminants so
  signatures/records can migrate algorithms by version, not by breaking change.

---

## 6. Agent layer — `agent/` (the `openhydra-agent` binary)

The host that ties the pure core to a live engine and the network. `main.rs` is the CLI:
global node flags (`--listen`, `--bootstrap`, `--identity`, `--status-bind`) then a subcommand.

### 6.1 Roles
- **`provide` (`provider.rs`).** Detects/selects a local engine, announces its models by gossip,
  and serves inbound requests: for each request it proxies to the engine, streams the response
  back over libp2p, produces a co-signed receipt, and updates reputation/credit. A bounded
  **worker pool** (`workpool.rs`) caps concurrent generations so one long request can't
  head-of-line-block the node; `autostart.rs` can start engines that support unattended launch
  (`ollama serve`, `lms server start`).
- **`serve` (`gateway.rs` + `serve.rs`).** An OpenAI-compatible HTTP/SSE gateway (default
  `127.0.0.1:16527`). It accepts `/v1/chat/completions`, `/v1/models`, etc., resolves the model,
  asks the router for a provider, forwards over the network (`consumer.rs` is the consumer-side
  request path), and streams the result back to the caller — with rich `openhydra` telemetry
  (discovery/RTT/serve timings) attached.

### 6.2 Engine adapters — `adapter.rs` + `adapters/`
A uniform `EngineAdapter` interface (`adapter.rs`) over every backend:
`ollama.rs`, `openai.rs` (the shared OpenAI-compatible path used by vLLM / LM Studio / llama.cpp
/ Exo), `anthropic.rs`, `gemini.rs`, `llama_cpp.rs`, `exo.rs`, `comfyui.rs`, `embeddings.rs`.
`detect.rs` probes which engines are live locally. `http.rs` provides the shared HTTP client
(`ReqwestClient`).

**Tool / function calling** is threaded through this layer end-to-end (the "Step-1 / A2" work):
`ChatRequest.tools` → gateway → provider → engine → `message.tool_calls` → a dedicated
`ServeChunk::ToolCalls` wire frame → `ServeSummary` → the gateway emits OpenAI-shaped
`tool_calls` + `finish_reason:"tool_calls"`. Text streams via an `on_delta` callback while tool
calls ride the terminal return value, so the streaming trait signature stays unchanged. Multi-turn
`ChatMessage` (tool results back in) is supported per adapter.

### 6.3 Policy & trust surfaces
- **`aup.rs`** — an acceptable-use-policy floor enforced at the gateway ingress.
- **`ratelimit.rs`** — gateway ingress DoS rate-limiting (per-source, XFF-aware).
- **`byok.rs`** — bring-your-own-key: a node can front hosted APIs (Anthropic/Gemini/OpenAI) using
  the caller's key (`X-Provider-Api-Key`) or its own env keys.
- **`receipt.rs`** — the agent-side receipt lifecycle (settlement is detached from the response
  path so it never adds latency).
- **`hardening.rs`** — process hardening (`zeroize`/`secrecy`/`mlock` of key material; PQC0.2).
- **`status.rs`** — a read-only introspection endpoint (`--status-bind`) exposing peers / DHT /
  swarm / transfer stats (this is what the desktop app's Network views read).
- **`metrics.rs` / `telemetry.rs`** — Prometheus surface + optional OTel span export.

---

## 7. Desktop app — `desktop/`

A Tauri v2 shell (standalone workspace) around the `openhydra-agent` **sidecar**, plus a
one-click **engine installer**. Frontend is vanilla HTML/CSS/JS in `ui/` (`index.html`, with the
screens in `ui/app/`) in the webview; backend is `src-tauri/`.

### 7.1 Backend commands (`src-tauri/main.rs`)
Tauri commands bridge the webview to the agent + host: `system_info`, `detect_engines_now`,
`installed_engines`, `install_plan`, `install_engine`, `run_engine`, `chat_completion`,
`gateway_health`, and settings. The heavy work always runs in `spawn_blocking` (a hard-won
lesson: `reqwest::blocking` must never be dropped on an async worker, or Tokio panics).

### 7.2 The engine installer (`installer.rs`, ~1.5k LOC)
A typed, recipe-driven installer with a **consent → live-progress → detect-refresh** flow:
- **`Recipe`** = `{ engine, summary, steps, health, verified }`. **`Step`** is `Run{program,args}`
  or `DownloadRun{url,filename}`. **`Health`** is `Http{url}` / `ProgramOnPath{program}` /
  `Manual{note}`.
- Progress streams to the UI as `install://progress` events: a **determinate** bar (%/speed/ETA)
  for downloads OpenHydra performs itself, and an **animated indeterminate** bar for vendor tools
  (brew/uv/git/pip) that manage their own download.
- **Per-OS recipes, verified against vendor docs.** On macOS: native signed `.dmg` apps for LM
  Studio, Exo, and ComfyUI (installed to `/Applications`, reusing one `install_dmg` path); Ollama
  via its official `install.sh`; llama.cpp via `brew`; **vLLM via the `vllm-metal` MLX plugin**
  (the CPU build-from-source does not compile on Apple Clang). Exo/ComfyUI additionally offer a
  headless **CLI variant** via a `Variant` toggle (source / comfy-cli). On Linux: `comfy-cli`,
  uv/Docker vLLM, source Exo, etc.
- **State model.** `installed_on_disk` detects an existing install *anywhere* — a CLI on PATH
  (incl. Homebrew dirs), a `/Applications` app bundle, a known venv (e.g. `~/.venv-vllm-metal`),
  or OpenHydra's own engines dir — not just its own folder, to avoid false negatives. The engine
  card is a three-state CTA: **Install** → **Run** (self-serving engines) → **Manage** (running).

### 7.3 Host panel (`hostinfo.rs`)
Probes CPU/chip, RAM, GPU/VRAM (macOS `sysctl`/`system_profiler`, Linux `/proc`+`nvidia-smi`/
`lspci`, Windows `wmic`), unified-memory aware, shown LM-Studio-style in the Engines header.

---

## 8. Data flow — the life of a request

```
  OpenAI client (curl / Cursor / Claude Code / the desktop Chat view)
        │  POST /v1/chat/completions  (model, messages, tools?, stream?)
        ▼
  serve  (gateway.rs)                      ── AUP + rate-limit + auth (optional API key)
        │  model_id::canonicalize → router::rank
        ▼
  network (consumer.rs → proxy)            ── registry/gossip discovery → pick provider → dial
        │  /openhydra/tensor/1.0.0  (direct if punched, else via relay)
        ▼
  provide (provider.rs)                    ── worker-pool slot
        │  EngineAdapter → local engine HTTP  (Ollama :11434 / OpenAI-compat :8000 / …)
        ▼
  engine  → streamed deltas + optional tool_calls
        ▲  ServeChunk stream (text deltas via on_delta; ToolCalls frame; Done+summary)
        │
  provider co-signs a Receipt ── ledger (store.rs) ── reputation/credit updated
        ▲
  gateway re-emits OpenAI-shaped SSE (content deltas, tool_calls, finish_reason)
        │  + `openhydra` telemetry block (discover/rtt/serve ms)
        ▼
  client
```

A fraction of requests are independently **re-executed** (`verify.rs`) and compared to keep
providers honest. Receipt settlement runs **off** the response path so it never adds latency.

---

## 9. Security & economic model

| Concern | Mechanism |
|---|---|
| **Identity** | Ed25519 keypair, pubkey-derived peer id, pinned to disk. PQC-ready via `crypto_agility` versioned discriminants. Key material hardened (`zeroize`/`secrecy`/`mlock`). |
| **Sybil / freeloading** | **Give-to-get credit** throttle (`credit.rs`) — earn consumption by providing. |
| **Provider honesty** | **Co-signed receipts** (`receipts.rs`) + **redundant-execution verification** (`verify.rs`); empty/echo-only/laundered outputs are rejected. |
| **Reputation** | Earned, persisted (`store.rs`), fed into the router's ranking. |
| **DoS** | Gateway ingress rate-limit (`ratelimit.rs`, XFF-rightmost), bounded pre-auth allocations, per-peer stream caps, worker-pool concurrency cap. |
| **Abuse** | Acceptable-use-policy floor (`aup.rs`) at ingress. |
| **DHT poisoning** | Records must verify against a pubkey-derived peer id; self-declared addrs are not auto-added to the routing table (Kad FilterBoth). |
| **Supply-chain / distribution** | macOS releases are **signed + notarized + stapled** (Developer ID); the OS signature check is the integrity gate for moving "latest" vendor installers. |

The design deliberately avoids a token: settlement is intended to be fiat / off-chain (Stripe
Connect + merchant-of-record is the reference payments architecture), so trust is *earned and
metered*, not purchased.

---

## 10. Build, test, release, ops

- **Workspace build.** `cargo build` at the root builds `network` + `protocol` + `agent`. The
  desktop app builds separately (`desktop/src-tauri`, its own lockfile) via `tauri build`.
- **Tests.** The pure `protocol` core is unit-tested without a swarm; the `agent` crate carries
  the tool-calling + adapter tests (~146); the desktop crate carries installer/hostinfo tests
  (~24). Live multi-node validation is done against real bootstraps + GPU boxes.
- **Release pipeline** (`.github/workflows/release.yml`). A pushed **version tag** (`vX.Y.Z`)
  triggers a per-OS build (macOS aarch64, Windows, Linux) → **sign + notarize** the macOS `.dmg`
  (via six `APPLE_*` repo secrets; hardened runtime + stapling) → `publish-r2` uploads artifacts
  to Cloudflare R2 → **dl.openhydra.co** (OS-detect download) and the auto-updater `latest.json`.
  A branch push does **not** release; only a tag does. (The updater uses a separate minisign
  `TAURI_SIGNING_*` key, independent of Apple signing.)
- **Bootstraps / ops.** Four always-on `openhydra-bootstrap` relay/DHT-server nodes
  (`bootstrap-{us,eu,ap}` + DE/netcup) on `:4001`. Deploy scripts live under `ops/`.

---

## 11. Module reference (quick index)

**`network/`** — `event_loop` (swarm poll loop) · `swarm`/`behaviour`/`transport` (libp2p
assembly) · `dht` (Kademlia) · `relay`/`nat`/`pcp` (NAT traversal) · `mdns` · `identity` ·
`routing_cache` · `registry`/`registry_proto` (bootstrap registries) · `proxy` (request
forwarding) · `punch`/`punch_retry`/`address_book`/`observe_dial`/`router_kind`/`tcp_guard`/
`ipv6_announce` (hole punching, 0.4.0) · `handle` (sync API) · `bootstrap_bin` (relay binary).

**`protocol/`** — `model_id` · `router` · `receipts` · `credit` · `verify` · `store` ·
`crypto_agility`.

**`agent/`** — `main` (CLI) · `provider` · `gateway`/`serve` · `consumer` · `adapter` +
`adapters/*` · `detect` · `autostart` · `workpool` · `aup` · `ratelimit` · `byok` · `receipt` ·
`hardening` · `status` · `metrics`/`telemetry` · `http`.

**`desktop/src-tauri/`** — `main` (Tauri commands) · `installer` (recipes/steps/health/progress) ·
`hostinfo` (host probe). Frontend: `desktop/ui/index.html` and the screens in `desktop/ui/app/`.

---

## 12. History & direction

- **Pre-2026-06-14:** an in-process, Python-backed sharded inference stack (MLX/ring, tensor
  streaming). Benchmarked but abandoned as the product thesis.
- **The pivot (2026-06-14):** to a **pure-Rust, engine-agnostic coordination protocol**. Python
  deleted; the Rust `openhydra-agent` became the sole host. The `protocol`/`network` split and the
  receipts/reputation/credit/verify machinery date from here.
- **Now:** discovery + NAT traversal are live and validated cross-NAT; the OpenAI gateway,
  tool/function calling, and the desktop installer ship in signed releases. **Open threads:** the
  in-app "load a model + run it → share on the network" loop, a cache-affinity routing dimension,
  Apple-FM / mobile adapters, and payments (v1.1).

---

*This document reflects the code on `main` at the time of writing; verify module-level claims
against the source before relying on them, and treat `docs/protocol.md` as the normative spec.*
