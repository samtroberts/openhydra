<p align="center">
  <h1 align="center">OpenHydra</h1>
  <p align="center"><strong>Run AI in a herd, not a data center.</strong></p>
  <p align="center"><em>An open, peer-to-peer network for AI inference — bring the engine you already run.</em></p>
</p>

<p align="center">
  <a href="https://github.com/samtroberts/openhydra/releases/latest"><img src="https://img.shields.io/github/v/release/samtroberts/openhydra" alt="Latest release"></a>
  <a href="https://github.com/samtroberts/openhydra/actions/workflows/rust-network.yml"><img src="https://github.com/samtroberts/openhydra/actions/workflows/rust-network.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-green.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/platforms-macOS%20(Apple%20Silicon)%20%7C%20Linux%20x86--64%20%26%20arm64%20%7C%20Windows%20x64-lightgrey" alt="Platforms">
</p>

<p align="center"><img src=".github/media/demo.webp" width="880" alt="One minute with the OpenHydra app: a question to a model a peer runs, the answer, who answered and the signed receipt, a card shared as a link, the sharing schedule, a private group, and the network map"></p>

- **Bring your own engine.** Ollama, LM Studio, llama.cpp, vLLM, SGLang, Exo or ComfyUI. OpenHydra
  doesn't run models itself; it shares the ones your engine already serves.
- **One local endpoint.** OpenAI and Anthropic APIs on `http://127.0.0.1:16527`, wired into
  Claude Code, Codex, OpenCode, Hermes and Pi by one command.
- **Checked, not trusted.** Co-signed receipts, audits, token recounts and optional log-prob
  checks, and private to your own machines when you want. [What is and isn't checked](#trust-and-its-limits).

## Quick start

**The app.** Download it from [openhydra.co/downloads](https://openhydra.co/downloads) or the
[latest release](https://github.com/samtroberts/openhydra/releases/latest): `.dmg` (macOS,
Apple Silicon), `.msi` (Windows x64), `.AppImage` / `.deb` / `.rpm` (Linux x86-64).

**The command line** (macOS Apple Silicon, Linux x86-64 and Linux arm64):

```bash
curl -fsSL https://openhydra.co/install.sh | sh
```

On Windows, download `openhydra-agent-x86_64-pc-windows-msvc.exe` from the latest release instead.

```bash
openhydra provide          # share the models your local engine serves
openhydra serve            # local gateway on http://127.0.0.1:16527
openhydra launch claude    # run Claude Code against that gateway (start `serve` first)
```

---

## How it works

One binary, `openhydra-agent` (installed as `openhydra`), plays two roles, alone or together:

- **`provide`** finds the engines running on this machine (`--engine-kind auto`, the default,
  probes every supported engine on its standard port), announces the models you choose to
  share by gossip (the bootstrap nodes keep what they hear and answer "who serves this model?"),
  and answers requests by passing them to your engine.
- **`serve`** is the local gateway your tools talk to. For each request it finds providers of
  the requested model, picks one by measured round-trip time and reported load (keeping a
  conversation's later turns on the same provider, whose engine has its prompt cached), streams
  the answer back over libp2p, and both sides sign a receipt.

Peers find each other through a few bootstrap nodes, the Kademlia DHT and mDNS; libp2p
handles NAT (AutoNAT, UPnP, DCUtR hole-punching) and falls back to Circuit Relay v2 when no
direct path works. Connections are encrypted in transit (Noise over TCP, TLS 1.3 over QUIC). A relay
forwards encrypted bytes; **the provider that serves a request reads it in plain text**,
because its engine has to.

Since 0.4.0, peers connect directly more often: a hole punch offers only addresses of this
device that are known to work (with a fresh QUIC address taken just before), a failed punch is
tried again within limits, TCP punches avoid ports still held by an earlier connection, and
this device measures whether its router allows direct paths at all. `--punch-legacy` (or
`OPENHYDRA_PUNCH_LEGACY=1`) turns all of this off and punches as 0.3.25 did. In the app,
**Network › Health › This device** shows the router type, IPv6, the kinds of direct-path address
on offer and how recent attempts went. A node that only uses the network closes its connections
after 3 idle minutes and reconnects on its next request (`--consumer-connection held` keeps them);
a node holds relay slots only while it shares models (`--reserve-relays all` holds them always).

Network flags (`--bootstrap`, `--identity`, `--public-relays`, `--punch-legacy` and the others
in `openhydra --help`) go before the role: `openhydra --public-relays off serve`.

Using the network costs nothing unless you turn on payment channels and use a peer that states
a price: there is no token. Payment channels (x402 on Solana) are experimental and opt-in, in the
app's Wallet or with the `--channel-*` flags. They use the test network, devnet, by default; `mainnet`
is real USDC, with caps: 10 USDC in a channel, 25 USDC in all of a wallet's channels, 0.50 USDC for
an answer. Keep amounts small, and don't use v0.4.0 with real USDC.
A provider states prices with `--prices-file`; with payment channels on, it serves a priced model
only to a gateway whose channel can pay for the answer. Serving gives your requests priority
on other providers (give-to-get: a short delay for heavy consumers who don't serve, never a
refusal). The repo also contains draft settlement contracts in [`onchain/`](onchain/); they are
not audited, not deployed, and not used by the app.

## Gateway endpoints

| Route | |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions, streaming and non-streaming |
| `POST /v1/messages` | Anthropic Messages API (what Claude Code speaks) |
| `POST /v1/responses` | OpenAI Responses API (what Codex speaks), streaming and non-streaming |
| `POST /v1/embeddings` | OpenAI embeddings |
| `POST /v1/images/generations` | OpenAI image generation: one picture from a model that makes pictures |
| `POST /v1/audio/speech` | OpenAI speech: the sound itself, from a model that makes sound |
| `GET /v1/models` | models found on the network, plus `openhydra/auto` |
| `GET /health` | liveness, no key needed |
| `GET /metrics` | Prometheus metrics (needs the same key as `/v1/*`) |

`model: "openhydra/auto"` lets the gateway pick a live model. The gateway binds
`127.0.0.1:16527` by default.

**Keys.** `openhydra serve` is open on loopback unless you set `--api-key` (or
`OPENHYDRA_API_KEY`). Since v0.3.21 the desktop app's gateway requires its own key, created on
first run at `~/.openhydra/gateway.key`; Connect and `openhydra launch` write it into your
tools for you. Send it as `Authorization: Bearer <key>` or `x-api-key: <key>`.

```bash
curl http://127.0.0.1:16527/v1/chat/completions \
  -H "Authorization: Bearer $(cat ~/.openhydra/gateway.key)" \
  -H 'Content-Type: application/json' \
  -d '{"model": "openhydra/auto", "messages": [{"role": "user", "content": "Hello!"}], "stream": true}'
```

**Pictures and sound.** The image and speech routes ask a model shared on the network the way the
app's Create tab does, and return OpenAI's shapes. The kind of model is read from its name (Flux,
SDXL, a Stable Diffusion checkpoint or a name with "image" makes pictures; a name with "audio",
"music" or "ace-step" makes sound); leave `model` out, or send `openhydra/auto`, for the best one
reachable (the SDKs require a model for speech: pass `openhydra/auto`). A model of another kind,
OpenAI's own names among them (`tts-1` is a chat model by its name), is refused before anything is
sent.

```bash
KEY=$(cat ~/.openhydra/gateway.key)
curl http://127.0.0.1:16527/v1/images/generations -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' -d '{"prompt": "a llama in a server room"}' \
  | python3 -c 'import sys,json,base64; open("llama.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
curl http://127.0.0.1:16527/v1/audio/speech -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' -d '{"input": "a calm piano piece", "voice": "alloy"}' -o sound.flac
```

With OpenAI's SDKs (Python shown; Node is the same with `new OpenAI({ baseURL, apiKey })`):

```python
client = OpenAI(base_url="http://127.0.0.1:16527/v1", api_key=open(os.path.expanduser("~/.openhydra/gateway.key")).read().strip())
png = base64.b64decode(client.images.generate(model="openhydra/auto", prompt="a llama").data[0].b64_json)
```

What they can't do yet: one picture per request (`n` must be 1: a provider makes the same picture
for the same words), no streaming, no `negative_prompt`, `speed` or conversion between formats (a
format asked for that the model didn't make is an error; leave `output_format` /
`response_format` out to get the model's own, which the reply's `output_format` or Content-Type
says). `size`, `quality`, `style`, `voice` and `instructions` are accepted and not honoured: the
provider's workflow decides them, the reply gives the picture's real `size`, and the
`x-openhydra-ignored` response header names what was left out. Asked for `url`, the picture comes
as a `data:` URL (the gateway hosts no files). Edits, variations, transcriptions and translations
answer "not supported".

## Connect your tool

```bash
openhydra launch claude      # Claude Code, through the gateway's own Anthropic API
openhydra launch codex       # Codex, through the gateway's Responses API
openhydra launch opencode    # also: hermes, pi
openhydra connect <tool>     # only write the config;  openhydra disconnect <tool> restores it
```

`launch` writes the tool's config (keeping a `.openhydra.bak` backup) and starts the tool. It
doesn't start a gateway; run `openhydra serve` or the app first. In the app, the same thing is
**Connect tools → Connect**. Disconnect gives back any setting Connect replaced, even after you've
edited the file since.

<p align="center"><img src=".github/media/connect.webp" width="560" alt="Connect tools in the app: Claude Code is connected with one press, then Codex"></p>

Pick a network model with `--model <id>` (`openhydra connect claude --model qwen3-coder:30b`):
picker tools (OpenCode, Pi, Continue) list every one you give; Claude Code and Codex use it as
their model, and `launch` without `--model` leaves whatever model they're set to (`--model auto`
clears it). A model named this way is used as named: if no provider serves it, the request fails
rather than going to another model. Without one, Claude Code sends its own `claude-*` id, which the
gateway routes like `openhydra/auto`.

| Tool | Config written | What it points at |
|---|---|---|
| Claude Code | `~/.claude/settings.json` (`env.ANTHROPIC_BASE_URL`, `env.ANTHROPIC_API_KEY`, and `env.ANTHROPIC_AUTH_TOKEN` if you already set one; when you pick a model, `model` and its `/model` entry `env.ANTHROPIC_CUSTOM_MODEL_OPTION`) | `http://127.0.0.1:16527` |
| Codex | `~/.codex/config.toml` (provider `openhydra`, `wire_api = "responses"`), plus a model catalog `openhydra-models.json` beside it when the installed Codex accepts it | `http://127.0.0.1:16527/v1` |
| OpenCode | `~/.config/opencode/opencode.json` (provider `openhydra`) | `http://127.0.0.1:16527/v1` |
| Hermes | `~/.hermes/config.yaml` (`model:` block, `provider: custom`) | `http://127.0.0.1:16527/v1` |
| Pi | `~/.pi/agent/models.json` (provider `openhydra`) | `http://127.0.0.1:16527/v1` |
| Continue (`connect` only, no `launch`) | `~/.continue/config.yaml` | `http://127.0.0.1:16527/v1` |

Any other OpenAI-compatible tool works with base URL `http://127.0.0.1:16527/v1`, your gateway
key, and model `openhydra/auto`.

## Share your machine

```bash
openhydra provide                                   # auto: every engine it finds
openhydra provide --engine-kind ollama              # or one engine
openhydra provide --engine-kind exo --engine http://127.0.0.1:52415
openhydra provide --share-models llama3.2,qwen3     # only these models
```

Useful flags: `--max-concurrency` (parallel requests, default 8), `--share-models` /
`--share-policy-file` (what to share), `--db <path>` (keep the receipt ledger across restarts),
`--aup-*` (optional request limits, off by default).

In the app, sharing is per model, from the **Share models** screen, where "Who can use it" is
this device only, your private groups, people who hold a card, or everyone. Its schedule sets each
hour of the week to full, light (fewer requests at a time), only your devices and groups, or off,
with rules that hold sharing on battery, while you are using this device, while it runs hot or
during a call (where the system can tell), and a limit on the memory of models offered.

<p align="center"><img src=".github/media/schedule.webp" width="560" alt="The sharing schedule: nights and weekends fill the week, then weekday evenings are painted as light sharing"></p>

On the command line, `provide --schedule-file schedule.json` follows the same kind of schedule
(`openhydra schedule validate` / `show` check one). Without it, sharing runs whenever the agent
runs. `openhydra pause [--until 2h]` and `openhydra resume` pause and resume a running provider
started with `--status-bind` and `OPENHYDRA_STATUS_TOKEN` (see `openhydra pause --help`).

## Private groups and private deployments

<p align="center"><img src=".github/media/groups.webp" width="560" alt="A private group called Family: a new device asks to join, and the owner approves it"></p>

- **Private groups** (swarms on the CLI). Create one, admit members by exchanging a copy-paste
  request and a signed credential (or an online invite), and set a model's "Who can use it" to
  "My private groups". Your provider serves those models only to members and never announces
  them on the public network. `openhydra swarm` does the same on the CLI (`create`, `request`,
  `approve`, `accept`, `invite`, `join`, `list`, `revoke`, `leave`, `forget`, and more in
  `openhydra swarm --help`). An owner can make a passphrase-sealed backup (`swarm backup`) and
  restore it on another device (`swarm restore`, with `--lost-machine` to revoke a lost device's
  keys). Every member needs v0.4.0: a v0.3.25 member's group pass is refused with "needs update".
- **`.openhydra` cards.** A signed description of one provider and one model.
  `openhydra card export` / `verify` / `import` on the CLI; the app's Cards screen makes them and
  opens card files and `openhydra:` links. A card made with `card export --holder` works as a
  key: only people who hold it can use the model, so send it only to people you trust;
  `card link` prints its link again and `card cancel` stops it for good. Cards that work as a
  key, or that state a source, need v0.4.0 to open. A card for a private model is useless
  without a swarm credential, and a request for it goes only to that swarm's providers (and your
  own machine): never to a public provider, even one announcing the same model name; if none can
  serve it, the request fails.
  For a public card, `card fallback` sets what happens when its provider is offline: `ask`,
  `same-version` (the default: another provider of the exact same version) or `never`.
  *Limit:* a model requested by name, without a card, is looked up on the public network.

  <p align="center"><img src=".github/media/open-card.webp" width="560" alt="A .openhydra file is opened from the desktop: the app checks the card, adds the model, and starts a chat with it"></p>

- **Private deployments.** `--public-relays off` (app: Settings → Network → "Use OpenHydra's
  public network" off) uses only bootstrap peers you list, and refuses OpenHydra's own network
  servers. (The desktop app still checks dl.openhydra.co for updates unless you turn off
  automatic checks in Settings → General.) `--no-openhydra-relays` stays on the public network
  but never relays through OpenHydra's relays, so behind NAT only direct connections work. To
  keep outsiders off the network altogether:
  - `openhydra network-key --out swarm.key`, then `--private-network-key-file swarm.key` on
    every node: TCP connections and relay circuits are encrypted with the shared key, so a node
    without it can't connect or relay. QUIC can't carry the key and is off unless you add
    `--private-network-quic` with a peer allowlist.
  - `--allow-peers-file <file>` (peer ids, one per line) and `--allow-swarm-peers` (the peers
    your swarm credentials name, kept current) refuse every other peer on TCP, QUIC and relay
    circuits. Your `--bootstrap` peers are always allowed.
  - `--network-id <name>` keeps nodes given different subsets of your bootstraps on one network.

## Trust and its limits

What the gateway checks:

- **Receipts.** Every request to another provider ends in a receipt both sides sign (model,
  token count, keys, nonce, time).
- **Token recount.** The gateway recounts the delivered answer with the model's own tokenizer
  and signs for the lower count, so a provider can't over-bill on the text it sent.
- **Audits.** A sample of providers (2–50%, by reputation) is checked by sending the same
  greedy request to other providers and comparing answers. Reputation is kept per gateway.
- **Log-prob checks** (opt-in) compare a provider's token probabilities on reference texts with
  the claimed model's.

What it doesn't check: that a provider doesn't read or log your prompt; that it runs exactly the
weights or quantization it claims (except through the opt-in log-prob check, on challenge
requests); and whether answers are good. A low-reputation provider is ranked lower, not banned.

In the app, **About this answer** shows who could read a request, how it got there and its receipt:

<p align="center"><img src=".github/media/answer.webp" width="560" alt="About this answer: who could read the question, the direct route to the peer, and the receipt with both signatures"></p>

## Privacy

- **The provider that serves your request reads it in plain text.** Don't send what you
  wouldn't show a stranger, or keep it on your own machines (private deployments above).
- **Audit replay.** In `openhydra serve` it is **on by default**: a request with
  `temperature: 0` to a public model may be sent again, as is, to up to three other providers
  of that model (usually one) so their answers can be compared. Private-swarm requests are never
  replayed. Turn it off with `--audit-replay off`. **The desktop app has it off** (Settings →
  Trust and safety → "Check providers with my own requests").
- **Token counts.** The gateway downloads the tokenizer index from `dl.openhydra.co` once a day
  (the whole list, so it says nothing about your models) and, the first time you use a listed
  model, that model's tokenizer from huggingface.co, which tells Hugging Face that this gateway
  uses that model. `--no-tokenizer-downloads` (app: "Check billed token counts") turns that off.
- **Finding and downloading models** (desktop app, Models › Discover). Opening the tab asks
  huggingface.co for its most downloaded models, with no search words. Your search words go to
  huggingface.co and pirateface.co, each with its own switch; a download comes from Hugging Face or,
  while "Share pieces while it downloads" is on and Pirate Face has that version, from the people
  sharing it, who then see your IP address and get pieces from you. Never in a private deployment.
  Every request is listed in [PIRATEFACE.md](PIRATEFACE.md).
- **Network metadata.** Bootstrap nodes and relays see your peer id and IP address; providers
  announce their model names to the network (the bootstraps keep them), and peers this device connects to learn its addresses.
  The desktop app announces only temporary (privacy) IPv6 addresses, and none where the system
  has them turned off; on the command line a node announces its global IPv6 addresses, the stable
  one included, unless you add `--ipv6-temporary-only`.
- **No accounts and no telemetry.** Your identity is an ed25519 key in `~/.openhydra/` that
  never leaves the agent; receipts are signed in-process. The app keeps chat history in
  `~/.openhydra/sessions.json` (not encrypted) and checks `dl.openhydra.co` for updates.

Full policy: [openhydra.co/privacy](https://openhydra.co/privacy).

## Supported engines

The app finds the engine you already run, or installs one for you:

<p align="center"><img src=".github/media/engines.webp" width="560" alt="The Engines screen: Ollama is installed with a first model, then shows as running"></p>

| `--engine-kind` | Engine | Default port | Detection |
|---|---|---|---|
| `auto` (default) | every engine below that answers (and moex, port 8765) | — | probes each standard port, re-probes on re-announce |
| `ollama` | Ollama (native `/api/*`) | 11434 | `/api/tags` |
| `lm-studio` | LM Studio | 1234 | `/v1/models` |
| `llama-cpp` | `llama-server` | 8080 | `/props` → GGUF model id |
| `vllm` | vLLM | 8000 | `/v1/models` |
| `sglang` | SGLang | 30000 | `/v1/models` |
| `exo` | Exo cluster | 52415 | `/state` (placed, ready models only) |
| `comfyui` | ComfyUI (image / audio / video) | 8188 | `/object_info/CheckpointLoaderSimple`; `--comfyui-workflow-dir` for your own workflows |
| `openai` | any OpenAI-compatible server | 8000 | `/v1/models` |

## Downloads and signing

- **Desktop app:** macOS (Apple Silicon) `.dmg`, Windows x64 `.msi`, Linux x86-64 `.AppImage`,
  `.deb` and `.rpm`. The macOS app is signed and notarized by Apple. Since 0.4.0 the `.msi` is
  the only Windows installer (the setup `.exe` is gone; updating replaces a setup `.exe`
  install). It isn't code-signed yet, so Windows shows "unknown publisher" and SmartScreen may
  warn on first run. The app updates itself from `dl.openhydra.co`.
- **CLI:** `openhydra-agent-<target>` for `aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`,
  `aarch64-unknown-linux-gnu` and `x86_64-pc-windows-msvc`, each with `openhydra-scorer-<target>`,
  the scorer the opt-in log-prob check runs (and `openhydra-mlx-scorer` on the Mac). The binaries
  themselves aren't code-signed; since 0.3.22 each
  platform's `SHA256SUMS` file is signed with minisign. `install.sh` always checks the SHA-256
  and also checks the signature when `minisign` is installed. Public key:
  `RWT1WCE7c96xPsN2V6HZHspfB29Ucvh6rePhj+Y6bmCSzl54zcIGVMn0`.
- Linux arm64 gets the CLI only, no desktop app yet. No Intel Mac builds; build from source.

## Build from source

Needs [Rust](https://rustup.rs) 1.89 or newer and `protoc`, the Protocol Buffers compiler
(`brew install protobuf`, `apt install protobuf-compiler` or `choco install protoc`). No Python.

```bash
git clone https://github.com/samtroberts/openhydra && cd openhydra
cargo build --release -p openhydra-agent
# → ./target/release/openhydra-agent
```

## Repository map

- `agent/` — the `openhydra-agent` binary: engine adapters, provider, gateway, connectors.
- `network/` — libp2p swarm (Kademlia, mDNS, relay, DCUtR, AutoNAT, UPnP) and the
  `openhydra-bootstrap` binary.
- `protocol/` — model ids, routing, receipts, verification, the redb ledger.
- `desktop/` — the Tauri desktop app.
- `engine-mlx/` — the built-in Mac engine (Apple MLX in-process; a build feature, not in the
  release builds yet).
- `scorer/` — the log-prob scorer builds (patched llama.cpp and mistral.rs).
- `ops/` — deploy, monitoring and seed scripts for the public network. `onchain/` — draft
  contracts, not used.
- `benchmarks/` — historical numbers from before the bring-your-own-engine design.

## Say hello

Running OpenHydra, or sharing a model on it? Say hello on [Discord](https://discord.gg/vNn3fWxAqP) or in [GitHub Discussions](https://github.com/samtroberts/openhydra/discussions): who you are, where you run it from, and what you share. It's entirely up to you: the network never records where you are.

## Security

Report vulnerabilities privately; see [SECURITY.md](SECURITY.md).

## License

Apache 2.0 — see [LICENSE](LICENSE).
