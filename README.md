<h1 align="center">OpenHydra</h1>
<p align="center"><strong>Run AI in a herd, not a data center.</strong></p>
<p align="center">Use AI on other people's computers, and share yours.</p>
<p align="center"><em>Open-source P2P inference for Ollama, vLLM, LM Studio, and more.</em></p>

<p align="center">
  <a href="https://github.com/samtroberts/openhydra/releases/latest"><img src="https://img.shields.io/github/v/release/samtroberts/openhydra?color=1f403b" alt="Latest release"></a>
  <a href="https://github.com/samtroberts/openhydra/releases"><img src="https://img.shields.io/github/downloads/samtroberts/openhydra/total?label=GitHub%20downloads&color=1f403b" alt="Downloads from GitHub"></a>
  <a href="https://discord.gg/vNn3fWxAqP"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Join the Discord"></a>
  <a href="https://github.com/samtroberts/openhydra/wiki"><img src="https://img.shields.io/badge/docs-wiki-1f403b" alt="Read the docs in the wiki"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-1f403b" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <a href="https://dl.openhydra.co/latest/OpenHydra-macos-arm64.dmg"><img src=".github/media/get-macos.svg" height="46" alt="Download for macOS (.dmg)"></a>
  <a href="https://dl.openhydra.co/latest/OpenHydra-windows-x64.msi"><img src=".github/media/get-windows.svg" height="46" alt="Download for Windows (.msi)"></a>
  <a href="https://dl.openhydra.co/latest/OpenHydra-linux-x64.AppImage"><img src=".github/media/get-linux-appimage.svg" height="46" alt="Download for Linux (.AppImage)"></a>
  <a href="https://dl.openhydra.co/latest/OpenHydra-linux-x64.deb"><img src=".github/media/get-linux-deb.svg" height="46" alt="Download for Linux (.deb)"></a>
  <a href="https://dl.openhydra.co/latest/OpenHydra-linux-x64.rpm"><img src=".github/media/get-linux-rpm.svg" height="46" alt="Download for Linux (.rpm)"></a>
</p>
<p align="center"><sub>macOS needs Apple Silicon. Windows and Linux need x86-64. The Windows installer isn't code-signed yet, so Windows may warn you.</sub></p>

<p align="center"><img src=".github/media/demo.webp" width="880" alt="One minute with the OpenHydra app: a question to a model a peer runs, the answer, who answered and the signed receipt, a card shared as a link, the sharing schedule, a private group, and the network map"></p>

Some models are too big for your computer. OpenHydra finds a peer already running the one you want and streams the answer back. When your computer is free, you can share the models it runs.

- **Bring your own engine.** Ollama, LM Studio, llama.cpp, vLLM, SGLang, Exo, or ComfyUI. OpenHydra runs no models itself.
- **One local address.** `http://127.0.0.1:16527` speaks the OpenAI and Anthropic APIs.
- **Free by default.** No account and no token. A model costs nothing unless the peer sharing it states a price.

## Quick start

**The app:** download it above, open it, and ask something. It finds your engine, or installs one for you.

**The command line** (macOS, and Linux on x86-64 or Arm):

```bash
curl -fsSL https://openhydra.co/install.sh | sh

openhydra serve            # your local gateway
openhydra launch claude    # in another terminal: Claude Code, through that gateway
openhydra provide          # share the models your engine serves
```

`provide` shares every model your engine has. To choose, add `--share-models llama3.2,qwen3`.

## What you can do

| | |
|---|---|
| **Connect your coding tools**<br>Claude Code, Codex, OpenCode, Continue, Hermes, and Pi. Disconnect puts your settings back.<br><br><img src=".github/media/connect.webp" width="400" alt="Connect tools in the app: Claude Code is connected with one press, then Codex"> | **Share on your schedule**<br>Choose the models, the people, and the hours. Sharing gives your own requests priority.<br><br><img src=".github/media/schedule.webp" width="400" alt="The sharing schedule: nights and weekends fill the week, then weekday evenings are painted as light sharing"> |
| **Make a private group**<br>Pool your own machines, your family's, or your team's. You approve each device.<br><br><img src=".github/media/groups.webp" width="400" alt="A private group called Family: a new device asks to join, and the owner approves it"> | **Send a model as a file**<br>Open a `.openhydra` card as you would a `.torrent`, and the model is ready to use.<br><br><img src=".github/media/open-card.webp" width="400" alt="A .openhydra file is opened from the desktop: the app checks the card, adds the model, and starts a chat with it"> |
| **See who answered**<br>Every answer from a peer ends in a receipt both sides sign.<br><br><img src=".github/media/answer.webp" width="400" alt="About this answer: who could read the question, the direct route to the peer, and the receipt with both signatures"> | **Start without an engine**<br>The app installs one for you, and can download a first model that suits your computer.<br><br><img src=".github/media/engines.webp" width="400" alt="The Engines screen: Ollama is installed with a first model, then shows as running"> |

## How it works

```text
        YOUR COMPUTER                                 A PEER'S COMPUTER
  ┌───────────────────────┐                      ┌──────────────────────────┐
  │ Your tools            │                      │ Their engine             │
  │ the app, Claude Code… │                      │ Ollama, vLLM, LM Studio… │
  │          │            │                      │            ▲             │
  │          ▼            │ direct and encrypted │            │             │
  │ Gateway               │◀────────────────────▶│ Provider                 │
  │ openhydra serve       │◀╌╌ or by a relay ╌╌╌▶│ openhydra provide        │
  └───────────────────────┘                      └──────────────────────────┘
```

Both sides sign a receipt for every answer. A relay can't read what it carries.

`openhydra serve` is a gateway on your computer. It finds peers that run the model you asked for, picks one by speed and load, and streams the answer back. `openhydra provide` is the other side: it offers your engine's models to peers. The app does both.

Peers connect directly where they can, and through a relay where they can't. It is built in Rust on libp2p.

## Know before you use it

- **The peer that answers can read your question,** because its engine has to. For anything private, use your own machines or a private group. Relays can't read it.
- **Checks have limits.** OpenHydra recounts tokens, samples answers against other peers, and keeps a reputation for each one. It can't prove which model a peer ran, or that an answer is right.
- **The command line may repeat some requests.** With `openhydra serve`, a request at temperature 0 to a public model may also go to up to three other peers, to compare answers. `--audit-replay off` stops it. The app has it off.
- **Payments are experimental,** off by default, and at your own risk. They start on Solana's test network. Real USDC is limited to 10 USDC in a channel, 25 USDC across your channels, and 0.50 USDC for an answer.

OpenHydra is experimental and comes with no warranty. See the [terms](https://openhydra.co/terms) and the [privacy policy](https://openhydra.co/privacy).

## New in v0.4.1

- Payments in real USDC, as an experiment with limits.
- Answers look right while they stream, and long chats scroll properly.
- Steadier connections for devices that share.

The [changelog](https://github.com/samtroberts/openhydra/wiki/Changelog) has the rest.

## Learn more

- **[The wiki](https://github.com/samtroberts/openhydra/wiki)** has the full docs: [the app](https://github.com/samtroberts/openhydra/wiki/The-screens), [the HTTP API](https://github.com/samtroberts/openhydra/wiki/HTTP-API), [sharing](https://github.com/samtroberts/openhydra/wiki/Share-a-model), [private deployments](https://github.com/samtroberts/openhydra/wiki/Private-deployments), [every command](https://github.com/samtroberts/openhydra/wiki/Commands-and-options), and [checking a download](https://github.com/samtroberts/openhydra/wiki/Install#by-hand-any-platform-including-windows).
- **Build it yourself:** with [Rust](https://rustup.rs) 1.89 or newer and `protoc`, run `cargo build --release -p openhydra-agent`.

## Around the code

```text
openhydra/
├── agent/        gateway, provider, engine adapters, and the command line
├── network/      finding and reaching peers, on libp2p
├── protocol/     model ids, routing, receipts, and checks
├── desktop/      the app
├── scorer/       optional: helps spot a swapped model
├── engine-mlx/   optional: a built-in Mac engine
├── ops/          bootstrap servers, relays, and monitoring
└── benchmarks/   older results
```

The app uses `agent`, which uses `network` and `protocol`. For more, see [ARCHITECTURE.md](ARCHITECTURE.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## Say hello

Say what you run and what you share on [Discord](https://discord.gg/vNn3fWxAqP) or in [Discussions](https://github.com/samtroberts/openhydra/discussions). Report security problems privately: see [SECURITY.md](SECURITY.md).

Licensed under [Apache 2.0](LICENSE).
