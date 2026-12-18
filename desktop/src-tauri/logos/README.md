# Coding tools' logos (Connect screen)

These are embedded in the app (`include_bytes!` in `src/main.rs`, `TOOL_LOGOS`) and are the only
logos the Connect screen shows. Nothing is fetched for them at run time.

They are fetched and converted by hand on 9 Dec 2026, with `curl` (no redirects followed) and
`cwebp` 1.6.0 (`/opt/homebrew/bin/cwebp`). Size is 64 × 64 px: the screen draws them at 26 CSS px
(20 px small), so 52 device px on a 2× display. Hermes' original is 48 × 48 and is kept at that
size. For each, I used whichever of lossless or lossy (q 80) was smaller and looked right.

| File | Source | Original (type, size, SHA-256) | Command | Final |
|---|---|---|---|---|
| `claude.webp` | https://claude.ai/apple-touch-icon.png | PNG 180×180, 47,143 B, `7cc4dedd98fdb563e214fbf59994fdd03bb3e1c918a5f5035453253186489b89` | `cwebp -resize 64 64 -q 80 -m 6 -alpha_q 100` | 1,234 B (lossy) |
| `codex.webp` | Hugging Face `openai` avatar: https://cdn-avatars.huggingface.co/v1/production/uploads/68783facef79a05727260de3/UPX5RQxiPGA-ZbBmArIKq.png | WebP 200×200, 5,194 B, `51767fd618f19941f3f2ae5a88c526ccc4ca874a0444226f09f6ab6da7346897` | `dwebp` to PNG, then `cwebp -resize 64 64 -lossless -z 9 -exact` | 1,138 B (lossless) |
| `continue.webp` | Hugging Face `continuedev` avatar: https://cdn-avatars.huggingface.co/v1/production/uploads/64f89ec1f6b80fae5ab11e5c/J0CiuV1RYZ8mIvTnkSZQn.png | WebP 200×200, 3,586 B, `78491110b024372daa21af2d5f787fbbd8342186d5092768e4e86b2f1b354b93` | `dwebp` to PNG, then `cwebp -resize 64 64 -q 80 -m 6 -alpha_q 100` | 828 B (lossy) |
| `opencode.webp` | https://opencode.ai/apple-touch-icon.png | PNG 180×180, 1,541 B, `2f2d5687a641f7fc1c3931072249a5984660375c091064fe8b374e4e43a8656c` | `cwebp -resize 64 64 -q 80 -m 6 -alpha_q 100` | 136 B (lossy) |
| `pi.webp` | https://pi.dev/favicon.svg | SVG, 438 B, `d266b2c1d2c7bf169ca30d438963b176fba16fea6263b9ac30c8302f34ad7ce7` | `qlmanage -t -s 256`, `sips -z 64 64`, then `cwebp -lossless -z 9` (the WebP is smaller than the SVG) | 162 B (lossless) |
| `hermes.webp` | https://hermes-agent.nousresearch.com/icon.png | PNG 48×48, 4,100 B, `5fbced606189c9bfc2925a16f8903333041cabbf1f8699fe9fe9b3e24504048f` | `cwebp -q 80 -m 6 -alpha_q 100` (no resize) | 1,028 B (lossy) |

Total: 4,526 bytes.

Each logo is its owner's trademark. It is used only to identify that owner's tool.

# Engines' logos (Discover and the Engines screen)

Embedded the same way (`ENGINE_LOGOS` in `src/main.rs`, answered by `tool_logos` for a kind
`engine:<id>`). Nothing is fetched for them at run time.

Fetched and converted by hand on 18 Dec 2026: each but llama.cpp's is its organisation's own avatar on GitHub
(`https://avatars.githubusercontent.com/u/<id>?v=4&s=200`, the id from `gh api orgs/<org>`), with
`curl` (no redirects followed), `sips -s format png`, then `cwebp` 1.6.0 to 64 × 64 px. They are
drawn at 26 CSS px on the Engines screen and at 16 px in Discover.

| File | Source (GitHub organisation, id) | Original (type, size, SHA-256) | Command | Final |
|---|---|---|---|---|
| `engine-ollama.webp` | `ollama`, 151674099 | PNG 200×200, 7,323 B, `d5cccc44dc24c2a95125b9bca40c01174a76812cb92ca411e78e4e05bbf6d4eb` | `cwebp -resize 64 64 -q 80 -m 6 -alpha_q 100` | 824 B (lossy) |
| `engine-lm-studio.webp` | `lmstudio-ai`, 133744619 | PNG 200×200, 15,945 B, `b985651b7071d39718da3b957ab64424224c13a8ddc0064f573e6c8e5612bb6c` | the same | 652 B (lossy) |
| `engine-llama-cpp.webp` | https://llama.app/ (the homepage llama.cpp's repository names; the owner gave it on 18 Dec 2026): its page icon, an SVG inside the page's `<link rel="icon">` | SVG 600×600, 340 B, `06683706bb0c5c62be3dd5eaad285634f9c4ed4a219e271b4d2928d0616ca5dc` (no script, link or image inside) | `qlmanage -t -s 256`, `sips -p 340 340 --padColor FFFFFF` (a margin: the mark touches the edges), then `cwebp -resize 64 64 -lossless -z 9 -exact` | 394 B (lossless) |
| `engine-vllm.webp` | `vllm-project`, 136984999 | PNG 200×200, 3,517 B, `6ceb20ef26fe6abad9b1e764a592b3a2bc07078664815f8643cd5d84da819006` | the same | 486 B (lossy) |
| `engine-sglang.webp` | `sgl-project`, 147780389 | PNG 200×200 (transparent), 14,712 B, `e84f84e29b00c92531a40675602a09dfae38baff06f57bd3cc74919527b9cb79` | the same | 1,572 B (lossy) |
| `engine-exo.webp` | `exo-explore`, 162823259 | JPEG 196×196, 4,424 B, `162abf44ca6c00e56f4abd6fbeda8f997c6ba37e7bb85608bf4764b6126c975e` | the same | 736 B (lossy) |
| `engine-comfyui.webp` | `Comfy-Org`, 166579949 | PNG 200×200, 2,749 B, `d774a5e099f36f3970c73fad9321c07b7fe5cc04620d87f3a627ed5286e7a77c` | `cwebp -resize 64 64 -lossless -z 9 -exact` | 450 B (lossless) |

Total: 5,114 bytes.

Each logo is its owner's trademark. It is used only to identify that owner's engine.
